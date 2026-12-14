"""Viterbi float32 accumulation: scores are never re-centred, so their magnitude
grows with the recording and float32 rounding swamps transition/likelihood
differences. Compare float32 path (package default) to float64 path."""

import logging
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from non_local_detector import core

logging.disable(logging.WARNING)

n_time = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
n_bins = 60
dt = 0.002
rng = np.random.default_rng(0)

# 1-D random walk transition, sigma = 1.5 bins (reflecting via renormalization)
x = np.arange(n_bins)
T = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 1.5) ** 2)
T /= T.sum(1, keepdims=True)

# simulate trajectory and Poisson place cells
pos = np.empty(n_time, int)
pos[0] = n_bins // 2
cdf = np.cumsum(T, 1)
u = rng.random(n_time)
for t in range(1, n_time):
    pos[t] = min(np.searchsorted(cdf[pos[t - 1]], u[t]), n_bins - 1)
n_cells = 40
centers = rng.uniform(0, n_bins, n_cells)
rates = 0.5 + 15 * np.exp(-0.5 * ((x[None, :] - centers[:, None]) / 4) ** 2)  # Hz, (cells, bins)
counts = rng.poisson(rates[:, pos].T * dt)  # (n_time, cells)
ll = counts @ np.log(rates * dt) - (rates * dt).sum(0)[None, :]  # (n_time, n_bins)
print("mean ll per bin", ll.mean(), " mean max", ll.max(1).mean())

init = np.full(n_bins, 1 / n_bins)
edges = np.arange(n_time + 1) * dt


def score(path):
    lT = np.log(T)
    return np.log(init[path[0]]) + ll[np.arange(n_time), path].sum() + lT[path[:-1], path[1:]].sum()


p64, _ = core.most_likely_sequence(edges, init, T, None, (), log_likelihoods=ll, dtype=np.float64)
p32, _ = core.most_likely_sequence(edges, init, T, None, (), log_likelihoods=ll, dtype=np.float32)


# float32 Viterbi with per-step max re-centring (reference fix, same scan otherwise)
def viterbi_centered(init, T, ll):
    lT = jnp.log(T)
    lli = jnp.log(init)

    def step(best_next, llt):
        s = lT + best_next + llt
        b = s.max(1)
        return b - b.max(), s.argmax(1)

    best_second, back = jax.lax.scan(step, jnp.zeros(ll.shape[1], ll.dtype), ll[1:], reverse=True)
    first = jnp.argmax(lli + ll[0] + best_second)

    def fwd(s, b):
        n = b[s]
        return n, n

    _, rest = jax.lax.scan(fwd, first, back)
    return np.concatenate([[int(first)], np.asarray(rest)])


pc32 = viterbi_centered(jnp.asarray(init, jnp.float32), jnp.asarray(T, jnp.float32), jnp.asarray(ll, jnp.float32))

s64, s32, sc32 = score(p64), score(p32), score(pc32)
print(f"n_time={n_time}: |total score| ~ {abs(s64):.4g}; float32 ulp there = {np.spacing(np.float32(abs(s64))):.3g}")
print("float32 (package)   path: fraction of bins differing from float64 path:", np.mean(p32 != p64),
      " mean |bin diff|:", np.abs(p32 - p64).mean(), " score deficit (nats):", s64 - s32)
print("float32 re-centred  path: fraction differing:", np.mean(pc32 != p64),
      " score deficit (nats):", s64 - sc32)
print("tracking error vs true position: f64", np.abs(p64 - pos).mean(), " f32 pkg", np.abs(p32 - pos).mean(),
      " f32 centred", np.abs(pc32 - pos).mean())
# where in time do differences occur?
q = np.array_split(p32 != p64, 10)
print("diff fraction by tenth of recording:", [round(float(a.mean()), 3) for a in q])
