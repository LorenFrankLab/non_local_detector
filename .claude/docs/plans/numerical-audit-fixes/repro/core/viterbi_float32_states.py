"""Does the float32 Viterbi drift change the DISCRETE state sequence?
Two discrete states (continuous random walk / fragmented uniform), sticky D,
covariate-dependent path (most_likely_sequence_covariate_dependent)."""

import logging
import sys

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from non_local_detector import core

logging.disable(logging.WARNING)
n_time = int(sys.argv[1]) if len(sys.argv) > 1 else 300_000
nb, dt = 40, 0.002
rng = np.random.default_rng(1)
x = np.arange(nb)
rw = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 1.5) ** 2); rw /= rw.sum(1, keepdims=True)
uni = np.full((nb, nb), 1 / nb)
state_ind = np.repeat([0, 1], nb)
C = np.block([[rw, uni], [rw, uni]])  # block (k->l) rows each sum to 1
D = np.array([[0.995, 0.005], [0.02, 0.98]])
Dt = np.broadcast_to(D, (n_time, 2, 2)).copy()

# simulate
s = np.zeros(n_time, int); p = np.zeros(n_time, int); p[0] = 20
for t in range(1, n_time):
    s[t] = rng.random() < D[s[t - 1], 1]
    row = C[s[t - 1] * nb + p[t - 1], s[t] * nb:(s[t] + 1) * nb]
    p[t] = min(np.searchsorted(np.cumsum(row), rng.random()), nb - 1)
cells = 30
cen = rng.uniform(0, nb, cells)
rates = 0.5 + 15 * np.exp(-0.5 * ((x[None] - cen[:, None]) / 3) ** 2)
y = rng.poisson(rates[:, p].T * dt)
ll1 = y @ np.log(rates * dt) - (rates * dt).sum(0)
ll = np.concatenate([ll1, ll1], axis=1)  # both states share the spatial likelihood
init = np.full(2 * nb, 1 / (2 * nb))
edges = np.arange(n_time + 1) * dt
out = {}
for dt_ in (np.float64, np.float32):
    seq, _ = core.most_likely_sequence_covariate_dependent(edges, state_ind, init, Dt, C, None, (), log_likelihoods=ll, dtype=dt_)
    out[dt_.__name__] = seq
a, b = out["float64"], out["float32"]
print(f"n_time={n_time}: state-bin disagreement {np.mean(a != b):.3f}; discrete-state disagreement {np.mean(state_ind[a] != state_ind[b]):.4f}")
print("fraction fragmented: f64", np.mean(state_ind[a] == 1), " f32", np.mean(state_ind[b] == 1), " true", np.mean(s == 1))
