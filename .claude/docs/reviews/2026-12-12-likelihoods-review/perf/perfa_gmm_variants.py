"""Score-only comparison of GMM product-evaluation variants (one spike block).

Usage: python perfa_gmm_variants.py n_pos,n_bins,n_feat,K,n_marks[,cond] ...
"""

import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp as np_lse

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
from perfa_gmm_kernel import make_params, orig  # noqa: E402

from non_local_detector.likelihoods.gmm import _compute_log_det_cholesky  # noqa: E402

HI = jax.lax.Precision.HIGHEST


def _const(params, n_feat_total):
    means, R, w = params
    return jnp.log(w) + _compute_log_det_cholesky(R, "full", n_feat_total) - 0.5 * n_feat_total * jnp.log(2 * jnp.pi)


@jax.jit
def cur(bins, marks, params):
    nb, nm = bins.shape[0], marks.shape[0]
    pts = jnp.concatenate([jnp.tile(bins, (nm, 1)), jnp.repeat(marks, nb, axis=0)], axis=1)
    return orig._gmm_score(pts, params, "full").reshape(nm, nb)


def _factor(bins, marks, params, body):
    means, R, w = params
    dx = bins.shape[1]
    c = _const(params, means.shape[1])

    def comp(args):
        mu, Rk, ck = args
        a = jnp.matmul(bins - mu[:dx], Rk[:dx], precision=HI)
        b = jnp.matmul(marks - mu[dx:], Rk[dx:], precision=HI)
        return ck - 0.5 * body(a, b)

    return jax.nn.logsumexp(jax.lax.map(comp, (means, R, c)), axis=0)


@jax.jit
def minor(bins, marks, params):
    def body(a, b):
        y = b[:, None, :] + a[None, :, :]
        return jnp.sum(y * y, axis=-1)

    return _factor(bins, marks, params, body)


@jax.jit
def major(bins, marks, params):
    def body(a, b):
        y = b.T[:, :, None] + a.T[:, None, :]
        return jnp.sum(y * y, axis=0)

    return _factor(bins, marks, params, body)


@jax.jit
def gemm(bins, marks, params):
    def body(a, b):
        return (jnp.sum(b * b, 1)[:, None] + jnp.sum(a * a, 1)[None, :]
                + 2 * jnp.matmul(b, a.T, precision=HI))

    return _factor(bins, marks, params, body)


def _grouped(G):
    @jax.jit
    def f(bins, marks, params):
        means, R, w = params
        dx = bins.shape[1]
        K = means.shape[0]
        c = _const(params, means.shape[1])
        def comp(mu, Rk, ck):
            a = jnp.matmul(bins - mu[:dx], Rk[:dx], precision=HI)
            b = jnp.matmul(marks - mu[dx:], Rk[dx:], precision=HI)
            y = b.T[:, :, None] + a.T[:, None, :]
            return ck - 0.5 * jnp.sum(y * y, axis=0)
        def step(carry, xs):
            m, s = carry
            v = jax.vmap(comp)(*xs)  # (G, n_marks, n_bins)
            M = jnp.maximum(m, jnp.max(v, axis=0))
            s = s * jnp.exp(m - M) + jnp.sum(jnp.exp(v - M), axis=0)
            return (M, s), None
        shape = (marks.shape[0], bins.shape[0])
        xs = (means.reshape(K // G, G, -1), R.reshape(K // G, G, *R.shape[1:]), c.reshape(K // G, G))
        (m, s), _ = jax.lax.scan(step, (jnp.full(shape, -jnp.inf), jnp.zeros(shape)), xs)
        return m + jnp.log(s)
    return f


def reference(bins, marks, params):
    means, R, w = (np.asarray(p, np.float64) for p in params)
    bins = np.asarray(bins, np.float64); marks = np.asarray(marks, np.float64)
    dx = bins.shape[1]; D = means.shape[1]
    out = np.empty((means.shape[0], marks.shape[0], bins.shape[0]))
    ld = np.sum(np.log(np.diagonal(R, axis1=1, axis2=2)), 1)
    for k in range(means.shape[0]):
        a = (bins - means[k, :dx]) @ R[k, :dx]
        b = (marks - means[k, dx:]) @ R[k, dx:]
        y = b[:, None, :] + a[None]
        out[k] = np.log(w[k]) + ld[k] - 0.5 * (D * np.log(2 * np.pi) + np.sum(y * y, -1))
    return np_lse(out, axis=0)


def main(config):
    parts = config.split(",")
    n_pos, n_bins, n_feat, K, n_marks = map(int, parts[:5])
    cond = float(parts[5]) if len(parts) > 5 else None
    rng = np.random.default_rng(0)
    params = make_params(rng, n_pos, n_feat, K, "full", cond)
    if n_pos == 1:
        bins = np.linspace(0, 200, n_bins)[:, None]
    else:
        side = int(np.sqrt(n_bins)); g = np.linspace(0, 200, side)
        bins = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    bins = jnp.asarray(bins, jnp.float32)
    comp = rng.integers(0, K, n_marks)
    marks = np.asarray(params[0])[comp, n_pos:] + rng.normal(0, 20, (n_marks, n_feat))
    far = rng.random(n_marks) < 0.1
    marks[far] += rng.normal(0, 2000, (far.sum(), n_feat))
    marks = jnp.asarray(marks, jnp.float32)
    fns = {"cur": cur, "major": major, "gemm": gemm, "grp8": _grouped(8), "grp16": _grouped(16)}
    mem = {k: f.lower(bins, marks, params).compile().memory_analysis().temp_size_in_bytes / 2**20 for k, f in fns.items()}
    print("   temp MB:", {k: round(v, 1) for k, v in mem.items()})
    outs = {k: np.asarray(jax.block_until_ready(f(bins, marks, params))) for k, f in fns.items()}
    ref = reference(bins, marks, params) if n_bins * n_marks * K <= 64 * 200 * 1000 else None
    times = {k: [] for k in fns}
    for _ in range(7):
        for k, f in fns.items():
            t0 = time.perf_counter(); jax.block_until_ready(f(bins, marks, params)); times[k].append(time.perf_counter() - t0)
    line = f"{config:28s}"
    for k in fns:
        m = statistics.median(times[k])
        line += f" | {k} {m*1e3:8.2f} ms [{min(times[k])*1e3:.1f}-{max(times[k])*1e3:.1f}] x{statistics.median(times['cur'])/m:4.2f}"
    print(line, flush=True)
    base = outs["cur"]
    near = base > -200
    for k in fns:
        d = np.abs(outs[k] - base)
        s = f"   {k:5s} vs cur: max|d| {d.max():.3g} (near {d[near].max():.3g}, near rel {np.max(d[near] / np.abs(base[near])):.3g})"
        if ref is not None:
            e = np.abs(outs[k] - ref)
            s += f" | vs f64: max err {e.max():.3g}, near {e[near].max():.3g}, near rel {np.max(e[near] / np.abs(ref[near])):.3g}"
        print(s, flush=True)


if __name__ == "__main__":
    for c in sys.argv[1:]:
        main(c)
