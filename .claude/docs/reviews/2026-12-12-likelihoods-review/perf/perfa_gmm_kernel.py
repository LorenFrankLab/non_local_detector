"""Interleaved benchmark: current vs factorized clusterless GMM non-local kernel.

Usage: python perfa_gmm_kernel.py CONFIG [CONFIG ...]
CONFIG = n_pos_dims,n_bins,n_features,n_components,n_spikes,block,cov_type
"""

import importlib.util
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from non_local_detector.likelihoods import clusterless_gmm as new
from non_local_detector.likelihoods.gmm import compute_precision_cholesky

spec = importlib.util.spec_from_file_location(
    "perfa_gmm_orig",
    "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_gmm_orig.py",
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

N_REPS = 7


def make_params(rng, n_pos, n_feat, K, cov_type, cond=None):
    D = n_pos + n_feat
    # Positions in cm (0-200), marks in uV (~50-300) as in real data.
    mu_x = rng.uniform(0, 200, (K, n_pos))
    mu_m = rng.uniform(50, 300, (K, n_feat))
    means = np.concatenate([mu_x, mu_m], axis=1)
    if cov_type == "full":
        covs = []
        for _ in range(K):
            A = rng.normal(size=(D, D))
            Q, _ = np.linalg.qr(A)
            scales = np.concatenate([rng.uniform(5, 20, n_pos), rng.uniform(10, 40, n_feat)])
            if cond is not None:
                scales = np.geomspace(1.0, np.sqrt(cond), D)[rng.permutation(D)] * 5
            C = (Q * scales**2) @ Q.T
            covs.append(C)
        covs = np.array(covs)
    elif cov_type == "tied":
        A = rng.normal(size=(D, D))
        Q, _ = np.linalg.qr(A)
        scales = np.concatenate([rng.uniform(5, 20, n_pos), rng.uniform(10, 40, n_feat)])
        covs = (Q * scales**2) @ Q.T
    elif cov_type == "diag":
        covs = rng.uniform(25, 1600, (K, D))
    else:
        covs = rng.uniform(25, 1600, (K,))
    pc = compute_precision_cholesky(jnp.asarray(covs, dtype=jnp.float32), cov_type)
    w = rng.dirichlet(np.ones(K))
    return (
        jnp.asarray(means, dtype=jnp.float32),
        pc,
        jnp.asarray(w, dtype=jnp.float32),
    )


def run(mod, args, kw):
    ll = jnp.zeros(args[0])
    out = mod._add_electrode_gmm_intensities(ll, *args[1:], **kw)
    return np.asarray(jax.block_until_ready(out))


def main(config):
    parts = config.split(",")
    n_pos, n_bins, n_feat, K, n_spikes, block, cov_type = parts[:7]
    cond = float(parts[7]) if len(parts) > 7 else None
    n_pos, n_bins, n_feat, K, n_spikes, block = map(int, (n_pos, n_bins, n_feat, K, n_spikes, block))
    rng = np.random.default_rng(0)
    params = make_params(rng, n_pos, n_feat, K, cov_type, cond)
    if n_pos == 1:
        bins = np.linspace(0, 200, n_bins)[:, None]
    else:
        side = int(np.sqrt(n_bins))
        g = np.linspace(0, 200, side)
        bins = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        n_bins = bins.shape[0]
    bins = jnp.asarray(bins, dtype=jnp.float32)
    # Marks near components (sampled from the mark means + noise), 10% far.
    comp = rng.integers(0, K, n_spikes)
    marks = (np.asarray(params[0])[comp, n_pos:] + rng.normal(0, 20, (n_spikes, n_feat)))
    far = rng.random(n_spikes) < 0.1
    marks[far] += rng.normal(0, 2000, (far.sum(), n_feat))
    marks = marks.astype(np.float32)
    n_rows = max(n_spikes // 4, 1)
    rows = np.sort(rng.integers(0, n_rows, n_spikes)).astype(np.int32)
    n_padded = new.padded_spike_count(n_spikes, block, fine=True)
    feats = jnp.asarray(new.pad_rows(marks, n_padded))
    row_ids = np.full(n_padded, n_rows, np.int32)
    row_ids[:n_spikes] = rows
    log_bg = jnp.asarray(new.pad_rows(np.full(n_spikes, -np.inf, np.float32), n_padded))
    log_occ = jnp.asarray(rng.normal(-5, 1, n_bins).astype(np.float32))
    args = ((n_rows, n_bins), feats, jnp.asarray(row_ids), bins, params,
            jnp.float32(np.log(5.0)), log_occ, log_bg)
    kw = dict(covariance_type=cov_type, block_size=min(block, n_padded), indices_are_sorted=True)

    # memory analysis of compiled kernels
    mems = {}
    for name, mod in (("cur", orig), ("new", new)):
        lowered = mod._add_electrode_gmm_intensities.lower(jnp.zeros((n_rows, n_bins)), *args[1:], **kw)
        t0 = time.perf_counter()
        comp = lowered.compile()
        tc = time.perf_counter() - t0
        ma = comp.memory_analysis()
        mems[name] = (ma.temp_size_in_bytes / 2**20, tc)
    # warm-up and equivalence
    a = run(orig, args, kw)
    b = run(new, args, kw)
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(a), 1e-30)
    # Direct log-density comparison on one block (no row sums).
    m0 = feats[: min(block, n_padded)]
    nb = bins.shape[0]
    pts = jnp.concatenate([jnp.tile(bins, (m0.shape[0], 1)), jnp.repeat(m0, nb, axis=0)], axis=1)
    ld_cur = np.asarray(orig._gmm_score(pts, params, cov_type)).reshape(m0.shape[0], nb)
    ld_new = np.asarray(jax.jit(new._gmm_score_bins_by_marks, static_argnums=3)(bins, m0, params, cov_type))
    dd = np.abs(ld_cur - ld_new)
    ld_ref = None
    try:
        import scipy.stats  # float64 reference
        means64 = np.asarray(params[0], np.float64); pc = np.asarray(params[1], np.float64); w = np.asarray(params[2], np.float64)
        p64 = np.asarray(pts, np.float64)
        D = means64.shape[1]
        if cov_type == "full" and p64.shape[0] * means64.size <= 3e7:
            y = np.einsum('nd,kde->nke', p64, pc) - np.einsum('kd,kde->ke', means64, pc)[None]
            ld = np.sum(np.log(np.diagonal(pc, axis1=1, axis2=2)), 1)
            lp = -0.5 * (D*np.log(2*np.pi) + np.sum(y*y, -1)) + ld
            from scipy.special import logsumexp
            ld_ref = logsumexp(lp + np.log(w), axis=1).reshape(m0.shape[0], nb)
    except Exception as e:
        print('ref failed', e)
    msg = f"   density: max|cur-new| {dd.max():.3g} at value {ld_cur.flat[dd.argmax()]:.1f}; rel {np.max(dd/np.maximum(np.abs(ld_cur),1)):.3g}; range [{ld_cur.min():.1f},{ld_cur.max():.1f}]"
    near = ld_cur > -200
    if near.any():
        msg += f" | near (>-200): max|d| {dd[near].max():.3g} rel {np.max(dd[near]/np.abs(ld_cur[near])):.3g}"
    if ld_ref is not None:
        msg += f" | vs float64 ref: cur max err {np.abs(ld_cur-ld_ref).max():.3g}, new max err {np.abs(ld_new-ld_ref).max():.3g}"
        if near.any():
            msg += f" (near: cur {np.abs(ld_cur-ld_ref)[near].max():.3g}, new {np.abs(ld_new-ld_ref)[near].max():.3g})"
    print(msg)
    times = {"cur": [], "new": []}
    for _ in range(N_REPS):
        for name, mod in (("cur", orig), ("new", new)):
            t0 = time.perf_counter()
            run(mod, args, kw)
            times[name].append(time.perf_counter() - t0)
    mc, mn = statistics.median(times["cur"]), statistics.median(times["new"])
    print(
        f"{config:38s} n_padded={n_padded:6d} | cur {mc*1e3:9.2f} ms [{min(times['cur'])*1e3:.2f}-{max(times['cur'])*1e3:.2f}]"
        f" | new {mn*1e3:9.2f} ms [{min(times['new'])*1e3:.2f}-{max(times['new'])*1e3:.2f}]"
        f" | x{mc/mn:5.2f} | temp MB cur {mems['cur'][0]:8.1f} new {mems['new'][0]:8.1f}"
        f" | compile s cur {mems['cur'][1]:.2f} new {mems['new'][1]:.2f}"
        f" | max|d| {d.max():.3g} max rel {rel.max():.3g} range [{a.min():.1f},{a.max():.1f}]",
        flush=True,
    )


if __name__ == "__main__":
    print("backend", jax.default_backend(), "orig file", orig.__file__, "new file", new.__file__)
    for c in sys.argv[1:]:
        main(c)
