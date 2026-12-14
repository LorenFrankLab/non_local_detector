"""Probe: Poisson emission kernel cost vs requested rows; GEMM row invariance on CPU."""

import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from non_local_detector.likelihoods.common import poisson as P

rng = np.random.default_rng(0)
n_neurons = int(sys.argv[1]) if len(sys.argv) > 1 else 150

# 1) CPU GEMM: is a row's product independent of the number of rows in the call?
for n_bins in (50, 200, 2500):
    B = P._emission_block_rows(n_bins)
    X = rng.poisson(0.05, (B, n_neurons)).astype(np.float32)
    W = np.log(rng.uniform(0.1, 30, (n_neurons, n_bins))).astype(np.float32)
    f = jax.jit(lambda x, w: jnp.matmul(x, w, precision=jax.lax.Precision.HIGHEST))
    full = np.asarray(f(X, W))
    same = []
    for m in (64, 128, 192, 512, 1000, 4096):
        if m <= B:
            same.append((m, bool(np.array_equal(np.asarray(f(X[:m], W)), full[:m]))))
    print(f"GEMM n_bins={n_bins} block={B}: prefix rows bit-identical to full block: {same}", flush=True)

# 2) kernel time vs requested rows
for n_bins in (50, 200, 2500):
    B = P._emission_block_rows(n_bins)
    rates = jnp.asarray(rng.uniform(0.1, 30, (n_neurons, n_bins)), jnp.float32)
    summed = rates.sum(0)
    line = f"n_bins={n_bins:5d} block={B:6d} |"
    for n_rows in (64, 500, 2000, 20000):
        counts = jnp.asarray(rng.poisson(0.01, (n_rows, n_neurons)), jnp.int32)
        dur = jnp.full(n_rows, 0.002, jnp.float32)
        g = lambda: jax.block_until_ready(P._poisson_nonlocal_log_likelihood(counts, rates, dur, summed, 7 % B, block_rows=B))
        g()
        ts = []
        for _ in range(7):
            t0 = time.perf_counter(); g(); ts.append(time.perf_counter() - t0)
        line += f" rows {n_rows}: {statistics.median(ts)*1e3:.2f} ms |"
    print(line, flush=True)
