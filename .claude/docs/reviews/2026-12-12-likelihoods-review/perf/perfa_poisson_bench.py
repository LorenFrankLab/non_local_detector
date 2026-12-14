"""Interleaved: non-local Poisson emission, current vs skip-empty-trailing-blocks (+ block sizes).

Usage: python perfa_poisson_bench.py n_bins n_neurons max_rows request_rows...
"""

import importlib.util
import statistics
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from non_local_detector.likelihoods.common import poisson as P
from non_local_detector.likelihoods.common.spike_rows import SpikeTimeOrder

spec = importlib.util.spec_from_file_location(
    "perfa_poisson_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_poisson_orig.py"
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

n_bins, n_neurons, max_rows = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
requests = [int(r) for r in sys.argv[4:]]
rng = np.random.default_rng(0)
fs = 500.0
edges = np.arange(max_rows + 1) / fs
spike_times = [np.sort(rng.uniform(0, edges[-1], rng.poisson(5.0 * edges[-1]))) for _ in range(n_neurons)]
rates = jnp.asarray(rng.uniform(0.1, 30, (n_neurons, n_bins)), jnp.float32)
summed = rates.sum(0)
order = SpikeTimeOrder()
MiB = 1024**2
VARIANTS = {
    "cur": (orig, 4 * MiB),
    "skip": (P, 4 * MiB),
    "skip_1MiB": (P, 1 * MiB),
    "skip_256KiB": (P, MiB // 4),
    "cur_512rows": (orig, 512 * 4 * int(sys.argv[1])),
    "skip_512rows": (P, 512 * 4 * int(sys.argv[1])),
}


def call(name, start, stop):
    mod, nbytes = VARIANTS[name]
    mod._EMISSION_BLOCK_BYTES = nbytes
    dur = jnp.full(stop - start, 1 / fs, jnp.float32)
    out = mod.blocked_nonlocal_poisson_log_likelihood(
        spike_times, edges, start, stop, rates, dur, summed, _spike_time_order=order)
    return jax.block_until_ready(out)


print(f"n_bins={n_bins} n_neurons={n_neurons} block rows at 4 MiB={orig._emission_block_rows(n_bins)} "
      f"1 MiB={max(64, MiB // (4 * n_bins) // 64 * 64)} 256 KiB={max(64, MiB // 4 // (4 * n_bins) // 64 * 64)}", flush=True)
for n_req in requests:
    starts = rng.integers(0, max_rows - n_req + 1, 6)
    outs = {}
    for name in VARIANTS:
        outs[name] = np.asarray(call(name, int(starts[0]), int(starts[0]) + n_req))  # warm-up
    times = {k: [] for k in VARIANTS}
    for s in starts[1:]:  # 5 alternations, different row ranges (as streaming chunks)
        for name in VARIANTS:
            t0 = time.perf_counter(); call(name, int(s), int(s) + n_req); times[name].append(time.perf_counter() - t0)
    base = statistics.median(times["cur"])
    line = f"rows {n_req:7d}:"
    for name in VARIANTS:
        m = statistics.median(times[name])
        same = np.array_equal(outs[name], outs["cur"])
        line += f" | {name} {m*1e3:8.2f} ms [{min(times[name])*1e3:.2f}-{max(times[name])*1e3:.2f}] x{base/m:4.2f} bitid={same}"
    print(line, flush=True)

# Partition invariance: chunks of various sizes against one big call (every variant).
n_chk = min(max_rows, 6000)
for name in VARIANTS:
    full = np.asarray(call(name, 0, n_chk))
    ok = []
    for size in (64, 500, 777, 2000):
        parts = np.concatenate([np.asarray(call(name, a, min(a + size, n_chk))) for a in range(0, n_chk, size)])
        ok.append((size, bool(np.array_equal(parts, full))))
    print(f"{name}: partitions of {n_chk} rows bit-identical to one call: {ok}", flush=True)
