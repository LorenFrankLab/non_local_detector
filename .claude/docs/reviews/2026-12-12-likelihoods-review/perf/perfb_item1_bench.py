"""Item 1: cache non-local clusterless KDE position factors across row chunks.

Usage: python perfb_item1_bench.py CONFIG [chunk_rows ...]
Compares the unpatched module (saved copy) with the patched worktree module,
interleaved, on identical inputs, over every row chunk of one prediction.
"""

import sys
import time

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402
from non_local_detector.likelihoods.common import SpikeTimeOrder  # noqa: E402
from non_local_detector.time_edges import _DecodeTimeGrid  # noqa: E402

old = pc.load_original("perfb_clusterless_kde_orig", "perfb_clusterless_kde_orig.py")

CONFIGS = {
    # reviewer's toy: 4 electrodes x 8192 encoding spikes, 256 bins, 20 Hz
    "toy": dict(n_electrodes=4, n_enc=8192, n_dims=1, extent=256.0, bin_size=1.0,
                dec_rate_hz=20.0, dec_seconds=8.0),
    # realistic 1-D, scaled: 32 electrodes x 20,000 encoding spikes, 200 bins
    "real1d": dict(n_electrodes=32, n_enc=20_000, n_dims=1, extent=200.0,
                   bin_size=1.0, dec_rate_hz=30.0, dec_seconds=4.0),
    # realistic 1-D, larger encoding: 16 electrodes x 100,000, 200 bins
    "real1d_bigenc": dict(n_electrodes=16, n_enc=100_000, n_dims=1, extent=200.0,
                          bin_size=1.0, dec_rate_hz=30.0, dec_seconds=2.0),
    # 2-D, long enough for two default checkpointed chunks (12,404 rows)
    "real2d_long": dict(n_electrodes=8, n_enc=10_000, n_dims=2, extent=100.0,
                        bin_size=2.0, dec_rate_hz=30.0, dec_seconds=49.7),
    # realistic 2-D, scaled: 8 electrodes x 10,000 encoding spikes, 2,500 bins
    "real2d": dict(n_electrodes=8, n_enc=10_000, n_dims=2, extent=100.0,
                   bin_size=2.0, dec_rate_hz=30.0, dec_seconds=2.0),
}

config = sys.argv[1]
chunk_sizes = [int(c) for c in sys.argv[2:]] or [64, 256]
n_repeats = 5 if config != "real2d_long" else 3
data = pc.clusterless_data(**CONFIGS[config])
env = data["environment"]
n_bins = int(env.is_track_interior_.sum())
print(f"config {config} {CONFIGS[config]} interior bins {n_bins}", flush=True)

t0 = time.perf_counter()
model = new.fit_clusterless_kde_encoding_model(
    data["position_time"], data["position"], data["enc_times"], data["enc_marks"],
    env, disable_progress_bar=True,
)
print(f"fit {time.perf_counter() - t0:.1f} s", flush=True)
model = {**model, "mark_reference": [None] * len(data["enc_times"])}
n_samples = sum(np.shape(p)[0] for p in model["encoding_positions"])
n_tiles = sum(-(-np.shape(p)[0] // 256) for p in model["encoding_positions"])
print(f"encoding samples {n_samples}, real tiles {n_tiles}, cache bytes "
      f"{n_tiles * 256 * n_bins * 4 / 2**20:.1f} MiB (float32)", flush=True)
edges = data["time_edges"]
n_rows = edges.size - 1


def predict(module, chunk_rows):
    order = SpikeTimeOrder()
    grid = _DecodeTimeGrid(edges)
    out = [
        module.predict_clusterless_kde_log_likelihood(
            None, None, data["dec_times"], data["dec_marks"], **model,
            time_edges=edges, row_slice=s, _spike_time_order=order, _time_grid=grid,
        )
        for s in pc.row_chunks(n_rows, chunk_rows)
    ]
    return np.asarray(jax.block_until_ready(np.concatenate([np.asarray(o) for o in out])))


# Make the prototype cache whatever fits in memory for this measurement.
new._POSITION_FACTOR_CACHE_BYTES = 4 * 1024**3
full_old = None
for chunk_rows in chunk_sizes:
    for name, module in (("current", old), ("prototype", new)):
        t0 = time.perf_counter()
        predict(module, chunk_rows)
        print(f"chunk {chunk_rows} first call (compiles) {name}: "
              f"{time.perf_counter() - t0:.2f} s", flush=True)
    a, b = predict(old, chunk_rows), predict(new, chunk_rows)
    pc.compare(a, b, f"chunk {chunk_rows} current vs prototype")
    if full_old is None:
        full_old = np.asarray(old.predict_clusterless_kde_log_likelihood(
            None, None, data["dec_times"], data["dec_marks"], **model, time_edges=edges))
        full_new = np.asarray(new.predict_clusterless_kde_log_likelihood(
            None, None, data["dec_times"], data["dec_marks"], **model, time_edges=edges))
        pc.compare(full_old, full_new, "unchunked current vs prototype")
    pc.compare(full_old, b, f"chunk {chunk_rows} prototype vs unchunked current")
    pc.compare(full_old, a, f"chunk {chunk_rows} current vs unchunked current")
    n_chunks = -(-n_rows // chunk_rows)
    times = pc.interleave(
        {"current": lambda: predict(old, chunk_rows),
         "prototype": lambda: predict(new, chunk_rows)},
        n_repeats, label=f"chunk {chunk_rows} ({n_chunks} chunks)",
    )
    med = {k: float(np.median(v)) for k, v in times.items()}
    print(f"chunk {chunk_rows}: speedup {med['current'] / med['prototype']:.2f}x, "
          f"per chunk current {1e3 * med['current'] / n_chunks:.1f} ms, prototype "
          f"{1e3 * med['prototype'] / n_chunks:.1f} ms", flush=True)

# Unchunked (n_chunks=1) is gated off: no change expected.
times = pc.interleave(
    {"current": lambda: old.predict_clusterless_kde_log_likelihood(
        None, None, data["dec_times"], data["dec_marks"], **model, time_edges=edges
    ).block_until_ready(),
     "prototype": lambda: new.predict_clusterless_kde_log_likelihood(
        None, None, data["dec_times"], data["dec_marks"], **model, time_edges=edges
    ).block_until_ready()},
    3, label="unchunked",
)
