"""Item 1 end to end: NonLocalClusterlessDetector.predict over row chunks.

Usage: python perfb_item1_e2e.py CONFIG chunk_rows [chunk_rows ...]
Toggles the prototype's cache budget (0 = current per-chunk recompute) and
interleaves. Also times the real-time pattern: one compute_log_likelihood
call per short chunk (a fresh prediction each time).
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector import NonLocalClusterlessDetector  # noqa: E402
from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402

CONFIGS = {
    "toy": dict(n_electrodes=4, n_enc=8192, n_dims=1, extent=256.0, bin_size=1.0,
                dec_rate_hz=20.0, dec_seconds=8.0),
    "real1d": dict(n_electrodes=32, n_enc=20_000, n_dims=1, extent=200.0,
                   bin_size=1.0, dec_rate_hz=30.0, dec_seconds=4.0),
}
config = sys.argv[1]
chunk_sizes = [int(c) for c in sys.argv[2:]]
cfg = CONFIGS[config]
data = pc.clusterless_data(**cfg)
extent = cfg["extent"]
det = NonLocalClusterlessDetector(
    environments=Environment(
        place_bin_size=cfg["bin_size"],
        position_range=tuple((0.0, extent) for _ in range(cfg["n_dims"])),
        infer_track_interior=False,
    ),
    clusterless_algorithm_params={"disable_progress_bar": True},
)
t0 = time.perf_counter()
det.fit(data["position_time"], data["position"], data["enc_times"], data["enc_marks"])
print(f"config {config} fit {time.perf_counter() - t0:.1f} s; state bins "
      f"{det.state_space_.is_track_interior.sum()}", flush=True)
edges = data["time_edges"]
n_rows = edges.size - 1
BIG = 4 * 1024**3


def predict(n_chunks, budget):
    new._POSITION_FACTOR_CACHE_BYTES = budget
    result = det.predict(
        data["dec_times"], data["dec_marks"], time_edges=edges,
        position=data["dec_position"], position_time=data["dec_position_time"],
        n_chunks=n_chunks,
    )
    return np.asarray(result.acausal_posterior)


for chunk_rows in chunk_sizes:
    n_chunks = -(-n_rows // chunk_rows)
    for budget in (0, BIG):
        t0 = time.perf_counter()
        out = predict(n_chunks, budget)
        print(f"n_chunks {n_chunks} first call budget {budget}: "
              f"{time.perf_counter() - t0:.2f} s", flush=True)
    a, b = predict(n_chunks, 0), predict(n_chunks, BIG)
    pc.compare(a, b, f"n_chunks {n_chunks} causal state probabilities")
    times = pc.interleave(
        {"current": lambda: predict(n_chunks, 0),
         "prototype": lambda: predict(n_chunks, BIG)},
        5, label=f"predict n_chunks={n_chunks} ({chunk_rows} rows)",
    )
    med = {k: float(np.median(v)) for k, v in times.items()}
    print(f"speedup {med['current'] / med['prototype']:.2f}x", flush=True)

# Real-time pattern: a fresh compute_log_likelihood call per short chunk.
for chunk_rows in chunk_sizes[:1]:
    starts = range(0, n_rows - chunk_rows, chunk_rows)

    def stream(budget):
        new._POSITION_FACTOR_CACHE_BYTES = budget
        for start in starts:
            e = edges[start:start + chunk_rows + 1]
            st, sf = [], []
            for t, m in zip(data["dec_times"], data["dec_marks"]):
                keep = (t >= e[0]) & (t < e[-1])
                st.append(t[keep])
                sf.append(m[keep])
            near = (data["dec_position_time"] >= e[0] - 0.05) & (
                data["dec_position_time"] <= e[-1] + 0.05)
            np.asarray(det.compute_log_likelihood(
                data["dec_position_time"][near], data["dec_position"][near], st, sf,
                time_edges=e))

    stream(BIG)
    pc.interleave({"current": lambda: stream(0), "prototype": lambda: stream(BIG)},
                  5, label=f"stream {len(starts)} calls of {chunk_rows} rows")
