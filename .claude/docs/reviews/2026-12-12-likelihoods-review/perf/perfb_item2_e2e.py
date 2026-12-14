"""Item 2 end to end: NonLocalClusterlessDetector.predict, with an hour of tracking.

Usage: python perfb_item2_e2e.py N_ELECTRODES POSITION_SECONDS chunk_rows [...]
"current" swaps in the unpatched compute_local_log_likelihood.
"""

import sys

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector import NonLocalClusterlessDetector  # noqa: E402
from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402

old = pc.load_original("perfb_clusterless_kde_orig", "perfb_clusterless_kde_orig.py")
patched_local = new.compute_local_log_likelihood

n_electrodes = int(sys.argv[1])
position_seconds = float(sys.argv[2])
chunk_sizes = [int(c) for c in sys.argv[3:]]
FS = 500.0
rng = np.random.default_rng(0)
n_enc = 10_000
enc_time = np.arange(int(120 * FS)) / FS
enc_pos = pc.random_walk(enc_time.size, 1, 200.0, rng, step=0.5)
enc_times = [np.sort(rng.uniform(0, enc_time[-1], n_enc)) for _ in range(n_electrodes)]
enc_marks = [rng.normal(100, 30, (n_enc, 4)).astype(np.float32) for _ in range(n_electrodes)]
det = NonLocalClusterlessDetector(
    environments=Environment(place_bin_size=1.0, position_range=((0.0, 200.0),),
                             infer_track_interior=False),
    clusterless_algorithm_params={"disable_progress_bar": True},
).fit(enc_time, enc_pos, enc_times, enc_marks)

T0 = 1000.0
decoded_seconds = 4.0
dec_time = T0 + np.arange(int(position_seconds * FS)) / FS
dec_pos = pc.random_walk(dec_time.size, 1, 200.0, rng, step=0.5)
edges = T0 + np.arange(int(decoded_seconds * FS) + 1) / FS
dec_times = [np.sort(rng.uniform(T0, T0 + decoded_seconds, rng.poisson(30 * decoded_seconds)))
             for _ in range(n_electrodes)]
dec_marks = [rng.normal(100, 30, (t.size, 4)).astype(np.float32) for t in dec_times]
n_rows = edges.size - 1
print(f"{n_electrodes} electrodes, {dec_time.size} tracking samples passed, "
      f"{n_rows} decoded rows", flush=True)


def predict(n_chunks, local):
    new.compute_local_log_likelihood = local
    result = det.predict(dec_times, dec_marks, time_edges=edges, position=dec_pos,
                         position_time=dec_time, n_chunks=n_chunks)
    return np.asarray(result.acausal_posterior)


for chunk_rows in chunk_sizes:
    n_chunks = -(-n_rows // chunk_rows)
    predict(n_chunks, old.compute_local_log_likelihood), predict(n_chunks, patched_local)
    a = predict(n_chunks, old.compute_local_log_likelihood)
    b = predict(n_chunks, patched_local)
    pc.compare(a, b, f"n_chunks {n_chunks} posterior")
    times = pc.interleave(
        {"current": lambda: predict(n_chunks, old.compute_local_log_likelihood),
         "prototype": lambda: predict(n_chunks, patched_local)},
        5, label=f"predict n_chunks={n_chunks} ({chunk_rows} rows)")
    med = {k: float(np.median(v)) for k, v in times.items()}
    print(f"speedup {med['current'] / med['prototype']:.2f}x", flush=True)
