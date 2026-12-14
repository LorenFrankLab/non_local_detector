"""Item 3 end to end: NonLocalSortedSpikesDetector.predict over row chunks.

Usage: python perfb_item3_e2e.py N_UNITS SPIKES_PER_UNIT chunk_rows [...]
"current" swaps the registered predict for the unpatched one.
"""

import dataclasses
import sys

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector import NonLocalSortedSpikesDetector  # noqa: E402
from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods import _SORTED_SPIKES_ALGORITHMS  # noqa: E402

old = pc.load_original("perfb_sorted_spikes_kde_orig", "perfb_sorted_spikes_kde_orig.py")
record = _SORTED_SPIKES_ALGORITHMS["sorted_spikes_kde"]
old_record = dataclasses.replace(record, predict=old.predict_sorted_spikes_kde_log_likelihood)

n_units, n_spikes = int(sys.argv[1]), int(sys.argv[2])
chunk_sizes = [int(c) for c in sys.argv[3:]]
FS = 500.0
rng = np.random.default_rng(0)
enc_seconds = max(120.0, n_spikes / 10.0)
enc_time = np.arange(int(enc_seconds * FS)) / FS
enc_pos = pc.random_walk(enc_time.size, 1, 200.0, rng, step=0.5)
enc_times = [np.sort(rng.uniform(0, enc_time[-1], n_spikes)) for _ in range(n_units)]
det = NonLocalSortedSpikesDetector(
    environments=Environment(place_bin_size=1.0, position_range=((0.0, 200.0),),
                             infer_track_interior=False),
    sorted_spikes_algorithm_params={"disable_progress_bar": True},
).fit(enc_time, enc_pos, enc_times)
T0 = enc_seconds + 10.0
decoded_seconds = 4.0
dec_time = T0 + np.arange(int(decoded_seconds * FS) + 2) / FS
dec_pos = pc.random_walk(dec_time.size, 1, 200.0, rng, step=0.5)
edges = T0 + np.arange(int(decoded_seconds * FS) + 1) / FS
dec_times = [np.sort(rng.uniform(T0, T0 + decoded_seconds, rng.poisson(5 * decoded_seconds)))
             for _ in range(n_units)]
n_rows = edges.size - 1


def predict(n_chunks, rec):
    _SORTED_SPIKES_ALGORITHMS["sorted_spikes_kde"] = rec
    result = det.predict(dec_times, time_edges=edges, position=dec_pos,
                         position_time=dec_time, n_chunks=n_chunks)
    return np.asarray(result.acausal_posterior)


for chunk_rows in chunk_sizes:
    n_chunks = -(-n_rows // chunk_rows)
    predict(n_chunks, old_record), predict(n_chunks, record)
    a, b = predict(n_chunks, old_record), predict(n_chunks, record)
    pc.compare(a, b, f"n_chunks {n_chunks} posterior")
    times = pc.interleave(
        {"current": lambda: predict(n_chunks, old_record),
         "prototype": lambda: predict(n_chunks, record)},
        5, label=f"{n_units} units predict n_chunks={n_chunks} ({chunk_rows} rows)")
    med = {k: float(np.median(v)) for k, v in times.items()}
    print(f"speedup {med['current'] / med['prototype']:.2f}x", flush=True)
