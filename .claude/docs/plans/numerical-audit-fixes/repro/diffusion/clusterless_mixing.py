"""How far a main-fitted clusterless diffusion detector's decode moves when its
fitted occupancy and intensities are combined with the new heat kernel.

This is the decode the refit error prevents. Run on the branch, from its
worktree root:

    uv run --no-sync python <this file> MAIN_DECODE.npy MAIN_DETECTOR.pkl INPUTS

Setups used for the changelog:

1. The compat artifact: tests/compat_data/main-11d9b3de/
   nonlocal_clusterless_diffusion_tmaze_pickle.pkl with diffusion_tmaze_inputs.pkl
   (T-maze with a 3 cm junction link, 3 cm bins of 2.82-3.0 cm, 4,000 samples,
   last 200 decoded). Main's decode is produced by running this script's
   ``--main-decode`` mode with main's environment.
2. The same T-maze in 2 cm bins (1.5-2.0 cm wide), 12,000 samples, last 3,000
   decoded (stored_models.py in this folder, ``build`` on main).
"""

import pickle
import sys
from pathlib import Path

import numpy as np

from non_local_detector import time_edges_from_centers


def window(times, low, high):
    return [t[(t >= low) & (t < high)] for t in times]


def window_features(times, features, low, high):
    return [f[(t >= low) & (t < high)] for t, f in zip(times, features, strict=True)]


def decode(detector, recording):
    n_train = recording["n_train"]
    decode_time = recording["time"][n_train:]
    time_edges = time_edges_from_centers(decode_time)
    low, high = decode_time[0], time_edges[-1] + 1e-9
    return detector.predict(
        window(recording["electrode_spike_times"], low, high),
        window_features(
            recording["electrode_spike_times"], recording["electrode_features"], low, high
        ),
        time_edges=time_edges,
        position_time=decode_time,
        position=recording["position"][n_train:],
    ).acausal_posterior.values


if __name__ == "__main__":
    mode = sys.argv[1]
    detector = pickle.loads(Path(sys.argv[3]).read_bytes())
    recording = pickle.loads(Path(sys.argv[4]).read_bytes())
    if mode == "--main-decode":  # run with main's environment
        np.save(sys.argv[2], decode(detector, recording))
    else:  # run on the branch: tag the old model and decode it anyway
        from non_local_detector.likelihoods.diffusion import DIFFUSION_OPERATOR

        for entry in detector.encoding_model_.values():
            entry["diffusion_operator"] = DIFFUSION_OPERATOR
        moved = np.abs(decode(detector, recording) - np.load(sys.argv[2]))
        print(f"max |d posterior| = {np.nanmax(moved):.3e}")
