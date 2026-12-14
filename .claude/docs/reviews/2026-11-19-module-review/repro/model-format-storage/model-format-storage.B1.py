# Claim (model-format-storage.B1): a detector fitted on float32 `position`,
# with an environment that has no track graph and no position_range, holds a
# float32 grid. save_model/load_model rebuilds the grid in float64,
# `_same_within_tolerance` (model_format/_detector.py:679) rejects the stored
# arrays on dtype alone, the rebuilt centers differ in the last bits, the
# encoding model's exact grid hash no longer matches, and the loaded model
# refuses to decode on the machine that saved it.
#
# Run from the repository root: uv run python <this file>
#
# Observed output: at the bottom of this file.
import tempfile
import warnings
from pathlib import Path

import numpy as np

import non_local_detector as nld
from non_local_detector import time_edges_from_centers
from non_local_detector.simulate.sorted_spikes_simulation import (
    SAMPLING_FREQUENCY,
    make_simulated_data,
)

print("package:", nld.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in nld.__file__
print("numpy:", np.__version__)

_, position, spike_times, time, _, _, _, _ = make_simulated_data(seed=0, n_neurons=3)
n = 2_000
time, position = time[:n], position[:n]
spike_times = [st[st <= time[-1]] for st in spike_times]
# Positions that are not multiples of the bin size.
position = position + 0.37


def run(position, label, cls=nld.SortedSpikesDecoder, **kwargs):
    print(f"\n=== {label}: position dtype {position.dtype} ===")
    detector = cls(
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=SAMPLING_FREQUENCY,
        **kwargs,
    )
    detector.fit(time, position, spike_times)
    env = detector.environments_[0]
    print("fitted edges dtype:  ", env.edges_[0].dtype)
    print("fitted centers dtype:", env.place_bin_centers_.dtype)
    decode = {
        "time_edges": time_edges_from_centers(time[:300]),
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
    }
    original = detector.predict(**decode).acausal_posterior.values
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nld"
        detector.save_model(path)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = type(detector).load_model(path)
    loaded_env = loaded.environments_[0]
    print("loaded edges dtype:  ", loaded_env.edges_[0].dtype)
    print("loaded centers dtype:", loaded_env.place_bin_centers_.dtype)
    print(
        "centers array_equal: ",
        np.array_equal(env.place_bin_centers_, loaded_env.place_bin_centers_),
        "| max abs difference:",
        float(
            np.max(
                np.abs(
                    env.place_bin_centers_.astype(np.float64)
                    - loaded_env.place_bin_centers_.astype(np.float64)
                )
            )
        ),
    )
    try:
        reloaded = loaded.predict(**decode).acausal_posterior.values
    except Exception as error:  # noqa: BLE001 -- the reproduction reports it
        print("loaded.predict RAISED:", type(error).__name__)
        print("  ", str(error).replace("\n", "\n   "))
        return
    print(
        "loaded.predict OK; max abs posterior difference:",
        float(np.nanmax(np.abs(original - reloaded))),
    )


run(position.astype(np.float64), "float64 control")
run(position.astype(np.float32), "float32 position")
run(
    position.astype(np.float32),
    "float32 position, NonLocalSortedSpikesDetector",
    cls=nld.NonLocalSortedSpikesDetector,
)


# Which configurations are affected, at the Environment level: fit the grid,
# rebuild it from its edges as a load does, and compare the exact grid hash
# that encoding models record.
from non_local_detector import Environment  # noqa: E402
from non_local_detector.likelihoods.common.validation import (  # noqa: E402
    environment_grid_fingerprint,
)

rng = np.random.default_rng(0)
print("\n=== Environment level: fitted grid vs. the grid a load rebuilds ===")
for label, sample, kwargs in (
    ("1-D float64", position.astype(np.float64), {}),
    ("1-D float32", position.astype(np.float32), {}),
    (
        "1-D float32, position_range",
        position.astype(np.float32),
        {"position_range": ((0.0, 180.0),)},
    ),
    ("1-D int64", np.round(position).astype(np.int64), {}),
    (
        "2-D float32",
        (rng.random((2000, 2)) * 97.3 + 0.37).astype(np.float32),
        {"place_bin_size": 5.0},
    ),
):
    fitted = Environment(**kwargs).fit_place_grid(sample, infer_track_interior=False)
    rebuilt = Environment(**kwargs).fit_place_grid_from_edges(
        fitted.edges_, fitted.is_track_interior_
    )
    print(
        f"{label}: fitted edges {fitted.edges_[0].dtype}, rebuilt edges "
        f"{rebuilt.edges_[0].dtype}, same grid hash: "
        f"{environment_grid_fingerprint(fitted)['sha256'] == environment_grid_fingerprint(rebuilt)['sha256']}"
    )


# Observed (main at 23369aa3, 2026-11-19, macOS arm64, NumPy 2.4.1):
#
# === float64 control: position dtype float64 ===
# fitted edges dtype:   float64 / fitted centers dtype: float64
# loaded edges dtype:   float64 / loaded centers dtype: float64
# centers array_equal:  True | max abs difference: 0.0
# loaded.predict OK; max abs posterior difference: 0.0
# === float32 position: position dtype float32 ===
# fitted edges dtype:   float32 / fitted centers dtype: float32
# loaded edges dtype:   float64 / loaded centers dtype: float64
# centers array_equal:  False | max abs difference: 9.5367431640625e-07
# loaded.predict RAISED: ValidationError
#    Encoding model was fit on a different environment grid; its per-bin
#    occupancy and rates no longer match the environment's bins.
#    Expected: the fit-time grid: shape (15,), 15 interior bins
#    Got: the current grid: shape (15,), 15 interior bins, with different bin
#    positions, sizes or interior mask
# === float32 position, NonLocalSortedSpikesDetector === the same ValidationError
#
# === Environment level: fitted grid vs. the grid a load rebuilds ===
# 1-D float64: fitted edges float64, rebuilt edges float64, same grid hash: True
# 1-D float32: fitted edges float32, rebuilt edges float64, same grid hash: False
# 1-D float32, position_range: fitted edges float64, rebuilt edges float64, same grid hash: True
# 1-D int64: fitted edges float64, rebuilt edges float64, same grid hash: True
# 2-D float32: fitted edges float32, rebuilt edges float64, same grid hash: False
