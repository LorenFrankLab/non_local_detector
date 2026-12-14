"""models-detectors.B7 -- initialize_environments does not go through fit's input step.

Claim: initialize_environments passes position and environment_labels straight
to _fit_environments. Inputs that fit coerces (1-D position, a list) or rejects
with a clear error (inf rows) fail with bare numpy errors or pass unchecked.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B7.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import Environment, SortedSpikesDecoder

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")

time = np.arange(1_000) / 500.0
position_1d = 50 + 40 * np.sin(time * 3)
rng = np.random.default_rng(0)
spike_times = [np.sort(rng.uniform(0, time[-1], 200)) for _ in range(3)]

with_inf = position_1d[:, None].copy()
with_inf[10] = np.inf
with_nan = position_1d[:, None].copy()
with_nan[10] = np.nan

cases = {
    "2-D array (n_time, 1)": position_1d[:, None],
    "1-D array (n_time,)": position_1d,
    "list of floats": position_1d.tolist(),
    "one row of inf": with_inf,
    "one row of NaN": with_nan,
}


def make():
    return SortedSpikesDecoder(
        environments=Environment(place_bin_size=5.0),
        sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
    )


def attempt(call):
    try:
        detector = call()
        env = detector.environments_[0]
        return f"ok ({int(env.is_track_interior_.sum())} interior bins)"
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        return f"raises {type(error).__name__}: {str(error).splitlines()[0][:100]}"


for label, position in cases.items():
    print(f"\n{label}")

    def init(position=position):
        detector = make()
        detector.initialize_environments(position)
        return detector

    print("  initialize_environments:", attempt(init))
    print("  fit:                    ", attempt(lambda position=position: make().fit(time, position, spike_times)))

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# 2-D array (n_time, 1)
#   initialize_environments: ok (16 interior bins)
#   fit:                     ok (16 interior bins)
# 1-D array (n_time,)
#   initialize_environments: raises AxisError: axis 1 is out of bounds for array of dimension 1
#   fit:                     ok (16 interior bins)
# list of floats
#   initialize_environments: raises AttributeError: 'list' object has no attribute 'shape'
#   fit:                     ok (16 interior bins)
# one row of inf
#   initialize_environments: ok (16 interior bins)
#   fit:                     raises DataError: Found non-finite values in position (data: position)
# one row of NaN
#   initialize_environments: ok (16 interior bins)
#   fit:                     ok (16 interior bins)
#
# A fixed initialize_environments gives the same outcome as fit on each row.
