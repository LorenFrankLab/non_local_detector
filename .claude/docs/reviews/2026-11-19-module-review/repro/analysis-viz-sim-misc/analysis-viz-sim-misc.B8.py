"""analysis-viz-sim-misc.B8

Claim: `simulate_position_with_pauses` and `simulate_linear_distance_with_pauses`
compute the pause length as `int(pause * sampling_frequency)` with defaults
`pause=0.5`, `sampling_frequency=1`, which is 0. Called with only `time` and
`track_height` they return the unpaused trajectory. `sampling_frequency`
repeats what `time` already states, and a mismatch changes the pause length.

Check: 60 s at 500 Hz, 180 cm track. Count the samples at the track end.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    simulate_position_with_pauses
      defaults: identical to simulate_position: True; longest run at 180: 1 samples (0.002 s; documented pause 0.5 s)
      sampling_frequency=500: longest run at 180: 250 samples (0.500 s)
      sampling_frequency=250 (time is 500 Hz): longest run at 180: 125 samples (0.250 s)
    simulate_linear_distance_with_pauses (track 170, period 10 s)
      defaults: identical to the unpaused sinusoid: True; longest run at 170: 1 samples
      sampling_frequency=500: longest run at 170: 251 samples (0.502 s)
    FAIL: the default call inserts no pause   (exit code 1)
"""

import sys

import numpy as np

import non_local_detector
from non_local_detector.simulate.simulate import (
    simulate_position,
    simulate_position_with_pauses,
)
from non_local_detector.simulate.sorted_spikes_simulation import (
    _simulate_sinusoidal_position_by_period,
    simulate_linear_distance_with_pauses,
)

print("non_local_detector.__file__ =", non_local_detector.__file__)

FS = 500


def longest_run(position: np.ndarray, value: float) -> int:
    at_end = np.concatenate(([False], position == value, [False]))
    change = np.flatnonzero(np.diff(at_end.astype(int)))
    return int(np.max(change[1::2] - change[::2])) if change.size else 0


time = np.arange(0, 60, 1 / FS)

print("simulate_position_with_pauses")
unpaused = simulate_position(time, 180.0)
default = simulate_position_with_pauses(time, 180.0)
same = np.array_equal(default, unpaused)
run = longest_run(default, 180.0)
print(
    f"  defaults: identical to simulate_position: {same}; longest run at 180: "
    f"{run} samples ({run / FS:.3f} s; documented pause 0.5 s)"
)
for fs in (500, 250):
    paused = simulate_position_with_pauses(time, 180.0, sampling_frequency=fs)
    run = longest_run(paused, 180.0)
    note = "" if fs == FS else " (time is 500 Hz)"
    print(
        f"  sampling_frequency={fs}{note}: longest run at 180: {run} samples "
        f"({run / FS:.3f} s)"
    )

print("simulate_linear_distance_with_pauses (track 170, period 10 s)")
unpaused_linear = _simulate_sinusoidal_position_by_period(time, 170.0, 10.0)
default_linear = simulate_linear_distance_with_pauses(time, 170.0)
same_linear = np.array_equal(default_linear, unpaused_linear)
print(
    f"  defaults: identical to the unpaused sinusoid: {same_linear}; longest run "
    f"at 170: {longest_run(default_linear, 170.0)} samples"
)
paused_linear = simulate_linear_distance_with_pauses(time, 170.0, sampling_frequency=FS)
run = longest_run(paused_linear, 170.0)
print(f"  sampling_frequency=500: longest run at 170: {run} samples ({run / FS:.3f} s)")

if same or same_linear:
    print("FAIL: the default call inserts no pause")
    sys.exit(1)
print("PASS")
