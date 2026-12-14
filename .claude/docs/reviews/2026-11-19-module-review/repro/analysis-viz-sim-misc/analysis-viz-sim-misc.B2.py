"""analysis-viz-sim-misc.B2 (also settles the behaviour half of analysis-viz-sim-misc.E4)

Claim: `make_simulated_data` finds the pauses with
`np.isclose(linear_distance, track_height, atol=1e-5)` on a trajectory that
carries N(0, 1e-4) noise. The tolerance band (1e-5 + 1e-5 * 170 = 1.71e-3)
ends about 15 samples from each pause, where the noise can flip one sample,
adding a spurious two-transition "pause". `reshape(-1, 2)` still works, so
`event_times` gets an extra row and later events move to the wrong pause.

Check: pure NumPy, no detector. For seeds 0..199 count the rows of
`event_times` (5 expected: one per 3 s pause) and compare each event start
with the true pauses, read from the noise-free trajectory with an exact
`== track_height` test.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    true pauses [s]: 5.0-8.0007, 18.0-21.0007, 31.0-34.0007, 44.0-47.0007, 57.0-60.0007
    np.isclose band: 1.710e-03; noise sd 1e-4
      14 samples before the pause: 1.462e-03 below the track end
      15 samples before the pause: 1.678e-03 below the track end
      16 samples before the pause: 1.909e-03 below the track end
    event_times rows over seeds 0..199: {5: 171, 6: 29}     (14.5% of seeds)
    seeds without exactly 5 rows: [7, 9, 18, 35, 41, 44, 48, 50, 53, 56, 73, 78,
        82, 99, 100, 102, 106, 110, 111, 124, 143, 152, 160, 162, 174, 183, 192,
        194, 199]
    seeds used by the test suite (0, 1, 42): [5, 5, 5]
    seed 0 (correct): five rows, starting at 6.5007, 19.5000, 32.5000, 45.5000, 58.5007
    seed 7: fragmented at 19.5000 (len 0.0393) and continuous inbound at 19.5013
        (len 0.2727) overlap, so the inbound event overwrites all but the first
        two samples of the fragmented one; the no-spike event moves to 32.5 and
        there is a sixth row at 58.5007.
    seed 9: the no-spike event is at 35.5203-36.0203, where the animal is
        running (position 134.08 at its start); six rows.
    FAIL: some seeds return a wrong event layout   (exit code 1)
"""

import sys

import numpy as np

import non_local_detector
from non_local_detector.simulate.sorted_spikes_simulation import (
    SAMPLING_FREQUENCY,
    TRACK_HEIGHT,
    make_simulated_data,
    simulate_linear_distance_with_pauses,
    simulate_time,
)

print("non_local_detector.__file__ =", non_local_detector.__file__)

N_SEEDS = 200

# True pauses, from the noise-free trajectory.
time = simulate_time(SAMPLING_FREQUENCY * 65, SAMPLING_FREQUENCY)
clean = simulate_linear_distance_with_pauses(
    time, TRACK_HEIGHT, sampling_frequency=SAMPLING_FREQUENCY, pause=3
)
at_end = clean == TRACK_HEIGHT
change = np.flatnonzero(np.diff(at_end.astype(int))) + 1
true_pauses = time[change.reshape(-1, 2)]
print("true pauses [s] (noise-free, exact):")
print(np.round(true_pauses, 4))
print("true pause lengths [s]:", np.round(np.diff(true_pauses, axis=1).squeeze(), 4))

# How far below the track end the samples next to a pause sit, against the
# np.isclose band.
first_pause_start = change[0]
band = 1e-5 + 1e-5 * TRACK_HEIGHT
print(f"np.isclose band: {band:.3e}; noise sd 1e-4")
for k in (13, 14, 15, 16, 17):
    gap = TRACK_HEIGHT - clean[first_pause_start - k]
    print(f"  {k} samples before the pause: {gap:.3e} below the track end")


def in_true_pause(t: float) -> bool:
    return bool(np.any((t >= true_pauses[:, 0]) & (t <= true_pauses[:, 1])))


n_rows = {}
bad = []
for seed in range(N_SEEDS):
    try:
        out = make_simulated_data(seed=seed)
    except Exception as e:
        n_rows[seed] = f"{type(e).__name__}: {e}"
        bad.append(seed)
        continue
    event_times, is_event = out[4], out[6]
    n_rows[seed] = event_times.shape[0]
    if event_times.shape[0] != 5:
        bad.append(seed)

counts: dict = {}
for value in n_rows.values():
    counts[value] = counts.get(value, 0) + 1
print(f"event_times rows over seeds 0..{N_SEEDS - 1}: {counts}")
print(f"seeds without exactly 5 rows ({len(bad)} of {N_SEEDS}): {bad}")
print("seeds used by the test suite (0, 1, 42):", [n_rows[s] for s in (0, 1, 42)])

for seed in [0, *bad[:2]]:
    if isinstance(n_rows[seed], str):
        print(f"seed {seed}: {n_rows[seed]}")
        continue
    out = make_simulated_data(seed=seed)
    linear_distance, time_, event_times = out[1], out[3], out[4]
    print(f"seed {seed}: event_times =")
    names = ["cont. outbound", "fragmented", "cont. inbound", "no-spike", "local"]
    for i, (start, end) in enumerate(event_times):
        label = names[i] if i < len(names) else "(extra)"
        print(
            f"   row {i} {label:<14} start {start:8.4f} end {end:8.4f} "
            f"len {end - start:7.4f}  start inside a true pause: {in_true_pause(start)}"
            f"  position at start {np.interp(start, time_, linear_distance):7.2f}"
        )

if bad:
    print("FAIL: some seeds return a wrong event layout")
    sys.exit(1)
print("PASS")
