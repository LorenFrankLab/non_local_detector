"""Reviewers' additional one-line items for analysis-viz-sim-misc that are cheap to run.

Each block states the item, an independent expectation and what was observed.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    1. get_multiunit_firing_rate at the ends of a constant-rate recording
      true rate 2000 Hz; middle 2000.0, first 1053.2 (52.7%), last 1053.2 (52.7%); within 1% of 2000 from row 17
    2. get_map_speed next to a row with no position mass (true speed 1000 cm/s)
      rows 4..8 (row 6 has no mass), no smoothing: [1000. 1500.   nan  500. 1000.]
      rows 4..8, default smoothing:               [1106.9 1115.2    nan  884.8  892.9]
    3. make_simulated_data(n_neurons=1)
      n_neurons=1: ValueError: cannot convert float NaN to integer
      n_neurons=2: no error -> 2
    4. simulate_multiunit_with_place_fields(n_mark_dims=1)
      n_mark_dims=1: ValueError: shape mismatch: value array of shape (11,) could not be broadcast to indexing result of shape (11,1)
      n_mark_dims=2: no error -> (2000, 2)
    5. ensure_probability_distribution, documented tolerance 1e-6
      sum = 1 + 5e-07: no error
      sum = 1 + 5e-06: no error
      sum = 1 + 1e-05: no error
      sum = 1 + 1.2e-05: ValidationError: p must be a valid probability distribution
    6. simulate_neuron_with_place_field with one NaN position
      NaN position: ValueError: lam value too large
    7. make_hover_continuous_hover_replay at two sampling rates
      sampling_frequency=1000: 197 samples, duration 0.1970 s
      sampling_frequency=2000: 197 samples, duration 0.0985 s
    8. np.asarray(None, dtype=np.float32), as figurl_2D does with speed=None
      -> array(nan, dtype=float32), shape ()
    9. align_tracking_to_results(valid_position_intervals=None)
      ValidationError: valid_position_intervals must be ordered, non-overlapping [start, stop] intervals
      missing column: ValidationError: Declare existing position, categorical, and circular columns
    10. sign of get_ahead_behind_distance2D on a grid graph vs the true direction
      35 of 400 random pairs have the wrong sign (31 of 336 pairs more than 20 cm apart)
      heading's angle from perpendicular to the true direction among the wrong ones: median 12.8 deg, max 61.6 deg (max 35.9 deg for pairs more than 20 cm apart)
"""

import warnings

import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr

import non_local_detector
from non_local_detector._validation import ensure_probability_distribution
from non_local_detector.analysis import align_tracking_to_results
from non_local_detector.analysis.distance1D import get_map_speed
from non_local_detector.analysis.distance2D import get_ahead_behind_distance2D
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.simulate import (
    simulate_multiunit_with_place_fields,
    simulate_neuron_with_place_field,
)
from non_local_detector.simulate.clusterless_simulation import (
    make_hover_continuous_hover_replay,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data
from non_local_detector.visualization.static import get_multiunit_firing_rate

print("non_local_detector.__file__ =", non_local_detector.__file__)


def attempt(label: str, function) -> None:
    try:
        result = function()
        print(f"  {label}: no error{'' if result is None else f' -> {result}'}")
    except Exception as e:
        print(f"  {label}: {type(e).__name__}: {str(e).splitlines()[0][:150]}")


# 1. static.py:84 -- the multiunit rate is smoothed with zero padding.
#    Expectation: 4 units with one spike in every 2 ms row is 2000 Hz at every row.
print("1. get_multiunit_firing_rate at the ends of a constant-rate recording")
time = np.arange(2000) / 500.0
rate = get_multiunit_firing_rate([time.copy() for _ in range(4)], time)
rate = np.asarray(rate).squeeze()
print(
    f"  true rate 2000 Hz; middle {rate[1000]:.1f}, first {rate[0]:.1f} "
    f"({rate[0] / 2000:.1%}), last {rate[-1]:.1f} ({rate[-1] / 2000:.1%}); "
    f"within 1% of 2000 from row {int(np.argmax(rate > 1980))}"
)

# 2. distance1D.py:50-51 and 595-600 -- a no-mass row borrows the next row's bin.
#    Expectation: a MAP moving one 2 cm bin per 2 ms row has speed 1000 cm/s at
#    every row that has a position.
print("2. get_map_speed next to a row with no position mass (true speed 1000 cm/s)")
n_time, n_bins = 12, 20
graph = nx.path_graph(n_bins)
nx.set_edge_attributes(graph, 2.0, "distance")
posterior = np.zeros((n_time, n_bins))
posterior[np.arange(n_time), np.arange(n_time)] = 1.0
posterior[6] = 0.0
speed = get_map_speed(
    posterior, graph, np.arange(n_bins), sampling_frequency=500.0, smooth_sigma=1e-6
)
print(f"  rows 4..8 (row 6 has no mass), no smoothing: {np.round(speed[4:9], 1)}")
speed = get_map_speed(posterior, graph, np.arange(n_bins), sampling_frequency=500.0)
print(f"  rows 4..8, default smoothing:               {np.round(speed[4:9], 1)}")

# 3. sorted_spikes_simulation.py:616 -- one neuron.
print("3. make_simulated_data(n_neurons=1)")
attempt("n_neurons=1", lambda: len(make_simulated_data(n_neurons=1)[2]))
attempt("n_neurons=2", lambda: len(make_simulated_data(n_neurons=2)[2]))

# 4. simulate.py:194-196 -- one mark dimension.
print("4. simulate_multiunit_with_place_fields(n_mark_dims=1)")
position = np.linspace(0, 100, 2000)[:, None]
place_means = np.array([[25.0], [75.0]])
attempt(
    "n_mark_dims=1",
    lambda: simulate_multiunit_with_place_fields(
        place_means, position, n_mark_dims=1, seed=0
    ).shape,
)
attempt(
    "n_mark_dims=2",
    lambda: simulate_multiunit_with_place_fields(
        place_means, position, n_mark_dims=2, seed=0
    ).shape,
)

# 5. _validation.py:55 -- documented tolerance 1e-6.
print("5. ensure_probability_distribution, documented tolerance 1e-6")
for excess in (5e-7, 5e-6, 1.0e-5, 1.2e-5):
    attempt(
        f"sum = 1 + {excess:g}",
        lambda excess=excess: ensure_probability_distribution(
            np.array([0.5, 0.5 + excess]), "p"
        ),
    )

# 6. _common.py:147 -- NaN position.
print("6. simulate_neuron_with_place_field with one NaN position")
position_nan = np.linspace(0, 100, 500)[:, None].copy()
position_nan[10] = np.nan
attempt(
    "NaN position",
    lambda: simulate_neuron_with_place_field(
        [50.0], position_nan, rng=np.random.default_rng(0)
    ).shape,
)

# 7. clusterless_simulation.py:532-548 -- sampling_frequency not passed on.
#    Expectation: the continuous segment crosses the track at the same speed
#    whatever the sampling rate, so twice the rate gives twice the samples.
print("7. make_hover_continuous_hover_replay at two sampling rates")
means = np.arange(0, 200, 10)
for fs in (1000, 2000):
    replay_time, multiunits = make_hover_continuous_hover_replay(
        sampling_frequency=fs, place_field_means=means
    )
    print(
        f"  sampling_frequency={fs}: {replay_time.size} samples, "
        f"duration {replay_time[-1] + 1 / fs:.4f} s"
    )

# 8. figurl_2D.py:659 -- speed=None.
print("8. np.asarray(None, dtype=np.float32), as figurl_2D does with speed=None")
value = np.asarray(None, dtype=np.float32)
print(f"  -> {value!r}, shape {value.shape}")

# 9. time_alignment.py:29 -- valid_position_intervals annotated `ArrayLike | None`.
print("9. align_tracking_to_results(valid_position_intervals=None)")
result_time = np.arange(5) / 500.0 + 0.001
results = xr.Dataset(
    coords={
        "time": result_time,
        "time_bin_start": ("time", result_time - 0.001),
        "time_bin_end": ("time", result_time + 0.001),
    }
)
tracking = pd.DataFrame({"x": np.arange(20.0)}, index=np.arange(20) / 1000.0)
try:
    align_tracking_to_results(
        tracking, results, position_columns=["x"], valid_position_intervals=None
    )
    print("  no error")
except ValidationError as e:
    print(f"  ValidationError: {str(e).splitlines()[0]}")
attempt(
    "missing column",
    lambda: align_tracking_to_results(
        tracking,
        results,
        position_columns=["y"],
        valid_position_intervals=[[0.0, 1.0]],
    ),
)

# 10. distance2D.py:204-237 -- the sign comes from the first step of a grid path.
#     Expectation in an open arena: the sign of cos(heading - direction to the MAP).
print("10. sign of get_ahead_behind_distance2D on a grid graph vs the true direction")
rng = np.random.default_rng(0)
arena = rng.uniform(0, 100, (20000, 2))
env = Environment(place_bin_size=5.0).fit_place_grid(arena, infer_track_interior=False)
n = 400
head = rng.uniform(10, 90, (n, 2))
decoded = rng.uniform(10, 90, (n, 2))
heading = rng.uniform(-np.pi, np.pi, n)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    signed = get_ahead_behind_distance2D(
        head, heading, decoded, env.track_graphDD, env.edges_, precomputed_distance=True
    )
true_direction = np.arctan2(decoded[:, 1] - head[:, 1], decoded[:, 0] - head[:, 0])
true_cosine = np.cos(heading - true_direction)
wrong = np.sign(signed) != np.sign(true_cosine)
separation = np.linalg.norm(decoded - head, axis=1)
far = separation > 20.0
off_perpendicular = np.degrees(np.arcsin(np.abs(true_cosine)))
print(
    f"  {int(wrong.sum())} of {n} random pairs have the wrong sign "
    f"({int((wrong & far).sum())} of {int(far.sum())} pairs more than 20 cm apart)"
)
print(
    "  heading's angle from perpendicular to the true direction among the wrong "
    f"ones: median {np.median(off_perpendicular[wrong]):.1f} deg, max "
    f"{off_perpendicular[wrong].max():.1f} deg (max {off_perpendicular[wrong & far].max():.1f} "
    "deg for pairs more than 20 cm apart)"
)
