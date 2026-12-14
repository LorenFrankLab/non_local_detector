"""analysis-viz-sim-misc.B3

Claim: `make_single_environment_movie` cuts the firing-rate window with
`multiunit_firing_rate.iloc[time_slice.start - 250 : time_slice.stop + 250]`.
For `time_slice.start < 250` the start is negative and counts from the end of
`position_info`, so the rate array is empty or holds the last rows.
`time_slice.start is None` raises TypeError. Nothing checks that `results`
and `position_info` have the same rows.

Check: replace `create_parallel_video` to capture `frame_data` (as
tests/visualization/test_movie_parallel_chunk.py does), then render one frame
with the real `_render_single_env_frame`.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    control  n_rows=5000 slice(250, 750): rate.size=1000 (expected 1000), window of frame 0 matches rows 0..500: True, line drawn: True
    case a   n_rows=5000 slice(0, 500):   rate.size=0 (expected 750)
             render frame 0 -> ValueError: zero-size array to reduction operation maximum which has no identity
    case b   n_rows=1200 slice(0, 1000):  rate.size=250 (expected 1200), rows taken 950..1199: True
             render frame 0 -> no error, firing-rate line has 0 points, ylim top = max of rows 950..1199: True
             (the IndexError of the window lookup is swallowed, so the panel is empty)
    case c   n_rows=5000 slice(100, 600): rate.size=0 (expected 850)
    case d   slice(None, 500) -> TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'
    case e   results 500 rows at 500 Hz, position_info 1000 rows at 1000 Hz, slice(250, 500):
             no error; frame 0 is result time 0.500 s drawn with the position sampled at 0.250 s
    FAIL   (exit code 1)
"""

import sys
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

import non_local_detector
from non_local_detector.visualization import movie
from non_local_detector.visualization.static import get_multiunit_firing_rate

print("non_local_detector.__file__ =", non_local_detector.__file__)

FS = 500.0
captured: dict = {}


def capture(**kwargs):
    captured.clear()
    captured.update(kwargs["frame_data"])
    return kwargs["output_path"]


movie.create_parallel_video = capture


def make_inputs(n_results: int, n_position: int, position_fs: float = FS):
    rng = np.random.default_rng(0)
    rows = [("Local", np.nan, np.nan)] + [
        ("NL", x, y) for x in np.arange(3.0) for y in np.arange(2.0)
    ]
    index = pd.MultiIndex.from_tuples(rows, names=["state", "x_position", "y_position"])
    values = rng.random((n_results, len(rows)))
    values /= values.sum(axis=1, keepdims=True)
    time = np.arange(n_results) / FS
    results = xr.Dataset(
        {
            "acausal_posterior": xr.DataArray(
                values,
                dims=["time", "state_bins"],
                coords={"time": time, "state_bins": index},
            )
        }
    )
    classifier = SimpleNamespace(
        environments_=[SimpleNamespace(is_track_interior_=np.ones((3, 2), dtype=bool))]
    )
    position_time = np.arange(n_position) / position_fs
    position_info = pd.DataFrame(
        {
            # x position encodes the sample time, so pairing is visible
            "head_position_x": position_time,
            "head_position_y": np.zeros(n_position),
            "head_orientation": np.zeros(n_position),
        },
        index=pd.Index(position_time, name="time"),
    )
    duration = n_position / position_fs
    spike_times = [np.sort(rng.uniform(0, duration, int(20 * duration)))] * 4
    return classifier, results, position_info, spike_times


def run(n_rows: int, time_slice: slice) -> dict:
    classifier, results, position_info, spike_times = make_inputs(n_rows, n_rows)
    movie.make_single_environment_movie(
        time_slice, classifier, results, position_info, spike_times
    )
    full = np.asarray(
        get_multiunit_firing_rate(spike_times, position_info.index.to_numpy())
    ).squeeze()
    return {"data": dict(captured), "full": full}


def render(data: dict, frame_idx: int = 0) -> tuple[str, int, float]:
    fig, axes = movie._setup_single_env_figure()
    try:
        movie._render_single_env_frame(fig, axes, frame_idx, data)
        outcome = "no error"
    except Exception as e:
        outcome = f"{type(e).__name__}: {e}"
    n_points = len(axes["multiunit_line"].get_xdata())
    top = axes["ax1"].get_ylim()[1]
    plt.close(fig)
    return outcome, n_points, top


failed = False

# control: start >= 250
out = run(5000, slice(250, 750))
rate, full = out["data"]["rate"], out["full"]
outcome, n_points, _ = render(out["data"])
window = rate[0 + 250 + out["data"]["window_ind"]]
print(
    f"control  n_rows=5000 slice(250, 750): rate.size={rate.size} (expected 1000), "
    f"window of frame 0 matches rows 0..500: {np.array_equal(window, full[0:501])}, "
    f"line drawn: {n_points == 501}"
)

# case a: start = 0, long table -> empty
out = run(5000, slice(0, 500))
rate = out["data"]["rate"]
print(f"case a   n_rows=5000 slice(0, 500):   rate.size={rate.size} (expected 750)")
outcome, n_points, _ = render(out["data"])
print(f"         render frame 0 -> {outcome}")
failed |= rate.size == 0

# case b: start = 0, short table -> last rows
out = run(1200, slice(0, 1000))
rate, full = out["data"]["rate"], out["full"]
is_tail = np.array_equal(rate, full[950:1200])
outcome, n_points, top = render(out["data"])
print(
    f"case b   n_rows=1200 slice(0, 1000):  rate.size={rate.size} (expected 1200), "
    f"rows taken 950..1199: {is_tail}"
)
print(
    f"         render frame 0 -> {outcome}, firing-rate line has {n_points} points, "
    f"ylim top = max of rows 950..1199: {np.isclose(top, full[950:1200].max())}"
)
failed |= is_tail

# case c: 0 < start < 250
out = run(5000, slice(100, 600))
print(
    f"case c   n_rows=5000 slice(100, 600): rate.size={out['data']['rate'].size} "
    "(expected 850)"
)
failed |= out["data"]["rate"].size == 0

# case d: open start
try:
    run(5000, slice(None, 500))
    print("case d   slice(None, 500) -> no error")
except Exception as e:
    print(f"case d   slice(None, 500) -> {type(e).__name__}: {e}")
    failed = True

# case e: results and position_info on different rows, no error
classifier, results, position_info, spike_times = make_inputs(500, 1000, 1000.0)
try:
    movie.make_single_environment_movie(
        slice(250, 500), classifier, results, position_info, spike_times
    )
    result_time = float(results.time.values[250])
    paired_position_time = float(captured["position"][0, 0])
    print(
        "case e   results 500 rows at 500 Hz, position_info 1000 rows at 1000 Hz, "
        "slice(250, 500):"
    )
    print(
        f"         no error; frame 0 is result time {result_time:.3f} s drawn with "
        f"the position sampled at {paired_position_time:.3f} s"
    )
    failed |= not np.isclose(result_time, paired_position_time)
except Exception as e:
    print(f"case e   -> {type(e).__name__}: {e}")

if failed:
    print("FAIL")
    sys.exit(1)
print("PASS")
