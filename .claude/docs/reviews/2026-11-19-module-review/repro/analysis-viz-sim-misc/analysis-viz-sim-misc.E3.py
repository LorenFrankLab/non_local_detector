"""analysis-viz-sim-misc.E3 (supporting check; the finding itself is settled by reading the tests)

Claim: no test checks the arrays the figurl views send to sortingview
(`figurl_2D.process_decoded_data`, `figurl_1D.create_1D_decode_view` and
their helpers); the reviewer names three ways they could be wrong unnoticed:
swapped x/y in the linearization, an off-by-one in the frame bounds, and a
failure on the extra empty slice that `while frames_done <= total_frame_count`
runs when n_time is a multiple of 100,000.

Check: load both modules against a stub sortingview (as
tests/visualization/test_figurl_2D_overflow_guard.py does) and compare their
output today with an independent reference built with np.nonzero on the
uint8 array. This shows the encodings are right at 23369aa3, so a test built
from this script would pass now and guard them.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3, sortingview not installed):
    2-D, 7 frames on a 4 x 3 grid (x_count=4, y_count=3):
      values match reference: True (n=18); locations match: True; frameBounds match: True
      xmin/binWidth/xcount = 10.0 / 2.0 / 4 ; ymin/binHeight/ycount = -3.0 / 5.0 / 3
    2-D, exactly 100,000 frames on a 2 x 2 grid (the loop runs a second, empty slice):
      values match reference: True (n=100000); locations match: True; frameBounds match: True
    1-D, 6 frames x 5 position bins:
      values match: True (n=10); positions match: True; frame_bounds match: True
      sampling_frequency=500.0000000000107 start_time_sec=3.0
    PASS (encodings agree with the reference; no test in tests/ asserts any of this)
"""

import importlib.util
import sys
import types

import numpy as np
import xarray as xr

import non_local_detector

print("non_local_detector.__file__ =", non_local_detector.__file__)


class _Recorder:
    """Stands in for a sortingview view class: keeps the keyword arguments."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def load_with_stub_sortingview(module_name: str):
    sortingview = types.ModuleType("sortingview")
    views = types.ModuleType("sortingview.views")
    franklab = types.ModuleType("sortingview.views.franklab")
    franklab.TrackPositionAnimationV1 = type("TrackPositionAnimationV1", (_Recorder,), {})
    franklab.DecodedLinearPositionData = type(
        "DecodedLinearPositionData", (_Recorder,), {}
    )
    franklab.DecodedPositionData = type("DecodedPositionData", (_Recorder,), {})
    sortingview.views = views
    views.franklab = franklab
    sys.modules["sortingview"] = sortingview
    sys.modules["sortingview.views"] = views
    sys.modules["sortingview.views.franklab"] = franklab
    spec = importlib.util.find_spec(module_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


figurl_2D = load_with_stub_sortingview("non_local_detector.visualization.figurl_2D")
figurl_1D = load_with_stub_sortingview("non_local_detector.visualization.figurl_1D")
ok = True


def reference_2d(posterior: xr.DataArray):
    """Independent encoding: frame by frame, bins in (y, x) order."""
    array = posterior.transpose("time", "y_position", "x_position").values
    discrete = (array * 255).astype(np.uint8)
    t, iy, ix = np.nonzero(discrete)
    x_count = posterior.sizes["x_position"]
    return (
        discrete[t, iy, ix],
        (x_count * iy + ix).astype(np.uint16),
        np.bincount(t, minlength=array.shape[0]).astype(np.uint8),
    )


def compare_2d(posterior: xr.DataArray) -> bool:
    out = figurl_2D.process_decoded_data(posterior)
    values, locations, bounds = reference_2d(posterior)
    same_values = np.array_equal(out["values"], values)
    same_locations = np.array_equal(out["locations"], locations)
    same_bounds = np.array_equal(out["frameBounds"], bounds)
    print(
        f"  values match reference: {same_values} (n={values.size}); locations "
        f"match: {same_locations}; frameBounds match: {same_bounds}"
    )
    return out, same_values and same_locations and same_bounds


# --- 2-D, small, asymmetric grid so that a swapped x/y would show -----------
rng = np.random.default_rng(0)
n_time, n_x, n_y = 7, 4, 3
probs = np.zeros((n_time, n_x, n_y))
for t in range(n_time):
    n_bins = rng.integers(0, 6)  # some frames have no mass at all
    chosen = rng.choice(n_x * n_y, size=n_bins, replace=False)
    probs[t].flat[chosen] = rng.dirichlet(np.ones(n_bins)) if n_bins else []
posterior = xr.DataArray(
    probs,
    dims=["time", "x_position", "y_position"],
    coords={
        "time": 3.0 + np.arange(n_time) / 500.0,
        "x_position": 10.0 + 2.0 * np.arange(n_x),
        "y_position": -3.0 + 5.0 * np.arange(n_y),
    },
)
print(f"2-D, {n_time} frames on a {n_x} x {n_y} grid (x_count={n_x}, y_count={n_y}):")
out, same = compare_2d(posterior)
ok &= same
print(
    f"  xmin/binWidth/xcount = {out['xmin']} / {out['binWidth']} / {out['xcount']} ; "
    f"ymin/binHeight/ycount = {out['ymin']} / {out['binHeight']} / {out['ycount']}"
)

# --- 2-D, n_time an exact multiple of the 100,000-frame chunk ---------------
n_time = 100_000
probs = np.zeros((n_time, 2, 2))
probs.reshape(n_time, 4)[np.arange(n_time), rng.integers(0, 4, n_time)] = 1.0
posterior_long = xr.DataArray(
    probs,
    dims=["time", "x_position", "y_position"],
    coords={
        "time": np.arange(n_time) / 500.0,
        "x_position": [0.0, 1.0],
        "y_position": [0.0, 1.0],
    },
)
print(
    "2-D, exactly 100,000 frames on a 2 x 2 grid (the loop runs a second, empty slice):"
)
try:
    _, same = compare_2d(posterior_long)
    ok &= same
except Exception as e:
    print(f"  {type(e).__name__}: {e}")
    ok = False

# --- 1-D ---------------------------------------------------------------------
n_time, n_position = 6, 5
probs = np.zeros((n_time, n_position))
for t in range(n_time):
    n_bins = rng.integers(0, 4)
    chosen = rng.choice(n_position, size=n_bins, replace=False)
    probs[t, chosen] = rng.dirichlet(np.ones(n_bins)) if n_bins else []
position = np.array([1.0, 3.0, 5.0, 20.0, 22.0])  # a gap between two arms
posterior_1d = xr.DataArray(
    probs,
    dims=["time", "position"],
    coords={"time": 3.0 + np.arange(n_time) / 500.0, "position": position},
)
view = figurl_1D.create_1D_decode_view(posterior_1d)
discrete = (probs * 255).astype(np.uint8)
t, ip = np.nonzero(discrete)
same_values = np.array_equal(view.kwargs["values"], discrete[t, ip])
same_positions = np.array_equal(view.kwargs["positions"], ip.astype(np.uint16))
same_bounds = np.array_equal(
    view.kwargs["frame_bounds"], np.bincount(t, minlength=n_time).astype(np.uint8)
)
print(f"1-D, {n_time} frames x {n_position} position bins:")
print(
    f"  values match: {same_values} (n={t.size}); positions match: {same_positions}; "
    f"frame_bounds match: {same_bounds}"
)
print(
    f"  sampling_frequency={view.kwargs['sampling_frequency']} "
    f"start_time_sec={view.kwargs['start_time_sec']}"
)
ok &= same_values and same_positions and same_bounds

if not ok:
    print("FAIL: an encoding differs from the reference")
    sys.exit(1)
print("PASS (encodings agree with the reference; no test in tests/ asserts any of this)")
