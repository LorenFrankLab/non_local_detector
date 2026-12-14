"""Tests for ``figurl_2D``'s uint16 grid-capacity precondition check.

``figurl_2D`` stores linearized 2D position bin indices as ``uint16`` to match
the downstream sortingview ``DecodedPositionData`` schema. The linearization
maps an ``x_count`` x ``y_count`` grid onto indices ``0 .. x_count*y_count - 1``,
so the *largest index that must be stored* is ``n_position_bins - 1`` — not
``n_position_bins``. A grid larger than that silently wrapped, mapping multiple
true bins onto the same display bin. ``validate_grid_within_uint16`` raises a
``ValueError`` at the boundary instead of producing corrupted visualizations.

These unit tests exercise the guard directly so they run without ``sortingview``
(the rest of ``figurl_2D`` is import-guarded behind it). The boundary is checked
against the largest *index* (``n_position_bins - 1`` vs ``uint16`` max), not the
bin count. The wiring test loads ``figurl_2D`` against a stub ``sortingview`` so
the rendering path is exercised without the optional dependency; so do the
tests that compare the sparse encoding with ``np.nonzero`` of the posterior.
"""

import importlib.util
import re
import sys
import types

import numpy as np
import pytest

# validate_grid_within_uint16 lives outside the sortingview try-block, so it is
# importable even when sortingview is not installed.
from non_local_detector.visualization.figurl_2D import (
    _UINT16_MAX,
    validate_grid_within_uint16,
)


@pytest.mark.parametrize(
    ("x_count", "y_count"),
    [
        (255, 257),  # 65535 bins, max index 65534
        (256, 256),  # 65536 bins, max index 65535 — fits exactly (regression case)
        (1, _UINT16_MAX + 1),  # 65536 bins, max index 65535
    ],
)
def test_grid_at_or_below_uint16_index_capacity_passes(x_count, y_count):
    """Grids whose largest linear index fits in uint16 must NOT trip the guard.

    The 256x256 case has 65536 bins (one more than uint16 max) but a maximum
    index of 65535, which fits; a guard on the bin count would reject it.
    """
    assert validate_grid_within_uint16(x_count, y_count) == x_count * y_count


@pytest.mark.parametrize(
    ("x_count", "y_count"),
    [
        (1, _UINT16_MAX + 2),  # 65537 bins, max index 65536 — first true overflow
        (256, 257),  # 65792 bins, max index 65791
        (300, 300),  # 90000 bins
    ],
)
def test_grid_above_uint16_index_capacity_raises(x_count, y_count):
    """Grids whose largest linear index exceeds uint16 must fail loudly."""
    with pytest.raises(ValueError, match="fits in uint16") as excinfo:
        validate_grid_within_uint16(x_count, y_count)

    msg = str(excinfo.value)
    assert str(_UINT16_MAX) in msg
    assert "sortingview" in msg
    # The reported bin count should match the offending grid.
    assert str(x_count * y_count) in msg


def test_error_message_explains_index_vs_count():
    """The error message should report both the bin count and the offending index."""
    with pytest.raises(ValueError, match="fits in uint16") as excinfo:
        validate_grid_within_uint16(300, 300)
    msg = str(excinfo.value)
    assert "90000" in msg  # bin count
    assert re.search(r"index\D+89999", msg)  # max index = 90000 - 1


def _load_figurl_2d_with_stub_sortingview(monkeypatch):
    """Execute a private copy of ``figurl_2D`` against a stub ``sortingview``.

    The copy is not registered in ``sys.modules``, so the real module (whose
    sortingview-dependent functions are absent without the dependency) is left
    untouched for other tests.
    """
    sortingview = types.ModuleType("sortingview")
    views = types.ModuleType("sortingview.views")
    franklab = types.ModuleType("sortingview.views.franklab")
    # Referenced in return annotations, which are evaluated at definition time.
    franklab.TrackPositionAnimationV1 = type("TrackPositionAnimationV1", (), {})
    sortingview.views = views
    views.franklab = franklab
    monkeypatch.setitem(sys.modules, "sortingview", sortingview)
    monkeypatch.setitem(sys.modules, "sortingview.views", views)
    monkeypatch.setitem(sys.modules, "sortingview.views.franklab", franklab)

    spec = importlib.util.find_spec("non_local_detector.visualization.figurl_2D")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_decoded_data_invokes_guard(monkeypatch):
    """``process_decoded_data`` rejects a grid whose indices overflow uint16."""
    import xarray as xr

    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)

    x_count, y_count = 300, 300
    probs = np.full((1, x_count, y_count), 1.0 / (x_count * y_count), dtype=float)
    posterior = xr.DataArray(
        probs,
        dims=["time", "x_position", "y_position"],
        coords={
            "time": np.arange(1, dtype=float),
            "x_position": np.arange(x_count, dtype=float),
            "y_position": np.arange(y_count, dtype=float),
        },
    )
    with pytest.raises(ValueError, match="sortingview"):
        figurl_2D.process_decoded_data(posterior)


def _position_less_results():
    """Results with a position-less Local state holding most of the mass."""
    import pandas as pd
    import xarray as xr

    xs, ys = np.arange(3.0), np.arange(2.0)
    rows = [("Local", np.nan, np.nan)] + [("NL", x, y) for x in xs for y in ys]
    index = pd.MultiIndex.from_tuples(rows, names=["state", "x_position", "y_position"])
    values = np.full((2, len(rows)), 0.02)
    values[:, 0] = 0.9
    posterior = xr.DataArray(
        values,
        dims=["time", "state_bins"],
        coords={"time": [0.0, 0.1], "state_bins": index},
    )
    return xr.Dataset({"acausal_posterior": posterior})


def test_default_posterior_has_no_false_peak_at_last_bin(monkeypatch):
    """The default posterior must not place Local's mass on the last x/y bin."""
    import types as _types

    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    results = _position_less_results()
    captured = {}

    def fake_decode_view(**kwargs):
        captured.update(kwargs)
        msg = "stop after posterior is prepared"
        raise RuntimeError(msg)

    monkeypatch.setattr(figurl_2D, "create_2D_decode_view", fake_decode_view)
    # The grid of the results' 3 x 2 positions.
    env = _types.SimpleNamespace(
        is_track_interior_=np.ones((3, 2), dtype=bool),
        place_bin_centers_=np.zeros((6, 2)),
    )

    with pytest.raises(RuntimeError, match="stop after"):
        figurl_2D.create_interactive_2D_decoding_figurl(
            position_time=np.array([0.0, 0.1]),
            position=np.zeros((2, 2)),
            env=env,
            results=results,
        )

    posterior = captured["posterior"]
    np.testing.assert_allclose(posterior.values, 0.02)


class _View:
    """Stand-in for a sortingview view: accepts any call and chains."""

    def __init__(self, *args, **kwargs):
        pass

    def add_line_series(self, **kwargs):
        self.series.append(kwargs)
        return self

    def url(self, label):
        return "stub-url"


def test_probability_panel_shows_the_one_state_of_a_decoder(monkeypatch):
    """A decoder's ``states`` is a scalar and its probabilities have no
    ``states`` dimension; neither is iterated or selected by name."""
    import types as _types

    from tests.conftest import make_state_bins_results

    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    views = _types.SimpleNamespace(TimeseriesGraph=_View, LayoutItem=_View, Box=_View)
    monkeypatch.setattr(figurl_2D, "vv", views, raising=False)
    monkeypatch.setattr(
        figurl_2D, "create_2D_decode_view", lambda **kwargs: _View(), raising=False
    )
    monkeypatch.setattr(_View, "series", [], raising=False)
    n_time = 10
    results = make_state_bins_results(
        ["Continuous"],
        {
            "x_position": np.array([0.0, 1.0, 0.0, 1.0]),
            "y_position": np.array([0.0, 0.0, 1.0, 1.0]),
        },
        n_time=n_time,
    )
    results["acausal_state_probabilities"] = ("time", np.ones(n_time))
    results = results.assign_coords(states="Continuous")
    env = _types.SimpleNamespace(
        is_track_interior_=np.ones((2, 2), dtype=bool),
        place_bin_centers_=np.zeros((4, 2)),
    )

    figurl_2D.create_interactive_2D_decoding_figurl(
        position_time=np.asarray(results.time),
        position=np.zeros((n_time, 2)),
        env=env,
        results=results,
        spike_times=[np.array([1.0, 4.0])],
        speed=np.zeros(n_time),
    )

    (state,) = [entry for entry in _View.series if entry["name"] == "Continuous"]
    np.testing.assert_array_equal(state["y"], np.ones(n_time))


def _nonzero_encoding(posterior):
    """The sparse encoding from ``np.nonzero`` of the uint8 posterior.

    Frames in time order, bins in (y, x) order within a frame; a bin's
    location is ``x_count * iy + ix``. Returns ``(values, locations,
    frame_bounds)``.
    """
    array = posterior.transpose("time", "y_position", "x_position").values
    discrete = (array * 255).astype(np.uint8)
    frame, iy, ix = np.nonzero(discrete)
    return (
        discrete[frame, iy, ix],
        (posterior.sizes["x_position"] * iy + ix).astype(np.uint16),
        np.bincount(frame, minlength=len(array)).astype(np.uint8),
    )


def _assert_encoding_equals_nonzero(encoded, posterior):
    values, locations, frame_bounds = _nonzero_encoding(posterior)
    np.testing.assert_array_equal(encoded["values"], values)
    np.testing.assert_array_equal(encoded["locations"], locations)
    np.testing.assert_array_equal(encoded["frameBounds"], frame_bounds)


def test_decoded_data_is_the_sparse_encoding_of_the_posterior(monkeypatch):
    """Values, linear locations and per-frame counts on a 4 x 3 grid, some
    frames empty; the grid is not square so swapped x and y would show."""
    import xarray as xr

    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    rng = np.random.default_rng(0)
    n_time, n_x, n_y = 7, 4, 3
    probs = np.zeros((n_time, n_x, n_y))
    for frame in range(n_time):
        n_bins = rng.integers(0, 6)
        chosen = rng.choice(n_x * n_y, size=n_bins, replace=False)
        probs[frame].flat[chosen] = rng.dirichlet(np.ones(n_bins)) if n_bins else []
    posterior = xr.DataArray(
        probs,
        dims=["time", "x_position", "y_position"],
        coords={
            "time": 3.0 + np.arange(n_time) / 500.0,
            "x_position": 10.0 + 2.0 * np.arange(n_x),
            "y_position": -3.0 + 5.0 * np.arange(n_y),
        },
    )

    encoded = figurl_2D.process_decoded_data(posterior)

    _assert_encoding_equals_nonzero(encoded, posterior)
    assert np.count_nonzero(encoded["frameBounds"] == 0) > 0
    assert (encoded["xmin"], encoded["binWidth"], encoded["xcount"]) == (10.0, 2.0, 4)
    assert (encoded["ymin"], encoded["binHeight"], encoded["ycount"]) == (-3.0, 5.0, 3)


def test_decoded_data_spans_an_exact_multiple_of_the_frame_chunk(monkeypatch):
    """100,000 frames, one chunk exactly: the encoding loop also runs on the
    empty slice after it, which must add nothing."""
    import xarray as xr

    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    n_time = 100_000
    probs = np.zeros((n_time, 2, 2))
    probs.reshape(n_time, 4)[
        np.arange(n_time), np.random.default_rng(1).integers(0, 4, n_time)
    ] = 1.0
    posterior = xr.DataArray(
        probs,
        dims=["time", "x_position", "y_position"],
        coords={
            "time": np.arange(n_time) / 500.0,
            "x_position": [0.0, 1.0],
            "y_position": [0.0, 1.0],
        },
    )

    encoded = figurl_2D.process_decoded_data(posterior)

    _assert_encoding_equals_nonzero(encoded, posterior)
