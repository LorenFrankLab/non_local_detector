"""Decode time edges: validation, the detector uniformity guard, and grid helpers.

Decode bins are given by ``n_bins + 1`` edges. Every public boundary validates
them once (one-dimensional, at least two finite, strictly increasing values
whose spacing the timestamp precision can resolve). Detector entry points also
require uniform bins, because the HMM applies one transition per row; the
tolerance is a few units in the last place of the largest edge, so uniform
Unix-epoch grids pass and real irregularity is still detected.
"""

import numpy as np
import pandas as pd
import pytest

from non_local_detector import NonLocalSortedSpikesDetector
from non_local_detector.exceptions import DataError, ValidationError
from non_local_detector.time_edges import (
    time_edges_from_centers,
    uniform_time_bin_width,
    validate_time_edges,
)
from tests.conftest import FLOAT32_RELATIVE, FLOAT64_ROUNDING, approx

ORIGINS = [0.0, 1234.5678, 1.7e9, 1.75e9 + 3600.0]
# Uniform grids at any origin give their width to the guard's own allowance,
# 0.1% of a bin.
UNIFORM_WIDTH_RTOL = 1e-3
# Derived from the magnitude: at a 1.7e9 s origin float64's ulp (2.4e-7 s)
# over a grid's span of seconds is ~1e-7 of the width.
EPOCH_ORIGIN_WIDTH_RTOL = 1e-6
# A bin center from two edges rounded at the origin's ulp is within a few ulps.
EPOCH_CENTER_ULPS = 4
WIDTHS = [0.001, 0.002, 1 / 1500]


def _grids(t0, dt, n):
    """Uniform grids as users build them."""
    i = np.arange(n + 1)
    return {
        "t0+i*dt": t0 + i * dt,
        "arange": np.arange(n + 1) * dt + t0,
        "linspace": np.linspace(t0, t0 + n * dt, n + 1),
        "cumsum": t0 + np.concatenate([[0.0], np.cumsum(np.full(n, dt))]),
        "centers": time_edges_from_centers(t0 + (i[:-1] + 0.5) * dt)
        if n > 1
        else t0 + i * dt,
    }


# --------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "edges",
    [np.array([]), np.array([1.0]), np.zeros((3, 2)), np.array(["a", "b"])],
    ids=["empty", "single-edge", "2d", "strings"],
)
def test_malformed_edges_are_rejected(edges):
    with pytest.raises(ValidationError):
        validate_time_edges(edges)


@pytest.mark.parametrize(
    "edges",
    [
        np.array([0.0, np.nan, 2.0]),
        np.array([0.0, 1.0, np.inf]),
        np.array([0.0, 1.0, 1.0, 2.0]),
        np.array([0.0, 2.0, 1.0, 3.0]),
    ],
    ids=["nan", "inf", "repeated", "decreasing"],
)
def test_invalid_edge_values_are_rejected(edges):
    with pytest.raises(DataError):
        validate_time_edges(edges)


def test_single_bin_and_integer_edges_are_valid():
    np.testing.assert_array_equal(validate_time_edges(np.array([0, 1])), [0.0, 1.0])
    assert validate_time_edges(np.array([0, 1])).dtype == np.float64
    edges = np.array([1.7e9, 1.7e9 + 0.002])
    np.testing.assert_array_equal(validate_time_edges(edges), edges)


def test_array_likes_are_accepted():
    """Sequences and pandas indexes (e.g. a position index) are converted."""
    np.testing.assert_array_equal(validate_time_edges([0.0, 0.5, 1.0]), [0, 0.5, 1])
    np.testing.assert_array_equal(
        validate_time_edges(pd.Index([0.0, 0.5, 1.0])), [0, 0.5, 1]
    )


@pytest.mark.parametrize(
    ("t0", "dt"),
    [(1.7e9, 0.002), (0.0, 0.002), (0.0, 0.02)],
    ids=["float32-epoch", "float32-2ms-1h", "float32-20ms-1h"],
)
def test_edges_that_cannot_resolve_their_bins_fail_with_a_precision_error(t0, dt):
    """float32 cannot represent the requested spacing; the error names the
    precision problem instead of reporting repeated or irregular bins."""
    edges = (t0 + np.arange(int(3600 / dt) + 1) * dt).astype(np.float32)
    with pytest.raises(DataError, match="precision"):
        validate_time_edges(edges)


# --------------------------------------------------------------- uniformity
@pytest.mark.parametrize("t0", ORIGINS)
@pytest.mark.parametrize("dt", WIDTHS)
@pytest.mark.parametrize("n", [1, 10, 1000])
def test_uniform_grids_are_accepted_at_any_origin(t0, dt, n):
    for name, edges in _grids(t0, dt, n).items():
        width = uniform_time_bin_width(edges)
        assert width == pytest.approx(dt, rel=UNIFORM_WIDTH_RTOL), name


def test_long_epoch_grid_is_accepted():
    """1.8 million 2 ms bins at a Unix-epoch origin."""
    edges = 1.7e9 + np.arange(1_800_001) * 0.002
    assert uniform_time_bin_width(edges) == pytest.approx(
        0.002, rel=EPOCH_ORIGIN_WIDTH_RTOL
    )


def test_irregular_grids_are_rejected_with_the_transition_reason():
    ten_then_fifty = np.concatenate(
        [np.arange(0, 1, 0.01), 1 + np.arange(0, 1.0001, 0.05)]
    )
    with pytest.raises(DataError, match="transition"):
        uniform_time_bin_width(ten_then_fifty)


def test_small_displacement_is_detected_at_epoch_origin():
    """One edge moved by 2e-3 of a 2 ms bin is detected at 1.7e9."""
    edges = 1.7e9 + np.arange(100_001) * 0.002
    edges[50_000] += 2e-3 * 0.002
    with pytest.raises(DataError):
        uniform_time_bin_width(edges)


@pytest.mark.parametrize(
    "make_edges",
    [
        lambda: (lambda e: e - e[0])(1.7e9 + np.arange(1001) * 0.002),
        lambda: time_edges_from_centers((1.7e9 + np.arange(1000) * 0.002) - 1.7e9),
        lambda: np.linspace(0, 10, 5001, dtype=np.float32).astype(np.float64),
    ],
    ids=[
        "shifted-epoch",
        "shifted-epoch-centers",
        "float32-cast",
    ],
)
def test_inherited_rounding_below_a_thousandth_of_a_bin_is_accepted(make_edges):
    """Rounding inherited from a larger scale or a coarser dtype is not real
    irregularity; the guard allows 0.1% of a bin on top of the ulp bound."""
    edges = make_edges()
    width = (edges[-1] - edges[0]) / (edges.size - 1)
    assert uniform_time_bin_width(edges) == approx(width, FLOAT64_ROUNDING)


def test_irregularity_above_a_thousandth_of_a_bin_is_rejected():
    edges = np.arange(1001) * 0.002
    edges[500] += 1.5e-3 * 0.002
    with pytest.raises(DataError, match="uniform"):
        uniform_time_bin_width(edges)


# --------------------------------------------------------- grid construction
@pytest.mark.parametrize("t0", [0.0, 1.7e9])
def test_edges_from_centers_are_centered_on_the_samples(t0):
    centers = t0 + np.arange(1000) * 0.002
    edges = time_edges_from_centers(centers)
    assert edges.shape == (1001,)
    np.testing.assert_allclose(
        edges[:-1] + 0.5 * np.diff(edges),
        centers,
        rtol=0,
        atol=EPOCH_CENTER_ULPS * np.spacing(t0 + 2),
    )
    assert uniform_time_bin_width(edges) == pytest.approx(
        0.002, rel=EPOCH_ORIGIN_WIDTH_RTOL
    )


def test_edges_from_centers_rejects_ambiguous_input():
    with pytest.raises(ValidationError, match="duration"):
        time_edges_from_centers(np.array([1.0]))
    with pytest.raises(DataError):
        time_edges_from_centers(np.array([0.0, 1.0, 3.0]))


@pytest.mark.parametrize("t0", [0.0, 1.7e9])
def test_calculate_time_edges_is_origin_independent(t0):
    """0.7 s at 500 Hz is 350 bins at any origin (the old helper gave 351 at
    1.7e9) and the grid passes the detector guard."""
    detector = NonLocalSortedSpikesDetector(sampling_frequency=500)
    edges = detector.calculate_time_edges(np.array([t0, t0 + 0.7]))
    assert edges.shape == (351,)
    assert edges[0] == t0
    assert uniform_time_bin_width(edges) == pytest.approx(
        0.002, rel=EPOCH_ORIGIN_WIDTH_RTOL
    )


def test_calculate_time_edges_rejects_partial_bins_unless_trimmed():
    detector = NonLocalSortedSpikesDetector(sampling_frequency=500)
    with pytest.raises(ValidationError, match="whole number"):
        detector.calculate_time_edges(np.array([0.0, 0.3005]))
    edges = detector.calculate_time_edges(np.array([0.0, 0.3005]), trim=True)
    assert edges.shape == (151,)
    assert edges[-1] <= 0.3005
    with pytest.raises(ValidationError):
        detector.calculate_time_edges(np.array([0.0, 0.001]), trim=True)


def test_uniform_float32_grids_keep_their_dtype_and_tolerance():
    """float32 edges that resolve their bins are judged in float32 ulps.

    Upcasting first would measure a float32 grid's rounding against float64
    ulps and reject every uniform ``jnp.linspace`` built without x64.
    """
    edges = np.linspace(1, 9, 20, dtype=np.float32)
    assert validate_time_edges(edges).dtype == np.float32
    assert uniform_time_bin_width(edges) == approx(8 / 19, FLOAT32_RELATIVE)
    centers = (np.arange(100, dtype=np.float32) + 0.5) * np.float32(0.02)
    assert uniform_time_bin_width(time_edges_from_centers(centers)) == approx(
        0.02, FLOAT32_RELATIVE
    )


@pytest.mark.parametrize("sampling_frequency", [0.0, -500.0, np.nan, np.inf])
def test_calculate_time_edges_rejects_invalid_sampling_frequency(sampling_frequency):
    from non_local_detector.time_edges import calculate_time_edges

    with pytest.raises(ValidationError, match="sampling_frequency"):
        calculate_time_edges(np.array([0.0, 1.0]), sampling_frequency)


def test_uniform_time_edges_returns_float_edges_and_width():
    """One validation pass yields both the float edges and the bin width."""
    from non_local_detector.time_edges import uniform_time_edges

    edges, width = uniform_time_edges(np.array([0, 2, 4, 6]))
    assert edges.dtype == np.float64
    np.testing.assert_array_equal(edges, [0.0, 2.0, 4.0, 6.0])
    assert width == 2.0
    assert width == uniform_time_bin_width(np.array([0, 2, 4, 6]))


@pytest.mark.parametrize("frequency", [2e6, 1e7])
def test_grid_generator_rejects_unresolvable_requested_width_before_allocation(
    frequency, monkeypatch
):
    """A valid acquisition range need not resolve the requested HMM bins."""
    from non_local_detector import time_edges as module

    original_arange = np.arange
    allocations = []

    def tracked_arange(*args, **kwargs):
        allocations.append(args)
        return original_arange(*args, **kwargs)

    monkeypatch.setattr(np, "arange", tracked_arange)
    with pytest.raises(DataError, match="precision"):
        module.calculate_time_edges([1.7e9, 1.7e9 + 0.002], frequency)
    assert not allocations


def test_finite_edges_with_overflowed_duration_are_rejected():
    """Finite endpoints must still describe a finite physical duration."""
    extreme = np.finfo(np.float64).max
    with pytest.raises(DataError, match=r"finite.*duration"):
        uniform_time_bin_width(np.array([-extreme, extreme]))


def test_center_conversion_validates_outer_edge_precision():
    """An outer half-cell can cross a float exponent boundary and double its ulp."""
    centers = 2.0**31 - np.array(
        [0.0002002716064453125, 0.00010013580322265625, 0.0000002384185791015625]
    )
    assert np.isfinite(uniform_time_bin_width(centers))
    with pytest.raises(DataError, match="precision"):
        time_edges_from_centers(centers)
