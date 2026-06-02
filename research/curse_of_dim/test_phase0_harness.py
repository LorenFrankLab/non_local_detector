"""Tests for the Phase-0 diagnostics harness (see
``docs/research/clusterless_curse_mechanism_plan.md``).

Run: ``uv run pytest research/curse_of_dim/test_phase0_harness.py -q``
"""

from __future__ import annotations

import numpy as np
import pytest
from phase0_harness import true_position_log_density


def test_log_density_exact_bin_center():
    """At a bin center the score is log(mass / bin_width)."""
    bins = np.array([0.0, 1.0, 2.0])  # dx = 1
    posterior = np.array([[0.2, 0.5, 0.3]])
    # density at center bin 1 = 0.5 / 1 = 0.5
    out = true_position_log_density(bins, posterior, np.array([1.0]))
    assert out == pytest.approx(np.log(0.5))


def test_log_density_linear_interpolation_between_centers():
    """Off a center, the density is linearly interpolated between centers."""
    bins = np.array([0.0, 1.0, 2.0])  # dx = 1, densities = [0.2, 0.5, 0.3]
    posterior = np.array([[0.2, 0.5, 0.3]])
    # at 0.5: halfway between density 0.2 and 0.5 -> 0.35
    out = true_position_log_density(bins, posterior, np.array([0.5]))
    assert out == pytest.approx(np.log(0.35))


def test_log_density_divides_by_bin_width():
    """It is a DENSITY (mass / width), not raw mass: doubling the bin width
    halves the density and subtracts log(2) from the score. This is the
    bin-width invariance the plan requires (comparable across discretizations)."""
    posterior = np.array([[0.2, 0.5, 0.3]])
    narrow = true_position_log_density(
        np.array([0.0, 1.0, 2.0]), posterior, np.array([1.0])
    )  # dx=1 -> log(0.5)
    wide = true_position_log_density(
        np.array([0.0, 2.0, 4.0]), posterior, np.array([2.0])
    )  # dx=2 -> log(0.25)
    assert narrow == pytest.approx(np.log(0.5))
    assert wide == pytest.approx(np.log(0.25))
    assert (narrow - wide) == pytest.approx(np.log(2.0))


def test_log_density_means_over_time_bins():
    bins = np.array([0.0, 1.0, 2.0])
    posterior = np.array([[0.2, 0.5, 0.3], [0.5, 0.3, 0.2]])
    true_position = np.array([1.0, 0.0])  # densities 0.5 and 0.5
    out = true_position_log_density(bins, posterior, true_position)
    assert out == pytest.approx(np.log(0.5))


def test_log_density_degenerate_row_is_finite():
    """An all-zero (degenerate) posterior row floors to eps, not -inf/nan."""
    bins = np.array([0.0, 1.0, 2.0])
    posterior = np.array([[0.0, 0.0, 0.0]])
    out = true_position_log_density(bins, posterior, np.array([1.0]))
    assert np.isfinite(out)
    assert out < -100.0  # heavily penalized
