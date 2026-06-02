"""Tests for the Phase-0 diagnostics harness (see
``docs/research/clusterless_curse_mechanism_plan.md``).

Run: ``uv run pytest research/curse_of_dim/test_phase0_harness.py -q``
"""

from __future__ import annotations

import numpy as np
import pytest
from phase0_harness import (
    chronological_windows,
    select_best_by_validation,
    true_position_log_density,
)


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


def test_chronological_windows_are_contiguous_and_non_overlapping():
    """train=first 50%, validation=next 10%, test=final 40%, by index, in order."""
    t = np.arange(0.0, 100.0)  # n=100
    val_time, test_time = chronological_windows(
        t, train_frac=0.5, val_frac=0.1, decode_stride=1
    )
    np.testing.assert_array_equal(val_time, t[50:60])
    np.testing.assert_array_equal(test_time, t[60:100])
    # validation is strictly before test (a drift-safe split, no shuffling)
    assert val_time.max() < test_time.min()


def test_chronological_windows_respect_stride():
    t = np.arange(0.0, 100.0)
    val_time, test_time = chronological_windows(
        t, train_frac=0.5, val_frac=0.1, decode_stride=5
    )
    np.testing.assert_array_equal(val_time, t[50:60:5])
    np.testing.assert_array_equal(test_time, t[60:100:5])


def test_select_best_by_validation_picks_max_finite_score():
    """Higher log-density wins; non-finite (degenerate) configs are excluded."""
    records = [
        {"name": "a", "val_score": -3.0},
        {"name": "b", "val_score": -2.0},  # best
        {"name": "c", "val_score": float("nan")},  # degenerate, excluded
    ]
    winner = select_best_by_validation(records, score_key="val_score")
    assert winner["name"] == "b"


def test_select_best_by_validation_all_nonfinite_returns_none():
    records = [
        {"name": "a", "val_score": float("nan")},
        {"name": "b", "val_score": float("-inf")},
    ]
    assert select_best_by_validation(records, score_key="val_score") is None


def test_log_density_non_uniform_bins_raise():
    """A non-uniform grid makes mass/width ill-defined -> loud error, not silent."""
    bins = np.array([0.0, 1.0, 3.0])  # spacing [1, 2] -> 67% range
    posterior = np.array([[0.3, 0.4, 0.3]])
    with pytest.raises(ValueError, match="approximately-uniform"):
        true_position_log_density(bins, posterior, np.array([1.0]))


def test_chronological_windows_empty_test_window_raises():
    """train+val covering the whole session -> empty test window must fail loudly."""
    t = np.arange(0.0, 100.0)
    with pytest.raises(ValueError, match="empty decode window"):
        chronological_windows(t, train_frac=0.5, val_frac=0.5, decode_stride=1)


def _make_sweep_result(score, *, transform, index, rmse=1.0):
    """Minimal real SweepResult carrying a controllable validation score."""
    from shank_mark_sweep import SweepResult

    return SweepResult(
        condition="c",
        layout="L",
        simulator="sim",
        transform=transform,
        transform_method="raw",
        n_components=None,
        waveform_std=float(index),
        status="OK",
        seed=None,
        contacts_per_shank=4,
        n_shanks=1,
        total_contacts=4,
        feature_dims=[4],
        n_spikes=10,
        n_train_spikes=5,
        rmse_map=rmse,
        true_position_log_density_mean=score,
        degenerate_bin_frac=0.0,
    )


def test_select_and_report_selects_on_val_and_reports_on_test(monkeypatch):
    """select_and_report must (a) pick the max-validation-score config and
    (b) decode the winner on the TEST window, not the validation window."""
    from types import SimpleNamespace

    import phase0_harness
    import shank_mark_sweep

    t = np.arange(0.0, 100.0)
    sim = SimpleNamespace(position_time=t)
    condition = SimpleNamespace(name="cond")
    # Three specs; spec "b" has the best (highest) validation score.
    specs = [
        SimpleNamespace(name="a", method="raw", waveform_std=1.0, n_components=None),
        SimpleNamespace(name="b", method="raw", waveform_std=2.0, n_components=None),
        SimpleNamespace(name="c", method="raw", waveform_std=3.0, n_components=None),
    ]
    score_by_name = {"a": -3.0, "b": -2.0, "c": -2.5}  # b wins
    val_time, test_time = phase0_harness.chronological_windows(
        t, train_frac=0.5, val_frac=0.1, decode_stride=1
    )
    calls = []

    def fake_decode(sim_, condition_, spec_, *, decode_time, **kwargs):
        calls.append((spec_.name, int(decode_time.size)))
        return _make_sweep_result(
            score_by_name[spec_.name], transform=spec_.name, index=spec_.waveform_std
        )

    monkeypatch.setattr(shank_mark_sweep, "decode_and_score_shank_marks", fake_decode)

    report = phase0_harness.select_and_report(
        sim,
        condition,
        specs,
        algorithm="clusterless_kde_log",
        train_frac=0.5,
        val_frac=0.1,
        decode_stride=1,
        position_std=6.0,
        block_size=10000,
        sampling_frequency=10.0,
    )

    # (a) winner is the highest-validation-score config
    assert report["winner"]["transform"] == "b"
    # (b) every validation call used the val window; the final (winner) call used test
    val_calls = calls[:-1]
    test_call = calls[-1]
    assert {name for name, _ in val_calls} == {"a", "b", "c"}
    assert all(size == val_time.size for _, size in val_calls)
    assert test_call == ("b", test_time.size)
    assert val_time.size != test_time.size  # the two windows are genuinely different
    assert report["test"]["transform"] == "b"


def test_select_and_report_rejects_bad_score_field():
    """A typo in score_field is a programming error, not a per-config FAIL."""
    from types import SimpleNamespace

    import phase0_harness

    sim = SimpleNamespace(position_time=np.arange(0.0, 100.0))
    condition = SimpleNamespace(name="cond")
    specs = [
        SimpleNamespace(name="a", method="raw", waveform_std=1.0, n_components=None)
    ]
    with pytest.raises(ValueError, match="not a SweepResult field"):
        phase0_harness.select_and_report(
            sim,
            condition,
            specs,
            algorithm="clusterless_kde_log",
            decode_stride=1,
            position_std=6.0,
            block_size=10000,
            sampling_frequency=10.0,
            score_field="not_a_real_field",
        )
