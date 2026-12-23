"""Independent physical-time references and explicit legacy unit boundaries."""

import numpy as np
import pytest

from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _SORTED_SPIKES_ALGORITHMS,
)
from non_local_detector.model_checking.clusterless import (
    _compute_rescaled_isi,
    interval_rescaling_transform,
)
from non_local_detector.model_checking.sorted_spikes import (
    TimeRescaling,
    point_process_residuals,
    uniform_rescaled_ISIs,
)
from tests.conftest import FLOAT32_ROUNDING, FLOAT64_RELATIVE, FLOAT64_ROUNDING, scaled

# The summed residual's bound before it was derived from the bin count: the
# limit on the derived bound.
SUMMED_RESIDUAL_LIMIT = 1e-12


@pytest.mark.parametrize("frequency", [30, 500])
def test_clusterless_hz_rescaling_is_independent_of_tracking_frequency(frequency):
    time = np.arange(frequency + 1) / frequency
    spikes = np.array([0.2, 0.4, 0.6, 0.8])
    rate = np.full(len(time), 5.0)
    np.testing.assert_allclose(
        _compute_rescaled_isi(rate, spikes, time), 1.0, **FLOAT64_ROUNDING
    )
    uniform, _ = interval_rescaling_transform(
        time,
        spikes,
        np.zeros((4, 1)),
        rate,
        lambda times, marks, order: np.full(marks.shape, 0.5),
    )
    np.testing.assert_allclose(uniform, -np.expm1(-1.0), **FLOAT64_ROUNDING)


def test_clusterless_irregular_time_integrates_hz_over_seconds():
    time = np.array([0.0, 0.1, 0.4, 0.7, 1.0])
    rate = 2.0 + 4.0 * time
    # The linear rate integrates analytically to 2*t + 2*t**2.
    spikes = np.array([0.05, 0.25, 0.85])
    expected = np.diff(np.r_[0.0, 2 * spikes + 2 * spikes**2])
    np.testing.assert_allclose(
        _compute_rescaled_isi(rate, spikes, time), expected, **FLOAT64_ROUNDING
    )


@pytest.mark.parametrize("duration", [1e-200, 1e200])
def test_linear_rate_integral_preserves_mass_when_time_units_are_scaled(duration):
    rate = np.array([1.0, 3.0]) / duration
    np.testing.assert_allclose(
        _compute_rescaled_isi(
            rate, np.array([duration / 2]), np.array([0.0, duration])
        ),
        [0.75],
        **FLOAT64_ROUNDING,
    )


@pytest.mark.parametrize("checker", ["clusterless", "sorted"])
@pytest.mark.parametrize(
    "rate",
    [
        np.array([200, 100, 100], dtype=np.uint8),
        np.array([120, 100, 100], dtype=np.int8),
        np.array([2e38, 2e38, 2e38], dtype=np.float32),
    ],
    ids=["unsigned-integer", "signed-integer", "large-float32"],
)
def test_hz_quadrature_promotes_rates_before_addition_or_subtraction(rate, checker):
    first, last = float(rate[0]), float(rate[1])
    first_mass = 0.375 * first + 0.125 * last
    cell_mass = 0.5 * first + 0.5 * last
    expected = np.array([first_mass, cell_mass + 0.5 * last - first_mass])
    time = np.array([0.0, 1.0, 2.0])
    if checker == "clusterless":
        np.testing.assert_allclose(
            _compute_rescaled_isi(rate, np.array([0.5, 1.5]), time),
            expected,
            **FLOAT64_ROUNDING,
        )
    else:
        np.testing.assert_allclose(
            point_process_residuals(
                rate, np.zeros(3, dtype=bool), rate_units="Hz", time=time
            ),
            [0.0, -cell_mass, -(cell_mass + last)],
            **FLOAT64_RELATIVE,
        )


@pytest.mark.parametrize("frequency", [30, 500])
def test_sorted_sampled_hz_rescaling_uses_physical_time(frequency):
    time = np.arange(frequency + 1) / frequency
    is_spike = np.isin(np.arange(len(time)), np.array([1, 2, 3, 4]) * frequency // 5)
    rate = np.full(len(time), 5.0)
    kwargs = {
        "rate_units": "Hz",
        "time": time,
        "adjust_for_short_trials": False,
        "discrete_time_correction": False,
    }
    np.testing.assert_allclose(
        uniform_rescaled_ISIs(rate, is_spike, **kwargs),
        -np.expm1(-1.0),
        **FLOAT64_ROUNDING,
    )
    rescaling = TimeRescaling(rate, is_spike, **kwargs)
    np.testing.assert_allclose(
        rescaling.uniform_rescaled_ISIs(), -np.expm1(-1.0), **FLOAT64_ROUNDING
    )
    np.testing.assert_allclose(
        point_process_residuals(rate, is_spike, rate_units="Hz", time=time),
        np.cumsum(is_spike) - 5 * time,
        # Summing the trapezoids accumulates roundoff even when the analytic
        # residual is exactly zero: one rounding per bin of the integrated rate.
        **scaled(
            len(time), np.float64, rate[0] * time[-1], limit=SUMMED_RESIDUAL_LIMIT
        ),
    )


def test_sorted_irregular_bins_integrate_rate_times_each_duration():
    edges = np.array([1.0, 1.1, 1.4, 1.6, 2.0])
    rate = np.array([2.0, 3.0, 4.0, 5.0])
    is_spike = np.array([False, True, False, True])
    cumulative = np.cumsum(rate * np.diff(edges))
    expected_isi = np.diff(np.r_[0.0, cumulative[is_spike]])
    kwargs = {
        "rate_units": "Hz",
        "time_edges": edges,
        "adjust_for_short_trials": False,
        "discrete_time_correction": False,
    }
    np.testing.assert_allclose(
        uniform_rescaled_ISIs(rate, is_spike, **kwargs),
        -np.expm1(-expected_isi),
        **FLOAT64_ROUNDING,
    )
    np.testing.assert_allclose(
        TimeRescaling(rate, is_spike, **kwargs).uniform_rescaled_ISIs(),
        -np.expm1(-expected_isi),
        **FLOAT64_ROUNDING,
    )
    np.testing.assert_allclose(
        point_process_residuals(rate, is_spike, rate_units="Hz", time_edges=edges),
        np.cumsum(is_spike) - cumulative,
        **FLOAT64_ROUNDING,
    )


def test_time_rescaling_trials_do_not_integrate_across_other_trials():
    time = np.array([0.0, 0.1, 1.0, 1.1, 2.0, 2.1])
    rate = np.full(6, 5.0)
    is_spike = np.array([False, True, False, True, False, True])
    trial = np.array([0, 0, 1, 1, 0, 0])
    result = TimeRescaling(
        rate,
        is_spike,
        trial_id=trial,
        adjust_for_short_trials=False,
        rate_units="Hz",
        time=time,
        discrete_time_correction=False,
    ).uniform_rescaled_ISIs()
    np.testing.assert_allclose(result, -np.expm1(-0.5), **FLOAT64_ROUNDING)


def test_expected_counts_integrate_a_linear_count_exactly():
    """Per-bin expected counts ``a + b * i`` integrate analytically: the
    trapezoid integral from bin 0 to bin ``i`` is ``a * i + b * i**2 / 2``,
    and the residuals subtract the running sum ``a * (i + 1) + b * i * (i + 1) / 2``.
    """
    a, b = 0.2, 0.1
    bins = np.arange(6)
    counts = a + b * bins
    spikes = np.isin(bins, [2, 5])
    integral = a * bins + b * bins**2 / 2
    expected_isi = np.diff(np.r_[0.0, integral[spikes]])  # 0.6, 1.65

    np.testing.assert_allclose(
        uniform_rescaled_ISIs(
            counts,
            spikes,
            adjust_for_short_trials=False,
            discrete_time_correction=False,
        ),
        -np.expm1(-expected_isi),
        **FLOAT64_ROUNDING,
    )
    np.testing.assert_allclose(
        point_process_residuals(counts, spikes),
        np.cumsum(spikes) - (a * (bins + 1) + b * bins * (bins + 1) / 2),
        **FLOAT64_ROUNDING,
    )


def test_legacy_empty_rescaling_can_still_be_constructed_and_count_spikes():
    rescaling = TimeRescaling(np.array([]), np.array([], dtype=bool))
    assert rescaling.n_spikes == 0


@pytest.mark.parametrize(
    "checker", [uniform_rescaled_ISIs, point_process_residuals, TimeRescaling]
)
def test_sorted_hz_requires_an_explicit_physical_grid(checker):
    with pytest.raises(ValueError, match=r"Hz.*time"):
        checker(np.ones(3), np.zeros(3, dtype=bool), rate_units="Hz")


@pytest.mark.parametrize(
    "checker", [uniform_rescaled_ISIs, point_process_residuals, TimeRescaling]
)
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"rate_units": "wat"}, "rate_units"),
        ({"time": np.arange(3.0)}, "expected_counts"),
        ({"rate_units": "Hz", "time": [0, 1, 1]}, "increasing"),
        ({"rate_units": "Hz", "time_edges": [0, 1, 2]}, "n_time.*1"),
        (
            {"rate_units": "Hz", "time": [0, 1, 2], "time_edges": [0, 1, 2, 3]},
            "exactly one",
        ),
    ],
)
def test_sorted_unit_boundary_rejects_ambiguous_or_invalid_grids(
    checker, kwargs, message
):
    with pytest.raises(ValueError, match=message):
        checker(np.ones(3), np.zeros(3, dtype=bool), **kwargs)


@pytest.mark.parametrize("bad_spikes", [[-0.1], [1.1], [0.7, 0.2], [np.nan]])
def test_clusterless_rejects_events_outside_or_invalid_for_sampled_support(bad_spikes):
    with pytest.raises(ValueError, match="spike_times"):
        _compute_rescaled_isi(
            np.ones(3), np.asarray(bad_spikes), np.array([0.0, 0.4, 1.0])
        )


@pytest.mark.parametrize("frequency", [30, 500])
@pytest.mark.parametrize(
    "algorithm",
    [*_SORTED_SPIKES_ALGORITHMS, *_CLUSTERLESS_ALGORITHMS],
)
# The mark GLM initializes its mixture with k-means, which finds fewer
# distinct points than components on this tiny fixture.
@pytest.mark.filterwarnings(
    "ignore:Number of distinct clusters:sklearn.exceptions.ConvergenceWarning"
)
def test_fitted_hz_rates_feed_physical_time_checkers(algorithm, frequency):
    from tests.models._helpers import _decoder

    time = np.arange(frequency) / frequency
    position = np.zeros((frequency, 1))
    encoding_events = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    args = ([encoding_events],)
    if algorithm.startswith("clusterless"):
        args = (*args, [np.zeros((5, 1))])
    detector = _decoder(algorithm, calibration=True).fit(time, position, *args)
    (model,) = detector.encoding_model_.values()
    if "mean_rates" in model:
        rate = np.asarray(model["mean_rates"])[0]
    else:
        environment = detector.environments_[0]
        center = np.flatnonzero(
            environment.place_bin_centers_[environment.is_track_interior_.ravel(), 0]
            == 0
        )[0]
        rate = np.asarray(model["place_fields"])[0, model["is_track_interior"]][center]
    assert model["rate_units"] == "Hz"
    # Test actual fitted rates at uniform and irregular checker timestamps.
    check_time = np.array([0.0, 0.05, 0.25, 0.55, 0.7, 1.0])
    events = np.array([0.2, 0.4, 0.6, 0.8])
    np.testing.assert_allclose(
        _compute_rescaled_isi(np.full(len(check_time), rate), events, check_time),
        1.0,
        **FLOAT32_ROUNDING,
    )
    edges = np.arange(6) / 5
    np.testing.assert_allclose(
        uniform_rescaled_ISIs(
            np.full(5, rate),
            np.ones(5, dtype=bool),
            adjust_for_short_trials=False,
            rate_units="Hz",
            time_edges=edges,
            discrete_time_correction=False,
        ),
        -np.expm1(-1.0),
        **FLOAT32_ROUNDING,
    )
