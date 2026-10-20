"""Clusterless density-ratio likelihood (``clusterless_ratio``).

Simulated marked Poisson processes with a known intensity
``lambda(x, m) = sum_u r_u(x) N(m; mu_u, sigma_u)`` check that the fitted model
recovers it, that its expected count is its intensity integrated over marks,
and that it plugs into a detector like the other clusterless backends.
"""

import sys

import numpy as np
import pytest
from scipy.stats import norm

from non_local_detector import NonLocalClusterlessDetector
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_ratio import (
    fit_clusterless_ratio_encoding_model,
    log_marked_intensity,
    predict_clusterless_ratio_log_likelihood,
)
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.time_edges import time_edges_from_centers

SAMPLING_FREQUENCY = 100.0
FIELD_CENTERS = (25.0, 70.0)
FIELD_WIDTH = 8.0
PEAK_RATE = 20.0
MARK_MEANS = (10.0, 20.0)
MARK_STD = 1.5
# The simulated marks are narrow (MARK_STD = 1.5); the mark mixture's covariance
# regularization, mark_kernel_scale**2, must be small beside it, as 1 uV**2 is
# beside real waveform amplitudes.
FIT_PARAMS = {"max_epochs": 40, "random_state": 0, "mark_kernel_scale": 0.1}
# For properties that hold however well the classifier is trained.
QUICK_FIT_PARAMS = {**FIT_PARAMS, "max_epochs": 2}


def _true_rates(position):
    return np.stack(
        [
            PEAK_RATE * np.exp(-0.5 * ((position - center) / FIELD_WIDTH) ** 2)
            for center in FIELD_CENTERS
        ],
        axis=-1,
    )


def _true_log_intensity(marks, positions):
    """log lambda(x, m), shape (n_marks, n_positions), for 1-D marks."""
    rates = _true_rates(np.asarray(positions))  # (n_positions, n_units)
    densities = np.stack(
        [norm.pdf(marks, mean, MARK_STD) for mean in MARK_MEANS], axis=-1
    )  # (n_marks, n_units)
    return np.log(densities @ rates.T)


def _simulate(duration=600.0, seed=0, n_electrodes=1):
    rng = np.random.default_rng(seed)
    dt = 1.0 / SAMPLING_FREQUENCY
    position_time = np.arange(0.0, duration, dt)
    position = 50.0 + 45.0 * np.sin(2 * np.pi * position_time / 23.0)
    spike_times, marks = [], []
    for _ in range(n_electrodes):
        times, features = [], []
        for unit, mean in enumerate(MARK_MEANS):
            rate = _true_rates(position)[:, unit]
            fired = rng.random(position_time.size) < rate * dt
            times.append(
                position_time[fired] + rng.uniform(-dt / 2, dt / 2, fired.sum())
            )
            features.append(rng.normal(mean, MARK_STD, (fired.sum(), 1)))
        times = np.concatenate(times)
        order = np.argsort(times)
        spike_times.append(np.clip(times[order], 0.0, duration - dt))
        marks.append(np.concatenate(features)[order])
    return {
        "position_time": position_time,
        "position": position[:, None],
        "spike_times": spike_times,
        "spike_waveform_features": marks,
    }


@pytest.fixture(scope="module")
def environment():
    env = Environment(
        environment_name="track", place_bin_size=2.0, position_range=((0.0, 100.0),)
    )
    return env.fit_place_grid(
        position=np.linspace(0.0, 100.0, 51)[:, None], infer_track_interior=False
    )


@pytest.fixture(scope="module")
def session():
    return _simulate()


@pytest.fixture(scope="module")
def encoding(session, environment):
    return fit_clusterless_ratio_encoding_model(
        **session, environment=environment, **FIT_PARAMS
    )


def _predict(encoding, session, environment, is_local=False, stop=60.0, **options):
    centers = session["position_time"][session["position_time"] < stop]
    in_window = [times < stop for times in session["spike_times"]]
    return np.asarray(
        predict_clusterless_ratio_log_likelihood(
            position_time=session["position_time"],
            position=session["position"],
            spike_times=[
                t[k] for t, k in zip(session["spike_times"], in_window, strict=True)
            ],
            spike_waveform_features=[
                f[k]
                for f, k in zip(
                    session["spike_waveform_features"], in_window, strict=True
                )
            ],
            time_edges=time_edges_from_centers(centers),
            is_local=is_local,
            mark_reference=fit_mark_references(
                session["spike_waveform_features"], kernel_scale=1.0
            ),
            **{**encoding, **options},
        )
    )


@pytest.mark.unit
def test_expected_count_is_the_intensity_integrated_over_marks(encoding, environment):
    bins = environment.place_bin_centers_
    # The reference's Student-t tails are heavy: integrate far beyond the marks.
    mark_grid = np.linspace(-500.0, 530.0, 100_001)
    log_intensity = log_marked_intensity(encoding, 0, mark_grid[:, None], bins)
    integrated = np.trapezoid(
        np.exp(np.asarray(log_intensity, float)), mark_grid, axis=0
    )
    # Z(x) is a Monte Carlo estimate; its relative error is about 1 / sqrt(ESS).
    np.testing.assert_allclose(
        integrated,
        np.exp(np.asarray(encoding["log_ground_rate_maps"][0], float)),
        rtol=0.05,
    )
    np.testing.assert_allclose(
        np.asarray(encoding["summed_ground_process_intensity"]),
        np.exp(np.asarray(encoding["log_ground_rate_maps"][0], float)),
        rtol=1e-5,
    )


@pytest.mark.unit
def test_recovers_the_true_marked_intensity(encoding, environment):
    """Where spikes occur, the fitted log intensity tracks the true one."""
    bins = environment.place_bin_centers_[:, 0]
    marks = np.linspace(7.0, 23.0, 33)
    true = _true_log_intensity(marks, bins)
    fitted = np.asarray(
        log_marked_intensity(encoding, 0, marks[:, None], bins[:, None])
    )
    # Within 3 nats of the peak (where most spikes are) the error is small;
    # over 6 nats (the fields' flanks too) the shape is tracked.
    near_peak = true > true.max() - 3.0
    assert np.median(np.abs(fitted - true)[near_peak]) < 0.3
    supported = true > true.max() - 6.0
    assert np.corrcoef(fitted[supported], true[supported])[0, 1] > 0.95


@pytest.mark.unit
@pytest.mark.slow
def test_held_out_local_likelihood_beats_the_flat_model(environment):
    session = _simulate(duration=800.0, seed=3)
    is_training = session["position_time"] < 600.0
    train = {
        **session,
        "spike_times": [t[t < 600.0] for t in session["spike_times"]],
        "spike_waveform_features": [
            f[t < 600.0]
            for t, f in zip(
                session["spike_times"], session["spike_waveform_features"], strict=True
            )
        ],
    }
    assert is_training.any()
    held_out = {
        "spike_times": [t[t >= 600.0] for t in session["spike_times"]],
        "spike_waveform_features": [
            f[t >= 600.0]
            for t, f in zip(
                session["spike_times"], session["spike_waveform_features"], strict=True
            )
        ],
    }
    scores = {}
    for flat in (False, True):
        model = fit_clusterless_ratio_encoding_model(
            **train, environment=environment, spatially_flat=flat, **FIT_PARAMS
        )
        centers = session["position_time"][~is_training]
        scores[flat] = float(
            np.sum(
                predict_clusterless_ratio_log_likelihood(
                    position_time=session["position_time"],
                    position=session["position"],
                    **held_out,
                    time_edges=time_edges_from_centers(centers),
                    is_local=True,
                    mark_reference=fit_mark_references(
                        train["spike_waveform_features"], kernel_scale=1.0
                    ),
                    **model,
                )
            )
        )
    n_spikes = sum(len(t) for t in held_out["spike_times"])
    # The two fields are well separated: position is worth well over a nat
    # per spike.
    assert (scores[False] - scores[True]) / n_spikes > 0.5


@pytest.mark.unit
def test_flat_model_does_not_depend_on_position(session, environment):
    flat = fit_clusterless_ratio_encoding_model(
        **session, environment=environment, spatially_flat=True, **QUICK_FIT_PARAMS
    )
    log_likelihood = _predict(flat, session, environment)
    assert np.max(np.ptp(log_likelihood, axis=1)) < 1e-4


@pytest.mark.unit
def test_predictions_are_finite_float32_and_shaped(encoding, session, environment):
    n_rows = int(np.sum(session["position_time"] < 60.0))
    non_local = _predict(encoding, session, environment)
    local = _predict(encoding, session, environment, is_local=True)
    assert non_local.shape == (n_rows, len(environment.place_bin_centers_))
    assert local.shape == (n_rows, 1)
    assert non_local.dtype == np.float32
    assert np.all(np.isfinite(non_local)) and np.all(np.isfinite(local))


@pytest.mark.unit
@pytest.mark.parametrize("is_local", [False, True])
def test_row_slice_matches_the_full_prediction(
    encoding, session, environment, is_local
):
    full = _predict(encoding, session, environment, is_local)
    part = _predict(
        encoding, session, environment, is_local, row_slice=slice(1000, 3500)
    )
    np.testing.assert_allclose(part, full[1000:3500], rtol=1e-5, atol=1e-4)


@pytest.mark.unit
def test_electrode_without_encoding_spikes_explains_spikes_by_background(
    session, environment
):
    with_empty = {
        **session,
        "spike_times": [session["spike_times"][0], np.array([])],
        "spike_waveform_features": [
            session["spike_waveform_features"][0],
            np.zeros((0, 1)),
        ],
    }
    with pytest.warns(UserWarning, match="no effective encoding spikes"):
        model = fit_clusterless_ratio_encoding_model(
            **with_empty, environment=environment, **QUICK_FIT_PARAMS
        )
    decode = {
        **session,
        "spike_times": [session["spike_times"][0], np.array([5.0, 6.0])],
        "spike_waveform_features": [
            session["spike_waveform_features"][0],
            np.array([[12.0], [30.0]]),
        ],
    }
    for is_local in (False, True):
        log_likelihood = predict_clusterless_ratio_log_likelihood(
            position_time=decode["position_time"],
            position=decode["position"],
            spike_times=decode["spike_times"],
            spike_waveform_features=decode["spike_waveform_features"],
            time_edges=time_edges_from_centers(decode["position_time"][:1000]),
            is_local=is_local,
            mark_reference=fit_mark_references(
                with_empty["spike_waveform_features"], kernel_scale=1.0
            ),
            **model,
        )
        assert np.all(np.isfinite(np.asarray(log_likelihood)))


@pytest.mark.unit
def test_fit_is_reproducible_from_its_seed(session, environment):
    first, second = (
        fit_clusterless_ratio_encoding_model(
            **session, environment=environment, max_epochs=3, random_state=7
        )
        for _ in range(2)
    )
    np.testing.assert_array_equal(
        np.asarray(first["log_correction_maps"][0]),
        np.asarray(second["log_correction_maps"][0]),
    )


@pytest.mark.unit
def test_diagnostics_are_recorded(encoding):
    diagnostics = encoding["diagnostics"][0]
    for key in (
        "ground_rate_log_mismatch",
        "reference_effective_sample_size",
        "reference_log_integral_change",
        "validation_loss",
        "validation_spatial_information",
    ):
        assert key in diagnostics
    assert diagnostics["reference_effective_sample_size"]["min"] > 50


@pytest.mark.unit
def test_unknown_fit_parameter_raises(session, environment):
    with pytest.raises(ValidationError, match="unknown clusterless_ratio"):
        fit_clusterless_ratio_encoding_model(
            **session, environment=environment, hidden_unit=3
        )


@pytest.mark.unit
def test_missing_optax_names_the_neural_extra(session, environment, monkeypatch):
    monkeypatch.setitem(sys.modules, "optax", None)
    with pytest.raises(ImportError, match=r"non_local_detector\[neural\]"):
        fit_clusterless_ratio_encoding_model(
            **session, environment=environment, max_epochs=1
        )


@pytest.mark.integration
def test_detector_fits_with_its_own_mark_reference(session):
    detector = NonLocalClusterlessDetector(
        environments=Environment(place_bin_size=2.0, position_range=((0.0, 100.0),)),
        clusterless_algorithm="clusterless_ratio",
        clusterless_algorithm_params={"max_epochs": 5},
        sampling_frequency=SAMPLING_FREQUENCY,
    )
    detector.fit(
        session["position_time"],
        session["position"],
        session["spike_times"],
        session["spike_waveform_features"],
    )
    encoding_model = next(iter(detector.encoding_model_.values()))
    used, fitted = encoding_model["mark_references"][0], detector.mark_reference_[0]
    np.testing.assert_array_equal(used.location, fitted.location)
    np.testing.assert_array_equal(used.scale, fitted.scale)
    decoded = session["position_time"] < 20.0
    results = detector.predict(
        [session["spike_times"][0][session["spike_times"][0] < 20.0]],
        [session["spike_waveform_features"][0][session["spike_times"][0] < 20.0]],
        time_edges=time_edges_from_centers(session["position_time"][decoded]),
        position=session["position"][decoded],
        position_time=session["position_time"][decoded],
    )
    assert np.all(np.isfinite(results.acausal_state_probabilities.values))


@pytest.fixture(scope="module")
def spike_negative_encoding(session, environment):
    return fit_clusterless_ratio_encoding_model(
        **session, environment=environment, negative_marks="spikes", **FIT_PARAMS
    )


@pytest.mark.unit
def test_spike_negatives_recover_the_intensity_and_its_integral(
    spike_negative_encoding, environment
):
    """Spike-mark negatives: the classifier learns spatial modulation only."""
    bins = environment.place_bin_centers_
    marks = np.linspace(7.0, 23.0, 33)
    true = _true_log_intensity(marks, bins[:, 0])
    fitted = np.asarray(
        log_marked_intensity(spike_negative_encoding, 0, marks[:, None], bins)
    )
    near_peak = true > true.max() - 3.0
    assert np.median(np.abs(fitted - true)[near_peak]) < 0.3
    supported = true > true.max() - 6.0
    assert np.corrcoef(fitted[supported], true[supported])[0, 1] > 0.95
    mark_grid = np.linspace(-500.0, 530.0, 100_001)
    integrated = np.trapezoid(
        np.exp(
            np.asarray(
                log_marked_intensity(
                    spike_negative_encoding, 0, mark_grid[:, None], bins
                ),
                float,
            )
        ),
        mark_grid,
        axis=0,
    )
    np.testing.assert_allclose(
        integrated,
        np.exp(np.asarray(spike_negative_encoding["log_ground_rate_maps"][0], float)),
        rtol=0.05,
    )


@pytest.mark.unit
def test_spike_negative_flat_model_is_rate_times_mark_density(session, environment):
    flat = fit_clusterless_ratio_encoding_model(
        **session,
        environment=environment,
        negative_marks="spikes",
        spatially_flat=True,
        **QUICK_FIT_PARAMS,
    )
    marks = np.array([[5.0], [10.0], [20.0], [40.0]])
    bins = environment.place_bin_centers_
    log_intensity = np.asarray(log_marked_intensity(flat, 0, marks, bins))
    assert np.max(np.ptp(log_intensity, axis=1)) < 1e-4
    from non_local_detector.likelihoods.clusterless_ratio import _mixture_log_density

    np.testing.assert_allclose(
        log_intensity[:, 0],
        np.log(float(flat["mean_rates"][0]))
        + _mixture_log_density(flat["mark_densities"][0], marks),
        atol=1e-3,
    )


@pytest.mark.unit
@pytest.mark.parametrize("is_local", [False, True])
def test_spike_negative_predictions_are_finite_and_sliceable(
    spike_negative_encoding, session, environment, is_local
):
    full = _predict(spike_negative_encoding, session, environment, is_local)
    assert np.all(np.isfinite(full))
    part = _predict(
        spike_negative_encoding,
        session,
        environment,
        is_local,
        row_slice=slice(1000, 3500),
    )
    np.testing.assert_allclose(part, full[1000:3500], rtol=1e-5, atol=1e-4)


@pytest.mark.unit
def test_unknown_negative_marks_raises(session, environment):
    with pytest.raises(ValidationError, match="negative_marks"):
        fit_clusterless_ratio_encoding_model(
            **session, environment=environment, negative_marks="shuffled"
        )
