"""Biophysical structure in the mark GLM's mark mixture.

- Amplitude scaling: bursts shrink a unit's spike amplitudes along its
  template, so each component gains variance ``s**2 * mu mu^T`` along its own
  mean (marks are amplitudes, with zero meaning no signal).
- Noise covariance: neighbouring channels share noise, so the mixture is fit in
  coordinates whitened by a measured channel noise covariance ``C``, where the
  covariance regularization ``reg_covar * I`` becomes ``reg_covar * C``.
"""

import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    fit_mark_mixture,
    mark_reference_scale,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.tests.likelihoods.conftest import training_mark_references

DT = 0.002


def _covariances(mixture):
    precisions = np.einsum(
        "kde,kfe->kdf", mixture.precisions_cholesky, mixture.precisions_cholesky
    )
    return np.linalg.inv(precisions)


def _mixture_log_likelihood(mixture, marks):
    """Mean log density of marks under the whole mixture, nats per spike."""
    return float(
        np.mean(
            logsumexp(
                mixture.log_component_density(marks) + np.log(mixture.weights)[None],
                axis=1,
            )
        )
    )


def _ar1_covariance(n_channels, std, correlation):
    lags = np.abs(np.subtract.outer(np.arange(n_channels), np.arange(n_channels)))
    return std**2 * correlation**lags


def _templates(rng, n_units, n_channels):
    """Positive amplitude templates peaking on different channels."""
    channels = np.arange(n_channels)
    peaks = np.linspace(1, n_channels - 2, n_units)
    return np.stack(
        [
            rng.uniform(60.0, 120.0) * np.exp(-0.5 * ((channels - peak) / 2.0) ** 2)
            + 5.0
            for peak in peaks
        ]
    )


def _unit_marks(rng, templates, n_per_unit, gain_low, gain_high, noise_covariance):
    gains = rng.uniform(gain_low, gain_high, (len(templates), n_per_unit))
    noise = rng.multivariate_normal(
        np.zeros(templates.shape[1]), noise_covariance, (len(templates), n_per_unit)
    )
    return (gains[..., None] * templates[:, None, :] + noise).reshape(
        -1, templates.shape[1]
    )


@pytest.mark.unit
def test_amplitude_scaling_adds_variance_along_each_components_mean():
    rng = np.random.default_rng(0)
    templates = _templates(rng, 3, 8)
    marks = _unit_marks(rng, templates, 300, 0.95, 1.05, 4.0 * np.eye(8))
    weights = np.ones(len(marks))
    plain = fit_mark_mixture(marks, weights, n_components=8)
    scaled = fit_mark_mixture(marks, weights, n_components=8, amplitude_scale_std=0.2)
    np.testing.assert_array_equal(scaled.weights, plain.weights)
    np.testing.assert_array_equal(scaled.means, plain.means)
    expected = _covariances(plain) + 0.2**2 * np.einsum(
        "kd,ke->kde", plain.means, plain.means
    )
    np.testing.assert_allclose(_covariances(scaled), expected, rtol=1e-8)


@pytest.mark.unit
def test_amplitude_scaling_explains_marks_shrunk_by_bursts():
    """Trained on full-size spikes, scored on spikes shrunk to 60-90%."""
    rng = np.random.default_rng(1)
    templates = _templates(rng, 3, 8)
    noise = 4.0 * np.eye(8)
    train = _unit_marks(rng, templates, 400, 0.97, 1.03, noise)
    shrunk = _unit_marks(rng, templates, 200, 0.6, 0.9, noise)
    weights = np.ones(len(train))
    plain = fit_mark_mixture(train, weights, n_components=8)
    scaled = fit_mark_mixture(train, weights, n_components=8, amplitude_scale_std=0.2)
    assert (
        _mixture_log_likelihood(scaled, shrunk)
        > _mixture_log_likelihood(plain, shrunk) + 1.0
    )


@pytest.mark.unit
def test_identity_noise_covariance_is_the_plain_fit():
    rng = np.random.default_rng(2)
    templates = _templates(rng, 3, 6)
    marks = _unit_marks(rng, templates, 200, 0.95, 1.05, 4.0 * np.eye(6))
    weights = rng.uniform(0.5, 1.5, len(marks))
    plain = fit_mark_mixture(marks, weights, n_components=8)
    whitened = fit_mark_mixture(
        marks, weights, n_components=8, noise_covariance=np.eye(6)
    )
    np.testing.assert_allclose(whitened.weights, plain.weights, rtol=1e-6)
    np.testing.assert_allclose(whitened.means, plain.means, rtol=1e-6)
    np.testing.assert_allclose(_covariances(whitened), _covariances(plain), rtol=1e-6)


@pytest.mark.unit
def test_noise_covariance_fit_is_equivariant_to_linear_maps_of_the_marks():
    """Mapping marks and noise covariance by A maps the fitted Gaussians by A."""
    rng = np.random.default_rng(3)
    noise = _ar1_covariance(6, 4.0, 0.7)
    templates = _templates(rng, 3, 6)
    marks = _unit_marks(rng, templates, 250, 0.95, 1.05, noise)
    weights = np.ones(len(marks))
    transform = np.diag(rng.uniform(0.5, 2.0, 6))[rng.permutation(6)]
    original = fit_mark_mixture(marks, weights, n_components=8, noise_covariance=noise)
    mapped = fit_mark_mixture(
        marks @ transform.T,
        weights,
        n_components=8,
        noise_covariance=transform @ noise @ transform.T,
    )
    order = np.argsort(original.means[:, 0])
    mapped_order = np.argsort((mapped.means @ np.linalg.inv(transform).T)[:, 0])
    np.testing.assert_allclose(
        mapped.weights[mapped_order], original.weights[order], rtol=1e-5
    )
    np.testing.assert_allclose(
        mapped.means[mapped_order], original.means[order] @ transform.T, rtol=1e-5
    )
    np.testing.assert_allclose(
        _covariances(mapped)[mapped_order],
        transform @ _covariances(original)[order] @ transform.T,
        rtol=1e-4,
        atol=1e-6,
    )


@pytest.mark.unit
def test_noise_covariance_regularizes_few_spikes_in_many_channels():
    """With few spikes per unit, the measured noise is a better floor than reg * I."""
    rng = np.random.default_rng(4)
    noise = _ar1_covariance(16, 6.0, 0.8)
    templates = _templates(rng, 4, 16)
    train = _unit_marks(rng, templates, 40, 0.97, 1.03, noise)
    test = _unit_marks(rng, templates, 400, 0.97, 1.03, noise)
    weights = np.ones(len(train))
    plain = fit_mark_mixture(train, weights, n_components=8)
    floored = fit_mark_mixture(train, weights, n_components=8, noise_covariance=noise)
    assert _mixture_log_likelihood(floored, test) > _mixture_log_likelihood(plain, test)


@pytest.mark.unit
@pytest.mark.parametrize(
    "params",
    [
        {"amplitude_scale_std": -0.1},
        {"amplitude_scale_std": float("nan")},
        {"noise_covariance": np.eye(3)},
        {"noise_covariance": -np.eye(4)},
        {
            "noise_covariance": np.array(
                [[1.0, 2.0, 0, 0], [2.0, 1.0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
            )
        },
    ],
)
def test_invalid_biophysical_settings_raise(params):
    marks = np.random.default_rng(5).normal(50.0, 4.0, (50, 4))
    with pytest.raises(ValidationError):
        fit_mark_mixture(marks, np.ones(50), **params)


@pytest.fixture(scope="module")
def two_electrodes():
    rng = np.random.default_rng(6)
    time = np.arange(0.0, 200.0, DT)
    position = (50.0 + 48.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    noise = _ar1_covariance(4, 4.0, 0.6)
    spike_times, features = [], []
    for electrode in range(2):
        templates = _templates(rng, 2, 4)
        times, marks = [], []
        for unit, template in enumerate(templates):
            rate = 0.5 + 15.0 * np.exp(
                -0.5
                * ((position[:, 0] - 25.0 - 50.0 * unit - 10 * electrode) / 5.0) ** 2
            )
            fired = rng.random(time.size) < rate * DT
            t = time[fired] + rng.uniform(-DT / 2, DT / 2, fired.sum())
            times.append(t)
            marks.append(
                template * rng.uniform(0.8, 1.0, (t.size, 1))
                + rng.multivariate_normal(np.zeros(4), noise, t.size)
            )
        order = np.argsort(np.concatenate(times))
        spike_times.append(np.clip(np.concatenate(times)[order], 0.0, time[-1]))
        features.append(np.concatenate(marks)[order])
    return {
        "time": time,
        "position": position,
        "spike_times": spike_times,
        "features": features,
        "environment": Environment(place_bin_size=2.0).fit_place_grid(position),
        "noise": noise,
    }


@pytest.mark.integration
def test_encoding_model_fits_and_predicts_with_both_options(two_electrodes):
    data = two_electrodes
    encoding = fit_clusterless_mark_glm_encoding_model(
        data["time"],
        data["position"],
        data["spike_times"],
        data["features"],
        data["environment"],
        mark_noise_covariances=[data["noise"], None],
        mark_amplitude_scale_std=0.15,
        disable_progress_bar=True,
    )
    time_edges = np.arange(0.0, 20.0 + 1e-9, 0.02)
    in_window = [t < time_edges[-1] for t in data["spike_times"]]
    for is_local in (False, True):
        log_likelihood = predict_clusterless_mark_glm_log_likelihood(
            data["time"],
            data["position"],
            [t[k] for t, k in zip(data["spike_times"], in_window, strict=True)],
            [f[k] for f, k in zip(data["features"], in_window, strict=True)],
            time_edges=time_edges,
            is_local=is_local,
            mark_reference=training_mark_references(
                data["time"],
                data["spike_times"],
                data["features"],
                mark_reference_scale(),
            ),
            **encoding,
        )
        assert np.all(np.isfinite(np.asarray(log_likelihood)))


@pytest.mark.unit
def test_one_noise_covariance_per_electrode(two_electrodes):
    data = two_electrodes
    with pytest.raises(ValidationError):
        fit_clusterless_mark_glm_encoding_model(
            data["time"],
            data["position"],
            data["spike_times"],
            data["features"],
            data["environment"],
            mark_noise_covariances=[data["noise"]],
            disable_progress_bar=True,
        )
