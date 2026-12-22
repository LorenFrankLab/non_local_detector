"""IRCM and MDCI transforms of the clusterless mark mixtures with GLM rate maps.

``clusterless_probe_mixture`` and ``clusterless_mark_glm`` both have the
intensity ``lambda(x, m) = sum_k lambda_k(x) g_k(m)``: a Gaussian mark
component ``g_k`` per Poisson GLM rate map ``lambda_k``. The probe mixture's
components live in noise-whitened coordinates, on local contact supports with
off-support channels at the background, and optionally have heavy tails.

Each fitted configuration is checked three ways: its model-checking intensity
equals the one its own predict scores; held-out spikes simulated from the
fitted model map to uniform points; and misspecified marks do not. The
simulator draws marks from the stored component parameters with its own
algebra, independently of the code under test.
"""

import functools
import warnings

import numpy as np
import pytest
from scipy.integrate import trapezoid
from scipy.special import logsumexp
from scipy.stats import t as student_t

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    clusterless_mark_glm,
    clusterless_probe_mixture,
)
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    _TAIL_QUADRATURE_EDGES,
    _tail_scale_quadrature,
    fit_clusterless_probe_mixture_encoding_model,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    get_position_at_time,
)
from non_local_detector.likelihoods.mark_reference import MarkReference
from non_local_detector.likelihoods.sorted_spikes_glm import (
    EigenmodeBasis,
    make_spline_predict_matrix,
)
from non_local_detector.model_checking import _clusterless_models
from non_local_detector.model_checking.clusterless import (
    ircm_transform,
    ks_uniformity_test,
    mdci_transform,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
)

# Rescaled times from predict's float32 bin intensities (0.005 to 0.32):
# 5.5e-8 measured.
BIN_INTENSITY_FLOAT32 = {"rtol": 1e-5, "atol": 1e-9}

# The float32 predict path against the model's own log intensities: up to
# 8.4e-6 at magnitudes up to 26 (0.32 of FLOAT32_ROUNDING here, too close to it
# for that default).
PREDICT_LOG_INTENSITY_ATOL = 5e-5
# Float32 ground intensities: 7.6e-6 at magnitudes up to 21 (0.54 of
# FLOAT32_ROUNDING here, too close to it for that default).
GROUND_INTENSITY_RTOL = 2e-6

# KS acceptance: transforms of data simulated from the fitted model are
# uniform at this p-value; rejection: a misspecified model's are not.
UNIFORMITY_P_VALUE_MIN = 1e-3
REJECTION_P_VALUE_MAX = 1e-6
# Effect size: the transform without the mark reference moves u this far
# from the elapsed fraction.
BACKGROUND_EFFECT_MIN = 0.1

N_CHANNELS = 6
SAMPLING_FREQUENCY = 100.0
CONTACTS = np.column_stack((np.zeros(N_CHANNELS), 20.0 * np.arange(N_CHANNELS)))
# Correlated channel noise in uV^2, as a measured noise covariance.
NOISE_COVARIANCE = 36.0 * 0.4 ** np.abs(
    np.subtract.outer(np.arange(N_CHANNELS), np.arange(N_CHANNELS))
)

# Fit options of each configuration: probe mixtures unwhitened and whitened,
# with every component on every channel and on 25 um local supports (two or
# three contacts), with heavy tails, and the mark GLM.
CONFIGURATIONS = {
    "probe": ("clusterless_probe_mixture", {}),
    "probe_whitened": (
        "clusterless_probe_mixture",
        {"noise_covariances": [NOISE_COVARIANCE]},
    ),
    "probe_local": (
        "clusterless_probe_mixture",
        {"contact_positions": [CONTACTS], "neighborhood_radius": 25.0},
    ),
    "probe_local_whitened": (
        "clusterless_probe_mixture",
        {
            "contact_positions": [CONTACTS],
            "neighborhood_radius": 25.0,
            "noise_covariances": [NOISE_COVARIANCE],
        },
    ),
    "probe_tail_df": ("clusterless_probe_mixture", {"tail_df": 6.0}),
    "mark_glm": ("clusterless_mark_glm", {}),
}


def _trajectory(duration, phase):
    """A back-and-forth run over a 0-100 cm track."""
    time = np.arange(0.0, duration, 1.0 / SAMPLING_FREQUENCY)
    position = 50.0 + 45.0 * np.sin(2 * np.pi * time / 20.0 + phase)
    return time, position[:, None]


def _training_spikes(time, position, rng):
    """Three units with separate place fields and footprints on a linear shank."""
    unit_depth = np.array([20.0, 50.0, 80.0])
    templates = 100.0 * np.exp(
        -0.5 * (np.subtract.outer(unit_depth, CONTACTS[:, 1]) / 25.0) ** 2
    )
    noise = np.linalg.cholesky(NOISE_COVARIANCE)
    spike_times, marks = [], []
    for template, center in zip(templates, (25.0, 50.0, 75.0), strict=True):
        rate = 20.0 * np.exp(-0.5 * ((position[:, 0] - center) / 8.0) ** 2) + 0.5
        counts = rng.poisson(rate / SAMPLING_FREQUENCY)
        times = np.repeat(time, counts) + rng.uniform(
            0, 1 / SAMPLING_FREQUENCY, counts.sum()
        )
        spike_times.append(times)
        marks.append(template + rng.standard_normal((times.size, N_CHANNELS)) @ noise.T)
    order = np.argsort(np.concatenate(spike_times))
    return np.concatenate(spike_times)[order], np.concatenate(marks)[order]


@pytest.fixture(scope="module")
def recording():
    rng = np.random.default_rng(0)
    time, position = _trajectory(300.0, 0.0)
    environment = Environment(place_bin_size=2.5).fit_place_grid(
        position, infer_track_interior=False
    )
    spike_times, marks = _training_spikes(time, position, rng)
    return environment, time, position, spike_times, marks


@pytest.fixture(scope="module")
def fitted(recording):
    environment, time, position, spike_times, marks = recording
    models = {}
    for name, (algorithm, options) in CONFIGURATIONS.items():
        with warnings.catch_warnings():
            # Probe mixtures on 6 channels without measured noise warn.
            warnings.simplefilter("ignore", UserWarning)
            if algorithm == "clusterless_mark_glm":
                models[name] = fit_clusterless_mark_glm_encoding_model(
                    time,
                    position,
                    [spike_times],
                    [marks],
                    environment,
                    n_mark_components=6,
                    disable_progress_bar=True,
                )
            else:
                models[name] = fit_clusterless_probe_mixture_encoding_model(
                    time,
                    position,
                    [spike_times],
                    [marks],
                    environment,
                    n_mark_components=6,
                    n_em_iterations=3,
                    em_validation_blocks=0,
                    disable_progress_bar=True,
                    **options,
                )
    return models


def test_configurations_cover_whitening_and_local_supports(fitted):
    """The fits have the structure their names promise."""
    for name in ("probe", "probe_whitened", "probe_tail_df"):
        assert fitted[name]["mark_mixtures"][0].all_full_support
    for name in ("probe_local", "probe_local_whitened"):
        mixture = fitted[name]["mark_mixtures"][0]
        assert mixture.support_mask.sum(axis=1).max() < N_CHANNELS
    for name in ("probe_whitened", "probe_local_whitened"):
        assert fitted[name]["mark_mixtures"][0].noise_whitener is not None
    for name in ("probe", "probe_local", "probe_tail_df"):
        assert fitted[name]["mark_mixtures"][0].noise_whitener is None
    assert fitted["probe_tail_df"]["mark_mixtures"][0].tail_df == 6.0


def _log_rates(model, positions):
    """Log rate of every component at ``positions``: the GLM, floored."""
    design = np.asarray(
        make_spline_predict_matrix(model["emission_design_info"], positions), float
    )
    coefficients = np.asarray(model["rate_coefficients"][0], float)
    return np.maximum(design @ coefficients.T, np.log(RATE_EPS_HZ))


def _sample_component(model, k, n, rng):
    """``n`` marks drawn from component ``k`` of the electrode's mixture."""
    mixture = model["mark_mixtures"][0]
    if model["algorithm"] == "clusterless_mark_glm":
        # (m - mu) @ L is standard normal.
        z = rng.standard_normal((n, mixture.means.shape[1]))
        return (
            mixture.means[k] + np.linalg.solve(mixture.precisions_cholesky[k].T, z.T).T
        )
    std = np.sqrt(mixture.noise_variance)
    whitened = mixture.background_mean + std * rng.standard_normal((n, len(std)))
    on_support = mixture.support_mask[k]
    channels = mixture.support_indices[k, on_support]
    basis = mixture.basis[k, on_support]
    # (I + Q diag(sqrt(lam) - 1) Q^T) z has covariance I + Q diag(lam - 1) Q^T.
    z = rng.standard_normal((n, channels.size))
    local = z + ((z @ basis) * (np.sqrt(mixture.basis_variances[k]) - 1.0)) @ basis.T
    if mixture.tail_df is not None:
        # The tests use heavy tails only with every channel on the support.
        assert channels.size == len(std)
        _, scales = _tail_scale_quadrature(mixture.tail_df)
        draw = rng.choice(len(scales), n, p=np.diff(_TAIL_QUADRATURE_EDGES))
        local = local / np.sqrt(scales[draw])[:, None]
    whitened[:, channels] = mixture.means[k, on_support] + std[channels] * local
    if mixture.noise_whitener is None:
        return whitened
    # y = m W, so m = y W^-1.
    return np.linalg.solve(mixture.noise_whitener.T, whitened.T).T


def _simulate(model, environment, duration, rng):
    """Held-out spikes by thinning the fitted ground intensity, then marks."""
    position_time, position = _trajectory(duration, 1.3)
    ground = np.exp(_log_rates(model, position)).sum(axis=1)
    dt = 1e-3
    fine_time = np.arange(position_time[0], position_time[-1], dt)
    fine_ground = np.interp(fine_time, position_time, ground)
    is_spike = rng.uniform(size=fine_time.size) < fine_ground * dt
    spike_times = np.sort(fine_time[is_spike] + rng.uniform(0, dt, is_spike.sum()))
    spike_positions = np.interp(spike_times, position_time, position[:, 0])[:, None]
    log_rates = _log_rates(model, spike_positions)
    probability = np.exp(log_rates - logsumexp(log_rates, axis=1, keepdims=True))
    component = (rng.uniform(size=(len(spike_times), 1)) > probability.cumsum(1)).sum(1)
    component = np.minimum(component, probability.shape[1] - 1)
    marks = np.empty((len(spike_times), N_CHANNELS))
    for k in np.unique(component):
        marks[component == k] = _sample_component(
            model, k, int(np.sum(component == k)), rng
        )
    return position_time, position, spike_times, marks


@pytest.fixture(scope="module")
def simulate(recording, fitted):
    """Held-out data from a fitted configuration, cached and read-only."""
    environment = recording[0]

    @functools.cache
    def simulate(name, seed, duration=250.0):
        data = _simulate(
            fitted[name], environment, duration, np.random.default_rng(seed)
        )
        for array in data:
            array.flags.writeable = False
        return data

    return simulate


def _electrode(model):
    name = _CLUSTERLESS_ALGORITHMS[model["algorithm"]].electrode_intensity
    assert name is not None
    return getattr(_clusterless_models, name)(model, 0)


_LIKELIHOODS = {
    "clusterless_mark_glm": clusterless_mark_glm,
    "clusterless_probe_mixture": clusterless_probe_mixture,
}


def _check_local_spike_terms(model, centers, marks, spike_terms):
    """The likelihood's per-spike terms, and their split into component rates
    and mark densities, are the local predict's spike terms."""
    likelihood = _LIKELIHOODS[model["algorithm"]]
    background = np.full(len(marks), LOG_RATE_EPS_HZ)
    # Float32. Observed: up to 5.3e-6.
    np.testing.assert_allclose(
        spike_terms[:, 0],
        likelihood.electrode_spike_log_intensities(
            model, 0, marks, background, positions=centers
        ),
        **FLOAT32_ROUNDING,
    )
    log_intensity = logsumexp(
        likelihood.electrode_component_log_rates(model, 0, centers)
        + model["mark_mixtures"][0].log_component_density(marks),
        axis=1,
    )
    np.testing.assert_allclose(
        spike_terms[:, 0],
        np.logaddexp(log_intensity, LOG_RATE_EPS_HZ),
        rtol=0,
        atol=PREDICT_LOG_INTENSITY_ATOL,
    )


def _one_spike_per_bin(simulate, name, n_spikes=40):
    """Held-out spikes moved to the centers of their own 1 s bins."""
    position_time, position, _, marks = simulate(name, 31)
    spike_times = 0.5 + np.arange(n_spikes, dtype=float)
    return position_time, position, spike_times, marks[:n_spikes]


def _predict(model, position_time, position, spike_times, marks, time_edges, is_local):
    algorithm = _CLUSTERLESS_ALGORITHMS[model["algorithm"]]
    return np.asarray(
        algorithm.predict(
            position_time,
            position,
            [spike_times],
            [marks],
            time_edges=time_edges,
            is_local=is_local,
            mark_reference=[None],
            **model,
        ),
        float,
    )


def _spike_terms(model, position_time, position, spike_times, marks, is_local):
    """Each bin's log likelihood with its spike minus without, and without.

    Bins are 1 s wide, one per spike.
    """
    time_edges = np.arange(len(spike_times) + 1, dtype=float)
    with_spikes = _predict(
        model, position_time, position, spike_times, marks, time_edges, is_local
    )
    silent = _predict(
        model,
        position_time,
        position,
        np.array([]),
        np.zeros((0, N_CHANNELS)),
        time_edges,
        is_local,
    )
    return with_spikes - silent, silent


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_component_gaussians_are_the_fitted_mark_densities(simulate, fitted, name):
    """The Gaussians the mark CDFs use reproduce each component's density.

    Each component is one Gaussian in raw mark units, or a five-point scale
    mixture of them with heavy tails; evaluated directly they equal the
    mixture's own float64 component log densities.
    """
    model = fitted[name]
    electrode = _electrode(model)
    marks = np.asarray(simulate(name, 32)[3][:200])
    gaussians = electrode.component_gaussians
    difference = marks[:, None, :] - gaussians.means[None]
    chol = np.linalg.cholesky(gaussians.covariances)
    whitened = np.linalg.solve(chol[None], difference[..., None])[..., 0]
    log_gaussian = (
        gaussians.log_weights[None]
        - 0.5 * np.sum(whitened**2, axis=2)
        - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)[None]
        - 0.5 * N_CHANNELS * np.log(2 * np.pi)
    )
    n_components = model["mark_mixtures"][0].n_components
    log_density = np.stack(
        [
            logsumexp(log_gaussian[:, gaussians.component == k], axis=1)
            for k in range(n_components)
        ],
        axis=1,
    )
    expected = model["mark_mixtures"][0].log_component_density(marks)
    # Observed: up to 8.0e-14 relative (float64 rounding of the conversions).
    np.testing.assert_allclose(log_density, expected, **FLOAT64_RELATIVE)


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_intensity_at_bins_is_the_nonlocal_predict_intensity(simulate, fitted, name):
    """log lambda(b, m) is what the non-local predict adds for a spike in bin b.

    Each spike sits alone in a 1 s bin, so its bin gains
    ``logaddexp(log lambda(b, m), log beta) + log(1 s)`` over the silent bin.
    """
    model = fitted[name]
    position_time, position, spike_times, marks = _one_spike_per_bin(simulate, name)
    spike_terms, _ = _spike_terms(
        model, position_time, position, spike_times, marks, is_local=False
    )
    log_intensity = _electrode(model).log_intensity_at_bins(marks).T
    expected = np.logaddexp(log_intensity, LOG_RATE_EPS_HZ)
    # Predict scores in float32. Log intensities here are -28 to -12, where a
    # float32 ulp is 1.9e-6. Observed: up to 8.4e-6.
    np.testing.assert_allclose(
        spike_terms, expected, rtol=0, atol=PREDICT_LOG_INTENSITY_ATOL
    )


@pytest.mark.parametrize("name", CONFIGURATIONS)
def test_rates_at_positions_are_the_local_predict_rates(
    simulate, fitted, recording, name
):
    """The rates the IRCM transform reads at a position are the local predict's.

    A silent 1 s bin scores ``-(Lambda(x) + beta)``, and a bin with one spike
    gains ``logaddexp(log sum_k lambda_k(x) g_k(m), log beta)``, at the
    position at the bin's center, where the spike is.
    """
    environment = recording[0]
    model = fitted[name]
    electrode = _electrode(model)
    position_time, position, spike_times, marks = _one_spike_per_bin(simulate, name)
    spike_terms, silent = _spike_terms(
        model, position_time, position, spike_times, marks, is_local=True
    )
    centers = np.asarray(
        get_position_at_time(position_time, position, spike_times, environment),
        float,
    )
    ground = electrode.ground_intensity(centers)
    # Float32. Observed: up to 3.2e-7 relative.
    np.testing.assert_allclose(
        -silent[:, 0] - RATE_EPS_HZ, ground, rtol=GROUND_INTENSITY_RTOL
    )
    _check_local_spike_terms(model, centers, marks, spike_terms)


@pytest.mark.parametrize("name", CONFIGURATIONS)
@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_transforms_are_uniform_for_data_from_the_fitted_model(
    simulate, fitted, name, transform
):
    """Spikes simulated from the fitted model map to uniform coordinates."""
    position_time, position, spike_times, marks = simulate(name, 11)
    u, v = transform(fitted[name], 0, position_time, position, spike_times, marks)
    assert u.shape == (len(spike_times),)
    assert v.shape == marks.shape
    result = ks_uniformity_test(np.column_stack((u, v)))
    assert result.p_value.min() > UNIFORMITY_P_VALUE_MIN, result


@pytest.mark.parametrize("name", ["probe_local_whitened", "mark_glm"])
@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_transforms_reject_shifted_marks(simulate, fitted, name, transform):
    """Marks displaced by one noise SD on the first channel are not uniform."""
    position_time, position, spike_times, marks = simulate(name, 12)
    shift = np.zeros(N_CHANNELS)
    shift[0] = np.sqrt(NOISE_COVARIANCE[0, 0])
    _, v = transform(
        fitted[name], 0, position_time, position, spike_times, marks + shift
    )
    assert ks_uniformity_test(v).p_value[0] < REJECTION_P_VALUE_MAX


@pytest.mark.parametrize("name", ["probe_local_whitened", "mark_glm"])
def test_ircm_rejects_a_doubled_rate(simulate, fitted, name):
    """Rescaled intervals detect rate maps twice the data's."""
    model = fitted[name]
    position_time, position, spike_times, marks = simulate(name, 13)
    # The basis spans constants: find the coefficients of log 2 everywhere.
    design = np.asarray(
        make_spline_predict_matrix(model["emission_design_info"], position), float
    )
    log_two, *_ = np.linalg.lstsq(design, np.full(len(design), np.log(2.0)), rcond=None)
    np.testing.assert_allclose(design @ log_two, np.log(2.0), **FLOAT64_ROUNDING)
    coefficients = np.asarray(model["rate_coefficients"][0], float) + log_two
    doubled = {**model, "rate_coefficients": [coefficients]}
    u, _ = ircm_transform(doubled, 0, position_time, position, spike_times, marks)
    assert ks_uniformity_test(u[:, None]).p_value[0] < REJECTION_P_VALUE_MAX


@pytest.mark.parametrize("name", ["probe_local_whitened", "mark_glm"])
def test_mdci_rejects_a_missing_component(simulate, fitted, name):
    """MDCI detects a model without the component that fires most.

    A common rate factor cancels from MDCI's ratios, so the misspecification
    floors one component's rate map instead.
    """
    model = fitted[name]
    position_time, position, spike_times, marks = simulate(name, 16)
    log_rate_maps = np.array(model["log_rate_maps"][0], float)
    busiest = np.argmax(logsumexp(log_rate_maps, axis=0))
    log_rate_maps[:, busiest] = LOG_RATE_EPS_HZ
    missing = {**model, "log_rate_maps": [log_rate_maps]}
    u, v = mdci_transform(missing, 0, position_time, position, spike_times, marks)
    assert (
        ks_uniformity_test(np.column_stack((u, v))).p_value.min()
        < REJECTION_P_VALUE_MAX
    )


def _window(simulate, name, seed, duration=30.0, n_spikes=60):
    """The first ``duration`` seconds of held-out data, up to ``n_spikes``."""
    position_time, position, spike_times, marks = simulate(name, seed)
    keep = position_time <= duration
    inside = np.flatnonzero(spike_times <= duration)[:n_spikes]
    return position_time[keep], position[keep], spike_times[inside], marks[inside]


def _reference(marks):
    """A background mark density spread over the held-out marks."""
    return MarkReference(marks.mean(axis=0), 2.0 * marks.std(axis=0))


@pytest.mark.parametrize("name", ["probe_local_whitened", "probe_tail_df", "mark_glm"])
def test_mdci_times_equal_the_integrated_intensity(simulate, fitted, recording, name):
    """u is ``integral_0^s lambda(x(t), m) dt / integral_0^T lambda(x(t), m) dt``.

    Computed by trapezoidal integration of the intensity at each position
    sample's bin, ``sum_k lambda_k(b) g_k(m)``, from the fit's rate maps and
    its mixture's component densities.
    """
    environment = recording[0]
    model = fitted[name]
    position_time, position, spike_times, marks = _window(simulate, name, 14)
    u, _ = mdci_transform(model, 0, position_time, position, spike_times, marks)

    interior = environment.is_track_interior_.ravel()
    to_interior = np.cumsum(interior) - 1
    sample_bins = to_interior[environment.get_bin_ind(position)]
    log_g = model["mark_mixtures"][0].log_component_density(marks)
    # (n_time, n_spikes)
    log_intensity = logsumexp(
        model["log_rate_maps"][0][sample_bins][:, None, :] + log_g[None], axis=2
    )
    intensity = np.exp(log_intensity - log_intensity.max(axis=0))

    def integral_to(stop, values):
        inside = position_time < stop
        times = np.append(position_time[inside], stop)
        return trapezoid(
            np.append(values[inside], np.interp(stop, position_time, values)), times
        )

    expected = np.array(
        [
            integral_to(s, intensity[:, i])
            / integral_to(position_time[-1], intensity[:, i])
            for i, s in enumerate(spike_times)
        ]
    )
    # The bin intensities are predict's float32 kernels. Observed: up to
    # 1.2e-6 relative (probe mixture) and 7.2e-8 (mark GLM).
    np.testing.assert_allclose(u, expected, **BIN_INTENSITY_FLOAT32)


@pytest.mark.parametrize("name", ["probe_local_whitened", "probe_tail_df", "mark_glm"])
def test_background_explains_marks_far_from_every_component(simulate, fitted, name):
    """With a first feature far below every component, beta q(m) is the intensity.

    It does not depend on position, so the MDCI time is the elapsed fraction
    of the period, and once the first feature is observed the later ones
    follow the reference's Student-t marginals, for both transforms. Without
    the reference the residual component intensity sets the times instead.
    """
    model = fitted[name]
    position_time, position, spike_times, marks = _window(simulate, name, 15)
    reference = _reference(marks)
    far = marks.copy()
    far[:, 0] = -400.0
    kwargs = {"mark_reference": reference}
    u, v = mdci_transform(model, 0, position_time, position, spike_times, far, **kwargs)
    _, ircm_v = ircm_transform(
        model, 0, position_time, position, spike_times, far, **kwargs
    )
    elapsed = (spike_times - position_time[0]) / (position_time[-1] - position_time[0])
    background_cdf = student_t.cdf(
        (far[:, 1:] - reference.location[1:]) / reference.scale[1:],
        reference.degrees_of_freedom,
    )
    without, _ = mdci_transform(model, 0, position_time, position, spike_times, far)
    # Observed: up to 1.2e-14 relative.
    np.testing.assert_allclose(u, elapsed, **FLOAT64_RELATIVE)
    np.testing.assert_allclose(v[:, 1:], background_cdf, **FLOAT64_RELATIVE)
    np.testing.assert_allclose(ircm_v[:, 1:], background_cdf, **FLOAT64_RELATIVE)
    assert np.max(np.abs(without - elapsed)) > BACKGROUND_EFFECT_MIN


def test_heavy_tails_on_local_supports_are_refused(recording):
    """Heavy-tailed components with off-support channels have no Gaussian form."""
    environment, time, position, spike_times, marks = recording
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = fit_clusterless_probe_mixture_encoding_model(
            time,
            position,
            [spike_times],
            [marks],
            environment,
            contact_positions=[CONTACTS],
            neighborhood_radius=25.0,
            tail_df=6.0,
            n_mark_components=6,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
    assert not model["mark_mixtures"][0].all_full_support
    for transform in (ircm_transform, mdci_transform):
        with pytest.raises(ValidationError, match="tail_df"):
            transform(model, 0, time[:100], position[:100], time[10:12], marks[:2])


def test_an_electrode_without_a_mixture_is_refused(fitted):
    """A zero-rate electrode has no encoding model to check."""
    model = fitted["probe"]
    empty = {
        **model,
        "mark_mixtures": [None],
        "rate_coefficients": [None],
        "log_rate_maps": [None],
    }
    time = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="no fitted encoding spikes"):
        ircm_transform(
            empty,
            0,
            time,
            np.full((11, 1), 50.0),
            np.array([0.5]),
            np.zeros((1, N_CHANNELS)),
        )


def _open_field_recording():
    """A 2-D run over a 100 x 100 cm box and three units with 2-D place fields."""
    rng = np.random.default_rng(2)
    time = np.arange(0.0, 300.0, 1.0 / SAMPLING_FREQUENCY)
    position = np.column_stack(
        (
            50.0 + 40.0 * np.sin(2 * np.pi * time / 23.0),
            50.0 + 40.0 * np.sin(2 * np.pi * time / 31.0 + 0.7),
        )
    )
    environment = Environment(place_bin_size=5.0).fit_place_grid(
        position, infer_track_interior=True
    )
    unit_depth = np.array([20.0, 50.0, 80.0])
    templates = 100.0 * np.exp(
        -0.5 * (np.subtract.outer(unit_depth, CONTACTS[:, 1]) / 25.0) ** 2
    )
    noise = np.linalg.cholesky(NOISE_COVARIANCE)
    spike_times, marks = [], []
    for template, center in zip(
        templates, ((30.0, 30.0), (50.0, 70.0), (70.0, 40.0)), strict=True
    ):
        distance2 = np.sum((position - np.asarray(center)) ** 2, axis=1)
        rate = 20.0 * np.exp(-0.5 * distance2 / 10.0**2) + 0.5
        counts = rng.poisson(rate / SAMPLING_FREQUENCY)
        times = np.repeat(time, counts) + rng.uniform(
            0, 1 / SAMPLING_FREQUENCY, counts.sum()
        )
        spike_times.append(times)
        marks.append(template + rng.standard_normal((times.size, N_CHANNELS)) @ noise.T)
    order = np.argsort(np.concatenate(spike_times))
    return (
        environment,
        time,
        position,
        np.concatenate(spike_times)[order],
        np.concatenate(marks)[order],
    )


@pytest.mark.parametrize(
    "algorithm", ["clusterless_probe_mixture", "clusterless_mark_glm"]
)
def test_2d_eigenmode_rate_maps_are_the_predict_intensity(algorithm):
    """On their default 2-D eigenmode rate maps, the model-checking intensity at
    bins is the non-local predict's, and the rates at positions are the local
    predict's."""
    environment, time, position, spike_times, marks = _open_field_recording()
    with warnings.catch_warnings():
        # Probe mixtures on 6 channels without measured noise warn.
        warnings.simplefilter("ignore", UserWarning)
        if algorithm == "clusterless_mark_glm":
            model = fit_clusterless_mark_glm_encoding_model(
                time,
                position,
                [spike_times],
                [marks],
                environment,
                n_mark_components=4,
                disable_progress_bar=True,
            )
        else:
            model = fit_clusterless_probe_mixture_encoding_model(
                time,
                position,
                [spike_times],
                [marks],
                environment,
                n_mark_components=4,
                n_em_iterations=2,
                em_validation_blocks=0,
                disable_progress_bar=True,
            )
    assert isinstance(model["emission_design_info"], EigenmodeBasis)
    electrode = _electrode(model)
    # One held-out spike per 1 s bin, at the bin's center.
    n_spikes = 40
    held_out_times = 0.5 + np.arange(n_spikes, dtype=float)
    held_out_marks = marks[:n_spikes]

    spike_terms, _ = _spike_terms(
        model, time, position, held_out_times, held_out_marks, is_local=False
    )
    expected = np.logaddexp(
        electrode.log_intensity_at_bins(held_out_marks).T, LOG_RATE_EPS_HZ
    )
    # Float32 predict, as in the 1-D tests.
    np.testing.assert_allclose(
        spike_terms, expected, rtol=0, atol=PREDICT_LOG_INTENSITY_ATOL
    )

    spike_terms, silent = _spike_terms(
        model, time, position, held_out_times, held_out_marks, is_local=True
    )
    centers = np.asarray(
        get_position_at_time(time, position, held_out_times, environment), float
    )
    np.testing.assert_allclose(
        -silent[:, 0] - RATE_EPS_HZ,
        electrode.ground_intensity(centers),
        **FLOAT32_RELATIVE,
    )
    _check_local_spike_terms(model, centers, held_out_marks, spike_terms)
