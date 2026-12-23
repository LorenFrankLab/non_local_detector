"""IRCM and MDCI goodness-of-fit transforms of fitted clusterless models.

Yousefi, Amidi, Nazari and Eden (2020) map marked spike events to points that
are uniform on ``[0, 1]^(d+1)`` under the model that generated them. Each test
fits an encoding model, simulates held-out spikes exactly from that fitted
model, and checks that the transforms are uniform for it and reject it when
the rate or the marks are misspecified. The simulators compute the model's
intensities independently of the code under test.
"""

import dataclasses
import functools
import re
import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats
from scipy.integrate import trapezoid

from non_local_detector.environment import Environment
from non_local_detector.exceptions import DataQualityWarning, ValidationError
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    fit_clusterless_kde_encoding_model,
)
from non_local_detector.likelihoods.clusterless_diffusion import (
    fit_clusterless_diffusion_encoding_model,
    spatial_kernel_columns,
)
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
)
from non_local_detector.likelihoods.diffusion import resolved_occupancy
from non_local_detector.likelihoods.gmm import (
    GaussianMixtureModel,
    compute_precision_cholesky,
)
from non_local_detector.likelihoods.mark_reference import MarkReference
from non_local_detector.model_checking._clusterless_models import (
    _gaussian_log_kernel,
)
from non_local_detector.model_checking.clusterless import (
    _multivariate_ks_statistic,
    ircm_transform,
    ks_uniformity_test,
    mdci_transform,
    multivariate_ks_test,
    pearson_chi_squared_test,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
    precision_mode,
)
from tests.model_checking.conftest import FEATURE_ORDER_TOLERANCE

# A float64 chi-squared statistic over a few hundred cells (150 to 630).
CHI_SQUARED_FLOAT64 = {"rtol": 1e-13, "atol": 1e-12}

# The Gaussian log kernel against its direct formula: measured 2.2e-16
# relative.
DIRECT_KERNEL_RTOL = 1e-13

ALGORITHMS = [
    "clusterless_kde",
    "clusterless_gmm",
    "clusterless_diffusion",
]
POSITION_STD = 5.0
WAVEFORM_STD = 1.0
SAMPLING_FREQUENCY = 100.0
# Uniformity p-value above which data simulated from the fitted model passes.
MODEL_SIGNIFICANCE_LEVEL = 1e-3
# Uniformity p-value that separates uniform from nonuniform samples.
SIGNIFICANCE_LEVEL = 0.01
# p-value below which a misspecified model or nonuniform sample must be rejected.
REJECTION_P_VALUE = 1e-6
# How far a mark reference must move a background-dominated score.
BACKGROUND_EFFECT_MIN = 0.1
# Coordinates near 1e8 are rounded to 1.5e-8 before any arithmetic, which moves
# these log kernels by less than 1e-6.
OFFSET_LOG_KERNEL_ATOL = 1e-6


def _trajectory(duration, phase):
    """A back-and-forth run over a 0-100 cm track."""
    time = np.arange(0.0, duration, 1.0 / SAMPLING_FREQUENCY)
    position = 50.0 + 45.0 * np.sin(2 * np.pi * time / 20.0 + phase)
    return time, position[:, None]


def _training_spikes(time, position, rng):
    """Two units on one electrode with separate place fields and mark clusters."""
    dt = 1.0 / SAMPLING_FREQUENCY
    spike_times, marks = [], []
    for center, mark_mean in ((30.0, (0.0, 0.0)), (70.0, (3.0, 2.0))):
        rate = 25.0 * np.exp(-0.5 * ((position[:, 0] - center) / 8.0) ** 2) + 1.0
        is_spike = rng.uniform(size=time.size) < rate * dt
        times = time[is_spike] + rng.uniform(0, dt, is_spike.sum())
        spike_times.append(times)
        marks.append(rng.normal(mark_mean, 0.7, (times.size, 2)))
    order = np.argsort(np.concatenate(spike_times))
    return np.concatenate(spike_times)[order], np.concatenate(marks)[order]


@pytest.fixture(scope="module")
def recording():
    rng = np.random.default_rng(7)
    time, position = _trajectory(400.0, 0.0)
    environment = Environment(place_bin_size=2.5).fit_place_grid(
        position, infer_track_interior=False
    )
    spike_times, marks = _training_spikes(time, position, rng)
    return environment, time, position, spike_times, marks


@pytest.fixture(scope="module")
def fitted(recording):
    environment, time, position, spike_times, marks = recording
    models = {}
    models["clusterless_kde"] = fit_clusterless_kde_encoding_model(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        position_std=POSITION_STD,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )
    models["clusterless_gmm"] = fit_clusterless_gmm_encoding_model(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        gmm_components_occupancy=4,
        gmm_components_joint=6,
        disable_progress_bar=True,
    )
    models["clusterless_diffusion"] = fit_clusterless_diffusion_encoding_model(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        position_std=POSITION_STD,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )
    return models


def _gaussian(x, mean, std):
    return np.prod(
        np.exp(-0.5 * ((x[:, None, :] - mean[None]) / std) ** 2)
        / (np.sqrt(2 * np.pi) * std),
        axis=2,
    )


def _kde_density(points, samples, weights, std, block=500):
    """Weighted Gaussian KDE at ``points``, evaluated in blocks of points."""
    samples, weights = np.asarray(samples, float), np.asarray(weights, float)
    return np.concatenate(
        [
            _gaussian(points[i : i + block], samples, std) @ (weights / weights.sum())
            for i in range(0, len(points), block)
        ]
    )


def _kde_ground(model, positions):
    occupancy, gpi = model["occupancy_model"], model["gpi_models"][0]
    std = np.broadcast_to(np.asarray(model["position_std"], float), (1,))
    return (
        model["mean_rates"][0]
        * _kde_density(positions, gpi.samples_, gpi.weights_, std)
        / _kde_density(positions, occupancy.samples_, occupancy.weights_, std)
    )


def _kde_components(model, positions):
    """Component probabilities of f(m | x), their mark centres and bandwidths."""
    gpi = model["gpi_models"][0]
    std = np.broadcast_to(np.asarray(model["position_std"], float), (1,))
    kernel = _gaussian(positions, np.asarray(gpi.samples_, float), std) * np.asarray(
        gpi.weights_, float
    )
    centers = np.asarray(model["encoding_spike_waveform_features"][0], float)
    return kernel / kernel.sum(axis=1, keepdims=True), centers


def _gmm_ground(model, positions):
    gpi, occupancy = model["gpi_models"][0], model["occupancy_model"]
    return model["mean_rates"][0] * np.exp(
        np.asarray(gpi.score_samples(positions), float)
        - np.asarray(occupancy.score_samples(positions), float)
    )


def _gmm_conditional(model, positions):
    """Responsibilities and conditional Gaussians of the joint GMM given x."""
    joint = model["joint_models"][0]
    weights = np.asarray(joint.weights_, float)
    means = np.asarray(joint.means_, float)
    covariances = np.asarray(joint.covariances_, float)
    log_resp = np.stack(
        [
            np.log(w) + stats.norm.logpdf(positions[:, 0], m[0], np.sqrt(c[0, 0]))
            for w, m, c in zip(weights, means, covariances, strict=True)
        ],
        axis=1,
    )
    resp = np.exp(log_resp - log_resp.max(axis=1, keepdims=True))
    resp /= resp.sum(axis=1, keepdims=True)
    gains = covariances[:, 1:, 0] / covariances[:, 0, 0, None]
    cond_means = means[None, :, 1:] + gains[None] * (
        positions[:, None, :1] - means[None, :, :1]
    )
    cond_covs = covariances[:, 1:, 1:] - np.einsum(
        "ki,kj->kij", gains, covariances[:, 0, 1:]
    )
    return resp, cond_means, cond_covs


def _diffusion_bins(model, environment, positions):
    node_order = np.asarray(model["node_order"])
    full_to_local = np.full(len(environment.place_bin_centers_), -1)
    full_to_local[node_order] = np.arange(node_order.size)
    return full_to_local[environment.get_bin_ind(positions)]


def _diffusion_ground(model, environment, positions):
    """One electrode: the summed ground intensity is the electrode's own."""
    bins = _diffusion_bins(model, environment, positions)
    return np.asarray(model["summed_ground_process_intensity"], float)[bins]


def _diffusion_components(model, environment, positions):
    """Spatial-kernel component probabilities of f(m | x) and mark centres."""
    # One column per bin that holds spikes, as the model checks compute them: the
    # columns are float32, and round differently in a batch of another size.
    sources, source_index = np.unique(
        np.asarray(model["encoding_bin_indices"][0]), return_inverse=True
    )
    heat = np.asarray(
        spatial_kernel_columns(
            environment, int(model["resolved_rank"]), POSITION_STD, sources
        ),
        float,
    )
    bins = _diffusion_bins(model, environment, positions)
    kernel = heat[bins][:, source_index] * np.asarray(
        model["encoding_weights"][0], float
    )
    centers = np.asarray(model["encoding_marks"][0], float)
    return kernel / kernel.sum(axis=1, keepdims=True), centers


def _held_out_trajectory(duration):
    return _trajectory(duration, 1.3)


def _ground_intensity(algorithm, model, environment, position):
    """The fitted model's ground intensity at the position samples."""
    if algorithm == "clusterless_gmm":
        return _gmm_ground(model, position)
    if algorithm == "clusterless_diffusion":
        return _diffusion_ground(model, environment, position)
    return _kde_ground(model, position)


def _simulate(algorithm, model, environment, ground, rng, duration):
    """Held-out spikes drawn by thinning from the fitted model's own intensity.

    ``ground`` is the ground intensity at the samples of
    ``_held_out_trajectory(duration)``; it is interpolated linearly in time, as
    the transforms integrate it.
    """
    position_time, position = _held_out_trajectory(duration)
    dt = 1e-3
    fine_time = np.arange(position_time[0], position_time[-1], dt)
    fine_ground = np.interp(fine_time, position_time, ground)
    is_spike = rng.uniform(size=fine_time.size) < fine_ground * dt
    spike_times = np.sort(fine_time[is_spike] + rng.uniform(0, dt, is_spike.sum()))
    spike_positions = np.interp(spike_times, position_time, position[:, 0])[:, None]
    if algorithm == "clusterless_gmm":
        resp, cond_means, cond_covs = _gmm_conditional(model, spike_positions)
        component = (rng.uniform(size=(len(resp), 1)) > resp.cumsum(axis=1)).sum(1)
        component = np.minimum(component, resp.shape[1] - 1)
        marks = np.stack(
            [
                rng.multivariate_normal(cond_means[i, k], cond_covs[k])
                for i, k in enumerate(component)
            ]
        )
    else:
        weights, centers = (
            _diffusion_components(model, environment, spike_positions)
            if algorithm == "clusterless_diffusion"
            else _kde_components(model, spike_positions)
        )
        component = (rng.uniform(size=(len(weights), 1)) > weights.cumsum(1)).sum(1)
        component = np.minimum(component, len(centers) - 1)
        marks = centers[component] + WAVEFORM_STD * rng.standard_normal(
            (len(component), 2)
        )
    return position_time, position, spike_times, marks


@pytest.fixture(scope="module")
def simulate(recording, fitted):
    """Held-out data from the fitted model, simulated once per distinct call.

    Call as ``simulate(algorithm, seed, duration=250.0)``. The ground intensity (a dense KDE for ``clusterless_kde``) depends only on
    the algorithm and duration, and the IRCM and MDCI cases share seeds, so
    both are cached for the module. The returned arrays are read-only, so no
    test can change another's data.
    """
    environment = recording[0]

    @functools.cache
    def ground(algorithm, duration):
        _, position = _held_out_trajectory(duration)
        return _ground_intensity(algorithm, fitted[algorithm], environment, position)

    @functools.cache
    def simulate(algorithm, seed, duration=250.0):
        data = _simulate(
            algorithm,
            fitted[algorithm],
            environment,
            ground(algorithm, duration),
            np.random.default_rng(seed),
            duration,
        )
        for array in data:
            array.flags.writeable = False
        return data

    return simulate


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_transforms_are_uniform_for_data_from_the_fitted_model(
    simulate, fitted, algorithm, transform
):
    """Spikes simulated from the fitted model map to uniform coordinates."""
    model = fitted[algorithm]
    position_time, position, spike_times, marks = simulate(algorithm, 11)
    u, v = transform(
        model,
        0,
        position_time,
        position,
        spike_times,
        marks,
    )
    assert u.shape == (len(spike_times),)
    assert v.shape == marks.shape
    result = ks_uniformity_test(np.column_stack((u, v)))
    assert result.p_value.min() > MODEL_SIGNIFICANCE_LEVEL, result


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_transforms_reject_shifted_marks(simulate, fitted, algorithm, transform):
    """Marks displaced by 1.5 bandwidths are not uniform under the model."""
    model = fitted[algorithm]
    position_time, position, spike_times, marks = simulate(algorithm, 12)
    _, v = transform(
        model,
        0,
        position_time,
        position,
        spike_times,
        marks + np.array([1.5, 0.0]),
    )
    assert ks_uniformity_test(v).p_value[0] < REJECTION_P_VALUE


@pytest.mark.slow
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_ircm_rejects_a_doubled_rate(simulate, fitted, algorithm):
    """Rescaled intervals detect a model whose rate is twice the data's."""
    model = fitted[algorithm]
    position_time, position, spike_times, marks = simulate(algorithm, 13)
    doubled = {**model, "mean_rates": [2.0 * rate for rate in model["mean_rates"]]}
    if algorithm == "clusterless_diffusion":
        doubled["summed_ground_process_intensity"] = 2.0 * np.asarray(
            model["summed_ground_process_intensity"]
        )
    u, _ = ircm_transform(doubled, 0, position_time, position, spike_times, marks)
    assert ks_uniformity_test(u[:, None]).p_value[0] < REJECTION_P_VALUE


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_feature_order_reorders_the_sequential_conditionals(
    simulate, fitted, algorithm
):
    """The first transformed mark is conditioned on no other mark feature."""
    model = fitted[algorithm]
    position_time, position, spike_times, marks = simulate(algorithm, 14, duration=40.0)
    _, forward = ircm_transform(model, 0, position_time, position, spike_times, marks)
    _, backward = ircm_transform(
        model,
        0,
        position_time,
        position,
        spike_times,
        marks,
        feature_order=[1, 0],
    )
    assert not np.allclose(forward[:, 0], backward[:, 1], **FEATURE_ORDER_TOLERANCE)
    assert np.all((backward >= 0) & (backward <= 1))


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
@pytest.mark.parametrize("recorded", [{}, {"algorithm": "sorted_spikes_kde"}])
def test_transforms_reject_an_unknown_algorithm(transform, recorded):
    """The recorded algorithm is checked before the encoding model is read."""
    time = np.linspace(0.0, 1.0, 11)
    with pytest.raises(ValueError, match="refit with one of"):
        transform(
            recorded,
            0,
            time,
            np.linspace(0.0, 10.0, 11)[:, None],
            np.array([0.25, 0.75]),
            np.zeros((2, 2)),
        )


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_transforms_name_an_unsupported_clusterless_algorithm(monkeypatch, transform):
    """A registered clusterless algorithm without transforms says so, up front."""
    algorithm = "clusterless_kde"
    monkeypatch.setitem(
        _CLUSTERLESS_ALGORITHMS,
        algorithm,
        dataclasses.replace(
            _CLUSTERLESS_ALGORITHMS[algorithm], electrode_intensity=None
        ),
    )
    time = np.linspace(0.0, 1.0, 11)
    with pytest.raises(
        ValueError, match=f"model checking does not support '{algorithm}'"
    ):
        transform(
            {"algorithm": algorithm},
            0,
            time,
            np.linspace(0.0, 10.0, 11)[:, None],
            np.array([0.25, 0.75]),
            np.zeros((2, 2)),
        )


# ---------------------------------------------------------------------------
# Uniformity tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_dims", [1, 3])
def test_uniformity_tests_accept_uniform_samples(n_dims):
    samples = np.random.default_rng(0).uniform(size=(800, n_dims))
    assert ks_uniformity_test(samples).p_value.min() > SIGNIFICANCE_LEVEL
    assert pearson_chi_squared_test(samples).p_value > SIGNIFICANCE_LEVEL
    result = multivariate_ks_test(
        samples, n_simulations=99, rng=np.random.default_rng(1)
    )
    assert result.p_value > SIGNIFICANCE_LEVEL


@pytest.mark.parametrize("n_dims", [1, 3])
def test_uniformity_tests_reject_nonuniform_samples(n_dims):
    samples = np.random.default_rng(0).beta(2.0, 2.0, size=(800, n_dims))
    assert ks_uniformity_test(samples).p_value.min() < REJECTION_P_VALUE
    assert pearson_chi_squared_test(samples).p_value < REJECTION_P_VALUE
    result = multivariate_ks_test(
        samples, n_simulations=99, rng=np.random.default_rng(1)
    )
    assert result.p_value <= SIGNIFICANCE_LEVEL


def test_multivariate_ks_detects_dependence_with_uniform_marginals():
    """Coordinates that are each uniform but dependent are not uniform jointly."""
    rng = np.random.default_rng(2)
    u = rng.uniform(size=600)
    samples = np.column_stack((u, (u + 0.05 * rng.uniform(size=600)) % 1.0))
    assert ks_uniformity_test(samples).p_value.min() > SIGNIFICANCE_LEVEL
    result = multivariate_ks_test(samples, n_simulations=99, rng=rng)
    assert result.p_value <= SIGNIFICANCE_LEVEL


def test_pearson_chi_squared_counts_equal_volume_cells():
    """Cells are equal sub-cubes, and the expected count per cell is n / M."""
    samples = np.array([[0.1, 0.1], [0.1, 0.9], [0.9, 0.1], [0.9, 0.9]] * 10)
    result = pearson_chi_squared_test(samples, n_bins_per_dim=2)
    assert result.statistic == approx(0.0, FLOAT64_ROUNDING)
    assert result.degrees_of_freedom == 3
    skewed = pearson_chi_squared_test(np.full((40, 2), 0.1), n_bins_per_dim=2)
    assert skewed.statistic == approx(120.0, FLOAT64_ROUNDING)


@pytest.mark.parametrize(("n_dims", "n_bins_per_dim"), [(1, 7), (3, 4), (5, 2)])
def test_pearson_chi_squared_equals_the_sum_over_every_cell(n_dims, n_bins_per_dim):
    samples = np.random.default_rng(4).beta(2.0, 3.0, size=(500, n_dims))
    cells = np.minimum(np.floor(samples * n_bins_per_dim), n_bins_per_dim - 1)
    counts = np.bincount(
        np.ravel_multi_index(cells.astype(int).T, (n_bins_per_dim,) * n_dims),
        minlength=n_bins_per_dim**n_dims,
    )
    expected = len(samples) / n_bins_per_dim**n_dims
    result = pearson_chi_squared_test(samples, n_bins_per_dim=n_bins_per_dim)
    assert result.statistic == approx(
        np.sum((counts - expected) ** 2) / expected, CHI_SQUARED_FLOAT64
    )


def test_pearson_chi_squared_counts_occupied_cells_in_many_dimensions():
    """2**40 cells would need 8.8 TB of counters; the occupied ones suffice."""
    samples = np.random.default_rng(5).uniform(size=(300, 40))
    with pytest.warns(DataQualityWarning, match="no power"):
        result = pearson_chi_squared_test(samples, n_bins_per_dim=2)
    n_cells = 2**40
    expected = 300 / n_cells
    # Every point falls in its own cell.
    assert result.statistic == approx(
        (300 * (1 - expected) ** 2 + (n_cells - 300) * expected**2) / expected,
        FLOAT64_ROUNDING,
    )
    assert result.degrees_of_freedom == n_cells - 1
    # A NumPy integer bin count gives the same exact cell count.
    with pytest.warns(DataQualityWarning, match="no power"):
        assert pearson_chi_squared_test(samples, n_bins_per_dim=np.int64(2)) == result


def test_pearson_chi_squared_warns_below_one_expected_point_per_cell():
    """At most one point per sub-cube leaves the statistic at M - n."""
    samples = np.random.default_rng(7).uniform(size=(50, 12))
    cells = np.floor(samples * 3)
    assert len(np.unique(cells, axis=0)) == 50  # no two points share a cell
    with pytest.warns(DataQualityWarning, match="nearly fixed"):
        sparse = pearson_chi_squared_test(samples, n_bins_per_dim=3)
    assert sparse.statistic == approx(3**12 - 50, FLOAT64_ROUNDING)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DataQualityWarning)
        # 50 points in 32 sub-cubes: no warning.
        pearson_chi_squared_test(samples[:, :5], n_bins_per_dim=2)


@pytest.mark.parametrize(("n_samples", "n_dims"), [(1, 3), (300, 2), (517, 6)])
def test_multivariate_ks_statistic_equals_its_definition(n_samples, n_dims):
    """At and just below each point, the empirical CDF against the uniform's."""
    samples = np.random.default_rng(6).beta(2.0, 2.0, size=(n_samples, n_dims))
    samples[n_samples // 2 :, 0] = samples[0, 0]  # ties in one coordinate
    at_or_below = np.all(samples[None] <= samples[:, None], axis=2).mean(axis=1)
    below = np.all(samples[None] < samples[:, None], axis=2).mean(axis=1)
    uniform = np.prod(samples, axis=1)
    expected = max(
        np.max(np.abs(at_or_below - uniform)), np.max(np.abs(below - uniform))
    )
    assert _multivariate_ks_statistic(samples, block_size=64) == expected


def test_ks_uniformity_test_reports_each_coordinate():
    rng = np.random.default_rng(3)
    samples = np.column_stack((rng.uniform(size=2000), rng.beta(2, 2, size=2000)))
    result = ks_uniformity_test(samples)
    assert result.statistic.shape == (2,)
    assert result.p_value.shape == (2,)
    assert result.p_value[0] > SIGNIFICANCE_LEVEL
    assert result.p_value[1] < REJECTION_P_VALUE
    np.testing.assert_allclose(
        result.statistic[1],
        stats.kstest(samples[:, 1], "uniform").statistic,
        **FLOAT64_ROUNDING,
    )


@pytest.mark.parametrize(
    "bad", [np.array([[0.5, 1.2]]), np.array([[np.nan, 0.5]]), np.ones(3)]
)
def test_uniformity_tests_reject_points_outside_the_unit_cube(bad):
    for test in (ks_uniformity_test, pearson_chi_squared_test):
        with pytest.raises(ValueError, match=re.escape("array in [0, 1]")):
            test(bad)


# ---------------------------------------------------------------------------
# Exactness against closed forms computed in the test
# ---------------------------------------------------------------------------


def _mixture_cdfs(weights, means, covariances, marks):
    """Sequential CDFs of 2-D marks under per-query Gaussian mixtures.

    ``weights`` (n, K); ``means`` (n, K, 2) or (K, 2); ``covariances``
    (K, 2, 2) or (n, K, 2, 2).
    """
    means = np.broadcast_to(means, (len(marks), *np.shape(means)[-2:]))
    covariances = np.broadcast_to(
        covariances, (len(marks), *np.shape(covariances)[-3:])
    )
    s11, s12, s22 = (
        covariances[..., 0, 0],
        covariances[..., 0, 1],
        covariances[..., 1, 1],
    )
    m1, m2 = marks[:, :1], marks[:, 1:]
    first = np.sum(weights * stats.norm.cdf(m1, means[..., 0], np.sqrt(s11)), axis=1)
    density = weights * stats.norm.pdf(m1, means[..., 0], np.sqrt(s11))
    conditional_mean = means[..., 1] + s12 / s11 * (m1 - means[..., 0])
    conditional_std = np.sqrt(s22 - s12**2 / s11)
    second = np.sum(
        density * stats.norm.cdf(m2, conditional_mean, conditional_std), axis=1
    ) / density.sum(axis=1)
    return np.column_stack((first, second))


def _bivariate_normal_pdf(mark, means, covariances):
    """N(mark; means[..., :], covariances[..., :, :]) for 2-D marks."""
    s11, s12, s22 = (
        covariances[..., 0, 0],
        covariances[..., 0, 1],
        covariances[..., 1, 1],
    )
    determinant = s11 * s22 - s12**2
    d1, d2 = mark[0] - means[..., 0], mark[1] - means[..., 1]
    quadratic = (s22 * d1**2 - 2 * s12 * d1 * d2 + s11 * d2**2) / determinant
    return np.exp(-0.5 * quadratic) / (2 * np.pi * np.sqrt(determinant))


def _expected_conditional_cdfs(algorithm, model, environment, positions, marks):
    if algorithm == "clusterless_gmm":
        resp, cond_means, cond_covs = _gmm_conditional(model, positions)
        return _mixture_cdfs(resp, cond_means, cond_covs, marks)
    weights, centers = (
        _diffusion_components(model, environment, positions)
        if algorithm == "clusterless_diffusion"
        else _kde_components(model, positions)
    )
    covariances = np.broadcast_to(np.eye(2) * WAVEFORM_STD**2, (len(centers), 2, 2))
    return _mixture_cdfs(weights, centers, covariances, marks)


# Float64 CDFs of mixtures whose weights and components come from float32 model
# internals (KDE, diffusion): measured 5.4e-8 relative.
CONDITIONAL_MARK_CDF_TOLERANCE = {"rtol": 1e-7, "atol": 1e-9}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_ircm_mark_cdfs_equal_the_models_conditional_mixture(
    recording, fitted, algorithm
):
    """v is the sequential CDF of f(m | x) at the spike's position."""
    environment = recording[0]
    model = fitted[algorithm]
    rng = np.random.default_rng(21)
    position_time = np.linspace(0.0, 10.0, 1001)
    position = np.linspace(8.0, 92.0, 1001)[:, None]
    spike_times = np.sort(rng.uniform(0.0, 10.0, 25))
    marks = rng.normal(1.5, 1.5, (25, 2))
    _, v = ircm_transform(model, 0, position_time, position, spike_times, marks)
    spike_positions = np.interp(spike_times, position_time, position[:, 0])[:, None]
    expected = _expected_conditional_cdfs(
        algorithm, model, environment, spike_positions, marks
    )
    np.testing.assert_allclose(v, expected, **CONDITIONAL_MARK_CDF_TOLERANCE)


def _reference_rescaled_intervals(position_time, ground, spike_times):
    """``1 - exp(-integral)`` of ``ground``, linear in time, between spikes.

    The first interval starts at the first position sample.
    """
    starts = np.concatenate(([position_time[0]], spike_times[:-1]))
    integrals = []
    for start, stop in zip(starts, spike_times, strict=True):
        inside = position_time[(position_time > start) & (position_time < stop)]
        knots = np.concatenate(([start], inside, [stop]))
        integrals.append(trapezoid(np.interp(knots, position_time, ground), knots))
    return -np.expm1(-np.asarray(integrals))


# The float32 KDE ground intensity, from an occupancy summed over 40,000
# samples, integrated over 120 intervals against float64: measured 6.8e-6,
# over half the float32 rounding bound.
KDE_RESCALED_INTERVAL_ATOL = 7e-5


@pytest.mark.parametrize("algorithm", ["clusterless_kde", "clusterless_diffusion"])
def test_ircm_rescaled_intervals_equal_the_integrated_ground_intensity(
    recording, fitted, algorithm
):
    """u is ``1 - exp(-integral)`` of the model's ground intensity, computed
    independently, over each interspike interval."""
    environment = recording[0]
    model = fitted[algorithm]
    rng = np.random.default_rng(22)
    position_time, position = _held_out_trajectory(30.0)
    spike_times = np.sort(rng.uniform(position_time[0], position_time[-1], 120))
    marks = rng.normal(1.5, 1.5, (120, 2))

    u, _ = ircm_transform(model, 0, position_time, position, spike_times, marks)

    ground = _ground_intensity(algorithm, model, environment, position)
    expected = _reference_rescaled_intervals(position_time, ground, spike_times)
    tolerance = (
        {"rtol": 0.0, "atol": KDE_RESCALED_INTERVAL_ATOL}
        if algorithm == "clusterless_kde"
        else FLOAT32_ROUNDING
    )
    np.testing.assert_allclose(u, expected, **tolerance)


def _ground_and_components_at_bins(algorithm, model, environment, bin_centers):
    if algorithm == "clusterless_gmm":
        resp, cond_means, cond_covs = _gmm_conditional(model, bin_centers)
        return _gmm_ground(model, bin_centers), resp, cond_means, cond_covs
    if algorithm == "clusterless_diffusion":
        weights, centers = _diffusion_components(model, environment, bin_centers)
        ground = _diffusion_ground(model, environment, bin_centers)
    else:
        weights, centers = _kde_components(model, bin_centers)
        ground = _kde_ground(model, bin_centers)
    covs = np.broadcast_to(np.eye(2) * WAVEFORM_STD**2, (centers.shape[0], 2, 2))
    return ground, weights, centers, covs


# KDE occupancy is the decoder's float32 KDE over 40,000 samples, within 3e-5
# relative of the float64 sum computed here: past the float32 rounding bound.
KDE_OCCUPANCY_TOLERANCE = {"rtol": 5e-5, "atol": 1e-9}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_mdci_equals_a_direct_sum_over_bins(recording, fitted, algorithm):
    """u and v from lambda(b, m) = Lambda(b) f(m | b) summed over visited bins.

    Each position sample is read at its bin, the integrand is trapezoidal in
    time, and Gamma(m) mixes f(m | b) with weights time(b) * Lambda(b).
    """
    environment = recording[0]
    model = fitted[algorithm]
    rng = np.random.default_rng(22)
    position_time = np.linspace(0.0, 10.0, 501)
    position = (50.0 + 30.0 * np.sin(position_time))[:, None]
    spike_times = np.sort(rng.uniform(0.0, 10.0, 15))
    marks = rng.normal(1.5, 1.5, (15, 2))
    u, v = mdci_transform(model, 0, position_time, position, spike_times, marks)

    bin_centers = environment.place_bin_centers_
    sample_bins = environment.get_bin_ind(position)
    ground, weights, means, covs = _ground_and_components_at_bins(
        algorithm, model, environment, bin_centers[sample_bins]
    )
    # lambda(x(t_k), m_i) for every sample k and spike i.
    cov = np.broadcast_to(covs, (len(sample_bins), *covs.shape[-3:]))
    means = np.broadcast_to(means, (len(sample_bins), *means.shape[-2:]))
    density = np.stack(
        [np.sum(weights * _bivariate_normal_pdf(m, means, cov), axis=1) for m in marks],
        axis=1,
    )  # (n_samples, n_spikes)
    intensity = ground[:, None] * density

    def integral_to(s, values):
        inside = position_time <= s
        times = np.append(position_time[inside], s)
        last = np.interp(s, position_time, values)
        return trapezoid(np.append(values[inside], last), times)

    expected_u = np.array(
        [
            integral_to(s, intensity[:, i]) / integral_to(10.0, intensity[:, i])
            for i, s in enumerate(spike_times)
        ]
    )
    # The others' ground intensities and mixture weights are float32 model
    # internals; u and v are positive, so they are compared relatively.
    tolerance = (
        KDE_OCCUPANCY_TOLERANCE if algorithm == "clusterless_kde" else FLOAT32_RELATIVE
    )
    np.testing.assert_allclose(u, expected_u, **tolerance)

    time_weight = np.zeros(len(position_time))
    durations = np.diff(position_time)
    time_weight[:-1] += 0.5 * durations
    time_weight[1:] += 0.5 * durations
    mixture = (time_weight * ground)[:, None] * weights
    expected_v = _mixture_cdfs(
        mixture.reshape(1, -1) / mixture.sum(),
        means.reshape(-1, 2),
        cov.reshape(-1, 2, 2),
        marks,
    )
    np.testing.assert_allclose(v, expected_v, **tolerance)


# ---------------------------------------------------------------------------
# Separated clusters and missing data
# ---------------------------------------------------------------------------


def _hand_built_gmm(means):
    """A GMM with equal weights and identity covariances at ``means``."""
    means = np.asarray(means, float)
    n_components, n_dims = means.shape
    model = GaussianMixtureModel(n_components=n_components, covariance_type="full")
    model.means_ = jnp.asarray(means)
    model.weights_ = jnp.full(n_components, 1.0 / n_components)
    model.covariances_ = jnp.repeat(jnp.eye(n_dims)[None], n_components, axis=0)
    model.precisions_chol_ = compute_precision_cholesky(model.covariances_, "full")
    return model


@pytest.fixture(scope="module")
def separated():
    """Two encoding spikes 40 bandwidths apart in position and in each mark."""
    time = np.linspace(0.0, 10.0, 101)
    position = np.linspace(0.0, 40.0, 101)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=False
    )
    spike_times = np.array([0.0, 10.0])
    marks = np.array([[0.0, 0.0], [40.0, 40.0]])
    models = {}
    for algorithm, fit in (
        ("clusterless_kde", fit_clusterless_kde_encoding_model),
        ("clusterless_diffusion", fit_clusterless_diffusion_encoding_model),
    ):
        models[algorithm] = fit(
            time,
            position,
            [spike_times],
            [marks],
            environment,
            position_std=1.0,
            waveform_std=1.0,
            disable_progress_bar=True,
        )
    occupancy = _hand_built_gmm([[0.0]])
    centers = environment.place_bin_centers_[environment.is_track_interior_.ravel()]
    models["clusterless_gmm"] = {
        "algorithm": "clusterless_gmm",
        "environment": environment,
        "mean_rates": [1.0],
        "joint_models": [_hand_built_gmm([[0.0, 0.0, 0.0], [40.0, 40.0, 40.0]])],
        "gpi_models": [_hand_built_gmm([[0.0], [40.0]])],
        "occupancy_model": occupancy,
        "interior_place_bin_centers": centers,
        "log_occupancy": np.asarray(occupancy.score_samples(centers)),
    }
    return environment, models


@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_mdci_in_one_bin_equals_the_conditional_at_that_bin(separated, algorithm):
    """With all time in one bin, f(m) is f(m | bin) and u is the elapsed fraction.

    The animal stays at the first encoding spike. The first observed mark
    matches the second spike's, so that spike's component, weighted by about
    exp(-780) at this position, dominates once the first mark is observed;
    dropping it changes the second CDF. The intensity there, about exp(-1000),
    underflows a product of separately shifted factors.
    """
    environment, models = separated
    model = models[algorithm]
    position_time = np.linspace(0.0, 1.0, 11)
    position = np.full((11, 1), environment.place_bin_centers_[0, 0])
    spike_times = np.array([0.25, 0.5, 0.9])
    marks = np.array([[40.0, 20.0], [40.0, 39.0], [1.0, 1.0]])
    u, v = mdci_transform(model, 0, position_time, position, spike_times, marks)
    _, expected_v = ircm_transform(
        model, 0, position_time, position, spike_times, marks
    )
    np.testing.assert_allclose(u, spike_times, **FLOAT64_RELATIVE)
    np.testing.assert_allclose(v, expected_v, **FLOAT64_ROUNDING)


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_transforms_reject_missing_positions(separated, algorithm, transform):
    """A tracking gap raises instead of being read as a position bin."""
    _environment, models = separated
    position_time = np.linspace(0.0, 1.0, 11)
    position = np.full((11, 1), 20.0)
    position[4:7] = np.nan
    with pytest.raises(ValueError, match="position must be finite"):
        transform(
            models[algorithm],
            0,
            position_time,
            position,
            np.array([0.2, 0.5]),
            np.zeros((2, 2)),
        )


def test_diffusion_mdci_keeps_marks_far_from_every_reachable_spike():
    """Heat is exactly zero between the two segments of this track.

    The only reachable encoding spike's marks are about exp(-1000) from the
    observed mark, far below the unreachable spike's exp(-200), which used to
    take that intensity to zero.
    """
    time = np.linspace(0.0, 10.0, 202)
    position = np.concatenate(
        (np.linspace(0.0, 10.0, 101), np.linspace(30.0, 40.0, 101))
    )[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=True
    )
    model = fit_clusterless_diffusion_encoding_model(
        time,
        position,
        [np.array([0.0, 10.0])],
        [np.array([[0.0, 0.0], [40.0, 40.0]])],
        environment,
        position_std=1.0,
        waveform_std=1.0,
        disable_progress_bar=True,
    )
    position_time = np.linspace(0.0, 1.0, 11)
    at_first_spike = environment.place_bin_centers_[
        environment.get_bin_ind(np.zeros((1, 1)))
    ]
    position = np.repeat(at_first_spike, 11, axis=0)
    spike_times = np.array([0.5])
    marks = np.array([[40.0, 20.0]])
    u, v = mdci_transform(model, 0, position_time, position, spike_times, marks)
    _, expected_v = ircm_transform(
        model, 0, position_time, position, spike_times, marks
    )
    np.testing.assert_allclose(u, spike_times, **FLOAT64_RELATIVE)
    np.testing.assert_allclose(v, expected_v, **FLOAT64_ROUNDING)


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_diffusion_model_without_its_operator_asks_for_a_refit(transform):
    """Model checking rebuilds the diffusion kernel from the environment, so a
    model fitted with an earlier diffusion operator asks for a refit."""
    time = np.linspace(0.0, 10.0, 101)
    position = np.linspace(0.0, 10.0, 101)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=True
    )
    model = fit_clusterless_diffusion_encoding_model(
        time,
        position,
        [np.array([2.0, 5.0, 8.0])],
        [np.zeros((3, 1))],
        environment,
        position_std=1.0,
        waveform_std=1.0,
        disable_progress_bar=True,
    )
    del model["diffusion_operator"]

    with pytest.raises(ValidationError, match="diffusion operator"):
        transform(model, 0, time, position, np.array([5.0]), np.zeros((1, 1)))


def _diffusion_spiking_at_2_5(encoding_position):
    """Clusterless diffusion on a 20-bin track, encoding spikes all at 2.5."""
    environment = Environment(
        place_bin_size=1.0, position_range=((0.0, 20.0),)
    ).fit_place_grid(np.arange(20.0)[:, None], infer_track_interior=False)
    return fit_clusterless_diffusion_encoding_model(
        np.arange(10.0),
        np.asarray(encoding_position, float)[:, None],
        [np.array([1.0, 2.0, 4.0, 5.0])],
        [np.array([[0.0], [1.0], [0.0], [1.0]])],
        environment,
        position_std=1.0,
        waveform_std=1.0,
        disable_progress_bar=True,
    )


# An excursion from 2.5 to 18.5 and back, with a spike at 18.5.
EXCURSION = (
    np.arange(9.0),
    np.array([2.5] * 3 + [18.5] * 3 + [2.5] * 3)[:, None],
    np.array([4.0]),
    np.array([[0.5]]),
)


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_diffusion_transforms_refuse_spikes_in_unresolved_bins(transform):
    """Both transforms refuse a spike in a bin whose diffused occupancy the
    fit does not resolve, where the model gives it no probability. The
    trajectory visits resolved bins before and after the spike, so the
    spike's mark has positive integrated intensity and only the check of the
    spike's own bin can catch it."""
    model = _diffusion_spiking_at_2_5(np.full(10, 2.5))
    resolved = resolved_occupancy(np.asarray(model["occupancy"]))
    assert not resolved[18]
    assert resolved[2]

    with pytest.raises(ValueError, match=r"1 of 1 spikes .*heat kernel"):
        transform(model, 0, *EXCURSION)


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_diffusion_transforms_refuse_spikes_in_resolved_bins_of_zero_intensity(
    transform,
):
    """The animal visited 18.5 while encoding but the electrode never spiked
    within the heat kernel's reach of it: the occupancy is resolved and the
    place intensity is zero, so both transforms refuse a spike there."""
    model = _diffusion_spiking_at_2_5([2.5] * 7 + [18.5] * 3)
    assert resolved_occupancy(np.asarray(model["occupancy"]))[18]
    assert model["summed_ground_process_intensity"][18] == 0.0

    with pytest.raises(ValueError, match="gives those spikes no probability"):
        transform(model, 0, *EXCURSION)


def test_diffusion_transforms_with_the_background_score_unresolved_bins():
    """With the mark reference the background gives spikes in unresolved bins
    probability. On a trajectory entirely in unresolved bins only the
    background has mass, so both transforms give its Student-t CDF for the
    mark and MDCI the elapsed fraction of the trajectory's time."""
    model = _diffusion_spiking_at_2_5(np.full(10, 2.5))
    reference = MarkReference(np.array([0.5]), np.array([2.0]))
    for position in (EXCURSION[1], np.full((9, 1), 18.5)):
        arguments = (EXCURSION[0], position, *EXCURSION[2:])
        for transform in (ircm_transform, mdci_transform):
            u, v = transform(model, 0, *arguments, mark_reference=reference)
            assert np.all(np.isfinite(u) & (u >= 0) & (u <= 1))
            assert np.all(np.isfinite(v) & (v >= 0) & (v <= 1))

    position = np.full((9, 1), 18.5)
    marks = np.array([[3.0]])
    arguments = (EXCURSION[0], position, EXCURSION[2], marks)
    u, v = mdci_transform(model, 0, *arguments, mark_reference=reference)
    _, ircm_v = ircm_transform(model, 0, *arguments, mark_reference=reference)
    background_cdf = stats.t.cdf((3.0 - 0.5) / 2.0, reference.degrees_of_freedom)
    np.testing.assert_allclose(v, [[background_cdf]], **FLOAT64_RELATIVE)
    np.testing.assert_allclose(ircm_v, [[background_cdf]], **FLOAT64_RELATIVE)
    np.testing.assert_allclose(u, [4.0 / 8.0], **FLOAT64_RELATIVE)


def test_gaussian_log_kernel_subtracts_before_squaring():
    """A common offset of 1e8 leaves log kernels unchanged.

    Expanding the squared distance into products cancels about 1e-16 of the
    squared coordinates, an error near 10 here.
    """
    rng = np.random.default_rng(3)
    points, centers = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    std = np.array([0.5, 1.0, 2.0])
    direct = -0.5 * np.sum(
        ((points[:, None] - centers[None]) / std) ** 2, axis=2
    ) - np.sum(np.log(np.sqrt(2 * np.pi) * std))
    np.testing.assert_allclose(
        _gaussian_log_kernel(points, centers, std), direct, rtol=DIRECT_KERNEL_RTOL
    )
    np.testing.assert_allclose(
        _gaussian_log_kernel(points + 1e8, centers + 1e8, std),
        direct,
        atol=OFFSET_LOG_KERNEL_ATOL,
    )


@pytest.mark.parametrize("transform", [ircm_transform, mdci_transform])
def test_kde_transforms_are_invariant_to_a_common_mark_offset(transform):
    """Translating every mark by 1e8 does not change the model or the points.

    Float64 keeps the translated marks exact; float32 would round them.
    """
    time = np.linspace(0.0, 10.0, 101)
    position = np.linspace(0.0, 10.0, 101)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=False
    )
    results = []
    with precision_mode(True):
        for offset in (0.0, 1e8):
            model = fit_clusterless_kde_encoding_model(
                time,
                position,
                [np.array([0.0, 10.0])],
                [np.array([[0.0], [1.0]]) + offset],
                environment,
                position_std=1.0,
                waveform_std=0.5,
                disable_progress_bar=True,
            )
            results.append(
                transform(
                    model,
                    0,
                    np.array([0.0, 1.0]),
                    np.array([[0.5], [9.5]]),
                    np.array([0.5]),
                    np.array([[1.0]]) + offset,
                )
            )
    (u, v), (shifted_u, shifted_v) = results
    np.testing.assert_allclose(shifted_u, u, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(shifted_v, v, **FLOAT64_ROUNDING)


def test_kde_ircm_evaluates_off_track_positions_at_the_nearest_interior_bin():
    """As the local likelihood does, a position in the gap between two track
    segments is read at the nearest interior bin center."""
    from non_local_detector.likelihoods.common import snap_off_track_positions

    time = np.linspace(0.0, 10.0, 202)
    position = np.concatenate(
        (np.linspace(0.0, 10.0, 101), np.linspace(30.0, 40.0, 101))
    )[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=True
    )
    model = fit_clusterless_kde_encoding_model(
        time,
        position,
        [np.array([1.0, 3.0, 8.0])],
        [np.array([[0.0], [1.0], [2.0]])],
        environment,
        position_std=20.0,  # the largest tracking step
        waveform_std=1.0,
        disable_progress_bar=True,
    )
    position_time = np.linspace(0.0, 1.0, 11)
    off_track = np.full((11, 1), 13.0)
    snapped = np.asarray(snap_off_track_positions(off_track, environment))
    assert np.all(snapped < 11.0)
    spike_times, marks = np.array([0.5]), np.array([[0.7]])
    u, v = ircm_transform(model, 0, position_time, off_track, spike_times, marks)
    expected_u, expected_v = ircm_transform(
        model, 0, position_time, snapped, spike_times, marks
    )
    np.testing.assert_array_equal(u, expected_u)
    np.testing.assert_array_equal(v, expected_v)


def test_kde_ircm_scores_a_mark_no_encoding_spike_explains_by_the_background():
    """After a first mark far from every encoding spike, the background's
    polynomial tails outweigh every Gaussian kernel, so the second feature
    follows the background, as the decoder scores the spike; without it the
    second feature follows the nearest kernels."""
    from scipy.stats import t as student_t

    from non_local_detector.likelihoods import clusterless_kde
    from non_local_detector.likelihoods.common import RATE_EPS_HZ
    from non_local_detector.likelihoods.mark_reference import MarkReference

    time = np.linspace(0.0, 10.0, 101)
    position = np.linspace(0.0, 10.0, 101)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(
        position, infer_track_interior=False
    )
    model = fit_clusterless_kde_encoding_model(
        time,
        position,
        [np.array([2.0, 5.0, 8.0])],
        [np.array([[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]])],
        environment,
        position_std=2.0,
        waveform_std=0.5,
        disable_progress_bar=True,
    )
    reference = MarkReference(np.array([1.0, 0.0]), np.array([3.0, 2.0]))
    position_time = np.array([0.0, 1.0])
    trajectory = np.array([[5.0], [5.0]])
    spike_times, marks = np.array([0.5]), np.array([[-400.0, 1.5]])
    _, without = ircm_transform(model, 0, position_time, trajectory, spike_times, marks)
    u, v = ircm_transform(
        model,
        0,
        position_time,
        trajectory,
        spike_times,
        marks,
        mark_reference=reference,
    )
    ground = clusterless_kde.electrode_ground_intensity(model, 0, [[5.0]])[0]
    ratio = RATE_EPS_HZ / ground
    z = (marks[0] - reference.location) / reference.scale
    np.testing.assert_allclose(
        v[0, 0], ratio * student_t.cdf(z[0], 3.0) / (1 + ratio), **FLOAT32_RELATIVE
    )
    np.testing.assert_allclose(v[0, 1], student_t.cdf(z[1], 3.0), **FLOAT64_RELATIVE)
    assert abs(without[0, 1] - student_t.cdf(z[1], 3.0)) > BACKGROUND_EFFECT_MIN
    # The ground intensity gains the background rate.
    np.testing.assert_allclose(
        u, 1 - np.exp(-0.5 * (ground + RATE_EPS_HZ)), **FLOAT32_RELATIVE
    )
