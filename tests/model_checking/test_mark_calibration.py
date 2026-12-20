"""Held-out marks must be tested against a fitted conditional distribution."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import kstest, norm

from non_local_detector.model_checking.clusterless import interval_rescaling_transform
from tests.conftest import FLOAT64_ROUNDING

# The transform against its direct formula through exp and log: identical on
# CPU here, but libm differs between CPUs. Main's bound.
DIRECT_FORMULA_TOLERANCE = {"rtol": 1e-14, "atol": 1e-15}

# Kolmogorov-Smirnov p-value above which a calibrated transform passes.
SIGNIFICANCE_LEVEL = 0.001
# p-value below which a misspecified mark model must be rejected: the shift is
# 3 standard deviations over 4000 marks.
REJECTION_P_VALUE = 1e-100
# Correlation between sequential conditional CDFs over 5000 marks: sampling noise.
CALIBRATION_CORRELATION_MAX = 0.04
# Correlation left by a model that omits rho = 0.85: the effect it must show.
MISSPECIFICATION_EFFECT_MIN = 0.7
# numpy's allclose default: CDFs in another feature order must differ by more.
FEATURE_ORDER_TOLERANCE = {"rtol": 1e-5, "atol": 1e-8}
# The reference integrates the mixture density numerically with quad.
QUADRATURE_ATOL = 1e-7


def test_observed_marks_use_fixed_cdf_and_wrong_model_is_rejected():
    rng = np.random.default_rng(10)
    marks = rng.normal(size=(4000, 1))
    spikes = np.linspace(0.01, 0.99, len(marks))
    time = np.array([0.0, 1.0])

    def good(times, observed, order):
        return norm.cdf(observed)

    def bad(times, observed, order):
        return norm.cdf(observed - 3)

    _, correct = interval_rescaling_transform(time, spikes, marks, np.ones(2), good)
    _, wrong = interval_rescaling_transform(time, spikes, marks, np.ones(2), bad)
    assert kstest(correct[:, 0], "uniform").pvalue > SIGNIFICANCE_LEVEL
    assert kstest(wrong[:, 0], "uniform").pvalue < REJECTION_P_VALUE


def test_correlated_gaussian_uses_sequential_conditionals():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rho = 0.85
    covariance = np.array([[1.0, rho], [rho, 1.0]])
    rng = np.random.default_rng(32)
    marks = rng.multivariate_normal(np.zeros(2), covariance, size=5000)
    fitted = GaussianMixtureConditionalCDF([1.0], [[0.0, 0.0]], covariance[None])
    result = fitted(np.arange(len(marks)), marks, np.arange(2))
    expected = np.column_stack(
        (
            norm.cdf(marks[:, 0]),
            norm.cdf((marks[:, 1] - rho * marks[:, 0]) / np.sqrt(1 - rho * rho)),
        )
    )
    assert_allclose(result, expected, **FLOAT64_ROUNDING)
    assert abs(np.corrcoef(result.T)[0, 1]) < CALIBRATION_CORRELATION_MAX
    assert all(
        kstest(result[:, i], "uniform").pvalue > SIGNIFICANCE_LEVEL for i in range(2)
    )
    independent = GaussianMixtureConditionalCDF(
        [1.0], [[0.0, 0.0]], np.ones((1, 2)), covariance_type="diag"
    )
    misspecified = independent(np.arange(len(marks)), marks, np.arange(2))
    # Marginal uniformity alone cannot detect the omitted correlation.
    assert np.corrcoef(misspecified.T)[0, 1] > MISSPECIFICATION_EFFECT_MIN


def test_position_conditioning_matches_known_gaussian():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    position = np.array([-2.0, 0.0, 3.0])[:, None]
    marks = np.array([[-2.5], [0.2], [4.0]])
    covariance = np.array([[1.0, 1.5], [1.5, 2.61]])
    fitted = GaussianMixtureConditionalCDF(
        [1.0],
        [[0.0, 0.0]],
        covariance[None],
        n_position_dims=1,
        position_at_time=lambda times: position,
        batch_size=2,
    )
    actual = fitted(np.arange(3), marks, np.array([0]))
    assert_allclose(
        actual[:, 0],
        norm.cdf((marks[:, 0] - 1.5 * position[:, 0]) / 0.6),
        **FLOAT64_ROUNDING,
    )


def test_mixture_responsibilities_condition_on_prior_features_and_order():
    from scipy.special import logsumexp

    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    means = np.array([[-2.0, -1.0], [2.0, 1.0]])
    fitted = GaussianMixtureConditionalCDF(
        [0.4, 0.6], means, np.ones((2, 2)), "diag", batch_size=1
    )
    marks = np.array([[-1.8, -0.5], [1.5, 1.4], [0.0, 0.7]])
    result = fitted.transform(marks)
    log_weights = np.log([0.4, 0.6])[None] + norm.logpdf(
        marks[:, 0, None] - means[:, 0]
    )
    responsibilities = np.exp(log_weights - logsumexp(log_weights, axis=1)[:, None])
    expected_second = np.sum(
        responsibilities * norm.cdf(marks[:, 1, None] - means[:, 1]), axis=1
    )
    assert_allclose(result[:, 1], expected_second, **FLOAT64_ROUNDING)
    reversed_result = fitted.transform(marks, feature_order=[1, 0])
    assert not np.allclose(reversed_result, result[:, ::-1], **FEATURE_ORDER_TOLERANCE)
    _, callback_result = interval_rescaling_transform(
        np.array([0.0, 1.0]),
        np.array([0.1, 0.5, 0.9]),
        marks,
        np.ones(2),
        fitted,
        feature_order=[1, 0],
    )
    assert_allclose(callback_result, reversed_result, **FLOAT64_ROUNDING)


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_gmm_wrapper_snapshots_fitted_parameters_and_batches(covariance_type):
    from non_local_detector.likelihoods.gmm import (
        GaussianMixtureModel,
        compute_precision_cholesky,
    )
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    model = GaussianMixtureModel(n_components=2, covariance_type=covariance_type)
    model.weights_ = np.array([0.3, 0.7])
    model.means_ = np.array([[-2.0, -1.0], [2.0, 1.0]])
    covariance = {
        "full": np.array([np.eye(2), np.eye(2) * 2]),
        "tied": np.eye(2),
        "diag": np.array([[1.0, 1.0], [2.0, 2.0]]),
        "spherical": np.array([1.0, 2.0]),
    }[covariance_type]
    model.covariances_ = covariance
    model.precisions_chol_ = compute_precision_cholesky(covariance, covariance_type)
    fitted = GaussianMixtureConditionalCDF.from_gmm(model, batch_size=2)
    marks = np.random.default_rng(11).normal(size=(17, 2))
    expected = GaussianMixtureConditionalCDF.from_gmm(model, batch_size=17).transform(
        marks
    )
    assert_allclose(fitted.transform(marks), expected, **FLOAT64_ROUNDING)
    model.means_[:] = 1e3
    assert_allclose(fitted.transform(marks), expected, **FLOAT64_ROUNDING)
    assert not fitted.means.flags.writeable


def test_kde_position_weights_and_excluded_components():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    # A third zero-weight component cannot affect the fitted distribution.
    marks = np.array([[-2.0], [2.0], [100.0]])
    position = np.array([[-1.0], [1.0], [100.0]])
    fitted = GaussianMixtureConditionalCDF.from_kde(
        marks,
        0.5,
        weights=[0.2, 0.8, 0.0],
        encoding_positions=position,
        position_std=0.4,
        batch_size=1,
    )
    query_marks = np.array([[-1.0], [1.0]])
    query_position = np.array([[-0.7], [0.7]])
    component_probability = np.array([0.2, 0.8])[None] * norm.pdf(
        (query_position - position[:2].T) / 0.4
    )
    component_probability = (
        component_probability / component_probability.sum(axis=1)[:, None]
    )
    expected = np.sum(
        component_probability * norm.cdf((query_marks - marks[:2].T) / 0.5), axis=1
    )
    assert_allclose(
        fitted.transform(query_marks, given_positions=query_position)[:, 0],
        expected,
        **FLOAT64_ROUNDING,
    )
    assert len(fitted.weights) == 2


@pytest.mark.parametrize(
    "cdf",
    [
        np.zeros((3, 2)),
        np.full((3, 1), np.nan),
        np.full((3, 1), -0.1),
        np.full((3, 1), 1.1),
    ],
)
def test_invalid_fitted_cdf_outputs_raise(cdf):
    with pytest.raises(ValueError, match="conditional_mark_cdf"):
        interval_rescaling_transform(
            np.array([0.0, 1.0]),
            np.array([0.2, 0.4, 0.8]),
            np.zeros((3, 1)),
            np.ones(2),
            lambda times, marks, order: cdf,
        )


def test_zero_weight_component_parameters_do_not_enter_fitted_cdf():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    fitted = GaussianMixtureConditionalCDF(
        [1.0, 0.0], [[0.0], [np.nan]], [[1.0], [np.nan]], "diag"
    )
    marks = np.array([[-2.0], [0.0], [2.0]])
    assert_allclose(fitted.transform(marks), norm.cdf(marks), **FLOAT64_ROUNDING)


def test_mixture_utility_matches_reusable_conditional_cdf():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
        gaussian_mixture_rosenblatt_transform,
    )

    marks = np.array([[-2.0], [0.0], [2.0]])
    positions = np.array([[-1.0], [0.0], [1.0]])
    covariance = np.array([[[1.0, 0.5], [0.5, 1.0]]])
    expected = GaussianMixtureConditionalCDF(
        [1.0], [[0.0, 0.0]], covariance, n_position_dims=1
    ).transform(marks, given_positions=positions)
    actual = gaussian_mixture_rosenblatt_transform(
        marks, [1.0], [[0.0, 0.0]], covariance, given_positions=positions, batch_size=2
    )
    assert_allclose(actual, expected, **FLOAT64_ROUNDING)


def test_permutation_conditioning_cache_remains_bounded():
    from itertools import permutations

    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    fitted = GaussianMixtureConditionalCDF(
        [1.0], [[0.0, 0.0, 0.0, 0.0]], np.eye(4)[None]
    )
    marks = np.arange(8).reshape(2, 4) / 3
    for order in permutations(range(4)):
        transformed = fitted.transform(marks, feature_order=order)
        assert_allclose(transformed, norm.cdf(marks[:, order]), **FLOAT64_ROUNDING)
        assert len(fitted._recipes) == 1


def test_full_covariance_mixture_conditioned_on_position_matches_quadrature():
    """Three correlated components given 2-D positions, against quadrature.

    Every responsibility, conditional mean and conditional variance enters:
    F(m1 | x) and F(m2 | x, m1) are integrals of the joint mixture density.
    """
    from scipy.integrate import quad
    from scipy.stats import multivariate_normal

    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rng = np.random.default_rng(5)
    weights = np.array([0.2, 0.5, 0.3])
    means = rng.normal(0.0, 1.5, (3, 4))
    factors = rng.normal(size=(3, 4, 4))
    covariances = factors @ factors.transpose(0, 2, 1) + 0.5 * np.eye(4)
    fitted = GaussianMixtureConditionalCDF(
        weights, means, covariances, n_position_dims=2
    )
    positions = rng.normal(0.0, 1.0, (4, 2))
    marks = rng.normal(0.0, 1.5, (4, 2))
    actual = fitted.transform(marks, given_positions=positions)

    def density(indices, point):
        return sum(
            w * multivariate_normal.pdf(point, m[indices], c[np.ix_(indices, indices)])
            for w, m, c in zip(weights, means, covariances, strict=True)
        )

    for row, (x, m) in enumerate(zip(positions, marks, strict=True)):
        first = quad(lambda m1, x=x: density([0, 1, 2], [*x, m1]), -np.inf, m[0])[
            0
        ] / density([0, 1], x)
        second = quad(
            lambda m2, x=x, m=m: density([0, 1, 2, 3], [*x, m[0], m2]), -np.inf, m[1]
        )[0] / density([0, 1, 2], [*x, m[0]])
        assert_allclose(actual[row], [first, second], atol=QUADRATURE_ATOL)


def test_component_log_weights_condition_a_mark_mixture():
    """Per-query log weights reproduce the position-conditioned KDE mixture."""
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rng = np.random.default_rng(6)
    marks = rng.normal(size=(30, 2))
    positions = rng.uniform(0, 10, (30, 1))
    weights = rng.uniform(0.0, 1.0, 30)
    weights[:3] = 0.0
    queries = rng.normal(size=(7, 2))
    query_positions = rng.uniform(0, 10, (7, 1))
    expected = GaussianMixtureConditionalCDF.from_kde(
        marks,
        0.8,
        weights=weights,
        encoding_positions=positions,
        position_std=1.5,
    ).transform(queries, given_positions=query_positions)
    log_position = norm.logpdf(query_positions, positions.T, 1.5)
    mark_mixture = GaussianMixtureConditionalCDF(
        weights, marks, np.full(marks.shape, 0.8**2), "diag", batch_size=3
    )
    actual = mark_mixture.transform(
        queries, component_log_weights=lambda first, last: log_position[first:last]
    )
    assert_allclose(actual, expected, **FLOAT64_ROUNDING)


def test_covariances_symmetric_to_rounding_are_accepted():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    covariance = np.array([[[2.0, 0.5], [0.5 + 1e-14, 1.0]]])
    fitted = GaussianMixtureConditionalCDF([1.0], [[0.0, 0.0]], covariance)
    assert_allclose(
        fitted.covariances[0, 0, 1], fitted.covariances[0, 1, 0], **FLOAT64_ROUNDING
    )
    with pytest.raises(ValueError, match="symmetric"):
        GaussianMixtureConditionalCDF(
            [1.0], [[0.0, 0.0]], np.array([[[2.0, 0.5], [0.6, 1.0]]])
        )


def _direct_sequential_cdfs(weights, means, covariances, marks, positions, order):
    """Sequential conditional CDFs of a full-covariance mixture, one row at a time.

    Conditions each component's Gaussian on the position and the earlier
    features in ``order`` by the Schur complement, in NumPy float64.
    """
    from scipy.special import logsumexp
    from scipy.stats import multivariate_normal

    n_position_dims = positions.shape[1]
    result = np.empty(marks.shape)
    for row, (x, m) in enumerate(zip(positions, marks, strict=True)):
        values = np.concatenate((x, m))
        prefix = list(range(n_position_dims))
        for feature, coordinate in enumerate(n_position_dims + np.asarray(order)):
            log_weights, cdfs = [], []
            for w, mean, cov in zip(weights, means, covariances, strict=True):
                if prefix:
                    log_density = multivariate_normal.logpdf(
                        values[prefix], mean[prefix], cov[np.ix_(prefix, prefix)]
                    )
                    gain = np.linalg.solve(
                        cov[np.ix_(prefix, prefix)], cov[prefix, coordinate]
                    )
                    conditional_mean = mean[coordinate] + gain @ (
                        values[prefix] - mean[prefix]
                    )
                    variance = (
                        cov[coordinate, coordinate] - gain @ cov[prefix, coordinate]
                    )
                else:
                    log_density = 0.0
                    conditional_mean = mean[coordinate]
                    variance = cov[coordinate, coordinate]
                log_weights.append(np.log(w) + log_density)
                cdfs.append(
                    norm.cdf(values[coordinate], conditional_mean, np.sqrt(variance))
                )
            log_weights = np.asarray(log_weights)
            result[row, feature] = np.sum(
                np.exp(log_weights - logsumexp(log_weights)) * np.asarray(cdfs)
            )
            prefix.append(int(coordinate))
    return result


@pytest.mark.parametrize("covariance_type", ["full", "diag"])
@pytest.mark.parametrize("batch_size", [1, 7, 64])
def test_sequential_cdfs_equal_a_direct_evaluation(covariance_type, batch_size):
    """The compiled blocks equal a row-by-row NumPy evaluation of the mixture.

    Queries far from every component (relative weights below 1e-200 after a
    few features) exercise the log-space normalization.
    """
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rng = np.random.default_rng(12)
    n_components, n_position_dims, n_features = 9, 2, 4
    n_dims = n_position_dims + n_features
    weights = rng.uniform(0.1, 1.0, n_components)
    means = rng.normal(0.0, 2.0, (n_components, n_dims))
    if covariance_type == "full":
        factors = rng.normal(size=(n_components, n_dims, n_dims))
        covariances = factors @ factors.transpose(0, 2, 1) + 0.5 * np.eye(n_dims)
        fitted_covariances = covariances
    else:
        fitted_covariances = rng.uniform(0.3, 2.0, (n_components, n_dims))
        covariances = np.stack([np.diag(c) for c in fitted_covariances])
    positions = rng.normal(0.0, 2.0, (23, n_position_dims))
    marks = rng.normal(0.0, 2.0, (23, n_features))
    marks[:3] += 40.0
    order = np.array([2, 0, 3, 1])
    fitted = GaussianMixtureConditionalCDF(
        weights,
        means,
        fitted_covariances,
        covariance_type,
        n_position_dims=n_position_dims,
        batch_size=batch_size,
    )
    actual = fitted.transform(marks, feature_order=order, given_positions=positions)
    expected = _direct_sequential_cdfs(
        weights / weights.sum(), means, covariances, marks, positions, order
    )
    assert_allclose(actual, expected, **FLOAT64_ROUNDING)


def test_array_component_log_weights_apply_to_every_row():
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rng = np.random.default_rng(13)
    marks = rng.normal(size=(6, 2))
    log_weights = rng.normal(0.0, 30.0, 6)
    # Zero-weight components are dropped; the log weights still index the
    # components passed to the constructor.
    weights = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    fitted = GaussianMixtureConditionalCDF(
        weights, marks, np.full(marks.shape, 0.7**2), "diag", batch_size=4
    )
    queries = rng.normal(size=(9, 2))
    expected = fitted.transform(
        queries,
        component_log_weights=lambda first, last: np.broadcast_to(
            log_weights, (last - first, 6)
        ),
    )
    actual = fitted.transform(queries, component_log_weights=log_weights)
    assert_allclose(actual, expected, **DIRECT_FORMULA_TOLERANCE)
    kept = weights > 0
    direct = GaussianMixtureConditionalCDF(
        np.exp(log_weights[kept] - log_weights[kept].max()),
        marks[kept],
        np.full((kept.sum(), 2), 0.7**2),
        "diag",
    ).transform(queries)
    assert_allclose(actual, direct, **FLOAT64_ROUNDING)
    with pytest.raises(ValueError, match="one log weight per component"):
        fitted.transform(queries, component_log_weights=log_weights[:5])


def test_rows_without_conditioning_mass_raise():
    """A row whose every component has zero weight has no conditional CDF."""
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    fitted = GaussianMixtureConditionalCDF(
        [1.0, 1.0], [[0.0], [1.0]], [[1.0], [1.0]], "diag"
    )
    log_weights = np.array([[0.0, 0.0], [-np.inf, -np.inf]])
    with pytest.raises(ValueError, match="float64 numerical range"):
        fitted.transform(
            np.zeros((2, 1)),
            component_log_weights=lambda first, last: log_weights[first:last],
        )


def test_background_reference_mixes_into_the_sequential_cdfs():
    """A Student-t background with mass ratio r mixes as (f + r q) / (1 + r)."""
    from scipy.stats import t as student_t

    from non_local_detector.likelihoods.mark_reference import MarkReference
    from non_local_detector.model_checking.clusterless import (
        GaussianMixtureConditionalCDF,
    )

    rng = np.random.default_rng(14)
    weights = np.array([0.2, 0.5, 0.3])
    means = rng.normal(0.0, 2.0, (3, 2))
    variances = rng.uniform(0.5, 2.0, (3, 2))
    reference = MarkReference(np.array([0.5, -1.0]), np.array([3.0, 2.0]), 3.0)
    marks = rng.normal(0.0, 3.0, (8, 2))
    marks[0] = [40.0, -35.0]  # far from every component
    log_ratio = rng.normal(-2.0, 3.0, 8)
    fitted = GaussianMixtureConditionalCDF(weights, means, variances, "diag")
    actual = fitted.transform(
        marks, background=reference, background_log_ratio=log_ratio
    )

    def background(feature, x):
        z = (x - reference.location[feature]) / reference.scale[feature]
        return student_t.pdf(z, 3.0) / reference.scale[feature], student_t.cdf(z, 3.0)

    expected = np.empty(marks.shape)
    for row, mark in enumerate(marks):
        component = weights.copy()
        other = np.exp(log_ratio[row])
        for feature in range(2):
            std = np.sqrt(variances[:, feature])
            density, cdf = background(feature, mark[feature])
            expected[row, feature] = (
                np.sum(component * norm.cdf(mark[feature], means[:, feature], std))
                + other * cdf
            ) / (component.sum() + other)
            component = component * norm.pdf(mark[feature], means[:, feature], std)
            other = other * density
    assert_allclose(actual, expected, **FLOAT64_ROUNDING)
    alone = fitted.transform(marks, background=reference, background_log_ratio=np.inf)
    assert_allclose(
        alone,
        student_t.cdf((marks - reference.location) / reference.scale, 3.0),
        **FLOAT64_ROUNDING,
    )
    np.testing.assert_array_equal(
        fitted.transform(marks, background=reference, background_log_ratio=-np.inf),
        fitted.transform(marks),
    )
