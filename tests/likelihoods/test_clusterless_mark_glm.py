"""Clusterless mark-mixture GLM: lambda_e(x, m) = sum_k lambda_ek(x) N(m; mu_ek, S_ek).

Each electrode's marks are fit by a Dirichlet-process variational Bayes Gaussian
mixture, which sets the number of components; each component's rate map is a
Poisson GLM fit to the spikes' component responsibilities.
"""

from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.mixture import BayesianGaussianMixture  # type: ignore[import-untyped]
from sklearn.utils import parallel as sklearn_parallel  # type: ignore[import-untyped]

from non_local_detector.encoding_time import prepare_encoding_support
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    clusterless_mark_glm,
)
from non_local_detector.likelihoods.clusterless_mark_glm import (
    MarkMixture,
    _map_in_threads,
    fit_clusterless_mark_glm_encoding_model,
    fit_mark_mixture,
    mark_reference_scale,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    padded_sample_count,
)
from non_local_detector.likelihoods.mark_reference import (
    background_log_intensity,
    background_rate,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
    make_spline_predict_matrix,
)
from tests.conftest import em_stops_at_max_iter
from tests.likelihoods.conftest import training_mark_references

DT = 0.002
MARK_STD = 4.0


def _spikes(rng, time, rate):
    """Bernoulli spikes per sample, jittered within the sample's bin."""
    is_spike = rng.random(time.size) < rate * DT
    return np.sort(time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum()))


def _simulate(rng, time, position, units):
    """Spike times and 4-D marks per electrode.

    units : list of (electrode, mark_mean, rate_function)
    """
    n_electrodes = 1 + max(unit[0] for unit in units)
    times = [[] for _ in range(n_electrodes)]
    marks = [[] for _ in range(n_electrodes)]
    for electrode, mark_mean, rate in units:
        spike_times = _spikes(rng, time, rate(position))
        times[electrode].append(spike_times)
        marks[electrode].append(
            mark_mean + MARK_STD * rng.standard_normal((spike_times.size, 4))
        )
    spike_times, features = [], []
    for electrode_times, electrode_marks in zip(times, marks, strict=True):
        if not electrode_times:
            spike_times.append(np.zeros(0))
            features.append(np.zeros((0, 4)))
            continue
        t = np.concatenate(electrode_times)
        order = np.argsort(t)
        spike_times.append(t[order])
        features.append(np.concatenate(electrode_marks)[order])
    return spike_times, features


def _gaussian_field(center, width=5.0, peak=15.0, baseline=0.5):
    center = np.atleast_1d(np.asarray(center, float))

    def rate(position):
        position = position.reshape(len(position), -1)
        distance2 = np.sum((position - center) ** 2, axis=1)
        return baseline + peak * np.exp(-0.5 * distance2 / width**2)

    return rate


@pytest.fixture(scope="module")
def track_1d():
    """Back-and-forth runs on a 100 cm track; two tetrodes with three units each."""
    rng = np.random.default_rng(0)
    time = np.arange(0.0, 300.0, DT)
    position = (50.0 + 48.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    means = [np.full(4, value) for value in (60.0, 100.0, 140.0)]
    units = [
        (0, means[0], _gaussian_field(20.0)),
        (0, means[1], _gaussian_field(50.0)),
        (0, means[2], _gaussian_field(80.0)),
        (1, means[0], _gaussian_field(35.0)),
        (1, means[1], _gaussian_field(65.0)),
        (1, means[2], _gaussian_field(10.0, peak=8.0)),
    ]
    spike_times, features = _simulate(rng, time, position, units)
    environment = Environment(place_bin_size=2.0).fit_place_grid(position)
    encoding = fit_clusterless_mark_glm_encoding_model(
        time, position, spike_times, features, environment, disable_progress_bar=True
    )
    return {
        "time": time,
        "position": position,
        "spike_times": spike_times,
        "features": features,
        "environment": environment,
        "units": units,
        "encoding": encoding,
        "mark_reference": training_mark_references(
            time, spike_times, features, mark_reference_scale()
        ),
    }


def _unit_rate_maps(encoding, electrode, unit_means):
    """Rate map of each unit: the summed maps of the components nearest its mark."""
    mixture = encoding["mark_mixtures"][electrode]
    rates = np.exp(np.asarray(encoding["log_rate_maps"][electrode]))
    nearest = np.argmin(
        np.linalg.norm(mixture.means[:, None] - np.asarray(unit_means)[None], axis=2),
        axis=1,
    )
    return [rates[:, nearest == unit].sum(axis=1) for unit in range(len(unit_means))]


def _component_log_density(mixture, marks):
    """log N(m; mu_k, S_k) per spike and component, from the stored precisions."""
    columns = []
    for mean, precision_cholesky in zip(
        mixture.means, mixture.precisions_cholesky, strict=True
    ):
        precision = precision_cholesky @ precision_cholesky.T
        columns.append(
            multivariate_normal(mean, np.linalg.inv(precision)).logpdf(marks)
        )
    return np.stack(columns, axis=-1).reshape(len(marks), -1)


def test_registered_with_its_mark_reference_scale():
    record = _CLUSTERLESS_ALGORITHMS["clusterless_mark_glm"]
    assert record.mark_reference_scale is not None
    assert record.mark_reference_scale(mark_reg_covar=4.0) == pytest.approx(2.0)


def test_thread_pool_workers_find_scikit_learns_threadpool_controller_built(
    monkeypatch,
):
    """The pool builds scikit-learn's threadpoolctl controller before its workers run.

    scikit-learn builds the controller on first use, such as a worker's first
    k-means fit. On Linux, building it runs a Python callback while holding
    the dynamic loader's lock, which deadlocks with a worker that holds the
    GIL and waits for that lock (NumPy takes it to decide whether it may reuse
    a temporary array).
    """
    monkeypatch.setattr(sklearn_parallel, "_threadpool_controller", None)
    built_when_worker_ran = _map_in_threads(
        lambda _: sklearn_parallel._threadpool_controller is not None, range(4)
    )
    assert built_when_worker_ran == [True] * 4


def test_mark_mixture_selects_the_number_of_components():
    """Three separated clusters fit with a 16-component cap keep three components."""
    rng = np.random.default_rng(1)
    marks = np.concatenate(
        [
            center + MARK_STD * rng.standard_normal((600, 4))
            for center in (0.0, 60.0, 120.0)
        ]
    )
    mixture = fit_mark_mixture(marks, np.ones(len(marks)), n_components=16)
    assert np.sum(mixture.weights > 0.02) == 3
    np.testing.assert_allclose(mixture.weights.sum(), 1.0)


def test_single_spike_mixture_is_a_regularized_gaussian_at_its_mark():
    mark = np.array([[10.0, 20.0, 30.0, 40.0]])
    mixture = fit_mark_mixture(
        np.vstack([mark, mark + 5.0]), np.array([0.5, 0.0]), reg_covar=4.0
    )
    assert mixture.n_components == 1
    np.testing.assert_array_equal(mixture.means, mark)
    covariance = np.linalg.inv(
        mixture.precisions_cholesky[0] @ mixture.precisions_cholesky[0].T
    )
    np.testing.assert_allclose(covariance, 4.0 * np.eye(4))


def test_responsibilities_of_overlapping_components_match_scipy():
    """Two overlapping, correlated components with unequal weights: each
    responsibility is ``w_k N(m; mu_k, S_k)`` normalized over components."""
    weights = np.array([0.85, 0.15])
    means = np.array([[0.0, 0.0], [2.0, 1.0]])
    covariances = np.array([[[4.0, 3.0], [3.0, 5.0]], [[9.0, -4.0], [-4.0, 6.0]]])
    # (m - mu) @ L is standard normal for L = inv(chol(S)).T.
    precisions_cholesky = np.stack(
        [np.linalg.inv(np.linalg.cholesky(c)).T for c in covariances]
    )
    mixture = MarkMixture(
        weights=weights, means=means, precisions_cholesky=precisions_cholesky
    )
    marks = np.random.default_rng(0).normal(0.0, 3.0, (500, 2))

    log_joint = np.stack(
        [
            np.log(w) + multivariate_normal(m, c).logpdf(marks)
            for w, m, c in zip(weights, means, covariances, strict=True)
        ],
        axis=1,
    )
    expected = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    # The components overlap: for 43% of the marks neither responsibility is
    # below 0.1, so the weights and log-determinants decide them.
    assert np.mean(expected.min(axis=1) > 0.1) > 0.4
    # Observed float64 difference: 2.9e-15.
    np.testing.assert_allclose(
        mixture.responsibilities(marks), expected, rtol=0, atol=3e-14
    )


def test_soft_cell_counts_sum_each_spikes_shares_split_by_responsibility(
    monkeypatch,
):
    """Each spike's left and right shares, split by its responsibilities, are
    summed into its samples' cells, electrode by electrode; samples outside the
    support (index -1) add nothing. Blocks of 7 spikes split the 50 spikes
    unevenly."""
    monkeypatch.setattr(clusterless_mark_glm, "_SOFT_COUNT_BLOCK", 7)
    rng = np.random.default_rng(3)
    n_samples, n_cells = 40, 9
    cell = rng.integers(n_cells, size=n_samples)
    events = []
    for n_components in (2, 3):
        mixture = MarkMixture(
            weights=rng.dirichlet(np.ones(n_components)),
            means=rng.normal(size=(n_components, 2)),
            precisions_cholesky=np.tile(np.eye(2), (n_components, 1, 1)),
        )
        marks = rng.normal(size=(50, 2))
        left = rng.integers(-1, n_samples, size=50)
        right = rng.integers(-1, n_samples, size=50)
        left_share = rng.uniform(size=50)
        events.append((mixture, marks, left, right, left_share, 1.0 - left_share))

    expected = []
    for mixture, marks, left, right, left_share, right_share in events:
        resp = mixture.responsibilities(marks)
        counts = np.zeros((mixture.n_components, n_cells))
        for spike in range(len(marks)):
            for sample, share in (
                (left[spike], left_share[spike]),
                (right[spike], right_share[spike]),
            ):
                if sample >= 0:
                    counts[:, cell[sample]] += share * resp[spike]
        expected.append(counts)

    got = clusterless_mark_glm._soft_cell_counts(events)(cell, n_cells)
    np.testing.assert_allclose(got, np.concatenate(expected), rtol=1e-12, atol=1e-15)


def test_mark_mixture_spikes_count_by_their_weight():
    """Two equal-size clusters, one weighted 1/4, get mixture weights 4 : 1."""
    rng = np.random.default_rng(2)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((2000, 4)) for center in (0.0, 80.0)]
    )
    weights = np.repeat([1.0, 0.25], 2000)
    mixture = fit_mark_mixture(marks, weights, n_components=8)
    near_first = np.linalg.norm(mixture.means, axis=1) < 40.0
    ratio = mixture.weights[near_first].sum() / mixture.weights[~near_first].sum()
    assert ratio == pytest.approx(4.0, rel=0.05)


def test_integer_weights_equal_replicated_spikes():
    rng = np.random.default_rng(7)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((300, 4)) for center in (0.0, 60.0)]
    )
    copies = rng.integers(1, 4, len(marks))
    weighted = fit_mark_mixture(marks, copies.astype(float), n_components=8)
    replicated = fit_mark_mixture(
        np.repeat(marks, copies, axis=0), np.ones(copies.sum()), n_components=8
    )
    assert weighted.n_components == replicated.n_components
    order_w = np.argsort(weighted.means[:, 0])
    order_r = np.argsort(replicated.means[:, 0])
    np.testing.assert_allclose(
        weighted.weights[order_w], replicated.weights[order_r], atol=2e-3
    )
    # Measured max|diff| 6.5e-7 on means up to 60; ignoring the weights moves
    # the means by a sizable fraction of MARK_STD.
    np.testing.assert_allclose(
        weighted.means[order_w], replicated.means[order_r], atol=5e-5
    )


def _capture_variational_fits(monkeypatch):
    """Record the arguments and result of every variational fit."""
    calls = []
    original = clusterless_mark_glm._fit_variational_mixture

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(clusterless_mark_glm, "_fit_variational_mixture", spy)
    return calls


def test_convergence_tolerance_is_per_weighted_spike(monkeypatch):
    """The variational bound is a sum over spikes, so the tolerance is scaled
    by the total weight: fits of any size stop at the same change per spike."""
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(11)
    for n in (200, 2000):
        marks = rng.standard_normal((n, 2))
        fit_mark_mixture(marks, np.full(n, 0.5), n_components=2, tol=1e-4)
    assert len(calls) == 2
    for (args, _, _), n in zip(calls, (200, 2000), strict=True):
        assert float(args[6]) == pytest.approx(1e-4 * 0.5 * n)


@pytest.mark.parametrize(
    ("backend", "n_spikes", "shared_n_spikes", "expected_rows"),
    [
        # On an accelerator, a fit of up to the shared count has the rows of
        # a fit at it.
        ("gpu", 150, 20_000, 20_480),
        ("gpu", 3_000, 20_000, 20_480),
        # The count may be a NumPy integer.
        ("gpu", 150, np.int64(1_000), 1_024),
        # Without a shared count, or above it, a fit keeps its own padded size.
        ("gpu", 150, None, 160),
        ("gpu", 25_000, 20_000, 28_672),
        # On the CPU a compiled fit's time and memory grow with its padded
        # rows, and the electrodes' fits run at once, so small fits stay small.
        ("cpu", 150, 20_000, 160),
        ("cpu", 3_000, 20_000, 3_072),
    ],
)
def test_padded_spike_count_is_shared_only_on_an_accelerator(
    use_backend, monkeypatch, backend, n_spikes, shared_n_spikes, expected_rows
):
    """The compiled fit depends on the padded spike count, so fits of
    different sizes (the tiles of a probe shank, the folds of a session)
    share it only if they are padded to one size."""
    use_backend(backend)
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(5)
    marks = rng.standard_normal((n_spikes, 2))
    fit_mark_mixture(
        marks,
        np.ones(n_spikes),
        n_components=2,
        max_spikes=1_000_000,
        shared_n_spikes=shared_n_spikes,
    )
    ((args, _, _),) = calls
    assert args[0].shape == (expected_rows, 2)
    # Padding rows carry no weight.
    np.testing.assert_array_equal(np.asarray(args[1])[n_spikes:], 0.0)


def _weights_with_positive(n_positive, n_zero=0):
    return np.concatenate([np.ones(n_positive), np.zeros(n_zero)])


@pytest.mark.parametrize(
    ("backend", "max_spikes", "positive_counts", "expected"),
    [
        # The fits at or under the cap (1,000) pad to the largest of them;
        # the 5,000-spike fit neither sets it nor is padded to it.
        ("gpu", 20_000, (150, 500, 5_000), 500),
        # A fit uses at most max_spikes spikes, so with a lower max_spikes
        # every fit is under the cap.
        ("gpu", 800, (150, 500, 5_000), 800),
        ("gpu", 20_000, (5_000, 6_000), 0),
        ("gpu", 20_000, (), 0),
        # On the CPU every fit keeps its own size.
        ("cpu", 20_000, (150, 500, 5_000), 0),
    ],
)
def test_shared_mark_fit_spike_count(
    use_backend, monkeypatch, backend, max_spikes, positive_counts, expected
):
    """The shared count is ``shared_sample_count`` of the spikes each fit
    uses: its positive-weight spikes, at most ``max_spikes``."""
    use_backend(backend)
    monkeypatch.setattr(clusterless_mark_glm, "DEFAULT_MARK_FIT_MAX_SPIKES", 1_000)
    # Zero-weight spikes are not fitted, so they do not count.
    spike_weights = [_weights_with_positive(n, n_zero=700) for n in positive_counts]
    assert (
        clusterless_mark_glm._shared_mark_fit_spike_count(
            spike_weights, max_spikes=max_spikes
        )
        == expected
    )


def test_accelerator_fits_of_different_spike_counts_share_one_compiled_fit(
    accelerator_backend,
):
    """Every argument of the variational fit, not only the marks, has to have
    the same shape and type for two fits to share a compiled program."""
    variational_fit = clusterless_mark_glm._fit_variational_mixture
    variational_fit.clear_cache()
    rng = np.random.default_rng(5)
    spike_counts = (150, 3_000)
    shared_n_spikes = clusterless_mark_glm._shared_mark_fit_spike_count(
        [np.ones(n_spikes) for n_spikes in spike_counts], max_spikes=20_000
    )
    for n_spikes in spike_counts:
        marks = rng.standard_normal((n_spikes, 2))
        fit_mark_mixture(
            marks, np.ones(n_spikes), n_components=2, shared_n_spikes=shared_n_spikes
        )
    assert variational_fit._cache_size() == 1


def test_padding_to_the_shared_spike_count_changes_a_fit_only_by_rounding(
    accelerator_backend,
):
    """Without a shared count the fit is padded to its own size; with the
    default cap as the shared count it is padded to that. The spikes and
    labels are the same."""
    rng = np.random.default_rng(6)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((400, 4)) for center in (0.0, 60.0)]
    )
    weights = rng.uniform(0.5, 1.5, len(marks))
    own_size = fit_mark_mixture(marks, weights, n_components=8)
    shared_size = fit_mark_mixture(
        marks,
        weights,
        n_components=8,
        shared_n_spikes=clusterless_mark_glm.DEFAULT_MARK_FIT_MAX_SPIKES,
    )
    assert own_size.n_components == shared_size.n_components
    # Measured max|diff|: 0 on a CPU; 2e-14 (means up to 60) and 1e-14
    # (precision factors) on an A100.
    np.testing.assert_allclose(shared_size.weights, own_size.weights, rtol=1e-9)
    np.testing.assert_allclose(shared_size.means, own_size.means, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        shared_size.precisions_cholesky,
        own_size.precisions_cholesky,
        rtol=1e-8,
        atol=1e-10,
    )


def _electrodes_of_spread_spike_counts(track_1d):
    """The track's two electrodes thinned and in full: four spike counts."""
    (times_0, times_1), (marks_0, marks_1) = (
        track_1d["spike_times"],
        track_1d["features"],
    )
    return (
        [times_0[::8], times_1[::4], times_0, times_1],
        [marks_0[::8], marks_1[::4], marks_0, marks_1],
    )


def _mark_fit_rows(track_1d, monkeypatch):
    """(padded, fitted) spikes of each electrode's mark-mixture fit."""
    calls = _capture_variational_fits(monkeypatch)
    spike_times, features = _electrodes_of_spread_spike_counts(track_1d)
    fit_clusterless_mark_glm_encoding_model(
        track_1d["time"],
        track_1d["position"],
        spike_times,
        features,
        track_1d["environment"],
        disable_progress_bar=True,
    )
    rows = [
        (args[0].shape[0], int(np.count_nonzero(np.asarray(args[1]))))
        for args, _, _ in calls
    ]
    assert len(rows) == len(spike_times)
    return rows


def test_accelerator_electrodes_above_the_cap_keep_their_own_size(
    accelerator_backend, monkeypatch, track_1d
):
    """An electrode with more spikes than the cap neither sets the others'
    shared size nor is padded to it: the electrodes at or under the cap pad
    to the largest of their sizes, and those above keep their own."""
    cap = 500
    monkeypatch.setattr(clusterless_mark_glm, "DEFAULT_MARK_FIT_MAX_SPIKES", cap)
    rows = _mark_fit_rows(track_1d, monkeypatch)
    fitted = [n_fitted for _, n_fitted in rows]
    under_cap = [n for n in fitted if n <= cap]
    assert 2 <= len(under_cap) < len(fitted)
    shared_size = padded_sample_count(max(under_cap))
    assert shared_size < padded_sample_count(cap)
    for n_padded, n_fitted in rows:
        expected = shared_size if n_fitted <= cap else padded_sample_count(n_fitted)
        assert n_padded == expected, rows


def test_cpu_electrodes_keep_their_own_sizes(use_backend, monkeypatch, track_1d):
    use_backend("cpu")
    rows = _mark_fit_rows(track_1d, monkeypatch)
    for n_padded, n_fitted in rows:
        assert n_padded == padded_sample_count(n_fitted)


def _three_cluster_marks(seed):
    """Weighted marks in three well-separated clusters of 300 spikes."""
    rng = np.random.default_rng(seed)
    marks = np.concatenate(
        [
            center + MARK_STD * rng.standard_normal((300, 4))
            for center in (0.0, 60.0, -40.0)
        ]
    )
    return marks, rng.uniform(0.5, 1.5, len(marks))


@pytest.mark.parametrize("n_components", [1, 3, 8])
def test_components_beyond_the_fitted_ones_change_a_fit_only_by_rounding(
    monkeypatch, n_components
):
    """A variational fit compiled for 16 components that fits fewer gives the
    others no responsibility and no weight, and stops at the same iteration
    with the same mixture as the fit compiled for the fitted count."""
    calls = _capture_variational_fits(monkeypatch)
    marks, weights = _three_cluster_marks(seed=8)
    fit_mark_mixture(marks, weights, n_components=n_components)
    ((args, kwargs, own),) = calls
    assert kwargs["n_components"] == n_components
    with clusterless_mark_glm._float64_context():
        compiled_for_more = jax.device_get(
            clusterless_mark_glm._fit_variational_mixture(
                *args, n_components=16, max_iter=kwargs["max_iter"]
            )
        )
    own = jax.device_get(own)

    assert compiled_for_more.n_iter == own.n_iter
    assert compiled_for_more.converged == own.converged
    # Measured on CPUs and an A100: the bound within 5e-16 and the counts
    # within 5e-15 relative, the weights within 3e-16 and the mixture's arrays
    # within 6e-13 (concentrations of several hundred).
    np.testing.assert_allclose(
        compiled_for_more.lower_bound, own.lower_bound, rtol=1e-11
    )
    for name in ("weights", "counts"):
        got = getattr(compiled_for_more, name)
        np.testing.assert_allclose(
            got[:n_components], getattr(own, name), rtol=1e-9, atol=1e-12
        )
        np.testing.assert_array_equal(got[n_components:], 0.0)
    for name, expected in own.mixture._asdict().items():
        got = getattr(compiled_for_more.mixture, name)
        assert np.all(np.isfinite(got)), name
        np.testing.assert_allclose(
            got[:n_components], expected, rtol=1e-9, atol=1e-9, err_msg=name
        )


def test_components_beyond_the_fitted_ones_are_finite_with_a_singular_prior(
    monkeypatch,
):
    """Marks that sum to zero across channels (a common average reference)
    have a singular covariance prior, which rounding can leave slightly
    indefinite. A fitted component adds its spikes and the regularization to
    the prior. A component beyond the fitted ones adds nothing, so it must
    not factor the prior: its NaN would fail the fit under ``jax_debug_nans``."""
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(12)
    centers = rng.uniform(-60.0, 60.0, size=(3, 4))
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((300, 4)) for center in centers]
    )
    marks -= marks.mean(axis=1, keepdims=True)
    fit_mark_mixture(marks, rng.uniform(0.5, 1.5, len(marks)), n_components=3)
    ((args, kwargs, _),) = calls
    # The prior's zero eigenvalue (the common mode), pushed just below zero.
    n_features = marks.shape[1]
    indefinite_prior = np.asarray(args[3]) - 1e-6 / n_features
    assert np.linalg.eigvalsh(indefinite_prior)[0] < 0.0

    with clusterless_mark_glm._float64_context(), jax.debug_nans(True):
        args = (*args[:3], jnp.asarray(indefinite_prior), *args[4:])
        own, compiled_for_more = (
            jax.device_get(
                clusterless_mark_glm._fit_variational_mixture(
                    *args, n_components=n_compiled, max_iter=kwargs["max_iter"]
                )
            )
            for n_compiled in (3, 16)
        )

    for name, expected in own.mixture._asdict().items():
        got = getattr(compiled_for_more.mixture, name)
        assert np.all(np.isfinite(got)), name
        np.testing.assert_allclose(
            got[:3], expected, rtol=1e-9, atol=1e-9, err_msg=name
        )


@pytest.mark.parametrize(
    ("backend", "n_spikes", "n_components", "expected_compiled", "expected_fitted"),
    [
        # On an accelerator, every fit of up to the shared count is compiled
        # for it, and a larger fit for its own count.
        ("gpu", 900, 2, 8, 2),
        ("gpu", 900, 8, 8, 8),
        ("gpu", 900, 12, 12, 12),
        # Fewer spikes than components fit one component per spike.
        ("gpu", 3, 5, 8, 3),
        # The count may be a NumPy integer, as from a sweep over an array.
        ("gpu", 900, np.int64(8), 8, 8),
        # The CPU does not share spike counts, so a shared component count
        # would save no compile there.
        ("cpu", 900, 2, 2, 2),
    ],
)
def test_component_count_is_shared_only_on_an_accelerator(
    monkeypatch, backend, n_spikes, n_components, expected_compiled, expected_fitted
):
    """The compiled fit depends on the component count, so fits of different
    counts (the tiles of a probe shank share one electrode's components by
    their spikes) share it only if they are compiled for one count."""
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    calls = _capture_variational_fits(monkeypatch)
    marks, weights = _three_cluster_marks(seed=9)
    mixture = fit_mark_mixture(
        marks[:n_spikes],
        weights[:n_spikes],
        n_components=n_components,
        shared_n_components=8,
    )
    ((args, kwargs, fit),) = calls
    assert kwargs["n_components"] == expected_compiled
    # The compiled fit is cached per type of the count as well as its value.
    assert type(kwargs["n_components"]) is int
    assert int(args[7]) == expected_fitted
    assert fit.weights.shape == (expected_compiled,)
    assert mixture.n_components <= expected_fitted


def test_accelerator_fits_of_different_component_counts_share_one_compiled_fit(
    accelerator_backend,
):
    """Sharing the component count changes a fit only by rounding: with or
    without it the spikes, labels and Dirichlet-process concentration
    (one over the fit's own component count) are the same."""
    variational_fit = clusterless_mark_glm._fit_variational_mixture
    marks, weights = _three_cluster_marks(seed=10)
    own_count = {
        n_components: fit_mark_mixture(marks, weights, n_components=n_components)
        for n_components in (1, 3, 8)
    }
    variational_fit.clear_cache()
    for n_components, expected in own_count.items():
        shared = fit_mark_mixture(
            marks, weights, n_components=n_components, shared_n_components=8
        )
        assert shared.n_components == expected.n_components
        # Measured max|diff| on CPUs and an A100: 2e-16 (weights), 6e-14
        # (means up to 60), 7e-16 (precision factors).
        np.testing.assert_allclose(shared.weights, expected.weights, rtol=1e-9)
        np.testing.assert_allclose(shared.means, expected.means, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            shared.precisions_cholesky,
            expected.precisions_cholesky,
            rtol=1e-8,
            atol=1e-10,
        )
    assert variational_fit._cache_size() == 1


@pytest.mark.parametrize(
    ("backend", "expected_width"),
    [
        ("gpu", 8),
        # The CPU does not share spike counts, so a shared feature count
        # would save no compile there.
        ("cpu", 4),
    ],
)
def test_feature_count_is_shared_only_on_an_accelerator(
    monkeypatch, backend, expected_width
):
    """The compiled fit depends on the mark width, so electrodes with a few
    features fewer share it only if their marks are padded to one width."""
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    calls = _capture_variational_fits(monkeypatch)
    marks, weights = _three_cluster_marks(seed=9)
    mixture = fit_mark_mixture(marks, weights, n_components=3, shared_n_features=8)
    ((args, _, fit),) = calls
    assert args[0].shape[1] == expected_width
    assert args[3].shape == (expected_width, expected_width)
    assert int(args[8]) == 4
    assert fit.mixture.means.shape[1] == expected_width
    # The mixture is over the marks' own features.
    assert mixture.means.shape[1] == 4
    assert mixture.precisions_cholesky.shape[1:] == (4, 4)


def test_padding_features_changes_a_variational_fit_only_by_rounding(
    accelerator_backend, monkeypatch
):
    """Zero padding features, with an identity prior covariance, change no
    fitted feature's parameters beyond rounding: the terms that count the
    features count only the fitted ones. Counting the padding features
    instead changes the responsibilities through the degrees of freedom,
    which grow with each component's mass, so the fit would differ."""
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(12)
    n_features = 3
    marks = np.concatenate(
        [
            center + MARK_STD * rng.standard_normal((300, n_features))
            for center in (0.0, 30.0, -20.0, 45.0)
        ]
    )
    weights = rng.uniform(0.5, 1.5, len(marks))
    own_width = fit_mark_mixture(marks, weights, n_components=8)
    padded = fit_mark_mixture(marks, weights, n_components=8, shared_n_features=8)
    (_, _, own_fit), (padded_args, padded_kwargs, padded_fit) = calls
    assert padded_args[0].shape[1] == 8
    assert int(padded_fit.n_iter) == int(own_fit.n_iter)
    assert padded.n_components == own_width.n_components
    # Measured max|diff| on a CPU: 1e-15 (weights), 3e-14 (means up to 45),
    # 7e-15 (precision factors), 2e-11 (bound, a sum over 1,200 spikes); on
    # an A100 0, 7e-15, 1e-14 and 4e-12.
    np.testing.assert_allclose(padded.weights, own_width.weights, rtol=1e-9)
    np.testing.assert_allclose(padded.means, own_width.means, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        padded.precisions_cholesky,
        own_width.precisions_cholesky,
        rtol=1e-8,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        float(padded_fit.lower_bound), float(own_fit.lower_bound), rtol=1e-12
    )

    # The same padded marks with every feature counted fit another mixture.
    with clusterless_mark_glm._float64_context():
        counted = clusterless_mark_glm._fit_variational_mixture(
            *padded_args[:8], jnp.asarray(8, dtype=jnp.int32), **padded_kwargs
        )
    assert not np.allclose(
        np.asarray(counted.weights), np.asarray(padded_fit.weights), rtol=1e-6
    )


def test_accelerator_fits_of_different_feature_counts_share_one_compiled_fit(
    accelerator_backend,
):
    """Tetrodes with a dead channel (three features) and four share one
    compiled fit when padded to one width."""
    variational_fit = clusterless_mark_glm._fit_variational_mixture
    variational_fit.clear_cache()
    marks, weights = _three_cluster_marks(seed=13)
    for n_features in (3, 4):
        fit_mark_mixture(
            marks[:, :n_features], weights, n_components=3, shared_n_features=4
        )
    assert variational_fit._cache_size() == 1


@pytest.mark.filterwarnings("ignore:The mark mixture fit did not converge")
def test_weighted_bound_equals_the_bound_of_replicated_spikes(monkeypatch):
    """Convergence uses the variational bound of the weighted spikes: with integer
    weights it equals the bound of the replicated spikes under the same fitted
    distribution, so the fit stops where a fit to the replicated spikes would."""
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(5)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((200, 2)) for center in (0.0, 6.0)]
    )
    copies = rng.integers(1, 5, len(marks)).astype(float)
    fit_mark_mixture(marks, copies, n_components=4, max_iter=20)
    ((args, _, fit),) = calls
    centred = np.asarray(args[0])[: len(marks)]
    n_features = args[8]
    all_fitted = jnp.ones(4, dtype=bool)
    with clusterless_mark_glm._float64_context():

        def bound(points, weights):
            products = np.stack(
                [
                    points[:, i] * points[:, j]
                    for i, j in zip(*np.triu_indices(2), strict=True)
                ],
                axis=1,
            )
            log_resp = clusterless_mark_glm._variational_log_resp(
                jnp.asarray(points),
                jnp.asarray(products),
                fit.mixture,
                all_fitted,
                n_features,
            )
            return float(
                clusterless_mark_glm._variational_lower_bound(
                    log_resp, jnp.asarray(weights), fit.mixture, all_fitted, n_features
                )
            )

        replicated = np.repeat(centred, copies.astype(int), axis=0)
        np.testing.assert_allclose(
            bound(centred, copies),
            bound(replicated, np.ones(len(replicated))),
            rtol=1e-12,
        )


def test_negligible_weight_spikes_do_not_shape_the_priors():
    """The mean and covariance priors are weighted like the data, so spikes with
    negligible weight move neither the priors nor the fitted mixture."""
    rng = np.random.default_rng(3)
    cluster = MARK_STD * rng.standard_normal((500, 2))
    far = 1000.0 + rng.standard_normal((100, 2))
    alone = fit_mark_mixture(cluster, np.ones(500), n_components=1)
    with_far = fit_mark_mixture(
        np.concatenate([cluster, far]),
        np.concatenate([np.ones(500), np.full(100, 1e-12)]),
        n_components=1,
    )

    def covariance(mixture):
        cholesky = mixture.precisions_cholesky[0]
        return np.linalg.inv(cholesky @ cholesky.T)

    np.testing.assert_allclose(with_far.means, alone.means, atol=1e-3)
    np.testing.assert_allclose(covariance(with_far), covariance(alone), rtol=1e-3)


@pytest.mark.parametrize(
    "weights", [[1.0, 1e-20], [1.0, 1e-10], [1.0, 1e-10, 1e-10], [1.0, 1.0]]
)
def test_mark_mixture_with_fewer_effective_spikes_than_dimensions(weights):
    """When the weights leave fewer effective spikes than mark dimensions plus
    one (one spike carrying nearly all the weight, as concentrated EM posteriors
    can), the covariance prior cannot be estimated; the fit is still finite."""
    marks = np.array(
        [[50.0, 60.0, 70.0, 80.0], [55.0, 65.0, 72.0, 85.0], [40.0, 61.0, 75.0, 79.0]]
    )[: len(weights)]
    weights = np.asarray(weights)
    mixture = fit_mark_mixture(marks, weights, n_components=4)
    assert np.all(np.isfinite(mixture.means))
    assert np.all(np.isfinite(mixture.precisions_cholesky))
    np.testing.assert_allclose(
        mixture.weights @ mixture.means,
        np.average(marks, axis=0, weights=weights),
        atol=1e-3 * np.ptp(marks),
    )


def test_mark_mixture_fit_matches_scikit_learn(monkeypatch):
    """With unit weights the fit is scikit-learn's BayesianGaussianMixture: the
    same k-means start, iterations and lower bound, and the same mixture up to
    float rounding, including components left with almost no weight."""
    calls = _capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(4)
    n_features = 5
    centers = 100.0 + rng.normal(0.0, 30.0, (4, n_features))
    mixing = rng.normal(0.0, 1.5, (4, n_features, n_features))
    labels = rng.integers(4, size=1200)
    marks = centers[labels] + np.einsum(
        "nij,nj->ni", mixing[labels], rng.standard_normal((1200, n_features))
    )
    fit_mark_mixture(
        marks, np.ones(len(marks)), n_components=12, reg_covar=1.0, tol=1e-6
    )
    ((_, _, fit),) = calls
    model = BayesianGaussianMixture(
        n_components=12,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        reg_covar=1.0,
        tol=1e-6 * len(marks),
        max_iter=500,
        random_state=0,
    ).fit(marks)
    assert bool(fit.converged)
    assert model.converged_
    assert int(fit.n_iter) == model.n_iter_
    # Differences relative to each array's largest entry, observed up to 6.2e-14
    # (the precision Cholesky factors); summed responsibilities 1.0e-12.
    mean_prior = marks.mean(axis=0)
    for got, expected in (
        (fit.weights, model.weights_),
        (np.asarray(fit.mixture.means) + mean_prior, model.means_),
        (fit.mixture.precisions_cholesky, model.precisions_cholesky_),
        (fit.mixture.degrees_of_freedom, model.degrees_of_freedom_),
    ):
        np.testing.assert_allclose(
            np.asarray(got), expected, rtol=0, atol=1e-9 * np.abs(expected).max()
        )
    np.testing.assert_allclose(float(fit.lower_bound), model.lower_bound_, rtol=1e-12)
    np.testing.assert_allclose(
        np.asarray(fit.counts), model.predict_proba(marks).sum(axis=0), atol=1e-8
    )


def test_rate_maps_recover_the_units_place_fields(track_1d):
    encoding = track_1d["encoding"]
    centers = track_1d["environment"].place_bin_centers_[
        track_1d["environment"].is_track_interior_.ravel()
    ]
    for electrode in (0, 1):
        units = [unit for unit in track_1d["units"] if unit[0] == electrode]
        fitted = _unit_rate_maps(encoding, electrode, [unit[1] for unit in units])
        for (_, _, rate), estimate in zip(units, fitted, strict=True):
            truth = rate(centers)
            assert np.corrcoef(truth, estimate)[0, 1] > 0.98
            peak = truth.argmax()
            assert estimate[peak] == pytest.approx(truth[peak], rel=0.2)


def test_nonlocal_matches_a_direct_computation(track_1d):
    """The compiled predict equals the intensity formula evaluated with SciPy,
    including a spike whose mark is far from every component."""
    encoding = track_1d["encoding"]
    rng = np.random.default_rng(3)
    time_edges = np.linspace(10.0, 10.4, 21)
    spike_times, features = [], []
    for electrode in (0, 1):
        n = 30
        spike_times.append(np.sort(rng.uniform(10.0, 10.4, n)))
        marks = np.asarray(track_1d["features"][electrode][:n]).copy()
        marks[0] = 500.0
        features.append(marks)
    result = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            track_1d["time"],
            track_1d["position"],
            spike_times,
            features,
            time_edges=time_edges,
            mark_reference=track_1d["mark_reference"],
            **encoding,
        )
    )
    durations = np.diff(time_edges)
    expected = -durations[:, None] * (
        np.asarray(encoding["summed_ground_process_intensity"])[None]
        + background_rate(2)
    )
    for electrode in (0, 1):
        log_density = _component_log_density(
            encoding["mark_mixtures"][electrode], features[electrode]
        )
        log_rates = np.asarray(encoding["log_rate_maps"][electrode], float)
        intensity = logsumexp(log_density[:, None, :] + log_rates[None], axis=2)
        background = np.asarray(
            background_log_intensity(
                track_1d["mark_reference"][electrode],
                features[electrode],
                LOG_RATE_EPS_HZ,
            )
        )
        rows = np.searchsorted(time_edges, spike_times[electrode], side="right") - 1
        # Each spike adds log(lambda * dt): its log intensity plus the log of
        # its bin's duration.
        np.add.at(
            expected,
            rows,
            np.logaddexp(intensity, background[:, None])
            + np.log(durations[rows])[:, None],
        )
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-3)


def _dwell_data(track_1d):
    """The animal dwells at bin centers for whole decoding bins, with spikes inside.

    Returns position_time, position, time_edges, spike_times, features and each
    decoding bin's interior-bin column.
    """
    environment = track_1d["environment"]
    interior = environment.is_track_interior_.ravel()
    centers = environment.place_bin_centers_[interior].ravel()
    rng = np.random.default_rng(4)
    columns = rng.choice(len(centers), 12)
    samples_per_dwell = 20
    position = np.repeat(centers[columns], samples_per_dwell)[:, None]
    position_time = 100.0 + np.arange(len(position)) * DT
    dwell_start = position_time[::samples_per_dwell]
    time_edges = np.empty(2 * len(columns))
    time_edges[0::2] = dwell_start + 2 * DT
    time_edges[1::2] = dwell_start + (samples_per_dwell - 3) * DT
    spike_times, features = [], []
    for electrode in (0, 1):
        times = np.sort(
            np.concatenate(
                [
                    rng.uniform(lo, hi, 3)
                    for lo, hi in zip(time_edges[0::2], time_edges[1::2], strict=True)
                ]
            )
        )
        spike_times.append(times)
        features.append(np.asarray(track_1d["features"][electrode][: times.size]))
    return position_time, position, time_edges, spike_times, features, columns


def test_local_equals_nonlocal_at_the_animals_bin(track_1d):
    position_time, position, time_edges, spike_times, features, columns = _dwell_data(
        track_1d
    )
    common = dict(
        time_edges=time_edges,
        mark_reference=track_1d["mark_reference"],
        **track_1d["encoding"],
    )
    nonlocal_ll = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            position_time, position, spike_times, features, **common
        )
    )
    local_ll = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            position_time, position, spike_times, features, is_local=True, **common
        )
    )
    dwell_rows = np.arange(0, len(time_edges) - 1, 2)
    assert local_ll.shape == (len(time_edges) - 1, 1)
    np.testing.assert_allclose(
        local_ll[dwell_rows, 0],
        nonlocal_ll[dwell_rows, columns],
        rtol=1e-5,
        atol=1e-3,
    )


@pytest.mark.parametrize("is_local", [False, True])
def test_row_slice_equals_the_full_result_sliced(track_1d, is_local):
    position_time, position, time_edges, spike_times, features, _ = _dwell_data(
        track_1d
    )
    common = dict(
        time_edges=time_edges,
        mark_reference=track_1d["mark_reference"],
        is_local=is_local,
        **track_1d["encoding"],
    )
    full = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            position_time, position, spike_times, features, **common
        )
    )
    part = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            position_time,
            position,
            spike_times,
            features,
            row_slice=slice(5, 17),
            **common,
        )
    )
    np.testing.assert_allclose(part, full[5:17], rtol=1e-6, atol=1e-5)


def test_hard_zero_weights_equal_fitting_the_subset(track_1d):
    """Zero-weight samples and their spikes are excluded from the mark mixture
    and the rate maps alike."""
    time, position = track_1d["time"], track_1d["position"]
    half = time.size // 2
    cut = time[half]
    spike_times, features = [], []
    for times, marks in zip(track_1d["spike_times"], track_1d["features"], strict=True):
        keep = np.abs(times - cut) > 2 * DT
        spike_times.append(times[keep])
        features.append(marks[keep])
    weights = (np.arange(time.size) < half).astype(float)
    environment = track_1d["environment"]
    weighted = fit_clusterless_mark_glm_encoding_model(
        time, position, spike_times, features, environment, weights=weights
    )
    subset = fit_clusterless_mark_glm_encoding_model(
        time[:half],
        position[:half],
        [t[t < cut] for t in spike_times],
        [m[t < cut] for t, m in zip(spike_times, features, strict=True)],
        environment,
    )
    for electrode in (0, 1):
        np.testing.assert_allclose(
            weighted["mark_mixtures"][electrode].means,
            subset["mark_mixtures"][electrode].means,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            np.exp(weighted["log_rate_maps"][electrode]),
            np.exp(subset["log_rate_maps"][electrode]),
            rtol=1e-3,
        )


def test_track_graph_seam_does_not_leak_between_arms():
    """With no gap between edges in linear position, a field at the end of one arm
    stays off the start of the next arm in edge_order, which it does not touch."""
    nodes = {0: (0.0, 0.0), 1: (40.0, 0.0), 2: (70.0, 30.0), 3: (70.0, -30.0)}
    edges = [(0, 1), (1, 2), (1, 3)]
    graph = nx.Graph()
    for node, pos in nodes.items():
        graph.add_node(node, pos=pos)
    for edge_id, (u, v) in enumerate(edges):
        graph.add_edge(
            u,
            v,
            distance=float(np.linalg.norm(np.subtract(nodes[u], nodes[v]))),
            edge_id=edge_id,
        )
    environment = Environment(
        place_bin_size=1.0, track_graph=graph, edge_order=edges, edge_spacing=0.0
    ).fit_place_grid()
    sequence = (0, 1, 2, 1, 3, 1, 0)
    legs = [np.linspace(nodes[a], nodes[b], 1500) for a, b in pairwise(sequence)]
    position = np.tile(np.concatenate(legs), (8, 1))
    time = np.arange(len(position)) * DT
    rng = np.random.default_rng(5)
    spike_times, features = _simulate(
        rng,
        time,
        position,
        [(0, np.full(4, 80.0), _gaussian_field(nodes[2], 4.0, 20.0, 0.2))],
    )
    encoding = fit_clusterless_mark_glm_encoding_model(
        time, position, spike_times, features, environment
    )
    basis = encoding["emission_design_info"]
    arm_start = basis.edge_starts[2]
    interior = environment.is_track_interior_.ravel()
    centers = environment.place_bin_centers_[interior].ravel()
    ground = np.asarray(encoding["summed_ground_process_intensity"])
    near_node_2 = (centers > arm_start - 3.0) & (centers < arm_start)
    next_arm = (centers >= arm_start) & (centers < arm_start + 6.0)
    assert ground[near_node_2].max() > 10.0
    assert ground[next_arm].max() < 0.5


def test_2d_rate_maps_match_a_sorted_fit_with_the_true_units():
    """On a 2-D random walk, each unit's maps equal the sorted-spikes GLM fit to
    that unit's spikes: separating the units by their marks loses nothing."""
    rng = np.random.default_rng(6)
    time = np.arange(0.0, 400.0, DT)
    walk = np.cumsum(rng.normal(0.0, 0.25, (time.size, 2)), axis=0)
    position = 1.0 + np.abs((walk % 156.0) - 78.0)
    environment = Environment(
        place_bin_size=3.5, position_range=((0, 80), (0, 80))
    ).fit_place_grid(position, infer_track_interior=True)
    means = [np.full(4, 60.0), np.full(4, 120.0)]
    units = [
        (0, means[0], _gaussian_field([25.0, 30.0], 7.0)),
        (0, means[1], _gaussian_field([55.0, 50.0], 7.0)),
    ]
    spike_times, features = _simulate(rng, time, position, units)
    encoding = fit_clusterless_mark_glm_encoding_model(
        time,
        position,
        spike_times,
        features,
        environment,
        rate_map_basis="spline",  # the sorted-spikes GLM's basis, so the fits can match
    )
    unit = np.argmin(
        np.linalg.norm(features[0][:, None] - np.asarray(means)[None], axis=2),
        axis=1,
    )
    sorted_fit = fit_sorted_spikes_glm_encoding_model(
        time,
        position,
        [spike_times[0][unit == u] for u in range(len(means))],
        environment,
    )
    interior = environment.is_track_interior_.ravel()
    sorted_maps = np.asarray(sorted_fit["place_fields"])[:, interior]
    assert encoding["mark_mixtures"][0].n_components == 2
    for estimate, expected in zip(
        _unit_rate_maps(encoding, 0, means), sorted_maps, strict=True
    ):
        # Measured max rel diff 1.1e-7 (abs 1.9e-6 on rates up to 23 Hz); a
        # 1% rate mis-scale is a 1e-2 rel diff.
        np.testing.assert_allclose(estimate, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("is_local", [False, True])
def test_electrode_without_encoding_spikes_is_background_only(track_1d, is_local):
    spike_times = [*track_1d["spike_times"], np.zeros(0)]
    features = [*track_1d["features"], np.zeros((0, 4))]
    with pytest.warns(UserWarning, match="electrode 2"):
        encoding = fit_clusterless_mark_glm_encoding_model(
            track_1d["time"],
            track_1d["position"],
            spike_times,
            features,
            track_1d["environment"],
        )
    assert encoding["mark_mixtures"][2] is None
    assert encoding["mean_rates"][2] == 0.0
    reference = training_mark_references(
        track_1d["time"],
        [track_1d["spike_times"][0]] * 3,
        [track_1d["features"][0]] * 3,
        mark_reference_scale(),
    )
    time_edges = np.linspace(10.0, 10.2, 11)
    decode_times = [np.zeros(0), np.zeros(0), np.array([10.05])]
    decode_marks = [np.zeros((0, 4)), np.zeros((0, 4)), np.full((1, 4), 100.0)]
    with_spike = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            track_1d["time"],
            track_1d["position"],
            decode_times,
            decode_marks,
            time_edges=time_edges,
            mark_reference=reference,
            is_local=is_local,
            **encoding,
        )
    )
    without = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            track_1d["time"],
            track_1d["position"],
            [np.zeros(0)] * 3,
            [np.zeros((0, 4))] * 3,
            time_edges=time_edges,
            mark_reference=reference,
            is_local=is_local,
            **encoding,
        )
    )
    difference = with_spike - without
    assert np.all(np.isfinite(with_spike))
    # The spike's bin scores the background beta * q(m) at every position.
    expected = (
        LOG_RATE_EPS_HZ
        + reference[2].log_density(decode_marks[2])[0]
        + np.log(np.diff(time_edges)[2])
    )
    np.testing.assert_allclose(difference[2], expected, rtol=1e-6)
    assert np.all(difference[np.arange(10) != 2] == 0.0)


def test_decoder_decodes_a_simulated_run():
    from non_local_detector.models import ClusterlessDecoder
    from non_local_detector.simulate.clusterless_simulation import (
        make_simulated_run_data,
    )
    from non_local_detector.time_edges import time_edges_from_centers

    sim = make_simulated_run_data(n_runs=3)
    time, position = sim.position_time, sim.position
    train = np.arange(len(time)) < int(0.7 * len(time))
    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_mark_glm",
        sampling_frequency=1000.0,  # make_simulated_run_data rate
    ).fit(
        time, position, sim.spike_times, sim.spike_waveform_features, is_training=train
    )
    results = decoder.predict(
        sim.spike_times,
        sim.spike_waveform_features,
        time_edges=time_edges_from_centers(time[~train]),
        position=position[~train],
        position_time=time[~train],
    )
    posterior = np.asarray(results.acausal_posterior.values)
    assert np.all(np.isfinite(posterior))
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, atol=1e-4)
    bins = np.asarray(results.acausal_posterior["position"].values)
    error = np.abs(bins[posterior.argmax(axis=1)] - position[~train].ravel())
    assert np.median(error) < 4.0


# max_iter is capped for speed.
@em_stops_at_max_iter
def test_detector_em_refits_the_encoding_with_posterior_weights(monkeypatch):
    from non_local_detector.models import NonLocalClusterlessDetector
    from non_local_detector.simulate.clusterless_simulation import (
        make_simulated_run_data,
    )
    from non_local_detector.time_edges import time_edges_from_centers

    registered = _CLUSTERLESS_ALGORITHMS["clusterless_mark_glm"]
    fit = registered.fit
    fits = []

    def recording_fit(*args, **kwargs):
        encoding = fit(*args, **kwargs)
        fits.append((kwargs.get("weights"), encoding))
        return encoding

    monkeypatch.setitem(
        _CLUSTERLESS_ALGORITHMS,
        "clusterless_mark_glm",
        replace(registered, fit=recording_fit),
    )
    sim = make_simulated_run_data(
        n_tetrodes=2, place_field_means=np.arange(0, 80, 20), n_runs=3, seed=42
    )
    detector = NonLocalClusterlessDetector(
        clusterless_algorithm="clusterless_mark_glm",
        sampling_frequency=1000.0,  # make_simulated_run_data rate
    )
    results = detector.estimate_parameters(
        position_time=sim.position_time,
        position=sim.position,
        spike_times=sim.spike_times,
        spike_waveform_features=sim.spike_waveform_features,
        time_edges=time_edges_from_centers(sim.position_time),
        max_iter=3,
        estimate_encoding_model=True,
    )
    log_likelihoods = np.asarray(results.attrs["marginal_log_likelihoods"])
    assert len(log_likelihoods) >= 2
    assert np.all(np.isfinite(log_likelihoods))
    refits = [(w, e) for w, e in fits[1:] if w is not None]
    assert refits, "EM did not refit the encoding model"
    refit_weights, refit = refits[-1]
    assert np.any((refit_weights > 0) & (refit_weights < 1))
    first = fits[0][1]
    assert not np.allclose(
        np.asarray(refit["summed_ground_process_intensity"]),
        np.asarray(first["summed_ground_process_intensity"]),
    )


@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("value", [1e20, 1e40])
def test_mark_beyond_float32_range_is_background_only(track_1d, value, is_local):
    """A mark whose squared distance (1e20) or value itself (1e40) overflows
    float32 has zero density under every component and is explained by the
    background, not NaN."""
    time_edges = np.linspace(10.0, 10.2, 11)
    common = dict(
        time_edges=time_edges,
        mark_reference=track_1d["mark_reference"],
        is_local=is_local,
        **track_1d["encoding"],
    )
    empty = ([np.zeros(0)] * 2, [np.zeros((0, 4))] * 2)
    extreme = (
        [np.array([10.05]), np.zeros(0)],
        [np.full((1, 4), value), np.zeros((0, 4))],
    )
    args = (track_1d["time"], track_1d["position"])
    with_spike = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(*args, *extreme, **common)
    )
    without = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(*args, *empty, **common)
    )
    assert np.all(np.isfinite(with_spike))
    log_background = float(
        background_log_intensity(
            track_1d["mark_reference"][0], np.full((1, 4), value), LOG_RATE_EPS_HZ
        )[0]
    )
    # Only the spike's bin changes, by the background's log intensity per bin.
    np.testing.assert_allclose(
        (with_spike - without)[2], log_background + np.log(0.02), rtol=1e-4
    )


def test_local_matches_a_direct_computation_for_a_moving_animal(track_1d):
    """While the animal runs, each spike's term uses the position at its own time
    and the expected count the position at its bin's center."""
    encoding = track_1d["encoding"]
    time, position = track_1d["time"], track_1d["position"]
    rng = np.random.default_rng(9)
    time_edges = np.linspace(12.0, 12.5, 11)
    spike_times = [np.sort(rng.uniform(12.0, 12.5, 25)) for _ in range(2)]
    features = [np.asarray(f[100:125]) for f in track_1d["features"]]
    result = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            time,
            position,
            spike_times,
            features,
            time_edges=time_edges,
            mark_reference=track_1d["mark_reference"],
            is_local=True,
            **encoding,
        )
    )[:, 0]
    basis = encoding["emission_design_info"]

    def log_rates(electrode, at):
        x = np.interp(at, time, position[:, 0])[:, None]
        design = np.asarray(make_spline_predict_matrix(basis, x))
        rate = np.exp(design @ np.asarray(encoding["rate_coefficients"][electrode]).T)
        return np.log(np.maximum(rate, RATE_EPS_HZ))

    centers = 0.5 * (time_edges[:-1] + time_edges[1:])
    durations = np.diff(time_edges)
    expected = -durations * (
        sum(np.exp(log_rates(e, centers)).sum(axis=1) for e in (0, 1))
        + background_rate(2)
    )
    for electrode in (0, 1):
        log_density = _component_log_density(
            encoding["mark_mixtures"][electrode], features[electrode]
        )
        intensity = logsumexp(
            log_density + log_rates(electrode, spike_times[electrode]), axis=1
        )
        background = np.asarray(
            background_log_intensity(
                track_1d["mark_reference"][electrode],
                features[electrode],
                LOG_RATE_EPS_HZ,
            )
        )
        rows = np.searchsorted(time_edges, spike_times[electrode], side="right") - 1
        np.add.at(
            expected,
            rows,
            np.logaddexp(intensity, background) + np.log(durations[rows]),
        )
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-3)


def test_soft_counts_split_each_spike_by_its_sample_shares(monkeypatch, track_1d):
    """Summed over an electrode's components, the soft counts at each sample are
    the weighted events ``EncodingSupport.event_counts`` assigns it."""
    time, position = track_1d["time"], track_1d["position"]
    weights = np.random.default_rng(10).uniform(0.2, 1.0, time.size)
    captured = {}
    original = clusterless_mark_glm._soft_cell_counts

    def spy(spike_events):
        captured["counts"] = original(spike_events)
        return captured["counts"]

    monkeypatch.setattr(clusterless_mark_glm, "_soft_cell_counts", spy)
    encoding = fit_clusterless_mark_glm_encoding_model(
        time,
        position,
        track_1d["spike_times"],
        track_1d["features"],
        track_1d["environment"],
        weights=weights,
    )
    support, sample_weights, _, _ = prepare_encoding_support(time, position, weights)
    n_support = len(support.indices)
    counts = captured["counts"](np.arange(n_support), n_support)
    n_maps = sum(mixture.n_components for mixture in encoding["mark_mixtures"])
    assert counts.shape == (n_maps, n_support)
    first = 0
    for electrode, mixture in enumerate(encoding["mark_mixtures"]):
        electrode_counts = counts[first : first + mixture.n_components].sum(axis=0)
        first += mixture.n_components
        expected = support.event_counts(
            track_1d["spike_times"][electrode], sample_weights
        )[support.indices]
        np.testing.assert_allclose(electrode_counts, expected, rtol=1e-9, atol=1e-12)


def test_clusterless_mark_glm_smoothness_length_roundtrip(tmp_path, track_1d):
    """Opt-in log_rate_smoothness_length reaches the mark GLM's rate maps
    (they differ from the ridge fit's) and survives an .nld round trip."""
    from non_local_detector import ClusterlessDecoder

    time, position = track_1d["time"], track_1d["position"]

    def fit(**params):
        return ClusterlessDecoder(
            environments=track_1d["environment"],
            clusterless_algorithm="clusterless_mark_glm",
            clusterless_algorithm_params={
                "n_mark_components": 8,
                "disable_progress_bar": True,
                **params,
            },
        ).fit(
            position_time=time,
            position=position,
            spike_times=track_1d["spike_times"],
            spike_waveform_features=track_1d["features"],
        )

    dec = fit(log_rate_smoothness_length=15.0)
    ridge = fit()
    smooth_maps = next(iter(dec.encoding_model_.values()))["rate_coefficients"]
    ridge_maps = next(iter(ridge.encoding_model_.values()))["rate_coefficients"]
    largest_change = max(
        float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
        for a, b in zip(smooth_maps, ridge_maps, strict=True)
        if a is not None
    )
    assert largest_change > 1e-2
    path = tmp_path / "smooth_mark_glm.nld"
    dec.save_model(path)
    reloaded = ClusterlessDecoder.load_model(path)
    edges = dec.calculate_time_edges([float(time[0]), float(time[99])])
    r1 = dec.predict(track_1d["spike_times"], track_1d["features"], time_edges=edges)
    r2 = reloaded.predict(
        track_1d["spike_times"], track_1d["features"], time_edges=edges
    )
    assert np.all(np.isfinite(r1.acausal_posterior.values))
    np.testing.assert_allclose(
        r1.acausal_posterior.values, r2.acausal_posterior.values, rtol=0, atol=0
    )
