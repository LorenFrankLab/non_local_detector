"""Clusterless mark-mixture GLM: lambda_e(x, m) = sum_k lambda_ek(x) N(m; mu_ek, S_ek).

Each electrode's marks are fit by a Dirichlet-process variational Bayes Gaussian
mixture, which sets the number of components; each component's rate map is a
Poisson GLM fit to the spikes' component responsibilities.
"""

import json
import os
import subprocess
import sys
import threading
from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.mixture import BayesianGaussianMixture  # type: ignore[import-untyped]
from sklearn.utils import parallel as sklearn_parallel  # type: ignore[import-untyped]
from sklearn.utils._openmp_helpers import (  # type: ignore[import-untyped]
    _openmp_effective_n_threads,
)

from non_local_detector.encoding_time import prepare_encoding_support
from non_local_detector.environment import Environment
from non_local_detector.exceptions import DataQualityWarning, ValidationError
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    clusterless_mark_glm,
    sorted_spikes_glm,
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
)
from non_local_detector.likelihoods.mark_reference import (
    background_log_intensity,
    background_rate,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
    make_spline_predict_matrix,
)
from tests.conftest import (
    EXACT,
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
    assert_finite_allclose,
    em_stops_at_max_iter,
)
from tests.likelihoods.conftest import (
    REGROUPED_FLOAT32,
    assert_passes_score_as_one,
    capture_variational_fits,
    count_compilations,
    training_mark_references,
    variational_fit_argument,
)

# A mixture fitted with padded components against the one fitted without:
# each EM iteration rounds the arrays at their own scale (up to 900) and sums
# over the marks cancel at the marks' scale. 4.3e-14 measured, past
# FLOAT64_ROUNDING at entries near zero; means (up to 60) reach 0.55 of it on
# the A100.
PADDED_COMPONENT_EM_TOLERANCE = {"rtol": 1e-9, "atol": 1e-9}
# Precision factors of a shared-shape fit against the separate fit: 0.32 of
# FLOAT64_ROUNDING on CPU JAX 0.12.1.
PRECISION_FACTOR_TOLERANCE = {"rtol": 1e-8, "atol": 1e-10}
# The variational fit against scikit-learn's, on each array's largest entry:
# 0.48 of FLOAT64_ROUNDING on the A100, and a scikit-learn release can move it.
SKLEARN_PEAK_FRACTION = {"rtol": 0.0, "atol": 1e-9}

# Float64 responsibilities against their closed form: 2.9e-15 measured.
RESPONSIBILITY_FLOAT64 = {"rtol": 0.0, "atol": 3e-14}

DT = 0.002
MARK_STD = 4.0

# Model-level tolerances (not rounding).
# The variational fit recovers 4 : 1 mixing proportions only approximately.
WEIGHT_RECOVERY_RTOL = 0.05
# Weighted and replicated fits stop at their convergence tolerance, which
# limits how closely their mixture weights and means agree.
REPLICATED_WEIGHTS_ATOL = 2e-3
REPLICATED_MEANS_ATOL = 5e-5
# A spike of weight 1e-12 still has a small, nonzero effect on the fit.
NEGLIGIBLE_WEIGHT_ATOL = 1e-3
NEGLIGIBLE_WEIGHT_RTOL = 1e-3
# Variational means shrink toward the prior mean (nk * xbar / (1 + nk)) and the
# weights carry the Dirichlet prior, so weights @ means only approximates the
# weighted mean of the marks; the bound is this fraction of the mark range.
WEIGHTED_MEAN_SHRINKAGE_FRACTION = 1e-3
# Statistical recovery of simulated place fields from finite spikes.
RATE_MAP_RECOVERY_CORR = 0.98
RATE_MAP_RECOVERY_RTOL = 0.2
# The rate-map optimizer stops at its tolerance: fits agree to convergence.
RATE_MAP_CONVERGENCE_RTOL = 1e-3
# A 20 Hz field at the end of one arm: its peak is well above 10 Hz, and the
# start of the next arm, which it does not touch, stays near the 0.2 Hz baseline.
SEAM_FIELD_PEAK_MIN_HZ = 10.0
SEAM_LEAK_MAX_HZ = 0.5
# Median decoding error on a simulated run.
POSITION_ERROR_CM = 4.0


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
    assert record.mark_reference_scale(mark_reg_covar=4.0) == approx(
        2.0, FLOAT64_ROUNDING
    )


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


_WORKERS_DEVICE_CHECK = """
import jax
import jax.numpy as jnp

from non_local_detector.likelihoods.clusterless_mark_glm import _map_in_threads

second = jax.devices()[1]
with jax.default_device(second):
    devices = _map_in_threads(
        lambda _: next(iter(jnp.zeros(()).devices())), range(4)
    )
assert devices == [second] * 4, devices
"""


def test_thread_pool_tasks_place_arrays_on_the_callers_default_device():
    """Each task runs under the caller's ``jax.default_device``, which is
    thread-local, so a worker's new arrays go where the caller's do.

    Runs in a subprocess with two host devices, which must be set before JAX
    starts.
    """
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "JAX_PLATFORMS": "cpu",
    }
    subprocess.run(
        [sys.executable, "-c", _WORKERS_DEVICE_CHECK], env=env, check=True, timeout=120
    )


def test_thread_pool_runs_at_most_max_workers_tasks_at_once(monkeypatch):
    """With more CPUs than ``max_workers``, the pool runs ``max_workers`` tasks
    at once, and no more.

    The process is given 8 CPUs, so the cap, not the host, sets the count.
    Each task waits at a barrier for 3 parties, so the tasks pass in groups
    of 3: fewer workers would break the barrier at its timeout, and a
    fourth worker would be counted while its group waits.
    """
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(8)), raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    barrier = threading.Barrier(3, timeout=10.0)
    lock = threading.Lock()
    running, most = [0], [0]

    def task(_):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        barrier.wait()
        with lock:
            running[0] -= 1

    _map_in_threads(task, range(12), max_workers=3)
    assert most[0] == 3


def test_mark_mixture_k_means_runs_one_openmp_thread(monkeypatch):
    """``fit_mark_mixture``'s k-means runs one OpenMP thread, on a thread
    pool too, and the calling thread keeps its own.

    Otherwise each of the pool's concurrent fits starts one OpenMP thread per
    core, so together they start many times more threads than there are cores.
    """
    threads = []

    class RecordingKMeans(clusterless_mark_glm.KMeans):
        def fit(self, *args, **kwargs):
            threads.append(_openmp_effective_n_threads())
            return super().fit(*args, **kwargs)

    monkeypatch.setattr(clusterless_mark_glm, "KMeans", RecordingKMeans)
    calling_threads = _openmp_effective_n_threads()
    marks = np.random.default_rng(0).normal(size=(40, 2))
    _map_in_threads(
        lambda m: fit_mark_mixture(m, np.ones(len(m)), n_components=2), [marks] * 3
    )
    assert threads == [1] * 3
    assert _openmp_effective_n_threads() == calling_threads


_POOLED_AND_SINGLE_THREADED_FITS = """
import json

import numpy as np
from threadpoolctl import threadpool_limits

from non_local_detector.likelihoods.clusterless_mark_glm import (
    _map_in_threads,
    fit_mark_mixture,
)


def fit(marks):
    return fit_mark_mixture(marks, np.ones(len(marks)), n_components=3)


marks = [
    np.random.default_rng(seed).permutation(np.repeat(np.arange(5), n))[:, None]
    * 10.1
    for seed, n in ((4, 255), (0, 511))
]
pooled = _map_in_threads(fit, marks)
with threadpool_limits(limits=1, user_api="openmp"):
    single_threaded = [fit(m) for m in marks]
print(
    json.dumps(
        [
            [[f.weights.tolist(), f.means.tolist()] for f in fits]
            for fits in (pooled, single_threaded)
        ]
    )
)
"""


def test_thread_pool_fits_do_not_depend_on_the_openmp_thread_count():
    """In a process started with 4 OpenMP threads, a pooled mark-mixture fit
    is the single-threaded fit, because each fit's k-means runs one thread.

    Five tied mark values in three clusters: which values k-means puts
    together is decided by ties, and with several threads by the order in
    which its per-thread sums are added. On a 96-core host, multi-threaded
    k-means joined the second set's values differently (weights 0.19, 0.20,
    0.61 against 0.20, 0.40, 0.40); a review found the same for the first set
    on another machine. Both fits run in one fresh CPU process, since a
    process reads ``OMP_NUM_THREADS`` once and an accelerator would pad the
    fits differently; the single-threaded one in its main thread, under a
    one-thread OpenMP limit.
    """
    pooled, single_threaded = json.loads(
        subprocess.run(
            [sys.executable, "-c", _POOLED_AND_SINGLE_THREADED_FITS],
            env={**os.environ, "OMP_NUM_THREADS": "4", "JAX_PLATFORMS": "cpu"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    for (weights, means), (expected_weights, expected_means) in zip(
        pooled, single_threaded, strict=True
    ):
        np.testing.assert_array_equal(weights, expected_weights)
        np.testing.assert_array_equal(means, expected_means)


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
    np.testing.assert_allclose(mixture.weights.sum(), 1.0, **FLOAT64_ROUNDING)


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
    np.testing.assert_allclose(covariance, 4.0 * np.eye(4), **FLOAT64_RELATIVE)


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
    np.testing.assert_allclose(
        mixture.responsibilities(marks), expected, **RESPONSIBILITY_FLOAT64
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
    np.testing.assert_allclose(got, np.concatenate(expected), **FLOAT64_RELATIVE)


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
    assert ratio == pytest.approx(4.0, rel=WEIGHT_RECOVERY_RTOL)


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
        weighted.weights[order_w],
        replicated.weights[order_r],
        atol=REPLICATED_WEIGHTS_ATOL,
    )
    # Measured max|diff| 6.5e-7 on means up to 60; ignoring the weights moves
    # the means by a sizable fraction of MARK_STD.
    np.testing.assert_allclose(
        weighted.means[order_w], replicated.means[order_r], atol=REPLICATED_MEANS_ATOL
    )


def test_convergence_tolerance_is_per_weighted_spike(monkeypatch):
    """The variational bound is a sum over spikes, so the tolerance is scaled
    by the total weight: fits of any size stop at the same change per spike."""
    calls = capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(11)
    for n in (200, 2000):
        marks = rng.standard_normal((n, 2))
        fit_mark_mixture(marks, np.full(n, 0.5), n_components=2, tol=1e-4)
    assert len(calls) == 2
    for (args, _, _), n in zip(calls, (200, 2000), strict=True):
        assert float(args[6]) == approx(1e-4 * 0.5 * n, FLOAT64_ROUNDING)


@pytest.mark.parametrize(
    ("backend", "n_spikes", "max_spikes", "expected_rows"),
    [
        # On an accelerator, every fit of up to the shared count has the rows
        # of a fit at it.
        ("gpu", 150, 20_000, 20_480),
        ("gpu", 3_000, 20_000, 20_480),
        # A lower cap is the shared count: no fit can have more spikes.
        ("gpu", 150, 1_000, 1_024),
        # The cap may be a NumPy integer, as from a sweep over an array.
        ("gpu", 150, np.int64(1_000), 1_024),
        # A higher cap does not pad small fits beyond the shared count, and
        # larger fits keep their own padded size.
        ("gpu", 150, 1_000_000, 20_480),
        ("gpu", 25_000, 1_000_000, 28_672),
        # On the CPU a compiled fit's time and memory grow with its padded
        # rows, and the electrodes' fits run at once, so small fits stay small.
        ("cpu", 150, 20_000, 160),
        ("cpu", 3_000, 20_000, 3_072),
    ],
)
def test_padded_spike_count_is_shared_only_on_an_accelerator(
    monkeypatch, backend, n_spikes, max_spikes, expected_rows
):
    """The compiled fit depends on the padded spike count, so fits of
    different sizes (the tiles of a probe shank, the folds of a session)
    share it only if they are padded to one size."""
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    calls = capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(5)
    marks = rng.standard_normal((n_spikes, 2))
    fit_mark_mixture(marks, np.ones(n_spikes), n_components=2, max_spikes=max_spikes)
    ((args, _, _),) = calls
    assert args[0].shape == (expected_rows, 2)
    # Padding rows carry no weight.
    np.testing.assert_array_equal(np.asarray(args[1])[n_spikes:], 0.0)


@pytest.mark.parametrize(("device", "accelerator"), [("gpu", True), ("cpu", False)])
def test_mark_fits_take_turns_and_pad_where_jax_default_device_places_arrays(
    device, accelerator
):
    """The mark fits take turns on the accelerator and pad to a shared size
    where ``jax.default_device`` places new arrays, not where the default
    backend would: a fit under the CPU device on a GPU host runs on the CPU,
    concurrently and unpadded, and one under the GPU device of a host whose
    default backend is the CPU takes turns. The device is named, so the
    check runs on any host; it places no array."""
    with jax.default_device(device):
        assert clusterless_mark_glm._default_device_is_accelerator() == accelerator
        turn = clusterless_mark_glm._accelerator_turn()
        assert (turn is clusterless_mark_glm._ACCELERATOR_LOCK) == accelerator
        assert clusterless_mark_glm._compiled_size(3, 8) == (8 if accelerator else 3)


def test_an_error_in_a_turn_on_the_accelerator_propagates_and_ends_the_turn():
    """An exception raised by a ``_map_in_threads`` task during its turn on
    the accelerator reaches the caller, and the turn's lock is released, so
    the next map's tasks take their turns. The device is named, so the
    check runs on any host; the tasks place no array."""
    lock = clusterless_mark_glm._ACCELERATOR_LOCK

    def task(index):
        with clusterless_mark_glm._accelerator_turn():
            assert lock.locked()
            if index == 1:
                message = "task 1"
                raise ValueError(message)
            return index

    with jax.default_device("gpu"):
        with pytest.raises(ValueError, match="task 1"):
            clusterless_mark_glm._map_in_threads(task, range(4))
        assert not lock.locked()
        assert clusterless_mark_glm._map_in_threads(task, [0, 2, 3]) == [0, 2, 3]
    assert not lock.locked()


@pytest.mark.parametrize(
    ("backend", "accelerator", "expected_rows"),
    [("cpu", True, 20_480), ("gpu", False, 160)],
    ids=["accelerator device, CPU backend", "CPU device, GPU backend"],
)
def test_mark_fit_pads_where_its_arrays_are_placed_not_by_the_default_backend(
    monkeypatch, use_backend, backend, accelerator, expected_rows
):
    """A mark fit pads its spikes to the shared count where its arrays are
    placed on an accelerator (``_default_device_is_accelerator``, here
    replaced, so the check runs on any host; it follows
    ``jax.default_device``), whatever the default backend: a fit under an
    accelerator device of a CPU-default host pads, and one under the CPU
    device of a GPU host does not."""
    use_backend(backend)
    monkeypatch.setattr(
        clusterless_mark_glm, "_default_device_is_accelerator", lambda: accelerator
    )
    calls = capture_variational_fits(monkeypatch)
    marks = np.random.default_rng(5).standard_normal((150, 2))
    fit_mark_mixture(marks, np.ones(len(marks)), n_components=2)
    ((args, _, _),) = calls
    assert args[0].shape[0] == expected_rows


@pytest.mark.skipif(
    not any(d.platform != "cpu" for d in jax.devices()), reason="needs an accelerator"
)
def test_mark_fit_under_the_cpu_device_of_an_accelerator_host_is_not_padded(
    monkeypatch,
):
    """On an accelerator host, a mark fit under ``jax.default_device`` of the
    CPU runs there unpadded, and one under the accelerator pads to the shared
    spike count."""
    calls = capture_variational_fits(monkeypatch)
    marks = np.random.default_rng(5).standard_normal((150, 2))
    for device in (jax.devices("cpu")[0], jax.devices()[0]):
        with jax.default_device(device):
            fit_mark_mixture(marks, np.ones(len(marks)), n_components=2)
    assert [args[0].shape[0] for args, _, _ in calls] == [160, 20_480]
    assert [next(iter(args[0].devices())) for args, _, _ in calls] == [
        jax.devices("cpu")[0],
        jax.devices()[0],
    ]


def test_accelerator_fits_of_different_spike_counts_share_one_compiled_fit(
    accelerator_backend,
):
    """Every argument of the variational fit, not only the marks, has to have
    the same shape and type for two fits to share a compiled program."""
    variational_fit = clusterless_mark_glm._fit_variational_mixture
    variational_fit.clear_cache()
    rng = np.random.default_rng(5)
    for n_spikes in (150, 3_000):
        marks = rng.standard_normal((n_spikes, 2))
        fit_mark_mixture(marks, np.ones(n_spikes), n_components=2)
    assert variational_fit._cache_size() == 1


def test_padding_to_the_shared_spike_count_changes_a_fit_only_by_rounding(
    accelerator_backend,
):
    """A cap equal to the spike count pads the fit to its own size; the default
    cap pads it to the shared size. The spikes and labels are the same."""
    rng = np.random.default_rng(6)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((400, 4)) for center in (0.0, 60.0)]
    )
    weights = rng.uniform(0.5, 1.5, len(marks))
    own_size = fit_mark_mixture(marks, weights, n_components=8, max_spikes=len(marks))
    shared_size = fit_mark_mixture(marks, weights, n_components=8)
    assert own_size.n_components == shared_size.n_components
    # Measured max|diff|: 0 on a CPU; 2e-14 (means up to 60) and 1e-14
    # (precision factors) on an A100.
    np.testing.assert_allclose(
        shared_size.weights, own_size.weights, **FLOAT64_ROUNDING
    )
    np.testing.assert_allclose(
        shared_size.means, own_size.means, **PADDED_COMPONENT_EM_TOLERANCE
    )
    np.testing.assert_allclose(
        shared_size.precisions_cholesky,
        own_size.precisions_cholesky,
        **FLOAT64_ROUNDING,
    )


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
    calls = capture_variational_fits(monkeypatch)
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
        compiled_for_more.lower_bound, own.lower_bound, **FLOAT64_ROUNDING
    )
    for name in ("weights", "counts"):
        got = getattr(compiled_for_more, name)
        np.testing.assert_allclose(
            got[:n_components], getattr(own, name), **FLOAT64_ROUNDING
        )
        np.testing.assert_array_equal(got[n_components:], 0.0)
    for name, expected in own.mixture._asdict().items():
        got = getattr(compiled_for_more.mixture, name)
        assert np.all(np.isfinite(got)), name
        np.testing.assert_allclose(
            got[:n_components],
            expected,
            err_msg=name,
            **PADDED_COMPONENT_EM_TOLERANCE,
        )


def test_components_beyond_the_fitted_ones_are_finite_with_a_singular_prior(
    monkeypatch,
):
    """Marks that sum to zero across channels (a common average reference)
    have a singular covariance prior, which rounding can leave slightly
    indefinite. A fitted component adds its spikes and the regularization to
    the prior. A component beyond the fitted ones adds nothing, so it must
    not factor the prior: its NaN would fail the fit under ``jax_debug_nans``."""
    calls = capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(12)
    centers = rng.uniform(-60.0, 60.0, size=(3, 4))
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((300, 4)) for center in centers]
    )
    marks -= marks.mean(axis=1, keepdims=True)
    weights = rng.uniform(0.5, 1.5, len(marks))
    fit_mark_mixture(marks, weights, n_components=3)
    ((args, kwargs, _),) = calls
    # The covariance's zero eigenvalue (the common mode), pushed just below
    # zero (fit_mark_mixture regularizes such a prior).
    n_features = marks.shape[1]
    indefinite_prior = np.cov(marks.T, aweights=weights) - 1e-6 / n_features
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
        np.testing.assert_allclose(got[:3], expected, err_msg=name, **FLOAT64_ROUNDING)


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
    calls = capture_variational_fits(monkeypatch)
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
        np.testing.assert_allclose(shared.weights, expected.weights, **FLOAT64_ROUNDING)
        np.testing.assert_allclose(shared.means, expected.means, **FLOAT64_ROUNDING)
        np.testing.assert_allclose(
            shared.precisions_cholesky,
            expected.precisions_cholesky,
            **PRECISION_FACTOR_TOLERANCE,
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
    use_backend, monkeypatch, backend, expected_width
):
    """The compiled fit depends on the mark width, so electrodes with a few
    features fewer share it only if their marks are padded to one width."""
    use_backend(backend)
    calls = capture_variational_fits(monkeypatch)
    marks, weights = _three_cluster_marks(seed=9)
    mixture = fit_mark_mixture(marks, weights, n_components=3, shared_n_features=8)
    ((args, _, fit),) = calls
    assert args[0].shape[1] == expected_width
    assert args[3].shape == (expected_width, expected_width)
    assert int(variational_fit_argument(args, "n_features")) == 4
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
    calls = capture_variational_fits(monkeypatch)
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
    np.testing.assert_allclose(padded.weights, own_width.weights, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(padded.means, own_width.means, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(
        padded.precisions_cholesky,
        own_width.precisions_cholesky,
        **FLOAT64_ROUNDING,
    )
    np.testing.assert_allclose(
        float(padded_fit.lower_bound),
        float(own_fit.lower_bound),
        **FLOAT64_RELATIVE,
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


@pytest.mark.parametrize(
    ("widths", "compiled_widths"),
    [((3, 4), (4, 4)), ((2, 4), (2, 4)), ((4, 4), (4, 4))],
    ids=["one power of two", "two powers of two", "one width"],
)
def test_accelerator_encoding_fits_are_padded_to_the_widest_of_their_power_of_two(
    accelerator_backend, monkeypatch, track_1d, widths, compiled_widths
):
    """On an accelerator an electrode's initial fit is compiled for the
    widest marks among the electrodes whose widths round up to the same
    power of two, so a tetrode with a dead channel shares a tetrode's
    compiled fit, while a narrower electrode keeps its own width, and a
    session whose electrodes all have one width is not padded: the fit's
    work grows with the square of its width."""
    calls = capture_variational_fits(monkeypatch)
    n_samples = 30_000
    end = track_1d["time"][n_samples - 1]
    spike_times, features = [], []
    for times, marks, width in zip(
        track_1d["spike_times"], track_1d["features"], widths, strict=True
    ):
        in_window = times <= end
        spike_times.append(times[in_window])
        features.append(marks[in_window, :width])
    fit_clusterless_mark_glm_encoding_model(
        track_1d["time"][:n_samples],
        track_1d["position"][:n_samples],
        spike_times,
        features,
        track_1d["environment"],
        disable_progress_bar=True,
    )
    assert sorted(
        (int(variational_fit_argument(args, "n_features")), args[0].shape[1])
        for args, _, _ in calls
    ) == sorted(zip(widths, compiled_widths, strict=True))


@pytest.mark.filterwarnings("ignore:The mark mixture fit did not converge")
def test_weighted_bound_equals_the_bound_of_replicated_spikes(monkeypatch):
    """Convergence uses the variational bound of the weighted spikes: with integer
    weights it equals the bound of the replicated spikes under the same fitted
    distribution, so the fit stops where a fit to the replicated spikes would."""
    calls = capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(5)
    marks = np.concatenate(
        [center + MARK_STD * rng.standard_normal((200, 2)) for center in (0.0, 6.0)]
    )
    copies = rng.integers(1, 5, len(marks)).astype(float)
    fit_mark_mixture(marks, copies, n_components=4, max_iter=20)
    ((args, _, fit),) = calls
    centred = np.asarray(args[0])[: len(marks)]
    n_features = variational_fit_argument(args, "n_features")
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
            **FLOAT64_RELATIVE,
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

    np.testing.assert_allclose(with_far.means, alone.means, atol=NEGLIGIBLE_WEIGHT_ATOL)
    np.testing.assert_allclose(
        covariance(with_far), covariance(alone), rtol=NEGLIGIBLE_WEIGHT_RTOL
    )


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
        atol=WEIGHTED_MEAN_SHRINKAGE_FRACTION * np.ptp(marks),
    )


def test_mark_mixture_fit_matches_scikit_learn(monkeypatch):
    """With unit weights the fit is scikit-learn's BayesianGaussianMixture: the
    same k-means start, iterations and lower bound, and the same mixture up to
    float rounding, including components left with almost no weight."""
    calls = capture_variational_fits(monkeypatch)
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
        peak = np.abs(expected).max()
        np.testing.assert_allclose(
            np.asarray(got) / peak, expected / peak, **SKLEARN_PEAK_FRACTION
        )
    np.testing.assert_allclose(
        float(fit.lower_bound), model.lower_bound_, **FLOAT64_RELATIVE
    )
    np.testing.assert_allclose(
        np.asarray(fit.counts),
        model.predict_proba(marks).sum(axis=0),
        **FLOAT64_ROUNDING,
    )


def _four_units(rng, n_spikes, n_channels=8):
    """Spikes of four units with well separated mean amplitudes, 8 uV noise."""
    centers = rng.uniform(20.0, 120.0, (4, n_channels))
    units = rng.integers(4, size=n_spikes)
    return units, centers[units] + 8.0 * rng.standard_normal((n_spikes, n_channels))


@pytest.mark.parametrize(
    "dependent",
    [
        pytest.param(lambda m: np.c_[m, np.zeros((len(m), 4))], id="zeroed channels"),
        pytest.param(lambda m: np.c_[m, m[:, 0]], id="copied channel"),
        pytest.param(
            lambda m: m - m.mean(axis=1, keepdims=True), id="average reference"
        ),
    ],
)
@pytest.mark.parametrize("seed", [500, 501, 503])
def test_mark_mixture_with_channels_that_add_no_information(dependent, seed):
    """Constant or linearly dependent channels make the marks' covariance
    singular. The mixture still separates the units: no component left without
    spikes shrinks to a point along those channels and takes the others'."""
    units, marks = _four_units(np.random.default_rng(seed), 1600)
    marks = dependent(marks)
    mixture = fit_mark_mixture(marks[:800], np.ones(800))
    covariances = np.linalg.inv(
        mixture.precisions_cholesky @ np.swapaxes(mixture.precisions_cholesky, 1, 2)
    )
    assert np.linalg.eigvalsh(covariances).min() > 1e-3
    component = mixture.responsibilities(marks).argmax(axis=1)
    unit_of = {
        k: np.bincount(units[:800][component[:800] == k]).argmax()
        for k in np.unique(component[:800])
    }
    predicted = np.array([unit_of.get(k, -1) for k in component[800:]])
    assert np.mean(predicted == units[800:]) > 0.99


def test_mark_mixture_prior_is_the_marks_covariance(monkeypatch):
    """Marks that vary in every direction keep scikit-learn's covariance prior
    exactly; only a singular one is regularized."""
    calls = capture_variational_fits(monkeypatch)
    _, marks = _four_units(np.random.default_rng(0), 800)
    weights = np.ones(800)
    fit_mark_mixture(marks, weights)
    fit_mark_mixture(np.c_[marks, np.zeros(800)], weights)
    ordinary, singular = (np.asarray(args[3]) for args, _, _ in calls)
    covariance = np.cov(marks.T, aweights=weights)
    np.testing.assert_array_equal(ordinary, covariance)
    np.testing.assert_allclose(
        singular, block_diag(covariance, 0.0) + np.eye(9), **FLOAT64_ROUNDING
    )


@pytest.mark.parametrize(("fraction", "is_regularized"), [(0.99, True), (1.01, False)])
@pytest.mark.parametrize("reg_covar", [0.25, 4.0])
def test_mark_mixture_prior_is_regularized_below_a_thousandth_of_reg_covar(
    monkeypatch, reg_covar, fraction, is_regularized
):
    """The cutoff is on the smallest variance in any direction, not on a channel's
    variance, and scales with ``reg_covar``."""
    calls = capture_variational_fits(monkeypatch)
    rng = np.random.default_rng(0)
    weights = rng.uniform(0.5, 1.5, 400)
    marks = rng.standard_normal((400, 3))
    # Marks whose weighted covariance has exactly these variances, along
    # directions that mix the channels.
    whitener = np.linalg.inv(np.linalg.cholesky(np.cov(marks.T, aweights=weights)))
    variances = np.array([100.0, 50.0, fraction * 1e-3 * reg_covar])
    directions = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    marks = marks @ whitener.T * np.sqrt(variances) @ directions.T
    fit_mark_mixture(marks, weights, n_components=2, reg_covar=reg_covar)

    ((args, _, _),) = calls
    covariance = np.cov(marks.T, aweights=weights)
    assert covariance.diagonal().min() > reg_covar
    expected = covariance + is_regularized * reg_covar * np.eye(3)
    np.testing.assert_array_equal(np.asarray(args[3]), expected)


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
            assert np.corrcoef(truth, estimate)[0, 1] > RATE_MAP_RECOVERY_CORR
            peak = truth.argmax()
            assert estimate[peak] == pytest.approx(
                truth[peak], rel=RATE_MAP_RECOVERY_RTOL
            )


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
    assert_finite_allclose(result, expected, FLOAT32_ROUNDING)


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
        local_ll[dwell_rows, 0], nonlocal_ll[dwell_rows, columns], **FLOAT32_ROUNDING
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
    np.testing.assert_allclose(part, full[5:17], **REGROUPED_FLOAT32)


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
            **FLOAT64_ROUNDING,
        )
        np.testing.assert_allclose(
            np.exp(weighted["log_rate_maps"][electrode]),
            np.exp(subset["log_rate_maps"][electrode]),
            rtol=RATE_MAP_CONVERGENCE_RTOL,
        )


def test_track_graph_seam_does_not_leak_between_arms():
    """With a gap of one bin between edges in linear position, a field at the end of
    one arm stays off the start of the next arm in edge_order, which it does not
    touch."""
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
        place_bin_size=1.0,
        track_graph=graph,
        edge_order=edges,
        edge_spacing=[0.0, 1.0],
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
    assert ground[near_node_2].max() > SEAM_FIELD_PEAK_MIN_HZ
    assert ground[next_arm].max() < SEAM_LEAK_MAX_HZ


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
        np.testing.assert_allclose(estimate, expected, **FLOAT32_ROUNDING)


@pytest.mark.parametrize("bad_reg_covar", [0.0, -1.0, np.nan, np.inf])
def test_invalid_mark_reg_covar_raises(track_1d, bad_reg_covar):
    with pytest.raises(ValidationError, match="mark_reg_covar"):
        fit_clusterless_mark_glm_encoding_model(
            track_1d["time"],
            track_1d["position"],
            track_1d["spike_times"],
            track_1d["features"],
            track_1d["environment"],
            mark_reg_covar=bad_reg_covar,
        )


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
    np.testing.assert_allclose(difference[2], expected, **FLOAT32_RELATIVE)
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
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, **FLOAT32_ROUNDING)
    bins = np.asarray(results.acausal_posterior["position"].values)
    error = np.abs(bins[posterior.argmax(axis=1)] - position[~train].ravel())
    assert np.median(error) < POSITION_ERROR_CM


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
        (with_spike - without)[2], log_background + np.log(0.02), **FLOAT32_ROUNDING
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
    np.testing.assert_allclose(result, expected, **FLOAT32_ROUNDING)


@pytest.fixture(scope="module")
def mixed_features(track_1d):
    """``track_1d`` with the second tetrode's marks cut to three features."""
    features = [
        np.asarray(track_1d["features"][0]),
        np.asarray(track_1d["features"][1])[:, :3],
    ]
    time, position = track_1d["time"], track_1d["position"]
    return {
        **track_1d,
        "features": features,
        "encoding": fit_clusterless_mark_glm_encoding_model(
            time,
            position,
            track_1d["spike_times"],
            features,
            track_1d["environment"],
            disable_progress_bar=True,
        ),
        "mark_reference": training_mark_references(
            time, track_1d["spike_times"], features, mark_reference_scale()
        ),
    }


def _mixed_decoding_spikes(data):
    """Spikes of both tetrodes in a decoding window: 7 and 300 of them."""
    rng = np.random.default_rng(5)
    spike_times = [np.sort(rng.uniform(20.0, 22.0, n)) for n in (7, 300)]
    features = [
        np.asarray(f)[rng.integers(0, len(f), len(t))]
        for f, t in zip(data["features"], spike_times, strict=True)
    ]
    return spike_times, features, np.linspace(20.0, 22.0, 51)


# The compiled float32 pass against the formula in float64 with SciPy: the
# float32 exp of each rate design and the log of the mark mixture's sums put
# a bin up to 1.2e-3 (1.1e-5 relative) off at -110, past FLOAT32_ROUNDING.
DIRECT_FORMULA_TOLERANCE = {"rtol": 1e-5, "atol": 1e-3}


def _direct_log_likelihood(data, spike_times, features, time_edges, is_local):
    """The likelihood's intensity formula evaluated with SciPy, per electrode.

    An electrode without a mark mixture scores its spikes by the background
    alone.
    """
    encoding = data["encoding"]
    time, position = data["time"], data["position"]
    basis = encoding["emission_design_info"]
    fitted = [
        e for e, mixture in enumerate(encoding["mark_mixtures"]) if mixture is not None
    ]

    def log_rates(electrode, at):
        x = np.interp(at, time, position[:, 0])[:, None]
        design = np.asarray(make_spline_predict_matrix(basis, x))
        rate = np.exp(design @ np.asarray(encoding["rate_coefficients"][electrode]).T)
        return np.log(np.maximum(rate, RATE_EPS_HZ))

    durations = np.diff(time_edges)
    n_electrodes = len(spike_times)
    if is_local:
        centers = 0.5 * (time_edges[:-1] + time_edges[1:])
        expected = -durations * (
            sum(np.exp(log_rates(e, centers)).sum(axis=1) for e in fitted)
            + background_rate(n_electrodes)
        )
    else:
        expected = -durations[:, None] * (
            np.asarray(encoding["summed_ground_process_intensity"])[None]
            + background_rate(n_electrodes)
        )
    for electrode in range(n_electrodes):
        background = np.asarray(
            background_log_intensity(
                data["mark_reference"][electrode], features[electrode], LOG_RATE_EPS_HZ
            )
        )
        if electrode in fitted:
            log_density = _component_log_density(
                encoding["mark_mixtures"][electrode], features[electrode]
            )
            if is_local:
                intensity = logsumexp(
                    log_density + log_rates(electrode, spike_times[electrode]), axis=1
                )
            else:
                bin_log_rates = np.asarray(encoding["log_rate_maps"][electrode], float)
                intensity = logsumexp(
                    log_density[:, None, :] + bin_log_rates[None], axis=2
                )
            terms = np.logaddexp(
                intensity, background if is_local else background[:, None]
            )
        else:
            terms = background if is_local else background[:, None]
        rows = np.searchsorted(time_edges, spike_times[electrode], side="right") - 1
        log_durations = np.log(durations[rows])
        np.add.at(
            expected,
            rows,
            terms + (log_durations if is_local else log_durations[:, None]),
        )
    return expected


def _predict_mark_glm(data, spike_times, features, time_edges, is_local):
    result = np.asarray(
        predict_clusterless_mark_glm_log_likelihood(
            data["time"],
            data["position"],
            spike_times,
            features,
            time_edges=time_edges,
            mark_reference=data["mark_reference"],
            is_local=is_local,
            **data["encoding"],
        )
    )
    return result[:, 0] if is_local else result


@pytest.mark.parametrize("is_local", [False, True])
def test_electrodes_of_different_feature_and_spike_counts_match_a_direct_computation(
    mixed_features, is_local
):
    """One compiled pass over tetrodes with 4 and 3 features and 7 and 300
    spikes scores each spike as the intensity formula evaluated with SciPy."""
    spike_times, features, time_edges = _mixed_decoding_spikes(mixed_features)
    result = _predict_mark_glm(
        mixed_features, spike_times, features, time_edges, is_local
    )
    assert_finite_allclose(
        result,
        _direct_log_likelihood(
            mixed_features, spike_times, features, time_edges, is_local
        ),
        DIRECT_FORMULA_TOLERANCE,
    )


@pytest.fixture(scope="module", params=[1, 3], ids=["1 feature", "3 features"])
def wider_zero_rate(request, track_1d):
    """``track_1d`` with both tetrodes cut to 1 or 3 features, and a third
    electrode with 4 features and no encoding spikes."""
    time, position = track_1d["time"], track_1d["position"]
    spike_times = [*track_1d["spike_times"], np.zeros(0)]
    features = [
        *(np.asarray(f)[:, : request.param] for f in track_1d["features"]),
        np.zeros((0, 4)),
    ]
    with pytest.warns(DataQualityWarning, match="electrode 2 .* zero-rate"):
        encoding = fit_clusterless_mark_glm_encoding_model(
            time,
            position,
            spike_times,
            features,
            track_1d["environment"],
            disable_progress_bar=True,
        )
    return {
        **track_1d,
        "features": features,
        "encoding": encoding,
        "mark_reference": training_mark_references(
            time, spike_times, features, mark_reference_scale()
        ),
    }


@pytest.mark.filterwarnings("ignore:Clusterless mark GLM.*zero-rate")
@pytest.mark.parametrize("is_local", [False, True])
def test_a_wider_zero_rate_electrode_leaves_the_fitted_terms(wider_zero_rate, is_local):
    """A zero-rate electrode with more features than both fitted tetrodes
    does not widen their marks past their mixtures, which failed to broadcast
    against them."""
    data = wider_zero_rate
    rng = np.random.default_rng(6)
    spike_times = [np.sort(rng.uniform(20.0, 22.0, n)) for n in (7, 300, 40)]
    features = [
        *(
            np.asarray(f)[rng.integers(0, len(f), len(t))]
            for f, t in zip(data["features"][:2], spike_times, strict=False)
        ),
        rng.normal(100.0, 30.0, (40, 4)),
    ]
    time_edges = np.linspace(20.0, 22.0, 51)
    assert data["encoding"]["mark_mixtures"][2] is None
    result = _predict_mark_glm(data, spike_times, features, time_edges, is_local)
    assert_finite_allclose(
        result,
        _direct_log_likelihood(data, spike_times, features, time_edges, is_local),
        DIRECT_FORMULA_TOLERANCE,
    )


def test_electrodes_of_different_feature_and_spike_counts_share_one_compiled_pass(
    mixed_features,
):
    """A kernel per electrode compiled once per padded spike count and
    feature count; one pass per path serves both tetrodes."""
    data = mixed_features
    spike_times, features, time_edges = _mixed_decoding_spikes(data)
    kernels = (
        clusterless_mark_glm._add_mark_intensities,
        clusterless_mark_glm._add_mark_local_terms,
    )
    for kernel in kernels:
        kernel.clear_cache()
    for is_local in (False, True):
        predict_clusterless_mark_glm_log_likelihood(
            data["time"],
            data["position"],
            spike_times,
            features,
            time_edges=time_edges,
            mark_reference=data["mark_reference"],
            is_local=is_local,
            **data["encoding"],
        )
    assert [kernel._cache_size() for kernel in kernels] == [1, 1]


@pytest.mark.parametrize("is_local", [False, True])
def test_passes_of_a_bounded_spike_count_score_as_one(
    mixed_features, is_local, monkeypatch
):
    """A call whose spikes exceed the pass size is scored in passes of one
    compiled shape, which add every spike as the one pass does."""
    spike_times, features, time_edges = _mixed_decoding_spikes(mixed_features)
    data = {
        **mixed_features,
        "encoding": {**mixed_features["encoding"], "spike_block_size": 16},
    }
    kernel = (
        clusterless_mark_glm._add_mark_local_terms
        if is_local
        else clusterless_mark_glm._add_mark_intensities
    )
    assert_passes_score_as_one(
        monkeypatch,
        kernel,
        lambda: _predict_mark_glm(data, spike_times, features, time_edges, is_local),
    )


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
        np.testing.assert_allclose(electrode_counts, expected, **FLOAT64_ROUNDING)


@pytest.mark.filterwarnings("ignore:Clusterless mark GLM.*no effective encoding")
def test_silent_electrodes_compile_no_rate_map_solve(monkeypatch, track_1d):
    """Without a spike on any electrode there is no rate map to fit, and on an
    accelerator (forced on the CPU) none is made up for padding."""
    monkeypatch.setattr(
        clusterless_mark_glm, "_default_device_is_accelerator", lambda: True
    )
    sorted_spikes_glm._newton_solve.clear_cache()
    encoding = fit_clusterless_mark_glm_encoding_model(
        track_1d["time"],
        track_1d["position"],
        [times[:0] for times in track_1d["spike_times"]],
        [features[:0] for features in track_1d["features"]],
        track_1d["environment"],
    )
    assert sorted_spikes_glm._newton_solve._cache_size() == 0
    assert all(rates is None for rates in encoding["log_rate_maps"])


def test_fits_of_other_component_totals_share_the_compiled_solve(
    monkeypatch, track_1d, rate_maps_solved_to_optimum
):
    """On an accelerator (forced on the CPU) the rate maps, one per mark
    component, are padded to a shared count, here 8, so after a fit of 4
    components in total a fit of 6 compiles only its marks' fit, which takes
    the number of components requested. The padding maps are no part of the
    encoding model, which is that of the 4 or 6 maps alone."""

    def fits():
        sorted_spikes_glm._newton_solve.clear_cache()
        encodings, compiled = [], []
        for n_mark_components in (2, 3):
            with count_compilations() as programs:
                encodings.append(
                    fit_clusterless_mark_glm_encoding_model(
                        track_1d["time"],
                        track_1d["position"],
                        track_1d["spike_times"],
                        track_1d["features"],
                        track_1d["environment"],
                        n_mark_components=n_mark_components,
                    )
                )
            # JAX 0.12 also compiles a trivial program per shape of a host
            # array it uploads ("stage").
            compiled.append(
                set(programs) - {"jit(_fit_variational_mixture)", "jit(stage)"}
            )
        return encodings, compiled

    monkeypatch.setattr(
        clusterless_mark_glm, "_default_device_is_accelerator", lambda: False
    )
    own, compiled = fits()
    assert [sum(m.n_components for m in e["mark_mixtures"]) for e in own] == [4, 6]
    assert "jit(_newton_solve)" in compiled[1]

    monkeypatch.setattr(
        clusterless_mark_glm, "_default_device_is_accelerator", lambda: True
    )
    monkeypatch.setattr(clusterless_mark_glm, "padded_tile_count", lambda n: 8)
    padded, compiled = fits()
    assert "jit(_newton_solve)" in compiled[0]
    assert compiled[1] == set()
    for encoding, expected in zip(padded, own, strict=True):
        assert [len(c) for c in encoding["rate_coefficients"]] == [
            len(c) for c in expected["rate_coefficients"]
        ]
        for key in ("log_rate_maps", "rate_caps"):
            for actual, desired in zip(encoding[key], expected[key], strict=True):
                np.testing.assert_allclose(
                    actual, desired, rtol=RATE_MAP_CONVERGENCE_RTOL
                )
        np.testing.assert_allclose(
            encoding["summed_ground_process_intensity"],
            expected["summed_ground_process_intensity"],
            rtol=RATE_MAP_CONVERGENCE_RTOL,
        )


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
    assert_finite_allclose(
        r1.acausal_posterior.values, r2.acausal_posterior.values, EXACT
    )
