"""The clusterless GMM fit runs its electrodes' k-means on a thread pool.

The labels, and so the fitted model, must be those each electrode's own fit
computes in turn.
"""

import threading
from contextlib import nullcontext

import jax
import numpy as np
import pytest
import threadpoolctl
from threadpoolctl import threadpool_info, threadpool_limits

import non_local_detector.likelihoods.clusterless_gmm as clusterless_gmm_module
import non_local_detector.likelihoods.gmm as gmm_module
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
)
from non_local_detector.likelihoods.common import (
    _mapped_in_threads,
    _threadpool_controller,
    threads,
)
from non_local_detector.likelihoods.gmm import GaussianMixtureModel
from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context
from tests.conftest import EXACT
from tests.likelihoods.conftest import assert_same_gmm_fit

pytestmark = pytest.mark.filterwarnings("ignore:Clusterless GMM")

# Spikes and mark features per electrode: fewer spikes than components, none,
# and several channel counts.
ELECTRODES = ((5, 4), (0, 4), (900, 3), (300, 8), (600, 4), (450, 32))
JOINT_COMPONENTS = 8


def _recording(weighted: bool = False) -> dict:
    """A 2-D arena sweep and ``ELECTRODES``' spikes, as fit keyword arguments.

    The weights run from 0 to 1, with one stretch at 1e-10, which a float32
    fit treats as zero and a float64 fit keeps.
    """
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 60.0, 1 / 30)
    position = np.column_stack(
        (50 + 45 * np.sin(time / 3.1), 50 + 45 * np.cos(time / 4.7))
    )
    weights = np.where(time < 12.0, 1e-10, 0.5 + 0.5 * np.sin(time))
    return {
        "position_time": time,
        "position": position,
        "spike_times": [np.sort(rng.uniform(0.0, 59.0, n)) for n, _ in ELECTRODES],
        "spike_waveform_features": [rng.normal(0.0, 30.0, size) for size in ELECTRODES],
        "environment": Environment(
            place_bin_size=10.0, position_range=((0.0, 100.0), (0.0, 100.0))
        ).fit_place_grid(position, infer_track_interior=False),
        "weights": weights if weighted else None,
    }


def _fit(data: dict, random_state: int | None = 0) -> dict:
    return fit_clusterless_gmm_encoding_model(
        **data,
        gmm_components_occupancy=4,
        gmm_components_joint=JOINT_COMPONENTS,
        gmm_random_state=random_state,
        disable_progress_bar=True,
    )


@pytest.fixture
def kmeans_runs(monkeypatch):
    """(thread, samples, weights) of every k-means run, in the order they start."""
    runs = []

    class RecordingKMeans(gmm_module.KMeans):
        def fit(self, X, y=None, sample_weight=None):
            runs.append((threading.current_thread(), X, sample_weight))
            return super().fit(X, y, sample_weight=sample_weight)

    monkeypatch.setattr(gmm_module, "KMeans", RecordingKMeans)
    return runs


@pytest.mark.parametrize(
    ("weighted", "float64"), [(False, False), (True, False), (True, True)]
)
def test_fit_equals_electrodes_running_their_own_k_means(
    monkeypatch, weighted, float64
):
    """Bit for bit, in 64-bit mode too when it is set for the calling thread
    only: a worker must not cut the weights off at float32's precision.
    """
    data = _recording(weighted)

    def fit():
        with _float64_context() if float64 else nullcontext():
            return _fit(data)

    pooled = fit()
    monkeypatch.setattr(
        clusterless_gmm_module,
        "_initial_joint_labels",
        lambda joint_fits, *_: nullcontext([None] * len(joint_fits)),
    )
    # The pool holds BLAS at one thread, on whose count rounding can depend.
    with threadpool_limits(limits=1, user_api="blas"):
        in_turn = fit()

    n_fitted = 0
    for actual, expected in zip(
        pooled["joint_models"], in_turn["joint_models"], strict=True
    ):
        assert (actual is None) == (expected is None)
        if expected is None:
            continue
        n_fitted += 1
        assert expected.means_.dtype == (np.float64 if float64 else np.float32)
        assert_same_gmm_fit(actual, expected, EXACT)
    assert n_fitted == len(ELECTRODES) - 1
    np.testing.assert_array_equal(
        pooled["summed_ground_process_intensity"],
        in_turn["summed_ground_process_intensity"],
    )


def test_k_means_without_a_random_state_run_in_electrode_order(kmeans_runs):
    """They draw from NumPy's global generator, so another order, such as a
    thread pool's, would make fits after ``np.random.seed`` irreproducible.
    """
    data = _recording()
    _fit(data, random_state=None)
    n_spikes = [n for n, _ in ELECTRODES if n > 0]
    assert [(thread, len(X)) for thread, X, _ in kmeans_runs] == [
        (threading.current_thread(), n) for n in (len(data["position"]), *n_spikes)
    ]


def test_seeded_k_means_run_once_per_electrode_on_the_pools_threads(
    monkeypatch, kmeans_runs
):
    """After the occupancy's, on at most ``_MAX_KMEANS_THREADS`` threads."""
    monkeypatch.setattr(clusterless_gmm_module, "_MAX_KMEANS_THREADS", 1)
    data = _recording()
    _fit(data)
    n_spikes = [n for n, _ in ELECTRODES if n > 0]
    assert [len(X) for _, X, _ in kmeans_runs] == [len(data["position"]), *n_spikes]
    occupancy_thread, *joint_threads = [thread for thread, _, _ in kmeans_runs]
    assert occupancy_thread is threading.current_thread()
    assert len(set(joint_threads)) == 1
    assert occupancy_thread not in joint_threads


def test_restarts_after_the_first_ignore_the_initial_labels():
    """With ``n_init`` > 1 the given labels start the first restart only, so
    the fit is the one that computes them itself. On these samples a later
    restart gives the best fit, so labels it wrongly used would show."""
    rng = np.random.default_rng(6)
    X = rng.uniform(0.0, 100.0, (500, 3)).astype(np.float32)
    weights = np.where(rng.random(500) < 0.3, 0.0, rng.random(500))

    def model():
        return GaussianMixtureModel(n_components=6, n_init=3, random_state=0)

    key = jax.random.PRNGKey(0)
    expected = model().fit(X, key, sample_weight=weights)
    actual = model()
    actual.fit(
        X,
        key,
        sample_weight=weights,
        _initial_labels=actual._initial_kmeans_labels(X, weights),
    )
    assert_same_gmm_fit(actual, expected, EXACT)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_initial_labels_come_from_the_samples_and_weights_fit_uses(kmeans_runs, dtype):
    """Labels can agree by chance between different weights; the inputs of the
    k-means cannot. Weights of 1e-10 are dropped in float32 and kept in float64.
    """
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 100.0, (500, 3)).astype(dtype)
    weights = np.where(rng.random(500) < 0.3, 1e-10, rng.random(500))
    model = GaussianMixtureModel(n_components=6, random_state=0)
    model._initial_kmeans_labels(X, weights)
    with _float64_context() if dtype == np.float64 else nullcontext():
        model.fit(X, jax.random.PRNGKey(0), sample_weight=weights)
    (_, *given_inputs), (_, *own_inputs) = kmeans_runs
    for given, own in zip(given_inputs, own_inputs, strict=True):
        assert given.dtype == own.dtype == dtype
        np.testing.assert_array_equal(given, own)


def test_seeded_k_means_builds_no_threadpool_controller(monkeypatch):
    """Building one on a pool's threads can deadlock (see ``_mapped_in_threads``)."""
    _threadpool_controller()

    def build(self):
        msg = "built a controller"
        raise AssertionError(msg)

    monkeypatch.setattr(threadpoolctl.ThreadpoolController, "__init__", build)
    X = np.random.default_rng(0).normal(size=(50, 2)).astype(np.float32)
    GaussianMixtureModel(n_components=3, random_state=0)._initial_kmeans_labels(X, None)


def test_first_electrode_is_fitted_while_the_last_k_means_runs(monkeypatch):
    fit_started = threading.Event()
    overlapped = []
    fit_density = clusterless_gmm_module._fit_gmm_density

    def recorded_fit(*args, initial_labels=None, **kwargs):
        if initial_labels is not None:
            fit_started.set()
        return fit_density(*args, initial_labels=initial_labels, **kwargs)

    class WaitingKMeans(gmm_module.KMeans):
        def fit(self, X, *args, **kwargs):
            if len(X) == ELECTRODES[-1][0]:
                overlapped.append(fit_started.wait(timeout=10.0))
            return super().fit(X, *args, **kwargs)

    monkeypatch.setattr(clusterless_gmm_module, "_fit_gmm_density", recorded_fit)
    monkeypatch.setattr(gmm_module, "KMeans", WaitingKMeans)
    _fit(_recording())
    assert overlapped == [True]


def _blas_threads() -> set[int]:
    return {
        pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"
    }


def test_pool_left_by_an_exception_waits_for_running_tasks_and_restores_blas():
    """An electrode's failed fit cancels the k-means that have not started."""
    started, finished = [], []
    never = threading.Event()

    def task(i):
        started.append(i)
        if i > 0:
            never.wait(timeout=0.5)
        finished.append(i)

    def fail_after_the_first():
        with _mapped_in_threads(task, range(20), max_workers=2) as results:
            next(results)
            assert _blas_threads() == {1}
            msg = "electrode 0"
            raise RuntimeError(msg)

    with threadpool_limits(limits=2, user_api="blas"):
        before = _blas_threads()
        with pytest.raises(RuntimeError, match="electrode 0"):
            fail_after_the_first()
        assert sorted(finished) == sorted(started)
        assert len(started) < 20
        assert _blas_threads() == before


def test_blas_is_restored_after_an_interrupted_wait_for_running_tasks(monkeypatch):
    """A k-means that outlives the caller's wait puts back the one-thread
    limit it found, which must not stay."""

    class InterruptedPool(threads.ThreadPoolExecutor):
        def shutdown(self, wait=True, *, cancel_futures=False):
            # Only the caller's wait cancels the tasks that have not started.
            super().shutdown(wait and not cancel_futures, cancel_futures=cancel_futures)
            if cancel_futures:
                raise KeyboardInterrupt

    monkeypatch.setattr(threads, "ThreadPoolExecutor", InterruptedPool)
    other_threads = set(threading.enumerate())
    running, release = threading.Event(), threading.Event()

    def task(_):
        with _threadpool_controller().limit(limits=1, user_api="blas"):
            running.set()
            release.wait(timeout=10.0)

    with threadpool_limits(limits=2, user_api="blas"):
        before = _blas_threads()
        with pytest.raises(KeyboardInterrupt), _mapped_in_threads(task, range(1)):
            assert running.wait(timeout=10.0)
        assert _blas_threads() == before
        release.set()
        for thread in set(threading.enumerate()) - other_threads:
            thread.join(timeout=10.0)
        assert _blas_threads() == before
