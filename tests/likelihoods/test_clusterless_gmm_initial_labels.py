"""The clusterless GMM fit runs its electrodes' k-means on a thread pool.

The labels, and so the fitted model, must be those each electrode's own fit
computes in turn.
"""

import threading
from contextlib import nullcontext

import jax
import numpy as np
import pytest
from threadpoolctl import threadpool_info, threadpool_limits

import non_local_detector.likelihoods.clusterless_gmm as clusterless_gmm_module
import non_local_detector.likelihoods.gmm as gmm_module
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
)
from non_local_detector.likelihoods.common import _mapped_in_threads
from non_local_detector.likelihoods.gmm import GaussianMixtureModel
from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

pytestmark = pytest.mark.filterwarnings("ignore:Clusterless GMM")

# Spikes and mark features per electrode: fewer spikes than components, none,
# and several channel counts.
ELECTRODES = ((5, 4), (0, 4), (900, 3), (300, 8), (600, 4), (450, 32))
JOINT_COMPONENTS = 8
FITTED = ("weights_", "means_", "covariances_", "precisions_chol_")


def _recording(weighting: str) -> dict:
    """A 2-D arena sweep and ``ELECTRODES``' spikes, as fit keyword arguments.

    ``weighting``: "none"; "mask", the first fifth of the session is out;
    "graded", weights from 0 to 1 and one stretch at 1e-10, which a float32
    fit treats as zero and a float64 fit keeps.
    """
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 60.0, 1 / 30)
    position = np.column_stack(
        (50 + 45 * np.sin(time / 3.1), 50 + 45 * np.cos(time / 4.7))
    )
    weights = {
        "none": None,
        "mask": (time >= 12.0).astype(float),
        "graded": np.where(time < 12.0, 1e-10, 0.5 + 0.5 * np.sin(time)),
    }[weighting]
    return {
        "position_time": time,
        "position": position,
        "spike_times": [np.sort(rng.uniform(0.0, 59.0, n)) for n, _ in ELECTRODES],
        "spike_waveform_features": [rng.normal(0.0, 30.0, size) for size in ELECTRODES],
        "environment": Environment(
            place_bin_size=10.0, position_range=((0.0, 100.0), (0.0, 100.0))
        ).fit_place_grid(position, infer_track_interior=False),
        "weights": weights,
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
def kmeans_threads(monkeypatch):
    """(thread, samples) of every k-means run, in the order they start."""
    runs = []

    class RecordingKMeans(gmm_module.KMeans):
        def fit(self, X, *args, **kwargs):
            runs.append((threading.current_thread(), len(X)))
            return super().fit(X, *args, **kwargs)

    monkeypatch.setattr(gmm_module, "KMeans", RecordingKMeans)
    return runs


@pytest.mark.parametrize("float64", [False, True])
@pytest.mark.parametrize("weighting", ["none", "mask", "graded"])
def test_fit_equals_electrodes_running_their_own_k_means(
    monkeypatch, weighting, float64
):
    """Bit for bit, in 64-bit mode too when it is set for the calling thread
    only: a worker must not cut the weights off at float32's precision.
    """
    data = _recording(weighting)

    def fit():
        if not float64:
            return _fit(data)
        with _float64_context():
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
        assert actual.n_iter_ == expected.n_iter_
        assert actual.lower_bound_ == expected.lower_bound_
        for name in FITTED:
            np.testing.assert_array_equal(
                getattr(actual, name), getattr(expected, name), err_msg=name
            )
    assert n_fitted == len(ELECTRODES) - 1
    np.testing.assert_array_equal(
        pooled["summed_ground_process_intensity"],
        in_turn["summed_ground_process_intensity"],
    )


def test_k_means_without_a_random_state_run_in_electrode_order(kmeans_threads):
    """They draw from NumPy's global generator, so another order, such as a
    thread pool's, would make fits after ``np.random.seed`` irreproducible.
    """
    data = _recording("none")
    _fit(data, random_state=None)
    n_spikes = [n for n, _ in ELECTRODES if n > 0]
    assert kmeans_threads == [
        (threading.current_thread(), n) for n in (len(data["position"]), *n_spikes)
    ]


def test_seeded_k_means_run_once_per_electrode_off_the_calling_thread(kmeans_threads):
    data = _recording("none")
    _fit(data)
    occupancy, *joint = kmeans_threads
    assert occupancy == (threading.current_thread(), len(data["position"]))
    assert sorted(n for _, n in joint) == sorted(n for n, _ in ELECTRODES if n > 0)
    assert all(thread is not threading.current_thread() for thread, _ in joint)


@pytest.mark.parametrize("weighted", [False, True])
def test_restarts_after_the_first_ignore_the_initial_labels(weighted):
    """With ``n_init`` > 1 the given labels start the first restart only, so
    the fit is the one that computes them itself."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0.0, 100.0, (500, 3)).astype(np.float32)
    weights = np.where(rng.random(500) < 0.3, 0.0, rng.random(500))
    sample_weight = weights if weighted else None

    def model():
        return GaussianMixtureModel(n_components=6, n_init=3, random_state=0)

    key = jax.random.PRNGKey(0)
    expected = model().fit(X, key, sample_weight=sample_weight)
    actual = model()
    actual.fit(
        X,
        key,
        sample_weight=sample_weight,
        _initial_labels=actual._initial_kmeans_labels(X, sample_weight),
    )
    for name in FITTED:
        np.testing.assert_array_equal(getattr(actual, name), getattr(expected, name))


def test_pool_gives_each_result_before_later_tasks_end():
    """An electrode is fitted while later electrodes' k-means still run."""
    first_used = threading.Event()

    def task(i):
        # The second task ends only after the caller has the first's result.
        return i == 0 or first_used.wait(timeout=10.0)

    with _mapped_in_threads(task, range(2)) as results:
        assert next(results)
        first_used.set()
        assert next(results)


def test_pool_left_by_an_exception_drops_waiting_tasks_and_restores_blas():
    """An electrode's failed fit ends the k-means of those after it."""

    def blas_threads():
        return [
            pool["num_threads"]
            for pool in threadpool_info()
            if pool["user_api"] == "blas"
        ]

    before = blas_threads()
    started = []
    failed = threading.Event()

    def task(i):
        started.append(i)
        return i == 0 or failed.wait(timeout=0.5)

    def fail_after_the_first():
        with _mapped_in_threads(task, range(20), max_workers=2) as results:
            next(results)
            msg = "electrode 0"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="electrode 0"):
        fail_after_the_first()
    assert len(started) < 20
    assert blas_threads() == before
