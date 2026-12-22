"""Shared helpers for the ``row_slice`` likelihood tests.

Import the helpers explicitly, as the root ``conftest`` is imported elsewhere:

    from tests.likelihoods.conftest import parity_kwargs
"""

import importlib
import inspect
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import non_local_detector.likelihoods.common as common
import non_local_detector.likelihoods.common.reductions as reductions
from non_local_detector.encoding_time import prepare_encoding_support
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _SORTED_SPIKES_ALGORITHMS,
    clusterless_mark_glm,
    fit_mark_references,
)
from non_local_detector.likelihoods.common import LOG_EPS
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_log_intensity,
)
from tests.conftest import EXACT, tolerance
from tests.likelihoods._sorted_spikes_helpers import make_2d_env

ALGORITHMS = sorted(_SORTED_SPIKES_ALGORITHMS) + sorted(_CLUSTERLESS_ALGORITHMS)

# A float32 floor against LOG_EPS: the floor is LOG_EPS rounded to float32,
# 8.1e-11 relative.
LOG_EPS_RTOL = 1e-7


class _PatchedKernels:
    """The patch, if any, that the JAX caches may hold kernels traced under.

    A patch that changes a trace-time decision reaches only kernels traced
    after it, and a kernel traced under it must never run once it is undone.
    """

    key: object = None


_SEGMENTED_SCAN = "segmented_scan"


def _retrace_under(key: object) -> None:
    """Clear the JAX caches unless they hold only kernels traced under ``key``."""
    if _PatchedKernels.key != key:
        jax.clear_caches()
        _PatchedKernels.key = key


def _shared_patch(item: pytest.Item) -> object:
    """The patch that consecutive tests may share: the segmented scan, or none."""
    callspec = getattr(item, "callspec", None)
    if (
        callspec is not None
        and callspec.params.get("reduction_path") == _SEGMENTED_SCAN
    ):
        return _SEGMENTED_SCAN
    return None


def pytest_runtest_teardown(item: pytest.Item, nextitem: pytest.Item | None) -> None:
    """Drop the patched kernels unless the next test reuses them as is.

    Kept only when the next test is also on the segmented scan, in the same
    module or class, and requests no fixture this test did not: then nothing
    runs unpatched in between (no shared fixture is built) to trace kernels on
    the sequential path or to run the segmented ones. Every other test, here or
    in any later module, starts without them. Kernels traced under a
    ``patch_and_retrace`` patch are always dropped.
    """
    if _PatchedKernels.key is None:
        return
    if (
        nextitem is not None
        and _shared_patch(nextitem) == _PatchedKernels.key
        and nextitem.parent is item.parent
        and set(nextitem.fixturenames) <= set(item.fixturenames)
    ):
        return
    jax.clear_caches()
    _PatchedKernels.key = None


@pytest.fixture
def patch_and_retrace(monkeypatch):
    """Patch a trace-time decision of the compiled kernels, then retrace them.

    Returns ``patch(target, name, value)``: ``monkeypatch.setattr`` followed by
    clearing the JAX caches, so no kernel traced before it bypasses the patch.
    The caches are cleared again after the test, so no kernel traced under the
    patch outlives it.
    """

    def patch(target: object, name: str, value: object) -> None:
        monkeypatch.setattr(target, name, value)
        _retrace_under(object())

    return patch


def bound_spike_passes(monkeypatch, pass_spikes: int = 64) -> list[int]:
    """Cut every later batched pass at ``pass_spikes`` spikes (``spike_block_passes``).

    Returns a list that gains each pass's block count as the pass is built.
    """
    # The package exports the function under the module's name.
    module = importlib.import_module(
        "non_local_detector.likelihoods.common.spike_blocks"
    )
    build = module.spike_blocks
    built: list[int] = []

    def counted(*args, **kwargs):
        blocks = build(*args, **kwargs)
        built.append(blocks[0].marks.shape[0])
        return blocks

    monkeypatch.setattr(module, "PASS_SPIKES", pass_spikes)
    monkeypatch.setattr(module, "spike_blocks", counted)
    return built


def assert_passes_score_as_one(
    monkeypatch, kernel: Any, predict: Callable[[], object]
) -> None:
    """Assert that a call cut into passes (``bound_spike_passes``) scores as one.

    ``predict()`` is called whole, then with its spikes beyond the pass size:
    in more than one pass, of one block count, compiling ``kernel`` once, and
    adding every spike as the whole call does, to the rounding of its dtype.
    """
    whole = np.asarray(predict())
    passes_built = bound_spike_passes(monkeypatch)
    kernel.clear_cache()
    passes = predict()
    # Passes of one block count, each compiled once.
    assert len(passes_built) > 1
    assert set(passes_built) == {passes_built[0]}
    assert kernel._cache_size() == 1
    # Not bitwise: the whole call is one pass of another block count, a
    # different compiled program, whose float32 rounding depends on the CPU's
    # code generation (one value one ulp apart on CI's CPU). A lost or
    # double-counted spike moves a row by O(1).
    np.testing.assert_allclose(
        passes, whole, **tolerance(whole.dtype == np.float64, REGROUPED_FLOAT32)
    )


@pytest.fixture(params=["sequential", _SEGMENTED_SCAN])
def reduction_path(request, monkeypatch):
    """Run on CPU's sequential scatter and on the off-CPU segmented scan.

    Consecutive segmented-scan cases share their compiled kernels (see
    ``pytest_runtest_teardown``) instead of each clearing every JAX cache.
    """
    if request.param == _SEGMENTED_SCAN:
        monkeypatch.setattr(reductions, "_reduces_sequentially", lambda values: False)
        _retrace_under(_SEGMENTED_SCAN)
    return request.param


@pytest.fixture
def use_backend(monkeypatch):
    """Report a backend as JAX's default, wherever the test runs.

    Returns ``use(name)``, which a test may call again to switch backends.
    """

    def use(name: str) -> None:
        monkeypatch.setattr(jax, "default_backend", lambda: name)

    return use


@pytest.fixture
def accelerator_backend(use_backend):
    """Report an accelerator as the default backend, wherever the test runs."""
    use_backend("gpu")


@pytest.fixture
def rate_maps_solved_to_optimum(monkeypatch):
    """Solve GLM rate maps to the float32 precision limit, not to ``GLM_GRADIENT_TOL``.

    A map whose gradient falls just under ``GLM_GRADIENT_TOL`` (1e-5) can
    stop 1e-4 or more in log rate short of its optimum, and whether a step
    lands just under or just over it is decided by float32 rounding, which
    on a GPU depends on the matrix algorithms each process's autotuning
    picks. Two fits of one rate-map problem that round differently are
    therefore compared at their optima: the tolerance is set to 1e-9, below
    what the float32 sums resolve, so the maps run to the precision limit.
    Most stop where no float32 step lowers their objective; some keep taking
    steps the size of float32 rounding until ``GLM_MAX_NEWTON_STEPS``.

    A fit started where its gradient is 5e-6, which the default tolerance
    accepts without a step, must reach the optimum, so the fixture fails if
    the Newton loop no longer reads ``sorted_spikes_glm.GLM_GRADIENT_TOL``.
    """
    from non_local_detector.likelihoods import sorted_spikes_glm

    monkeypatch.setattr(sorted_spikes_glm, "GLM_GRADIENT_TOL", 1e-9)
    # One rate map, one spike per unit of exposure: its optimum log rate is
    # 0, and its gradient at a log rate of 5e-6 is about 5e-6.
    n_rows = 200
    start = 5e-6
    fitted = sorted_spikes_glm.fit_poisson_regressions(
        np.ones((n_rows, 1)),
        np.ones((1, n_rows)),
        np.ones(n_rows),
        initial_coefficients=np.full((1, 1), start, dtype=np.float32),
    )
    # Measured: 5e-6 (no step) at the default tolerance, -6.8e-9 at 1e-9.
    assert abs(float(np.asarray(fitted)[0, 0])) < start / 10, (
        "the GLM_GRADIENT_TOL override does not reach the Newton loop"
    )


def capture_variational_fits(monkeypatch):
    """Record the arguments and result of every variational mark-mixture fit.

    Returns the list each ``clusterless_mark_glm._fit_variational_mixture``
    call appends its ``(args, kwargs, result)`` to; read a positional
    argument by name with ``variational_fit_argument``.
    """
    calls = []
    original = clusterless_mark_glm._fit_variational_mixture

    def spy(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result

    monkeypatch.setattr(clusterless_mark_glm, "_fit_variational_mixture", spy)
    return calls


# Read before any test patches the fit with ``capture_variational_fits``.
_VARIATIONAL_FIT_PARAMETERS = list(
    inspect.signature(clusterless_mark_glm._fit_variational_mixture).parameters
)


def variational_fit_argument(args, name: str):
    """The positional argument ``name`` of a captured variational fit's ``args``."""
    return args[_VARIATIONAL_FIT_PARAMETERS.index(name)]


def assert_same_gmm_fit(actual, expected, *, rtol: float, atol: float) -> None:
    """Assert two fitted Gaussian mixture models match.

    The iteration counts and convergence flags must be equal; the parameters
    and precision factors must agree to ``rtol`` and ``atol``, and the lower
    bounds to ``rtol``.
    """
    assert (actual.n_iter_, actual.converged_) == (
        expected.n_iter_,
        expected.converged_,
    )
    for attribute in ("weights_", "means_", "covariances_", "precisions_chol_"):
        np.testing.assert_allclose(
            getattr(actual, attribute),
            getattr(expected, attribute),
            rtol=rtol,
            atol=atol,
            err_msg=attribute,
        )
    np.testing.assert_allclose(actual.lower_bound_, expected.lower_bound_, rtol=rtol)


_LOWERING_EVENT = "/jax/core/compile/jaxpr_to_mlir_module_duration"

# The list that ``count_compilations`` is filling, or None outside it.
_lowered: list[str] | None = None


def _record_lowering(event: str, duration_secs: float, **kwargs: object) -> None:
    if _lowered is not None and event == _LOWERING_EVENT:
        _lowered.append(str(kwargs.get("fun_name", "")))


# Registered once for the session: JAX before 0.8.2 cannot unregister a
# listener.
jax.monitoring.register_event_duration_secs_listener(_record_lowering)


@contextmanager
def count_compilations() -> Iterator[list[str]]:
    """Names of the programs JAX lowers inside the block, eager ops included.

    Every in-memory cache miss lowers a program, whether or not the
    persistent compilation cache then supplies the executable, so the count
    is the same on a warm or cold persistent cache. A program first compiled
    by an earlier test is not counted; compare calls that share shapes.
    """
    global _lowered
    lowered: list[str] = []
    _lowered = lowered
    try:
        # A new function always lowers: an empty count then means nothing
        # compiled, not that the event was renamed.
        jax.jit(lambda x: x + 1)(np.float32(0.0))
        assert lowered, f"JAX no longer records {_LOWERING_EVENT}"
        lowered.clear()
        yield lowered
    finally:
        _lowered = None


def spike_counts_by_edge_comparison(spike_times, edges, rows=None):
    """Spikes per decode bin, compared with each bin's edges directly.

    Bin ``i`` owns ``edges[i] <= t < edges[i + 1]``, and the final bin also owns
    ``t == edges[-1]``. Every bin is counted over the whole recording and
    ``rows`` slices the result, so the counts do not go through the package's
    row-range spike selection, which the likelihoods under test use.

    Parameters
    ----------
    spike_times : array_like, shape (n_spikes,)
    edges : np.ndarray, shape (n_bins + 1,)
    rows : slice, optional
        Bins to return; all bins by default.

    Returns
    -------
    counts : np.ndarray, shape (n_rows,)
    """
    times = np.asarray(spike_times)[:, None]
    edges = np.asarray(edges)
    owned = (times >= edges[:-1]) & (times < edges[1:])
    owned[:, -1] |= times[:, 0] == edges[-1]
    counts = owned.sum(axis=0)
    return counts if rows is None else counts[rows]


def log_duration_per_spike(spike_times, edges, rows=None, time_scale=1.0):
    """Each bin's ``sum over spikes of log(duration / time_scale)``.

    The ``N_bin * log(dt)`` term of a marked point process, from
    ``spike_counts_by_edge_comparison`` rather than the package's own helper.

    Parameters
    ----------
    spike_times : list of array_like, each shape (n_spikes,)
        One spike train per electrode.
    edges : np.ndarray, shape (n_bins + 1,)
    rows : slice, optional
        Bins to return; all bins by default.
    time_scale : float, optional
        Time unit of the caller's intensities, in seconds.

    Returns
    -------
    log_duration : np.ndarray, shape (n_rows,)
    """
    counts = sum(spike_counts_by_edge_comparison(times, edges) for times in spike_times)
    log_duration = counts * np.log(np.diff(edges) / time_scale)
    return log_duration if rows is None else log_duration[rows]


def circling_run() -> tuple[Environment, np.ndarray, np.ndarray]:
    """A 30 s run circling a 30 x 30 cm open field, sampled at 30 Hz.

    Returns
    -------
    environment, position_time, position
    """
    env = Environment(place_bin_size=5.0, position_range=((0.0, 30.0), (0.0, 30.0)))
    position_time = np.arange(0, 30.0, 1 / 30)
    position = np.column_stack(
        (15 + 10 * np.sin(position_time), 15 + 10 * np.cos(position_time))
    )
    return (
        env.fit_place_grid(position, infer_track_interior=False),
        position_time,
        position,
    )


def large_int64_mark_recording(seed: int) -> tuple:
    """``circling_run`` with int64 marks beyond int32, two electrodes (2, 3 features).

    The marks are ``2**33`` plus multiples of 1024, float32's resolution
    there, so they stay distinct as floats; uploaded as int32 they would wrap
    (``2**33`` becomes 0).

    Returns
    -------
    environment, position_time, position, encoding_times, encoding_marks,
    decode_times, decode_marks
    """
    rng = np.random.default_rng(seed)
    env, position_time, position = circling_run()

    def large_marks(n_spikes: int, n_features: int) -> np.ndarray:
        return 2**33 + 1024 * rng.integers(0, 2**12, (n_spikes, n_features))

    encoding_times = [np.sort(rng.uniform(0, 30, n)) for n in (200, 230)]
    encoding_marks = [
        large_marks(len(t), d) for t, d in zip(encoding_times, (2, 3), strict=True)
    ]
    decode_times = [np.sort(rng.uniform(0, 2, n)) for n in (40, 60)]
    decode_marks = [
        large_marks(len(t), d) for t, d in zip(decode_times, (2, 3), strict=True)
    ]
    return (
        env,
        position_time,
        position,
        encoding_times,
        encoding_marks,
        decode_times,
        decode_marks,
    )


@pytest.fixture(scope="module")
def env_2d():
    """The 2D open field, built once per module.

    Fits cache eigenbases on the environment, so tests that count eigensolves or
    inspect those caches build their own environment instead.
    """
    return make_2d_env()


# Tolerances by prediction path.
#
# The sorted-spikes backends and the no-spike model accumulate integer spike
# COUNTS per row. Most then use fixed fitted rate maps, so a row range is
# bit-identical to the corresponding full-time rows. The local GLM instead
# evaluates exp(spline_matrix @ coefficients) for each requested row range;
# changing the matrix shape can change float32 rounding on some CPU backends.
# Linux x86 CI measured 7.63e-6 absolute / 2.41e-7 relative likelihood differences,
# including a final row with no spikes. Its counts must still match exactly.
#
# The clusterless backends scatter-add one float32 row per selected spike into
# the output rows (``jax.ops.segment_sum`` / ``.at[].add``). A row range hands
# XLA a different number of input rows and a different ``num_segments``, so it
# may group that reduction differently; the same happens when the decoding
# spikes arrive in a different order. ``clusterless_kde`` additionally
# re-blocks its stabilized log-sum over the decoding spikes. Those regroupings
# are float32 rounding, not a different answer: measured at one to two spikes
# per row, ``clusterless_kde`` moves by 7.6e-6 abs, ``clusterless_gmm`` by 2.0
# abs on values of order 2e7 and ``clusterless_diffusion`` by 3.8e-6 abs -- at
# most 1.2e-7 RELATIVE in every case. The tolerance therefore follows the reduction kind rather than any one
# fixture's spike density; a real regression (a lost or double-counted spike)
# moves a log likelihood by O(1) and is caught either way. The rounding bound's
# atol of 1e-5 covers the 7.6e-6 absolute regroupings above.
#
# The same holds wherever two separately compiled programs compute one float32
# likelihood term (another block or tile count, padding, a row slice, the local
# against the non-local path, or a float32 against a float64 evaluation): the
# likelihood tests' original float32 bound. Where one CPU computes such terms
# bit for bit, another may not (an Apple-silicon CPU moved a blocked KDE term by
# 7.6e-6), so FLOAT32_ROUNDING's atol of 1e-6 is not used for them.
REGROUPED_FLOAT32 = {"rtol": 1e-6, "atol": 1e-5}


def parity_kwargs(algorithm: str, *, is_local: bool = False) -> dict[str, float]:
    """Likelihood parity: fixed-rate sorted paths are exact; others may round.

    Local GLM and KDE rates are evaluated at each row's position, compiled for
    the chunk's row count, so XLA may round them differently per chunk shape
    (4 float32 ulps measured for the local KDE on JAX 0.12).
    """
    if algorithm in _SORTED_SPIKES_ALGORITHMS and not (
        algorithm in ("sorted_spikes_glm", "sorted_spikes_kde") and is_local
    ):
        return EXACT
    return REGROUPED_FLOAT32


def training_mark_references(
    position_time,
    spike_times,
    spike_waveform_features,
    kernel_scale,
    weights=None,
    position=None,
    *,
    encoding_time_range=None,
    valid_position_intervals=None,
):
    """Mark references of an encoding fit's training spikes, as a detector fits them.

    Each spike is weighted by ``weights`` (per position sample; uniform by
    default) interpolated at its time over the fit's encoding support, so
    spikes outside the support carry zero weight. Without ``position`` the
    support is that of ``position_time`` with every position finite.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
    spike_times : list of array_like, each shape (n_spikes,)
    spike_waveform_features : list of array_like, each shape (n_spikes, n_features)
    kernel_scale : float or array_like, shape (n_features,)
        The backend's ``mark_reference_scale`` of its fit parameters.
    weights : array_like, shape (n_time_position,), optional
    position : array_like, shape (n_time_position, n_position_dims), optional
    encoding_time_range, valid_position_intervals : optional
        The fit's encoding-support arguments.

    Returns
    -------
    mark_reference : list of MarkReference or None
    """
    position_time = np.asarray(position_time)
    if position is None:
        position = np.zeros((position_time.shape[0], 1))
    support, sample_weights, _, _ = prepare_encoding_support(
        position_time,
        position,
        weights,
        encoding_time_range=encoding_time_range,
        valid_position_intervals=valid_position_intervals,
    )
    spike_weights = [
        common.interpolate_weights_at_spike_times(
            np.asarray(times), position_time, sample_weights, encoding_support=support
        )
        for times in spike_times
    ]
    return fit_mark_references(
        [np.asarray(features) for features in spike_waveform_features],
        kernel_scale,
        spike_weights,
    )


def fit_registered_backends(
    data: dict, fit_params: dict[str, dict] | None = None
) -> Iterator[tuple[str, Callable, dict, bool]]:
    """Fit every registered backend on one encoding data set.

    Parameters
    ----------
    data : dict
        Carries ``position_time``, ``position``, ``environment``,
        ``encoding_spike_times`` and ``encoding_features``.
    fit_params : dict[str, dict] | None, optional
        Extra fit keyword arguments per backend name.

    Yields
    ------
    name : str
    predict_func : Callable
    encoding_model : dict
        A clusterless model also carries ``mark_reference``, fitted from the
        encoding features, so it can be unpacked into ``predict_func``.
    is_clusterless : bool
        Whether ``predict_func`` also takes waveform features.
    """
    fit_params = fit_params or {}
    environment = data["environment"]

    for name, record in _SORTED_SPIKES_ALGORITHMS.items():
        encoding_model = record.fit(
            position_time=data["position_time"],
            position=data["position"],
            spike_times=data["encoding_spike_times"],
            environment=environment,
            **fit_params.get(name, {}),
        )
        yield name, record.predict, encoding_model, False

    for name, record in _CLUSTERLESS_ALGORITHMS.items():
        encoding_model = record.fit(
            position_time=data["position_time"],
            position=data["position"],
            spike_times=data["encoding_spike_times"],
            spike_waveform_features=data["encoding_features"],
            environment=environment,
            **fit_params.get(name, {}),
        )
        encoding_model["mark_reference"] = training_mark_references(
            data["position_time"],
            data["encoding_spike_times"],
            data["encoding_features"],
            record.mark_reference_scale(**fit_params.get(name, {})),
            fit_params.get(name, {}).get("weights"),
            data["position"],
            encoding_time_range=fit_params.get(name, {}).get("encoding_time_range"),
            valid_position_intervals=fit_params.get(name, {}).get(
                "valid_position_intervals"
            ),
        )
        yield name, record.predict, encoding_model, True


def realistic_log_background(
    decoding_features: np.ndarray | jax.Array, log_rate: float = LOG_EPS
) -> jax.Array:
    """Deterministic per-spike No-Spike background for reduction parity tests.

    A mark reference centred on the decoding marks' mean, with scale
    ``std + 1`` so constant features stay finite, gives each spike a
    background of the size a fitted reference would. Parity tests pass the
    same background to every path they compare.

    Parameters
    ----------
    decoding_features : np.ndarray or jax.Array, shape (n_decoding_spikes, n_features)
    log_rate : float, optional
        Log background rate in the caller's intensity units: ``LOG_EPS`` for
        the KDE backends, ``LOG_RATE_EPS_HZ`` for GMM.

    Returns
    -------
    log_background : jax.Array, shape (n_decoding_spikes,)
    """
    features = np.asarray(decoding_features, dtype=np.float64)
    if features.shape[0] == 0:
        return jnp.zeros(0)
    reference = MarkReference(features.mean(axis=0), features.std(axis=0) + 1.0)
    return jnp.asarray(background_log_intensity(reference, features, log_rate))


@pytest.fixture(scope="session")
def line_backends() -> tuple[dict, dict[str, tuple[Callable, dict, bool]]]:
    """Every registered backend fit once on a two-unit 0-100 cm line.

    The animal oscillates over 5-95 cm for 20 s at 100 Hz on ten 10 cm bins;
    unit 0 fires 300 spikes within 10 cm of 25 cm and unit 1 within 10 cm of
    75 cm, each 1 ms after a position sample. Tests must not mutate the
    fitted models.

    Returns
    -------
    encoding_data : dict
        The ``fit_registered_backends`` input.
    fitted : dict[str, tuple[Callable, dict, bool]]
        ``(predict_func, encoding_model, is_clusterless)`` per backend name.
    """
    from non_local_detector.environment import Environment

    rng = np.random.default_rng(3)
    position_time = np.arange(0.0, 20.0, 0.01)
    position = (50.0 + 45.0 * np.sin(2 * np.pi * position_time / 5.0))[:, None]
    environment = Environment(
        environment_name="line", place_bin_size=10.0, position_range=((0.0, 100.0),)
    ).fit_place_grid(position=position, infer_track_interior=False)
    spike_times, features = [], []
    for center in (25.0, 75.0):
        near = np.abs(position[:, 0] - center) < 10.0
        times = np.sort(rng.choice(position_time[near], 300, replace=False))
        spike_times.append(times + 0.001)
        features.append(rng.standard_normal((300, 2)) * 3.0 + center / 5.0)
    encoding_data = {
        "position_time": position_time,
        "position": position,
        "environment": environment,
        "encoding_spike_times": spike_times,
        "encoding_features": features,
    }
    fitted = {
        name: (predict, model, is_clusterless)
        for name, predict, model, is_clusterless in fit_registered_backends(
            encoding_data
        )
    }
    return encoding_data, fitted
