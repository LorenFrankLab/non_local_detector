"""Shared test fixtures and utilities for non_local_detector tests.

This module provides:
1. A builder for synthetic decoder results and a JAX precision context manager
2. Environment fixtures for common test scenarios
3. An assertion helper for stochastic matrices
4. ``--shard I/N``, which splits a run across CI jobs by whole test files

Usage:
    pytest automatically discovers fixtures in conftest.py. Import helpers
    explicitly if needed:

    from tests.conftest import assert_stochastic_matrix
"""

import dataclasses
import gc
import json
import os
import tracemalloc
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.typing import DTypeLike

from non_local_detector.continuous_state_transitions import (
    _UNIFORM_DENSITY_TOLERANCE,
)
from non_local_detector.environment import Environment, PlaceGrid

_T = TypeVar("_T")

# Persistent JAX compilation cache. Many tests clear JAX's caches or rebuild
# identical functions, and the suite is mostly XLA compile time: on the six
# heaviest test files (469 tests) a filled cache cut 182-194 s to 60-77 s.
# Set JAX_COMPILATION_CACHE_DIR to use another directory, or
# NLD_TEST_JAX_CACHE=0 to turn the cache off (e.g. to time cold compiles), also
# when JAX_COMPILATION_CACHE_DIR is set. A cache entry JAX cannot read or write
# is reported as a warning, not a test failure (pyproject.toml filterwarnings).
if os.environ.get("NLD_TEST_JAX_CACHE", "1") != "0":
    if "JAX_COMPILATION_CACHE_DIR" not in os.environ:
        jax.config.update(
            "jax_compilation_cache_dir",
            str(Path(__file__).resolve().parents[1] / ".cache" / "jax-compilation"),
        )
    # Cache every program: most test programs compile in well under JAX's
    # default 1 s threshold but there are thousands of them.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
else:
    jax.config.update("jax_enable_compilation_cache", False)

# For tests that cap EM's max_iter for speed: EM stops before converging and
# says so, which is expected there, not a failure.
em_stops_at_max_iter = pytest.mark.filterwarnings(
    "ignore:EM did not converge after max_iter=:UserWarning"
)

# For modules that fit every registered algorithm on the shared tiny synthetic
# fixtures: a small position_std, zero-rate electrodes and k-means seeding that
# finds fewer distinct points than components are properties of the fixture,
# not under test. Use as ``pytestmark = tiny_fixture_warnings``, or unpack it
# beside other marks: ``pytestmark = [pytest.mark.slow, *tiny_fixture_warnings]``.
tiny_fixture_warnings = [
    pytest.mark.filterwarnings("ignore:position_std \\(:UserWarning"),
    pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning"),
    pytest.mark.filterwarnings("ignore:Clusterless mark GLM:UserWarning"),
    pytest.mark.filterwarnings("ignore:Clusterless probe mixture:UserWarning"),
    pytest.mark.filterwarnings(
        "ignore:Number of distinct clusters:sklearn.exceptions.ConvergenceWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:electrode \\d+ has zero total encoding weight:UserWarning"
    ),
]


def pytest_runtest_teardown(item, nextitem):
    """Clear JAX's in-memory caches when the next test is in another module.

    Compiled kernels and the arrays they hold stay in JAX's caches for the
    whole session; over the suite they grew to 14.5 GB on a 16 GB CI runner,
    which then lost the job (the lowest-dependencies job peaks at 5.5 GB with
    this). Kernels shared by the tests of one module stay, and later modules
    reload theirs from the persistent compilation cache. Clearing after every
    test kept memory lower but ran past the 90-minute job limit.
    """
    if nextitem is None or nextitem.module is not item.module:
        jax.clear_caches()
        gc.collect()


# ==============================================================================
# SHARDING ACROSS CI JOBS
# ==============================================================================

# Seconds per test (setup, call and teardown) on a CI runner, keyed by test file
# and then by the rest of the node id.
SHARD_DURATIONS = Path(__file__).with_name("shard_durations.json")


def _split_nodeid(nodeid):
    file, _, name = nodeid.partition("::")
    return file, name


def pytest_addoption(parser):
    group = parser.getgroup("shard", "splitting the run across CI jobs")
    group.addoption(
        "--shard",
        metavar="I/N",
        help=(
            "Run the I-th of N shards (1-based): whole test files in collection"
            " order, cut into N runs of about equal time by"
            " tests/shard_durations.json."
        ),
    )
    group.addoption(
        "--store-shard-durations",
        metavar="PATH",
        help="Write each test's seconds (setup, call and teardown) to PATH as JSON.",
    )


def _parse_shard(spec):
    index, _, count = spec.partition("/")
    if not (index.isdigit() and count.isdigit() and 1 <= int(index) <= int(count)):
        msg = f"--shard expects I/N with 1 <= I <= N, got {spec!r}"
        raise pytest.UsageError(msg)
    return int(index) - 1, int(count)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Keep the test files of the shard ``--shard`` asks for.

    Runs after ``-m`` and ``-k`` have deselected, so the shards split the time
    of the tests that run. Each file stays in one shard, in collection order:
    splitting a module would compile its programs in two jobs, since the cache
    clear above runs at module boundaries. A file goes to the shard holding the
    midpoint of its time on the running total; a test missing from
    ``shard_durations.json`` counts as the mean of the listed ones.
    """
    spec = config.getoption("--shard")
    if spec is None or not items:
        return
    index, count = _parse_shard(spec)
    durations = json.loads(SHARD_DURATIONS.read_text())
    listed = [
        durations.get(file, {}).get(name)
        for file, name in map(_split_nodeid, (item.nodeid for item in items))
    ]
    known = [seconds for seconds in listed if seconds is not None]
    default = sum(known) / len(known) if known else 1.0

    file_seconds: dict[str, float] = {}
    for item, seconds in zip(items, listed, strict=True):
        file = _split_nodeid(item.nodeid)[0]
        file_seconds[file] = file_seconds.get(file, 0.0) + (
            default if seconds is None else seconds
        )
    total = sum(file_seconds.values())
    shard_of = {}
    elapsed = 0.0
    for file, seconds in file_seconds.items():
        shard_of[file] = min(int((elapsed + seconds / 2) / total * count), count - 1)
        elapsed += seconds

    selected, deselected = [], []
    for item in items:
        in_shard = shard_of[_split_nodeid(item.nodeid)[0]] == index
        (selected if in_shard else deselected).append(item)
    config.hook.pytest_deselected(items=deselected)
    items[:] = selected


_test_seconds: dict[str, float] = {}


def pytest_runtest_logreport(report):
    _test_seconds[report.nodeid] = _test_seconds.get(report.nodeid, 0.0) + (
        report.duration
    )


def pytest_sessionfinish(session):
    path = session.config.getoption("--store-shard-durations")
    if path is not None:
        seconds: dict[str, dict[str, float]] = {}
        for nodeid, total in _test_seconds.items():
            file, name = _split_nodeid(nodeid)
            seconds.setdefault(file, {})[name] = round(total, 3)
        Path(path).write_text(json.dumps(seconds, indent=2, sort_keys=True) + "\n")


# ==============================================================================
# TOLERANCES
# ==============================================================================
# Which bound to use, and when to derive or name one instead: CONTRIBUTING.md,
# "Test tolerances".

# Bit-identical: only where the code promises it, never for GPU float32.
EXACT: dict[str, float] = {"rtol": 0.0, "atol": 0.0}
# Float64 rounding: about 4500 float64 eps relative, and 45 at magnitude 1.
FLOAT64_ROUNDING: dict[str, float] = {"rtol": 1e-12, "atol": 1e-14}
# Float32 rounding: about 8 float32 eps, relative and at magnitude 1.
FLOAT32_ROUNDING: dict[str, float] = {"rtol": 1e-6, "atol": 1e-6}
# The same bounds without atol: the default for positive probabilities and
# densities. The atols above check nothing at or below about 1e-14 (float64)
# and 1e-6 (float32), and allow 10% at ten times that. Values that may be
# exactly zero need an atol.
FLOAT64_RELATIVE: dict[str, float] = {"rtol": 1e-12, "atol": 0.0}
FLOAT32_RELATIVE: dict[str, float] = {"rtol": 1e-6, "atol": 0.0}


def tolerance(
    is_float64: bool,
    float32: dict[str, float] = FLOAT32_ROUNDING,
    *,
    float64: dict[str, float] = FLOAT64_ROUNDING,
) -> dict[str, float]:
    """The rounding bound for compared values of float64 or float32.

    Parameters
    ----------
    is_float64 : bool
        Whether the compared values are float64, such as ``x64`` in a test
        parametrized over JAX's 64-bit mode or ``dtype == np.float64``.
    float32 : dict of str to float, optional
        The float32 bound, FLOAT32_ROUNDING by default.
    float64 : dict of str to float, optional
        The float64 bound, FLOAT64_ROUNDING by default.

    Returns
    -------
    dict of str to float
        ``rtol`` and ``atol`` keyword arguments for ``np.testing.assert_allclose``.
    """
    return float64 if is_float64 else float32


def _within_limit(bound: float, limit: float, source: str) -> float:
    """``bound``, which must not exceed ``limit``."""
    assert bound <= limit, (
        f"derived bound {bound:.3g} ({source}) exceeds the limit {limit:.3g}"
    )
    return bound


def assert_finite_allclose(
    actual, desired, bound: dict[str, float], err_msg: str = ""
) -> None:
    """``np.testing.assert_allclose`` that also fails on NaN or infinity.

    ``assert_allclose`` passes NaN at the same places of both arguments
    (``equal_nan=True``), and infinities of the same sign, so a corruption that
    makes both computations NaN passes it. Use this where the compared values
    must be finite, as ``np.allclose``, an inequality, or a comparison of a
    difference would require.

    Parameters
    ----------
    actual, desired : array_like
        The compared values, as for ``np.testing.assert_allclose``.
    bound : dict of str to float
        A named bound, such as FLOAT32_ROUNDING.
    err_msg : str, optional
        Printed on failure.
    """
    for name, values in (("actual", actual), ("desired", desired)):
        n_nonfinite = np.size(values) - np.count_nonzero(np.isfinite(values))
        assert n_nonfinite == 0, f"{n_nonfinite} non-finite {name} entries. {err_msg}"
    np.testing.assert_allclose(actual, desired, **bound, err_msg=err_msg)


def assert_within(actual, desired, *, rtol: float, atol) -> None:
    """``|actual - desired| <= atol + rtol * |desired|`` entrywise.

    For an ``atol`` that differs between entries, which
    ``np.testing.assert_allclose`` does not accept. NaN fails.

    Parameters
    ----------
    actual, desired : array_like
        The compared values, of equal shapes.
    rtol : float
        The relative bound.
    atol : float or array_like
        The absolute bound, broadcast against the values.
    """
    actual = np.asarray(actual, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    assert actual.shape == desired.shape
    error = np.abs(actual - desired)
    bound = np.broadcast_to(atol + rtol * np.abs(desired), error.shape)
    worst = int(np.argmax(error - bound))
    assert np.all(error <= bound), (
        f"{int((~(error <= bound)).sum())} of {error.size} entries exceed the "
        f"tolerance; worst at {worst}: |{actual.flat[worst]} - "
        f"{desired.flat[worst]}| = {error.flat[worst]:.3g} > {bound.flat[worst]:.3g}"
    )


def approx(expected, bound: dict[str, float]):
    """``pytest.approx`` with a named bound's ``rtol`` and ``atol``.

    ``pytest.approx`` allows the larger of the two, where
    ``np.testing.assert_allclose`` allows their sum.

    Parameters
    ----------
    expected : float, array_like, or mapping of floats
        The expected value, as for ``pytest.approx``.
    bound : dict of str to float
        A named bound, such as FLOAT64_ROUNDING.

    Returns
    -------
    ApproxBase
        Compares equal to values within the bound of ``expected``.
    """
    return pytest.approx(expected, rel=bound["rtol"], abs=bound["atol"])


def scaled(
    n_terms: int, dtype: DTypeLike, scale: float, *, limit: float
) -> dict[str, float]:
    """The rounding bound of ``n_terms`` operations on values up to ``scale``.

    Each rounded floating-point operation has an error of at most the unit
    roundoff u = eps / 2 of its result. A value computed by at most
    ``n_terms`` additions or products (a length-``n_terms`` sum or dot
    product, or a recursion of ``n_terms`` steps) whose operands and partial
    results are at most ``scale`` in magnitude is off by at most
    ``n_terms * u * scale`` to first order (Higham, *Accuracy and Stability
    of Numerical Algorithms*, 2nd ed., section 3.1). The bound is
    ``n_terms * eps * scale``, a factor of 2 for second-order terms.

    It is an absolute bound on every element, so it does not shrink with the
    element: use it where small or zero results come from cancellation
    between larger terms, such as the off-diagonal entries of a projected
    matrix or a sum that should be zero, where an elementwise rtol fails
    correct code.

    Parameters
    ----------
    n_terms : int
        Operations, or terms of the longest sum, behind each compared value.
    dtype : dtype
        The dtype the values were computed in.
    scale : float
        The largest magnitude of the operands and partial results, such as
        ``np.abs(terms).max()`` or a matrix norm.
    limit : float
        The largest atol the check accepts, justified independently of the
        values compared, such as the bound the check had before it was
        derived. A count or scale taken from a corrupted result could
        otherwise widen the bound until it checks nothing.

    Returns
    -------
    dict of str to float
        ``rtol`` 0 and ``atol`` ``n_terms * eps * scale``, for
        ``np.testing.assert_allclose`` or ``approx``.

    Raises
    ------
    AssertionError
        If the derived atol exceeds ``limit``.
    """
    atol = n_terms * float(np.finfo(dtype).eps) * scale
    source = f"{n_terms} terms at scale {scale:.3g}"
    return {"rtol": 0.0, "atol": _within_limit(atol, limit, source)}


def conditioned(
    condition_number: float,
    dtype: DTypeLike,
    scale: float | None = None,
    *,
    limit: float,
) -> dict[str, float]:
    """The rounding bound of an ill-conditioned operation.

    An operation whose relative condition number is kappa, computed by a
    backward-stable method, has a relative error of at most about kappa * u,
    with u = eps / 2 the unit roundoff (first order; Higham, *Accuracy and
    Stability of Numerical Algorithms*, 2nd ed., sections 1.6 and 7.1). For a
    linear solve or inverse, kappa is the matrix's condition number; for
    ``exp(x)``, it is ``|x|``. The bound is ``condition_number * eps``, a
    factor of 2 for second-order terms.

    Parameters
    ----------
    condition_number : float
        The relative condition number, such as ``np.linalg.cond(matrix)``.
    dtype : dtype
        The dtype the operation ran in.
    scale : float, optional
        For an absolute bound, the magnitude the error is relative to, such as
        1 for a product with an inverse compared with the identity, whose
        zero entries a relative bound cannot compare. By default the bound is
        relative.
    limit : float
        The largest bound (rtol, or with ``scale`` atol) the check accepts,
        justified independently of the values compared, such as the bound the
        check had before it was derived. A condition number taken from a
        corrupted or nearly singular result could otherwise widen the bound
        until it checks nothing.

    Returns
    -------
    dict of str to float
        ``rtol`` ``condition_number * eps`` and ``atol`` 0, or with ``scale``,
        ``rtol`` 0 and ``atol`` ``condition_number * eps * scale``.

    Raises
    ------
    AssertionError
        If the derived bound exceeds ``limit``.
    """
    error = condition_number * float(np.finfo(dtype).eps)
    if scale is not None:
        error *= scale
    _within_limit(error, limit, f"condition number {condition_number:.3g}")
    if scale is None:
        return {"rtol": error, "atol": 0.0}
    return {"rtol": 0.0, "atol": error}


def exact_on_cpu(accelerator: dict[str, float]) -> dict[str, float]:
    """EXACT on the CPU backend, ``accelerator`` on a GPU.

    Some float32 results are bit-identical between two runs or two code paths
    on the CPU but differ by one or two ulps on an A100: atomic additions in
    the transition M-step and per-compile kernel choice (#367 makes those
    deterministic), and a local KDE row's dependence on its count block (not
    yet traced). Their checks stay exact where the backend is deterministic.

    Parameters
    ----------
    accelerator : dict of str to float
        The bound on a GPU, such as FLOAT32_ROUNDING.

    Returns
    -------
    dict of str to float
        EXACT under ``jax.default_backend() == "cpu"``, else ``accelerator``.
    """
    return EXACT if jax.default_backend() == "cpu" else accelerator


# The largest row-sum error of a RandomWalk the tests accept, whatever tolerance
# its scaling stops at: the bound most row-sum checks had before it was derived.
UNIFORM_DENSITY_LIMIT = 1e-10


def uniform_density_scaling(n_steps: int = 1) -> dict[str, float]:
    """The bound on a ``RandomWalk``'s row sums, set by its scaling's stopping rule.

    The scaling that keeps a uniform density uniform stops once every row sums
    to one within ``_UNIFORM_DENSITY_TOLERANCE`` (1e-12), so a row sum, or the
    stationarity ``volumes @ transition == volumes`` it implies, is off by up to
    that tolerance, not by float64 rounding. Re-summing a row in another order
    adds ``n_bins * eps`` (under 2e-13 for the fixtures' few hundred bins), so
    the bound is twice the tolerance. Each step of a density propagated
    through the matrix adds one row-sum error.

    Parameters
    ----------
    n_steps : int, optional
        Times the density is multiplied by the matrix; 1 for a row sum.

    Returns
    -------
    dict of str to float
        ``rtol`` 0 and ``atol`` ``2 * n_steps * _UNIFORM_DENSITY_TOLERANCE``.

    Raises
    ------
    AssertionError
        If the bound exceeds ``UNIFORM_DENSITY_LIMIT`` per step, so that a looser
        stopping tolerance fails the checks instead of loosening them.
    """
    row_sum_error = _within_limit(
        2 * _UNIFORM_DENSITY_TOLERANCE, UNIFORM_DENSITY_LIMIT, "row sum"
    )
    return {"rtol": 0.0, "atol": n_steps * row_sum_error}


# ==============================================================================
# SYNTHETIC RESULTS BUILDERS
# ==============================================================================


def traced_peak(function: Callable[[], _T]) -> tuple[_T, int]:
    """``function()`` and the peak of the memory it allocates, in bytes.

    Counts what ``tracemalloc`` sees (NumPy's arrays, not JAX's) above what is
    traced before the call, and leaves tracing on where it was already, as with
    ``python -X tracemalloc``.
    """
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        result = function()
        return result, tracemalloc.get_traced_memory()[1] - before
    finally:
        if not was_tracing:
            tracemalloc.stop()


@contextmanager
def precision_mode(x64: bool):
    """Set JAX's global x64 flag for the block, then restore the previous one."""
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", x64)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


@pytest.fixture
def x64():
    """Enable float64 for the rest of the test."""
    with precision_mode(True):
        yield


def set_place_grid(environment, **fields):
    """Give ``environment`` a hand-built grid holding ``fields``.

    For tests of code that reads a few fitted attributes: the given
    ``PlaceGrid`` fields replace those of the current grid (if any), other
    fields of a new grid are None, and the grid counts as fitted with the
    environment's current configuration. The cache is cleared, as by a fit.

    Returns
    -------
    environment : Environment
    """
    grid = environment._place_grid
    values = (
        dict.fromkeys(item.name for item in dataclasses.fields(PlaceGrid))
        if grid is None
        else {item.name: getattr(grid, item.name) for item in dataclasses.fields(grid)}
    )
    values.update(fields, configuration=environment._grid_configuration())
    environment._place_grid = PlaceGrid(**values)
    environment.clear_cache()
    return environment


@contextmanager
def accept_touching_edges():
    """Run as versions that accepted touching edges did.

    For tests of what saved models still run: ``fit_place_grid`` refuses edges
    that touch in the 1-D layout at different nodes.
    """
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            "non_local_detector.environment._disconnected_neighbors",
            lambda configuration: [],
        )
        yield


def fit_touching_edges(environment):
    """Fit a track's grid under ``accept_touching_edges``."""
    with accept_touching_edges():
        return environment.fit_place_grid()


def make_state_bins_results(
    state_names,
    position_columns,
    n_time=10,
    seed=0,
):
    """Build a synthetic results ``xr.Dataset`` matching ``predict()`` output.

    ``acausal_posterior`` has dims ``(time, state_bins)`` where ``state_bins`` is
    a MultiIndex over ``("state", *position_columns)`` — the same layout the
    detector classes produce. Each state is given the same per-state position
    grid, and the posterior mass is random but normalized over ``state_bins`` at
    each time step.

    Parameters
    ----------
    state_names : sequence of str
        Discrete state labels, one block of position bins per state.
    position_columns : dict[str, np.ndarray]
        Mapping from position-dim name (e.g. ``"position"`` for 1D or
        ``"x_position"``/``"y_position"`` for 2D) to the 1-D array of position
        values for a single state. All arrays must have the same length
        (the number of position bins per state); they are interpreted as
        paired columns, not a Cartesian grid.
    n_time : int, optional
        Number of time steps, by default 10.
    seed : int, optional
        RNG seed for reproducibility, by default 0.

    Returns
    -------
    xr.Dataset
        Dataset with ``acausal_posterior`` (time, state_bins).
    """
    rng = np.random.default_rng(seed)
    state_names = np.asarray(state_names)
    n_states = len(state_names)
    n_bins = len(next(iter(position_columns.values())))

    arrays = [np.repeat(state_names, n_bins)]
    names = ["state"]
    for name, values in position_columns.items():
        arrays.append(np.tile(np.asarray(values, dtype=float), n_states))
        names.append(name)
    mindex = pd.MultiIndex.from_arrays(arrays, names=names)

    raw = rng.random((n_time, len(mindex)))
    raw = raw / raw.sum(axis=1, keepdims=True)

    coords = xr.Coordinates.from_pandas_multiindex(mindex, "state_bins")
    return xr.Dataset(
        {"acausal_posterior": (("time", "state_bins"), raw)},
        coords={**coords, "time": np.arange(n_time, dtype=float)},
    )


# ==============================================================================
# ENVIRONMENT FIXTURES
# ==============================================================================


@pytest.fixture
def simple_1d_environment():
    """Simple 1D linear environment with 1.0 bin size, range [0, 10].

    Returns:
        Environment: Fitted environment with 10 position bins.
    """
    env = Environment(
        environment_name="line", place_bin_size=1.0, position_range=((0.0, 10.0),)
    )
    # Provide position array for fit_place_grid to determine dimensions
    dummy_pos = np.linspace(0.0, 10.0, 11)[:, None]
    env = env.fit_place_grid(position=dummy_pos, infer_track_interior=False)
    assert env.place_bin_centers_ is not None
    return env


# ==============================================================================
# SIMULATION HELPERS
# ==============================================================================


def spread_over_sample_bins(rng, time, counts, sampling_frequency):
    """Spike times for per-sample spike counts, unsorted.

    Each sample's spikes fall uniformly within its decode bin, which
    ``time_edges_from_centers`` centres on the sample; putting them all on the
    sample time instead would bias recovered quantities by half a bin.

    Parameters
    ----------
    rng : numpy.random.Generator
    time : np.ndarray, shape (n_time,)
        Sample times in seconds.
    counts : np.ndarray, shape (n_time,)
        Spike count per sample.
    sampling_frequency : float
        Samples per second.

    Returns
    -------
    spike_times : np.ndarray, shape (counts.sum(),)
    """
    jitter = rng.uniform(-0.5, 0.5, counts.sum()) / sampling_frequency
    return np.repeat(time, counts) + jitter


# ==============================================================================
# ASSERTION HELPERS
# ==============================================================================


def assert_stochastic_matrix(matrix, bound: dict[str, float] | None = None):
    """Assert matrix is row-stochastic (each row sums to 1).

    Parameters
    ----------
    matrix : array-like
        2D array to validate.
    bound : dict of str to float, optional
        The row sums' bound. Defaults to the rounding bound of the matrix's
        dtype (``tolerance(matrix.dtype == np.float64)``).

    Raises
    ------
    AssertionError
        If validation fails.
    """
    assert matrix.ndim == 2, "Stochastic matrix must be 2D"
    assert matrix.shape[0] == matrix.shape[1], "Must be square matrix"
    assert np.all(matrix >= 0), "Elements must be non-negative"

    if bound is None:
        bound = tolerance(matrix.dtype == np.float64)
    row_sums = matrix.sum(axis=1)
    assert np.allclose(row_sums, 1.0, **bound), (
        f"Rows must sum to 1, got row sums: {row_sums}"
    )
