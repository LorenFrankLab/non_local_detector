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
from contextlib import contextmanager
from pathlib import Path

import jax
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from non_local_detector.environment import Environment, PlaceGrid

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
# ROUNDING TOLERANCES
# ==============================================================================
# Bounds for comparing two computations of the same quantity that differ only
# in floating-point rounding (reordered reductions, another code path, another
# block size). The bound follows the dtype, not the platform: a GPU float32
# comparison uses FLOAT32_ROUNDING like a CPU one. A GPU float32 matmul that
# misses it is usually running in TF32; the fix is precision=HIGHEST at the
# call site, not a looser bound. Model-level tolerances (approximations,
# references, statistical recovery) are not rounding and are named, with their
# reason, in the test that uses them. See CONTRIBUTING.md, "Test tolerances".

# Bit-identical: only where the code promises it, never for GPU float32.
EXACT: dict[str, float] = {"rtol": 0.0, "atol": 0.0}
# Float64 rounding, on CPU and GPU.
FLOAT64_ROUNDING: dict[str, float] = {"rtol": 1e-10, "atol": 1e-10}
# Float32 rounding (about 8 float32 eps), on CPU and GPU, including rounding
# that iterations amplify, such as an EM trace.
FLOAT32_ROUNDING: dict[str, float] = {"rtol": 1e-6, "atol": 1e-5}
# The same bounds without atol, for quantities of small magnitude, where the
# atol above dominates: FLOAT32_ROUNDING checks nothing at or below about 1e-5
# (and allows 10% at 1e-4), FLOAT64_ROUNDING nothing at or below about 1e-10.
# Values that may be exactly zero need the atol.
FLOAT64_RELATIVE: dict[str, float] = {"rtol": 1e-10, "atol": 0.0}
FLOAT32_RELATIVE: dict[str, float] = {"rtol": 1e-6, "atol": 0.0}


def tolerance(
    is_float64: bool, float32: dict[str, float] = FLOAT32_ROUNDING
) -> dict[str, float]:
    """The rounding bound for compared values of float64 or float32.

    Parameters
    ----------
    is_float64 : bool
        Whether the compared values are float64, such as ``x64`` in a test
        parametrized over JAX's 64-bit mode or ``dtype == np.float64``.
    float32 : dict of str to float, optional
        The float32 bound, FLOAT32_ROUNDING by default.

    Returns
    -------
    dict of str to float
        ``rtol`` and ``atol`` keyword arguments for ``np.testing.assert_allclose``.
    """
    return FLOAT64_ROUNDING if is_float64 else float32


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


# ==============================================================================
# SYNTHETIC RESULTS BUILDERS
# ==============================================================================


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


def assert_stochastic_matrix(matrix, rtol=None, atol=None):
    """Assert matrix is row-stochastic (each row sums to 1).

    Parameters
    ----------
    matrix : array-like
        2D array to validate.
    rtol : float, optional
        Relative tolerance for row sum check. Defaults to the rounding bound
        of the matrix's dtype (``tolerance(matrix.dtype == np.float64)``).
    atol : float, optional
        Absolute tolerance for row sum check. Defaults like ``rtol``.

    Raises
    ------
    AssertionError
        If validation fails.
    """
    assert matrix.ndim == 2, "Stochastic matrix must be 2D"
    assert matrix.shape[0] == matrix.shape[1], "Must be square matrix"
    assert np.all(matrix >= 0), "Elements must be non-negative"

    bound = tolerance(matrix.dtype == np.float64)
    rtol = bound["rtol"] if rtol is None else rtol
    atol = bound["atol"] if atol is None else atol
    row_sums = matrix.sum(axis=1)
    assert np.allclose(row_sums, 1.0, rtol=rtol, atol=atol), (
        f"Rows must sum to 1, got row sums: {row_sums}"
    )
