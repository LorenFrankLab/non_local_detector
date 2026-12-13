"""Batched sorted likelihoods retain an independent per-neuron reference."""

import math
from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import xlogy

from non_local_detector.likelihoods import (
    sorted_spikes_diffusion,
    sorted_spikes_glm,
    sorted_spikes_kde,
    sorted_spikes_mrf,
)
from tests.conftest import precision_mode
from tests.likelihoods.conftest import EXACT, spike_counts_by_edge_comparison


@pytest.fixture
def float32_arithmetic():
    # These references intentionally round every operation to float32. The
    # separate mixed-input and native tests retain their real x64 policies.
    with precision_mode(False):
        yield


def inputs(backend, fields):
    edges = np.array([0.0, 0.002, 0.004, 0.006, 0.008, 0.010])
    # Unsorted data, duplicate boundary events and the closed final bin.
    spikes = [
        np.array([0.010, 0.002, 0.002, -0.001, 0.001]),
        np.array([0.003, 0.006, 0.010]),
        np.array([]),
    ]
    fields = jnp.asarray(fields)
    arguments = {
        "position_time": edges[[0, -1]],
        "position": np.zeros((2, 1)),
        "spike_times": spikes,
        "environment": None,
        "place_fields": fields,
        "no_spike_part_log_likelihood": fields.sum(axis=0),
        "is_track_interior": np.array([True, False, True, True]),
        "disable_progress_bar": True,
        "time_edges": edges,
    }
    if backend is sorted_spikes_kde:
        arguments.update(
            marginal_models=[None] * 3,
            occupancy_model=None,
            occupancy=None,
            mean_rates=np.ones(3),
        )
    elif backend in (sorted_spikes_diffusion, sorted_spikes_mrf):
        arguments.update(occupancy=None, mean_rates=np.ones(3))
    else:
        arguments.update(coefficients=np.zeros((3, 1)), emission_design_info=None)
    return arguments


def reference(arguments, rows):
    edges = arguments["time_edges"]
    start, stop, _ = (slice(None) if rows is None else rows).indices(len(edges) - 1)
    stop = max(start, stop)
    fields = np.asarray(arguments["place_fields"])
    dtype = fields.dtype
    duration = np.diff(edges)[start:stop].astype(dtype)
    interior = arguments["is_track_interior"]
    likelihood = np.zeros((stop - start, interior.sum()), dtype=dtype)
    for spikes, rates in zip(arguments["spike_times"], fields, strict=True):
        counts = spike_counts_by_edge_comparison(spikes, edges, rows)
        likelihood += xlogy(
            counts.astype(dtype)[:, None], rates[interior][None, :] * duration[:, None]
        )
    likelihood -= (
        duration[:, None]
        * np.asarray(arguments["no_spike_part_log_likelihood"])[interior]
    )
    return likelihood


def float64_emission(counts, rates, durations, summed_rates):
    """Non-local emission from the same inputs, summed exactly over neurons."""
    counts = np.asarray(counts, np.float64)
    rates = np.asarray(rates, np.float64)
    durations = np.asarray(durations, np.float64)
    terms = xlogy(
        counts.T[:, :, None], rates[:, None, :] * durations[None, :, None]
    )  # (n_neurons, n_rows, n_bins)
    total = np.array(
        [[math.fsum(column) for column in row.T] for row in terms.transpose(1, 0, 2)]
    ).reshape(counts.shape[0], rates.shape[1])
    return total - durations[:, None] * np.asarray(summed_rates, np.float64)


def unix_epoch_durations(n_rows, dtype):
    """Durations of a uniform 500 Hz grid that starts at a Unix-epoch time.

    The edges are exact multiples of 2 ms from the start, but float64 cannot
    represent times near 1.6e9 s to better than about 2.4e-7 s, so the
    differences take two distinct values, as in real recordings.
    """
    edges = 1_625_935_757.7008803 + np.arange(n_rows + 1) * 0.002
    return np.diff(edges).astype(dtype)


def assert_within_ulps(actual, exact, dtype, ulps=16):
    """Each element lies within ``ulps`` units in the last place of ``exact``."""
    actual = np.asarray(actual, np.float64)
    spacing = np.spacing(np.abs(exact).astype(dtype)).astype(np.float64)
    error = np.abs(actual - exact) / spacing
    assert np.all(error <= ulps), f"max error {np.max(error):.1f} ulp > {ulps}"


@pytest.mark.parametrize("backend", [sorted_spikes_kde, sorted_spikes_glm])
@pytest.mark.parametrize("rows", [None, slice(1, 4), slice(4, 5), slice(2, 2)])
@pytest.mark.parametrize("zero", [False, True])
def test_sorted_accumulation_matches_per_neuron_xlogy(
    backend, rows, zero, float32_arithmetic
):
    fields = np.array(
        [[0.8, 7.0, 12.0, 0.2], [4.0, 3.0, 2.0, 8.0], [0.5, 11.0, 0.1, 7.0]],
        dtype=np.float32,
    )
    if zero:
        fields[:, 2] = 0.0
        fields[0, 3] = 0.0
    arguments = inputs(backend, fields)
    function = (
        backend.predict_sorted_spikes_kde_log_likelihood
        if backend is sorted_spikes_kde
        else backend.predict_sorted_spikes_glm_log_likelihood
    )
    actual = function(**arguments, row_slice=rows)
    expected = reference(arguments, rows)
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    # The matrix path sums log(rate) + log(duration), which rounds differently
    # from the per-neuron xlogy(count, rate * duration); both stay within a
    # few ulp of the exact sum.
    finite = np.isfinite(expected)
    exact = float64_nonlocal_emission(
        arguments["spike_times"], arguments | {"row_slice": rows}
    )
    assert_within_ulps(np.asarray(actual)[finite], exact[finite], np.float32)
    np.testing.assert_array_equal(np.asarray(actual)[~finite], expected[~finite])
    if zero:
        # Zero rates take the per-neuron xlogy fallback.
        np.testing.assert_allclose(actual, expected, **EXACT)
    if rows is not None:
        np.testing.assert_allclose(actual, function(**arguments)[rows], **EXACT)


@pytest.mark.parametrize("backend", [sorted_spikes_kde, sorted_spikes_glm])
def test_finite_nonlocal_fields_do_not_dispatch_xlogy_for_each_neuron(
    backend, monkeypatch, float32_arithmetic
):
    """The measured eager neuron-loop bottleneck must actually be removed."""
    fields = np.full((3, 4), 3.0, dtype=np.float32)
    arguments = inputs(backend, fields)
    original = jax.scipy.special.xlogy
    calls = []

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(jax.scipy.special, "xlogy", record)
    function = (
        backend.predict_sorted_spikes_kde_log_likelihood
        if backend is sorted_spikes_kde
        else backend.predict_sorted_spikes_glm_log_likelihood
    )
    actual = function(**arguments)
    actual.block_until_ready()
    np.testing.assert_allclose(actual, reference(arguments, None), **EXACT)
    assert len(calls) <= 1, "non-local prediction still dispatches per-neuron xlogy"


@pytest.mark.parametrize("backend", [sorted_spikes_kde, sorted_spikes_glm])
def test_many_neurons_preserve_singleton_and_ragged_chunk_values(backend):
    rng = np.random.default_rng(7301)
    edges = np.arange(514) * 0.002
    fields = jnp.asarray(rng.uniform(0.02, 40, (96, 257)).astype(np.float32))
    arguments = inputs(backend, np.ones((3, 4), np.float32))
    arguments.update(
        time_edges=edges,
        spike_times=[
            np.sort(
                np.r_[rng.uniform(0, edges[-1], 10 + index % 29), edges[100], edges[-1]]
            )
            for index in range(96)
        ],
        place_fields=fields,
        no_spike_part_log_likelihood=fields.sum(axis=0),
        is_track_interior=np.ones(257, bool),
    )
    if backend is sorted_spikes_kde:
        arguments.update(marginal_models=[None] * 96, mean_rates=np.ones(96))
    else:
        arguments["coefficients"] = np.zeros((96, 1))
    function = (
        backend.predict_sorted_spikes_kde_log_likelihood
        if backend is sorted_spikes_kde
        else backend.predict_sorted_spikes_glm_log_likelihood
    )
    full = function(**arguments)
    for rows in [
        slice(0, 1),
        slice(1, 57),
        slice(57, 300),
        slice(300, 513),
        slice(512, 513),
    ]:
        np.testing.assert_allclose(
            function(**arguments, row_slice=rows), full[rows], **EXACT
        )


@pytest.mark.parametrize(
    "backend",
    [sorted_spikes_kde, sorted_spikes_glm, sorted_spikes_diffusion, sorted_spikes_mrf],
)
@pytest.mark.parametrize("rows", [None, slice(37, 901), slice(100, 100)])
@pytest.mark.parametrize("zero_rate", [False, True])
def test_nonlocal_sorted_blocks_match_unblocked(backend, rows, zero_rate, monkeypatch):
    """Bounded host count blocks reproduce the single-block emission exactly."""
    import non_local_detector.likelihoods.common.poisson as poisson

    rng = np.random.default_rng(7307)
    edges = np.arange(1001) * 0.002
    fields = rng.uniform(0.02, 40, (3, 6)).astype(np.float32)
    if zero_rate:
        fields[1, 2] = 0.0  # unsafe products take the per-neuron xlogy fallback
    fields = jnp.asarray(fields)
    arguments = inputs(backend, np.ones((3, 4), np.float32))
    arguments.update(
        time_edges=edges,
        spike_times=[np.sort(rng.uniform(0, edges[-1], 40)) for _ in range(3)],
        place_fields=fields,
        no_spike_part_log_likelihood=fields.sum(axis=0),
        is_track_interior=np.ones(6, bool),
    )
    name = backend.__name__.rsplit(".", 1)[1]
    function = getattr(backend, f"predict_{name}_log_likelihood")
    unblocked = function(**arguments, row_slice=rows)
    original = poisson.spike_counts_matrix
    block_rows = []

    def spy(*args, **kwargs):
        counts = original(*args, **kwargs)
        block_rows.append(counts.shape[0])
        return counts

    monkeypatch.setattr(poisson, "spike_counts_matrix", spy)
    # Three neurons of int64 counts: a 128-row block budget.
    monkeypatch.setattr(poisson, "COUNT_BLOCK_BYTES", 128 * 3 * 8)
    blocked = function(**arguments, row_slice=rows)
    np.testing.assert_array_equal(blocked, unblocked)
    start, stop, _ = (slice(None) if rows is None else rows).indices(len(edges) - 1)
    assert sum(block_rows) == stop - start
    assert max(block_rows, default=0) <= 128


@pytest.mark.parametrize("backend", [sorted_spikes_kde, sorted_spikes_glm])
@pytest.mark.parametrize("count_blocks", [False, True])
def test_irregular_grid_rows_do_not_depend_on_partition(
    backend, count_blocks, monkeypatch
):
    """A row's emission is the same for any row range that contains it.

    Blocks that start at the request's first row put a row in a different
    block for each partition. When a block's arithmetic path followed its
    durations, that changed rows by up to 3.1e-5.
    """
    import non_local_detector.likelihoods.common.poisson as poisson

    rng = np.random.default_rng(7309)
    widths = np.full(200, 0.002)
    # Three distinct durations in rows [0, 64) and in the final rows [192, 200).
    widths[[5, 193]] = 0.003
    widths[[10, 197]] = 0.004
    edges = np.r_[0.0, np.cumsum(widths)]
    n_neurons = 32
    fields = jnp.asarray(rng.uniform(0.02, 40, (n_neurons, 6)).astype(np.float32))
    arguments = inputs(backend, np.ones((3, 4), np.float32))
    arguments.update(
        time_edges=edges,
        # About 1.5 spikes per neuron per row, so the two paths' rounding
        # differs on several rows.
        spike_times=[np.sort(rng.uniform(0, edges[-1], 300)) for _ in range(n_neurons)],
        place_fields=fields,
        no_spike_part_log_likelihood=fields.sum(axis=0),
        is_track_interior=np.ones(6, bool),
    )
    if backend is sorted_spikes_kde:
        arguments.update(
            marginal_models=[None] * n_neurons, mean_rates=np.ones(n_neurons)
        )
    else:
        arguments["coefficients"] = np.zeros((n_neurons, 1))
    function = (
        backend.predict_sorted_spikes_kde_log_likelihood
        if backend is sorted_spikes_kde
        else backend.predict_sorted_spikes_glm_log_likelihood
    )
    full = np.asarray(function(**arguments))
    if count_blocks:
        # int64 counts: a 64-row host block budget.
        monkeypatch.setattr(poisson, "COUNT_BLOCK_BYTES", 64 * n_neurons * 8)
    for bounds in [(0, 8, 200), (0, 70, 130, 200), (0, 3, 11, 64, 195, 199, 200)]:
        parts = [
            function(**arguments, row_slice=slice(start, stop))
            for start, stop in pairwise(bounds)
        ]
        np.testing.assert_allclose(np.concatenate(parts), full, **EXACT)


def test_float32_parameters_preserve_enabled_x64_accumulator_dtype():
    from non_local_detector.likelihoods.common import _poisson_nonlocal_log_likelihood

    with precision_mode(True):
        counts = jnp.ones((2, 1), dtype=jnp.int32)
        rates = jnp.ones((1, 3), dtype=jnp.float32)
        durations = jnp.full(2, 0.002, dtype=jnp.float32)
        summed = jnp.ones(3, dtype=jnp.float32)
        expected = (
            jnp.zeros((2, 3))
            + jax.scipy.special.xlogy(counts[:, 0, None], rates * durations[:, None])
            - durations[:, None] * summed
        )
        actual = _poisson_nonlocal_log_likelihood(counts, rates, durations, summed)
        assert actual.dtype == expected.dtype == jnp.float64
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("x64", [False, True])
def test_matrix_emission_accepts_any_durations(x64):
    """The matrix path depends only on the rates, never on bin durations.

    Real recordings with Unix-epoch times give two distinct bin durations and
    irregular grids give more; the exact per-neuron fallback is about 70x
    slower on an A100 for 305 units. Zero or non-finite rates stay exact.
    """
    from non_local_detector.likelihoods.common import _matrix_emission_is_safe

    with precision_mode(x64):
        dtype = np.float64 if x64 else np.float32
        rates = jnp.full((3, 4), 2.0, dtype=dtype)
        durations = unix_epoch_durations(64, dtype)
        assert np.unique(durations).size == 2
        three = durations.copy()
        three[5] = 0.003

        for safe_durations in (durations, three):
            assert _matrix_emission_is_safe(rates, jnp.asarray(safe_durations), dtype)
        for unsafe_rates in (rates.at[0, 0].set(0.0), rates.at[0, 0].set(jnp.inf)):
            assert not _matrix_emission_is_safe(
                unsafe_rates, jnp.asarray(durations), dtype
            )


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize(
    "kind", ["sparse", "coincident", "jittered", "zero", "nonfinite"]
)
def test_host_counts_match_float64_oracle_and_keep_xlogy_fallback(x64, kind):
    """Matrix rows stay near the exact sum; unsafe products keep ordered xlogy."""
    from non_local_detector.likelihoods.common import _poisson_nonlocal_log_likelihood

    with precision_mode(x64):
        rng = np.random.default_rng(8173)
        dtype = np.float64 if x64 else np.float32
        # Dyadic rate/exposure products isolate addition order from the
        # backend's scalar-versus-vector elementary-function rounding.
        rates = jnp.asarray(np.exp2(rng.integers(-4, 5, (96, 17))).astype(dtype))
        counts = rng.poisson(0.025, (139, 96)).astype(np.int32)
        counts[0] = 0
        counts[1, :4] = [3, 0, 2, 1]
        if kind == "coincident":
            counts[100] = 1
            counts[-1] = 2
        elif kind == "zero":
            rates = rates.at[0, 0].set(0)
        elif kind == "nonfinite":
            rates = rates.at[0, 0].set(jnp.nan).at[1, 1].set(jnp.inf)
        durations = jnp.full(len(counts), 2**-9, dtype=dtype)
        if kind == "jittered":
            durations = jnp.asarray(unix_epoch_durations(len(counts), dtype))
        summed = jnp.sum(rates, axis=0)
        expected = jnp.zeros((len(counts), rates.shape[1]))
        for neuron in range(len(rates)):
            expected += jax.scipy.special.xlogy(
                jnp.asarray(counts[:, neuron, None]),
                rates[neuron][None, :] * durations[:, None],
            )
        expected -= durations[:, None] * summed
        actual = _poisson_nonlocal_log_likelihood(counts, rates, durations, summed)
        if kind in ("zero", "nonfinite"):
            # Unsafe products take the sequential per-neuron xlogy fallback.
            np.testing.assert_array_equal(actual, expected)
        else:
            assert_within_ulps(
                actual, float64_emission(counts, rates, durations, summed), dtype
            )
        for rows in [slice(0, 1), slice(1, 73), slice(73, 139)]:
            np.testing.assert_array_equal(
                _poisson_nonlocal_log_likelihood(
                    counts[rows], rates, durations[rows], summed
                ),
                actual[rows],
            )


@pytest.mark.parametrize("host_counts", [False, True])
@pytest.mark.parametrize("durations_kind", ["uniform", "two_values", "nonuniform"])
def test_poisson_accumulation_preserves_rate_and_duration_gradients(
    host_counts,
    durations_kind,
):
    from non_local_detector.likelihoods.common import _poisson_nonlocal_log_likelihood

    with precision_mode(True):
        counts = np.array([[0, 2, 0], [1, 0, 0], [0, 0, 0], [1, 0, 3]], dtype=np.int32)
        if not host_counts:
            counts = jnp.asarray(counts)
        rates = jnp.array([[1.5, 0.2], [3.0, 2.2], [0.4, 7.0]])
        # Two distinct values use the matrix product; four use the fallback.
        durations = jnp.array(
            {
                "uniform": [0.002, 0.002, 0.002, 0.002],
                "two_values": [0.002, 0.003, 0.002, 0.003],
                "nonuniform": [0.002, 0.003, 0.004, 0.005],
            }[durations_kind]
        )

        def reference(rates, durations):
            value = jnp.zeros((len(counts), rates.shape[1]))
            for neuron in range(len(rates)):
                value += jax.scipy.special.xlogy(
                    jnp.asarray(counts[:, neuron, None], dtype=rates.dtype),
                    rates[neuron] * durations[:, None],
                )
            return jnp.sum(value - durations[:, None] * rates.sum(0))

        def actual(rates, durations):
            return jnp.sum(
                _poisson_nonlocal_log_likelihood(counts, rates, durations, rates.sum(0))
            )

        for derivative in [jax.jacfwd, jax.jacrev]:
            for result, expected in zip(
                derivative(actual, argnums=(0, 1))(rates, durations),
                derivative(reference, argnums=(0, 1))(rates, durations),
                strict=True,
            ):
                np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)


def per_neuron_jax_reference(position_time, position, spike_times, **arguments):
    """Sorted KDE log likelihood summed one neuron at a time with ``xlogy``.

    Kept independent of the package's accumulation helper; the local path
    calls the package predict directly.
    """
    arguments = arguments | {
        "position_time": position_time,
        "position": position,
        "spike_times": spike_times,
    }
    if arguments.get("is_local", False):
        return sorted_spikes_kde.predict_sorted_spikes_kde_log_likelihood(**arguments)
    edges = arguments["time_edges"]
    rows = arguments.get("row_slice")
    start, stop, _ = (slice(None) if rows is None else rows).indices(len(edges) - 1)
    stop = max(start, stop)
    durations = jnp.asarray(np.diff(edges)[start:stop])
    interior = arguments["is_track_interior"]
    likelihood = jnp.zeros((stop - start, int(np.sum(interior))))
    for spikes, rates in zip(
        arguments["spike_times"], arguments["place_fields"], strict=True
    ):
        counts = spike_counts_by_edge_comparison(spikes, edges, rows)
        likelihood += jax.scipy.special.xlogy(
            counts[:, None], rates[interior][None, :] * durations[:, None]
        )
    return (
        likelihood
        - durations[:, None] * arguments["no_spike_part_log_likelihood"][interior]
    )


def float64_nonlocal_emission(spike_times, arguments):
    """The per-neuron reference's emission, summed exactly in float64."""
    edges = arguments["time_edges"]
    rows = arguments.get("row_slice")
    start, stop, _ = (slice(None) if rows is None else rows).indices(len(edges) - 1)
    stop = max(start, stop)
    interior = arguments["is_track_interior"]
    fields = np.asarray(arguments["place_fields"])
    durations = np.asarray(np.diff(edges)[start:stop]).astype(fields.dtype)
    counts = np.stack(
        [
            spike_counts_by_edge_comparison(spikes, edges, rows)
            for spikes in spike_times
        ],
        axis=1,
    )
    return float64_emission(
        counts,
        fields[:, interior],
        durations,
        np.asarray(arguments["no_spike_part_log_likelihood"])[interior],
    )


def float64_oracle_reference(position_time, position, spike_times, **arguments):
    """Correctly rounded non-local emission; the local state is unchanged."""
    if arguments.get("is_local", False):
        return per_neuron_jax_reference(
            position_time, position, spike_times, **arguments
        )
    exact = float64_nonlocal_emission(spike_times, arguments)
    return jnp.asarray(exact.astype(np.asarray(arguments["place_fields"]).dtype))


@pytest.mark.parametrize("nonlocal_model", [False, True])
def test_many_neurons_match_native_posterior_and_evidence(nonlocal_model, monkeypatch):
    from non_local_detector import (
        Environment,
        NonLocalSortedSpikesDetector,
        SortedSpikesDecoder,
    )
    from non_local_detector.continuous_state_transitions import Uniform
    from non_local_detector.likelihoods import _SORTED_SPIKES_ALGORITHMS

    rng = np.random.default_rng(7303)
    position_time = np.linspace(0, 4, 501)
    position = (10 + 8 * np.sin(position_time * 2))[:, None]
    cls = NonLocalSortedSpikesDetector if nonlocal_model else SortedSpikesDecoder
    model = cls(
        environments=Environment(place_bin_size=2, position_range=((0, 20),)),
        continuous_transition_types=None if nonlocal_model else [[Uniform()]],
        infer_track_interior=False,
        sorted_spikes_algorithm_params={
            "position_std": 3,
            "block_size": 100,
            "disable_progress_bar": True,
        },
    )
    training_spikes = [np.sort(rng.uniform(0, 4, 12)) for _ in range(96)]
    model.fit(position_time, position, training_spikes)
    edges = np.arange(514) * 0.002
    spikes = [
        np.sort(np.r_[rng.uniform(0, edges[-1], 4), edges[100], edges[-1]])
        for _ in range(96)
    ]
    missing = np.zeros(513, bool)
    missing[240:250] = True
    arguments = {
        "time_edges": edges,
        "position_time": position_time,
        "position": position,
        "is_missing": missing,
        "return_outputs": "all",
    }
    registered = _SORTED_SPIKES_ALGORITHMS["sorted_spikes_kde"]
    optimized = registered.predict
    emissions = []

    def recording(position_time, position, spike_times, **kwargs):
        result = optimized(position_time, position, spike_times, **kwargs)
        if not kwargs.get("is_local", False):
            emissions.append((spike_times, kwargs, np.asarray(result)))
        return result

    results = {}
    for name, likelihood in [
        ("reference", per_neuron_jax_reference),
        ("oracle", float64_oracle_reference),
        ("optimized", recording),
    ]:
        with monkeypatch.context() as context:
            context.setitem(
                _SORTED_SPIKES_ALGORITHMS,
                "sorted_spikes_kde",
                replace(registered, predict=likelihood),
            )
            results[name] = model.predict(spikes, **arguments)
    assert _SORTED_SPIKES_ALGORITHMS["sorted_spikes_kde"].predict is optimized

    # The float32 emission stays within a few ulp of the exact float64 sum.
    assert emissions
    for spike_times, kwargs, emission in emissions:
        exact = float64_nonlocal_emission(spike_times, kwargs)
        assert_within_ulps(emission, exact, np.float32)

    # Downstream outputs are no further from the correctly rounded emission's
    # outputs than the per-neuron float32 reference is (within 3x: on GitHub's
    # Apple-silicon runners the posterior error reaches 2.5x). Every
    # probability output carries the same float32 forward-backward noise, and
    # one output's reference error is a single sample of it: on x86 the
    # predictive posterior's was 8.3e-7 while the others' were 1.8e-6 to
    # 1.3e-5, and the emission's error 3.5e-6. So the probabilities share the
    # largest of their reference errors as the bound.
    reference, oracle, actual = (
        results["reference"],
        results["oracle"],
        results["optimized"],
    )

    def max_difference(result, name):
        return np.max(np.abs(np.asarray(result[name]) - np.asarray(oracle[name])))

    probability_bound = max(
        max_difference(reference, name)
        for name in oracle.data_vars
        if name != "log_likelihood"
    )
    for name in oracle.data_vars:
        bound = (
            max_difference(reference, name)
            if name == "log_likelihood"
            else probability_bound
        )
        error = max_difference(actual, name)
        assert error <= 3 * bound + 1e-6, (name, error, bound)
    evidence = [
        np.asarray(result.attrs["marginal_log_likelihoods"])
        for result in (reference, oracle, actual)
    ]
    # Evidence magnitudes are large, so allow a few float32 ulp beyond the bound.
    floor = max(
        1e-6, 4 * float(np.max(np.spacing(np.abs(evidence[1]).astype(np.float32))))
    )
    assert np.max(np.abs(evidence[2] - evidence[1])) <= (
        2 * np.max(np.abs(evidence[0] - evidence[1])) + floor
    )
    np.testing.assert_array_equal(actual.is_missing, missing)


def test_matrix_blocks_compute_one_emission_product():
    """Each block's matrix path is one product, whatever its durations.

    The rates' log is taken once per call and each row adds its own duration
    term, so no block computes a product per distinct duration.
    """
    from non_local_detector.likelihoods.common import _poisson_nonlocal_log_likelihood

    # 256 rows: edge blocks and the interior block loop.
    counts = jnp.zeros((256, 5), dtype=jnp.int32)
    rates = jnp.ones((5, 7))
    jaxpr = jax.make_jaxpr(_poisson_nonlocal_log_likelihood)(
        counts, rates, jnp.full(256, 0.002), rates.sum(0)
    )

    def count(jaxpr, name):
        total = 0
        for eqn in jaxpr.eqns:
            total += eqn.primitive.name == name
            for value in eqn.params.values():
                for sub in value if isinstance(value, (tuple, list)) else (value,):
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        total += count(inner, name)
        return total

    def conds(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "cond":
                yield eqn
            for value in eqn.params.values():
                for sub in value if isinstance(value, (tuple, list)) else (value,):
                    inner = getattr(sub, "jaxpr", sub)
                    if hasattr(inner, "eqns"):
                        yield from conds(inner)

    branch_products = [
        sorted(count(branch.jaxpr, "dot_general") for branch in eqn.params["branches"])
        for eqn in conds(jaxpr.jaxpr)
    ]
    # Each block's cond chooses the matrix product or the xlogy fallback.
    assert branch_products
    assert all(products == [0, 1] for products in branch_products), branch_products


@pytest.mark.parametrize("zero_rate", [False, True])
def test_requests_ending_at_block_boundaries_match_full_range(zero_rate):
    """A request's rows equal the full-range call's wherever the request ends.

    Requests end one row before, exactly at, and one row after a 64-row block
    boundary of the decode grid, from block-aligned and mid-block first rows,
    so the block after the last requested row is sometimes empty and
    sometimes holds the final row.
    """
    from non_local_detector.likelihoods.common import _poisson_nonlocal_log_likelihood

    rng = np.random.default_rng(13)
    n_rows, block_rows = 200, 64
    counts = jnp.asarray(rng.poisson(0.5, (n_rows, 8)))
    rates = rng.uniform(0.1, 40, (8, 5)).astype(np.float32)
    if zero_rate:
        rates[2, 3] = 0.0  # unsafe products take the per-neuron xlogy fallback
    rates = jnp.asarray(rates)
    durations = jnp.asarray(rng.uniform(0.0019, 0.0021, n_rows).astype(np.float32))
    summed = rates.sum(axis=0)
    full = _poisson_nonlocal_log_likelihood(
        counts, rates, durations, summed, block_rows=block_rows
    )
    for start in (0, 1, 37, 63):
        for boundary in (block_rows, 2 * block_rows):
            for stop in (boundary - 1, boundary, boundary + 1):
                if stop <= start:
                    continue
                np.testing.assert_array_equal(
                    _poisson_nonlocal_log_likelihood(
                        counts[start:stop],
                        rates,
                        durations[start:stop],
                        summed,
                        start % block_rows,
                        block_rows=block_rows,
                    ),
                    full[start:stop],
                    err_msg=f"rows [{start}, {stop})",
                )


@pytest.mark.parametrize("zero_rate", [False, True])
def test_emission_blocks_of_any_size_agree(zero_rate):
    """The emission's block rows set its speed, not its values: blocks sized by
    bytes give the 64-row blocks' result to rounding, on both the matrix and
    the xlogy path."""
    from non_local_detector.likelihoods.common.poisson import (
        _emission_block_rows,
        _poisson_nonlocal_log_likelihood,
    )

    rng = np.random.default_rng(11)
    counts = jnp.asarray(rng.poisson(0.3, (700, 20)))
    rates = rng.uniform(0.1, 40, (20, 30)).astype(np.float32)
    if zero_rate:
        rates[3, 7] = 0.0
    rates = jnp.asarray(rates)
    durations = jnp.asarray(rng.uniform(0.0019, 0.0021, 700).astype(np.float32))
    summed = rates.sum(axis=0)
    # The rows start at this decode-grid row, so each block size has its own
    # lead: 69 rows for 64- and 128-row blocks, 5 for 320, 5061 for 34944.
    first_row = 40_005
    expected = _poisson_nonlocal_log_likelihood(
        counts, rates, durations, summed, first_row % 64
    )
    assert _emission_block_rows(30) % 64 == 0
    for block_rows in (128, 320, _emission_block_rows(30)):
        np.testing.assert_allclose(
            _poisson_nonlocal_log_likelihood(
                counts,
                rates,
                durations,
                summed,
                first_row % block_rows,
                block_rows=block_rows,
            ),
            expected,
            rtol=1e-6,
        )
