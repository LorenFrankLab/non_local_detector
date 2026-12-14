"""Checkpoint/replay preserves the existing single-sequence dense reference."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    TransitionOperator,
    filter,
    filter_covariate_dependent,
    row_slice_aware,
    smoother,
    smoother_covariate_dependent,
)
from non_local_detector.exceptions import DataError
from non_local_detector.result_store import open_result_store
from tests._transition_statistics import expanded_counts, expanded_responses
from tests.conftest import precision_mode


def problem(covariate=False, n_time=13):
    rng = np.random.default_rng(812)
    n = 4
    initial = np.array([0.2, 0.3, 0.1, 0.4], dtype=np.float32)
    transition = rng.uniform(0.05, 1, (n, n)).astype(np.float32)
    transition /= transition.sum(1, keepdims=True)
    ll = rng.normal(size=(n_time, n)).astype(np.float32)
    state_ind = np.array([0, 0, 1, 1])
    edges = np.arange(n_time + 1, dtype=float) * 0.002 + 1700000000.0
    if covariate:
        continuous = np.full((n, n), 0.5, dtype=np.float32)
        weights = rng.uniform(0.05, 1, (n_time, 2, 2)).astype(np.float32)
        weights /= weights.sum(2, keepdims=True)
        (evidence, _), (causal, predictive) = filter_covariate_dependent(
            initial, weights, continuous, state_ind, ll
        )
        acausal = smoother_covariate_dependent(weights, continuous, state_ind, causal)
        kwargs = {
            "discrete_transition_matrix": weights,
            "continuous_transition_matrix": continuous,
        }
    else:
        (evidence, _), (causal, predictive) = filter(initial, transition, ll)
        acausal = smoother(transition, causal)
        kwargs = {"transition_matrix": transition}
    return (
        edges,
        initial,
        ll,
        state_ind,
        kwargs,
        (evidence, causal, predictive, acausal),
    )


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 4, 13, 20])
def test_dense_reference_and_global_callbacks(tmp_path, covariate, chunk_size):
    edges, initial, ll, state_ind, kwargs, reference = problem(covariate)
    calls = []

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, is_missing):
        assert time_edges is edges
        calls.append((row_slice.start, row_slice.stop))
        # Every call has one shape, so compiled likelihoods are reused: a
        # short last chunk is evaluated over the final chunk_size rows.
        assert row_slice.stop - row_slice.start == min(chunk_size, len(ll))
        return ll[row_slice]

    result = checkpointed_forward_backward(
        edges,
        initial,
        likelihood,
        state_ind=state_ind,
        chunk_size=chunk_size,
        output_mode="spatial",
        result_path=tmp_path / "result",
        return_outputs=(
            "acausal_posterior",
            "causal_posterior",
            "predictive_posterior",
            "log_likelihood",
        ),
        **kwargs,
    )
    dataset = result.dataset
    for name, values in zip(
        ("causal_posterior", "predictive_posterior", "acausal_posterior"),
        reference[1:],
        strict=True,
    ):
        np.testing.assert_allclose(dataset[name].values, values, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(dataset.log_likelihood, ll)
    np.testing.assert_allclose(
        result.marginal_log_likelihood, reference[0], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_array_equal(dataset.time_bin_start, edges[:-1])
    np.testing.assert_array_equal(dataset.time_bin_end, edges[1:])
    assert result.diagnostics["likelihood_evaluations"] == 2 * int(
        np.ceil(len(ll) / chunk_size)
    )
    assert result.diagnostics["max_chunk_rows"] <= chunk_size
    assert not list(tmp_path.glob("checkpoints-*"))
    loaded = open_result_store(tmp_path / "result")
    xr.testing.assert_equal(loaded, dataset)
    assert len(calls) == result.diagnostics["likelihood_evaluations"]


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 4, 13, 20])
def test_transition_statistics_match_dense_posterior_estimates(covariate, chunk_size):
    """Counts (stationary) or per-row responses (covariate) from the replay."""
    edges, initial, ll, state_ind, kwargs, reference = problem(covariate)
    _, causal, predictive, acausal = reference
    if covariate:
        discrete = kwargs["discrete_transition_matrix"]
        expected = expanded_responses(
            causal,
            predictive,
            acausal,
            kwargs["continuous_transition_matrix"][np.newaxis]
            * discrete[:, state_ind][:, :, state_ind],
            state_ind,
        )
    else:
        expected = expanded_counts(
            causal, predictive, acausal, kwargs["transition_matrix"], state_ind
        )

    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=chunk_size,
        transition_statistics="responses" if covariate else "counts",
        **kwargs,
    )
    np.testing.assert_allclose(
        result.transition_statistics, expected, rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        result.dataset.acausal_state_probabilities[:, 0],
        acausal[:, state_ind == 0].sum(1),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("budget_chunks", [0, 2, 4])
@pytest.mark.parametrize("keep_likelihood", [False, True])
def test_replay_cache_skips_recomputation(
    tmp_path, monkeypatch, budget_chunks, keep_likelihood
):
    """Forward-pass rows cached in host RAM are not computed again in the replay.

    Outputs that need only filtered rows cache those, so a cached chunk skips
    both its likelihood and its replayed forward pass; outputs that include the
    likelihood cache the likelihood instead.
    """
    import non_local_detector.checkpointed_inference as checkpointed

    edges, initial, ll, state_ind, kwargs, reference = problem(n_time=13)
    chunk_size = 4  # four chunks: rows 0-3, 4-7, 8-11, 12
    calls, replays = [], []

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, is_missing):
        calls.append(row_slice.start)
        return ll[row_slice]

    original = checkpointed._forward_chunk

    def forward(*args, keep_rows, **kw):
        # Replayed forward passes keep their rows and do not need increments.
        if keep_rows and not kw.get("keep_increments", False):
            replays.append(1)
        return original(*args, keep_rows=keep_rows, **kw)

    monkeypatch.setattr(checkpointed, "_forward_chunk", forward)
    outputs = ("acausal_posterior",) + (("log_likelihood",) if keep_likelihood else ())
    result = checkpointed_forward_backward(
        edges,
        initial,
        likelihood,
        state_ind=state_ind,
        chunk_size=chunk_size,
        output_mode="spatial",
        result_path=tmp_path / "result",
        return_outputs=outputs,
        replay_cache_bytes=budget_chunks * chunk_size * ll.shape[1] * 4,
        **kwargs,
    )
    # The first budget_chunks chunks are cached; the rest are replayed.
    assert len(calls) == 4 + 4 - budget_chunks
    assert result.diagnostics["likelihood_evaluations"] == len(calls)
    assert len(replays) == (4 if keep_likelihood else 4 - budget_chunks)
    np.testing.assert_allclose(
        result.dataset.acausal_posterior, reference[3], rtol=1e-5, atol=1e-6
    )
    if keep_likelihood:
        np.testing.assert_array_equal(result.dataset.log_likelihood, ll)


def _counted_problem():
    """Four chunks (rows 0-3, 4-7, 8-11, 12) and a callback that counts calls."""
    edges, initial, ll, state_ind, kwargs, _ = problem(n_time=13)
    calls = []

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, is_missing):
        calls.append(row_slice.start)
        return ll[row_slice]

    def run(**driver_kwargs):
        return checkpointed_forward_backward(
            edges,
            initial,
            likelihood,
            state_ind=state_ind,
            chunk_size=4,
            output_mode="spatial",
            **kwargs,
            **driver_kwargs,
        )

    # Bytes of one full chunk of float32 rows.
    return run, calls, 4 * ll.shape[1] * 4


@pytest.mark.parametrize(
    ("device_chunks", "host_chunks", "kept", "evaluations"),
    # The last chunk holds one row, a quarter of a full chunk. A zero host
    # budget keeps nothing, on the device either; 0.1 is a positive host
    # budget too small for any chunk.
    [
        (4, 0.1, (3.25, 0), 4),
        (4, 0, (0, 0), 8),
        (0, 4, (0, 3.25), 4),
        (2, 1, (2, 1), 5),
        (0, 0, (0, 0), 8),
    ],
)
@pytest.mark.parametrize("keep_likelihood", [False, True])
def test_kept_rows_go_on_the_device_then_in_host_memory(
    device_chunks, host_chunks, kept, evaluations, keep_likelihood
):
    """Rows are kept on the device within its budget, then in host memory.

    Rows beyond both budgets are recomputed; the outputs are identical.
    """
    run, calls, chunk = _counted_problem()
    outputs = ("acausal_posterior", "causal_posterior") + (
        ("log_likelihood",) if keep_likelihood else ()
    )
    reference = run(return_outputs=outputs)
    calls.clear()
    result = run(
        return_outputs=outputs,
        device_cache_bytes=device_chunks * chunk,
        replay_cache_bytes=int(host_chunks * chunk),
    )
    assert len(calls) == result.diagnostics["likelihood_evaluations"] == evaluations
    assert (
        result.diagnostics["replay_cache_device_bytes"],
        result.diagnostics["replay_cache_bytes"],
    ) == (kept[0] * chunk, kept[1] * chunk)
    for name in outputs:
        np.testing.assert_array_equal(result.dataset[name], reference.dataset[name])
    assert result.marginal_log_likelihood == reference.marginal_log_likelihood


@pytest.mark.parametrize(
    ("stats", "chunk_bytes", "expected"),
    [
        # No memory statistics, as on CPU: nothing on the device.
        (None, 10, 0),
        ({}, 10, 0),
        ({"bytes_in_use": 100}, 10, 0),
        # The reserve is a quarter of the limit (250) ...
        ({"bytes_limit": 1000, "bytes_in_use": 100}, 10, 650),
        # ... or eight chunks of rows, whichever is larger (400).
        ({"bytes_limit": 1000, "bytes_in_use": 100}, 50, 500),
        # Memory in use beyond the reserve leaves no budget.
        ({"bytes_limit": 1000, "bytes_in_use": 900}, 10, 0),
    ],
)
def test_device_budget_is_free_memory_less_a_workspace_reserve(
    monkeypatch, stats, chunk_bytes, expected
):
    import non_local_detector.checkpointed_inference as checkpointed

    class FakeDevice:
        def memory_stats(self):
            return stats

    monkeypatch.setattr(checkpointed, "_default_device", FakeDevice)
    assert checkpointed.default_device_cache_bytes(chunk_bytes) == expected


_DEFAULT_DEVICE_CHECK = """
import jax
from non_local_detector.checkpointed_inference import _default_device

second = jax.devices("cpu")[1]
assert jax.local_devices()[0] != second
with jax.default_device(second):
    assert _default_device() == second, _default_device()
"""


def test_device_budget_reads_the_device_new_arrays_go_to():
    """The budget follows ``jax.default_device``, not the first local device.

    Runs in a subprocess with two host devices, which must be set before JAX
    starts.
    """
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "JAX_PLATFORMS": "cpu",
    }
    subprocess.run(
        [sys.executable, "-c", _DEFAULT_DEVICE_CHECK], env=env, check=True, timeout=120
    )


def test_kept_likelihoods_are_reused_by_later_calls():
    """A caller's store keeps likelihood rows across calls, within the budgets.

    Its host rows count against ``replay_cache_bytes`` in later calls.
    """
    run, calls, chunk = _counted_problem()
    outputs = ("acausal_posterior", "log_likelihood")
    reference = run(return_outputs=outputs)
    kept = {}
    # Chunks 0 and 1 keep their likelihood and filtered rows in the first
    # call; chunks 2 and 3 are evaluated again in its replay.
    calls.clear()
    first = run(
        return_outputs="acausal_posterior",
        replay_cache_bytes=4 * chunk,
        kept_likelihoods=kept,
    )
    assert calls == [0, 4, 8, 9, 9, 8]
    assert sorted(kept) == [0, 4]
    # Two chunks of the budget remain, for chunks 0 and 1's filtered rows.
    calls.clear()
    second = run(
        return_outputs="acausal_posterior",
        replay_cache_bytes=4 * chunk,
        kept_likelihoods=kept,
    )
    assert calls == [8, 9, 9, 8]
    assert second.diagnostics["replay_cache_bytes"] == 2 * chunk
    # The likelihood output of a later call replays from the kept rows.
    calls.clear()
    third = run(
        return_outputs=outputs,
        device_cache_bytes=4 * chunk,
        replay_cache_bytes=1,
        kept_likelihoods=kept,
    )
    assert calls == [8, 9]
    assert sorted(kept) == [0, 4, 8, 12]
    for result in (first, second, third):
        np.testing.assert_array_equal(
            result.dataset.acausal_posterior, reference.dataset.acausal_posterior
        )
        assert result.marginal_log_likelihood == reference.marginal_log_likelihood
    np.testing.assert_array_equal(
        third.dataset.log_likelihood, reference.dataset.log_likelihood
    )


@pytest.mark.parametrize("placement", ["device", "host"])
def test_kept_likelihoods_serve_a_call_in_another_dtype(x64, placement):
    """Rows a float32 call kept give a float64 call what a fresh one computes."""
    run, calls, chunk = _counted_problem()
    outputs = ("acausal_posterior", "log_likelihood")
    reference = run(return_outputs=outputs, dtype=np.float64)
    budgets = (
        {"device_cache_bytes": 8 * chunk, "replay_cache_bytes": 1}
        if placement == "device"
        else {"device_cache_bytes": 0, "replay_cache_bytes": 8 * chunk}
    )
    kept = {}
    run(
        return_outputs=outputs,
        dtype=np.float32,
        kept_likelihoods=kept,
        **budgets,
    )
    assert sorted(kept) == [0, 4, 8, 12]
    assert {rows.dtype for rows in kept.values()} == {np.dtype(np.float32)}
    calls.clear()
    result = run(
        return_outputs=outputs,
        dtype=np.float64,
        kept_likelihoods=kept,
        **budgets,
    )
    assert calls == []
    for name in outputs:
        assert result.dataset[name].dtype == np.float64
        np.testing.assert_array_equal(result.dataset[name], reference.dataset[name])
    assert result.marginal_log_likelihood == reference.marginal_log_likelihood


def test_float64_kept_likelihoods_serve_a_float32_call_without_64_bit_mode():
    """Rows a float64 call kept are usable once JAX's 64-bit mode is off again."""
    run, calls, chunk = _counted_problem()
    outputs = ("acausal_posterior", "log_likelihood")
    reference = run(return_outputs=outputs)
    kept = {}
    with precision_mode(x64=True):
        run(
            return_outputs=outputs,
            dtype=np.float64,
            device_cache_bytes=8 * chunk,
            replay_cache_bytes=1,
            kept_likelihoods=kept,
        )
    assert {rows.dtype for rows in kept.values()} == {np.dtype(np.float64)}
    assert not jax.config.x64_enabled
    calls.clear()
    result = run(return_outputs=outputs, replay_cache_bytes=1, kept_likelihoods=kept)
    assert calls == []
    for name in outputs:
        np.testing.assert_array_equal(result.dataset[name], reference.dataset[name])
    assert result.marginal_log_likelihood == reference.marginal_log_likelihood


@pytest.mark.parametrize("stored", [False, True])
def test_output_dtype_rounds_what_float64_passes_computed(x64, tmp_path, stored):
    """Outputs are the float64 passes' results in ``output_dtype``."""
    run, _, _ = _counted_problem()
    outputs = ("acausal_posterior", "causal_state_probabilities", "log_likelihood")
    reference = run(return_outputs=outputs, dtype=np.float64)
    result = run(
        return_outputs=outputs,
        dtype=np.float64,
        output_dtype=np.float32,
        result_path=tmp_path / "store" if stored else None,
    )
    for name in outputs:
        assert result.dataset[name].dtype == np.float32
        np.testing.assert_array_equal(
            result.dataset[name].values,
            reference.dataset[name].values.astype(np.float32),
        )
    assert result.marginal_log_likelihood == reference.marginal_log_likelihood
    assert result.dataset.attrs["state_probability_dtype"] == "float32"
    assert result.dataset.attrs["dtype"] == "float64"


def test_kept_likelihoods_do_not_skip_the_replay_check():
    """A chunk the replay evaluates again is still checked against the forward pass."""
    edges, initial, ll, state_ind, kwargs, _ = problem()
    counts = {}

    @row_slice_aware
    def callback(*, time_edges, row_slice, is_missing):
        counts[row_slice.start] = counts.get(row_slice.start, 0) + 1
        return ll[row_slice] + counts[row_slice.start]

    with pytest.raises(ValueError, match="changed during checkpoint replay"):
        checkpointed_forward_backward(
            edges,
            initial,
            callback,
            state_ind=state_ind,
            chunk_size=4,
            # Only chunk 0's likelihood is kept.
            replay_cache_bytes=4 * ll.shape[1] * 4,
            kept_likelihoods={},
            **kwargs,
        )


@pytest.mark.parametrize("covariate", [False, True])
def test_compact_selected_rows_keep_whole_recording_context(tmp_path, covariate):
    edges, initial, ll, state_ind, kwargs, reference = problem(covariate)
    selected = np.array([1, 2, 8, 12])
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=4,
        selected_rows=selected,
        return_outputs=("causal_state_probabilities", "acausal_state_probabilities"),
        **kwargs,
    )
    assert "acausal_posterior" not in result.dataset
    for name, values in [
        ("causal_state_probabilities", reference[1]),
        ("acausal_state_probabilities", reference[3]),
    ]:
        expected = np.column_stack(
            [np.asarray(values)[:, state_ind == i].sum(1) for i in range(2)]
        )
        np.testing.assert_allclose(
            result.dataset[name], expected[selected], rtol=1e-5, atol=1e-6
        )
    np.testing.assert_array_equal(result.dataset.source_row, selected)
    assert result.dataset.sizes["time"] == len(selected)


@pytest.mark.parametrize("kind", ["missing", "impossible", "support_mismatch"])
def test_original_degenerate_and_missing_semantics(tmp_path, kind, caplog):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    missing = np.zeros(len(ll), bool)
    if kind == "missing":
        missing[2:4] = True  # crosses the chunk boundary at row 3
    elif kind == "impossible":
        ll[4] = -np.inf
    else:
        kwargs["transition_matrix"] = np.eye(4, dtype=np.float32)
        initial = np.array([1, 0, 0, 0], dtype=np.float32)
        ll[4] = [-np.inf, 0, 0, 0]
    effective = np.where(missing[:, None], 0, ll)
    (evidence, _), (causal, _) = filter(initial, kwargs["transition_matrix"], effective)
    acausal = smoother(kwargs["transition_matrix"], causal)
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=3,
        is_missing=missing,
        # This test checks the original float32 evidence carry. Stable host
        # accumulation has its own analytic and posterior-equivalence tests.
        evidence_accumulation="reference",
        output_mode="spatial",
        result_path=tmp_path / "result",
        return_outputs=("causal_posterior", "acausal_posterior"),
        **kwargs,
    )
    np.testing.assert_allclose(
        result.dataset.causal_posterior, causal, rtol=1e-5, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(
        result.dataset.acausal_posterior, acausal, rtol=1e-5, atol=1e-6, equal_nan=True
    )
    np.testing.assert_allclose(result.marginal_log_likelihood, evidence, equal_nan=True)
    np.testing.assert_array_equal(result.dataset.is_missing, missing)
    if kind == "impossible":
        assert result.diagnostics["n_degenerate"] == 1


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "posinf"])
def test_nan_or_positive_infinity_raises_and_leaves_no_output(tmp_path, value):
    """The driver raises once it has seen every row, leaving no store behind."""
    edges, initial, ll, state_ind, kwargs, _ = problem()
    ll[4, 1] = value
    with pytest.raises(DataError, match=r"1/\d+ time step\(s\) with NaN or \+inf"):
        checkpointed_forward_backward(
            edges,
            initial,
            row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
            state_ind=state_ind,
            chunk_size=3,
            output_mode="spatial",
            result_path=tmp_path / "result",
            **kwargs,
        )
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".result-*"))
    assert not list(tmp_path.glob("checkpoints-*"))


def test_missing_row_hides_nan_from_the_check():
    """A NaN a missing row replaces is not an error, as it never reaches the HMM."""
    edges, initial, ll, state_ind, kwargs, _ = problem()
    ll[4, 1] = np.nan
    missing = np.zeros(len(ll), bool)
    missing[4] = True
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=3,
        is_missing=missing,
        **kwargs,
    )
    assert np.isfinite(result.marginal_log_likelihood)


@pytest.mark.parametrize(
    "kind", ["missing", "impossible", "support_mismatch", "zero_transition"]
)
def test_transition_statistics_follow_degenerate_row_semantics(kind):
    """Counts from the replay match the dense estimate on unusual rows.

    Covers impossible rows, missing rows, and predicted probabilities of
    exactly zero (the ratio's zero-denominator rule).
    """
    edges, initial, ll, state_ind, kwargs, _ = problem()
    missing = np.zeros(len(ll), bool)
    if kind == "missing":
        missing[2:4] = True  # crosses the chunk boundary at row 3
    elif kind == "impossible":
        ll[4] = -np.inf
    elif kind == "support_mismatch":
        kwargs["transition_matrix"] = np.eye(4, dtype=np.float32)
        initial = np.array([1, 0, 0, 0], dtype=np.float32)
        ll[4] = [-np.inf, 0, 0, 0]
    else:
        transition = kwargs["transition_matrix"].copy()
        transition[:, 3] = 0.0
        transition /= transition.sum(1, keepdims=True)
        kwargs["transition_matrix"] = transition
    effective = np.where(missing[:, None], 0, ll)
    (_, _), (causal, predictive) = filter(
        initial, kwargs["transition_matrix"], effective
    )
    acausal = smoother(kwargs["transition_matrix"], causal)
    expected = expanded_counts(
        causal, predictive, acausal, kwargs["transition_matrix"], state_ind
    )
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=3,
        is_missing=missing,
        transition_statistics="counts",
        **kwargs,
    )
    np.testing.assert_allclose(
        result.transition_statistics, expected, rtol=1e-5, atol=1e-6, equal_nan=True
    )


def test_failure_leaves_no_completed_output_or_checkpoints(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    calls = 0

    @row_slice_aware
    def fail_during_replay(*, time_edges, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 6:
            msg = "writer upstream failure"
            raise RuntimeError(msg)
        return ll[kwargs["row_slice"]]

    with pytest.raises(RuntimeError, match="upstream failure"):
        checkpointed_forward_backward(
            edges,
            initial,
            fail_during_replay,
            state_ind=state_ind,
            chunk_size=4,
            output_mode="spatial",
            result_path=tmp_path / "result",
            **kwargs,
        )
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".result-*"))
    assert not list(tmp_path.glob("checkpoints-*"))


@jax.tree_util.register_pytree_node_class
class MatrixProductOperator(TransitionOperator):
    """Minimal user pytree operator implementing ``TransitionOperator``.

    ``states`` is the (n_bins, n_states) one-hot state membership that the
    per-state-pair products need; ``backward_and_pairs`` is inherited.
    """

    def __init__(self, matrix, states):
        self.matrix, self.states = matrix, states

    def forward(self, p, discrete_weights=None):
        return p @ self.matrix

    def backward(self, v, discrete_weights=None):
        return self.matrix @ v

    def pair_products(self, filtered, ratio, discrete_weights=None):
        return (
            (self.states * filtered[:, None]).T
            @ self.matrix
            @ (self.states * ratio[:, None])
        )

    def tree_flatten(self):
        return (self.matrix, self.states), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def one_hot(state_ind):
    """(n_bins, n_states) one-hot membership of ``state_ind``."""
    return np.eye(state_ind.max() + 1, dtype=np.float32)[state_ind]


def test_operator_forward_backward_protocol(tmp_path):
    edges, initial, ll, state_ind, kwargs, reference = problem()

    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        transition_operator=MatrixProductOperator(
            jnp.asarray(kwargs["transition_matrix"]), jnp.asarray(one_hot(state_ind))
        ),
        state_ind=state_ind,
        chunk_size=4,
        output_mode="spatial",
        result_path=tmp_path / "result",
        transition_statistics="counts",
    )
    np.testing.assert_allclose(
        result.dataset.acausal_posterior, reference[3], rtol=1e-5, atol=1e-6
    )
    dense = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=4,
        transition_statistics="counts",
        **kwargs,
    )
    np.testing.assert_allclose(
        result.transition_statistics, dense.transition_statistics, rtol=1e-5
    )


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_bad_chunk_size_rejected_before_callback(bad):
    edges, initial, _ll, _state_ind, kwargs, _ = problem()
    with pytest.raises(ValueError, match="chunk_size"):
        checkpointed_forward_backward(
            edges,
            initial,
            lambda *a, **kw: pytest.fail("called"),
            chunk_size=bad,
            **kwargs,
        )


def test_declared_zero_bin_state_and_no_implicit_causal_retention():
    edges, initial, ll, state_ind, kwargs, _ = problem()
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        n_states=3,
        **kwargs,
    )
    assert set(result.dataset.data_vars) == {"acausal_state_probabilities"}
    assert result.dataset.sizes["states"] == 3
    np.testing.assert_array_equal(result.dataset.acausal_state_probabilities[:, 2], 0)


def test_native_metadata_is_published_atomically_and_compact_has_no_spatial_dimension(
    tmp_path,
):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    metadata = {
        "_native_metadata": {
            "state_names": ["continuous", "fragmented"],
            "interior_mask": [True, False, True],
        }
    }
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        result_path=tmp_path / "result",
        result_attrs=metadata,
        **kwargs,
    )
    assert "state_bins" not in result.dataset.dims
    assert result.dataset.attrs["_native_metadata"] == metadata["_native_metadata"]
    assert (
        open_result_store(tmp_path / "result").attrs["_native_metadata"]
        == metadata["_native_metadata"]
    )


def test_changed_likelihood_replay_fails_atomically(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    counts = {}

    @row_slice_aware
    def callback(*, time_edges, row_slice, is_missing):
        counts[row_slice.start] = counts.get(row_slice.start, 0) + 1
        return ll[row_slice] + counts[row_slice.start]

    with pytest.raises(ValueError, match="changed during checkpoint replay"):
        checkpointed_forward_backward(
            edges,
            initial,
            callback,
            state_ind=state_ind,
            result_path=tmp_path / "result",
            chunk_size=4,
            **kwargs,
        )
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".result-*"))


def _mix32(bits):
    """NumPy lowbias32 hash with uint32 wraparound."""
    bits = bits ^ (bits >> np.uint32(16))
    bits = bits * np.uint32(0x7FEB352D)
    bits = bits ^ (bits >> np.uint32(15))
    bits = bits * np.uint32(0x846CA68B)
    return bits ^ (bits >> np.uint32(16))


def _wrapping_checksum(values):
    """NumPy oracle: odd-position-weighted and position-hashed uint32 sums."""
    bits = np.ascontiguousarray(values).view(np.uint32).ravel()
    positions = np.arange(bits.size, dtype=np.uint32)
    with np.errstate(over="ignore"):
        weighted = bits * (np.uint32(2) * positions + np.uint32(1))
        hashed = _mix32(bits ^ _mix32(positions + np.uint32(0x9E3779B9)))
        return np.array(
            [np.sum(weighted, dtype=np.uint32), np.sum(hashed, dtype=np.uint32)],
            dtype=np.uint32,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_prepared_chunk_masks_missing_rows_and_matches_checksum_oracle(dtype, request):
    from non_local_detector.checkpointed_inference import _prepare_chunk

    if dtype == np.float64:
        request.getfixturevalue("x64")
    rng = np.random.default_rng(3)
    values = rng.normal(scale=1e3, size=(7, 5)).astype(dtype)
    values[1] = -np.inf
    values[2, 3] = np.nan
    values[4, 0] = np.inf
    values[6, 1] = np.nan
    missing = np.zeros(7, dtype=bool)
    missing[[2, 5]] = True

    prepared, degenerate, nan, checksum = _prepare_chunk(
        jnp.asarray(values), jnp.asarray(missing)
    )

    expected = np.where(missing[:, None], dtype(0), values)
    np.testing.assert_array_equal(np.asarray(prepared), expected)
    # Degenerate: every state -inf (row 1; the +inf row 4 is not). NaN: any
    # NaN or +inf that a missing row did not replace (rows 4 and 6; row 2 is
    # missing).
    expected_degenerate = np.all(expected == -np.inf, axis=1)
    expected_nan = (np.isnan(expected) | (expected == np.inf)).any(axis=1)
    np.testing.assert_array_equal(expected_degenerate, np.arange(7) == 1)
    np.testing.assert_array_equal(expected_nan, np.isin(np.arange(7), [4, 6]))
    np.testing.assert_array_equal(np.asarray(degenerate), expected_degenerate)
    np.testing.assert_array_equal(np.asarray(nan), expected_nan)
    assert np.asarray(checksum).dtype == np.uint32
    np.testing.assert_array_equal(np.asarray(checksum), _wrapping_checksum(expected))


def test_prepared_chunk_checksum_detects_one_ulp_swapped_and_negated_values():
    from non_local_detector.checkpointed_inference import _prepare_chunk

    values = np.random.default_rng(4).normal(size=(64, 33)).astype(np.float32)
    missing = jnp.zeros(64, dtype=bool)

    def checksum(array):
        return np.asarray(_prepare_chunk(jnp.asarray(array), missing)[3])

    reference = checksum(values)
    nudged = values.copy()
    nudged[37, 11] = np.nextafter(nudged[37, 11], np.float32(np.inf))
    swapped = values.copy()
    swapped[[3, 50], [7, 20]] = swapped[[50, 3], [20, 7]]
    # Two sign-bit flips add 2**31 twice, which cancels in a plain uint32 sum.
    negated = values.copy()
    negated[[1, 3], [2, 0]] *= -1
    for changed in (nudged, swapped, negated):
        assert not np.array_equal(checksum(changed), reference)
    np.testing.assert_array_equal(checksum(values.copy()), reference)


def test_default_chunk_size_targets_the_likelihood_byte_budget():
    from non_local_detector.checkpointed_inference import (
        DEFAULT_CHUNK_BYTES,
        MIN_DEFAULT_CHUNK_SIZE,
        default_chunk_size,
    )

    assert default_chunk_size(16_930) == DEFAULT_CHUNK_BYTES // (16_930 * 4) == 3963
    assert default_chunk_size(16_930, np.float64) == 1981
    assert default_chunk_size(10**7) == MIN_DEFAULT_CHUNK_SIZE == 256


def test_replay_change_in_an_earlier_chunk_fails_atomically(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    calls = {}

    @row_slice_aware
    def callback(*, time_edges, row_slice, is_missing):
        calls[row_slice.start] = calls.get(row_slice.start, 0) + 1
        # Only the first chunk, replayed last, changes; later chunks are
        # emitted before its checksum is checked.
        changed = row_slice.start == 0 and calls[0] > 1
        return ll[row_slice] + (1 if changed else 0)

    with pytest.raises(ValueError, match="changed during checkpoint replay"):
        checkpointed_forward_backward(
            edges,
            initial,
            callback,
            state_ind=state_ind,
            result_path=tmp_path / "result",
            chunk_size=4,
            **kwargs,
        )
    # The short last chunk (row 12) is evaluated over the final four rows.
    assert calls == {0: 2, 4: 2, 8: 2, 9: 2}
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".result-*"))


def test_checkpoint_directory_failure_leaves_no_output_staging(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    bad = tmp_path / "not-a-directory"
    bad.write_text("keep")
    with pytest.raises(FileExistsError):
        checkpointed_forward_backward(
            edges,
            initial,
            row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
            state_ind=state_ind,
            result_path=tmp_path / "result",
            checkpoint_dir=bad,
            **kwargs,
        )
    assert bad.read_text() == "keep"
    assert not list(tmp_path.glob(".result-*"))


def test_float64_matches_the_original_dense_precision_path(tmp_path, x64):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    initial = initial.astype("float64")
    ll = ll.astype("float64")
    matrix = kwargs["transition_matrix"].astype("float64")
    (evidence, _), (causal, _) = filter(initial, matrix, ll)
    acausal = smoother(matrix, causal)
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        transition_matrix=matrix,
        chunk_size=4,
        output_mode="spatial",
        result_path=tmp_path / "result",
        dtype=np.float64,
        evidence_accumulation="reference",
    )
    assert result.dataset.acausal_posterior.dtype == np.float64
    # Separately compiled programs round float64 differently on some x86 CI
    # runners (up to 1 ulp, 5.4e-16 relative), so compare at float64 rounding.
    np.testing.assert_allclose(
        result.dataset.acausal_posterior, acausal, rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        result.marginal_log_likelihood, evidence, rtol=1e-14, atol=1e-15
    )


def test_result_centers_use_original_overflow_safe_native_formula():
    edges = np.array([1e308, 1e308 + 2e300, 1e308 + 4e300])
    result = checkpointed_forward_backward(
        edges,
        np.array([0.5, 0.5], np.float32),
        row_slice_aware(
            lambda **kw: np.zeros(
                (kw["row_slice"].stop - kw["row_slice"].start, 2), np.float32
            )
        ),
        state_ind=np.array([0, 1]),
        transition_matrix=np.eye(2, dtype=np.float32),
        chunk_size=1,
    )
    assert np.isfinite(result.dataset.time).all()
    # (left + right) / 2 overflows here; left + width / 2 does not.
    np.testing.assert_array_equal(
        result.dataset.time, edges[:-1] + 0.5 * np.diff(edges)
    )


def test_boundary_events_and_global_final_edge_keep_native_ownership(tmp_path):
    from non_local_detector.likelihoods.common import get_spikecount_per_time_bin

    edges = np.arange(7, dtype=float) * 0.002
    spikes = edges.copy()
    rates = np.array([2, 20], dtype=np.float32)
    counts = np.array([1, 1, 1, 1, 1, 2])
    values = counts[:, None] * np.log(rates) - np.diff(edges)[:, None] * rates

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, is_missing):
        selected = get_spikecount_per_time_bin(
            spikes, row_slice=row_slice, time_edges=time_edges
        )
        np.testing.assert_array_equal(selected, counts[row_slice])
        return (
            selected[:, None] * np.log(rates)
            - np.diff(time_edges)[row_slice, None] * rates
        )

    result = checkpointed_forward_backward(
        edges,
        np.array([0.5, 0.5], np.float32),
        likelihood,
        state_ind=np.array([0, 1]),
        transition_matrix=np.eye(2, dtype=np.float32),
        chunk_size=2,
        output_mode="spatial",
        result_path=tmp_path / "result",
        return_outputs=["acausal_posterior", "log_likelihood"],
    )
    (evidence, _), (causal, _) = filter(
        np.array([0.5, 0.5], np.float32),
        np.eye(2, dtype=np.float32),
        values.astype(np.float32),
    )
    np.testing.assert_array_equal(
        result.dataset.log_likelihood, values.astype(np.float32)
    )
    np.testing.assert_allclose(
        result.dataset.acausal_posterior,
        smoother(np.eye(2, dtype=np.float32), causal),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        result.marginal_log_likelihood, evidence, rtol=1e-5, atol=1e-6
    )


def test_global_diagnostic_indices_are_exact_once_and_packed_for_store(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()
    ll[[1, 4, 11]] = -np.inf
    missing = np.zeros(len(ll), bool)
    missing[4] = True
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        is_missing=missing,
        chunk_size=4,
        selected_rows=np.array([8, 9]),
        result_path=tmp_path / "result",
        **kwargs,
    )
    np.testing.assert_array_equal(result.diagnostics["degenerate_indices"], [1, 11])
    assert result.diagnostics["n_degenerate"] == 2
    assert result.diagnostics["degenerate_indices"].dtype.kind == "i"
    assert "degenerate_indices" not in result.dataset.attrs
    loaded = open_result_store(tmp_path / "result")

    def indices(key):
        packed = np.frombuffer(bytes.fromhex(loaded.attrs[key]), dtype=np.uint8)
        return np.flatnonzero(np.unpackbits(packed, bitorder="little", count=len(ll)))

    np.testing.assert_array_equal(indices("degenerate_row_mask_hex"), [1, 11])


def test_all_impossible_diagnostics_use_numpy_metadata_not_per_row_python_objects():
    edges, initial, ll, state_ind, kwargs, _ = problem()
    ll[:] = -np.inf
    result = checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        state_ind=state_ind,
        chunk_size=1,
        **kwargs,
    )
    np.testing.assert_array_equal(
        result.diagnostics["degenerate_indices"], np.arange(len(ll))
    )
    assert (
        result.diagnostics["degenerate_indices"].nbytes
        == len(ll) * np.dtype(np.intp).itemsize
    )
    assert len(bytes.fromhex(result.dataset.attrs["degenerate_row_mask_hex"])) == int(
        np.ceil(len(ll) / 8)
    )


@pytest.mark.parametrize(
    "budget", [0, -1, True, False, 1.5, np.float64(512), "1024", None]
)
@pytest.mark.parametrize(
    ("mode", "path_enabled"), [("compact", False), ("compact", True), ("spatial", True)]
)
def test_read_budget_is_validated_before_callbacks_or_files(
    tmp_path, budget, mode, path_enabled
):
    path = tmp_path / "result" if path_enabled else None
    with pytest.raises(ValueError, match="max_read_bytes"):
        checkpointed_forward_backward(
            np.array([0.0, 1.0]),
            np.array([0.5, 0.5], np.float32),
            lambda *args, **kwargs: pytest.fail("callback called before validation"),
            state_ind=np.array([0, 1]),
            transition_matrix=np.eye(2, dtype=np.float32),
            output_mode=mode,
            result_path=path,
            max_read_bytes=budget,
        )
    assert not (tmp_path / "result").exists()
    assert not list(tmp_path.glob(".result-*"))


def test_numpy_integer_read_budget_is_normalized(tmp_path):
    result = checkpointed_forward_backward(
        np.array([0.0, 1.0]),
        np.array([0.5, 0.5], np.float32),
        lambda *args, **kwargs: np.zeros((1, 2), np.float32),
        state_ind=np.array([0, 1]),
        transition_matrix=np.eye(2, dtype=np.float32),
        result_path=tmp_path / "result",
        max_read_bytes=np.int64(16),
    )
    np.testing.assert_array_equal(
        result.dataset.acausal_state_probabilities, [[0.5, 0.5]]
    )


def test_unregistered_operator_is_rejected(tmp_path):
    edges, initial, ll, state_ind, _kwargs, _reference = problem()

    class Unregistered:
        def forward(self, p, discrete_weights=None):
            return p

        def backward(self, v, discrete_weights=None):
            return v

    with pytest.raises(TypeError, match="registered JAX pytree"):
        checkpointed_forward_backward(
            edges,
            initial,
            row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
            transition_operator=Unregistered(),
            state_ind=state_ind,
            chunk_size=4,
        )


def test_production_grid_uniform_marginals_preserve_pairwise_normalization(tmp_path):
    n_spatial = 182 * 182
    sizes = (1, 1, n_spatial, n_spatial)
    state_ind = np.repeat(np.arange(4), sizes)
    initial = np.full(len(state_ind), 1 / len(state_ind), dtype=np.float32)

    @jax.tree_util.register_pytree_node_class
    class Identity:
        """Prediction-only operator: just the transition products."""

        def forward(self, values, discrete_weights=None):
            return values

        def backward(self, values, discrete_weights=None):
            return values

        def tree_flatten(self):
            return (), None

        @classmethod
        def tree_unflatten(cls, aux, children):
            return cls()

    result = checkpointed_forward_backward(
        np.array([0.0, 0.002]),
        initial,
        lambda **kwargs: np.zeros((1, len(initial)), dtype=np.float32),
        state_ind=state_ind,
        transition_operator=Identity(),
        chunk_size=1,
        output_mode="spatial",
        result_path=tmp_path / "result",
        return_outputs=["acausal_posterior", "acausal_state_probabilities"],
    )
    spatial = result.dataset.acausal_posterior.values[0]
    expected = np.array(
        [np.sum(spatial[state_ind == state], dtype=np.float32) for state in range(4)]
    )
    actual = result.dataset.acausal_state_probabilities.values[0]
    np.testing.assert_allclose(
        np.sum(spatial, dtype=np.float64), 1.0, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        np.sum(actual, dtype=np.float64), 1.0, rtol=1e-6, atol=1e-6
    )


def test_descending_unsigned_selected_rows_are_rejected_before_callbacks():
    with pytest.raises(ValueError, match="unique, increasing"):
        checkpointed_forward_backward(
            np.arange(7, dtype=float),
            np.ones(1, np.float32),
            lambda *args, **kwargs: pytest.fail("callback before validation"),
            state_ind=np.zeros(1, np.int32),
            transition_matrix=np.ones((1, 1), np.float32),
            selected_rows=np.array([5, 1], np.uint8),
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("chunk_size", [1, 4, 13, 20])
@pytest.mark.parametrize("kind", ["finite", "impossible"])
def test_stable_preserves_dense_probabilities(
    tmp_path, dtype, chunk_size, kind, request
):
    if dtype == np.float64:
        request.getfixturevalue("x64")
    rng = np.random.default_rng(7701)
    initial = np.array([0.2, 0.3, 0.1, 0.4], dtype=dtype)
    transition = rng.uniform(0.05, 1, (4, 4)).astype(dtype)
    transition /= transition.sum(1, keepdims=True)
    ll = rng.normal(size=(13, 4)).astype(dtype)
    if kind == "impossible":
        ll[4] = -np.inf
    (evidence, _), (causal, predictive) = filter(initial, transition, ll)
    acausal = smoother(transition, causal)
    result = checkpointed_forward_backward(
        np.arange(14, dtype=float) * 0.002,
        initial,
        row_slice_aware(lambda row_slice, **kwargs: ll[row_slice]),
        state_ind=np.array([0, 0, 1, 1]),
        transition_matrix=transition,
        chunk_size=chunk_size,
        output_mode="spatial",
        result_path=tmp_path / "stable",
        dtype=dtype,
        return_outputs=[
            "causal_posterior",
            "predictive_posterior",
            "acausal_posterior",
        ],
    )
    reference = checkpointed_forward_backward(
        np.arange(14, dtype=float) * 0.002,
        initial,
        row_slice_aware(lambda row_slice, **kwargs: ll[row_slice]),
        state_ind=np.array([0, 0, 1, 1]),
        transition_matrix=transition,
        chunk_size=chunk_size,
        output_mode="spatial",
        result_path=tmp_path / "reference",
        evidence_accumulation="reference",
        dtype=dtype,
        return_outputs=[
            "causal_posterior",
            "predictive_posterior",
            "acausal_posterior",
        ],
    )
    for name, dense in [
        ("causal_posterior", causal),
        ("predictive_posterior", predictive),
        ("acausal_posterior", acausal),
    ]:
        np.testing.assert_array_equal(
            result.dataset[name].values, reference.dataset[name].values
        )
        np.testing.assert_allclose(
            result.dataset[name].values, dense, rtol=1e-5, atol=1e-6, equal_nan=True
        )
    np.testing.assert_allclose(
        result.marginal_log_likelihood, evidence, rtol=1e-5, atol=1e-6, equal_nan=True
    )
    assert result.dataset.attrs["evidence_accumulation"] == "stable"
    assert result.dataset.attrs["evidence_dtype"] == "float64"
    assert result.dataset.attrs["state_probability_dtype"] == np.dtype(dtype).name


@pytest.mark.parametrize(
    "chunks",
    [
        [1.0, 2.0, 3.0],
        [-np.inf, 1.0],
        [np.inf, 1.0],
        [-np.inf, np.inf],
        [np.nan, -np.inf],
        [np.inf, np.nan],
    ],
)
def test_ieee_nonfinite_sum(chunks):
    from non_local_detector.checkpointed_inference import _sum_evidence

    with np.errstate(invalid="ignore"):
        expected = np.sum(chunks, dtype=np.float64)
    np.testing.assert_allclose(_sum_evidence(iter(chunks)), expected, equal_nan=True)


@pytest.mark.parametrize("chunk_size", [1, 256, 16384])
def test_million_row_streaming_accumulator(chunk_size):
    from non_local_detector.checkpointed_inference import _sum_evidence

    n_rows = 1_800_000
    increment = np.float32(-0.02)

    def chunks():
        for start in range(0, n_rows, chunk_size):
            rows = min(chunk_size, n_rows - start)
            yield np.sum(np.full(rows, increment, dtype=np.float32), dtype=np.float64)

    expected = n_rows * float(increment)
    assert _sum_evidence(chunks()) == expected


@pytest.mark.parametrize("chunk_size", [256, 16384])
def test_long_recording_full_driver(chunk_size):
    # A float32 running total over these 400,000 rows drifts by about 7 units
    # (645 at 1.8 million rows); 256-row chunks give 1,563 cross-chunk
    # additions. More rows only add per-chunk overhead.
    n_rows = 400_000
    increment = np.float32(-0.02)
    result = checkpointed_forward_backward(
        np.arange(n_rows + 1, dtype=float) * 0.002,
        np.ones(1, np.float32),
        row_slice_aware(
            lambda row_slice, **kwargs: np.full(
                (row_slice.stop - row_slice.start, 1), increment, np.float32
            )
        ),
        transition_matrix=np.ones((1, 1), np.float32),
        state_ind=np.zeros(1, np.int32),
        chunk_size=chunk_size,
        selected_rows=np.array([n_rows - 1]),
    )
    assert result.marginal_log_likelihood == n_rows * float(increment)
    np.testing.assert_array_equal(result.dataset.acausal_state_probabilities, [[1.0]])


@pytest.mark.parametrize("tail", [[], [np.nan], [-np.inf], [np.inf]])
def test_stable_fsum_overflow_exhausts_input_and_preserves_ieee_total(tail):
    from non_local_detector.checkpointed_inference import _sum_evidence

    values = [1e308, 1e308, *tail]
    visited = []
    reference = 0.0
    for value in values:
        reference += value

    def chunks():
        for value in values:
            visited.append(value)
            yield value

    np.testing.assert_allclose(_sum_evidence(chunks()), reference, equal_nan=True)
    assert len(visited) == len(values)


def test_sum_evidence_propagates_chunk_source_errors():
    from non_local_detector.checkpointed_inference import _sum_evidence

    def chunks():
        yield 1.0
        msg = "raised by the likelihood callback"
        raise OverflowError(msg)

    with pytest.raises(OverflowError, match="likelihood callback"):
        _sum_evidence(chunks())


def test_likelihood_overflow_error_aborts_stable_checkpointed_pass(tmp_path):
    edges, initial, ll, state_ind, kwargs, _ = problem()

    calls = []

    @row_slice_aware
    def likelihood(*, time_edges, **kw):
        # Fail once mid-forward pass; a swallowed error would surface later
        # as an unrelated missing-checkpoint failure during replay.
        calls.append(kw["row_slice"].start)
        if calls.count(4) == 1 and kw["row_slice"].start == 4:
            msg = "raised by the likelihood callback"
            raise OverflowError(msg)
        return ll[kw["row_slice"]]

    with pytest.raises(OverflowError, match="likelihood callback"):
        checkpointed_forward_backward(
            edges,
            initial,
            likelihood,
            state_ind=state_ind,
            chunk_size=4,
            evidence_accumulation="stable",
            output_mode="spatial",
            result_path=tmp_path / "result",
            **kwargs,
        )
    assert not (tmp_path / "result").exists()


def test_checkpointed_operator_leaves_reach_jit_as_device_arrays(tmp_path, monkeypatch):
    import inspect

    import jax

    import non_local_detector.checkpointed_inference as checkpointed

    edges, initial, ll, state_ind, kwargs, reference = problem()

    leaf_types = []
    originals = {
        name: getattr(checkpointed, name)
        for name in ("_forward_chunk", "_backward_chunk")
    }

    def recording(name):
        signature = inspect.signature(originals[name])

        def call(*args, **call_kwargs):
            operator = signature.bind(*args, **call_kwargs).arguments["operator"]
            leaf_types.extend(
                type(leaf) for leaf in jax.tree_util.tree_leaves(operator)
            )
            return originals[name](*args, **call_kwargs)

        return call

    monkeypatch.setattr(checkpointed, "_forward_chunk", recording("_forward_chunk"))
    monkeypatch.setattr(checkpointed, "_backward_chunk", recording("_backward_chunk"))
    result = checkpointed.checkpointed_forward_backward(
        edges,
        initial,
        row_slice_aware(lambda **kw: ll[kw["row_slice"]]),
        transition_operator=MatrixProductOperator(
            np.asarray(kwargs["transition_matrix"]), one_hot(state_ind)
        ),
        state_ind=state_ind,
        chunk_size=4,
        output_mode="spatial",
        result_path=tmp_path / "result",
    )
    assert leaf_types
    assert all(issubclass(kind, jax.Array) for kind in leaf_types), set(leaf_types)
    np.testing.assert_allclose(
        result.dataset.acausal_posterior, reference[3], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("tail", [[], [-np.inf]])
def test_float64_evidence_overflow_keeps_full_replay_and_cleanup(tmp_path, tail, x64):
    ll = np.array([1e308, 1e308, *tail], np.float64)[:, None]
    calls = []

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, **kwargs):
        calls.append(row_slice.start)
        return ll[row_slice]

    (reference, _), (causal, _) = filter(
        np.ones(1, np.float64), np.ones((1, 1), np.float64), ll
    )
    expected = smoother(np.ones((1, 1), np.float64), causal)
    result = checkpointed_forward_backward(
        np.arange(len(ll) + 1, dtype=float) * 0.002,
        np.ones(1, np.float64),
        likelihood,
        transition_matrix=np.ones((1, 1), np.float64),
        state_ind=np.zeros(1, np.int32),
        chunk_size=1,
        dtype=np.float64,
        checkpoint_dir=tmp_path,
    )
    np.testing.assert_allclose(
        result.marginal_log_likelihood, reference, equal_nan=True
    )
    np.testing.assert_array_equal(result.dataset.acausal_state_probabilities, expected)
    assert len(calls) == 2 * len(ll)
    assert not list(tmp_path.glob("checkpoints-*"))


_GiB = 2**30


@pytest.mark.parametrize(
    ("membership", "files", "expected"),
    [
        # cgroup v2: the process's own cgroup.
        (
            "0::/\n",
            {"memory.max": f"{8 * _GiB}", "memory.current": f"{_GiB}"},
            7 * _GiB,
        ),
        ("0::/\n", {"memory.max": "max", "memory.current": f"{_GiB}"}, None),
        # cgroup v2: an inherited 8 GiB parent limit under an unlimited leaf.
        (
            "0::/a/b\n",
            {
                "a/memory.max": f"{8 * _GiB}",
                "a/memory.current": f"{_GiB}",
                "a/b/memory.max": "max",
                "a/b/memory.current": f"{_GiB}",
            },
            7 * _GiB,
        ),
        # cgroup v2: the smallest remaining allowance among the ancestors.
        (
            "0::/a/b\n",
            {
                "a/memory.max": f"{8 * _GiB}",
                "a/memory.current": f"{_GiB}",
                "a/b/memory.max": f"{4 * _GiB}",
                "a/b/memory.current": f"{2 * _GiB}",
            },
            2 * _GiB,
        ),
        # cgroup v1: the memory controller's own path, nested under a limit.
        (
            "5:cpuacct,memory:/a/b\n4:cpu:/\n0::/\n",
            {
                "memory/a/memory.limit_in_bytes": f"{4 * _GiB}",
                "memory/a/memory.usage_in_bytes": f"{_GiB}",
                "memory/a/b/memory.limit_in_bytes": "9223372036854771712",
                "memory/a/b/memory.usage_in_bytes": f"{_GiB}",
            },
            3 * _GiB,
        ),
        # cgroup v1 in a container: the host-side path is not mounted, so the
        # container's limit is at the mount root.
        (
            "4:memory:/docker/abc\n",
            {
                "memory/memory.limit_in_bytes": f"{4 * _GiB}",
                "memory/memory.usage_in_bytes": f"{_GiB}",
            },
            3 * _GiB,
        ),
        ("4:memory:/\n", {"memory/memory.limit_in_bytes": "9223372036854771712"}, None),
        ("", {}, None),
    ],
)
def test_cgroup_memory_allowance(tmp_path, membership, files, expected):
    """A container's memory limit, on its own cgroup or an ancestor, caps the
    default replay cache."""
    from non_local_detector.checkpointed_inference import _cgroup_remaining_bytes

    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    assert _cgroup_remaining_bytes(tmp_path, membership=membership) == expected


def test_available_host_memory_respects_the_container(monkeypatch):
    from non_local_detector import checkpointed_inference

    monkeypatch.setattr(
        checkpointed_inference, "_cgroup_remaining_bytes", lambda: 2**30
    )
    assert checkpointed_inference._available_host_bytes() <= 2**30
    assert checkpointed_inference.default_replay_cache_bytes() <= 2**29
