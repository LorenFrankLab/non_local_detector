"""The smoothers against a float64 NumPy smoother, one row per step."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.transition_operators import BlockTransitionOperator, DenseBlock
from tests._transition_statistics import expanded_responses

# Fewer rows than one trip of the scan, leftover rows, and whole trips.
ROW_COUNTS = [7, 9, 40]
N_STATES = 3
STATE_IND = np.array([0, 1, 1, 1, 2, 2, 2, 2])
N_BINS = len(STATE_IND)


def _model(n_rows: int, seed: int = 0):
    """Continuous and per-row discrete transitions, and filtered rows.

    Returns
    -------
    continuous : np.ndarray, shape (n_bins, n_bins)
    discrete : np.ndarray, shape (n_rows, n_states, n_states)
    filtered : np.ndarray, shape (n_rows, n_bins)
    """
    rng = np.random.default_rng(seed)
    continuous = rng.random((N_BINS, N_BINS)) + 0.05
    for state in range(N_STATES):
        columns = np.equal(STATE_IND, state)
        continuous[:, columns] /= continuous[:, columns].sum(axis=1, keepdims=True)
    discrete = rng.random((n_rows, N_STATES, N_STATES)) + 0.1
    discrete /= discrete.sum(axis=2, keepdims=True)
    filtered = rng.random((n_rows, N_BINS)) ** 3
    filtered /= filtered.sum(axis=1, keepdims=True)
    return continuous, discrete, filtered.astype(np.float32)


def _reference(continuous, discrete, filtered):
    """Float64 smoother and expected discrete transitions, one row per step.

    Returns
    -------
    smoothed : np.ndarray, shape (n_rows, n_bins)
    pairs : np.ndarray, shape (n_rows, n_states, n_states)
    """
    filtered = filtered.astype(np.float64)
    joints = continuous * discrete[:, STATE_IND][:, :, STATE_IND]
    predicted = np.empty_like(filtered)
    smoothed = np.empty_like(filtered)
    smoothed[-1] = filtered[-1]
    for t in range(len(filtered) - 2, -1, -1):
        predicted[t + 1] = filtered[t] @ joints[t]
        ratio = smoothed[t + 1] / predicted[t + 1]
        unnormalized = filtered[t] * (joints[t] @ ratio)
        smoothed[t] = unnormalized / unnormalized.sum()
    pairs = expanded_responses(filtered, predicted, smoothed, joints, STATE_IND)
    # The smoother gives the terminal row zero statistics.
    return smoothed, np.concatenate([pairs, np.zeros((1, N_STATES, N_STATES))])


def _predictions(continuous, discrete, filtered):
    """Float32 predicted rows as a filter gives them: row ``t`` from row ``t - 1``.

    Returns
    -------
    predicted : np.ndarray, shape (n_rows, n_bins)
        The first row is never read by the smoother.
    predicted_next : np.ndarray, shape (n_bins,)
    """
    joints = (continuous * discrete[:, STATE_IND][:, :, STATE_IND]).astype(np.float32)
    following = np.einsum("ti,tij->tj", filtered, joints)
    return np.concatenate([following[:1], following[:-1]]), following[-1]


filter_predictions = pytest.mark.parametrize(
    "predictions", [False, True], ids=["recomputed", "filter-predictions"]
)


@filter_predictions
@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_stationary_smoother_matches_a_row_by_row_reference(n_rows, predictions):
    continuous, discrete, filtered = _model(n_rows)
    stationary = np.repeat(discrete[:1], n_rows, axis=0)
    joint = continuous * stationary[0][STATE_IND][:, STATE_IND]
    expected, _ = _reference(continuous, stationary, filtered)
    predicted, predicted_next = (
        _predictions(continuous, stationary, filtered) if predictions else (None,) * 2
    )

    smoothed = core._smoother_jit(
        jnp.asarray(joint, jnp.float32),
        filtered,
        predicted_probs=predicted,
        predicted_probs_next=predicted_next,
    )

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)


@filter_predictions
@pytest.mark.parametrize("backend", ["cpu", "gpu"])
@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_covariate_smoother_matches_a_row_by_row_reference(
    n_rows, backend, predictions, monkeypatch
):
    """Smoothed rows and transition statistics, in the form each backend is given."""
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    continuous, discrete, filtered = _model(n_rows)
    expected, expected_pairs = _reference(continuous, discrete, filtered)
    arguments = (
        jnp.asarray(discrete, jnp.float32),
        jnp.asarray(continuous, jnp.float32),
        jnp.asarray(STATE_IND),
        filtered,
        None,
        None,
        None,
        *(_predictions(continuous, discrete, filtered) if predictions else ()),
    )

    # Traced here, so that the statistics take the patched backend's form.
    smoothed, pairs = jax.jit(
        lambda *args: core._smoother_covariate_dependent_impl(
            *args, pair_statistics=True
        )
    )(*arguments)
    alone = core._smoother_covariate_dependent_jit(*arguments)

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(alone), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(pairs), expected_pairs, rtol=0, atol=2e-6)


@filter_predictions
@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_structured_smoother_matches_a_row_by_row_reference(
    n_rows, fused, predictions
):
    """The scan the checkpointed driver runs, with a structured operator."""
    continuous, discrete, filtered = _model(n_rows)
    expected, expected_pairs = _reference(continuous, discrete, filtered)
    edges = np.flatnonzero(np.diff(STATE_IND, prepend=-1, append=N_STATES))
    spans = [slice(start, stop) for start, stop in itertools.pairwise(edges)]
    operator = BlockTransitionOperator(
        tuple(
            tuple(DenseBlock(continuous[source, target]) for target in spans)
            for source in spans
        ),
        tuple(int(span.stop - span.start) for span in spans),
    )
    if fused:
        operator = operator.fused()
    predicted, predicted_next = (
        _predictions(continuous, discrete, filtered) if predictions else (None,) * 2
    )

    @jax.jit
    def smooth(filtered, discrete, predicted, predicted_next):
        return core._smoother_scan(
            filtered,
            predicted,
            discrete,
            operator,
            filtered[-1],
            predicted_next,
            jnp.arange(n_rows),
            n_rows,
            pair_statistics=True,
        )[1]

    smoothed, pairs = smooth(
        filtered, jnp.asarray(discrete, jnp.float32), predicted, predicted_next
    )

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(pairs), expected_pairs, rtol=0, atol=2e-6)
