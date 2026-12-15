"""The smoother predicts a block of rows at a time; its results do not change.

Row counts on both sides of the block size, against a float64 NumPy smoother
that predicts one row per step.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.transition_operators import BlockTransitionOperator, DenseBlock

BLOCK = core._SMOOTHER_BLOCK_ROWS
ROW_COUNTS = [BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 77]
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
    n_rows = len(filtered)
    one_hot = (STATE_IND[None, :] == np.arange(N_STATES)[:, None]).astype(float)
    smoothed = np.empty_like(filtered)
    pairs = np.zeros((n_rows, N_STATES, N_STATES))
    smoothed[-1] = filtered[-1]
    for t in range(n_rows - 2, -1, -1):
        joint = continuous * discrete[t][STATE_IND][:, STATE_IND]
        predicted = filtered[t] @ joint
        ratio = smoothed[t + 1] / predicted
        unnormalized = filtered[t] * (joint @ ratio)
        smoothed[t] = unnormalized / unnormalized.sum()
        pairs[t] = one_hot @ (filtered[t][:, None] * joint * ratio[None, :]) @ one_hot.T
    return smoothed, pairs


@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_stationary_smoother_matches_a_row_by_row_reference(n_rows):
    continuous, discrete, filtered = _model(n_rows)
    stationary = np.repeat(discrete[:1], n_rows, axis=0)
    joint = continuous * stationary[0][STATE_IND][:, STATE_IND]
    expected, _ = _reference(continuous, stationary, filtered)

    smoothed = core._smoother_jit(jnp.asarray(joint, jnp.float32), filtered)

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_covariate_smoother_matches_a_row_by_row_reference(n_rows):
    continuous, discrete, filtered = _model(n_rows)
    expected, expected_pairs = _reference(continuous, discrete, filtered)

    smoothed, pairs = core._smoother_covariate_dependent_jit(
        jnp.asarray(discrete, jnp.float32),
        jnp.asarray(continuous, jnp.float32),
        jnp.asarray(STATE_IND),
        filtered,
        pair_statistics=True,
    )
    alone = core._smoother_covariate_dependent_jit(
        jnp.asarray(discrete, jnp.float32),
        jnp.asarray(continuous, jnp.float32),
        jnp.asarray(STATE_IND),
        filtered,
    )

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(alone), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(pairs), expected_pairs, rtol=0, atol=2e-6)


@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_structured_smoother_matches_a_row_by_row_reference(n_rows, fused):
    """An operator whose rows are predicted a block at a time."""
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
    assert operator.vmappable_forward

    @jax.jit
    def smooth(filtered, discrete):
        return core._smoother_scan(
            filtered,
            discrete,
            operator,
            filtered[-1],
            jnp.arange(n_rows),
            n_rows,
            pair_statistics=True,
        )[1]

    smoothed, pairs = smooth(filtered, jnp.asarray(discrete, jnp.float32))

    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)
    np.testing.assert_allclose(np.asarray(pairs), expected_pairs, rtol=0, atol=2e-6)


@pytest.mark.parametrize("n_rows", [8, BLOCK - 1, BLOCK, BLOCK + 1])
def test_float32_filtered_rows_smooth_with_a_float64_transition(n_rows, x64):
    """The smoothed rows take the promoted dtype at any row count."""
    continuous, discrete, filtered = _model(n_rows)
    assert filtered.dtype == np.float32
    stationary = np.repeat(discrete[:1], n_rows, axis=0)
    joint = continuous * stationary[0][STATE_IND][:, STATE_IND]
    expected, _ = _reference(continuous, stationary, filtered)
    expected_covariate, _ = _reference(continuous, discrete, filtered)
    # The float32 rows sum to one within 1e-7, and the smoother normalizes
    # the last one in float64.
    expected[-1] /= expected[-1].sum()
    expected_covariate[-1] /= expected_covariate[-1].sum()

    smoothed = core.smoother(jnp.asarray(joint), jnp.asarray(filtered))
    covariate = core.smoother_covariate_dependent(
        jnp.asarray(discrete),
        jnp.asarray(continuous),
        jnp.asarray(STATE_IND),
        jnp.asarray(filtered),
    )

    assert smoothed.dtype == covariate.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(covariate), expected_covariate, rtol=0, atol=1e-12
    )
