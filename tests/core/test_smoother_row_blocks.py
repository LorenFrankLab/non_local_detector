"""The smoother predicts a block of rows at a time for structured operators.

Row counts on both sides of the block size, against the float64 NumPy smoother
of ``test_smoother_reference``, which predicts one row per step.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.transition_operators import (
    BlockTransitionOperator,
    DenseBlock,
    UniformBlock,
)
from tests.core.test_smoother_reference import (
    N_STATES,
    STATE_IND,
    _model,
    _reference,
)

BLOCK = core._SMOOTHER_BLOCK_ROWS
ROW_COUNTS = [BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 77]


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


def _masked_uniform_states(n_bins: int, fused: bool):
    """Two discrete states that never switch, each a uniform jump within the
    same masked part of its bins (a mask that is not constant, so the fused
    operator stores it as a masked source vector).

    Returns
    -------
    operator : BlockTransitionOperator or FusedBlockTransition
    mask : np.ndarray, shape (n_bins,)
    """
    mask = (np.random.default_rng(0).random(n_bins) > 0.3).astype(np.float32)
    stay = UniformBlock(mask, mask, np.float32(1 / mask.sum()))
    leave = UniformBlock(mask, mask, np.float32(0.0))
    operator = BlockTransitionOperator(
        ((stay, leave), (leave, stay)),
        (n_bins, n_bins),
        discrete_weights=np.eye(2, dtype=np.float32),
    )
    return (operator.fused() if fused else operator), mask


@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
def test_states_that_never_switch_keep_their_filtered_probability(fused):
    """Constant likelihoods and states that never switch: each smoothed row
    is its filtered row.

    The smoothed row is the filtered row times the backward product of
    ``smoothed / predicted``, which is 1 only if the smoother predicts the
    rows as the filter did. A prediction that rounds differently scales each
    state's ratio by its own error; nothing moves mass between the states,
    so the errors multiply over the rows. Predicted in blocks, the fused
    operator's masked source sums are one matrix product (a matrix-vector
    product per row in the filter) and moved a state's smoothed probability
    by 1.1e-3 over these 1,024 rows on CPU and 1.1e-5 on an A100.
    """
    n_bins, n_rows = 2_000, 1_024
    operator, mask = _masked_uniform_states(n_bins, fused)
    if fused:
        assert operator.masked_source_states == (0, 1)
    initial = np.concatenate([0.503 * mask, 0.497 * mask]) / mask.sum()

    @jax.jit
    def run(initial, log_likelihoods):
        _, (filtered, _, _) = core._filter_scan(
            initial,
            0.0,
            log_likelihoods,
            None,
            operator,
            keep_rows=True,
            keep_predictive=False,
        )
        _, smoothed = core._smoother_scan(
            filtered, None, operator, filtered[-1], jnp.arange(n_rows), n_rows
        )
        return filtered, smoothed

    filtered, smoothed = run(
        jnp.asarray(initial, jnp.float32), jnp.zeros((n_rows, 2 * n_bins))
    )

    def first_state(rows):
        return np.asarray(rows[:, :n_bins], np.float64).sum(axis=1)

    # Measured at most 1.2e-7 (CPU and A100) for both operators as they are
    # predicted now: the plain operator's in blocks, the fused one's per row.
    np.testing.assert_allclose(
        first_state(smoothed), first_state(filtered), rtol=0, atol=1e-6
    )
