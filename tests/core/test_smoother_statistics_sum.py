"""One row's expected discrete transitions sum to one, for every operator.

The statistics of a row are its smoothed mass split by (source state, target
state). In float32 the forward prediction loses terms near the smallest normal
number (a CPU drops subnormal products, a GPU keeps them with few bits), and
the ratio ``smoothed / predicted`` then carries that error into the
statistics. They must still sum to one, and each source state's statistics
must sum to its smoothed probability.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.core import (
    _CovariateTransition,
    _smoother_scan,
    _StationaryTransition,
    filter_covariate_dependent,
)
from tests._transition_statistics import dense_block_operator, predicted_rows

_smoother = jax.jit(_smoother_scan, static_argnames=("pair_statistics",))


def _operators(continuous, discrete_row, state_ind, n_time):
    """The same joint transition as each operator, with its per-row weights.

    ``continuous`` is the transition between state bins, shape (n_state_bins,
    n_state_bins), ``discrete_row`` the discrete transition of every row, and
    ``state_ind`` the (sorted) discrete state of each bin.
    """
    n_states = discrete_row.shape[0]
    joint = continuous * discrete_row[state_ind][:, state_ind]
    block_operator = dense_block_operator(continuous, state_ind).bind_discrete(
        discrete_row
    )
    discrete = jnp.asarray(np.broadcast_to(discrete_row, (n_time, n_states, n_states)))
    return {
        "covariate": (
            _CovariateTransition.create(jnp.asarray(continuous), state_ind, n_states),
            discrete,
        ),
        "stationary": (
            _StationaryTransition(jnp.asarray(joint), jnp.asarray(state_ind), n_states),
            None,
        ),
        "block": (block_operator, None),
        "fused": (block_operator.fused(), None),
    }


def _smooth(operator, weights, filtered, following=None, pair_statistics=True):
    """The smoother's first row, rows and statistics; with ``following``, the
    rows are not the last, and ``following`` is the smoothed row after them.
    Without ``pair_statistics`` the statistics are None."""
    n_rows = filtered.shape[0]
    if following is None:
        following, n_time = filtered[-1], n_rows
    else:
        n_time = n_rows + 1
    filtered = jnp.asarray(filtered)
    weights = None if weights is None else weights[:n_rows]
    predicted, predicted_next = predicted_rows(operator, filtered, weights)
    first, outputs = _smoother(
        filtered,
        predicted,
        weights,
        operator,
        jnp.asarray(following),
        predicted_next,
        jnp.arange(n_rows),
        n_time,
        pair_statistics=pair_statistics,
    )
    smoothed, pairs = outputs if pair_statistics else (outputs, None)
    return (
        np.asarray(first),
        np.asarray(smoothed),
        None if pairs is None else np.asarray(pairs, np.float64),
    )


def _statistics(operator, weights, filtered, following=None):
    """The smoother's rows and statistics (see :func:`_smooth`)."""
    _, smoothed, pairs = _smooth(operator, weights, filtered, following)
    return np.asarray(smoothed, np.float64), pairs


OPERATOR_NAMES = ["covariate", "stationary", "block", "fused"]


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_statistics_sum_to_one_when_the_prediction_loses_subnormal_terms(name):
    """Two source bins reach a bin predicted at 1.25 * 2**-126.

    One of the two products is subnormal, 2**-128. A CPU drops it from the
    prediction, and a product taken the other way round (``C @ ratio`` first)
    keeps it: unnormalized, the statistics then sum to 1.25.
    """
    state_ind = np.array([0, 0, 1])
    continuous = np.array(
        [[2.0**-64, 1.0, 1.0], [2.0**-63, 1.0, 1.0], [0.0, 1.0, 1.0]], np.float32
    )
    discrete_row = np.full((2, 2), 0.5, np.float32)
    filtered = np.array([[2.0**-63, 2.0**-62, 1.0], [1.0, 0.0, 0.0]], np.float32)
    operator, weights = _operators(continuous, discrete_row, state_ind, 2)[name]

    smoothed, pairs = _statistics(operator, weights, filtered)

    np.testing.assert_allclose(pairs[0].sum(), 1.0, atol=1e-6)
    source_state_probability = [smoothed[0, :2].sum(), smoothed[0, 2:].sum()]
    np.testing.assert_allclose(
        pairs[0].sum(axis=1), source_state_probability, atol=1e-6
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_statistics_sum_to_one_across_large_position_jumps(name):
    """A decode whose position jumps where the random walk predicts ~1e-38.

    Two random-walk-only states over the same positions. Every tenth row the
    decoded position jumps 50 to 70 bins, where the float32 prediction is near
    its smallest normal number on a CPU and subnormal on a GPU.
    """
    n_pos, steps_between = 150, 10
    x = np.arange(n_pos, dtype=np.float64)
    blocks = []
    for sigma in (1.0, 3.0):
        block = np.exp(-0.5 * ((x[None, :] - x[:, None]) / sigma) ** 2)
        blocks.append((block / block.sum(axis=1, keepdims=True)).astype(np.float32))
    state_ind = np.repeat([0, 1], n_pos)
    discrete_row = np.array([[0.98, 0.02], [0.02, 0.98]], np.float32)

    centre, position = [], 25.0
    for k, jump in enumerate(np.arange(50.0, 71.0, 2.0)):
        centre += [position + 0.1 * (step + 1) for step in range(steps_between)]
        position = centre[-1] + (jump if k % 2 == 0 else -jump)
    centre = np.asarray(centre + [position] * steps_between)
    n_time = centre.size
    log_likelihood = np.tile(
        -0.5 * ((x[None, :] - centre[:, None]) / 2.0) ** 2, (1, 2)
    ).astype(np.float32)

    continuous = np.block([blocks] * 2)
    operators = _operators(continuous, discrete_row, state_ind, n_time)
    (_, _), (filtered, _) = filter_covariate_dependent(
        jnp.full((2 * n_pos,), 1 / (2 * n_pos), jnp.float32),
        operators["covariate"][1],
        jnp.asarray(continuous),
        jnp.asarray(state_ind),
        jnp.asarray(log_likelihood),
    )
    operator, weights = operators[name]

    smoothed, pairs = _statistics(operator, weights, np.asarray(filtered))

    assert np.all(np.isfinite(pairs))
    # The last row has no successor and no statistics.
    np.testing.assert_allclose(pairs[:-1].sum(axis=(1, 2)), 1.0, atol=1e-5)
    source_state_probability = np.stack(
        [smoothed[:, state_ind == state].sum(axis=1) for state in range(2)], axis=1
    )
    np.testing.assert_allclose(
        pairs[:-1].sum(axis=2), source_state_probability[:-1], atol=1e-5
    )


@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_statistics_stay_finite_when_their_sum_overflows(name):
    """A ratio of exactly the largest float32 on every bin of a state is
    finite, and so is the smoothed row, but the sum of the filtered row (1
    plus rounding, as ``_normalize`` leaves ten equal bins) times it over the
    state's bins overflows: the pass is run again scaled, and the statistics
    are finite and sum to one. The following row is not normalized, as the
    smoother allows for the row after the last."""
    n_bins = 10
    state_ind = np.repeat([0, 1], n_bins)
    # Each bin of state 0 moves to the same bin of state 1 and back.
    swap = np.roll(np.eye(2 * n_bins, dtype=np.float32), n_bins, axis=1)
    discrete_row = np.array([[1 - 2e-37, 2e-37], [0.0, 1.0]], np.float32)
    operator, weights = _operators(swap, discrete_row, state_ind, 2)[name]
    filtered = np.zeros((1, 2 * n_bins), np.float32)
    filtered[0, :n_bins] = 0.1
    assert filtered.sum(dtype=np.float64) > 1.0
    predicted = np.asarray(
        operator.forward(
            jnp.asarray(filtered[0]), None if weights is None else weights[0]
        )
    )
    following = np.float32(np.finfo(np.float32).max) * predicted

    smoothed, pairs = _statistics(operator, weights, filtered, following)

    assert np.all(np.isfinite(smoothed))
    assert np.all(np.isfinite(pairs))
    np.testing.assert_allclose(pairs.sum(), 1.0, rtol=1e-6)


@pytest.mark.parametrize("pair_statistics", [False, True])
@pytest.mark.parametrize("name", OPERATOR_NAMES)
def test_smoothed_rows_are_rescaled_when_their_normalizer_overflows(
    name, pair_statistics
):
    """Each smoothed term is finite, and so is each state pair's statistic,
    but the last row's normalizer overflows: the filtered rows sum to 2 and
    the ratio of the following row to its prediction is three quarters of
    the largest float32 on every bin, so the last row's exact sum is 1.5
    times the largest float32, which overflows in any summation order (the
    rows before it divide normalized rows and stay finite). Divided by that
    infinite sum, the row would be all zeros, which is finite: the pass must
    still be run again scaled. One bin per state keeps every state's sum of
    the ratio, which the fused structured operator takes, finite too."""
    n_states, n_rows = 10, 3
    state_ind = np.arange(n_states)
    identity = np.eye(n_states, dtype=np.float32)
    operator, weights = _operators(identity, identity, state_ind, n_rows)[name]
    filtered = np.full((n_rows, n_states), 0.2, np.float32)
    _, predicted_next = predicted_rows(operator, filtered, weights)
    following = np.float32(0.75 * np.finfo(np.float32).max) * np.asarray(predicted_next)
    assert np.all(np.isfinite(following))

    first, smoothed, pairs = _smooth(
        operator, weights, filtered, following, pair_statistics=pair_statistics
    )

    # The identity moves no mass, so every row smooths to its filtered row,
    # normalized.
    np.testing.assert_allclose(smoothed, filtered / 2, rtol=1e-6)
    # The row handed on to the rows before these is the first one checked.
    # This guards the wiring only: on CPU the scan's carry and the stored row
    # are the same value, so it cannot fail there.
    np.testing.assert_array_equal(first, smoothed[0])
    if pair_statistics:
        np.testing.assert_allclose(
            pairs, np.broadcast_to(np.diag(smoothed[0]), pairs.shape), atol=1e-6
        )
