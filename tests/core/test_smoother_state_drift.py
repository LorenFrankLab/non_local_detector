"""Discrete states that never switch keep their filtered probability when smoothed.

With constant likelihoods, a state that is never entered or left has the same
probability at every row, filtered or smoothed. The smoother divides each
smoothed row by the following row's prediction; a prediction that rounds
differently from the one the filter conditioned on scales a whole state's
ratio by its own error, and nothing moves mass into or out of the state to
correct it, so the errors multiply over the rows. The smoother divides by the
filter's own predictions so that they cancel.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    row_slice_aware,
)
from non_local_detector.transition_operators import (
    BlockTransitionOperator,
    DenseBlock,
    UniformBlock,
    _register_operator,
)
from tests._transition_statistics import dense_block_operator

BINS_PER_STATE = 1_000
N_TIME = 8_192
N_BINS = 2 * BINS_PER_STATE
STATE_IND = np.repeat([0, 1], BINS_PER_STATE)
# Dividing by the filter's predictions keeps a state's float32 smoothed
# probability close to the filtered one. How far a smoother that recomputed
# each prediction drifted depends on the platform's rounding: see
# ``test_dense_random_walk_states_keep_their_filtered_probability``.
ATOL = 1e-5


def _random_walk(n_bins: int, sd: float) -> np.ndarray:
    position = np.arange(n_bins)
    mass = np.exp(-0.5 * ((position[:, None] - position[None]) / sd) ** 2)
    return mass / mass.sum(axis=1, keepdims=True)


def _stay_block(kind: str, n_bins: int = BINS_PER_STATE) -> np.ndarray:
    """A state's spatial transition within itself (float64)."""
    if kind == "uniform":
        return np.full((n_bins, n_bins), 1 / n_bins)
    if kind == "narrow_random_walk":
        return _random_walk(n_bins, 3.0)
    return _random_walk(n_bins, 0.3 * n_bins)


def _continuous(kind: str) -> np.ndarray:
    """Each state's spatial block within itself, none between them (float32)."""
    stay = _stay_block(kind)
    zero = np.zeros_like(stay)
    return np.block([[stay, zero], [zero, stay]]).astype(np.float32)


def _initial(mask: np.ndarray | None = None) -> np.ndarray:
    mask = np.ones(BINS_PER_STATE) if mask is None else mask
    return (np.concatenate([0.503 * mask, 0.497 * mask]) / mask.sum()).astype(
        np.float32
    )


def _assert_state_keeps_filtered_probability(smoothed, filtered, n_time=N_TIME):
    smoothed = np.asarray(smoothed, np.float64)
    filtered = np.asarray(filtered, np.float64)
    assert smoothed.shape == filtered.shape
    assert smoothed.shape[0] == n_time
    assert np.all(np.isfinite(smoothed))
    np.testing.assert_allclose(smoothed[:, 0], filtered[:, 0], rtol=0, atol=ATOL)


def _zero_likelihood(n_time: int, n_bins: int):
    zeros = np.zeros((n_time, n_bins), np.float32)
    return row_slice_aware(lambda **kwargs: zeros[kwargs["row_slice"]])


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["uniform", "random_walk"])
@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_in_memory_drivers(kind, n_chunks, covariate):
    """Dense transitions, held in memory."""
    continuous = _continuous(kind)
    common = {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": _initial(),
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "n_chunks": n_chunks,
        "log_likelihoods": np.zeros((N_TIME, N_BINS), np.float32),
        "outputs": (),
    }
    if covariate:
        result = chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=np.broadcast_to(
                np.eye(2, dtype=np.float32), (N_TIME, 2, 2)
            ),
            continuous_transition_matrix=continuous,
            **common,
        )
    else:
        result = chunked_filter_smoother(transition_matrix=continuous, **common)

    _assert_state_keeps_filtered_probability(
        result.acausal_state_probabilities, result.causal_state_probabilities
    )


def _two_states(kind: str, fused: bool, mask: np.ndarray | None = None):
    """Two states that never switch, each with the same spatial block."""
    if mask is None:
        operator = dense_block_operator(_continuous(kind), STATE_IND)
    else:
        stay = UniformBlock(mask, mask, np.float32(1 / mask.sum()))
        leave = UniformBlock(mask, mask, np.float32(0.0))
        operator = BlockTransitionOperator(
            ((stay, leave), (leave, stay)), (BINS_PER_STATE, BINS_PER_STATE)
        )
    operator = operator.bind_discrete(np.eye(2, dtype=np.float32))
    return operator.fused() if fused else operator


def _checkpointed(
    tmp_path, operator, initial, state_ind=STATE_IND, n_time=N_TIME, **kwargs
):
    return checkpointed_forward_backward(
        np.arange(n_time + 1, dtype=float),
        initial,
        _zero_likelihood(n_time, len(state_ind)),
        transition_operator=operator,
        state_ind=state_ind,
        chunk_size=3_000,
        output_mode="compact",
        checkpoint_dir=tmp_path,
        return_outputs=("acausal_state_probabilities", "causal_state_probabilities"),
        **kwargs,
    )


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["uniform", "random_walk"])
@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"replay_cache_bytes": 2**40}, {"transition_statistics": "counts"}],
    ids=["replayed", "cached-rows", "pair-statistics"],
)
def test_checkpointed_structured_operator(tmp_path, kind, fused, kwargs):
    """Dense blocks of a structured operator, checkpointed: rows replayed or
    cached, and with the transition counts of an EM step."""
    result = _checkpointed(tmp_path, _two_states(kind, fused), _initial(), **kwargs)
    dataset = result.dataset

    _assert_state_keeps_filtered_probability(
        dataset.acausal_state_probabilities, dataset.causal_state_probabilities
    )
    if "transition_statistics" in kwargs:
        counts = result.transition_statistics
        assert counts[0, 1] == counts[1, 0] == 0
        np.testing.assert_allclose(counts.sum(), N_TIME - 1, rtol=1e-6)
        np.testing.assert_allclose(
            counts[0, 0] / (N_TIME - 1), 0.503, rtol=0, atol=ATOL
        )


@pytest.mark.slow
@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
def test_checkpointed_masked_uniform_states(tmp_path, fused):
    """Uniform jumps within a mask that is not constant: the fused operator
    keeps it as a masked source vector, one product of the mask per row."""
    mask = (np.random.default_rng(0).random(BINS_PER_STATE) > 0.3).astype(np.float32)
    operator = _two_states("uniform", fused, mask)
    if fused:
        assert operator.masked_source_states == (0, 1)
    result = _checkpointed(tmp_path, operator, _initial(mask))

    _assert_state_keeps_filtered_probability(
        result.dataset.acausal_state_probabilities,
        result.dataset.causal_state_probabilities,
    )


# Not powers of two, whose uniform blocks would sum without rounding.
ABSORBING_SIZES = (2_050, 1_024, 1_024)
ABSORBING_TIME = 4_096


@pytest.mark.slow
@pytest.mark.parametrize("fused", [False, True], ids=["block", "fused"])
def test_checkpointed_absorbing_state_keeps_the_most_probable_state(tmp_path, fused):
    """An absorbing state beside two states that switch between themselves.

    State 0 is never entered or left and holds 0.497. State 1 holds 0.99 of
    the rest (0.49797, the stationary share of its switching with state 2),
    so it is the most probable state at every row, by 9.7e-4: a drift of the
    absorbing state's smoothed probability past that changes the decoded
    state.
    """
    sizes = ABSORBING_SIZES
    state_ind = np.repeat(np.arange(3), sizes)
    discrete = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.99, 0.01], [0.0, 0.99, 0.01]], np.float32
    )
    blocks = tuple(
        tuple(
            DenseBlock(
                np.full((source, target), 1 / target, np.float32)
                if discrete[i, j] > 0
                else np.zeros((source, target), np.float32)
            )
            for j, target in enumerate(sizes)
        )
        for i, source in enumerate(sizes)
    )
    operator = BlockTransitionOperator(blocks, sizes, discrete_weights=discrete)
    if fused:
        operator = operator.fused()
    state_mass = np.array([0.497, 0.503 * 0.99, 0.503 * 0.01])
    initial = (state_mass / np.asarray(sizes))[state_ind].astype(np.float32)

    result = _checkpointed(
        tmp_path, operator, initial, state_ind=state_ind, n_time=ABSORBING_TIME
    )
    smoothed = np.asarray(result.dataset.acausal_state_probabilities, np.float64)

    _assert_state_keeps_filtered_probability(
        smoothed, result.dataset.causal_state_probabilities, n_time=ABSORBING_TIME
    )
    assert smoothed.shape == (ABSORBING_TIME, 3)
    np.testing.assert_allclose(
        smoothed, np.broadcast_to(state_mass, smoothed.shape), rtol=0, atol=1e-4
    )
    assert np.all(smoothed.argmax(axis=1) == 1)


SMALL_TERMS_BINS = 515
SMALL_TERMS_TIME = 1_024


@pytest.mark.parametrize("transition_statistics", [None, "counts", "responses"])
def test_checkpointed_dense_transition_keeps_its_small_terms(
    tmp_path, transition_statistics
):
    """A dense stationary transition with 256 terms of 2**-25 in one row.

    Bin 0 is state 0 and stays put. The rest are state 1: bin 1 stays with
    probability 1 - 256 * 2**-25 and moves to 256 other bins with 2**-25
    each, all of which lead back to bin 1 through bin 2. No mass moves
    between the states, so with constant likelihoods both keep their prior
    probabilities, 0.499 and 0.501, filtered and smoothed. A product with
    the transition that added the small terms one at a time to the large one
    would round each away, a tie to even, and lose them.
    """
    n_bins, n_time = SMALL_TERMS_BINS, SMALL_TERMS_TIME
    state_ind = np.ones(n_bins, dtype=int)
    state_ind[0] = 0
    initial = np.zeros(n_bins, np.float32)
    initial[:2] = [0.499, 0.501]
    transition = np.zeros((n_bins, n_bins), np.float32)
    transition[0, 0] = transition[2, 1] = 1
    transition[1, 1] = 1 - 256 * 2.0**-25
    transition[1, 4::2] = 2.0**-25
    transition[3:, 2] = 1
    assert np.all(transition.sum(axis=1, dtype=np.float64) == 1)

    result = checkpointed_forward_backward(
        np.arange(n_time + 1, dtype=float),
        initial,
        _zero_likelihood(n_time, n_bins),
        transition_matrix=transition,
        state_ind=state_ind,
        transition_statistics=transition_statistics,
        checkpoint_dir=tmp_path,
        return_outputs=("acausal_state_probabilities", "causal_state_probabilities"),
    )

    prior = np.broadcast_to([0.499, 0.501], (n_time, 2))
    for name in ("causal_state_probabilities", "acausal_state_probabilities"):
        np.testing.assert_allclose(
            np.asarray(getattr(result.dataset, name), np.float64),
            prior,
            rtol=0,
            atol=ATOL,
            err_msg=name,
        )


TINY_TIME = 8_192


def test_states_with_tiny_predictions_keep_their_later_mass():
    """States predicted at ``2**-125`` to ``2**-100`` that end with real mass.

    Two states start at 0.499 and 0.501 and eight at tiny priors; none ever
    switches, and the likelihoods are flat but for the last time bin, which
    favours each tiny state by the inverse of its prior. Every state's
    smoothed probability is then its posterior, a ninth, at every time bin,
    while the smoother divides it by a tiny prediction at every earlier
    time bin. On an A100 the smoother before the ratio was correctly
    rounded drifted by more than ``ATOL`` here.
    """
    tiny = 2.0 ** np.linspace(-125, -100, 8)
    prior = np.concatenate([[0.499, 0.501], tiny]).astype(np.float32)
    log_likelihoods = np.zeros((TINY_TIME, prior.size), np.float32)
    log_likelihoods[-1, 2:] = -np.log(tiny)
    transition = jnp.eye(prior.size, dtype=jnp.float32)

    (_, _), (filtered, predicted) = jax.jit(core.filter)(
        jnp.asarray(prior), transition, jnp.asarray(log_likelihoods)
    )
    smoothed = jax.jit(
        lambda filtered, predicted: core.smoother(
            transition, filtered, predicted_probs=predicted
        )
    )(filtered, predicted)

    assert np.asarray(predicted)[:-1, 2:].max() <= 2.0**-100
    posterior = prior.astype(np.float64) * np.exp(log_likelihoods[-1])
    posterior /= posterior.sum()
    np.testing.assert_allclose(
        np.asarray(smoothed, np.float64),
        np.broadcast_to(posterior, smoothed.shape),
        rtol=0,
        atol=ATOL,
    )


RECOMPUTE_TIME = 4_096


@pytest.mark.parametrize("kind", ["random_walk", "narrow_random_walk"])
def test_dense_random_walk_states_keep_their_filtered_probability(kind):
    """Dense random-walk blocks, whose recomputed predictions can drift.

    Dividing by the filter's own predictions keeps a never-switching state's
    smoothed probability within ``ATOL`` of its filtered one. Measured on one
    CPU, it stayed within 1.2e-7 (wide) and 6.7e-7 (narrow), where a
    smoother that recomputed each prediction drifted 5.5e-5 and 2.7e-5; on
    another CPU that smoother stayed under 1e-6. How far it drifts depends
    on how the platform rounds, so only the bound is asserted here.
    ``test_smoother_given_predictions_recomputes_none`` checks that no
    prediction is recomputed.
    """
    operator = _two_states(kind, fused=False)
    (_, predicted_next), (filtered, predicted, _) = jax.jit(
        lambda initial, log_likelihoods: core._filter_scan(
            initial, 0.0, log_likelihoods, None, operator, keep_rows=True
        )
    )(jnp.asarray(_initial()), jnp.zeros((RECOMPUTE_TIME, N_BINS), jnp.float32))
    _, smoothed = jax.jit(
        lambda filtered, predicted, predicted_next: core._smoother_scan(
            filtered,
            predicted,
            None,
            operator,
            filtered[-1],
            predicted_next,
            jnp.arange(RECOMPUTE_TIME),
            RECOMPUTE_TIME,
        )
    )(filtered, predicted, predicted_next)

    def state_zero(rows):
        return np.asarray(rows, np.float64)[:, :BINS_PER_STATE].sum(axis=1)

    _assert_state_keeps_filtered_probability(
        state_zero(smoothed)[:, None],
        state_zero(filtered)[:, None],
        n_time=RECOMPUTE_TIME,
    )


@_register_operator
class _BackwardOnly(BlockTransitionOperator):
    """A structured operator whose ``forward`` refuses to run."""

    def forward(self, probabilities, discrete_weights=None):
        msg = "the smoother recomputed a prediction"
        raise AssertionError(msg)


@pytest.mark.parametrize("pair_statistics", [False, True])
def test_smoother_given_predictions_recomputes_none(pair_statistics):
    """Given the filter's predictions, the smoother never calls ``forward``.

    Tracing the scan traces both its pass and its rescaled rerun, so neither
    recomputes a prediction.
    """
    plain = _two_states("random_walk", fused=False)
    operator = _BackwardOnly(plain.blocks, plain.state_sizes, plain.discrete_weights)
    n_time = 2 * core._HMM_SCAN_UNROLL + 3
    (_, predicted_next), (filtered, predicted, _) = core._filter_scan(
        jnp.asarray(_initial()),
        0.0,
        jnp.zeros((n_time, N_BINS), jnp.float32),
        None,
        plain,
        keep_rows=True,
    )

    _, smoothed = jax.jit(
        core._smoother_scan, static_argnames=("n_time", "pair_statistics")
    )(
        filtered,
        predicted,
        None,
        operator,
        filtered[-1],
        predicted_next,
        jnp.arange(n_time),
        n_time=n_time,
        pair_statistics=pair_statistics,
    )
    if pair_statistics:
        smoothed = smoothed[0]

    _assert_state_keeps_filtered_probability(
        smoothed[:, :BINS_PER_STATE].sum(axis=1, keepdims=True),
        filtered[:, :BINS_PER_STATE].sum(axis=1, keepdims=True),
        n_time=n_time,
    )
