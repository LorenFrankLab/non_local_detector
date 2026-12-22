"""Unit tests for HMM filtering and smoothing algorithms.

These tests verify the core Hidden Markov Model algorithms:
- Forward filtering (filter)
- Backward smoothing (smoother)
- Viterbi (most likely sequence)

Testing philosophy:
1. Test mathematical properties (probabilities sum to 1, monotonicity, etc.)
2. Test convergence behavior
3. Test edge cases (deterministic transitions, uniform observations, etc.)
4. Test scaling to different problem sizes
"""

import functools
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core as core_module
from non_local_detector.core import (
    _condition_on,
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    filter,
    filter_covariate_dependent,
    most_likely_sequence,
    most_likely_sequence_covariate_dependent,
    row_slice_aware,
    smoother,
    smoother_covariate_dependent,
    viterbi,
    viterbi_covariate_dependent,
)
from non_local_detector.exceptions import DataError
from tests._transition_statistics import (
    dense_block_operator,
    filter_and_smooth,
    filter_and_smooth_covariate,
    predicted_rows,
)
from tests.conftest import (
    EXACT,
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    approx,
    precision_mode,
)

# A float32 sum of normalized probabilities, or a lone reachable state's
# normalized probability, is 1 to about an ulp (measured 6e-8 on the A100).
NORMALIZED_SUM_TOLERANCE = {"rtol": 1e-7, "atol": 1e-7}

# The filter's last row after 20 decisive steps (likelihood ratio e^1e6).
CONVERGED_POSTERIOR_MIN = 0.99
# Each smoothed row's largest probability when the evidence ratio is e^100.
CONFIDENT_POSTERIOR_MIN = 0.95
# Fraction of a sticky (0.99) Viterbi path left in its initial state under
# weak evidence.
STICKY_PATH_MIN_FRACTION = 0.7
# Float32 and float64 Viterbi paths may differ in this fraction of bins (or
# this many, for short paths): a near-tie can flip one short run.
VITERBI_TIE_FRACTION = 1e-4
VITERBI_TIE_BINS = 8


class TestFilter:
    """Test forward filtering algorithm.

    The filter computes P(state_t | observations_1:t) recursively using:
    1. Prediction: prior @ transition_matrix
    2. Update: prediction * likelihood, then normalize
    """

    def test_filter_carry_predicts_the_row_after_the_last(self):
        """The returned carry is the evidence and ``filtered[-1] @ trans``."""
        rng = np.random.default_rng(0)
        init = jnp.array([0.3, 0.7])
        trans = jnp.array([[0.9, 0.1], [0.2, 0.8]])
        log_likes = jnp.asarray(rng.standard_normal((10, 2)))

        (log_marginal, predicted_next), (filtered, _) = filter(init, trans, log_likes)

        # Measured error 4e-8 (float32); a carry one row stale differs by ~1e-1.
        np.testing.assert_allclose(
            predicted_next,
            np.asarray(filtered[-1]) @ np.asarray(trans),
            **FLOAT32_RELATIVE,
        )
        assert np.ndim(log_marginal) == 0

    def test_filter_with_deterministic_emissions_converges(self):
        """Deterministic observations should converge to single state."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.8, 0.2], [0.2, 0.8]])
        # State 1 always has very high likelihood (0 in log space)
        log_likes = jnp.array([[0.0, -1e6]] * 20)

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        # After many steps, should be almost entirely in state 0
        assert filtered[-1, 0] > CONVERGED_POSTERIOR_MIN, (
            f"Expected convergence to state 0, got {filtered[-1]}"
        )

    def test_filter_with_uniform_likelihood_follows_transition(self):
        """With uniform likelihood, should follow transition dynamics only."""
        # Arrange
        init = jnp.array([1.0, 0.0])  # Start in state 0
        trans = jnp.array([[0.5, 0.5], [0.5, 0.5]])  # Uniform transition
        log_likes = jnp.zeros((10, 2))  # Uniform likelihood

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        # At t=0: filtered[0] = condition_on(init, ll[0]) = condition_on([1,0], [0,0]) = [1, 0]
        assert jnp.allclose(filtered[0], jnp.array([1.0, 0.0]), **FLOAT32_ROUNDING)
        # After transition: predicted[1] = [1,0] @ trans = [0.5, 0.5]
        # At t=1: filtered[1] = condition_on([0.5, 0.5], [0,0]) = [0.5, 0.5]
        assert jnp.allclose(filtered[1], jnp.array([0.5, 0.5]), **FLOAT32_ROUNDING)
        # Should stay at [0.5, 0.5] after that
        assert jnp.allclose(filtered[-1], jnp.array([0.5, 0.5]), **FLOAT32_ROUNDING)

    def test_filter_initial_conditions_matter(self):
        """Different initial conditions should produce different results."""
        # Arrange
        init1 = jnp.array([1.0, 0.0])
        init2 = jnp.array([0.0, 1.0])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.zeros((5, 2))

        # Act
        _, filtered1 = filter(init1, trans, log_likes)
        _, filtered2 = filter(init2, trans, log_likes)

        # Assert
        # Should be different at t=0
        assert not jnp.allclose(filtered1[0], filtered2[0])

    @pytest.mark.parametrize("n_states", [2, 5, 10, 20])
    def test_filter_scales_to_many_states(self, n_states):
        """Should work with various state space sizes."""
        # Arrange
        init = jnp.ones(n_states) / n_states
        trans = (
            jnp.eye(n_states) * 0.8 + jnp.ones((n_states, n_states)) * 0.2 / n_states
        )
        trans = trans / trans.sum(axis=1, keepdims=True)
        log_likes = jnp.zeros((5, n_states))

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        assert filtered.shape == (5, n_states)
        assert jnp.all(jnp.isfinite(filtered))
        np.testing.assert_allclose(filtered.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)

    def test_filter_handles_sparse_transition_matrix(self):
        """Should handle transition matrices with many zeros."""
        # Arrange
        init = jnp.array([1.0, 0.0, 0.0])
        # State 0 can only go to state 1, state 1 only to state 2, etc.
        trans = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        log_likes = jnp.zeros((10, 3))

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        # Should cycle through states
        # t=0: filtered[0] = condition_on(init=[1,0,0], ll) = [1, 0, 0]
        assert jnp.allclose(filtered[0], jnp.array([1.0, 0.0, 0.0]), **FLOAT32_ROUNDING)
        # After trans: predicted[1] = [1,0,0] @ trans = [0, 1, 0]
        # t=1: filtered[1] = condition_on([0,1,0], ll) = [0, 1, 0]
        assert jnp.allclose(filtered[1], jnp.array([0.0, 1.0, 0.0]), **FLOAT32_ROUNDING)
        # After trans: predicted[2] = [0,1,0] @ trans = [0, 0, 1]
        # t=2: filtered[2] = condition_on([0,0,1], ll) = [0, 0, 1]
        assert jnp.allclose(filtered[2], jnp.array([0.0, 0.0, 1.0]), **FLOAT32_ROUNDING)
        # After trans: predicted[3] = [0,0,1] @ trans = [1, 0, 0]
        # t=3: filtered[3] = condition_on([1,0,0], ll) = [1, 0, 0] (cycle complete)
        assert jnp.allclose(filtered[3], jnp.array([1.0, 0.0, 0.0]), **FLOAT32_ROUNDING)

    def test_filter_with_all_zero_likelihood_handles_gracefully(self):
        """Should handle case where all likelihoods are very small."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        # Very negative log likelihoods (very small likelihoods)
        log_likes = jnp.ones((5, 2)) * -1000

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        assert jnp.all(jnp.isfinite(filtered))
        np.testing.assert_allclose(filtered.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)

    def test_filter_single_timestep(self):
        """Should work with single timestep."""
        # Arrange
        init = jnp.array([0.7, 0.3])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array([[0.0, -1.0]])  # Shape (1, 2)

        # Act
        (_, (filtered, _)) = filter(init, trans, log_likes)

        # Assert
        assert filtered.shape == (1, 2)
        assert jnp.allclose(filtered[0].sum(), 1.0, **FLOAT32_ROUNDING)


class TestSmoother:
    """Test backward smoothing algorithm.

    The smoother computes P(state_t | observations_1:T) using filtered probs
    and backward messages.
    """

    @pytest.mark.parametrize("n_states", [2, 5])
    @pytest.mark.parametrize("n_timesteps", [1, 10, 15])
    def test_smoother_at_final_timestep_equals_filter(self, n_states, n_timesteps):
        """At the final row there is no future evidence, so smoothed == filtered."""
        rng = np.random.default_rng(0)
        init = rng.random(n_states)
        init = init / init.sum()
        trans = rng.random((n_states, n_states))
        trans = trans / trans.sum(axis=1, keepdims=True)
        log_likes = rng.standard_normal((n_timesteps, n_states))

        _, _, filtered, _, smoothed = filter_and_smooth(
            jnp.asarray(init), jnp.asarray(trans), jnp.asarray(log_likes)
        )

        # Measured error 0 (float32) and 1e-16 (float64); pulling the final
        # row back through the transition changes it by ~1e-1.
        assert smoothed.shape == filtered.shape
        np.testing.assert_allclose(smoothed[-1], filtered[-1], **FLOAT32_RELATIVE)

    def test_smoother_with_deterministic_observations(self):
        """With very informative observations, should be very certain."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.8, 0.2], [0.2, 0.8]])
        # Alternate between very strong evidence for each state
        log_likes = jnp.array([[0.0, -100.0], [-100.0, 0.0]] * 5)

        # Act
        smoothed = filter_and_smooth(init, trans, log_likes).smoothed

        # Assert
        # Should be very certain at each timestep
        for t in range(10):
            max_prob = smoothed[t].max()
            assert max_prob > CONFIDENT_POSTERIOR_MIN, (
                f"Expected high certainty at t={t}, got {max_prob}"
            )

    @pytest.mark.parametrize("n_states", [2, 5, 10])
    def test_smoother_scales_to_many_states(self, n_states):
        """Should work with various state space sizes."""
        # Arrange
        init = jnp.ones(n_states) / n_states
        trans = (
            jnp.eye(n_states) * 0.8 + jnp.ones((n_states, n_states)) * 0.2 / n_states
        )
        trans = trans / trans.sum(axis=1, keepdims=True)
        log_likes = jnp.zeros((5, n_states))

        # Act
        smoothed = filter_and_smooth(init, trans, log_likes).smoothed

        # Assert
        assert smoothed.shape == (5, n_states)
        assert jnp.all(jnp.isfinite(smoothed))
        np.testing.assert_allclose(smoothed.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)

    def test_smoother_backward_pass_incorporates_future_info(self):
        """Smoothed estimates at t should be affected by observations at t+k."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.95, 0.05], [0.05, 0.95]])  # Sticky transitions
        # Weak evidence at t=0, strong evidence at t=9
        log_likes = jnp.zeros((10, 2))
        log_likes = log_likes.at[9].set(jnp.array([0.0, -10.0]))  # Strong for state 0

        # Act
        _, _, filtered, _, smoothed = filter_and_smooth(init, trans, log_likes)

        # Assert
        # At early times, smoother should be more biased toward state 0 than filter
        # (because of future strong evidence)
        assert smoothed[0, 0] > filtered[0, 0] + 1e-6, (
            f"Smoother should incorporate future evidence: "
            f"smoothed={float(smoothed[0, 0]):.6f}, filtered={float(filtered[0, 0]):.6f}"
        )


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_smoother_slice_under_jit_matches_the_whole_pass(covariate):
    """Rows before the recording's end, smoothed under ``jax.jit``, are those
    rows of the whole pass.

    The slice's last row is divided by ``predicted_probs_next``, the
    prediction of the row after the slice; the slice's own last predicted
    row in its place moved them by 8.8e-3 (stationary) and 1.6e-2
    (covariate).
    """
    rng = np.random.default_rng(2)
    n_time, n_slice, n_states = 12, 7, 3
    initial = np.full(n_states, 1 / n_states, np.float32)
    discrete = rng.uniform(0.1, 1, (n_time, n_states, n_states)).astype(np.float32)
    discrete /= discrete.sum(axis=2, keepdims=True)
    continuous = np.ones((n_states, n_states), np.float32)  # one bin per state
    state_ind = np.arange(n_states)
    log_likelihoods = rng.normal(size=(n_time, n_states)).astype(np.float32)
    if covariate:
        _, _, filtered, predicted, whole = filter_and_smooth_covariate(
            initial, discrete, continuous, state_ind, log_likelihoods
        )

        def smooth(*args, **keywords):
            return smoother_covariate_dependent(
                discrete[: len(args[0])], continuous, state_ind, *args, **keywords
            )
    else:
        _, _, filtered, predicted, whole = filter_and_smooth(
            initial, discrete[0], log_likelihoods
        )

        def smooth(*args, **keywords):
            return smoother(discrete[0], *args, **keywords)

    rows = jnp.arange(n_slice)

    @jax.jit
    def smooth_slice(following_predicted):
        return smooth(
            filtered[:n_slice],
            whole[n_slice],
            rows,
            n_time,
            predicted_probs=predicted[:n_slice],
            predicted_probs_next=following_predicted,
        )

    np.testing.assert_allclose(
        smooth_slice(predicted[n_slice]), whole[:n_slice], **FLOAT32_RELATIVE
    )
    wrong_row = np.abs(smooth_slice(predicted[n_slice - 1]) - whole[:n_slice])
    assert wrong_row.max() > 5e-3


def _smooth(transition, filtered, *args):
    """The public smoother of hand-built filtered rows, given their predictions
    recomputed through the transition (``predicted_rows``)."""
    predicted, predicted_next = predicted_rows(
        core_module._StationaryTransition(jnp.asarray(transition)), filtered
    )
    return smoother(
        transition,
        filtered,
        *args,
        predicted_probs=predicted,
        predicted_probs_next=predicted_next,
    )


def _smooth_with_pairs(discrete, continuous, state_ind, filtered, *args):
    """The covariate smoother of hand-built filtered rows with its pair
    statistics, given their predictions recomputed through the transition
    (``predicted_rows``)."""
    operator = core_module._CovariateTransition.create(
        jnp.asarray(continuous), state_ind, discrete.shape[-1]
    )
    predicted, predicted_next = predicted_rows(operator, filtered, discrete)
    return core_module._smoother_covariate_dependent_impl(
        discrete,
        continuous,
        state_ind,
        filtered,
        *args,
        predicted_probs=predicted,
        predicted_probs_next=predicted_next,
        pair_statistics=True,
    )


class TestSmootherRatioRange:
    """The backward ratio ``smoothed_{t+1} / predicted_{t+1}`` must not overflow.

    The ratio is the largest when a later row puts mass where the prediction
    has almost none. Its scale does not matter (each smoothed row is
    normalized, and the pair statistics share its normalizer), so a pass
    that is not finite runs again with the ratio scaled down by a power of
    two.
    """

    # One row whose prediction for state 1 is 2**-21; with ``following``
    # 2**119 on it, the unscaled ratio is 2**140, beyond float32 (~2**128).
    transition = np.array([[1.0, 0.0], [0.5, 0.5]], np.float32)
    filtered = np.array([[0.5, 0.5], [0.5, 0.5], [1 - 2.0**-20, 2.0**-20]], np.float32)
    initial = np.array([0.5, 0.5], np.float32)
    big = np.float32(2.0**120)

    def test_smoothed_rows_do_not_depend_on_the_scale_of_initial(self):
        """``initial`` is the next smoothed row up to scale; any scale gives one answer."""
        ind, n_time = np.arange(3), 4
        expected = _smooth(self.transition, self.filtered, self.initial, ind, n_time)
        scaled = _smooth(
            self.transition, self.filtered, self.initial * self.big, ind, n_time
        )

        assert np.all(np.isfinite(scaled))
        # Scaling by a power of two is exact: measured difference 0.
        np.testing.assert_array_equal(scaled, expected)

    def test_pair_statistics_do_not_depend_on_the_scale_of_initial(self):
        """Expected transitions are normalized with the smoothed row."""
        ind, n_time = np.arange(3), 4
        discrete = np.broadcast_to(self.transition, (3, 2, 2))
        continuous = np.ones((2, 2), np.float32)  # one bin per state
        state_ind = np.array([0, 1])

        def run(initial):
            return _smooth_with_pairs(
                discrete, continuous, state_ind, self.filtered, initial, ind, n_time
            )

        smoothed, pairs = run(self.initial)
        scaled_smoothed, scaled_pairs = run(self.initial * self.big)

        assert np.all(np.isfinite(scaled_pairs))
        np.testing.assert_array_equal(scaled_smoothed, smoothed)
        # Scaling by a power of two is exact.
        np.testing.assert_array_equal(scaled_pairs, pairs)
        np.testing.assert_allclose(np.sum(pairs, axis=(1, 2)), 1.0, **FLOAT32_RELATIVE)

    # The rerun scans every row again, so it also has to be right past the
    # scan's unrolled trips: a whole number of them, and leftover rows.
    unroll = core_module._HMM_SCAN_UNROLL
    row_counts = pytest.mark.parametrize(
        "n_rows", [4 * unroll, 8 * unroll + 5], ids=lambda n: f"{n}-rows"
    )

    @row_counts
    def test_rerun_over_many_rows_matches_the_unscaled_pass(self, n_rows):
        """As the two tests above, with the overflowing row after many others.

        The rerun and the first pass are two compiled programs, so over many
        rows they agree to float32 rounding (measured: one entry of 138, by
        7e-8 relative) instead of exactly.
        """
        filtered = np.full((n_rows, 2), 0.5, np.float32)
        filtered[-1] = self.filtered[-1]
        ind, n_time = np.arange(n_rows), n_rows + 1
        discrete = np.broadcast_to(self.transition, (n_rows, 2, 2))
        continuous = np.ones((2, 2), np.float32)  # one bin per state

        expected = _smooth(self.transition, filtered, self.initial, ind, n_time)
        scaled = _smooth(
            self.transition, filtered, self.initial * self.big, ind, n_time
        )

        def with_pairs(initial):
            return _smooth_with_pairs(
                discrete, continuous, np.array([0, 1]), filtered, initial, ind, n_time
            )

        # The same model as a structured operator.
        operator = dense_block_operator(continuous, np.array([0, 1]))
        predicted, predicted_next = predicted_rows(operator, filtered, discrete)

        def with_predictions(initial):
            return core_module._smoother_scan(
                filtered,
                predicted,
                discrete,
                operator,
                initial,
                predicted_next,
                ind,
                n_time,
                pair_statistics=True,
            )[1]

        smoothed, pairs = with_pairs(self.initial)
        assert np.all(np.isfinite(scaled))
        np.testing.assert_allclose(scaled, expected, **FLOAT32_RELATIVE)
        for run in (with_pairs, with_predictions):
            unscaled_smoothed, unscaled_pairs = run(self.initial)
            scaled_smoothed, scaled_pairs = run(self.initial * self.big)

            assert np.all(np.isfinite(scaled_pairs))
            np.testing.assert_allclose(unscaled_smoothed, smoothed, **FLOAT32_RELATIVE)
            np.testing.assert_allclose(unscaled_pairs, pairs, **FLOAT32_RELATIVE)
            np.testing.assert_allclose(scaled_smoothed, smoothed, **FLOAT32_RELATIVE)
            # The pairs share the smoothed row's normalizer, so the scale of
            # ``initial`` cancels in every row, the last included.
            np.testing.assert_allclose(scaled_pairs, pairs, **FLOAT32_RELATIVE)
            np.testing.assert_allclose(
                scaled_pairs.sum(axis=(1, 2)), 1.0, **FLOAT32_RELATIVE
            )

    @pytest.mark.parametrize("blocks", [False, True], ids=["dense", "structured"])
    @pytest.mark.parametrize("n_rows", [3, 8 * unroll + 5], ids=lambda n: f"{n}-rows")
    def test_subnormal_prediction_does_not_turn_the_smoother_nan(self, n_rows, blocks):
        """A later row in a bin predicted at 2**-140 gives a ratio of 2**140.

        CPU backends flush subnormal values to zero, which hides the overflow
        (and drops the bin's mass); GPUs keep them, and the overflowed ratio
        turned every earlier smoothed row into NaN.
        """
        if jax.default_backend() == "cpu":
            pytest.skip("CPU flushes subnormal predictions to zero")
        delta = np.float32(2.0**-140)
        transition = np.array([[1 - delta, delta], [0.5, 0.5]], np.float32)
        filtered = np.tile(np.array([1.0, 0.0], np.float32), (n_rows, 1))
        filtered[-1] = [0.0, 1.0]

        if blocks:
            operator = dense_block_operator(transition, np.array([0, 1]))
            predicted, predicted_next = predicted_rows(operator, filtered)
            smoothed = np.asarray(
                core_module._smoother_scan(
                    filtered,
                    predicted,
                    None,
                    operator,
                    filtered[-1],
                    predicted_next,
                    np.arange(n_rows),
                    n_rows,
                )[1]
            )
        else:
            smoothed = np.asarray(_smooth(transition, filtered))

        assert np.all(np.isfinite(smoothed))
        # Only state 0 is possible before the last row, so it gets all the mass.
        np.testing.assert_array_equal(
            smoothed[:-1], np.tile([1.0, 0.0], (n_rows - 1, 1))
        )


class TestViterbi:
    """Test Viterbi algorithm for most likely state sequence.

    Viterbi finds the single most likely sequence of states (not marginal probs).
    """

    def test_viterbi_returns_correct_shape(self):
        """Viterbi should return state sequence of length T."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.zeros((10, 2))

        # Act
        states = viterbi(init, trans, log_likes)

        # Assert
        assert states.shape == (10,)
        assert jnp.all((states == 0) | (states == 1))  # Valid state indices

    def test_viterbi_with_deterministic_observations(self):
        """Should follow deterministic observations exactly."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.5, 0.5], [0.5, 0.5]])  # Uniform transition
        # Very strong evidence: state 0, 0, 1, 1, 0
        log_likes = jnp.array(
            [[0.0, -100.0], [0.0, -100.0], [-100.0, 0.0], [-100.0, 0.0], [0.0, -100.0]]
        )

        # Act
        states = viterbi(init, trans, log_likes)

        # Assert
        expected = jnp.array([0, 0, 1, 1, 0])
        np.testing.assert_array_equal(states, expected)

    def test_viterbi_prefers_smooth_sequences_with_sticky_transitions(self):
        """With sticky transitions, should prefer staying in same state."""
        # Arrange
        init = jnp.array([1.0, 0.0])  # Start in state 0
        trans = jnp.array([[0.99, 0.01], [0.01, 0.99]])  # Very sticky
        # Weak noisy evidence
        rng = np.random.default_rng(42)
        log_likes = jnp.array(rng.standard_normal((10, 2)) * 0.1)

        # Act
        states = viterbi(init, trans, log_likes)

        # Assert
        # Should mostly stay in state 0 due to sticky transitions
        assert jnp.mean(states == 0) > STICKY_PATH_MIN_FRACTION

    def test_viterbi_with_single_timestep(self):
        """A single step picks the argmax of log initial + log likelihood."""
        # Arrange
        init = jnp.array([0.3, 0.7])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array([[0.0, -2.0]])  # Prefers state 0

        # Act
        states = viterbi(init, trans, log_likes)

        # Assert: log 0.3 + 0 = -1.20 beats log 0.7 - 2 = -2.36, so the
        # likelihood outweighs the higher initial probability of state 1.
        assert states.shape == (1,)
        assert int(states[0]) == 0

    @pytest.mark.parametrize("drop_unsatisfiable", [False, True])
    @pytest.mark.parametrize("covariate", [False, True])
    def test_viterbi_scan_keeps_float32_with_x64(self, covariate, drop_unsatisfiable):
        """With 64-bit mode on, float32 inputs keep the scan in float32.

        The backward carry used to start as ``jnp.zeros(n_state_bins)``, which
        is float64 under x64, so every step promoted the (n_state_bins,
        n_state_bins) max-plus scores to float64. Both the plain scan and the
        one that drops unsatisfiable rows are checked.
        """
        with precision_mode(True):
            n_bins, n_time = 4, 6
            arguments = [
                jnp.full(n_bins, 1 / n_bins, jnp.float32),
                jnp.full((n_bins, n_bins), 1 / n_bins, jnp.float32),
                jnp.zeros((n_time, n_bins), jnp.float32),
            ]
            if covariate:
                function = core_module._viterbi_covariate_dependent_impl
                arguments[1:2] = [
                    jnp.full((n_time, 2, 2), 0.5, jnp.float32),
                    arguments[1],
                    jnp.array([0, 0, 1, 1]),
                ]
            else:
                function = core_module._viterbi_impl
            jaxpr = jax.make_jaxpr(
                functools.partial(function, drop_unsatisfiable=drop_unsatisfiable)
            )(*arguments).jaxpr
            scans = [eqn for eqn in jaxpr.eqns if eqn.primitive.name == "scan"]
            float_dtypes = {
                var.aval.dtype
                for eqn in scans
                for var in (*eqn.invars, *eqn.outvars)
                if jnp.issubdtype(var.aval.dtype, jnp.floating)
            }
        assert scans
        assert float_dtypes == {jnp.dtype(jnp.float32)}, float_dtypes

    @pytest.mark.parametrize("n_states", [2, 5, 10])
    def test_viterbi_scales_to_many_states(self, n_states):
        """Should work with various state space sizes."""
        # Arrange
        init = jnp.ones(n_states) / n_states
        trans = (
            jnp.eye(n_states) * 0.8 + jnp.ones((n_states, n_states)) * 0.2 / n_states
        )
        trans = trans / trans.sum(axis=1, keepdims=True)
        log_likes = jnp.zeros((5, n_states))

        # Act
        states = viterbi(init, trans, log_likes)

        # Assert
        assert states.shape == (5,)
        assert jnp.all((states >= 0) & (states < n_states))


class TestConditionOnDegenerateLikelihoods:
    """``_condition_on`` when some, but not all, states are impossible.

    The all-impossible, support-mismatch and NaN cases are checked against a
    float64 reference in ``test_conditioning_reference.py``.
    """

    def test_condition_on_partial_inf_still_normalizes(self):
        """A single finite state still yields a valid normalized posterior."""
        # Arrange: state 0 is impossible, state 1 has finite log-likelihood.
        probs = jnp.array([0.4, 0.6])
        ll = jnp.array([-jnp.inf, -0.5])

        # Act
        new_probs, log_norm = _condition_on(probs, ll)

        # Assert
        assert jnp.all(new_probs >= 0)
        assert jnp.allclose(new_probs.sum(), 1.0, **NORMALIZED_SUM_TOLERANCE)
        # The -inf state must receive zero posterior mass.
        assert float(new_probs[0]) == 0.0
        assert float(new_probs[1]) == approx(1.0, NORMALIZED_SUM_TOLERANCE)
        assert jnp.isfinite(log_norm)


class TestFilterDegenerateTimestepWarning:
    """Host-side warning when the filter encounters all-impossible likelihoods."""

    def test_filter_degenerate_step_warns(self, caplog):
        """A time step with all -inf log-likelihoods triggers a logger.warning.

        The posterior at that step should fall back to the predicted
        distribution, and the remainder of the filter should complete normally.
        """
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        # Three timesteps: middle one has all -inf log-likelihoods.
        log_likes = jnp.array(
            [
                [0.0, -1.0],
                [-jnp.inf, -jnp.inf],
                [0.0, -1.0],
            ]
        )

        # Act
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            (_, (filtered, predicted)) = filter(init, trans, log_likes)

        # Assert: warning records present and mention all-impossible likelihoods.
        warning_records = [
            r
            for r in caplog.records
            if "all-impossible" in r.getMessage() and r.levelno == logging.WARNING
        ]
        assert warning_records, (
            "Expected a logger.warning about degenerate timesteps; "
            f"got records: {[r.getMessage() for r in caplog.records]}"
        )

        # The posterior at the degenerate step equals the predicted distribution.
        assert jnp.allclose(filtered[1], predicted[1], **EXACT)
        assert jnp.allclose(filtered[1].sum(), 1.0, **NORMALIZED_SUM_TOLERANCE)

        # The first and third timesteps complete normally.
        assert jnp.all(jnp.isfinite(filtered[0]))
        assert jnp.all(jnp.isfinite(filtered[2]))
        assert jnp.allclose(filtered[0].sum(), 1.0, **FLOAT32_ROUNDING)
        assert jnp.allclose(filtered[2].sum(), 1.0, **FLOAT32_ROUNDING)

    def test_filter_well_behaved_input_emits_no_warning(self, caplog):
        """A finite-everywhere filter run should not emit the degenerate warning."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        rng = np.random.default_rng(7)
        log_likes = jnp.array(rng.standard_normal((10, 2)))

        # Act
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            filter(init, trans, log_likes)

        # Assert: no degenerate-step warnings.
        warning_records = [
            r for r in caplog.records if "all-impossible" in r.getMessage()
        ]
        assert not warning_records, (
            f"Did not expect degenerate-step warnings; got: "
            f"{[r.getMessage() for r in warning_records]}"
        )

    def test_filter_nan_step_raises(self, caplog):
        """A NaN log-likelihood step raises instead of being logged.

        A NaN signals a likelihood-computation bug, which must not be taken
        for a legitimately impossible (all ``-inf``) timestep.
        """
        # Arrange: middle step has a NaN (state 0 is otherwise finite).
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array(
            [
                [0.0, -1.0],
                [0.0, jnp.nan],
                [0.0, -1.0],
            ]
        )

        with (
            caplog.at_level(logging.WARNING, logger=core_module.logger.name),
            pytest.raises(DataError, match=r"filtering .* 1/3 time step\(s\) with NaN"),
        ):
            filter(init, trans, log_likes)

        assert not [r for r in caplog.records if "all-impossible" in r.getMessage()]

    def test_filter_reports_impossible_steps_before_raising_on_nan(self, caplog):
        """Both problems are reported: the log is not lost to the error."""
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array([[-jnp.inf, -jnp.inf], [0.0, jnp.nan], [0.0, -1.0]])

        with (
            caplog.at_level(logging.WARNING, logger=core_module.logger.name),
            pytest.raises(DataError, match="NaN"),
        ):
            filter(init, trans, log_likes)

        assert [r for r in caplog.records if "all-impossible" in r.getMessage()]

    def test_transformed_filter_cannot_raise_and_propagates_nan(self):
        """Under ``jax.jit`` the check is skipped and the NaN reaches the output."""
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array([[0.0, -1.0], [0.0, jnp.nan], [0.0, -1.0]])

        _, (filtered, _) = jax.jit(filter)(init, trans, log_likes)

        assert np.all(np.isnan(np.asarray(filtered)[1:]))


class TestChunkedFilterDegenerateWarning:
    """Degenerate-step tally across chunks in ``chunked_filter_smoother``."""

    def test_chunked_filter_counts_degenerate_across_chunks(self, caplog):
        """Degenerate steps in different chunks are summed into one warning."""
        # Arrange: 4 timesteps, 2 chunks -> [0, 1] and [2, 3]. Put one
        # all-impossible step in each chunk (index 1 and index 2).
        time_edges = np.arange(5.0)
        state_ind = np.array([0, 1])
        initial_distribution = np.array([0.5, 0.5])
        transition_matrix = np.array([[0.9, 0.1], [0.1, 0.9]])
        log_likelihoods = np.array(
            [
                [0.0, -1.0],
                [-np.inf, -np.inf],
                [-np.inf, -np.inf],
                [0.0, -1.0],
            ],
            dtype=np.float64,
        )

        # Act
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            chunked_filter_smoother(
                time_edges=time_edges,
                state_ind=state_ind,
                initial_distribution=initial_distribution,
                transition_matrix=transition_matrix,
                log_likelihood_func=lambda *a, **k: None,
                log_likelihood_args=(),
                n_chunks=2,
                log_likelihoods=log_likelihoods,
                cache_log_likelihoods=False,
            )

        # Assert: a single warning reporting 2 of 4 degenerate steps.
        records = [r for r in caplog.records if "all-impossible" in r.getMessage()]
        assert len(records) == 1, (
            f"Expected exactly one degenerate-step warning; "
            f"got: {[r.getMessage() for r in caplog.records]}"
        )
        assert "2/4" in records[0].getMessage(), records[0].getMessage()

    def test_chunked_filter_collects_global_degenerate_indices(self):
        """``degenerate_indices`` holds the GLOBAL indices of all-impossible
        steps, even when likelihoods are uncached (so they cannot be recovered
        from the returned ``log_likelihoods``, which is then ``None``)."""
        # Arrange: degenerate steps at global indices 1 and 2, across 2 chunks.
        time_edges = np.arange(5.0)
        state_ind = np.array([0, 1])
        initial_distribution = np.array([0.5, 0.5])
        transition_matrix = np.array([[0.9, 0.1], [0.1, 0.9]])
        all_ll = np.array(
            [
                [0.0, -1.0],
                [-np.inf, -np.inf],
                [-np.inf, -np.inf],
                [0.0, -1.0],
            ],
            dtype=np.float64,
        )

        # Compute likelihoods per chunk (uncached) so the driver returns None
        # for log_likelihoods -- the indices then survive only via the collector.
        @row_slice_aware
        def ll_func(*args, time_edges, is_missing=None, row_slice=None):
            return all_ll[row_slice]

        # Act
        result = chunked_filter_smoother(
            time_edges=time_edges,
            state_ind=state_ind,
            initial_distribution=initial_distribution,
            transition_matrix=transition_matrix,
            log_likelihood_func=ll_func,
            log_likelihood_args=(),
            n_chunks=2,
            log_likelihoods=None,
            cache_log_likelihoods=False,
        )

        # Assert: global indices returned; the returned log_likelihoods is None
        # (uncached), so this is the only place those indices survive.
        np.testing.assert_array_equal(result.degenerate_indices, [1, 2])
        assert result.degenerate_indices.dtype.kind == "i"
        assert result.log_likelihoods is None


class TestFilterJitComposable:
    """``filter`` and ``filter_covariate_dependent`` stay JAX-transformable.

    The host-side degenerate/NaN diagnostics must be skipped under tracing so a
    caller can still do ``jax.jit(filter)(...)`` (or call the filter inside an
    outer transformation) without a ConcretizationTypeError.
    """

    def test_filter_composes_under_jit(self):
        import jax

        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        rng = np.random.default_rng(0)
        log_likes = jnp.array(rng.standard_normal((8, 2)))

        # Act: jit-compose the public wrapper (raised ConcretizationTypeError
        # before the tracer guard).
        (_, (filtered_jit, _)) = jax.jit(filter)(init, trans, log_likes)
        (_, (filtered_ref, _)) = filter(init, trans, log_likes)

        # Assert: identical result to the un-jitted call.
        assert jnp.allclose(filtered_jit, filtered_ref, **FLOAT32_ROUNDING)
        assert jnp.allclose(filtered_jit.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)

    def test_filter_covariate_dependent_composes_under_jit(self):
        import jax

        n_time, n_states = 6, 2
        init = jnp.ones(n_states) / n_states
        state_ind = jnp.arange(n_states)
        c_tm = jnp.eye(n_states)
        d_tm = jnp.broadcast_to(
            jnp.array([[0.9, 0.1], [0.1, 0.9]]), (n_time, n_states, n_states)
        )
        rng = np.random.default_rng(1)
        ll = jnp.array(rng.standard_normal((n_time, n_states)))

        (_, (filtered_jit, _)) = jax.jit(filter_covariate_dependent)(
            init, d_tm, c_tm, state_ind, ll
        )
        (_, (filtered_ref, _)) = filter_covariate_dependent(
            init, d_tm, c_tm, state_ind, ll
        )

        assert jnp.allclose(filtered_jit, filtered_ref, **FLOAT32_ROUNDING)
        assert jnp.allclose(filtered_jit.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)


class TestDegenerateMarginalLikelihoodPropagation:
    """End-to-end behaviour of the marginal LL and smoother at a degenerate step."""

    def test_marginal_likelihood_is_neg_inf_and_smoother_stays_valid(self):
        """A degenerate step drives the marginal LL to -inf but the smoother
        still returns finite, normalized posteriors at every step."""
        # Arrange
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        log_likes = jnp.array(
            [
                [0.0, -1.0],
                [-jnp.inf, -jnp.inf],
                [0.0, -1.0],
            ]
        )

        # Act
        marginal, _, _, _, smoothed = filter_and_smooth(init, trans, log_likes)

        # Assert: the impossible step makes the total marginal LL -inf.
        assert jnp.isneginf(marginal)
        # The smoother output is finite and normalized everywhere.
        assert jnp.all(jnp.isfinite(smoothed))
        assert jnp.allclose(smoothed.sum(axis=-1), 1.0, **FLOAT32_ROUNDING)


class TestViterbiDegenerateTimestepWarning:
    """The Viterbi drivers emit degeneracy warnings with Viterbi-appropriate
    wording (no posterior / predicted-distribution fallback)."""

    @staticmethod
    def _run(log_likes, caplog):
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            states, _ = most_likely_sequence(
                time_edges=np.arange(log_likes.shape[0] + 1),
                initial_distribution=init,
                transition_matrix=trans,
                log_likelihood_func=None,
                log_likelihood_args=(),
                log_likelihoods=log_likes,
            )
        return states

    def test_viterbi_degenerate_step_warns_with_viterbi_wording(self, caplog):
        """An all-(-inf) step warns, and the message describes Viterbi behavior
        (the step is treated as uninformative), NOT the filter's posterior
        fallback."""
        log_likes = jnp.array([[0.0, -1.0], [-jnp.inf, -jnp.inf], [0.0, -1.0]])
        self._run(log_likes, caplog)
        msgs = [
            r.getMessage() for r in caplog.records if "all-impossible" in r.getMessage()
        ]
        assert msgs, (
            f"expected a degenerate warning; got {[r.getMessage() for r in caplog.records]}"
        )
        joined = " ".join(msgs)
        assert "Viterbi decoding" in joined
        assert "uninformative" in joined
        # Must not use the filter-only phrasing.
        assert "posterior" not in joined
        assert "predicted distribution" not in joined

    def test_viterbi_nan_step_raises(self, caplog):
        """A NaN step raises, with Viterbi wording."""
        log_likes = jnp.array([[0.0, -1.0], [jnp.nan, 0.0], [0.0, -1.0]])
        with pytest.raises(DataError, match="Viterbi decoding"):
            self._run(log_likes, caplog)

    def test_viterbi_well_behaved_input_emits_no_warning(self, caplog):
        """A finite-everywhere Viterbi run emits no degeneracy warning."""
        rng = np.random.default_rng(3)
        log_likes = jnp.array(rng.standard_normal((10, 2)))
        self._run(log_likes, caplog)
        assert not [r for r in caplog.records if "all-impossible" in r.getMessage()]


def _decode_with_log_likelihoods(path, log_likes, is_missing=None):
    """Run one decoding path on a two-state stationary HMM; return its result."""
    init = np.array([0.5, 0.5])
    trans = np.array([[0.9, 0.1], [0.1, 0.9]])
    state_ind = np.array([0, 1])
    discrete = np.broadcast_to(trans, (log_likes.shape[0], 2, 2))
    continuous = np.eye(2)
    driver = {
        "time_edges": np.arange(float(log_likes.shape[0]) + 1),
        "initial_distribution": init,
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "log_likelihoods": log_likes,
        "is_missing": is_missing,
    }
    covariate = {
        "state_ind": state_ind,
        "discrete_transition_matrix": discrete,
        "continuous_transition_matrix": continuous,
    }
    if path == "filter":
        return filter(init, trans, log_likes)
    if path == "filter_covariate":
        return filter_covariate_dependent(
            init, discrete, continuous, state_ind, log_likes
        )
    if path == "chunked_filter_smoother":
        return chunked_filter_smoother(
            **driver, state_ind=state_ind, transition_matrix=trans, n_chunks=2
        )
    if path == "chunked_covariate":
        return chunked_filter_smoother_covariate_dependent(
            **driver, **covariate, n_chunks=2
        )
    if path == "most_likely_sequence_covariate":
        return most_likely_sequence_covariate_dependent(**driver, **covariate)
    if path == "viterbi":
        return viterbi(init, trans, log_likes)
    if path == "viterbi_covariate":
        return viterbi_covariate_dependent(
            init, discrete, continuous, state_ind, log_likes
        )
    return most_likely_sequence(**driver, transition_matrix=trans)


@pytest.mark.parametrize(
    "path",
    [
        "chunked_filter_smoother",
        "chunked_covariate",
        "most_likely_sequence",
        "most_likely_sequence_covariate",
    ],
)
def test_a_missing_row_has_no_likelihood_to_refuse(path):
    """The drivers neutralize it, as ``checkpointed_forward_backward`` does:
    the result equals a decode of the same rows with the missing row set to 0
    (no evidence), and the NaN in that row is not refused."""
    is_missing = np.array([False, True, False, False])
    # The path stays in state 1 when the missing row carries no evidence, but
    # the row's finite entry (-6 against a switching cost of 2 log 0.1 = -4.6)
    # would move it to state 0 at row 1 if a driver used the row.
    log_likes = np.array([[-1.0, 0.0], [np.nan, -6.0], [-1.0, 0.0], [-1.0, 0.0]])
    without_evidence = log_likes.copy()
    without_evidence[is_missing] = 0.0

    actual = _decode_with_log_likelihoods(path, log_likes, is_missing=is_missing)
    expected = _decode_with_log_likelihoods(path, without_evidence)

    if path.startswith("most_likely_sequence"):
        np.testing.assert_array_equal(actual[0], expected[0])
    else:
        acausal, _, marginal, *_ = actual
        np.testing.assert_array_equal(acausal, expected[0])
        assert marginal == expected[2]


@pytest.mark.parametrize(
    "path",
    [
        "filter",
        "filter_covariate",
        "chunked_filter_smoother",
        "most_likely_sequence",
        "most_likely_sequence_covariate",
        "viterbi",
        "viterbi_covariate",
    ],
)
def test_positive_infinite_log_likelihood_raises(path, caplog):
    """A +inf log likelihood is refused like a NaN one, not passed silently.

    ``log_likelihood - max`` is ``inf - inf = NaN`` at that step, so the
    posterior is NaN from there on (and the Viterbi path is undefined); the
    step is counted with the NaN steps.
    """
    log_likes = np.array([[0.0, -1.0], [np.inf, 0.0], [0.0, -1.0], [0.0, -1.0]])
    with (
        caplog.at_level(logging.WARNING, logger=core_module.logger.name),
        pytest.raises(DataError, match=r"1/4 time step\(s\) with NaN or \+inf"),
    ):
        _decode_with_log_likelihoods(path, log_likes)
    assert not any("all-impossible" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("path", ["viterbi", "viterbi_covariate"])
def test_public_viterbi_warns_on_impossible_steps(path, caplog):
    """The jit-composable Viterbi passes warn about all-(-inf) steps, as the
    filters do, with the Viterbi wording."""
    log_likes = np.array([[0.0, -1.0], [-np.inf, -np.inf], [0.0, -1.0]])
    with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
        _decode_with_log_likelihoods(path, log_likes)
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "1/3 time step(s)" in m and "all-impossible" in m and "Viterbi decoding" in m
        for m in messages
    ), messages


def test_public_viterbi_stays_jit_composable(caplog):
    """Under ``jit`` the inputs are tracers, so no diagnostics run or warn."""
    init = jnp.array([0.5, 0.5])
    trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
    log_likes = jnp.array([[0.0, -1.0], [-jnp.inf, -jnp.inf], [0.0, -1.0]])
    with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
        jitted = jax.jit(viterbi)(init, trans, log_likes)
    assert not caplog.records
    np.testing.assert_array_equal(jitted, viterbi(init, trans, log_likes))


class TestFilterMarginalUnderflowWarning:
    """A -inf marginal with no all-(-inf) step (support mismatch / underflow)
    is surfaced by its own warning."""

    def test_support_mismatch_warns_marginal_underflow(self, caplog):
        """With an identity transition pinned to state 0, a step whose only
        finite likelihood is on state 1 has a zero Bayes normalizer despite
        having a finite likelihood -- not an all-(-inf) step. The marginal is
        -inf and the dedicated support-mismatch/underflow warning fires."""
        init = jnp.array([1.0, 0.0])
        trans = jnp.array([[1.0, 0.0], [0.0, 1.0]])  # identity: mass stays on state 0
        log_likes = jnp.array([[0.0, -1.0], [-jnp.inf, 0.0], [0.0, -1.0]])

        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            (marginal, _), _ = filter(init, trans, log_likes)

        assert jnp.isneginf(marginal)
        underflow_msgs = [
            r.getMessage()
            for r in caplog.records
            if "support mismatch or underflow" in r.getMessage()
        ]
        assert underflow_msgs, (
            "expected a marginal-underflow warning; got "
            f"{[r.getMessage() for r in caplog.records]}"
        )
        # No step is all-(-inf), so the all-impossible warning must NOT fire.
        assert not [r for r in caplog.records if "all-impossible" in r.getMessage()]

    def test_normal_filter_emits_no_marginal_underflow_warning(self, caplog):
        """A finite marginal must not trigger the underflow warning."""
        init = jnp.array([0.5, 0.5])
        trans = jnp.array([[0.9, 0.1], [0.1, 0.9]])
        rng = np.random.default_rng(11)
        log_likes = jnp.array(rng.standard_normal((10, 2)))
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            filter(init, trans, log_likes)
        assert not [
            r
            for r in caplog.records
            if "support mismatch or underflow" in r.getMessage()
        ]


class TestViterbiGlobalOptimum:
    """Viterbi must honor transition structure over greedy per-step likelihood."""

    def test_viterbi_follows_forced_transitions_against_greedy_likelihood(self):
        """A deterministic transition chain forces a path the likelihood disfavors.

        Per-timestep argmax of the log-likelihoods would pick state 0 at every
        step, but the transition matrix forms a forced chain 0 -> 1 -> 2 from
        the initial state. A correct Viterbi decode returns [0, 1, 2]; a greedy
        decode that ignored the global path constraint would return [0, 0, 0].
        """
        initial = jnp.array([1.0, 0.0, 0.0])
        transition = jnp.array(
            [
                [0.0, 1.0, 0.0],  # state 0 -> 1
                [0.0, 0.0, 1.0],  # state 1 -> 2
                [0.0, 0.0, 1.0],  # state 2 -> 2 (absorbing)
            ]
        )
        # Likelihood prefers state 0 at every timestep.
        log_likelihoods = jnp.array(
            [
                [0.0, -20.0, -20.0],
                [0.0, -20.0, -20.0],
                [0.0, -20.0, -20.0],
            ]
        )
        path = viterbi(initial, transition, log_likelihoods)
        assert tuple(int(s) for s in path) == (0, 1, 2)
        # Greedy per-step argmax would have been (0, 0, 0).
        greedy = tuple(int(s) for s in jnp.argmax(log_likelihoods, axis=1))
        assert greedy == (0, 0, 0)
        assert tuple(int(s) for s in path) != greedy

    def test_viterbi_smooths_over_likelihood_blip_with_soft_transitions(self):
        """All transitions are feasible; backtracking must discriminate.

        Unlike the forced-chain test above (where only one path has nonzero
        probability), here every transition is strictly positive, so multiple
        paths are feasible and the backward pass must compare finite scores to
        pick the optimal predecessor at each step. The likelihood flip-flops --
        it prefers state 1 only at the middle step -- so a greedy per-step
        decode returns [0, 1, 0]. Sticky transitions make the two flips
        (0->1->0) cost far more than the middle-step likelihood gain, so the
        global Viterbi optimum is the smooth path [0, 0, 0].
        """
        initial = jnp.array([0.5, 0.5])
        transition = jnp.array([[0.95, 0.05], [0.05, 0.95]])  # all entries > 0
        log_likelihoods = jnp.array(
            [
                [0.0, -1.0],  # prefer 0
                [0.0, 0.5],  # blip: prefer 1
                [0.0, -1.0],  # prefer 0
            ]
        )
        path = viterbi(initial, transition, log_likelihoods)
        greedy = tuple(int(s) for s in jnp.argmax(log_likelihoods, axis=1))
        assert greedy == (0, 1, 0)
        assert tuple(int(s) for s in path) == (0, 0, 0)


def _simulate_place_cell_decoding(
    n_time: int,
    n_bins: int = 60,
    n_cells: int = 40,
    walk_std: float = 1.5,
    gain: float = 1.0,
) -> dict[str, np.ndarray]:
    """A random-walk trajectory and the log likelihoods of Poisson place cells.

    By default 60 position bins, 40 cells and a Gaussian random-walk
    transition with a 1.5-bin standard deviation; 2 ms bins and a fixed
    seed. ``gain`` scales the log likelihoods, so that each row spans tens
    to hundreds of nats as many electrodes' clusterless likelihoods do.

    Returns
    -------
    model : dict
        ``time_edges`` (n_time + 1,), ``initial_distribution`` (n_bins,),
        ``transition_matrix`` (n_bins, n_bins) and ``log_likelihoods``
        (n_time, n_bins), all float64.
    """
    dt = 0.002
    rng = np.random.default_rng(0)
    bins = np.arange(n_bins)
    transition = np.exp(-0.5 * ((bins[:, None] - bins[None, :]) / walk_std) ** 2)
    transition /= transition.sum(axis=1, keepdims=True)

    position = np.empty(n_time, dtype=int)
    position[0] = n_bins // 2
    cumulative = np.cumsum(transition, axis=1)
    draws = rng.random(n_time)
    for t in range(1, n_time):
        position[t] = min(
            np.searchsorted(cumulative[position[t - 1]], draws[t]), n_bins - 1
        )
    centers = rng.uniform(0, n_bins, n_cells)
    rates = 0.5 + 15 * np.exp(-0.5 * ((bins[None] - centers[:, None]) / 4) ** 2)
    counts = rng.poisson(rates[:, position].T * dt)  # (n_time, n_cells)
    log_likelihoods = counts @ np.log(rates * dt) - (rates * dt).sum(axis=0)
    log_likelihoods *= gain
    return {
        "time_edges": np.arange(n_time + 1) * dt,
        "initial_distribution": np.full(n_bins, 1 / n_bins),
        "transition_matrix": transition,
        "log_likelihoods": log_likelihoods,
    }


@pytest.fixture
def place_cell_decoding(request):
    """:func:`_simulate_place_cell_decoding` for ``request.param`` time bins."""
    return _simulate_place_cell_decoding(request.param)


@pytest.fixture
def clusterless_scale_decoding():
    """300 bins, 120 cells, a 3-bin walk and log likelihoods scaled 300-fold.

    Transition entries float32 cannot hold (below its smallest normal
    number) are set to 0 in both dtypes, so a difference between the paths
    comes from the scan, not from jumps only float64 allows.
    """
    model = _simulate_place_cell_decoding(
        20_000, n_bins=300, n_cells=120, walk_std=3.0, gain=300.0
    )
    transition = model["transition_matrix"]
    transition[transition < np.finfo(np.float32).tiny] = 0.0
    return model


def _joint_log_probability(decoding, path):
    """Float64 log probability of ``path`` and the observations.

    Parameters
    ----------
    decoding : dict
        Driver arguments, as built by :func:`_float32_and_float64_paths`.
    path : np.ndarray, shape (n_time,)

    Returns
    -------
    log_probability : float
    """
    with np.errstate(divide="ignore"):
        log_initial = np.log(decoding["initial_distribution"])
        if "transition_matrix" in decoding:
            log_moves = np.log(decoding["transition_matrix"][path[:-1], path[1:]])
        else:
            state = decoding["state_ind"]
            discrete = decoding["discrete_transition_matrix"]
            steps = np.arange(len(path) - 1)
            log_moves = np.log(
                decoding["continuous_transition_matrix"][path[:-1], path[1:]]
            ) + np.log(discrete[steps, state[path[:-1]], state[path[1:]]])
    log_likelihoods = decoding["log_likelihoods"]
    return float(
        log_initial[path[0]]
        + log_likelihoods[np.arange(len(path)), path].sum()
        + log_moves.sum()
    )


def _float32_and_float64_paths(model, covariate):
    """Decode ``model`` with both dtypes through one Viterbi driver.

    The covariate-dependent driver gets two discrete states sharing the
    model's log likelihoods: a random walk with the model's transition and
    a uniform jump, with a sticky discrete transition that changes every
    row.

    Returns
    -------
    path32, path64 : np.ndarray, shape (n_time,)
    decoding : dict
        The driver arguments.
    """
    common = {
        "time_edges": model["time_edges"],
        "log_likelihood_func": None,
        "log_likelihood_args": (),
    }
    if covariate:
        n_time, n_bins = model["log_likelihoods"].shape
        uniform = np.full((n_bins, n_bins), 1 / n_bins)
        walk = model["transition_matrix"]
        stay = 0.98 + 0.015 * np.sin(np.arange(n_time) / 50)
        discrete = np.empty((n_time, 2, 2))
        discrete[:, 0, 0] = discrete[:, 1, 1] = stay
        discrete[:, 0, 1] = discrete[:, 1, 0] = 1 - stay
        common |= {
            "initial_distribution": np.full(2 * n_bins, 1 / (2 * n_bins)),
            "log_likelihoods": np.tile(model["log_likelihoods"], 2),
            "state_ind": np.repeat([0, 1], n_bins),
            "discrete_transition_matrix": discrete,
            "continuous_transition_matrix": np.block(
                [[walk, uniform], [walk, uniform]]
            ),
        }
        decode = most_likely_sequence_covariate_dependent
    else:
        common |= {
            "initial_distribution": model["initial_distribution"],
            "log_likelihoods": model["log_likelihoods"],
            "transition_matrix": model["transition_matrix"],
        }
        decode = most_likely_sequence
    with precision_mode(True):
        path32, path64 = (
            decode(**common, dtype=dtype)[0] for dtype in (np.float32, np.float64)
        )
    return path32, path64, common


def _assert_matches_float64(path32, path64, decoding, max_deficit):
    """The float32 path is as probable as the float64 one, to near-ties.

    Its float64 log probability is at most ``max_deficit`` nats below the
    float64 path's, and fewer than 1e-4 of its bins differ (or at most 8: a
    near-tie can flip one short run).
    """
    deficit = _joint_log_probability(decoding, path64) - _joint_log_probability(
        decoding, path32
    )
    n_differ = np.count_nonzero(path32 != path64)
    assert deficit <= max_deficit, (deficit, n_differ)
    assert n_differ <= max(VITERBI_TIE_FRACTION * len(path64), VITERBI_TIE_BINS), (
        deficit,
        n_differ,
    )


class TestViterbiFloat32Precision:
    """The float32 path matches the float64 path to within near-ties.

    The best score of the remaining bins grows linearly with the number of
    bins: about 4.8e5 nats at 200,000 bins of the place-cell simulation,
    where float32 spacing is 0.03, coarser than the transition and
    likelihood differences that choose between neighbouring bins. Without
    re-centring, 12.8% of those bins differed from the float64 path (101
    nats less probable), 0.8% at 20,000 bins. A near-tie can still resolve
    differently in float32, so the paths are compared by probability.
    """

    @pytest.mark.parametrize("place_cell_decoding", [2_000], indirect=True)
    def test_short_recording_matches_float64(self, place_cell_decoding):
        _assert_matches_float64(
            *_float32_and_float64_paths(place_cell_decoding, False), 1e-3
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("place_cell_decoding", [200_000], indirect=True)
    def test_long_recording_matches_float64(self, place_cell_decoding):
        _assert_matches_float64(
            *_float32_and_float64_paths(place_cell_decoding, False), 1e-3
        )

    @pytest.mark.parametrize("place_cell_decoding", [20_000], indirect=True)
    def test_covariate_dependent_matches_float64(self, place_cell_decoding):
        _assert_matches_float64(
            *_float32_and_float64_paths(place_cell_decoding, True), 1e-3
        )

    def test_clusterless_scale_likelihoods_match_float64(
        self, clusterless_scale_decoding
    ):
        """Rows spanning tens to hundreds of nats: the path's log
        probability reaches millions of nats within 20,000 bins.

        The float32 rounding of the likelihoods themselves bounds how close
        the paths can be, so the allowed deficit is relative: 1e-9 of the
        path's log probability.
        """
        path32, path64, decoding = _float32_and_float64_paths(
            clusterless_scale_decoding, False
        )
        max_deficit = 1e-9 * abs(_joint_log_probability(decoding, path64))
        _assert_matches_float64(path32, path64, decoding, max_deficit)


def _wandering_decoding(n_bins=20, n_time=400):
    """A sinusoidal path over ``n_bins`` with sharp Gaussian likelihoods.

    Returns ``(time_edges, initial, transition, log_likelihoods)``.
    """
    bins = np.arange(n_bins)
    transition = np.exp(-0.5 * (bins[:, None] - bins[None, :]) ** 2)
    transition /= transition.sum(axis=1, keepdims=True)
    true = (10 + 6 * np.sin(np.arange(n_time) / 30)).round().astype(int)
    log_likelihoods = -0.5 * (bins[None, :] - true[:, None]) ** 2 - 5.0
    initial = np.full(n_bins, 1 / n_bins)
    return np.arange(n_time + 1) * 0.002, initial, transition, log_likelihoods


def _viterbi_path(time_edges, initial, transition, log_likelihoods, caplog):
    with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
        path, _ = most_likely_sequence(
            time_edges=time_edges,
            initial_distribution=initial,
            transition_matrix=transition,
            log_likelihood_func=None,
            log_likelihood_args=(),
            log_likelihoods=log_likelihoods,
        )
    return path


class TestViterbiImpossibleRow:
    """A row no path can satisfy is decoded as if it had no evidence.

    Its scores are ``-inf`` for every state, so before it was treated as
    uninformative every earlier back-pointer was the argmax of a constant
    and the path sat in bin 0 from the start of the recording to that row.
    """

    def _assert_as_without_evidence(self, log_likelihoods, transition, caplog):
        time_edges, initial, _, _ = _wandering_decoding()
        without_evidence = log_likelihoods.copy()
        without_evidence[300] = 0.0
        expected = _viterbi_path(
            time_edges, initial, transition, without_evidence, caplog
        )
        caplog.clear()
        path = _viterbi_path(time_edges, initial, transition, log_likelihoods, caplog)
        assert np.mean(expected[:300] == 0) < 0.5
        np.testing.assert_array_equal(path, expected)
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "1/400 time step(s)" in m and "uninformative" in m for m in messages
        ), messages

    def test_all_impossible_row(self, caplog):
        _, _, transition, log_likelihoods = _wandering_decoding()
        log_likelihoods[300] = -np.inf
        self._assert_as_without_evidence(log_likelihoods, transition, caplog)

    def test_row_finite_only_on_an_unreachable_bin(self, caplog):
        """No transition enters bin 19, the one bin row 300 allows."""
        _, _, transition, log_likelihoods = _wandering_decoding()
        transition[:, 19] = 0.0
        transition /= transition.sum(axis=1, keepdims=True)
        log_likelihoods[300] = -np.inf
        log_likelihoods[300, 19] = 0.0
        self._assert_as_without_evidence(log_likelihoods, transition, caplog)

    def test_rows_no_path_joins(self, caplog):
        """Rows 300 and 301 each allow one bin, 13 bins apart, and a step
        moves at most 2 bins: no path explains both, and neither row is
        all-impossible. Row 300 is the one dropped: row 301 can be reached
        from the rows before it once row 300 carries no evidence."""
        _, _, transition, log_likelihoods = _wandering_decoding()
        bins = np.arange(len(transition))
        transition[np.abs(bins[:, None] - bins[None, :]) > 2] = 0.0
        transition /= transition.sum(axis=1, keepdims=True)
        log_likelihoods[300:302] = -np.inf
        log_likelihoods[300, 19] = 0.0
        log_likelihoods[301, 6] = 0.0
        self._assert_as_without_evidence(log_likelihoods, transition, caplog)


def _tridiagonal(n_states):
    """Transition that moves at most one state per step."""
    states = np.arange(n_states)
    transition = np.exp(-0.5 * (states[:, None] - states[None, :]) ** 2.0)
    transition[np.abs(states[:, None] - states[None, :]) > 1] = 0.0
    return transition / transition.sum(axis=1, keepdims=True)


def _only(n_time, n_states, states):
    """Log likelihoods finite (0) only on ``states[t]`` at each row."""
    log_likelihoods = np.full((n_time, n_states), -np.inf)
    log_likelihoods[np.arange(n_time), states] = 0.0
    return log_likelihoods


def _near(n_time, n_states, states):
    """Gaussian log likelihoods centred on ``states[t]``, finite everywhere."""
    return -0.5 * (np.arange(n_states)[None, :] - np.asarray(states)[:, None]) ** 2


def _messages_of(caplog):
    return [r.getMessage() for r in caplog.records]


def _uninformative_warning(messages, n_rows, n_time):
    return any(
        f"treated {n_rows}/{n_time} time step(s) as uninformative" in m
        for m in messages
    )


def _ignored_warning(messages, n_steps, n_time):
    return any(
        f"ignored the transition into {n_steps}/{n_time} time step(s)" in m
        for m in messages
    )


class TestViterbiUnsatisfiableRows:
    """Rows whose evidence no path can satisfy are dropped, the transition kept.

    Ten states, a transition that moves at most one state per step, and
    rows that each allow one state ("hard" rows): reaching state 2 from
    state 7 needs five steps, so the four rows before the first row at 2
    are dropped however many hard rows at 7 precede it.
    """

    n_states = 10
    after_jump = [7] * 46 + [6, 5, 4, 3] + [2] * 50

    def _decode(self, initial, log_likelihoods, caplog, transition=None):
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            path, _ = most_likely_sequence(
                time_edges=np.arange(len(log_likelihoods) + 1.0),
                initial_distribution=initial,
                transition_matrix=(
                    _tridiagonal(self.n_states) if transition is None else transition
                ),
                log_likelihood_func=None,
                log_likelihood_args=(),
                log_likelihoods=log_likelihoods,
            )
        return path, _messages_of(caplog)

    def test_every_row_hard(self, caplog):
        """Rows 0-49 allow 7 and rows 50-99 allow 2."""
        log_likelihoods = _only(100, self.n_states, [7] * 50 + [2] * 50)
        path, messages = self._decode(
            np.full(self.n_states, 0.1), log_likelihoods, caplog
        )
        np.testing.assert_array_equal(path, self.after_jump)
        assert _uninformative_warning(messages, 4, 100), messages
        assert not any("transition was ignored" in m for m in messages), messages

    @pytest.mark.parametrize("n_hard", [1, 5, 45])
    def test_hard_rows_before_a_jump(self, n_hard, caplog):
        """Soft rows, ``n_hard`` hard rows at 7 before row 50, which allows
        only 2: the rows dropped are the ones the jump needs, at most four."""
        log_likelihoods = _near(100, self.n_states, [7] * 50 + [2] * 50)
        log_likelihoods[50 - n_hard : 50] = _only(n_hard, self.n_states, [7] * n_hard)
        log_likelihoods[50] = _only(1, self.n_states, [2])
        path, messages = self._decode(
            np.full(self.n_states, 0.1), log_likelihoods, caplog
        )
        np.testing.assert_array_equal(path, self.after_jump)
        assert _uninformative_warning(messages, min(n_hard, 4), 100), messages

    def test_conflict_at_the_first_rows(self, caplog):
        """Rows 0 and 1 allow only 7 and 2: row 0 is dropped."""
        log_likelihoods = _near(40, self.n_states, [2] * 40)
        log_likelihoods[0] = _only(1, self.n_states, [7])
        log_likelihoods[1] = _only(1, self.n_states, [2])
        path, messages = self._decode(
            np.full(self.n_states, 0.1), log_likelihoods, caplog
        )
        np.testing.assert_array_equal(path, [2] * 40)
        assert _uninformative_warning(messages, 1, 40), messages

    def test_initial_distribution_conflicts_with_the_first_row(self, caplog):
        """All initial mass on 8, and row 0 allows only 5: row 0 is dropped
        and the path walks from 8 to 5, as the smoother does."""
        log_likelihoods = _near(40, self.n_states, [5] * 40)
        log_likelihoods[0] = _only(1, self.n_states, [5])
        initial = np.zeros(self.n_states)
        initial[8] = 1.0
        path, messages = self._decode(initial, log_likelihoods, caplog)
        np.testing.assert_array_equal(path, [8, 7, 6] + [5] * 37)
        assert _uninformative_warning(messages, 1, 40), messages

    def test_dropped_row_keeps_a_transition_with_no_self_loop(self, caplog):
        """No state may stay put; row 2 allows only state 2, which no state
        enters. Without row 2's evidence the path still follows the
        transition, the enumerated best path with row 2 set to 0."""
        transition = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
        log_likelihoods = np.array(
            [
                [0.0, -3.0, -np.inf],
                [-3.0, 0.0, -np.inf],
                [-np.inf, -np.inf, 0.0],
                [0.0, -3.0, -np.inf],
                [-3.0, 0.0, -np.inf],
            ]
        )
        path, messages = self._decode(
            np.array([0.5, 0.5, 0.0]), log_likelihoods, caplog, transition
        )
        np.testing.assert_array_equal(path, [0, 1, 0, 1, 0])
        assert _uninformative_warning(messages, 1, 5), messages

    def test_transition_ignored_where_no_state_can_be_entered(self, caplog):
        """Every state moves to 0 except 2, which moves to 1, and nothing
        enters 2. Row 2 allows only 1 (so row 1 must be at 2) and row 1
        allows only 0: without row 1's evidence the scores are still all
        ``-inf``, so the transition into row 1 is ignored too. Row 0 is
        decoded as its own problem (a tie, so state 0) and jumps to 2."""
        transition = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        log_likelihoods = np.array(
            [[0.0, 0.0, 0.0], [0.0, -np.inf, -np.inf], [-np.inf, 0.0, -np.inf]]
        )
        path, messages = self._decode(
            np.full(3, 1 / 3), log_likelihoods, caplog, transition
        )
        np.testing.assert_array_equal(path, [0, 2, 1])
        assert _uninformative_warning(messages, 1, 3), messages
        assert _ignored_warning(messages, 1, 3), messages

    def test_rows_before_a_state_nobody_enters_keep_their_evidence(self, caplog):
        """Twelve states: 0-9 a one-step walk, 10 entered by nothing (not
        even itself) and moving to 11, which only 10 enters. Row 60 allows
        only 11, so row 59 must be at 10, which no path reaches. Row 59 is
        dropped and the transition into it ignored; rows 0-58 are decoded
        as their own problem instead of all sitting at 10."""
        transition = np.zeros((12, 12))
        transition[:10, :10] = _tridiagonal(10)
        transition[10, 11] = 1.0
        transition[11, 5] = 1.0
        truth = (5 + 3 * np.sin(np.arange(100) / 10)).round().astype(int)
        log_likelihoods = np.full((100, 12), -30.0)
        log_likelihoods[:, :10] = _near(100, 10, truth)
        log_likelihoods[60] = _only(1, 12, [11])
        initial = np.full(12, 1 / 12)
        path, messages = self._decode(initial, log_likelihoods, caplog, transition)
        own_problem, _ = self._decode(initial, log_likelihoods[:59], caplog, transition)
        np.testing.assert_array_equal(path[:59], own_problem)
        assert np.count_nonzero(path[:59] == truth[:59]) >= 58
        np.testing.assert_array_equal(path[59:61], [10, 11])
        assert _uninformative_warning(messages, 1, 100), messages
        assert _ignored_warning(messages, 1, 100), messages

    def test_rows_before_a_state_nobody_enters_short(self, caplog):
        """Three states: 0 and 1 move to 0, 2 moves to 1 and nothing enters
        2. Row 30 allows only 1, so row 29 must be at 2: rows 0-28 decode
        on their own evidence (state 0), not at 2."""
        transition = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        log_likelihoods = np.zeros((40, 3))
        log_likelihoods[:, 1:] = -2.0
        log_likelihoods[30] = [-np.inf, 0.0, -np.inf]
        path, messages = self._decode(
            np.full(3, 1 / 3), log_likelihoods, caplog, transition
        )
        np.testing.assert_array_equal(path, [0] * 29 + [2, 1] + [0] * 9)
        assert _uninformative_warning(messages, 1, 40), messages
        assert _ignored_warning(messages, 1, 40), messages

    def test_initial_distribution_ignored_where_it_cannot_continue(self, caplog):
        """All initial mass on 0, which never leaves 0, and rows 1-3 allow
        only 1: the initial distribution is dropped and row 0 kept."""
        initial = np.array([1.0, 0.0])
        log_likelihoods = np.array([[0.0, 0.0]] + [[-np.inf, 0.0]] * 3)
        path, messages = self._decode(initial, log_likelihoods, caplog, np.eye(2))
        np.testing.assert_array_equal(path, [1, 1, 1, 1])
        assert not any("as uninformative" in m for m in messages), messages
        assert _ignored_warning(messages, 1, 4), messages

    def test_first_row_kept_when_the_initial_distribution_is_dropped(self, caplog):
        """All initial mass on 8; row 0 favours 5 and row 1 allows only 2.
        No path from 8 reaches 2 by row 1, with or without row 0's evidence,
        so the initial distribution is dropped and row 0's evidence picks
        3 (next to 2 and nearest 5) rather than 2."""
        log_likelihoods = _near(40, self.n_states, [5] + [2] * 39)
        log_likelihoods[1] = _only(1, self.n_states, [2])
        initial = np.zeros(self.n_states)
        initial[8] = 1.0
        path, messages = self._decode(initial, log_likelihoods, caplog)
        np.testing.assert_array_equal(path, [3] + [2] * 39)
        assert not any("as uninformative" in m for m in messages), messages
        assert _ignored_warning(messages, 1, 40), messages

    def test_covariate_driver(self, caplog):
        """The every-row-hard case through the covariate-dependent driver,
        with two discrete states that never switch and share the rows."""
        log_likelihoods = _only(100, self.n_states, [7] * 50 + [2] * 50)
        walk = _tridiagonal(self.n_states)
        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            path, _ = most_likely_sequence_covariate_dependent(
                time_edges=np.arange(101.0),
                state_ind=np.repeat([0, 1], self.n_states),
                initial_distribution=np.full(2 * self.n_states, 0.05),
                discrete_transition_matrix=np.broadcast_to(np.eye(2), (100, 2, 2)),
                continuous_transition_matrix=np.block([[walk, walk], [walk, walk]]),
                log_likelihood_func=None,
                log_likelihood_args=(),
                log_likelihoods=np.tile(log_likelihoods, 2),
            )
        np.testing.assert_array_equal(path, self.after_jump)
        assert _uninformative_warning(_messages_of(caplog), 4, 100)


class TestSingleStateHMM:
    """Degenerate n_states=1 case: filtering is trivial but must be exact."""

    def test_filter_single_state_is_certain_and_marginal_is_sum(self):
        """With one state, filtered prob is 1.0 everywhere and the marginal
        log-likelihood equals the sum of the per-timestep log-likelihoods."""
        n_time = 5
        initial = jnp.array([1.0])
        transition = jnp.array([[1.0]])
        log_likelihoods = (jnp.arange(n_time, dtype=jnp.float32) * -0.1).reshape(
            n_time, 1
        )

        (marginal, _), (filtered, _) = filter(initial, transition, log_likelihoods)

        np.testing.assert_allclose(np.asarray(filtered), 1.0, **FLOAT32_RELATIVE)
        np.testing.assert_allclose(
            float(marginal), float(log_likelihoods.sum()), **FLOAT32_ROUNDING
        )


def test_covariate_smoother_keeps_a_declared_state_without_bins():
    """A discrete state with no bins keeps its row and column.

    The validation accepts a discrete transition matrix with more states than
    ``state_ind`` uses, and the checkpointed path returns every declared
    state. The chunked path took the count from ``max(state_ind) + 1``, so its
    state probabilities dropped the trailing state while its transition
    responses kept it. A state that cannot be entered (zero column) leaves the
    other states' results those of the model without it.
    """
    rng = np.random.default_rng(0)
    n_time = 10
    state_ind = np.array([0, 0, 1, 1])
    continuous = rng.random((4, 4)).astype(np.float32)
    continuous /= continuous.sum(axis=1, keepdims=True)
    discrete = rng.random((n_time, 3, 3)).astype(np.float32)
    discrete[..., 2] = 0.0
    discrete /= discrete.sum(axis=2, keepdims=True)
    log_likelihoods = rng.normal(size=(n_time, 4)).astype(np.float32)

    def decode(discrete_transition_matrix):
        return chunked_filter_smoother_covariate_dependent(
            time_edges=np.arange(n_time + 1, dtype=float),
            state_ind=state_ind,
            initial_distribution=np.full(4, 0.25, np.float32),
            discrete_transition_matrix=discrete_transition_matrix,
            continuous_transition_matrix=continuous,
            log_likelihood_func=None,
            log_likelihood_args=(),
            log_likelihoods=log_likelihoods,
            transition_responses=True,
        )

    declared = decode(discrete)
    without = decode(discrete[:, :2, :2])

    for name in (
        "acausal_state_probabilities",
        "causal_state_probabilities",
        "predictive_state_probabilities",
    ):
        probabilities = getattr(declared, name)
        assert probabilities.shape == (n_time, 3), name
        np.testing.assert_array_equal(probabilities[:, 2], 0.0, err_msg=name)
        if name == "predictive_state_probabilities":
            # Summed over the discrete states of the previous row, so the
            # extra state changes the shape of the products and, on some
            # CPUs, how their terms are rounded.
            np.testing.assert_allclose(
                probabilities[:, :2],
                getattr(without, name),
                **FLOAT32_RELATIVE,
                err_msg=name,
            )
        else:
            np.testing.assert_array_equal(
                probabilities[:, :2], getattr(without, name), err_msg=name
            )
    assert declared.transition_responses.shape == (n_time - 1, 3, 3)
    np.testing.assert_allclose(
        declared.transition_responses[:, :2, :2],
        without.transition_responses,
        **FLOAT32_RELATIVE,
    )
