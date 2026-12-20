"""Predictive state probabilities, returned with or without the predictive posterior."""

import numpy as np
import pytest

from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
)

BINS_PER_STATE = (1, 1, 64, 64)
N_STATES, N_BINS, N_TIME = len(BINS_PER_STATE), sum(BINS_PER_STATE), 203
# Float32 sums of n_state_bins products of probabilities: absolute error of a
# few float32 eps, growing as the square root of the number of terms.
PREDICTIVE_SUM_ATOL = 8 * np.finfo(np.float32).eps * np.sqrt(N_BINS)
STATE_IND = np.repeat(np.arange(N_STATES), BINS_PER_STATE)
STATE_PAIRS = np.ix_(STATE_IND, STATE_IND)


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)

    def block(n_from, n_to):
        source = np.arange(n_from)[:, None] * n_to / n_from
        mass = np.exp(-0.5 * ((source - np.arange(n_to)[None, :]) / 3.0) ** 2) + 1e-6
        return mass / mass.sum(axis=1, keepdims=True)

    continuous = np.block(
        [[block(a, b) for b in BINS_PER_STATE] for a in BINS_PER_STATE]
    )
    discrete = rng.random((N_TIME, N_STATES, N_STATES)) + 5 * np.eye(N_STATES)
    discrete /= discrete.sum(axis=2, keepdims=True)
    is_missing = np.zeros(N_TIME, dtype=bool)
    is_missing[50:60] = True
    return {
        "continuous": continuous.astype(np.float32),
        "discrete": discrete.astype(np.float32),
        "log_likelihoods": (rng.normal(size=(N_TIME, N_BINS)) * 3).astype(np.float32),
        "initial": np.full(N_BINS, 1 / N_BINS, np.float32),
        "is_missing": is_missing,
    }


def _joint(model, row):
    """Float64 joint transition of one row, shape (n_state_bins, n_state_bins)."""
    return (
        model["continuous"].astype(np.float64)
        * model["discrete"][row].astype(np.float64)[STATE_PAIRS]
    )


def _decode(model, covariate, n_chunks, missing, outputs):
    common = {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": model["initial"],
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "n_chunks": n_chunks,
        "log_likelihoods": model["log_likelihoods"],
        "is_missing": model["is_missing"] if missing else None,
        "outputs": outputs,
    }
    if covariate:
        return chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=model["discrete"],
            continuous_transition_matrix=model["continuous"],
            **common,
        )
    return chunked_filter_smoother(
        transition_matrix=_joint(model, 0).astype(np.float32), **common
    )


@pytest.mark.parametrize("missing", [False, True], ids=["complete", "missing-bins"])
@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_predictive_state_probabilities_match_float64_product(
    model, covariate, n_chunks, missing
):
    """They are the filtered rows propagated one step, summed within states."""
    result = _decode(model, covariate, n_chunks, missing, {"causal_posterior"})
    assert result.predictive_posterior is None

    filtered = np.asarray(result.causal_posterior, dtype=np.float64)
    aggregation = np.eye(N_STATES)[STATE_IND]
    expected = np.empty((N_TIME, N_STATES))
    expected[0] = model["initial"].astype(np.float64) @ aggregation
    for row in range(N_TIME - 1):
        joint = _joint(model, row if covariate else 0)
        expected[row + 1] = filtered[row] @ joint @ aggregation

    actual = result.predictive_state_probabilities
    assert actual.shape == (N_TIME, N_STATES)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, rtol=0, atol=PREDICTIVE_SUM_ATOL)


@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_results_do_not_depend_on_returning_the_predictive_posterior(
    model, covariate, n_chunks
):
    both = {"causal_posterior", "predictive_posterior"}
    kept = _decode(model, covariate, n_chunks, True, both)
    result = _decode(model, covariate, n_chunks, True, {"causal_posterior"})
    for name in (
        "acausal_posterior",
        "acausal_state_probabilities",
        "causal_posterior",
        "causal_state_probabilities",
        "predictive_state_probabilities",
        "marginal_log_likelihood",
    ):
        np.testing.assert_array_equal(getattr(result, name), getattr(kept, name))
