"""The smoother divides by the predictions the filter conditioned on.

Every driver hands the smoother the filter's predicted rows and, for each
chunk, the prediction of the row after it; the public smoothers take the same
predictions as keywords.
"""

import numpy as np
import pytest

from non_local_detector import checkpointed_inference, core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    filter,
    filter_covariate_dependent,
    row_slice_aware,
    smoother,
    smoother_covariate_dependent,
)
from tests._transition_statistics import dense_block_operator

N_TIME = 23
STATE_IND = np.array([0, 0, 0, 1, 1, 1])
N_BINS = STATE_IND.size


def _model():
    """A stationary and a covariate-dependent model over two states.

    Returns
    -------
    initial : np.ndarray, shape (n_bins,)
    continuous : np.ndarray, shape (n_bins, n_bins)
        Rows summing to 1 within each discrete state's bins.
    discrete : np.ndarray, shape (n_time, n_states, n_states)
    joint : np.ndarray, shape (n_bins, n_bins)
        ``continuous`` times the first row's discrete transition.
    log_likelihoods : np.ndarray, shape (n_time, n_bins)
    """
    rng = np.random.default_rng(12)
    continuous = rng.uniform(0.1, 1, (N_BINS, N_BINS)).astype(np.float32)
    for state in (0, 1):
        columns = np.equal(STATE_IND, state)
        continuous[:, columns] /= continuous[:, columns].sum(axis=1, keepdims=True)
    discrete = rng.uniform(0.1, 1, (N_TIME, 2, 2)).astype(np.float32)
    discrete /= discrete.sum(axis=2, keepdims=True)
    joint = continuous * discrete[0][STATE_IND][:, STATE_IND]
    initial = np.full(N_BINS, 1 / N_BINS, np.float32)
    log_likelihoods = rng.normal(size=(N_TIME, N_BINS)).astype(np.float32)
    return initial, continuous, discrete, joint, log_likelihoods


def _spy(monkeypatch, module, name, record):
    """Record ``record(args, kwargs, result)`` for each call of ``module.name``."""
    kernel, seen = getattr(module, name), []

    def spy(*args, **kwargs):
        result = kernel(*args, **kwargs)
        seen.append(record(args, kwargs, result))
        return result

    monkeypatch.setattr(module, name, spy)
    return seen


def _assert_chunks_divide_by(calls, predictive, final_prediction):
    """Each chunk's predictions are the filter's: its own predicted rows, and
    the next chunk's first one (the filter's final prediction for the last)."""
    assert len(calls) > 1
    for rows, predicted, predicted_next in calls:
        np.testing.assert_array_equal(predicted, predictive[rows])
        following = rows[-1] + 1
        np.testing.assert_array_equal(
            predicted_next,
            predictive[following] if following < N_TIME else final_prediction,
        )


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_chunked_drivers_smooth_with_the_filter_predictions(monkeypatch, covariate):
    initial, continuous, discrete, joint, log_likelihoods = _model()
    suffix = "_covariate_dependent_jit" if covariate else "_jit"
    filter_carries = _spy(
        monkeypatch,
        core,
        "_filter" + suffix,
        lambda args, kwargs, result: np.asarray(result[0][1]),
    )
    calls = _spy(
        monkeypatch,
        core,
        "_smoother" + suffix,
        lambda args, kwargs, result: (
            np.asarray(kwargs["ind"]),
            np.asarray(kwargs["predicted_probs"]),
            np.asarray(kwargs["predicted_probs_next"]),
        ),
    )
    common = {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": initial,
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "n_chunks": 3,
        "log_likelihoods": log_likelihoods,
        "outputs": {"predictive_posterior"},
    }
    if covariate:
        result = chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=discrete,
            continuous_transition_matrix=continuous,
            **common,
        )
    else:
        result = chunked_filter_smoother(transition_matrix=joint, **common)

    _assert_chunks_divide_by(
        calls, np.asarray(result.predictive_posterior), filter_carries[-1]
    )


@pytest.mark.parametrize("cache", [0, 2**30], ids=["replayed", "cached-rows"])
@pytest.mark.parametrize("operator", ["dense", "block"])
def test_checkpointed_driver_smooths_with_the_filter_predictions(
    monkeypatch, tmp_path, operator, cache
):
    initial, continuous, discrete, joint, log_likelihoods = _model()
    chunk_size = 8
    n_chunks = -(-N_TIME // chunk_size)
    forward_carries = _spy(
        monkeypatch,
        checkpointed_inference,
        "_forward_chunk",
        lambda args, kwargs, result: np.asarray(result[0][1]),
    )
    calls = _spy(
        monkeypatch,
        checkpointed_inference,
        "_backward_chunk",
        lambda args, kwargs, result: tuple(
            np.asarray(args[index]) for index in (6, 1, 5)
        ),
    )
    transition = (
        {"transition_matrix": joint}
        if operator == "dense"
        else {
            "transition_operator": dense_block_operator(
                continuous, STATE_IND
            ).bind_discrete(discrete[0])
        }
    )
    result = checkpointed_forward_backward(
        np.arange(N_TIME + 1, dtype=float),
        initial,
        row_slice_aware(lambda **kwargs: log_likelihoods[kwargs["row_slice"]]),
        state_ind=STATE_IND,
        chunk_size=chunk_size,
        output_mode="spatial",
        checkpoint_dir=tmp_path,
        return_outputs=("acausal_posterior", "predictive_posterior"),
        replay_cache_bytes=cache,
        **transition,
    )

    assert len(calls) == n_chunks
    # The forward pass's calls come first; its last carries the final
    # prediction.
    _assert_chunks_divide_by(
        calls,
        np.asarray(result.dataset.predictive_posterior),
        forward_carries[n_chunks - 1],
    )


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_public_smoother_given_the_filter_predictions_matches_the_driver(covariate):
    initial, continuous, discrete, joint, log_likelihoods = _model()
    common = {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": initial,
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "log_likelihoods": log_likelihoods,
    }
    if covariate:
        (_, predicted_next), (filtered, predicted) = filter_covariate_dependent(
            initial, discrete, continuous, STATE_IND, log_likelihoods
        )
        smoothed = smoother_covariate_dependent(
            discrete,
            continuous,
            STATE_IND,
            filtered,
            predicted_probs=predicted,
            predicted_probs_next=predicted_next,
        )
        expected = chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=discrete,
            continuous_transition_matrix=continuous,
            **common,
        )
    else:
        (_, predicted_next), (filtered, predicted) = filter(
            initial, joint, log_likelihoods
        )
        smoothed = smoother(
            joint,
            filtered,
            predicted_probs=predicted,
            predicted_probs_next=predicted_next,
        )
        expected = chunked_filter_smoother(transition_matrix=joint, **common)

    # Measured: within 6e-8 of the driver's rows.
    np.testing.assert_allclose(
        np.asarray(smoothed), np.asarray(expected.acausal_posterior), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(predicted),
        np.asarray(expected.predictive_posterior),
        rtol=0,
        atol=1e-6,
    )
