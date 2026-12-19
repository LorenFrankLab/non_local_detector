"""The smoother divides by the predictions the filter conditioned on.

Every driver hands the smoother the filter's predicted rows and, for each
chunk, the prediction of the row after it; the public smoothers take the same
predictions as keywords.
"""

import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import checkpointed_inference, core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    row_slice_aware,
)
from tests._transition_statistics import (
    dense_block_operator,
    filter_and_smooth,
    filter_and_smooth_covariate,
)
from tests.conftest import FLOAT32_RELATIVE, FLOAT32_ROUNDING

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


def _driver_inputs(initial, log_likelihoods, **extra):
    """The in-memory drivers' inputs besides the transition, with ``extra``."""
    return {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": initial,
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "log_likelihoods": log_likelihoods,
        **extra,
    }


def _spy(monkeypatch, module, name, record):
    """Record ``record(arguments, result)`` for each call of ``module.name``.

    ``arguments`` maps each parameter name to the value the call bound to it.
    """
    kernel, seen = getattr(module, name), []
    signature = inspect.signature(kernel)

    def spy(*args, **kwargs):
        result = kernel(*args, **kwargs)
        seen.append(record(signature.bind(*args, **kwargs).arguments, result))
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
        lambda arguments, result: np.asarray(result[0][1]),
    )
    calls = _spy(
        monkeypatch,
        core,
        "_smoother" + suffix,
        lambda arguments, result: (
            np.asarray(arguments["ind"]),
            np.asarray(arguments["predicted_probs"]),
            np.asarray(arguments["predicted_probs_next"]),
        ),
    )
    common = _driver_inputs(
        initial, log_likelihoods, n_chunks=3, outputs={"predictive_posterior"}
    )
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
        lambda arguments, result: np.asarray(result[0][1]),
    )
    calls = _spy(
        monkeypatch,
        checkpointed_inference,
        "_backward_chunk",
        lambda arguments, result: tuple(
            np.asarray(arguments[name])
            for name in ("rows", "predicted", "next_predicted")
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
    outputs = (
        "acausal_posterior",
        "predictive_posterior",
        "predictive_state_probabilities",
    )

    def run(replay_cache_bytes):
        return checkpointed_forward_backward(
            np.arange(N_TIME + 1, dtype=float),
            initial,
            row_slice_aware(lambda **kwargs: log_likelihoods[kwargs["row_slice"]]),
            state_ind=STATE_IND,
            chunk_size=chunk_size,
            output_mode="spatial",
            checkpoint_dir=tmp_path,
            return_outputs=outputs,
            replay_cache_bytes=replay_cache_bytes,
            **transition,
        )

    result = run(cache)

    assert len(calls) == n_chunks
    # The forward pass's calls come first; its last carries the final
    # prediction.
    _assert_chunks_divide_by(
        calls,
        np.asarray(result.dataset.predictive_posterior),
        forward_carries[n_chunks - 1],
    )
    # The cached rows serve the predictive outputs too: the replay neither
    # runs the forward pass nor evaluates the likelihood again.
    passes = 1 if cache else 2
    assert len(forward_carries) == passes * n_chunks
    assert result.diagnostics["likelihood_evaluations"] == passes * n_chunks
    if cache:
        replayed = run(0)
        for name in outputs:
            np.testing.assert_array_equal(
                result.dataset[name], replayed.dataset[name], err_msg=name
            )


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_public_smoother_given_the_filter_predictions_matches_the_driver(covariate):
    initial, continuous, discrete, joint, log_likelihoods = _model()
    common = _driver_inputs(initial, log_likelihoods)
    if covariate:
        _, _, _, predicted, smoothed = filter_and_smooth_covariate(
            initial, discrete, continuous, STATE_IND, log_likelihoods
        )
        expected = chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=discrete,
            continuous_transition_matrix=continuous,
            **common,
        )
    else:
        _, _, _, predicted, smoothed = filter_and_smooth(
            initial, joint, log_likelihoods
        )
        expected = chunked_filter_smoother(transition_matrix=joint, **common)

    # Measured: within 6e-8 of the driver's rows.
    np.testing.assert_allclose(
        np.asarray(smoothed), np.asarray(expected.acausal_posterior), **FLOAT32_ROUNDING
    )
    np.testing.assert_allclose(
        np.asarray(predicted),
        np.asarray(expected.predictive_posterior),
        **FLOAT32_ROUNDING,
    )


def _public_smoother(covariate, discrete, continuous, joint):
    """``smoother(filtered, **keywords)``: one of the public smoothers."""
    if covariate:
        return lambda filtered, **keywords: core.smoother_covariate_dependent(
            discrete, continuous, STATE_IND, filtered, **keywords
        )
    return lambda filtered, **keywords: core.smoother(joint, filtered, **keywords)


def _filter_run(covariate):
    """The model's filter pass and the public smoother of its rows."""
    initial, continuous, discrete, joint, log_likelihoods = _model()
    if covariate:
        run = filter_and_smooth_covariate(
            initial, discrete, continuous, STATE_IND, log_likelihoods
        )
    else:
        run = filter_and_smooth(initial, joint, log_likelihoods)
    return run, _public_smoother(covariate, discrete, continuous, joint)


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_extreme_rows_after_the_recording_are_unread(covariate):
    """At the recording's end the rows after the last are unread: given an
    initial row whose ratio to the next prediction overflows, the posterior
    is the one with both omitted, bit for bit (the overflow must not start
    the scaled rerun of the scan)."""
    run, smooth = _filter_run(covariate)
    omitted = smooth(run.filtered, predicted_probs=run.predicted, n_time=N_TIME)
    extreme = smooth(
        run.filtered,
        predicted_probs=run.predicted,
        initial=run.filtered[-1] * np.float32(1e35),
        predicted_probs_next=np.full(N_BINS, 1e-10, np.float32),
        n_time=N_TIME,
    )
    np.testing.assert_array_equal(extreme, omitted)


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_nan_rows_after_the_recording_leave_the_posterior(covariate, jit):
    """NaN rows after the recording's last row (which the public smoothers'
    checks refuse, but not under jit) do not reach any smoothed row or pair
    statistic."""
    _, continuous, discrete, joint, _ = _model()
    run, smooth = _filter_run(covariate)
    nan_row = np.full(N_BINS, np.nan, np.float32)
    rows = {"ind": jnp.arange(N_TIME), "n_time": N_TIME}
    if jit:
        # Against the same compiled pass given the filter's rows after the last.
        jitted = jax.jit(
            lambda initial, predicted_next: smooth(
                run.filtered,
                predicted_probs=run.predicted,
                initial=initial,
                predicted_probs_next=predicted_next,
                **rows,
            )
        )
        smoothed = jitted(nan_row, nan_row)
        assert np.all(np.isfinite(smoothed))
        np.testing.assert_array_equal(
            smoothed, jitted(run.smoothed[-1], run.predicted_next)
        )
        return
    # Eager: the scan below the public checks, against the same scan with
    # the rows after the last omitted.
    if covariate:

        def scan(**keywords):
            return core._smoother_covariate_dependent_impl(
                discrete,
                continuous,
                STATE_IND,
                run.filtered,
                predicted_probs=run.predicted,
                pair_statistics=True,
                **keywords,
            )

    else:

        def scan(**keywords):
            return (
                core._smoother_impl(
                    joint, run.filtered, predicted_probs=run.predicted, **keywords
                ),
            )

    given = scan(initial=nan_row, predicted_probs_next=nan_row, **rows)
    for actual, expected in zip(given, scan(), strict=True):
        assert np.all(np.isfinite(actual))
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_gradient_of_a_one_row_recording_is_finite(covariate):
    """The unread rows after the recording's last row carry no gradient.

    One row with a uniform likelihood is its own smoothed row, the prior
    normalized, whose gradient with respect to the prior is analytic. A
    prior bin of 1e-20 squares to a zero denominator in the derivative of
    the ratio to the next prediction, which must not be taken.
    """
    _, continuous, discrete, joint, _ = _model()
    smooth = _public_smoother(covariate, discrete[:1], continuous, joint)

    def smoothed_first_bin(prior):
        # One row, uniform likelihood: the filtered row is the prior
        # normalized, conditioned on the prior as its prediction.
        filtered = (prior / prior.sum())[None]
        return smooth(filtered, predicted_probs=prior[None])[0, 0]

    prior = jnp.asarray(np.r_[1e-20, np.ones(N_BINS - 1)], jnp.float32)
    gradient = np.asarray(jax.grad(smoothed_first_bin)(prior))
    # d(p_0 / sum(p)) / dp = (sum(p) [j == 0] - p_0) / sum(p)**2
    total = np.float64(N_BINS - 1) + 1e-20
    expected = (np.eye(N_BINS)[0] * total - 1e-20) / total**2
    assert np.all(np.isfinite(gradient)), gradient
    # The other bins' derivatives are near -4e-22: compare them relatively.
    np.testing.assert_allclose(gradient, expected, **FLOAT32_RELATIVE)
