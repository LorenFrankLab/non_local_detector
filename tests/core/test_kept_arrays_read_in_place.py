"""A single chunk reads the arrays the caller keeps instead of copying them."""

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
)

N_TIME, STATE_IND = 43, np.array([0, 0, 0, 1, 1, 2])
N_BINS, N_STATES = STATE_IND.size, 3


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    continuous = rng.random((N_BINS, N_BINS)).astype(np.float32)
    continuous /= continuous.sum(axis=1, keepdims=True)
    discrete = rng.random((N_TIME, N_STATES, N_STATES)).astype(np.float32)
    discrete /= discrete.sum(axis=2, keepdims=True)
    is_missing = np.zeros(N_TIME, dtype=bool)
    is_missing[10:14] = True
    return {
        "continuous": continuous,
        "discrete": discrete,
        "log_likelihoods": rng.normal(size=(N_TIME, N_BINS)).astype(np.float32),
        "initial": np.full(N_BINS, 1.0 / N_BINS, np.float32),
        "is_missing": is_missing,
    }


def _decode(model, covariate, log_likelihoods, n_chunks=1, missing=False, **kwargs):
    common = {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": model["initial"],
        "log_likelihood_func": None,
        "log_likelihood_args": (),
        "n_chunks": n_chunks,
        "log_likelihoods": log_likelihoods,
        "is_missing": model["is_missing"] if missing else None,
        **kwargs,
    }
    if covariate:
        return chunked_filter_smoother_covariate_dependent(
            discrete_transition_matrix=model["discrete"],
            continuous_transition_matrix=model["continuous"],
            **common,
        )
    transition = (
        model["continuous"] * model["discrete"][0][np.ix_(STATE_IND, STATE_IND)]
    )
    return chunked_filter_smoother(transition_matrix=transition, **common)


def _spy(monkeypatch, name, argument):
    """Record ``argument`` of every call of the kernel ``core.<name>``."""
    kernel, seen = getattr(core, name), []

    def spy(**kwargs):
        seen.append(kwargs[argument])
        return kernel(**kwargs)

    monkeypatch.setattr(core, name, spy)
    return seen


def _filter_kernels(covariate):
    """Names of the non-donating and donating filter kernels."""
    if covariate:
        return "_filter_covariate_dependent_jit", "_filter_covariate_dependent_internal"
    return "_filter_jit", "_filter_internal"


def _assert_same_results(result, expected):
    for name in (
        "acausal_posterior",
        "acausal_state_probabilities",
        "causal_posterior",
        "causal_state_probabilities",
        "predictive_posterior",
        "predictive_state_probabilities",
        "marginal_log_likelihood",
        "transition_responses",
    ):
        np.testing.assert_array_equal(
            np.asarray(getattr(result, name)), np.asarray(getattr(expected, name))
        )


@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_single_chunk_filters_the_given_log_likelihoods_in_place(
    model, covariate, monkeypatch
):
    """No row copy is made to donate: the non-donating filter reads the array."""
    expected = _decode(model, covariate, model["log_likelihoods"])
    kept = jnp.asarray(model["log_likelihoods"])
    reading, donating = _filter_kernels(covariate)
    read = _spy(monkeypatch, reading, "log_likelihoods")
    donated = _spy(monkeypatch, donating, "log_likelihoods")

    result = _decode(model, covariate, kept)

    assert len(read) == 1
    assert read[0] is kept
    assert donated == []
    assert not kept.is_deleted()
    np.testing.assert_array_equal(np.asarray(kept), model["log_likelihoods"])
    assert result.log_likelihoods is kept
    _assert_same_results(result, expected)


@pytest.mark.parametrize(("n_chunks", "missing"), [(1, True), (3, False), (3, True)])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_fresh_rows_are_donated_and_the_given_array_survives(
    model, covariate, n_chunks, missing, monkeypatch
):
    """Rows copied out of the kept array (chunks, missing bins) are single-use."""
    expected = _decode(
        model, covariate, model["log_likelihoods"], n_chunks=n_chunks, missing=missing
    )
    kept = jnp.asarray(model["log_likelihoods"])
    reading, donating = _filter_kernels(covariate)
    read = _spy(monkeypatch, reading, "log_likelihoods")
    donated = _spy(monkeypatch, donating, "log_likelihoods")

    result = _decode(model, covariate, kept, n_chunks=n_chunks, missing=missing)

    assert read == []
    assert len(donated) == n_chunks
    assert all(rows is not kept for rows in donated)
    assert not kept.is_deleted()
    np.testing.assert_array_equal(np.asarray(kept), model["log_likelihoods"])
    _assert_same_results(result, expected)


def _smoother_kernels(covariate):
    """Names of the non-donating and donating smoother kernels."""
    if covariate:
        return (
            "_smoother_covariate_dependent_jit",
            "_smoother_covariate_dependent_internal",
        )
    return "_smoother_jit", "_smoother_internal"


@pytest.mark.parametrize(
    ("covariate", "kwargs"),
    [(False, {}), (True, {}), (True, {"transition_responses": True})],
    ids=["stationary", "covariate", "covariate-transition-responses"],
)
def test_single_chunk_smooths_the_kept_causal_posterior_in_place(
    model, covariate, kwargs, monkeypatch
):
    """No row copy is made to donate: the non-donating smoother reads the array."""
    expected = _decode(model, covariate, model["log_likelihoods"], **kwargs)
    reading, donating = _smoother_kernels(covariate)
    read = _spy(monkeypatch, reading, "filtered_probs")
    donated = _spy(monkeypatch, donating, "filtered_probs")

    result = _decode(
        model, covariate, model["log_likelihoods"], host_outputs=False, **kwargs
    )

    assert len(read) == 1
    assert read[0] is result.causal_posterior
    assert donated == []
    assert not result.causal_posterior.is_deleted()
    _assert_same_results(result, expected)


@pytest.mark.parametrize(
    ("n_chunks", "outputs"),
    [(1, set()), (3, {"causal_posterior"}), (3, set())],
    ids=["one-chunk-unkept", "three-chunks-kept", "three-chunks-unkept"],
)
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_single_use_filtered_rows_are_donated(
    model, covariate, n_chunks, outputs, monkeypatch
):
    """Unkept chunks, and row copies of a kept causal posterior, are consumed."""
    expected = _decode(
        model, covariate, model["log_likelihoods"], n_chunks=n_chunks, outputs=outputs
    )
    reading, donating = _smoother_kernels(covariate)
    read = _spy(monkeypatch, reading, "filtered_probs")
    donated = _spy(monkeypatch, donating, "filtered_probs")

    result = _decode(
        model,
        covariate,
        model["log_likelihoods"],
        n_chunks=n_chunks,
        outputs=outputs,
        host_outputs=False,
    )

    assert read == []
    assert len(donated) == n_chunks
    if result.causal_posterior is not None:
        assert all(rows is not result.causal_posterior for rows in donated)
        assert not result.causal_posterior.is_deleted()
    _assert_same_results(result, expected)
