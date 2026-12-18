"""A single chunk reads the arrays the caller keeps instead of copying them."""

import gc

import jax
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


def _filter_kernel(covariate):
    return "_filter_covariate_dependent_jit" if covariate else "_filter_jit"


def _smoother_kernel(covariate):
    return "_smoother_covariate_dependent_jit" if covariate else "_smoother_jit"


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
    """No copy of the rows is made: the filter reads the caller's array."""
    expected = _decode(model, covariate, model["log_likelihoods"])
    kept = jnp.asarray(model["log_likelihoods"])
    read = _spy(monkeypatch, _filter_kernel(covariate), "log_likelihoods")

    result = _decode(model, covariate, kept)

    assert len(read) == 1
    assert read[0] is kept
    np.testing.assert_array_equal(np.asarray(kept), model["log_likelihoods"])
    assert result.log_likelihoods is kept
    _assert_same_results(result, expected)


@pytest.mark.parametrize(("n_chunks", "missing"), [(1, True), (3, False), (3, True)])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_chunked_or_masked_rows_leave_the_given_array_intact(
    model, covariate, n_chunks, missing, monkeypatch
):
    """Chunks and missing bins filter their own rows, not the caller's array."""
    expected = _decode(
        model, covariate, model["log_likelihoods"], n_chunks=n_chunks, missing=missing
    )
    kept = jnp.asarray(model["log_likelihoods"])
    read = _spy(monkeypatch, _filter_kernel(covariate), "log_likelihoods")

    result = _decode(model, covariate, kept, n_chunks=n_chunks, missing=missing)

    assert len(read) == n_chunks
    assert all(rows is not kept for rows in read)
    np.testing.assert_array_equal(np.asarray(kept), model["log_likelihoods"])
    _assert_same_results(result, expected)


@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_device_arrays_from_the_caller_survive_a_decode(model, covariate, n_chunks):
    """Neither a callback's device rows nor a device initial distribution is consumed."""
    expected = _decode(model, covariate, model["log_likelihoods"], n_chunks=n_chunks)
    rows = jnp.asarray(model["log_likelihoods"])
    initial = jnp.asarray(model["initial"])

    @core.row_slice_aware
    def callback(*, time_edges, is_missing=None, row_slice=None):
        # With one chunk the slice is the whole array: the caller's own object.
        return rows if n_chunks == 1 else rows[row_slice]

    result = _decode(
        model,
        covariate,
        None,
        n_chunks=n_chunks,
        log_likelihood_func=callback,
        initial_distribution=initial,
        cache_log_likelihoods=False,
    )

    assert not rows.is_deleted()
    assert not initial.is_deleted()
    np.testing.assert_array_equal(np.asarray(rows), model["log_likelihoods"])
    np.testing.assert_array_equal(np.asarray(initial), model["initial"])
    for name in ("acausal_posterior", "causal_state_probabilities"):
        np.testing.assert_array_equal(
            np.asarray(getattr(result, name)), np.asarray(getattr(expected, name))
        )


@pytest.mark.parametrize(
    ("covariate", "kwargs"),
    [(False, {}), (True, {}), (True, {"transition_responses": True})],
    ids=["stationary", "covariate", "covariate-transition-responses"],
)
def test_single_chunk_smooths_the_kept_causal_posterior_in_place(
    model, covariate, kwargs, monkeypatch
):
    """No copy of the rows is made: the smoother reads the returned array."""
    expected = _decode(model, covariate, model["log_likelihoods"], **kwargs)
    read = _spy(monkeypatch, _smoother_kernel(covariate), "filtered_probs")

    result = _decode(
        model, covariate, model["log_likelihoods"], host_outputs=False, **kwargs
    )

    assert len(read) == 1
    assert read[0] is result.causal_posterior
    _assert_same_results(result, expected)


@pytest.mark.parametrize(
    ("n_chunks", "outputs"),
    [(1, set()), (3, {"causal_posterior"}), (3, set())],
    ids=["one-chunk-unkept", "three-chunks-kept", "three-chunks-unkept"],
)
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_chunked_or_unkept_filtered_rows_give_the_same_results(
    model, covariate, n_chunks, outputs, monkeypatch
):
    """Unkept chunks, and chunks of a kept causal posterior, smooth their own rows."""
    expected = _decode(
        model, covariate, model["log_likelihoods"], n_chunks=n_chunks, outputs=outputs
    )
    read = _spy(monkeypatch, _smoother_kernel(covariate), "filtered_probs")

    result = _decode(
        model,
        covariate,
        model["log_likelihoods"],
        n_chunks=n_chunks,
        outputs=outputs,
        host_outputs=False,
    )

    assert len(read) == n_chunks
    if result.causal_posterior is not None:
        assert all(rows is not result.causal_posterior for rows in read)
    _assert_same_results(result, expected)


@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("covariate", [False, True], ids=["stationary", "covariate"])
def test_device_copy_of_host_log_likelihoods_is_released_before_smoothing(
    model, covariate, n_chunks, monkeypatch
):
    """Given as host rows, the device log likelihoods are the driver's alone.

    They are not read after the filter, so the backward pass holds no
    (n_time, n_state_bins) array but the filtered and predicted rows of the
    chunk it smooths.
    """

    def n_posterior_sized():
        gc.collect()
        return sum(
            array.shape == (N_TIME, N_BINS)
            for array in jax.live_arrays()
            if not array.is_deleted()
        )

    kernel, held = getattr(core, _smoother_kernel(covariate)), []

    def counting(**kwargs):
        held.append(n_posterior_sized() - before)
        return kernel(**kwargs)

    monkeypatch.setattr(core, _smoother_kernel(covariate), counting)
    before = n_posterior_sized()

    _decode(
        model, covariate, model["log_likelihoods"], n_chunks=n_chunks, outputs=set()
    )

    # One chunk smooths all the filtered and predicted rows; three smooth a
    # third each.
    assert held == [2 if n_chunks == 1 else 0] * n_chunks
