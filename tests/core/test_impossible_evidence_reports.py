"""What the drivers report when evidence and predictions exclude each other.

A row whose likelihood is nonzero only where the prediction has no mass is
skipped with a warning.
"""

import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    filter,
    filter_covariate_dependent,
    row_slice_aware,
)

INF = np.inf
N_BINS = 3
STATE_IND = np.zeros(N_BINS, dtype=int)
INITIAL = np.full(N_BINS, 1 / N_BINS)


def _dense(transition, log_likelihoods, chunk_size, **kwargs):
    n_time = len(log_likelihoods)
    return chunked_filter_smoother(
        time_edges=np.arange(n_time + 1.0),
        state_ind=STATE_IND,
        initial_distribution=INITIAL,
        transition_matrix=transition,
        log_likelihood_func=lambda **_: log_likelihoods,
        log_likelihood_args=(),
        n_chunks=-(-n_time // chunk_size),
        **kwargs,
    )


def _dense_covariate(transition, log_likelihoods, chunk_size):
    n_time = len(log_likelihoods)
    return chunked_filter_smoother_covariate_dependent(
        time_edges=np.arange(n_time + 1.0),
        state_ind=STATE_IND,
        initial_distribution=INITIAL,
        discrete_transition_matrix=np.ones((n_time, 1, 1)),
        continuous_transition_matrix=transition,
        log_likelihood_func=lambda **_: log_likelihoods,
        log_likelihood_args=(),
        n_chunks=-(-n_time // chunk_size),
    )


def _checkpointed(transition, log_likelihoods, chunk_size, **kwargs):
    return checkpointed_forward_backward(
        np.arange(len(log_likelihoods) + 1.0),
        INITIAL,
        row_slice_aware(lambda *, row_slice, **_: log_likelihoods[row_slice]),
        state_ind=STATE_IND,
        transition_matrix=transition,
        chunk_size=chunk_size,
        **kwargs,
    )


def _checkpointed_cached(transition, log_likelihoods, chunk_size):
    return _checkpointed(
        transition, log_likelihoods, chunk_size, replay_cache_bytes=2**20
    )


def _checkpointed_reference(transition, log_likelihoods, chunk_size):
    return _checkpointed(
        transition, log_likelihoods, chunk_size, evidence_accumulation="reference"
    )


DRIVERS = {
    "dense": _dense,
    "dense_covariate": _dense_covariate,
    "checkpointed": _checkpointed,
    "checkpointed_cached": _checkpointed_cached,
    "checkpointed_reference": _checkpointed_reference,
}


def _mismatch_inputs():
    """Row 1 pins bin 0, rows 2 and 3 exclude it, and row 4 excludes all."""
    log_likelihoods = np.zeros((6, N_BINS))
    log_likelihoods[1, 1:] = -INF
    log_likelihoods[2:4, 0] = -INF
    log_likelihoods[4] = -INF
    return np.eye(N_BINS), log_likelihoods


def _filter(transition, log_likelihoods, _):
    return filter(INITIAL, transition, log_likelihoods)


def _filter_covariate(transition, log_likelihoods, _):
    return filter_covariate_dependent(
        INITIAL,
        np.ones((len(log_likelihoods), 1, 1)),
        transition,
        STATE_IND,
        log_likelihoods,
    )


PASSES = {**DRIVERS, "filter": _filter, "filter_covariate": _filter_covariate}


@pytest.mark.parametrize("run", PASSES.values(), ids=PASSES)
def test_skipped_rows_are_counted_beside_all_impossible_ones(run, caplog):
    """An all ``-inf`` row does not hide the rows that contradict the prediction."""
    transition, log_likelihoods = _mismatch_inputs()
    with caplog.at_level(logging.WARNING, logger=core.logger.name):
        run(transition, log_likelihoods, 2)
    messages = [record.getMessage() for record in caplog.records]
    (impossible,) = [m for m in messages if "all-impossible" in m]
    (mismatch,) = [m for m in messages if "support mismatch" in m]
    assert "1/6 time step(s)" in impossible
    assert "2/6 time step(s)" in mismatch


def test_filter_differentiates_in_the_transition_alone():
    """The host-side report is skipped when any input is traced."""
    log_likelihoods = jnp.asarray(np.random.default_rng(0).normal(size=(5, N_BINS)))
    transition = jnp.full((N_BINS, N_BINS), 1 / N_BINS)

    def evidence(run):
        return lambda t: run(jnp.asarray(INITIAL), t, log_likelihoods)[0][0]

    np.testing.assert_array_equal(
        jax.grad(evidence(filter))(transition),
        jax.grad(evidence(core._filter_jit))(transition),
    )
