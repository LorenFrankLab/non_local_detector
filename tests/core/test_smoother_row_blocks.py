"""The smoother predicts a block of rows at a time where an operator allows it.

Row counts on both sides of the block size, against the float64 NumPy smoother
of ``test_smoother_reference``, which predicts one row per step.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.transition_operators import BlockTransitionOperator, DenseBlock
from tests.core.test_smoother_reference import (
    N_BINS,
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


@pytest.fixture
def block_scans(monkeypatch):
    """Calls of the block scan made while a smoother is traced."""
    calls = []
    scan_row_blocks = core._scan_row_blocks

    def counted(*args, **kwargs):
        calls.append(1)
        return scan_row_blocks(*args, **kwargs)

    monkeypatch.setattr(core, "_scan_row_blocks", counted)
    return calls


@pytest.mark.parametrize(
    ("backend", "limit", "in_blocks"),
    [("cpu", N_BINS, False), ("gpu", N_BINS, True), ("gpu", N_BINS - 1, False)],
    ids=["cpu", "gpu-at-the-limit", "gpu-past-the-limit"],
)
@pytest.mark.parametrize("n_rows", ROW_COUNTS, ids=lambda n: f"{n}-rows")
def test_dense_stationary_smoother_predicts_blocks_by_device_and_size(
    n_rows, backend, limit, in_blocks, monkeypatch, block_scans
):
    """Blocks on an accelerator up to the size limit, and nowhere else."""
    monkeypatch.setattr(jax, "default_backend", lambda: backend)
    monkeypatch.setattr(core, "_DENSE_BLOCK_MAX_STATE_BINS", limit)
    continuous, discrete, filtered = _model(n_rows)
    stationary = np.repeat(discrete[:1], n_rows, axis=0)
    joint = continuous * stationary[0][STATE_IND][:, STATE_IND]
    expected, _ = _reference(continuous, stationary, filtered)

    # Traced here, so that the smoother takes the patched device and limit.
    smoothed = jax.jit(lambda *args: core._smoother_impl(*args))(
        jnp.asarray(joint, jnp.float32), filtered
    )

    assert bool(block_scans) == in_blocks
    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=2e-6)


@pytest.mark.parametrize("n_rows", [8, BLOCK - 1, BLOCK, BLOCK + 1])
def test_float32_filtered_rows_smooth_with_a_float64_transition(n_rows, x64):
    """The smoothed rows take the promoted dtype at any row count."""
    continuous, discrete, filtered = _model(n_rows)
    assert filtered.dtype == np.float32
    stationary = np.repeat(discrete[:1], n_rows, axis=0)
    joint = continuous * stationary[0][STATE_IND][:, STATE_IND]
    expected, _ = _reference(continuous, stationary, filtered)
    expected_covariate, _ = _reference(continuous, discrete, filtered)
    # The float32 rows sum to one within 1e-7, and the smoother normalizes
    # the last one in float64.
    expected[-1] /= expected[-1].sum()
    expected_covariate[-1] /= expected_covariate[-1].sum()

    smoothed = core.smoother(jnp.asarray(joint), jnp.asarray(filtered))
    covariate = core.smoother_covariate_dependent(
        jnp.asarray(discrete),
        jnp.asarray(continuous),
        jnp.asarray(STATE_IND),
        jnp.asarray(filtered),
    )

    assert smoothed.dtype == covariate.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(smoothed), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(covariate), expected_covariate, rtol=0, atol=1e-12
    )
