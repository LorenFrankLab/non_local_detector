"""A predict call's spike blocks, cut into passes of a bounded block count."""

import importlib

import jax
import numpy as np
import pytest

from non_local_detector.likelihoods.common import (
    common_mark_dtype,
    spike_block_passes,
    spike_blocks,
)
from tests.likelihoods.conftest import count_compilations

# Electrodes 0, 2 and 3 with 5, 40 and 9 spikes; electrode 1 is not fitted.
N_FEATURES = (2, 0, 3, 3)
N_SPIKES = {0: 5, 2: 40, 3: 9}
N_ROWS = 30


# The package exports the function under the module's name.
SPIKE_BLOCKS_MODULE = importlib.import_module(
    "non_local_detector.likelihoods.common.spike_blocks"
)


def _spikes():
    rng = np.random.default_rng(0)
    return [
        (
            electrode,
            rng.normal(size=(n, N_FEATURES[electrode])),
            rng.normal(size=n),
            np.sort(rng.integers(0, N_ROWS, n)),
        )
        for electrode, n in N_SPIKES.items()
    ]


def _real(blocks, per_spike):
    """Each block's electrode, and the real spikes' rows of every array, in order."""
    first_block = np.asarray(blocks.first_block)
    electrodes = (
        np.searchsorted(first_block, np.arange(first_block[-1]), side="right") - 1
    )
    is_spike = np.asarray(blocks.rows)[: first_block[-1]] < N_ROWS
    arrays = (blocks.marks, blocks.log_background, blocks.rows, *per_spike)
    return electrodes, [np.asarray(a)[: first_block[-1]][is_spike] for a in arrays]


def _assert_passes_hold(passes, whole):
    """The passes hold the one pass's spikes, in its order, each with its own
    electrode and per-spike arrays."""
    whole_electrodes, whole_arrays = _real(*whole)
    parts = [_real(*passed) for passed in passes]
    np.testing.assert_array_equal(
        np.concatenate([electrodes for electrodes, _ in parts]), whole_electrodes
    )
    for k, expected in enumerate(whole_arrays):
        np.testing.assert_array_equal(
            np.concatenate([arrays[k] for _, arrays in parts]), expected
        )


def test_a_call_that_fits_is_one_pass_as_spike_blocks(monkeypatch):
    """Blocks within the pass size give spike_blocks' one pass, its block
    count padded to a power of four."""
    monkeypatch.setattr(SPIKE_BLOCKS_MODULE, "PASS_SPIKES", 64)
    spikes = _spikes()
    positions = [np.arange(len(s[1]), dtype=float)[:, None] for s in spikes]
    (passed,) = spike_block_passes(
        spikes,
        N_ROWS,
        N_FEATURES,
        4,
        pad_with_last=False,
        per_spike=(positions,),
    )
    whole = spike_blocks(
        spikes, N_ROWS, N_FEATURES, 4, pad_with_last=False, per_spike=(positions,)
    )
    # 2 + 10 + 3 blocks, padded to 16.
    assert passed[0].marks.shape == (16, 4, 3)
    for a, b in zip((*passed[0], *passed[1]), (*whole[0], *whole[1]), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("pass_spikes", [4, 12, 16, 39])
def test_passes_hold_every_spike_once_in_order(pass_spikes, monkeypatch):
    """More blocks than a pass holds are cut, at block boundaries, into passes
    of one padded block count, the largest power of four within the pass
    size; together they hold the one pass's spikes, in its order, each with
    its own electrode and per-spike arrays."""
    monkeypatch.setattr(SPIKE_BLOCKS_MODULE, "PASS_SPIKES", pass_spikes)
    spikes = _spikes()
    positions = [np.arange(len(s[1]), dtype=float)[:, None] for s in spikes]
    spike_ids = [100.0 * e + np.arange(len(m)) for e, m, _, _ in spikes]
    passes = list(
        spike_block_passes(
            spikes,
            N_ROWS,
            N_FEATURES,
            4,
            pad_with_last=False,
            per_spike=(positions, spike_ids),
        )
    )
    pass_blocks = {4: 1, 12: 1, 16: 4, 39: 4}[pass_spikes]
    assert len(passes) == -(-15 // pass_blocks)
    assert all(blocks.marks.shape == (pass_blocks, 4, 3) for blocks, _ in passes)
    _assert_passes_hold(
        passes,
        spike_blocks(
            spikes,
            N_ROWS,
            N_FEATURES,
            4,
            pad_with_last=False,
            per_spike=(positions, spike_ids),
        ),
    )


@pytest.mark.parametrize("n_electrodes", [1, 3], ids=["one pass", "passes"])
@pytest.mark.parametrize("block_rows", [20, 40, 100])
def test_a_pass_holds_at_most_pass_spikes_rows(block_rows, n_electrodes, monkeypatch):
    """Blocks of more than a quarter of the pass size, or of more than all
    of it, are padded and capped within it: no pass holds more than
    ``PASS_SPIKES`` rows, and the passes still hold every spike once, in
    order."""
    monkeypatch.setattr(SPIKE_BLOCKS_MODULE, "PASS_SPIKES", 64)
    spikes = _spikes()[-n_electrodes:]
    passes = list(
        spike_block_passes(spikes, N_ROWS, N_FEATURES, block_rows, pad_with_last=False)
    )
    assert all(
        blocks.marks.shape[0] * blocks.marks.shape[1] <= 64 for blocks, _ in passes
    )
    _assert_passes_hold(
        passes,
        spike_blocks(spikes, N_ROWS, N_FEATURES, block_rows, pad_with_last=False),
    )


def test_device_marks_dtype_compiles_nothing():
    """The marks' common dtype is read from each array's dtype: ``jax.Array``
    marks of several shapes, integer ones as floats, compile nothing."""
    marks = [
        jax.device_put(np.zeros(shape, dtype))
        for shape, dtype in (
            ((3, 2), np.float32),
            ((5, 4), np.float32),
            ((0, 3), np.int32),
        )
    ]
    with count_compilations() as compiled:
        dtype = common_mark_dtype(marks)
    assert compiled == []
    assert dtype == np.float64
