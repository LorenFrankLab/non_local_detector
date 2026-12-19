"""A predict call's spike blocks, cut into passes of a bounded block count."""

import numpy as np
import pytest

from non_local_detector.likelihoods.common import (
    spike_block_passes,
    spike_blocks,
)

# Electrodes 0, 2 and 3 with 5, 40 and 9 spikes; electrode 1 is not fitted.
N_FEATURES = (2, 0, 3, 3)
N_SPIKES = {0: 5, 2: 40, 3: 9}
N_ROWS = 30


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


def test_a_call_that_fits_is_one_pass_as_spike_blocks():
    """Blocks within the pass size give spike_blocks' one pass, its block
    count padded to a power of four."""
    spikes = _spikes()
    positions = [np.arange(len(s[1]), dtype=float)[:, None] for s in spikes]
    (passed,) = spike_block_passes(
        spikes,
        N_ROWS,
        N_FEATURES,
        4,
        pad_with_last=False,
        per_spike=(positions,),
        pass_spikes=64,
    )
    whole = spike_blocks(
        spikes, N_ROWS, N_FEATURES, 4, pad_with_last=False, per_spike=(positions,)
    )
    # 2 + 10 + 3 blocks, padded to 16.
    assert passed[0].marks.shape == (16, 4, 3)
    for a, b in zip((*passed[0], *passed[1]), (*whole[0], *whole[1]), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("pass_spikes", [4, 12, 16, 39])
def test_passes_hold_every_spike_once_in_order(pass_spikes):
    """More blocks than a pass holds are cut, at block boundaries, into passes
    of one padded block count, the largest power of four within the pass
    size; together they hold the one pass's spikes, in its order, each with
    its own electrode, per-spike arrays and per-spike functions."""
    spikes = _spikes()
    positions = [np.arange(len(s[1]), dtype=float)[:, None] for s in spikes]
    requested = []

    def spike_ids(electrode, start, stop):
        requested.append((electrode, start, stop))
        return 100.0 * electrode + np.arange(start, stop)

    passes = list(
        spike_block_passes(
            spikes,
            N_ROWS,
            N_FEATURES,
            4,
            pad_with_last=False,
            per_spike=(positions, spike_ids),
            pass_spikes=pass_spikes,
        )
    )
    pass_blocks = {4: 1, 12: 1, 16: 4, 39: 4}[pass_spikes]
    assert len(passes) == -(-15 // pass_blocks)
    assert all(blocks.marks.shape == (pass_blocks, 4, 3) for blocks, _ in passes)
    whole = spike_blocks(
        spikes,
        N_ROWS,
        N_FEATURES,
        4,
        pad_with_last=False,
        per_spike=(
            positions,
            [100.0 * e + np.arange(len(m)) for e, m, _, _ in spikes],
        ),
    )
    whole_electrodes, whole_arrays = _real(*whole)
    parts = [_real(*passed) for passed in passes]
    np.testing.assert_array_equal(
        np.concatenate([electrodes for electrodes, _ in parts]), whole_electrodes
    )
    for k, expected in enumerate(whole_arrays):
        np.testing.assert_array_equal(
            np.concatenate([arrays[k] for _, arrays in parts]), expected
        )
    # Each spike's function rows are requested once, by the pass holding them.
    assert sorted(
        (e, i) for e, start, stop in requested for i in range(start, stop)
    ) == sorted((e, i) for e, n in N_SPIKES.items() for i in range(n))
