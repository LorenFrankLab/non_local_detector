"""Every electrode's decoding spikes cut into blocks of one shape, on the host.

A batched electrode pass reduces all electrodes' spikes in one compiled
function: each electrode's spikes are padded to whole blocks of
``block_rows``, the blocks are stacked, and their number is padded to a power
of four, so row chunks with different spike counts share few compiled passes.
"""

from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common.padding import padded_block_count


def pad_with_last_row(array: ArrayLike, n_rows: int) -> np.ndarray:
    """Repeat the last row on the host to reach ``n_rows`` (keeps block maxima)."""
    array = np.asarray(array)
    return np.concatenate([array, np.repeat(array[-1:], n_rows - len(array), axis=0)])


class SpikeBlocks(NamedTuple):
    """Every electrode's decoding spikes, cut into blocks of one electrode each.

    Attributes
    ----------
    marks : jax.Array, shape (n_blocks, block_rows, n_features)
        Zero on padded features.
    log_background : jax.Array, shape (n_blocks, block_rows)
    rows : jax.Array, shape (n_blocks, block_rows)
        Local row of each spike; ``n_rows`` on padding rows, which the row
        sums drop.
    first_block : jax.Array of int32, shape (n_electrodes + 1,)
        Electrode ``e``'s blocks are ``first_block[e]`` to
        ``first_block[e + 1]``; the padding blocks after the last are never
        reduced.
    """

    marks: jax.Array
    log_background: jax.Array
    rows: jax.Array
    first_block: jax.Array


def shared_block_rows(
    n_spikes: Sequence[int],
    spike_costs: Sequence[int],
    block_size: int,
    row_limit: int,
) -> int:
    """Spikes per block of a batched pass, shared by every electrode.

    Each electrode's spikes are padded to whole blocks, and each padded
    spike costs its electrode's ``spike_costs``. The rows are the largest of
    16, 64, 256, ... (powers of four) below ``min(block_size, row_limit)``,
    or that cap itself, that adds at most a quarter to the cost of the pass;
    the smallest of them when none does. The choice depends on the chunk
    alone, not on the chunks decoded before it.

    Parameters
    ----------
    n_spikes : sequence of int
        Each electrode's spike count, at least one each.
    spike_costs : sequence of int
        Each electrode's cost per spike: its encoding tiles for a KDE, 1
        where every electrode's spikes cost the same.
    block_size : int
        The requested spikes per block.
    row_limit : int
        The most rows whose buffers fit the pass's budget.

    Returns
    -------
    rows : int
    """
    # NumPy integers, which the settings' validation accepts, lack bit_length.
    cap = max(1, min(int(block_size), int(row_limit)))
    sizes = [
        size for size in (16 << 2 * k for k in range(cap.bit_length())) if size < cap
    ]
    cost = sum(n * c for n, c in zip(n_spikes, spike_costs, strict=True))
    meeting = [
        size
        for size in (*sizes, cap)
        if 4
        * sum(
            -(-n // size) * size * c for n, c in zip(n_spikes, spike_costs, strict=True)
        )
        <= 5 * cost
    ]
    return max(meeting or [(sizes or [cap])[0]])


def spike_blocks(
    spikes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    n_rows: int,
    n_features: Sequence[int],
    block_rows: int,
    *,
    pad_with_last: bool,
    per_spike: Sequence[Sequence[np.ndarray]] = (),
) -> tuple[SpikeBlocks, tuple[np.ndarray, ...]]:
    """Cut every electrode's spikes into blocks of ``block_rows``, on the host.

    Parameters
    ----------
    spikes : sequence of (electrode, marks, log_background, rows)
        Each electrode's index, marks ``(n_spikes, n_features)``, log
        background ``(n_spikes,)`` and local rows ``(n_spikes,)``.
    n_rows : int
        Number of output rows; the id of padding rows.
    n_features : sequence of int
        Each electrode's encoding feature count, which its marks must have;
        0 for an electrode whose parameters are not stacked (no fitted
        model), whose spikes are not passed. Marks are padded with zero
        features to the largest, the stacked parameters' width.
    block_rows : int
        Spikes per block.
    pad_with_last : bool
        Pad an electrode's last block with its last spike, rather than zeros.
    per_spike : sequence of sequences of np.ndarray
        Further per-spike arrays, one sequence per array and one array per
        electrode in ``spikes``, padded like the marks.

    Returns
    -------
    blocks : SpikeBlocks
        The number of blocks is padded to a power of four.
    per_spike : tuple of np.ndarray, each shape (n_blocks, block_rows, ...)

    Raises
    ------
    ValidationError
        If an electrode's marks have another feature count than its encoding
        marks.
    """
    for electrode, marks, _, _ in spikes:
        if marks.shape[1] != n_features[electrode]:
            msg = (
                f"waveform features of electrode {electrode} do not match its encoding"
            )
            raise ValidationError(
                msg,
                expected=f"{n_features[electrode]} features per spike",
                got=f"{marks.shape[1]} features per spike",
            )
    n_electrodes, width = len(n_features), max(n_features)

    n_blocks = [-(-marks.shape[0] // block_rows) for _, marks, _, _ in spikes]
    n_padded = padded_block_count(sum(n_blocks))
    starts = block_rows * np.cumsum([0, *n_blocks])

    def blocked(
        arrays: Sequence[np.ndarray], fill: float, *, with_last: bool = pad_with_last
    ) -> np.ndarray:
        # Written into one buffer: each electrode's rows from its first block,
        # padded with ``fill`` (or its last row) and zeros past its features.
        arrays = [np.asarray(a) for a in arrays]
        shape = np.max([a.shape[1:] for a in arrays], axis=0).astype(int)
        size, dtype = (n_padded * block_rows, *shape), np.result_type(*arrays)
        # Zeros are allocated untouched, which most of the padding then stays.
        padded = np.zeros(size, dtype) if fill == 0 else np.full(size, fill, dtype)
        for a, start, stop in zip(arrays, starts[:-1], starts[1:], strict=True):
            columns = tuple(slice(0, size) for size in a.shape[1:])
            padded[(slice(start, start + len(a)), *columns)] = a
            if with_last and len(a):
                padded[(slice(start + len(a), stop), *columns)] = a[-1]
        return padded.reshape(n_padded, block_rows, *shape)

    marks = blocked(
        [np.pad(m, ((0, 0), (0, width - m.shape[1]))) for _, m, _, _ in spikes], 0
    )
    # Rows pad with the dropped id n_rows, which keeps sorted rows sorted.
    rows = blocked([r for _, _, _, r in spikes], n_rows, with_last=False)
    electrodes = [e for e, _, _, _ in spikes]
    if np.any(np.diff(electrodes) <= 0):
        msg = "electrodes must be listed once each, in increasing order"
        raise ValueError(msg)
    first_block = np.searchsorted(
        np.repeat(electrodes, n_blocks), np.arange(n_electrodes + 1)
    )
    return (
        SpikeBlocks(
            jax.device_put(marks),
            jax.device_put(blocked([b for _, _, b, _ in spikes], 0)),
            jax.device_put(rows),
            jax.device_put(first_block.astype(np.int32)),
        ),
        tuple(blocked(list(arrays), 0) for arrays in per_spike),
    )


def block_electrode(first_block: jax.Array, block: jax.Array) -> jax.Array:
    """Return the electrode whose spikes ``block`` holds, traced.

    Parameters
    ----------
    first_block : jax.Array of int32, shape (n_electrodes + 1,)
        ``SpikeBlocks.first_block``.
    block : jax.Array, scalar int
        A block before ``first_block[-1]``.

    Returns
    -------
    electrode : jax.Array, scalar int32
        The ``e`` with ``first_block[e] <= block < first_block[e + 1]``.
    """
    return jnp.sum(first_block[1:] <= block, dtype=jnp.int32)
