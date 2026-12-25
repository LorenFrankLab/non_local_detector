"""Padded sizes that let electrodes and chunks of similar size share kernels."""

from collections.abc import Iterable

import jax
import numpy as np
from numpy.typing import ArrayLike


def _default_device_is_accelerator() -> bool:
    """Whether ``jnp.asarray`` places new arrays on an accelerator.

    It follows ``jax.default_device``, so on a GPU host a fit inside
    ``jax.default_device(cpu)`` takes the CPU paths and pads nothing. It reads
    the configuration rather than placing an array: the mark mixtures' initial
    fits ask from worker threads before they take their turn on the accelerator.
    """
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX
    if device is None:
        return jax.default_backend() != "cpu"
    return (device if isinstance(device, str) else device.platform) != "cpu"


def _quarter_octave(n: int) -> int:
    """Smallest of four sizes per octave that is at least ``n`` (``n >= 1``)."""
    step = 1 << max((n - 1).bit_length() - 3, 0)
    return -(-n // step) * step


def padded_sample_count(n_samples: int) -> int:
    """Return the padded encoding sample count: four sizes per octave, <=25% padding."""
    return 16 if n_samples <= 16 else _quarter_octave(n_samples)


def shared_sample_count(counts: Iterable[int], *, max_rows: int) -> int:
    """Row count that fits of the given sizes pad up to, to share a compiled fit.

    On an accelerator a compile costs far more than the padding rows, so the
    fits with at most ``max_rows`` rows pad to the largest of them; larger fits
    keep their own size, so they do not slow every other fit. On the CPU the
    padding rows cost more than the compiles saved, and every fit keeps its
    own size.

    Parameters
    ----------
    counts : iterable of int
        Each fit's row count.
    max_rows : int
        Largest row count that sets the shared size.

    Returns
    -------
    n_rows : int
        The largest count at or below ``max_rows`` on an accelerator; 0 (no
        shared size) on the CPU or when no count is at or below ``max_rows``.
    """
    if jax.default_backend() == "cpu":
        return 0
    return max((count for count in counts if count <= max_rows), default=0)


def padded_tile_count(n_tiles: int) -> int:
    """Return the padded number of KDE sample tiles: four sizes per octave, <=25% padding.

    Batched KDE passes over different models, chunks and fitted sample counts
    then compile for few tile counts.
    """
    return _quarter_octave(max(n_tiles, 1))


def padded_block_count(n_blocks: int) -> int:
    """Return the padded number of spike blocks of a batched electrode pass: a power of four.

    The pass never reduces the padding blocks, which only hold a few numbers
    per spike, so row chunks with different spike counts share few compiled
    passes.
    """
    return 1 << 2 * -(-(max(n_blocks, 1) - 1).bit_length() // 2)


def padded_repair_count(n: int) -> int:
    """Return the padded block or item count of a KDE log-space repair: a power of two.

    Repairs of different flagged sets (row chunks, refits) then compile for
    few sizes; at most half the padded work is padding.
    """
    return 1 << (max(n, 1) - 1).bit_length()


def shared_widths(widths: Iterable[int]) -> dict[int, int]:
    """Return the width each fit pads to, so fits of similar widths share a compiled fit.

    Widths that round up to one power of two (``padded_repair_count``) pad
    to the widest of them: the fits compile once per power of two, each at
    less than twice its own width, and fits that all have one width are not
    padded. Padding every fit to the widest one instead would cost a narrow
    fit, whose work grows with the square of its width, far more than the
    compile it saves.

    Parameters
    ----------
    widths : iterable of int
        Each fit's width.

    Returns
    -------
    padded : dict of int to int
        The padded width of each width given.
    """
    distinct = set(widths)
    widest: dict[int, int] = {}
    for width in distinct:
        bucket = padded_repair_count(width)
        widest[bucket] = max(widest.get(bucket, width), width)
    return {width: widest[padded_repair_count(width)] for width in distinct}


def power_of_two_below(n: int) -> int:
    """Return the largest power of two at most ``max(n, 1)``."""
    return 1 << (max(n, 1).bit_length() - 1)


def padded_spike_count(n_spikes: int, block_size: int) -> int:
    """Return the padded decoding spike count per electrode kernel call.

    Up to one block: powers of two (at least 16). Above one block: whole
    blocks, their count padded to four sizes per octave, so a large request
    grows by at most a quarter plus one block. Chunks with varying spike
    counts then reuse few compiled kernels.

    Parameters
    ----------
    n_spikes : int
        Number of decoding spikes.
    block_size : int
        Largest spikes per block.

    Returns
    -------
    n_padded : int
    """
    if n_spikes <= block_size:
        return min(block_size, 1 << max(n_spikes - 1, 15).bit_length())
    return block_size * _quarter_octave(-(-n_spikes // block_size))


def own_rows(n_spikes: int, n_padded: int) -> np.ndarray:
    """Row ids giving each of ``n_spikes`` spikes its own row, padded to ``n_padded``.

    The padding rows get ``n_spikes``, the id the row sums drop, so a
    row-accumulating spike kernel called with these ids and a zero total of
    ``n_spikes`` rows returns each spike's term.

    Parameters
    ----------
    n_spikes : int
        Number of spikes.
    n_padded : int
        Padded spike count, at least ``n_spikes``.

    Returns
    -------
    row_ids : np.ndarray of int, shape (n_padded,)
    """
    return np.concatenate([np.arange(n_spikes), np.full(n_padded - n_spikes, n_spikes)])


def pad_rows(array: ArrayLike, n_rows: int) -> np.ndarray:
    """Zero rows appended on the host to reach ``n_rows``."""
    array = np.asarray(array)
    padding = np.zeros((n_rows - array.shape[0], *array.shape[1:]), array.dtype)
    return np.concatenate([array, padding])
