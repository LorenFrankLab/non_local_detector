"""Every electrode's decoding spikes cut into blocks of one shape, on the host.

A batched electrode pass reduces all electrodes' spikes in one compiled
function: each electrode's spikes are padded to whole blocks of
``block_rows``, the blocks are stacked, and their number is padded to a power
of four, so row chunks with different spike counts share few compiled passes.
``spike_block_passes`` splits a call with many spikes into passes of one
block count, which bounds the buffers on the device.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import DTypeLike

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common.padding import padded_block_count
from non_local_detector.likelihoods.common.reductions import (
    deterministic_row_accumulate,
)
from non_local_detector.likelihoods.common.validation import floating_dtype

# Most spikes in one pass of ``spike_block_passes``. Each pass uploads its
# spikes' blocks and per-spike arrays (marks, positions, component log rates)
# at once, so this bounds their device memory; a whole-recording decode of a
# few hundred thousand spikes still fits in one pass.
PASS_SPIKES = 1 << 18

# The most spikes per block of the mixtures' local passes. Their per-spike
# working set is a few numbers per component, far less than the non-local
# passes' per bin.
LOCAL_SPIKE_BLOCK = 16384

# Fixed work of one block of a batched mixture pass, in spikes
# (``_mixture_block_cost``).
_CPU_BLOCK_COST = 256
_ACCELERATOR_BLOCK_COST = 4096


def _mixture_block_cost() -> int:
    """Return the fixed cost of one batched mixture pass block, in spikes, here.

    The ``block_cost`` of ``shared_block_rows`` for the mixture likelihoods'
    passes, which loop over their blocks one at a time. On an accelerator
    each block's step costs about as much as thousands of spikes, so few
    large blocks are fastest; on the CPU the spikes cost more and padding
    them matters.
    """
    if jax.default_backend() == "cpu":
        return _CPU_BLOCK_COST
    return _ACCELERATOR_BLOCK_COST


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


def common_mark_dtype(marks: Iterable[np.ndarray | jax.Array]) -> np.dtype:
    """Return the floating dtype that holds every electrode's marks, on the host.

    Their common dtype, with integer marks as floats (``floating_dtype``).
    Only each array's dtype is read, so ``jax.Array`` marks compile nothing.
    It is not canonicalized: float64 marks keep their digits for host
    computations (a probe mixture whitens them), and ``spike_blocks`` holds
    the marks in its canonical form. Without electrodes it is float64.

    Parameters
    ----------
    marks : iterable of np.ndarray or jax.Array, each shape (n_spikes, n_features)
        Each electrode's marks.

    Returns
    -------
    dtype : np.dtype
    """
    dtypes = [floating_dtype(m.dtype) for m in marks]
    return np.result_type(*dtypes) if dtypes else np.dtype(np.float64)


def shared_block_rows(
    n_spikes: Sequence[int],
    spike_costs: Sequence[int],
    block_size: int,
    row_limit: int,
    *,
    block_cost: int = 0,
) -> int:
    """Spikes per block of a batched pass, shared by every electrode.

    Each electrode's spikes are padded to whole blocks. Each padded spike
    costs its electrode's ``spike_costs``, and each block costs that times
    ``block_cost`` more: the block's fixed work, in spikes. The rows are the
    largest of 16, 64, 256, ... (powers of four) below ``min(block_size,
    row_limit)``, or that cap itself, whose pass costs at most a quarter more
    than the least possible (no padding spikes, fewest blocks); the cheapest
    of them when none does. The choice depends on the chunk alone, not on the
    chunks decoded before it.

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
    block_cost : int, optional
        Fixed cost of a block, in padded spikes; by default 0.

    Returns
    -------
    rows : int
    """
    cap = max(1, min(block_size, row_limit))
    sizes = [
        *(
            size
            for size in (16 << 2 * k for k in range(cap.bit_length()))
            if size < cap
        ),
        cap,
    ]
    counts = list(zip(n_spikes, spike_costs, strict=True))

    def cost(size: int) -> int:
        return sum(-(-n // size) * (size + block_cost) * c for n, c in counts)

    least = sum((n + -(-n // cap) * block_cost) * c for n, c in counts)
    meeting = [size for size in sizes if 4 * cost(size) <= 5 * least]
    return max(meeting) if meeting else min(sizes, key=cost)


def rows_in_blocks(
    arrays: Sequence[np.ndarray | None],
    first_block: Sequence[int],
    block_rows: int,
    n_blocks: int,
    fill: float = 0.0,
    *,
    shape: tuple[int, ...] | None = None,
    dtype: DTypeLike | None = None,
    with_last: bool = False,
) -> np.ndarray:
    """Write each electrode's per-spike rows from the first row of its first block.

    Parameters
    ----------
    arrays : sequence of np.ndarray or None
        Per electrode, its rows, shape (n_spikes, ...); None for an
        electrode without spikes. An electrode with fewer trailing entries
        than ``shape`` fills its first ones.
    first_block : sequence of int
        Each electrode's first block.
    block_rows : int
        Rows per block.
    n_blocks : int
        Blocks of the output.
    fill : float, optional
        Value of the rows and entries no electrode fills; 0 by default.
    shape : tuple of int, optional
        Trailing shape of each row; by default the arrays' largest.
    dtype : dtype, optional
        By default the arrays' common dtype.
    with_last : bool, optional
        Fill the rest of each electrode's last block with its last row,
        rather than ``fill``.

    Returns
    -------
    rows : np.ndarray, shape (n_blocks * block_rows, *shape)
    """
    present = [np.asarray(a) for a in arrays if a is not None]
    if shape is None:
        shape = tuple(np.max([a.shape[1:] for a in present], axis=0).astype(int))
    if dtype is None:
        dtype = np.result_type(*present)
    size = (n_blocks * block_rows, *shape)
    # Zeros are allocated untouched, which most of the padding then stays.
    rows = np.zeros(size, dtype) if fill == 0 else np.full(size, fill, dtype)
    for a, first in zip(arrays, first_block, strict=True):
        if a is None:
            continue
        start = first * block_rows
        stop = start + -(-len(a) // block_rows) * block_rows
        columns = tuple(slice(0, n) for n in np.shape(a)[1:])
        rows[(slice(start, start + len(a)), *columns)] = a
        if with_last and len(a):
            rows[(slice(start + len(a), stop), *columns)] = a[-1]
    return rows


def spike_blocks(
    spikes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    n_rows: int,
    n_features: Sequence[int],
    block_rows: int,
    *,
    width: int | None = None,
    pad_with_last: bool,
    per_spike: Sequence[Sequence[np.ndarray]] = (),
    n_padded: int | None = None,
) -> tuple[SpikeBlocks, tuple[jax.Array, ...]]:
    """Cut every electrode's spikes into blocks of ``block_rows``, on the host.

    The blocks and the per-spike arrays are uploaded together. The marks are
    held in their common floating dtype (``common_mark_dtype``),
    canonicalized, with integer marks converted on the host as
    ``host_floating`` converts them: an upload would wrap int64 marks beyond
    int32. A mark beyond float32's range becomes ``inf``.

    Parameters
    ----------
    spikes : sequence of (electrode, marks, log_background, rows)
        Each electrode's index, marks ``(n_spikes, n_features)``, log
        background ``(n_spikes,)`` and local rows ``(n_spikes,)``.
    n_rows : int
        Number of output rows; the id of padding rows.
    n_features : sequence of int
        Each electrode's encoding feature count, which its marks must have.
    block_rows : int
        Spikes per block.
    width : int, optional
        Features of the blocked marks, at least those of every electrode in
        ``spikes``: the stacked parameters' width. Marks are padded with zero
        features to it. Default ``max(n_features)``.
    pad_with_last : bool
        Pad an electrode's last block with its last spike, rather than zeros.
    per_spike : sequence of sequences of np.ndarray
        Further per-spike arrays, one sequence per array and one array per
        electrode in ``spikes``, padded like the marks.
    n_padded : int, optional
        Number of blocks to pad to, at least the spikes' blocks. Default: a
        power of four (``padded_block_count``).

    Returns
    -------
    blocks : SpikeBlocks
    per_spike : tuple of jax.Array, each shape (n_blocks, block_rows, ...)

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
    n_electrodes = len(n_features)

    n_blocks = [-(-marks.shape[0] // block_rows) for _, marks, _, _ in spikes]
    if n_padded is None:
        n_padded = padded_block_count(sum(n_blocks))
    block_starts = np.cumsum([0, *n_blocks])[:-1].tolist()

    def blocked(
        arrays: Sequence[np.ndarray],
        fill: float,
        *,
        with_last: bool = pad_with_last,
        shape: tuple[int, ...] | None = None,
        dtype: DTypeLike | None = None,
    ) -> np.ndarray:
        # Written into one buffer: each electrode's rows from its first block,
        # padded with ``fill`` (or its last row) and zeros past its features.
        rows = rows_in_blocks(
            arrays,
            block_starts,
            block_rows,
            n_padded,
            fill,
            shape=shape,
            dtype=dtype,
            with_last=with_last,
        )
        return rows.reshape(n_padded, block_rows, *rows.shape[1:])

    with np.errstate(over="ignore"):
        marks = blocked(
            [m for _, m, _, _ in spikes],
            0,
            shape=(max(n_features) if width is None else width,),
            dtype=jax.dtypes.canonicalize_dtype(
                common_mark_dtype(m for _, m, _, _ in spikes)
            ),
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
    # One upload call: each call has a fixed host cost.
    uploaded = jax.device_put(
        (
            marks,
            blocked([b for _, _, b, _ in spikes], 0),
            rows,
            first_block.astype(np.int32),
            *(blocked(arrays, 0) for arrays in per_spike),
        )
    )
    return SpikeBlocks(*uploaded[:4]), tuple(uploaded[4:])


def spike_block_passes(
    spikes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    n_rows: int,
    n_features: Sequence[int],
    block_rows: int,
    *,
    width: int | None = None,
    pad_with_last: bool,
    per_spike: Sequence[Sequence[np.ndarray]] = (),
) -> Iterator[tuple[SpikeBlocks, tuple[jax.Array, ...]]]:
    """Every electrode's spikes in blocks (``spike_blocks``), a pass at a time.

    The spikes are cut, in order and at block boundaries, into passes of the
    largest power of four of blocks within ``PASS_SPIKES`` rows (at least
    one block), each padded to that count, so they share one compiled pass
    and the device holds one pass's buffers however many spikes the call
    has. Spikes that fit in one pass are padded to a power of four as
    ``spike_blocks`` pads them, and to at least four, so calls of a few large
    blocks share one shape, but no further than the pass's block count. A
    block holds at most ``PASS_SPIKES`` rows, so no pass holds more. Each
    pass is built on the host when the iterator reaches it. Every pass holds
    the marks in one dtype when every electrode's marks have it, as
    ``electrode_spikes_in_rows`` gives them.

    Parameters
    ----------
    spikes, n_rows, n_features, width, pad_with_last, per_spike
        As ``spike_blocks``.
    block_rows : int
        Spikes per block, at most ``PASS_SPIKES``: fewer blocks of more
        spikes are cut to it.

    Yields
    ------
    blocks : SpikeBlocks
    per_spike : tuple of jax.Array, each shape (n_blocks, block_rows, ...)
    """

    def rows_of(index: int, start: int, stop: int) -> list[np.ndarray]:
        return [values[index][start:stop] for values in per_spike]

    block_rows = min(block_rows, PASS_SPIKES)
    n_spikes = [len(marks) for _, marks, _, _ in spikes]
    n_blocks = [-(-n // block_rows) for n in n_spikes]
    # The largest power of four of blocks within PASS_SPIKES rows, at least one.
    most_blocks = max(PASS_SPIKES // block_rows, 1)
    pass_blocks = 1 << 2 * ((most_blocks.bit_length() - 1) // 2)
    pieces: list[list[tuple[int, int, int]]] = []
    room = 0
    for index, count in enumerate(n_blocks):
        start = 0
        while start < count:
            if room == 0:
                pieces.append([])
                room = pass_blocks
            take = min(room, count - start)
            pieces[-1].append(
                (
                    index,
                    start * block_rows,
                    min((start + take) * block_rows, n_spikes[index]),
                )
            )
            start += take
            room -= take
    n_padded = min(padded_block_count(max(sum(n_blocks), 4)), pass_blocks)

    def spikes_of(
        index: int, start: int, stop: int
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        electrode, marks, log_background, rows = spikes[index]
        return (
            electrode,
            marks[start:stop],
            log_background[start:stop],
            rows[start:stop],
        )

    for piece in pieces:
        arrays = [rows_of(*part) for part in piece]
        yield spike_blocks(
            [spikes_of(*part) for part in piece],
            n_rows,
            n_features,
            block_rows,
            width=width,
            pad_with_last=pad_with_last,
            per_spike=[[rows[k] for rows in arrays] for k in range(len(per_spike))],
            n_padded=n_padded,
        )


def mixture_block_passes(
    spikes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    n_rows: int,
    n_features: Sequence[int],
    block_size: int,
    *,
    width: int | None = None,
    per_spike: Sequence[Sequence[np.ndarray]] = (),
) -> Iterator[tuple[SpikeBlocks, tuple[jax.Array, ...]]]:
    """Cut a mixture likelihood's spikes into blocks of at most ``block_size``, a pass at a time.

    The block rows are shared by the electrodes (``shared_block_rows``), with
    the fixed cost of a block of the mixtures' passes here; padding rows are
    zero (see ``spike_block_passes``).

    Parameters
    ----------
    spikes : sequence of (electrode, marks, log_background, rows)
        Each electrode's index, marks ``(n_spikes, n_features)``, log
        background ``(n_spikes,)`` and output rows ``(n_spikes,)``.
    n_rows : int
        Number of output rows.
    n_features : sequence of int
        Each electrode's feature count.
    block_size : int
        The most spikes per block.
    width : int, optional
        Features of the blocked marks, the stacked parameters' (see
        ``spike_blocks``).
    per_spike : sequence of sequences of np.ndarray
        Further per-spike arrays (see ``spike_blocks``).

    Yields
    ------
    blocks : SpikeBlocks
    per_spike : tuple of jax.Array, each shape (n_blocks, block_rows, ...)
    """
    return spike_block_passes(
        spikes,
        n_rows,
        n_features,
        shared_block_rows(
            [len(marks) for _, marks, _, _ in spikes],
            [1] * len(spikes),
            block_size,
            block_size,
            block_cost=_mixture_block_cost(),
        ),
        width=width,
        pad_with_last=False,
        per_spike=per_spike,
    )


def stacked_electrode_terms(
    models: Sequence[object | None], fitted_terms: Sequence[tuple[Any, ...]]
) -> tuple[Any, ...]:
    """Every electrode's terms for one pass, stacked and uploaded in one call.

    Parameters
    ----------
    models : sequence
        Each electrode's model; None for a zero-rate electrode, which takes
        the first fitted electrode's terms, which no spike reads.
    fitted_terms : sequence of tuple of np.ndarray or None
        Each fitted electrode's terms, in order, padded to shared shapes. A
        term that is None for every electrode stays None.

    Returns
    -------
    stacked : tuple of jax.Array or None
        Each term stacked, shape (n_electrodes, ...).
    """
    terms = iter(fitted_terms)
    stacked = [
        next(terms) if model is not None else fitted_terms[0] for model in models
    ]
    # One upload call: each call has a fixed host cost.
    return tuple(
        jax.device_put(
            tuple(
                None if arrays[0] is None else np.stack(arrays)
                for arrays in zip(*stacked, strict=True)
            )
        )
    )


def _block_electrode(first_block: jax.Array, block: jax.Array) -> jax.Array:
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


def fold_spike_blocks(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    block_terms: Callable[[jax.Array, jax.Array], jax.Array],
    *,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add every spike's term to its row, block after block, traced.

    A loop to the block count held on the device (``first_block[-1]``), so
    the padding blocks are not computed. Each spike's term is the log sum of
    its intensity and its background, accumulated in a fixed order
    (``deterministic_row_accumulate``).

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,) or (n_rows, n_bins)
        Running log likelihood.
    blocks : SpikeBlocks
        Every electrode's spikes in blocks.
    block_terms : callable
        ``block_terms(block, electrode)``: the log intensity of each spike of
        ``block``, whose spikes are ``electrode``'s, shape (block_rows,) or
        (block_rows, n_bins) as a row of ``log_likelihood``.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, same shape
    """

    def add_block(block: jax.Array, log_likelihood: jax.Array) -> jax.Array:
        log_intensity = block_terms(block, _block_electrode(blocks.first_block, block))
        log_background = blocks.log_background[block]
        return deterministic_row_accumulate(
            log_likelihood,
            jnp.logaddexp(
                log_intensity,
                log_background.reshape(-1, *(1,) * (log_intensity.ndim - 1)),
            ),
            blocks.rows[block],
            indices_are_sorted=indices_are_sorted,
        )

    return cast(
        jax.Array,
        jax.lax.fori_loop(0, blocks.first_block[-1], add_block, log_likelihood),
    )
