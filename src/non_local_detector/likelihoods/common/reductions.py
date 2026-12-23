"""Deterministic segment and row sums of per-spike values."""

from collections.abc import Callable
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from non_local_detector.likelihoods.common.padding import padded_repair_count


def _segmented_inclusive_sum(starts: jax.Array, values: jax.Array) -> jax.Array:
    """Return the running sum of ``values`` that restarts at each ``starts`` position.

    A Hillis-Steele scan: step ``k`` adds the partial sum ``2**k`` rows back
    unless a segment start lies between. Its ``ceil(log2 n)`` steps run in a
    loop, so the compiled program holds one step however many run, and
    reverse-mode differentiation works. The summation tree has depth
    ``ceil(log2 n)`` and depends only on the segment layout.

    Parameters
    ----------
    starts : jax.Array, shape (n,), bool
        True at the first row of each segment; ``starts[0]`` must be True.
    values : jax.Array, shape (n, ...)
        Values to sum within each segment.

    Returns
    -------
    sums : jax.Array, shape (n, ...)
        Each row holds the sum of its segment's rows up to and including it.
    """
    n = values.shape[0]
    position = jnp.arange(n)
    broadcast = (n,) + (1,) * (values.ndim - 1)

    def step(
        k: jax.Array, carry: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        reaches_start, sums = carry
        shift = jnp.left_shift(1, k)
        # Rows that already reach a start (all rows below ``shift`` do) keep
        # their sum; the others add the partial sum that ends ``shift`` back.
        keep = (reaches_start | (position < shift)).reshape(broadcast)
        sums = jnp.where(keep, sums, jnp.roll(sums, shift, axis=0) + sums)
        return reaches_start | jnp.roll(reaches_start, shift), sums

    return cast(
        jax.Array,
        jax.lax.fori_loop(0, max(n - 1, 0).bit_length(), step, (starts, values))[1],
    )


def _segment_totals(
    values: jax.Array,
    segment_ids: jax.Array | np.ndarray,
    num_segments: int,
    *,
    indices_are_sorted: bool,
) -> tuple[jax.Array, jax.Array]:
    """Each segment's total, held at its last row, and the row it belongs to.

    Parameters
    ----------
    values : jax.Array, shape (n, ...), n > 0
        Values to total within each segment.
    segment_ids : jax.Array, shape (n,), integer
        Segment of each row.
    num_segments : int
        Number of segments.
    indices_are_sorted : bool
        Whether ``segment_ids`` are sorted in nondecreasing order.

    Returns
    -------
    sums : jax.Array, shape (n, ...)
        Running segment sums, in sorted id order.
    targets : jax.Array, shape (n,)
        The segment at each segment's last row; a distinct negative number
        elsewhere and for ids outside ``[0, num_segments)``, so the valid
        targets are unique and every other row is out of bounds.
    """
    n = values.shape[0]
    # A canonical signed index dtype keeps -1 representable for unsigned and
    # narrow ids; values that wrap negative are invalid and dropped. Clipping
    # keeps sorted ids sorted: low invalid ids first, high ones last.
    index_dtype = jax.dtypes.canonicalize_dtype(jnp.int64)
    ids = jnp.clip(jnp.asarray(segment_ids).astype(index_dtype), -1, num_segments)
    if not indices_are_sorted:
        order = jnp.argsort(ids, stable=True)
        ids, values = ids[order], values[order]
    changes = ids[1:] != ids[:-1]
    sums = _segmented_inclusive_sum(
        jnp.concatenate([jnp.ones(1, bool), changes]), values
    )
    is_total = jnp.concatenate([changes, jnp.ones(1, bool)])
    is_total &= (ids >= 0) & (ids < num_segments)
    targets = jnp.where(is_total, ids, -1 - jnp.arange(n, dtype=ids.dtype))
    return sums, targets


def _scatter_add_segment_totals(
    output: jax.Array,
    sums: jax.Array,
    targets: jax.Array,
    column_start: int | jax.Array | None = None,
) -> jax.Array:
    """Add each segment's total to its row of ``output``; drop every other row.

    Each output element receives at most one update, so the result does not
    depend on the order in which the backend applies them.

    Parameters
    ----------
    output : jax.Array, shape (num_segments, ...)
        Array whose rows receive the segment totals.
    sums, targets : jax.Array
        From ``_segment_totals``.
    column_start : int or scalar array, optional
        With a 2-D ``output``, the first column of the tile ``sums`` covers.
        As with ``dynamic_slice``, a negative start counts from the last
        column and a tile that would run past the last column is shifted
        left. None adds whole rows.

    Returns
    -------
    output : jax.Array, same shape as ``output``
    """
    if column_start is None:
        indices = targets[:, None]
        scatter_dims: tuple[int, ...] = (0,)
    else:
        n_columns = output.shape[1]
        column = jnp.asarray(column_start).astype(targets.dtype)
        column = jnp.where(column < 0, column + n_columns, column)
        column = jnp.clip(column, 0, n_columns - sums.shape[1])
        indices = jnp.stack([targets, jnp.broadcast_to(column, targets.shape)], 1)
        scatter_dims = (0, 1)
    dimension_numbers = jax.lax.ScatterDimensionNumbers(
        update_window_dims=tuple(range(1, sums.ndim)),
        inserted_window_dims=(0,),
        scatter_dims_to_operand_dims=scatter_dims,
    )
    return jax.lax.scatter_add(
        output,
        indices,
        sums,
        dimension_numbers,
        indices_are_sorted=False,
        unique_indices=True,
        mode=jax.lax.GatherScatterMode.FILL_OR_DROP,
    )


@partial(jax.jit, static_argnames=("num_segments", "indices_are_sorted"))
def deterministic_segment_sum(
    values: jax.Array,
    segment_ids: jax.Array,
    num_segments: int,
    *,
    indices_are_sorted: bool = False,
) -> jax.Array:
    """Sum rows into segments with a fixed reduction tree.

    Parameters
    ----------
    values : jax.Array, shape (n, ...)
        Values to sum, one row per segment id.
    segment_ids : jax.Array, shape (n,), int
        Segment of each row. Ids outside ``[0, num_segments)`` are dropped. With x64 disabled,
        64-bit ids wrap to 32 bits first; normalize them on the host (see
        ``spike_row_ids``).
    num_segments : int
        Must be below 2**31.
    indices_are_sorted : bool
        True only when ``segment_ids`` is verified nondecreasing.

    Returns
    -------
    sums : jax.Array, shape (num_segments, ...)
        Repeated evaluation of the same shapes is bitwise identical on every
        backend; a different segment layout changes the tree and can change
        rounding.

    Notes
    -----
    A segmented scan forms each segment's total; a scatter whose indices are
    unique then places it, so no output element accumulates floating-point
    updates in an order the backend chooses.
    """
    n = values.shape[0]
    shape = (num_segments, *values.shape[1:])
    if n == 0 or num_segments == 0:
        return jnp.zeros(shape, values.dtype)
    sums, targets = _segment_totals(
        values, segment_ids, num_segments, indices_are_sorted=indices_are_sorted
    )
    return _scatter_add_segment_totals(jnp.zeros(shape, values.dtype), sums, targets)


def _reduces_sequentially(values: jax.Array, *operands: Any) -> bool | None:
    """Whether ``values`` live on CPU, where XLA scatter adds updates in order.

    None inside a program being compiled, whose platform is only known when it
    is lowered: some operand is traced, or ``jit`` captured them all. ``jit``
    compiles operations on captured arrays too, so a new constant is traced
    there.
    """
    if any(
        isinstance(operand, jax.core.Tracer) for operand in (values, *operands)
    ) or isinstance(jnp.zeros(()), jax.core.Tracer):
        return None
    return all(device.platform == "cpu" for device in values.devices())


def reduce_by_platform(
    sequential: Callable[..., jax.Array],
    ordered: Callable[..., jax.Array],
    values: jax.Array,
    *operands: Any,
) -> jax.Array:
    """Reduce ``values`` by one function on CPU and by another elsewhere.

    Outside a compiled function, values are reduced for the devices that hold
    them. Inside one, they are reduced for the platform the program is compiled
    for, wherever captured arrays live and whatever JAX's default backend is;
    the compiled program holds only that branch.

    Parameters
    ----------
    sequential, ordered : callable
        ``f(values, *operands)`` for the CPU, and for every other platform.
        Both must return the same shape and dtype.
    values : jax.Array, shape (n, ...)
        Values to reduce.
    *operands : array-like
        The functions' other arguments.

    Returns
    -------
    reduced : jax.Array
        The chosen function's result.
    """
    on_cpu = _reduces_sequentially(values, *operands)
    if on_cpu is None:
        return cast(
            jax.Array,
            jax.lax.platform_dependent(
                values, *operands, cpu=sequential, default=ordered
            ),
        )
    return (sequential if on_cpu else ordered)(values, *operands)


def deterministic_row_sum(
    values: jax.Array | np.ndarray,
    row_ids: jax.Array | np.ndarray,
    n_rows: int,
    *,
    indices_are_sorted: bool = False,
) -> jax.Array:
    """Deterministic row sums: sequential scatter on CPU, segmented scan elsewhere.

    Parameters
    ----------
    values : jax.Array, shape (n, ...)
        Values to sum, one row per row id.
    row_ids : array-like, shape (n,), int
        Output row of each value. Ids outside ``[0, n_rows)`` are dropped. With
        x64 disabled, 64-bit ids wrap to 32 bits first; normalize them on the
        host (see ``spike_row_ids``).
    n_rows : int
        Number of output rows.
    indices_are_sorted : bool
        True only when ``row_ids`` is verified nondecreasing.

    Returns
    -------
    sums : jax.Array, shape (n_rows, ...)
        Sum of the values assigned to each row; rows with no values are zero.

    Notes
    -----
    XLA:CPU scatter applies updates sequentially, so it is deterministic and
    fastest there. Other backends avoid floating-point scatter atomics, which
    change results between otherwise identical evaluations. Concrete
    off-CPU calls pad the spike axis to a power of two with dropped ids, so
    chunks with varying spike counts reuse a bounded set of executables.
    """
    if not isinstance(values, jax.core.Tracer):
        values = jnp.asarray(values)
    if values.ndim == 0 or values.shape[0] != np.shape(row_ids)[0]:
        msg = "values must contain one row per row id"
        raise ValueError(msg)

    def scatter(values: jax.Array, row_ids: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(
            values,
            row_ids,
            num_segments=n_rows,
            indices_are_sorted=indices_are_sorted,
        )

    def segmented(values: jax.Array, row_ids: jax.Array) -> jax.Array:
        # Widen before padding so the n_rows sentinel cannot wrap in narrow dtypes.
        row_ids = jnp.asarray(row_ids).astype(jax.dtypes.canonicalize_dtype(jnp.int64))
        if not isinstance(values, jax.core.Tracer):
            padding = padded_repair_count(values.shape[0]) - values.shape[0]
            if padding:
                # Trailing n_rows ids are dropped and keep sorted ids sorted.
                values = jnp.concatenate(
                    [values, jnp.zeros((padding, *values.shape[1:]), values.dtype)]
                )
                row_ids = jnp.concatenate(
                    [row_ids, jnp.full(padding, n_rows, dtype=row_ids.dtype)]
                )
        return cast(
            jax.Array,
            deterministic_segment_sum(
                values, row_ids, n_rows, indices_are_sorted=indices_are_sorted
            ),
        )

    return reduce_by_platform(scatter, segmented, values, row_ids)


def deterministic_row_add(
    output: jax.Array,
    values: jax.Array | np.ndarray,
    row_ids: jax.Array | np.ndarray,
    column_start: int | jax.Array = 0,
    *,
    indices_are_sorted: bool = False,
) -> jax.Array:
    """Add per-spike column-tile vectors into ``output[:, column_start:...]``.

    Parameters
    ----------
    output : jax.Array, shape (n_rows, n_columns)
        Array that receives the sums of the tile.
    values : jax.Array, shape (n, tile_columns)
        Per-spike vectors for the output columns of the tile.
    row_ids : array-like, shape (n,), int
        Row of ``output`` that each value is added to.
    column_start : int or scalar array
        First output column of the tile.
    indices_are_sorted : bool
        True only when ``row_ids`` is verified nondecreasing.

    Returns
    -------
    output : jax.Array, shape (n_rows, n_columns)
        The tile holds ``initial + sum(contributions)``. On CPU each call
        builds an ``(n_rows, tile_columns)`` row-sum temporary. Elsewhere a
        segmented scan sums each row's contributions, keeping temporaries
        about twice the size of ``values`` (measured on XLA:CPU), and only
        the rows they own are updated. As with ``dynamic_slice``, a negative
        ``column_start`` counts from the last column and a tile that would
        run past the last column is shifted left, so callers must pass tiles
        that fit.
    """
    values = jnp.asarray(values).astype(output.dtype)
    if output.shape[0] == 0 or values.shape[0] == 0 or values.size == 0:
        return output
    if values.shape[0] != np.shape(row_ids)[0]:
        msg = "values must contain one row per row id"
        raise ValueError(msg)

    def sequential(
        values: jax.Array,
        row_ids: jax.Array,
        output: jax.Array,
        column_start: int | jax.Array,
    ) -> jax.Array:
        tile = jax.ops.segment_sum(
            values,
            row_ids,
            num_segments=output.shape[0],
            indices_are_sorted=indices_are_sorted,
        )
        # dynamic_slice needs one index dtype; x64 makes a literal 0 int64.
        column_start = jnp.asarray(column_start)
        start = (jnp.zeros((), column_start.dtype), column_start)
        current = jax.lax.dynamic_slice(output, start, tile.shape)
        return jax.lax.dynamic_update_slice(output, current + tile, start)

    def ordered(
        values: jax.Array,
        row_ids: jax.Array,
        output: jax.Array,
        column_start: int | jax.Array,
    ) -> jax.Array:
        sums, targets = _segment_totals(
            values, row_ids, output.shape[0], indices_are_sorted=indices_are_sorted
        )
        return _scatter_add_segment_totals(output, sums, targets, column_start)

    return reduce_by_platform(
        sequential, ordered, values, row_ids, output, column_start
    )


def deterministic_row_accumulate(
    output: jax.Array,
    values: jax.Array,
    row_ids: jax.Array,
    *,
    indices_are_sorted: bool = False,
) -> jax.Array:
    """Add each spike's values to its row of ``output``, in a fixed order.

    A loop that adds many blocks of spikes into one running ``output`` pays
    only for the rows of each block. On CPU, where XLA scatter applies
    updates in order, each spike is added in place, one after another.
    Elsewhere the block's row totals are formed by a segmented scan and
    added once each (see ``deterministic_row_add``).

    Parameters
    ----------
    output : jax.Array, shape (n_rows,) or (n_rows, n_columns)
        Running sums.
    values : jax.Array, shape (n,) or (n, n_columns)
        One row of values per spike.
    row_ids : jax.Array, shape (n,), int
        Row of each spike, in ``[0, n_rows]``; ``n_rows`` is dropped.
    indices_are_sorted : bool
        True only when ``row_ids`` is verified nondecreasing.

    Returns
    -------
    output : jax.Array, same shape as ``output``
    """
    values = values.astype(output.dtype)

    def sequential(
        values: jax.Array, row_ids: jax.Array, output: jax.Array
    ) -> jax.Array:
        return output.at[row_ids].add(
            values, mode="drop", indices_are_sorted=indices_are_sorted
        )

    def ordered(values: jax.Array, row_ids: jax.Array, output: jax.Array) -> jax.Array:
        if output.ndim == 1:
            return deterministic_row_add(
                output[:, None],
                values[:, None],
                row_ids,
                indices_are_sorted=indices_are_sorted,
            )[:, 0]
        return deterministic_row_add(
            output, values, row_ids, indices_are_sorted=indices_are_sorted
        )

    return reduce_by_platform(sequential, ordered, values, row_ids, output)
