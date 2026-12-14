"""Working precision of the forward and backward passes.

The passes hold probabilities, not log probabilities, scaled so each time
bin's largest is near one. A probability below the working dtype's smallest
number becomes zero, and a zero bin gets probability back only through the
transitions. Where every state bin receives a share of the probability of
every other within two time bins (a model with a fragmented or uniform
state), that share replaces what was dropped and float32 is enough. Where it
does not (a model whose only movement is a random walk), a bin far from the
bulk is reached only bin by bin through its neighbours: float32 drops it,
and when the spikes later favour that position, as in a replay, the
posterior cannot move there. Those models run their passes in float64.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, TypeVar, cast

import jax
import numpy as np

from non_local_detector.transition_operators import (
    BlockTransitionOperator,
    DenseBlock,
    RestrictedBlock,
    UniformBlock,
)

_Callback = TypeVar("_Callback", bound=Callable[..., Any])

# The dtype of every stored likelihood, posterior and state probability.
OUTPUT_DTYPE = np.dtype(np.float32)

# Float32 passes need each state bin to receive at least this share of every
# other bin's probability within two time bins. Float32 drops a probability
# below its smallest normal number; a share this many times larger makes what
# was dropped a rounding error of what the transitions bring back.
_REFILL_FLOOR = float(np.finfo(np.float32).tiny / np.finfo(np.float32).eps)

# A structured block without a closed-form smallest entry is evaluated when
# it has at most this many entries, and counted as bringing nothing back
# otherwise.
_MAX_EVALUATED_ENTRIES = 1 << 22


def _smallest_block_entry(block: Any) -> float:
    """Smallest probability a structured block gives any of its bin pairs."""
    rows = columns = None
    if isinstance(block, RestrictedBlock):
        rows, columns = np.asarray(block.rows), np.asarray(block.columns)
        block = block.original
    if rows is None or columns is None:
        rows, columns = (np.arange(size) for size in block.shape)
    if rows.size == 0 or columns.size == 0:
        return 0.0
    if isinstance(block, UniformBlock):
        return float(
            np.asarray(block.normalization)
            * np.asarray(block.source_mask)[rows].min()
            * np.asarray(block.destination_mask)[columns].min()
        )
    if isinstance(block, DenseBlock):
        return float(np.asarray(block.matrix)[np.ix_(rows, columns)].min())
    if rows.size * columns.size <= _MAX_EVALUATED_ENTRIES:
        return float(block.entries(rows[:, None], columns[None, :]).min())
    return 0.0


def _smallest_block_entries(
    continuous: np.ndarray | BlockTransitionOperator, sizes: np.ndarray
) -> np.ndarray:
    """Smallest entry of each state-to-state block, shape (n_states, n_states)."""
    n_states = len(sizes)
    smallest = np.zeros((n_states, n_states))
    if isinstance(continuous, BlockTransitionOperator):
        for source, row in enumerate(continuous.blocks):
            for destination, block in enumerate(row):
                smallest[source, destination] = _smallest_block_entry(block)
        return smallest
    edges = np.concatenate(([0], np.cumsum(sizes)))
    for source in range(n_states):
        for destination in range(n_states):
            entries = continuous[
                edges[source] : edges[source + 1],
                edges[destination] : edges[destination + 1],
            ]
            if entries.size:
                smallest[source, destination] = entries.min()
    return smallest


def pass_dtype(
    continuous: np.ndarray | BlockTransitionOperator,
    discrete: np.ndarray,
    state_ind: np.ndarray,
) -> np.dtype[Any]:
    """Working dtype of the passes for a model's transitions.

    Float32 when the transitions guarantee every state bin, within two time
    bins and whatever the data, a share of every other state bin's
    probability that float32 resolves (``tiny / eps``, about 1e-31); float64
    otherwise. The guarantee is a lower bound: between two discrete states it
    counts the smallest transition probability between any of their bins,
    directly or through each bin of an intermediate state.

    Parameters
    ----------
    continuous : np.ndarray, shape (n_state_bins, n_state_bins), or BlockTransitionOperator
        Continuous transitions over the computed state bins, without the
        discrete transition probabilities.
    discrete : np.ndarray, shape (n_states, n_states) or (n_time, n_states, n_states)
        Discrete transition probabilities; per time bin for covariate
        transitions, whose smallest value over time counts.
    state_ind : np.ndarray of int, shape (n_state_bins,)
        Discrete state of each computed state bin, in ascending order.

    Returns
    -------
    dtype : np.dtype
        ``float32`` or ``float64``.
    """
    discrete = np.asarray(discrete, dtype=np.float64)
    if discrete.ndim == 3:
        discrete = discrete.min(axis=0)
    sizes = np.bincount(np.asarray(state_ind), minlength=discrete.shape[-1])
    one_step = discrete * _smallest_block_entries(continuous, sizes)
    # Every path through a bin of an intermediate state brings at least the
    # product of the two blocks' smallest entries.
    two_steps = one_step @ (sizes[:, None] * one_step)
    # A state without bins neither receives nor passes anything on.
    occupied = sizes > 0
    reachable = np.maximum(one_step, two_steps)[np.ix_(occupied, occupied)]
    return np.dtype(np.float32 if reachable.min() >= _REFILL_FLOOR else np.float64)


def _x64(*, enabled: bool) -> AbstractContextManager[Any]:
    """JAX's scoped 64-bit mode, under its name in this JAX version."""
    if hasattr(jax, "enable_x64"):
        return cast("AbstractContextManager[Any]", jax.enable_x64(enabled))
    from jax import experimental

    return cast(
        "AbstractContextManager[Any]",
        experimental.enable_x64() if enabled else experimental.disable_x64(),
    )


@contextmanager
def working_precision(
    dtype: np.dtype[Any],
) -> Iterator[Callable[[_Callback], _Callback]]:
    """Run a block's passes in ``dtype`` without changing the caller's JAX mode.

    Float64 passes need JAX's 64-bit mode. When the caller runs without it,
    it is on for the block alone, and the yielded wrapper turns it off again
    for the duration of a callback, so a likelihood called from inside the
    block computes as it does outside.

    Parameters
    ----------
    dtype : np.dtype
        Working dtype of the passes, ``float32`` or ``float64``.

    Yields
    ------
    in_callers_mode : callable
        Wraps a callback so it runs in the caller's JAX mode. It keeps the
        callback's ``row_slice_aware`` mark.
    """
    if dtype != np.float64 or jax.config.x64_enabled:  # type: ignore[attr-defined]  # jax.config attributes are defined dynamically

        def unchanged(callback: _Callback) -> _Callback:
            return callback

        yield unchanged
        return

    def in_callers_mode(callback: _Callback) -> _Callback:
        @functools.wraps(callback)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            with _x64(enabled=False):
                return callback(*args, **kwargs)

        return cast("_Callback", wrapper)

    with _x64(enabled=True):
        yield in_callers_mode


def as_output(array: Any) -> Any:
    """``array`` in the stored dtype; None, and arrays already in it, as given."""
    if array is None or array.dtype == OUTPUT_DTYPE:
        return array
    return array.astype(OUTPUT_DTYPE)
