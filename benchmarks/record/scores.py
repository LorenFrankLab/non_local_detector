"""Scores and invariant checks of one decode, as pure functions on arrays.

- Held-out log-likelihood per second: the decode's marginal log-likelihood
  divided by the seconds it covers.
- Position error: the posterior summed over the states that carry position
  content (for a non-local detector, the two non-local states), renormalized
  over position in each bin; the median distance between its most probable
  position and the animal over the bins where the animal runs, pooled over
  several decodes by ``pooled_position_error``. The caller
  chooses the distance (along the track on a track graph), so this module
  needs nothing from the package.
- Invariants: posterior and state-probability rows sum to one, state
  probabilities lie in [0, 1], NaN appears only in off-track columns, and no
  value is infinite.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

NON_LOCAL_STATES = ("Non-Local Continuous", "Non-Local Fragmented")
# Largest deviation of a probability from [0, 1], or of a row sum from 1,
# that passes: the package's own tolerance for a distribution summing to one
# (``non_local_detector._validation.PROBABILITY_SUM_TOLERANCE``).
INVARIANT_TOLERANCE = 1e-4
# Saved posteriors larger than this many values keep sampled rows only.
MAX_SAVED_VALUES = 25_000_000
# Rows kept at each end of a sampled posterior.
EDGE_ROWS = 2048


@dataclass(frozen=True)
class PositionError:
    """Position error of one decode.

    Attributes
    ----------
    median_cm : float
        Median distance over the scored bins; NaN when no bin is scored.
    scored : NDArray, shape (n_time,)
        The bins scored: running, with a known animal position and positive
        probability in the summed states.
    n_excluded : int
        Running bins with a known animal position left out because the
        summed states carry no probability (zero or non-finite total), so
        their renormalized posterior is undefined.
    distances : NDArray, shape (n_scored,)
        The distance in each scored bin, in time order.
    """

    median_cm: float
    scored: NDArray[np.bool_]
    n_excluded: int
    distances: NDArray[np.float64]


def position_posterior(
    posterior: ArrayLike,
    bin_states: ArrayLike,
    bin_positions: ArrayLike,
    states: Sequence[str],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sum the posterior over ``states`` at each position.

    Parameters
    ----------
    posterior : array_like, shape (n_time, n_state_bins)
        Posterior over state bins; NaN in off-track bins.
    bin_states : array_like of str, shape (n_state_bins,)
        Each bin's state name.
    bin_positions : array_like, shape (n_state_bins, n_position_dims)
        Each bin's position.
    states : sequence of str
        The states to sum; they must have the same position grid.

    Returns
    -------
    summed : NDArray, shape (n_time, n_position_bins)
        The summed posterior, in float64, not renormalized.
    positions : NDArray, shape (n_position_bins, n_position_dims)
        The grid.

    Raises
    ------
    ValueError
        If the states' grids differ.
    """
    posterior = np.asarray(posterior)
    bin_states = np.asarray(bin_states)
    bin_positions = np.asarray(bin_positions, dtype=np.float64)
    masks = [bin_states == state for state in states]
    positions = bin_positions[masks[0]]
    for state, mask in zip(states, masks, strict=True):
        if not np.array_equal(bin_positions[mask], positions):
            msg = f"state {state!r} does not share the grid of {states[0]!r}"
            raise ValueError(msg)
    summed = np.zeros((posterior.shape[0], len(positions)), dtype=np.float64)
    for mask in masks:
        summed += posterior[:, mask]
    return summed, positions


def euclidean_distance(
    position1: NDArray[np.float64], position2: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Euclidean distance between paired positions.

    Parameters
    ----------
    position1, position2 : NDArray, shape (n_points, n_position_dims)
        Paired positions.

    Returns
    -------
    distance : NDArray, shape (n_points,)
    """
    return np.asarray(np.linalg.norm(position1 - position2, axis=1), dtype=np.float64)


def position_error(
    summed: NDArray[np.float64],
    positions: NDArray[np.float64],
    animal_position: ArrayLike,
    speed: ArrayLike,
    speed_threshold: float,
    distance: Callable[
        [NDArray[np.float64], NDArray[np.float64]], ArrayLike
    ] = euclidean_distance,
) -> PositionError:
    """Median distance from the most probable position to the animal while running.

    Renormalizing a bin by its positive total does not move its maximum, so
    the most probable position is the maximum of ``summed``; a bin whose
    total is zero has no renormalized posterior and is excluded and counted.

    Parameters
    ----------
    summed : NDArray, shape (n_time, n_position_bins)
        From ``position_posterior``; NaN columns are off the track.
    positions : NDArray, shape (n_position_bins, n_position_dims)
        The grid, in the coordinates of ``animal_position``.
    animal_position : array_like, shape (n_time, n_position_dims)
        The animal's position at each bin; NaN where unknown.
    speed : array_like, shape (n_time,)
        The animal's speed at each bin.
    speed_threshold : float
        Bins faster than this are scored.
    distance : callable, optional
        ``distance(most_probable, animal)``, two arrays of shape
        (n_scored, n_position_dims), returns the (n_scored,) distances.
        Euclidean by default. On a linearized track the difference in linear
        position is not a distance between arms, so pass the distance along
        the track (``Environment.get_manifold_distances``).

    Returns
    -------
    error : PositionError
    """
    animal_position = np.asarray(animal_position, dtype=np.float64)
    speed = np.asarray(speed, dtype=np.float64)
    mass = np.nansum(summed, axis=1)
    candidates = (speed > speed_threshold) & np.all(
        np.isfinite(animal_position), axis=1
    )
    scored = candidates & np.isfinite(mass) & (mass > 0)
    n_excluded = int(np.count_nonzero(candidates & ~scored))
    if not scored.any():
        return PositionError(float("nan"), scored, n_excluded, np.zeros(0))
    rows = summed[scored]
    most_probable = np.argmax(np.where(np.isnan(rows), -np.inf, rows), axis=1)
    distances = np.asarray(
        distance(positions[most_probable], animal_position[scored]), dtype=np.float64
    )
    return PositionError(float(np.median(distances)), scored, n_excluded, distances)


def pooled_position_error(errors: Sequence[PositionError]) -> PositionError:
    """Pool the position errors of several decodes into one.

    The median is over every scored bin of every decode, not a mean of the
    decodes' medians.

    Parameters
    ----------
    errors : sequence of PositionError
        One per decode, in time order.

    Returns
    -------
    error : PositionError
        ``scored`` and ``distances`` concatenated, ``n_excluded`` summed;
        the median is NaN when no bin is scored.
    """
    distances = np.concatenate([e.distances for e in errors])
    return PositionError(
        float(np.median(distances)) if len(distances) else float("nan"),
        np.concatenate([e.scored for e in errors]),
        sum(e.n_excluded for e in errors),
        distances,
    )


def probability_share(
    state_probabilities: ArrayLike,
    state_names: Sequence[str],
    states: Sequence[str],
    scored: NDArray[np.bool_],
) -> float:
    """Mean probability of ``states`` together over the scored bins.

    Parameters
    ----------
    state_probabilities : array_like, shape (n_time, n_states)
        Probability of each state in each bin.
    state_names : sequence of str, length n_states
        The states' names, in column order.
    states : sequence of str
        The states whose probabilities are added.
    scored : NDArray of bool, shape (n_time,)
        The bins to average over.

    Returns
    -------
    share : float
        NaN when no bin is scored.
    """
    if not scored.any():
        return float("nan")
    columns = [list(state_names).index(state) for state in states]
    selected = np.asarray(state_probabilities, dtype=np.float64)[scored][:, columns]
    return float(selected.sum(axis=1).mean())


def log_likelihood_per_second(
    marginal_log_likelihood: float, n_bins: int, bin_width: float
) -> float:
    """Marginal log-likelihood per second of decoded time.

    Parameters
    ----------
    marginal_log_likelihood : float
        The decode's marginal log-likelihood.
    n_bins : int
        Bins decoded.
    bin_width : float
        Seconds per bin.

    Returns
    -------
    rate : float
    """
    return float(marginal_log_likelihood) / (n_bins * bin_width)


def invariants(
    state_probabilities: ArrayLike,
    posterior: ArrayLike | None,
    is_interior: ArrayLike | None,
    tolerance: float = INVARIANT_TOLERANCE,
) -> tuple[dict[str, Any], bool]:
    """Check the decode's probability invariants.

    Parameters
    ----------
    state_probabilities : array_like, shape (n_time, n_states)
        Probability of each state in each bin.
    posterior : array_like, shape (n_time, n_state_bins), or None
        None for outputs without a posterior (checkpointed compact).
    is_interior : array_like of bool, shape (n_state_bins,), or None
        False for the off-track bins, where the posterior is NaN by design.
    tolerance : float, optional
        Largest passing deviation, by default ``INVARIANT_TOLERANCE``.

    Returns
    -------
    checks : dict
        ``rows_sum_to_one_max_deviation`` (float: the largest deviation from
        1 of a state-probability or posterior row sum, NaN ignored),
        ``state_probabilities_in_range`` (bool, within ``tolerance`` of
        [0, 1]; NaN is out of range), ``nan_outside_off_track`` (int: NaN
        state probabilities and NaN posterior values in interior bins) and
        ``inf_count`` (int: infinite values in either).
    ok : bool
        Every check passes.
    """
    states = np.asarray(state_probabilities, dtype=np.float64)
    deviations = [np.abs(states.sum(axis=1) - 1.0)]
    nan_count = int(np.count_nonzero(np.isnan(states)))
    inf_count = int(np.count_nonzero(np.isinf(states)))
    if posterior is not None:
        posterior = np.asarray(posterior)
        deviations.append(np.abs(np.nansum(posterior, axis=1, dtype=np.float64) - 1.0))
        interior = np.asarray(is_interior, dtype=bool)
        nan_count += int(np.count_nonzero(np.isnan(posterior[:, interior])))
        inf_count += int(np.count_nonzero(np.isinf(posterior)))
    with np.errstate(invalid="ignore"):
        deviation = float(np.nanmax(np.concatenate(deviations)))
    in_range = bool(np.all((states >= -tolerance) & (states <= 1.0 + tolerance)))
    checks = {
        "rows_sum_to_one_max_deviation": deviation,
        "state_probabilities_in_range": in_range,
        "nan_outside_off_track": nan_count,
        "inf_count": inf_count,
    }
    ok = deviation <= tolerance and in_range and nan_count == 0 and inf_count == 0
    return checks, ok


def sampled_rows(
    n_rows: int,
    n_columns: int,
    max_values: int = MAX_SAVED_VALUES,
    edge_rows: int = EDGE_ROWS,
) -> NDArray[np.intp]:
    """Rows of a posterior to save: all, or a sample of a large one.

    Parameters
    ----------
    n_rows, n_columns : int
        The posterior's shape.
    max_values : int, optional
        Posteriors with more values are sampled, by default
        ``MAX_SAVED_VALUES``.
    edge_rows : int, optional
        Rows always kept at each end, by default ``EDGE_ROWS``.

    Returns
    -------
    rows : NDArray of int, shape (n_sampled,)
        Increasing row indices: every row, or the first and last
        ``edge_rows`` and every ``ceil(n_rows * n_columns / max_values)``-th.
    """
    if n_rows * n_columns <= max_values:
        return np.arange(n_rows)
    step = int(np.ceil(n_rows * n_columns / max_values))
    return np.unique(
        np.concatenate(
            [
                np.arange(min(edge_rows, n_rows)),
                np.arange(max(n_rows - edge_rows, 0), n_rows),
                np.arange(0, n_rows, step),
            ]
        )
    )
