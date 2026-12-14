"""Point estimates, samples and layouts of decoded posterior distributions."""

from collections.abc import Sequence
from typing import Protocol, TypeVar, cast

import numpy as np
import xarray as xr
from scipy.stats import rv_histogram

from non_local_detector._position_dims import (
    _is_position_dim,
    get_position_dim_names,
    get_position_dims,
)
from non_local_detector._state_bins import (
    FULL_GRID_LAYOUT,
    NO_PLACE_BIN,
    PLACE_BIN_COORD,
    STATE_BINS_LAYOUT_ATTR,
    TRACK_INTERIOR_LAYOUT,
    pad_to_full_grid,
    place_bin_rows,
    state_bin_coordinates,
)
from non_local_detector.environment import Environment, find_environment_by_name
from non_local_detector.result_store import DEFAULT_MAX_READ_BYTES

__all__ = [
    "get_position_posterior",
    "get_spatial_posterior",
    "maximum_a_posteriori_estimate",
    "sample_posterior",
    "to_full_grid",
]

_Results = TypeVar("_Results", xr.Dataset, xr.DataArray)


class _FittedDetector(Protocol):
    """A detector that holds the environments it was fitted with."""

    environments_: Sequence[Environment]


def to_full_grid(
    results: _Results,
    environments: _FittedDetector | Environment | Sequence[Environment],
    *,
    max_read_bytes: int | None = None,
) -> _Results:
    """Pad results to every place bin of their environments, NaN off the track.

    ``predict`` and ``estimate_parameters`` return the state bins the model
    computes: the place bins on the track interior, and one bin for each
    state without a position. This gives the layout earlier versions
    returned, in which each state with a position has every place bin of its
    environment's grid (``place_bin_centers_``), so that a state's bins line
    up with the environment's full-grid arrays, such as ``place_bin_edges_``
    and ``is_track_interior_``.

    Parameters
    ----------
    results : xr.Dataset or xr.DataArray
        Results, a selection of them, or one of their variables, such as
        ``results.acausal_posterior``. With a ``state_bins`` dimension of
        shape (n_state_bins,) whose bins are labelled as results' are: the
        ``state`` level, ``state_ind``, ``environment`` and
        ``place_bin_ind``.
    environments : detector, Environment or sequence of Environment
        The fitted detector that made the results, or the fitted
        environments of the states in ``results``, found by name.
    max_read_bytes : int, optional
        Largest single read, in bytes, of a padded variable that is read
        lazily. By default the ``max_read_bytes`` of a checkpointed result,
        or 512 MiB.

    Returns
    -------
    padded : xr.Dataset or xr.DataArray
        ``state_bins`` has shape (n_full_state_bins,): the states of
        ``results`` in their order, each with every place bin of its
        environment, or its one bin when it has no position. Variables along
        ``state_bins`` are NaN at the bins ``results`` does not hold, and the
        ``place_bin_ind`` coordinate is dropped, so the bins are the rows of
        the grid. A Dataset's ``state_bins_layout`` attribute becomes
        ``"full_grid"``. Variables read lazily from a checkpointed result
        store or a netCDF file stay lazy. Results already in this layout,
        such as files saved by earlier versions, and results without a
        ``state_bins`` dimension are returned unchanged. The computed-bins
        layout is recognized by its ``place_bin_ind`` coordinate, so a
        DataArray from which that coordinate was dropped is taken to be in
        this layout already.

    Raises
    ------
    ValueError
        If ``results`` list only computed bins but lack the labels that
        place them (``place_bin_ind``, ``state_ind``, ``environment`` or the
        ``state`` level, which ``.sel(state=name)`` drops: pad first, or
        select with ``results.isel(state_bins=results.state == name)``), if
        the labels do not fit the environments (another number of place bins
        or position dimensions, or other bin positions), if a bin is listed
        twice, or
        if a variable along ``state_bins`` is not floating point.
    ValidationError
        If ``environments`` has no environment of a state's name.

    Examples
    --------
    >>> results = detector.predict(spike_times, time_edges=time_edges)
    >>> padded = to_full_grid(results, detector)
    >>> padded.sizes["state_bins"] == detector.n_state_bins_
    True

    Pad only what a plot needs:

    >>> posterior = to_full_grid(
    ...     results.acausal_posterior.isel(time=slice(0, 500)), detector
    ... )
    """
    if PLACE_BIN_COORD not in results.coords:
        if (
            "state_bins" in results.dims
            and results.attrs.get(STATE_BINS_LAYOUT_ATTR) == TRACK_INTERIOR_LAYOUT
        ):
            msg = (
                f"results list only the state bins the model computes, but have no "
                f"'{PLACE_BIN_COORD}' coordinate to place them in the full grid."
            )
            raise ValueError(msg)
        return results
    labels = ("state", "state_ind", "environment", PLACE_BIN_COORD)
    unlabelled = [
        name
        for name in labels
        if name not in results.coords or results[name].dims != ("state_bins",)
    ]
    if unlabelled:
        msg = (
            f"results need the coordinates {list(labels)} along 'state_bins' to be "
            f"padded; {unlabelled} are missing or not along it (dims "
            f"{tuple(results.dims)}). Pad before selecting a state or reducing to "
            "position, or select states with "
            "results.isel(state_bins=results.state == name), which keeps the labels."
        )
        raise ValueError(msg)

    fitted: tuple[Environment, ...]
    if isinstance(environments, Environment):
        fitted = (environments,)
    elif isinstance(environments, Sequence):
        fitted = tuple(environments)
    else:
        fitted = tuple(environments.environments_)
    position_names = [
        name for name in results.indexes["state_bins"].names if name != "state"
    ]
    state_ind = results["state_ind"].values
    environment = results["environment"].values
    place_bin = results[PLACE_BIN_COORD].values

    columns = np.empty(len(state_ind), dtype=np.intp)
    positions, bin_states = [], []
    n_bins = 0
    # The states in the order results list them.
    _, first_of_state = np.unique(state_ind, return_index=True)
    for state in state_ind[np.sort(first_of_state)]:
        of_state = np.flatnonzero(state_ind == state)
        if (place_bin[of_state] == NO_PLACE_BIN).all():
            centers = np.full((1, len(position_names)), np.nan)
        else:
            centers = find_environment_by_name(
                fitted, str(environment[of_state[0]])
            ).place_bin_centers_
        rows = np.maximum(place_bin[of_state], 0)
        if centers.shape[1] != len(position_names) or rows.max() >= len(centers):
            msg = (
                f"The bins of state index {state} do not fit the grid of environment "
                f"{environment[of_state[0]]!r}, of shape {centers.shape}: results "
                f"have position levels {position_names} and place bins up to "
                f"{rows.max()}. Pass the detector that made the results."
            )
            raise ValueError(msg)
        own = np.column_stack(
            [results[name].values[of_state] for name in position_names]
        )
        if not np.allclose(centers[rows], own, equal_nan=True):
            msg = (
                f"The bins of state index {state} are not at the positions of "
                f"their place bins in environment {environment[of_state[0]]!r}: "
                "the results were made on another grid. Pass the detector that "
                "made the results."
            )
            raise ValueError(msg)
        columns[of_state] = n_bins + rows
        positions.append(centers)
        bin_states.append(np.full(len(centers), of_state[0]))
        n_bins += len(centers)
    # Each full-grid bin takes its state's labels from that state's first bin.
    first_bin = np.concatenate(bin_states)

    if max_read_bytes is None:
        metadata = results.attrs.get("_native_metadata") or {}
        max_read_bytes = int(metadata.get("max_read_bytes", DEFAULT_MAX_READ_BYTES))
    padded = pad_to_full_grid(
        results,
        columns,
        state_bin_coordinates(
            results["state"].values[first_bin],
            np.concatenate(positions),
            position_names,
            state_ind[first_bin],
            environment[first_bin],
        ),
        n_bins,
        max_read_bytes=max_read_bytes,
    )
    if isinstance(padded, xr.Dataset):
        padded.attrs[STATE_BINS_LAYOUT_ATTR] = FULL_GRID_LAYOUT
    return padded


def _environment_names(environment: xr.DataArray) -> list[str]:
    """Distinct names in an ``environment`` coordinate.

    Parameters
    ----------
    environment : xr.DataArray, shape (*coordinate_shape)
        Unstacking pads it with NaN where a state has no bin.

    Returns
    -------
    names : list of str
    """
    return sorted(set(environment.values[environment.notnull().values].tolist()))


def get_spatial_posterior(
    posterior: xr.DataArray, states: Sequence[str] | None = None
) -> xr.DataArray:
    """Unstack a ``state_bins`` posterior into per-state position grids.

    States without a position (for example Local and No-Spike) are stored in
    ``state_bins`` with NaN position values. ``DataArray.unstack("state_bins")``
    mishandles those NaN index levels and puts the position-less states'
    probability on the *last* position bin. This function drops the position-less
    state bins before unstacking, so every returned value sits on its true bin.

    The probability of the position-less states is not in the result; it is in
    ``results.acausal_state_probabilities``. Consequently
    ``result.sum("state")`` is the posterior over position *jointly with being in
    a spatial state* and does **not** sum to 1 over position when position-less
    states have mass.

    Parameters
    ----------
    posterior : xr.DataArray, shape (n_time, n_state_bins)
        A posterior such as ``results.acausal_posterior`` whose ``state_bins``
        MultiIndex has the level ``state`` followed by the position levels
        (``position`` for 1D, ``x_position``/``y_position`` for 2D, and so on).
    states : sequence of str, optional
        Keep only these states. By default all states with a position are kept.

    Returns
    -------
    spatial_posterior : xr.DataArray, shape (n_time, n_state, *n_position_bins)
        Dimensions are ``(time, state, position)`` for 1D and
        ``(time, state, x_position, y_position)`` for 2D. The position
        dimensions hold the positions of the posterior's bins: for results,
        which list the bins on the track interior, a grid's row or column
        that is wholly off the track is absent (pad with
        :func:`to_full_grid` first for every place bin). Position bins a
        state does not have (for example off-track bins) are NaN. Results'
        posteriors also give each state's ``environment``, a coordinate along
        ``state``, and each bin's ``place_bin_ind``, its row in its
        environment's full grid, along ``(state, *position)``: -1 where the
        state has no such bin.

    Raises
    ------
    ValueError
        If ``posterior`` has no ``state_bins`` MultiIndex with a ``state`` level
        and a position level, if ``states`` names a state the posterior does not
        have, or if no state bin with a position remains after selection.
    """
    if "state_bins" not in posterior.dims:
        msg = f"posterior needs a 'state_bins' dimension; got dims {posterior.dims}."
        raise ValueError(msg)
    index = posterior.indexes["state_bins"]
    if index.nlevels < 2 or "state" not in index.names:
        msg = "posterior's 'state_bins' must be a MultiIndex with a 'state' level."
        raise ValueError(msg)

    position_levels = [n for n in index.names if _is_position_dim(n)]
    if not position_levels:
        msg = (
            "posterior's 'state_bins' has no position level (such as 'position' "
            f"or 'x_position'); got levels {list(index.names)}."
        )
        raise ValueError(msg)
    state_names = index.get_level_values("state")
    if states is not None:
        available = list(dict.fromkeys(state_names))
        unknown = [state for state in states if state not in available]
        if unknown:
            msg = f"Unknown states {unknown}; the posterior has states {available}."
            raise ValueError(msg)
    keep = np.ones(len(index), dtype=bool)
    for level in position_levels:
        keep &= ~np.isnan(np.asarray(index.get_level_values(level), dtype=float))
    if states is not None:
        keep &= state_names.isin(list(states))
    if not keep.any():
        msg = f"No state bins with a position remain (states={states!r})."
        raise ValueError(msg)
    # state_ind and environment would unstack into NaN-padded coordinates that
    # only repeat the ``state`` dimension.
    selected = posterior.isel(state_bins=np.flatnonzero(keep)).drop_vars(
        ["state_ind", "environment"], errors="ignore"
    )
    spatial = selected.drop_vars(PLACE_BIN_COORD, errors="ignore").unstack("state_bins")
    if PLACE_BIN_COORD in selected.coords:
        spatial = spatial.assign_coords(
            {
                PLACE_BIN_COORD: selected[PLACE_BIN_COORD]
                .unstack("state_bins", fill_value=NO_PLACE_BIN)
                .variable
            }
        )
    if "environment" in posterior.coords:
        environments = dict(
            zip(state_names[keep], posterior["environment"].values[keep], strict=True)
        )
        spatial = spatial.assign_coords(
            environment=(
                "state",
                [environments[state] for state in spatial["state"].values],
            )
        )
    return spatial


def get_position_posterior(posterior: xr.DataArray) -> xr.DataArray:
    """Reduce a posterior to position alone, whatever its layout.

    Parameters
    ----------
    posterior : xr.DataArray
        A raw ``results.acausal_posterior`` with a ``state_bins`` dimension,
        the per-state grids of :func:`get_spatial_posterior`, or a posterior
        that already has only position dimensions.

    Returns
    -------
    position_posterior : xr.DataArray, shape (n_time, *n_position_bins)
        Summed over the states with a position, with the position-less states
        (Local, No-Spike) left out, so it sums to 1 over position only when
        those states have no mass. Off-track bins are 0. A posterior that
        has it keeps ``place_bin_ind``, each position bin's row in the
        environment's full grid (-1 where the grid has no bin on the track),
        along the position dimensions.

    Raises
    ------
    ValueError
        If ``posterior`` has neither a ``state_bins`` nor a position dimension,
        if ``get_spatial_posterior`` cannot read its ``state_bins``, or if its
        states are in more than one environment. A position means nothing in
        another environment, so select one first, with
        ``posterior.isel(state_bins=posterior.environment == name)``.
    """
    if "state_bins" in posterior.dims:
        posterior = get_spatial_posterior(posterior)
    if "state" in posterior.dims:
        if "environment" in posterior.coords:
            environments = _environment_names(posterior["environment"])
            if len(environments) > 1:
                msg = (
                    f"posterior's states are in environments {environments}, and "
                    "positions in different environments cannot be summed. Select "
                    "one first: posterior.isel(state_bins=posterior.environment == "
                    f"{environments[0]!r}), or .sel(state=[...]) on per-state grids."
                )
                raise ValueError(msg)
        place_bins = posterior.coords.get(PLACE_BIN_COORD)
        posterior = posterior.sum("state")
        if place_bins is not None and "state" in place_bins.dims:
            # The states of one environment name the same row at a position.
            posterior = posterior.assign_coords(
                {
                    PLACE_BIN_COORD: place_bins.max("state")
                    .fillna(NO_PLACE_BIN)
                    .astype(int)
                    .variable
                }
            )
    if not get_position_dims(posterior):
        msg = f"posterior has no position dimension; got dims {posterior.dims}."
        raise ValueError(msg)
    return posterior


def _on_environment_grid(
    posterior: xr.DataArray, environment: Environment
) -> xr.DataArray:
    """Place a position posterior on every place bin of an environment.

    Parameters
    ----------
    posterior : xr.DataArray, shape (..., *n_position_bins)
        Over position dimensions labelled by bin centers, such as the result
        of :func:`get_position_posterior`: every place bin of the
        environment's grid, or those on the track.
    environment : Environment
        Fitted environment the posterior was decoded in. Its
        ``is_track_interior_`` gives the grid's shape; its
        ``place_bin_centers_`` is read only for a posterior of another size.

    Returns
    -------
    grid_posterior : xr.DataArray, shape (..., *n_grid_bins)
        The position dimensions last, over every bin center of the grid in
        ascending order, 0 at the bins ``posterior`` does not hold (as
        off-track bins are in a posterior summed over states). A posterior
        already the size of the grid is returned as it is.

    Raises
    ------
    ValueError
        If ``posterior`` has not the environment's position dimensions, or a
        position of it is not a bin center of the environment.
    """
    grid_shape = np.shape(environment.is_track_interior_)
    position_dims = get_position_dim_names(len(grid_shape))
    if set(position_dims) != set(get_position_dims(posterior)):
        msg = (
            f"posterior has position dimensions {get_position_dims(posterior)}, "
            f"but the environment's are {position_dims}."
        )
        raise ValueError(msg)
    if tuple(posterior.sizes[dim] for dim in position_dims) == grid_shape:
        return posterior
    centers = np.asarray(environment.place_bin_centers_, dtype=float)
    axes = [np.unique(centers[:, dim]) for dim in range(centers.shape[1])]
    found = []
    for dim, axis in zip(position_dims, axes, strict=True):
        positions = np.asarray(posterior[dim].values, dtype=float)
        index = np.abs(axis[:, np.newaxis] - positions).argmin(axis=0)
        # A grid rebuilt from a saved model matches its original to 1e-6.
        is_center = np.abs(axis[index] - positions) <= 1e-6 * np.abs(axis).max()
        if not is_center.all():
            msg = (
                f"posterior's '{dim}' values {positions[~is_center][:3]} are not "
                "place bin centers of the environment, so its bins cannot be "
                "placed on the environment's grid."
            )
            raise ValueError(msg)
        found.append(index)
    values = posterior.transpose(..., *position_dims)
    n_leading = values.ndim - len(position_dims)
    grid = np.zeros(
        (*values.shape[:n_leading], *(len(axis) for axis in axes)), dtype=values.dtype
    )
    grid[(..., *np.ix_(*found))] = values.values
    return xr.DataArray(
        grid,
        dims=values.dims,
        coords={
            **{
                name: coordinate
                for name, coordinate in values.coords.items()
                if not set(coordinate.dims) & set(position_dims)
            },
            **dict(zip(position_dims, axes, strict=True)),
        },
        name=posterior.name,
    )


def _state_probabilities(results: xr.Dataset) -> dict[str, xr.DataArray]:
    """Acausal probability of each state, by name.

    A one-state result (a decoder's) holds ``states`` as a scalar coordinate
    and its probabilities without a ``states`` dimension, which neither
    iterating ``states`` nor ``sel`` accepts.

    Parameters
    ----------
    results : xr.Dataset
        Output of a detector's ``predict``.

    Returns
    -------
    state_probabilities : dict of str to xr.DataArray, shape (n_time,)
    """
    probabilities = results["acausal_state_probabilities"]
    states = results["states"]
    if "states" not in probabilities.dims:
        return {str(states.item()): probabilities}
    return {str(state): probabilities.sel(states=state) for state in states.values}


def maximum_a_posteriori_estimate(posterior: xr.DataArray) -> np.ndarray:
    """Find the most likely position from the posterior distribution.

    Computes the maximum a posteriori (MAP) estimate by finding the position
    bin with the highest probability at each time point, in any number of
    position dimensions. NaN bins (for example off-track bins) are ignored.

    Parameters
    ----------
    posterior : xr.DataArray, shape (n_time, *n_position_bins)
        Posterior probability distribution over position bins. For 1D tracks,
        dimensions are (time, position). For 2D environments, dimensions are
        (time, x_position, y_position), and so on. A raw
        ``results.acausal_posterior`` with a ``state_bins`` dimension is also
        accepted: it is passed through :func:`get_position_posterior`, so
        position-less states (Local, No-Spike) are ignored.

    Returns
    -------
    map_estimate : np.ndarray, shape (n_time, n_position_dims)
        Most likely position coordinates at each time point, with columns in
        the order of the position names (x, y, z, ...). Time points with no
        probability on any position bin (zero or non-finite total, e.g. all
        mass in Local or No-Spike, or every bin NaN) are NaN rather than the
        first bin.
    """
    posterior = get_position_posterior(posterior)
    position_dims = get_position_dim_names(len(get_position_dims(posterior)))
    probability = posterior.transpose(..., *position_dims).to_numpy()
    probability = probability.reshape(probability.shape[0], -1)
    bin_coordinates = np.stack(
        [
            grid.ravel()
            for grid in np.meshgrid(
                *(posterior[dim].to_numpy() for dim in position_dims), indexing="ij"
            )
        ],
        axis=1,
    ).astype(float)

    total = np.nansum(probability, axis=1)
    has_mass = np.isfinite(total) & (total > 0)
    map_index = np.argmax(np.where(np.isnan(probability), -np.inf, probability), axis=1)
    map_estimate: np.ndarray = bin_coordinates[map_index]
    map_estimate[~has_mass] = np.nan
    return map_estimate


def sample_posterior(
    posterior: xr.DataArray | np.ndarray,
    place_bin_edges: np.ndarray,
    n_samples: int = 1000,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Generate random samples from the posterior distribution.

    Treats the posterior as a probability mass function and generates random
    samples from it at each time point using scipy's rv_histogram. Useful
    for uncertainty quantification and Bayesian inference.

    Parameters
    ----------
    posterior : xr.DataArray, shape (n_time, n_position_bins) or (n_time, n_x_bins, n_y_bins)
        Posterior probability distribution over position bins. For 2D environments,
        the spatial dimensions are automatically flattened.
    place_bin_edges : np.ndarray, shape (n_position_bins + 1,)
        Bin edges defining the boundaries of the position bins. Must have one
        more element than the number of position bins, or be the edges of
        every place bin of the environment (``environment.place_bin_edges_``)
        when ``posterior`` holds only the bins on the track and names their
        rows in the full grid (``place_bin_ind``, which
        :func:`get_position_posterior` keeps).
    n_samples : int, optional
        Number of random samples to generate at each time point, by default 1000.
    rng : numpy.random.Generator or int, optional
        Generator, or seed for one, that draws all time points' samples. By
        default a fresh, unseeded generator.

    Returns
    -------
    posterior_samples : np.ndarray, shape (n_time, n_samples)
        Random samples drawn from the posterior distribution at each time point.
        Each row contains samples for one time point; all NaN for a time point
        with no posterior mass.

    Notes
    -----
    NaN bins, such as bins off the track, hold no mass.

    A 2-D posterior (a DataArray with ``x_position`` and ``y_position``
    dimensions) is flattened to one axis of ``n_x_bins * n_y_bins`` bins, and
    ``place_bin_edges`` must then have one more element than that axis: the
    samples are positions along the flattened axis, not ``(x, y)``
    coordinates.
    """
    place_bin_edges = place_bin_edges.squeeze()
    n_place_bins = len(place_bin_edges) - 1
    if (
        isinstance(posterior, xr.DataArray)
        and PLACE_BIN_COORD in posterior.coords
        and posterior[0].size != n_place_bins
    ):
        # Only the bins on the track: put each on its row of the full grid,
        # which the edges are of.
        position_dims = get_position_dim_names(len(get_position_dims(posterior)))
        rows = place_bin_rows(posterior, position_dims, n_place_bins).ravel()
        on_track = posterior.transpose(..., *position_dims).values
        on_track = on_track.reshape(len(on_track), -1)
        posterior = np.zeros((len(on_track), n_place_bins), dtype=on_track.dtype)
        posterior[:, rows[rows >= 0]] = on_track[:, rows >= 0]
    else:
        # Stack 2D positions into one dimension
        try:
            posterior = (
                cast("xr.DataArray", posterior)
                .stack(z=["x_position", "y_position"])
                .values
            )
        except (KeyError, AttributeError):
            posterior = np.asarray(posterior)

    posterior = np.where(np.isnan(posterior), 0.0, posterior)
    has_mass = posterior.sum(axis=1) > 0
    # One generator for every time point: reseeding each draw with the same int
    # would give every time point the same uniform variates.
    rng = np.random.default_rng(rng)

    posterior_samples = [
        rv_histogram((probability, place_bin_edges), density=False).rvs(
            size=n_samples, random_state=rng
        )
        if row_has_mass
        else np.full(n_samples, np.nan)
        for probability, row_has_mass in zip(posterior, has_mass, strict=True)
    ]

    return np.asarray(posterior_samples)
