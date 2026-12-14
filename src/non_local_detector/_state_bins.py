"""The ``state_bins`` layout of decoding results.

Results list the state bins a model computes: the one bin of a state without
a position and, for a state with one, the place bins on the track interior
of its environment. Each bin says where it is in its environment's full grid
(``place_bin_centers_`` order) in the ``place_bin_ind`` coordinate, and a
result names its layout in the ``state_bins_layout`` attribute. Results of
earlier versions hold every place bin, NaN off the track interior, and carry
neither.

This module depends only on NumPy, pandas, xarray and the result store, so
the modules that build results and those that read them can both import it.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import ArrayLike, NDArray

from non_local_detector.result_store import pad_state_bins

# Attribute of a results Dataset naming which state bins it lists.
STATE_BINS_LAYOUT_ATTR = "state_bins_layout"
# Only the bins the model computes.
TRACK_INTERIOR_LAYOUT = "track_interior"
# Every place bin of every state's environment, NaN off the track interior.
# A result without the attribute has this layout.
FULL_GRID_LAYOUT = "full_grid"

# Coordinate along ``state_bins``: each bin's row in the full grid of its
# environment (``place_bin_centers_``).
PLACE_BIN_COORD = "place_bin_ind"
# ``place_bin_ind`` of a state bin without a position.
NO_PLACE_BIN = -1

# Rows of a full-grid array are filled and scattered in blocks of about this
# many bytes, so each output byte is written to memory once instead of twice.
_SCATTER_BLOCK_BYTES = 2**20

_Results = TypeVar("_Results", xr.Dataset, xr.DataArray)


def place_bin_indices(state_ind: ArrayLike, position: ArrayLike) -> NDArray[np.intp]:
    """Row of each state bin in the full grid of its environment.

    Parameters
    ----------
    state_ind : array_like of int, shape (n_state_bins,)
        State of every state bin of the model, interior or not, state by
        state.
    position : array_like, shape (n_state_bins, n_position_dims)
        Position of each bin, NaN for a state without place bins.

    Returns
    -------
    place_bin_ind : np.ndarray of int, shape (n_state_bins,)
        The bin's index among its state's bins, which are its environment's
        place bins in order; ``NO_PLACE_BIN`` where the position is NaN.
    """
    state_ind = np.asarray(state_ind)
    within_state = np.arange(len(state_ind)) - np.searchsorted(state_ind, state_ind)
    has_position = ~np.isnan(np.asarray(position, dtype=float)).all(axis=1)
    return np.where(has_position, within_state, NO_PLACE_BIN)


def state_bin_coordinates(
    state: ArrayLike,
    position: ArrayLike,
    position_names: Sequence[str],
    state_ind: ArrayLike,
    environment: ArrayLike,
) -> dict[Hashable, Any]:
    """Coordinates that label state bins: the MultiIndex and its companions.

    Parameters
    ----------
    state : array_like of str, shape (n_bins,)
        State name of each bin.
    position : array_like, shape (n_bins, n_position_dims)
        Position of each bin, NaN for a state without place bins.
    position_names : sequence of str, length n_position_dims
        Names of the position levels.
    state_ind : array_like of int, shape (n_bins,)
        Index of each bin's state.
    environment : array_like of str, shape (n_bins,)
        Environment name of each bin.

    Returns
    -------
    coordinates : dict
        The ``state_bins`` MultiIndex with levels ``state`` and
        ``position_names``, and ``state_ind`` and ``environment`` along it.
    """
    index = pd.MultiIndex.from_arrays(
        (np.asarray(state), *np.asarray(position, dtype=float).T),
        names=("state", *position_names),
    )
    coordinates: dict[Hashable, Any] = dict(
        xr.Coordinates.from_pandas_multiindex(index, "state_bins")
    )
    coordinates["state_ind"] = ("state_bins", np.asarray(state_ind))
    coordinates["environment"] = ("state_bins", np.asarray(environment))
    return coordinates


def _scatter_columns(
    values: np.ndarray, columns: NDArray[np.intp], n_columns: int
) -> np.ndarray:
    """Put the last axis of ``values`` at ``columns`` of a NaN-filled array.

    Parameters
    ----------
    values : np.ndarray, shape (..., n_values)
        Floating-point values.
    columns : np.ndarray of int, shape (n_values,)
        Destination of each entry along the last axis, without repeats.
    n_columns : int
        Length of the last axis of the result.

    Returns
    -------
    scattered : np.ndarray, shape (..., n_columns)
        Of the dtype of ``values``, NaN outside ``columns``.
    """
    scattered = np.empty((*values.shape[:-1], n_columns), dtype=values.dtype)
    if values.ndim == 1:
        scattered.fill(np.nan)
        scattered[columns] = values
        return scattered
    row_bytes = scattered[:1].nbytes
    rows = max(1, _SCATTER_BLOCK_BYTES // max(row_bytes, 1))
    for start in range(0, len(values), rows):
        block = scattered[start : start + rows]
        block.fill(np.nan)
        block[..., columns] = values[start : start + rows]
    return scattered


def _pad_variable(
    variable: xr.Variable,
    columns: NDArray[np.intp],
    n_bins: int,
    max_read_bytes: int,
) -> xr.Variable:
    """``variable`` with its ``state_bins`` axis scattered over ``n_bins`` bins.

    A two-dimensional variable that is read lazily, such as one of a
    checkpointed result store, stays lazy.
    """
    if np.dtype(variable.dtype).kind != "f":
        msg = (
            "Only floating-point values can be padded with NaN along "
            f"'state_bins'; got dtype {variable.dtype}."
        )
        raise ValueError(msg)
    axis = variable.dims.index("state_bins")
    # xarray has no public way to ask whether a variable is in memory without
    # reading it; tests/models/test_result_schema.py checks this private
    # property still answers.
    in_memory = getattr(variable, "_in_memory", True)
    if not in_memory and variable.ndim == 2 and axis == 1:
        order = np.argsort(columns, kind="stable")
        if not np.array_equal(order, np.arange(len(columns))):
            variable = variable.isel(state_bins=order)
        mask = np.zeros(n_bins, dtype=bool)
        mask[columns] = True
        return pad_state_bins(variable, mask, max_read_bytes=max_read_bytes)
    values = np.moveaxis(np.asarray(variable.values), axis, -1)
    padded = np.moveaxis(_scatter_columns(values, columns, n_bins), -1, axis)
    return xr.Variable(variable.dims, padded, attrs=variable.attrs)


def pad_to_full_grid(
    results: _Results,
    columns: ArrayLike,
    coordinates: Mapping[Hashable, Any],
    n_bins: int,
    *,
    max_read_bytes: int,
) -> _Results:
    """Scatter the state bins of ``results`` into a full grid's bins.

    Parameters
    ----------
    results : xr.Dataset or xr.DataArray
        Has a ``state_bins`` dimension.
    columns : array_like of int, shape (n_state_bins,)
        Full-grid bin of each state bin of ``results``, without repeats.
    coordinates : mapping
        Coordinates of the full grid's ``state_bins``, as
        ``state_bin_coordinates`` builds them. They replace the index and
        the same-named coordinates of ``results``, and ``place_bin_ind`` is
        dropped.
    n_bins : int
        Number of bins of the full grid.
    max_read_bytes : int
        Largest single read, in bytes, of a padded variable that stays lazy.

    Returns
    -------
    padded : xr.Dataset or xr.DataArray
        Floating-point variables and coordinates along ``state_bins`` are NaN
        at the bins ``columns`` leaves out. Attributes are kept.

    Raises
    ------
    ValueError
        If ``columns`` repeats a bin, or a variable or coordinate along
        ``state_bins`` that ``coordinates`` does not replace is not floating
        point.
    """
    columns = np.asarray(columns, dtype=np.intp)
    if len(np.unique(columns)) != len(columns):
        msg = "results list a state bin more than once, so it cannot be padded."
        raise ValueError(msg)
    replaced = {*coordinates, PLACE_BIN_COORD}

    def pad(variable: xr.Variable) -> xr.Variable:
        if "state_bins" not in variable.dims:
            return variable
        return _pad_variable(variable, columns, n_bins, max_read_bytes)

    labels = xr.Dataset(coords=dict(coordinates)).assign_coords(
        {
            name: pad(coordinate.variable)
            for name, coordinate in results.coords.items()
            if name not in replaced
        }
    )
    if isinstance(results, xr.Dataset):
        return labels.assign(
            {name: pad(array.variable) for name, array in results.data_vars.items()}
        ).assign_attrs(results.attrs)
    # Through a Dataset: the DataArray constructor would read a lazy variable.
    name = "padded"
    while name in labels.variables:
        name += "_"
    return labels.assign({name: pad(results.variable)})[name].rename(results.name)


def place_bin_rows(
    posterior: xr.DataArray, position_dims: Sequence[str], n_place_bins: int
) -> NDArray[np.intp]:
    """Row in an environment's full grid of each cell of a position grid.

    Parameters
    ----------
    posterior : xr.DataArray
        Has the dimensions ``position_dims``, such as the result of
        ``get_position_posterior``.
    position_dims : sequence of str
        Position dimensions, in the order of the environment's grid.
    n_place_bins : int
        Number of place bins of the environment.

    Returns
    -------
    rows : np.ndarray of int, shape (*n_position_bins,)
        From the ``place_bin_ind`` coordinate when ``posterior`` has it,
        ``NO_PLACE_BIN`` at a cell that is no bin of the grid. Without it,
        the grid must be the full one, whose cells are its rows in order.

    Raises
    ------
    ValueError
        If ``posterior`` has no ``place_bin_ind`` and is not the size of the
        full grid, or its ``place_bin_ind`` names a row the grid lacks.
    """
    shape = tuple(posterior.sizes[dim] for dim in position_dims)
    if PLACE_BIN_COORD in posterior.coords:
        rows = np.asarray(
            posterior[PLACE_BIN_COORD].transpose(*position_dims).values, dtype=np.intp
        )
        if rows.size and rows.max() >= n_place_bins:
            msg = (
                f"posterior's '{PLACE_BIN_COORD}' names place bin {rows.max()}, "
                f"but the grid has {n_place_bins} place bins; they are not of the "
                "same environment."
            )
            raise ValueError(msg)
        return rows
    if int(np.prod(shape)) != n_place_bins:
        msg = (
            f"posterior has {int(np.prod(shape))} position bins and no "
            f"'{PLACE_BIN_COORD}' coordinate, so its bins cannot be placed among "
            f"the grid's {n_place_bins} place bins. Reduce the results' posterior "
            "with non_local_detector.analysis.get_position_posterior, which keeps "
            "the coordinate, or pad the results first with "
            "non_local_detector.analysis.to_full_grid."
        )
        raise ValueError(msg)
    return np.arange(n_place_bins).reshape(shape)
