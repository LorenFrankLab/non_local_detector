"""Build decoding results as xarray Datasets.

The detectors' ``predict`` and ``estimate_parameters`` return results built
here, from in-memory arrays (dense inference, ``convert_results_to_xarray``)
or from a checkpointed result store (``label_checkpointed_result``).
``non_local_detector.result_store`` writes and lazily reads that store.
``most_likely_sequence`` returns a DataFrame built by ``convert_seq_to_df``.

The layout of these results (dimensions, coordinates, data variables and
attributes, by model type, ``return_outputs`` option and inference mode) is
documented once, in ``docs/result_layout.md``;
``tests/models/test_result_schema.py`` checks its tables against the results
built here.
"""

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import xarray as xr

from non_local_detector._position_dims import get_position_dim_names
from non_local_detector._state_bins import (
    PLACE_BIN_COORD,
    STATE_BINS_LAYOUT_ATTR,
    TRACK_INTERIOR_LAYOUT,
    pad_to_full_grid,
    place_bin_indices,
    state_bin_coordinates,
)
from non_local_detector.exceptions import ConfigurationError

try:
    from non_local_detector._version import __version__ as _PACKAGE_VERSION
except ImportError:
    _PACKAGE_VERSION = "unknown"

if TYPE_CHECKING:
    from non_local_detector.models.base import _DetectorBase

# The result variables along ``state_bins``.
_STATE_BINS_VARIABLES = frozenset(
    {"acausal_posterior", "causal_posterior", "predictive_posterior", "log_likelihood"}
)


def state_bin_positions(detector: "_DetectorBase") -> list[np.ndarray]:
    """Position of each state's bins, state by state as in ``state_ind_``.

    Parameters
    ----------
    detector : _DetectorBase
        Fitted detector.

    Returns
    -------
    positions : list of np.ndarray, each shape (n_bins, n_position_dims)
        One NaN row for a state without place bins (see
        ``StateSpace.has_place_bins``), otherwise its environment's place bin
        centers.

    Raises
    ------
    ValueError
        If a state's environment has no place bin centers.
    """
    n_position_dims = detector.environments_[0].place_bin_centers_.shape[1]
    state_space = detector.state_space_
    positions: list[np.ndarray] = []
    for state, obs in enumerate(state_space.observation_models):
        if not state_space.has_place_bins(state):
            positions.append(np.full((1, n_position_dims), np.nan))
            continue
        environment = detector._get_environment_by_name(obs.environment_name)
        positions.append(environment.place_bin_centers_)
    return positions


def unify_marginal_log_likelihoods(attrs: dict[str, Any]) -> None:
    """Hold results' marginal log likelihoods in their one form, in place.

    ``marginal_log_likelihoods`` becomes a one-dimensional float64 array. A
    checkpointed store records the final decode's under the singular
    ``marginal_log_likelihood`` (EM's stores the per-E-step list as well),
    and results saved by earlier versions held a decode's as a scalar, beside
    that singular alias for checkpointed results; the alias is removed.

    Parameters
    ----------
    attrs : dict
        The results' attributes.
    """
    final = attrs.pop("marginal_log_likelihood", None)
    values = attrs.get("marginal_log_likelihoods", final)
    if values is not None:
        attrs["marginal_log_likelihoods"] = np.atleast_1d(
            np.asarray(values, dtype=np.float64)
        )


def label_checkpointed_result(
    dataset: xr.Dataset, metadata: dict[str, Any]
) -> xr.Dataset:
    """Attach native labels to a stored result, whose arrays stay lazy.

    Parameters
    ----------
    dataset : xr.Dataset
        A result store as ``open_result_store`` reads it, with the state
        bins the model computes.
    metadata : dict
        The store's ``_native_metadata``: the state, environment and
        position of every state bin of the model, and which of them the
        store holds.

    Returns
    -------
    results : xr.Dataset
        Labelled as dense results are. A store written before results named
        their ``state_bins_layout`` is padded to every state bin, NaN at
        those it does not hold, as it was when written.
    """
    attrs = dataset.attrs
    unify_marginal_log_likelihoods(attrs)
    # The JSON metadata of a store EM wrote holds its traces as lists.
    for attr_name in ("em_objectives", "em_previous_objectives"):
        if attr_name in attrs:
            attrs[attr_name] = np.asarray(attrs[attr_name], dtype=np.float64)
    if "time_bin_end_inclusive" not in dataset.coords:
        dataset = dataset.assign_coords(
            time_bin_end_inclusive=(
                "time",
                np.asarray(dataset.source_row)
                == int(dataset.attrs["recording_rows"]) - 1,
            )
        )
    states = np.asarray(metadata["state_names"])
    environments = np.asarray(metadata["environment_names"])
    dataset = dataset.assign_coords(
        states=states,
        environments=("states", metadata["environment_names"]),
        encoding_groups=("states", metadata["encoding_groups"]),
    )
    if "state_bins" in dataset.dims:
        interior = np.asarray(metadata["interior_mask"], dtype=bool)
        positions = np.asarray(metadata["position"])
        state_ind = np.asarray(metadata["state_ind"], dtype=int)

        def coordinates(bins: np.ndarray | slice) -> dict[Hashable, Any]:
            return state_bin_coordinates(
                states[state_ind[bins]],
                positions[bins],
                metadata["position_names"],
                state_ind[bins],
                environments[state_ind[bins]],
            )

        dataset = dataset.assign_coords(
            {
                **coordinates(interior),
                PLACE_BIN_COORD: (
                    "state_bins",
                    place_bin_indices(state_ind, positions)[interior],
                ),
            }
        )
        if STATE_BINS_LAYOUT_ATTR not in dataset.attrs:
            dataset = pad_to_full_grid(
                dataset,
                np.flatnonzero(interior),
                coordinates(slice(None)),
                len(interior),
                max_read_bytes=metadata["max_read_bytes"],
            )
    if len(states) == 1:
        dataset = dataset.squeeze("states")
    return dataset


def convert_results_to_xarray(
    detector: "_DetectorBase",
    time: np.ndarray,
    acausal_posterior: np.ndarray,
    acausal_state_probabilities: np.ndarray,
    marginal_log_likelihoods: list[float] | float,
    log_likelihood: np.ndarray | None = None,
    causal_posterior: np.ndarray | None = None,
    causal_state_probabilities: np.ndarray | None = None,
    predictive_state_probabilities: np.ndarray | None = None,
    predictive_posterior: np.ndarray | None = None,
    *,
    time_edges: np.ndarray,
    is_missing: np.ndarray | None = None,
) -> xr.Dataset:
    """
    Convert the results to an xarray Dataset.

    Parameters
    ----------
    detector : _DetectorBase
        Fitted detector whose state space labels the results.
    time : np.ndarray, shape (n_time,)
        Decode bin centers, the ``time`` coordinate of the results.
    acausal_posterior : np.ndarray, shape (n_time, n_interior_state_bins)
        Acausal posterior probabilities, at the state bins the model
        computes (as are the other arrays over state bins).
    acausal_state_probabilities : np.ndarray, shape (n_time, n_states)
        Acausal state probabilities.
    marginal_log_likelihoods : list of float or float
        Marginal log likelihoods for each iteration, or the one of a
        decode; stored as a one-dimensional float64 array.
    log_likelihood : np.ndarray, optional, shape (n_time, n_interior_state_bins)
        Log likelihoods, by default None.
    causal_posterior : np.ndarray, optional, shape (n_time, n_interior_state_bins)
        Causal (filtered) posterior probabilities, by default None.
    causal_state_probabilities : np.ndarray, optional, shape (n_time, n_states)
        Causal state probabilities, by default None.
    predictive_state_probabilities : np.ndarray, optional, shape (n_time, n_states)
        One-step-ahead predicted state probabilities, by default None.
    predictive_posterior : np.ndarray, optional, shape (n_time, n_interior_state_bins)
        One-step-ahead predicted posterior probabilities over state bins, by default None.
    time_edges : np.ndarray, shape (n_time + 1,)
        Time bin edges; stored as the ``time_bin_start`` / ``time_bin_end`` /
        ``time_bin_width`` coordinates.
    is_missing : np.ndarray, shape (n_time,), optional
        Boolean mask of bins with missing data, stored as a coordinate. By
        default None, which marks no bin as missing.

    Returns
    -------
    xr.Dataset
        Decoding results in an xarray Dataset, whose ``state_bins`` are the
        bins the arrays were given at, each with its row in its
        environment's full grid (``place_bin_ind``).
    """
    state_space = detector.state_space_
    is_track_interior = state_space.is_track_interior

    # Extract environment and encoding group names in single pass
    observation_models = state_space.observation_models
    environment_names = [obs.environment_name for obs in observation_models]
    encoding_group_names = [obs.encoding_group for obs in observation_models]

    # Get position dimensionality
    if not getattr(detector, "environments_", ()):
        msg = "No environments found in model"
        raise ConfigurationError(
            msg,
            hint="Environments are set up during fit(). Either fit the model first, or check that position data was provided",
        )
    position = np.concatenate(state_bin_positions(detector), axis=0)
    states = np.asarray(state_space.state_names)
    # The bins the model computes, in the order of the full grid's.
    state_ind = state_space.state_ind[is_track_interior]

    # Returned provenance must survive reuse or mutation of caller inputs.
    bin_edges = np.array(time_edges, copy=True)
    saved_missing = (
        np.zeros(len(time), dtype=bool)
        if is_missing is None
        else np.array(is_missing, dtype=bool, copy=True)
    )
    coords = {
        "time": time,
        "time_bin_start": ("time", bin_edges[:-1]),
        "time_bin_end": ("time", bin_edges[1:]),
        "time_bin_width": ("time", np.diff(bin_edges)),
        "time_bin_end_inclusive": ("time", np.arange(len(time)) == len(time) - 1),
        "is_missing": (
            "time",
            saved_missing,
        ),
        "states": states,
        "environments": ("states", environment_names),
        "encoding_groups": ("states", encoding_group_names),
        **state_bin_coordinates(
            states[state_ind],
            position[is_track_interior],
            get_position_dim_names(position.shape[1]),
            state_ind,
            np.asarray(environment_names)[state_ind],
        ),
        PLACE_BIN_COORD: (
            "state_bins",
            place_bin_indices(state_space.state_ind, position)[is_track_interior],
        ),
    }

    attrs = {
        "marginal_log_likelihoods": np.atleast_1d(
            np.asarray(marginal_log_likelihoods, dtype=np.float64)
        ),
        "time_bin_convention": "left_closed_right_open_final_closed",
        "non_local_detector_version": _PACKAGE_VERSION,
        "time_units": "seconds",
        STATE_BINS_LAYOUT_ATTR: TRACK_INTERIOR_LAYOUT,
    }

    data_vars = {
        "acausal_posterior": acausal_posterior,
        "acausal_state_probabilities": acausal_state_probabilities,
        "log_likelihood": log_likelihood,
        "causal_posterior": causal_posterior,
        "causal_state_probabilities": causal_state_probabilities,
        "predictive_state_probabilities": predictive_state_probabilities,
        "predictive_posterior": predictive_posterior,
    }

    results = xr.Dataset(
        data_vars={
            # Device arrays come to the host here, without a copy where the
            # host already holds them.
            name: (("time", "state_bins"), np.asarray(values, dtype=np.float32))
            if name in _STATE_BINS_VARIABLES
            else (("time", "states"), values)
            for name, values in data_vars.items()
            if values is not None
        },
        coords=coords,
        attrs=attrs,
    )

    return results.squeeze(
        dim=[
            dim
            for dim, size in results.sizes.items()
            if size == 1 and dim not in {"time", "state_bins"}
        ]
    )


def convert_seq_to_df(
    detector: "_DetectorBase", sequence_ind: np.ndarray, time: np.ndarray
) -> pd.DataFrame:
    """Convert the sequence indices to a DataFrame.

    Parameters
    ----------
    detector : _DetectorBase
        Fitted detector whose state space labels the sequence.
    sequence_ind : np.ndarray, shape (n_time,)
        Most likely sequence indices.
    time : np.ndarray, shape (n_time,)
        Time of each sequence index.

    Returns
    -------
    results : pd.DataFrame, shape (n_time, n_cols)
    """
    position_blocks = state_bin_positions(detector)
    environment_names_blocks: list[Any] = []
    encoding_group_names_blocks: list[Any] = []
    state_space = detector.state_space_
    for state, (obs, block) in enumerate(
        zip(state_space.observation_models, position_blocks, strict=True)
    ):
        placed = state_space.has_place_bins(state)
        environment_names_blocks.append(
            [obs.environment_name if placed else None] * len(block)
        )
        encoding_group_names_blocks.append(
            [obs.encoding_group if placed else None] * len(block)
        )

    position = np.concatenate(position_blocks, axis=0)
    environment_names = np.concatenate(environment_names_blocks, axis=0)
    encoding_group_names = np.concatenate(encoding_group_names_blocks, axis=0)

    states = np.asarray(state_space.state_names)
    position_names = get_position_dim_names(position.shape[1])
    state_bins = pd.DataFrame(
        {
            "state": states[state_space.state_ind],
            **dict(zip(position_names, position.T, strict=False)),
            "environment": environment_names,
            "encoding_group_names": encoding_group_names,
        }
    ).iloc[state_space.is_track_interior]

    return state_bins.iloc[sequence_ind].set_index(pd.Index(time, name="time"))
