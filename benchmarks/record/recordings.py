"""Recordings for the benchmark record, and their cross-validation folds.

``load`` returns a ``Recording``: tracking (head position and speed), spike
times (with marks for clusterless recordings) and the track graph. Three
loaders read real recordings on ``/cumulus``; two build small simulated
sessions (a linear track with place-tuned units) that run on a laptop CPU.

Every recording is decoded on one grid of uniform bins at
``SAMPLING_FREQUENCY`` from its first tracking sample (``time_edges``). Fold
``k`` of ``N_FOLDS`` holds out the ``k``-th contiguous fifth of the grid
(``heldout_rows``), so every bin is held out by exactly one fold.
``fit_inputs`` gives a fold's fit the whole recording with the held-out
bins' tracking samples, and the sample on each side of them, out of
``is_training``; ``decode_inputs`` selects the spikes of a run of bins
half-open, ``[start edge, stop edge)``. A recording whose tracking stops
(RS58) declares its continuous-tracking intervals, and both pass them on.
"""

import hashlib
import itertools
import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from numpy.typing import NDArray

# Decode bins per second: the detectors' default ``sampling_frequency``.
SAMPLING_FREQUENCY = 500.0
# Tracking samples faster than this (cm/s) train the encoding models, and
# held-out bins faster than this are scored.
SPEED_THRESHOLD = 4.0
# Cross-validation folds: each holds out one contiguous fifth of the grid.
N_FOLDS = 5
# A step between tracking samples longer than this many median steps is a
# gap in tracking: 1.5 is halfway between a regular step and one missed sample.
TRACKING_GAP_STEPS = 1.5


@dataclass(frozen=True)
class Recording:
    """One recording's inputs.

    Attributes
    ----------
    position_time : NDArray, shape (n_samples,)
        Tracking timestamps in seconds, increasing.
    position : NDArray, shape (n_samples, 2)
        Head position in cm.
    speed : NDArray, shape (n_samples,)
        Head speed in cm/s.
    spike_times : list of NDArray
        One array of spike times (s) per unit or electrode.
    spike_waveform_features : list of NDArray or None
        Marks of each electrode's spikes, shape (n_spikes, n_features); None
        for sorted spikes.
    track_graph : networkx.Graph
        Track graph for the linearized ("track") environment.
    edge_order : list of tuple of int
        Order of the graph's edges along the linearized track.
    edge_spacing : float or list of float
        Gaps (cm) between consecutive edges on the linearized track.
    place_bin_size : float or None
        The recording's own position bin size in cm (for the track and the
        2-D environment), used when the case sets none; None when the file
        has none.
    sha256 : str
        SHA-256 of the recording file, or of a simulated session's arrays.
    valid_position_intervals : NDArray, shape (n_intervals, 2), or None
        Continuous-tracking intervals in seconds (``tracking_intervals``),
        passed to ``fit``, ``estimate_parameters`` and ``predict``; None
        passes none, for uniformly sampled tracking.
    """

    position_time: NDArray[np.float64]
    position: NDArray[np.float64]
    speed: NDArray[np.float64]
    spike_times: list[NDArray[np.float64]]
    spike_waveform_features: list[NDArray[Any]] | None
    track_graph: nx.Graph
    edge_order: list[tuple[int, ...]]
    edge_spacing: float | list[float]
    place_bin_size: float | None
    sha256: str
    valid_position_intervals: NDArray[np.float64] | None = None


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in 16 MiB blocks.

    Parameters
    ----------
    path : str or Path
        The file.

    Returns
    -------
    digest : str
        Hex digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while block := file.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def _track_graph(
    node_positions: NDArray[np.float64],
    edges: NDArray[np.int64],
    distances: NDArray[np.float64] | None = None,
    node_ids: NDArray[np.int64] | None = None,
) -> nx.Graph:
    """Track graph with ``pos`` on nodes and ``distance``/``edge_id`` on edges.

    Parameters
    ----------
    node_positions : NDArray, shape (n_nodes, 2)
        Node coordinates in cm.
    edges : NDArray, shape (n_edges, 2)
        Node ids of each edge.
    distances : NDArray, shape (n_edges,), optional
        Edge lengths; by default the Euclidean distance between the nodes.
    node_ids : NDArray, shape (n_nodes,), optional
        Node ids; by default ``0 .. n_nodes - 1``.

    Returns
    -------
    graph : networkx.Graph
    """
    node_ids = np.arange(len(node_positions)) if node_ids is None else node_ids
    graph = nx.Graph()
    for node, position in zip(node_ids, node_positions, strict=True):
        graph.add_node(int(node), pos=tuple(float(value) for value in position))
    positions = dict(zip(node_ids.tolist(), node_positions, strict=True))
    for edge_id, (u, v) in enumerate(edges):
        distance = (
            float(np.linalg.norm(positions[int(u)] - positions[int(v)]))
            if distances is None
            else float(distances[edge_id])
        )
        graph.add_edge(int(u), int(v), distance=distance, edge_id=edge_id)
    return graph


def tracking_intervals(position_time: NDArray[np.float64]) -> NDArray[np.float64]:
    """Continuous-tracking intervals: the samples, split at gaps in time.

    A step longer than ``TRACKING_GAP_STEPS`` median steps ends one interval
    and starts the next. Each interval runs from its first sample to its last.
    ``predict`` decodes a bin as missing when it owns a time more than half a
    sample outside every interval, so the bins inside a gap decode as missing
    and those within half a sample of its samples do not.

    Parameters
    ----------
    position_time : NDArray, shape (n_samples,)
        Tracking timestamps in seconds, increasing.

    Returns
    -------
    intervals : NDArray, shape (n_intervals, 2)
        ``(start, stop)`` in seconds, in time order.
    """
    steps = np.diff(position_time)
    gaps = np.flatnonzero(steps > TRACKING_GAP_STEPS * np.median(steps))
    first = position_time[np.concatenate(([0], gaps + 1))]
    last = position_time[np.concatenate((gaps, [len(position_time) - 1]))]
    return np.column_stack((first, last))


def _load_j16_sorted(path: str) -> Recording:
    """j16 sorted units (``.npz`` written for the 2026-12-13 real-data checks)."""
    with np.load(path, allow_pickle=False) as data:
        offsets = data["spike_offsets"]
        flat = data["spike_times"]
        return Recording(
            position_time=np.asarray(data["position_time"], dtype=np.float64),
            position=np.column_stack(
                (data["head_position_x"], data["head_position_y"])
            ).astype(np.float64),
            speed=np.asarray(data["head_speed"], dtype=np.float64),
            spike_times=[
                np.asarray(flat[start:stop], dtype=np.float64)
                for start, stop in itertools.pairwise(offsets)
            ],
            spike_waveform_features=None,
            track_graph=_track_graph(
                data["track_node_positions"],
                data["track_edges"],
                distances=data["track_edge_distance"],
                node_ids=data["track_nodes"],
            ),
            edge_order=[tuple(map(int, edge)) for edge in data["linear_edge_order"]],
            edge_spacing=float(data["linear_edge_spacing"]),
            place_bin_size=None,
            sha256=file_sha256(path),
        )


def _load_wilbur_tetrodes(path: str) -> Recording:
    """Wilbur tetrode marks (pickled decoding inputs exported from Spyglass).

    The pickle also holds detector and algorithm parameters captured from the
    Spyglass decode; they are not used, so the cases run the package defaults.
    """
    with Path(path).open("rb") as file:
        inputs = pickle.load(file)
    position_info = inputs["position_info"]
    return Recording(
        position_time=position_info.index.to_numpy(dtype=np.float64),
        position=position_info[["head_position_x", "head_position_y"]].to_numpy(
            dtype=np.float64
        ),
        speed=position_info["head_speed"].to_numpy(dtype=np.float64),
        spike_times=[
            np.asarray(times, dtype=np.float64) for times in inputs["spike_times"]
        ],
        spike_waveform_features=[
            np.asarray(marks) for marks in inputs["spike_waveform_features"]
        ],
        track_graph=inputs["track_graph"],
        edge_order=[tuple(map(int, edge)) for edge in inputs["linear_edge_order"]],
        edge_spacing=inputs["linear_edge_spacing"],
        place_bin_size=float(inputs["place_bin_size_1d"]),
        sha256=file_sha256(path),
    )


def _load_rs58_probe(path: str) -> Recording:
    """RS58 epoch 6 probe marks, DLC position and W-track graph.

    The cache written by ``/cumulus/edeno/lowocc/rs58/rs58_cache.py``: one
    stream per sort group (``times_{i}``, ``marks_{i}``, channel amplitudes),
    with no contact geometry. Tracking is 30 Hz with one 0.62 s gap near the
    start, so the recording declares its ``tracking_intervals``.
    """
    with np.load(path, allow_pickle=False) as data:
        n_streams = len(data["sort_groups"])
        position_time = np.asarray(data["time"], dtype=np.float64)
        return Recording(
            position_time=position_time,
            position=np.asarray(data["xy"], dtype=np.float64),
            speed=np.asarray(data["speed"], dtype=np.float64),
            spike_times=[
                np.asarray(data[f"times_{i}"], dtype=np.float64)
                for i in range(n_streams)
            ],
            spike_waveform_features=[
                np.asarray(data[f"marks_{i}"]) for i in range(n_streams)
            ],
            track_graph=_track_graph(data["node_positions"], data["edges"]),
            edge_order=[tuple(map(int, edge)) for edge in data["linear_edge_order"]],
            edge_spacing=data["linear_edge_spacing"].tolist(),
            place_bin_size=None,
            sha256=file_sha256(path),
            valid_position_intervals=tracking_intervals(position_time),
        )


# Simulated sessions: a 100 cm linear track, laps of 4 s running at 25 cm/s
# and 1 s pauses at each end, 500 Hz tracking, place-tuned Poisson units. The
# head drifts up to 3 cm across the track, slowly enough that pauses stay
# below the running threshold, so a 2-D grid of it is not flat.
_SIMULATED_SAMPLES = 10_002  # 10,001 decode bins: not a multiple of five
_TRACK_LENGTH = 100.0
_RUN_SECONDS = 4.0
_PAUSE_SECONDS = 1.0
_N_PLACE_CELLS = 16
_N_ELECTRODES = 4
_N_MARK_FEATURES = 4


def _simulated_session(*, clusterless: bool) -> Recording:
    """Simulate a small session; clusterless puts 4 cells on each of 4 tetrodes.

    Parameters
    ----------
    clusterless : bool
        Group the cells into electrodes with amplitude marks.

    Returns
    -------
    recording : Recording
    """
    rng = np.random.default_rng(20261215)
    dt = 1 / SAMPLING_FREQUENCY
    position_time = np.arange(_SIMULATED_SAMPLES, dtype=np.float64) * dt
    lap = 2 * (_RUN_SECONDS + _PAUSE_SECONDS)
    phase = position_time % lap
    out = np.clip(phase / _RUN_SECONDS, 0.0, 1.0)
    back = np.clip((phase - _RUN_SECONDS - _PAUSE_SECONDS) / _RUN_SECONDS, 0.0, 1.0)
    x = _TRACK_LENGTH * (out - back)
    y = 3.0 * np.sin(2 * np.pi * position_time / 10.0)
    speed = np.hypot(np.gradient(x, position_time), np.gradient(y, position_time))

    centers = np.linspace(5.0, _TRACK_LENGTH - 5.0, _N_PLACE_CELLS)
    rates = 0.5 + 20.0 * np.exp(-0.5 * ((x[:, None] - centers) / 6.0) ** 2)
    counts = rng.poisson(rates * dt)  # (n_samples, n_cells)
    cell_spikes = [
        np.sort(
            np.repeat(position_time, counts[:, cell])
            + rng.uniform(0.0, dt, counts[:, cell].sum())
        )
        for cell in range(_N_PLACE_CELLS)
    ]
    if clusterless:
        spike_times, features = [], []
        cells_per_electrode = _N_PLACE_CELLS // _N_ELECTRODES
        for electrode in range(_N_ELECTRODES):
            cells = range(
                electrode * cells_per_electrode, (electrode + 1) * cells_per_electrode
            )
            times = np.concatenate([cell_spikes[cell] for cell in cells])
            amplitudes = rng.uniform(
                50.0, 300.0, (cells_per_electrode, _N_MARK_FEATURES)
            )
            marks = np.concatenate(
                [
                    amplitudes[i]
                    + rng.normal(0.0, 10.0, (len(cell_spikes[cell]), _N_MARK_FEATURES))
                    for i, cell in enumerate(cells)
                ]
            )
            order = np.argsort(times, kind="stable")
            spike_times.append(times[order])
            features.append(marks[order])
    else:
        spike_times, features = cell_spikes, None

    digest = hashlib.sha256()
    for array in [position_time, x, y, *spike_times, *(features or [])]:
        digest.update(np.ascontiguousarray(array).tobytes())
    return Recording(
        position_time=position_time,
        position=np.column_stack((x, y)),
        speed=speed,
        spike_times=spike_times,
        spike_waveform_features=features,
        track_graph=_track_graph(
            np.array([[0.0, 0.0], [_TRACK_LENGTH, 0.0]]), np.array([[0, 1]])
        ),
        edge_order=[(0, 1)],
        edge_spacing=0.0,
        place_bin_size=2.0,
        sha256=digest.hexdigest(),
    )


LOADERS: dict[str, Callable[[str], Recording]] = {
    "j16_sorted": _load_j16_sorted,
    "wilbur_tetrodes": _load_wilbur_tetrodes,
    "rs58_probe": _load_rs58_probe,
}
SIMULATED = {
    "simulated_sorted": lambda: _simulated_session(clusterless=False),
    "simulated_clusterless": lambda: _simulated_session(clusterless=True),
}


def load(recording: str, path: str | None) -> Recording:
    """Load a recording by its name in the case list.

    Parameters
    ----------
    recording : str
        A key of ``LOADERS`` (with ``path``) or ``SIMULATED`` (without).
    path : str or None
        The recording file, for a real recording.

    Returns
    -------
    recording : Recording
    """
    if recording in SIMULATED:
        return SIMULATED[recording]()
    if path is None:
        msg = f"recording {recording!r} needs a path"
        raise ValueError(msg)
    return LOADERS[recording](path)


def environment_kwargs(
    recording: Recording, environment: str, place_bin_size: float | None
) -> dict[str, Any]:
    """``Environment`` arguments: the linearized track or a 2-D grid.

    Parameters
    ----------
    recording : Recording
        The recording.
    environment : {"track", "2d"}
        The track graph, or a 2-D grid of the head position with an inferred
        track interior.
    place_bin_size : float or None
        Position bin size in cm; None uses the recording's own.

    Returns
    -------
    kwargs : dict

    Raises
    ------
    ValueError
        If neither the case nor the recording gives a bin size.
    """
    if place_bin_size is None:
        place_bin_size = recording.place_bin_size
    if place_bin_size is None:
        msg = "the recording has no place_bin_size of its own; the case must set one"
        raise ValueError(msg)
    if environment == "2d":
        return {"place_bin_size": place_bin_size}
    return {
        "track_graph": recording.track_graph,
        "edge_order": recording.edge_order,
        "edge_spacing": recording.edge_spacing,
        "place_bin_size": place_bin_size,
    }


def time_edges(position_time: NDArray[np.float64]) -> NDArray[np.float64]:
    """Whole decode bins at ``SAMPLING_FREQUENCY`` from the first tracking sample.

    Parameters
    ----------
    position_time : NDArray, shape (n_samples,)
        Tracking timestamps in seconds.

    Returns
    -------
    edges : NDArray, shape (n_bins + 1,)
        The last edge is at or before the last tracking sample.
    """
    n_bins = int(
        np.floor((position_time[-1] - position_time[0]) * SAMPLING_FREQUENCY + 1e-9)
    )
    return np.asarray(
        position_time[0] + np.arange(n_bins + 1) / SAMPLING_FREQUENCY,
        dtype=np.float64,
    )


def heldout_rows(n_bins: int, fold: int) -> slice:
    """Return the bins fold ``fold`` holds out: its fifth of the decode grid.

    Fold ``k`` of ``N_FOLDS`` holds out ``[k * n_bins // N_FOLDS, (k + 1) *
    n_bins // N_FOLDS)``, so the folds are contiguous, in time order, and
    hold out every bin exactly once.

    Parameters
    ----------
    n_bins : int
        Bins in the decode grid.
    fold : int
        0 .. ``N_FOLDS`` - 1.

    Returns
    -------
    rows : slice
        The held-out bins.
    """
    return slice(fold * n_bins // N_FOLDS, (fold + 1) * n_bins // N_FOLDS)


def _spikes_between(
    recording: Recording, start: float, stop: float
) -> dict[str, list[NDArray[Any]]]:
    """Spike times (and marks) in ``[start, stop)``."""
    selected: dict[str, list[NDArray[Any]]] = {"spike_times": []}
    if recording.spike_waveform_features is not None:
        selected["spike_waveform_features"] = []
    for electrode, times in enumerate(recording.spike_times):
        keep = (times >= start) & (times < stop)
        selected["spike_times"].append(times[keep])
        if recording.spike_waveform_features is not None:
            selected["spike_waveform_features"].append(
                recording.spike_waveform_features[electrode][keep]
            )
    return selected


def fit_inputs(
    recording: Recording, edges: NDArray[np.float64], heldout: slice
) -> dict[str, Any]:
    """``fit`` (or ``estimate_parameters``) arguments for one fold.

    The whole recording's tracking samples and spikes. The samples faster
    than ``SPEED_THRESHOLD`` train the encoding models, except those in the
    held-out bins, ``[edges[heldout.start], edges[heldout.stop])``, and the
    sample on each side of them: a spike takes the training weight
    interpolated from its two bracketing samples, so with the neighbours out
    no spike inside the held-out bins has any.

    Parameters
    ----------
    recording : Recording
        The recording.
    edges : NDArray, shape (n_bins + 1,)
        The recording's decode grid (``time_edges``).
    heldout : slice
        The fold's held-out bins (``heldout_rows``).

    Returns
    -------
    kwargs : dict
        ``position_time``, ``position``, ``spike_times``, marks for a
        clusterless recording, ``is_training``, and the recording's
        ``valid_position_intervals`` when it declares them.
    """
    time = recording.position_time
    outside = np.ones(len(time), dtype=bool)
    # From the last sample before the held-out bins to the first at or after
    # their end.
    first = max(int(np.searchsorted(time, edges[heldout.start], side="left")) - 1, 0)
    last = int(np.searchsorted(time, edges[heldout.stop], side="left"))
    outside[first : last + 1] = False
    speed = recording.speed
    inputs: dict[str, Any] = {
        "position_time": time,
        "position": recording.position,
        "spike_times": list(recording.spike_times),
        "is_training": np.isfinite(speed) & (speed > SPEED_THRESHOLD) & outside,
    }
    if recording.spike_waveform_features is not None:
        inputs["spike_waveform_features"] = list(recording.spike_waveform_features)
    if recording.valid_position_intervals is not None:
        inputs["valid_position_intervals"] = recording.valid_position_intervals
    return inputs


def _tracking_indices(recording: Recording, start: float, stop: float) -> slice:
    """Tracking samples in ``[start, stop]`` plus one on each side, where present."""
    first = max(
        int(np.searchsorted(recording.position_time, start, side="right")) - 1, 0
    )
    last = min(
        int(np.searchsorted(recording.position_time, stop, side="left")) + 1,
        len(recording.position_time),
    )
    return slice(first, last)


def decode_inputs(
    recording: Recording, edges: NDArray[np.float64], rows: slice
) -> dict[str, Any]:
    """``predict`` (or ``estimate_parameters``) arguments for the bins ``rows``.

    Parameters
    ----------
    recording : Recording
        The recording.
    edges : NDArray, shape (n_bins + 1,)
        The recording's decode grid (``time_edges``).
    rows : slice
        The bins of the part.

    Returns
    -------
    kwargs : dict
        ``time_edges`` of the rows, their spikes (and marks), the tracking
        samples that cover them, and the recording's
        ``valid_position_intervals`` when it declares them: bins in a gap
        then decode as missing instead of on a position interpolated across
        it.
    """
    window_edges = edges[rows.start : rows.stop + 1]
    tracking = _tracking_indices(recording, window_edges[0], window_edges[-1])
    inputs = {
        "time_edges": window_edges,
        **_spikes_between(recording, window_edges[0], window_edges[-1]),
        "position_time": recording.position_time[tracking],
        "position": recording.position[tracking],
    }
    if recording.valid_position_intervals is not None:
        inputs["valid_position_intervals"] = recording.valid_position_intervals
    return inputs


def animal_at_bins(
    recording: Recording, window_edges: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Head position and speed interpolated at the bin centers.

    Parameters
    ----------
    recording : Recording
        The recording.
    window_edges : NDArray, shape (n_bins + 1,)
        Edges of the decoded bins.

    Returns
    -------
    position : NDArray, shape (n_bins, 2)
    speed : NDArray, shape (n_bins,)
        NaN where an interpolating sample is NaN.
    """
    centers = (window_edges[:-1] + window_edges[1:]) / 2
    position = np.column_stack(
        [
            np.interp(centers, recording.position_time, column)
            for column in recording.position.T
        ]
    )
    return position, np.interp(centers, recording.position_time, recording.speed)
