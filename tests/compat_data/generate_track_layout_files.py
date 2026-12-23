"""Write model files whose track edges were laid out by their stored distances.

Run with the package of main 9e25c50f, the last main that did so::

    python generate_track_layout_files.py OUT_DIR COMMIT

The files were generated on Linux x86-64 on 2026-12-23, with the commit and
versions in ``VERSION.json``.

Each is a two-state ``ContFragSortedSpikesClassifier`` with
``sorted_spikes_kde`` on a track of three arms, saved by ``save_model``:

``exact``
    No gaps and exact edge distances: a new grid has the same bins, but
    samples at the end of an arm were counted on the next arm.
``long``
    No gaps and one distance stored 0.01 too long: 31 bins, one of them 0.01
    wide, where a new grid has 30.
``steep``
    No gaps and a nearly vertical arm: 77 bins, where a new grid has 76.
``overlap``
    A 5 gap and a distance stored 10 too short: bins of negative width, which
    a new grid refuses.

``*_uniform.nld`` have ``Uniform`` transitions only and ``*_empirical.nld`` an
``EmpiricalMovement``. ``inputs.npz`` holds the recording on each track (``t``
and ``steep``) and ``reference.npz`` each model's own decode of its first 40
samples.
"""

import json
import platform
import sys
from itertools import pairwise
from pathlib import Path

import jax
import numpy as np
from track_linearization import make_track_graph

import non_local_detector as nld

SAMPLING_FREQUENCY = 100.0
TIME_EDGES = np.arange(41) / SAMPLING_FREQUENCY
T_NODES = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (20.0, 20.0)]
T_EDGES = [(0, 1), (1, 2), (1, 3)]
STEEP_NODES = [(950.0, 50.0), (1000.0, 50.0), (1000.0, 100.0), (1000.005, 0.0)]
STEEP_EDGES = [(0, 1), (1, 2), (3, 1)]
# Nodes, edges, spacing and the stored distance of the second edge.
LAYOUTS = {
    "exact": (T_NODES, T_EDGES, 0.0, 20.0),
    "long": (T_NODES, T_EDGES, 0.0, 20.01),
    "steep": (STEEP_NODES, STEEP_EDGES, 0.0, 50.0),
    "overlap": (T_NODES, T_EDGES, 5.0, 10.0),
}


def environment(layout: str) -> nld.Environment:
    nodes, edges, edge_spacing, distance = LAYOUTS[layout]
    track_graph = make_track_graph(nodes, edges)
    track_graph.edges[edges[1]]["distance"] = distance
    return nld.Environment(
        track_graph=track_graph,
        edge_order=edges,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    )


def simulate(nodes: list) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Two laps past the wells of the three arms, with a cell at each node."""
    rng = np.random.default_rng(0)
    places = np.asarray(nodes)
    arms = places - places[1]
    lengths = np.linalg.norm(arms, axis=1, keepdims=True)
    lengths[1] = 1.0
    beyond = places + 1.5 * arms / lengths
    stops = beyond[[0, 1, 2, 2, 1, 3, 3, 1, 0]]
    lap = np.concatenate([np.linspace(a, b, 50) for a, b in pairwise(stops)])
    position = np.tile(lap, (2, 1)) + rng.normal(0.0, 0.3, (2 * len(lap), 2))
    time = np.arange(len(position)) / SAMPLING_FREQUENCY
    distance = np.linalg.norm(position[:, None] - places, axis=-1)
    rates = 1.0 + 40.0 * np.exp(-0.5 * (distance / 8.0) ** 2)
    is_spike = rng.random(rates.shape) < rates / SAMPLING_FREQUENCY
    return time, position, [time[cell] for cell in is_spike.T]


def detector(
    layout: str, transition: nld.Uniform | nld.EmpiricalMovement
) -> nld.ContFragSortedSpikesClassifier:
    return nld.ContFragSortedSpikesClassifier(
        environments=environment(layout),
        continuous_transition_types=[
            [transition, nld.Uniform()],
            [nld.Uniform(), nld.Uniform()],
        ],
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=SAMPLING_FREQUENCY,
    )


def main(out: Path, commit: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    inputs, reference = {}, {}
    for layout, (nodes, *_) in LAYOUTS.items():
        time, position, spike_times = simulate(nodes)
        track = "steep" if layout == "steep" else "t"
        inputs[f"{track}_time"] = time
        inputs[f"{track}_position"] = position
        for cell, times in enumerate(spike_times):
            inputs[f"{track}_spikes_{cell}"] = times
        for name, transition in (
            ("uniform", nld.Uniform()),
            ("empirical", nld.EmpiricalMovement()),
        ):
            model = detector(layout, transition).fit(time, position, spike_times)
            model.save_model(out / f"{layout}_{name}.nld")
            reference[f"{layout}_{name}"] = model.predict(
                spike_times,
                time_edges=TIME_EDGES,
                position=position,
                position_time=time,
            ).acausal_posterior.values
    np.savez_compressed(out / "inputs.npz", **inputs)
    np.savez_compressed(out / "reference.npz", **reference)
    version = {
        "commit": commit,
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "numpy": np.__version__,
        "jax": jax.__version__,
    }
    (out / "VERSION.json").write_text(json.dumps(version, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
