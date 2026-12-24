"""Write a model file whose track has arms that touch in the 1-D layout.

Run with the package of main 9e25c50f, the last main that fitted such a track::

    python generate_touching_arms_model.py OUT_DIR COMMIT

The files were generated on Linux x86-64 on 2026-12-23, with the commit and
versions in ``VERSION.json``.

``touching_arms.nld`` is a two-state ``ContFragSortedSpikesClassifier`` with
``sorted_spikes_kde`` on a T-shaped track laid out without gaps: the well at
the end of one arm has the linear position of the junction where the next arm
starts. ``recording.npz`` holds its recording and its own decode of the first
40 samples.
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
NODES = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (20.0, 20.0)]
EDGES = [(0, 1), (1, 2), (1, 3)]


def environment(edge_spacing: float | list[float]) -> nld.Environment:
    return nld.Environment(
        track_graph=make_track_graph(NODES, EDGES),
        edge_order=EDGES,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    )


def simulate() -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Two laps past the wells of the three arms, with a cell at each node."""
    rng = np.random.default_rng(0)
    places = np.asarray(NODES)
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


def detector(edge_spacing: float | list[float]) -> nld.ContFragSortedSpikesClassifier:
    return nld.ContFragSortedSpikesClassifier(
        environments=environment(edge_spacing),
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=SAMPLING_FREQUENCY,
    )


def decode(
    model: nld.ContFragSortedSpikesClassifier,
    time: np.ndarray,
    position: np.ndarray,
    spike_times: list[np.ndarray],
) -> np.ndarray:
    """Acausal posterior of the first 40 samples, shape (40, n_state_bins)."""
    return model.predict(
        spike_times, time_edges=TIME_EDGES, position=position, position_time=time
    ).acausal_posterior.values


def main(out: Path, commit: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    time, position, spike_times = simulate()
    model = detector(0.0).fit(time, position, spike_times)
    model.save_model(out / "touching_arms.nld")
    np.savez_compressed(
        out / "recording.npz",
        time=time,
        position=position,
        posterior=decode(model, time, position, spike_times),
        **{f"spikes_{cell}": times for cell, times in enumerate(spike_times)},
    )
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
