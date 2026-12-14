"""Small detectors whose full grids hold bins off the track interior.

Each case returns ``(model, fit_kwargs, predict_kwargs)`` for a detector
whose environments have place bins the model does not compute, so the layout
of its results (which state bins they list) can be told from the padded one.
"""

import networkx as nx
import numpy as np

from non_local_detector import (
    ClusterlessDecoder,
    DiscreteStationaryDiagonal,
    Environment,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
)

# Decode bins per second of every case.
RATE = 50.0
CASES = ("track_graph", "open_field", "decoder", "two_environments")
# ``transition_representation`` that runs each case's EM on a structured
# operator: a track graph's random walk has none, and gets a dense block
# inside one with "auto".
STRUCTURED_REPRESENTATION = {
    "track_graph": "auto",
    "open_field": "structured",
    "decoder": "structured",
    "two_environments": "structured",
}


def _track_graph():
    """Two 20 cm arms at a right angle, laid out with a 6 cm gap between them.

    The gap's place bins are off the track, between the arms' bins.
    """
    rng = np.random.default_rng(9)
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(20.0, 0.0))
    graph.add_node(2, pos=(20.0, 20.0))
    graph.add_edge(0, 1, distance=20.0, edge_id=0)
    graph.add_edge(1, 2, distance=20.0, edge_id=1)
    time = np.linspace(0, 6, 301)
    linear = 20 + 19 * np.sin(time)
    position = np.column_stack(
        (np.minimum(linear, 20.0), np.clip(linear - 20.0, 0.0, None))
    )
    spike_times = [
        np.sort(
            time[rng.poisson(40 * np.exp(-((linear - center) ** 2) / 20) / RATE) > 0]
        )
        for center in (8.0, 32.0)
    ]
    model = NonLocalSortedSpikesDetector(
        environments=Environment(
            place_bin_size=2.0,
            track_graph=graph,
            edge_order=[(0, 1), (1, 2)],
            edge_spacing=6.0,
        ),
        sampling_frequency=RATE,
    )
    data = {"position_time": time, "position": position, "spike_times": spike_times}
    return model, data, {**data, "time_edges": np.linspace(0, 6, 301)}


def _open_field_data():
    time = np.linspace(0, 2, 101)
    position = np.column_stack((5 + 3 * np.sin(3 * time), 5 + 3 * np.cos(3 * time)))
    return time, position


def _open_field_environment():
    """A 7 x 7 grid whose border, one inner bin and one whole column are off track.

    The column is the second of the inner ones, so the first two y positions
    of the bins on the track are two bin widths apart.
    """
    mask = np.zeros((7, 7), dtype=bool)
    mask[1:6, 1:6] = True
    mask[4, 4] = False
    mask[:, 2] = False
    return Environment(
        place_bin_size=2, position_range=((0, 10), (0, 10)), is_track_interior=mask
    )


def _open_field():
    """Four states, two of them without a position, on a 2-D grid with holes."""
    time, position = _open_field_data()
    spikes = {
        "spike_times": [np.array([0.1, 0.3, 0.8, 1.2, 1.9])],
        "spike_waveform_features": [np.arange(10.0).reshape(5, 2)],
    }
    model = NonLocalClusterlessDetector(
        environments=_open_field_environment(),
        infer_track_interior=False,
        sampling_frequency=RATE,
    )
    data = {"position_time": time, "position": position, **spikes}
    return model, data, {**data, "time_edges": np.linspace(0, 2, 101)}


def _decoder():
    """One state on the 2-D grid with holes."""
    time, position = _open_field_data()
    spikes = {
        "spike_times": [np.array([0.1, 0.3, 0.8, 1.2, 1.9])],
        "spike_waveform_features": [np.arange(10.0).reshape(5, 2)],
    }
    model = ClusterlessDecoder(
        environments=_open_field_environment(),
        infer_track_interior=False,
        sampling_frequency=RATE,
    )
    data = {"position_time": time, "position": position, **spikes}
    return model, data, {**data, "time_edges": np.linspace(0, 2, 101)}


def _two_environments():
    """One state per environment; the grids differ in size and in their gaps.

    Each environment's grid spans more than the animal visits, and the
    animal skips the middle of the second, so both have off-track bins.
    """
    rng = np.random.default_rng(0)
    n_samples = 200
    time = np.arange(2 * n_samples) / RATE
    labels = np.repeat(["env1", "env2"], n_samples)
    phase = 2 * np.pi * np.arange(n_samples) / 73
    position = np.concatenate(
        [
            30 + 18 * np.sin(phase),
            np.where(np.sin(phase) > 0, 8 + 6 * np.sin(phase), 52 + 6 * np.sin(phase)),
        ]
    )
    rates = 0.5 + 20 * np.exp(
        -0.5 * ((position[:, None] - np.array([20.0, 40.0, 10.0])) / 5.0) ** 2
    )
    spike_times = [
        time[rng.poisson(rates[:, cell] / RATE) > 0] for cell in range(rates.shape[1])
    ]
    model = MultiEnvironmentSortedSpikesClassifier(
        environments=[
            Environment(
                environment_name="env1", place_bin_size=4.0, position_range=((0, 60),)
            ),
            Environment(
                environment_name="env2", place_bin_size=4.0, position_range=((0, 76),)
            ),
        ],
        discrete_transition_type=DiscreteStationaryDiagonal(
            diagonal_values=np.array([0.98, 0.98])
        ),
        sampling_frequency=RATE,
    )
    data = {"position_time": time, "position": position, "spike_times": spike_times}
    return (
        model,
        {**data, "environment_labels": labels},
        {**data, "time_edges": np.append(time, time[-1] + 1 / RATE) - 0.5 / RATE},
    )


_BUILDERS = {
    "track_graph": _track_graph,
    "open_field": _open_field,
    "decoder": _decoder,
    "two_environments": _two_environments,
}


def build_case(name):
    """An unfitted detector of case ``name`` with its fit and predict arguments.

    Returns
    -------
    model : detector
    fit_kwargs : dict
    predict_kwargs : dict
    """
    return _BUILDERS[name]()
