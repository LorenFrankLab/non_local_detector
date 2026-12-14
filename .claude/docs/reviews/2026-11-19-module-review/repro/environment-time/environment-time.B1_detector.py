"""environment-time.B1 (detector reach): what a public fit does with 1-based node labels.

Track: straight 10 cm edge, 2 cm bins, nodes labelled 1 and 2 (reference: 0 and 1).

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B1_detector.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
default SortedSpikesDecoder (RandomWalk block):
    labels (0, 1): fit and predict ok, 5 position bins (centres 1, 3, 5, 7, 9)
    labels (1, 2): fit raises ValueError: could not broadcast input array from
                   shape (5,) into shape (4,)
SortedSpikesDecoder(continuous_transition_types=[[Uniform()]]):
    labels (0, 1): ok, 5 position bins
    labels (1, 2): fit and predict run with no error and no warning about the
                   graph; the posterior has 4 position bins (centres 3, 5, 7, 9):
                   the first 2 cm of the track is not in the state space.
"""

import warnings

import networkx as nx
import numpy as np

from non_local_detector import SortedSpikesDecoder
from non_local_detector.continuous_state_transitions import Uniform
from non_local_detector.environment import Environment
from non_local_detector.time_edges import time_edges_from_centers


def straight_track(label_a, label_b):
    graph = nx.Graph()
    graph.add_node(label_a, pos=(0.0, 0.0))
    graph.add_node(label_b, pos=(10.0, 0.0))
    graph.add_edge(label_a, label_b, distance=10.0, edge_id=0)
    return graph


rng = np.random.default_rng(0)
n_time = 4000
time = np.arange(n_time) / 500.0
x = 5.0 + 5.0 * np.sin(2 * np.pi * time / 2.0)
position = np.stack([x, np.zeros(n_time)], axis=1)
# Three place cells with fields at 1, 5 and 9 cm.
spike_times = []
for center in (1.0, 5.0, 9.0):
    rate = 40.0 * np.exp(-0.5 * ((x - center) / 1.5) ** 2)
    spike_times.append(time[rng.random(n_time) < rate / 500.0])


def run(labels, transitions):
    kwargs = {}
    if transitions is not None:
        kwargs["continuous_transition_types"] = transitions
    detector = SortedSpikesDecoder(
        environments=[
            Environment(
                track_graph=straight_track(*labels),
                edge_order=[labels],
                edge_spacing=0.0,
                place_bin_size=2.0,
            )
        ],
        **kwargs,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            detector.fit(time, position, spike_times)
            results = detector.predict(
                spike_times=spike_times,
                time_edges=time_edges_from_centers(time),
                position=position,
                position_time=time,
            )
        except Exception as error:  # noqa: BLE001
            print(f"  labels {labels}: raised {type(error).__name__}: {error}")
            return
    environment = detector.environments_[0]
    posterior = results.acausal_posterior
    print(
        f"  labels {labels}: ok; bin centres {environment.place_bin_centers_.ravel()}, "
        f"posterior dims {dict(posterior.sizes)}; "
        f"graph-related warnings: "
        f"{[str(w.message)[:80] for w in caught if 'graph' in str(w.message).lower() or 'node' in str(w.message).lower()]}"
    )


print("default transitions (RandomWalk):")
run((0, 1), None)
run((1, 2), None)
print("continuous_transition_types=[[Uniform()]]:")
run((0, 1), [[Uniform()]])
run((1, 2), [[Uniform()]])
