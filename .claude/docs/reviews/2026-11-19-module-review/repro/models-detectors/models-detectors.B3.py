"""models-detectors.B3 -- environments that decode in different numbers of dimensions.

Claim: a detector with a track-graph environment (binned in 1-D) and an open
field (binned in 2-D) passes construction and fit; predict runs the whole
decode and then fails while labelling the results with a bare numpy error.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B3.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import traceback
import warnings

import networkx as nx
import numpy as np

import non_local_detector
from non_local_detector import (
    Environment,
    MultiEnvironmentSortedSpikesClassifier,
    time_edges_from_centers,
)
from non_local_detector import core

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")

rng = np.random.default_rng(0)
fs = 100.0
n_half = 3_000
time = np.arange(2 * n_half) / fs
labels = np.repeat(["env1", "env2"], n_half)

# env1: a straight 100 cm track along x, tracked in (x, y).
track_x = 50 + 49 * np.sin(2 * np.pi * time[:n_half] / 7.3)
track = np.column_stack([track_x, np.zeros(n_half)])
# env2: a 40 x 40 cm open field.
t2 = time[n_half:]
field = np.column_stack(
    [20 + 18 * np.sin(2 * np.pi * t2 / 5.1), 20 + 18 * np.cos(2 * np.pi * t2 / 3.7)]
)
position = np.vstack([track, field])

centers = np.array([20.0, 50.0, 80.0])
spike_times = []
for center in centers:
    rate = np.full(time.size, 0.5)
    rate[:n_half] += 20 * np.exp(-0.5 * ((track_x - center) / 6.0) ** 2)
    rate[n_half:] += 20 * np.exp(
        -0.5 * (((field[:, 0] - center / 3) / 6.0) ** 2 + ((field[:, 1] - 20) / 6.0) ** 2)
    )
    counts = rng.poisson(rate / fs)
    spike_times.append(np.repeat(time, counts) + 0.0)

graph = nx.Graph()
graph.add_node(0, pos=(0.0, 0.0))
graph.add_node(1, pos=(100.0, 0.0))
graph.add_edge(0, 1, distance=100.0, edge_id=0)

classifier = MultiEnvironmentSortedSpikesClassifier(
    environments=[
        Environment(
            environment_name="env1",
            place_bin_size=5.0,
            track_graph=graph,
            edge_order=[(0, 1)],
            edge_spacing=0.0,
        ),
        Environment(environment_name="env2", place_bin_size=5.0),
    ],
    sampling_frequency=fs,
    sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
)
print("construct: ok")
classifier.fit(time, position, spike_times, environment_labels=labels)
print(
    "fit: ok; place_bin_centers_ shapes:",
    [env.place_bin_centers_.shape for env in classifier.environments_],
)

# Count how far the decode gets before it fails.
calls = {"filter_smoother": 0, "viterbi": 0}
original = core.chunked_filter_smoother


def counting(*args, **kwargs):
    result = original(*args, **kwargs)
    calls["filter_smoother"] += 1
    return result


import non_local_detector.models.base as base  # noqa: E402

base.chunked_filter_smoother = counting
edges = time_edges_from_centers(time)
for name, call in {
    "predict": lambda: classifier.predict(spike_times, time_edges=edges),
    "most_likely_sequence": lambda: classifier.most_likely_sequence(
        spike_times, time_edges=edges
    ),
    "estimate_parameters": lambda: classifier.estimate_parameters(
        time,
        position,
        spike_times,
        time_edges=edges,
        environment_labels=labels,
        max_iter=1,
    ),
}.items():
    before = calls["filter_smoother"]
    try:
        call()
        print(f"{name}: returns normally")
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        frames = traceback.extract_tb(error.__traceback__)
        where = [f"{f.name} ({f.filename.split('/')[-1]}:{f.lineno})" for f in frames[-3:]]
        print(
            f"{name}: raises {type(error).__name__}: {str(error).splitlines()[0][:160]}\n"
            f"    raised in: {' <- '.join(reversed(where))}\n"
            f"    filter-smoother passes completed before the error: "
            f"{calls['filter_smoother'] - before}"
        )

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# construct: ok
# fit: ok; place_bin_centers_ shapes: [(20, 1), (100, 2)]
# predict: raises ValueError: all the input array dimensions except for the concatenation axis must match exactly, but along dimension 1, the array at index 0 has size 1 and the array at ind...
#     raised in: convert_results_to_xarray (_results.py:254) <- _predict_spikes (base.py:2243) <- predict (base.py:4674)
#     filter-smoother passes completed before the error: 1
# most_likely_sequence: raises ValueError: (same message)
#     raised in: convert_seq_to_df (_results.py:399) <- _run_viterbi (base.py:2849) <- _most_likely_spike_sequence (base.py:2427)
# estimate_parameters: raises ValueError: (same message)
#     raised in: convert_results_to_xarray (_results.py:254) <- _em_results (_em.py:1871) <- _run_em (_em.py:1068)
#     filter-smoother passes completed before the error: 2
#
# A fixed detector either returns results for this pair of environments or
# refuses it at construction or fit with a package error.
