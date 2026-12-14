"""environment-time.B5: an edge 'distance' attribute that disagrees with the node positions.

Claim
-----
``_calculate_linear_position`` offsets each edge by the edge's ``distance``
attribute (environment.py:2454) while ``make_track_graph_with_bin_centers_edges``
places the bins from the Euclidean distance between node ``pos`` values
(2523-2535); nothing checks that they agree. With zero spacing and a
``distance`` larger than the node separation a sliver bin appears between the
edges, is interior, and has no row in ``place_bin_centers_nodes_df_``; with a
smaller ``distance`` the bin edges are not increasing.

Reference: the same graph with ``distance`` equal to the node separation
(what ``track_linearization.make_track_graph`` writes).

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B5.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
Nodes (0,0), (9.8,0), (9.8,10); two edges; spacing 0; 2 cm bins.
distance = node separation (9.8, 10): 10 bins, 10 interior, 10 centre rows,
    edges 0, 1.96, ..., 9.8, 11.8, ..., 19.8 (increasing).
distance = 10.0 on both edges: 11 bins (one is [9.8, 10.0]), all 11 interior,
    10 centre rows; get_distances_to_interior_bins raises IndexError
    (index 10 is out of bounds for axis 1 with size 10).
distance = 9.0 on both edges: 11 bins, 11 interior, 10 centre rows; edges_[0]
    is NOT increasing (..., 7.84, 9.8, 9.0, 11.0, ...); no error at fit;
    get_distances_to_interior_bins raises the same IndexError.
Detector fit (SortedSpikesDecoder, default RandomWalk) on either graph:
    ValueError "could not broadcast input array from shape (10,) into shape (11,)".
"""

import warnings

import networkx as nx
import numpy as np

from non_local_detector import SortedSpikesDecoder
from non_local_detector.environment import Environment

POSITIONS = [(0.0, 0.0), (9.8, 0.0), (9.8, 10.0)]
EDGES = [(0, 1), (1, 2)]


def graph_with(distances):
    graph = nx.Graph()
    for node, pos in enumerate(POSITIONS):
        graph.add_node(node, pos=pos)
    for edge_id, (edge, distance) in enumerate(zip(EDGES, distances, strict=True)):
        graph.add_edge(*edge, distance=distance, edge_id=edge_id)
    return graph


def environment(distances):
    return Environment(
        track_graph=graph_with(distances),
        edge_order=EDGES,
        edge_spacing=0.0,
        place_bin_size=2.0,
    )


for label, distances in (
    ("node separation (9.8, 10.0)", (9.8, 10.0)),
    ("10.0 on both edges", (10.0, 10.0)),
    ("9.0 on both edges", (9.0, 9.0)),
):
    env = environment(distances).fit_place_grid()
    edges = env.edges_[0]
    print(f"\ndistance = {label}")
    print("  edges_[0]:", np.round(edges, 3))
    print("  strictly increasing:", bool(np.all(np.diff(edges) > 0)))
    print(
        "  n bins / n interior / n centre rows:",
        len(env.place_bin_centers_),
        "/",
        int(env.is_track_interior_.sum()),
        "/",
        len(env.place_bin_centers_nodes_df_),
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            distances_to_bins = env.get_distances_to_interior_bins(np.array([[1.0]]))
        print("  get_distances_to_interior_bins shape:", distances_to_bins.shape)
    except Exception as error:  # noqa: BLE001
        print(
            "  get_distances_to_interior_bins raised:",
            type(error).__name__,
            str(error)[:90],
        )

# Detector reach.
rng = np.random.default_rng(0)
n_time = 3000
time = np.arange(n_time) / 500.0
phase = (time / 3.0) % 1.0
x = np.where(phase < 0.5, 9.8 * phase * 2, 9.8)
y = np.where(phase < 0.5, 0.0, 10.0 * (phase - 0.5) * 2)
position = np.stack([x, y], axis=1)
spike_times = [np.sort(rng.uniform(time[0], time[-1], 300)) for _ in range(3)]
print()
for label, distances in (
    ("10.0 on both edges", (10.0, 10.0)),
    ("9.0 on both edges", (9.0, 9.0)),
):
    detector = SortedSpikesDecoder(environments=[environment(distances)])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            detector.fit(time, position, spike_times)
        print(
            f"detector fit, distance = {label}: no error; "
            f"{len(detector.environments_[0].place_bin_centers_)} bins"
        )
    except Exception as error:  # noqa: BLE001
        print(
            f"detector fit, distance = {label}: {type(error).__name__}: "
            f"{str(error).splitlines()[0][:110]}"
        )
