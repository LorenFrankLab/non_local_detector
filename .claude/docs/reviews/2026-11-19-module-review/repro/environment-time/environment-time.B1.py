"""environment-time.B1: track graph with integer node labels other than 0..N-1.

Claim
-----
``make_track_graph_with_bin_centers_edges`` numbers the bin nodes it adds
``n_nodes + arange(...)`` (environment.py:2512, 2537), which assumes the
original nodes are labelled 0..N-1. With other integer labels the new ids
collide with original nodes and the fitted grid is wrong, with no error.

Reference: the same track with nodes labelled 0, 1 (and string labels), plus
the closed form: a 10 cm straight edge with 2 cm bins has centres 1, 3, 5, 7, 9
and the graph distance between the centres at 1 and 9 is 8.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B1.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
labels (0, 1):    centres [1 3 5 7 9], 5 bins, 5 centre rows, d(bin of x=1, bin of x=9) = 8.0
labels ('a','b'): same as (0, 1)
labels (1, 2):    centres [3 5 7 9], edges [2 4 6 8 10], 4 bins but 5 centre rows;
                  node 2's pos moved from (10, 0) to (0, 0); graph distance between
                  the bins of x=1 and x=9 (centres 3 and 9) is 4.0, Euclidean 6.0
labels (0, 2):    same corruption as (1, 2)
labels (5, 9):    centres [1 3 5 7 9] but only 3 centre rows (two bin nodes were
                  taken for original nodes); get_distances_to_interior_bins raises
                  IndexError
labels (1, 2, 3), L-track of two 10 cm arms, spacing 0: 9 bins (edges 2..20)
                  instead of 10, with 10 centre rows
Which labellings are hit, and what a detector fit does with them:
environment-time.B1_scan.py and environment-time.B1_detector.py.
"""

import warnings

import networkx as nx
import numpy as np

import non_local_detector
from non_local_detector.environment import Environment

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__


def straight_track(label_a, label_b):
    graph = nx.Graph()
    graph.add_node(label_a, pos=(0.0, 0.0))
    graph.add_node(label_b, pos=(10.0, 0.0))
    graph.add_edge(label_a, label_b, distance=10.0, edge_id=0)
    return graph


def describe(label_a, label_b):
    graph = straight_track(label_a, label_b)
    env = Environment(
        track_graph=graph,
        edge_order=[(label_a, label_b)],
        edge_spacing=0.0,
        place_bin_size=2.0,
    ).fit_place_grid()
    centers = env.place_bin_centers_.ravel()
    rows = env.place_bin_centers_nodes_df_
    print(f"\nlabels ({label_a!r}, {label_b!r})")
    print("  place_bin_centers_      :", centers)
    print("  edges_[0]               :", env.edges_[0])
    print("  n bins / n centre rows  :", len(centers), "/", len(rows))
    print(
        "  original node positions after fit:",
        {
            node: tuple(
                np.asarray(
                    env.track_graph_with_bin_centers_edges_.nodes[node]["pos"]
                ).tolist()
            )
            for node in (label_a, label_b)
        },
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            distances = env.get_distances_to_interior_bins(np.array([[1.0], [9.0]]))
            first_bin, last_bin = env.get_bin_ind(np.array([[1.0], [9.0]]))
        interior = np.flatnonzero(env.is_track_interior_flat_)
        column = int(np.flatnonzero(interior == last_bin)[0])
        print(
            f"  graph distance from the bin of x=1 (centre {centers[first_bin]}) "
            f"to the bin of x=9 (centre {centers[last_bin]}):",
            distances[0, column],
            "| Euclidean:",
            abs(centers[last_bin] - centers[first_bin]),
        )
    except Exception as error:  # noqa: BLE001 - report whatever the lookup raises
        print("  get_distances_to_interior_bins raised:", type(error).__name__, error)
    return centers


reference = describe(0, 1)
assert np.allclose(reference, [1, 3, 5, 7, 9])
describe("a", "b")
bad = describe(1, 2)
describe(0, 2)
describe(5, 9)

# 1-based labels on a two-arm track (the labelling a user gets from well ids).
graph = nx.Graph()
for label, pos in zip((1, 2, 3), [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)], strict=True):
    graph.add_node(label, pos=pos)
graph.add_edge(1, 2, distance=10.0, edge_id=0)
graph.add_edge(2, 3, distance=10.0, edge_id=1)
env = Environment(
    track_graph=graph, edge_order=[(1, 2), (2, 3)], edge_spacing=0.0, place_bin_size=2.0
).fit_place_grid()
print("\nL-track, labels 1, 2, 3 (two 10 cm arms; expect 10 bins, edges 0..20):")
print("  edges_[0]:", env.edges_[0])
print(
    "  n bins / n centre rows:",
    len(env.place_bin_centers_),
    "/",
    len(env.place_bin_centers_nodes_df_),
)

assert bad.shape != reference.shape, "labels (1, 2) built the right grid"
print("\nDetector reach: see environment-time.B1_detector.py")
