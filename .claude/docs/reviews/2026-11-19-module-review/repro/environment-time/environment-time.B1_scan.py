"""environment-time.B1 (scan): which integer labellings corrupt a track-graph grid,
and which of them a detector fit accepts without an error.

Each track is built once with nodes labelled 0..N-1 (reference) and once with
other integer labels; node positions, edges and edge order are otherwise the
same. "silent" means the bin count equals the bin-centre row count (so the
default RandomWalk transition does not raise) while the grid or the
bin-to-bin graph distances differ from the reference.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B1_scan.py

Observed (main at 23369aa3, 2026-11-19): see the printed table. Summary:
- 1-based labels: every track tried (2-node line, 3-node line, L, Y, W; spacing
  0 and 15) is corrupted: one to five bins fewer than the reference (W track,
  spacing 15: 60 bins instead of 65) and wrong bin-to-bin distances.
- one skipped label (0, 1, 3, ...): corrupted on every track with 3 or more nodes.
- labels offset by 100: correct on the small tracks, corrupted on the W track
  (which adds more than 100 bin nodes, so the new ids reach the labels).
- labels offset by 1000: correct everywhere tried.
- In every corrupted case n_bins != n_centre_rows, so a detector with a
  RandomWalk block raises ValueError at fit; none was "silent" at that level.
"""

import warnings

import networkx as nx
import numpy as np

from non_local_detector.environment import Environment

TRACKS = {
    "linear 2 nodes": (
        [(0.0, 0.0), (10.0, 0.0)],
        [(0, 1)],
    ),
    "linear 3 nodes": (
        [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
        [(0, 1), (1, 2)],
    ),
    "L 3 nodes": (
        [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
        [(0, 1), (1, 2)],
    ),
    "Y 4 nodes": (
        [(0.0, 0.0), (10.0, 0.0), (20.0, 10.0), (20.0, -10.0)],
        [(0, 1), (1, 2), (1, 3)],
    ),
    "W 6 nodes": (
        [
            (0.0, 0.0),
            (0.0, 30.0),
            (15.0, 0.0),
            (15.0, 30.0),
            (30.0, 0.0),
            (30.0, 30.0),
        ],
        [(0, 1), (0, 2), (2, 3), (2, 4), (4, 5)],
    ),
}

LABELLINGS = {
    "0..N-1": lambda i: i,
    "1..N": lambda i: i + 1,
    "skip 2 (0,1,3,..)": lambda i: i if i < 2 else i + 1,
    "+100": lambda i: i + 100,
    "+1000": lambda i: i + 1000,
}


def build(positions, edges, relabel, spacing):
    graph = nx.Graph()
    for index, pos in enumerate(positions):
        graph.add_node(relabel(index), pos=pos)
    for edge_id, (a, b) in enumerate(edges):
        distance = float(np.linalg.norm(np.subtract(positions[a], positions[b])))
        graph.add_edge(relabel(a), relabel(b), distance=distance, edge_id=edge_id)
    edge_order = [(relabel(a), relabel(b)) for a, b in edges]
    env = Environment(
        track_graph=graph,
        edge_order=edge_order,
        edge_spacing=spacing,
        place_bin_size=2.0,
    )
    return env.fit_place_grid()


def bin_distance_matrix(env):
    """Interior-bin by interior-bin graph distance, or None if the lookup fails."""
    centers = env.place_bin_centers_[env.is_track_interior_flat_]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return env.get_distances_to_interior_bins(centers)
    except Exception as error:  # noqa: BLE001
        return f"{type(error).__name__}"


print(
    f"{'track':16s} {'spacing':>7s} {'labels':18s} {'bins':>5s} {'rows':>5s} "
    f"{'grid ok':>8s} {'dist ok':>12s}  note"
)
for name, (positions, edges) in TRACKS.items():
    for spacing in (0.0, 15.0):
        reference = build(positions, edges, LABELLINGS["0..N-1"], spacing)
        ref_edges = reference.edges_[0]
        ref_dist = bin_distance_matrix(reference)
        for label_name, relabel in LABELLINGS.items():
            if label_name == "0..N-1":
                continue
            try:
                env = build(positions, edges, relabel, spacing)
            except Exception as error:  # noqa: BLE001
                print(
                    f"{name:16s} {spacing:7.1f} {label_name:18s} fit raised "
                    f"{type(error).__name__}: {str(error)[:60]}"
                )
                continue
            n_bins = len(env.place_bin_centers_)
            n_rows = len(env.place_bin_centers_nodes_df_)
            grid_ok = env.edges_[0].shape == ref_edges.shape and np.allclose(
                env.edges_[0], ref_edges
            )
            dist = bin_distance_matrix(env)
            if isinstance(dist, str) or isinstance(ref_dist, str):
                dist_ok = str(dist)
            else:
                dist_ok = str(
                    dist.shape == ref_dist.shape
                    and bool(np.allclose(dist, ref_dist, equal_nan=True))
                )
            wrong = not grid_ok or dist_ok != "True"
            note = ""
            if wrong:
                note = "SILENT (bins == rows)" if n_bins == n_rows else "bins != rows"
            print(
                f"{name:16s} {spacing:7.1f} {label_name:18s} {n_bins:5d} {n_rows:5d} "
                f"{grid_ok!s:>8s} {dist_ok:>12s}  {note}"
            )
