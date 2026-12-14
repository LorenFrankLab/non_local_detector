"""analysis-viz-sim-misc.E6 (supporting check; the finding itself is settled by reading the tests)

Claim: `get_trajectory_data` and `get_ahead_behind_distance` are tested with
stand-in environments and a straight chain only, so a wrong mental position,
edge or sign on a real multi-arm Environment would pass the suite.

Check: what the reviewer proposed as the missing test. A real fitted
Environment on a Y maze (three 50 cm arms, 15 cm gaps in the linearization).
One-hot posteriors on bins of each arm; expected 2-D positions, edges and
signed path lengths are computed by hand from the arm geometry and the linear
bin centre, not from the environment's node table.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    Y maze: 77 bins, 75 interior; animal on arm (0, 3), 20 cm from the centre
    8 cases (4 decoded bins x heading toward centre / away), plus a no-mass row:
      max |mental position - expected| = 3.6e-15 cm
      mental edges match expected: True
      max |signed distance - expected| = 3.6e-15 cm; signs match: True
      no-mass row: mental position NaN: True
    PASS (the real path is right on this junction; no test in tests/ checks it)
"""

import sys

import networkx as nx
import numpy as np
import xarray as xr

import non_local_detector
from non_local_detector.analysis.distance1D import (
    get_ahead_behind_distance,
    get_trajectory_data,
)
from non_local_detector.environment import Environment

print("non_local_detector.__file__ =", non_local_detector.__file__)

ARM = 50.0
GAP = 15.0
node_pos = {
    0: np.array([0.0, ARM]),
    1: ARM * np.array([np.cos(-np.pi / 6), np.sin(-np.pi / 6)]),
    2: ARM * np.array([np.cos(7 * np.pi / 6), np.sin(7 * np.pi / 6)]),
    3: np.array([0.0, 0.0]),
}
track_graph = nx.Graph()
for node, pos in node_pos.items():
    track_graph.add_node(node, pos=tuple(pos))
for edge_id, (a, b) in enumerate([(0, 3), (1, 3), (2, 3)]):
    track_graph.add_edge(a, b, distance=ARM, edge_id=edge_id)
# Linear layout: arm 0 from its end to the centre, then arms 1 and 2 outward.
edge_order = [(0, 3), (3, 1), (3, 2)]
env = Environment(
    place_bin_size=2.0,
    track_graph=track_graph,
    edge_order=edge_order,
    edge_spacing=GAP,
).fit_place_grid()
linear_centers = env.place_bin_centers_[:, 0]
interior = env.is_track_interior_.ravel()
print(
    f"Y maze: {linear_centers.size} bins, {int(interior.sum())} interior; animal on "
    "arm (0, 3), 20 cm from the centre"
)


def expected_for_bin(linear: float) -> tuple[np.ndarray, frozenset, float]:
    """2-D position, edge and distance from the centre of a linear bin centre."""
    if linear < ARM:  # arm 0, laid out from node 0 to the centre
        from_centre = ARM - linear
        return node_pos[0] / ARM * from_centre, frozenset({0, 3}), from_centre
    if linear < 2 * ARM + GAP:  # arm 1, outward
        from_centre = linear - (ARM + GAP)
        return node_pos[1] / ARM * from_centre, frozenset({1, 3}), from_centre
    from_centre = linear - 2 * (ARM + GAP)
    return node_pos[2] / ARM * from_centre, frozenset({2, 3}), from_centre


animal_from_centre = 20.0
animal_xy = np.array([0.0, animal_from_centre])
animal_segment = list(track_graph.edges).index((0, 3))
toward_centre, away = -np.pi / 2, np.pi / 2

# Decoded bins: same arm beyond the animal, same arm between animal and
# centre, and one on each other arm.
wanted_linear = [10.0, 40.0, ARM + GAP + 30.0, 2 * (ARM + GAP) + 12.0]
map_bins = [
    int(np.flatnonzero(interior)[np.argmin(np.abs(linear_centers[interior] - w))])
    for w in wanted_linear
]

rows, expected_xy, expected_edge, expected_signed, headings = [], [], [], [], []
for heading in (toward_centre, away):
    for b in map_bins:
        xy, edge, from_centre = expected_for_bin(linear_centers[b])
        if edge == frozenset({0, 3}):
            distance = abs(from_centre - animal_from_centre)
            decoded_is_toward_centre = from_centre < animal_from_centre
        else:
            distance = animal_from_centre + from_centre
            decoded_is_toward_centre = True
        ahead = decoded_is_toward_centre == (heading == toward_centre)
        rows.append(b)
        expected_xy.append(xy)
        expected_edge.append(edge)
        expected_signed.append(distance if ahead else -distance)
        headings.append(heading)

n_time = len(rows) + 1  # the last row has no mass on any position bin
values = np.zeros((n_time, linear_centers.size))
values[np.arange(len(rows)), rows] = 1.0
posterior = xr.DataArray(
    values,
    dims=["time", "position"],
    coords={"time": np.arange(n_time) / 500.0, "position": linear_centers},
)
headings.append(toward_centre)

out = get_trajectory_data(
    posterior,
    env.track_graph,
    env,
    np.tile(animal_xy, (n_time, 1)),
    np.full(n_time, animal_segment),
    np.asarray(headings),
)
mental_xy, mental_edges = out[3], out[4]
signed = get_ahead_behind_distance(env.track_graph, *(o[:-1] for o in out))

xy_error = np.abs(mental_xy[:-1] - np.asarray(expected_xy)).max()
edges_match = [frozenset(e.tolist()) for e in mental_edges[:-1]] == expected_edge
distance_error = np.abs(signed - np.asarray(expected_signed)).max()
signs_match = bool(np.all(np.sign(signed) == np.sign(expected_signed)))
no_mass_nan = bool(np.all(np.isnan(mental_xy[-1])))
print(
    f"{len(rows)} cases ({len(map_bins)} decoded bins x heading toward centre / away), "
    "plus a no-mass row:"
)
print(f"  max |mental position - expected| = {xy_error:.1e} cm")
print(f"  mental edges match expected: {edges_match}")
print(
    f"  max |signed distance - expected| = {distance_error:.1e} cm; "
    f"signs match: {signs_match}"
)
print(f"  no-mass row: mental position NaN: {no_mass_nan}")

if xy_error > 1e-9 or not edges_match or distance_error > 1e-9 or not no_mass_nan:
    print("FAIL: the real-Environment path differs from the hand computation")
    print("  expected signed:", np.round(expected_signed, 3))
    print("  observed signed:", np.round(signed, 3))
    sys.exit(1)
print("PASS (the real path is right on this junction; no test in tests/ checks it)")
