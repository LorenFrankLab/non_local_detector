"""analysis-viz-sim-misc.B5

Claim: `get_ahead_behind_distance` zips its five per-time inputs with
`strict=False`, and `get_trajectory_data` returns the tracking arrays without
comparing their length with the posterior's. Inputs of different lengths are
paired row by row and cut to the shortest, with no error.

Check: a real fitted 1-D Environment on a straight 100 cm track. Posterior
with 5 decode rows, tracking with 3 rows (as if sampled at another rate).

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    get_trajectory_data: no error; lengths actual_position=3 actual_edges=3 orientation=3 mental_position=5 mental_edges=5
    get_ahead_behind_distance: no error; 3 values for 5 decode rows: [ 9. 29. 49.]
    FAIL: 3 tracking rows and 5 decode rows are accepted   (exit code 1)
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

track_graph = nx.Graph()
track_graph.add_node(0, pos=(0.0, 0.0))
track_graph.add_node(1, pos=(100.0, 0.0))
track_graph.add_edge(0, 1, distance=100.0, edge_id=0)
env = Environment(
    place_bin_size=2.0, track_graph=track_graph, edge_order=[(0, 1)], edge_spacing=0
).fit_place_grid()
n_bins = env.place_bin_centers_.shape[0]

# 5 decode rows: MAP at bins 5, 15, 25, 35, 45 (x = 11, 31, 51, 71, 91)
map_bins = np.array([5, 15, 25, 35, 45])
values = np.zeros((5, n_bins))
values[np.arange(5), map_bins] = 1.0
posterior = xr.DataArray(
    values,
    dims=["time", "position"],
    coords={"time": np.arange(5) / 500.0, "position": env.place_bin_centers_[:, 0]},
)

# 3 tracking rows
actual_position = np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]])
track_segment_id = np.zeros(3)
orientation = np.zeros(3)

out = get_trajectory_data(
    posterior, env.track_graph, env, actual_position, track_segment_id, orientation
)
names = ["actual_position", "actual_edges", "orientation", "mental_position", "mental_edges"]
print(
    "get_trajectory_data: no error; lengths "
    + " ".join(f"{name}={len(value)}" for name, value in zip(names, out, strict=True))
)
distance = get_ahead_behind_distance(env.track_graph, *out)
print(
    f"get_ahead_behind_distance: no error; {len(distance)} values for 5 decode rows: "
    f"{distance}"
)
if len(distance) != 5:
    print("FAIL: 3 tracking rows and 5 decode rows are accepted")
    sys.exit(1)
print("PASS")
