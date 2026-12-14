"""analysis-viz-sim-misc.B6

Claim: `get_trajectory_data` casts `track_segment_id` with `.astype(int)` and
no NaN handling. NaN to int is platform dependent: 0 on arm64 (edge 0 is
silently selected), INT64_MIN on x86-64 (IndexError on the next line). The
reviewer could not tell whether track_linearization emits NaN segment ids.

Check: (1) the cast on this machine; (2) `get_trajectory_data` on a real
fitted two-edge Environment with a NaN segment id on a row whose neighbours
are on edge 1; (3) what `track_linearization.get_linearized_position` returns
for a NaN position row, which settles whether the input can arise.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3, track_linearization 2.4.0):
    np.asarray([0.0, nan]).astype(int) -> [0 0]  (RuntimeWarning: invalid value encountered in cast)
    get_trajectory_data: no error; warnings: ['invalid value encountered in cast']
      segment ids [1, nan, 1] -> actual_edges [[1, 2], [0, 1], [1, 2]]
    get_ahead_behind_distance on the NaN row: 79.0 (finite; neighbours 19.0, 19.0)
    object-dtype ids [1, nan, 1] (as align_tracking_to_results returns them):
      ValueError: cannot convert float NaN to integer
    track_linearization.get_linearized_position for a NaN position row:
      track_segment_id [1, 0, 1], linear_position [130.0, nan, 150.0]
      projected position of the NaN row: [nan, nan]
    FAIL: a NaN segment id is not handled (edge 0 here, IndexError on x86-64)   (exit code 1)

So the cast behaves as claimed on arm64, but the input is rarer than the
finding assumes: track_linearization 2.4.0 (the locked version and the floor)
returns the integer id 0 for a NaN position, not NaN, and the object column
that align_tracking_to_results returns for unsupported rows raises a
ValueError on every platform. A float column with NaN needs a user-side
reindex or merge.

Not run: x86-64, where the cast gives -9223372036854775808 and the fancy
index on the next line raises IndexError.
"""

import sys
import warnings

import networkx as nx
import numpy as np
import track_linearization
import xarray as xr
from track_linearization import get_linearized_position

import non_local_detector
from non_local_detector.analysis.distance1D import (
    get_ahead_behind_distance,
    get_trajectory_data,
)
from non_local_detector.environment import Environment

print("non_local_detector.__file__ =", non_local_detector.__file__)
print("track_linearization", track_linearization.__version__)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    cast = np.asarray([0.0, np.nan]).astype(int)
print(
    f"np.asarray([0.0, nan]).astype(int) -> {cast}  "
    f"({', '.join(f'{w.category.__name__}: {w.message}' for w in caught)})"
)

# An L-shaped track: edge 0 from (0, 0) to (100, 0), edge 1 from (100, 0) to (100, 100).
track_graph = nx.Graph()
track_graph.add_node(0, pos=(0.0, 0.0))
track_graph.add_node(1, pos=(100.0, 0.0))
track_graph.add_node(2, pos=(100.0, 100.0))
track_graph.add_edge(0, 1, distance=100.0, edge_id=0)
track_graph.add_edge(1, 2, distance=100.0, edge_id=1)
env = Environment(
    place_bin_size=2.0,
    track_graph=track_graph,
    edge_order=[(0, 1), (1, 2)],
    edge_spacing=0,
).fit_place_grid()
n_bins = env.place_bin_centers_.shape[0]

# The animal sits on edge 1 at (100, 30); the decode is on edge 1 at y ~ 50.
nodes = env.place_bin_centers_nodes_df_
map_bin = int(
    np.argmin(
        np.hypot(
            np.asarray(nodes.x_position) - 100.0, np.asarray(nodes.y_position) - 50.0
        )
    )
)
values = np.zeros((3, n_bins))
values[:, map_bin] = 1.0
posterior = xr.DataArray(
    values,
    dims=["time", "position"],
    coords={"time": np.arange(3) / 500.0, "position": env.place_bin_centers_[:, 0]},
)
actual_position = np.array([[100.0, 30.0]] * 3)
segment_id = np.array([1.0, np.nan, 1.0])
orientation = np.full(3, np.pi / 2)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    try:
        out = get_trajectory_data(
            posterior, env.track_graph, env, actual_position, segment_id, orientation
        )
        print(
            "get_trajectory_data: no error; warnings:",
            [str(w.message) for w in caught],
        )
        print(f"  segment ids [1, nan, 1] -> actual_edges {out[1].tolist()}")
        distance = get_ahead_behind_distance(env.track_graph, *out)
        print(
            f"get_ahead_behind_distance on the NaN row: {distance[1]} "
            f"(finite; neighbours {distance[0]}, {distance[2]})"
        )
        failed = True
    except IndexError as e:
        print(f"get_trajectory_data: IndexError: {e}")
        failed = True

# The object column align_tracking_to_results returns for unsupported rows.
object_ids = np.array([1, np.nan, 1], dtype=object)
print("object-dtype ids [1, nan, 1] (as align_tracking_to_results returns them):")
try:
    get_trajectory_data(
        posterior, env.track_graph, env, actual_position, object_ids, orientation
    )
    print("  no error")
except ValueError as e:
    print(f"  ValueError: {e}")

# Does the package's linearization dependency produce NaN segment ids?
position = np.array([[100.0, 30.0], [np.nan, np.nan], [100.0, 50.0]])
linear = get_linearized_position(
    position, track_graph, edge_order=[(0, 1), (1, 2)], edge_spacing=0
)
print("track_linearization.get_linearized_position for a NaN position row:")
print(
    f"  track_segment_id {linear.track_segment_id.tolist()}, "
    f"linear_position {linear.linear_position.tolist()}"
)
print(
    "  projected position of the NaN row: "
    f"{[linear.projected_x_position[1], linear.projected_y_position[1]]}"
)

if failed:
    print("FAIL: a NaN segment id is not handled (edge 0 here, IndexError on x86-64)")
    sys.exit(1)
print("PASS")
