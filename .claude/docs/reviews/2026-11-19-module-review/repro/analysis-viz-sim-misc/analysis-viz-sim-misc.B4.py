"""analysis-viz-sim-misc.B4

Claim: `analysis.distance2D.get_bin_ind` uses `np.searchsorted`, which sorts
NaN after the last edge, so a NaN position is given the highest bin in every
dimension. With a track graph, `get_2D_distance` and
`get_ahead_behind_distance2D` then return a distance measured from that corner
bin instead of NaN. Without a graph the same input gives NaN.

Check: a 50 x 50 cm arena in 5 cm bins. Reference for a NaN position: NaN
(what the Euclidean branch returns). Also compare the finite value returned
with the graph distance from the corner bin, to show where it comes from.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    grid 12 x 12 bins; a NaN position gets flat bin 143 = corner bin centre [52.499 52.476]
    all bins interior (infer_track_interior=False):
      Euclidean (track_graph=None)        : [nan]
      graph, precomputed_distance=True    : [61.54182202]
      graph, precomputed_distance=False   : [61.54182202]
      graph distance from the corner bin  : [61.54182202]
      NaN to NaN, graph                   : [0.]
      get_ahead_behind_distance2D, graph  : [-61.54182202]   (Euclidean: [nan])
      NaN MAP position (second argument)  : [61.54182202]   (Euclidean: [nan])
    inferred interior (default), corner bin 143 is interior: False
      graph, precomputed_distance=True    : [inf]
      graph, precomputed_distance=False   : [inf]   (logs "No path between 143 and 28")
      NaN to NaN, graph                   : [0.]
      get_ahead_behind_distance2D, NaN MAP: [nan]   (inf times a NaN sign)
    FAIL: a NaN position gives a finite graph distance   (exit code 1)

`maximum_a_posteriori_estimate` returns NaN rows for time bins with no mass on
a position bin, so the package itself produces NaN MAP positions for the
second argument.
"""

import logging
import sys

import numpy as np

import non_local_detector
from non_local_detector.analysis.distance2D import (
    get_2D_distance,
    get_ahead_behind_distance2D,
    get_bin_ind,
)
from non_local_detector.environment import Environment

print("non_local_detector.__file__ =", non_local_detector.__file__)
logging.basicConfig(level=logging.WARNING, format="      log: %(message)s")

rng = np.random.default_rng(0)
position = rng.uniform(0, 50, (5000, 2))
nan_position = np.array([[np.nan, np.nan]])
target = np.array([[10.0, 10.0]])
heading = np.array([0.0])

env = Environment(place_bin_size=5.0).fit_place_grid(
    position, infer_track_interior=False
)
graph, edges = env.track_graphDD, env.edges_
bin_edges = [e[1:-1] for e in edges]
nan_bin = int(get_bin_ind(nan_position, bin_edges)[0])
corner = env.place_bin_centers_[nan_bin]
print(
    f"grid {env.centers_shape_[0]} x {env.centers_shape_[1]} bins; a NaN position "
    f"gets flat bin {nan_bin} = corner bin centre {corner}"
)

print("all bins interior (infer_track_interior=False):")
euclid = get_2D_distance(nan_position, target)
pre = get_2D_distance(nan_position, target, graph, edges, precomputed_distance=True)
lazy = get_2D_distance(nan_position, target, graph, edges, precomputed_distance=False)
from_corner = get_2D_distance(corner[None], target, graph, edges)
both_nan = get_2D_distance(nan_position, nan_position, graph, edges)
ahead = get_ahead_behind_distance2D(nan_position, heading, target, graph, edges)
ahead_euclid = get_ahead_behind_distance2D(nan_position, heading, target)
print(f"  Euclidean (track_graph=None)        : {euclid}")
print(f"  graph, precomputed_distance=True    : {pre}")
print(f"  graph, precomputed_distance=False   : {lazy}")
print(f"  graph distance from the corner bin  : {from_corner}")
print(f"  NaN to NaN, graph                   : {both_nan}")
print(f"  get_ahead_behind_distance2D, graph  : {ahead}   (Euclidean: {ahead_euclid})")
nan_map = get_ahead_behind_distance2D(target, heading, nan_position, graph, edges)
nan_map_euclid = get_ahead_behind_distance2D(target, heading, nan_position)
print(f"  NaN MAP position (second argument)  : {nan_map}   (Euclidean: {nan_map_euclid})")

# Default interior inference: a ring-shaped occupancy, so the corner is off-track.
angle = rng.uniform(0, 2 * np.pi, 5000)
ring = 25 + 20 * np.column_stack([np.cos(angle), np.sin(angle)])
ring += rng.normal(0, 1.0, ring.shape)
env2 = Environment(place_bin_size=5.0).fit_place_grid(ring)
graph2, edges2 = env2.track_graphDD, env2.edges_
nan_bin2 = int(get_bin_ind(nan_position, [e[1:-1] for e in edges2])[0])
on_track = ring[:1]
print(
    f"inferred interior (default), corner bin {nan_bin2} is interior: "
    f"{bool(env2.is_track_interior_.ravel()[nan_bin2])}"
)
pre2 = get_2D_distance(nan_position, on_track, graph2, edges2)
lazy2 = get_2D_distance(
    nan_position, on_track, graph2, edges2, precomputed_distance=False
)
both2 = get_2D_distance(nan_position, nan_position, graph2, edges2)
print(f"  graph, precomputed_distance=True    : {pre2}")
print(f"  graph, precomputed_distance=False   : {lazy2}")
print(f"  NaN to NaN, graph                   : {both2}")
nan_map2 = get_ahead_behind_distance2D(on_track, heading, nan_position, graph2, edges2)
print(f"  get_ahead_behind_distance2D, NaN MAP: {nan_map2}")

if np.isfinite(pre[0]) or np.isfinite(both_nan[0]):
    print("FAIL: a NaN position gives a finite graph distance")
    sys.exit(1)
print("PASS")
