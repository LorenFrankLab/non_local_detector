"""environment-time.B8: on a 1-D grid fill_holes and dilate do nothing; unvisited bins are holes.

Claim
-----
In ``get_track_interior`` closing, ``fill_holes`` and ``dilate`` all sit under
``if n_position_dims > 1`` (environment.py:2263). For 1-D position without a
track graph any bin with no sample is non-interior, and
``Environment(fill_holes=True, dilate=True)`` changes nothing. The class
docstring (478-481) says these options are ignored only with a track_graph.

Reference: scipy.ndimage applied to the 1-D occupancy mask directly, and the
2-D analogue (the same gap along x, repeated over y), where the gap is closed
even with both options off.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B8.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
1-D position in [0, 9.9] and [12.1, 30], 2 cm bins (15 bins):
    fill_holes=False, dilate=False: bin 5 ([10, 12)) not interior; 14 interior
    fill_holes=True,  dilate=True : identical mask (options have no effect)
    scipy binary_fill_holes / binary_closing on the same 1-D mask: bin 5 interior
    bin graph: 2 connected components among interior bins
2-D position with the same gap in x (y uniform in [0, 10]):
    fill_holes=False, dilate=False: binary_closing makes the gap column
    interior in 3 of its 5 real rows (flags [0, 0, 1, 1, 1, 0, 0] with the
    two padding rows); the rows next to the padding stay open
Detector fit (SortedSpikesDecoder, 1-D position, default infer_track_interior=True,
    Environment(fill_holes=True, dilate=True)): fitted mask has the hole;
    14 of 15 bins in the state space.
"""

import warnings

import networkx as nx
import numpy as np
from scipy import ndimage

from non_local_detector import SortedSpikesDecoder
from non_local_detector.environment import Environment

position = np.r_[np.linspace(0, 9.9, 100), np.linspace(12.1, 30, 200)]

masks = {}
for fill_holes, dilate in ((False, False), (True, True)):
    env = Environment(
        place_bin_size=2.0, fill_holes=fill_holes, dilate=dilate
    ).fit_place_grid(position)
    masks[(fill_holes, dilate)] = env.is_track_interior_
    print(
        f"1-D fill_holes={fill_holes!s:5s} dilate={dilate!s:5s}: "
        f"{env.is_track_interior_.astype(int).tolist()} "
        f"({int(env.is_track_interior_.sum())} of {env.is_track_interior_.size} interior)"
    )
print(
    "options change the 1-D mask:",
    not np.array_equal(masks[(False, False)], masks[(True, True)]),
)
occupied = masks[(False, False)]
print(
    "scipy binary_fill_holes on the 1-D mask:",
    ndimage.binary_fill_holes(occupied).astype(int).tolist(),
)
print(
    "scipy binary_closing on the 1-D mask   :",
    ndimage.binary_closing(np.pad(occupied, 1))[1:-1].astype(int).tolist(),
)
interior_nodes = [
    node
    for node, flag in env.track_graphDD.nodes(data="is_track_interior")
    if flag
]
print(
    "connected components among interior bins:",
    nx.number_connected_components(env.track_graphDD.subgraph(interior_nodes)),
)

# 2-D analogue: same gap along x.
rng = np.random.default_rng(0)
x = np.r_[rng.uniform(0, 9.9, 3000), rng.uniform(12.1, 30, 6000)]
position_2d = np.stack([x, rng.uniform(0, 10, x.size)], axis=1)
env_2d = Environment(place_bin_size=2.0).fit_place_grid(position_2d)
gap_column = np.searchsorted(env_2d.edges_[0], 11.0) - 1
print(
    "2-D, fill_holes=False, dilate=False: gap column interior flags",
    env_2d.is_track_interior_[gap_column].astype(int).tolist(),
)

# Detector path.
time = np.arange(position.size) / 500.0
spike_times = [np.sort(rng.uniform(time[0], time[-1], 100)) for _ in range(3)]
detector = SortedSpikesDecoder(
    environments=[Environment(place_bin_size=2.0, fill_holes=True, dilate=True)]
)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    detector.fit(time, position, spike_times)
fitted = detector.environments_[0]
print(
    "detector fit (fill_holes=True, dilate=True), 1-D mask:",
    fitted.is_track_interior_.astype(int).tolist(),
    "| state bins:",
    int(detector.is_track_interior_state_bins_.sum()),
)
