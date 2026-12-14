"""environment-time.B4: pre-0.5.11 open-field pickles: C-order index and mask on an x-fastest grid.

Claim
-----
Releases 0.5.0-0.5.10 stored a 2-D grid's ``place_bin_centers_`` x-fastest
(``np.meshgrid`` "xy") with ``is_track_interior_`` shaped ``(n_x, n_y)``, and
flattened the mask with ``ravel(order="F")`` everywhere. Commit 87018a44
rebuilt only the bin graph of such a pickle in the stored order.
``Environment.get_bin_ind`` (environment.py:1707) still returns a C-order
index over ``(n_x, n_y)`` and ``is_track_interior_flat_`` (977) C-ravels the
mask, so neither addresses the stored centres, graph nodes or per-bin arrays.

Reference: the stored centres themselves (bin k is ``place_bin_centers_[k]``),
the L-shaped occupancy the grid was fitted on, and the F-order ravel that
those releases used (``git grep 'ravel(order="F")' v0.5.0``).

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B4.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
Synthetic legacy state (the L-shaped 7 x 5 grid of
tests/environment/test_place_grid.py::test_legacy_open_field_with_x_fastest_...):
    F-ravel mask (what 0.5.0-0.5.10 used): 8 bins, 7 of their centres in the L
        (the eighth, (15, 15), is added by binary_closing)
    is_track_interior_flat_ (C-ravel): 8 bins, 3 of whose stored centres lie
        in the L; 5 are off the track, e.g. (55, -5), (-5, 5), (45, 25)
    get_bin_ind(stored centre k) == k for 0 of the 8 interior bins; e.g.
        stored bin 12, centre (45, 5): get_bin_ind -> 26, whose stored centre
        is (45, 25), off the track
    the rebuilt graph (87018a44) is in the stored order: node 8 pos (5, 5)
    get_distances_to_interior_bins(centre of stored bin 8) = [0, inf x 7]:
        every other "interior" column is unreachable
Real v0.5.0 fixture (tests/compat_data/v0.5.0/nonlocal_clusterless_2d_model.pkl):
    centres x-fastest: True; grid (4, 4); mask symmetric under transpose:
    True; C-ravel mask == F-ravel mask: True. The fixture cannot show the
    mismatch (as the 87018a44 commit message says).
Inspection path Spyglass uses on a reloaded 2-D detector
(analysis.get_2D_distance with environment.track_graphDD and edges_), three
pairs of on-track points:
    freshly fitted grid (C-order): 48.22, 29.97, 19.96 cm
    legacy x-fastest grid        : inf, inf, inf
Decoding is not affected: a detector pickled by a release up to 0.6.9 is
refused at predict ("legacy or unknown time contract"), see
tests/models/test_stored_artifact_compatibility.py::
test_decoding_with_a_detector_fitted_before_hz_rates_asks_for_a_refit.
"""

import copyreg
import pickle
import warnings
from pathlib import Path

import numpy as np

from non_local_detector.environment import Environment, get_centers
from non_local_detector.models.base import ClusterlessDetector

FITTED_ATTRIBUTES = (
    "edges_ place_bin_edges_ place_bin_centers_ centers_shape_ is_track_interior_ "
    "infer_track_interior_ is_track_boundary_ track_graphDD distance_between_nodes_ "
    "track_graph_with_bin_centers_edges_ original_nodes_df_ place_bin_edges_nodes_df_ "
    "place_bin_centers_nodes_df_ nodes_df_"
).split()


def unpickle_legacy(state):
    class _Legacy:
        def __reduce__(self):
            return (copyreg._reconstructor, (Environment, object, None), state)

    return pickle.loads(pickle.dumps(_Legacy()))


def in_l_shape(points):
    """The occupancy the grid is fitted on: [0,50]x[0,10] and [0,10]x[0,30]."""
    x, y = points[:, 0], points[:, 1]
    return ((x >= 0) & (x <= 50) & (y >= 0) & (y <= 10)) | (
        (x >= 0) & (x <= 10) & (y >= 0) & (y <= 30)
    )


rng = np.random.default_rng(0)
position = np.concatenate(
    [
        rng.uniform([0, 0], [50, 10], (500, 2)),
        rng.uniform([0, 0], [10, 30], (500, 2)),
    ]
)
fitted = Environment(place_bin_size=10.0).fit_place_grid(position)
centers = [get_centers(edge) for edge in fitted.edges_]
x_fastest = np.stack([axis.ravel() for axis in np.meshgrid(*centers)], axis=1)
state = {**fitted.get_params(), "_cache": {}}
for name in FITTED_ATTRIBUTES:
    if name not in ("distance_between_nodes_", "track_graphDD"):
        state[name] = getattr(fitted, name)
state["place_bin_centers_"] = x_fastest
env = unpickle_legacy(state)

print("== synthetic legacy state (0.5.0 layout) ==")
print("grid shape (n_x, n_y):", env.centers_shape_)
mask_f = env.is_track_interior_.ravel(order="F")  # what 0.5.0-0.5.10 used
mask_c = env.is_track_interior_flat_  # what main uses
stored = env.place_bin_centers_
print(
    "F-ravel mask (legacy): ",
    int(mask_f.sum()),
    "bins,",
    int(in_l_shape(stored[mask_f]).sum()),
    "centres in the L",
)
print(
    "is_track_interior_flat_:",
    int(mask_c.sum()),
    "bins,",
    int(in_l_shape(stored[mask_c]).sum()),
    "centres in the L;",
    "off-track centres selected:",
    stored[mask_c][~in_l_shape(stored[mask_c])].tolist(),
)

interior_bins = np.flatnonzero(mask_f)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    returned = env.get_bin_ind(stored[interior_bins])
print(
    "get_bin_ind(stored centre k) == k for",
    int((returned == interior_bins).sum()),
    "of",
    len(interior_bins),
    "interior bins",
)
for k, r in zip(interior_bins, returned, strict=True):
    print(
        f"  stored bin {k:2d} centre {stored[k].round(1).tolist()} -> get_bin_ind {r:2d}, "
        f"stored centre there {stored[r].round(1).tolist()}, in L: {bool(in_l_shape(stored[[r]])[0])}"
    )
k = int(interior_bins[np.argmax(returned != interior_bins)])
node = env.track_graphDD.nodes[k]
print(f"graph node {k}: pos {np.round(node['pos'], 1).tolist()}, interior {node['is_track_interior']}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    distances = env.get_distances_to_interior_bins(stored[[k]])
print(
    f"get_distances_to_interior_bins(centre of stored bin {k}): min over the "
    f"C-mask columns = {np.min(distances):.1f} (0 expected for its own bin); row = "
    f"{np.round(distances[0], 1).tolist()}"
)

print("\n== real v0.5.0 fixture ==")
fixture = Path("tests/compat_data/v0.5.0/nonlocal_clusterless_2d_model.pkl")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    detector = ClusterlessDetector.load_model(fixture)
legacy = detector.environments_[0]
axes = [get_centers(np.asarray(edge)) for edge in legacy.edges_]
xy = np.stack([axis.ravel() for axis in np.meshgrid(*axes)], axis=1)
ij = np.stack([axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")], axis=1)
mask = np.asarray(legacy.is_track_interior_)
print("grid shape:", legacy.centers_shape_)
print("centres x-fastest:", bool(np.allclose(legacy.place_bin_centers_, xy)))
print("centres C-order  :", bool(np.allclose(legacy.place_bin_centers_, ij)))
print(
    "mask symmetric under transpose:",
    mask.shape[0] == mask.shape[1] and bool(np.array_equal(mask, mask.T)),
)
print(
    "C-ravel mask == F-ravel mask:",
    bool(np.array_equal(mask.ravel(), mask.ravel(order="F"))),
)

print("\n== inspection path Spyglass uses on a reloaded 2-D detector ==")
# spyglass/decoding/v1/clusterless.py:821 calls analysis.get_ahead_behind_distance2D
# with environments[0].track_graphDD and edges_, which looks nodes up by the
# C-order bin index of analysis.distance2D.get_bin_ind.
from non_local_detector.analysis import get_2D_distance  # noqa: E402

p1 = np.array([[45.0, 5.0], [35.0, 5.0], [5.0, 25.0]])
p2 = np.array([[5.0, 25.0], [5.0, 5.0], [5.0, 5.0]])
fresh = get_2D_distance(p1, p2, fitted.track_graphDD, fitted.edges_)
legacy_d = get_2D_distance(p1, p2, env.track_graphDD, env.edges_)
print("get_2D_distance, freshly fitted grid (C-order):", np.round(fresh, 2))
print("get_2D_distance, legacy x-fastest grid        :", np.round(legacy_d, 2))
