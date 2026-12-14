"""environment-time.B2: Environment rejects container types its docstring / v0.6.9 documented.

Claim
-----
The class docstring (environment.py:462) says ``edge_order : tuple of 2-tuples``
(as v0.6.9 did, annotation ``Optional[tuple]``, no validation). ``__post_init__``
now requires a *list* of tuples (1025-1033), rejects an ndarray ``position_range``
(1098; v0.6.9 annotated it ``Optional[np.ndarray]``) and a list-of-lists
``position_range`` (1109). A tuple ``edge_spacing`` (v0.6.9: "tuples of len
n_edges-1") is not validated and is handed to track_linearization, which
raises TypeError.

Reference: v0.6.9 behaviour, taken from ``git show v0.6.9:src/non_local_detector/
environment.py`` (a plain dataclass with no __post_init__: every one of these
constructs) and, for the stored-row case, a parameter row shaped like
``vars(Environment(...))`` under v0.6.9 (the Spyglass round trip is
``Environment(**row)``; DataJoint blobs return tuples as tuples, lists as
lists and arrays as arrays).

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B2.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
edge_order tuple of tuples       -> ValidationError: edge_order must be a list of tuples
edge_order list of tuples        -> ok
position_range ndarray (2, 2)    -> ValidationError: position_range must be a sequence
position_range list of lists     -> ValidationError: position_range[0] must be a 2-tuple
position_range list of tuples    -> ok
position_range tuple of np.float64 pairs -> ok on NumPy >= 2 (np.float64 is a float)
position_range tuple of np.float32 pairs -> ValidationError: must contain numeric values
edge_spacing tuple (15.0,)       -> constructs, fit_place_grid ok (edges 0..10, 25..35),
                                    decoding_position raises TypeError (track_linearization:
                                    "edge_spacing has invalid type: tuple")
v0.6.9-style vars() row with tuple edge_order -> Environment(**row) raises ValidationError
v0.6.9-style pickled state with tuple edge_order -> unpickles (no validation on __setstate__);
    Environment(**env.get_params()), which a detector's fit runs, raises ValidationError
"""

import pickle
import warnings

import numpy as np
from track_linearization import make_track_graph

from non_local_detector.environment import Environment

graph = make_track_graph([(0, 0), (10, 0), (10, 10)], [(0, 1), (1, 2)])


def attempt(label, build):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = build()
    except Exception as error:  # noqa: BLE001
        first_line = str(error).splitlines()[0]
        print(f"{label:48s} -> {type(error).__name__}: {first_line}")
        return None
    print(f"{label:48s} -> ok")
    return result


attempt(
    "edge_order tuple of tuples",
    lambda: Environment(
        track_graph=graph, edge_order=((0, 1), (1, 2)), edge_spacing=0.0
    ),
)
attempt(
    "edge_order list of tuples",
    lambda: Environment(
        track_graph=graph, edge_order=[(0, 1), (1, 2)], edge_spacing=0.0
    ),
)
attempt(
    "position_range ndarray (2, 2)",
    lambda: Environment(position_range=np.array([[0.0, 100.0], [0.0, 100.0]])),
)
attempt(
    "position_range list of lists",
    lambda: Environment(position_range=[[0.0, 100.0], [0.0, 100.0]]),
)
attempt(
    "position_range list of tuples",
    lambda: Environment(position_range=[(0.0, 100.0), (0.0, 100.0)]),
)
attempt(
    "position_range tuples of np.float64",
    lambda: Environment(
        position_range=[(np.float64(0.0), np.float64(100.0))] * 2
    ),
)
attempt(
    "position_range tuples of np.float32",
    lambda: Environment(
        position_range=[(np.float32(0.0), np.float32(100.0))] * 2
    ),
)

env = attempt(
    "edge_spacing tuple (15.0,): construct",
    lambda: Environment(
        track_graph=graph, edge_order=[(0, 1), (1, 2)], edge_spacing=(15.0,)
    ),
)
if env is not None:
    fitted = attempt("edge_spacing tuple (15.0,): fit_place_grid", env.fit_place_grid)
    if fitted is not None:
        print("    edges_[0]:", fitted.edges_[0])
    attempt(
        "edge_spacing tuple (15.0,): decoding_position",
        lambda: env.decoding_position(np.array([[1.0, 0.0], [10.0, 5.0]])),
    )

# A parameter row as vars(Environment(...)) held it under v0.6.9: configuration
# plus every fitted attribute (None when unfitted). v0.6.9 had no _is_fitted.
V069_FITTED = (
    "edges_ place_bin_edges_ place_bin_centers_ centers_shape_ is_track_interior_ "
    "is_track_boundary_ track_graphDD distance_between_nodes_ "
    "track_graph_with_bin_centers_edges_ original_nodes_df_ "
    "place_bin_edges_nodes_df_ place_bin_centers_nodes_df_ nodes_df_"
).split()
row = {
    "environment_name": "",
    "place_bin_size": 2.0,
    "track_graph": graph,
    "edge_order": ((0, 1), (1, 2)),
    "edge_spacing": 0,
    "is_track_interior": None,
    "position_range": None,
    "infer_track_interior": True,
    "fill_holes": False,
    "dilate": False,
    "bin_count_threshold": 0,
}
attempt("v0.6.9-style row, tuple edge_order: Environment(**row)", lambda: Environment(**row))
attempt(
    "same row with list(edge_order)",
    lambda: Environment(**{**row, "edge_order": list(row["edge_order"])}),
)

# A pickle keeps the tuple (no validation on unpickle); a refit re-validates.
env = Environment(track_graph=graph, edge_order=[(0, 1), (1, 2)], edge_spacing=0.0)
state = env.__getstate__()
state["edge_order"] = ((0, 1), (1, 2))
legacy = Environment.__new__(Environment)
legacy.__setstate__(state)
legacy = pickle.loads(pickle.dumps(legacy))
print("unpickled environment keeps edge_order:", legacy.edge_order)
attempt(
    "Environment(**unpickled.get_params()) (detector fit)",
    lambda: Environment(**legacy.get_params()),
)
