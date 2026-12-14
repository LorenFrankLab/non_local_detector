"""environment-time: quick checks of the reviewers' additional one-line items.

These were not full findings; each is checked once at small size so the
record says which are real.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.additional-items.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
1. NaN replaced by 0 then get_bin_ind, 2-D arena at [50,100]x[60,110]:
   DataQualityWarning "3 position(s) snapped to the nearest interior bin; max
   finite snap distance 79.516 vs threshold 4.000" for rows the callers
   (models/base.py:856, 956; sorted_spikes_diffusion.py:235) mask afterwards. Real.
2. 1-D grid, NaN sample: get_bin_ind returns the last bin (9 of 10), no warning. Real.
3. bin_count_threshold above every count: fit_place_grid raises
   ValueError "need at least one array to concatenate". Real.
4. Duplicate edge_id values: Environment constructs; fit_place_grid raises
   IndexError "boolean index did not match indexed array" inside
   get_track_grid. Loud but unhelpful; not the silent collapse described.
5. place_bin_size=[2.0, 2.0] (a list): TypeError "'>' not supported between
   instances of 'list' and 'float'", not a ValidationError. Real.
6. float32 position_time at t = 5000 s, 500 Hz (all 1000 samples distinct):
   DataError "Irregular position_time requires explicit continuous tracking
   intervals"; the cause, "position_time has insufficient precision for its
   bin widths", is kept only as __cause__. With valid_position_intervals, as
   the hint says, the support builds and no precision check runs. Real.
7. vars(Environment()) round trip: Environment(**vars(env)) raises TypeError
   (unexpected keyword argument '_cache'). CHANGELOG [Unreleased] records it
   ("Use it [get_params] to store environment parameters instead of
   vars(environment), which now also holds the cache"), so already known.
"""

import warnings

import networkx as nx
import numpy as np

from non_local_detector.encoding_time import EncodingSupport
from non_local_detector.environment import Environment


def attempt(label, call):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = call()
    except Exception as error:  # noqa: BLE001
        cause = error.__cause__
        print(
            f"{label}: {type(error).__name__}: {str(error).splitlines()[0][:150]}"
            + (f"  [cause: {str(cause).splitlines()[0][:110]}]" if cause else "")
        )
        return None
    messages = [f"{w.category.__name__}: {str(w.message)[:150]}" for w in caught]
    print(f"{label}: ok -> {result!r}"[:200], "| warnings:", messages)
    return result


rng = np.random.default_rng(0)

# 1. NaN -> 0 rows snap far and warn.
arena = Environment(place_bin_size=2.0).fit_place_grid(
    rng.uniform([50.0, 60.0], [100.0, 110.0], (20000, 2))
)
attempt(
    "1. get_bin_ind(nan_to_num(NaN rows)), 2-D arena at [50,100]x[60,110]",
    lambda: arena.get_bin_ind(np.nan_to_num(np.full((3, 2), np.nan), nan=0.0)).shape,
)

# 2. NaN in a 1-D grid.
line = Environment(place_bin_size=1.0).fit_place_grid(np.linspace(0, 10, 200))
attempt(
    "2. 1-D get_bin_ind(NaN)",
    lambda: (line.get_bin_ind(np.array([[np.nan]])).tolist(), line.centers_shape_),
)

# 3. No interior bin.
attempt(
    "3. bin_count_threshold above every count",
    lambda: Environment(place_bin_size=2.0, bin_count_threshold=10**9)
    .fit_place_grid(rng.uniform(0, 20, (500, 2)))
    .centers_shape_,
)

# 4. Duplicate edge_id.
graph = nx.Graph()
for node, pos in enumerate([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]):
    graph.add_node(node, pos=pos)
graph.add_edge(0, 1, distance=10.0, edge_id=0)
graph.add_edge(1, 2, distance=10.0, edge_id=0)
duplicate = attempt(
    "4. duplicate edge_id: construct",
    lambda: Environment(
        track_graph=graph, edge_order=[(0, 1), (1, 2)], edge_spacing=0.0
    ),
)
if duplicate is not None:
    attempt(
        "4. duplicate edge_id: fit_place_grid",
        lambda: duplicate.fit_place_grid().edges_[0].round(1).tolist(),
    )

# 5. place_bin_size as a list.
attempt("5. place_bin_size=[2.0, 2.0]", lambda: Environment(place_bin_size=[2.0, 2.0]))

# 6. float32 position_time.
time32 = (5000.0 + np.arange(1000) / 500.0).astype(np.float32)
position = np.linspace(0, 10, 1000)[:, None]
attempt("6. EncodingSupport(float32 time at 5000 s, 500 Hz)", lambda: EncodingSupport(time32, position).bounds)
attempt(
    "6. same with valid_position_intervals (the hint)",
    lambda: len(
        EncodingSupport(
            time32,
            position,
            valid_position_intervals=[[float(time32[0]), float(time32[-1])]],
        ).segments
    ),
)
print(
    "   distinct float32 sample times:",
    np.unique(time32).size,
    "of",
    time32.size,
)

# 7. vars() round trip.
attempt("7. Environment(**vars(Environment()))", lambda: Environment(**vars(Environment())))
