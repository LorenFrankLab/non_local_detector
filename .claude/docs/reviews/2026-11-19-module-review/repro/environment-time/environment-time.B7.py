"""environment-time.B7: an edge_order that omits a graph edge fails with a bare KeyError.

Claim
-----
``_validate_track_graph`` checks that each ``edge_order`` entry is a graph
edge (environment.py:1036-1060) but not that every graph edge is listed. Bins
are built for all graph edges (2514), and looking up each node's edge start
(2458-2467) raises ``KeyError: <edge_id>`` from inside the fit, without
naming ``edge_order``.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B7.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
Y graph, edges (0,1), (1,2), (1,3); edge_order=[(0,1), (1,2)]:
    Environment(...) constructs (no validation error)
    fit_place_grid() raises KeyError: 2
    SortedSpikesDecoder.fit(...) with position on the two listed arms only:
        raises KeyError: 2 (from track_linearization, before the grid is built)
With all three edges listed the fit succeeds (15 bins).
"""

import warnings

import numpy as np
from track_linearization import make_track_graph

from non_local_detector import SortedSpikesDecoder
from non_local_detector.environment import Environment

graph = make_track_graph(
    [(0, 0), (10, 0), (10, 10), (10, -10)], [(0, 1), (1, 2), (1, 3)]
)


def attempt(label, call):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = call()
    except Exception as error:  # noqa: BLE001
        import traceback

        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(
            f"{label}: {type(error).__name__}: {error} "
            f"(raised in {frame.filename.split('site-packages/')[-1].split('src/')[-1]}:"
            f"{frame.lineno} {frame.name})"
        )
        return None
    print(f"{label}: ok")
    return result


env = attempt(
    "construct with edge_order=[(0,1),(1,2)]",
    lambda: Environment(
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
        place_bin_size=2.0,
    ),
)
attempt("fit_place_grid()", env.fit_place_grid)

full = attempt(
    "fit_place_grid() with all three edges",
    lambda: Environment(
        track_graph=graph,
        edge_order=[(0, 1), (1, 2), (1, 3)],
        edge_spacing=0.0,
        place_bin_size=2.0,
    ).fit_place_grid(),
)
print("  bins with all edges listed:", len(full.place_bin_centers_))

# Detector path: the animal only visits the two listed arms.
rng = np.random.default_rng(0)
n_time = 2000
time = np.arange(n_time) / 500.0
phase = (time / 2.0) % 1.0
position = np.stack(
    [
        np.where(phase < 0.5, 20 * phase, 10.0),
        np.where(phase < 0.5, 0.0, 20 * (phase - 0.5)),
    ],
    axis=1,
)
spike_times = [np.sort(rng.uniform(time[0], time[-1], 200)) for _ in range(3)]
detector = SortedSpikesDecoder(
    environments=[
        Environment(
            track_graph=graph,
            edge_order=[(0, 1), (1, 2)],
            edge_spacing=0.0,
            place_bin_size=2.0,
        )
    ]
)
attempt("SortedSpikesDecoder.fit", lambda: detector.fit(time, position, spike_times))
