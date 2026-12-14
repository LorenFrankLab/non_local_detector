"""environment-time.B6: edge_spacing as a NumPy scalar / tuple / array skips validation.

Claim
-----
``_validate_track_graph`` checks ``edge_spacing`` only when it is a Python
int/float or a list (environment.py:1063-1088, no else branch).
``_calculate_linear_position`` expands a scalar only for ``(int, float)``
(2442) and then indexes ``edge_spacing[ind]`` inside
``contextlib.suppress(IndexError)`` (2453-2454). ``np.int64(15)[0]`` raises
IndexError ("invalid index to scalar variable"), which is swallowed, so the
running offset never advances and every edge starts at linear position 0.

Reference: the same graph with ``edge_spacing=15`` (Python int): two 10 cm
edges give bin edges 0..10 and 25..35.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B6.py

Observed (main at 23369aa3, 2026-11-19)
---------------------------------------
edge_spacing=15            edges 0,2,..,10,25,27,..,35   increasing True   11 bins (1 gap)
edge_spacing=np.float64(15) same as 15 (np.float64 is a float)
edge_spacing=np.int64(15)  edges 0,2,..,10,2,4,..,10 (arms overlaid) increasing False,
                           10 bins, all interior, no error or warning
edge_spacing=np.float32(15) same as np.int64
edge_spacing=np.array(15.0) same as np.int64 (0-d array; what a DataJoint blob
                           returns for a stored NumPy scalar)
edge_spacing=(15.0,)       correct grid (tuples are indexable), unvalidated
edge_spacing=()            arms overlaid, no error (too-short tuple; IndexError swallowed)
edge_spacing=(-5.0,)       edges 0..10, 5..15 overlapping, no error (negative not checked)
edge_spacing=[15.0, 15.0]  ValidationError (wrong length; lists are validated)
Detector path (np.int64(15)): SortedSpikesDecoder.fit raises TypeError from
track_linearization ("edge_spacing has invalid type: int64") before the grid is built.
"""

import warnings

import numpy as np
from track_linearization import make_track_graph

from non_local_detector import SortedSpikesDecoder
from non_local_detector.environment import Environment

graph = make_track_graph([(0, 0), (10, 0), (10, 10)], [(0, 1), (1, 2)])
EDGE_ORDER = [(0, 1), (1, 2)]

for label, spacing in (
    ("15", 15),
    ("np.float64(15)", np.float64(15)),
    ("np.int64(15)", np.int64(15)),
    ("np.float32(15)", np.float32(15)),
    ("np.array(15.0)", np.array(15.0)),
    ("(15.0,)", (15.0,)),
    ("()", ()),
    ("(-5.0,)", (-5.0,)),
    ("[15.0, 15.0]", [15.0, 15.0]),
):
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            env = Environment(
                track_graph=graph,
                edge_order=EDGE_ORDER,
                edge_spacing=spacing,
                place_bin_size=2.0,
            ).fit_place_grid()
    except Exception as error:  # noqa: BLE001
        print(
            f"edge_spacing={label:16s} {type(error).__name__}: {str(error).splitlines()[0]}"
        )
        continue
    edges = env.edges_[0]
    print(
        f"edge_spacing={label:16s} edges {np.round(edges, 1).tolist()} "
        f"increasing {bool(np.all(np.diff(edges) > 0))}, "
        f"{len(env.place_bin_centers_)} bins, "
        f"{int(env.is_track_interior_.sum())} interior, warnings {len(caught)}"
    )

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
            edge_order=EDGE_ORDER,
            edge_spacing=np.int64(15),
            place_bin_size=2.0,
        )
    ]
)
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detector.fit(time, position, spike_times)
    print("detector fit with np.int64(15): no error")
except Exception as error:  # noqa: BLE001
    print(
        f"detector fit with np.int64(15): {type(error).__name__}: "
        f"{str(error).splitlines()[0]}"
    )
