"""Item 2: cost of one get_position_at_time + snap call vs tracking length."""

import sys
import time

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402
from track_linearization import make_track_graph, project_1d_to_2d  # noqa: E402

from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods.common import (  # noqa: E402
    get_position_at_time,
    snap_off_track_positions,
)

rng = np.random.default_rng(0)
W_NODES = [(0.0, 81.0), (0.0, 0.0), (31.0, 0.0), (31.0, 75.0), (61.0, 0.0), (61.0, 80.0)]
W_EDGES = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]
graph = make_track_graph(W_NODES, W_EDGES)
wtrack = Environment(track_graph=graph, edge_order=W_EDGES, edge_spacing=0.0,
                     place_bin_size=2.0).fit_place_grid()
grid = Environment(place_bin_size=1.0, position_range=((0.0, 200.0),)).fit_place_grid(
    np.array([[0.0], [200.0]]), infer_track_interior=False)


def best(f, n=20):
    values = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        values.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(values))


for n_samples in (10_000, 600_000, 1_800_000):
    t = np.arange(n_samples) / 500.0
    for name, env in (("1-D grid", grid), ("W-track", wtrack)):
        if env is grid:
            pos = pc.random_walk(n_samples, 1, 200.0, rng, step=0.5)
        else:
            pos = project_1d_to_2d(pc.random_walk(n_samples, 1, 296.0, rng, step=0.5)[:, 0],
                                   graph, W_EDGES, 0.0)
        for n_points in (2, 30, 1000):
            x = np.sort(rng.uniform(t[100], t[100] + 1.0, n_points))
            ms = best(lambda: snap_off_track_positions(
                get_position_at_time(t, pos, x + rng.uniform(0, 1e-6), env), env))
            print(f"{name}, {n_samples} tracking samples, {n_points} spikes: "
                  f"{ms:.3f} ms per call", flush=True)
