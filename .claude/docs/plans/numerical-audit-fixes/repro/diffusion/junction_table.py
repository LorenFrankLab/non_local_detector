"""Other-arm share / exact Kirchhoff share: pre-change operator vs this code.

Stars of 30 cm arms (<= 480 bins), sigma = sqrt(12.5).
"""

import importlib.util

import numpy as np
import scipy.sparse.linalg
from scipy.stats import norm
from track_linearization import make_track_graph

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import diffusion as new

spec = importlib.util.spec_from_file_location(
    "old_diffusion", "/Users/edeno/.cache/nld-audit-fixes/phase3/old_diffusion.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
SIGMA = np.sqrt(12.5)
ARM = 29.9999  # just under 30 cm, so every arm splits into whole bins


def star(d, h):
    ang = np.linspace(0, 2 * np.pi, d, endpoint=False)
    nodes = [(0.0, 0.0)] + [(ARM * np.cos(a), ARM * np.sin(a)) for a in ang]
    edges = [(0, k) for k in range(1, d + 1)]
    return Environment(
        track_graph=make_track_graph(nodes, edges), edge_order=edges,
        edge_spacing=0.0, place_bin_size=h,
    ).fit_place_grid()


def ratios(d, h, targets):
    env = star(d, h)
    graph, node_order, bins = new.environment_graph(env)
    assert bins.size <= 500 and np.ptp(bins) < 1e-4
    eid = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[node_order]
    c = env.place_bin_centers_[node_order, 0]
    start = {e: c[eid == e].min() - bins[eid == e][0] / 2 for e in np.unique(eid)}
    dist = c - np.array([start[e] for e in eid])
    first = eid == eid.min()
    lap_new = new.build_laplacian(graph)
    lap_old = old.build_laplacian(old._linearized_graph(env)[0])
    root = np.sqrt(bins)
    t = SIGMA**2 / 2
    rows = []
    for a in targets:
        src = np.flatnonzero(first)[np.argmin(np.abs(dist[first] - a))]
        unit = np.zeros(bins.size)
        unit[src] = 1.0
        col_new = root * scipy.sparse.linalg.expm_multiply(-t * lap_new, unit / root)
        col_old = scipy.sparse.linalg.expm_multiply(-t * lap_old, unit)
        exact = 2 * (d - 1) / d * norm.sf(dist[src] / SIGMA)
        rows.append((dist[src], col_old[~first].sum() / exact, col_new[~first].sum() / exact))
    return rows


print("2 cm bins: a -> before/after")
for d in (2, 3, 4, 5):
    print(f"d={d}: " + "  ".join(
        f"a={a:.0f}: {o:.3f}/{n:.3f}" for a, o, n in ratios(d, 2.0, (1, 3, 5, 7))
    ))
print("convergence, source ~7 cm: h a before/after")
for d in (2, 3, 4):
    parts = []
    for h in (2.0, 1.0, 0.5, 0.25):
        ((a, o, n),) = ratios(d, h, (7.0,))
        parts.append(f"h={h}: a={a:.3f} {o:.3f}/{n:.3f}")
    print(f"d={d}: " + "  ".join(parts))
