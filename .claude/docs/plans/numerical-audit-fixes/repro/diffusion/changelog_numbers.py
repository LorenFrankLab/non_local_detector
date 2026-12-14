"""Re-measure the remaining changelog numbers (small sizes, <= 500 bins)."""

import importlib.util
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy.linalg
from scipy.stats import norm
from track_linearization import make_track_graph

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import diffusion as new

warnings.simplefilter("ignore")
spec = importlib.util.spec_from_file_location(
    "old_diffusion", "/Users/edeno/.cache/nld-audit-fixes/phase3/old_diffusion.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
SIGMA = np.sqrt(12.5)
T = SIGMA**2 / 2


def kernels(env, sigma=SIGMA):
    """Old mass kernel (expm of the 1/d^2 Laplacian) and the new one."""
    graph, _, bins = new.environment_graph(env)
    root = np.sqrt(bins)
    k_new = root[:, None] * scipy.linalg.expm(
        -(sigma**2) / 2 * new.build_laplacian(graph).toarray()
    ) / root[None, :]
    old_graph = old._linearized_graph(env)[0] if env.track_graph is not None else old._nd_grid_graph(env)[0]
    k_old = scipy.linalg.expm(-(sigma**2) / 2 * old.build_laplacian(old_graph).toarray())
    return k_old, k_new, bins


# 1. T-junction rates (repro junction_rate.py).
d, h, arm = 3, 2.0, 100.0
nodes = [(0.0, 0.0), (arm, 0.0), (-arm * 0.5, arm * 0.866), (-arm * 0.5, -arm * 0.866)]
edges = [(0, 1), (0, 2), (0, 3)]
env = Environment(
    track_graph=make_track_graph(nodes, edges), edge_order=edges, edge_spacing=0.0,
    place_bin_size=h,
).fit_place_grid()
k_old, k_new, bins = kernels(env)
_, order, _ = new.environment_graph(env)
eid = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[order]
c = env.place_bin_centers_[order, 0]
dist = np.array([ci - (c[eid == e].min() - bins[eid == e][0] / 2) for ci, e in zip(c, eid)])
F = lambda z: norm.cdf(z / SIGMA)  # noqa: E731
lo, hi = dist - h / 2, dist + h / 2
k_exact = np.zeros_like(k_new)
for j in range(len(c)):
    same = eid == eid[j]
    reflected = F(hi + dist[j]) - F(lo + dist[j])
    k_exact[:, j] = np.where(
        same, F(hi - dist[j]) - F(lo - dist[j]) + (2 / d - 1) * reflected, 2 / d * reflected
    )
occupancy = bins.copy()
spikes = np.where((eid == eid[0]) & (dist < 20), 20.0, 1.0) * occupancy
for name, k in (("old", k_old), ("new", k_new), ("exact", k_exact)):
    rate = (k @ spikes) / (k @ occupancy)
    first = [np.flatnonzero(eid == e)[np.argmin(dist[eid == e])] for e in np.unique(eid)]
    print(f"T-junction {name}: junction-bin rates {np.round(rate[first], 2)}")

# 2. Unequal bins (repro unequal.py), through Environment.
widths = np.r_[np.full(60, 2.0), np.full(100, 1.05)]
env = Environment(environment_name="u").fit_place_grid_from_edges(
    [np.r_[0.0, np.cumsum(widths)]], is_track_interior=np.ones(widths.size, bool)
)
k_old, k_new, bins = kernels(env)
edges1 = np.r_[0.0, np.cumsum(widths)]
x = (edges1[:-1] + edges1[1:]) / 2
a, b = edges1[:-1], edges1[1:]
j = 59
exact = norm.cdf((b - x[j]) / SIGMA) - norm.cdf((a - x[j]) / SIGMA)
exact += norm.cdf((b + x[j]) / SIGMA) - norm.cdf((a + x[j]) / SIGMA)
print(
    f"unequal: source bin 59, mass in 1.05 cm region old {k_old[60:, j].sum():.4f} "
    f"new {k_new[60:, j].sum():.4f} exact {exact[60:].sum():.4f}"
)
long_old, long_new, _ = kernels(env, sigma=np.sqrt(2e5))
for name, k in (("old", long_old), ("new", long_new)):
    m = k[:, 0]
    print(f"unequal long-time density ratio narrow/wide {name}: "
          f"{(m[60:] / widths[60:]).mean() / (m[:60] / widths[:60]).mean():.4f}")

# 3. Uniform kernels: old vs new.
cases = {
    "track_path": Environment(
        track_graph=make_track_graph([(0.0, 0.0), (100.0, 0.0)], [(0, 1)]),
        edge_order=[(0, 1)], edge_spacing=0.0, place_bin_size=2.0,
    ).fit_place_grid(),
    "grid_1d": Environment(position_range=[(0.0, 100.0)], place_bin_size=2.0)
    .fit_place_grid(position=np.linspace(0, 100, 500)[:, None], infer_track_interior=False),
    "grid_2d": Environment(position_range=[(0.0, 40.0), (0.0, 30.0)], place_bin_size=2.0)
    .fit_place_grid(
        position=np.random.default_rng(0).uniform([0, 0], [40, 30], (2000, 2)),
        infer_track_interior=False,
    ),
}
for name, env in cases.items():
    k_old, k_new, bins = kernels(env)
    big = k_old > 1e-12
    print(
        f"uniform {name} ({bins.size} bins): max elementwise rel diff "
        f"{np.max(np.abs(k_new - k_old)[big] / k_old[big]):.2e}"
    )

# 4. A main-fitted clusterless model decoded with the new operator (tagged).
sys.argv = ["", "check", "/Users/edeno/.cache/nld-audit-fixes/phase3/prechange_main"]
stored = {}
exec(
    Path("/Users/edeno/.cache/nld-audit-fixes/phase3/stored_models.py")
    .read_text()
    .split('names = ("sorted_spikes_diffusion"')[0],
    stored,
)
directory = Path(sys.argv[2])
det = pickle.loads((directory / "clusterless_diffusion.pkl").read_bytes())
for entry in det.encoding_model_.values():
    entry["diffusion_operator"] = new.DIFFUSION_OPERATOR
got = stored["decode"]("clusterless_diffusion", det).acausal_posterior.values
reference = np.load(directory / "clusterless_diffusion_posterior.npy")
print(f"clusterless main model decoded with the new kernel: max|d posterior| "
      f"{np.nanmax(np.abs(got - reference)):.3e}")
