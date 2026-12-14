"""Same linear bins, different track topology: is the grid fingerprint the same,
and does a clusterless diffusion model fit on one predict on the other?"""
import warnings
import numpy as np
from track_linearization import make_track_graph
import non_local_detector
from non_local_detector import Environment, time_edges_from_centers
from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS
from non_local_detector.likelihoods.common.validation import environment_grid_fingerprint
from non_local_detector.likelihoods.diffusion import environment_graph, build_laplacian
from non_local_detector.likelihoods.mark_reference import fit_mark_references

print("source:", non_local_detector.__file__)
warnings.simplefilter("ignore")
record = _CLUSTERLESS_ALGORITHMS["clusterless_diffusion"]

def environment(kind):
    if kind == "straight":
        nodes = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0)]
        edges = [(0, 1), (1, 2)]
    else:  # two arms that both start at node 0
        nodes = [(0.0, 0.0), (50.0, 0.0), (0.0, 50.0)]
        edges = [(0, 1), (0, 2)]
    graph = make_track_graph(nodes, edges)
    return Environment(
        place_bin_size=5.0, track_graph=graph, edge_order=edges, edge_spacing=0.0
    ).fit_place_grid()

straight, branched = environment("straight"), environment("branched")
fp_s, fp_b = environment_grid_fingerprint(straight), environment_grid_fingerprint(branched)
print("fingerprints equal:", fp_s == fp_b, fp_s["centers_shape"], fp_s["n_interior_bins"])
lap_s = build_laplacian(environment_graph(straight)[0]).toarray()
lap_b = build_laplacian(environment_graph(branched)[0]).toarray()
print("Laplacians equal:", lap_s.shape == lap_b.shape and np.allclose(lap_s, lap_b),
      "| entries that differ:", int(np.sum(~np.isclose(lap_s, lap_b))) if lap_s.shape == lap_b.shape else "shape")

rng = np.random.default_rng(0)
n = 3000
time = np.arange(n) / 100.0
position = (50.0 + 49.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]  # linear position
spike_times = np.sort(rng.uniform(time[0], time[-1], 500))
marks = rng.normal(0.0, 20.0, size=(500, 2))
reference = fit_mark_references([marks], 24.0, [np.ones(len(marks))])
model = record.fit(time, position, [spike_times], [marks], straight, disable_progress_bar=True)

def predict(env):
    return np.asarray(record.predict(
        time[:3], position[:3], [np.array([time[1]])], [marks[:1]],
        **{**model, "environment": env}, mark_reference=reference, is_local=False,
        time_edges=time_edges_from_centers(time[:3])), dtype=np.float64)

ll_s = predict(straight)
try:
    ll_b = predict(branched)
    print("predict on the branched environment with the straight-track model: no error;",
          f"max |ll difference| = {np.abs(ll_b - ll_s).max():.4g} nats")
except Exception as error:
    print("predict on the branched environment RAISED", type(error).__name__, str(error)[:200])
