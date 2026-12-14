"""Place-field rate near a T (degree-3) junction: code heat kernel vs exact Kirchhoff kernel."""
import numpy as np, scipy.linalg
from scipy.stats import norm
from track_linearization import make_track_graph
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.diffusion import environment_graph, build_laplacian

d, h, Larm = 3, 2.0, 100.0
pos = [(0.0, 0.0), (Larm, 0.0), (-Larm*0.5, Larm*0.866), (-Larm*0.5, -Larm*0.866)]
edges = [(0, 1), (0, 2), (0, 3)]
env = Environment(track_graph=make_track_graph(pos, edges), edge_order=edges, edge_spacing=0.0, place_bin_size=h).fit_place_grid()
graph, node_order, bs = environment_graph(env)
eid = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[node_order]
c = env.place_bin_centers_[node_order, 0]
dist = np.array([ci - (c[eid == e].min() - bs[eid == e][0]/2) for ci, e in zip(c, eid)])
sigma = np.sqrt(12.5)
w, V = scipy.linalg.eigh(build_laplacian(graph).toarray())
K = (V * np.exp(-sigma**2/2 * w)) @ V.T
def F(z): return norm.cdf(z / sigma)
lo, hi = dist - h/2, dist + h/2
Kex = np.zeros_like(K)
for j in range(len(c)):
    a = dist[j]
    same = eid == eid[j]
    refl = F(hi + a) - F(lo + a)
    Kex[:, j] = np.where(same, (F(hi - a) - F(lo - a)) + (2/d - 1)*refl, 2/d*refl)
    # (far arm ends at 100 cm >> sigma; ignore)
occ = np.ones(len(c)) * h  # uniform occupancy, seconds per bin ~ width
rate = np.where((eid == eid[0]) & (dist < 20), 20.0, 1.0)
spk = rate * occ
r_code = (K @ spk) / (K @ occ)
r_ex = (Kex @ spk) / (Kex @ occ)
for e in np.unique(eid):
    sel = np.flatnonzero(eid == e)[np.argsort(dist[eid == e])][:8]
    print(f"arm {e} first bins dist={dist[sel]}")
    print("   code :", np.round(r_code[sel], 2))
    print("   exact:", np.round(r_ex[sel], 2))
