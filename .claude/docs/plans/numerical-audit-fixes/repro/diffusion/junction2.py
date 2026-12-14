"""Junction leak vs bin size, and with finite-volume (star-mesh) junction weights 2/(d h^2)."""
import numpy as np, scipy.linalg
from scipy.stats import norm
from track_linearization import make_track_graph
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.diffusion import environment_graph, build_laplacian

def run(d, h, sigma, a_bins, L=150.0, fv=False):
    angles = np.linspace(0, 2*np.pi, d, endpoint=False)
    pos = [(0.0, 0.0)] + [(L*np.cos(a), L*np.sin(a)) for a in angles]
    edges = [(0, k) for k in range(1, d+1)]
    env = Environment(track_graph=make_track_graph(pos, edges), edge_order=edges, edge_spacing=0.0, place_bin_size=h).fit_place_grid()
    graph, node_order, bs = environment_graph(env)
    eid = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[node_order]
    c = env.place_bin_centers_[node_order, 0]
    dist = np.array([ci - (c[eid == e].min() - bs[eid == e][0]/2) for ci, e in zip(c, eid)])
    Lap = build_laplacian(graph).toarray()
    if fv:
        end = np.flatnonzero(dist < bs[0])  # end bins adjacent to vertex
        for i in end:
            for j in end:
                if i != j and eid[i] != eid[j]:
                    Lap[i, j] = -2/(d*h*h)
        np.fill_diagonal(Lap, 0); np.fill_diagonal(Lap, -Lap.sum(1))
    w, V = scipy.linalg.eigh(Lap)
    arm0 = np.unique(eid)[0]
    src = np.flatnonzero(eid == arm0)[np.argsort(dist[eid == arm0])[a_bins]]
    e = np.zeros(len(c)); e[src] = 1
    col = V @ (np.exp(-sigma**2/2*w) * (V.T @ e))
    a = dist[src]
    return col[eid != arm0].sum(), 2*(d-1)/d*norm.sf(a/sigma), a

sigma = np.sqrt(12.5)
for d in (3, 4):
    for h in (2.0, 1.0, 0.5, 0.25):
        a_bins = int(round(7.0/h - 0.5))
        disc, ex, a = run(d, h, sigma, a_bins)
        fv, _, _ = run(d, h, sigma, a_bins, fv=True)
        print(f"d={d} h={h:<5} a={a:.3f}: code leak={disc:.4f} fv-weights leak={fv:.4f} exact={ex:.4f} | code/exact={disc/ex:.3f} fv/exact={fv/ex:.3f}")
