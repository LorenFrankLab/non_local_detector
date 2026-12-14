"""Compare graph heat kernel at a star junction vs metric-graph Kirchhoff heat kernel."""
import numpy as np, scipy.linalg
from scipy.stats import norm
from track_linearization import make_track_graph
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.diffusion import environment_graph, build_laplacian

def star(d, L=200.0):
    angles = np.linspace(0, 2*np.pi, d, endpoint=False)
    pos = [(0.0, 0.0)] + [(L*np.cos(a), L*np.sin(a)) for a in angles]
    edges = [(0, k) for k in range(1, d+1)]
    return make_track_graph(pos, edges), edges

for d in (2, 3, 4):
    tg, edges = star(d)
    env = Environment(track_graph=tg, edge_order=edges, edge_spacing=0.0, place_bin_size=2.0).fit_place_grid()
    graph, node_order, bin_sizes = environment_graph(env)
    L = build_laplacian(graph).toarray()
    centers = env.place_bin_centers_[node_order, 0]
    # arm id + distance from vertex for each interior bin
    nid = env.place_bin_centers_nodes_df_.node_id.to_numpy()[node_order]
    # arm by edge_id from df
    eid = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[node_order]
    # distance from vertex: linear position minus arm start (edge_order starts at node 0)
    starts = {e: centers[eid == e].min() - bin_sizes[eid == e][0]/2 for e in np.unique(eid)}
    dist = np.array([c - starts[e] for c, e in zip(centers, eid)])
    h = bin_sizes[0]
    w, V = scipy.linalg.eigh(L)
    for sigma in (np.sqrt(12.5), 8.0):
        t = sigma**2/2
        K = (V * np.exp(-t*w)) @ V.T
        for k_src in (0, 3):
            arm0 = np.unique(eid)[0]
            src = np.flatnonzero((eid == arm0))[np.argsort(dist[eid == arm0])[k_src]]
            a = dist[src]
            col = K[:, src]
            other = eid != arm0
            disc_other = col[other].sum()
            exact_other = 2*(d-1)/d * norm.sf(a/sigma)
            # exact bin masses
            ex = np.where(other, 2/d*(norm.cdf((dist+h/2+a)/sigma)-norm.cdf((dist-h/2+a)/sigma)),
                          (norm.cdf((dist+h/2-a)/sigma)-norm.cdf((dist-h/2-a)/sigma)) + (2/d-1)*(norm.cdf((dist+h/2+a)/sigma)-norm.cdf((dist-h/2+a)/sigma)))
            print(f"d={d} sigma={sigma:.2f} src a={a:.1f}: mass on other arms disc={disc_other:.4f} exact={exact_other:.4f} ratio={disc_other/exact_other:.3f}; src-bin mass disc={col[src]:.4f} exact={ex[src]:.4f}; max abs bin err={np.abs(col-ex).max():.4f}")
