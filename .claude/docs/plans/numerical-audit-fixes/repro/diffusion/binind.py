"""Tie-breaking of positions exactly on bin edges in Environment.get_bin_ind."""
import numpy as np
from track_linearization import make_track_graph
from non_local_detector.environment import Environment

pos = np.linspace(0, 10, 101)[:, None]
env = Environment(place_bin_size=2.0).fit_place_grid(pos, infer_track_interior=False)
e = env.edges_[0]; print("1-D edges", e)
q = e[:, None]
print("1-D bin of each edge value:", env.get_bin_ind(q), " (np.digitize-style right-bin:", np.clip(np.searchsorted(e, e, 'right') - 1, 0, len(e) - 2), ")")
hist = np.histogram(e, bins=e)[0]; print("np.histogram counts of edge values:", hist)

# linearized track
tg = make_track_graph([(0, 0), (10, 0), (20, 0)], [(0, 1), (1, 2)])
env2 = Environment(track_graph=tg, edge_order=[(0, 1), (1, 2)], edge_spacing=0.0, place_bin_size=2.0).fit_place_grid()
e2 = env2.edges_[0]; print("track edges", e2)
print("track bin of each edge value:", env2.get_bin_ind(e2[:, None]))

# 2-D
rng = np.random.default_rng(0)
p2 = rng.uniform(0, 10, (5000, 2)); p2[0] = (0, 0); p2[1] = (10, 10)
env3 = Environment(place_bin_size=2.0).fit_place_grid(p2, infer_track_interior=False)
ex, ey = env3.edges_
print("2-D x edges", ex)
pts = np.column_stack([ex[1:-1], np.full(ex.size - 2, 5.0)])
print("2-D x-bin of interior edge values:", np.unravel_index(env3.get_bin_ind(pts), env3.centers_shape_)[0])
