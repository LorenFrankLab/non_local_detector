"""Stationary distribution of the track-graph RandomWalk on a Y track.

The row-normalized symmetric kernel K_ij = g(d_ij) / Z_i is reversible with
stationary distribution pi_i proportional to Z_i = sum_j g(d_ij), so it is
not uniform: it piles up at the junction and is depleted at the arm ends.
"""
import networkx as nx
import numpy as np

from non_local_detector.continuous_state_transitions import RandomWalk
from non_local_detector.environment import Environment

np.set_printoptions(precision=3, suppress=True)
positions = {0: (0.0, 0.0), 1: (0.0, 50.0), 2: (-35.0, 85.0), 3: (35.0, 85.0)}
edges = [(0, 1), (1, 2), (1, 3)]
graph = nx.Graph()
for node, position in positions.items():
    graph.add_node(node, pos=position)
for edge_id, (a, b) in enumerate(edges):
    graph.add_edge(a, b, distance=float(np.linalg.norm(np.subtract(positions[a], positions[b]))), edge_id=edge_id)
env = Environment(place_bin_size=2.0, track_graph=graph, edge_order=edges, edge_spacing=0.0).fit_place_grid()
T = RandomWalk(movement_var=6.0).make_state_transition([env])
interior = env.is_track_interior_flat_
print("n bins", T.shape[0], "interior", interior.sum())
w, v = np.linalg.eig(T.T)
pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
rel = pi / (1 / interior.sum())
df = env.place_bin_centers_nodes_df_
edge_id = np.asarray(df.edge_id)
for e in range(3):
    idx = np.flatnonzero(edge_id == e)
    print(f"edge {e}: pi/uniform first 3 {rel[idx[:3]]} last 3 {rel[idx[-3:]]}")
widths = np.diff(env.edges_[0])
print("bin widths per edge", [np.unique(np.round(widths[edge_id == e], 3)) for e in range(3)])
