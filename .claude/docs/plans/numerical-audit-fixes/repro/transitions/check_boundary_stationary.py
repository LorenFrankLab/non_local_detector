"""Stationary distribution / boundary depletion of the row-normalized RandomWalk."""
import numpy as np

from non_local_detector.continuous_state_transitions import RandomWalk
from non_local_detector.environment import Environment

np.set_printoptions(precision=3, suppress=True)
# 1-D track 0..100 cm, default bin size 2 cm, default movement_var 6
env = Environment(place_bin_size=2.0).fit_place_grid(
    np.linspace(0.0, 100.0, 1001)[:, None], infer_track_interior=False
)
T = RandomWalk(movement_var=6.0).make_state_transition([env])
print("n_bins", T.shape[0], "row sums range", T.sum(1).min(), T.sum(1).max())
# Stationary distribution
w, v = np.linalg.eig(T.T)
pi = np.real(v[:, np.argmin(np.abs(w - 1))]); pi /= pi.sum()
print("stationary pi / uniform, first 6 bins:", pi[:6] * len(pi))
print("stationary pi / uniform, middle bins:", pi[24:27] * len(pi))
# Detailed-balance check: pi proportional to unnormalised row sums?
from scipy.stats import norm
c = env.place_bin_centers_[:, 0]
G = norm.pdf(c[None], loc=c[:, None], scale=np.sqrt(6.0))
Z = G.sum(1)
print("max |pi - Z/sum Z|:", np.max(np.abs(pi - Z / Z.sum())))
# Flat-likelihood diffusion from uniform for 50 steps
p = np.full(len(c), 1 / len(c))
for _ in range(50):
    p = p @ T
print("after 50 flat steps from uniform, p/uniform first 6 bins:", p[:6] * len(c))

# 2-D open field 100 x 100 cm, bin 4 cm
xy = np.stack(np.meshgrid(np.linspace(0, 100, 101), np.linspace(0, 100, 101)), -1).reshape(-1, 2)
env2 = Environment(place_bin_size=4.0).fit_place_grid(xy, infer_track_interior=False)
T2 = RandomWalk(movement_var=6.0).make_state_transition([env2])
w2, v2 = np.linalg.eig(T2.T)
pi2 = np.real(v2[:, np.argmin(np.abs(w2 - 1))]); pi2 /= pi2.sum()
grid = (pi2 * len(pi2)).reshape(env2.centers_shape_)
print("2-D stationary pi / uniform: corner", grid[0, 0], "edge-mid", grid[0, grid.shape[1] // 2],
      "center", grid[grid.shape[0] // 2, grid.shape[1] // 2])
