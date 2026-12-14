"""Effect of wall renormalization on a filter whose likelihood sits at the wall.

Compares the package RandomWalk (truncate + row-renormalize) with a reflecting
random walk (out-of-range Gaussian mass folded back at the wall), which is
symmetric and doubly stochastic, so its stationary distribution is uniform.
"""
import numpy as np
from scipy.stats import norm

from non_local_detector.continuous_state_transitions import RandomWalk
from non_local_detector.environment import Environment

np.set_printoptions(precision=3, suppress=True)
env = Environment(place_bin_size=2.0).fit_place_grid(
    np.linspace(0.0, 100.0, 1001)[:, None], infer_track_interior=False
)
c = env.place_bin_centers_[:, 0]
edges = env.edges_[0]
lo, hi = edges[0], edges[-1]
sd = np.sqrt(6.0)
T = RandomWalk(movement_var=6.0).make_state_transition([env])

# Reflecting walk: bin-integrated Gaussian with mirror images at both walls.
cdf = lambda x, m: norm.cdf(x, loc=m, scale=sd)
R = np.zeros_like(T)
for k in range(-3, 4):  # images
    for sgn in (1, -1):
        if k == 0 and sgn == -1:
            pass
        # image of the source position: reflections across lo and hi
    pass
L = hi - lo
for i, m in enumerate(c):
    row = np.zeros(len(c))
    for k in range(-3, 4):
        for img in (m + 2 * k * L, 2 * lo - m + 2 * k * L):
            row += cdf(edges[1:], img) - cdf(edges[:-1], img)
    R[i] = row
print("reflecting rows sum", R.sum(1).min(), R.sum(1).max(), "col sums", R.sum(0).min(), R.sum(0).max())

# Same bin-integrated kernel, but truncated and renormalized (the package's choice up to
# center-vs-integral discretisation)
B = np.array([cdf(edges[1:], m) - cdf(edges[:-1], m) for m in c])
Bn = B / B.sum(1, keepdims=True)
print("max |package T - truncated bin-integrated|", np.max(np.abs(T - Bn)))

def steady(Tm, like, n=2000):
    p = np.full(len(c), 1 / len(c))
    for _ in range(n):
        p = like * (p @ Tm); p /= p.sum()
    return p

for like_sd in (4.0, 10.0):
    like = norm.pdf(c, loc=lo, scale=like_sd)
    pT, pR = steady(T, like), steady(R, like)
    print(f"likelihood N(wall, {like_sd}) : posterior mean package {np.sum(pT * c):.3f} cm, "
          f"reflecting {np.sum(pR * c):.3f} cm; p(edge bin) package {pT[0]:.3f} reflecting {pR[0]:.3f}")
like = np.ones(len(c))
print("flat likelihood edge bin p/uniform: package", steady(T, like)[0] * len(c), "reflecting", steady(R, like)[0] * len(c))
