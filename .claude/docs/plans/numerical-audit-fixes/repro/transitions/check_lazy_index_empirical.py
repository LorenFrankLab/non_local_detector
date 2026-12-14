"""LazyDenseTransition fancy indexing vs NumPy; EmpiricalMovement dead-end rows."""
import numpy as np

from non_local_detector.continuous_state_transitions import (
    EmpiricalMovement, RandomWalk, TransitionContext, Uniform,
)
from non_local_detector.environment import Environment
from non_local_detector.transition_operators import LazyDenseTransition, build_transition_operator

env = Environment(place_bin_size=10.0).fit_place_grid(
    np.linspace(0.0, 100.0, 101)[:, None], infer_track_interior=False
)
n = len(env.place_bin_centers_)
op = build_transition_operator([[RandomWalk(movement_var=30.0)]], [env], [n])
lazy = LazyDenseTransition(op)
dense = np.asarray(lazy)
keys = [
    (slice(2, 4), np.array([[0], [1]])),
    (np.array([[0], [1]]), slice(2, 4)),
    (slice(1, 3), np.array([0, 5])),
    (np.array([1, 2]), np.array([3, 4])),
    (3, np.array([[0, 1], [2, 3]])),
]
for key in keys:
    a, b = lazy[key], dense[key]
    same = a.shape == b.shape and np.allclose(a, b)
    print(f"key {key!r:60.60} lazy {a.shape} numpy {b.shape} match={same}")

# EmpiricalMovement: a bin entered only by the last step of a segment.
pos = np.array([5.0, 15.0, 25.0, 35.0, np.nan, 5.0, 15.0, 25.0, 15.0, 5.0])[:, None]
ctx = TransitionContext(position=pos)
T = EmpiricalMovement().make_state_transition([env], ctx)
print("EmpiricalMovement row sums:", np.round(T.sum(1), 3))
print("column 3 (bin 30-40) inflow:", np.round(T[:, 3], 3))
