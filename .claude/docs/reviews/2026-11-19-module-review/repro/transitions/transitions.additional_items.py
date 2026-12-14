"""Quick checks of three of the reviewers' additional one-line items (no
finding ids), plus the return shape behind transitions.E6.

1. RandomWalk with a per-dimension or matrix movement_var on a graph-distance
   path (use_manifold_distance=True, or a track graph) passes
   _validate_movement_var and fails at build inside SciPy.
2. A RandomWalk unpickled from a release <= 0.5.12 with use_diffusion=True
   keeps that attribute; RandomWalk(**vars(t)) raises, but building the
   unpickled object in place gives the Euclidean walk without an error.
3. estimate_movement_var returns np.cov's result: 0-d for 1-D position and
   (n_dims, n_dims) otherwise, not the documented (n_position_dim,).

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.additional_items.py

Observed output (main at 23369aa3, 2026-11-19):
    1. movement_var of shape (2,) or (2, 2) constructs; make_state_transition
       raises "ValueError: cannot reshape array of size 2 into shape (1,1)"
       (size 4 for the matrix).
    2. vars after __setstate__ keep use_diffusion=True;
       RandomWalk(**vars(walk)) raises ValidationError "RandomWalk(use_diffusion=
       True) is no longer supported"; walk.make_state_transition succeeds and
       equals the Euclidean walk bit for bit.
    3. estimate_movement_var: shape (2, 2) for 2-D position, () for 1-D.
"""

import numpy as np

import non_local_detector
from non_local_detector import Environment
from non_local_detector.continuous_state_transitions import (
    RandomWalk,
    estimate_movement_var,
)

print("package:", non_local_detector.__file__)

position = np.random.default_rng(0).uniform(0, 30, (2000, 2))
grid = Environment(place_bin_size=5.0).fit_place_grid(position)

print("\n1. per-dimension / matrix movement_var with use_manifold_distance=True")
for movement_var in (np.array([4.0, 4.0]), np.diag([4.0, 4.0])):
    walk = RandomWalk(movement_var=movement_var, use_manifold_distance=True)
    print(f"   constructed with movement_var shape {np.shape(movement_var)}")
    try:
        walk.make_state_transition([grid])
        print("   make_state_transition -> ok")
    except Exception as error:  # noqa: BLE001
        print(f"   make_state_transition -> {type(error).__name__}: {error}")

print("\n2. RandomWalk state of a release <= 0.5.12 with use_diffusion=True")
old_state = {
    "environment_name": "",
    "movement_var": 6.0,
    "movement_mean": 0.0,
    "use_diffusion": True,
}
walk = RandomWalk.__new__(RandomWalk)
walk.__setstate__(dict(old_state))
print("   vars after __setstate__:", vars(walk))
try:
    RandomWalk(**vars(walk))
    print("   RandomWalk(**vars(walk)) -> ok")
except Exception as error:  # noqa: BLE001
    print(f"   RandomWalk(**vars(walk)) -> {type(error).__name__}: {error}")
try:
    built = walk.make_state_transition([grid])
    euclidean = RandomWalk(movement_var=6.0).make_state_transition([grid])
    print(
        "   walk.make_state_transition -> ok; equals the Euclidean walk:",
        bool(np.array_equal(built, euclidean)),
    )
except Exception as error:  # noqa: BLE001
    print(f"   walk.make_state_transition -> {type(error).__name__}: {error}")

print("\n3. estimate_movement_var return shapes")
steps = np.random.default_rng(0).normal(size=(100, 2)).cumsum(axis=0)
print("   2-D position:", estimate_movement_var(steps).shape)
print("   1-D position:", estimate_movement_var(steps[:, 0]).shape)
