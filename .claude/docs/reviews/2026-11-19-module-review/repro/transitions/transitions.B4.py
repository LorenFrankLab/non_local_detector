"""transitions.B4: the direction of a nonzero movement_mean changed since
v0.6.9 and CHANGELOG [Unreleased] does not say so.

Claim: on a Euclidean grid, RandomWalk with movement_mean != 0 now steps by
+movement_mean (as documented). Releases up to v0.6.9 stacked the per-center
densities with axis=1 (``git show v0.6.9:src/non_local_detector/
continuous_state_transitions.py``, _euclidean_random_walk), the transposed
kernel, so a row's step was -movement_mean. Commit a15aedf5 (2026-04-17, not
in v0.6.9) changed it.

The v0.6.9 kernel is rebuilt here from its source text (np.stack(..., axis=1)
of scipy densities, then row-normalized), in float64.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B4.py

Observed output (main at 23369aa3, 2026-11-19):
    bin centers 1, 3, ..., 99 cm; row of the bin at 49.0 cm
    main:    peak at 53.0 cm, mean step +4.000 cm
    v0.6.9:  peak at 45.0 cm, mean step -4.000 cm
    max |main - v0.6.9| over interior rows 10..39 = 0.39880844804181287
"""

import numpy as np
from scipy.stats import multivariate_normal

import non_local_detector
from non_local_detector import Environment
from non_local_detector.continuous_state_transitions import RandomWalk

print("package:", non_local_detector.__file__)

environment = Environment(place_bin_size=2.0, position_range=[(0.0, 100.0)])
environment = environment.fit_place_grid(
    np.linspace(0.0, 100.0, 1001)[:, np.newaxis], infer_track_interior=False
)
centers = np.asarray(environment.place_bin_centers_, dtype=float)
movement_mean, movement_var = 4.0, 4.0

main = RandomWalk("", movement_var, movement_mean=movement_mean).make_state_transition(
    [environment]
)

# v0.6.9 _euclidean_random_walk followed by row normalization.
old = np.stack(
    [
        multivariate_normal(mean=center + movement_mean, cov=movement_var).pdf(centers)
        for center in centers
    ],
    axis=1,
)
old /= old.sum(axis=1, keepdims=True)

row = len(centers) // 2 - 1
x = centers.ravel()
print(f"bin centers {x[0]:g}, {x[1]:g}, ..., {x[-1]:g} cm; row of the bin at {x[row]} cm")
for name, matrix in (("main:   ", main), ("v0.6.9: ", old)):
    print(
        f"{name} peak at {x[np.argmax(matrix[row])]} cm, "
        f"mean step {matrix[row] @ x - x[row]:+.3f} cm"
    )
print("max |main - v0.6.9| over interior rows 10..39 =",
      float(np.max(np.abs(main[10:40] - old[10:40]))))
