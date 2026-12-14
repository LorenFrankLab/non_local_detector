"""transitions.B5: RandomWalkDirection1/2 build a flat-index triangle on
environments that are not 1-D.

Claim: both classes are documented "Only valid for 1D environments" but do not
check the environment. On a 2-D grid they keep the upper / lower triangle of
the (n_bins, n_bins) transition over flattened (C-order) bin indices, which is
not a direction of movement, and return a row-stochastic block without error.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B5.py

Observed output (main at 23369aa3, 2026-11-19), 8 x 8 grid of 5 cm bins with 36
interior bins, movement_var 25, from the interior bin at (17.5, 12.5):
    RandomWalkDirection1: no exception, upper triangular, interior rows sum to 1
        allowed dx in [0, 10]; at dx == 0 only dy in {0, 5, 10, 15};
        at dx > 0 dy from -10 to 15; P(dx > 0) = 0.514, P(dx < 0) = 0
    RandomWalkDirection2: no exception, lower triangular, interior rows sum to 1
        allowed dx in [-15, 0]; at dx == 0 only dy in {-10, -5, 0};
        P(dx < 0) = 0.519, P(dx > 0) = 0
"""

import numpy as np

import non_local_detector
from non_local_detector import Environment
from non_local_detector.continuous_state_transitions import (
    RandomWalkDirection1,
    RandomWalkDirection2,
)

print("package:", non_local_detector.__file__)

position = np.random.default_rng(0).uniform(0, 30, (2000, 2))
environment = Environment(place_bin_size=5.0).fit_place_grid(position)
centers = environment.place_bin_centers_
interior = environment.is_track_interior_flat_
print("grid shape:", environment.centers_shape_, "interior bins:", int(interior.sum()))

for cls in (RandomWalkDirection1, RandomWalkDirection2):
    transition = cls(movement_var=25.0).make_state_transition([environment])
    row_sums = transition.sum(axis=1)
    print(f"\n{cls.__name__}: shape {transition.shape}, no exception")
    print(" upper triangular:", bool(np.allclose(transition, np.triu(transition))),
          " lower triangular:", bool(np.allclose(transition, np.tril(transition))))
    print(" interior row sums min/max:", row_sums[interior].min(), row_sums[interior].max())
    # A middle interior bin: which displacements (dx, dy) have probability?
    middle = int(
        np.argmin(
            np.where(interior, np.linalg.norm(centers - centers[interior].mean(0), axis=1), np.inf)
        )
    )
    allowed = transition[middle] > 1e-12
    displacement = centers[allowed] - centers[middle]
    print(f" from bin {middle} at {centers[middle]}:")
    print("  allowed dx range:", displacement[:, 0].min(), displacement[:, 0].max())
    print("  allowed dy range:", displacement[:, 1].min(), displacement[:, 1].max())
    same_x = displacement[:, 0] == 0
    print("  allowed dy at dx == 0:", np.sort(displacement[same_x, 1]))
    print("  probability of dx > 0:", transition[middle][centers[:, 0] > centers[middle, 0]].sum())
    print("  probability of dx < 0:", transition[middle][centers[:, 0] < centers[middle, 0]].sum())

# Detector path: a 2-D detector accepts RandomWalkDirection1 in place of its
# RandomWalk and fits and decodes without error or warning.
import warnings

from non_local_detector import NonLocalSortedSpikesDetector
from non_local_detector.continuous_state_transitions import RandomWalk

time = np.linspace(0, 2, 61)
track = np.column_stack((5 + 4 * np.sin(time), 5 + 4 * np.cos(time)))
spikes = [np.array([0.1, 0.3, 0.8, 1.2, 1.9])]
kwargs = dict(
    environments=Environment(place_bin_size=2, position_range=((0, 10), (0, 10))),
    infer_track_interior=False,
    sampling_frequency=50.0,
)
default_types = NonLocalSortedSpikesDetector(**kwargs).continuous_transition_types
n_replaced = sum(isinstance(t, RandomWalk) for row in default_types for t in row)
directional_types = [
    [RandomWalkDirection1() if isinstance(t, RandomWalk) else t for t in row]
    for row in default_types
]
detector = NonLocalSortedSpikesDetector(
    continuous_transition_types=directional_types, **kwargs
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    detector.fit(position_time=time, position=track, spike_times=spikes)
    results = detector.predict(
        position_time=time,
        position=track,
        spike_times=spikes,
        time_edges=np.linspace(0, 2, 101),
    )
print(f"\ndetector on a 2-D grid with RandomWalkDirection1 ({n_replaced} RandomWalk replaced):")
print(" fit and predict ran; posterior finite:",
      bool(np.all(np.isfinite(results.acausal_state_probabilities))))
print(" warnings mentioning 1-D / RandomWalkDirection:",
      [str(w.message)[:80] for w in caught
       if "RandomWalkDirection" in str(w.message) or "1D" in str(w.message)])
