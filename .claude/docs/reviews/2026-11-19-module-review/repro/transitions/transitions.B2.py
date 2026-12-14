"""transitions.B2: covariate transition classes accept list values at
construction and fail in make_state_transition.

Claim: DiscreteNonStationaryDiagonal / DiscreteNonStationaryCustom validate
their values through np.asarray (so lists pass __post_init__) but
make_state_transition uses the raw attribute and raises a bare TypeError. The
stationary siblings convert with np.asarray and accept the same lists.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B2.py

Observed output (main at 23369aa3, 2026-11-19):
    DiscreteStationaryDiagonal([0.9, 0.8]): ok, shape (2, 2)
    DiscreteStationaryCustom(list of lists): ok, shape (2, 2)
    DiscreteNonStationaryDiagonal([0.9, 0.8]): constructed
      make_state_transition -> TypeError: unsupported operand type(s) for -: 'float' and 'list'
    DiscreteNonStationaryCustom(list of lists): constructed
      make_state_transition -> TypeError: list indices must be integers or slices, not NoneType
    detector.fit with DiscreteNonStationaryDiagonal(list) -> TypeError: unsupported operand type(s) for -: 'float' and 'list'
    DiscreteNonStationaryDiagonal(np.array): ok, shape (5, 2, 2)
"""

import numpy as np

import non_local_detector
from non_local_detector import Environment, NonLocalSortedSpikesDetector
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryCustom,
    DiscreteNonStationaryDiagonal,
    DiscreteStationaryCustom,
    DiscreteStationaryDiagonal,
)

print("package:", non_local_detector.__file__)
covariates = {"speed": np.arange(5.0)}

out = DiscreteStationaryDiagonal([0.9, 0.8]).make_state_transition()
print("DiscreteStationaryDiagonal([0.9, 0.8]): ok, shape", out.transition_matrix.shape)
out = DiscreteStationaryCustom([[0.7, 0.3], [0.2, 0.8]]).make_state_transition()
print("DiscreteStationaryCustom(list of lists): ok, shape", out.transition_matrix.shape)

model = DiscreteNonStationaryDiagonal([0.9, 0.8], formula="1 + speed")
print("DiscreteNonStationaryDiagonal([0.9, 0.8]): constructed")
try:
    model.make_state_transition(covariates)
    print("  make_state_transition -> ok")
except Exception as error:  # noqa: BLE001
    print(f"  make_state_transition -> {type(error).__name__}: {error}")

model = DiscreteNonStationaryCustom([[0.7, 0.3], [0.2, 0.8]], formula="1 + speed")
print("DiscreteNonStationaryCustom(list of lists): constructed")
try:
    model.make_state_transition(covariates)
    print("  make_state_transition -> ok")
except Exception as error:  # noqa: BLE001
    print(f"  make_state_transition -> {type(error).__name__}: {error}")

# Detector path: the error surfaces at fit, after construction succeeded.
time = np.linspace(0, 2, 61)
detector = NonLocalSortedSpikesDetector(
    environments=Environment(place_bin_size=2, position_range=((0, 10), (0, 10))),
    infer_track_interior=False,
    sampling_frequency=50.0,
    discrete_transition_type=DiscreteNonStationaryDiagonal(
        [0.75, 0.85, 0.9, 0.95], formula="1 + speed"
    ),
)
try:
    detector.fit(
        position_time=time,
        position=np.column_stack((5 + 4 * np.sin(time), 5 + 4 * np.cos(time))),
        spike_times=[np.array([0.1, 0.3, 0.8, 1.2, 1.9])],
        discrete_transition_covariate_data={"speed": np.linspace(0, 3, 61)},
    )
    print("detector.fit with DiscreteNonStationaryDiagonal(list) -> ok")
except Exception as error:  # noqa: BLE001
    print(
        "detector.fit with DiscreteNonStationaryDiagonal(list) -> "
        f"{type(error).__name__}: {error}"
    )

out = DiscreteNonStationaryDiagonal(
    np.array([0.9, 0.8]), formula="1 + speed"
).make_state_transition(covariates)
print("DiscreteNonStationaryDiagonal(np.array): ok, shape", out.transition_matrix.shape)
