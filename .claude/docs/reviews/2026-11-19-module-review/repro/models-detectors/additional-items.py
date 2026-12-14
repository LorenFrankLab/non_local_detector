"""Spot checks of three of the behaviour reviewer's one-line items (constructor level, no decoding).

1. An integer discrete_transition_stickiness (0) raises TypeError from len().
2. discrete_transition_intervals on an unfitted detector raises a bare AttributeError.
3. Duplicate environment_name values are accepted at construction.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/additional-items.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import numpy as np

import non_local_detector
from non_local_detector import (
    Environment,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalSortedSpikesDetector,
)

print("package:", non_local_detector.__file__)


def attempt(label, call):
    try:
        call()
        print(f"{label}: ok")
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print(f"{label}: raises {type(error).__name__}: {str(error).splitlines()[0][:120]}")


attempt("stickiness=0 (int)", lambda: NonLocalSortedSpikesDetector(discrete_transition_stickiness=0))
attempt("stickiness=0.0 (float)", lambda: NonLocalSortedSpikesDetector(discrete_transition_stickiness=0.0))
attempt(
    "stickiness=np.float32(0)",
    lambda: NonLocalSortedSpikesDetector(discrete_transition_stickiness=np.float32(0)),
)
attempt(
    "discrete_transition_intervals on an unfitted detector",
    lambda: NonLocalSortedSpikesDetector().discrete_transition_intervals({"speed": np.arange(3.0)}),
)
attempt(
    "two environments both named 'env1'",
    lambda: MultiEnvironmentSortedSpikesClassifier(
        environments=[Environment(environment_name="env1"), Environment(environment_name="env1")],
    ),
)

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# stickiness=0 (int): raises TypeError: object of type 'int' has no len()
# stickiness=0.0 (float): ok
# stickiness=np.float32(0): raises TypeError: object of type 'numpy.float32' has no len()
# discrete_transition_intervals on an unfitted detector: raises AttributeError: 'NonLocalSortedSpikesDetector' object has no attribute 'discrete_transition_design_matrix_'
# two environments both named 'env1': ok
