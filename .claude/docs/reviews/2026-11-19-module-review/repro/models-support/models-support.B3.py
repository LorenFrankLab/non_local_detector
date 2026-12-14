"""models-support.B3 -- a non-float scalar discrete_transition_stickiness raises a bare TypeError.

Claim: _validate_initial_conditions (models/_input_validation.py:2459) treats
stickiness as a scalar only when isinstance(value, float). An int, a np.float32
scalar or a 0-d array falls through to len(value) and raises TypeError with no
package message. The estimator the value is passed to
(discrete_state_transitions.get_transition_prior) accepts any scalar, and
set_params documents ValidationError for invalid parameters.

No data and no fit: constructor and set_params only.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B3.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import numpy as np

import non_local_detector
from non_local_detector import ContFragSortedSpikesClassifier, NonLocalSortedSpikesDetector
from non_local_detector.discrete_state_transitions import get_transition_prior

print("package:", non_local_detector.__file__)


def attempt(label, call):
    try:
        value = call()
        print(f"{label}: ok")
        return value
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print(f"{label}: raises {type(error).__name__}: {str(error).splitlines()[0][:120]}")
        return None


print("-- constructor --")
for label, value in (
    ("0.0 (float)", 0.0),
    ("np.float64(0.0)", np.float64(0.0)),
    ("0 (int)", 0),
    ("1 (int)", 1),
    ("np.float32(0.0)", np.float32(0.0)),
    ("np.int64(0)", np.int64(0)),
    ("np.asarray(0.0) (0-d)", np.asarray(0.0)),
    ("np.zeros(2) (one per state)", np.zeros(2)),
    ("[0, 0] (list of ints)", [0, 0]),
):
    attempt(
        f"ContFragSortedSpikesClassifier(discrete_transition_stickiness={label})",
        lambda value=value: ContFragSortedSpikesClassifier(discrete_transition_stickiness=value),
    )
attempt(
    "NonLocalSortedSpikesDetector(discrete_transition_stickiness=0)",
    lambda: NonLocalSortedSpikesDetector(discrete_transition_stickiness=0),
)

print("-- set_params on a valid detector --")
attempt(
    "set_params(discrete_transition_stickiness=1)",
    lambda: ContFragSortedSpikesClassifier().set_params(discrete_transition_stickiness=1),
)

print("-- the estimator the value reaches accepts the same scalars --")
for label, value in (("0 (int)", 0), ("np.float32(0.0)", np.float32(0.0)), ("0-d array", np.asarray(0.0))):
    prior = attempt(
        f"get_transition_prior(concentration=1.0, stickiness={label}, n_states=2)",
        lambda value=value: get_transition_prior(1.0, value, 2),
    )
    if prior is not None:
        print("   ->", np.asarray(prior).tolist())

# Observed output (2026-11-19, main at 23369aa3, macOS arm64):
#
# -- constructor --
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=0.0 (float)): ok
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=np.float64(0.0)): ok
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=0 (int)): raises TypeError: object of type 'int' has no len()
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=1 (int)): raises TypeError: object of type 'int' has no len()
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=np.float32(0.0)): raises TypeError: object of type 'numpy.float32' has no len()
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=np.int64(0)): raises TypeError: object of type 'numpy.int64' has no len()
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=np.asarray(0.0) (0-d)): raises TypeError: len() of unsized object
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=np.zeros(2) (one per state)): ok
# ContFragSortedSpikesClassifier(discrete_transition_stickiness=[0, 0] (list of ints)): ok
# NonLocalSortedSpikesDetector(discrete_transition_stickiness=0): raises TypeError: object of type 'int' has no len()
# -- set_params on a valid detector --
# set_params(discrete_transition_stickiness=1): raises TypeError: object of type 'int' has no len()
# -- the estimator the value reaches accepts the same scalars --
# get_transition_prior(concentration=1.0, stickiness=0 (int), n_states=2): ok  -> [[1.0, 1.0], [1.0, 1.0]]
# get_transition_prior(concentration=1.0, stickiness=np.float32(0.0), n_states=2): ok  -> [[1.0, 1.0], [1.0, 1.0]]
# get_transition_prior(concentration=1.0, stickiness=0-d array, n_states=2): ok  -> [[1.0, 1.0], [1.0, 1.0]]
