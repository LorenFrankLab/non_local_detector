"""transitions.B3: the formula grammar lets a loaded formula overwrite the
caller's covariate arrays through out=.

Claim: check_formula accepts any keyword argument of an allowed numpy call
whose value is itself allowed, including ``out=<covariate>``. A formula read
from a saved model, "1 + np.exp(speed, out=speed)", passes the grammar and,
when patsy evaluates it, writes into the caller's covariate array in place.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B3.py

Observed output (main at 23369aa3, 2026-11-19):
    check_formula accepts out=speed (np.exp and np.maximum), where=speed and
    dtype=None; it refuses casting='unsafe' (a string).
    LoadedFormula("1 + np.exp(speed, out=speed)"), speed = [0, 1, 2]:
        speed after make_state_transition: [2.71828183 15.15426224 1618.17799191]
        = exp(exp(speed)): patsy evaluates the factor twice when building
        design column:                     [2.71828183 15.15426224 1618.17799191]
    predict_discrete_state_transitions with speed = [0, 0.5, 1]:
        speed afterwards: [1. 1.64872127 2.71828183] = exp(speed), applied once,
        so the decode design (exp) also differs from the fit design (exp of exp).
"""

import numpy as np

import non_local_detector
from non_local_detector._formula_grammar import LoadedFormula, check_formula
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryDiagonal,
    predict_discrete_state_transitions,
)

print("package:", non_local_detector.__file__)

for formula in (
    "1 + np.exp(speed, out=speed)",
    "1 + np.maximum(speed, 0, out=speed)",
    "1 + np.exp(speed, where=speed)",
    "1 + np.exp(speed, dtype=None)",
    "1 + np.exp(speed, casting='unsafe')",
):
    try:
        result = check_formula(formula, ["speed"])
        print(f"check_formula({formula!r}) -> accepted (returned {result!r})")
    except Exception as error:  # noqa: BLE001
        print(f"check_formula({formula!r}) -> refused: {type(error).__name__}")

formula = "1 + np.exp(speed, out=speed)"
speed = np.array([0.0, 1.0, 2.0])
original = speed.copy()
model = DiscreteNonStationaryDiagonal(
    np.array([0.9, 0.9]), formula=LoadedFormula(formula)
)
initial = model.make_state_transition({"speed": speed})
print("\nformula type:", type(model.formula).__name__)
print("speed before make_state_transition:", original)
print("speed after  make_state_transition:", speed)
print("exp(original)                     :", np.exp(original))
print("exp(exp(original))                :", np.exp(np.exp(original)))
print("design column:", np.asarray(initial.design_matrix)[:, 1])

decode_speed = np.array([0.0, 0.5, 1.0])
decode_original = decode_speed.copy()
predict_discrete_state_transitions(
    initial.design_matrix, initial.coefficients, {"speed": decode_speed}
)
print("\ndecode speed before predict_discrete_state_transitions:", decode_original)
print("decode speed after  predict_discrete_state_transitions:", decode_speed)
