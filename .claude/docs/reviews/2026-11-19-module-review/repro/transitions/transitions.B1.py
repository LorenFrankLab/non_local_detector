"""transitions.B1: no-intercept transition formula puts the intercept logits on
the first covariate column.

Claim: for a formula without an intercept ("0 + speed"), the initial
coefficients of a covariate-driven discrete transition do not reproduce the
configured matrix. ``_initial_nonstationary_transition`` writes the logits of
the configured matrix into coefficient row 0, which multiplies the first design
column (here ``speed``), while the returned ``transition_matrix`` is the
configured constant. Decoding (``predict``) evaluates softmax(design @
coefficients), so a fitted-without-EM detector decodes with transitions that
depend on speed and differ from ``discrete_state_transitions_``.

Reference: softmax(design @ coefficients) written in plain NumPy float64.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B1.py

Observed output (main at 23369aa3, 2026-11-19), diagonal entry [0, 0] of the
transition per time bin:
    formula '0 + speed', speed = [0, 1, 2], diagonal_values 0.9:
        transition_matrix (returned as the fit):   [0.9 0.9 0.9]
        predict_discrete_state_transitions:        [0.5 0.9 0.9878]
        NumPy float64 softmax(design @ coef):      [0.5 0.9 0.9878]
        max |predicted - transition_matrix| = 0.4
    formula '1 + speed': predicted [0.9 0.9 0.9], max difference 1.1e-16
    formula '0 + C(arm)', arm = [a b c a]: predicted [0.9 0.5 0.5 0.9]
    formula '0 + quantile_bs(speed)', speed = linspace(0, 10, 50):
        predicted diagonal between 0.5 and 0.7872 (configured 0.9)
    M-step with both rows frozen, '0 + speed': returned [0.5 0.9 0.9878]
    detector (4 states, diagonal 0.75 0.85 0.9 0.95), fit then predict:
        '0 + speed': discrete_state_transitions_ diagonal [0.75 0.85 0.9 0.95];
                     decode transitions at speed 0 [0.25 0.25 0.25 0.25],
                     at speed 3 [0.9959 0.9994 0.9998 1.0]
        '1 + speed': decode transitions [0.75 0.85 0.9 0.95] at both speeds
"""

import numpy as np

import non_local_detector
from non_local_detector import Environment, NonLocalSortedSpikesDetector
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryDiagonal,
    predict_discrete_state_transitions,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)


def numpy_softmax_transitions(design: np.ndarray, coefficients: np.ndarray):
    """softmax over [design @ coefficients, 0] in float64 (last state is the reference)."""
    linear = np.einsum("tc,csk->tsk", np.asarray(design, float), coefficients)
    logits = np.concatenate([linear, np.zeros((*linear.shape[:2], 1))], axis=-1)
    logits -= logits.max(axis=-1, keepdims=True)
    probability = np.exp(logits)
    return probability / probability.sum(axis=-1, keepdims=True)


speed = np.array([0.0, 1.0, 2.0])
for formula in ("0 + speed", "1 + speed"):
    model = DiscreteNonStationaryDiagonal(np.array([0.9, 0.9]), formula=formula)
    initial = model.make_state_transition({"speed": speed})
    predicted = predict_discrete_state_transitions(
        initial.design_matrix, initial.coefficients, {"speed": speed}
    )
    reference = numpy_softmax_transitions(initial.design_matrix, initial.coefficients)
    print(f"\nformula = {formula!r}")
    print(" design columns:", initial.design_matrix.design_info.column_names)
    print(" coefficients[0]:", np.round(initial.coefficients[0].ravel(), 4))
    print(" transition_matrix diagonal per time:", initial.transition_matrix[:, 0, 0])
    print(" predicted diagonal per time:        ", np.round(predicted[:, 0, 0], 4))
    print(" NumPy reference diagonal per time:  ", np.round(reference[:, 0, 0], 4))
    print(
        " max |predicted - transition_matrix| =",
        float(np.max(np.abs(predicted - initial.transition_matrix))),
    )

# A no-intercept categorical formula: one column per level, intercept logits
# land on the first level only.
arm = np.array(["a", "b", "c", "a"])
model = DiscreteNonStationaryDiagonal(np.array([0.9, 0.9]), formula="0 + C(arm)")
initial = model.make_state_transition({"arm": arm})
predicted = predict_discrete_state_transitions(
    initial.design_matrix, initial.coefficients, {"arm": arm}
)
print("\nformula = '0 + C(arm)', arm =", arm)
print(" design columns:", initial.design_matrix.design_info.column_names)
print(" predicted diagonal per time:", np.round(predicted[:, 0, 0], 4))

# The default spline without an intercept: patsy's B-spline drops one basis
# column, so the remaining columns are all zero at the lower boundary.
spline_speed = np.linspace(0.0, 10.0, 50)
model = DiscreteNonStationaryDiagonal(
    np.array([0.9, 0.9]), formula="0 + quantile_bs(speed)"
)
initial = model.make_state_transition({"speed": spline_speed})
predicted = predict_discrete_state_transitions(
    initial.design_matrix, initial.coefficients, {"speed": spline_speed}
)
print("\nformula = '0 + quantile_bs(speed)', speed = linspace(0, 10, 50)")
print(" n design columns:", initial.design_matrix.shape[1])
print(
    " predicted diagonal min / max over time:",
    round(float(predicted[:, 0, 0].min()), 4),
    "/",
    round(float(predicted[:, 0, 0].max()), 4),
    "(configured 0.9)",
)

# Frozen rows in the EM M-step keep their coefficients, and the M-step
# returns softmax(design @ coefficients) for them.
from non_local_detector._transition_estimation import _fit_covariate_transition

model = DiscreteNonStationaryDiagonal(np.array([0.9, 0.9]), formula="0 + speed")
initial = model.make_state_transition({"speed": speed})
fit = _fit_covariate_transition(
    initial.coefficients,
    np.asarray(initial.design_matrix),
    np.full((len(speed) - 1, 2, 2), 0.25),
    frozen_rows=np.array([True, True]),
    compute_covariance=False,
)
print("\nM-step with both rows frozen, formula '0 + speed':")
print(" returned transition diagonal per time:", np.round(fit.transition[:, 0, 0], 4))
print(" configured (frozen) diagonal:          [0.9 0.9 0.9]")

# Detector path: fit (no EM) then predict with the same covariates.
time = np.linspace(0, 2, 61)
position = np.column_stack((5 + 4 * np.sin(time), 5 + 4 * np.cos(time)))
spikes = [np.array([0.1, 0.3, 0.8, 1.2, 1.9])]
time_edges = np.linspace(0, 2, 101)
decode_speed = np.linspace(0.0, 3.0, 100)
for formula in ("0 + speed", "1 + speed"):
    detector = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=2, position_range=((0, 10), (0, 10))),
        infer_track_interior=False,
        sampling_frequency=50.0,
        discrete_transition_type=DiscreteNonStationaryDiagonal(
            np.array([0.75, 0.85, 0.9, 0.95]), formula=formula
        ),
    )
    detector.fit(
        position_time=time,
        position=position,
        spike_times=spikes,
        discrete_transition_covariate_data={"speed": np.linspace(0, 3, 61)},
    )
    # The transitions predict() decodes with (models/base.py, _decode_discrete_transitions).
    used = detector._decode_discrete_transitions(
        {"speed": decode_speed},
        (time_edges[:-1] + time_edges[1:]) / 2,
        method="predict",
    )
    fitted = detector.discrete_state_transitions_
    print(f"\ndetector, formula = {formula!r}")
    print(" fitted discrete_state_transitions_ diagonal (constant in time):",
          np.round(np.diagonal(fitted[0]), 4))
    print(" decode transitions diagonal at speed 0:  ",
          np.round(np.diagonal(used[0]), 4))
    print(" decode transitions diagonal at speed 3:  ",
          np.round(np.diagonal(used[-1]), 4))
    results = detector.predict(
        position_time=time,
        position=position,
        spike_times=spikes,
        time_edges=time_edges,
        discrete_transition_covariate_data={"speed": decode_speed},
    )
    print(" predict ran; acausal state probabilities finite:",
          bool(np.all(np.isfinite(results.acausal_state_probabilities))))
