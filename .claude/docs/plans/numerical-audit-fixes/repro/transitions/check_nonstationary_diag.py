"""DiscreteNonStationaryDiagonal: are off-diagonals uniform after the M-step?"""
import numpy as np

from non_local_detector._transition_estimation import _fit_covariate_transition
from non_local_detector.discrete_state_transitions import DiscreteNonStationaryDiagonal, quantile_bs  # noqa: F401

rng = np.random.default_rng(0)
n = 2000
speed = rng.gamma(2, 5, n)
tr = DiscreteNonStationaryDiagonal(np.array([0.9, 0.9, 0.9]))
init = tr.make_state_transition({"speed": speed})
# Responses: from state 0, leave mostly to state 1 (not state 2)
resp = np.zeros((n - 1, 3, 3))
for s in range(3):
    p = np.array([[0.9, 0.09, 0.01], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])[s]
    resp[:, s, :] = rng.multinomial(1, p, size=n - 1)
fit = _fit_covariate_transition(init.coefficients, np.asarray(init.design_matrix), resp, compute_covariance=False)
print("mean fitted row 0:", np.round(fit.transition[:, 0].mean(0), 4), "(off-diagonals uniform would be equal)")
