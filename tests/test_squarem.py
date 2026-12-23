"""Tests for the SQUAREM cycle against the R ``SQUAREM`` package."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from non_local_detector._squarem import SquaremSteplength, squarem_cycle
from tests.conftest import approx

# The R package's objective, printed to 15 significant digits.
R_OBJECTIVE_TOLERANCE = {"rtol": 1e-13, "atol": 0.0}

# The R package's parameters, from another implementation's 19 cycles of
# extrapolated EM steps that stop at tol=1e-8: agreement with it is model-level.
R_REFERENCE_TOLERANCE = {"rtol": 1e-10, "atol": 0.0}

# Hasselblad (1969) death-notice counts, the Poisson-mixture example of
# Varadhan & Roland (2008) and of the R SQUAREM package's documentation.
_DEATHS = np.array([162, 267, 271, 185, 111, 61, 27, 8, 3, 1], dtype=float)


def _poisson_mixture_em(p: np.ndarray) -> np.ndarray:
    i = np.arange(len(_DEATHS))
    first = p[0] * np.exp(-p[1]) * p[1] ** i
    z = first / (first + (1 - p[0]) * np.exp(-p[2]) * p[2] ** i)
    y = _DEATHS
    return np.array(
        [
            np.sum(y * z) / np.sum(y),
            np.sum(y * i * z) / np.sum(y * z),
            np.sum(y * i * (1 - z)) / np.sum(y * (1 - z)),
        ]
    )


def _poisson_mixture_log_likelihood(p: np.ndarray) -> float:
    i = np.arange(len(_DEATHS))
    log_factorial = gammaln(i + 1)
    density = p[0] * np.exp(-p[1] + i * np.log(p[1]) - log_factorial) + (
        1 - p[0]
    ) * np.exp(-p[2] + i * np.log(p[2]) - log_factorial)
    return float(np.sum(_DEATHS * np.log(density)))


def test_squarem_matches_r_package_on_poisson_mixture():
    """Same fixed point, map evaluations and cycles as R SQUAREM::squarem.

    R 4.5.3, SQUAREM 2026.1: ``squarem(c(0.3, 1, 5), poissmix.em,
    poissmix.loglik, y, control = list(tol = 1e-8))`` gives 54 map
    evaluations, 19 cycles and the parameters below; plain EM (``fpiter``)
    needs 2696 map evaluations.
    """
    n_maps = 0

    def em_map(p: np.ndarray) -> np.ndarray:
        nonlocal n_maps
        n_maps += 1
        return _poisson_mixture_em(p)

    p = np.array([0.3, 1.0, 5.0])
    objective = _poisson_mixture_log_likelihood(p)
    steplength = SquaremSteplength()
    n_cycles = 0
    while True:
        cycle = squarem_cycle(
            p,
            objective,
            em_map,
            _poisson_mixture_log_likelihood,
            steplength,
            tol=1e-8,
        )
        n_cycles += 1
        p, objective = cycle.parameters, cycle.objective
        if cycle.converged:
            break
    assert n_maps == 54
    assert n_cycles == 19
    np.testing.assert_allclose(
        p,
        [0.35988593925508133, 1.25609602659528363, 2.66340502856553973],
        **R_REFERENCE_TOLERANCE,
    )
    assert objective == approx(-1989.94585988297, R_OBJECTIVE_TOLERANCE)


def test_rejected_extrapolation_falls_back_to_two_em_steps():
    """An extrapolation that lowers the objective is replaced by F(F(p))."""

    def em_map(p: np.ndarray) -> np.ndarray:
        return 0.5 * p

    def objective_function(p: np.ndarray) -> float:
        # Rewards EM's own steps but penalizes any point beyond them.
        return 0.0 if np.all(p >= 0.25) else -10.0

    steplength = SquaremSteplength(step_max=4.0)
    cycle = squarem_cycle(np.ones(2), 0.0, em_map, objective_function, steplength)
    assert not cycle.extrapolated
    np.testing.assert_array_equal(cycle.parameters, [0.25, 0.25])
    assert cycle.steplength == 1.0
