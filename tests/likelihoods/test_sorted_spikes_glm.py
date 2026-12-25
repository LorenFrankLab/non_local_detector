"""Tests for sorted spikes GLM likelihood model.

Tests the Poisson GLM implementation for sorted spike data, including spline
basis generation, model fitting, and likelihood prediction.
"""

import os
import subprocess
import sys
import warnings
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import time_edges_from_centers
from non_local_detector.environment import Environment
from non_local_detector.exceptions import NumericalWarning, ValidationError
from non_local_detector.likelihoods import rate_map_prior, sorted_spikes_glm
from non_local_detector.likelihoods.common import EPS
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_poisson_regression,
    fit_poisson_regressions,
    fit_sorted_spikes_glm_encoding_model,
    glm_rates,
    make_spline_design_matrix,
    make_spline_predict_matrix,
    predict_sorted_spikes_glm_log_likelihood,
)
from tests.conftest import (
    EXACT,
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    assert_finite_allclose,
    assert_within,
)
from tests.likelihoods._sorted_spikes_helpers import (
    dot_general_precisions,
)

# Place fields fit in cm and in m: up to 5.7e-6 apart at rates up to 16 on JAX
# 0.12.1 (1.02x FLOAT32_ROUNDING; 0.39 of rtol 1e-6, atol 1e-5). The
# optimizer's rescaled iterates round differently, and their count and
# magnitudes are inside the fit.
RESCALED_FIT_TOLERANCE = {"rtol": 1e-4, "atol": 1e-5}

# The penalty sums terms scaled by powers of the smoothness length (15**3 for
# the Laplacian term), which cancel to entries near 1, so the two grids'
# assemblies differ by thousands of eps of the result; the terms' own magnitude
# is not exposed to derive a bound from, so the bound is set from the measured
# difference.
DEGENERATE_GRID_PENALTY_TOLERANCE = {"rtol": 1e-12, "atol": 1e-12}

# Newton fits against a closed-form optimum (the rate floor, a constant-rate
# MLE): optimizer stopping and float32 coefficients, not rounding.
CLOSED_FORM_OPTIMUM_RTOL = 1e-5
# Fits against an optimum reached through a penalty, a warm start or the
# score equation: the Newton gradient stopping tolerance.
OPTIMIZER_STOPPING_RTOL = 1e-4
OPTIMUM_COEFFICIENT_ATOL = 1e-3
KKT_GRADIENT_ATOL = 1e-4
# Warm- and cold-started fits stop at different points near one optimum.
WARM_COLD_START_TOL = {"rtol": 1e-4, "atol": 1e-4}
# A fit stopped at GLM_GRADIENT_TOL is within about 1.7e-4 nats of the
# float64 optimum here (see the test's docstring).
FLOAT64_OPTIMUM_LOG_RATE_ATOL = 3e-4
# Log rates after a few Newton steps against float64 steps. The solves amplify the
# rounding of the float32 sums, so the bound of a sum is too tight: over 500 orders
# of the rows, correct steps were up to 5.6e-4 off (JAX 0.6.2 to 0.12.1, CPU and
# A100). A Hessian 0.1% too large moves them by at least 1.7e-3.
STEP_LOG_RATE_ATOL = 1e-3
# scipy's float64 BFGS is an independent optimizer: coefficients agree to its
# stopping point, and the fit's objective is no worse than BFGS's.
BFGS_REFERENCE_TOL = {"rtol": 1e-3, "atol": 1e-3}
# Newton steps from the same float32 sums whose systems are solved by
# separately compiled programs: float64 rounding in the solves, a few float32
# ulps of the coefficients. Bit-identical on the CPUs measured.
SEPARATE_SOLVE_TOLERANCE = {"rtol": 0.0, "atol": 1e-5}
BFGS_OBJECTIVE_SLACK = 1e-6
# Two equal basis functions share their weight equally: each step to float64
# rounding, the coefficients to float32's, over the steps of a fit.
DUPLICATE_SHARE_ATOL = 1e-5
# Reordered float32 sums stop the Newton steps at different points of a flat
# optimum: coefficients agree to about 1e-3.
NEWTON_STOP_COEFFICIENT_ATOL = 2e-3
# The float64 objective at those stopping points: a 2e-4 coefficient
# perturbation changes it by about 1.7e-7.
NEWTON_STOP_OBJECTIVE_ATOL = 1e-8
# Least-squares directions converge less tightly than Newton steps (objectives
# 4e-8 apart on Linux CI).
LEAST_SQUARES_OBJECTIVE_ATOL = 1e-7
# Coefficients of a combination whose true ones are at most 1; steps of rounding
# leave them above 1e4.
COMBINATION_COEFFICIENT_MAX = 10.0
# Effect sizes: weights and the penalty's scaling change the fit by more than
# these; a reset cell's intercept moves by more than 1.
WEIGHTED_FIT_DIFFERENCE_RTOL = 0.1
PENALTY_SCALING_EFFECT_MIN = 0.05
RESET_INTERCEPT_SHIFT_MIN = 1.0
# Statistical recovery of simulated place-field centers.
FIELD_PEAK_ERROR_CM = 2.0
# The smoothness prior at least halves the roughness and gains at least 50
# nats of held-out log likelihood over a ridge-only fit.
ROUGHNESS_RATIO_MAX = 0.5
HELD_OUT_GAIN_MIN_NATS = 50.0


@pytest.fixture
def line_env_100cm():
    """Create a simple 1D linear environment for testing."""
    env = Environment(
        environment_name="test_track",
        place_bin_size=5.0,
        position_range=((0.0, 100.0),),
    )
    position = np.linspace(0, 100, 101)[:, None]
    return env.fit_place_grid(position=position, infer_track_interior=False)


@pytest.fixture
def newton_solves(monkeypatch):
    """The keyword arguments and final state of every compiled solve."""
    solve = sorted_spikes_glm._newton_solve
    solves = []

    def recorded(*args, **kwargs):
        dtype = args[0].dtype.name  # of the sums over rows
        solves.append(({**kwargs, "dtype": dtype}, solve(*args, **kwargs)))
        return solves[-1][1]

    monkeypatch.setattr(sorted_spikes_glm, "_newton_solve", recorded)
    return solves


@pytest.fixture
def simple_spike_data():
    """Generate simple synthetic spike data for testing."""
    n_time = 100
    sampling_frequency = float(n_time)  # Match position sampling rate

    # Create position trajectory
    position_time = np.linspace(0, 1, n_time)
    position = np.linspace(0, 100, n_time)[:, None]

    # Create spike times for each neuron
    # Neuron 0: spikes around position 25
    # Neuron 1: spikes around position 50
    # Neuron 2: spikes around position 75
    rng = np.random.default_rng(0)
    spike_times = []
    for center_pos in [25, 50, 75]:
        # Find times when animal is near center position
        near_center = np.abs(position.squeeze() - center_pos) < 10
        spike_time_indices = np.where(near_center)[0]
        # Sample some of those times
        n_spikes = min(10, len(spike_time_indices))
        selected = rng.choice(spike_time_indices, n_spikes, replace=False)
        spike_times.append(position_time[sorted(selected)])

    return {
        "position_time": position_time,
        "position": position,
        "spike_times": [jnp.asarray(st) for st in spike_times],
        "sampling_frequency": sampling_frequency,
    }


class TestSplineDesignMatrix:
    """Test spline design matrix generation."""

    def test_make_spline_design_matrix_includes_intercept(self):
        """First column should be all ones (intercept)."""
        # Arrange
        position = np.linspace(0, 100, 50)[:, None]
        place_bin_edges = np.linspace(0, 100, 21)[:, None]  # 20 bins, shape (21, 1)

        # Act
        design_matrix = make_spline_design_matrix(position, place_bin_edges)

        # Assert
        assert np.allclose(design_matrix[:, 0], 1.0, **FLOAT64_ROUNDING)

    def test_make_spline_predict_matrix_handles_nan_positions(self):
        """Should handle NaN positions gracefully."""
        # Arrange
        position_fit = np.linspace(0, 100, 50)[:, None]
        place_bin_edges = np.linspace(0, 100, 21)[:, None]  # 20 bins, shape (21, 1)

        design_matrix = make_spline_design_matrix(position_fit, place_bin_edges)
        design_info = design_matrix.design_info

        # Create prediction positions with NaN
        position_predict = np.array([[10.0], [np.nan], [50.0], [np.nan]])

        # Act
        predict_matrix = make_spline_predict_matrix(
            design_info, jnp.asarray(position_predict)
        )

        # Assert
        assert predict_matrix.shape[0] == 4
        # NaN positions should produce NaN rows
        assert jnp.all(jnp.isnan(predict_matrix[1, :]))
        assert jnp.all(jnp.isnan(predict_matrix[3, :]))
        # Non-NaN positions should be finite
        assert jnp.all(jnp.isfinite(predict_matrix[0, :]))
        assert jnp.all(jnp.isfinite(predict_matrix[2, :]))


class TestPoissonRegression:
    """Test Poisson regression fitting."""

    def test_fit_poisson_regression_with_zero_spikes(self):
        """Should handle neuron with no spikes."""
        # Arrange
        rng = np.random.default_rng(0)
        n_time = 50
        n_basis = 5
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        spikes = np.zeros(n_time)  # No spikes
        weights = np.ones(n_time)

        # Act
        coefficients = fit_poisson_regression(design_matrix, spikes, weights)

        # Assert
        assert jnp.all(jnp.isfinite(coefficients))
        # With no spikes, the rate is the EPS floor everywhere (measured: exactly
        # EPS; a fit with one spike per bin gives rates near 1 Hz).
        predicted_rate = np.exp(design_matrix @ np.asarray(coefficients))
        np.testing.assert_allclose(
            predicted_rate, EPS, rtol=CLOSED_FORM_OPTIMUM_RTOL, atol=0.0
        )

    def test_fit_poisson_regression_with_zero_exposure(self):
        """No exposure yields finite EPS-floor rates even if counts are nonzero."""
        position = np.linspace(-1.0, 1.0, 20)
        design_matrix = np.column_stack([np.ones(position.size), position, position**2])

        coefficients = fit_poisson_regression(
            design_matrix,
            spikes=np.full(position.size, 2.0),
            weights=np.zeros(position.size),
        )

        assert coefficients.shape == (design_matrix.shape[1],)
        assert np.all(np.isfinite(coefficients))
        predicted_rate = np.exp(design_matrix @ np.asarray(coefficients))
        np.testing.assert_allclose(
            predicted_rate, EPS, rtol=CLOSED_FORM_OPTIMUM_RTOL, atol=0.0
        )

    @pytest.mark.parametrize("weight_scale", [1.0, 1e-8])
    def test_fit_poisson_regression_preserves_small_positive_exposure(
        self, weight_scale
    ):
        """Small positive weights still recover the known constant Poisson rate.

        The spikes are weighted by the same scale as the exposure, as the
        weighted event counts from a uniformly down-weighted fit are.
        """
        position = np.linspace(-1.0, 1.0, 20)
        design_matrix = np.column_stack([np.ones(position.size), position])

        coefficients = fit_poisson_regression(
            design_matrix,
            spikes=np.full(position.size, 2.0 * weight_scale),
            weights=np.full(position.size, weight_scale),
        )

        assert np.all(np.isfinite(coefficients))
        predicted_rate = np.exp(design_matrix @ np.asarray(coefficients))
        np.testing.assert_allclose(
            predicted_rate, 2.0, rtol=CLOSED_FORM_OPTIMUM_RTOL, atol=0.0
        )

    def test_fit_poisson_regression_with_uniform_spikes(self):
        """A spatially uniform count gives an intercept-only fit at that rate."""
        # Arrange
        rng = np.random.default_rng(0)
        n_time = 100
        n_basis = 8
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        spikes = np.ones(n_time) * 5  # Constant spike count
        weights = np.ones(n_time)

        # Act
        coefficients = fit_poisson_regression(design_matrix, spikes, weights)

        # Assert
        # Constant counts of 5 per unit exposure, with the penalty only on the
        # non-intercept terms: the optimum is exactly beta = (log 5, 0, ..., 0).
        coefficients = np.asarray(coefficients)
        np.testing.assert_allclose(coefficients[1:], 0.0, atol=OPTIMUM_COEFFICIENT_ATOL)
        np.testing.assert_allclose(
            np.exp(coefficients[0]), 5.0, rtol=OPTIMIZER_STOPPING_RTOL
        )

    def test_fit_poisson_regression_respects_weights(self):
        """Weighting should affect fit."""
        # Arrange
        rng = np.random.default_rng(0)
        n_time = 50
        n_basis = 5
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        spikes = rng.poisson(3, size=n_time)

        # Fit with uniform weights
        weights_uniform = np.ones(n_time)
        coef_uniform = fit_poisson_regression(design_matrix, spikes, weights_uniform)

        # Fit with non-uniform weights (down-weight second half)
        weights_skewed = np.ones(n_time)
        weights_skewed[n_time // 2 :] = 0.1
        coef_skewed = fit_poisson_regression(design_matrix, spikes, weights_skewed)

        # Assert - coefficients should differ
        assert not jnp.allclose(
            coef_uniform, coef_skewed, rtol=WEIGHTED_FIT_DIFFERENCE_RTOL
        )

    def test_glm_unconverged_fit_warned(self, monkeypatch):
        """A fit stopped with a large gradient emits a ``UserWarning``."""
        rng = np.random.default_rng(0)
        n_time, n_basis = 50, 5
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        spikes = rng.poisson(3, size=n_time)
        weights = np.ones(n_time)
        monkeypatch.setattr(sorted_spikes_glm, "GLM_MAX_NEWTON_STEPS", 0)

        with pytest.warns(UserWarning, match="may not have converged"):
            fit_poisson_regression(design_matrix, spikes, weights, l2_penalty=1e-3)

    def test_glm_nonfinite_fit_warned(self):
        """A non-finite loss or gradient must warn, not pass silently.

        ``max(|gradient|)`` is ``NaN`` for such a fit and ``NaN > tol`` is
        ``False``, so a gradient-only check would accept it.
        """
        rng = np.random.default_rng(0)
        n_time, n_basis = 50, 5
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        design_matrix[3, 2] = np.nan
        spikes = rng.poisson(3, size=n_time)
        weights = np.ones(n_time)

        with pytest.warns(UserWarning, match="may not have converged"):
            fit_poisson_regression(design_matrix, spikes, weights, l2_penalty=1e-3)

    def test_glm_converged_fit_does_not_warn(self):
        rng = np.random.default_rng(0)
        n_time, n_basis = 50, 5
        design_matrix = rng.standard_normal((n_time, n_basis))
        design_matrix[:, 0] = 1.0
        spikes = rng.poisson(3, size=n_time)
        weights = np.ones(n_time)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fit_poisson_regression(design_matrix, spikes, weights, l2_penalty=1e-3)


def _poisson_objective64(design_matrix, spikes, weights, coefficients, l2_penalty):
    """The fitted objective in float64, per cell: the penalized negative total
    log likelihood, divided by the total exposure."""
    rate = np.maximum(np.exp(coefficients @ design_matrix.T), EPS)
    data = np.where(spikes > 0, spikes * np.log(rate), 0.0) - weights * rate
    penalty = l2_penalty * np.sum(coefficients[:, 1:] ** 2, axis=1)
    return (-data.sum(axis=1) + penalty) / weights.sum()


def _poisson_optimum64(design_matrix, spikes, weights, l2_penalty):
    """Each cell's optimum of the fitted objective, by Newton steps in float64.

    The rate floor is left out, so use it only where the optimum's rates are
    far above the floor. The objective is convex: far from the optimum the
    steps are halved until the loss decreases, and near it (gradient below
    1e-4) full Newton steps converge quadratically to a gradient of 1e-12.

    Returns
    -------
    optimum : np.ndarray, shape (n_cells, n_coefficients)
    """
    penalized = np.ones(design_matrix.shape[1])
    penalized[0] = 0.0
    total = weights.sum()

    def loss(beta, y):
        log_rate = design_matrix @ beta
        data = y @ log_rate - weights @ np.exp(log_rate)
        return (-data + l2_penalty * np.sum(penalized * beta**2)) / total

    optimum = []
    for y in spikes:
        beta = np.zeros(design_matrix.shape[1])
        beta[0] = np.log(y.sum() / total)
        for _ in range(100):
            rate = np.exp(design_matrix @ beta)
            gradient = (
                -(y - weights * rate) @ design_matrix
                + 2 * l2_penalty * penalized * beta
            ) / total
            if np.max(np.abs(gradient)) < 1e-12:
                break
            hessian = (
                (design_matrix.T * (weights * rate)) @ design_matrix
                + 2 * l2_penalty * np.diag(penalized)
            ) / total
            step = -np.linalg.solve(hessian, gradient)
            size = 1.0
            if np.max(np.abs(gradient)) > 1e-4:
                while not loss(beta + size * step, y) < loss(beta, y):
                    size /= 2
                    if size < 1e-10:
                        msg = "the float64 reference found no descent step"
                        raise AssertionError(msg)
            beta = beta + size * step
        else:
            msg = "the float64 reference did not converge"
            raise AssertionError(msg)
        optimum.append(beta)
    return np.array(optimum)


class _DampedNewton64(NamedTuple):
    """What ``_damped_newton64`` did."""

    coefficients: np.ndarray  # (n_cells, n_coefficients)
    restarted: list[int]  # cells that took their cold start instead
    halvings: np.ndarray  # (n_steps, n_cells) step halvings


def _newton_decrease(design_matrix, spikes, weights, coefficients, l2_penalty):
    """Decrease of each cell's objective a float64 Newton step predicts.

    Near zero at the optimum; per unit of exposure, as the objective.
    """
    design_matrix, spikes, weights = (
        np.asarray(value, dtype=np.float32).astype(np.float64)
        for value in (design_matrix, spikes, weights)
    )
    penalty = l2_penalty * np.eye(design_matrix.shape[1])
    penalty[0, 0] = 0.0
    decrease = np.empty(len(spikes))
    for cell, beta in enumerate(coefficients.astype(np.float64)):
        expected = weights * np.exp(design_matrix @ beta)
        gradient = design_matrix.T @ (expected - spikes[cell]) + 2 * penalty @ beta
        hessian = (design_matrix.T * expected) @ design_matrix + 2 * penalty
        step = np.linalg.lstsq(hessian, gradient, rcond=1e-15)[0]
        decrease[cell] = 0.5 * gradient @ step / weights.sum()
    return decrease


def _damped_newton64(
    design_matrix, spikes, weights, penalty_matrix, n_steps, start=None
):
    """The documented method of ``fit_poisson_regressions``, one cell at a time.

    Its sums and tests are in float64. As documented, the inputs and every
    iterate are float32 values, each step is halved until it lowers the
    objective by 1e-4 of the decrease its slope predicts, and a start whose
    objective is above the cold start's (the mean rate) is replaced by it.
    """
    design_matrix, spikes, weights = (
        np.asarray(value, dtype=np.float32).astype(np.float64)
        for value in (design_matrix, spikes, weights)
    )
    total = weights.sum()
    n_cells, n_coefficients = len(spikes), design_matrix.shape[1]

    def float32(values):
        return np.asarray(values, dtype=np.float32).astype(np.float64)

    def loss(beta, y):
        rate = np.maximum(np.exp(design_matrix @ beta), EPS)
        data = np.where(y > 0, y * np.log(rate), 0.0) - weights * rate
        return (-data.sum() + beta @ penalty_matrix @ beta) / total

    coefficients = np.zeros((n_cells, n_coefficients))
    restarted = []
    halvings = np.zeros((n_steps, n_cells), dtype=int)
    for cell, y in enumerate(spikes):
        cold = np.zeros(n_coefficients)
        cold[0] = float32(np.log(max(y.sum() / total, EPS)))
        beta = cold if start is None else float32(start[cell])
        if loss(cold, y) < loss(beta, y):
            beta = cold
            restarted.append(cell)
        for step in range(n_steps):
            unfloored = np.exp(design_matrix @ beta)
            rate = np.where(unfloored > EPS, unfloored, 0.0)
            residual = np.where(unfloored > EPS, y, 0.0) - weights * rate
            gradient = (-residual @ design_matrix + 2 * penalty_matrix @ beta) / total
            if np.max(np.abs(gradient)) <= sorted_spikes_glm.GLM_GRADIENT_TOL:
                break
            hessian = (
                (design_matrix.T * (weights * rate)) @ design_matrix
                + 2 * penalty_matrix
            ) / total
            direction = -np.linalg.solve(hessian, gradient)
            slope = gradient @ direction
            size = 1.0
            while True:
                candidate = float32(beta + size * direction)
                decrease = loss(beta, y) - loss(candidate, y)
                needed = -1e-4 * size * slope
                # Not so close that float32 sums could decide otherwise.
                assert abs(decrease - needed) > 1e-3 * size * abs(slope)
                if decrease >= needed:
                    break
                size /= 2
                halvings[step, cell] += 1
            beta = candidate
        coefficients[cell] = beta
    return _DampedNewton64(coefficients, restarted, halvings)


def _assert_steps_of_damped_newton(
    problem, l2_penalty, n_steps, *, penalty_matrix=None, start=None
):
    """After ``n_steps`` the fit is ``_damped_newton64``'s, which is returned."""
    design_matrix, spikes, _ = problem
    ridge = np.full(design_matrix.shape[1], l2_penalty)
    ridge[0] = 0.0
    expected = _damped_newton64(
        *problem,
        np.diag(ridge) if penalty_matrix is None else penalty_matrix,
        n_steps,
        start,
    )
    fitted = np.asarray(
        fit_poisson_regressions(
            *problem,
            l2_penalty,
            penalty_matrix=penalty_matrix,
            initial_coefficients=start,
            max_steps=n_steps,
            warn_on_nonconvergence=False,
        )
    )
    silent = ~spikes.any(axis=1)  # at the floor
    np.testing.assert_allclose(
        fitted[silent], expected.coefficients[silent], **FLOAT32_ROUNDING
    )
    np.testing.assert_allclose(
        fitted[~silent] @ design_matrix.T,
        expected.coefficients[~silent] @ design_matrix.T,
        rtol=0,
        atol=STEP_LOG_RATE_ATOL,
    )
    return expected


def _fit_and_warnings(*args, **kwargs):
    """``fit_poisson_regressions``' coefficients and the text of its warnings."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        coefficients = fit_poisson_regressions(*args, **kwargs)
    return np.asarray(coefficients), [str(w.message) for w in record]


def _directions(solve, *systems):
    """``solve``'s direction of each system, and whether it was singular."""
    with sorted_spikes_glm._float64_context():
        direction, singular = jax.vmap(solve)(*map(jnp.asarray, systems))
        return np.asarray(direction), np.asarray(singular)


def test_fit_converges_whatever_order_float32_sums_the_rows(
    monkeypatch, line_env_100cm, simple_spike_data
):
    """Near the optimum a Newton step lowers the loss by less than the float32
    rounding of the loss's total over the rows (here 8e-7 against a float32
    spacing of 4e-6, per second of exposure). A step test that compares two
    such totals then rejects every step in some summation orders, and the fit
    stops with its gradient above ``GLM_GRADIENT_TOL``; above
    ``GLM_CONVERGENCE_GRAD_TOL`` it also warns. Which orders stall depends on
    the CPU. Permuting the rows changes only how float32 rounds the sums, and
    in every order the fit must converge, without a warning, to the float64
    optimum.

    A fit stopped at ``GLM_GRADIENT_TOL`` is within about 1.7e-4 nats of the
    optimum here (to first order, gradient in the worst direction). With the
    step test on two totals, 13 of these 20 orders warned and 15 were more
    than 3e-4 nats off (up to 1.1e-3).
    """
    problem = {}
    solve = sorted_spikes_glm._fit_poisson_regressions

    def spy(design_matrix, spikes, weights, l2_penalty, **kwargs):
        problem.setdefault("args", (design_matrix, spikes, weights, l2_penalty))
        problem.setdefault("kwargs", kwargs)
        return solve(design_matrix, spikes, weights, l2_penalty, **kwargs)

    monkeypatch.setattr(sorted_spikes_glm, "_fit_poisson_regressions", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _fit_encoding(line_env_100cm, simple_spike_data, emission_knot_spacing=5.0)
    design_matrix, spikes, weights, l2_penalty = problem["args"]
    design_matrix, spikes, weights = (
        np.asarray(value, dtype=np.float64)
        for value in (design_matrix, spikes, weights)
    )
    optimum_log_rate = (
        design_matrix @ _poisson_optimum64(design_matrix, spikes, weights, l2_penalty).T
    )
    # Far above the rate floor, which the float64 reference leaves out.
    assert np.min(optimum_log_rate) > np.log(problem["kwargs"]["rate_floor"]) + 20

    for seed in range(20):
        order = np.random.default_rng(seed).permutation(weights.size)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = np.asarray(
                solve(
                    design_matrix[order],
                    spikes[:, order],
                    weights[order],
                    l2_penalty,
                    **problem["kwargs"],
                ),
                dtype=np.float64,
            )
        np.testing.assert_allclose(
            design_matrix @ fitted.T,
            optimum_log_rate,
            rtol=0,
            atol=FLOAT64_OPTIMUM_LOG_RATE_ATOL,
            err_msg=f"row order seed {seed}",
        )


def test_fit_stops_where_no_float32_step_lowers_the_objective(newton_solves):
    """The fitted coefficients are float32, and at a high rate even the
    float32 coefficients nearest the optimum have a gradient above
    ``GLM_GRADIENT_TOL``. Here a 1000 Hz cell's optimum log rate, 6.9, where
    float32 values are 4.8e-7 apart, lies a quarter spacing from the nearest
    one, whose gradient is about 1000 * 1.2e-7 = 1.2e-4 per second. No step
    in float32 lowers the objective from there, so the fit must stop instead
    of taking Newton steps up to ``GLM_MAX_NEWTON_STEPS``. A step test that
    judged each step before rounding the coefficients to float32 accepted
    steps smaller than that spacing, and the fit took all 50.
    """
    rate, n_rows = 1000.0, 400
    spikes = np.random.default_rng(0).poisson(0.25 * rate, n_rows).astype(float)
    below = np.float32(np.log(rate))
    above = np.nextafter(below, np.float32(np.inf))
    spacing = float(above) - float(below)
    # The exposure per row that puts the optimum a quarter spacing above `below`.
    weights = np.full(
        n_rows, np.float32(spikes.mean() / np.exp(float(below) + spacing / 4))
    )
    mean_rate = spikes.sum() / weights.sum(dtype=np.float64)
    assert float(below) < np.log(mean_rate) < float(above)
    # The gradient per second of an intercept-only model is exp(b) - mean_rate.
    for intercept in (below, above):
        assert (
            abs(np.exp(float(intercept)) - mean_rate)
            > 5 * sorted_spikes_glm.GLM_GRADIENT_TOL
        )

    fitted = fit_poisson_regression(np.ones((n_rows, 1)), spikes, weights)

    ((_, state),) = newton_solves
    assert int(state.n_steps) < sorted_spikes_glm.GLM_MAX_NEWTON_STEPS
    # The float32 intercept nearest the optimum.
    assert float(np.asarray(fitted)[0]) == float(below)


def test_step_change_of_the_data_term_applies_the_rate_floor():
    """The step test's change of the data term is the difference of the two
    floored terms, ``rate = max(exp(x @ b), rate_floor)`` before and after the
    step, computed here in float64. A row that crosses the floor changes its
    log rate by less than ``x @ step``, and a row floored on both sides not at
    all: here the crossing rows contribute 8.0, -10.3 and 2.4 nats to the three
    cells' changes (0.06, 0.13 and 0.02 of that through the rate), and a change
    that ignored the floor would be 81.6, -69.9 and 160.9 instead of -36.7,
    -87.2 and -31.3.
    """
    rng = np.random.default_rng(0)
    n_rows, rate_floor = 512, 1e-3
    design_matrix = np.column_stack(
        [np.ones(n_rows), rng.normal(size=(n_rows, 2))]
    ).astype(np.float32)
    # Log rates on both sides of log(rate_floor) = -6.9, before and after.
    coefficients = np.array(
        [[-7.0, 1.5, -1.0], [-6.5, -2.0, 0.5], [-8.0, 0.5, 2.0]], dtype=np.float32
    )
    step = np.array(
        [[0.4, -1.0, 0.8], [-0.6, 1.2, -0.3], [1.0, -0.4, -1.5]], dtype=np.float32
    )
    spikes = rng.poisson(0.3, (3, n_rows)).astype(np.float32)
    weights = rng.uniform(0.0, 5.0, n_rows).astype(np.float32)

    change = sorted_spikes_glm._poisson_data_change_sums(
        jnp.asarray(design_matrix),
        jnp.asarray(spikes),
        jnp.asarray(weights),
        jnp.asarray(coefficients),
        jnp.asarray(step),
        rate_floor,
        block_rows=128,
    )

    X, y, w, b, s = (
        np.asarray(value, dtype=np.float64)
        for value in (design_matrix, spikes, weights, coefficients, step)
    )
    unfloored = np.exp(b @ X.T)
    new_unfloored = np.exp((b + s) @ X.T)
    floored_before = unfloored <= rate_floor
    floored_after = new_unfloored <= rate_floor
    # Rows above the floor on both sides, floored on both, and crossing it in
    # each direction, with spikes in each kind.
    for before in (False, True):
        for after in (False, True):
            kind = (floored_before == before) & (floored_after == after)
            assert np.sum(kind) >= 50
            assert np.sum(y * kind) >= 20
    rate = np.maximum(unfloored, rate_floor)
    new_rate = np.maximum(new_unfloored, rate_floor)
    terms = y * (np.log(new_rate) - np.log(rate)) - w * (new_rate - rate)
    # A float32 sum of n terms, in whatever order, rounds by about
    # sqrt(n) * eps times the summed |terms|; allow twice that (2.2e-4 to
    # 7.2e-4 here). Observed: 5.7e-6.
    summation_rounding = (
        2 * np.finfo(np.float32).eps * np.sqrt(n_rows) * np.abs(terms).sum(axis=1)
    )
    assert_within(change, terms.sum(axis=1), rtol=0, atol=summation_rounding)


class TestBatchedPoissonRegression:
    """All cells share the design matrix and exposure; one solve fits them all."""

    @staticmethod
    def _problem(field_sd):
        rng = np.random.default_rng(3)
        n_time, n_basis = 400, 8
        position = np.linspace(-1.0, 1.0, n_time)
        design_matrix = np.column_stack(
            [np.ones(n_time)]
            + [
                np.exp(-0.5 * ((position - c) / 0.2) ** 2)
                for c in np.linspace(-1, 1, 7)
            ]
        )
        weights = rng.uniform(0.2, 1.0, n_time)
        weights[rng.uniform(size=n_time) < 0.2] = 0.0
        true = rng.normal(0.0, field_sd, (6, n_basis))
        true[:, 0] = np.log(rng.uniform(0.5, 5.0, 6))
        spikes = rng.poisson(weights * np.exp(true @ design_matrix.T)).astype(float)
        spikes[0] = 0.0  # a silent cell
        return design_matrix, spikes, weights

    @pytest.fixture
    def problem(self):
        return self._problem(field_sd=1.0)

    @pytest.fixture
    def steep_problem(self):
        """Fields so steep that full Newton steps overshoot from the cold start."""
        return self._problem(field_sd=3.0)

    @pytest.fixture
    def singular_problem(self, problem):
        """Two equal basis functions: without a penalty every system is singular."""
        design_matrix, spikes, weights = problem
        return np.column_stack([design_matrix, design_matrix[:, 4]]), spikes, weights

    def test_batched_fit_reaches_the_float64_optimum(self, problem):
        from scipy.optimize import minimize

        design_matrix, spikes, weights = problem
        # 1e-3 per second of exposure: the conditioning these tests were
        # written for, now that the penalty is on the total log likelihood.
        l2_penalty = 1e-3 * weights.sum()
        actual = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        assert actual.shape == (spikes.shape[0], design_matrix.shape[1])

        def objective(beta, y):
            return _poisson_objective64(
                design_matrix, y[None], weights, beta[None], l2_penalty
            )[0]

        for cell, y in enumerate(spikes[1:], start=1):
            x0 = np.zeros(design_matrix.shape[1])
            x0[0] = np.log(y.sum() / weights.sum())
            reference = minimize(
                objective, x0, args=(y,), method="BFGS", options={"gtol": 1e-10}
            ).x
            assert_finite_allclose(actual[cell], reference, BFGS_REFERENCE_TOL)
            assert (
                objective(actual[cell], y)
                <= objective(reference, y) + BFGS_OBJECTIVE_SLACK
            )

    def test_batched_rows_match_single_cell_fits(self, problem):
        """Batching all cells reaches the single-cell optimum.

        The batched and single-cell solves sum in different float32 orders on
        some CPUs, so their Newton steps can stop at slightly different points
        of a flat optimum (coefficients differed by up to 1.8e-4 on a Linux CI
        runner and are identical on macOS); the float64 objective is what must
        agree. A 2e-4 coefficient perturbation changes it by about 1.7e-7.
        """
        design_matrix, spikes, weights = problem
        # 1e-3 per second of exposure: the conditioning these tests were
        # written for, now that the penalty is on the total log likelihood.
        l2_penalty = 1e-3 * weights.sum()
        batched = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        single = np.stack(
            [
                np.asarray(
                    fit_poisson_regression(design_matrix, y, weights, l2_penalty)
                )
                for y in spikes
            ]
        )
        np.testing.assert_allclose(
            _poisson_objective64(design_matrix, spikes, weights, batched, l2_penalty),
            _poisson_objective64(design_matrix, spikes, weights, single, l2_penalty),
            rtol=0,
            atol=NEWTON_STOP_OBJECTIVE_ATOL,
        )

    def test_row_blocks_and_padding_do_not_change_the_fit(self, problem, monkeypatch):
        """Long recordings sum over many row blocks, the last one padded.

        Blocks change the float32 summation order, so the Newton steps stop at
        slightly different points of a flat optimum (coefficients agree to
        about 1e-3); the float64 objective is what must agree.
        """
        design_matrix, spikes, weights = problem
        # 1e-3 per second of exposure: the conditioning these tests were
        # written for, now that the penalty is on the total log likelihood.
        l2_penalty = 1e-3 * weights.sum()
        whole = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        n_cells, n_basis = spikes.shape[0], design_matrix.shape[1]
        # 37 rows per block: 400 rows need 11 blocks and 7 padding rows.
        monkeypatch.setattr(
            sorted_spikes_glm, "_GLM_BLOCK_BYTES", 37 * 4 * n_cells * n_basis
        )
        blocked = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        assert np.all(np.isfinite(blocked))
        np.testing.assert_allclose(
            _poisson_objective64(design_matrix, spikes, weights, blocked, l2_penalty),
            _poisson_objective64(design_matrix, spikes, weights, whole, l2_penalty),
            rtol=0,
            atol=NEWTON_STOP_OBJECTIVE_ATOL,
        )

    def test_penalty_does_not_grow_with_recording_length(self, problem):
        """The penalty is on the total log likelihood, so a recording repeated
        ``k`` times fits like the original with the penalty divided by ``k``.
        (A penalty on the per-second average would instead give every
        repetition the same fit, letting the prior grow with the data.)"""
        design_matrix, spikes, weights = problem
        k, l2_penalty = 4, 2.0
        repeated = np.asarray(
            fit_poisson_regressions(
                np.tile(design_matrix, (k, 1)),
                np.tile(spikes, (1, k)),
                np.tile(weights, k),
                l2_penalty,
            )
        )
        once = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty / k)
        )
        np.testing.assert_allclose(
            repeated, once, rtol=0, atol=NEWTON_STOP_COEFFICIENT_ATOL
        )
        unscaled = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        assert np.abs(unscaled - once).max() > PENALTY_SCALING_EFFECT_MIN

    def test_unsupported_basis_function_stays_at_zero(self, problem):
        """A basis function with no weighted support is set only by the penalty."""
        design_matrix, spikes, weights = problem
        design_matrix = np.column_stack(
            [design_matrix, np.where(weights == 0.0, 1.0, 0.0)]
        )
        coefficients = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, 1e-3)
        )
        np.testing.assert_allclose(coefficients[:, -1], 0.0, **FLOAT32_ROUNDING)

    @pytest.mark.parametrize("n_steps", [1, 2, 4])
    @pytest.mark.parametrize("dense_penalty", [False, True], ids=["ridge", "matrix"])
    @pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
    def test_steps_are_those_of_damped_newton(
        self, steep_problem, warm, dense_penalty, n_steps
    ):
        """After any number of steps the fit is that of the documented method
        written out in float64, one cell at a time, with the ridge and with a
        dense penalty matrix (the rate-map smoothness prior). From the cold
        start, some cells' first full steps raise their objectives and are
        halved, the others' are not. From a warm start, a cell at the rate
        floor, whose clipped gradient is zero, takes its cold start instead.
        """
        design_matrix, spikes, weights = steep_problem
        n_coefficients = design_matrix.shape[1]
        l2_penalty = 1e-2 * weights.sum()
        penalty_matrix = np.diag([0.0, *np.full(n_coefficients - 1, l2_penalty)])
        if dense_penalty:
            # Second differences of the coefficients after the intercept.
            difference = np.diff(np.eye(n_coefficients - 1), n=2, axis=0)
            penalty_matrix[1:, 1:] += 5.0 * difference.T @ difference
        start = None
        if warm:  # the fit of fewer spikes
            start = _damped_newton64(
                design_matrix, 0.7 * spikes, weights, penalty_matrix, 4
            ).coefficients
            start[2] = 0.0
            start[2, 0] = np.log(EPS)

        expected = _assert_steps_of_damped_newton(
            steep_problem,
            l2_penalty,
            n_steps,
            penalty_matrix=penalty_matrix if dense_penalty else None,
            start=start,
        )
        assert expected.restarted == ([2] if warm else [])
        if not warm:
            assert 0 < np.count_nonzero(expected.halvings[0]) < len(spikes)

    @pytest.mark.parametrize(("block_rows", "n_padded"), [(None, 400), (64, 448)])
    def test_counts_on_the_device_give_the_fit_of_the_same_host_counts(
        self, problem, monkeypatch, block_rows, n_padded
    ):
        """float64 soft counts given as a device array are rounded to float32
        on the device and padded there without a read-back; the fit is the fit of
        the same counts given as a NumPy array, from a cold start and from a
        warm start that resets a cell stuck at the rate floor. Only each
        cell's float64 total is summed in another order, and it moves the
        float32 cold-start intercept only at a float32 rounding boundary.
        With 64-row blocks the 400 rows are padded to 448 on the device.
        """
        design_matrix, spikes, weights = problem
        n_cells, n_time = spikes.shape
        if block_rows is not None:
            monkeypatch.setattr(
                sorted_spikes_glm,
                "_GLM_BLOCK_BYTES",
                4 * n_cells * design_matrix.shape[1] * block_rows,
            )
        rng = np.random.default_rng(5)
        counts = spikes * rng.uniform(0.0, 1.0, spikes.shape)  # soft counts
        l2_penalty = 1e-3 * weights.sum()
        row_counts = []
        padded_counts = []
        row_blocks = sorted_spikes_glm._row_blocks

        def recorded(design, counts, exposure):
            row_counts.append(counts)
            with jax.transfer_guard_device_to_host("disallow"):
                blocks = row_blocks(design, counts, exposure)
            padded_counts.append(blocks[1])
            return blocks

        monkeypatch.setattr(sorted_spikes_glm, "_row_blocks", recorded)

        def fit(counts, initial_coefficients=None, max_steps=None):
            # One capped warm step is not meant to converge.
            return np.asarray(
                sorted_spikes_glm._fit_poisson_regressions(
                    design_matrix,
                    counts,
                    weights,
                    l2_penalty,
                    penalty_matrix=None,
                    rate_floor=EPS,
                    initial_coefficients=initial_coefficients,
                    max_steps=max_steps,
                    warn_on_nonconvergence=max_steps is None,
                )
            )

        with sorted_spikes_glm._float64_context():
            device_counts = jnp.asarray(counts, dtype=jnp.float64)
        host = fit(counts)
        device = fit(device_counts)
        np.testing.assert_array_equal(device, host)
        assert isinstance(row_counts[0], np.ndarray)
        assert isinstance(row_counts[1], jax.Array)
        assert row_counts[1].dtype == jnp.float32
        for padded in padded_counts[:2]:
            assert padded.shape == (n_cells, n_padded)
            np.testing.assert_array_equal(np.asarray(padded[:, n_time:]), 0.0)

        warm = host.copy()
        warm[2] = 0.0
        warm[2, 0] = np.log(EPS)  # at the floor: the clipped gradient is zero
        host_warm = fit(counts, initial_coefficients=warm, max_steps=1)
        device_warm = fit(device_counts, initial_coefficients=warm, max_steps=1)
        np.testing.assert_array_equal(device_warm, host_warm)
        assert (
            np.abs(host_warm[2] - warm[2]).max() > RESET_INTERCEPT_SHIFT_MIN
        )  # the cell was reset

    @pytest.mark.parametrize("case", ["cold", "warm", "singular"])
    def test_cells_without_spikes_stay_at_the_floor_and_change_no_other(
        self, problem, case
    ):
        """The probe mixture pads its rate maps with rows without spikes, so
        that fits of different numbers of maps share compiled calls. Such rows
        start and stay at the rate floor, and leave the other cells' fit, to
        the rounding of the float32 sums, and the cells its warnings name: from
        a cold start; after one step from a warm start that resets a cell
        stuck at the floor and stops unconverged; and with singular Newton
        systems, solved by least squares.
        """
        design_matrix, spikes, weights = problem
        n_cells = len(spikes)
        l2_penalty = 1e-3 * weights.sum()
        if case == "singular":
            l2_penalty = 0.0
            design_matrix = np.column_stack(
                [design_matrix, np.where(weights == 0.0, 1.0, 0.0)]
            )
        floor = np.zeros((n_cells + 5, design_matrix.shape[1]))
        floor[:, 0] = np.log(EPS)
        warm = max_steps = None
        if case == "warm":
            warm = floor.copy()
            warm[:n_cells, 0] = 0.0
            warm[2, 0] = np.log(EPS)  # the clipped gradient is zero there
            max_steps = 1

        def fit(counts):
            coefficients, messages = _fit_and_warnings(
                design_matrix,
                counts,
                weights,
                l2_penalty,
                initial_coefficients=None if warm is None else warm[: len(counts)],
                max_steps=max_steps,
            )
            # Without the gradient norm, which rounding changes.
            return coefficients, [m.split(": largest")[0] for m in messages]

        own, own_messages = fit(spikes)
        padded, messages = fit(np.concatenate([spikes, np.zeros((5, spikes.shape[1]))]))
        # The solver rounds coefficients to float32, in 64-bit mode too.
        np.testing.assert_array_equal(
            padded[n_cells:], floor[n_cells:].astype(np.float32)
        )
        padded = padded[:n_cells]
        # Summing more cells in one call can round differently on some CPUs.
        if case == "warm":  # one step, so no optimum to compare at
            np.testing.assert_allclose(
                padded, own, rtol=0, atol=NEWTON_STOP_COEFFICIENT_ATOL
            )
            assert padded[2, 0] - warm[2, 0] > RESET_INTERCEPT_SHIFT_MIN
        else:
            objectives = [
                _poisson_objective64(design_matrix, spikes, weights, c, l2_penalty)
                for c in (padded, own)
            ]
            np.testing.assert_allclose(
                *objectives,
                rtol=0,
                atol=LEAST_SQUARES_OBJECTIVE_ATOL
                if case == "singular"
                else NEWTON_STOP_OBJECTIVE_ATOL,
            )
        words = {"cold": [], "warm": ["converged"], "singular": ["singular"]}[case]
        assert len(messages) == len(words)
        assert all(word in m for word, m in zip(words, messages, strict=True))
        assert messages == [
            m.replace(f"of {n_cells} cells", f"of {n_cells + 5} cells")
            for m in own_messages
        ]

    def test_newton_direction_leaves_out_combinations_without_curvature(self):
        """Positive definite systems, badly scaled ones too, are solved
        exactly. A singular system is reported, whatever rounding makes of its
        last pivot, and has no direction unless least squares are asked for:
        then it gets the solution without the undetermined combination. A
        curvature of -1e-7, which only rounding can give, is no curvature: its
        inverse would be a step of ascent.
        """
        rng = np.random.default_rng(11)
        n_coefficients = 5
        factors = rng.normal(size=(40, n_coefficients, n_coefficients))
        definite = factors @ factors.transpose(0, 2, 1) + 0.5 * np.eye(n_coefficients)
        scale = np.array([1.0, 1e-8, 1.0, 1e-8, 1.0])
        definite[1] *= scale[:, None] * scale
        # The last two coefficients multiply equal columns, so rounding alone
        # decides the sign of the last pivot.
        singular = definite.copy()
        singular[1] = definite[0]
        singular[:, 4] = singular[:, 3]
        singular[:, :, 4] = singular[:, :, 3]
        rounded = np.diag([2.0, 1.0, -1e-7, 1.0, 1.0])[None]
        hessian = np.concatenate([definite, singular, rounded])
        size = np.sqrt(np.abs(np.diagonal(hessian, axis1=1, axis2=2)))
        solution = rng.normal(size=size.shape) / size
        gradient = np.einsum("nij,nj->ni", hessian, solution)
        is_definite = np.arange(len(hessian)) < len(definite)

        # The solution itself, but where it is one of many.
        expected = -solution
        expected[~is_definite] = [
            -np.linalg.lstsq(h, g, rcond=1e-6)[0]
            for h, g in zip(hessian[~is_definite], gradient[~is_definite], strict=True)
        ]
        direction, reported = _directions(
            sorted_spikes_glm._cholesky_direction, hessian, size**2, gradient
        )
        assert_finite_allclose(
            direction[is_definite], expected[is_definite], FLOAT64_RELATIVE
        )
        assert np.all(np.isnan(direction[~is_definite]))
        np.testing.assert_array_equal(reported, ~is_definite)
        direction, reported = _directions(
            sorted_spikes_glm._least_squares_direction, hessian, gradient
        )
        assert_finite_allclose(direction, expected, FLOAT64_RELATIVE)
        np.testing.assert_array_equal(reported, ~is_definite)
        assert np.all(np.sum(direction * gradient, axis=1) < 0.0)  # descent

    def test_least_squares_direction_is_the_shortest_solution(self):
        """Two rows and four coefficients of unlike scales: many directions solve
        the system. A longer one than the shortest, which the unit diagonal the
        system is scaled to would favor, moves the log rate of a row without
        exposure further and can overflow it."""
        design_matrix = np.array([[1.0, 0.3, -0.2, 0.0], [1.0, -0.5, 0.4, 0.1]])
        weights = np.array([0.25, 0.75])
        log_rate_change = np.array([1.0, -2.0])
        hessian = (design_matrix.T * weights) @ design_matrix
        gradient = -design_matrix.T @ (weights * log_rate_change)
        direction, singular = _directions(
            sorted_spikes_glm._least_squares_direction, hessian[None], gradient[None]
        )
        assert singular.tolist() == [True]
        shortest = np.linalg.pinv(design_matrix) @ log_rate_change
        assert_finite_allclose(direction[0], shortest, FLOAT64_RELATIVE)

    def test_rate_that_overflows_without_exposure_does_not_stop_the_fit(self):
        """The exposed rows' rates, 1 and 4, set a slope that makes the log rate
        of a third row 1,386. Its rate overflows, but it has no exposure and no
        spikes, so it adds nothing to the likelihood or its curvature."""
        design_matrix = np.array([[1.0, 0.0], [1.0, 0.01], [1.0, 10.0]])
        spikes = np.array([[10.0, 40.0, 0.0]])
        weights = np.array([10.0, 10.0, 0.0])
        coefficients = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, 0.0)
        )
        np.testing.assert_allclose(
            (coefficients @ design_matrix[:2].T)[0],
            np.log([1.0, 4.0]),
            rtol=0,
            atol=FLOAT64_OPTIMUM_LOG_RATE_ATOL,
        )
        at_fit = [
            sorted_spikes_glm.poisson_log_likelihood_and_hessian(
                design_matrix[:rows], spikes[:, :rows], weights[:rows], coefficients
            )
            for rows in (2, 3)
        ]
        for without, with_row in zip(*at_fit, strict=True):
            assert_finite_allclose(with_row, without, FLOAT32_RELATIVE)

    def test_one_singular_cell_does_not_change_the_others(self, newton_solves):
        """One cell's Newton system is singular: it starts above the rate
        floor on the last sixth of the track only, where the intercept and
        that segment's indicator are one column and the other segments have
        no curvature, and there is no penalty. It is solved by least squares
        and named in the warning; the other cells keep their fit from the
        first solve, which is that without it.
        """
        rng = np.random.default_rng(4)
        n_segments, n_time = 6, 600
        segment = np.arange(n_time) * n_segments // n_time
        design_matrix = np.eye(n_segments)[segment]
        design_matrix[:, 0] = 1.0  # the intercept, for the first segment
        weights = rng.uniform(0.5, 1.0, n_time)
        true = rng.normal(1.0, 0.5, (5, n_segments))
        spikes = rng.poisson(weights * np.exp(true @ design_matrix.T)).astype(float)
        start = np.zeros_like(true)
        start[:, 0] = np.log(spikes.sum(axis=1) / weights.sum())
        bad = 3
        spikes[bad] = rng.poisson(5.0 * weights) * (segment == n_segments - 1)
        start[bad, [0, -1]] = [-60.0, 62.0]
        others = np.arange(len(true)) != bad

        def fit(cells):
            return _fit_and_warnings(
                design_matrix,
                spikes[cells],
                weights,
                0.0,
                initial_coefficients=start[cells],
            )

        together, messages = fit(np.arange(len(true)))
        # The second solve takes the one cell alone.
        assert [len(state.coefficients) for _, state in newton_solves] == [5, 1]
        np.testing.assert_array_equal(
            together[others],
            np.asarray(newton_solves[0][1].coefficients)[others].astype(together.dtype),
        )
        assert len(messages) == 1
        assert (
            f"singular Newton system for 1 of 5 cells (indices [{bad}])" in messages[0]
        )
        # The other segments stay where they started, and the last one's log
        # rate, which the two coefficients share, reaches its optimum.
        np.testing.assert_allclose(
            together[bad, 1:-1], 0.0, rtol=0, atol=NEWTON_STOP_COEFFICIENT_ATOL
        )
        last = segment == n_segments - 1
        np.testing.assert_allclose(
            together[bad, 0] + together[bad, -1],
            np.log(spikes[bad].sum() / weights[last].sum()),
            rtol=CLOSED_FORM_OPTIMUM_RTOL,
        )
        alone, messages = fit(others)
        assert messages == []
        objectives = [
            _poisson_objective64(design_matrix, spikes[others], weights, c, 0.0)
            for c in (together[others], alone)
        ]
        np.testing.assert_allclose(*objectives, rtol=0, atol=NEWTON_STOP_OBJECTIVE_ATOL)

    def test_intercept_shared_by_two_columns_reaches_the_segments_rates(self):
        """Two segments' columns that sum to the intercept, without a penalty.
        Rounding leaves the singular system's last pivot slightly above zero,
        so it factors, but the direction is rounding: a fit that took it would
        stay at the mean rate.
        """
        design_matrix = np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
        spikes = np.array([[0.2, 0.1, 15.7]])
        weights = np.array([1.0, 1.0, 6.0])
        with pytest.warns(NumericalWarning, match="singular") as record:
            coefficients = np.asarray(
                fit_poisson_regressions(design_matrix, spikes, weights, 0.0)
            )
        assert len(record) == 1
        np.testing.assert_allclose(
            (coefficients @ design_matrix.T)[0],
            np.log([0.2, 15.8 / 7.0, 15.8 / 7.0]),
            rtol=0,
            atol=FLOAT64_OPTIMUM_LOG_RATE_ATOL,
        )

    def test_nearly_dependent_basis_functions_reach_the_optimum(self, problem):
        """A basis function that differs by 1e-4 from another has curvature of
        its own, but less than the float32 rounding of the Hessian's sums, and
        a penalty of 1e-7 determines the fit. It reaches the optimum, without
        a warning: a float64 Newton step from there predicts no lower
        objective."""
        design_matrix, spikes, weights = problem
        rng = np.random.default_rng(2)
        nearly = design_matrix[:, 4] + 1e-4 * rng.normal(size=len(design_matrix))
        design_matrix = np.column_stack([design_matrix, nearly])
        l2_penalty = 1e-7
        fitted = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        decrease = _newton_decrease(design_matrix, spikes, weights, fitted, l2_penalty)
        assert np.all(decrease[spikes.sum(axis=1) > 0] < LEAST_SQUARES_OBJECTIVE_ATOL)

    def test_weakly_penalized_combination_takes_no_step_of_rounding(self):
        """One basis function is a combination of two others, and only a
        penalty of 1e-7 determines their weights. The gradient along that
        combination is far below the rounding of float32 sums, which divided
        by its curvature would be a step of thousands: the fit would keep
        offsetting coefficients of 1e4 and pay their penalty. The combination
        is below ``_GLM_NULL_EIGENVALUE`` here, so the fit warns."""
        rng = np.random.default_rng(3)
        n_time, l2_penalty = 300, 1e-7
        # Multiples of 1/256, so that the combination is exact in float32.
        x, z = np.round(rng.normal(size=(2, n_time)) * 0.5 * 256) / 256
        design_matrix = np.column_stack([np.ones(n_time), x, x + z / 32, z])
        weights = rng.exponential(1.0, n_time)
        weights = (weights * 1e5 / weights.sum()).astype(np.float32)
        rates = np.exp(design_matrix @ [1.0, 0.8, -0.3, 0.5])
        spikes = rng.poisson(rates * weights, (4, n_time)).astype(float)
        with pytest.warns(NumericalWarning, match="singular"):
            fitted = np.asarray(
                fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
            )
        assert np.abs(fitted).max() < COMBINATION_COEFFICIENT_MAX
        decrease = _newton_decrease(design_matrix, spikes, weights, fitted, l2_penalty)
        assert np.all(decrease < LEAST_SQUARES_OBJECTIVE_ATOL)

    @pytest.mark.parametrize(
        "dependent", ["unexposed", "copy", "combination", "near copy"]
    )
    def test_dependent_basis_functions_are_solved_by_least_squares(
        self, problem, dependent
    ):
        """Without a penalty, a basis function without exposure makes every
        Hessian exactly singular. A copy, or a combination of others, makes it
        singular but for rounding, which leaves the last pivot or eigenvalue
        slightly above or below zero. Where one basis function is also nearly a
        copy of another ("near copy"), elimination amplifies that rounding and no
        pivot is small. The fit still reaches the optimum of the basis without
        it, leaving an unexposed one at zero and sharing a copy's weight, and
        warns once, naming the cells.
        """
        design_matrix, spikes, weights = problem
        column = {
            "unexposed": np.where(weights == 0.0, 1.0, 0.0),
            "copy": design_matrix[:, 4],
            "combination": 0.3 * design_matrix[:, 2] + 0.7 * design_matrix[:, 4],
            "near copy": design_matrix[:, 2] + design_matrix[:, 4] / 32,
        }[dependent]
        extended = np.column_stack([design_matrix, column])
        if dependent == "near copy":  # the one it adds last
            extended = extended[:, [0, 1, 2, 8, 3, 5, 6, 7, 4]]
        reference = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, 0.0)
        )
        with pytest.warns(NumericalWarning, match="singular") as record:
            coefficients = np.asarray(
                fit_poisson_regressions(extended, spikes, weights, 0.0)
            )
        assert len(record) == 1
        assert "5 of 6 cells (indices [1, 2, 3, 4, 5])" in str(record[0].message)
        if dependent == "unexposed":
            np.testing.assert_array_equal(coefficients[:, -1], 0.0)
        elif dependent == "copy":
            np.testing.assert_allclose(
                coefficients[:, 4],
                coefficients[:, -1],
                rtol=0,
                atol=DUPLICATE_SHARE_ATOL,
            )
        np.testing.assert_allclose(
            _poisson_objective64(extended, spikes, weights, coefficients, 0.0),
            _poisson_objective64(design_matrix, spikes, weights, reference, 0.0),
            rtol=0,
            atol=LEAST_SQUARES_OBJECTIVE_ATOL,
        )

    def test_newton_direction_tells_rounding_from_little_curvature(self):
        """The Cholesky solve refuses a combination of coefficients with the
        curvature that rounding of float32 sums leaves of a singular system, up
        to 8e-7 of the data's, and solves the 2e-4 of real fits. It counts
        curvature against the data's, whose sums round, not the penalty's: a
        penalty that all but fixes a difference of coefficients leaves their sum
        well determined by the data. Least squares, on float64 sums, leaves out a
        combination at 4e-15, twice what their rounding left, but not at 1e-11,
        where a small penalty can determine it."""

        def nearly_equal(curvature):  # smallest eigenvalue of two equal columns
            return np.array([[1.0, 1.0 - curvature], [1.0 - curvature, 1.0]])

        penalty = 1e8 * np.array([[1.0, -1.0], [-1.0, 1.0]])
        hessians = [nearly_equal(8e-7), nearly_equal(2e-4), np.eye(2) + penalty]
        ones = np.ones((3, 2))
        direction, singular = _directions(
            sorted_spikes_glm._cholesky_direction, hessians, ones, ones
        )
        assert singular.tolist() == [True, False, False]
        assert np.isfinite(direction).all(axis=1).tolist() == [False, True, True]
        # The largest eigenvalue is 2.
        hessians = [nearly_equal(2 * 4e-15), nearly_equal(2 * 1e-11)]
        _, singular = _directions(
            sorted_spikes_glm._least_squares_direction, hessians, ones[:2]
        )
        assert singular.tolist() == [True, False]

    def test_step_test_counts_the_penalty_of_the_step_itself(self, steep_problem):
        """A full step that lowers the data term and raises the penalty by more is
        halved. The penalty changes by ``2 b^T P s + s^T P s``; without the second
        term, cell 2's step here would pass and move its log rates by 1.6."""
        design_matrix, spikes, weights = steep_problem
        start = np.zeros((len(spikes), design_matrix.shape[1]))
        start[:, 0] = np.log(np.maximum(spikes.sum(axis=1), 1.0) / weights.sum())
        start[:, 3] = -2.0
        expected = _assert_steps_of_damped_newton(
            steep_problem, 0.1 * weights.sum(), 1, start=start
        )
        assert expected.halvings[0, 2] == 1
        assert 2 not in expected.restarted

    def test_a_step_thousands_of_nats_too_long_is_halved_until_it_fits(self):
        """Half the track starts at its rate of 1000 Hz, the other at a log rate of
        -10 where it is 1 Hz: that Newton step is e^10 nats long and overflows
        float32 rates, and lowers the objective after 11 or more halvings. (The
        cold start, one mean rate, is worse, so it is not taken.)"""
        segment = np.arange(200) // 100
        design_matrix = np.column_stack([segment == 0, segment == 1]).astype(float)
        design_matrix[:, 0] = 1.0
        log_rate = np.log([1000.0, 1.0])
        spikes = np.exp(log_rate)[segment][None]
        fitted = np.asarray(
            fit_poisson_regressions(
                design_matrix,
                spikes,
                np.ones(200),
                initial_coefficients=[[log_rate[0], -10.0 - log_rate[0]]],
            )
        )
        np.testing.assert_allclose(
            np.exp([fitted[0, 0], fitted[0].sum()]),
            [1000.0, 1.0],
            rtol=OPTIMIZER_STOPPING_RTOL,
        )

    def test_a_cell_stops_at_the_gradient_tolerance(
        self, problem, monkeypatch, newton_solves
    ):
        """A cell takes no step once its gradient is within ``GLM_GRADIENT_TOL``,
        whatever the other cells still do, and the solve ends when all are."""
        design_matrix, spikes, weights = problem

        def fit(start=None):
            return np.asarray(
                fit_poisson_regressions(
                    design_matrix,
                    spikes,
                    weights,
                    1e-3 * weights.sum(),
                    initial_coefficients=start,
                    warn_on_nonconvergence=False,
                )
            )

        fit()
        monkeypatch.setattr(sorted_spikes_glm, "GLM_GRADIENT_TOL", 1e-2)
        stopped = fit()
        start = stopped.copy()
        start[2:] = 0.0  # these still have steps to take
        again = fit(start)
        n_steps = [int(state.n_steps) for _, state in newton_solves]
        assert n_steps[1] < n_steps[0]
        assert n_steps[2] > 0
        np.testing.assert_array_equal(again[:2], stopped[:2])

    def test_hessians_summed_in_cell_chunks_and_row_blocks_give_the_same_steps(
        self, steep_problem, monkeypatch
    ):
        """Where the Hessian sums exceed ``_GLM_BLOCK_BYTES`` they run over chunks
        of cells, the last one padded, and blocks of rows, the last one shorter.
        Each step is still the documented one: a wrong Hessian would reach the same
        optimum, only by other steps."""
        design_matrix, spikes, weights = steep_problem
        spikes = spikes[1:]
        n_cells, n_coefficients = len(spikes), design_matrix.shape[1]
        n_pairs = n_coefficients * (n_coefficients + 1) // 2
        monkeypatch.setattr(sorted_spikes_glm, "_GLM_BLOCK_BYTES", 3 * 4 * n_pairs)
        # 5 cells in 2 chunks of 3, 400 rows in blocks of 3 and a last one of 1 row,
        # which holds a tenth of the exposure.
        assert sorted_spikes_glm._hessian_layout(
            n_cells, design_matrix.astype(np.float32)
        ) == (3, 3)
        weights = weights.copy()
        weights[-1] = 20.0
        _assert_steps_of_damped_newton(
            (design_matrix, spikes, weights), 1e-2 * weights.sum(), 2
        )

    def test_start_whose_rates_overflow_is_replaced_by_the_cold_start(self, problem):
        """At a log rate of 100 the float32 rates overflow and the objective is not
        a number, so no step could be judged: the cell takes its cold start."""
        design_matrix, spikes, weights = problem
        l2_penalty = 1e-3 * weights.sum()
        cold = np.asarray(
            fit_poisson_regressions(design_matrix, spikes, weights, l2_penalty)
        )
        start = cold.copy()
        start[2] = 0.0
        start[2, 0] = 100.0
        fitted = np.asarray(
            fit_poisson_regressions(
                design_matrix, spikes, weights, l2_penalty, initial_coefficients=start
            )
        )
        np.testing.assert_array_equal(fitted[2], cold[2])

    def test_zero_steps_return_the_start(self, problem):
        """``max_steps=0`` evaluates the start; it does not swap it for the cold
        start, though that has the lower objective here."""
        design_matrix, spikes, weights = problem
        start = np.zeros((len(spikes), design_matrix.shape[1]), dtype=np.float32)
        start[:, 0] = -5.0
        fitted = fit_poisson_regressions(
            design_matrix,
            spikes,
            weights,
            initial_coefficients=start,
            max_steps=0,
            warn_on_nonconvergence=False,
        )
        np.testing.assert_array_equal(np.asarray(fitted), start)

    def test_fits_of_other_numbers_of_cells_share_the_solve_on_an_accelerator(
        self, monkeypatch, singular_problem, newton_solves
    ):
        """On an accelerator (forced on the CPU) repeats of the last cell bring the
        cells to a shared number, here 8. They are no part of the fit: neither of
        its coefficients nor of the cells its warning counts."""
        design_matrix, spikes, weights = singular_problem
        own = [
            _fit_and_warnings(design_matrix, spikes[:n], weights, 0.0) for n in (6, 5)
        ]
        monkeypatch.setattr(
            sorted_spikes_glm, "_default_device_is_accelerator", lambda: True
        )
        monkeypatch.setattr(sorted_spikes_glm, "padded_tile_count", lambda n: 8)
        newton_solves.clear()
        for n_cells, (expected, messages) in zip((6, 5), own, strict=True):
            fitted, padded_messages = _fit_and_warnings(
                design_matrix, spikes[:n_cells], weights, 0.0
            )
            assert padded_messages == messages
            assert f" of {n_cells} cells " in messages[0]
            assert fitted.shape == expected.shape
            np.testing.assert_allclose(
                fitted @ design_matrix.T,
                expected @ design_matrix.T,
                rtol=0,
                atol=FLOAT64_OPTIMUM_LOG_RATE_ATOL,
            )
        first = [s for kwargs, s in newton_solves if kwargs["dtype"] == "float32"]
        assert [len(state.coefficients) for state in first] == [8, 8]

    def test_step_cap_holds_for_the_cells_fitted_again(
        self, singular_problem, newton_solves
    ):
        """The capped M-steps of the probe mixture's EM take no more steps where a
        system is singular: the second solve has the cap of the first. Nor do they
        warn, of singular systems or of convergence (a warning would be an error):
        the cells change from step to step, and the fit after the last one warns."""
        fit_poisson_regressions(
            *singular_problem, 0.0, max_steps=2, warn_on_nonconvergence=False
        )
        assert [kwargs["dtype"] for kwargs, _ in newton_solves] == [
            "float32",
            "float64",
        ]
        assert int(newton_solves[1][1].n_steps) == 2

    def test_cells_are_fitted_again_from_counts_on_the_device(self, singular_problem):
        """The probe mixture's EM gives its soft counts as a device array. The cells
        with a singular system, here all but the silent cells 0 and 3, are taken
        from it as from the same counts in a NumPy array."""
        design_matrix, spikes, weights = singular_problem
        spikes[3] = 0.0
        host, messages = _fit_and_warnings(design_matrix, spikes, weights, 0.0)
        device, device_messages = _fit_and_warnings(
            design_matrix, jnp.asarray(spikes), weights, 0.0
        )
        # The totals of whole counts are exact, whichever way they are summed.
        np.testing.assert_array_equal(device, host)
        assert device_messages == messages
        assert "4 of 6 cells (indices [1, 2, 4, 5])" in messages[0]

    def test_other_numbers_of_singular_cells_share_the_second_solve(
        self, singular_problem, newton_solves
    ):
        """The first solve ends once the only cells left have a singular system. The
        second takes repeats of the last one, up to a power of two, so fits with 3
        and with 4 such cells share its compiled call, and its chunks are of its own
        number of cells."""
        design_matrix, spikes, weights = singular_problem
        for silent in (1, 2):
            spikes[silent] = 0.0
            with pytest.warns(NumericalWarning, match=f"singular .* {5 - silent} of 6"):
                fit_poisson_regressions(design_matrix, spikes, weights, 0.0)
        assert [len(state.coefficients) for _, state in newton_solves] == [6, 4, 6, 4]
        for first, second in (newton_solves[:2], newton_solves[2:]):
            assert int(first[1].n_steps) == 1
            assert second[0]["cells_per_chunk"] == 4

    def test_start_a_little_worse_than_the_cold_start_is_replaced(self, problem):
        """A start with e times each cell's mean rate has an objective above the cold
        start's by 0.7 of that rate, so the cell's step is that from the cold start;
        from the start itself it would end 0.3 or more away."""
        design_matrix, spikes, weights = problem
        design_matrix, spikes = design_matrix[:, :1], spikes[1:]
        start = np.log(spikes.sum(axis=1) / weights.sum())[:, None] + 1.0

        def step(initial_coefficients):
            return np.asarray(
                fit_poisson_regressions(
                    design_matrix,
                    spikes,
                    weights,
                    initial_coefficients=initial_coefficients,
                    max_steps=1,
                    warn_on_nonconvergence=False,
                )
            )

        np.testing.assert_allclose(
            step(start), step(None), rtol=0, atol=NEWTON_STOP_COEFFICIENT_ATOL
        )

    def test_ill_conditioned_penalty_needs_no_second_solve(
        self, problem, newton_solves
    ):
        """A smoothness prior much longer than the basis functions all but fixes
        their differences, so the system is ill-conditioned, but the penalty has no
        rounding and the data determine the rest: one solve will do."""
        design_matrix, spikes, weights = problem
        differences = np.diff(np.eye(design_matrix.shape[1])[1:], axis=0)
        penalty_matrix = 1e9 * differences.T @ differences
        fit_poisson_regressions(
            design_matrix,
            spikes,
            weights,
            penalty_matrix=penalty_matrix,
            max_steps=2,
            warn_on_nonconvergence=False,
        )
        assert len(newton_solves) == 1

    def test_max_steps_must_be_an_integer(self, problem):
        with pytest.raises(TypeError, match="integer"):
            fit_poisson_regressions(*problem, max_steps=2.5)

    @pytest.mark.parametrize("l2_penalty", [1.0, 0.0], ids=["definite", "singular"])
    def test_newton_systems_solved_in_chunks_give_the_same_fit(
        self, singular_problem, monkeypatch, newton_solves, l2_penalty
    ):
        """Where the cells' Hessians exceed ``_GLM_SOLVE_CHUNK_BYTES`` they
        are solved a chunk at a time, here 4 and then 2 of the 6 cells, with
        the same result, by Cholesky factors and by least squares."""
        design_matrix, spikes, weights = singular_problem
        fit = partial(_fit_and_warnings, design_matrix, spikes, weights, l2_penalty)
        whole, messages = fit()
        assert all(kwargs["solve_chunk"] >= len(spikes) for kwargs, _ in newton_solves)
        newton_solves.clear()
        hessian_bytes = 8 * design_matrix.shape[1] ** 2
        monkeypatch.setattr(
            sorted_spikes_glm, "_GLM_SOLVE_CHUNK_BYTES", 5 * hessian_bytes
        )
        chunked, chunked_messages = fit()
        assert {kwargs["solve_chunk"] for kwargs, _ in newton_solves} == {4}
        np.testing.assert_allclose(chunked, whole, **SEPARATE_SOLVE_TOLERANCE)
        assert chunked_messages == messages
        assert len(messages) == (l2_penalty == 0.0)

    def test_fits_of_one_shape_share_the_compiled_solve(self, problem):
        """The solve compiles once for fits of one shape, however many cells
        are still moving or have spikes and however many steps are allowed,
        from a cold or a warm start, with the counts on the host or the
        device."""
        design_matrix, spikes, weights = problem
        fit = partial(
            fit_poisson_regressions,
            design_matrix,
            weights=weights,
            l2_penalty=1.0,
            warn_on_nonconvergence=False,
        )
        sorted_spikes_glm._newton_solve.clear_cache()
        cold = fit(spikes)
        fit(jnp.asarray(spikes), initial_coefficients=cold, max_steps=2)
        spikes[4:] = 0.0
        fit(spikes, initial_coefficients=cold, max_steps=1)
        assert sorted_spikes_glm._newton_solve._cache_size() == 1


def _fit_encoding(env, data, **kwargs):
    return fit_sorted_spikes_glm_encoding_model(
        position_time=jnp.asarray(data["position_time"]),
        position=jnp.asarray(data["position"]),
        spike_times=data["spike_times"],
        environment=env,
        disable_progress_bar=True,
        **kwargs,
    )


def _spy_l2_penalty(monkeypatch):
    """Record the ``l2_penalty`` the encoding fit hands the optimizer."""
    penalties = []
    solve = sorted_spikes_glm._fit_poisson_regressions

    def spy(design_matrix, spikes, weights, l2_penalty, **kwargs):
        penalties.append(l2_penalty)
        return solve(design_matrix, spikes, weights, l2_penalty, **kwargs)

    monkeypatch.setattr(sorted_spikes_glm, "_fit_poisson_regressions", spy)
    return penalties


class TestLogRatePrior:
    """By default the coefficient penalty is a Gaussian prior on log-rate."""

    # test fits with loose solver settings; convergence is not under test.
    @pytest.mark.filterwarnings(
        "ignore:GLM Poisson regression may not have converged:UserWarning"
    )
    @pytest.mark.parametrize(
        ("kwargs", "prior_std"),
        [
            ({}, sorted_spikes_glm.GLM_LOG_RATE_PRIOR_STD),
            ({"log_rate_prior_std": 1.0}, 1.0),
        ],
    )
    @pytest.mark.parametrize("knot_spacing", [5.0, 20.0])
    def test_prior_sets_the_log_rate_sd_at_the_bins(
        self,
        monkeypatch,
        line_env_100cm,
        simple_spike_data,
        kwargs,
        prior_std,
        knot_spacing,
    ):
        """Under ``Normal(0, 1 / (2 l2_penalty))`` coefficients, the spline's
        log-rate deviation from baseline has the prior variance on average
        over the interior bins, whatever the knot spacing."""
        penalties = _spy_l2_penalty(monkeypatch)
        env = line_env_100cm
        encoding = _fit_encoding(
            env, simple_spike_data, emission_knot_spacing=knot_spacing, **kwargs
        )
        centers = env.place_bin_centers_[env.is_track_interior_.ravel()]
        spline = np.asarray(
            make_spline_predict_matrix(encoding["emission_design_info"], centers)
        )[:, 1:]
        (l2_penalty,) = penalties
        coefficient_variance = 1.0 / (2.0 * l2_penalty)
        implied_variance = coefficient_variance * np.sum(spline**2, axis=1)
        np.testing.assert_allclose(
            implied_variance.mean(), prior_std**2, **FLOAT32_RELATIVE
        )

    def test_intercept_only_basis_has_no_penalty(self):
        assert sorted_spikes_glm.log_rate_prior_l2_penalty(np.ones((5, 1))) == 0.0

    def test_explicit_l2_penalty_overrides_the_prior(
        self, monkeypatch, line_env_100cm, simple_spike_data
    ):
        penalties = _spy_l2_penalty(monkeypatch)
        _fit_encoding(line_env_100cm, simple_spike_data, l2_penalty=0.3)
        assert penalties == [0.3]

    @pytest.mark.parametrize("prior_std", [0.0, -1.0, np.inf, np.nan])
    def test_invalid_prior_std_raises(
        self, line_env_100cm, simple_spike_data, prior_std
    ):
        with pytest.raises(ValidationError, match="log_rate_prior_std"):
            _fit_encoding(
                line_env_100cm,
                simple_spike_data,
                log_rate_prior_std=prior_std,
            )


def test_encoding_fit_solves_all_cells_in_one_call(
    monkeypatch, line_env_100cm, simple_spike_data
):
    calls = []
    solve = sorted_spikes_glm._fit_poisson_regressions

    def spy(design_matrix, spikes, weights, l2_penalty, **kwargs):
        calls.append(np.shape(spikes))
        return solve(design_matrix, spikes, weights, l2_penalty, **kwargs)

    monkeypatch.setattr(sorted_spikes_glm, "_fit_poisson_regressions", spy)
    env, data = line_env_100cm, simple_spike_data
    encoding = _fit_encoding(env, data)
    n_cells = len(data["spike_times"])
    assert len(calls) == 1
    assert calls[0][0] == n_cells
    assert encoding["coefficients"].shape[0] == n_cells


def test_position_without_exposure_does_not_change_the_fitted_rates():
    """Two exposed positions 0.1 mm apart, without a penalty, leave a combination of
    the three coefficients undetermined. Only the log rate at a third position,
    of zero weight, depends on it. A Newton direction that moved far along that
    combination would overflow the rate there and stop the fit short of the exposed
    positions' own rates, 1 and 4 Hz."""
    env = Environment(environment_name="", place_bin_size=2.0)
    env.fit_place_grid(np.linspace(0, 20, 201)[:, None], infer_track_interior=False)
    exposed = np.array([[19.99], [20.0]])
    position = np.repeat(np.concatenate([exposed, [[0.0]]]), 1000, axis=0)
    weights = np.repeat([1.0, 1.0, 0.0], 1000)
    spike_times = np.concatenate(
        [np.linspace(0.5, 9.5, 10), np.linspace(10.2, 19.8, 40)]
    )
    with pytest.warns(NumericalWarning, match="singular"):
        model = fit_sorted_spikes_glm_encoding_model(
            np.arange(len(position)) * 0.01,
            position,
            [spike_times],
            env,
            weights=weights,
            emission_knot_spacing=10.0,
            l2_penalty=0.0,
            disable_progress_bar=True,
        )
    design = make_spline_predict_matrix(model["emission_design_info"], exposed)
    np.testing.assert_allclose(
        np.asarray(design @ model["coefficients"].T)[:, 0],
        np.log([1.0, 4.0]),
        rtol=0,
        atol=FLOAT64_OPTIMUM_LOG_RATE_ATOL,
    )


_TWO_DEVICES_CHECK = """
import itertools
import warnings

import jax
import numpy as np

from non_local_detector.likelihoods import sorted_spikes_glm
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_poisson_regressions,
    glm_rates,
)

warnings.simplefilter("ignore")  # the singular systems
devices = jax.devices()
rng = np.random.default_rng(0)
x = rng.normal(size=50)
design = np.column_stack([np.ones(50), x, x]).astype(np.float32)
spikes = rng.poisson(1.0, (3, 50)).astype(np.float32)
# With and without padded cells, and with systems solved again by least squares.
for padded, l2_penalty in itertools.product([False, True], [1.0, 0.0]):
    sorted_spikes_glm._default_device_is_accelerator = lambda: padded
    expected = np.asarray(
        fit_poisson_regressions(design, spikes, np.ones(50), l2_penalty)
    )
    for one, other in itertools.product(devices, devices):
        placed = jax.device_put(design, one)
        fitted = fit_poisson_regressions(
            placed, jax.device_put(spikes, other), np.ones(50), l2_penalty
        )
        np.testing.assert_array_equal(np.asarray(fitted), expected)
        assert fitted.devices() == {devices[0]} and not fitted.committed
        assert glm_rates(placed, fitted).devices() == {one}
"""


def test_design_and_counts_may_be_on_different_devices():
    """The coefficients are on the default device, wherever the inputs were, and
    give rates with a design on either.

    Runs in a subprocess with two host devices, which must be set before JAX
    starts.
    """
    env = {
        **os.environ,
        "XLA_FLAGS": "--xla_force_host_platform_device_count=2",
        "JAX_PLATFORMS": "cpu",
    }
    subprocess.run(
        [sys.executable, "-c", _TWO_DEVICES_CHECK], env=env, check=True, timeout=120
    )


def test_rates_where_the_fit_had_no_exposure_are_finite():
    """A log rate past float32's range gives its largest rate, which counts for
    nothing times zero exposure; other rates are the exponentials."""
    design = jnp.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1000.0]])
    rates = glm_rates(design, jnp.array([[0.5, 1.0]]))[:, 0]
    np.testing.assert_array_equal(rates[:2], jnp.exp(jnp.array([0.5, 1.5])))
    assert rates[2] == np.finfo(np.asarray(rates).dtype).max


class TestFitGLMEncodingModel:
    """Test full GLM encoding model fitting."""

    def test_fit_glm_encoding_model_with_custom_knot_spacing(
        self, line_env_100cm, simple_spike_data
    ):
        """Should respect custom knot spacing parameter."""
        # Arrange
        env = line_env_100cm
        data = simple_spike_data

        # Act with different knot spacings
        encoding_coarse = _fit_encoding(env, data, emission_knot_spacing=30.0)
        encoding_fine = _fit_encoding(env, data, emission_knot_spacing=10.0)

        # Assert - finer spacing puts more knots on the track: more coefficients
        n_coef_coarse = encoding_coarse["coefficients"][0].shape[0]
        n_coef_fine = encoding_fine["coefficients"][0].shape[0]
        assert n_coef_fine > n_coef_coarse


class TestPredictGLMLogLikelihood:
    """Test GLM log-likelihood prediction."""

    def test_predict_glm_log_likelihood_rejects_a_population_mismatch(
        self, line_env_100cm, simple_spike_data
    ):
        """Fewer spike trains than fitted neurons raise instead of truncating."""
        data = simple_spike_data
        encoding = _fit_encoding(line_env_100cm, data)
        time = np.linspace(0, 0.5, 10)

        with pytest.raises(ValidationError, match="population lengths do not match"):
            predict_sorted_spikes_glm_log_likelihood(
                time_edges=jnp.asarray(time_edges_from_centers(time)),
                position_time=jnp.asarray(data["position_time"]),
                position=jnp.asarray(data["position"]),
                spike_times=data["spike_times"][:-1],
                **encoding,
                is_local=False,
            )


def _fit_glm(
    env,
    position_time,
    position,
    spike_times,
    weights=None,
    *,
    valid_position_intervals=None,
):
    return fit_sorted_spikes_glm_encoding_model(
        position_time=position_time,
        position=position,
        spike_times=spike_times,
        environment=env,
        weights=weights,
        valid_position_intervals=valid_position_intervals,
        disable_progress_bar=True,
    )


def _spy_event_counts(monkeypatch):
    """Record the per-sample (event counts, exposure) pairs of the GLM fit,
    before they are summed over position cells for the optimizer."""
    captured = []
    per_sample_counts = []
    prepare = sorted_spikes_glm.prepare_rate_map_basis
    cell_counts = sorted_spikes_glm._spike_cell_counts

    def spy_counts(support, spike_times, weights):
        counts = cell_counts(support, spike_times, weights)
        # One cell per sample gives the per-sample counts.
        n_samples = len(support.indices)
        per_sample_counts.append(counts(np.arange(n_samples), n_samples))
        return counts

    def spy_prepare(*args, **kwargs):
        # The fit builds its counts before its basis.
        exposure = np.asarray(args[4])
        captured.extend((row, exposure) for row in per_sample_counts.pop())
        return prepare(*args, **kwargs)

    monkeypatch.setattr(sorted_spikes_glm, "prepare_rate_map_basis", spy_prepare)
    monkeypatch.setattr(sorted_spikes_glm, "_spike_cell_counts", spy_counts)
    return captured


class TestWeightedEventOwnership:
    """The GLM event term splits each spike's interpolated weight between the
    two position samples that bracket it.

    A spike a fraction ``a`` of the way from sample ``i`` to ``i + 1`` adds
    ``(1 - a) * w_i`` to row ``i`` and ``a * w_{i+1}`` to row ``i + 1``. The two
    parts sum to the spike's interpolated weight, so group ownership is
    unchanged, and a row receives event mass only where its own exposure
    weight is positive. Putting the whole weight on the left row gives a row
    with zero exposure positive events at a 0 -> 1 mask transition, and the
    spline rate there diverges.
    """

    def test_constant_rate_mle_is_weighted_events_per_exposure(self):
        """With an intercept-only design the MLE is ``sum(c) / sum(w)``."""
        weighted_counts = np.array([1.0, 0.5, 0.0, 0.25, 2.0])
        exposure = np.array([1.0, 0.0, 0.5, 1.0, 0.75])
        coefficients = fit_poisson_regression(
            np.ones((5, 1)), weighted_counts, exposure, l2_penalty=0.0
        )
        np.testing.assert_allclose(
            np.exp(coefficients[0]),
            weighted_counts.sum() / exposure.sum(),
            rtol=CLOSED_FORM_OPTIMUM_RTOL,
        )

    def test_mask_transition_events_stay_on_exposed_rows(
        self, monkeypatch, line_env_100cm
    ):
        """Mask ``[1, 1, 0, 1, 1]``. Spikes at 1.1 and 1.9 carry 0.9 and 0.1 and
        stay on row 1. The spike at 2.5 carries 0.5 and goes to row 3 (row 2 has
        no exposure), and the spike at 3.0 sits on row 3. The fit must stay
        finite: the left-row convention put 0.5 events on the unexposed row 2
        and the place field diverged."""
        captured = _spy_event_counts(monkeypatch)
        mask = np.array([1.0, 1.0, 0.0, 1.0, 1.0])
        position_time = np.arange(5.0)
        position = np.linspace(10.0, 90.0, 5)[:, None]
        spike_times = [np.array([1.1, 1.9, 2.5, 3.0])]

        encoding = _fit_glm(line_env_100cm, position_time, position, spike_times, mask)

        ((event_counts, exposure),) = captured
        np.testing.assert_allclose(
            event_counts, [0.0, 1.0, 0.0, 1.5, 0.0], **FLOAT64_RELATIVE
        )
        np.testing.assert_array_equal(exposure, mask)
        assert np.all(np.isfinite(encoding["place_fields"]))
        log_likelihood = predict_sorted_spikes_glm_log_likelihood(
            position_time, position, spike_times, time_edges=position_time, **encoding
        )
        assert np.all(np.isfinite(log_likelihood))

    def test_event_mass_matches_interpolated_weights_and_exposure_support(
        self, monkeypatch, line_env_100cm
    ):
        """For jittered samples, fractional weights, and a mask with gaps, each
        spike's interpolated weight is conserved and no unexposed row gets
        event mass."""
        captured = _spy_event_counts(monkeypatch)
        rng = np.random.default_rng(0)
        n = 200
        position_time = np.cumsum(rng.uniform(0.5, 1.5, n))
        position = rng.uniform(5.0, 95.0, (n, 1))
        weights = rng.uniform(0.0, 1.0, n) * ((np.arange(n) // 9) % 3 != 2)
        spike_times = np.sort(rng.uniform(position_time[0], position_time[-1], 400))

        encoding = _fit_glm(
            line_env_100cm,
            position_time,
            position,
            [spike_times],
            weights,
            valid_position_intervals=[[position_time[0], position_time[-1]]],
        )

        ((event_counts, _),) = captured
        np.testing.assert_allclose(
            event_counts.sum(),
            np.interp(spike_times, position_time, weights).sum(),
            **FLOAT64_RELATIVE,
        )
        np.testing.assert_array_equal(event_counts[weights == 0.0], 0.0)
        assert np.all(np.isfinite(encoding["place_fields"]))

    def test_unit_weights_split_each_spike_between_bracketing_samples(
        self, monkeypatch, line_env_100cm
    ):
        """Interior events split linearly; endpoint half-cell events belong
        entirely to their nearest endpoint sample."""
        captured = _spy_event_counts(monkeypatch)
        position_time = np.arange(5.0)
        spike_times = [np.array([-0.5, 0.25, 1.0, 3.75, 4.0, 4.5])]

        _fit_glm(
            line_env_100cm,
            position_time,
            np.linspace(10.0, 90.0, 5)[:, None],
            spike_times,
        )

        ((event_counts, _),) = captured
        np.testing.assert_allclose(
            event_counts, [1.75, 1.25, 0.0, 0.25, 2.75], **FLOAT64_RELATIVE
        )


def _corner_track_data(environment_name="corner", seed=0):
    """An L-shaped track (both coordinates vary) and two place cells along it."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(10.0, 0.0))
    graph.add_node(2, pos=(10.0, 8.0))
    graph.add_edge(0, 1, distance=10.0, edge_id=0)
    graph.add_edge(1, 2, distance=8.0, edge_id=1)
    env = Environment(
        environment_name=environment_name,
        place_bin_size=1.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    ).fit_place_grid()

    rng = np.random.default_rng(seed)
    n_time, sampling_frequency = 6000, 100
    time = np.arange(n_time) / sampling_frequency
    along = 0.2 + np.abs((np.cumsum(rng.normal(0, 0.3, n_time)) % 35.2) - 17.6)
    position = np.where(
        along[:, None] < 10.0,
        np.column_stack([along, np.zeros(n_time)]),
        np.column_stack([np.full(n_time, 10.0), along - 10.0]),
    )
    place_centers = (3.0, 14.0)
    spike_times = [
        time[
            rng.random(n_time)
            < 40.0 * np.exp(-((along - c) ** 2) / 2.0) / sampling_frequency
        ]
        for c in place_centers
    ]
    return env, time, position, spike_times, place_centers


def test_track_graph_fit_linearizes_two_dimensional_position():
    """On a track graph, 2-D positions are linearized before the spline basis.

    The environment's bin edges are 1-D along the track. The fit built the
    spline from raw (x, y) and indexed a second column of the 1-D edges, so EM
    with the GLM could not run on a real linearized track.
    """
    env, time, position, spike_times, _ = _corner_track_data()
    linear = env._linear_position(position)[:, None]

    def fit(positions):
        return fit_sorted_spikes_glm_encoding_model(
            position_time=time,
            position=positions,
            spike_times=spike_times,
            environment=env,
            emission_knot_spacing=2.0,
            disable_progress_bar=True,
        )

    from_xy = fit(position)
    from_linear = fit(linear)

    np.testing.assert_allclose(
        from_xy["place_fields"], from_linear["place_fields"], **FLOAT32_RELATIVE
    )
    np.testing.assert_allclose(
        from_xy["coefficients"], from_linear["coefficients"], **FLOAT32_RELATIVE
    )


def test_detector_fits_glm_on_a_track_graph():
    """The detector's GLM fit runs with a track graph and 2-D positions."""
    from non_local_detector import NonLocalSortedSpikesDetector

    env, time, position, spike_times, place_centers = _corner_track_data(
        environment_name=""
    )
    detector = NonLocalSortedSpikesDetector(
        environments=env,
        sorted_spikes_algorithm="sorted_spikes_glm",
        sorted_spikes_algorithm_params={
            "emission_knot_spacing": 2.0,
            "disable_progress_bar": True,
        },
    ).fit(position_time=time, position=position, spike_times=spike_times)

    encoding = next(iter(detector.encoding_model_.values()))
    place_fields = np.asarray(encoding["place_fields"])
    linear_centers = detector.environments_[0].place_bin_centers_.ravel()
    assert np.all(np.isfinite(place_fields))
    for center, field in zip(place_centers, place_fields, strict=True):
        assert abs(linear_centers[np.argmax(field)] - center) < FIELD_PEAK_ERROR_CM


def test_place_field_rates_request_highest_precision():
    """Non-local place fields use the local likelihood's full-precision product.

    Without HIGHEST, CUDA may evaluate the float32 product in TF32, so stored
    non-local rates could disagree with the local rates at the same position.
    CPU always computes full float32, so this checks the request in the
    traced program, under the default matmul precision so an ambient setting
    cannot satisfy it.
    """
    import jax

    design = jnp.ones((7, 4), jnp.float32)
    coefficients = jnp.ones((3, 4), jnp.float32)
    with jax.default_matmul_precision("default"):
        traced = jax.make_jaxpr(sorted_spikes_glm.glm_rates)(design, coefficients)
    precisions = dot_general_precisions(traced.jaxpr)
    assert precisions
    assert all(
        precision == (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
        for precision in precisions
    )
    np.testing.assert_allclose(
        sorted_spikes_glm.glm_rates(design, coefficients),
        np.full((7, 3), np.exp(4.0)),
        **FLOAT32_RELATIVE,
    )


class TestWarmStartAndPreparedRateMaps:
    """Warm-started damped Newton steps and cached cell basis for EM loops."""

    def test_warm_start_is_monotone_and_converges_to_cold_start(self):
        rng = np.random.default_rng(7)
        x = np.linspace(0.0, 100.0, 200)[:, None]
        edges = np.linspace(0.0, 100.0, 21)[:, None]
        design = np.asarray(
            sorted_spikes_glm.make_spline_design_matrix(x, edges, knot_spacing=25.0),
            dtype=np.float32,
        )
        exposure = rng.uniform(0.05, 0.25, size=len(x)).astype(np.float32)
        true_rates = np.vstack(
            [
                2.0 + 18.0 * np.exp(-0.5 * ((x[:, 0] - 25.0) / 8.0) ** 2),
                1.0 + 12.0 * np.exp(-0.5 * ((x[:, 0] - 75.0) / 10.0) ** 2),
            ]
        )
        counts = rng.poisson(true_rates * exposure[None, :]).astype(np.float32)
        penalty = 0.05

        cold = np.asarray(
            fit_poisson_regressions(design, counts, exposure, l2_penalty=penalty)
        )

        # Two warm-started steps at a time must never increase the penalized loss
        # and must reach the same optimum as cold-start.
        def penalized_nll(coef: np.ndarray) -> np.ndarray:
            eta = design.astype(np.float64) @ coef.T.astype(np.float64)
            rate = np.maximum(np.exp(eta), sorted_spikes_glm.EPS)
            data = np.sum(counts.T * np.log(rate) - exposure[:, None] * rate, axis=0)
            reg = penalty * np.sum(coef[:, 1:] ** 2, axis=1)
            return -data + reg

        init = np.zeros_like(cold)
        init[:, 0] = np.log(np.maximum(counts.sum(axis=1) / exposure.sum(), 1e-6))
        prev_loss = penalized_nll(init)
        coef = init
        for _ in range(12):
            coef = np.asarray(
                fit_poisson_regressions(
                    design,
                    counts,
                    exposure,
                    l2_penalty=penalty,
                    initial_coefficients=coef,
                    max_steps=2,
                    warn_on_nonconvergence=False,
                )
            )
            loss = penalized_nll(coef)
            assert np.all(loss <= prev_loss + 1e-6)
            prev_loss = loss

        np.testing.assert_allclose(coef, cold, **WARM_COLD_START_TOL)

    def test_warm_start_recovers_rate_after_silent_cell_gains_spikes(self):
        """A warm-started cell stuck at the rate floor wakes up once it gets spikes.

        Fitting with zero counts places the intercept at ``log(rate_floor)``,
        where ``exp(eta) <= rate_floor`` zeroes the Poisson data gradient.
        Warm-starting from those coefficients after the cell gains spikes must
        recover the true positive rate rather than staying silent at the floor.
        """
        # Exact 1-parameter intercept-only counterexample: 5 s exposure.
        design_intercept = np.ones((5, 1), dtype=np.float32)
        exposure = np.ones(5, dtype=np.float32)
        silent_coef = np.asarray(
            fit_poisson_regressions(
                design_intercept,
                np.zeros((1, 5), dtype=np.float32),
                exposure,
            )
        )
        np.testing.assert_allclose(
            np.exp(silent_coef[0, 0]), EPS, rtol=CLOSED_FORM_OPTIMUM_RTOL, atol=0.0
        )

        active_counts = np.ones((1, 5), dtype=np.float32)  # 5 spikes over 5 s = 1 Hz
        warm_coef = np.asarray(
            fit_poisson_regressions(
                design_intercept,
                active_counts,
                exposure,
                initial_coefficients=silent_coef,
            )
        )
        cold_coef = np.asarray(
            fit_poisson_regressions(design_intercept, active_counts, exposure)
        )
        np.testing.assert_allclose(
            np.exp(design_intercept @ warm_coef.T),
            1.0,
            rtol=OPTIMIZER_STOPPING_RTOL,
            atol=0.0,
        )
        np.testing.assert_allclose(warm_coef, cold_coef, **WARM_COLD_START_TOL)

        # Multi-cell, multi-basis case: cell 0 starts silent at floor and gains
        # spikes; cell 1 starts from a good warm start and continues converging.
        rng = np.random.default_rng(19)
        x = np.linspace(-1.0, 1.0, 40, dtype=np.float32)
        design = np.column_stack([np.ones_like(x), x, x**2])
        exp_multi = np.full(40, 0.25, dtype=np.float32)
        counts_init = np.vstack(
            [
                np.zeros(40, dtype=np.float32),
                rng.poisson(np.exp(1.2 - 1.5 * x**2) * exp_multi).astype(np.float32),
            ]
        )
        init_coef = np.asarray(
            fit_poisson_regressions(design, counts_init, exp_multi, l2_penalty=0.05)
        )
        counts_next = np.vstack(
            [
                rng.poisson(np.exp(0.8 + 1.0 * x) * exp_multi).astype(np.float32),
                counts_init[1],
            ]
        )
        warm_multi = np.asarray(
            fit_poisson_regressions(
                design,
                counts_next,
                exp_multi,
                l2_penalty=0.05,
                initial_coefficients=init_coef,
            )
        )
        cold_multi = np.asarray(
            fit_poisson_regressions(design, counts_next, exp_multi, l2_penalty=0.05)
        )
        np.testing.assert_allclose(warm_multi, cold_multi, **WARM_COLD_START_TOL)


class TestSpatialSmoothnessPenalty:
    """Whittle-Matern graph-Laplacian smoothness prior and matrix penalty."""

    def test_penalty_matrix_matches_scalar_l2_penalty(self):
        rng = np.random.default_rng(7)
        n_time, n_coef, n_cells = 80, 6, 3
        X = np.column_stack([np.ones(n_time), rng.normal(size=(n_time, n_coef - 1))])
        weights = rng.uniform(0.05, 0.2, size=n_time)
        true_beta = rng.normal(0.0, 0.4, size=(n_cells, n_coef))
        rates = np.exp(X @ true_beta.T)
        spikes = rng.poisson(weights[:, None] * rates).T.astype(float)

        lam = 0.25
        P = np.diag([0.0] + [lam] * (n_coef - 1))
        coef_scalar = fit_poisson_regressions(X, spikes, weights, l2_penalty=lam)
        coef_matrix = fit_poisson_regressions(
            X, spikes, weights, l2_penalty=999.0, penalty_matrix=P
        )
        np.testing.assert_allclose(coef_matrix, coef_scalar, **FLOAT32_ROUNDING)

        single_scalar = fit_poisson_regression(X, spikes[0], weights, l2_penalty=lam)
        single_matrix = fit_poisson_regression(
            X, spikes[0], weights, l2_penalty=999.0, penalty_matrix=P
        )
        np.testing.assert_allclose(single_matrix, single_scalar, **FLOAT32_ROUNDING)

    def test_matrix_penalty_satisfies_kkt_optimality_and_spike_conservation(self):
        rng = np.random.default_rng(11)
        n_time, n_coef = 120, 7
        X = np.column_stack(
            [np.ones(n_time), rng.normal(0, 0.5, size=(n_time, n_coef - 1))]
        )
        weights = rng.uniform(0.02, 0.1, size=n_time)
        spikes = rng.poisson(weights * 5.0, size=(2, n_time)).astype(float)
        # Non-diagonal SPD penalty on non-intercept block (1-D second-difference + ridge)
        A = rng.normal(size=(n_coef - 1, n_coef - 1))
        P = np.zeros((n_coef, n_coef), dtype=np.float64)
        P[1:, 1:] = 0.2 * (A.T @ A) + 0.1 * np.eye(n_coef - 1)

        coef = np.asarray(
            fit_poisson_regressions(X, spikes, weights, penalty_matrix=P),
            dtype=np.float64,
        )
        rates = np.exp(coef @ X.T)
        # First-order KKT optimality: -(y - w*rate) @ X + 2 * coef @ P == 0
        grad = -((spikes - weights[None, :] * rates) @ X) + 2.0 * (coef @ P)
        np.testing.assert_allclose(grad / weights.sum(), 0.0, atol=KKT_GRADIENT_ATOL)
        # Unpenalized intercept conserves total expected spike count exactly
        np.testing.assert_allclose(
            (weights[None, :] * rates).sum(axis=1),
            spikes.sum(axis=1),
            rtol=OPTIMIZER_STOPPING_RTOL,
        )

    @pytest.mark.parametrize(
        ("bad_matrix", "match"),
        [
            (np.eye(3), "shape"),
            (np.full((4, 4), np.nan), "finite"),
            (
                np.array([[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]),
                "symmetric",
            ),
            (np.diag([0.0, 1.0, -0.5, 1.0]), "positive semidefinite"),
        ],
    )
    def test_invalid_penalty_matrix_raises_even_with_zero_exposure(
        self, bad_matrix, match
    ):
        X = np.ones((5, 4))
        spikes = np.zeros((1, 5))
        weights = np.zeros(5)
        with pytest.raises(ValidationError, match=match):
            fit_poisson_regressions(X, spikes, weights, penalty_matrix=bad_matrix)

    @pytest.mark.parametrize("bad_ell", [0.0, -5.0, np.inf, np.nan, True, "10"])
    def test_invalid_smoothness_length_raises(
        self, line_env_100cm, simple_spike_data, bad_ell
    ):
        with pytest.raises(ValidationError, match="log_rate_smoothness_length"):
            _fit_encoding(
                line_env_100cm,
                simple_spike_data,
                log_rate_smoothness_length=bad_ell,
            )

    def test_l2_penalty_and_smoothness_length_are_mutually_exclusive(
        self, line_env_100cm, simple_spike_data
    ):
        with pytest.raises(ValidationError, match="cannot both be set"):
            _fit_encoding(
                line_env_100cm,
                simple_spike_data,
                l2_penalty=0.1,
                log_rate_smoothness_length=15.0,
            )

    def test_smoothness_penalty_matrix_properties_1d_2d_3d_and_track_graph(self):
        # 1-D grid
        env1 = Environment(place_bin_size=5.0).fit_place_grid(
            np.linspace(0.0, 100.0, 50)[:, None], infer_track_interior=False
        )
        # 2-D grid
        gx, gy = np.meshgrid(np.linspace(0.0, 40.0, 10), np.linspace(0.0, 40.0, 10))
        env2 = Environment(place_bin_size=5.0).fit_place_grid(
            np.column_stack([gx.ravel(), gy.ravel()]), infer_track_interior=False
        )
        # 3-D grid
        x3, y3, z3 = np.meshgrid(
            np.linspace(0.0, 15.0, 4),
            np.linspace(0.0, 15.0, 4),
            np.linspace(0.0, 15.0, 4),
        )
        env3 = Environment(place_bin_size=5.0).fit_place_grid(
            np.column_stack([x3.ravel(), y3.ravel(), z3.ravel()]),
            infer_track_interior=False,
        )
        # Track graph
        env_tg, _, _, _, _ = _corner_track_data()

        for env, ks in [(env1, 15.0), (env2, 15.0), (env3, 10.0), (env_tg, 3.0)]:
            centers = env.place_bin_centers_[env.is_track_interior_flat_]
            if env.track_graph is not None:
                design_info = sorted_spikes_glm.make_track_graph_basis(
                    env, knot_spacing=ks
                )
            else:
                design_info = sorted_spikes_glm.TensorSplineBasis(
                    basis_positions=centers,
                    place_bin_edges=env.place_bin_edges_,
                    knot_spacing=ks,
                )
            B = np.asarray(make_spline_predict_matrix(design_info, centers))
            P = rate_map_prior.log_rate_prior_smoothness_penalty(env, design_info, 12.0)
            assert P.shape == (B.shape[1], B.shape[1])
            np.testing.assert_allclose(P, P.T, **FLOAT64_ROUNDING)
            np.testing.assert_array_equal(P[0, :], 0.0)
            np.testing.assert_array_equal(P[:, 0], 0.0)
            eigs = np.linalg.eigvalsh(P[1:, 1:])
            assert float(eigs.min()) > 0.0

        # Intercept-only basis gives zero penalty
        intercept_only = sorted_spikes_glm.TensorSplineBasis(
            basis_positions=env1.place_bin_centers_,
            place_bin_edges=env1.place_bin_edges_,
            knot_spacing=15.0,
            columns=np.array([0]),
        )
        P_int = rate_map_prior.log_rate_prior_smoothness_penalty(
            env1, intercept_only, 10.0
        )
        np.testing.assert_array_equal(P_int, [[0.0]])

    def test_coordinate_rescaling_invariance_cm_vs_meters(self):
        rng = np.random.default_rng(19)
        t = np.arange(3000) * 0.02
        pos_cm = np.column_stack(
            [
                25.0 + 22.0 * np.sin(0.11 * t) * np.cos(0.03 * t),
                25.0 + 22.0 * np.cos(0.09 * t) * np.sin(0.04 * t),
            ]
        )
        rate = (
            15.0 * np.exp(-np.sum((pos_cm - 25.0) ** 2, axis=1) / (2.0 * 8.0**2)) + 0.5
        )
        sp = [t[rng.random(t.size) < rate * 0.02]]

        env_cm = Environment(place_bin_size=5.0).fit_place_grid(
            pos_cm, infer_track_interior=False
        )
        env_m = Environment(place_bin_size=0.05).fit_place_grid(
            pos_cm * 0.01, infer_track_interior=False
        )

        enc_cm = fit_sorted_spikes_glm_encoding_model(
            t,
            pos_cm,
            sp,
            env_cm,
            emission_knot_spacing=10.0,
            log_rate_smoothness_length=20.0,
            disable_progress_bar=True,
        )
        enc_m = fit_sorted_spikes_glm_encoding_model(
            t,
            pos_cm * 0.01,
            sp,
            env_m,
            emission_knot_spacing=0.10,
            log_rate_smoothness_length=0.20,
            disable_progress_bar=True,
        )
        np.testing.assert_allclose(
            enc_cm["place_fields"], enc_m["place_fields"], **RESCALED_FIT_TOLERANCE
        )

    def test_degenerate_constant_axis_2d_grid_matches_1d_penalty(self):
        x = np.linspace(2.5, 47.5, 30)
        env1 = Environment(
            place_bin_size=5.0, position_range=((0.0, 50.0),)
        ).fit_place_grid(x[:, None], infer_track_interior=False)
        env2_deg = Environment(
            place_bin_size=(5.0, 3.7),
            position_range=((0.0, 50.0), (0.0, 3.7)),
            dilate=False,
            fill_holes=False,
        ).fit_place_grid(
            np.column_stack([x, np.full_like(x, 1.85)]),
            infer_track_interior=True,
        )
        c1 = env1.place_bin_centers_[env1.is_track_interior_flat_]
        c2 = env2_deg.place_bin_centers_[env2_deg.is_track_interior_flat_]
        # Only a single constant y-slice is interior, matching the 1-D bins.
        assert np.ptp(c2[:, 1]) == 0.0
        np.testing.assert_allclose(c2[:, 0], c1[:, 0], **FLOAT64_ROUNDING)
        b1 = sorted_spikes_glm.TensorSplineBasis(c1, env1.place_bin_edges_, 10.0)
        # The same knots along x: the 2-D grid's edges also cover its
        # boundary bins, so give the basis the 1-D extent.
        edges2 = np.column_stack(
            [env1.place_bin_edges_[:, 0], np.full(len(env1.place_bin_edges_), 1.85)]
        )
        b2 = sorted_spikes_glm.TensorSplineBasis(c2, edges2, 10.0)
        p1 = rate_map_prior.log_rate_prior_smoothness_penalty(env1, b1, 15.0)
        p2 = rate_map_prior.log_rate_prior_smoothness_penalty(env2_deg, b2, 15.0)
        np.testing.assert_allclose(p2, p1, **DEGENERATE_GRID_PENALTY_TOLERANCE)

    def test_smoothness_prior_reduces_curvature_roughness(self):
        """Every smoothness length fits a less curved log-rate map than the
        ridge. (Not monotone in the length: at a fixed marginal SD a longer
        length weakens the amplitude term, so a map's gradient energy can
        grow with it.)"""
        from non_local_detector.likelihoods.diffusion import (
            build_laplacian,
            environment_graph,
        )

        rng = np.random.default_rng(23)
        t = np.arange(3000) * 0.02
        pos = np.column_stack(
            [
                25.0 + 23.0 * np.sin(0.13 * t) * np.cos(0.05 * t),
                25.0 + 23.0 * np.cos(0.11 * t) * np.sin(0.06 * t),
            ]
        )
        env = Environment(place_bin_size=5.0).fit_place_grid(
            pos, infer_track_interior=False
        )
        rate = 10.0 * np.exp(-np.sum((pos - 25.0) ** 2, axis=1) / (2.0 * 9.0**2)) + 0.3
        sp = [t[rng.random(t.size) < rate * 0.02]]

        graph, _, bin_sizes = environment_graph(env)
        lap = build_laplacian(graph)
        roughness = []
        for ell in [None, 5.0, 20.0, 60.0]:
            enc = fit_sorted_spikes_glm_encoding_model(
                t,
                pos,
                sp,
                env,
                emission_knot_spacing=7.07,
                log_rate_smoothness_length=ell,
                disable_progress_bar=True,
            )
            f = np.log(np.asarray(enc["place_fields"][0, env.is_track_interior_flat_]))
            curvature = lap @ (np.sqrt(bin_sizes) * f)
            roughness.append(float(curvature @ curvature))
        assert max(roughness[1:]) < ROUGHNESS_RATIO_MAX * roughness[0]

    def test_sparse_2d_open_field_held_out_ll_improves_at_default_knots(self):
        rng = np.random.default_rng(31)
        dt = 0.02
        n_time, split = 6000, 4000
        t = np.arange(n_time) * dt
        # Sparse Lissajous-like 2-D trajectory over 100x100 cm arena
        pos = np.column_stack(
            [
                50.0 + 44.0 * np.sin(0.17 * t + 0.2) * np.cos(0.043 * t),
                50.0 + 44.0 * np.cos(0.13 * t + 0.7) * np.sin(0.051 * t),
            ]
        )
        env = Environment(place_bin_size=5.0).fit_place_grid(
            pos, infer_track_interior=False
        )
        centers = rng.uniform(15.0, 85.0, size=(10, 2))
        tr_sp, te_sp = [], []
        cut = float(t[split])
        for c in centers:
            d2 = np.sum((pos - c[None, :]) ** 2, axis=1)
            rate = 18.0 * np.exp(-0.5 * d2 / (12.0**2)) + 0.2
            st = t[rng.random(n_time) < rate * dt]
            tr_sp.append(st[st < cut])
            te_sp.append(st[st >= cut])

        te_edges = time_edges_from_centers(t[split:])
        m_ridge = fit_sorted_spikes_glm_encoding_model(
            t[:split], pos[:split], tr_sp, env, disable_progress_bar=True
        )
        m_smooth = fit_sorted_spikes_glm_encoding_model(
            t[:split],
            pos[:split],
            tr_sp,
            env,
            log_rate_smoothness_length=25.0,
            disable_progress_bar=True,
        )
        ll_ridge = float(
            np.sum(
                predict_sorted_spikes_glm_log_likelihood(
                    t[split:],
                    pos[split:],
                    te_sp,
                    time_edges=te_edges,
                    is_local=True,
                    **m_ridge,
                )
            )
        )
        ll_smooth = float(
            np.sum(
                predict_sorted_spikes_glm_log_likelihood(
                    t[split:],
                    pos[split:],
                    te_sp,
                    time_edges=te_edges,
                    is_local=True,
                    **m_smooth,
                )
            )
        )
        assert ll_smooth > ll_ridge + HELD_OUT_GAIN_MIN_NATS

    def test_track_graph_and_nld_roundtrip_with_smoothness(self, tmp_path):
        from non_local_detector import SortedSpikesDecoder

        env, time, position, spike_times, place_centers = _corner_track_data(
            environment_name=""
        )
        dec = SortedSpikesDecoder(
            environments=env,
            sorted_spikes_algorithm="sorted_spikes_glm",
            sorted_spikes_algorithm_params={
                "emission_knot_spacing": 2.0,
                "log_rate_smoothness_length": 4.0,
                "disable_progress_bar": True,
            },
        ).fit(position_time=time, position=position, spike_times=spike_times)
        enc = next(iter(dec.encoding_model_.values()))
        pf = np.asarray(enc["place_fields"])
        linear_centers = dec.environments_[0].place_bin_centers_.ravel()
        assert np.all(np.isfinite(pf))
        for center, field in zip(place_centers, pf, strict=True):
            assert abs(linear_centers[np.argmax(field)] - center) < FIELD_PEAK_ERROR_CM

        path = tmp_path / "smooth_glm.nld"
        dec.save_model(path)
        reloaded = SortedSpikesDecoder.load_model(path)
        edges = dec.calculate_time_edges([float(time[0]), float(time[199])])
        r1 = dec.predict(spike_times, time_edges=edges)
        r2 = reloaded.predict(spike_times, time_edges=edges)
        np.testing.assert_allclose(
            r1.acausal_posterior.values, r2.acausal_posterior.values, **EXACT
        )


def _prepared_fit(env, positions, counts, exposure, knot_spacing, **kw):
    """The cached basis of the maps and their fitted coefficients."""
    centers = jnp.asarray(env.place_bin_centers_[env.is_track_interior_flat_])
    prepared = sorted_spikes_glm.prepare_rate_map_basis(
        env,
        env.place_bin_edges_,
        centers,
        positions,
        exposure,
        emission_knot_spacing=knot_spacing,
        **kw,
    )
    cell_counts = np.stack(
        [
            np.bincount(
                prepared.sample_cells, weights=row, minlength=prepared.n_position_cells
            )
            for row in counts
        ]
    )
    return prepared, sorted_spikes_glm.fit_prepared_rate_maps(prepared, cell_counts)


class TestSmoothnessPriorOnPreparedBasis:
    """The cached basis the EM refits use carries the smoothness prior."""

    @pytest.mark.parametrize("track", ["line", "graph"])
    def test_prepared_basis_carries_the_smoothness_penalty(
        self, track, line_env_100cm, simple_spike_data
    ):
        rng = np.random.default_rng(11)
        if track == "line":
            env = line_env_100cm
            positions = np.asarray(simple_spike_data["position"])
            exposure = np.full(len(positions), 0.002)
            knot_spacing, length = 20.0, 25.0
        else:
            env, _, position, _, _ = _corner_track_data(environment_name="g")
            positions = env.decoding_position(position)
            exposure = np.full(len(positions), 0.01)
            knot_spacing, length = 4.0, 4.0
        counts = rng.uniform(0.0, 0.2, size=(3, len(positions)))
        prepared, _ = _prepared_fit(
            env,
            positions,
            counts,
            exposure,
            knot_spacing,
            log_rate_smoothness_length=length,
        )
        expected_penalty = rate_map_prior.rate_map_penalty_matrix(
            prepared.emission_design_info,
            env,
            np.asarray(prepared.emission_predict_matrix),
            length,
            sorted_spikes_glm.GLM_LOG_RATE_PRIOR_STD,
        )
        np.testing.assert_array_equal(prepared.penalty_matrix, expected_penalty)

    def test_prepared_basis_without_smoothness_keeps_the_ridge(
        self, line_env_100cm, simple_spike_data
    ):
        positions = np.asarray(simple_spike_data["position"])
        counts = np.random.default_rng(3).uniform(0.0, 0.2, size=(2, len(positions)))
        prepared, _ = _prepared_fit(
            line_env_100cm, positions, counts, np.full(len(positions), 0.002), 20.0
        )
        assert prepared.penalty_matrix is None
        assert prepared.l2_penalty == sorted_spikes_glm.log_rate_prior_l2_penalty(
            np.asarray(prepared.emission_predict_matrix)
        )

    def test_penalty_matrix_is_checked_once_not_per_refit(
        self, line_env_100cm, simple_spike_data, monkeypatch
    ):
        """The EM's repeated refits reuse the matrix prepare_rate_map_basis
        checked, instead of re-checking it (an eigendecomposition) each time."""
        positions = np.asarray(simple_spike_data["position"])
        counts = np.random.default_rng(5).uniform(0.0, 0.2, size=(2, len(positions)))
        checks = []
        check = sorted_spikes_glm._validate_penalty_matrix

        def counted(*args, **kwargs):
            checks.append(1)
            return check(*args, **kwargs)

        monkeypatch.setattr(sorted_spikes_glm, "_validate_penalty_matrix", counted)
        env = line_env_100cm
        prepared = sorted_spikes_glm.prepare_rate_map_basis(
            env,
            env.place_bin_edges_,
            jnp.asarray(env.place_bin_centers_[env.is_track_interior_flat_]),
            positions,
            np.full(len(positions), 0.002),
            emission_knot_spacing=20.0,
            log_rate_smoothness_length=25.0,
        )
        cell_counts = np.stack(
            [
                np.bincount(
                    prepared.sample_cells,
                    weights=row,
                    minlength=prepared.n_position_cells,
                )
                for row in counts
            ]
        )
        coefficients = None
        for _ in range(3):
            coefficients = sorted_spikes_glm.fit_prepared_rate_maps(
                prepared, cell_counts, initial_coefficients=coefficients
            )
        assert len(checks) == 1

    def test_prepared_basis_refuses_both_penalties(
        self, line_env_100cm, simple_spike_data
    ):
        positions = np.asarray(simple_spike_data["position"])
        env = line_env_100cm
        with pytest.raises(ValidationError, match="cannot both be set"):
            sorted_spikes_glm.prepare_rate_map_basis(
                env,
                env.place_bin_edges_,
                jnp.asarray(env.place_bin_centers_[env.is_track_interior_flat_]),
                positions,
                np.full(len(positions), 0.002),
                emission_knot_spacing=20.0,
                l2_penalty=1.0,
                log_rate_smoothness_length=10.0,
            )

    def test_coefficient_penalty_is_the_fit_objectives_penalty(
        self, line_env_100cm, simple_spike_data
    ):
        """``coefficient_penalty`` sums each map's ``beta^T P beta``, or with no
        matrix the ridge on the non-intercept coefficients."""
        positions = np.asarray(simple_spike_data["position"])
        counts = np.random.default_rng(5).uniform(0.0, 0.2, size=(2, len(positions)))
        exposure = np.full(len(positions), 0.002)
        ridge, ridge_coef = _prepared_fit(
            line_env_100cm, positions, counts, exposure, 20.0
        )
        smooth, smooth_coef = _prepared_fit(
            line_env_100cm,
            positions,
            counts,
            exposure,
            20.0,
            log_rate_smoothness_length=25.0,
        )
        ridge_coef = np.asarray(ridge_coef, dtype=np.float64)
        smooth_coef = np.asarray(smooth_coef, dtype=np.float64)
        assert ridge.coefficient_penalty(ridge_coef) == ridge.l2_penalty * float(
            np.sum(ridge_coef[:, 1:] ** 2)
        )
        np.testing.assert_allclose(
            smooth.coefficient_penalty(smooth_coef),
            np.einsum("kp,pq,kq->", smooth_coef, smooth.penalty_matrix, smooth_coef),
            **FLOAT64_RELATIVE,
        )
        assert smooth.coefficient_penalty(smooth_coef) > 0.0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_cells", [1, 7, 40, 1000])
def test_blocks_of_the_sums_stay_within_the_byte_bound(monkeypatch, n_cells, dtype):
    """No array of a block or chunk exceeds ``_GLM_BLOCK_BYTES``, in the float64 of
    the second solve either, and the chunks of cells are as equal as they can be,
    so that less than one cell per chunk is padding."""
    n_rows, n_coefficients = 500, 6
    n_pairs = n_coefficients * (n_coefficients + 1) // 2
    limit = 16 * 1024
    monkeypatch.setattr(sorted_spikes_glm, "_GLM_BLOCK_BYTES", limit)
    design = np.zeros((n_rows, n_coefficients), dtype=dtype)
    n_bytes = design.itemsize
    with sorted_spikes_glm._float64_context():
        *_, block_rows = sorted_spikes_glm._row_blocks(
            design, np.zeros((n_cells, n_rows), dtype=dtype), np.zeros(n_rows, dtype)
        )
    assert block_rows == 1 or n_cells * n_coefficients * block_rows * n_bytes <= limit
    cells_per_chunk, hessian_rows = sorted_spikes_glm._hessian_layout(n_cells, design)
    for shape in [
        (cells_per_chunk, n_pairs),
        (hessian_rows, n_pairs),
        (cells_per_chunk, hessian_rows),
    ]:
        assert np.prod(shape) * n_bytes <= limit
    n_chunks = -(-n_cells // cells_per_chunk)
    assert 0 <= n_chunks * cells_per_chunk - n_cells < n_chunks
