"""Tests for smoothing and uncertainty of covariate-dependent transitions.

Covers the ``quantile_bs`` boundary quantiles, the periodic ``cyclic_bs``
basis, the curvature (smoothness) penalty on each spline term, REML selection
of each term's strength, and the Laplace covariance and intervals of the
fitted transition curves.
"""

import warnings

import numpy as np
import pytest
from patsy import PatsyError, dmatrix
from scipy.special import softmax

from non_local_detector._transition_estimation import (
    _fit_covariate_transition,
    _max_transition_change,
    _precision_log_pdet,
    _transition_log_prior,
    dirichlet_neg_log_likelihood,
    estimate_non_stationary_state_transition_from_responses,
)
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryCustom,
    _smoothness_matrix,
    cyclic_bs,  # noqa: F401  (used inside patsy formulas)
    predict_discrete_state_transition_intervals,
    predict_discrete_state_transitions,
    quantile_bs,  # noqa: F401  (used inside patsy formulas)
)
from tests._transition_statistics import dirichlet_gradient, dirichlet_hessian
from tests.conftest import (
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
    conditioned,
    scaled,
)

N_STATES = 3
# Curvature change between neighbouring points of a numerically differentiated
# cyclic spline, as a fraction of its largest curvature.
CURVATURE_CONTINUITY_FRACTION = 0.05
# A 30-knot cubic spline only approximates sin: its fit and its curvature
# integral.
SPLINE_APPROXIMATION_ATOL = 1e-4
SPLINE_APPROXIMATION_RTOL = 1e-3
# Log pseudo-determinant with term strengths 1e12 apart: round-off of a stiff
# term's null directions (5e-5 nats), below what REML resolves.
LOG_PDET_ATOL = 1e-3
# The per-term REML optimum against the shared-strength fit's objective: the
# optimizer's tolerance.
OPTIMUM_OBJECTIVE_SLACK = 1e-6
# Central finite differences with step 1e-5: truncation error.
FINITE_DIFFERENCE_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}
# A least-squares fit of a polynomial the design spans exactly: 0.59 of
# FLOAT64_ROUNDING.
LEAST_SQUARES_FIT_TOLERANCE = {"rtol": 1e-7, "atol": 1e-8}
# The curvature integral's and the inverse Hessian's bounds before they were
# derived from the coefficients and the condition number: the limits on the
# derived bounds, which a nearly singular Hessian would otherwise widen.
QUADRATIC_FORM_LIMIT = 1e-6
INVERSE_HESSIAN_LIMIT = 1e-8
# A warm-started refit against a cold fit: two optimizer runs from different
# starts (measured 1.0e-5 apart; keeping the start would be 1.9e-4 away).
WARM_START_ATOL = 5e-5
# The REML optimum's score against the best of a grid search.
REML_GRID_SLACK = 0.05
# Delta-method interval bounds against sampled quantiles, as a fraction of the
# widest interval: Monte Carlo error of the quantiles.
MC_INTERVAL_FRACTION = 0.1
# More data must narrow the intervals by at least this factor.
INTERVAL_NARROWING_RATIO = 0.5
# Coverage of 90% intervals over 40 simulated recordings: sampling noise.
COVERAGE_MIN = 0.84
COVERAGE_MAX = 0.97
# RMS error of transitions recovered from sampled responses.
RECOVERY_RMSE_MAX = 0.05


def _speeds(rng: np.random.Generator, n_time: int) -> np.ndarray:
    """Speed-like covariate: a block of exact zeros and a right-skewed tail."""
    speed = rng.gamma(1.5, 12.0, n_time)
    speed[rng.uniform(size=n_time) < 0.2] = 0.0
    return speed


def _true_transition(speed: np.ndarray) -> np.ndarray:
    """Smooth speed-dependent transitions, shape (n_time, n_states, n_states)."""
    x = speed / 40.0
    logits = np.zeros((speed.size, N_STATES, N_STATES))
    logits[:, 0, 0] = 4.0 + 1.5 * np.tanh(2.0 * (x - 0.5))
    logits[:, 1, 1] = 3.0 - 1.0 * x
    logits[:, 2, 2] = 2.0 + 0.5 * np.sin(np.pi * x)
    logits[:, 0, 1] = 0.5 * x
    return softmax(logits, axis=-1)


def _sampled_responses(rng: np.random.Generator, transition: np.ndarray) -> np.ndarray:
    """One categorical draw per row and time bin, shape (n_time - 1, n_states, n_states)."""
    cumulative = np.cumsum(transition[:-1], axis=-1)
    draws = rng.uniform(size=(*cumulative.shape[:2], 1))
    next_state = np.minimum((draws > cumulative).sum(axis=-1), N_STATES - 1)
    return np.eye(N_STATES)[next_state]


def _design(speed: np.ndarray, formula: str = "1 + quantile_bs(speed, n_knots=8)"):
    return dmatrix(formula, {"speed": speed}, NA_action="raise")


class TestQuantileBSplineBoundary:
    def test_upper_quantile_clips_the_tail_to_the_boundary(self):
        rng = np.random.default_rng(0)
        speed = _speeds(rng, 5_000)
        design = _design(speed, "1 + quantile_bs(speed, upper_quantile=0.99)")
        boundary = np.quantile(speed, 0.99)

        new = {"speed": np.array([boundary, boundary + 5.0, speed.max() + 50.0])}
        rows = np.asarray(
            dmatrix(design.design_info, new, NA_action="raise"), dtype=float
        )

        np.testing.assert_allclose(rows[1], rows[0], **FLOAT64_RELATIVE)
        np.testing.assert_allclose(rows[2], rows[0], **FLOAT64_RELATIVE)

    def test_interior_knots_lie_inside_the_quantile_boundaries(self):
        rng = np.random.default_rng(1)
        speed = _speeds(rng, 5_000)
        design = _design(
            speed,
            "1 + quantile_bs(speed, n_knots=6, lower_quantile=0.05, "
            "upper_quantile=0.95)",
        )
        spline = _quantile_bs_transform(design)
        lower, upper = np.quantile(speed, [0.05, 0.95])

        assert spline._lower == approx(lower, FLOAT64_ROUNDING)
        assert spline._upper == approx(upper, FLOAT64_ROUNDING)
        interior = spline._interior_knots
        assert interior.size == 6
        assert np.all((interior > lower) & (interior < upper))

    def test_default_boundaries_are_the_data_range(self):
        rng = np.random.default_rng(2)
        speed = _speeds(rng, 2_000)
        spline = _quantile_bs_transform(_design(speed, "1 + quantile_bs(speed)"))

        assert spline._lower == speed.min()
        assert spline._upper == speed.max()

    @pytest.mark.parametrize(
        "kwargs", ["lower_quantile=0.5, upper_quantile=0.5", "upper_quantile=1.5"]
    )
    def test_invalid_quantiles_raise(self, kwargs):
        speed = _speeds(np.random.default_rng(3), 500)
        # patsy re-raises the transform's ValueError as a PatsyError.
        with pytest.raises(PatsyError, match="quantile"):
            _design(speed, f"1 + quantile_bs(speed, {kwargs})")


def _quantile_bs_transform(design):
    """The fitted ``_QuantileBSpline`` of a one-``quantile_bs`` design."""
    (factor_info,) = [
        info
        for factor, info in design.design_info.factor_infos.items()
        if "quantile_bs" in factor.code
    ]
    (transform,) = factor_info.state["transforms"].values()
    return transform


class TestCurvaturePenalty:
    """``_smoothness_matrix`` is the integrated squared second derivative of
    each ``quantile_bs`` term, with the covariate rescaled to [0, 1] over the
    spline's boundaries."""

    def test_penalty_is_the_integrated_squared_second_derivative(self):
        """A cubic spline reproduces u**2 exactly, whose curvature integral
        over [0, 1] is 4; linear functions cost nothing."""
        rng = np.random.default_rng(4)
        speed = _speeds(rng, 3_000)
        design = _design(speed)
        spline = _quantile_bs_transform(design)
        grid = np.linspace(spline._lower, spline._upper, 2_001)
        grid_design = np.asarray(
            dmatrix(design.design_info, {"speed": grid}), dtype=float
        )
        u = (grid - spline._lower) / (spline._upper - spline._lower)
        (penalty,) = _smoothness_matrix(design.design_info)

        for target, expected in ((u**2, 4.0), (3.0 * u - 1.0, 0.0), (u**3, 12.0)):
            coefficients, *_ = np.linalg.lstsq(grid_design, target, rcond=None)
            np.testing.assert_allclose(
                grid_design @ coefficients, target, **LEAST_SQUARES_FIT_TOLERANCE
            )
            # A quadratic form of m coefficients sums m**2 terms.
            terms = np.abs(coefficients) @ np.abs(penalty) @ np.abs(coefficients)
            assert coefficients @ penalty @ coefficients == approx(
                expected,
                scaled(
                    len(coefficients) ** 2,
                    np.float64,
                    terms,
                    limit=QUADRATIC_FORM_LIMIT,
                ),
            )

    def test_penalty_sits_on_the_spline_columns_only(self):
        rng = np.random.default_rng(5)
        speed = _speeds(rng, 2_000)
        design = _design(speed, "1 + np.log1p(speed) + quantile_bs(speed, n_knots=4)")
        (penalty,) = _smoothness_matrix(design.design_info)
        spline_columns = design.design_info.term_name_slices[
            "quantile_bs(speed, n_knots=4)"
        ]

        assert penalty.shape == (design.shape[1],) * 2
        np.testing.assert_allclose(penalty, penalty.T, **FLOAT64_RELATIVE)
        assert np.all(np.linalg.eigvalsh(penalty) > -1e-10)
        outside = np.ones(design.shape[1], dtype=bool)
        outside[spline_columns] = False
        assert np.all(penalty[outside] == 0.0)
        assert np.all(penalty[:, outside] == 0.0)
        assert np.any(penalty[spline_columns, spline_columns] != 0.0)

    def test_formula_without_quantile_bs_has_no_penalty(self):
        speed = _speeds(np.random.default_rng(6), 200)
        design = _design(speed, "1 + speed")
        assert _smoothness_matrix(design.design_info).shape == (0, 2, 2)


PERIOD = 2.0 * np.pi
CYCLIC = f"cyclic_bs(phase, lower=0.0, upper={PERIOD!r}, n_knots=8)"


def _cyclic_design(phase: np.ndarray, term: str = CYCLIC):
    return dmatrix(f"1 + {term}", {"phase": phase}, NA_action="raise")


class TestCyclicBSpline:
    """``cyclic_bs`` is a periodic cubic B-spline over ``[lower, upper)``
    with knots at quantiles of the fitted values."""

    def test_curve_is_periodic_with_continuous_curvature(self):
        """Values outside the period wrap, and a curve and its first two
        derivatives join smoothly across ``lower`` / ``upper``."""
        rng = np.random.default_rng(30)
        design = _cyclic_design(rng.uniform(0, PERIOD, 2_000))
        coefficients = rng.normal(0.0, 1.0, design.shape[1])

        def curve(x):
            return np.asarray(dmatrix(design.design_info, {"phase": x})) @ coefficients

        x = np.linspace(0.0, PERIOD, 50, endpoint=False)
        np.testing.assert_allclose(curve(x + PERIOD), curve(x), **FLOAT64_ROUNDING)
        np.testing.assert_allclose(curve(x - PERIOD), curve(x), **FLOAT64_ROUNDING)

        step = 1e-3
        across = np.arange(-300, 301) * step  # spans the wrap at 0
        second = np.gradient(np.gradient(curve(across), step), step)[2:-2]
        assert np.max(np.abs(np.diff(second))) < CURVATURE_CONTINUITY_FRACTION * np.max(
            np.abs(second)
        )

    def test_penalty_is_the_integrated_squared_second_derivative(self):
        """sin(2 pi u) on u in [0, 1) has curvature integral (2 pi)^4 / 2;
        a constant (the intercept) costs nothing."""
        rng = np.random.default_rng(31)
        design = _cyclic_design(
            rng.uniform(0, PERIOD, 5_000),
            f"cyclic_bs(phase, lower=0.0, upper={PERIOD!r}, n_knots=30)",
        )
        grid = np.linspace(0.0, PERIOD, 4_001)
        grid_design = np.asarray(dmatrix(design.design_info, {"phase": grid}))
        (penalty,) = _smoothness_matrix(design.design_info)

        coefficients, *_ = np.linalg.lstsq(grid_design, np.sin(grid) + 2.0, rcond=None)
        np.testing.assert_allclose(
            grid_design @ coefficients,
            np.sin(grid) + 2.0,
            atol=SPLINE_APPROXIMATION_ATOL,
        )
        assert coefficients @ penalty @ coefficients == pytest.approx(
            (2 * np.pi) ** 4 / 2, rel=SPLINE_APPROXIMATION_RTOL
        )
        assert penalty[0] == approx(np.zeros(design.shape[1]), FLOAT64_ROUNDING)

    def test_columns_and_intercept_are_full_rank(self):
        design = _cyclic_design(np.random.default_rng(32).uniform(0, PERIOD, 1_000))
        assert np.linalg.matrix_rank(np.asarray(design)) == design.shape[1]

    @pytest.mark.parametrize(
        "kwargs",
        ["lower=1.0, upper=1.0", "lower=0.0, upper=6.0, n_knots=3"],
    )
    def test_invalid_arguments_raise(self, kwargs):
        phase = np.random.default_rng(33).uniform(0, 6, 500)
        with pytest.raises(PatsyError, match="cyclic_bs"):
            _cyclic_design(phase, f"cyclic_bs(phase, {kwargs})")

    def test_too_few_distinct_values_raise(self):
        with pytest.raises(ValueError, match="distinct"):
            _cyclic_design(np.repeat([0.0, 1.0, 2.0], 50))


def _two_term_problem(seed: int, n_time: int = 8_000):
    """Responses whose logits are linear in speed and wiggly in phase."""
    rng = np.random.default_rng(seed)
    speed = _speeds(rng, n_time)
    phase = rng.uniform(0, PERIOD, n_time)
    design = dmatrix(
        f"1 + quantile_bs(speed, n_knots=6) + {CYCLIC}",
        {"speed": speed, "phase": phase},
        NA_action="raise",
    )
    logits = np.zeros((n_time, N_STATES, N_STATES))
    logits[:, np.arange(N_STATES), np.arange(N_STATES)] = 2.5
    logits[:, :, 0] += (speed / 40.0)[:, None] + 1.2 * np.sin(2.0 * phase)[:, None]
    return design, _sampled_responses(rng, softmax(logits, axis=-1))


class TestPerTermSmoothness:
    @pytest.mark.parametrize("glitch", [None, 1e6, 1e9])
    def test_precision_log_pdet_counts_every_penalized_direction(self, glitch):
        """Without a ridge, log|Q|+ grows by the penalty's rank per unit of
        log strength. A glitch that stretches the spline's range leaves
        genuine eigenvalues below LAPACK's rank cutoff (1e-16 of the largest
        at 1e6); they must still count. The curvature penalty of a
        quantile_bs term leaves one direction free (the linear trend not
        absorbed by the intercept)."""
        rng = np.random.default_rng(0)
        speed = _speeds(rng, 5_000)
        if glitch is not None:
            speed[0] = glitch
        penalties = _smoothness_matrix(_design(speed).design_info)
        n_columns = int(np.count_nonzero(np.any(penalties[0] != 0.0, axis=0)))

        slope = (
            _precision_log_pdet(penalties, np.array([10.0]), 0.0)
            - _precision_log_pdet(penalties, np.array([1.0]), 0.0)
        ) / np.log(10.0)

        assert slope == approx(n_columns - 1, FLOAT64_ROUNDING)

    @pytest.mark.parametrize("ridge", [0.0, 1e-3])
    @pytest.mark.parametrize("strengths", [(1e3, 1e-3), (1e6, 1e-12), (1e-12, 1e6)])
    def test_precision_log_pdet_factors_by_term(self, strengths, ridge):
        """The terms sit on disjoint columns, so the prior precision's log
        pseudo-determinant changes with the strengths as the sum of each
        block's, however far apart they are: one term's round-off null
        directions must not stand in for another's genuine ones. Compared
        across strengths, as the LAML is: without a ridge it is known up to
        a constant."""
        design, _ = _two_term_problem(seed=34, n_time=2_000)
        penalties = _smoothness_matrix(design.design_info)
        n_coefficients = design.shape[1]

        def reference(values):
            if ridge == 0.0:
                total = 0.0
                for strength, term in zip(values, penalties, strict=True):
                    rank = np.linalg.matrix_rank(term, hermitian=True)
                    total += np.sum(
                        np.log(np.linalg.eigvalsh(2.0 * strength * term)[-rank:])
                    )
                return total
            # Every coefficient but the intercept is penalized.
            precision = 2.0 * (
                np.diag(np.r_[0.0, np.full(n_coefficients - 1, ridge)])
                + np.tensordot(values, penalties, axes=1)
            )
            sign, total = np.linalg.slogdet(precision[1:, 1:])
            assert sign == 1.0
            return total

        def ours(values):
            return _precision_log_pdet(penalties, np.asarray(values), ridge)

        # With a ridge, a stiff term's null directions are known only to the
        # round-off of its strength times its largest eigenvalue (5e-5 nats
        # against a 60-digit determinant), far below the LAML differences
        # REML resolves; without one, the summed-eigenvalue error was 8 nats.
        assert ours(strengths) - ours((1.0, 1.0)) == pytest.approx(
            reference(strengths) - reference((1.0, 1.0)), abs=LOG_PDET_ATOL
        )

    def test_each_spline_term_gets_its_own_penalty(self):
        design, _ = _two_term_problem(seed=34, n_time=2_000)
        penalties = _smoothness_matrix(design.design_info)
        slices = list(design.design_info.term_slices.values())[1:]

        assert penalties.shape == (2, design.shape[1], design.shape[1])
        for penalty, columns in zip(penalties, slices, strict=True):
            outside = np.ones(design.shape[1], dtype=bool)
            outside[columns] = False
            assert np.all(penalty[outside] == 0.0)
            assert np.all(penalty[:, outside] == 0.0)
            assert np.any(penalty[columns, columns] != 0.0)

    def test_reml_smooths_the_linear_term_more_than_the_wiggly_one(self):
        """Each row's strengths follow its own terms: a linear effect of
        speed is smoothed far more than a wiggly effect of phase, and the
        per-term strengths score at least as well as one shared strength."""
        design, response = _two_term_problem(seed=35)
        design_matrix = np.asarray(design, dtype=float)
        penalties = _smoothness_matrix(design.design_info)
        start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))

        fit = _fit_covariate_transition(
            start,
            design_matrix,
            response,
            smoothness="reml",
            smoothness_matrix=penalties,
        )

        assert fit.smoothness.shape == (N_STATES, 2)
        assert np.all(fit.smoothness[:, 0] > 10.0 * fit.smoothness[:, 1])
        for row in range(N_STATES):
            per_term = _laml(
                design_matrix[:-1],
                response[:, row],
                fit.coefficients[:, row],
                fit.smoothness[row],
                penalties,
                0.1,
            )
            for shared in fit.smoothness[row]:
                shared_fit = _fit_covariate_transition(
                    start,
                    design_matrix,
                    response,
                    smoothness=shared,
                    smoothness_matrix=penalties,
                )
                assert (
                    per_term
                    >= _laml(
                        design_matrix[:-1],
                        response[:, row],
                        shared_fit.coefficients[:, row],
                        shared,
                        penalties,
                        0.1,
                    )
                    - OPTIMUM_OBJECTIVE_SLACK
                )

    def test_fixed_smoothness_applies_to_every_term(self):
        design, response = _two_term_problem(seed=36, n_time=1_000)
        fit = _fit_covariate_transition(
            np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
            np.asarray(design, dtype=float),
            response,
            smoothness=0.3,
            smoothness_matrix=_smoothness_matrix(design.design_info),
        )
        np.testing.assert_array_equal(fit.smoothness, np.full((N_STATES, 2), 0.3))


def _row_problem(seed: int = 7, n_time: int = 6_000):
    rng = np.random.default_rng(seed)
    speed = _speeds(rng, n_time)
    design = _design(speed)
    truth = _true_transition(speed)
    response = _sampled_responses(rng, truth)
    return rng, speed, design, truth, response


@pytest.mark.parametrize("n_states", [2, 4])
def test_block_hessian_matches_automatic_differentiation(n_states):
    """The closed-form Hessian of a block's multinomial-logit loss equals
    JAX's automatic Hessian, for soft responses and nonzero pseudo-counts."""
    import jax
    import jax.numpy as jnp

    from non_local_detector._transition_estimation import _block_hessian, _block_loss
    from non_local_detector.discrete_state_transitions import _float64_jax

    rng = np.random.default_rng(3)
    n_time, n_coefficients = 500, 7
    with _float64_jax():
        design = jnp.asarray(
            np.c_[np.ones(n_time), rng.normal(size=(n_time, n_coefficients - 1))]
        )
        response = jnp.asarray(rng.dirichlet(np.ones(n_states), n_time))
        prior_per_bin = jnp.asarray(rng.uniform(0.0, 1e-3, n_states))
        coefficients = jnp.asarray(
            rng.normal(0.0, 0.5, n_coefficients * (n_states - 1))
        )
        args = (coefficients, design, response, prior_per_bin)
        np.testing.assert_allclose(
            _block_hessian(*args),
            jax.hessian(_block_loss)(*args),
            **FLOAT64_ROUNDING,
        )


class TestSmoothedRowObjective:
    def test_gradient_and_hessian_match_finite_differences(self):
        rng, _, design, _, response = _row_problem(n_time=400)
        design_matrix = np.asarray(design, dtype=float)
        penalty = _smoothness_matrix(design.design_info)
        coefficients = rng.normal(0.0, 0.3, design.shape[1] * (N_STATES - 1))
        kwargs = {
            "alpha": np.array([5.0, 1.0, 1.0]),
            "l2_penalty": 0.05,
            "smoothness": 0.7,
            "smoothness_matrix": penalty,
        }
        args = (design_matrix[:-1], response[:, 0])

        gradient = dirichlet_gradient(coefficients, *args, **kwargs)
        hessian = dirichlet_hessian(coefficients, *args, **kwargs)
        step = 1e-5
        for index in range(coefficients.size):
            shift = np.zeros_like(coefficients)
            shift[index] = step
            loss_up = dirichlet_neg_log_likelihood(
                coefficients + shift, *args, **kwargs
            )
            loss_down = dirichlet_neg_log_likelihood(
                coefficients - shift, *args, **kwargs
            )
            assert gradient[index] == pytest.approx(
                (loss_up - loss_down) / (2 * step),
                rel=FINITE_DIFFERENCE_TOLERANCE["rtol"],
                abs=FINITE_DIFFERENCE_TOLERANCE["atol"],
            )
            np.testing.assert_allclose(
                hessian[index],
                (
                    dirichlet_gradient(coefficients + shift, *args, **kwargs)
                    - dirichlet_gradient(coefficients - shift, *args, **kwargs)
                )
                / (2 * step),
                **FINITE_DIFFERENCE_TOLERANCE,
            )

    def test_converged_start_is_kept_without_optimizing(self, monkeypatch):
        """A fit started at its own optimum returns the start without running
        the optimizer (REML and EM start most fits next to their optimum)."""
        from non_local_detector import _transition_estimation

        _, _, design, _, response = _row_problem(n_time=2_000)
        design_matrix = np.asarray(design, dtype=float)
        kwargs = {
            "transition_regularization": 0.1,
            "smoothness": 2.0,
            "smoothness_matrix": _smoothness_matrix(design.design_info),
        }
        start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
        fit = _fit_covariate_transition(start, design_matrix, response, **kwargs)

        def unexpected_minimize(*args, **kwargs):
            pytest.fail("The optimizer ran from a converged start")

        monkeypatch.setattr(_transition_estimation, "minimize", unexpected_minimize)
        refit = _fit_covariate_transition(
            fit.coefficients, design_matrix, response, **kwargs
        )
        np.testing.assert_array_equal(refit.coefficients, fit.coefficients)

    def test_rarely_occupied_row_is_refit_after_a_small_change(self):
        """A row with little expected weight can be near its new optimum in
        loss (Newton decrement under 1e-6 nats) while its probabilities still
        have 1e-4 to move: a warm refit, as in EM, must still make that move."""
        _, speed, design, _, response = _row_problem(seed=7, n_time=6_000)
        design_matrix = np.asarray(design, dtype=float)
        kwargs = {
            "transition_regularization": 0.1,
            "smoothness": 1.0,
            "smoothness_matrix": _smoothness_matrix(design.design_info),
            "compute_covariance": False,
        }
        start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
        response = np.asarray(response, dtype=float).copy()
        response[:, 2] *= 1e-3  # 6 expected transitions out of state 2
        before = _fit_covariate_transition(start, design_matrix, response, **kwargs)
        fast = speed[:-1] > np.quantile(speed, 0.8)
        moved = 1e-3 * response[fast, 2, 2]
        response[fast, 2, 2] -= moved
        response[fast, 2, 0] += moved

        cold = _fit_covariate_transition(start, design_matrix, response, **kwargs)
        warm = _fit_covariate_transition(
            before.coefficients, design_matrix, response, **kwargs
        )

        np.testing.assert_allclose(
            warm.transition, cold.transition, atol=WARM_START_ATOL
        )

    def test_smoothness_adds_its_quadratic_form_per_logit(self):
        rng, _, design, _, response = _row_problem(n_time=300)
        design_matrix = np.asarray(design, dtype=float)
        (penalty,) = _smoothness_matrix(design.design_info)
        coefficients = rng.normal(0.0, 0.3, (design.shape[1], N_STATES - 1))
        args = (coefficients.ravel(), design_matrix[:-1], response[:, 0])

        unsmoothed = dirichlet_neg_log_likelihood(*args, l2_penalty=0.0)
        smoothed = dirichlet_neg_log_likelihood(
            *args, l2_penalty=0.0, smoothness=2.5, smoothness_matrix=penalty
        )

        # Compare at the losses' magnitude, not their difference's.
        assert smoothed == approx(
            unsmoothed + 2.5 * np.trace(coefficients.T @ penalty @ coefficients),
            FLOAT64_ROUNDING,
        )


def _laml(design_matrix, response, coefficients, smoothness, penalty, l2_penalty):
    """Laplace approximate marginal likelihood of one row, up to a constant.

    ``-L(beta) + 0.5 log|Q|_+ - 0.5 log|A|`` with ``L`` the penalized loss,
    ``Q`` the prior precision (twice the penalty) and ``A`` the loss Hessian.
    ``penalty`` is one term's matrix or a stack of them, and ``smoothness``
    one strength or one per term.
    """
    kwargs = {
        "l2_penalty": l2_penalty,
        "smoothness": smoothness,
        "smoothness_matrix": penalty,
    }
    flat = coefficients.ravel()
    loss = dirichlet_neg_log_likelihood(flat, design_matrix, response, **kwargs)
    hessian = dirichlet_hessian(flat, design_matrix, response, **kwargs)
    n_coefficients = design_matrix.shape[1]
    penalties = np.reshape(penalty, (-1, n_coefficients, n_coefficients))
    strengths = np.broadcast_to(smoothness, (penalties.shape[0],))
    # The pseudo-determinant over the penalized directions, whose number the
    # strength does not change, for each of the N_STATES - 1 logits: every
    # coefficient but the intercept with an L2 penalty, else each curvature
    # penalty's range. The terms sit on disjoint columns, so without a ridge
    # it is a sum over terms.
    if l2_penalty > 0:
        ridge = np.diag(np.r_[0.0, np.full(n_coefficients - 1, l2_penalty)])
        precision = 2.0 * (ridge + np.tensordot(strengths, penalties, axes=1))
        log_pdet = np.linalg.slogdet(precision[1:, 1:])[1]
    else:
        log_pdet = sum(
            np.sum(
                np.log(
                    np.linalg.eigvalsh(2.0 * strength * term)[
                        -np.linalg.matrix_rank(term, hermitian=True) :
                    ]
                )
            )
            for strength, term in zip(strengths, penalties, strict=True)
        )
    log_pdet *= N_STATES - 1
    # The reference evaluates strengths where the Hessian is singular.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        log_det = np.linalg.slogdet(hessian)[1]
    return -loss + 0.5 * log_pdet - 0.5 * log_det


def _assert_reml_matches_the_grid_best(design, response, ridge: float) -> None:
    """Each row's REML strength scores (nearly) as well as the best strength
    on a dense grid of the Laplace approximate marginal likelihood, over
    REML's search range (above it the LAML is numerical noise)."""
    design_matrix = np.asarray(design, dtype=float)
    penalty = _smoothness_matrix(design.design_info)
    start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
    common = {"transition_regularization": ridge, "smoothness_matrix": penalty}

    fit = _fit_covariate_transition(
        start, design_matrix, response, smoothness="reml", **common
    )
    grid = np.logspace(-12, 6, 37)
    grid_fits = [
        _fit_covariate_transition(
            start, design_matrix, response, smoothness=value, **common
        )
        for value in grid
    ]

    def score(row, smoothness, coefficients):
        return _laml(
            design_matrix[:-1],
            response[:, row],
            coefficients[:, row],
            smoothness,
            penalty,
            ridge,
        )

    for row in range(N_STATES):
        grid_scores = [
            score(row, value, grid_fit.coefficients)
            for value, grid_fit in zip(grid, grid_fits, strict=True)
        ]
        reml_score = score(row, fit.smoothness[row], fit.coefficients)
        assert reml_score >= max(grid_scores) - REML_GRID_SLACK, (
            f"row {row}: REML strength {fit.smoothness[row, 0]:.3g} scores "
            f"{reml_score:.3f}, grid best {max(grid_scores):.3f} at "
            f"{grid[int(np.argmax(grid_scores))]:.3g}"
        )


class TestRemlSmoothness:
    @pytest.mark.parametrize(
        ("n_time", "ridge"),
        # Short with the default ridge has a LAML with two local maxima.
        [(6_000, 1e-3), (1_500, 0.1)],
    )
    def test_reml_maximizes_the_laplace_marginal_likelihood(self, n_time, ridge):
        """The REML strength scores (nearly) as well as the best strength on
        a dense grid of the Laplace approximate marginal likelihood."""
        _, _, design, _, response = _row_problem(seed=8, n_time=n_time)
        _assert_reml_matches_the_grid_best(design, response, ridge)

    @pytest.mark.parametrize(
        ("glitch", "ridge"),
        # Without the L2 penalty the LAML counts the curvature penalty's own
        # rank, whose smallest genuine eigenvalues are 1e-12 of the largest
        # here (the null direction's are round-off, 1e-23).
        [(1_500.0, 0.1), (20_000.0, 0.0)],
    )
    def test_reml_searches_below_its_grid_when_glitches_stretch_the_spline(
        self, glitch, ridge
    ):
        """Tracking glitches far above the data stretch the spline's range,
        so the data fill a sliver of it and even the grid's weakest strength
        over-smooths them. REML follows the LAML below its grid."""
        rng = np.random.default_rng(8)
        speed = _speeds(rng, 6_000)
        speed[rng.choice(speed.size, 5, replace=False)] = glitch
        design = _design(speed)
        response = _sampled_responses(rng, _true_transition(np.minimum(speed, 200.0)))
        _assert_reml_matches_the_grid_best(design, response, ridge)

    def test_reml_smooths_a_linear_truth_more_than_a_wiggly_one(self):
        rng = np.random.default_rng(9)
        speed = _speeds(rng, 8_000)
        design = _design(speed)
        x = speed / 40.0
        linear = np.zeros((speed.size, N_STATES, N_STATES))
        linear[:, :, 0] = (1.0 - x)[:, None]
        wiggly = np.zeros_like(linear)
        wiggly[:, :, 0] = (1.5 * np.sin(3.0 * np.pi * np.clip(x, 0, 2)))[:, None]
        fits = [
            _fit_covariate_transition(
                np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
                np.asarray(design, dtype=float),
                _sampled_responses(rng, softmax(logits, axis=-1)),
                transition_regularization=1e-3,
                smoothness="reml",
                smoothness_matrix=_smoothness_matrix(design.design_info),
            )
            for logits in (linear, wiggly)
        ]

        assert np.all(fits[0].smoothness > 10.0 * fits[1].smoothness)

    def test_reml_reduces_curve_error_against_no_smoothing(self):
        """Over seeds, REML smoothing recovers the true curves better than
        the unsmoothed fit of the same basis."""
        errors = {"none": [], "reml": []}
        for seed in range(4):
            _, _speed, design, truth, response = _row_problem(seed=20 + seed)
            for name, smoothness in (("none", 0.0), ("reml", "reml")):
                fit = _fit_covariate_transition(
                    np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
                    np.asarray(design, dtype=float),
                    response,
                    transition_regularization=1e-3,
                    smoothness=smoothness,
                    smoothness_matrix=_smoothness_matrix(design.design_info),
                )
                errors[name].append(
                    np.sqrt(np.mean((fit.transition[:-1] - truth[:-1]) ** 2))
                )

        assert np.mean(errors["reml"]) < np.mean(errors["none"])

    def test_frozen_rows_keep_their_smoothness_and_get_zero_covariance(self):
        _, _, design, _, response = _row_problem(n_time=1_000)
        start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
        frozen = np.array([False, True, False])

        fit = _fit_covariate_transition(
            start,
            np.asarray(design, dtype=float),
            response,
            smoothness="reml",
            smoothness_matrix=_smoothness_matrix(design.design_info),
            initial_smoothness=np.array([1.0, 3.0, 1.0]),
            frozen_rows=frozen,
        )

        assert fit.smoothness[1] == 3.0
        np.testing.assert_array_equal(fit.coefficients[:, 1], start[:, 1])
        np.testing.assert_array_equal(fit.covariance[1], 0.0)

    def test_reml_without_a_spline_term_raises(self):
        speed = _speeds(np.random.default_rng(10), 200)
        design = _design(speed, "1 + speed")
        with pytest.raises(ValueError, match="quantile_bs"):
            _fit_covariate_transition(
                np.zeros((2, N_STATES, N_STATES - 1)),
                np.asarray(design, dtype=float),
                np.zeros((199, N_STATES, N_STATES)),
                smoothness="reml",
                smoothness_matrix=_smoothness_matrix(design.design_info),
            )

    def test_public_estimator_accepts_smoothness(self):
        _, _, design, _, response = _row_problem(n_time=800)
        start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
        penalty = _smoothness_matrix(design.design_info)

        coefficients, transition = (
            estimate_non_stationary_state_transition_from_responses(
                start,
                np.asarray(design, dtype=float),
                response,
                smoothness=0.5,
                smoothness_matrix=penalty,
            )
        )
        fit = _fit_covariate_transition(
            start,
            np.asarray(design, dtype=float),
            response,
            smoothness=0.5,
            smoothness_matrix=penalty,
        )

        np.testing.assert_allclose(coefficients, fit.coefficients, **FLOAT64_ROUNDING)
        np.testing.assert_allclose(transition, fit.transition, **FLOAT64_ROUNDING)


class TestLaplaceIntervals:
    def test_covariance_is_the_inverse_penalized_hessian(self):
        _, _, design, _, response = _row_problem(n_time=2_000)
        design_matrix = np.asarray(design, dtype=float)
        penalty = _smoothness_matrix(design.design_info)
        fit = _fit_covariate_transition(
            np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
            design_matrix,
            response,
            transition_regularization=0.1,
            smoothness=2.0,
            smoothness_matrix=penalty,
        )

        for row in range(N_STATES):
            hessian = dirichlet_hessian(
                fit.coefficients[:, row].ravel(),
                design_matrix[:-1],
                response[:, row],
                l2_penalty=0.1,
                smoothness=2.0,
                smoothness_matrix=penalty,
            )
            np.testing.assert_allclose(
                fit.covariance[row] @ hessian,
                np.eye(hessian.shape[0]),
                **conditioned(
                    np.linalg.cond(hessian),
                    np.float64,
                    scale=1.0,
                    limit=INVERSE_HESSIAN_LIMIT,
                ),
            )

    def test_delta_method_matches_sampled_coefficients(self):
        """The logit-scale delta-method interval of each probability matches
        quantiles of probabilities pushed through from sampled coefficients."""
        rng, _, design, _, response = _row_problem(n_time=3_000)
        fit = _fit_covariate_transition(
            np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
            np.asarray(design, dtype=float),
            response,
            transition_regularization=0.1,
            smoothness="reml",
            smoothness_matrix=_smoothness_matrix(design.design_info),
        )
        new = {"speed": np.linspace(0.0, 60.0, 7)}
        lower, upper = predict_discrete_state_transition_intervals(
            design, fit.coefficients, fit.covariance, new, coverage=0.9
        )

        new_design = np.asarray(dmatrix(design.design_info, new), dtype=float)
        n_samples = 20_000
        samples = np.stack(
            [
                rng.multivariate_normal(
                    fit.coefficients[:, row].ravel(), fit.covariance[row], n_samples
                ).reshape(n_samples, design.shape[1], N_STATES - 1)
                for row in range(N_STATES)
            ],
            axis=2,
        )
        logits = np.einsum("tc,scrk->strk", new_design, samples)
        sampled = softmax(
            np.concatenate((logits, np.zeros((*logits.shape[:-1], 1))), axis=-1),
            axis=-1,
        )
        sampled_lower, sampled_upper = np.quantile(sampled, [0.05, 0.95], axis=0)
        width = sampled_upper - sampled_lower

        np.testing.assert_allclose(
            lower, sampled_lower, atol=MC_INTERVAL_FRACTION * width.max()
        )
        np.testing.assert_allclose(
            upper, sampled_upper, atol=MC_INTERVAL_FRACTION * width.max()
        )

    def test_intervals_bracket_the_estimate_and_narrow_with_data(self):
        widths = []
        for n_time in (2_000, 20_000):
            _, _, design, _, response = _row_problem(seed=11, n_time=n_time)
            fit = _fit_covariate_transition(
                np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
                np.asarray(design, dtype=float),
                response,
                transition_regularization=0.1,
                smoothness=1.0,
                smoothness_matrix=_smoothness_matrix(design.design_info),
            )
            new = {"speed": np.linspace(0.0, 50.0, 11)}
            estimate = predict_discrete_state_transitions(design, fit.coefficients, new)
            lower, upper = predict_discrete_state_transition_intervals(
                design, fit.coefficients, fit.covariance, new
            )
            assert np.all((lower > 0.0) & (upper < 1.0))
            assert np.all((lower <= estimate) & (estimate <= upper))
            widths.append(np.mean(upper - lower))

        assert widths[1] < INTERVAL_NARROWING_RATIO * widths[0]

    @pytest.mark.slow
    def test_intervals_cover_the_true_curve(self):
        """Averaged over the speed range and repeated recordings, 90%
        intervals contain the true transition probability about 90% of the
        time (Bayesian intervals have this across-the-curve coverage)."""
        covered = []
        new = {"speed": np.linspace(1.0, 50.0, 25)}
        for seed in range(40):
            _, _, design, _, response = _row_problem(seed=100 + seed, n_time=4_000)
            fit = _fit_covariate_transition(
                np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
                np.asarray(design, dtype=float),
                response,
                transition_regularization=1e-3,
                smoothness="reml",
                smoothness_matrix=_smoothness_matrix(design.design_info),
            )
            lower, upper = predict_discrete_state_transition_intervals(
                design, fit.coefficients, fit.covariance, new, coverage=0.9
            )
            truth = _true_transition(new["speed"])
            covered.append((lower <= truth) & (truth <= upper))

        # Measured 0.878 with REML and 0.897 without smoothing.
        assert COVERAGE_MIN <= np.mean(covered) <= COVERAGE_MAX


class TestTransitionLogPriorSmoothness:
    def test_log_prior_includes_the_smoothness_penalty(self):
        """The EM objective's covariate log prior is minus the M-step loss
        with no expected transitions, smoothness included."""
        rng, _, design, _, _ = _row_problem(n_time=500)
        design_matrix = np.asarray(design, dtype=float)
        penalty = _smoothness_matrix(design.design_info)
        coefficients = rng.normal(0.0, 0.3, (design.shape[1], N_STATES, N_STATES - 1))
        smoothness = np.array([0.5, 2.0, 7.0])
        stickiness = np.array([10.0, 0.0, 3.0])
        no_counts = np.zeros((design.shape[0] - 1, N_STATES, N_STATES))

        log_prior = _transition_log_prior(
            no_counts,
            None,
            coefficients,
            design_matrix,
            1.0,
            stickiness,
            0.05,
            smoothness=smoothness,
            smoothness_matrix=penalty,
        )
        alpha = 1.0 + np.diag(stickiness)
        expected = -sum(
            dirichlet_neg_log_likelihood(
                coefficients[:, row].ravel(),
                design_matrix[:-1],
                no_counts[:, row],
                alpha=alpha[row],
                l2_penalty=0.05,
                smoothness=smoothness[row],
                smoothness_matrix=penalty,
            )
            for row in range(N_STATES)
        )

        assert log_prior == approx(expected, FLOAT64_ROUNDING)


class TestTransitionTypeSmoothness:
    @pytest.mark.parametrize("smoothness", [-1.0, "gcv"])
    def test_invalid_smoothness_raises(self, smoothness):
        with pytest.raises(ValueError, match="smoothness"):
            DiscreteNonStationaryCustom(
                values=np.full((N_STATES, N_STATES), 1.0 / N_STATES),
                smoothness=smoothness,
            )

    def test_smoothness_without_quantile_bs_raises_at_construction_of_design(self):
        model = DiscreteNonStationaryCustom(
            values=np.full((N_STATES, N_STATES), 1.0 / N_STATES),
            formula="1 + speed",
            smoothness="reml",
        )
        with pytest.raises(ValueError, match="quantile_bs"):
            model.make_state_transition({"speed": np.linspace(0, 10, 50)})

    @pytest.mark.parametrize("smoothness", ["reml", 0.5])
    def test_smoothness_without_an_intercept_raises(self, smoothness):
        model = DiscreteNonStationaryCustom(
            values=np.full((N_STATES, N_STATES), 1.0 / N_STATES),
            formula="0 + quantile_bs(speed)",
            smoothness=smoothness,
        )
        with pytest.raises(ValueError, match="intercept"):
            model.make_state_transition({"speed": np.linspace(0, 10, 50)})

    def test_no_intercept_is_allowed_without_smoothness(self):
        model = DiscreteNonStationaryCustom(
            values=np.full((N_STATES, N_STATES), 1.0 / N_STATES),
            formula="0 + quantile_bs(speed)",
        )
        model.make_state_transition({"speed": np.linspace(0, 10, 50)})


class TestSplineEdgeCases:
    @pytest.mark.parametrize(
        ("formula", "column"),
        [
            ("1 + quantile_bs(x)", "x"),
            (f"1 + cyclic_bs(x, lower=0.0, upper={PERIOD!r})", "x"),
        ],
    )
    def test_missing_covariates_follow_the_na_action(self, formula, column):
        """NaN covariates do not reach knot placement: patsy's NA_action
        decides, so "raise" names the missing values and "drop" fits the
        rest."""
        x = np.random.default_rng(37).uniform(0.0, 6.0, 500)
        x[[10, 200]] = np.nan
        with pytest.raises(PatsyError, match="missing"):
            dmatrix(formula, {column: x}, NA_action="raise")
        dropped = dmatrix(formula, {column: x}, NA_action="drop")
        assert dropped.shape[0] == 498
        assert np.all(np.isfinite(np.asarray(dropped)))

    def test_linear_cyclic_spline_has_no_curvature_penalty(self):
        design = _cyclic_design(
            np.random.default_rng(38).uniform(0, PERIOD, 500),
            f"cyclic_bs(phase, lower=0.0, upper={PERIOD!r}, degree=1)",
        )
        (penalty,) = _smoothness_matrix(design.design_info)
        assert not np.any(penalty)

    def test_reml_row_without_transitions_keeps_the_strongest_smoothing(self):
        """A row with no expected transitions has a singular Hessian and no
        Laplace approximation: REML keeps the strongest smoothing, quietly,
        and the other rows are fit as usual."""
        _, _, design, _, response = _row_problem(n_time=1_500)
        response = response.copy()
        response[:, 1] = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            fit = _fit_covariate_transition(
                np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
                np.asarray(design, dtype=float),
                response,
                smoothness="reml",
                smoothness_matrix=_smoothness_matrix(design.design_info),
            )
        assert fit.smoothness[1] == approx([1e6], FLOAT64_ROUNDING)
        assert np.all(fit.smoothness[[0, 2]] < 1e6)
        assert np.all(np.isfinite(fit.transition))


def test_a_row_without_transitions_has_no_intervals():
    """A row never visited, with a flat prior, has an unidentified intercept:
    its intervals are unavailable (NaN), not zero-width."""
    _, _, design, _, response = _row_problem(n_time=1_500)
    response = response.copy()
    response[:, 1] = 0.0
    fit = _fit_covariate_transition(
        np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
        np.asarray(design, dtype=float),
        response,
        smoothness="reml",
        smoothness_matrix=_smoothness_matrix(design.design_info),
    )
    lower, upper = predict_discrete_state_transition_intervals(
        design,
        fit.coefficients,
        fit.covariance,
        {"speed": np.array([0.0, 20.0, 60.0])},
    )

    assert np.all(np.isnan(fit.covariance[1]))
    assert np.all(np.isnan(lower[:, 1]) & np.isnan(upper[:, 1]))
    assert np.all(upper[:, [0, 2]] - lower[:, [0, 2]] > 0.0)


def test_a_single_bin_recording_has_no_intervals():
    """With one time bin there are no transitions: no row is identified, so
    every fitted row's covariance is NaN, not zero (false certainty)."""
    _, _, design, _, response = _row_problem(n_time=1_500)
    fit = _fit_covariate_transition(
        np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
        np.asarray(design, dtype=float)[:1],
        response[:0],
    )

    assert np.all(np.isnan(fit.covariance))


def test_a_worse_reml_fit_keeps_the_previous_coefficients_and_warns(
    monkeypatch, caplog
):
    """If the REML search's fit has a higher loss than the row's start, the
    M-step keeps the start and says so, as the fixed-strength path does."""
    from non_local_detector import _transition_estimation as module

    def worse_reml_row(coefficients, *args):
        return coefficients + 5.0, np.ones(1)

    monkeypatch.setattr(module, "_reml_row", worse_reml_row)
    _, _, design, _, response = _row_problem(n_time=1_500)
    start = np.zeros((design.shape[1], N_STATES, N_STATES - 1))
    with caplog.at_level("WARNING"):
        fit = _fit_covariate_transition(
            start,
            np.asarray(design, dtype=float),
            response,
            smoothness="reml",
            smoothness_matrix=_smoothness_matrix(design.design_info),
        )

    np.testing.assert_array_equal(fit.coefficients, start)
    kept = [r for r in caplog.records if "Keeping previous coefficients" in r.message]
    assert len(kept) == N_STATES


def test_max_transition_change_matches_the_full_transitions():
    rng, _, design, _, _ = _row_problem(n_time=3_000)
    old = rng.normal(0.0, 0.5, (design.shape[1], N_STATES, N_STATES - 1))
    new = old + rng.normal(0.0, 0.05, old.shape)
    old_transitions = _transitions_on_design(np.asarray(design), old)
    new_transitions = _transitions_on_design(np.asarray(design), new)

    assert _max_transition_change(np.asarray(design), old, new) == approx(
        np.max(np.abs(new_transitions - old_transitions)), FLOAT64_ROUNDING
    )


def _transitions_on_design(design_matrix, coefficients):
    """Covariate transitions from a design matrix, shape (n_time, n_states, n_states)."""
    logits = np.einsum("tc,crk->trk", design_matrix, coefficients)
    logits = np.concatenate((logits, np.zeros((*logits.shape[:-1], 1))), axis=-1)
    return softmax(logits, axis=-1)


def test_a_failing_newton_optimizer_falls_back_to_gradient_steps(monkeypatch):
    """If trust-exact raises (as scipy 1.12's can on a badly conditioned
    Hessian), the row is refit with L-BFGS-B instead of failing the M-step."""
    from non_local_detector import _transition_estimation as module

    real_minimize = module.minimize
    methods = []

    def flaky_minimize(*args, **kwargs):
        methods.append(kwargs["method"])
        if kwargs["method"] == "trust-exact":
            msg = "array must not contain infs or NaNs"
            raise ValueError(msg)
        return real_minimize(*args, **kwargs)

    monkeypatch.setattr(module, "minimize", flaky_minimize)
    _, _, design, truth, response = _row_problem(n_time=2_000)
    fit = _fit_covariate_transition(
        np.zeros((design.shape[1], N_STATES, N_STATES - 1)),
        np.asarray(design, dtype=float),
        response,
        smoothness=1.0,
        smoothness_matrix=_smoothness_matrix(design.design_info),
    )

    assert methods == ["trust-exact", "L-BFGS-B"] * N_STATES
    assert np.sqrt(np.mean((fit.transition - truth) ** 2)) < RECOVERY_RMSE_MAX
