"""Reference-value tests for HMM conditioning and normalization in ``core``.

Every value assertion here compares against an *independent* float64
calculation (NumPy/SciPy log-sum-exp, explicit enumeration of state paths, or a
closed-form derivative); the few metamorphic tests (permutation, common
offset, constant-covariate expansion) check invariances between calls rather
than values and are labelled as such. Two historical defects motivate the
one-step cases:

1. ``_normalize`` added a fixed ``1e-15`` to the normalizer, so a positive
   total mass far below that epsilon produced a posterior summing to
   ``mass / 1e-15`` ≪ 1 (about ``1e-5`` for the case below).
2. ``_condition_on`` shifted the log-likelihoods by their global maximum, which
   may sit on a zero-prior state; the reachable states then underflowed and a
   possible observation was reported as impossible (prior returned, ``-inf``
   evidence).
"""

import itertools
import logging

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector import core as core_module
from non_local_detector.core import (
    _condition_on,
    _normalize,
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    filter,
    filter_covariate_dependent,
    most_likely_sequence,
    most_likely_sequence_covariate_dependent,
    row_slice_aware,
    smoother,
    smoother_covariate_dependent,
    viterbi,
    viterbi_covariate_dependent,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    approx,
    conditioned,
    precision_mode,
    tolerance,
)

# Float32 prior Hessian at a zero prior against its closed form: 1.1e-5 at
# magnitudes up to 30 (0.35 of FLOAT32_ROUNDING here). Main's bound.
HESSIAN_FLOAT32_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}

# (prior, log-likelihood) pairs reproducing the two historical defects.
CASE_SMALL_NORMALIZER = ([1e-20, 1.0], [0.0, -100.0])
CASE_UNREACHABLE_MAXIMUM = ([0.5, 0.5, 0.0], [-1000.0, -1001.0, 0.0])
# The best-likelihood state has the smallest normal float32 prior. Without the
# log-joint shift, the competing state's weight flushes to zero and the
# posterior collapses to [1, 0]; the reference is [0.909, 0.091].
CASE_TINY_PRIOR = ([1e-37, 1.0], [0.0, -87.5])
# exp(-log Z) with log Z = -85.1 rounded to float32 (3.3e-6 absolute) is off by
# 3.3e-6 relative: the exponent's rounding, amplified by its magnitude.
EXP_OF_LARGE_EXPONENT_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}
ONE_STEP_CASES = {
    "small_normalizer": CASE_SMALL_NORMALIZER,
    "unreachable_maximum": CASE_UNREACHABLE_MAXIMUM,
    "tiny_prior": CASE_TINY_PRIOR,
}


def _exponent_bound(prior: np.ndarray, ll: np.ndarray) -> dict[str, float]:
    """The rounding bound of a posterior ``exp(log joint - log Z)``.

    The update subtracts the largest reachable log likelihood, then adds the
    log prior. Rounding values of magnitude m in that exponent is off by about
    m * eps relative after exp, whose relative condition number is its
    argument.
    """
    reachable = prior > 0
    shifted = ll[reachable] - ll[reachable].max()
    log_joint = np.log(prior[reachable].astype(np.float64)) + shifted
    log_z = np.logaddexp.reduce(log_joint)
    magnitude = max(float(np.abs(log_joint).max()), abs(float(log_z)))
    return conditioned(magnitude, np.float32)


def _as_f32(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def bayes_reference(prior, log_likelihood) -> tuple[np.ndarray, float]:
    """Posterior and log evidence of one Bayes update, in float64 log space.

    Parameters
    ----------
    prior : array-like, shape (n_states,)
    log_likelihood : array-like, shape (n_states,)

    Returns
    -------
    posterior : np.ndarray, shape (n_states,)
    log_evidence : float
    """
    with np.errstate(divide="ignore"):
        log_joint = np.log(np.asarray(prior, dtype=np.float64)) + np.asarray(
            log_likelihood, dtype=np.float64
        )
    log_evidence = logsumexp(log_joint)
    return np.exp(log_joint - log_evidence), float(log_evidence)


def prior_gradient_reference(prior, log_likelihood) -> np.ndarray:
    """``d log_evidence / d prior_i = exp(log_likelihood_i) / Z`` in float64.

    Parameters
    ----------
    prior : array-like, shape (n_states,)
    log_likelihood : array-like, shape (n_states,)

    Returns
    -------
    gradient : np.ndarray, shape (n_states,)
    """
    _, log_evidence = bayes_reference(prior, log_likelihood)
    # The reference overflows to inf on purpose for an unreachable state whose
    # likelihood dwarfs the reachable ones; callers mask those entries.
    with np.errstate(over="ignore"):
        return np.exp(np.asarray(log_likelihood, dtype=np.float64) - log_evidence)


def enumerate_reference(
    initial: np.ndarray, transitions: np.ndarray, log_likelihoods: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Exact HMM marginals by enumerating every state path in float64 log space.

    Parameters
    ----------
    initial : np.ndarray, shape (n_states,)
    transitions : np.ndarray, shape (n_time, n_states, n_states) or (n_states, n_states)
        ``transitions[t]`` moves ``s_t -> s_{t+1}``; the last entry is unused,
        matching the indexing convention of ``core.filter``. A single matrix
        is applied at every step.
    log_likelihoods : np.ndarray, shape (n_time, n_states)

    Returns
    -------
    dict with keys ``filtered``, ``predicted``, ``smoothed`` (each
    ``(n_time, n_states)``) and ``log_evidence`` (float).
    """
    initial = np.asarray(initial, dtype=np.float64)
    transitions = np.asarray(transitions, dtype=np.float64)
    log_likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
    n_time, n_states = log_likelihoods.shape
    if transitions.ndim == 2:
        transitions = np.broadcast_to(transitions, (n_time, n_states, n_states))
    with np.errstate(divide="ignore"):
        log_initial = np.log(initial)
        log_transitions = np.log(transitions)

    # log weight of every prefix path s_0..s_t, with and without the final
    # observation term, for each t.
    filtered = np.zeros((n_time, n_states))
    predicted = np.zeros((n_time, n_states))
    smoothed = np.zeros((n_time, n_states))
    log_evidence = None
    for t in range(n_time):
        paths = list(itertools.product(range(n_states), repeat=t + 1))
        log_w_predict = np.empty(len(paths))
        log_w_filter = np.empty(len(paths))
        for i, path in enumerate(paths):
            log_w = log_initial[path[0]]
            for k in range(1, t + 1):
                log_w += log_transitions[k - 1, path[k - 1], path[k]]
            log_w += log_likelihoods[np.arange(t), path[:-1]].sum()
            log_w_predict[i] = log_w
            log_w_filter[i] = log_w + log_likelihoods[t, path[-1]]
        last = np.array([path[-1] for path in paths])
        for s in range(n_states):
            sel = last == s
            predicted[t, s] = logsumexp(log_w_predict[sel]) - logsumexp(log_w_predict)
            filtered[t, s] = logsumexp(log_w_filter[sel]) - logsumexp(log_w_filter)
        if t == n_time - 1:
            log_evidence = float(logsumexp(log_w_filter))
            path_arr = np.array(paths)
            for tt in range(n_time):
                for s in range(n_states):
                    sel = path_arr[:, tt] == s
                    smoothed[tt, s] = logsumexp(log_w_filter[sel]) - log_evidence
    return {
        "filtered": np.exp(filtered),
        "predicted": np.exp(predicted),
        "smoothed": np.exp(smoothed),
        "log_evidence": log_evidence,
    }


def enumerate_most_likely_path(
    initial: np.ndarray, transitions: np.ndarray, log_likelihoods: np.ndarray
) -> tuple[np.ndarray, float]:
    """Most likely state path by scoring every path in float64 log space.

    Parameters
    ----------
    initial : np.ndarray, shape (n_states,)
    transitions : np.ndarray, shape (n_time, n_states, n_states) or (n_states, n_states)
        Same convention as :func:`enumerate_reference`.
    log_likelihoods : np.ndarray, shape (n_time, n_states)

    Returns
    -------
    path : np.ndarray, shape (n_time,)
    margin : float
        Log-score gap between the best and second-best path, so a caller can
        check that the optimum is unique.
    """
    initial = np.asarray(initial, dtype=np.float64)
    transitions = np.asarray(transitions, dtype=np.float64)
    log_likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
    n_time, n_states = log_likelihoods.shape
    if transitions.ndim == 2:
        transitions = np.broadcast_to(transitions, (n_time, n_states, n_states))
    with np.errstate(divide="ignore"):
        log_initial = np.log(initial)
        log_transitions = np.log(transitions)

    paths = np.array(list(itertools.product(range(n_states), repeat=n_time)))
    steps = np.arange(n_time)
    scores = (
        log_initial[paths[:, 0]]
        + log_likelihoods[steps, paths].sum(axis=1)
        + log_transitions[steps[:-1], paths[:, :-1], paths[:, 1:]].sum(axis=1)
    )
    order = np.argsort(scores)[::-1]
    return paths[order[0]], float(scores[order[0]] - scores[order[1]])


def _tiny_model(seed: int = 0, n_time: int = 5, n_states: int = 3):
    """Random tiny HMM with well-conditioned rows; float64 NumPy arrays.

    Returns ``(initial, transitions, log_likelihoods)`` with ``transitions`` of
    shape ``(n_time, n_states, n_states)``; the stationary tests use
    ``transitions[0]``.
    """
    rng = np.random.default_rng(seed)
    initial = rng.dirichlet(np.ones(n_states))
    transitions = rng.dirichlet(np.ones(n_states), size=(n_time, n_states))
    log_likelihoods = rng.standard_normal((n_time, n_states)) * 2.0
    return initial, transitions, log_likelihoods


def _covariate_model(
    seed: int = 1, n_time: int = 5, n_discrete: int = 2, n_bins: int = 2
):
    """Tiny covariate-dependent model: (discrete, continuous, state_ind) pieces.

    Returns the pieces plus the equivalent expanded ``(n_time, K, K)`` joint
    transition used by the enumeration reference, where ``K = n_discrete * n_bins``.
    """
    rng = np.random.default_rng(seed)
    n_state_bins = n_discrete * n_bins
    state_ind = np.repeat(np.arange(n_discrete), n_bins)
    discrete = rng.dirichlet(np.ones(n_discrete), size=(n_time, n_discrete))
    # One row-stochastic (n_bins, n_bins) block per (from, to) discrete pair.
    continuous = np.block(
        [
            [rng.dirichlet(np.ones(n_bins), size=n_bins) for _ in range(n_discrete)]
            for _ in range(n_discrete)
        ]
    )
    initial = rng.dirichlet(np.ones(n_state_bins))
    log_likelihoods = rng.standard_normal((n_time, n_state_bins)) * 2.0
    expanded = np.stack(
        [continuous * discrete[t][np.ix_(state_ind, state_ind)] for t in range(n_time)]
    )
    return initial, discrete, continuous, state_ind, log_likelihoods, expanded


class TestNormalizeSmallMass:
    """``_normalize`` must divide by the true sum, not ``sum + eps``."""

    def test_small_positive_sum_normalizes_to_one(self):
        # Total mass 4e-20 is far below the old 1e-15 epsilon.
        u = jnp.asarray(_as_f32([1e-20, 3e-20]))

        normalized, const = _normalize(u)

        np.testing.assert_allclose(
            np.asarray(normalized), [0.25, 0.75], **FLOAT32_ROUNDING
        )
        assert float(normalized.sum()) == approx(1.0, FLOAT32_ROUNDING)
        assert float(const) == approx(4e-20, FLOAT32_RELATIVE)

    def test_zero_input_keeps_zero_contract(self):
        u = jnp.zeros(4)

        normalized, const = _normalize(u)

        assert float(const) == 0.0
        assert np.all(np.asarray(normalized) == 0.0)

    def test_nan_input_stays_visible(self):
        u = jnp.asarray([0.5, jnp.nan])

        normalized, const = _normalize(u)

        assert jnp.isnan(const)
        assert jnp.any(jnp.isnan(normalized))


class TestConditionOnReference:
    """One-step conditioning reproduces the float64 reference."""

    @pytest.mark.parametrize("case", ONE_STEP_CASES, ids=list(ONE_STEP_CASES))
    def test_direct_conditioning_matches_reference(self, case):
        prior, ll = map(_as_f32, ONE_STEP_CASES[case])
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))

        np.testing.assert_allclose(
            np.asarray(posterior), expected_posterior, **FLOAT32_ROUNDING
        )
        assert float(np.asarray(posterior).sum()) == approx(1.0, FLOAT32_ROUNDING)
        assert float(log_norm) == approx(expected_evidence, FLOAT32_ROUNDING)

    @pytest.mark.parametrize("case", ONE_STEP_CASES, ids=list(ONE_STEP_CASES))
    def test_filter_matches_reference_without_false_warning(self, case, caplog):
        prior, ll = map(_as_f32, ONE_STEP_CASES[case])
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            (evidence, _), (posterior, _) = filter(
                jnp.asarray(prior),
                jnp.eye(len(prior), dtype=prior.dtype),
                jnp.asarray(ll[None, :]),
            )

        np.testing.assert_allclose(
            np.asarray(posterior)[0], expected_posterior, **_exponent_bound(prior, ll)
        )
        assert float(evidence) == approx(expected_evidence, FLOAT32_ROUNDING)
        assert not caplog.records, [r.getMessage() for r in caplog.records]

    @pytest.mark.parametrize("case", ONE_STEP_CASES, ids=list(ONE_STEP_CASES))
    def test_filter_covariate_dependent_matches_reference(self, case, caplog):
        prior, ll = map(_as_f32, ONE_STEP_CASES[case])
        n_states = len(prior)
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            (evidence, _), (posterior, _) = filter_covariate_dependent(
                jnp.asarray(prior),
                jnp.eye(n_states, dtype=prior.dtype)[None],
                jnp.eye(n_states, dtype=prior.dtype),
                jnp.arange(n_states),
                jnp.asarray(ll[None, :]),
            )

        np.testing.assert_allclose(
            np.asarray(posterior)[0], expected_posterior, **_exponent_bound(prior, ll)
        )
        assert float(evidence) == approx(expected_evidence, FLOAT32_ROUNDING)
        assert not caplog.records, [r.getMessage() for r in caplog.records]


class TestConditionOnInvariants:
    """Structural properties that hold for any correct Bayes update."""

    @pytest.mark.parametrize("case", ONE_STEP_CASES, ids=list(ONE_STEP_CASES))
    def test_permuting_states_permutes_posterior(self, case):
        prior, ll = map(_as_f32, ONE_STEP_CASES[case])
        perm = np.arange(len(prior))[::-1]

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))
        posterior_perm, log_norm_perm = _condition_on(
            jnp.asarray(prior[perm]), jnp.asarray(ll[perm])
        )

        np.testing.assert_allclose(
            np.asarray(posterior_perm),
            np.asarray(posterior)[perm],
            **FLOAT32_ROUNDING,
        )
        assert float(log_norm_perm) == approx(float(log_norm), FLOAT32_ROUNDING)

    @pytest.mark.parametrize("case", ONE_STEP_CASES, ids=list(ONE_STEP_CASES))
    def test_common_offset_shifts_evidence_only(self, case):
        prior, ll = map(_as_f32, ONE_STEP_CASES[case])
        offset = np.float32(37.5)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))
        posterior_shift, log_norm_shift = _condition_on(
            jnp.asarray(prior), jnp.asarray(ll + offset)
        )

        np.testing.assert_allclose(
            np.asarray(posterior_shift), np.asarray(posterior), **FLOAT32_ROUNDING
        )
        # The evidences are of order 1e3: compare at their magnitude, not
        # their difference's.
        assert float(log_norm_shift) == approx(
            float(log_norm) + float(offset), FLOAT32_ROUNDING
        )

    def test_extreme_finite_likelihoods_do_not_overflow(self):
        """``ll - ll_shift`` can overflow to ``+inf`` on an unreachable state.

        Finite inputs must still give the finite reference answer (the
        overflow is an artifact of the shift, not invalid input).
        """
        prior, ll = _as_f32([1.0, 0.0]), _as_f32([-3e38, 3e38])
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))

        np.testing.assert_allclose(
            np.asarray(posterior), expected_posterior, **FLOAT32_ROUNDING
        )
        assert float(log_norm) == approx(expected_evidence, FLOAT32_ROUNDING)

    @pytest.mark.parametrize("unreachable_ll", [0.0, 500.0, -3000.0, 3e38, -3e38])
    def test_unreachable_state_likelihood_has_no_effect(self, unreachable_ll):
        prior, ll = map(_as_f32, CASE_UNREACHABLE_MAXIMUM)
        ll_variant = ll.copy()
        ll_variant[2] = unreachable_ll
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll_variant))

        np.testing.assert_allclose(
            np.asarray(posterior), expected_posterior, **FLOAT32_ROUNDING
        )
        assert float(np.asarray(posterior)[2]) == 0.0
        assert float(log_norm) == approx(expected_evidence, FLOAT32_ROUNDING)


class TestGenuineImpossibilityAndNaN:
    """Zero support keeps the prior fallback; NaN stays visible everywhere."""

    @pytest.mark.parametrize(
        ("prior", "ll"),
        [
            ([0.3, 0.7], [-np.inf, -np.inf]),  # all impossible
            ([1.0, 0.0], [-np.inf, 0.0]),  # disjoint support
        ],
        ids=["all_inf", "disjoint_support"],
    )
    def test_zero_support_returns_prior_and_neg_inf(self, prior, ll):
        prior, ll = _as_f32(prior), _as_f32(ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))

        np.testing.assert_array_equal(np.asarray(posterior), prior)
        assert jnp.isneginf(log_norm)

    @pytest.mark.parametrize(
        ("prior", "ll"),
        [
            ([0.4, 0.6], [-0.5, np.nan]),  # NaN on a reachable state
            ([1.0, 0.0], [-0.5, np.nan]),  # NaN on a zero-prior state
            ([0.5, 0.5], [-np.inf, np.nan]),  # -inf and NaN mixed
            # NaN on the zero-prior state while every reachable state is -inf:
            # the reachable normalizer is 0, so the NaN must not be hidden by
            # the zero-support fallback.
            ([1.0, 0.0], [-np.inf, np.nan]),
            # NaN in the prior itself is routed through the "unreachable"
            # branch (NaN > 0 is False) and must still surface.
            ([np.nan, 1.0], [0.0, 0.0]),
            ([np.nan, 1.0], [-np.inf, 0.0]),
        ],
        ids=[
            "nan_reachable",
            "nan_zero_prior",
            "inf_and_nan",
            "nan_zero_prior_zero_norm",
            "nan_prior",
            "nan_prior_with_inf_ll",
        ],
    )
    def test_nan_propagates(self, prior, ll):
        prior, ll = _as_f32(prior), _as_f32(ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))

        assert jnp.any(jnp.isnan(posterior))
        assert jnp.isnan(log_norm)


class TestPositiveInfiniteLikelihood:
    """A ``+inf`` log-likelihood is invalid input and must stay visible."""

    @pytest.mark.parametrize(
        ("prior", "ll"),
        [
            ([0.5, 0.5], [np.inf, -1.0]),  # +inf on a reachable state
            ([1.0, 0.0], [-1.0, np.inf]),  # +inf on a zero-prior state
            (
                [1.0, 0.0],
                [-np.inf, np.inf],
            ),  # +inf on a zero-prior state, reachable -inf
        ],
        ids=["reachable", "zero_prior", "zero_prior_zero_norm"],
    )
    def test_posinf_is_not_laundered_into_a_finite_posterior(self, prior, ll):
        prior, ll = _as_f32(prior), _as_f32(ll)

        posterior, log_norm = _condition_on(jnp.asarray(prior), jnp.asarray(ll))

        assert not jnp.all(jnp.isfinite(posterior)), posterior
        assert not jnp.isfinite(log_norm)


class TestConditionOnGradients:
    """Gradients through the Bayes update match the closed forms.

    For ``log_norm = log sum_k p_k exp(ll_k)``: ``d log_norm / d ll_i =
    posterior_i``, and ``d posterior_i / d ll_k = posterior_i (delta_ik -
    posterior_k)``. The stabilizing shifts must not distort these — in
    particular at exact ties, where a clip or ``max`` splits its gradient.
    """

    @pytest.mark.parametrize(
        ("prior", "ll"),
        [
            ([0.2, 0.8], [0.0, 0.0]),  # tied likelihoods
            ([0.3, 0.7], [-1.0, -2.0]),
            ([0.5, 0.5, 0.0], [-1000.0, -1001.0, 0.0]),  # unreachable maximum
        ],
        ids=["tied", "distinct", "unreachable_maximum"],
    )
    def test_gradients_match_closed_form(self, prior, ll):
        prior, ll = _as_f32(prior), _as_f32(ll)
        posterior, _ = bayes_reference(prior, ll)

        evidence_grad = jax.grad(lambda x: _condition_on(jnp.asarray(prior), x)[1])(
            jnp.asarray(ll)
        )
        posterior_jac = jax.jacobian(lambda x: _condition_on(jnp.asarray(prior), x)[0])(
            jnp.asarray(ll)
        )

        np.testing.assert_allclose(
            np.asarray(evidence_grad), posterior, **FLOAT32_ROUNDING
        )
        expected_jac = np.diag(posterior) - np.outer(posterior, posterior)
        np.testing.assert_allclose(
            np.asarray(posterior_jac), expected_jac, **FLOAT32_ROUNDING
        )

    @pytest.mark.parametrize(
        ("prior", "ll"),
        [
            ([0.3, 0.7], [-1.0, -2.0]),
            ([1.0, 0.0], [0.0, -2.0]),  # zero-prior state: d log Z / d p_1 = e^-2 / Z
            ([0.5, 0.5, 0.0], [-1000.0, -1001.0, 0.0]),  # unreachable maximum
            # The primal's shifted exponent on state 2 is 89.2 (exp overflows
            # float32), but the normalized derivative exp(ll_2 - log Z) = e^88.5
            # = 2.7e38 fits and must not be saturated.
            ([0.5, 0.5, 0.0], [-88.5, -88.5, 0.0]),
            CASE_TINY_PRIOR,
        ],
        ids=[
            "distinct",
            "zero_prior",
            "unreachable_maximum",
            "representable_after_norm",
            "tiny_prior",
        ],
    )
    def test_evidence_gradient_wrt_prior_matches_closed_form(self, prior, ll):
        """``d log_norm / d p_i = exp(ll_i) / Z`` — also at ``p_i == 0``.

        Gradients with respect to the transition matrix flow through the
        predicted probabilities, so this must hold at zero entries too.
        """
        prior, ll = _as_f32(prior), _as_f32(ll)
        expected = prior_gradient_reference(prior, ll)

        prior_grad = np.asarray(
            jax.grad(lambda p: _condition_on(p, jnp.asarray(ll))[1])(jnp.asarray(prior))
        )

        # A derivative that overflows the dtype (an unreachable state whose
        # likelihood dwarfs the reachable ones) is saturated to a finite value
        # rather than becoming inf/NaN; only representable entries are compared.
        representable = expected < np.finfo(np.float32).max
        np.testing.assert_allclose(
            prior_grad[representable],
            expected[representable],
            **EXP_OF_LARGE_EXPONENT_TOLERANCE,
        )
        assert np.all(np.isfinite(prior_grad[~representable]))
        assert np.all(prior_grad[~representable] > 0)

    def test_transition_gradient_through_zero_predicted_probability(self):
        """``d evidence / d T[0, 1]`` where ``T[0, 1] == 0`` equals the closed form.

        With ``init = [1, 0]`` and identity ``T``, the second step's predicted
        distribution is ``[1, 0]``; nudging ``T[0, 1]`` moves mass onto state 1,
        so ``d log Z_2 / d T[0, 1] = exp(ll_2[1]) / Z_2 = exp(ll_2[1] - ll_2[0])``.
        """
        init = jnp.asarray([1.0, 0.0])
        transition = jnp.eye(2)
        ll = jnp.asarray([[0.0, 0.0], [0.0, -2.0]])

        # The public ``filter`` runs host-side diagnostics that need a concrete
        # evidence value, so differentiate the jitted core directly.
        grad = jax.grad(lambda t: core_module._filter_jit(init, t, ll)[0][0])(
            transition
        )

        assert float(grad[0, 1]) == approx(float(np.exp(-2.0)), FLOAT32_ROUNDING)

    @pytest.mark.parametrize("offset", [0.0, 10000.0, -10000.0, -1000000.0])
    def test_joint_jvp_matches_reference(self, offset):
        """Perturb priors and likelihoods together, including zero prior mass."""
        prior = _as_f32([0.2, 0.8, 0.0])
        ll = _as_f32([0.0, -1.0, 1.0]) + np.float32(offset)
        prior_dot = _as_f32([-0.3, 0.1, 0.2])
        ll_dot = _as_f32([0.7, -0.4, 0.3])
        posterior, _ = bayes_reference(prior, ll)
        ratio = prior_gradient_reference(prior, ll)
        weighted_dot = ratio * prior_dot + posterior * ll_dot
        expected_evidence_dot = weighted_dot.sum()
        expected_posterior_dot = weighted_dot - posterior * expected_evidence_dot

        _, (posterior_dot, evidence_dot) = jax.jit(
            lambda p, likelihood, dp, dl: jax.jvp(
                _condition_on, (p, likelihood), (dp, dl)
            )
        )(*(jnp.asarray(x) for x in (prior, ll, prior_dot, ll_dot)))

        np.testing.assert_allclose(
            np.asarray(posterior_dot), expected_posterior_dot, **FLOAT32_ROUNDING
        )
        assert float(evidence_dot) == approx(expected_evidence_dot, FLOAT32_ROUNDING)

    def test_batched_prior_gradient_with_large_likelihood_offsets(self):
        """Center likelihoods before calculating derivatives in float32."""
        prior = _as_f32([0.2, 0.8, 0.0])
        likelihoods = (
            _as_f32([0.0, -1.0, 1.0]) + _as_f32([0.0, 10000.0, -10000.0])[:, None]
        )
        expected = [prior_gradient_reference(prior, ll) for ll in likelihoods]

        gradient = jax.grad(lambda p, ll: _condition_on(p, ll)[1])
        actual = jax.jit(jax.vmap(gradient, in_axes=(None, 0)))(
            jnp.asarray(prior), jnp.asarray(likelihoods)
        )

        np.testing.assert_allclose(
            np.asarray(actual), np.asarray(expected), **FLOAT32_ROUNDING
        )

    @pytest.mark.parametrize("offset", [0.0, 10000.0, -1000000.0])
    def test_second_derivatives_at_zero_prior_match_closed_form(self, offset):
        """Differentiating the derivative rule preserves prior/likelihood terms."""
        prior = _as_f32([0.2, 0.8, 0.0])
        ll = _as_f32([0.0, -1.0, 1.0]) + np.float32(offset)
        posterior, _ = bayes_reference(prior, ll)
        ratio = prior_gradient_reference(prior, ll)
        gradient = jax.grad(
            lambda p, likelihood: _condition_on(p, likelihood)[1], argnums=0
        )

        prior_hessian, mixed_hessian = jax.jit(jax.jacfwd(gradient, argnums=(0, 1)))(
            jnp.asarray(prior), jnp.asarray(ll)
        )

        np.testing.assert_allclose(
            np.asarray(prior_hessian),
            -np.outer(ratio, ratio),
            **HESSIAN_FLOAT32_TOLERANCE,
        )
        np.testing.assert_allclose(
            np.asarray(mixed_hessian),
            np.diag(ratio) - np.outer(ratio, posterior),
            **FLOAT32_ROUNDING,
        )

    def test_mixed_second_derivative_at_the_saturation_boundary(self):
        """A derivative exactly at the saturation threshold is not clipped.

        With ``prior = [1, 0]`` and ``ll = [0, max_exponent]``, the normalized
        derivative of the zero-prior state is ``exp(max_exponent)`` — the
        largest representable value, sitting exactly on the threshold. The
        mixed second derivative ``d²logZ / (dp_1 dll_1) = r_1 (1 - q_1)`` must
        equal it; a tie-splitting clip (``jnp.minimum``) halves it.
        """
        finfo = jnp.finfo(jnp.float32)
        max_exponent = float(jnp.nextafter(jnp.log(finfo.max), jnp.float32(0.0)))
        prior = jnp.asarray([1.0, 0.0], dtype=jnp.float32)
        ll = jnp.asarray([0.0, max_exponent], dtype=jnp.float32)
        expected = np.exp(np.float64(max_exponent))
        assert np.isfinite(np.float32(expected))

        mixed_hessian = jax.jacfwd(
            jax.grad(lambda p, likelihood: _condition_on(p, likelihood)[1], argnums=0),
            argnums=1,
        )(prior, ll)

        assert float(mixed_hessian[1, 1]) == approx(expected, FLOAT32_ROUNDING)

    @pytest.mark.parametrize("ll", [[-np.inf, -np.inf], [-np.inf, 0.0]])
    def test_zero_support_fallback_has_identity_prior_derivative(self, ll):
        """Both differentiation directions follow the selected prior fallback."""
        prior = jnp.asarray([1.0, 0.0])
        ll = jnp.asarray(ll)

        def posterior_func(p):
            return _condition_on(p, ll)[0]

        for differentiate in (jax.jacfwd, jax.jacrev):
            actual = jax.jit(differentiate(posterior_func))(prior)
            np.testing.assert_array_equal(np.asarray(actual), np.eye(2))

        evidence_grad = jax.jit(jax.grad(lambda p: _condition_on(p, ll)[1]))(prior)
        np.testing.assert_array_equal(np.asarray(evidence_grad), np.zeros(2))

    def test_prior_gradient_with_integer_likelihoods(self):
        """Nondifferentiable likelihood inputs contribute a zero tangent."""
        prior = jnp.asarray([0.3, 0.7])
        ll = jnp.asarray([0, -2], dtype=jnp.int32)
        expected = prior_gradient_reference(np.asarray(prior), np.asarray(ll))

        actual = jax.jit(jax.grad(lambda p: _condition_on(p, ll)[1]))(prior)

        np.testing.assert_allclose(np.asarray(actual), expected, **FLOAT32_ROUNDING)


class TestMultiStepEnumerationReference:
    """Filtered/predicted/smoothed marginals and evidence vs path enumeration."""

    def test_stationary_filter_and_smoother(self):
        initial, transitions, ll = _tiny_model()
        ref = enumerate_reference(initial, transitions[0], ll)

        (evidence, predicted_next), (filtered, predicted) = filter(
            jnp.asarray(initial), jnp.asarray(transitions[0]), jnp.asarray(ll)
        )
        smoothed = smoother(
            jnp.asarray(transitions[0]),
            filtered,
            predicted_probs=predicted,
            predicted_probs_next=predicted_next,
        )

        np.testing.assert_allclose(
            np.asarray(filtered), ref["filtered"], **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            np.asarray(predicted), ref["predicted"], **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            np.asarray(smoothed), ref["smoothed"], **FLOAT32_ROUNDING
        )
        assert float(evidence) == approx(ref["log_evidence"], FLOAT32_ROUNDING)

    def test_reverse_mode_evidence_gradient_equals_smoothed_marginals(self):
        """``d log Z / d ll[t, s] == p(s_t = s | y_{1:T})`` through ``lax.scan``.

        Reverse-mode differentiation of the whole filter transposes the
        custom derivative rule at every step; the smoothed marginals from path
        enumeration are the independent reference.
        """
        initial, transitions, ll = _tiny_model()
        ref = enumerate_reference(initial, transitions[0], ll)

        grad = jax.grad(
            lambda log_likes: core_module._filter_jit(
                jnp.asarray(initial), jnp.asarray(transitions[0]), log_likes
            )[0][0]
        )(jnp.asarray(ll, dtype=jnp.float32))

        np.testing.assert_allclose(
            np.asarray(grad), ref["smoothed"], **FLOAT32_ROUNDING
        )

    def test_covariate_dependent_filter_and_smoother(self):
        initial, discrete, continuous, state_ind, ll, expanded = _covariate_model()
        ref = enumerate_reference(initial, expanded, ll)

        (evidence, predicted_next), (filtered, predicted) = filter_covariate_dependent(
            jnp.asarray(initial),
            jnp.asarray(discrete),
            jnp.asarray(continuous),
            jnp.asarray(state_ind),
            jnp.asarray(ll),
        )
        smoothed = smoother_covariate_dependent(
            jnp.asarray(discrete),
            jnp.asarray(continuous),
            jnp.asarray(state_ind),
            filtered,
            predicted_probs=predicted,
            predicted_probs_next=predicted_next,
        )

        np.testing.assert_allclose(
            np.asarray(filtered), ref["filtered"], **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            np.asarray(predicted), ref["predicted"], **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            np.asarray(smoothed), ref["smoothed"], **FLOAT32_ROUNDING
        )
        assert float(evidence) == approx(ref["log_evidence"], FLOAT32_ROUNDING)

    def test_constant_covariate_matches_stationary_expanded(self):
        initial, discrete, continuous, state_ind, ll, expanded = _covariate_model()
        discrete_const = np.broadcast_to(discrete[0], discrete.shape).copy()
        expanded_const = expanded[0]

        (ev_cov, _), (filt_cov, pred_cov) = filter_covariate_dependent(
            jnp.asarray(initial),
            jnp.asarray(discrete_const),
            jnp.asarray(continuous),
            jnp.asarray(state_ind),
            jnp.asarray(ll),
        )
        (ev_stat, _), (filt_stat, pred_stat) = filter(
            jnp.asarray(initial), jnp.asarray(expanded_const), jnp.asarray(ll)
        )

        np.testing.assert_allclose(
            np.asarray(filt_cov), np.asarray(filt_stat), **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            np.asarray(pred_cov), np.asarray(pred_stat), **FLOAT32_ROUNDING
        )
        assert float(ev_cov) == approx(float(ev_stat), FLOAT32_ROUNDING)

    @pytest.mark.parametrize("path", ["stationary", "covariate"])
    @pytest.mark.parametrize("n_chunks", [1, 3, 5])
    @pytest.mark.parametrize("cache_log_likelihoods", [True, False])
    def test_chunked_drivers_match_enumeration(
        self, path, n_chunks, cache_log_likelihoods
    ):
        # Missing rows carry no evidence (log-likelihood 0). The callback
        # returns rows by global index, keeping this independent of the
        # spike-binning code, and zeroes the rows the driver marks missing
        # itself, so a mis-sliced per-chunk mask changes the result.
        n_time = 5
        is_missing = np.zeros(n_time, dtype=bool)
        # Rows 1-2 straddle the first boundary of the three-chunk split.
        is_missing[[1, 2]] = True

        if path == "stationary":
            initial, transitions, ll = _tiny_model(n_time=n_time)
            state_ind = np.arange(ll.shape[1])
            expanded = transitions[0]
        else:
            initial, discrete, continuous, state_ind, ll, expanded = _covariate_model(
                n_time=n_time
            )
        ll_without_missing = ll.copy()
        ll_without_missing[is_missing] = 0.0
        ref = enumerate_reference(initial, expanded, ll_without_missing)

        @row_slice_aware
        def log_likelihood_func(*, time_edges, is_missing=None, row_slice=None):
            assert len(time_edges) == len(ll) + 1
            rows = ll[row_slice or slice(None)].copy()
            assert is_missing is not None
            assert len(is_missing) == len(rows)
            rows[is_missing] = 0.0
            return rows

        common = {
            "time_edges": np.arange(n_time + 1.0),
            "state_ind": state_ind,
            "initial_distribution": initial,
            "log_likelihood_func": log_likelihood_func,
            "log_likelihood_args": (),
            "is_missing": is_missing,
            "n_chunks": n_chunks,
            "log_likelihoods": None,
            "cache_log_likelihoods": cache_log_likelihoods,
        }
        if path == "stationary":
            result = chunked_filter_smoother(transition_matrix=transitions[0], **common)
        else:
            result = chunked_filter_smoother_covariate_dependent(
                discrete_transition_matrix=discrete,
                continuous_transition_matrix=continuous,
                **common,
            )
        acausal, _, marginal, _, _, _, causal, predictive, *_ = result

        np.testing.assert_allclose(acausal, ref["smoothed"], **FLOAT32_ROUNDING)
        np.testing.assert_allclose(causal, ref["filtered"], **FLOAT32_ROUNDING)
        np.testing.assert_allclose(predictive, ref["predicted"], **FLOAT32_ROUNDING)
        assert marginal == approx(ref["log_evidence"], FLOAT32_ROUNDING)

    def test_chunked_driver_on_a_single_row_matches_enumeration(self):
        initial, transitions, ll = _tiny_model(n_time=1)
        ref = enumerate_reference(initial, transitions[0], ll)

        acausal, _, marginal, _, _, _, causal, predictive, *_ = chunked_filter_smoother(
            time_edges=np.arange(2.0),
            state_ind=np.arange(ll.shape[1]),
            initial_distribution=initial,
            transition_matrix=transitions[0],
            log_likelihood_func=None,
            log_likelihood_args=(),
            n_chunks=1,
            log_likelihoods=ll,
        )

        np.testing.assert_allclose(acausal, ref["smoothed"], **FLOAT32_ROUNDING)
        np.testing.assert_allclose(causal, ref["filtered"], **FLOAT32_ROUNDING)
        np.testing.assert_allclose(predictive, ref["predicted"], **FLOAT32_ROUNDING)
        assert marginal == approx(ref["log_evidence"], FLOAT32_ROUNDING)


class TestViterbiEnumerationReference:
    """Viterbi paths equal the best path found by scoring every path."""

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_stationary_viterbi_matches_enumeration(self, seed):
        initial, transitions, ll = _tiny_model(seed=seed)
        expected, margin = enumerate_most_likely_path(initial, transitions[0], ll)
        assert margin > 1e-3  # the optimum is unique

        path = viterbi(
            jnp.asarray(initial), jnp.asarray(transitions[0]), jnp.asarray(ll)
        )
        driver_path, _ = most_likely_sequence(
            time_edges=np.arange(len(ll) + 1),
            initial_distribution=initial,
            transition_matrix=transitions[0],
            log_likelihood_func=None,
            log_likelihood_args=(),
            log_likelihoods=ll,
        )

        np.testing.assert_array_equal(np.asarray(path), expected)
        np.testing.assert_array_equal(driver_path, expected)

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_covariate_viterbi_matches_enumeration(self, seed):
        initial, discrete, continuous, state_ind, ll, expanded = _covariate_model(
            seed=seed
        )
        expected, margin = enumerate_most_likely_path(initial, expanded, ll)
        assert margin > 1e-3  # the optimum is unique

        path = viterbi_covariate_dependent(
            jnp.asarray(initial),
            jnp.asarray(discrete),
            jnp.asarray(continuous),
            jnp.asarray(state_ind),
            jnp.asarray(ll),
        )
        driver_path, _ = most_likely_sequence_covariate_dependent(
            time_edges=np.arange(len(ll) + 1),
            state_ind=state_ind,
            initial_distribution=initial,
            discrete_transition_matrix=discrete,
            continuous_transition_matrix=continuous,
            log_likelihood_func=None,
            log_likelihood_args=(),
            log_likelihoods=ll,
        )

        np.testing.assert_array_equal(np.asarray(path), expected)
        np.testing.assert_array_equal(driver_path, expected)

    @pytest.mark.parametrize("path", ["stationary", "covariate"])
    def test_driver_with_a_missing_row_matches_enumeration(self, path):
        """A missing row carries no evidence: the driver path equals the
        enumerated best path with that row set to 0, whatever the row held."""
        if path == "stationary":
            initial, transitions, ll = _tiny_model(seed=1)
            expanded = transitions[0]
        else:
            initial, discrete, continuous, state_ind, ll, expanded = _covariate_model(
                seed=1
            )
        missing_row = 2
        is_missing = np.zeros(len(ll), dtype=bool)
        is_missing[missing_row] = True
        ll[missing_row] = 0.0
        expected, margin = enumerate_most_likely_path(initial, expanded, ll)
        assert margin > 1e-3  # the optimum is unique
        # The row the driver must ignore: a NaN, and a finite entry that moves
        # the best path off its zero-evidence state if the row were used.
        other_state = (expected[missing_row] + 1) % ll.shape[1]
        ll[missing_row, expected[missing_row]] = -30.0
        ll[missing_row, other_state] = np.nan
        if_used, _ = enumerate_most_likely_path(
            initial, expanded, np.nan_to_num(ll, nan=0.0)
        )
        assert if_used[missing_row] != expected[missing_row]

        common = {
            "time_edges": np.arange(len(ll) + 1),
            "initial_distribution": initial,
            "log_likelihood_func": None,
            "log_likelihood_args": (),
            "log_likelihoods": ll,
            "is_missing": is_missing,
        }
        if path == "stationary":
            driver_path, _ = most_likely_sequence(transition_matrix=expanded, **common)
        else:
            driver_path, _ = most_likely_sequence_covariate_dependent(
                state_ind=state_ind,
                discrete_transition_matrix=discrete,
                continuous_transition_matrix=continuous,
                **common,
            )

        np.testing.assert_array_equal(driver_path, expected)

    @pytest.mark.parametrize("path", ["stationary", "covariate"])
    def test_all_impossible_row_matches_enumeration_without_its_evidence(
        self, path, caplog
    ):
        """Every path scores ``-inf`` through an all-(-inf) row, so the row is
        treated as uninformative: the path equals the enumerated best path
        with that row set to 0, rather than state 0 before it."""
        if path == "stationary":
            initial, transitions, ll = _tiny_model(seed=2)
            expanded = transitions[0]
        else:
            initial, discrete, continuous, state_ind, ll, expanded = _covariate_model(
                seed=2
            )
        impossible_row = 3
        ll[impossible_row] = 0.0
        expected, margin = enumerate_most_likely_path(initial, expanded, ll)
        assert margin > 1e-3  # the optimum is unique
        assert np.any(expected[:impossible_row] != 0)
        ll[impossible_row] = -np.inf

        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            if path == "stationary":
                decoded = viterbi(
                    jnp.asarray(initial), jnp.asarray(expanded), jnp.asarray(ll)
                )
            else:
                decoded = viterbi_covariate_dependent(
                    jnp.asarray(initial),
                    jnp.asarray(discrete),
                    jnp.asarray(continuous),
                    jnp.asarray(state_ind),
                    jnp.asarray(ll),
                )

        np.testing.assert_array_equal(np.asarray(decoded), expected)
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            f"1/{len(ll)} time step(s)" in m and "uninformative" in m for m in messages
        ), messages

    @pytest.mark.parametrize("path", ["stationary", "covariate"])
    def test_unsatisfiable_rows_match_enumeration_without_their_evidence(
        self, path, caplog
    ):
        """Four states in a line, one step at most per row; rows 0-2 allow
        only state 3 and rows 3-5 only state 0. No path explains both, and
        reaching 0 by row 3 needs rows 1 and 2 free: the path equals the
        enumerated best path with those two rows set to 0."""
        states = np.arange(4)
        transition = np.exp(-0.5 * (states[:, None] - states[None, :]) ** 2.0)
        transition[np.abs(states[:, None] - states[None, :]) > 1] = 0.0
        transition /= transition.sum(axis=1, keepdims=True)
        initial = np.full(4, 0.25)
        ll = np.full((6, 4), -np.inf)
        ll[:3, 3] = 0.0
        ll[3:, 0] = 0.0
        without_evidence = ll.copy()
        without_evidence[1:3] = 0.0
        expected, margin = enumerate_most_likely_path(
            initial, transition, without_evidence
        )
        assert margin > 1e-3  # the optimum is unique
        np.testing.assert_array_equal(expected, [3, 2, 1, 0, 0, 0])

        with caplog.at_level(logging.WARNING, logger=core_module.logger.name):
            if path == "stationary":
                decoded = viterbi(
                    jnp.asarray(initial), jnp.asarray(transition), jnp.asarray(ll)
                )
            else:
                decoded = viterbi_covariate_dependent(
                    jnp.asarray(initial),
                    jnp.ones((6, 1, 1)),
                    jnp.asarray(transition),
                    jnp.zeros(4, dtype=int),
                    jnp.asarray(ll),
                )

        np.testing.assert_array_equal(np.asarray(decoded), expected)
        messages = [r.getMessage() for r in caplog.records]
        assert any(
            "2/6 time step(s)" in m and "uninformative" in m for m in messages
        ), messages

    def test_time_varying_transition_changes_the_optimal_path(self):
        """A forced switch at one step moves the path; a constant matrix does not.

        Two discrete states with one bin each, sticky transitions, and a small
        likelihood preference for state 0. Only the step-2 transition forces
        a move to state 1, so the best path is ``0, 0, 0, 1, 1``; with the
        sticky matrix at every step it stays in state 0. Using the wrong
        step's matrix, or ignoring the time variation, gives the wrong path.
        """
        n_time = 5
        state_ind = np.array([0, 1])
        continuous = np.ones((2, 2))
        sticky = np.array([[0.9, 0.1], [0.1, 0.9]])
        discrete = np.broadcast_to(sticky, (n_time, 2, 2)).copy()
        discrete[2] = [[0.01, 0.99], [0.01, 0.99]]
        initial = np.array([0.5, 0.5])
        ll = np.column_stack([np.zeros(n_time), np.full(n_time, -0.5)])

        expected, margin = enumerate_most_likely_path(initial, discrete, ll)
        constant_path, _ = enumerate_most_likely_path(initial, sticky, ll)
        np.testing.assert_array_equal(expected, [0, 0, 0, 1, 1])
        np.testing.assert_array_equal(constant_path, np.zeros(n_time))
        assert margin > 1e-3

        path = viterbi_covariate_dependent(
            jnp.asarray(initial),
            jnp.asarray(discrete),
            jnp.asarray(continuous),
            jnp.asarray(state_ind),
            jnp.asarray(ll),
        )

        np.testing.assert_array_equal(np.asarray(path), expected)


class TestDtypes:
    """Outputs carry the requested dtype; float64 is not silently truncated."""

    @pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
    def test_filter_output_dtype_matches_request(self, dtype):
        prior, ll = (np.asarray(v, dtype=dtype) for v in CASE_UNREACHABLE_MAXIMUM)
        expected_posterior, expected_evidence = bayes_reference(prior, ll)

        # float64 needs x64 enabled; without it the request is truncated.
        with precision_mode(dtype == jnp.float64):
            (evidence, _), (posterior, _) = filter(
                jnp.asarray(prior),
                jnp.eye(len(prior), dtype=dtype),
                jnp.asarray(ll[None, :]),
            )

        assert posterior.dtype == dtype
        assert evidence.dtype == dtype
        np.testing.assert_allclose(
            np.asarray(posterior)[0],
            expected_posterior,
            **tolerance(dtype == jnp.float64),
        )
        assert float(evidence) == approx(
            expected_evidence, tolerance(dtype == jnp.float64)
        )
