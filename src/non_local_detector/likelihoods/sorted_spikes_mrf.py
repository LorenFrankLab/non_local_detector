"""Sorted-spikes MRF-GAM (penalized-Poisson) encoding/decoding.

A second estimator on the same spectral engine as ``sorted_spikes_diffusion``, but
more principled statistically. It fits a penalized-Poisson generalized additive
model whose reduced-rank design matrix ``B`` is the ``rank`` smoothest eigenmodes of
the environment's diffusion operator and whose quadratic penalty is those eigenvalues
``d``::

    n_ik ~ Poisson( o_i * exp((B gamma_k)_i) )
    penalty  (lambda / 2) * gamma_k^T diag(d) gamma_k

This is the *same operator* as the diffusion smoother viewed as a GAM. With ``q``
the eigenvectors of its symmetric form ``M^{-1/2} (D - C) M^{-1/2}`` (bin volumes
``m``, conductances ``C``; see ``diffusion.build_laplacian``), the modes are
``B = sqrt(max(m) / m) * q``, so ``gamma^T diag(d) gamma`` is the finite-volume
Dirichlet energy ``sum_ij c_ij (eta_i - eta_j)**2 / (2 max(m))`` of the log-rate
``eta = B gamma``, and each connected component's unpenalized mode is a constant
log-rate. On equal bins ``B = q``. Occupancy ``o`` enters as a log-offset
(exposure), never a denominator, so low-occupancy bins produce finite rates. The
smoothing parameter ``lambda`` is chosen by REML (Wood 2011). The whole population
is fit at once (the design matrix ``B`` and offset ``o`` are shared; only the spike
counts ``n_k`` and coefficients ``gamma_k`` differ), vectorized over neurons.

Implementation. The Newton/IRLS fit and the REML score run in JAX (jit + GPU-ready):
the whole loop compiles to batched linear algebra over the neuron axis, so the fit
scales linearly in neurons and accelerates on a GPU. Computation is float32 (the
package regime -- ``core.py`` is float32-explicit, so no global x64 is enabled);
rate error versus a float64 reference is ~1e-7, negligible for a Poisson rate. The
eigenbasis is still built once on CPU with SciPy ``eigsh`` (no JAX sparse eig).
Cost is dominated by the reduced-rank ``rank`` (Hessian ~``rank**2``, solve
~``rank**3``), so pass a modest ``rank`` for large populations.

Relationship to mgcv (R). The REML objective and the penalized-IRLS fit (with
step-halving) mirror mgcv's ``gam.fit3``, and the Laplacian-eigenmode penalty is
mgcv's ``bs="mrf"`` Markov-random-field smoother. Two deliberate departures: (1) a
**single shared** ``lambda`` is selected for the whole population (pooled smoothing),
whereas mgcv fits each response separately with its own smoothing parameter -- pooling
regularizes sparse cells but can over/under-smooth a cell whose roughness differs from
the population; (2) the penalty is the diffusion smoother's **weighted**
finite-volume operator (``diffusion.build_laplacian``: ``w = 1/h**2`` on equal bins,
for grid-size-independent bandwidth, with Kirchhoff coupling at track junctions and
bin-volume scaling on unequal bins), not mgcv's default unweighted neighbour
Laplacian (degree on the diagonal, ``-1`` off) -- in mgcv terms this corresponds to
a user-supplied ``xt$penalty``.

Place fields ``exp(eta)`` are stored FULL-GRID exactly like ``sorted_spikes_kde`` /
``sorted_spikes_diffusion``, so the Poisson prediction is shared with the diffusion
likelihood (:func:`predict_sorted_spikes_mrf_log_likelihood` calls it).
"""

import warnings
from collections.abc import Sequence
from functools import partial
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize
from jax import lax
from numpy.typing import ArrayLike

from non_local_detector._warnings import user_stacklevel
from non_local_detector.encoding_time import (
    EncodingSupport,
    prepare_encoding_support,
    warn_if_no_encoding_exposure,
)
from non_local_detector.environment import Environment
from non_local_detector.exceptions import (
    DataQualityWarning,
    NumericalWarning,
    ParameterWarning,
    ValidationError,
)
from non_local_detector.likelihoods.common import (
    RATE_EPS_HZ,
    SpikeTimeOrder,
    as_array,
    as_arrays,
    environment_grid_fingerprint,
)
from non_local_detector.likelihoods.diffusion import (
    cached_eigenbasis,
    connected_component_labels,
    environment_graph,
    n_connected_components,
)
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    LocalInterpolation,
    SortedSpikesDiffusionEncodingModel,
    assemble_place_fields,
    pixellate_interior_fields,
    predict_sorted_spikes_diffusion_log_likelihood,
    validate_local_interpolation,
)
from non_local_detector.time_edges import _DecodeTimeGrid, requires_time_edges

__all__ = [
    "SortedSpikesMRFEncodingModel",
    "fit_sorted_spikes_mrf_encoding_model",
    "predict_sorted_spikes_mrf_log_likelihood",
]


# The Newton/IRLS fit and REML score run in JAX (jit + GPU-ready), batched over
# neurons. float32 is the package regime (core.py is float32-explicit, so no global
# x64 is needed); rate error vs the float64 reference is ~1e-7, well within tests.
_FIT_DTYPE = jnp.float32
# Clip the linear predictor before exponentiating to avoid overflow during IRLS.
_ETA_CLIP = 30.0
# Furthest (in log-rate) one Newton step may carry a bin past the clip.
_CLIP_OVERSHOOT = 1.0
# Max Newton step-halvings per iteration (mgcv gam.fit3 style monotone-descent guard).
_MAX_STEP_HALVINGS = 30
# Ridge added to the Hessian diagonal for numerical stability.
_HESSIAN_JITTER = 1e-10
# float32-safe floors: the relative-objective convergence tol and the step-halving
# "did the objective increase" threshold must sit above float32 rounding noise
# (~1e-7), or convergence never triggers and halving fires on noise.
_FIT_TOL_FLOOR = 1e-6
_DESCENT_TOL = 1e-5
# Search bounds for log(lambda) during REML selection.
_LOG_PENALTY_BOUNDS = (-8.0, 20.0)
# Default cap on the reduced-rank basis when ``rank`` is None: the full-rank fit
# forms and solves a dense per-neuron Hessian each Newton step, which is impractical
# on large grids, and REML tunes smoothness within the basis anyway. This cap is a
# performance choice of ours, not an mgcv default (mgcv fits full-rank by default).
_DEFAULT_MAX_RANK = 250


def _as_positive_int(name: str, value: int) -> int:
    """Validate positive integer controls used by the Newton solver."""
    if isinstance(value, bool):
        msg = f"{name} must be a positive integer"
        raise ValidationError(msg)

    try:
        int_value = int(value)
    except (TypeError, ValueError) as err:
        msg = f"{name} must be a positive integer"
        raise ValidationError(msg) from err

    if int_value != value or int_value < 1:
        msg = f"{name} must be a positive integer"
        raise ValidationError(msg)

    return int_value


def _as_positive_float(name: str, value: float) -> float:
    """Validate positive floating-point controls."""
    try:
        float_value = float(value)
    except (TypeError, ValueError) as err:
        msg = f"{name} must be a positive finite value"
        raise ValidationError(msg) from err

    if not np.isfinite(float_value) or float_value <= 0:
        msg = f"{name} must be a positive finite value"
        raise ValidationError(msg)

    return float_value


def _as_nonnegative_float(name: str, value: float) -> float:
    """Validate non-negative scalar model parameters."""
    try:
        float_value = float(value)
    except (TypeError, ValueError) as err:
        msg = f"{name} must be a non-negative finite value"
        raise ValidationError(msg) from err

    if not np.isfinite(float_value) or float_value < 0:
        msg = f"{name} must be a non-negative finite value"
        raise ValidationError(msg)

    return float_value


def _validate_log_penalty_bounds(
    log_penalty_bounds: tuple[float, float],
) -> tuple[float, float]:
    """Validate REML search bounds in log-penalty space."""
    try:
        lower, upper = tuple(float(bound) for bound in log_penalty_bounds)
    except (TypeError, ValueError) as err:
        msg = "log_penalty_bounds must contain two finite values with lower < upper"
        raise ValidationError(msg) from err

    if not np.isfinite(lower) or not np.isfinite(upper) or lower >= upper:
        msg = "log_penalty_bounds must contain two finite values with lower < upper"
        raise ValidationError(msg)

    return lower, upper


def _validate_mrf_problem(
    counts: np.ndarray,
    occupancy: np.ndarray,
    basis: np.ndarray,
    penalty_weights: np.ndarray,
    penalty: float,
    max_iter: int,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, float]:
    """Validate arrays and solver controls shared by MRF fit and REML."""
    counts = np.asarray(counts, dtype=float)
    occupancy = np.asarray(occupancy, dtype=float)
    basis = np.asarray(basis, dtype=float)
    penalty_weights = np.asarray(penalty_weights, dtype=float)
    penalty = _as_nonnegative_float("penalty", penalty)
    max_iter = _as_positive_int("max_iter", max_iter)
    tol = _as_positive_float("tol", tol)

    if counts.ndim != 2:
        msg = "counts must be a 2D array of shape (n_bins, n_neurons)"
        raise ValidationError(msg)

    if occupancy.ndim != 1:
        msg = "occupancy must be a 1D array"
        raise ValidationError(msg)

    if basis.ndim != 2:
        msg = "basis must be a 2D array"
        raise ValidationError(msg)

    if penalty_weights.ndim != 1:
        msg = "penalty_weights must be a 1D array"
        raise ValidationError(msg)

    if occupancy.shape[0] != counts.shape[0]:
        msg = "occupancy and counts must have the same number of spatial bins"
        raise ValidationError(msg)

    if basis.shape[0] != counts.shape[0]:
        msg = "basis and counts must have the same number of spatial bins"
        raise ValidationError(msg)

    if penalty_weights.shape[0] != basis.shape[1]:
        msg = "penalty_weights must have one entry for each basis vector"
        raise ValidationError(msg)

    if not np.all(np.isfinite(counts)):
        msg = "counts must contain only finite values"
        raise ValidationError(msg)

    if not np.all(np.isfinite(occupancy)):
        msg = "occupancy must contain only finite values"
        raise ValidationError(msg)

    if not np.all(np.isfinite(basis)):
        msg = "basis must contain only finite values"
        raise ValidationError(msg)

    if not np.all(np.isfinite(penalty_weights)):
        msg = "penalty_weights must contain only finite values"
        raise ValidationError(msg)

    if np.any(counts < 0):
        msg = "counts must be non-negative"
        raise ValidationError(msg)

    if np.any(occupancy < 0):
        msg = "occupancy must be non-negative"
        raise ValidationError(msg)

    if np.any(penalty_weights < 0):
        msg = "penalty_weights must be non-negative"
        raise ValidationError(msg)

    return counts, occupancy, basis, penalty_weights, penalty, max_iter, tol


# Request full float32 products: CUDA otherwise may use TF32, which moved A100
# coefficients by up to 2e-3 from a float64 reference. CPU results are unchanged.
_matmul = partial(jnp.matmul, precision=jax.lax.Precision.HIGHEST)


def _penalized_hessian(
    basis: jax.Array, mu: jax.Array, penalty_diag: jax.Array
) -> jax.Array:
    """Batched penalized Hessian ``Bᵀ diag(mu_k) B + diag(penalty_diag)`` per neuron.

    The 3-operand einsum is compiled by XLA to an efficient batched matmul (unlike
    NumPy's einsum path). Returns shape ``(n_neurons, rank, rank)``.
    """
    hessian = jnp.einsum(
        "br,bk,bs->krs", basis, mu, basis, precision=jax.lax.Precision.HIGHEST
    )
    return hessian + jnp.eye(basis.shape[1], dtype=basis.dtype) * (
        penalty_diag + _HESSIAN_JITTER
    )


_NewtonState: TypeAlias = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
_HalvingState: TypeAlias = tuple[jax.Array, int, jax.Array, jax.Array]


@partial(jax.jit, static_argnames=("max_iter",))
def _newton_fit_jax(
    counts: jax.Array,
    occupancy: jax.Array,
    basis: jax.Array,
    penalty_diag: jax.Array,
    max_iter: int,
    tol: jax.Array,
    rate_scale: float = 1.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Batched penalized-Poisson Newton/IRLS with per-neuron step-halving (jit).

    All inputs are ``_FIT_DTYPE`` and the whole loop compiles to batched linear
    algebra (GPU-ready). Returns ``(coeffs, eta, mu, n_iter, max_step, converged)``.
    """
    n_bins = basis.shape[0]
    tol = jnp.maximum(
        tol, _FIT_TOL_FLOOR
    )  # float32-safe floor on the relative-objective decrease

    log_rate_scale = jnp.log(rate_scale)
    lower = -_ETA_CLIP + log_rate_scale
    upper = _ETA_CLIP + log_rate_scale

    # A bin's term is held flat past the clip only on the side where its own
    # maximum-likelihood log-rate, log(counts / occupancy), lies beyond the clip:
    # there the clipped term is already at its best and the returned rate is the
    # clip's. On the other side the exact Poisson term continues past the clip,
    # so the objective is convex and its optimum is the unclipped one wherever
    # that lies inside the clip. Each step may carry a bin from inside the clip
    # at most _CLIP_OVERSHOOT past it on a side that is not flat (see
    # newton_body). (n_bins, n_neurons)
    flat_above = counts > occupancy[:, None] * jnp.exp(upper)
    flat_below = counts < occupancy[:, None] * jnp.exp(lower)

    def held_eta(eta: jax.Array) -> jax.Array:
        """Return the log-rate each bin's term is scored at: eta, held at a flat side."""
        return jnp.where(
            flat_above & (eta > upper),
            upper,
            jnp.where(flat_below & (eta < lower), lower, eta),
        )

    def penalized_neg_loglik(coeffs: jax.Array, eta: jax.Array) -> jax.Array:
        held = held_eta(eta)
        mu = occupancy[:, None] * jnp.exp(held)
        loglik = jnp.sum(counts * (held - log_rate_scale) - mu, axis=0)
        penalty_term = 0.5 * jnp.sum(penalty_diag[:, None] * coeffs**2, axis=0)
        return -loglik + penalty_term

    # Warm start each neuron from a constant log-rate (fast, convex problem).
    total_occupancy = jnp.maximum(occupancy.sum(), 1e-9 / rate_scale)
    eta0 = jnp.log(jnp.clip(counts.sum(0) / total_occupancy, 1e-6 * rate_scale, None))
    basis_pinv_ones = jnp.linalg.lstsq(basis, jnp.ones(n_bins, basis.dtype))[0]
    coeffs0 = basis_pinv_ones[:, None] * eta0[None, :]  # (rank, n_neurons)

    def newton_cond(state: _NewtonState) -> jax.Array:
        _coeffs, iteration, _max_step, rel_decrease, _failed = state
        # Converge on the penalized objective (penalized_neg_loglik), not the
        # coefficient step. The MRF's eigenmode basis has an unpenalized null mode
        # (a constant log-rate per component); when many bins are empty (an
        # undersampled arena) that mode is unconstrained, so its coefficient drifts
        # forever and ``max|step|`` never settles -- even though ``exp(eta)`` (the
        # actual place field) has converged.
        # The objective is monotone (step-halving enforces descent) and stable under
        # that harmless null-space drift, so it detects true convergence where a
        # coefficient-step test cannot.
        return (iteration < max_iter) & (rel_decrease >= tol)

    def newton_body(state: _NewtonState) -> _NewtonState:
        coeffs, iteration, _max_step, _rel, _failed = state
        eta = _matmul(basis, coeffs)
        held = held_eta(eta)
        mu = occupancy[:, None] * jnp.exp(held)
        # A bin held on a flat side adds nothing to the gradient. Its curvature
        # (mu at the clip) is kept: the Hessian stays positive definite, so the
        # step is a descent direction of the convex objective, and masking it as
        # well made the fit slower.
        grad = (
            _matmul(basis.T, jnp.where(held == eta, counts - mu, 0.0))
            - penalty_diag[:, None] * coeffs
        )
        hessian = _penalized_hessian(basis, mu, penalty_diag)
        step = jnp.linalg.solve(hessian, grad.T[..., None])[..., 0]  # (n_neurons, rank)

        # A tiny-occupancy bin has curvature ~occupancy * rate, so its Newton step
        # can move its log-rate by 1e11: more than step-halving can bring back, and
        # far past the clip. Shorten each neuron's step so no bin that starts
        # inside the clip ends more than _CLIP_OVERSHOOT past it on a side that is
        # not flat. The bin that sets the cap still moves at least _CLIP_OVERSHOOT,
        # so the cap cannot shrink a step to nothing; it is inactive unless a full
        # step would carry a bin that far past the clip.
        eta_step = _matmul(basis, step.T)  # (n_bins, n_neurons)
        rises = ~flat_above & (eta <= upper) & (eta_step > 0)
        falls = ~flat_below & (eta >= lower) & (eta_step < 0)
        room = jnp.where(
            rises, upper + _CLIP_OVERSHOOT - eta, lower - _CLIP_OVERSHOOT - eta
        )
        capped = rises | falls
        max_scale = jnp.min(
            jnp.where(capped, room / jnp.where(capped, eta_step, 1.0), jnp.inf),
            axis=0,
            initial=1.0,
        )

        # (n_neurons,), current coeffs
        objective = penalized_neg_loglik(coeffs, eta)

        def trial(scale: jax.Array) -> tuple[jax.Array, jax.Array]:
            """Objective of the scaled step, and whether it is worse."""
            trial_coeffs = coeffs + scale[None, :] * step.T
            trial_objective = penalized_neg_loglik(
                trial_coeffs, _matmul(basis, trial_coeffs)
            )
            # NaN or a non-noise increase (float32-safe threshold) -> halve.
            is_worse = ~(
                trial_objective <= objective + _DESCENT_TOL * (1.0 + jnp.abs(objective))
            )
            return trial_objective, is_worse

        def halving_cond(hstate: _HalvingState) -> jax.Array:
            _scale, halvings, _trial_objective, is_worse = hstate
            return (halvings < _MAX_STEP_HALVINGS) & jnp.any(is_worse)

        def halving_body(hstate: _HalvingState) -> _HalvingState:
            scale, halvings, _trial_objective, is_worse = hstate
            scale = jnp.where(is_worse, 0.5 * scale, scale)
            return (scale, halvings + 1, *trial(scale))

        scale, _, trial_objective, failed = lax.while_loop(
            halving_cond, halving_body, (max_scale, 0, *trial(max_scale))
        )
        # A neuron whose step still raises the objective after every halving keeps
        # its coefficients, and the fit is reported as not converged. The step is
        # masked rather than scaled by 0, which would keep a NaN or inf step.
        accepted_step = jnp.where(failed[None, :], 0.0, scale[None, :] * step.T)
        # max_step is reported as a diagnostic only (it does not gate convergence).
        # initial=0.0 so an empty neuron axis (n_neurons == 0) reduces to 0.
        max_step = jnp.max(jnp.abs(accepted_step), initial=0.0)

        # Convergence measure: the relative objective decrease of the JUST-accepted
        # step, so the criterion and the returned coefficients refer to the same step.
        # Non-negative up to the step-halving slack; initial=0.0 so an empty neuron axis
        # (n_neurons == 0) reduces to 0 -> converged immediately (keeps REML safe).
        new_coeffs = coeffs + accepted_step
        new_objective = jnp.where(failed, objective, trial_objective)
        rel_decrease = jnp.max(
            (objective - new_objective) / (1.0 + jnp.abs(new_objective)), initial=0.0
        )
        return new_coeffs, iteration + 1, max_step, rel_decrease, jnp.any(failed)

    coeffs, n_iter, max_step, rel_decrease, failed = lax.while_loop(
        newton_cond,
        newton_body,
        (
            coeffs0,
            jnp.array(0),
            jnp.array(jnp.inf, basis.dtype),
            jnp.array(jnp.inf, basis.dtype),
            jnp.zeros((), bool),
        ),
    )
    # Clip eta so any rate the caller derives via exp(eta) stays finite even if a
    # low-penalty / near-zero-occupancy fit drove eta large (mirrors mgcv).
    eta = jnp.clip(_matmul(basis, coeffs), lower, upper)
    mu = occupancy[:, None] * jnp.exp(eta)
    return coeffs, eta, mu, n_iter, max_step, (rel_decrease < tol) & ~failed


def mrf_penalized_poisson_fit(
    counts: np.ndarray,
    occupancy: np.ndarray,
    basis: np.ndarray,
    penalty_weights: np.ndarray,
    penalty: float,
    max_iter: int = 100,
    tol: float = 1e-10,
    *,
    validate: bool = True,
    rate_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int | float | bool]]:
    """Fit the population penalized-Poisson GAM by vectorized Newton/IRLS.

    Fits, for every neuron ``k`` at once,
    ``counts[:, k] ~ Poisson(occupancy * exp(basis @ coeffs[:, k]))`` with penalty
    ``(penalty / 2) * coeffs[:, k]^T diag(penalty_weights) coeffs[:, k]``. The design
    matrix, occupancy offset, penalty, and penalty weights are shared across
    neurons; only the response and coefficients differ, so the Newton step is
    batched over the neuron axis (no per-neuron Python loop).

    Parameters
    ----------
    counts : np.ndarray, shape (n_bins, n_neurons)
        Spike counts per interior bin per neuron.
    occupancy : np.ndarray, shape (n_bins,)
        Occupancy (exposure) per interior bin, shared across neurons.
    basis : np.ndarray, shape (n_bins, rank)
        Reduced-rank design matrix (the smoothest Laplacian eigenmodes).
    penalty_weights : np.ndarray, shape (rank,)
        Per-mode penalty weights (the Laplacian eigenvalues).
    penalty : float
        The smoothing parameter ``lambda``.
    max_iter : int, optional
        Maximum Newton iterations, by default 100.
    tol : float, optional
        Relative tolerance on the decrease of the penalized objective (the negative
        Poisson log-likelihood plus the penalty, each bin's log-rate held at the rate
        clip on the side where its maximum-likelihood rate lies beyond it); the fit
        stops when the objective improves by less than this, but never less than
        1e-6 (the float32-safe floor), by default 1e-10.
    validate : bool, optional
        Validate inputs via :func:`_validate_mrf_problem`, by default True. The REML
        search passes False to skip re-validation on every candidate fit (the caller
        has already validated the shared, loop-invariant arrays once).

    rate_scale : float, optional
        Positive conversion from reference rate units to fitted rate units,
        by default 1.0. Rescales numerical rate safeguards and removes the
        corresponding unit constant from convergence/REML objectives. The
        encoding fitter uses 500.0 for Hz with a 2 ms reference.

    Returns
    -------
    coeffs : np.ndarray, shape (rank, n_neurons)
        Fitted coefficients.
    eta : np.ndarray, shape (n_bins, n_neurons)
        Linear predictor ``basis @ coeffs``.
    mu : np.ndarray, shape (n_bins, n_neurons)
        Fitted mean ``occupancy[:, None] * exp(eta)``.
    diagnostics : dict
        Solver diagnostics with ``n_iter``, ``converged``, and ``max_step``.
    """
    rate_scale = _as_positive_float("rate_scale", rate_scale)
    if validate:
        counts, occupancy, basis, penalty_weights, penalty, max_iter, tol = (
            _validate_mrf_problem(
                counts, occupancy, basis, penalty_weights, penalty, max_iter, tol
            )
        )
    n_bins, rank = basis.shape
    n_neurons = counts.shape[1]
    if n_neurons == 0:
        # No neurons to fit: jnp reductions over the empty neuron axis are ill-defined,
        # so short-circuit with empty arrays consistent with the batched contract.
        empty = (np.zeros((rank, 0)), np.zeros((n_bins, 0)), np.zeros((n_bins, 0)))
        return (*empty, {"n_iter": 0, "converged": True, "max_step": 0.0})

    coeffs, eta, mu, n_iter, max_step, converged = _newton_fit_jax(
        jnp.asarray(counts, _FIT_DTYPE),
        jnp.asarray(occupancy, _FIT_DTYPE),
        jnp.asarray(basis, _FIT_DTYPE),
        jnp.asarray(penalty * penalty_weights, _FIT_DTYPE),  # penalty_diag
        int(max_iter),
        _FIT_DTYPE(tol),
        rate_scale=rate_scale,
    )
    diagnostics = {
        "n_iter": int(n_iter),
        "converged": bool(converged),
        "max_step": float(max_step),
    }
    return np.asarray(coeffs), np.asarray(eta), np.asarray(mu), diagnostics


def _penalty_rank(penalty_weights: np.ndarray) -> int:
    """Return the number of penalized directions (positive eigenvalues) for the REML df term."""
    largest = penalty_weights.max()
    if largest <= 0:
        return 0
    return int(np.sum(penalty_weights > 1e-12 * largest))


@partial(jax.jit, static_argnames=("max_iter",))
def _reml_score_jax(
    log_penalty: jax.Array,
    counts: jax.Array,
    occupancy: jax.Array,
    basis: jax.Array,
    penalty_weights: jax.Array,
    penalty_rank: jax.Array,
    max_iter: int,
    tol: jax.Array,
    rate_scale: float = 1.0,
) -> jax.Array:
    """Negative Laplace REML for ``lambda = exp(log_penalty)``, summed over neurons.

    On-device scalar (the fit stays on device across REML candidates). Returns +inf
    for any lambda whose per-neuron Hessian is not positive-definite, so the search
    never optimizes over an invalid log-determinant.
    """
    penalty = jnp.exp(log_penalty)
    penalty_diag = penalty * penalty_weights
    coeffs, eta, mu, _, _, _ = _newton_fit_jax(
        counts, occupancy, basis, penalty_diag, max_iter, tol, rate_scale=rate_scale
    )
    loglik = jnp.sum(counts * (eta - jnp.log(rate_scale)) - mu, axis=0)
    penalty_term = 0.5 * penalty * jnp.sum(penalty_weights[:, None] * coeffs**2, axis=0)
    # log|H| via Cholesky: logdet = 2 * sum(log(diag(L))), more float32-stable than the
    # LU-based slogdet (and the SPD structure is exact here). A non-positive-definite
    # Hessian yields a NaN Cholesky, so the finiteness check both validates and rejects.
    chol = jnp.linalg.cholesky(_penalized_hessian(basis, mu, penalty_diag))
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)), axis=-1)
    reml = -loglik + penalty_term - 0.5 * penalty_rank * log_penalty + 0.5 * logdet
    return jnp.where(jnp.all(jnp.isfinite(logdet)), jnp.sum(reml), jnp.inf)


def mrf_reml_objective(
    log_penalty: float,
    counts: np.ndarray,
    occupancy: np.ndarray,
    basis: np.ndarray,
    penalty_weights: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-10,
    *,
    validate: bool = True,
    rate_scale: float = 1.0,
) -> float:
    """Negative Laplace REML (Wood 2011) for a single shared ``lambda``, all neurons.

    The population shares ``lambda``, so the restricted marginal likelihood factorizes
    over neurons and the objective is the sum of the per-neuron terms
    ``-loglik + penalty - 0.5 * penalty_rank * log(lambda) + 0.5 * logdet(H)``.
    Minimized over ``log_penalty``. Pass ``validate=False`` to skip input validation
    when the caller (the REML search) has already validated the shared arrays.

    Parameters
    ----------
    log_penalty : float
        Natural log of the shared smoothing parameter ``lambda``.
    counts : np.ndarray, shape (n_bins, n_neurons)
        Spike counts per interior bin per neuron.
    occupancy : np.ndarray, shape (n_bins,)
        Occupancy (exposure) per interior bin, shared across neurons.
    basis : np.ndarray, shape (n_bins, rank)
        Reduced-rank design matrix (the smoothest Laplacian eigenmodes).
    penalty_weights : np.ndarray, shape (rank,)
        Per-mode penalty weights (the Laplacian eigenvalues).
    max_iter : int, optional
        Maximum Newton iterations per candidate fit, by default 100.
    tol : float, optional
        Relative tolerance on the decrease of the penalized objective (the negative
        Poisson log-likelihood plus the penalty, each bin's log-rate held at the rate
        clip on the side where its maximum-likelihood rate lies beyond it); the fit
        stops when the objective improves by less than this, but never less than
        1e-6 (the float32-safe floor), by default 1e-10.
    validate : bool, optional
        Validate inputs via :func:`_validate_mrf_problem`, by default True. The REML
        search passes False to skip re-validation on every evaluation.

    rate_scale : float, optional
        Positive conversion from reference rate units to fitted rate units,
        by default 1.0. Rescales numerical rate safeguards and removes the
        corresponding unit constant from convergence/REML objectives. The
        encoding fitter uses 500.0 for Hz with a 2 ms reference.

    Returns
    -------
    score : float
        The negative Laplace-approximate REML objective, summed over neurons
        (``np.inf`` when ``log_penalty`` is non-finite).
    """
    log_penalty = float(log_penalty)
    if not np.isfinite(log_penalty):
        return np.inf
    rate_scale = _as_positive_float("rate_scale", rate_scale)
    if validate:
        counts, occupancy, basis, penalty_weights, _, max_iter, tol = (
            _validate_mrf_problem(
                counts,
                occupancy,
                basis,
                penalty_weights,
                np.exp(log_penalty),
                max_iter,
                tol,
            )
        )
    score = _reml_score_jax(
        _FIT_DTYPE(log_penalty),
        jnp.asarray(counts, _FIT_DTYPE),
        jnp.asarray(occupancy, _FIT_DTYPE),
        jnp.asarray(basis, _FIT_DTYPE),
        jnp.asarray(penalty_weights, _FIT_DTYPE),
        _FIT_DTYPE(_penalty_rank(penalty_weights)),
        int(max_iter),
        _FIT_DTYPE(tol),
        rate_scale=rate_scale,
    )
    return float(score)


def select_penalty_by_reml(
    counts: np.ndarray,
    occupancy: np.ndarray,
    basis: np.ndarray,
    penalty_weights: np.ndarray,
    log_penalty_bounds: tuple[float, float] = _LOG_PENALTY_BOUNDS,
    reml_xatol: float = 1e-3,
    max_iter: int = 100,
    tol: float = 1e-10,
    rate_scale: float = 1.0,
) -> tuple[float, float]:
    """Select a single shared smoothing parameter ``lambda`` by REML.

    Minimizes :func:`mrf_reml_objective` over ``log(lambda)`` on a bounded interval
    (deterministic; no random state).

    Parameters
    ----------
    counts : np.ndarray, shape (n_bins, n_neurons)
        Spike counts per interior bin per neuron.
    occupancy : np.ndarray, shape (n_bins,)
        Occupancy (exposure) per interior bin, shared across neurons.
    basis : np.ndarray, shape (n_bins, rank)
        Reduced-rank design matrix (the smoothest Laplacian eigenmodes).
    penalty_weights : np.ndarray, shape (rank,)
        Per-mode penalty weights (the Laplacian eigenvalues).
    log_penalty_bounds : tuple[float, float], optional
        Search interval for ``log(lambda)``, by default (-8.0, 20.0).
    reml_xatol : float, optional
        Absolute tolerance on ``log(lambda)`` for the scalar optimizer, by default 1e-3.
    max_iter : int, optional
        Maximum Newton iterations per candidate fit, by default 100.
    tol : float, optional
        Relative tolerance on the decrease of the penalized objective (the negative
        Poisson log-likelihood plus the penalty, each bin's log-rate held at the rate
        clip on the side where its maximum-likelihood rate lies beyond it); the fit
        stops when the objective improves by less than this, but never less than
        1e-6 (the float32-safe floor), by default 1e-10.

    rate_scale : float, optional
        Positive conversion from reference rate units to fitted rate units,
        by default 1.0. Rescales numerical rate safeguards and removes the
        corresponding unit constant from convergence/REML objectives. The
        encoding fitter uses 500.0 for Hz with a 2 ms reference.

    Returns
    -------
    lambda : float
        The selected smoothing parameter (``exp`` of the minimizing ``log(lambda)``).
    reml_objective : float
        The minimized REML objective at the selected ``lambda``.

    Raises
    ------
    ValidationError
        If REML fails to find a finite objective anywhere in the search interval (e.g.
        the reduced-rank basis is too large for the data, or too many interior bins have
        zero occupancy).
    """
    rate_scale = _as_positive_float("rate_scale", rate_scale)
    log_penalty_bounds = _validate_log_penalty_bounds(log_penalty_bounds)
    reml_xatol = _as_positive_float("reml_xatol", reml_xatol)
    # Validate the problem arrays and solver controls once here: the bounded optimizer
    # evaluates the objective many times on the same shared, loop-invariant inputs, so
    # re-validating inside every candidate fit is pure overhead. The placeholder
    # penalty (1.0) is only for this validation; each candidate supplies its own
    # penalty via exp(log_penalty).
    counts, occupancy, basis, penalty_weights, _, max_iter, tol = _validate_mrf_problem(
        counts, occupancy, basis, penalty_weights, 1.0, max_iter, tol
    )

    # Move the loop-invariant arrays to the device once, not on every objective call:
    # only log(lambda) varies across the bounded search, so re-sending the (n_bins, rank)
    # basis and the count/occupancy arrays each evaluation is wasted host->device
    # transfer (undercuts "stays on device" on GPU). The scalar objective then calls the
    # jitted REML score directly with these device arrays.
    counts_dev = jnp.asarray(counts, _FIT_DTYPE)
    occupancy_dev = jnp.asarray(occupancy, _FIT_DTYPE)
    basis_dev = jnp.asarray(basis, _FIT_DTYPE)
    penalty_weights_dev = jnp.asarray(penalty_weights, _FIT_DTYPE)
    penalty_rank = _FIT_DTYPE(_penalty_rank(penalty_weights))
    tol_dev = _FIT_DTYPE(tol)
    max_iter = int(max_iter)

    def objective(log_penalty: float) -> float:
        """Return the REML objective minimized at ``log_penalty`` (``inf`` if not finite)."""
        log_penalty = float(log_penalty)
        if not np.isfinite(log_penalty):
            return np.inf
        score = _reml_score_jax(
            _FIT_DTYPE(log_penalty),
            counts_dev,
            occupancy_dev,
            basis_dev,
            penalty_weights_dev,
            penalty_rank,
            max_iter,
            tol_dev,
            rate_scale=rate_scale,
        )
        return float(score)

    result = scipy.optimize.minimize_scalar(
        objective,
        bounds=log_penalty_bounds,
        method="bounded",
        options={"xatol": reml_xatol},
    )
    # The objective returns +inf for any lambda whose per-neuron Hessian is not
    # positive-definite. If no candidate had a finite objective, minimize_scalar
    # still returns an arbitrary point; reject it rather than fitting with a
    # meaningless penalty.
    if not result.success or not np.isfinite(result.fun):
        msg = "REML failed to find a valid smoothing parameter"
        raise ValidationError(
            msg,
            expected="a finite REML objective for some lambda in the search interval",
            got=str(result.message)
            if not result.success
            else "a non-positive-definite Hessian at every candidate lambda",
            hint=(
                "The reduced-rank basis is too large relative to the data, or too "
                "many interior bins have zero occupancy. Reduce `rank`, or provide a "
                "denser/longer training trajectory."
            ),
        )
    return float(np.exp(result.x)), float(result.fun)


def _floor_silent_components(
    rate_interior: np.ndarray,
    coeffs: np.ndarray,
    counts: np.ndarray,
    occupancy: np.ndarray,
    component_labels: np.ndarray,
    basis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Give a neuron the floor rate in connected components where it is silent.

    A neuron is silent in a component where its spikes over the exposure make a
    rate of at most ``RATE_EPS_HZ``: with no spikes, or with spikes of negligible
    weight. The component's null mode (a constant log-rate on it) is unpenalized,
    and the Newton iterations only approach a rate that low: each lowers the
    log-rate by one, and they stop at a rate that depends on their number. Where
    the component has no exposure the rate is unidentified, and the fit leaves it
    at the warm start. Both are set to ``RATE_EPS_HZ``, as
    ``sorted_spikes_diffusion`` does, with zero coefficients for the component's
    basis modes (every mode is local to one component). Other neurons and
    components are untouched.

    Parameters
    ----------
    rate_interior : np.ndarray, shape (n_interior, n_neurons)
        Fitted rates in Hz, in ``node_order``.
    coeffs : np.ndarray, shape (rank, n_neurons)
        Fitted basis coefficients.
    counts : np.ndarray, shape (n_interior, n_neurons)
        Spike counts the fit used (zero in components without exposure).
    occupancy : np.ndarray, shape (n_interior,)
        Exposure of each bin, in seconds.
    component_labels : np.ndarray, shape (n_interior,)
        Connected-component id of each bin (``connected_component_labels``).
    basis : np.ndarray, shape (n_interior, rank)
        Component-local eigenmodes used by the fit.

    Returns
    -------
    rate_interior : np.ndarray, shape (n_interior, n_neurons)
    coeffs : np.ndarray, shape (rank, n_neurons)
    """
    rate_interior = np.array(rate_interior)
    coeffs = np.array(coeffs)
    in_mode = np.asarray(basis) != 0.0
    for component in range(component_labels.max() + 1):
        in_component = component_labels == component
        floor_count = RATE_EPS_HZ * occupancy[in_component].sum()
        silent = counts[in_component].sum(axis=0) <= floor_count
        # A mode with no entry outside the component describes only it.
        modes = ~np.any(in_mode[~in_component], axis=0)
        rate_interior[np.ix_(in_component, silent)] = RATE_EPS_HZ
        coeffs[np.ix_(modes, silent)] = 0.0
    return rate_interior, coeffs


class SortedSpikesMRFEncodingModel(SortedSpikesDiffusionEncodingModel):
    """The encoding model ``fit_sorted_spikes_mrf_encoding_model`` returns.

    The diffusion model's keys, which the prediction reads, plus the fit's
    diagnostics (``mrf_*``, documented in the fit's Returns), which it does
    not. The diagnostics stay in the encoding model so a fitted detector
    reports how its penalty was chosen.
    """

    mrf_penalty: float
    mrf_rank: int
    mrf_coefficients: np.ndarray
    mrf_penalty_weights: np.ndarray
    mrf_reml_objective: float
    mrf_n_iter: int
    mrf_converged: bool
    mrf_max_step: float
    mrf_log_penalty_bounds: tuple[float, float]
    mrf_penalty_selected_by_reml: bool


def fit_sorted_spikes_mrf_encoding_model(
    position_time: ArrayLike,
    position: ArrayLike,
    spike_times: Sequence[ArrayLike],
    environment: Environment,
    weights: ArrayLike | None = None,
    *,
    rank: int | None = None,
    penalty: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
    log_penalty_bounds: tuple[float, float] = _LOG_PENALTY_BOUNDS,
    reml_xatol: float = 0.001,
    local_interpolation: LocalInterpolation = "linear",
    disable_progress_bar: bool = False,
    encoding_time_range: ArrayLike | None = None,
    valid_position_intervals: ArrayLike | None = None,
    _encoding_support: EncodingSupport | None = None,
) -> SortedSpikesMRFEncodingModel:
    """Fit a population MRF-GAM encoding model for sorted spikes.

    Pixellates spike counts and occupancy onto interior bins, uses the ``rank``
    smoothest Laplacian eigenmodes (from the cached engine) as the reduced-rank
    basis with their eigenvalues as the penalty, and fits the whole population's
    penalized-Poisson GAM at once with occupancy as an exposure offset. The
    smoothing parameter ``lambda`` is chosen by REML unless ``penalty`` is given.
    Place fields ``exp(eta)`` are stored FULL-GRID, so the encoding-dict contract
    and Poisson prediction are identical to ``sorted_spikes_diffusion``.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
        Sampling times for the position.
    position : array_like, shape (n_time_position, n_position_dims)
        Position samples.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Spike times for each neuron.
    environment : Environment
        The spatial environment (must be fitted).
    weights : array_like, shape (n_time_position,), optional
        Per-sample weights (e.g. posterior state probabilities during EM), by default
        None. If None, uniform weights are used.
    rank : int or None, optional
        Number of smoothest eigenmodes used as the basis. None (default) caps at
        ``min(n_interior_bins, 250)`` -- a performance bound on the dense per-neuron
        Hessian, with REML tuning smoothness within the basis. Note this differs from
        mgcv's ``bs="mrf"`` default, which uses the full rank (all regions) and only
        truncates when ``k`` is set below the region count; the 250 cap silently drops
        the highest-frequency modes on large grids (pass an explicit ``rank`` to
        override).
    penalty : float or None, optional
        The smoothing parameter ``lambda`` of the penalty
        ``(lambda / 2) * gamma_k^T diag(d) gamma_k``. None (default) selects it by
        REML. Pass ``0.0`` for an unpenalized (saturated) fit.
    max_iter : int, optional
        Maximum Newton iterations for both REML candidate fits and the final fit, by
        default 100.
    tol : float, optional
        Relative tolerance on the decrease of the penalized objective (the negative
        Poisson log-likelihood plus the penalty, each bin's log-rate held at the rate
        clip on the side where its maximum-likelihood rate lies beyond it); the fit
        stops when the objective improves by less than this, but never less than
        1e-6 (the float32-safe floor), by default 1e-10.
    log_penalty_bounds : tuple[float, float], optional
        REML search interval for ``log(lambda)`` when ``penalty`` is None, by default
        (-8.0, 20.0).
    reml_xatol : float, optional
        Scalar optimizer tolerance for REML penalty selection, by default 1e-3.
    local_interpolation : {"linear", "nearest"}, optional
        How local likelihood evaluates full-grid rate maps at the animal's position, by
        default "linear". ``"linear"`` interpolates within connected interior stencils
        and falls back to nearest-bin lookup otherwise. ``"nearest"`` preserves the
        historical bin lookup.
    disable_progress_bar : bool, optional
        Turn off the progress bar, by default False.

    encoding_time_range : array_like, shape (2,), optional
        Acquisition start/stop in seconds, replacing the outer bounds of the
        encoding support. A range inside the samples clips it, using the
        original interpolation basis; a range past them extends it, holding
        position at the first or last sample. Uniform samples otherwise include
        endpoint half-cells; a singleton requires explicit bounds or a tracking
        interval.
    valid_position_intervals : array_like, shape (n_intervals, 2), optional
        Ordered, non-overlapping continuous tracking intervals in seconds.
        Required for irregular timestamps; each interval needs a finite sample.
        Positions are held at segment endpoints and NaN rows split support.
    _encoding_support : EncodingSupport, optional
        Internal: the detector's precomputed encoding support. Direct callers
        omit it and the support is built from the other arguments.

    Returns
    -------
    encoding_model : SortedSpikesMRFEncodingModel
        The same keys as ``sorted_spikes_diffusion`` -- ``environment``, ``occupancy``,
        ``mean_rates``, ``place_fields`` (FULL-GRID), ``no_spike_part_log_likelihood``,
        ``is_track_interior``, ``node_order``,
        ``bin_sizes``, ``local_interpolation``, ``disable_progress_bar``,
        ``rate_units``, ``encoding_exposure_seconds``, with ``algorithm``
        ``"sorted_spikes_mrf"`` -- plus MRF diagnostics:

        - ``mrf_penalty``: the selected (or supplied) smoothing parameter ``lambda``
        - ``mrf_rank``: number of eigenmodes used as the basis
        - ``mrf_coefficients``: fitted coefficients, shape ``(rank, n_neurons)``, of
          the modes ``sqrt(max(bin_sizes) / bin_sizes) * q``, ``q`` the eigenvectors
          of ``cached_eigenbasis``; zero for the modes of a connected component where
          the neuron is silent (a rate of at most ``RATE_EPS_HZ``, its place field
          there)
        - ``mrf_penalty_weights``: per-mode penalty weights (the operator's eigenvalues)
        - ``mrf_reml_objective``: the REML objective at the selected ``lambda``
        - ``mrf_n_iter``: Newton iterations in the final fit
        - ``mrf_converged``: whether the final fit converged
        - ``mrf_max_step``: final max coefficient step
        - ``mrf_log_penalty_bounds``: the REML search interval for ``log(lambda)``
        - ``mrf_penalty_selected_by_reml``: whether ``lambda`` was chosen by REML

        Note ``occupancy`` here is the raw exposure field (weighted interior-bin
        counts), NOT the integral-one density ``sorted_spikes_diffusion`` stores; it is
        carried only for contract parity and is unused in prediction.

    Warns
    -----
    DataQualityWarning
        If some, but not all, connected components of the interior graph have
        exactly zero exposure. Their rates are unidentified, so spike counts binned
        there are ignored, their place fields are set to ``RATE_EPS_HZ`` and their
        modes' coefficients to zero.
    DataQualityWarning
        If the exposure is zero everywhere. Every place field is then
        ``RATE_EPS_HZ``.
    """
    position_time = as_array(position_time)
    spike_times = as_arrays(spike_times)
    support, weights, exposure_weights, position = prepare_encoding_support(
        position_time,
        position,
        weights,
        encoding_time_range=encoding_time_range,
        valid_position_intervals=valid_position_intervals,
        _encoding_support=_encoding_support,
    )
    warn_if_no_encoding_exposure(
        exposure_weights, "Sorted-spikes MRF", clusterless=False
    )
    max_iter = _as_positive_int("max_iter", max_iter)
    tol = _as_positive_float("tol", tol)
    log_penalty_bounds = _validate_log_penalty_bounds(log_penalty_bounds)
    reml_xatol = _as_positive_float("reml_xatol", reml_xatol)
    local_interpolation = validate_local_interpolation(local_interpolation)
    if penalty is not None:
        penalty = _as_nonnegative_float("penalty", penalty)
    if rank is not None:
        rank = _as_positive_int("rank", rank)

    graph, node_order, bin_sizes = environment_graph(environment)
    # Cap the default basis size to bound the dense per-neuron Hessian cost (a
    # performance choice; mgcv's mrf default is full rank -- see the `rank` docstring).
    # Keep at least n_components modes, though: cached_eigenbasis requires
    # rank >= n_components so every disconnected interior component retains its null mode,
    # and a highly fragmented environment can have more components than the cap.
    if rank is not None:
        requested_rank = rank
    else:
        requested_rank = max(
            n_connected_components(environment),
            min(node_order.shape[0], _DEFAULT_MAX_RANK),
        )
    penalty_weights, eigenvectors = cached_eigenbasis(environment, requested_rank)
    # The eigenvectors q of M^{-1/2} (D - C) M^{-1/2} are the smoothest modes in
    # volume-scaled units. As log-rates, eta = sqrt(max(m) / m) * q: then
    # eta^T (D - C) eta = max(m) * d for eigenvalue d, so the penalty is the
    # Dirichlet energy of the log-rate, and the null mode (q proportional to
    # sqrt(m)) is a constant log-rate. The scale is exactly 1 on equal volumes.
    basis = eigenvectors * np.sqrt(np.max(bin_sizes) / bin_sizes)[:, np.newaxis]
    # cached_eigenbasis caps at the number of available modes, so the true basis rank
    # can be below the request; report what was actually used, not what was asked for.
    effective_rank = basis.shape[1]
    # With an auto-selected rank the default cap can drop the highest-frequency
    # eigenmodes on a fine grid; surface the truncation (docstring-only before).
    if rank is None and effective_rank < node_order.shape[0]:
        warnings.warn(
            f"MRF basis auto-capped at {effective_rank} of "
            f"{node_order.shape[0]} interior bins; the highest-frequency "
            f"eigenmodes are dropped. Pass an explicit `rank` to override.",
            ParameterWarning,
            stacklevel=user_stacklevel(),
        )

    is_track_interior = environment.is_track_interior_.ravel()
    n_total_bins = is_track_interior.shape[0]

    occupancy_field, spike_fields, mean_rates = pixellate_interior_fields(
        position_time,
        position,
        spike_times,
        environment,
        node_order,
        weights,
        disable_progress_bar=disable_progress_bar,
        encoding_support=support,
    )
    if spike_fields:
        counts = np.stack(spike_fields, axis=1)  # (n_interior, n_neurons)
    else:
        counts = np.zeros((node_order.shape[0], 0))

    if not occupancy_field.sum() > 0.0:
        # No effective encoding weight (all-zero weights, or an encoding group /
        # environment with zero posterior mass). Occupancy is the Poisson exposure, so
        # with zero exposure the rate is unidentified and the penalized fit would just
        # return its warm-started intercept (~1e-6 everywhere). Match the diffusion
        # likelihood -- EPS-floored place fields -- and skip REML.
        coeffs = np.zeros((basis.shape[1], counts.shape[1]))
        rate_interior = np.full((node_order.shape[0], counts.shape[1]), RATE_EPS_HZ)
        fit_penalty = penalty if penalty is not None else 1.0
        reml_objective = np.nan
        penalty_selected_by_reml = False
        diagnostics = {"n_iter": 0, "converged": True, "max_step": 0.0}
    else:
        component_labels = connected_component_labels(graph)
        unoccupied_components = (
            np.bincount(component_labels, weights=occupancy_field) == 0.0
        )
        unoccupied_bins = unoccupied_components[component_labels]
        if unoccupied_components.any():
            warnings.warn(
                f"{int(unoccupied_components.sum())} of {unoccupied_components.size} "
                f"connected components of the environment have zero encoding "
                f"exposure; their rates are unidentified and set to the zero-exposure "
                f"floor ({RATE_EPS_HZ:.1e} Hz).",
                DataQualityWarning,
                stacklevel=user_stacklevel(),
            )
            # Spikes binned where there is no exposure carry no rate information and
            # would push that component's unpenalized null mode without bound.
            counts = np.where(unoccupied_bins[:, np.newaxis], 0.0, counts)

        penalty_selected_by_reml = penalty is None and counts.shape[1] > 0
        if penalty_selected_by_reml:
            penalty, reml_objective = select_penalty_by_reml(
                counts,
                occupancy_field,
                basis,
                penalty_weights,
                log_penalty_bounds=log_penalty_bounds,
                reml_xatol=reml_xatol,
                max_iter=max_iter,
                tol=tol,
                rate_scale=500.0,
            )
        else:
            reml_objective = np.nan

        # `penalty is None` only survives here for the zero-neuron case; a caller's
        # explicit penalty=0.0 (unpenalized) must be respected, not treated as falsy.
        fit_penalty = penalty if penalty is not None else 1.0
        coeffs, eta, _, diagnostics = mrf_penalized_poisson_fit(
            counts,
            occupancy_field,
            basis,
            penalty_weights,
            fit_penalty,
            max_iter=max_iter,
            tol=tol,
            rate_scale=500.0,
        )
        # REML total failure raises; the softer Newton/IRLS non-convergence was
        # previously silent (only stored in `mrf_converged`). Surface it.
        if not diagnostics["converged"]:
            warnings.warn(
                f"MRF penalized-Poisson (Newton/IRLS) fit did not converge in "
                f"{diagnostics['n_iter']} iteration(s) (max coefficient step "
                f"{diagnostics['max_step']:.2e}); place fields may be unreliable. "
                f"Increase max_iter or the penalty.",
                NumericalWarning,
                stacklevel=user_stacklevel(),
            )
        rate_interior = np.exp(
            eta
        )  # (n_interior, n_neurons); eta is clipped in the fit
        rate_interior, coeffs = _floor_silent_components(
            rate_interior, coeffs, counts, occupancy_field, component_labels, basis
        )
    place_fields, no_spike_part_log_likelihood = assemble_place_fields(
        rate_interior, node_order, n_total_bins
    )

    return {
        "algorithm": "sorted_spikes_mrf",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "occupancy": occupancy_field,
        "mean_rates": np.asarray(mean_rates),
        "place_fields": place_fields,
        "no_spike_part_log_likelihood": no_spike_part_log_likelihood,
        "is_track_interior": is_track_interior,
        "node_order": node_order,
        "bin_sizes": bin_sizes,
        "local_interpolation": local_interpolation,
        "disable_progress_bar": disable_progress_bar,
        "mrf_penalty": fit_penalty,
        "mrf_rank": effective_rank,
        "mrf_coefficients": coeffs,
        "mrf_penalty_weights": penalty_weights,
        "mrf_reml_objective": reml_objective,
        "mrf_n_iter": int(diagnostics["n_iter"]),
        "mrf_converged": bool(diagnostics["converged"]),
        "mrf_max_step": float(diagnostics["max_step"]),
        "mrf_log_penalty_bounds": log_penalty_bounds,
        "mrf_penalty_selected_by_reml": penalty_selected_by_reml,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
    }


@requires_time_edges
def predict_sorted_spikes_mrf_log_likelihood(
    position_time: ArrayLike | None,
    position: ArrayLike | None,
    spike_times: Sequence[ArrayLike],
    *,
    environment: Environment,
    occupancy: np.ndarray,
    mean_rates: np.ndarray,
    place_fields: jax.Array,
    no_spike_part_log_likelihood: jax.Array,
    is_track_interior: np.ndarray,
    node_order: np.ndarray | None = None,
    bin_sizes: np.ndarray | None = None,
    local_interpolation: LocalInterpolation = "linear",
    disable_progress_bar: bool = False,
    is_local: bool = False,
    row_slice: slice | None = None,
    time_edges: np.ndarray,
    algorithm: str | None = None,
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,
    environment_grid: dict[str, Any] | None = None,
    mrf_penalty: float | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_rank: int | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_coefficients: np.ndarray | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_penalty_weights: np.ndarray | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_reml_objective: float | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_n_iter: int | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_converged: bool | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_max_step: float | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_log_penalty_bounds: tuple[float, float] | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mrf_penalty_selected_by_reml: bool | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """Predict the Poisson log likelihood of sorted spikes under the MRF-GAM.

    The MRF fit stores full-grid rate maps like the diffusion fit, so this is
    ``predict_sorted_spikes_diffusion_log_likelihood`` applied to the
    diffusion keys of the encoding model; the fit's ``mrf_*`` diagnostics are
    accepted and unused.

    Parameters
    ----------
    position_time : array_like or None, shape (n_time_position,)
        Sampling times for the position.
        May be None when ``is_local`` is False.
    position : array_like or None, shape (n_time_position, n_position_dims)
        Position samples.
        May be None when ``is_local`` is False.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Spike times for each neuron.
    environment : Environment
        The spatial environment (must be fitted).
    occupancy : np.ndarray, shape (n_interior_bins,)
        The fit's exposure field; unused.
    mean_rates : np.ndarray, shape (n_neurons,)
        Mean firing rate in Hz per neuron.
    place_fields : jax.Array, shape (n_neurons, n_total_bins)
        Full-grid spatial firing rates in Hz.
    no_spike_part_log_likelihood : jax.Array, shape (n_total_bins,)
        Sum of full-grid Hz rates across neurons.
    is_track_interior : np.ndarray, shape (n_total_bins,)
        Interior-bin mask.
    node_order : np.ndarray, shape (n_interior,), optional
        Interior flat-bin indices in graph order, by default None.
    bin_sizes : np.ndarray, shape (n_interior,), optional
        Per-interior-bin volume, by default None; unused.
    local_interpolation : {"linear", "nearest"}, optional
        How local likelihood evaluates ``place_fields`` at the animal's
        position, by default "linear".
    disable_progress_bar : bool, optional
        Turn off the progress bar, by default False.
    is_local : bool, optional
        Compute the likelihood at the animal's position, by default False.
    row_slice : slice | None, optional
        Contiguous range of output rows to compute, by default None (all rows).
    time_edges : np.ndarray, shape (n_bins + 1,)
        Decoding bin edges.
    algorithm : str, optional
        The algorithm the fit recorded; unused.
    rate_units : str, default="Hz"
        Rate units recorded by the encoding fit; anything other than ``"Hz"``
        raises ``ValidationError``.
    encoding_exposure_seconds : float, optional
        Weighted encoding occupancy time in seconds; unused.
    environment_grid : dict | None, optional
        The fit's record of the environment's grid, by default None.
    mrf_penalty, mrf_rank, mrf_coefficients, mrf_penalty_weights : optional
        Fit diagnostics (see ``fit_sorted_spikes_mrf_encoding_model``); unused.
    mrf_reml_objective, mrf_n_iter, mrf_converged, mrf_max_step : optional
        Fit diagnostics; unused.
    mrf_log_penalty_bounds, mrf_penalty_selected_by_reml : optional
        Fit diagnostics; unused.
    _spike_time_order : SpikeTimeOrder | None, optional
        Internal ordering preparation shared across a detector's states and
        chunks; direct callers omit it.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode grid shared across a detector's states and
        chunks; direct callers omit it.

    Returns
    -------
    log_likelihood : jax.Array
        Shape (n_rows, n_interior_bins) when ``is_local`` is False, else
        (n_rows, 1). ``n_rows`` is ``n_bins`` unless ``row_slice`` is given.
    """
    return predict_sorted_spikes_diffusion_log_likelihood(
        position_time,
        position,
        spike_times,
        environment=environment,
        occupancy=occupancy,
        mean_rates=mean_rates,
        place_fields=place_fields,
        no_spike_part_log_likelihood=no_spike_part_log_likelihood,
        is_track_interior=is_track_interior,
        node_order=node_order,
        bin_sizes=bin_sizes,
        local_interpolation=local_interpolation,
        disable_progress_bar=disable_progress_bar,
        is_local=is_local,
        row_slice=row_slice,
        time_edges=time_edges,
        algorithm=algorithm,
        rate_units=rate_units,
        encoding_exposure_seconds=encoding_exposure_seconds,
        environment_grid=environment_grid,
        _spike_time_order=_spike_time_order,
        _time_grid=_time_grid,
    )
