"""JAX-based Gaussian Mixture Model implementation for clusterless neural decoding.

This module provides a high-performance implementation of Gaussian Mixture Models
using JAX for automatic differentiation and GPU acceleration. It's specifically
designed for modeling clusterless (continuous) spike waveform features in neural
decoding applications.

The main class GaussianMixtureModel follows scikit-learn conventions while
leveraging JAX for efficient computation on both CPU and GPU.
"""

from __future__ import annotations

import warnings
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from sklearn.cluster import KMeans  # type: ignore[import-untyped]

from non_local_detector._jax_typing import finfo
from non_local_detector._warnings import user_stacklevel
from non_local_detector.exceptions import NumericalWarning
from non_local_detector.likelihoods.common import (
    host_floating,
    pad_rows,
    padded_sample_count,
    validate_nonnegative_int,
)

# ---------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------
Array = jax.Array
Params = tuple[Array, Array, Array]  # (weights, means, covariances)
CovType = Literal["full", "tied", "diag", "spherical"]


def as_floating(x: Any) -> Array:
    """``x`` as a JAX array, with integer or boolean measurements as floats.

    A host input (NumPy array, list) is converted as ``fit`` converts it (see
    ``host_floating``) and then uploaded; a JAX array of integers or booleans
    gets the same floating dtype.

    Raises
    ------
    ValidationError
        If ``x`` is a NumPy masked array.
    """
    if not isinstance(x, jax.Array):
        return cast(Array, jax.device_put(host_floating(x)))
    if jnp.issubdtype(x.dtype, jnp.integer) or x.dtype == jnp.bool_:
        return x.astype(jax.dtypes.canonicalize_dtype(np.float64))
    return x


def _has_negative_or_nonfinite(arr: Array) -> bool:
    """Return True if ``arr`` has any NaN/Inf or negative entry (as a concrete Python bool).

    Used for initial mixture weights: a NaN/negative weight becomes
    ``jnp.log(w) = NaN`` in EM and is otherwise misreported as a singular covariance.
    """
    return not bool(jnp.all(jnp.isfinite(arr))) or bool(jnp.any(arr < 0))


# ---------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------
def _estimate_gaussian_covariances_full(
    resp: Array,
    X: Array,
    nk: Array,
    means: Array,
    reg_covar: float,
) -> Array:
    """
    Estimate full covariance matrices.

    Parameters
    ----------
    resp : Array, shape (n_samples, n_components)
        Responsibilities (already multiplied by sample weights if provided).
    X : Array, shape (n_samples, n_features)
        Input data.
    nk : Array, shape (n_components,)
        Effective component counts (sum of responsibilities per component).
    means : Array, shape (n_components, n_features)
        Component means.
    reg_covar : float
        Diagonal regularization added to each covariance.

    Returns
    -------
    covariances : Array, shape (n_components, n_features, n_features)
        Full covariance matrices for each component.
    """
    _, n_features = means.shape

    # Map over components sequentially so only one (N, D) centered-data block is
    # live at a time. A vmap here would batch the subtraction and force XLA to
    # materialize the full (K, N, D) array; lax.map keeps the peak at (N, D).
    # The centered form (X - mu) is retained (not the second-moment identity)
    # to preserve numerical stability.
    def per_component(args: tuple[Array, Array, Array]) -> Array:
        mu, r, n = args
        d = X - mu  # (N, D)
        return jnp.matmul(d.T * r, d, precision=jax.lax.Precision.HIGHEST) / n

    covariances: Array = jax.lax.map(per_component, (means, resp.T, nk))
    # Symmetrize covariances for numerical stability (ensure exact symmetry)
    covariances = (covariances + jnp.swapaxes(covariances, -2, -1)) * 0.5
    covariances += jnp.eye(n_features, dtype=X.dtype) * reg_covar
    return covariances


def _estimate_gaussian_covariances_tied(
    resp: Array,
    X: Array,
    nk: Array,  # noqa: ARG001 -- covariance-type dispatch signature
    means: Array,
    reg_covar: float,
) -> Array:
    """
    Estimate a single tied covariance matrix shared by all components.

    Parameters
    ----------
    resp : Array, shape (n_samples, n_components)
        Responsibilities (already multiplied by sample weights if provided).
    X : Array, shape (n_samples, n_features)
        Input data.
    nk : Array, shape (n_components,)
        Effective component counts (unused directly here but included for parity).
    means : Array, shape (n_components, n_features)
        Component means.
    reg_covar : float
        Diagonal regularization added to the tied covariance.

    Returns
    -------
    covariance : Array, shape (n_features, n_features)
        Tied covariance matrix.
    """
    _, n_features = X.shape
    sum_w = resp.sum()

    def add_component(k: Array, covariance_sum: Array) -> Array:
        centered = X - means[k]
        return covariance_sum + jnp.matmul(
            centered.T * resp[:, k], centered, precision=jax.lax.Precision.HIGHEST
        )

    # Center before summing: the second-moment form E[xx^T] - mu mu^T cancels
    # catastrophically when |mu| >> sigma. The loop keeps the workspace at
    # O(unroll * N * D) (a centered block and its weighted copy per unrolled
    # step) plus a (D, D) accumulator, instead of a (K, N, D) batch.
    # A small unroll lets XLA overlap the per-component matmuls, with
    # bitwise-identical output: measured 1.35x faster at D=8 and 1.09x at D=32
    # (N=100k, K=32, float32 CPU). The scratch buffer scales exactly with the
    # unroll factor (and linearly with N), so the factor is capped at 2 -- twice
    # the serial loop's O(N D) rather than the 8x that `unroll=8` costs and the
    # Kx that `unroll=True` costs. At N=1M, D=32 that is the difference between
    # 512 MB and 2 GB of transient, which decides whether a large clusterless
    # fit survives on GPU; the speed difference (1.16x vs 1.24x there) does not.
    covariance_sum: Array = jax.lax.fori_loop(
        0,
        means.shape[0],
        add_component,
        jnp.zeros((n_features, n_features), dtype=jnp.result_type(X, means, resp)),
        unroll=2,
    )

    # Guard division by zero with a tiny floor rather than 1.0: for legitimate
    # fractional sample weights whose total is < 1, dividing by 1.0 would bias
    # the covariance downward; eps only intervenes when there is effectively no
    # weight at all. Cast: under NumPy 1.x, 10 * a float32 eps is a float64
    # scalar, which would promote the covariance to float64 under x64.
    eps = jnp.asarray(10 * finfo(X.dtype).eps, dtype=X.dtype)
    covariance = covariance_sum / jnp.maximum(sum_w, eps)
    # Symmetrize covariance for numerical stability (ensure exact symmetry)
    covariance = (covariance + covariance.T) * 0.5
    covariance += jnp.eye(n_features, dtype=X.dtype) * reg_covar
    return covariance


def _estimate_gaussian_covariances_diag(
    resp: Array,
    X: Array,
    nk: Array,
    means: Array,
    reg_covar: float,
) -> Array:
    """
    Estimate diagonal covariance vectors.

    Parameters
    ----------
    resp : Array, shape (n_samples, n_components)
        Responsibilities (already multiplied by sample weights if provided).
    X : Array, shape (n_samples, n_features)
        Input data.
    nk : Array, shape (n_components,)
        Effective component counts.
    means : Array, shape (n_components, n_features)
        Component means.
    reg_covar : float
        Diagonal regularization added to each diagonal.

    Returns
    -------
    covariances : Array, shape (n_components, n_features)
        Diagonal covariance for each component.
    """
    _, n_features = X.shape

    def add_dimension(d: Array, second_moment: Array) -> Array:
        centered = X[:, d, None] - means[None, :, d]  # (N, K)
        return second_moment.at[:, d].set(jnp.sum(resp * centered * centered, axis=0))

    # Center per component before squaring: the second-moment form
    # E[x^2] - mu^2 cancels catastrophically when |mu| >> sigma. Looping over
    # features (rather than components) writes straight into the required
    # (K, D) output and keeps the transient at O(unroll * N * K), so neither a
    # (K, N, D) batch nor a transposed copy of ``resp`` is ever materialized.
    # Note the transient is O(N K) per step, independent of D, where the
    # per-component map this replaces was O(N D). As in the tied loop the unroll
    # is capped at 2, since the scratch scales exactly with it: at unroll=2 the
    # buffer matches the old map's at D=32 and is 1.6x it at D=8 (N=100k, K=32,
    # float32 CPU: 26 MB vs 26/16 MB), while being 1.0-1.6x faster. unroll=1
    # would be cheaper still (13 MB) but is ~8% slower than the old map at D=32.
    second_moment: Array = jax.lax.fori_loop(
        0,
        n_features,
        add_dimension,
        jnp.zeros(means.shape, dtype=jnp.result_type(X, means, resp)),
        unroll=2,
    )
    return second_moment / nk[:, None] + reg_covar


def _estimate_gaussian_covariances_spherical(
    resp: Array,
    X: Array,
    nk: Array,
    means: Array,
    reg_covar: float,
) -> Array:
    """
    Estimate spherical variances (single scalar variance per component).

    Parameters
    ----------
    resp : Array, shape (n_samples, n_components)
        Responsibilities (already multiplied by sample weights if provided).
    X : Array, shape (n_samples, n_features)
        Input data.
    nk : Array, shape (n_components,)
        Effective component counts.
    means : Array, shape (n_components, n_features)
        Component means.
    reg_covar : float
        Variance floor added to each spherical variance.

    Returns
    -------
    variances : Array, shape (n_components,)
        Spherical variances per component.
    """
    return _estimate_gaussian_covariances_diag(resp, X, nk, means, reg_covar).mean(
        axis=1
    )


# ---------------------------------------------------------------------
# Precision Cholesky and log-probability utilities
# ---------------------------------------------------------------------
@partial(jax.jit, static_argnames=("covariance_type",))
def compute_precision_cholesky(
    covariances: Array,
    covariance_type: CovType,
) -> Array:
    """
    Compute Cholesky factors of precision matrices.

    For 'full'/'tied', we compute:
        L = chol(Sigma) (lower)
        chol(Precision) = solve_triangular(L, I, lower=True).T

    Parameters
    ----------
    covariances : Array
        For 'full': shape (n_components, n_features, n_features)
        For 'tied': shape (n_features, n_features)
        For 'diag': shape (n_components, n_features)
        For 'spherical': shape (n_components,)
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization.

    Returns
    -------
    precisions_chol : Array
        For 'full': shape (n_components, n_features, n_features)
        For 'tied': shape (n_features, n_features)
        For 'diag': shape (n_components, n_features)
        For 'spherical': shape (n_components,)
    """

    def single_inv_chol(cov: Array) -> Array:
        cov_chol = jnp.linalg.cholesky(cov)
        ident = jnp.eye(cov.shape[-1], dtype=cov.dtype)
        return jax.scipy.linalg.solve_triangular(cov_chol, ident, lower=True).T

    if covariance_type == "full":
        return jax.vmap(single_inv_chol)(covariances)
    if covariance_type == "tied":
        return single_inv_chol(covariances)
    # diag / spherical
    # Clip to a positive floor so the reciprocal-sqrt precision stays finite
    # inside JIT (a Python `if`/raise on a traced value is not allowed here).
    # NOTE: this deliberately diverges from sklearn, which *raises* when a
    # variance is <= 0. Here a collapsed component (variance clipped up from
    # <=0) yields a large-but-finite precision (~1e5) instead of an error, so
    # the diag/spherical paths stay robust; increase reg_covar if a component
    # is genuinely collapsing. The full/tied paths surface singular covariances
    # as a NaN lower bound, which `fit` reports with an actionable error.
    covariances = jnp.clip(covariances, min=1e-10, max=None)
    return 1.0 / jnp.sqrt(covariances)


def _compute_log_det_cholesky(
    matrix_chol: Array,
    covariance_type: CovType,
    n_features: int | Array,
) -> Array:
    """
    Compute log-determinant of precision matrices from their Cholesky factors.

    Parameters
    ----------
    matrix_chol : Array
        For 'full': shape (n_components, n_features, n_features)
        For 'tied': shape (n_features, n_features)
        For 'diag': shape (n_components, n_features)
        For 'spherical': shape (n_components,)
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization.
    n_features : int or Array
        Number of features (D), a scalar.

    Returns
    -------
    log_det_precision : Array, shape (n_components,)
        Per-component log|Precision|.
        For 'tied', the scalar log-det is broadcast conceptually.
    """
    if covariance_type == "full":
        return jnp.sum(jnp.log(jnp.diagonal(matrix_chol, axis1=-2, axis2=-1)), axis=1)
    if covariance_type == "tied":
        return jnp.sum(jnp.log(jnp.diag(matrix_chol)))
    if covariance_type == "diag":
        return jnp.sum(jnp.log(matrix_chol), axis=1)
    # spherical
    return n_features * jnp.log(matrix_chol)


@partial(jax.jit, static_argnames=("covariance_type",))
def _estimate_gaussian_parameters(
    X: Array,
    resp_unweighted: Array,
    reg_covar: float,
    covariance_type: CovType,
    sample_weight: Array | None = None,
) -> tuple[Array, Array, Array]:
    """
    Compute (nk, means, covariances) given responsibilities and optional sample weights.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Input data.
    resp_unweighted : Array, shape (n_samples, n_components)
        Responsibilities before applying per-sample weights.
    reg_covar : float
        Diagonal regularization added to covariance(s).
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization.
    sample_weight : Array | None, shape (n_samples,), default=None
        Nonnegative per-sample weights. If provided, effective responsibilities
        become r'[i,k] = sample_weight[i] * resp_unweighted[i,k].

    Returns
    -------
    nk : Array, shape (n_components,)
        Effective component counts after weighting.
    means : Array, shape (n_components, n_features)
        Component means.
    covariances : Array
        Covariances with shape depending on `covariance_type`:
            'full'      -> (n_components, n_features, n_features)
            'tied'      -> (n_features, n_features)
            'diag'      -> (n_components, n_features)
            'spherical' -> (n_components,)
    """
    if sample_weight is None:
        resp = resp_unweighted
    else:
        resp = resp_unweighted * sample_weight[:, None]

    # Cast: under NumPy 1.x, 10 * a float32 eps is a float64 scalar.
    eps = jnp.asarray(10 * finfo(X.dtype).eps, dtype=X.dtype)
    nk = resp.sum(axis=0) + eps  # (K,)
    means = (
        jnp.matmul(resp.T, X, precision=jax.lax.Precision.HIGHEST) / nk[:, jnp.newaxis]
    )  # (K, D)

    estimator = {
        "full": _estimate_gaussian_covariances_full,
        "tied": _estimate_gaussian_covariances_tied,
        "diag": _estimate_gaussian_covariances_diag,
        "spherical": _estimate_gaussian_covariances_spherical,
    }[covariance_type]
    covariances = estimator(resp, X, nk, means, reg_covar)
    return nk, means, covariances


@partial(jax.jit, static_argnames=("covariance_type",))
def estimate_log_gaussian_prob(
    X: Array,
    means: Array,
    precisions_chol: Array,
    covariance_type: CovType,
    n_features: int | Array | None = None,
) -> Array:
    """
    Log Gaussian probabilities for all samples/components.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    means : Array, shape (n_components, n_features)
        Component means.
    precisions_chol : Array
        For 'full': shape (n_components, n_features, n_features)
        For 'tied': shape (n_features, n_features)
        For 'diag': shape (n_components, n_features)
        For 'spherical': shape (n_components,)
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization of ``precisions_chol``.
    n_features : int or Array, optional
        The components' own feature count, a scalar, when the trailing
        features of ``X`` and ``means`` are padding: zero, with unit,
        uncorrelated precisions, so that they add exactly zero to every
        Mahalanobis distance. The normalizer and the spherical
        log-determinant count ``n_features`` features. By default every
        feature.

    Returns
    -------
    log_prob : Array, shape (n_samples, n_components)
    """
    if X.ndim != 2 or means.ndim != 2 or X.shape[1] != means.shape[1]:
        msg = "X and means must be 2-D with matching feature dimensions"
        raise ValueError(msg)
    n_components, width = means.shape
    # Validate every parameterization here: 'full'/'tied' would otherwise fail
    # deep inside solve_triangular with a shape message that names neither the
    # covariance type nor the expected layout.
    expected_precision_shape = {
        "full": (n_components, width, width),
        "tied": (width, width),
        "diag": (n_components, width),
        "spherical": (n_components,),
    }[covariance_type]
    if tuple(precisions_chol.shape) != expected_precision_shape:
        msg = (
            f"precisions_chol for covariance_type='{covariance_type}' must have "
            f"shape {expected_precision_shape}, got {tuple(precisions_chol.shape)}"
        )
        raise ValueError(msg)

    if covariance_type == "full":

        def comp_full(args: tuple[Array, Array]) -> Array:
            # Sequential over components so only one (N, D) block is live; a
            # vmap here would batch (X - mu) and materialize the full (K, N, D)
            # array. This is the E-step and runs on every fit iteration and
            # every predict/score call, so the peak matters most here.
            # Benchmarked: vmap is only faster on small data; at D=32, N=500k it is
            # ~3x slower (the multi-GB (K, N, D) intermediate) and OOMs on GPU. Keep
            # lax.map.
            mu, R = args
            Y = jnp.matmul(X - mu, R, precision=jax.lax.Precision.HIGHEST)  # (N, D)
            return jnp.sum(Y * Y, axis=1)  # (N,)

        maha = jax.lax.map(comp_full, (means, precisions_chol)).T
    elif covariance_type == "tied":

        def comp_tied(mu: Array) -> Array:
            # Sequential over components as in the 'full' branch above; a
            # batched (X[None] - means[:, None]) would materialize (K, N, D).
            Yk = jnp.matmul(
                X - mu, precisions_chol, precision=jax.lax.Precision.HIGHEST
            )  # (N, D)
            return jnp.sum(Yk * Yk, axis=1)  # (N,)

        maha = jax.lax.map(comp_tied, means).T
    else:  # diag / spherical
        # Center on each component's own mean before squaring: the matmul
        # expansion |x|^2 - 2 x.mu + |mu|^2 cancels catastrophically whenever
        # |mu| >> sigma, and centering on a shared point only removes a common
        # offset, not the separation between tight, distant components. XLA
        # fuses the broadcast into the minor-axis reduction, so no (N, K, D)
        # buffer is allocated (0 bytes of compiled scratch; N=100k, K=32, CPU).
        centered = X[:, None, :] - means[None, :, :]  # (N, K, D), fused
        if covariance_type == "diag":
            # precisions_chol holds per-feature inverse standard deviations.
            centered = centered * precisions_chol[None, :, :]
            maha = jnp.sum(centered * centered, axis=-1)  # (N, K)
        else:
            # One inverse standard deviation per component: scale after the
            # reduction (1.2-1.5x faster than inside it).
            maha = jnp.sum(centered * centered, axis=-1) * precisions_chol**2

    if n_features is None:
        n_features = width
    log_det = _compute_log_det_cholesky(precisions_chol, covariance_type, n_features)
    return cast(Array, -0.5 * (n_features * jnp.log(2.0 * jnp.pi) + maha) + log_det)


def _estimate_weighted_log_prob(
    X: Array,
    means: Array,
    precisions_chol: Array,
    covariance_type: CovType,
    weights: Array,
) -> Array:
    """
    Weighted log-probabilities (log p(x|z=k) + log pi_k).

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    means : Array, shape (n_components, n_features)
        Component means.
    precisions_chol : Array
        See `estimate_log_gaussian_prob`.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization of ``precisions_chol``.
    weights : Array, shape (n_components,)
        Mixture weights summing to 1.

    Returns
    -------
    weighted_log_prob : Array, shape (n_samples, n_components)
    """
    return cast(
        Array,
        estimate_log_gaussian_prob(X, means, precisions_chol, covariance_type)
        + jnp.log(weights),
    )


@partial(jax.jit, static_argnames=("covariance_type",))
def estimate_log_prob_resp(
    X: Array,
    means: Array,
    precisions_chol: Array,
    covariance_type: CovType,
    weights: Array,
) -> tuple[Array, Array]:
    """
    Compute per-sample log p(x) and log responsibilities.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    means : Array, shape (n_components, n_features)
        Component means.
    precisions_chol : Array
        See `estimate_log_gaussian_prob`.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization of ``precisions_chol``.
    weights : Array, shape (n_components,)
        Mixture weights.

    Returns
    -------
    log_prob_norm : Array, shape (n_samples,)
        Log marginal likelihood per sample.
    log_responsibilities : Array, shape (n_samples, n_components)
        Log responsibilities per sample/component.
    """
    wlp = _estimate_weighted_log_prob(
        X, means, precisions_chol, covariance_type, weights
    )
    log_prob_norm = jax.nn.logsumexp(wlp, axis=1)
    log_resp = wlp - log_prob_norm[:, jnp.newaxis]
    return log_prob_norm, log_resp


# ---------------------------------------------------------------------
# EM helpers
# ---------------------------------------------------------------------
def _e_step_func(
    X: Array, params: Params, covariance_type: CovType
) -> tuple[Array, Array]:
    """
    E-step helper.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    params : tuple(weights, means, covariances)
        weights : Array, shape (n_components,)
        means : Array, shape (n_components, n_features)
        covariances : Array, shape depends on covariance_type
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization of ``params``.

    Returns
    -------
    log_prob_norm : Array, shape (n_samples,)
    log_resp : Array, shape (n_samples, n_components)
    """
    weights, means, covariances = params
    precisions_chol = compute_precision_cholesky(covariances, covariance_type)
    return cast(
        tuple[Array, Array],
        estimate_log_prob_resp(X, means, precisions_chol, covariance_type, weights),
    )


def _m_step_func(
    X: Array,
    log_resp: Array,
    reg_covar: float,
    covariance_type: CovType,
    sample_weight: Array | None = None,
) -> Params:
    """
    M-step helper.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    log_resp : Array, shape (n_samples, n_components)
        Log responsibilities.
    reg_covar : float
        Covariance regularization.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization to estimate.
    sample_weight : Array | None, shape (n_samples,), default=None
        Per-sample weights; unweighted when None.

    Returns
    -------
    params : tuple(weights, means, covariances)
        weights : Array, shape (n_components,)
        means : Array, shape (n_components, n_features)
        covariances : Array, shape depends on covariance_type
    """
    nk, means, covariances = _estimate_gaussian_parameters(
        X, jnp.exp(log_resp), reg_covar, covariance_type, sample_weight
    )
    # nk carries the small empty-component guard; dividing by the sum of the
    # guarded counts keeps the mixture weights summing to exactly one.
    weights = nk / jnp.sum(nk)
    return (weights, means, covariances)


@partial(jax.jit, static_argnames=("covariance_type",))
def _em_fit_while_loop(
    X: Array,
    init_params: Params,
    tol: float | Array,
    max_iter: int,
    reg_covar: float,
    covariance_type: CovType,
    sample_weight: Array | None = None,
) -> tuple[Params, Array, Array, Array]:
    """
    Run EM with a while_loop until convergence.

    Parameters
    ----------
    X : Array, shape (n_samples, n_features)
        Samples.
    init_params : tuple(weights, means, covariances)
        Initial mixture parameters.
    tol : float
        Convergence tolerance on improvement of average lower bound.
    max_iter : int
        Maximum EM iterations.
    reg_covar : float
        Covariance regularization.
    covariance_type : {'full', 'tied', 'diag', 'spherical'}
        Covariance parameterization.
    sample_weight : Array | None, shape (n_samples,), default=None
        Per-sample weights; unweighted when None.

    Returns
    -------
    final_params : tuple(weights, means, covariances)
    final_lb : Array, shape ()
        Final average log likelihood (weighted when sample_weight is given),
        evaluated before the final M-step, not at final_params.
    final_i : Array, shape ()
        Number of iterations run.
    converged : Array, shape ()
        Boolean scalar (True if converged).
    """
    tol = jnp.asarray(tol, dtype=X.dtype)
    # Loop-invariant: normalize once here rather than on every iteration. The
    # weights are not assumed to average one because this is a public jitted
    # entry point that callers may reach with arbitrary positive weights.
    normalized_weight = (
        None if sample_weight is None else sample_weight / jnp.sum(sample_weight)
    )

    state0 = (
        init_params,  # params
        jnp.array(-jnp.inf, dtype=X.dtype),  # prev lower bound
        jnp.array(jnp.inf, dtype=X.dtype),  # delta
        jnp.array(0, dtype=jnp.int32),  # iter
    )

    def cond_fun(state: tuple[Params, Array, Array, Array]) -> Array:
        _, _, delta, i = state
        return jnp.logical_and(i < max_iter, delta > tol)

    def body_fun(
        state: tuple[Params, Array, Array, Array],
    ) -> tuple[Params, Array, Array, Array]:
        params, prev_lb, _, i = state
        log_prob_norm, log_resp = _e_step_func(X, params, covariance_type)
        new_params = _m_step_func(
            X, log_resp, reg_covar, covariance_type, sample_weight
        )
        # The objective describes params at the E-step, before this M-step.
        # Use the same sample weights as fitting for stopping and restart choice.
        lb = (
            jnp.mean(log_prob_norm)
            if normalized_weight is None
            else jnp.sum(log_prob_norm * normalized_weight)
        )
        delta = jnp.abs(lb - prev_lb)
        return (new_params, lb, delta, i + 1)

    final_params, final_lb, final_delta, final_i = jax.lax.while_loop(
        cond_fun, body_fun, state0
    )
    # The loop exits only when delta <= tol (converged) or i >= max_iter
    # (exhausted). Basing `converged` on the delta condition alone correctly
    # reports convergence even when it is reached on the final allowed
    # iteration (final_i == max_iter); the prior `final_i < max_iter` test
    # mislabeled that boundary case as non-converged.
    converged = final_delta <= tol
    return final_params, final_lb, final_i, converged


@partial(jax.jit, static_argnames=("covariance_type",))
def _em_fit_checked(
    X: Array,
    init_params: Params,
    tol: float | Array,
    max_iter: int,
    reg_covar: float,
    covariance_type: CovType,
    sample_weight: Array | None = None,
) -> tuple[Params, Array, Array, Array, Array, Array]:
    """Run EM, then factor the fitted precisions and check them, in one executable.

    One compiled program per shape, instead of separate ones for the loop, the
    precision factors and the finiteness check.

    Parameters
    ----------
    X, init_params, tol, max_iter, reg_covar, covariance_type, sample_weight
        As in ``_em_fit_while_loop``.

    Returns
    -------
    final_params : tuple(weights, means, covariances)
    precisions_chol : Array
        Cholesky factors of the fitted precisions; shape depends on
        ``covariance_type`` (see ``compute_precision_cholesky``).
    final_lb, final_i, converged : Array, shape ()
        As in ``_em_fit_while_loop``.
    finite : Array, shape ()
        True if the lower bound, the parameters and the precision factors are
        all finite. A singular covariance makes them NaN.
    """
    final_params, final_lb, final_i, converged = _em_fit_while_loop(
        X, init_params, tol, max_iter, reg_covar, covariance_type, sample_weight
    )
    precisions_chol = compute_precision_cholesky(final_params[2], covariance_type)
    finite = jnp.all(
        jnp.stack(
            [
                jnp.all(jnp.isfinite(value))
                for value in (final_lb, *final_params, precisions_chol)
            ]
        )
    )
    return final_params, precisions_chol, final_lb, final_i, converged, finite


def _zero_weight_padded(
    sample_weight: np.ndarray,
    X: ArrayLike,
    *,
    min_padded_samples: int = 0,
) -> tuple[Array, Array]:
    """Rows padded to a few sizes with zero-weight copies of the first row, uploaded.

    The rows a weighted fit keeps change with its weights, so refits during EM
    would otherwise compile for every new count. Zero-weight rows add nothing
    to any weighted sum, and copying a kept row keeps their log likelihoods
    finite.

    Parameters
    ----------
    sample_weight : np.ndarray, shape (n_samples,)
        Per-sample weights.
    X : array_like, shape (n_samples, n_features)
        Samples, padded the same way as ``sample_weight``.
    min_padded_samples : int, default=0
        Pad to the size ``max(n_samples, min_padded_samples)`` pads to, so fits
        of different sizes padded with one value share one size.

    Returns
    -------
    sample_weight : Array, shape (n_padded,)
        Zero for padding rows.
    X : Array, shape (n_padded, n_features)
    """
    n_padded = padded_sample_count(max(len(sample_weight), min_padded_samples))
    return (
        jax.device_put(pad_rows(sample_weight, n_padded)),
        jax.device_put(_first_row_padded(X, n_padded)),
    )


def _first_row_padded(array: ArrayLike, n_padded: int) -> np.ndarray:
    """``array``'s rows and copies of its first row up to ``n_padded``, on the host.

    The rows ``_zero_weight_padded`` gives each array.

    Parameters
    ----------
    array : array_like, shape (n_samples, ...)
        Rows to pad.
    n_padded : int
        Row count after padding, at least ``n_samples``.

    Returns
    -------
    padded : np.ndarray, shape (n_padded, ...)
        ``array`` itself when it needs no padding.
    """
    array = np.asarray(array)
    n_padding = n_padded - array.shape[0]
    if n_padding == 0:
        return array
    return np.concatenate(
        [array, np.broadcast_to(array[:1], (n_padding, *array.shape[1:]))]
    )


def _em_inputs(
    X: ArrayLike, sample_weight: np.ndarray | None, min_padded_samples: int = 0
) -> tuple[Array | None, Array]:
    """``(sample_weight, X)`` on the device as EM and the initial estimate take them.

    Uploaded once per fit, with ``jax.device_put``: on JAX 0.12
    ``jnp.asarray`` compiles a staging program for every new shape. A weighted
    fit's rows are padded by ``_zero_weight_padded``; an unweighted fit's are
    not padded.

    Parameters
    ----------
    X : array_like, shape (n_samples, n_features)
        The fitted rows.
    sample_weight : np.ndarray | None, shape (n_samples,)
        Their weights, or None for an unweighted fit.
    min_padded_samples : int, default=0
        See ``_zero_weight_padded``.

    Returns
    -------
    sample_weight : Array | None, shape (n_padded,)
    X : Array, shape (n_padded, n_features)
    """
    if sample_weight is None:
        return None, jax.device_put(X)
    return _zero_weight_padded(sample_weight, X, min_padded_samples=min_padded_samples)


def _effective_weight_mask(
    sample_weight: np.ndarray, dtype: np.typing.DTypeLike
) -> np.ndarray:
    """
    Rows whose weight is large enough for ``fit`` to treat as data.

    ``fit`` rescales the positive weights to mean one, and the M-step adds a
    ``10 * eps`` guard (eps of ``dtype``) to every component count. A row whose
    rescaled weight is below that guard contributes less to any component than
    the guard itself: a component seeded by it is effectively empty, and its
    mean collapses toward the origin. Such rows are treated as zero weight.
    Together they hold less than ``10 * eps`` of the total weight (each is
    below ``10 * eps`` and the rescaled weights sum to the number of positive
    rows), so dropping them is below the dtype's resolution of the fit.

    Parameters
    ----------
    sample_weight : np.ndarray, shape (n_samples,)
        Nonnegative, finite per-sample weights.
    dtype : np.typing.DTypeLike
        Floating dtype the weights are fitted in (the feature dtype of ``X``).

    Returns
    -------
    keep : np.ndarray, shape (n_samples,)
        Boolean mask of the rows ``fit`` trains on. All False when no weight is
        positive; the largest weight is always kept otherwise.
    """
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    maximum = float(np.max(sample_weight, initial=0.0))
    if maximum <= 0.0:
        return np.zeros(sample_weight.shape, dtype=bool)
    # Divide by the maximum first so the sum cannot overflow for huge weights.
    ratio = sample_weight / maximum
    mean_one = ratio * (np.count_nonzero(ratio) / np.sum(ratio))
    return np.asarray(mean_one >= 10 * np.finfo(dtype).eps, dtype=bool)


def effective_sample_count(
    X: Array | np.ndarray, sample_weight: np.ndarray | None
) -> int:
    """Return the number of rows ``GaussianMixtureModel.fit`` trains on for ``X``.

    Callers that size ``n_components`` before fitting must count with the dtype
    of the array actually fitted, since the zero-weight cutoff depends on it.

    Parameters
    ----------
    X : Array | np.ndarray, shape (n_samples, n_features)
        The exact array that will be passed to ``fit``.
    sample_weight : np.ndarray | None, shape (n_samples,)
        Nonnegative, finite per-sample weights, or None for an unweighted fit.

    Returns
    -------
    n_effective : int
        ``n_samples`` when ``sample_weight`` is None, otherwise the number of
        rows kept by the zero-weight cutoff.
    """
    if sample_weight is None:
        return int(X.shape[0])
    dtype = jax.dtypes.canonicalize_dtype(X.dtype)
    return int(np.count_nonzero(_effective_weight_mask(sample_weight, dtype)))


# ---------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------
@dataclass
class GaussianMixtureModel:
    """
    Gaussian Mixture Model (GMM) with EM in JAX.

    Parameters
    ----------
    n_components : int
        Number of mixture components (K).
    covariance_type : {'full', 'tied', 'diag', 'spherical'}, default='full'
        Covariance parameterization.
    tol : float, default=1e-3
        Convergence threshold on average lower bound improvement.
    reg_covar : float, default=1e-6
        Nonnegative regularization added to diagonal(s) of covariance(s).
    max_iter : int, default=100
        Maximum number of EM iterations.
    n_init : int, default=1
        Number of EM restarts; best run by average lower bound is kept.
    init_params : {'kmeans', 'random'}, default='kmeans'
        Initialization strategy.
        - 'kmeans' runs sklearn.KMeans and converts labels to responsibilities.
        - 'random' draws soft random responsibilities.
    kmeans_init : {'k-means++', 'random'}, default='k-means++'
        KMeans center init scheme (used if init_params='kmeans').
    kmeans_n_init : int, default=1
        KMeans restarts (used if init_params='kmeans').
    random_state : int | None, default=None
        Random seed used in KMeans/k-means++ and random responsibilities. When
        set, a refit of the same input reproduces the fit bit for bit on CPU;
        the KMeans initialization then runs on a single OpenMP thread.
    weights_init : Array | None, shape (n_components,), default=None
        User-provided initial mixture weights.
    means_init : Array | None, shape (n_components, n_features), default=None
        User-provided initial means.
    covariances_init : Array | None, shape depends on covariance_type, default=None
        User-provided initial covariances.

    Attributes
    ----------
    weights_ : Array, shape (n_components,)
        Learned mixture weights.
    means_ : Array, shape (n_components, n_features)
        Learned component means.
    covariances_ : Array
        Learned covariances:
            'full'      -> (n_components, n_features, n_features)
            'tied'      -> (n_features, n_features)
            'diag'      -> (n_components, n_features)
            'spherical' -> (n_components,)
    precisions_chol_ : Array
        Cholesky of precision matrices with matching shapes.
    converged_ : bool
        True if convergence criteria were met.
    n_iter_ : int
        Number of EM iterations run in the best restart.
    lower_bound_ : float
        Best average log likelihood across restarts, weighted when fitting with
        sample_weight. Evaluated before the best restart's final M-step.
    """

    n_components: int
    covariance_type: CovType = "full"
    tol: float = 1e-3
    reg_covar: float = 1e-6
    max_iter: int = 100
    n_init: int = 1
    init_params: Literal["kmeans", "random"] = "kmeans"
    kmeans_init: Literal["k-means++", "random"] = "k-means++"
    kmeans_n_init: int = 1
    random_state: int | None = None

    weights_init: Array | None = None
    means_init: Array | None = None
    covariances_init: Array | None = None

    weights_: Array | None = field(init=False, default=None)
    means_: Array | None = field(init=False, default=None)
    covariances_: Array | None = field(init=False, default=None)
    precisions_chol_: Array | None = field(init=False, default=None)
    converged_: bool | None = field(init=False, default=None)
    n_iter_: int | None = field(init=False, default=None)
    lower_bound_: float | None = field(init=False, default=None)

    # ----------------- Validation & conversion -----------------
    def __post_init__(self) -> None:
        # Import locally to avoid circular dependency:
        # gmm.py -> exceptions.py (if at top level, would create cycle through likelihoods/__init__.py)
        from non_local_detector._validation import ensure_probability_distribution
        from non_local_detector.exceptions import ValidationError

        if self.n_components <= 0:
            msg = "Number of GMM components must be positive"
            raise ValidationError(
                msg,
                expected="n_components > 0",
                got=f"n_components = {self.n_components}",
                hint="Use at least 1 component for the Gaussian mixture",
                example="    GaussianMixture(n_components=3, ...)",
            )
        if self.covariance_type not in ["full", "tied", "diag", "spherical"]:
            msg = "Invalid covariance type for GMM"
            raise ValidationError(
                msg,
                expected="One of: 'full', 'tied', 'diag', 'spherical'",
                got=f"covariance_type = '{self.covariance_type}'",
                hint="Use 'full' for full covariance matrices, 'tied' for shared covariance, 'diag' for diagonal, or 'spherical' for single variance",
                example="    GaussianMixture(covariance_type='full', ...)",
            )
        if self.tol < 0:
            msg = "Convergence tolerance must be non-negative"
            raise ValidationError(
                msg,
                expected="tol >= 0",
                got=f"tol = {self.tol}",
                hint="Use a small positive value like 1e-4 for stricter convergence",
                example="    GaussianMixture(tol=1e-4, ...)",
            )
        if self.reg_covar < 0:
            msg = "Covariance regularization must be non-negative"
            raise ValidationError(
                msg,
                expected="reg_covar >= 0",
                got=f"reg_covar = {self.reg_covar}",
                hint="Use a small positive value like 1e-6 to prevent singular covariance matrices",
                example="    GaussianMixture(reg_covar=1e-6, ...)",
            )
        if self.max_iter <= 0:
            msg = "Maximum iterations must be positive"
            raise ValidationError(
                msg,
                expected="max_iter > 0",
                got=f"max_iter = {self.max_iter}",
                hint="Increase max_iter to allow more time for convergence",
                example="    GaussianMixture(max_iter=1000, ...)",
            )
        if self.n_init <= 0:
            msg = "Number of initializations must be positive"
            raise ValidationError(
                msg,
                expected="n_init > 0",
                got=f"n_init = {self.n_init}",
                hint="Use multiple initializations (e.g., 10) to find better solutions",
                example="    GaussianMixture(n_init=10, ...)",
            )

        if self.weights_init is not None:
            self.weights_init = jnp.asarray(self.weights_init)
            if self.weights_init.shape != (self.n_components,):
                msg = "weights_init has the wrong shape"
                raise ValidationError(
                    msg,
                    expected=f"shape ({self.n_components},)",
                    got=f"shape {tuple(self.weights_init.shape)}",
                    hint="Provide one initial mixture weight per component",
                    example="    GaussianMixture(n_components=3, weights_init=[0.2, 0.3, 0.5])",
                )
            if _has_negative_or_nonfinite(self.weights_init):
                # Caught here so a bad weight is diagnosed accurately: a negative
                # or NaN weight would otherwise produce jnp.log(weights) = NaN
                # deep in EM and be misreported as a singular covariance.
                msg = "weights_init must be finite and nonnegative"
                raise ValidationError(
                    msg,
                    expected="all weights_init >= 0 and finite",
                    got=f"weights_init = {np.asarray(self.weights_init)}",
                    hint="Mixture weights are probabilities; they cannot be negative or NaN",
                    example="    GaussianMixture(n_components=3, weights_init=[0.2, 0.3, 0.5])",
                )
            ensure_probability_distribution(self.weights_init, "weights_init")
        if self.means_init is not None:
            self.means_init = jnp.asarray(self.means_init)
            if (
                self.means_init.ndim != 2
                or self.means_init.shape[0] != self.n_components
            ):
                msg = "means_init has the wrong shape"
                raise ValidationError(
                    msg,
                    expected=f"shape ({self.n_components}, n_features)",
                    got=f"shape {tuple(self.means_init.shape)}",
                    hint="Provide one initial mean vector per component",
                    example="    means_init = np.zeros((n_components, n_features))",
                )
        if self.covariances_init is not None:
            # Feature-dependent shape is validated at fit time (needs n_features).
            self.covariances_init = jnp.asarray(self.covariances_init)

    def _supplied_params(self) -> tuple[Array, Array, Array] | None:
        """(weights, means, covariances) if all are user-initialized, else None."""
        if (
            self.weights_init is not None
            and self.means_init is not None
            and self.covariances_init is not None
        ):
            return self.weights_init, self.means_init, self.covariances_init
        return None

    # ----------------- Public API -----------------
    def _validate_fit_inputs(
        self, X: np.ndarray, sample_weight: np.ndarray | None
    ) -> np.ndarray | None:
        """
        Validate fit inputs whose constraints depend on ``X``, and select rows.

        Checks that ``sample_weight`` (if given) is finite, nonnegative, and has
        one entry per sample, that ``X`` is 2-D and that the rows ``fit`` will
        train on are finite, that those rows still cover every component, and
        that any user-provided init array agrees with ``X``'s number of
        features. Construction-time constraints (component counts,
        ``weights_init`` sum) are enforced in ``__post_init__``.

        The weights are validated before ``X``'s finiteness because ``fit``
        trains only on the rows this method keeps: a NaN in a row that carries
        no usable weight is not part of the fitted data and must not reject it.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Samples, as ``host_floating`` gives them.
        sample_weight : np.ndarray | None, shape (n_samples,)
            Per-sample weights, or None for unweighted fitting.

        Returns
        -------
        keep : np.ndarray | None, shape (n_samples,)
            Boolean mask of the rows ``fit`` trains on, or None when
            ``sample_weight`` is None (every row is kept).

        Raises
        ------
        ValidationError
            If any input is inconsistent.
        """
        from non_local_detector.exceptions import ValidationError

        if X.ndim != 2:
            msg = "X must be a 2-D (n_samples, n_features) array"
            raise ValidationError(
                msg,
                expected="X.ndim == 2",
                got=f"X.ndim = {X.ndim}, shape {tuple(X.shape)}",
                hint="Reshape X so each row is one sample's feature vector",
                example="    X = X.reshape(n_samples, n_features)",
            )
        n_samples, n_features = X.shape

        keep = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight)
            if sw.shape != (n_samples,):
                msg = "sample_weight has the wrong length"
                raise ValidationError(
                    msg,
                    expected=f"shape ({n_samples},) matching X's rows",
                    got=f"shape {tuple(sw.shape)}",
                    hint="Provide one nonnegative weight per sample in X",
                    example="    model.fit(X, key, sample_weight=np.ones(len(X)))",
                )
            if not np.all(np.isfinite(sw)) or np.any(sw < 0):
                msg = "sample_weight must be finite and nonnegative"
                raise ValidationError(
                    msg,
                    expected="all sample_weight >= 0 and finite",
                    got=f"min = {float(np.min(sw)):.6g}, "
                    f"all_finite = {bool(np.all(np.isfinite(sw)))}",
                    hint="Remove or zero out negative/NaN weights before fitting",
                    example="    sample_weight = np.clip(sample_weight, 0.0, None)",
                )
            if not np.any(sw > 0):
                # An all-zero sample_weight has no effective data: dropping the
                # zero-weight rows in ``fit`` would leave no samples, and
                # KMeans/EM would then fail opaquely.
                msg = "sample_weight sums to 0 (no effective training data)"
                raise ValidationError(
                    msg,
                    expected="sum(sample_weight) > 0",
                    got="sum = 0",
                    hint="At least one sample must carry positive weight",
                    example="    sample_weight = np.ones(len(X))",
                )
            keep = _effective_weight_mask(sw, X.dtype)

        # Only the kept rows are fitted, so only they must be finite. Caught
        # here for a clear message; otherwise NaN/Inf surfaces either as an
        # opaque sklearn KMeans ValueError or as a NaN lower bound misreported
        # as a singular covariance.
        # A per-row flag, not a gathered copy of X, so a partly de-weighted fit
        # does not copy the kept rows twice (``fit`` gathers them once).
        if keep is None:
            all_finite = bool(np.all(np.isfinite(X)))
        else:
            all_finite = bool(np.all(np.all(np.isfinite(X), axis=1)[keep]))
        if not all_finite:
            msg = "X contains non-finite values"
            raise ValidationError(
                msg,
                expected="all entries of X with positive weight are finite",
                got="X has NaN or Inf entries",
                hint="Remove or impute NaN/Inf samples before fitting",
                example="    X = X[np.all(np.isfinite(X), axis=1)]",
            )

        # ``fit`` drops the rows this method excluded before initialization and
        # EM, so the rows that remain must still cover every component. Fewer
        # rows than components would otherwise reach sklearn KMeans as a raw
        # ValueError naming a sample count the caller never passed, or let
        # random initialization fit duplicate components silently. A full
        # warm start (every init array supplied) initializes from no data, so
        # EM may start from it on any nonempty batch.
        n_effective = n_samples if keep is None else int(np.count_nonzero(keep))
        if n_effective < self.n_components and self._supplied_params() is None:
            if keep is None:
                msg = "fewer samples than mixture components"
                raise ValidationError(
                    msg,
                    expected=f"at least n_components = {self.n_components} samples",
                    got=f"{n_samples} samples",
                    hint="Reduce n_components or supply more samples",
                    example="    model = GaussianMixtureModel(n_components=1)",
                )
            msg = "fewer positive-weight samples than mixture components"
            raise ValidationError(
                msg,
                expected=f"at least n_components = {self.n_components} samples "
                "with positive weight",
                got=f"{n_effective} of {n_samples} samples have usable positive "
                "weight (a weight below 10 * eps of the feature dtype, after "
                "rescaling the weights to mean one, counts as zero)",
                hint="Reduce n_components or supply more positive-weight samples",
                example="    model = GaussianMixtureModel(n_components=1)",
            )

        if self.means_init is not None and self.means_init.shape[1] != n_features:
            msg = "means_init feature dimension does not match X"
            raise ValidationError(
                msg,
                expected=f"means_init.shape == ({self.n_components}, {n_features})",
                got=f"shape {tuple(self.means_init.shape)}",
                hint="Each initial mean needs one entry per feature in X",
                example=f"    means_init has shape ({self.n_components}, {n_features})",
            )

        if self.covariances_init is not None:
            expected_shapes = {
                "full": (self.n_components, n_features, n_features),
                "tied": (n_features, n_features),
                "diag": (self.n_components, n_features),
                "spherical": (self.n_components,),
            }
            expected = expected_shapes[self.covariance_type]
            if tuple(self.covariances_init.shape) != expected:
                msg = (
                    "covariances_init shape is inconsistent with covariance_type and X"
                )
                raise ValidationError(
                    msg,
                    expected=f"shape {expected} for covariance_type='{self.covariance_type}'",
                    got=f"shape {tuple(self.covariances_init.shape)}",
                    hint="Match covariances_init to the covariance parameterization and n_features",
                    example=f"    covariance_type='{self.covariance_type}' expects {expected}",
                )

        return keep

    def _fitted_rows(
        self, X: np.ndarray, sample_weight: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Validate the inputs and return the rows and weights ``fit`` trains on.

        Nothing here depends on JAX's 64-bit setting, which is thread-local, so
        a worker thread selects the rows the caller's thread does.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Samples, as ``host_floating`` gives them.
        sample_weight : np.ndarray | None, shape (n_samples,)
            Per-sample weights, or None for unweighted fitting.

        Returns
        -------
        X : np.ndarray, shape (n_kept, n_features)
            The rows kept by the zero-weight cutoff; the input itself when
            every row is.
        sample_weight : np.ndarray | None, shape (n_kept,)
            Their weights rescaled to mean one, in ``X``'s dtype.

        Raises
        ------
        ValidationError
            If any input is inconsistent (see ``_validate_fit_inputs``).
        """
        keep = self._validate_fit_inputs(X, sample_weight)
        if keep is None:
            return X, None
        weights = np.asarray(sample_weight, dtype=np.float64)
        if not keep.all():
            X, weights = X[keep], weights[keep]
        # Divide by the maximum first, in float64: the rescaled sum is then
        # bounded by the number of samples, so even huge float64 weights
        # cannot overflow the sum used for the mean-one rescale. The
        # division also makes each weight's own magnitude irrelevant -- only
        # its ratio to the largest weight, which ``keep`` has already
        # bounded below. A new array, so the caller's weights are untouched.
        weights = weights / np.max(weights)
        weights *= X.shape[0] / np.sum(weights)
        return X, weights.astype(X.dtype)

    def _initial_kmeans_labels(
        self, X: np.ndarray, sample_weight: np.ndarray | None
    ) -> np.ndarray:
        """
        KMeans labels ``fit`` starts its first restart from.

        ``fit`` computes them itself unless it is given them. Computing them
        beforehand lets a caller with several models run their KMeans, which is
        host work, on several threads and still fit one model at a time on the
        device. Needs a set ``random_state``: without one KMeans draws from
        NumPy's global generator, whose state then depends on the threads'
        order.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            The samples ``fit`` will be given, as ``host_floating`` gives them.
        sample_weight : np.ndarray | None, shape (n_samples,)
            The weights ``fit`` will be given.

        Returns
        -------
        labels : np.ndarray, shape (n_kept,)
            One cluster index per row ``fit`` trains on (see ``_fitted_rows``).

        Raises
        ------
        ValidationError
            If ``fit`` would reject the samples or weights.
        """
        rows, weights = self._fitted_rows(X, sample_weight)
        return self._kmeans_labels(rows, self.random_state, weights)

    def fit(
        self,
        X: Array | np.ndarray,
        key: jax.Array,
        sample_weight: Array | np.ndarray | None = None,
        *,
        min_padded_samples: int = 0,
        _initial_labels: np.ndarray | None = None,
    ) -> GaussianMixtureModel:
        """
        Fit the model by EM.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Training data.
        key : jax.Array
            PRNG key, split into one key per restart. Random-responsibility
            inits draw from it (folded with `random_state` when that is set),
            as do the KMeans seeds of restarts after the first; the first
            KMeans restart is seeded by `random_state` alone when it is set.
        sample_weight : Array | np.ndarray | None, shape (n_samples,), default=None
            Nonnegative per-sample weights. They are rescaled to mean one
            before initialization and EM, so their common scale does not change
            the fit. A weight whose rescaled value is below ``10 * eps`` of the
            feature dtype (about 1.2e-6 for float32) is treated as zero: it
            weighs less than the empty-component guard, and such rows together
            carry under ``10 * eps`` of the total weight. Zero-weight rows are
            excluded from initialization and fitting, and only the kept rows
            are required to be finite. The convergence objective and restart
            ranking use the weighted average log likelihood.
        min_padded_samples : int, default=0
            A weighted fit pads its kept rows with zero-weight rows to one of
            a few sizes, so refits whose kept counts are close share a compiled
            EM. Pad as if there were at least this many kept rows, so that fits
            of different sizes given one value share one compiled EM too. The
            padding rows carry no weight; the fit changes only by
            floating-point rounding. Must be a nonnegative integer; it has no
            effect when ``sample_weight`` is None.
        _initial_labels : np.ndarray | None, shape (n_kept,)
            Internal: this model's ``_initial_kmeans_labels`` for ``X`` and
            ``sample_weight``, computed beforehand. Direct callers omit it.

        Returns
        -------
        self : GaussianMixtureModel
            The fitted model.

        Raises
        ------
        ValidationError
            If ``X`` is a NumPy masked array or not 2-D, a fitted row of
            ``X`` is non-finite, ``sample_weight`` is negative, all-zero or
            the wrong length, fewer rows are fitted than there are components
            (with or without ``sample_weight``) and not every init array is
            supplied, any user-provided init array is inconsistent with
            ``X``, or ``min_padded_samples`` is not a nonnegative integer.
        RuntimeError
            If every restart fails to produce a finite lower bound (e.g. a
            component's covariance became singular). The message names the
            likely cause and remedy.
        """
        min_padded_samples = validate_nonnegative_int(
            "min_padded_samples", min_padded_samples
        )

        # Convert, validate, select and pad on the host: there nothing compiles
        # for a new sample count, and JAX arithmetic cannot flush subnormal
        # weights to zero or narrow finite float64 weights to float32. EM sees
        # one padded upload. The count guards were applied to exactly the rows
        # EM will see, so the guards and the fitted data agree.
        X, sw = self._fitted_rows(
            host_floating(X),
            None if sample_weight is None else np.asarray(sample_weight),
        )

        best_lower_bound = -jnp.inf
        init_keys = jax.random.split(key, self.n_init)

        em_inputs = _em_inputs(X, sw, min_padded_samples)
        sw_em, X_em = em_inputs

        # Reset all fitted attributes so a refit cannot silently retain the
        # previous fit's parameters. If every init returns final_lb == -inf/NaN,
        # the `if final_lb > best_lower_bound` block below never fires; because
        # weights_ is now None the guard raises rather than reporting the stale
        # means/covariances from an earlier successful fit with
        # converged_=False, n_iter_=0.
        self.weights_ = None
        self.means_ = None
        self.covariances_ = None
        self.precisions_chol_ = None
        self.lower_bound_ = None
        self.converged_ = False
        self.n_iter_ = 0

        n_invalid = 0
        for i in range(self.n_init):
            params = self._initialize_parameters(
                X,
                init_keys[i],
                sample_weight=sw,
                init_index=i,
                em_inputs=em_inputs,
                labels=_initial_labels if i == 0 else None,
            )
            (final_w, final_m, final_S), final_precision, *scalars = _em_fit_checked(
                X_em,
                params,
                self.tol,
                self.max_iter,
                self.reg_covar,
                self.covariance_type,
                sw_em,
            )
            final_lb, n_iter, final_converged, valid_final = jax.device_get(scalars)

            # A singular covariance makes the Cholesky (and hence the lower
            # bound) NaN; NaN never beats best_lower_bound, so such a restart is
            # discarded. Count it to give an actionable error if all fail.
            if not valid_final:
                n_invalid += 1
                continue

            if final_lb > best_lower_bound:
                best_lower_bound = float(final_lb)
                self.weights_ = final_w
                self.means_ = final_m
                self.covariances_ = final_S
                self.precisions_chol_ = final_precision
                self.n_iter_ = int(n_iter)
                self.converged_ = bool(final_converged)

        self.lower_bound_ = float(best_lower_bound)
        if self.weights_ is None:
            if n_invalid:
                msg = (
                    "GMM fitting failed: a component's covariance became "
                    "singular, giving a non-finite log-likelihood. Increase "
                    "reg_covar above the float32 rounding of the covariances "
                    "(about feature_magnitude**2 * 1e-7, in squared feature "
                    "units), reduce n_components, or remove duplicate/degenerate "
                    "samples, then refit."
                )
                raise RuntimeError(msg)
            msg = (
                "GMM fitting failed: no restart produced a finite lower bound. "
                "Check X for NaN/Inf values or try a different initialization."
            )
            raise RuntimeError(msg)

        if n_invalid:
            warnings.warn(
                f"{n_invalid} of {self.n_init} GMM restarts were discarded: a "
                f"component's covariance became singular, giving a non-finite "
                f"lower bound or parameters. The fit keeps the best of the other "
                f"{self.n_init - n_invalid}. Increase reg_covar, reduce "
                f"n_components, or remove duplicate/degenerate samples so every "
                f"restart is usable.",
                NumericalWarning,
                stacklevel=user_stacklevel(),
            )

        if not self.converged_:
            warnings.warn(
                f"GaussianMixture did not converge within max_iter={self.max_iter} "
                f"iterations (best restart ran {self.n_iter_}). Final lower-bound "
                f"delta exceeded tol={self.tol:.3e}.",
                NumericalWarning,
                stacklevel=user_stacklevel(),
            )

        # diag/spherical variances are clamped up to a 1e-10 floor for a finite
        # precision (rather than raising like full/tied on a singular
        # covariance). Surface it so a collapsed component is not silent.
        if self.covariance_type in ("diag", "spherical") and (
            self.covariances_ is not None
            and bool(np.any(np.asarray(self.covariances_) <= 1e-10))
        ):
            warnings.warn(
                "GaussianMixture: a diag/spherical component variance hit the "
                "1e-10 floor (a collapsed/near-singular component); its precision "
                "was clamped rather than raised. Increase reg_covar or reduce "
                "n_components.",
                NumericalWarning,
                stacklevel=user_stacklevel(),
            )

        return self

    def _check_fitted(self) -> None:
        """Raise if the model is not fitted (predict/score need fitted params)."""
        if (
            self.weights_ is None
            or self.means_ is None
            or self.precisions_chol_ is None
        ):
            msg = "This GMM instance is not fitted yet."
            raise RuntimeError(msg)

    def predict(self, X: Array) -> Array:
        """
        Predict labels by maximum a posteriori component.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Data to label.

        Returns
        -------
        labels : Array, shape (n_samples,)
            Index of the most probable component of each sample.
        """
        return jnp.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X: Array) -> Array:
        """
        Posterior probabilities (responsibilities) per sample and component.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Data to score.

        Returns
        -------
        probs : Array, shape (n_samples, n_components)
            Posterior probability of each component for each sample.
        """
        self._check_fitted()
        _, log_resp = estimate_log_prob_resp(
            X, self.means_, self.precisions_chol_, self.covariance_type, self.weights_
        )
        return jnp.exp(log_resp)

    def score_samples(self, X: Array) -> Array:
        """
        Per-sample log-likelihood log p(x).

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Data to score.

        Returns
        -------
        log_likelihoods : Array, shape (n_samples,)
            Log density of the mixture at each sample.
        """
        self._check_fitted()
        log_likelihoods, _ = estimate_log_prob_resp(
            X, self.means_, self.precisions_chol_, self.covariance_type, self.weights_
        )
        return cast(Array, log_likelihoods)

    # ----------------- Initialization helpers -----------------
    def _kmeans_labels(
        self,
        X: np.ndarray,
        seed: int | None,
        sample_weight: np.ndarray | None,
    ) -> np.ndarray:
        """
        Cluster labels from sklearn KMeans, on the host.

        A seeded fit runs KMeans on a single OpenMP thread. With more threads
        scikit-learn merges per-thread partial sums in completion order, so the
        centers vary in their last bits between runs and a point near a
        cluster boundary can change label, which moves the whole EM fit.

        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Samples.
        seed : int | None
            KMeans's random state; None draws from NumPy's global generator.
        sample_weight : np.ndarray | None, shape (n_samples,)
            Relative sample weights for KMeans centers and initialization.

        Returns
        -------
        labels : np.ndarray, shape (n_samples,)
        """
        # Private, but scikit-learn has no public way to reach the threadpoolctl
        # controller it caches. ``threadpool_limits`` would build a new one,
        # which can deadlock on a thread pool (see ``_map_in_threads``).
        # Imported here so that its removal breaks only these fits, not
        # importing the package.
        from sklearn.utils.parallel import (  # type: ignore[import-untyped]
            _get_threadpool_controller,
        )

        single_thread = (
            nullcontext()
            if seed is None
            else _get_threadpool_controller().limit(limits=1, user_api="openmp")
        )
        with single_thread:
            km = KMeans(
                n_clusters=self.n_components,
                init=self.kmeans_init,
                n_init=self.kmeans_n_init,
                random_state=seed,
            ).fit(X, sample_weight=sample_weight)
        return cast(np.ndarray, km.labels_)

    def _initialize_random(self, X: Array | np.ndarray, key: jax.Array) -> Array:
        """
        Random soft responsibilities.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Samples.
        key : jax.Array
            PRNG key for the random responsibilities.

        Returns
        -------
        resp : Array, shape (n_samples, n_components)
        """
        if self.random_state is not None:
            key = jax.random.fold_in(key, self.random_state)
        n_samples, _ = X.shape
        rand_resp = jax.random.uniform(
            key, shape=(n_samples, self.n_components), dtype=X.dtype
        )
        return rand_resp / rand_resp.sum(axis=1, keepdims=True)

    def _initialize_kmeans_resp(
        self,
        X: Array | np.ndarray,
        key: jax.Array,
        init_index: int = 0,
        *,
        sample_weight: Array | np.ndarray | None = None,
        n_rows: int | None = None,
        labels: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        One-hot responsibilities from sklearn KMeans, on the host.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Samples.
        key : jax.Array
            Per-restart PRNG key. Used to derive a distinct KMeans seed for
            restarts beyond the first when ``random_state`` is set.
        init_index : int, default=0
            Index of the current restart within ``n_init``.
        sample_weight : Array | None, optional
            Relative sample weights for KMeans centers and initialization.
        n_rows : int, optional
            Rows of the result, at least ``n_samples``; the rows after the
            first ``n_samples`` repeat the first sample's label, as
            ``_zero_weight_padded`` pads ``X``. By default ``n_samples``.
        labels : np.ndarray, optional, shape (n_samples,)
            This restart's KMeans labels, if already computed.

        Returns
        -------
        resp : np.ndarray, shape (n_rows, n_components)
            In ``X``'s dtype.

        Notes
        -----
        Seeding rules keep single-init fits reproducible and byte-compatible
        while making multi-restart runs actually explore:

        - ``random_state is None``: pass ``None`` to KMeans, which draws from
          NumPy's global RNG and so already varies across restarts.
        - ``random_state`` set, ``init_index == 0``: use ``random_state``
          directly (the reproducible primary init).
        - ``random_state`` set, ``init_index > 0``: derive a distinct,
          reproducible seed from ``key`` so ``n_init`` restarts differ instead
          of repeating the primary init.
        """
        n_samples, _ = X.shape
        X_np = np.asarray(X)
        if self.random_state is None:
            seed: int | None = None
        elif init_index == 0:
            seed = self.random_state
        else:
            seed = int(
                jax.random.randint(
                    jax.random.fold_in(key, self.random_state),
                    (),
                    0,
                    jnp.iinfo(jnp.int32).max,  # type: ignore[no-untyped-call]  # jnp.iinfo is untyped
                )
            )
        if labels is None:
            labels = self._kmeans_labels(
                X_np,
                seed,
                None if sample_weight is None else np.asarray(sample_weight),
            )
        resp_np = np.zeros(
            (n_samples if n_rows is None else n_rows, self.n_components),
            dtype=X_np.dtype,
        )
        resp_np[np.arange(n_samples), labels] = 1.0
        resp_np[n_samples:, labels[0]] = 1.0
        return resp_np

    def _initialize_parameters(
        self,
        X: Array | np.ndarray,
        key: jax.Array,
        sample_weight: Array | np.ndarray | None = None,
        init_index: int = 0,
        *,
        em_inputs: tuple[Array | None, Array],
        labels: np.ndarray | None = None,
    ) -> Params:
        """
        Construct initial (weights, means, covariances).

        Responsibilities are built by the chosen init strategy and the
        (weights, means, covariances) estimated from them. Any user-provided
        init array overrides the corresponding estimate; the pieces the user
        does *not* supply keep their responsibility-based values (sklearn
        parity). Filling missing means/covariances from the resp-based init —
        rather than tiling the global mean / an identity — avoids a degenerate
        symmetry trap where all components start identical and EM can never
        separate them.

        Parameters
        ----------
        X : Array, shape (n_samples, n_features)
            Samples.
        key : jax.Array
            PRNG key for the initialization.
        sample_weight : Array | None, shape (n_samples,), default=None
            Per-sample weights; unweighted when None.
        init_index : int, default=0
            Index of the current restart within ``n_init``; forwarded to
            ``_initialize_kmeans_resp`` so restarts beyond the first get
            distinct KMeans seeds.
        em_inputs : tuple(Array | None, Array)
            ``_em_inputs(X, sample_weight)``: the rows EM runs on. The
            estimate runs on them too, with the responsibilities padded on
            the host the same way.
        labels : np.ndarray, optional, shape (n_samples,)
            This restart's KMeans labels, if already computed.

        Returns
        -------
        weights : Array, shape (n_components,)
        means : Array, shape (n_components, n_features)
        covariances : Array
            Shape depends on `covariance_type`.
        """
        # When every piece is user-supplied there is nothing to fill, so skip
        # the responsibility-based estimate (and the needless KMeans run).
        supplied = self._supplied_params()
        if supplied is not None:
            return supplied

        em_sample_weight, em_X = em_inputs
        resp: Array | np.ndarray
        if self.init_params == "kmeans":
            resp = self._initialize_kmeans_resp(
                X,
                key,
                init_index,
                sample_weight=sample_weight,
                n_rows=em_X.shape[0],
                labels=labels,
            )
        elif self.init_params == "random":
            resp = self._initialize_random(X, key)
            if em_sample_weight is not None:
                resp = _first_row_padded(resp, em_X.shape[0])
        else:
            msg = f"Unknown init_params: {self.init_params}"  # type: ignore[unreachable]  # runtime guard for a Literal-typed field
            raise ValueError(msg)

        nk, means_est, cov_est = _estimate_gaussian_parameters(
            em_X, resp, self.reg_covar, self.covariance_type, em_sample_weight
        )
        weights_est = nk / jnp.sum(nk)

        # Override only the pieces the user supplied; the rest keep their
        # resp-based values (sklearn parity, avoids the symmetry trap).
        weights = self.weights_init if self.weights_init is not None else weights_est
        means = self.means_init if self.means_init is not None else means_est
        covariances = (
            self.covariances_init if self.covariances_init is not None else cov_est
        )
        return weights, means, covariances
