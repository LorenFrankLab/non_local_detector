"""Clusterless mark-mixture GLM likelihood.

Each electrode's joint mark intensity is a sum over mark components,

    lambda_e(x, m) = sum_k lambda_ek(x) N(m; mu_ek, Sigma_ek),

where the components are a Gaussian mixture over the electrode's marks alone and
each ``lambda_ek(x)`` is a Poisson GLM rate map. The fit has two stages:

1.  **Marks.** A Dirichlet-process variational Bayes Gaussian mixture is fit to
    the electrode's training marks, with each spike counted by its encoding
    weight. The prior prunes components the marks do not support, so
    ``n_mark_components`` is an upper bound, not the number used.
2.  **Space.** Each spike is split between the components by its mark
    responsibilities, and each component's rate map is fit to those soft counts
    with occupancy as exposure. The maps use the sorted-spikes GLM's splines
    (along the branches of a track graph, or over position in 1-D), or in 2-D
    open fields, by default, the environment's smoothest eigenmodes
    (``rate_map_basis``). The position-cell sums and log-rate prior are also
    that GLM's (see ``fit_sorted_spikes_glm_encoding_model``).

Every rate the model reports is the fitted map clamped at the component's rate
cap, ``min(lambda_ek(x), rate_caps[e][k])``: the largest fitted rate over the
fit's training positions (see ``training_rate_caps``). A basis expansion can
extrapolate far above that where the fit had no data, such as unvisited bins
and the centers of edge bins. ``rate_coefficients`` hold the unclamped maps.

The marks are fit without position, so the mixture cannot place components on
the positions of scattered spikes, and the rate maps follow the track's topology
rather than linear position. As in the other clusterless likelihoods, every
spike's intensity also includes the background ``beta * q(m)`` (see
``mark_reference``).

Limitations:

- The responsibilities do not depend on position. Where two units' marks
  overlap, a component's soft counts mix their place fields, so
  position-specific mark differences are attenuated.
- Weights count as spikes in the mark mixture's prior: a fit whose weights sum
  to few spikes (a rarely occupied state in EM) supports fewer components.
"""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple, TypeAlias, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, DTypeLike
from scipy.linalg import block_diag
from scipy.special import logsumexp
from sklearn.cluster import KMeans  # type: ignore[import-untyped]
from threadpoolctl import threadpool_limits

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
    ValidationError,
)
from non_local_detector.likelihoods.clusterless_gmm import (
    DEFAULT_GMM_REG_COVAR,
    identity_padded,
)
from non_local_detector.likelihoods.clusterless_spikes import (
    ElectrodeSpikes,
    add_batched_electrode_spike_terms,
)
from non_local_detector.likelihoods.common import (
    LOCAL_SPIKE_BLOCK,
    LOG_RATE_EPS_HZ,
    SpikeBlocks,
    SpikeTimeOrder,
    as_array,
    as_arrays,
    environment_grid_fingerprint,
    fold_spike_blocks,
    get_position_at_time,
    log_bin_duration_evidence,
    mixture_block_passes,
    own_rows,
    pad_rows,
    padded_sample_count,
    padded_tile_count,
    prepare_decode_rows,
    require_position,
    select_spike_rows,
    shared_widths,
    snap_off_track_positions,
    stacked_electrode_terms,
    validate_encoding_contract,
    validate_finite,
    validate_population_lengths,
    validate_positive_int,
    validate_spike_feature_pair,
    weighted_mean_rate,
)
from non_local_detector.likelihoods.encoding_model import ClusterlessEncodingModel
from non_local_detector.likelihoods.gmm import estimate_log_gaussian_prob
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_rate,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    EigenmodeBasis,
    RateCapsKey,
    RateMapBasis,
    StencilDesign,
    TensorSplineBasis,
    TrackGraphBasis,
    _float64_context,
    _select_log_rate_prior,
    capped_rates,
    default_rate_map_basis,
    fit_prepared_rate_maps,
    glm_rates,
    host_rate_map_design,
    pad_rate_caps,
    prepare_rate_map_basis,
    rate_map_design,
    training_rate_caps,
)
from non_local_detector.time_edges import (
    _DecodeTimeGrid,
    decode_bin_centers,
    requires_time_edges,
)

__all__ = [
    "ClusterlessMarkGLMEncodingModel",
    "fit_clusterless_mark_glm_encoding_model",
    "predict_clusterless_mark_glm_log_likelihood",
]


# Variational components supported by fewer weighted spikes than this are
# dropped after the fit, and the remaining weights renormalized. A component the
# marks do not use keeps about one spike of prior mass but almost no
# responsibility, at any number of spikes.
_MIN_COMPONENT_SPIKES = 1.0

# The covariance prior is regularized when its smallest variance in any
# direction is below this fraction of ``reg_covar``. ``reg_covar`` is added to
# each component's empirical covariance, so marks that vary less than a
# thousandth of it in some direction carry no information there.
_SINGULAR_PRIOR_FRACTION = 1e-3

# The default cap on the spikes of a mark-mixture fit, and the spike count
# that smaller fits are padded to on an accelerator (``fit_mark_mixture``).
DEFAULT_MARK_FIT_MAX_SPIKES = 20_000

# Spikes whose mark responsibilities are held at once while soft counts are
# summed into position cells.
_SOFT_COUNT_BLOCK = 32768


@dataclass(frozen=True, eq=False)
class MarkMixture:
    """A fitted Gaussian mixture over one electrode's marks.

    Attributes
    ----------
    weights : np.ndarray, shape (n_components,)
        Mixture weights; they sum to 1.
    means : np.ndarray, shape (n_components, n_features)
    precisions_cholesky : np.ndarray, shape (n_components, n_features, n_features)
        Cholesky factors ``L`` of each component's precision, so that
        ``(m - mu) @ L`` is a standard normal (scikit-learn's convention).
    """

    weights: np.ndarray
    means: np.ndarray
    precisions_cholesky: np.ndarray

    @property
    def n_components(self) -> int:
        """Number of mixture components.

        Returns
        -------
        n_components : int
            Number of mixture components.
        """
        return len(self.weights)

    def log_component_density(self, marks: np.ndarray) -> np.ndarray:
        """``log N(m; mu_k, Sigma_k)`` per mark and component, in float64.

        Parameters
        ----------
        marks : np.ndarray, shape (n_spikes, n_features)
            Spike marks.

        Returns
        -------
        log_density : np.ndarray, shape (n_spikes, n_components)
            Log density of each mark under each component.
        """
        marks = np.asarray(marks, dtype=float)
        # |(m - mu) @ L|^2 one component at a time (a matrix product each,
        # without an (n_spikes, n_components, n_features) temporary),
        # subtracting first so a large common offset cancels.
        squared_distance = np.empty((len(marks), self.n_components))
        for component, (mean, factor) in enumerate(
            zip(self.means, self.precisions_cholesky, strict=True)
        ):
            standardized = (marks - mean) @ factor
            squared_distance[:, component] = np.sum(standardized**2, axis=1)
        log_det = np.sum(
            np.log(np.diagonal(self.precisions_cholesky, axis1=1, axis2=2)), axis=1
        )
        return cast(
            np.ndarray,
            log_det[None]
            - 0.5 * marks.shape[1] * np.log(2.0 * np.pi)
            - 0.5 * squared_distance,
        )

    def responsibilities(self, marks: np.ndarray) -> np.ndarray:
        """Each component's posterior probability for each mark.

        Parameters
        ----------
        marks : np.ndarray, shape (n_spikes, n_features)
            Spike marks.

        Returns
        -------
        responsibilities : np.ndarray, shape (n_spikes, n_components)
            Rows sum to 1.
        """
        log_joint = self.log_component_density(marks) + np.log(self.weights)[None]
        return cast(
            np.ndarray,
            np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True)),
        )


class _VariationalMixture(NamedTuple):
    """Variational posterior of a Dirichlet-process Gaussian mixture.

    scikit-learn's ``BayesianGaussianMixture`` parameters, full covariances.

    Attributes
    ----------
    concentration_a, concentration_b : jax.Array, shape (n_components,)
        Beta parameters of the stick-breaking weights
        (``weight_concentration_``).
    mean_precision : jax.Array, shape (n_components,)
    means : jax.Array, shape (n_components, n_features)
    degrees_of_freedom : jax.Array, shape (n_components,)
    precisions_cholesky : jax.Array, shape (n_components, n_features, n_features)
        Upper-triangular factors ``L`` of the expected precisions over the
        degrees of freedom, ``(m - mu) @ L`` standard normal.
    """

    concentration_a: jax.Array
    concentration_b: jax.Array
    mean_precision: jax.Array
    means: jax.Array
    degrees_of_freedom: jax.Array
    precisions_cholesky: jax.Array


class _VariationalFit(NamedTuple):
    """Result of ``_fit_variational_mixture``.

    Attributes
    ----------
    mixture : _VariationalMixture
        The fitted variational posterior. Components beyond the fitted ones
        are placeholders with identity precision factors.
    weights : jax.Array, shape (n_components,)
        Expected mixture weights (``weights_``); zero beyond the fitted
        components.
    counts : jax.Array, shape (n_components,)
        Weighted responsibilities of the spikes summed per component; zero
        beyond the fitted components.
    lower_bound : jax.Array, shape ()
        Variational lower bound of the weighted spikes at the last iteration.
    n_iter : jax.Array of int, shape ()
        Iterations run.
    converged : jax.Array of bool, shape ()
        Whether the bound changed by less than ``tol`` in the last iteration.
    """

    mixture: _VariationalMixture
    weights: jax.Array
    counts: jax.Array
    lower_bound: jax.Array
    n_iter: jax.Array
    converged: jax.Array


def _variational_m_step(
    marks: jax.Array,
    products: jax.Array,
    weighted_resp: jax.Array,
    covariance_prior: jax.Array,
    weight_concentration_prior: jax.Array,
    reg_covar: jax.Array,
    fitted: jax.Array,
    n_features: jax.Array,
) -> _VariationalMixture:
    """Variational update of the mixture from weighted responsibilities.

    scikit-learn's ``_estimate_gaussian_parameters`` and its Dirichlet-process
    weight, mean and Wishart updates with mean precision prior 1, degrees of
    freedom prior ``n_features`` and mean prior 0 (the marks are centred on
    it). Each component's covariance ``sum_n r_nk (x_n - m_k)(x_n - m_k)' / nk``
    is expanded as ``S_k / nk - (2 - s_k / nk) m_k m_k'``, with
    ``S_k = sum_n r_nk x_n x_n'`` summed from the spikes' distinct mark
    products, ``s_k = sum_n r_nk`` and ``nk = s_k + 10 eps``.

    ``fitted``, shape (n_components,), is True for the leading components
    being fitted. The others must have no responsibility: they are left out
    of the stick-breaking sums, so they change no fitted component. They get
    identity precision factors, because nothing is added to their prior
    covariance, which may be singular.

    ``n_features``, shape (), is the number of leading mark features; the
    others are padding (see ``_fit_variational_mixture``). Their block of
    every Wishart scale is set to the identity, so their precision factors'
    diagonal is 1 and adds nothing to the log determinants.
    """
    n_padded = marks.shape[1]
    rows, cols = np.triu_indices(n_padded)
    total = weighted_resp.sum(axis=0)
    nk = total + 10 * np.finfo(marks.dtype).eps
    means = (weighted_resp.T @ marks) / nk[:, None]
    pair_sums = weighted_resp.T @ products
    second_moments = (
        jnp.zeros((nk.shape[0], n_padded, n_padded), marks.dtype)
        .at[:, rows, cols]
        .set(pair_sums)
        .at[:, cols, rows]
        .set(pair_sums)
    )
    outer_means = means[:, :, None] * means[:, None, :]
    covariances = (
        second_moments / nk[:, None, None]
        - (2.0 - total / nk)[:, None, None] * outer_means
        + reg_covar * jnp.eye(n_padded, dtype=marks.dtype)
    )
    mean_precision = 1.0 + nk
    degrees_of_freedom = n_features.astype(marks.dtype) + nk
    wishart = (
        covariance_prior
        + nk[:, None, None] * covariances
        + (nk / mean_precision)[:, None, None] * outer_means
    ) / degrees_of_freedom[:, None, None]
    identity = jnp.broadcast_to(jnp.eye(n_padded, dtype=marks.dtype), wishart.shape)
    is_feature = jnp.arange(n_padded) < n_features
    cholesky = jnp.linalg.cholesky(
        jnp.where(
            fitted[:, None, None] & is_feature[:, None] & is_feature,
            wishart,
            identity,
        )
    )
    precisions_cholesky = jnp.swapaxes(
        jax.scipy.linalg.solve_triangular(cholesky, identity, lower=True), 1, 2
    )
    fitted_nk = jnp.where(fitted, nk, 0.0)
    tail_sums = jnp.concatenate(
        [jnp.cumsum(fitted_nk[::-1])[-2::-1], jnp.zeros(1, nk.dtype)]
    )
    return _VariationalMixture(
        concentration_a=1.0 + nk,
        concentration_b=weight_concentration_prior + tail_sums,
        mean_precision=mean_precision,
        means=nk[:, None] * means / mean_precision[:, None],
        degrees_of_freedom=degrees_of_freedom,
        precisions_cholesky=precisions_cholesky,
    )


def _sum_over_features(per_feature: jax.Array, n_features: jax.Array) -> jax.Array:
    """Sum ``per_feature``, shape (n_padded, n_components), over its first ``n_features`` rows.

    ``n_features``, shape (), is traced; the other rows are the padding
    features' (see ``_fit_variational_mixture``).

    Returns
    -------
    sums : jax.Array, shape (n_components,)
    """
    is_feature = jnp.arange(per_feature.shape[0]) < n_features
    return jnp.sum(jnp.where(is_feature[:, None], per_feature, 0.0), axis=0)


def _variational_log_resp(
    marks: jax.Array,
    products: jax.Array,
    mixture: _VariationalMixture,
    fitted: jax.Array,
    n_features: jax.Array,
) -> jax.Array:
    """Log responsibilities of each spike for each component (E-step).

    scikit-learn's expected log density plus expected log weight, normalized
    over the fitted components; the Mahalanobis distances are one matrix
    product with the spikes' distinct mark products. Only the leading
    ``n_features``, shape (), mark features count; the others are padding
    (see ``_fit_variational_mixture``).

    Returns
    -------
    log_resp : jax.Array, shape (n_spikes, n_components)
        ``-inf`` for the components that ``fitted``, shape (n_components,),
        leaves out.
    """
    n_padded = marks.shape[1]
    rows, cols = np.triu_indices(n_padded)
    dimension = n_features.astype(marks.dtype)
    cholesky = mixture.precisions_cholesky
    precisions = cholesky @ jnp.swapaxes(cholesky, 1, 2)
    precision_means = jnp.einsum("kij,kj->ki", precisions, mixture.means)
    # (x - mu)' P (x - mu) = sum_{i<=j} c_ij P_ij x_i x_j - 2 x' P mu + mu' P mu,
    # with c_ij = 1 on the diagonal and 2 off it.
    pair_precisions = precisions[:, rows, cols] * np.where(rows == cols, 1.0, 2.0)
    mahalanobis = (
        products @ pair_precisions.T
        - 2.0 * (marks @ precision_means.T)
        + jnp.einsum("ki,ki->k", mixture.means, precision_means)
    )
    log_det = jnp.sum(jnp.log(jnp.diagonal(cholesky, axis1=1, axis2=2)), axis=1)
    dof = mixture.degrees_of_freedom
    log_gauss = (
        -0.5 * (dimension * np.log(2 * np.pi) + mahalanobis)
        + log_det
        - 0.5 * dimension * jnp.log(dof)
    )
    log_lambda = dimension * np.log(2.0) + _sum_over_features(
        jax.scipy.special.digamma(0.5 * (dof - np.arange(n_padded)[:, None])),
        n_features,
    )
    a, b = mixture.concentration_a, mixture.concentration_b
    digamma_sum = jax.scipy.special.digamma(a + b)
    log_weights = (
        jax.scipy.special.digamma(a)
        - digamma_sum
        + jnp.concatenate(
            [
                jnp.zeros(1, a.dtype),
                jnp.cumsum(jax.scipy.special.digamma(b) - digamma_sum)[:-1],
            ]
        )
    )
    weighted_log_prob = jnp.where(
        fitted,
        (log_gauss + 0.5 * (log_lambda - dimension / mixture.mean_precision))
        + log_weights,
        -jnp.inf,
    )
    return cast(
        jax.Array,
        weighted_log_prob
        - jax.scipy.special.logsumexp(weighted_log_prob, axis=1, keepdims=True),
    )


def _variational_lower_bound(
    log_resp: jax.Array,
    spike_weights: jax.Array,
    mixture: _VariationalMixture,
    fitted: jax.Array,
    n_features: jax.Array,
) -> jax.Array:
    """scikit-learn's variational lower bound, each spike's entropy weighted.

    Its bound has ``-sum_n sum_k r_nk log r_nk``; the weighted spikes' bound
    has ``-sum_n w_n sum_k r_nk log r_nk``. The other terms depend on the
    spikes only through the weighted update. Every sum over components is
    over the ``fitted`` ones, shape (n_components,), and every sum over
    features over the leading ``n_features``, shape (); the others are
    padding (see ``_fit_variational_mixture``).
    """
    dimension = n_features.astype(mixture.means.dtype)
    dof = mixture.degrees_of_freedom
    log_det_precisions_chol = jnp.sum(
        jnp.log(jnp.diagonal(mixture.precisions_cholesky, axis1=1, axis2=2)), axis=1
    ) - 0.5 * dimension * jnp.log(dof)

    def sum_fitted(per_component: jax.Array) -> jax.Array:
        return jnp.sum(jnp.where(fitted, per_component, 0.0))

    log_wishart = -sum_fitted(
        dof * log_det_precisions_chol
        + dof * dimension * 0.5 * np.log(2.0)
        + _sum_over_features(
            jax.scipy.special.gammaln(
                0.5 * (dof - np.arange(mixture.means.shape[1])[:, None])
            ),
            n_features,
        )
    )
    log_norm_weight = -sum_fitted(
        jax.scipy.special.betaln(mixture.concentration_a, mixture.concentration_b)
    )
    # A component left out has responsibility exp(-inf) = 0, and 0 * -inf is
    # not a number.
    entropy = -jnp.sum(
        spike_weights[:, None] * jnp.exp(log_resp) * jnp.where(fitted, log_resp, 0.0)
    )
    return (
        entropy
        - log_wishart
        - log_norm_weight
        - 0.5 * dimension * sum_fitted(jnp.log(mixture.mean_precision))
    )


@partial(jax.jit, static_argnames=("n_components", "max_iter"))
def _fit_variational_mixture(
    marks: jax.Array,
    spike_weights: jax.Array,
    labels: jax.Array,
    covariance_prior: jax.Array,
    weight_concentration_prior: jax.Array,
    reg_covar: jax.Array,
    tol: jax.Array,
    n_fitted: jax.Array,
    n_features: jax.Array,
    *,
    n_components: int,
    max_iter: int,
) -> _VariationalFit:
    """Weighted Dirichlet-process variational Bayes Gaussian mixture fit.

    scikit-learn's ``BayesianGaussianMixture`` iterations (full covariances,
    Dirichlet-process weights, default mean precision and degrees-of-freedom
    priors) with each spike counted by its weight: initialized from the
    one-hot ``labels`` times the weights, then E- and M-steps until the
    weighted lower bound changes by less than ``tol`` or ``max_iter``
    iterations have run. Zero-weight spikes, such as padding, change nothing.

    Only the first ``n_fitted`` of the ``n_components`` components are
    fitted. The fit is compiled per ``n_components`` but not per
    ``n_fitted``, so fits of different component counts share a compiled fit
    when they are given one ``n_components``. The other components get no
    responsibility and zero weight, and change the fitted ones only by float
    rounding.

    Likewise only the first ``n_features`` of the marks' ``n_padded``
    features are fitted, so fits of different mark dimensions share a
    compiled fit when their marks are padded to one width. The padding
    features must be zero, with an identity ``covariance_prior`` on them
    and no prior covariance with the others. Every covariance and precision
    is then block diagonal, and its padding block adds nothing to the
    Mahalanobis distances. The M-step sets that block of the precisions to
    the identity, which adds nothing to their log determinants, and the
    other terms that count the features (the degrees-of-freedom prior, the
    digamma and log-gamma sums, the Gaussian and Wishart normalizers) count
    the first ``n_features`` only. The fitted features' parameters then
    change only by float rounding; the padding features get zero means and
    identity precisions.

    Parameters
    ----------
    marks : jax.Array, shape (n_spikes, n_padded)
        Marks centred on the mean prior.
    spike_weights : jax.Array, shape (n_spikes,)
        Nonnegative spike weights.
    labels : jax.Array of int, shape (n_spikes,)
        Initial component of each spike (k-means labels).
    covariance_prior : jax.Array, shape (n_padded, n_padded)
        Wishart scale prior.
    weight_concentration_prior : jax.Array, shape ()
        Dirichlet-process concentration.
    reg_covar : jax.Array, shape ()
        Added to the diagonal of each component's empirical covariance.
    tol : jax.Array, shape ()
        Convergence tolerance on the lower bound (a sum over spikes).
    n_fitted : jax.Array of int, shape ()
        Number of components fitted, at most ``n_components``; every label
        is below it.
    n_features : jax.Array of int, shape ()
        Number of mark features fitted, at most ``n_padded``.
    n_components : int
        Number of components the fit is compiled for.
    max_iter : int
        Maximum iterations.

    Returns
    -------
    fit : _VariationalFit
    """
    rows, cols = np.triu_indices(marks.shape[1])
    products = marks[:, rows] * marks[:, cols]
    fitted = jnp.arange(n_components) < n_fitted

    def m_step(weighted_resp: jax.Array) -> _VariationalMixture:
        return _variational_m_step(
            marks,
            products,
            weighted_resp,
            covariance_prior,
            weight_concentration_prior,
            reg_covar,
            fitted,
            n_features,
        )

    def iterate(
        state: tuple[_VariationalMixture, jax.Array, jax.Array, jax.Array],
    ) -> tuple[_VariationalMixture, jax.Array, jax.Array, jax.Array]:
        mixture, lower_bound, n_iter, _ = state
        log_resp = _variational_log_resp(marks, products, mixture, fitted, n_features)
        mixture = m_step(jnp.exp(log_resp) * spike_weights[:, None])
        new_bound = _variational_lower_bound(
            log_resp, spike_weights, mixture, fitted, n_features
        )
        return mixture, new_bound, n_iter + 1, jnp.abs(new_bound - lower_bound) < tol

    def keep_going(
        state: tuple[_VariationalMixture, jax.Array, jax.Array, jax.Array],
    ) -> jax.Array:
        _, _, n_iter, converged = state
        return (n_iter < max_iter) & ~converged

    initial = m_step(
        jax.nn.one_hot(labels, n_components, dtype=marks.dtype) * spike_weights[:, None]
    )
    mixture, lower_bound, n_iter, converged = jax.lax.while_loop(
        keep_going,
        iterate,
        (
            initial,
            jnp.array(-jnp.inf, marks.dtype),
            jnp.array(0, jnp.int32),
            jnp.array(False),  # noqa: FBT003
        ),
    )
    a, b = mixture.concentration_a, mixture.concentration_b
    stick = jnp.where(
        fitted,
        a
        / (a + b)
        * jnp.concatenate([jnp.ones(1, a.dtype), jnp.cumprod(b / (a + b))[:-1]]),
        0.0,
    )
    counts = spike_weights @ jnp.exp(
        _variational_log_resp(marks, products, mixture, fitted, n_features)
    )
    return _VariationalFit(
        mixture=mixture,
        weights=stick / stick.sum(),
        counts=counts,
        lower_bound=lower_bound,
        n_iter=n_iter,
        converged=converged,
    )


def _map_in_threads(
    function: Any, *iterables: Sequence[Any], max_workers: int | None = None
) -> list[Any]:
    """``list(map(function, *iterables))`` evaluated on a thread pool.

    For independent per-electrode NumPy work, which mostly runs outside the
    GIL, so the electrodes overlap. Results keep the input order. Each task
    runs under the caller's ``jax.default_device``, which is thread-local,
    so its JAX work goes where the caller's does.

    BLAS runs single-threaded meanwhile (restored afterwards), for two
    reasons. Concurrent calls share OpenBLAS's threads, and its float64
    results depend on how many threads a call gets, which would make the
    fit differ from run to run. And scikit-learn's k-means limits BLAS to one
    thread while it runs and then restores the limit it found, which
    concurrent fits would interleave, leaving the process limited.

    At most one thread per CPU the process may run on (and at most
    ``max_workers``): more only queue, and their working sets compete for
    the caches.

    scikit-learn's threadpoolctl controller, which it otherwise builds on
    first use (a thread's first k-means fit), is built before the threads
    start. On Linux, building it runs a Python callback while holding the
    dynamic loader's lock, which deadlocks with a thread that holds the GIL
    and waits for that lock (NumPy takes it to decide whether it may reuse a
    temporary array).
    """
    items = list(zip(*iterables, strict=True))
    n_cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    # Private, but scikit-learn has no public way to build the controller it
    # caches. Imported here so that its removal breaks only threaded fits,
    # not importing the package.
    from sklearn.utils.parallel import (  # type: ignore[import-untyped]
        _get_threadpool_controller,
    )

    _get_threadpool_controller()
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX

    def call(args: tuple[Any, ...]) -> Any:
        # None, JAX's default, leaves the device to the default backend.
        with jax.default_device(device):
            return function(*args)

    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(
            max_workers=max(1, min(len(items), n_cpus, max_workers or n_cpus))
        ) as pool,
    ):
        return list(pool.map(call, items))


def _default_device_is_accelerator() -> bool:
    """Whether ``jnp.asarray`` places new arrays on an accelerator.

    It follows ``jax.default_device``, so on a GPU host a fit inside
    ``jax.default_device(cpu)`` takes the CPU paths: the probe mixture's
    routes, and the mark fits' turns on the accelerator
    (``_accelerator_turn``) and padding. It reads the configuration rather
    than placing an array: the initial fits ask from worker threads before
    they take their turn on the accelerator.
    """
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX
    if device is None:
        return jax.default_backend() != "cpu"
    return (device if isinstance(device, str) else device.platform) != "cpu"


_ACCELERATOR_LOCK = threading.Lock()


def _accelerator_turn() -> AbstractContextManager[Any]:
    """Hold while a ``_map_in_threads`` task runs JAX work.

    On a GPU, XLA records an executable's first runs as a CUDA graph by
    capturing a stream, and device work issued from another thread meanwhile
    invalidates the capture (``CUDA_ERROR_STREAM_CAPTURE_INVALIDATED``), so
    tasks take turns on an accelerator (``_default_device_is_accelerator``).
    On the CPU they run concurrently.
    """
    if not _default_device_is_accelerator():
        return nullcontext()
    return _ACCELERATOR_LOCK


def _compiled_size(own: int, shared: int | None) -> int:
    """Return the size a fit is compiled for: its own, or on an accelerator at least ``shared``.

    The sizes may be NumPy integers, and a compiled fit is cached per type.
    """
    if shared is None or not _default_device_is_accelerator():
        return int(own)
    return int(max(own, shared))


def fit_mark_mixture(
    marks: np.ndarray,
    weights: np.ndarray,
    *,
    n_components: int = 32,
    weight_concentration_prior: float | None = None,
    reg_covar: float = DEFAULT_GMM_REG_COVAR,
    max_spikes: int = DEFAULT_MARK_FIT_MAX_SPIKES,
    max_iter: int = 500,
    tol: float = 1e-4,
    random_state: int = 0,
    shared_n_components: int | None = None,
    shared_n_features: int | None = None,
) -> MarkMixture:
    """Fit a Dirichlet-process variational Bayes mixture to weighted marks.

    Parameters
    ----------
    marks : np.ndarray, shape (n_spikes, n_features)
        Spike marks (waveform features).
    weights : np.ndarray, shape (n_spikes,)
        Nonnegative weight of each spike; zero-weight spikes are dropped. At
        least one must be positive.
    n_components : int, optional
        Upper bound on the number of components, by default 32.
    weight_concentration_prior : float, optional
        Dirichlet-process concentration; smaller values favor fewer
        components. By default None (scikit-learn's ``1 / n_components``).
    reg_covar : float, optional
        Added to the diagonal of each component's empirical covariance, in
        squared mark units, by default ``DEFAULT_GMM_REG_COVAR``. The fitted
        covariance averages that with the covariance prior, so the variance of
        a component with few spikes can be smaller. Also added to the covariance
        prior (the marks' covariance) when that is singular, as with constant
        or linearly dependent channels.
    max_spikes : int, optional
        At most this many positive-weight spikes, drawn at random with
        ``random_state``, are used for the fit, by default 20,000.
    max_iter : int, optional
        Maximum variational iterations, by default 500.
    tol : float, optional
        Convergence tolerance on the variational lower bound per weighted
        spike, in nats, by default 1e-4. scikit-learn's bound is a sum over
        spikes, so its tolerance is ``tol`` times the fit's total weight.
    random_state : int, optional
        Seed for the subsample and the k-means initialization, by default 0.
    shared_n_components : int, optional
        On an accelerator, compile the fit for at least this many components,
        so that fits with different ``n_components`` up to it share one
        compiled fit (see Notes). The mixture still has at most
        ``n_components`` components. By default None: the fit is compiled for
        ``n_components``.
    shared_n_features : int, optional
        On an accelerator, compile the fit for at least this many mark
        features, so that fits of marks with fewer features share one
        compiled fit (see Notes). By default None: the fit is compiled for
        the marks' own feature count.

    Returns
    -------
    mixture : MarkMixture
        The components supported by at least one weighted spike (the most
        supported one if none is), with their weights renormalized. A single
        spike gives one component centred on its mark with covariance
        ``reg_covar`` times the identity, as the clusterless GMM fits it.

    Notes
    -----
    scikit-learn's ``BayesianGaussianMixture`` updates, k-means
    initialization and stopping rule, with each spike counted by its weight,
    computed with JAX in float64 (on the GPU when there is one). The E- and
    M-steps are matrix products over all components with every spike's
    distinct mark products ``m_i m_j`` (``i <= j``), which take
    ``n_features (n_features + 1) / 2`` floats per spike during the fit; the
    mixtures agree with scikit-learn's to float rounding. The k-means labels
    come from scikit-learn, so the starting point is scikit-learn's.

    The fit is compiled per spike count, mark dimension, component count and
    ``max_iter``. On an accelerator, fits of up to the default ``max_spikes``
    (``max_spikes``, if it is lower) are padded with zero-weight spikes to
    one spike count, so fits that differ only in their number of spikes
    share one compiled fit. The padding changes the mixture only by float
    rounding, and a small fit then takes the memory of a fit at that count.
    On the CPU, where a fit's time grows with its padded spikes and the
    electrodes' fits run at once, a fit is padded only to the next of four
    spike counts per octave.

    With ``shared_n_components``, the components beyond ``n_components``
    get no responsibility and no weight, and change the mixture only by
    float rounding. The fit takes the time and memory of a fit with
    ``shared_n_components`` components. On the CPU, where the spike counts
    are not shared either, it is ignored.

    With ``shared_n_features``, the marks get zero features up to it, with
    an identity prior covariance, that the fit leaves out of every term that
    counts the features (``_fit_variational_mixture``): they change the
    mixture only by float rounding. The fit takes the time and memory of a
    fit with ``shared_n_features`` features. It too is ignored on the CPU.
    """
    marks = np.asarray(marks, dtype=float)
    weights = np.asarray(weights, dtype=float)
    positive = weights > 0.0
    marks, weights = marks[positive], weights[positive]
    if len(marks) > max_spikes:
        keep = np.sort(
            np.random.default_rng(random_state).choice(
                len(marks), max_spikes, replace=False
            )
        )
        marks, weights = marks[keep], weights[keep]
    n_spikes, n_features = marks.shape
    if n_spikes == 1:
        return MarkMixture(
            weights=np.ones(1),
            means=marks,
            precisions_cholesky=np.eye(n_features)[None] / np.sqrt(reg_covar),
        )
    n_components = min(n_components, n_spikes)
    n_compiled = _compiled_size(n_components, shared_n_components)
    n_padded_features = _compiled_size(n_features, shared_n_features)
    # Private, but scikit-learn has no public way to reach the threadpoolctl
    # controller it caches (``_map_in_threads`` builds it before its threads
    # start). Imported here so that its removal breaks only mark fits, not
    # importing the package.
    from sklearn.utils.parallel import (
        _get_threadpool_controller,
    )

    # One OpenMP thread, so the clusters do not depend on the machine's core
    # count: k-means adds its threads' partial sums in an order that depends
    # on their number, which changes its centres by float rounding and, where
    # ties decide the assignments, its clusters. The limit is the calling
    # thread's only, and it keeps fits on a thread pool from each starting one
    # OpenMP thread per core.
    with _get_threadpool_controller().limit(limits=1, user_api="openmp"):
        labels = (
            KMeans(n_clusters=n_components, n_init=1, random_state=random_state)
            .fit(marks)
            .labels_
        )
    # scikit-learn's default mean and covariance priors, weighted.
    mean_prior = np.average(marks, axis=0, weights=weights)
    if weights.sum() ** 2 / np.sum(weights**2) < n_features + 1:
        # Too few effective spikes for a full-rank covariance (one spike can
        # carry nearly all the weight): the unbiased estimate is singular or,
        # at a zero denominator, infinite, and a component left with no
        # weight inherits it. Use the weighted spread plus the regularization
        # added to every component covariance.
        deviation = marks - mean_prior
        covariance_prior = (deviation * weights[:, None]).T @ deviation / (
            weights.sum()
        ) + reg_covar * np.eye(n_features)
    else:
        covariance_prior = np.atleast_2d(np.cov(marks.T, aweights=weights))
        if (
            np.linalg.eigvalsh(covariance_prior)[0]
            < _SINGULAR_PRIOR_FRACTION * reg_covar
        ):
            # Constant or linearly dependent channels: along them a component
            # left with little weight shrinks to the prior's zero variance,
            # so its density there grows without bound and it takes the other
            # components' spikes, or its factorization fails.
            covariance_prior += reg_covar * np.eye(n_features)
    # Zero-weight padding rows let fits share a compiled fit. An accelerator
    # pads to one size: compiling costs far more there than the rows, and the
    # fits take turns. On the CPU the rows cost more than the compiles saved.
    n_rows = (
        n_spikes
        if not _default_device_is_accelerator()
        else max(n_spikes, min(max_spikes, DEFAULT_MARK_FIT_MAX_SPIKES))
    )
    # The cap may be a NumPy integer.
    n_padded = padded_sample_count(int(n_rows))
    # Zero padding features, uncorrelated with the others a priori.
    n_padding_features = n_padded_features - n_features
    with _accelerator_turn(), _float64_context():
        fit = _fit_variational_mixture(
            jnp.asarray(
                np.pad(
                    marks - mean_prior,
                    ((0, n_padded - n_spikes), (0, n_padding_features)),
                )
            ),
            jnp.asarray(pad_rows(weights, n_padded)),
            jnp.asarray(pad_rows(labels.astype(np.int32), n_padded)),
            jnp.asarray(block_diag(covariance_prior, np.eye(n_padding_features))),
            jnp.asarray(
                1.0 / n_components
                if weight_concentration_prior is None
                else weight_concentration_prior,
                dtype=jnp.float64,
            ),
            jnp.asarray(reg_covar, dtype=jnp.float64),
            jnp.asarray(tol * weights.sum(), dtype=jnp.float64),
            jnp.asarray(n_components, dtype=jnp.int32),
            jnp.asarray(n_features, dtype=jnp.int32),
            n_components=n_compiled,
            max_iter=max_iter,
        )
        fit = jax.device_get(fit)
    means = np.asarray(fit.mixture.means)[:, :n_features]
    precisions_cholesky = np.asarray(fit.mixture.precisions_cholesky)[
        :, :n_features, :n_features
    ]
    if not np.all(np.isfinite(precisions_cholesky)):
        msg = (
            "Fitting the mark mixture failed because some components have "
            "ill-defined empirical covariance (for instance caused by "
            "singleton or collapsed samples). Try to decrease the number of "
            "components, or increase reg_covar."
        )
        raise ValueError(msg)
    if not fit.converged:
        warnings.warn(
            f"The mark mixture fit did not converge in max_iter={max_iter} "
            f"iterations: its lower bound still changed by more than "
            f"tol={tol:.1e} per weighted spike. Increase max_iter or tol.",
            NumericalWarning,
            stacklevel=user_stacklevel(),
        )
    # A component beyond the fitted ones has a count of zero, so it is dropped.
    counts = np.asarray(fit.counts)
    kept = counts >= min(_MIN_COMPONENT_SPIKES, counts.max())
    weights_kept = np.asarray(fit.weights)[kept]
    return MarkMixture(
        weights=weights_kept / weights_kept.sum(),
        means=means[kept] + mean_prior,
        precisions_cholesky=precisions_cholesky[kept],
    )


def mark_reference_scale(
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR, **_fit_params: object
) -> float:
    """Mark-kernel width the reference adds in quadrature to each feature's spread.

    Parameters
    ----------
    mark_reg_covar : float, optional
        The mark mixture's covariance regularization, a variance in squared
        feature units.
    **_fit_params
        Other fit parameters, ignored.

    Returns
    -------
    scale : float
        ``sqrt(mark_reg_covar)``.
    """
    return float(np.sqrt(mark_reg_covar))


class ClusterlessMarkGLMEncodingModel(ClusterlessEncodingModel, RateCapsKey):
    """The encoding model ``fit_clusterless_mark_glm_encoding_model`` returns.

    Its keys are the encoding-model parameters of
    ``predict_clusterless_mark_glm_log_likelihood``, documented there.
    """

    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis
    mark_mixtures: list[MarkMixture | None]
    rate_coefficients: list[np.ndarray | jax.Array | None]
    log_rate_maps: list[np.ndarray | None]
    summed_ground_process_intensity: np.ndarray
    spike_block_size: int


def fit_clusterless_mark_glm_encoding_model(
    position_time: ArrayLike,
    position: ArrayLike,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    environment: Environment,
    weights: ArrayLike | None = None,
    *,
    n_mark_components: int = 32,
    mark_weight_concentration: float | None = None,
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR,
    mark_fit_max_spikes: int = DEFAULT_MARK_FIT_MAX_SPIKES,
    mark_max_iter: int = 500,
    mark_tol: float = 1e-4,
    mark_random_state: int = 0,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    rate_map_basis: RateMapBasis | None = None,
    n_rate_map_modes: int | None = None,
    log_rate_smoothness_length: float | Literal["reml"] | None = None,
    log_rate_smoothness_std: float | None = None,
    spike_block_size: int = 1000,
    disable_progress_bar: bool = False,
    encoding_time_range: ArrayLike | None = None,
    valid_position_intervals: ArrayLike | None = None,
    _encoding_support: EncodingSupport | None = None,
) -> ClusterlessMarkGLMEncodingModel:
    """Fit the clusterless mark-mixture GLM encoding model.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
        Tracking timestamps in seconds.
    position : array_like, shape (n_time_position, n_position_dims)
        Animal position at each tracking sample.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Encoding spike times per electrode.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_features)
        Encoding spike marks per electrode.
    environment : Environment
        The fitted spatial environment.
    weights : array_like, shape (n_time_position,), optional
        Per-sample weights (e.g. posterior state probabilities during EM), by
        default None (uniform). A spike counts by the weight interpolated at its
        time, in both the mark mixture and the rate maps.
    n_mark_components : int, optional
        Upper bound on each electrode's mark components, by default 32. The
        variational prior prunes the components the marks do not support.
    mark_weight_concentration : float, optional
        Dirichlet-process concentration of the mark mixture; smaller values
        favor fewer components. By default None (``1 / n_mark_components``).
    mark_reg_covar : float, optional
        Added to the diagonal of each mark component's empirical covariance, in
        squared mark units, by default ``DEFAULT_GMM_REG_COVAR`` (1.0). See
        ``reg_covar`` of :func:`fit_mark_mixture`.
    mark_fit_max_spikes : int, optional
        At most this many spikes per electrode, drawn at random, fit the mark
        mixture, by default 20,000. Every spike contributes to the rate maps.
    mark_max_iter : int, optional
        Maximum variational iterations of the mark mixture, by default 500.
    mark_tol : float, optional
        Convergence tolerance of the mark mixture's variational bound per
        weighted spike, in nats, by default 1e-4.
    mark_random_state : int, optional
        Seed of the mark subsample and k-means initialization, by default 0;
        the initial k-means runs single-threaded, so it does not depend on the
        machine's core count.
    emission_knot_spacing : float, optional
        Requested spacing of the rate-map spline knots in position units, by
        default ``sqrt(12.5) * 2`` (about 7.07), as in the sorted-spikes GLM.
        Without a track graph the knots end up farther apart than requested
        (10.5 apart over a 21-unit extent at the default); on a track graph
        they are at most the request apart. See
        ``fit_sorted_spikes_glm_encoding_model`` for the rule.
    log_rate_prior_std : float, optional
        Prior SD, in nats, of each component's log-rate deviation from its
        baseline across the interior bins, by default
        ``GLM_LOG_RATE_PRIOR_STD``.
    rate_map_basis : {"spline", "eigenmodes"}, optional
        The rate maps' log-rate basis, by default None: ``"eigenmodes"`` in 2-D
        or more without a track graph and ``"spline"`` otherwise (on a track
        graph or in 1-D). ``"eigenmodes"`` uses the
        environment's smoothest graph-Laplacian eigenmodes, as
        ``sorted_spikes_mrf`` does, so maps do not smooth across walls the
        animal never crossed; it needs an environment without a track graph.
        ``"spline"`` is the branch spline on a track graph and the
        tensor-product spline over the bounding box otherwise.
    n_rate_map_modes : int, optional
        Number of eigenmode basis columns, the intercept included, by default
        None: as many as the spline basis at ``emission_knot_spacing`` has.
        Ignored for the spline basis.
    log_rate_smoothness_length : float, optional
        Length scale ``ell``, in position units, of a Whittle-Matern smoothness
        prior on each component's log-rate map, added to the ridge the fit uses
        without it, by default None (the ridge alone). The ridge, set by
        ``log_rate_prior_std``, pulls a map toward its baseline where no data
        constrain it; the Whittle-Matern term, with marginal SD
        ``log_rate_smoothness_std`` far from walls, correlates the log-rate over
        about ``sqrt(8 nu) * ell`` (``nu = 2 - d / 2``: 3.5 ``ell`` in 1-D, 2.8
        ``ell`` in 2-D); see
        :mod:`~non_local_detector.likelihoods.rate_map_prior`. ``ell`` is in
        the units of the position data (centimetres give ``10.0``, metres
        ``0.1`` for 10 cm).
        ``"reml"`` selects ``ell`` and ``log_rate_smoothness_std`` together by restricted maximum
        likelihood, pooled over components, with ``log_rate_prior_std`` the
        scale of an exponential prior on the SD (see
        :func:`~non_local_detector.likelihoods.rate_map_prior.select_log_rate_prior`);
        the fit is then the one at the selected values, which are logged.
    log_rate_smoothness_std : float, optional
        Marginal SD, in nats, of the Whittle-Matern term of the smoothness
        prior, by default None: ``log_rate_prior_std``. The ridge always uses
        ``log_rate_prior_std``. Needs a numeric ``log_rate_smoothness_length``.
    spike_block_size : int, optional
        Decode spikes scored per block at predict, by default 1000. Stored in
        the encoding model.
    disable_progress_bar : bool, optional
        Stored for prediction's progress bars, by default False.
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
        Internal: the detector's precomputed encoding support.

    Returns
    -------
    encoding_model : ClusterlessMarkGLMEncodingModel
        Keys ``algorithm`` (``"clusterless_mark_glm"``), ``environment`` and
        ``environment_grid``, and:

        emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
            The rate maps' basis.
        mark_mixtures : list of MarkMixture or None
            Per electrode; None for a zero-rate electrode (no positive-weight
            encoding spikes).
        rate_coefficients : list of np.ndarray or None
            Per electrode, shape (n_components, n_coefficients).
        log_rate_maps : list of np.ndarray or None
            Per electrode, shape (n_interior_bins, n_components): log rate in
            Hz of each component at the interior bin centers, clamped at
            ``rate_caps``.
        rate_caps : list of np.ndarray or None
            Per electrode, shape (n_components,): each component's largest
            fitted rate in Hz over the fit's training positions, the position
            cells whose samples' weights sum to at least half the largest
            sample weight. Every rate the model reports is clamped at it, so a
            map does not extrapolate above the range its data reached where
            the animal never went.
        summed_ground_process_intensity : np.ndarray, shape (n_interior_bins,)
            Sum of every component's (clamped) rate, in Hz.
        mean_rates : np.ndarray, shape (n_electrodes,)
            Weighted mean firing rate per electrode, in Hz.
        mark_dimensions : list of int
        spike_block_size, disable_progress_bar
        rate_units : str
            ``"Hz"``.
        encoding_exposure_seconds : float
            Weighted encoding occupancy time in seconds.
    """
    spike_block_size = validate_positive_int("spike_block_size", spike_block_size)
    if not (np.isfinite(mark_reg_covar) and mark_reg_covar > 0.0):
        msg = "mark_reg_covar must be finite and positive"
        raise ValidationError(msg, expected="> 0", got=repr(mark_reg_covar))
    position_time = as_array(position_time)
    spike_times = as_arrays(spike_times)
    spike_waveform_features = as_arrays(spike_waveform_features)
    support, weights, exposure_weights, position = prepare_encoding_support(
        position_time,
        position,
        weights,
        encoding_time_range=encoding_time_range,
        valid_position_intervals=valid_position_intervals,
        _encoding_support=_encoding_support,
    )
    validate_population_lengths(
        "electrode",
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
    )
    weight_sum = float(exposure_weights.sum())
    warn_if_no_encoding_exposure(
        exposure_weights, "Clusterless mark GLM", clusterless=True
    )

    is_track_interior = environment.is_track_interior_flat_
    interior_place_bin_centers = jnp.asarray(
        environment.place_bin_centers_[is_track_interior]
    )
    encoding_positions = environment.decoding_position(position[support.indices])

    # Position of each tracking sample within the support (-1 outside it).
    support_position = np.full(len(position), -1)
    support_position[support.indices] = np.arange(len(support.indices))
    mark_mixtures: list[MarkMixture | None] = []
    mean_rates: list[float] = []
    mark_dimensions: list[int] = []
    # Per fitted electrode: its index, positive-weight marks and spike weights,
    # and the support positions and shares of its spikes' bracketing samples.
    fitted_spikes: list[
        tuple[
            int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]
    ] = []
    for electrode, (electrode_times, electrode_marks) in enumerate(
        zip(spike_times, spike_waveform_features, strict=True)
    ):
        validate_spike_feature_pair(electrode_times, electrode_marks, electrode)
        electrode_times = np.asarray(electrode_times, dtype=float)
        electrode_marks = np.asarray(electrode_marks, dtype=float)
        mark_dimensions.append(int(electrode_marks.shape[1]))
        # Each spike's unit event is split between its bracketing samples by
        # their weights (as in ``EncodingSupport.event_counts``); its weight is
        # the sum of the two shares.
        spike_index, left, right, fraction = support.event_basis(electrode_times)
        # Only the spikes the support owns enter the fit, as in the KDE.
        validate_finite(electrode_marks[spike_index], "spike_waveform_features")
        left_share = (1.0 - fraction) * weights[left]
        right_share = fraction * weights[right]
        spike_weight = left_share + right_share
        positive = spike_weight > 0.0
        if not np.any(positive):
            # No effective spikes to fit: the electrode is zero-rate, and
            # predict explains each observed decode spike by the background
            # alone (as the KDE and GMM do).
            warnings.warn(
                f"Clusterless mark GLM: electrode {electrode} has no effective "
                "encoding spikes (empty or zero total weight); it is treated as "
                "zero-rate -- its observed decode spikes are explained by the "
                "background rate.",
                DataQualityWarning,
                stacklevel=user_stacklevel(),
            )
            mark_mixtures.append(None)
            mean_rates.append(0.0)
            continue
        mean_rates.append(weighted_mean_rate(spike_weight, weight_sum))
        mark_mixtures.append(None)
        fitted_spikes.append(
            (
                electrode,
                electrode_marks[spike_index[positive]],
                spike_weight[positive],
                support_position[left[positive]],
                support_position[right[positive]],
                left_share[positive],
                right_share[positive],
            )
        )

    # The electrodes' mark mixtures are independent fits: run them together.
    # Electrodes whose mark widths round up to one power of two share the
    # compiled fit of the widest of them (``shared_widths``); a fit of one
    # spike compiles none.
    padded_widths = shared_widths(
        spikes[1].shape[1] for spikes in fitted_spikes if len(spikes[1]) > 1
    )
    fitted_mixtures = _map_in_threads(
        lambda marks, spike_weight: fit_mark_mixture(
            marks,
            spike_weight,
            n_components=n_mark_components,
            weight_concentration_prior=mark_weight_concentration,
            reg_covar=mark_reg_covar,
            max_spikes=mark_fit_max_spikes,
            max_iter=mark_max_iter,
            tol=mark_tol,
            random_state=mark_random_state,
            shared_n_features=padded_widths.get(marks.shape[1]),
        ),
        [spikes[1] for spikes in fitted_spikes],
        [spikes[2] for spikes in fitted_spikes],
    )
    spike_events: list[_SpikeEvent] = []
    for (electrode, marks, _, left_position, right_position, left_sh, right_sh), (
        mixture
    ) in zip(fitted_spikes, fitted_mixtures, strict=True):
        mark_mixtures[electrode] = mixture
        spike_events.append(
            (mixture, marks, left_position, right_position, left_sh, right_sh)
        )

    event_counts = _soft_cell_counts(spike_events)
    n_maps = sum(event[0].n_components for event in spike_events)
    basis_name = default_rate_map_basis(rate_map_basis, environment)
    if isinstance(log_rate_smoothness_length, str):
        log_rate_smoothness_length, log_rate_smoothness_std = _select_log_rate_prior(
            environment,
            interior_place_bin_centers,
            encoding_positions,
            event_counts,
            exposure_weights[support.indices],
            emission_knot_spacing=emission_knot_spacing,
            log_rate_prior_std=log_rate_prior_std,
            l2_penalty=None,
            log_rate_smoothness_length=log_rate_smoothness_length,
            n_maps=n_maps,
            rate_map_basis=basis_name,
            n_rate_map_modes=n_rate_map_modes,
            log_rate_smoothness_std=log_rate_smoothness_std,
        )
    prepared = prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        interior_place_bin_centers,
        encoding_positions,
        exposure_weights[support.indices],
        emission_knot_spacing=emission_knot_spacing,
        log_rate_prior_std=log_rate_prior_std,
        log_rate_smoothness_length=log_rate_smoothness_length,
        log_rate_smoothness_std=log_rate_smoothness_std,
        rate_map_basis=basis_name,
        n_rate_map_modes=n_rate_map_modes,
        sample_weights=weights[support.indices],
    )
    emission_design_info = prepared.emission_design_info
    cell_counts = event_counts(prepared.sample_cells, prepared.n_position_cells)
    if n_maps and _default_device_is_accelerator():
        # A refit's mixtures can have another total number of components.
        # Maps without events, after the mixtures', bring it to one of a few
        # sizes, so the fits share the compiled solve; none is read below.
        cell_counts = pad_rows(cell_counts, padded_tile_count(n_maps))
    device_coefficients = fit_prepared_rate_maps(prepared, cell_counts)
    # Each map is clamped at its largest rate over the training positions, so
    # no map extrapolates above it where the fit had no data.
    caps = training_rate_caps(
        glm_rates(prepared.emission_design_matrix, device_coefficients),
        prepared.cell_weight,
    )
    interior_rates = np.asarray(
        capped_rates(
            glm_rates(prepared.emission_predict_matrix, device_coefficients), caps
        )
    )[:, :n_maps]
    coefficients = np.asarray(device_coefficients)
    rate_coefficients: list[np.ndarray | jax.Array | None] = []
    log_rate_maps: list[np.ndarray | None] = []
    rate_caps: list[np.ndarray | None] = []
    first = 0
    for fitted in mark_mixtures:
        if fitted is None:
            rate_coefficients.append(None)
            log_rate_maps.append(None)
            rate_caps.append(None)
            continue
        maps = slice(first, first + fitted.n_components)
        rate_coefficients.append(coefficients[maps])
        log_rate_maps.append(np.log(interior_rates[:, maps]))
        rate_caps.append(caps[maps])
        first += fitted.n_components
    summed_ground_process_intensity = jnp.asarray(
        interior_rates.sum(axis=1)
        if interior_rates.size
        else np.zeros(len(interior_place_bin_centers))
    )

    return {
        "algorithm": "clusterless_mark_glm",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "emission_design_info": emission_design_info,
        "mark_mixtures": mark_mixtures,
        "rate_coefficients": rate_coefficients,
        "log_rate_maps": log_rate_maps,
        "rate_caps": rate_caps,
        "summed_ground_process_intensity": np.asarray(summed_ground_process_intensity),
        "mean_rates": np.asarray(jnp.asarray(mean_rates)),
        "mark_dimensions": mark_dimensions,
        "spike_block_size": spike_block_size,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
    }


# Per fitted electrode: mixture, marks, left/right support positions and shares.
_SpikeEvent: TypeAlias = tuple[
    MarkMixture, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


def _soft_cell_counts(
    spike_events: list[_SpikeEvent],
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Sum each spike's shares, split by its mark responsibilities, into cells.

    Parameters
    ----------
    spike_events : list of tuple
        Per fitted electrode: its ``MarkMixture``, the marks of its
        positive-weight spikes, shape (n_spikes, n_features), the support
        positions of each spike's left and right samples, shape (n_spikes,),
        and the weight shares of those samples, shape (n_spikes,).

    Returns
    -------
    counts : callable
        Takes each support sample's position-cell index, shape (n_samples,),
        and the number of cells, and returns the soft counts of every
        component, electrode by electrode, shape (n_components, n_cells).
        The electrodes are summed on a thread pool, each in blocks of
        ``_SOFT_COUNT_BLOCK`` spikes, so only a block's responsibilities per
        electrode are held at a time.
    """

    def counts(cell: np.ndarray, n_cells: int) -> np.ndarray:
        def electrode_counts(
            mixture: MarkMixture,
            marks: np.ndarray,
            left: np.ndarray,
            right: np.ndarray,
            left_share: np.ndarray,
            right_share: np.ndarray,
        ) -> np.ndarray:
            n_components = mixture.n_components
            total = np.zeros(n_cells * n_components)
            for start in range(0, len(marks), _SOFT_COUNT_BLOCK):
                block = slice(start, start + _SOFT_COUNT_BLOCK)
                responsibilities = mixture.responsibilities(marks[block])
                for sample, share in (
                    (left[block], left_share[block]),
                    (right[block], right_share[block]),
                ):
                    inside = sample >= 0
                    index = (
                        cell[sample[inside]][:, None] * n_components
                        + np.arange(n_components)[None]
                    )
                    total += np.bincount(
                        index.ravel(),
                        weights=(
                            share[inside, None] * responsibilities[inside]
                        ).ravel(),
                        minlength=n_cells * n_components,
                    )
            return total.reshape(n_cells, n_components).T

        rows = _map_in_threads(electrode_counts, *zip(*spike_events, strict=True))
        return np.concatenate(rows) if rows else np.zeros((0, n_cells))

    return counts


def _component_padding(mark_mixtures: list[MarkMixture | None]) -> int:
    """Components every electrode is padded to, a power of two.

    At least the largest mixture, so electrodes and refits share few compiled
    kernels.
    """
    largest = max((m.n_components for m in mark_mixtures if m is not None), default=1)
    return 1 << (largest - 1).bit_length()


class _PaddedElectrode(NamedTuple):
    """One fitted electrode's mixture and rate terms, padded for shared kernels.

    Host arrays: the compiled kernels take them as arguments, which moves
    them to the device with the call instead of one transfer each.
    """

    means: np.ndarray
    precisions_cholesky: np.ndarray
    is_component: np.ndarray
    coefficients: np.ndarray
    rate_caps: np.ndarray | None
    log_rates: np.ndarray | None
    n_components: int


def _padded_mixture(
    mixture: MarkMixture, n_components: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Means, precision factors and a validity mask padded to ``n_components``.

    Padding lets every electrode share one compiled kernel; padded components
    are masked out of the intensity.

    Parameters
    ----------
    mixture : MarkMixture
        Fitted mark mixture of one electrode.
    n_components : int
        Padded number of components, at least ``mixture.n_components``.

    Returns
    -------
    means : np.ndarray, shape (n_components, n_features)
    precisions_cholesky : np.ndarray, shape (n_components, n_features, n_features)
    is_component : np.ndarray of bool, shape (n_components,)
        False for padding.
    """
    n_features = mixture.means.shape[1]
    n_padding = n_components - mixture.n_components
    means = np.concatenate([mixture.means, np.zeros((n_padding, n_features))])
    precisions_cholesky = np.concatenate(
        [mixture.precisions_cholesky, np.tile(np.eye(n_features), (n_padding, 1, 1))]
    )
    is_component = np.arange(n_components) < mixture.n_components
    return means, precisions_cholesky, is_component


def _masked_log_density(
    features: jax.Array,
    means: jax.Array,
    precisions_cholesky: jax.Array,
    is_component: jax.Array,
    n_features: jax.Array,
) -> jax.Array:
    """``log N(m; mu_k, Sigma_k)``, shape (n_spikes, n_components).

    ``n_features`` is the mixture's own feature count; marks and components
    are zero-padded past it (see ``_StackedMixtures``). ``-inf`` for padded
    components, and for a mark that overflows float32 (an infinite feature
    gives NaN in the precision product): its density is zero under every
    component, as for a finite mark whose squared distance overflows.
    """
    log_density: jax.Array = estimate_log_gaussian_prob(
        features, means, precisions_cholesky, "full", n_features
    )
    return jnp.where(
        is_component[None] & ~jnp.isnan(log_density), log_density, -jnp.inf
    )


def _padded_electrode(
    mixture: MarkMixture,
    coefficients: np.ndarray,
    rate_caps: np.ndarray | None,
    log_rates: np.ndarray | None,
    n_components: int,
) -> _PaddedElectrode:
    """One fitted electrode's mixture and rate coefficients, padded to ``n_components``.

    Padded components get zero coefficients and no rate cap, and are masked out.
    """
    means, precisions_cholesky, is_component = _padded_mixture(mixture, n_components)
    return _PaddedElectrode(
        means,
        precisions_cholesky,
        is_component,
        pad_rows(coefficients, n_components),
        pad_rate_caps(rate_caps, n_components),
        log_rates,
        mixture.n_components,
    )


def _expected_rate(
    design: jax.Array | StencilDesign, model: _PaddedElectrode
) -> jax.Array:
    """Sum the floored, capped component rates at each design row, in Hz.

    Parameters
    ----------
    design : jax.Array, shape (n_rows, n_basis), or StencilDesign
        Rate-map basis at the positions (``rate_map_design``).
    model : _PaddedElectrode
        The electrode's padded terms.

    Returns
    -------
    rate : jax.Array, shape (n_rows,)
    """
    rates = capped_rates(glm_rates(design, model.coefficients), model.rate_caps)
    return rates @ model.is_component.astype(rates.dtype)


def _local_log_rates(
    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    environment: Environment,
    positions: np.ndarray,
    model: _PaddedElectrode,
    n_rows: int,
) -> jax.Array:
    """Log floored, capped rate of every padded component at positions, in Hz.

    Positions off the track are moved to the nearest interior bin center, as
    the local likelihood evaluates them.

    Parameters
    ----------
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate maps' basis.
    environment : Environment
        The fitted environment.
    positions : np.ndarray, shape (n_positions, n_position_dims)
        Positions, at most ``n_rows``.
    model : _PaddedElectrode
        The electrode's padded terms.
    n_rows : int
        Rows of the result; rows past the positions are padding.

    Returns
    -------
    log_rates : jax.Array, shape (n_rows, n_padded_components)
    """
    return jnp.log(
        capped_rates(
            glm_rates(
                rate_map_design(
                    emission_design_info,
                    snap_off_track_positions(positions, environment),
                    n_rows,
                ),
                model.coefficients,
            ),
            model.rate_caps,
        )
    )


def spike_rate_design(
    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    environment: Environment,
    positions: np.ndarray,
    dtype: DTypeLike | None = None,
) -> tuple[np.ndarray, ...]:
    """Return the rate-map basis at each spike's position, as host arrays.

    Positions off the track are moved to the nearest interior bin center, as
    the local likelihood evaluates them. The arrays are blocked with the
    spikes (``spike_block_passes``) and their rates are formed in the pass
    (``block_log_rates``).

    Parameters
    ----------
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate maps' basis.
    environment : Environment
        The fitted environment.
    positions : np.ndarray, shape (n_spikes, n_position_dims)
        Each spike's position.
    dtype : dtype, optional
        Float type of the values; JAX's default float type by default.

    Returns
    -------
    design : tuple of np.ndarray
        The design matrix ``(n_spikes, n_basis)``, or for an eigenmode basis
        the stencil indices and weights, each ``(n_spikes, n_corners)``
        (see ``StencilDesign``).
    """
    return host_rate_map_design(
        emission_design_info,
        snap_off_track_positions(positions, environment),
        dtype,
    )


class ScaledRates(NamedTuple):
    """Every electrode's bin rates, each bin's scaled by its largest component.

    Attributes
    ----------
    rates : jax.Array, shape (n_electrodes, n_components, n_bins)
        ``exp(log lambda_k(x) - b(x))``, at most 1; zero for padded
        components.
    log_scale : jax.Array, shape (n_electrodes, n_bins)
        ``b(x) = max_k log lambda_k(x)``.
    """

    rates: jax.Array
    log_scale: jax.Array


@jax.jit
def scaled_rates(log_rates: jax.Array) -> ScaledRates:
    """Scale every electrode's bin rates by each bin's largest (``ScaledRates``).

    Parameters
    ----------
    log_rates : jax.Array, shape (n_electrodes, n_bins, n_components)
        ``log lambda_k(x)`` in Hz; ``-inf`` for padded components.

    Returns
    -------
    ScaledRates
    """
    log_scale = jnp.max(log_rates, axis=2)
    return ScaledRates(
        jnp.swapaxes(jnp.exp(log_rates - log_scale[..., None]), 1, 2), log_scale
    )


def mixed_log_intensity(
    log_density: jax.Array, rates: jax.Array, log_rate_scale: jax.Array
) -> jax.Array:
    """``log sum_k N_k(m) lambda_k(x)`` of each spike at every bin, traced.

    A matrix product: with ``a(m) = max_k log N_k(m)`` and ``b(x) = max_k log
    lambda_k(x)``, the intensity is ``exp(a + b) * (exp(log N - a) @ exp(log
    lambda - b))``. Each factor is at most 1; a component whose density
    factor underflows contributes less than ``exp(-87)`` of the largest
    density times the largest rate ratio, which is bounded by the rate floor.
    A spike whose density is ``-inf`` under every component (a mark beyond
    float32's range) gets a zero scale and a ``-inf`` intensity.

    Parameters
    ----------
    log_density : jax.Array, shape (block_rows, n_components)
        Each spike's log density under each component (or candidate).
    rates : jax.Array
        The electrode's scaled rates (``ScaledRates.rates``), shape
        (n_components, n_bins), or each spike's candidates', shape
        (block_rows, n_components, n_bins).
    log_rate_scale : jax.Array, shape (n_bins,)
        The electrode's ``ScaledRates.log_scale``.

    Returns
    -------
    log_intensity : jax.Array, shape (block_rows, n_bins)
    """
    log_scale = jnp.max(log_density, axis=1)
    log_scale = jnp.where(jnp.isfinite(log_scale), log_scale, 0.0)
    densities = jnp.exp(log_density - log_scale[:, None])
    if rates.ndim == 2:
        mixed = jnp.matmul(densities, rates, precision=jax.lax.Precision.HIGHEST)
    else:
        mixed = jnp.einsum(
            "bj,bjn->bn", densities, rates, precision=jax.lax.Precision.HIGHEST
        )
    return jnp.log(mixed) + log_scale[:, None] + log_rate_scale[None]


class SpikeRateTerms(NamedTuple):
    """Every electrode's rate-map coefficients, stacked for the rates at its spikes.

    Attributes
    ----------
    coefficients : jax.Array, shape (n_electrodes, n_components, n_basis)
    rate_caps : jax.Array, shape (n_electrodes, n_components), or None
        ``inf`` for padded components; None for models fit without caps.
    grid_values : jax.Array, shape (n_grid_bins, n_basis), or None
        An eigenmode basis's grid values (``StencilDesign``); None for a
        design matrix.
    """

    coefficients: jax.Array
    rate_caps: jax.Array | None
    grid_values: jax.Array | None


def block_log_rates(
    spike_design: tuple[jax.Array, ...],
    terms: SpikeRateTerms,
    block: jax.Array,
    electrode: jax.Array,
) -> jax.Array:
    """Log floored, capped rate of every component at a block's spikes, traced.

    Parameters
    ----------
    spike_design : tuple of jax.Array, each shape (n_blocks, block_rows, ...)
        The blocked ``spike_rate_design``; zero on padding rows.
    terms : SpikeRateTerms
        Every electrode's coefficients.
    block : jax.Array, scalar int
        The block.
    electrode : jax.Array, scalar int
        Its electrode.

    Returns
    -------
    log_rates : jax.Array, shape (block_rows, n_components)
        In Hz.
    """
    if terms.grid_values is None:
        design: jax.Array | StencilDesign = spike_design[0][block]
    else:
        indices, weights = spike_design
        design = StencilDesign(terms.grid_values, indices[block], weights[block])
    return jnp.log(
        capped_rates(
            glm_rates(design, terms.coefficients[electrode]),
            None if terms.rate_caps is None else terms.rate_caps[electrode],
        )
    )


def stacked_rate_terms(
    models: Sequence[Any],
    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    dtype: DTypeLike | None = None,
) -> SpikeRateTerms:
    """Stack every electrode's padded rate coefficients and caps (``SpikeRateTerms``).

    Parameters
    ----------
    models : sequence
        Each electrode's padded terms, with ``coefficients`` and
        ``rate_caps``; None for a zero-rate electrode, which takes the first
        fitted electrode's terms, which no spike reads. At least one is not
        None.
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate maps' basis.
    dtype : dtype, optional
        Float type of an eigenmode basis's grid values; JAX's default float
        type by default.

    Returns
    -------
    terms : SpikeRateTerms
    """
    fitted = [model for model in models if model is not None]
    has_caps = any(model.rate_caps is not None for model in fitted)
    coefficients, caps = stacked_electrode_terms(
        models,
        [
            (
                model.coefficients,
                # A cap of inf leaves its rate unchanged.
                None
                if not has_caps
                else np.full(len(model.coefficients), np.inf)
                if model.rate_caps is None
                else model.rate_caps,
            )
            for model in fitted
        ],
    )
    return SpikeRateTerms(
        coefficients,
        caps,
        emission_design_info.device_grid_values(dtype)
        if isinstance(emission_design_info, EigenmodeBasis)
        else None,
    )


class _StackedMixtures(NamedTuple):
    """Every electrode's padded mark mixture, padded to shared shapes for one pass.

    Electrodes already share their padded component count
    (``_component_padding``). Mark features are padded with zero means and
    identity precision factors, so with zero-padded marks they add exactly
    zero to every squared distance; ``n_features`` keeps each electrode's own
    feature count for the normalizer. An electrode without a fitted mixture
    holds the first fitted electrode's terms, which no spike reads.

    Attributes
    ----------
    means : jax.Array, shape (n_electrodes, n_components, n_features)
    precisions_cholesky : jax.Array, shape (n_electrodes, n_components, n_features, n_features)
    is_component : jax.Array of bool, shape (n_electrodes, n_components)
    n_features : jax.Array, shape (n_electrodes,)
        Each electrode's own feature count, in the means' dtype.
    """

    means: jax.Array
    precisions_cholesky: jax.Array
    is_component: jax.Array
    n_features: jax.Array


def _stacked_mixtures(
    models: Sequence[_PaddedElectrode | None],
) -> _StackedMixtures:
    """Stack every electrode's padded mixture (see ``_StackedMixtures``) on the host.

    Parameters
    ----------
    models : sequence of _PaddedElectrode or None
        Per electrode; None for a zero-rate electrode. At least one is not.

    Returns
    -------
    stacked : _StackedMixtures
    """
    fitted = [model for model in models if model is not None]
    width = max(model.means.shape[1] for model in fitted)

    def padded(model: _PaddedElectrode) -> tuple[np.ndarray, ...]:
        n_features = model.means.shape[1]
        return (
            np.pad(model.means, ((0, 0), (0, width - n_features))),
            identity_padded(model.precisions_cholesky, width),
            model.is_component,
            np.asarray(n_features, dtype=model.means.dtype),
        )

    return _StackedMixtures(
        *stacked_electrode_terms(models, [padded(model) for model in fitted])
    )


def stacked_scaled_rates(
    models: Sequence[Any], dtype: DTypeLike | None = None
) -> ScaledRates:
    """Every electrode's bin rates, stacked and scaled (``scaled_rates``).

    Parameters
    ----------
    models : sequence
        Each electrode's padded terms, with ``log_rates`` (n_bins,
        n_components), ``n_components`` and ``is_component``; None for a
        zero-rate electrode, which takes the first fitted electrode's rates,
        which no spike reads. At least one is not None.
    dtype : dtype, optional
        Float type of the rates; the log rates' by default.

    Returns
    -------
    ScaledRates
    """
    (log_rates,) = stacked_electrode_terms(
        models,
        [
            # Padded components get -inf log rates, whose scaled rates are zero.
            (
                np.pad(
                    np.asarray(model.log_rates, dtype=dtype),
                    ((0, 0), (0, len(model.is_component) - model.n_components)),
                    constant_values=-np.inf,
                ),
            )
            for model in models
            if model is not None
        ],
    )
    return cast(ScaledRates, scaled_rates(log_rates))


@partial(jax.jit, static_argnames=("indices_are_sorted",), donate_argnums=0)
def _add_mark_intensities(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    mixtures: _StackedMixtures,
    rates: ScaledRates,
    *,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add every electrode's non-local log intensities to their rows.

    One compiled pass over every electrode's spike blocks, each with its
    electrode's mixture and rates (``mixed_log_intensity``).

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every fitted electrode's decoding spikes; marks zero on padded
        features.
    mixtures : _StackedMixtures
        Every electrode's mark mixture.
    rates : ScaledRates
        Every electrode's scaled bin rates.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        log_density = _masked_log_density(
            blocks.marks[block],
            mixtures.means[electrode],
            mixtures.precisions_cholesky[electrode],
            mixtures.is_component[electrode],
            mixtures.n_features[electrode],
        )
        # A mark beyond float32's range has a -inf intensity, which leaves
        # the background.
        return mixed_log_intensity(
            log_density, rates.rates[electrode], rates.log_scale[electrode]
        )

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


@partial(jax.jit, static_argnames=("indices_are_sorted",), donate_argnums=0)
def _add_mark_local_terms(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    mixtures: _StackedMixtures,
    spike_design: tuple[jax.Array, ...],
    rate_terms: SpikeRateTerms,
    *,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add every electrode's local spike terms to their rows.

    One compiled pass over every electrode's spike blocks, as
    ``_add_mark_intensities``, at each spike's own position.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every fitted electrode's decoding spikes; marks zero on padded
        features.
    mixtures : _StackedMixtures
        Every electrode's mark mixture.
    spike_design : tuple of jax.Array, each shape (n_blocks, block_rows, ...)
        The rate-map basis at each spike's position (``spike_rate_design``).
    rate_terms : SpikeRateTerms
        Every electrode's rate coefficients.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows,)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        log_density = _masked_log_density(
            blocks.marks[block],
            mixtures.means[electrode],
            mixtures.precisions_cholesky[electrode],
            mixtures.is_component[electrode],
            mixtures.n_features[electrode],
        )
        log_rates = block_log_rates(spike_design, rate_terms, block, electrode)
        return jax.scipy.special.logsumexp(log_density + log_rates, axis=1)

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


@requires_time_edges
def predict_clusterless_mark_glm_log_likelihood(
    position_time: ArrayLike | None,
    position: ArrayLike | None,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    *,
    environment: Environment,
    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    mark_mixtures: list[MarkMixture | None],
    rate_coefficients: list[np.ndarray | None],
    log_rate_maps: list[np.ndarray | None],
    summed_ground_process_intensity: np.ndarray,
    mean_rates: np.ndarray,
    rate_caps: list[np.ndarray | None] | None = None,
    is_local: bool = False,
    spike_block_size: int = 1000,
    disable_progress_bar: bool = False,
    row_slice: slice | None = None,
    time_edges: np.ndarray,
    algorithm: str | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    mark_dimensions: list[int],
    mark_reference: list[MarkReference | None],
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    environment_grid: dict[str, Any] | None = None,
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """Predict the (non-local or local) log likelihood of the mark-mixture GLM.

    Parameters
    ----------
    position_time : array_like or None, shape (n_time_position,)
        Tracking timestamps in seconds; read only for the local likelihood.
        May be None when ``is_local`` is False.
    position : array_like or None, shape (n_time_position, n_position_dims)
        Animal position; read only for the local likelihood.
        May be None when ``is_local`` is False.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Decoding spike times per electrode.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_features)
        Decoding spike marks per electrode.
    environment : Environment
        The environment the model was fit on.
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate maps' basis, from the fit.
    mark_mixtures : list of MarkMixture or None
        Per electrode, from the fit; None for a zero-rate electrode.
    rate_coefficients : list of np.ndarray or None
        Per electrode, shape (n_components, n_coefficients), from the fit.
    log_rate_maps : list of np.ndarray or None
        Per electrode, shape (n_interior_bins, n_components), from the fit.
    summed_ground_process_intensity : np.ndarray, shape (n_interior_bins,)
        Summed component rates in Hz, from the fit.
    mean_rates : np.ndarray, shape (n_electrodes,)
        Mean rate per electrode in Hz, from the fit (validated, not used).
    rate_caps : list of np.ndarray or None, optional
        Per electrode, shape (n_components,), in Hz, from the fit: the Local
        state's rates at the animal's position are clamped at them (``log_rate_maps``
        already are). By default None, as models fit before caps were stored
        have it: no clamp.
    is_local : bool, optional
        If True, evaluate at the animal's position: the expected count at each
        bin's center and each spike's term at its own time. By default False
        (every interior bin).
    spike_block_size : int, optional
        Decode spikes scored per block, by default 1000.
    disable_progress_bar : bool, optional
        If True, hide the per-electrode progress bar. By default False.
    row_slice : slice | None, optional
        Contiguous range of output rows to compute, by default None (all rows).
        ``time_edges`` stay the FULL decoding edges.
    time_edges : np.ndarray, shape (n_bins + 1,), keyword-only
        Decoding bin edges.
    algorithm : str, optional
        The algorithm the fit recorded. Accepted so the encoding dictionary
        can be passed as keywords; unused.
    mark_dimensions : list of int, keyword-only
        Mark dimension per electrode, from the fit.
    mark_reference : list of MarkReference or None, keyword-only
        Reference mark density per electrode for the background intensity.
    rate_units : str, default="Hz", keyword-only
        Rate units recorded by the fit; anything other than ``"Hz"`` raises.
    encoding_exposure_seconds : float, optional, keyword-only
        Recorded by the fit; unused.
    environment_grid : dict | None, optional
        The fit's record of the environment's grid; prediction raises if the
        environment has since been refit to another grid.
    _spike_time_order : SpikeTimeOrder, optional
        Internal ordering preparation shared across a detector's states and
        chunks; direct callers omit it.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode grid; direct callers omit it.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_interior_bins) or (n_rows, 1)
        Non-local or local (``is_local``) log likelihood. ``n_rows`` is
        ``n_bins`` unless ``row_slice`` is given.
    """
    validate_encoding_contract(rate_units, environment, environment_grid)
    spike_block_size = validate_positive_int("spike_block_size", spike_block_size)
    rows = prepare_decode_rows(time_edges, row_slice, _time_grid, _spike_time_order)
    spike_times = as_arrays(spike_times)
    spike_waveform_features = as_arrays(spike_waveform_features)
    validate_population_lengths(
        "electrode",
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
        mark_mixtures=mark_mixtures,
        mean_rates=mean_rates,
        mark_dimensions=mark_dimensions,
        mark_reference=mark_reference,
    )
    for electrode, (electrode_times, electrode_marks, expected) in enumerate(
        zip(spike_times, spike_waveform_features, mark_dimensions, strict=True)
    ):
        validate_spike_feature_pair(electrode_times, electrode_marks, electrode)
        if np.shape(electrode_marks)[1] != expected:
            msg = f"waveform feature dimension changed for electrode {electrode}"
            raise ValidationError(
                msg,
                expected=f"{expected} features per spike",
                got=f"{np.shape(electrode_marks)[1]} features",
                hint="Use the same waveform feature representation at fit and predict.",
            )

    n_rows = rows.stop - rows.start
    durations = jnp.asarray(rows.durations())
    if is_local:
        # Bound once here and read by add_electrode below, on this path only.
        local_position_time, local_position = require_position(
            position_time, position, "local clusterless mark GLM likelihood"
        )
        local_position_time = np.asarray(local_position_time)
        local_position = np.asarray(local_position)
        local_position = (
            local_position if local_position.ndim > 1 else local_position[:, None]
        )
        row_position = snap_off_track_positions(
            get_position_at_time(
                local_position_time,
                local_position,
                decode_bin_centers(rows.time_edges, rows.start, rows.stop),
                environment,
            ),
            environment,
        )
        row_design = rate_map_design(emission_design_info, row_position)
        expected_rate = jnp.zeros((n_rows,))
        log_likelihood = jnp.zeros((n_rows,))
    else:
        log_likelihood = -durations[:, None] * (
            jnp.asarray(summed_ground_process_intensity)[None]
            + background_rate(len(spike_times))
        )

    n_components = _component_padding(mark_mixtures)
    # Each fitted electrode's mixture and rate coefficients, padded to a fixed
    # component count so that electrodes share one compiled rate kernel;
    # padded components are masked out. None marks a zero-rate electrode.
    fitted_terms = [
        None if mixture is None else (mixture, coefficients, caps, log_rates)
        for mixture, coefficients, caps, log_rates in zip(
            mark_mixtures,
            rate_coefficients,
            rate_caps or [None] * len(mark_mixtures),
            log_rate_maps,
            strict=True,
        )
    ]

    def padded_model(terms: tuple[MarkMixture, Any, Any, Any]) -> _PaddedElectrode:
        mixture, coefficients, caps, log_rates = terms
        # A fitted mixture has its rate coefficients.
        return _padded_electrode(
            mixture, cast(np.ndarray, coefficients), caps, log_rates, n_components
        )

    electrode_models = [
        None if terms is None else padded_model(terms) for terms in fitted_terms
    ]
    if is_local:
        for model in electrode_models:
            if model is not None:
                expected_rate = expected_rate + _expected_rate(row_design, model)

    def add_fitted(
        log_likelihood: jax.Array,
        spikes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
        electrode_spikes: list[ElectrodeSpikes],
        *,
        indices_are_sorted: bool,
    ) -> jax.Array:
        # Every fitted electrode's spikes, in blocks of one shape, are scored
        # by one compiled pass; a few block counts and block rows let
        # electrodes and chunks share it.
        mixtures = _stacked_mixtures(electrode_models)
        if is_local:
            # The rate basis at each spike's position, blocked with the
            # spikes; each block's rates are formed in the pass.
            rate_terms = stacked_rate_terms(electrode_models, emission_design_info)
            spike_design = [
                spike_rate_design(
                    emission_design_info,
                    environment,
                    get_position_at_time(
                        local_position_time,
                        local_position,
                        select_spike_rows(s.times, s.selection),
                        environment,
                    ),
                )
                for s in electrode_spikes
            ]
            for blocks, block_design in mixture_block_passes(
                spikes,
                n_rows,
                mark_dimensions,
                LOCAL_SPIKE_BLOCK,
                per_spike=list(zip(*spike_design, strict=True)),
                width=mixtures.means.shape[-1],
            ):
                log_likelihood = _add_mark_local_terms(
                    log_likelihood,
                    blocks,
                    mixtures,
                    block_design,
                    rate_terms,
                    indices_are_sorted=indices_are_sorted,
                )
            return log_likelihood
        rates = stacked_scaled_rates(electrode_models)
        for blocks, _ in mixture_block_passes(
            spikes,
            log_likelihood.shape[0],
            mark_dimensions,
            spike_block_size,
            width=mixtures.means.shape[-1],
        ):
            log_likelihood = _add_mark_intensities(
                log_likelihood,
                blocks,
                mixtures,
                rates,
                indices_are_sorted=indices_are_sorted,
            )
        return log_likelihood

    # A zero-rate electrode (no fitted mixture): each observed spike is
    # explained by the background alone, uniformly across position bins.
    log_likelihood = add_batched_electrode_spike_terms(
        log_likelihood,
        spike_times,
        spike_waveform_features,
        mark_reference,
        [model is not None for model in electrode_models],
        add_fitted,
        rows=rows,
        log_background_floor=LOG_RATE_EPS_HZ,
        desc=f"{'Local' if is_local else 'Position-Bin'} Likelihood (mark GLM)",
        disable_progress_bar=disable_progress_bar,
    )

    duration_evidence = log_bin_duration_evidence(
        spike_times,
        rows.time_edges,
        row_slice,
        rows.spike_time_order,
        _time_grid=rows.time_grid,
    )
    if is_local:
        log_likelihood = log_likelihood - durations * (
            expected_rate + background_rate(len(spike_times))
        )
        return (log_likelihood + duration_evidence)[:, None]
    return log_likelihood + duration_evidence[:, None]


def _electrode_model(
    encoding_model: dict[str, Any], electrode: int
) -> _PaddedElectrode:
    """One electrode's padded terms, padded as predict pads every electrode."""
    mixtures = encoding_model["mark_mixtures"]
    mixture = mixtures[electrode]
    if mixture is None:
        msg = f"electrode {electrode} has no fitted encoding spikes"
        raise ValueError(msg)
    rate_caps = encoding_model.get("rate_caps")
    return _padded_electrode(
        mixture,
        np.asarray(encoding_model["rate_coefficients"][electrode]),
        None if rate_caps is None else rate_caps[electrode],
        encoding_model["log_rate_maps"][electrode],
        _component_padding(mixtures),
    )


def electrode_ground_intensity(
    encoding_model: dict[str, Any], electrode: int, positions: ArrayLike
) -> np.ndarray:
    """One electrode's expected spike rate at positions, as the local likelihood.

    The sum of its components' floored, capped GLM rates at the positions, moved onto
    the track as ``predict_clusterless_mark_glm_log_likelihood`` moves them,
    without the background rate. Computes in JAX's default float type.

    Parameters
    ----------
    encoding_model : dict
        A fitted mark GLM encoding model.
    electrode : int
        Electrode index.
    positions : array_like, shape (n_positions, n_position_dims)
        Positions.

    Returns
    -------
    ground_intensity : np.ndarray, shape (n_positions,)
        Hz.
    """
    model = _electrode_model(encoding_model, electrode)
    design = rate_map_design(
        encoding_model["emission_design_info"],
        snap_off_track_positions(np.asarray(positions), encoding_model["environment"]),
    )
    return np.asarray(_expected_rate(design, model))


def electrode_component_log_rates(
    encoding_model: dict[str, Any], electrode: int, positions: ArrayLike
) -> np.ndarray:
    """Log rate of each of an electrode's components at positions, as the local likelihood.

    Parameters
    ----------
    encoding_model : dict
        A fitted mark GLM encoding model.
    electrode : int
        Electrode index.
    positions : array_like, shape (n_positions, n_position_dims)
        Positions; off-track positions move to the nearest interior bin center.

    Returns
    -------
    log_rates : np.ndarray, shape (n_positions, n_components)
        Floored, capped log rates in Hz, in the order of the mark mixture's
        components.
    """
    positions = np.asarray(positions)
    model = _electrode_model(encoding_model, electrode)
    log_rates = _local_log_rates(
        encoding_model["emission_design_info"],
        encoding_model["environment"],
        positions,
        model,
        len(positions),
    )
    return np.asarray(log_rates)[:, : model.n_components]


def electrode_spike_log_intensities(
    encoding_model: dict[str, Any],
    electrode: int,
    marks: ArrayLike,
    log_background: ArrayLike,
    positions: ArrayLike | None = None,
) -> np.ndarray:
    """Each spike's log marked intensity plus its background, as predict scores it.

    ``log(lambda(x, m) + exp(log_background))`` with ``lambda(x, m) = sum_k
    lambda_k(x) N_k(m)``: at each spike's position (the local likelihood's
    spike term) or at every interior bin (the non-local one), from the same
    compiled kernels as ``predict_clusterless_mark_glm_log_likelihood``.

    Parameters
    ----------
    encoding_model : dict
        A fitted mark GLM encoding model.
    electrode : int
        Electrode index.
    marks : array_like, shape (n_spikes, n_features)
        Waveform features of the spikes.
    log_background : array_like, shape (n_spikes,)
        Log background intensity of each spike in Hz, ``-inf`` for none
        (predict uses ``background_log_intensity`` with ``LOG_RATE_EPS_HZ``).
    positions : array_like, shape (n_spikes, n_position_dims), optional
        Each spike's position for the local term; off-track positions move to
        the nearest interior bin center. None for every interior bin.

    Returns
    -------
    log_intensity : np.ndarray, shape (n_spikes,) or (n_spikes, n_interior_bins)
        Hz.
    """
    model = _electrode_model(encoding_model, electrode)
    marks = np.asarray(marks)
    log_background = np.asarray(log_background, dtype=float)
    n_spikes = len(marks)
    block_size = int(encoding_model.get("spike_block_size", 1000))
    spikes = [(0, marks, log_background, own_rows(n_spikes, n_spikes))]
    mixtures = _stacked_mixtures([model])
    if positions is not None:
        rate_terms = stacked_rate_terms([model], encoding_model["emission_design_info"])
        log_intensity = jnp.zeros((n_spikes,))
        for blocks, block_design in mixture_block_passes(
            spikes,
            n_spikes,
            [marks.shape[1]],
            LOCAL_SPIKE_BLOCK,
            per_spike=[
                [design]
                for design in spike_rate_design(
                    encoding_model["emission_design_info"],
                    encoding_model["environment"],
                    np.asarray(positions),
                )
            ],
        ):
            log_intensity = _add_mark_local_terms(
                log_intensity,
                blocks,
                mixtures,
                block_design,
                rate_terms,
                indices_are_sorted=True,
            )
        return np.asarray(log_intensity)
    rates = stacked_scaled_rates([model])
    log_intensity = jnp.zeros((n_spikes, rates.log_scale.shape[1]))
    for blocks, _ in mixture_block_passes(
        spikes, n_spikes, [marks.shape[1]], block_size
    ):
        log_intensity = _add_mark_intensities(
            log_intensity, blocks, mixtures, rates, indices_are_sorted=True
        )
    return np.asarray(log_intensity)
