"""Clusterless probe-geometry structured mixture likelihood.

Designed for high-density multielectrode probes (polymer shanks, silicon
probes, Neuropixels) while falling back cleanly to dense groups (tetrodes) when
contact coordinates are not supplied.

Each electrode's joint mark intensity is a Gaussian mixture over marks with a
Poisson GLM spatial rate map per component:

    lambda_e(x, m) = sum_k lambda_ek(x) N(m; mu_ek, Sigma_ek) + beta q_e(m),

where every component ``k`` has:

- a local contact support ``S_k`` of at most ``max_local_channels`` contacts
  within ``neighborhood_radius`` of its peak contact (inferred automatically
  from contact pitch when ``contact_positions`` is given; all channels when
  ``contact_positions`` is None);
- a factor-analysis-plus-noise covariance ``Sigma_ek = Psi_e + U_ek U_ek^T``
  with ``U_ek`` of rank at most ``covariance_rank`` supported strictly on
  ``S_k`` (using a symmetric ZCA whitener when measured ``noise_covariances``
  are supplied, and estimating a shared per-channel diagonal residual variance
  ``Psi_e`` otherwise; ``covariance_rank=None`` uses full covariance on
  ``S_k``);
- a Poisson GLM rate map ``lambda_ek(x)`` on ``sorted_spikes_glm``'s spline
  basis (branch splines on track graphs, picklable tensor splines in 1-D/2-D).
  Every rate the model reports is the fitted map clamped at the component's
  rate cap, ``min(lambda_ek(x), rate_caps[e][k])``: the largest fitted rate
  over the fit's training positions (see ``training_rate_caps``), since the
  basis can extrapolate far above that where the fit had no data.
  ``rate_coefficients`` hold the unclamped maps.

In ``Psi_e``-standardized coordinates, each component's covariance on ``S_k``
is stored in orthonormal eigenbasis form ``(I - Q_k Q_k^T) + Q_k diag(lam_k)
Q_k^T``, which evaluates the exact full-channel Mahalanobis distance in
``O(|S_k| * r)`` time as a pure sum of squares without catastrophic float32
cancellation, while preserving exact normalization over all ``C`` channels so
``mark_reference`` and ``No-Spike`` remain unit-consistent.

Fitting uses probe-tiled local initialization merged into one whole-shank
mixture followed by warm-started generalized EM (joint position-mark
responsibilities, exact monotone factor-analysis mark M-step, and warm-started
damped Newton GLM rate-map updates on a cached position-cell basis), with
blocked inner-validation early stopping and exact iteration-0 fallback. At
prediction time, an optional ``max_candidate_components`` approximation
scores each spike against only the components nearest its peak contact, for
sub-linear scoring on Neuropixels-scale component counts.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike, DTypeLike
from scipy.special import gammaincinv, logsumexp

from non_local_detector._squarem import SquaremSteplength, squarem_cycle
from non_local_detector._warnings import user_stacklevel
from non_local_detector.checkpointed_inference import _default_device
from non_local_detector.encoding_time import (
    EncodingSupport,
    prepare_encoding_support,
    warn_if_no_encoding_exposure,
)
from non_local_detector.environment import Environment
from non_local_detector.exceptions import (
    DataQualityWarning,
    ParameterWarning,
    ValidationError,
)
from non_local_detector.likelihoods import rate_map_prior
from non_local_detector.likelihoods._mark_stationarity import (
    _best_component_distance,
    warn_on_transient_mark_blocks,
)
from non_local_detector.likelihoods.clusterless_gmm import DEFAULT_GMM_REG_COVAR
from non_local_detector.likelihoods.clusterless_mark_glm import (
    _MIN_COMPONENT_SPIKES,
    DEFAULT_MARK_FIT_MAX_SPIKES,
    MarkMixture,
    ScaledRates,
    SpikeRateTerms,
    _accelerator_turn,
    _map_in_threads,
    block_log_rates,
    fit_mark_mixture,
    mixed_log_intensity,
    spike_rate_design,
    stacked_rate_terms,
    stacked_scaled_rates,
)
from non_local_detector.likelihoods.clusterless_spikes import (
    ElectrodeSpikes,
    add_batched_electrode_spike_terms,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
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
    padded_repair_count,
    padded_spike_count,
    padded_tile_count,
    power_of_two_below,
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
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_log_intensity,
    background_rate,
    fit_mark_references,
)
from non_local_detector.likelihoods.probe_geometry import (
    COPIED_CONTACT_MIN_CORRELATION,
    COPIED_CONTACT_MIN_DISTANCE_UM,
    DEFAULT_MAX_LOCAL_CHANNELS,
    ProbeGeometry,
    build_probe_tiles,
    compute_local_neighborhoods,
    compute_zca_whitener,
    find_copied_contacts,
    resolve_probe_geometry,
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
    _validate_penalty_matrix,
    capped_rates,
    default_rate_map_basis,
    fit_prepared_rate_maps,
    glm_rates,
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
    "ClusterlessProbeMixtureEncodingModel",
    "ProbeGeometry",
    "ProbeMarkMixture",
    "fit_clusterless_probe_mixture_encoding_model",
    "predict_clusterless_probe_mixture_log_likelihood",
]

# Spikes processed per block during EM E-steps to bound device workspace.
_E_STEP_BLOCK = 4096
# Most E-step blocks a pass's loops run at once (``_filled_chunk_loop``):
# more take more device memory and compile time.
_E_STEP_CHUNK = 16
# Most elements of a chunk's per-block workspace (``_e_step_chunk``), 1 GiB in
# float64.
_E_STEP_CHUNK_ELEMENTS = 1 << 27
# Most E-step blocks of a pass that electrodes share (``_pack_passes``),
# unless their batch splits electrodes into passes of more
# (``_batch_pass_shapes``), and, with the statistics on the host, of the
# electrodes that share their signature's block count. An electrode with
# more blocks has a pass, or a call, of its own, of its blocks rounded up
# to a power of two. The float64 (n_blocks, block, n_components)
# responsibilities a training E-step call keeps grow with its blocks:
# 256 MiB at 128 blocks of 4,096 spikes and 64 components.
_E_STEP_PASS_BLOCKS = 128
# A batch shape's passes are at most the smallest of its runs' passes
# (``_pack_passes``, padded as ``_padded_pass_sizes`` pads them) that is at
# least 1 / _E_STEP_PASS_SPLIT of the largest (``_batch_pass_shapes``): a
# run with larger passes splits their electrodes into passes of that size,
# which share the others' compiled call, and a rest packed with its smaller
# electrodes (``_run_passes``).
_E_STEP_PASS_SPLIT = 4
# Most device memory the blocks past their own of all the training passes of
# a batch signature, over every run, may take in all so that passes share a
# larger pass's compiled call (``_padded_pass_sizes``): 256 MiB. Each run's
# take at most the rows its passes save on its electrodes' own uploads too.
# With the statistics on the host, most device memory the padding of a
# run's electrodes may take (``_host_statistics_blocks``).
_E_STEP_PADDING_BYTES = 1 << 28
# Spikes per block of the device position-free responsibilities (bounds the
# float64 (block, n_components, n_channels) workspace).
_POSITION_FREE_BLOCK = 8192
# Bounds the float64 (2, block, n_cells) one-hot share spread of a
# _position_free_statistics_block call: blocks hold fewer rows where there
# are many position cells.
_POSITION_FREE_SPREAD_BYTES = 128 * 2**20
# Most position cells for which _position_free_statistics_device sums with
# one-hot products, whose work grows with the cells; with more it sums each
# block's sorted cell runs (_add_counts), whose work does not. On an
# A100, 65,536 spikes of a 32-channel, 32-component mixture took 17, 34, 52,
# 103 and 363 ms by one-hot products at 256, 4,096, 6,144, 16,384 and 65,536
# cells, and 34, 38, 35, 40 and 48 ms by cell runs.
_POSITION_FREE_ONE_HOT_MOST_CELLS = 4096
# Initial fits at once on an accelerator. They take turns on it, so more
# only wait, and they slow the k-means of the others (which hold the GIL in
# turns) and the turn's own host work. On an A100, the RS58 probe's 55
# initial fits took 9.3 s on 55 threads, 6.6 s on 8 and 7.1 s on 16; the
# gio053 Neuropixels probe's 50 took 19.0, 15.8 and 16.0 s.
_ACCELERATOR_INITIAL_FITS = 8
# Most chunks of each E-step block's spikes whose float64 scatter products on
# local supports are taken separately and summed (``_scatter_splits``): on an
# A100, 8 chunks of 4096-spike blocks ran them 2.4-3.4 times faster than one
# product over the block (supports of 8-32 of 32-128 channels), and 4 or 16
# no faster.
_SCATTER_SPLITS = 8
# Target float64 elements in the (block, n_channel_pairs) outer-product block
# of the full-support mark M-step (~8 MiB, cache-sized: larger blocks were
# slower on 32 channels).
_M_STEP_BLOCK_ELEMENTS = 1 << 20
# Target maximum elements in the (block, k_cand, n_bins) candidate gather tensor
# (~16 MiB in float32) so 2-D grids stay memory-bounded.
_CANDIDATE_GATHER_ELEMENTS = 1 << 22
# Minimum responsibility mass before a component keeps its previous parameters
# during intermediate EM iterations.
_MIN_RESPONSIBILITY_MASS = 1e-8
# Electrodes with more channels than this get a warning when fit without
# measured noise covariances. On tetrodes (4 channels) every component's full
# covariance spans all channels and the fit matched the mark GLM (j16: 87.3
# nats/s of held-out information both); on 26-32-contact shanks (RS58) it lost
# 4.0 nats/s to the mark GLM without measured noise and gained 10.9-20.7 with
# it.
_MAX_CHANNELS_WITHOUT_NOISE = 4
# Stratified quantile edges for the 5-point Gamma(nu/2, nu/2) scale mixture
# approximating Student-t heavy tails on both local supports S_k and
# independent off-support channels while preserving exponential tail decay
# along every coordinate and ray (strict No-Spike tail dominance).
_TAIL_QUADRATURE_EDGES = np.array([0.0, 0.02, 0.10, 0.35, 0.70, 1.0], dtype=np.float64)
# Strict lower bound on tail_df: must exceed MarkReference's nu=3 so the
# heavy-tail parameterization stays strictly lighter-tailed than the No-Spike
# reference in both the biophysical regime and the asymptotic tails.
_MIN_TAIL_DF = 3.0


def _validate_tail_df(tail_df: Any) -> float | None:
    """Validate optional heavy-tail degrees of freedom (None or finite float > 3)."""
    if tail_df is None:
        return None
    if isinstance(tail_df, (bool, np.bool_)) or not isinstance(
        tail_df, (int, float, np.integer, np.floating)
    ):
        msg = "tail_df must be None or a finite float > 3.0"
        raise ValidationError(msg, expected="None or float > 3.0", got=repr(tail_df))
    val = float(tail_df)
    if not (np.isfinite(val) and val > _MIN_TAIL_DF):
        msg = (
            f"tail_df must be None or a finite float strictly greater than "
            f"{_MIN_TAIL_DF} (MarkReference degrees of freedom)"
        )
        raise ValidationError(msg, expected="None or float > 3.0", got=repr(tail_df))
    return val


def _tail_scale_quadrature(tail_df: float) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(log_weights, scales)`` for the 5-point Gamma scale mixture.

    Uses a 5-point stratified quantile quadrature of ``Gamma(tail_df / 2,
    tail_df / 2)`` on both each component's local support ``S_k`` and each
    independent off-support channel ``c not in S_k``. This reproduces
    Student-t heavy tails across biophysical burst, collision, and drift
    amplitudes while retaining exponential tail decay along every single
    coordinate and ray in ``R^C`` for strict ``No-Spike`` artifact dominance.
    """
    half_nu = 0.5 * float(tail_df)
    weights = np.diff(_TAIL_QUADRATURE_EDGES)
    mids = 0.5 * (_TAIL_QUADRATURE_EDGES[:-1] + _TAIL_QUADRATURE_EDGES[1:])
    scales = np.asarray(gammaincinv(half_nu, mids) / half_nu, dtype=np.float64)
    log_weights = np.log(weights)
    return log_weights, scales


def _gsm_expected_scale(
    d2: np.ndarray,
    dim: float,
    log_w_q: np.ndarray,
    log_s_q: np.ndarray,
    scales_q: np.ndarray,
) -> np.ndarray:
    """Exact posterior precision scale ``E[s | d2]`` for the 5-point Gamma mixture."""
    offsets = log_w_q + 0.5 * dim * log_s_q
    max_t = offsets[0] - 0.5 * scales_q[0] * d2
    for m in range(1, len(scales_q)):
        np.maximum(max_t, offsets[m] - 0.5 * scales_q[m] * d2, out=max_t)
    num = np.zeros_like(d2, dtype=np.float64)
    den = np.zeros_like(d2, dtype=np.float64)
    for m in range(len(scales_q)):
        w = np.exp((offsets[m] - 0.5 * scales_q[m] * d2) - max_t)
        den += w
        num += w * scales_q[m]
    return num / den


def _validate_nonnegative_int(name: str, value: Any) -> int:
    """Reject values that are not non-negative integers."""
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < 0
    ):
        msg = f"{name} must be a non-negative integer"
        raise ValidationError(msg, expected="int >= 0", got=repr(value))
    return int(value)


def _validate_predict_options(
    spike_block_size: Any, max_candidate_components: Any
) -> tuple[int, int | None]:
    """Validate the options predict reads, at both fit and predict.

    Returns them as Python ints (or None).
    """
    return (
        validate_positive_int("spike_block_size", spike_block_size),
        validate_positive_int(
            "max_candidate_components", max_candidate_components, allow_none=True
        ),
    )


def mark_reference_scale(
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR, **_fit_params: object
) -> float:
    """Mark-kernel width the reference adds in quadrature to each feature's spread.

    Parameters
    ----------
    mark_reg_covar : float, optional
        Covariance regularization floor in squared mark units.
    **_fit_params
        Other fit parameters, ignored.

    Returns
    -------
    scale : float
        ``sqrt(mark_reg_covar)``.
    """
    return float(np.sqrt(mark_reg_covar))


@dataclass(frozen=True, eq=False)
class ProbeMarkMixture:
    """A fitted probe-localized low-rank-plus-noise Gaussian mark mixture.

    Each component ``k`` lives on local channels ``support_indices[k]`` (masked
    by ``support_mask[k]``) in noise-whitened coordinates ``y = m @ W`` (or
    ``y = m`` when ``noise_whitener`` is None). Outside ``S_k``, component ``k``
    has mean ``background_mean`` and diagonal variance ``noise_variance``. On
    ``S_k``, its ``noise_variance``-standardized covariance is
    ``(I - Q_k Q_k^T) + Q_k diag(basis_variances[k]) Q_k^T``, where ``Q_k =
    basis[k]`` has orthonormal columns on the valid entries of ``S_k``.

    Attributes
    ----------
    weights : np.ndarray, shape (n_components,)
        Component mixing weights summing to 1.
    means : np.ndarray, shape (n_components, c_loc)
        Local component means in noise-whitened coordinates (0 on padded slots).
    basis : np.ndarray, shape (n_components, c_loc, rank)
        Orthonormal local covariance eigenvectors in ``noise_variance``-
        standardized coordinates (0 on padded channels and unused rank slots).
    basis_variances : np.ndarray, shape (n_components, rank)
        Positive eigenvalues along ``basis`` (1.0 on unused rank slots).
    support_indices : np.ndarray, shape (n_components, c_loc)
        int32 channel indices for each component's local support (0 on padded).
    support_mask : np.ndarray, shape (n_components, c_loc)
        Boolean mask; True for real channels in ``S_k``, False for padding.
    noise_variance : np.ndarray, shape (n_channels,)
        Shared per-channel residual variance in noise-whitened coordinates.
    background_mean : np.ndarray, shape (n_channels,)
        Silent-channel mean in noise-whitened coordinates.
    noise_whitener : np.ndarray or None, shape (n_channels, n_channels)
        Symmetric ZCA whitener ``Sigma_noise^{-1/2}``, or None.
    log_det_whitener : float
        ``log |det noise_whitener|`` (0.0 when ``noise_whitener`` is None).
    contact_positions : np.ndarray or None, shape (n_channels, n_probe_dims)
        Physical contact coordinates if supplied, for candidate lookup tables.
    component_peak_channels : np.ndarray, shape (n_components,)
        int32 peak contact index of each component, for candidate lookup tables.
    tail_df : float or None, optional
        Optional heavy-tail degrees of freedom (must be ``> 3.0`` when set).
        When None (default), components are exact Gaussians. When set, each
        component uses a 5-point Gamma-quantile Gaussian scale mixture on its
        local support ``S_k`` and independently on each off-support channel
        outside ``S_k``, preserving exact normalization and exponential
        ``No-Spike`` tail dominance on every ray.
    """

    weights: np.ndarray
    means: np.ndarray
    basis: np.ndarray
    basis_variances: np.ndarray
    support_indices: np.ndarray
    support_mask: np.ndarray
    noise_variance: np.ndarray
    background_mean: np.ndarray
    noise_whitener: np.ndarray | None
    log_det_whitener: float
    contact_positions: np.ndarray | None
    component_peak_channels: np.ndarray
    tail_df: float | None = None

    @property
    def n_components(self) -> int:
        """Number of mixture components."""
        return len(self.weights)

    @property
    def n_channels(self) -> int:
        """Total number of channels (features) modeled."""
        return len(self.noise_variance)

    @property
    def local_width(self) -> int:
        """Padded local support width ``C_loc``."""
        return int(self.support_indices.shape[1])

    @property
    def basis_rank(self) -> int:
        """Stored basis rank ``R``."""
        return int(self.basis.shape[2])

    @property
    def all_full_support(self) -> bool:
        """Whether every component covers every channel without truncation."""
        return bool(
            self.support_indices.shape[1] == len(self.noise_variance)
            and np.all(self.support_mask)
        )

    def whiten_marks(self, marks: np.ndarray) -> np.ndarray:
        """Transform raw marks into noise-whitened float64 coordinates."""
        arr = np.asarray(marks, dtype=np.float64)
        if self.noise_whitener is None:
            return arr
        return cast(np.ndarray, arr @ self.noise_whitener)

    def peak_channels(self, marks: np.ndarray) -> np.ndarray:
        """Peak contact index per spike relative to silent background mean."""
        y = self.whiten_marks(marks)
        return cast(
            np.ndarray,
            np.argmax(np.abs(y - self.background_mean[None, :]), axis=1).astype(
                np.int32
            ),
        )

    def candidate_table(self, max_candidates: int) -> tuple[np.ndarray, np.ndarray]:
        """Build static per-contact candidate component indices and validity mask.

        Parameters
        ----------
        max_candidates : int
            Maximum candidate components scored per spike.

        Returns
        -------
        candidates : np.ndarray of int32, shape (n_channels, k_cand)
            Component indices whose peak contacts are closest to each contact
            (ties broken by descending weight).
        candidate_mask : np.ndarray of bool, shape (n_channels, k_cand)
            True for real components.

        Raises
        ------
        ValidationError
            If the mixture was fit without ``contact_positions``: the table is
            defined by contact geometry, and without it a spike would be
            scored only against components chosen without regard to its own
            peak contact.
        """
        if self.contact_positions is None:
            msg = (
                "max_candidate_components requires contact_positions: the "
                "candidate table ranks components by the distance of their peak "
                "contact to the spike's peak contact"
            )
            raise ValidationError(
                msg,
                expected="max_candidate_components=None for a mixture fit "
                "without contact_positions",
                got=f"max_candidate_components={max_candidates!r}",
                hint="Refit with contact_positions, or set "
                "max_candidate_components=None to score every component.",
            )
        n_comp = self.n_components
        n_ch = self.n_channels
        k_cand = min(int(max_candidates), n_comp)
        comp_pos = self.contact_positions[self.component_peak_channels]
        diff = self.contact_positions[:, None, :] - comp_pos[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))  # (C, K)
        candidates = np.empty((n_ch, k_cand), dtype=np.int32)
        neg_weights = -self.weights
        indices = np.arange(n_comp)
        for c in range(n_ch):
            order = np.lexsort((indices, neg_weights, dist[c]))
            candidates[c] = order[:k_cand]
        return candidates, np.ones((n_ch, k_cand), dtype=bool)

    def log_component_density(self, marks: np.ndarray) -> np.ndarray:
        """Evaluate ``log p_k(m)`` per spike and component in float64.

        Parameters
        ----------
        marks : np.ndarray, shape (n_spikes, n_channels)
            Spike waveform marks in original units.

        Returns
        -------
        log_density : np.ndarray, shape (n_spikes, n_components)
            Exact component log-density for each spike and component.
        """
        return _log_component_density_whitened(self, self.whiten_marks(marks))

    def responsibilities(self, marks: np.ndarray) -> np.ndarray:
        """Posterior component responsibilities ``p(k | m)``, rows summing to 1."""
        log_joint = (
            self.log_component_density(marks)
            + np.log(np.maximum(self.weights, 1e-300))[None, :]
        )
        return cast(
            np.ndarray,
            np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True)),
        )


def _eigendecompose_local_covariances(
    covs: np.ndarray,
    local_noise_vars: np.ndarray,
    *,
    covariance_rank: int | None,
    max_rank: int,
    full_rank_floor: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Factor local covariances into orthonormal ``(Q, lam)`` in noise units.

    Each covariance is factored independently of the others in the stack.
    The whole stack takes one eigendecomposition call, or two when a floor
    applies and some covariance's noise variance is not 1.

    Parameters
    ----------
    covs : np.ndarray, shape (n, m, m)
        Symmetric positive semi-definite sample covariances, each on the
        ``m`` valid channels of its component.
    local_noise_vars : np.ndarray, shape (n, m)
        Diagonal residual noise variance ``Psi_{S_k}`` on those channels.
    covariance_rank : int or None
        Requested factor rank; None (or ``>= m``) keeps all ``m`` eigenmodes.
    max_rank : int
        Padded output rank ``R >= min(m, covariance_rank or m)``.
    full_rank_floor : float or None
        When not None and full-rank mode applies (``covariance_rank is None``
        or ``covariance_rank >= m``), raises the eigenvalues of each of
        ``covs`` that are below ``full_rank_floor`` to it (the Gaussian
        maximum-likelihood covariance under ``Sigma >= full_rank_floor * I``)
        and allows arbitrary positive eigenvalues ``lam > 0`` in noise units
        (exact unconstrained full covariance). Otherwise applies the
        Tipping-Bishop factor-analysis floor ``lam >= 1.0`` (i.e.
        ``Sigma_k = Psi + U_k U_k^T``).

    Returns
    -------
    q_padded : np.ndarray, shape (n, m, max_rank)
        Orthonormal columns in ``local_noise_vars``-standardized coordinates.
    lam_padded : np.ndarray, shape (n, max_rank)
        Positive eigenvalues (1.0 on unused columns).
    """
    n, m, _ = covs.shape
    q_out = np.zeros((n, m, max_rank), dtype=np.float64)
    lam_out = np.ones((n, max_rank), dtype=np.float64)
    is_full = covariance_rank is None or covariance_rank >= m

    def leading(
        values: np.ndarray, vectors: np.ndarray, keep: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the ``keep`` largest eigenvalues, descending, and their vectors."""
        order = np.argsort(values, axis=1)[:, ::-1][:, :keep]
        return (
            np.take_along_axis(values, order, axis=1),
            np.take_along_axis(vectors, order[:, None, :], axis=2),
        )

    def in_noise_units(sym: np.ndarray, noise_vars: np.ndarray) -> np.ndarray:
        inv_sqrt = 1.0 / np.sqrt(noise_vars)
        std_cov = (inv_sqrt[:, :, None] * sym) * inv_sqrt[:, None, :]
        return cast(np.ndarray, 0.5 * (std_cov + std_cov.transpose(0, 2, 1)))

    sym = 0.5 * (covs + covs.transpose(0, 2, 1))
    if is_full and full_rank_floor is not None:
        # Exact constrained Gaussian MLE under Sigma >= full_rank_floor * I:
        # clamp eigenvalues in the coordinate system where the floor is defined
        # rather than shifting eigenvalues that already exceed the floor.
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, float(full_rank_floor))
        # A covariance in unit noise is in noise units already; the others
        # are rebuilt from their clamped eigenvalues and factored there.
        unit_noise = np.all(np.abs(local_noise_vars - 1.0) <= 1e-12, axis=1)
        rescaled = np.flatnonzero(~unit_noise)
        if rescaled.size:
            vecs = eigvecs[rescaled]
            clamped = (vecs * eigvals[rescaled, None, :]) @ vecs.transpose(0, 2, 1)
            eigvals[rescaled], eigvecs[rescaled] = np.linalg.eigh(
                in_noise_units(clamped, local_noise_vars[rescaled])
            )
        lam_out[:, :m], q_out[:, :, :m] = leading(eigvals, eigvecs, m)
        # After the sort: sorting the raised values could order ties differently.
        lam_out[rescaled, :m] = np.maximum(lam_out[rescaled, :m], 1e-12)
        return q_out, lam_out

    r_eff = m if covariance_rank is None else min(int(covariance_rank), m)
    eigvals, eigvecs = np.linalg.eigh(in_noise_units(sym, local_noise_vars))
    lam, q_out[:, :, :r_eff] = leading(eigvals, eigvecs, r_eff)
    lam_out[:, :r_eff] = np.maximum(lam, 1.0)
    return q_out, lam_out


def _factor_local_covariances(
    basis: np.ndarray,
    basis_variances: np.ndarray,
    support_indices: np.ndarray,
    support_mask: np.ndarray,
    covariances: Sequence[np.ndarray | None],
    noise_variance: np.ndarray,
    *,
    covariance_rank: int | None,
    full_rank_floor: float | None,
) -> None:
    """Write the factors of the components' local covariances, in place.

    Components whose supports hold the same number of channels are factored
    together (``_eigendecompose_local_covariances``); those without a
    covariance are left as they are.

    Parameters
    ----------
    basis : np.ndarray, shape (n_components, c_loc, rank)
        Written on each component's valid support slots.
    basis_variances : np.ndarray, shape (n_components, rank)
        Written for each component that has a covariance.
    support_indices : np.ndarray, shape (n_components, c_loc)
        Each component's channels.
    support_mask : np.ndarray, shape (n_components, c_loc)
        True on each component's valid support slots.
    covariances : sequence of np.ndarray or None
        Per component, its covariance on its valid channels, or None.
    noise_variance : np.ndarray, shape (n_channels,)
        The noise variance the factors are taken in units of.
    covariance_rank, full_rank_floor
        As in ``_eigendecompose_local_covariances``.
    """
    n_valid = np.sum(support_mask, axis=1)
    with_cov = np.array([cov is not None for cov in covariances], dtype=bool)
    for m in np.unique(n_valid[with_cov]):
        group = np.flatnonzero(with_cov & (n_valid == m))
        # Each component's valid support slots, in order.
        slots = np.nonzero(support_mask[group])[1].reshape(len(group), m)
        q, lam = _eigendecompose_local_covariances(
            np.stack([cast(np.ndarray, covariances[k]) for k in group.tolist()]),
            noise_variance[support_indices[group[:, None], slots]],
            covariance_rank=covariance_rank,
            max_rank=basis.shape[2],
            full_rank_floor=full_rank_floor,
        )
        basis[group[:, None], slots] = q
        basis_variances[group] = lam


def _mark_mixture_to_probe_mixture(
    mixture: MarkMixture,
    *,
    n_channels: int,
    support_indices: np.ndarray,
    support_mask: np.ndarray,
    covariance_rank: int | None,
    mark_reg_covar: float,
    noise_whitener: np.ndarray | None,
    log_det_whitener: float,
    contact_positions: np.ndarray | None,
    marks_whitened: np.ndarray,
    spike_weights: np.ndarray,
    initial_background: np.ndarray | None = None,
    tail_df: float | None = None,
) -> ProbeMarkMixture:
    """Convert a single-group ``MarkMixture`` to a ``ProbeMarkMixture``."""
    n_comp = mixture.n_components
    c_loc = support_indices.shape[1]
    all_full = bool(c_loc == n_channels and np.all(support_mask))
    is_unconstrained_full = all_full and (
        covariance_rank is None or covariance_rank >= n_channels
    )
    init_bg = (
        np.zeros(n_channels, dtype=np.float64)
        if initial_background is None
        else np.asarray(initial_background, dtype=np.float64)
    )

    if is_unconstrained_full:
        # Exact full-covariance conversion matching MarkMixture without inversion
        # via eigendecomposition of the precision matrix P_k = L_k @ L_k.T.
        # Reorder mean and eigenvector rows to match each component's
        # support_indices[k] channel ordering (which geometry orders by distance).
        rank = n_channels
        noise_var = np.ones(n_channels, dtype=np.float64)
        bg_mean = np.zeros(n_channels, dtype=np.float64)
        means = np.zeros((n_comp, c_loc), dtype=np.float64)
        basis = np.zeros((n_comp, c_loc, rank), dtype=np.float64)
        basis_variances = np.ones((n_comp, rank), dtype=np.float64)
        peaks = np.zeros(n_comp, dtype=np.int32)
        for k in range(n_comp):
            ch_k = support_indices[k]
            means[k] = mixture.means[k, ch_k]
            peaks[k] = int(np.argmax(np.abs(mixture.means[k] - init_bg)))
            prec_chol = mixture.precisions_cholesky[k]
            precision = prec_chol @ prec_chol.T
            precision = 0.5 * (precision + precision.T)
            tau, eigvecs = np.linalg.eigh(precision)
            # Smallest precision eigenvalue = largest variance eigenvalue.
            lam = 1.0 / np.maximum(tau, 1e-30)
            if noise_whitener is not None:
                lam = np.maximum(lam, 1.0)
            order = np.argsort(lam)[::-1]
            basis[k] = eigvecs[ch_k][:, order]
            basis_variances[k] = lam[order]
        return ProbeMarkMixture(
            weights=np.array(mixture.weights, dtype=np.float64),
            means=means,
            basis=basis,
            basis_variances=basis_variances,
            support_indices=support_indices,
            support_mask=support_mask,
            noise_variance=noise_var,
            background_mean=bg_mean,
            noise_whitener=noise_whitener,
            log_det_whitener=log_det_whitener,
            contact_positions=contact_positions,
            component_peak_channels=peaks,
            tail_df=tail_df,
        )

    # Low-rank factor-analysis (or local-support) initialization from fitted
    # covariances. Reconstruct each component covariance from precision Cholesky.
    covs: list[np.ndarray] = []
    for k in range(n_comp):
        prec_chol = mixture.precisions_cholesky[k]
        precision = 0.5 * (prec_chol @ prec_chol.T + (prec_chol @ prec_chol.T).T)
        tau, eigvecs = np.linalg.eigh(precision)
        lam = 1.0 / np.maximum(tau, 1e-30)
        cov_k = (eigvecs * lam[None, :]) @ eigvecs.T
        covs.append(0.5 * (cov_k + cov_k.T))

    rank = c_loc if covariance_rank is None else min(int(covariance_rank), c_loc)
    effective_reg = 1.0 if noise_whitener is not None else mark_reg_covar
    bg_mean = init_bg.copy()
    if noise_whitener is not None:
        noise_var = np.ones(n_channels, dtype=np.float64)
    else:
        # Estimate initial shared per-channel residual variance from component
        # tail variances (or global weighted variance), floored by mark_reg_covar.
        w_sum = max(float(np.sum(spike_weights)), 1e-12)
        diag_accum = np.zeros(n_channels, dtype=np.float64)
        for k in range(n_comp):
            eigs = np.linalg.eigvalsh(covs[k])
            tail_count = max(1, n_channels - rank)
            tail_var = float(np.mean(eigs[:tail_count]))
            diag_accum += mixture.weights[k] * np.minimum(np.diag(covs[k]), tail_var)
        if not np.all(np.isfinite(diag_accum)) or w_sum <= 0.0:
            noise_var = np.full(n_channels, mark_reg_covar, dtype=np.float64)
        else:
            noise_var = np.maximum(diag_accum, mark_reg_covar)

    means = np.zeros((n_comp, c_loc), dtype=np.float64)
    basis = np.zeros((n_comp, c_loc, rank), dtype=np.float64)
    basis_variances = np.ones((n_comp, rank), dtype=np.float64)
    peaks = np.zeros(n_comp, dtype=np.int32)
    full_floor = effective_reg if covariance_rank is None else None

    local_covs: list[np.ndarray] = []
    for k in range(n_comp):
        mask_k = support_mask[k]
        ch_k = support_indices[k, mask_k]
        means[k, mask_k] = mixture.means[k, ch_k]
        peaks[k] = int(np.argmax(np.abs(mixture.means[k] - bg_mean)))
        local_covs.append(covs[k][np.ix_(ch_k, ch_k)])
    _factor_local_covariances(
        basis,
        basis_variances,
        support_indices,
        support_mask,
        local_covs,
        noise_var,
        covariance_rank=covariance_rank,
        full_rank_floor=full_floor,
    )

    # For local-support models, initialize silent-channel background mean and
    # noise variance directly from the data outside each component's support.
    if not all_full and len(marks_whitened) > 0:
        total_w = max(float(np.sum(spike_weights)), 1e-12)
        # Rough assignment by nearest component peak channel (baseline-relative).
        spike_peaks = np.argmax(np.abs(marks_whitened - bg_mean[None, :]), axis=1)
        if contact_positions is not None:
            comp_pos = contact_positions[peaks]
            d_sc = np.sum(
                (contact_positions[spike_peaks][:, None, :] - comp_pos[None, :, :])
                ** 2,
                axis=-1,
            )
            assign = np.argmin(d_sc, axis=1)
        else:
            assign = np.zeros(len(marks_whitened), dtype=np.int32)
        in_support = np.zeros((n_comp, n_channels), dtype=bool)
        for k in range(n_comp):
            in_support[k, support_indices[k, support_mask[k]]] = True
        silent = ~in_support[assign]  # (N, C)
        silent_w = spike_weights[:, None] * silent
        silent_sum = np.sum(silent_w, axis=0)
        has_silent = silent_sum > _MIN_RESPONSIBILITY_MASS
        bg_mean = np.where(
            has_silent,
            np.sum(silent_w * marks_whitened, axis=0)
            / np.where(has_silent, silent_sum, 1.0),
            bg_mean,
        )
        if noise_whitener is None:
            silent_var = np.sum(
                silent_w * (marks_whitened - bg_mean[None, :]) ** 2, axis=0
            )
            active_frac = np.maximum(0.0, 1.0 - silent_sum / total_w)
            combined_var = silent_var / total_w + active_frac * noise_var
            noise_var = np.maximum(combined_var, mark_reg_covar)

    return ProbeMarkMixture(
        weights=np.array(mixture.weights, dtype=np.float64),
        means=means,
        basis=basis,
        basis_variances=basis_variances,
        support_indices=support_indices,
        support_mask=support_mask,
        noise_variance=noise_var,
        background_mean=bg_mean,
        noise_whitener=noise_whitener,
        log_det_whitener=log_det_whitener,
        contact_positions=contact_positions,
        component_peak_channels=peaks,
        tail_df=tail_df,
    )


def _allocate_tile_components(
    tile_weights: np.ndarray, total_components: int
) -> np.ndarray:
    """Budget ``total_components`` across active tiles proportionally to weight.

    Every active tile receives at least 1 component so no populated region of
    the shank is dropped. When ``total_components >= len(tile_weights)``, the
    remaining budget is distributed by largest-remainder (Hamilton) allocation
    so the sum equals ``total_components`` exactly.
    """
    n_tiles = len(tile_weights)
    if n_tiles == 0:
        return np.zeros(0, dtype=np.int64)
    if total_components <= n_tiles:
        return np.ones(n_tiles, dtype=np.int64)
    rem = int(total_components) - n_tiles
    total_w = float(np.sum(tile_weights))
    shares = (
        tile_weights / total_w * rem
        if total_w > 0.0
        else np.full(n_tiles, rem / n_tiles, dtype=np.float64)
    )
    floors = np.floor(shares).astype(np.int64)
    leftover = rem - int(np.sum(floors))
    if leftover > 0:
        remainders = shares - floors
        order = np.lexsort((np.arange(n_tiles), -tile_weights, -remainders))
        floors[order[:leftover]] += 1
    return np.ones(n_tiles, dtype=np.int64) + floors


def _estimate_channel_baseline(y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Estimate per-channel silent baseline robust to DC offsets and 2-unit splits.

    For unimodal or majority-silent channels (including constant DC offsets on
    silent contacts and dense probes with >= 3 units), returns the weighted
    median. For strongly bimodal channels (e.g., a 2-unit shank where one unit
    accounts for ~45-55% of spikes), selects the tighter-spread (or closer-to-
    zero) mode rather than landing between modes or on the firing mode.
    """
    n_spikes, n_channels = y.shape
    if n_spikes == 0:
        return np.zeros(n_channels, dtype=np.float64)
    if n_spikes == 1:
        return np.zeros(n_channels, dtype=np.float64)
    total_w = float(np.sum(weights))
    if total_w <= 0.0:
        return np.zeros(n_channels, dtype=np.float64)
    probs = np.array([0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875], dtype=np.float64)
    baseline = np.empty(n_channels, dtype=np.float64)
    for c in range(n_channels):
        vals = y[:, c]
        order = np.argsort(vals, kind="mergesort")
        sv = vals[order]
        sw = weights[order]
        cdf = (np.cumsum(sw) - 0.5 * sw) / total_w
        q12, q25, q37, q50, q62, q75, q87 = np.interp(probs, cdf, sv)
        iqr_low = float(q37 - q12)
        iqr_high = float(q87 - q62)
        if float(q75 - q25) > 2.5 * max(iqr_low, iqr_high, 1e-12):
            if iqr_low < 0.85 * iqr_high:
                baseline[c] = float(q25)
            elif iqr_high < 0.85 * iqr_low:
                baseline[c] = float(q75)
            else:
                baseline[c] = float(q25) if abs(q25) <= abs(q75) else float(q75)
        else:
            baseline[c] = float(q50)
    return baseline


class _TiledMarks(NamedTuple):
    """The tiles of an electrode's initial mixture, and its spikes routed to them.

    ``_tile_marks`` computes them before the initial fit, so that the mark
    dimensions of every electrode's fits (``fit_widths``) are known when
    the fits are started (``_fit_initial_mixtures``). The whitened marks
    are not kept: every electrode's would be held until the last fit ends.
    """

    # Number of spikes of positive weight
    n_spikes: int
    # (n_channels, n_channels) ZCA whitener and its log determinant; None and
    # 0 without a measured noise covariance
    whitener: np.ndarray | None
    log_det_whitener: float
    contact_positions: np.ndarray | None
    # (n_channels, c_loc) each channel's neighbor channels and which are real
    # (``compute_local_neighborhoods``); every channel without
    # ``contact_positions``
    nbr_indices: np.ndarray
    nbr_mask: np.ndarray
    # The channels each tile's initial mixture is fitted on
    # (``build_probe_tiles``); one tile of every channel without
    # ``contact_positions``
    tile_supports: list[np.ndarray]
    # (n_channels,) silent baseline of each channel, zero where every
    # channel is in every neighborhood
    init_bg: np.ndarray
    # (n_spikes,) each spike's baseline-relative peak channel and its tile;
    # None for one tile
    spike_peaks: np.ndarray | None
    spike_tiles: np.ndarray | None

    def fit_widths(self) -> list[int]:
        """Return the mark dimensions of the initial fits that compile a fit.

        Every channel for one tile, else the supports of the tiles with two
        or more spikes: ``fit_mark_mixture`` does not compile a fit of one.
        """
        if self.n_spikes < 2:
            return []
        if self.spike_tiles is None:
            return [len(self.init_bg)]
        n_spikes = np.bincount(self.spike_tiles, minlength=len(self.tile_supports))
        return [
            len(support)
            for support, count in zip(self.tile_supports, n_spikes, strict=True)
            if count > 1
        ]


def _positive_whitened_marks(
    marks: np.ndarray, positive: np.ndarray, whitener: np.ndarray | None
) -> np.ndarray:
    """Return the float64 marks of the spikes where ``positive``, whitened by ``whitener`` if given."""
    marks = np.asarray(marks, dtype=np.float64)[positive]
    return marks if whitener is None else marks @ whitener


def _tile_marks(
    marks: np.ndarray,
    weights: np.ndarray,
    *,
    contact_positions: np.ndarray | None,
    noise_covariance: np.ndarray | None,
    neighborhood_radius: float | None,
    max_local_channels: int | None,
) -> _TiledMarks:
    """Tile an electrode and route its whitened marks to its initial mixture's tiles."""
    weights = np.asarray(weights, dtype=np.float64)
    positive = weights > 0.0
    weights = weights[positive]
    n_spikes, n_channels = int(positive.sum()), np.shape(marks)[1]
    if noise_covariance is not None:
        whitener, log_det_whitener = compute_zca_whitener(noise_covariance)
    else:
        whitener, log_det_whitener = None, 0.0

    if contact_positions is not None:
        nbr_indices, nbr_mask, radius = compute_local_neighborhoods(
            contact_positions,
            neighborhood_radius=neighborhood_radius,
            max_local_channels=max_local_channels,
        )
        tiles, tile_supports = build_probe_tiles(
            contact_positions, radius=radius, max_local_channels=max_local_channels
        )
    else:
        nbr_indices = np.broadcast_to(
            np.arange(n_channels, dtype=np.int32)[None, :], (n_channels, n_channels)
        ).copy()
        nbr_mask = np.ones((n_channels, n_channels), dtype=bool)
        tiles = [np.arange(n_channels, dtype=np.int32)]
        tile_supports = [np.arange(n_channels, dtype=np.int32)]

    has_silent_channels = not (nbr_indices.shape[1] == n_channels and np.all(nbr_mask))
    if not has_silent_channels and len(tiles) == 1:
        # Nothing to route, and no channel is silent for any spike.
        init_bg = np.zeros(n_channels, dtype=np.float64)
        y = None
    else:
        y = _positive_whitened_marks(marks, positive, whitener)
        init_bg = (
            _estimate_channel_baseline(y, weights)
            if has_silent_channels
            else np.zeros(n_channels, dtype=np.float64)
        )

    spike_peaks = spike_tiles = None
    if y is not None and len(tiles) > 1:
        # Route spikes by baseline-relative peak contact to disjoint tiles.
        contact_to_tile = np.empty(n_channels, dtype=np.int32)
        for tile_idx, members in enumerate(tiles):
            contact_to_tile[members] = tile_idx
        spike_peaks = np.argmax(np.abs(y - init_bg[None, :]), axis=1)
        spike_tiles = contact_to_tile[spike_peaks]

    return _TiledMarks(
        n_spikes=n_spikes,
        whitener=whitener,
        log_det_whitener=log_det_whitener,
        contact_positions=contact_positions,
        nbr_indices=nbr_indices,
        nbr_mask=nbr_mask,
        tile_supports=tile_supports,
        init_bg=init_bg,
        spike_peaks=spike_peaks,
        spike_tiles=spike_tiles,
    )


def _initialize_probe_mixture(
    marks: np.ndarray,
    weights: np.ndarray,
    tiled: _TiledMarks,
    *,
    covariance_rank: int | None,
    n_mark_components: int,
    mark_weight_concentration: float | None,
    mark_reg_covar: float,
    mark_fit_max_spikes: int,
    mark_max_iter: int,
    mark_tol: float,
    mark_random_state: int,
    tail_df: float | None = None,
    padded_widths: Mapping[int, int] | None = None,
) -> ProbeMarkMixture:
    """Initialize a ``ProbeMarkMixture`` for one electrode (tiled or single-group).

    ``tiled`` holds the electrode's tiles and its spikes' routing to them
    (``_tile_marks`` of ``marks`` and ``weights``).
    ``padded_widths`` maps a fit's mark dimension to the one it is compiled
    for on an accelerator (``fit_mark_mixture``'s ``shared_n_features``), so
    fits of similar widths share one compiled fit; by default each fit is
    compiled for its own.
    """
    padded_widths = padded_widths or {}
    weights = np.asarray(weights, dtype=np.float64)
    positive = weights > 0.0
    weights, whitener = weights[positive], tiled.whitener
    y = _positive_whitened_marks(marks, positive, whitener)
    log_det_whitener, contact_positions = (
        tiled.log_det_whitener,
        tiled.contact_positions,
    )
    nbr_indices, nbr_mask, init_bg = tiled.nbr_indices, tiled.nbr_mask, tiled.init_bg
    n_spikes, n_channels = y.shape
    # In ZCA-whitened coordinates, background noise covariance is I_C (variance 1.0).
    effective_reg_covar = 1.0 if whitener is not None else mark_reg_covar
    c_loc = int(nbr_indices.shape[1])

    # Single-spike electrode: one component centered on its mark with covariance
    # effective_reg_covar * I (matching clusterless_mark_glm when unwhitened).
    if n_spikes == 1:
        peak = int(np.argmax(np.abs(y[0])))
        sup_idx = nbr_indices[peak : peak + 1].copy()
        sup_mask = nbr_mask[peak : peak + 1].copy()
        rank = c_loc if covariance_rank is None else min(int(covariance_rank), c_loc)
        means = np.zeros((1, c_loc), dtype=np.float64)
        means[0, sup_mask[0]] = y[0, sup_idx[0, sup_mask[0]]]
        bg_mean = np.zeros(n_channels, dtype=np.float64)
        if not (c_loc == n_channels and np.all(sup_mask)):
            bg_mean = y[0].copy()
        return ProbeMarkMixture(
            weights=np.ones(1, dtype=np.float64),
            means=means,
            basis=np.zeros((1, c_loc, rank), dtype=np.float64),
            basis_variances=np.ones((1, rank), dtype=np.float64),
            support_indices=sup_idx,
            support_mask=sup_mask,
            noise_variance=np.full(n_channels, effective_reg_covar, dtype=np.float64),
            background_mean=bg_mean,
            noise_whitener=whitener,
            log_det_whitener=log_det_whitener,
            contact_positions=contact_positions,
            component_peak_channels=np.array([peak], dtype=np.int32),
            tail_df=tail_df,
        )

    # Single-tile path (no geometry, or electrode fits in one local neighborhood).
    if tiled.spike_tiles is None:
        base_mixture = fit_mark_mixture(
            y,
            weights,
            n_components=n_mark_components,
            weight_concentration_prior=mark_weight_concentration,
            reg_covar=effective_reg_covar,
            max_spikes=mark_fit_max_spikes,
            max_iter=mark_max_iter,
            tol=mark_tol,
            random_state=mark_random_state,
            shared_n_components=n_mark_components,
            shared_n_features=padded_widths.get(n_channels),
        )
        peaks = np.argmax(np.abs(base_mixture.means - init_bg[None, :]), axis=1).astype(
            np.int32
        )
        if contact_positions is not None:
            sup_idx = nbr_indices[peaks].copy()
            sup_mask = nbr_mask[peaks].copy()
        else:
            sup_idx = np.broadcast_to(
                np.arange(n_channels, dtype=np.int32)[None, :],
                (base_mixture.n_components, n_channels),
            ).copy()
            sup_mask = np.ones((base_mixture.n_components, n_channels), dtype=bool)
        return _mark_mixture_to_probe_mixture(
            base_mixture,
            n_channels=n_channels,
            support_indices=sup_idx,
            support_mask=sup_mask,
            covariance_rank=covariance_rank,
            mark_reg_covar=mark_reg_covar,
            noise_whitener=whitener,
            log_det_whitener=log_det_whitener,
            contact_positions=contact_positions,
            marks_whitened=y,
            spike_weights=weights,
            initial_background=init_bg,
            tail_df=tail_df,
        )

    # Multi-tile dense shank: with the spikes routed by baseline-relative peak
    # contact to disjoint tiles (``_tile_marks``), budget n_mark_components
    # across active tiles proportionally to spike weight, fit local DP-VB
    # mixtures on each tile's contact support, and merge into one unified
    # whole-shank ProbeMarkMixture.
    total_weight = float(np.sum(weights))
    active_tiles: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for tile_idx, support_ch in enumerate(tiled.tile_supports):
        in_tile = tiled.spike_tiles == tile_idx
        if not np.any(in_tile):
            continue
        tile_w = weights[in_tile]
        tile_weight_sum = float(np.sum(tile_w))
        if tile_weight_sum <= 0.0:
            continue
        active_tiles.append(
            (tile_idx, support_ch, y[in_tile][:, support_ch], tile_w, tile_weight_sum)
        )

    tile_budgets = _allocate_tile_components(
        np.asarray([entry[4] for entry in active_tiles], dtype=np.float64),
        n_mark_components,
    )

    comp_weights: list[float] = []
    comp_peaks: list[int] = []
    comp_means_local: list[np.ndarray] = []
    comp_covs_local: list[np.ndarray] = []
    comp_sup_idx: list[np.ndarray] = []
    comp_sup_mask: list[np.ndarray] = []

    for (tile_idx, support_ch, tile_y, tile_w, tile_weight_sum), tile_k in zip(
        active_tiles, tile_budgets, strict=True
    ):
        tile_mix = fit_mark_mixture(
            tile_y,
            tile_w,
            n_components=int(tile_k),
            weight_concentration_prior=mark_weight_concentration,
            reg_covar=effective_reg_covar,
            max_spikes=mark_fit_max_spikes,
            max_iter=mark_max_iter,
            tol=mark_tol,
            random_state=mark_random_state + tile_idx,
            # The tiles' budgets differ, and change with the fitted spikes.
            shared_n_components=n_mark_components,
            shared_n_features=padded_widths.get(len(support_ch)),
        )
        # Map tile-support index -> channel index, and look up permanent S_k.
        support_lookup = {int(ch): pos for pos, ch in enumerate(support_ch)}
        tile_bg = init_bg[support_ch]
        for k in range(tile_mix.n_components):
            mean_tile = tile_mix.means[k]
            peak_pos = int(np.argmax(np.abs(mean_tile - tile_bg)))
            peak_ch = int(support_ch[peak_pos])
            s_idx = nbr_indices[peak_ch].copy()
            s_mask = nbr_mask[peak_ch].copy()

            # Reconstruct covariance on support_ch from precision Cholesky.
            prec_chol = tile_mix.precisions_cholesky[k]
            precision = prec_chol @ prec_chol.T
            precision = 0.5 * (precision + precision.T)
            tau, eigvecs = np.linalg.eigh(precision)
            cov_tile = (eigvecs * (1.0 / np.maximum(tau, 1e-30))[None, :]) @ eigvecs.T
            cov_tile = 0.5 * (cov_tile + cov_tile.T)

            # Extract/project component mean & covariance onto its permanent S_k.
            valid_pos = np.flatnonzero(s_mask)
            n_valid = len(valid_pos)
            mu_loc = np.zeros(c_loc, dtype=np.float64)
            mu_loc[valid_pos] = init_bg[s_idx[valid_pos]]
            cov_loc = np.eye(n_valid, dtype=np.float64) * effective_reg_covar
            # Identify which channels in S_k were in support_ch.
            mapped_local: list[int] = []
            mapped_tile: list[int] = []
            for j, pos_idx in enumerate(valid_pos):
                ch = int(s_idx[pos_idx])
                if ch in support_lookup:
                    mapped_local.append(j)
                    mapped_tile.append(support_lookup[ch])
                    mu_loc[pos_idx] = mean_tile[support_lookup[ch]]
            if mapped_local:
                ml = np.asarray(mapped_local, dtype=int)
                mt = np.asarray(mapped_tile, dtype=int)
                cov_loc[np.ix_(ml, ml)] = cov_tile[np.ix_(mt, mt)]

            comp_weights.append(
                float(tile_mix.weights[k]) * (tile_weight_sum / total_weight)
            )
            comp_peaks.append(peak_ch)
            comp_means_local.append(mu_loc)
            comp_covs_local.append(cov_loc)
            comp_sup_idx.append(s_idx)
            comp_sup_mask.append(s_mask)

    n_comp = len(comp_weights)
    w_arr = np.asarray(comp_weights, dtype=np.float64)
    w_arr = w_arr / np.sum(w_arr)
    sup_idx_arr = np.stack(comp_sup_idx, axis=0)
    sup_mask_arr = np.stack(comp_sup_mask, axis=0)
    means_arr = np.stack(comp_means_local, axis=0)
    peaks_arr = np.asarray(comp_peaks, dtype=np.int32)

    rank = c_loc if covariance_rank is None else min(int(covariance_rank), c_loc)
    # Initialize silent background mean & shared noise variance from spikes
    # outside each spike's own peak neighborhood.
    silent_mask = np.ones((n_channels, n_channels), dtype=bool)
    for c in range(n_channels):
        silent_mask[c, nbr_indices[c, nbr_mask[c]]] = False
    is_silent = silent_mask[tiled.spike_peaks]  # (N, C)
    silent_w = weights[:, None] * is_silent
    silent_sum = np.sum(silent_w, axis=0)
    has_silent = silent_sum > _MIN_RESPONSIBILITY_MASS
    bg_mean = np.where(
        has_silent,
        np.sum(silent_w * y, axis=0) / np.where(has_silent, silent_sum, 1.0),
        init_bg,
    )
    if whitener is not None:
        noise_var = np.ones(n_channels, dtype=np.float64)
    else:
        silent_var = np.where(
            has_silent,
            np.sum(silent_w * (y - bg_mean[None, :]) ** 2, axis=0)
            / np.where(has_silent, silent_sum, 1.0),
            mark_reg_covar,
        )
        noise_var = np.maximum(silent_var, mark_reg_covar)

    basis = np.zeros((n_comp, c_loc, rank), dtype=np.float64)
    basis_variances = np.ones((n_comp, rank), dtype=np.float64)
    _factor_local_covariances(
        basis,
        basis_variances,
        sup_idx_arr,
        sup_mask_arr,
        comp_covs_local,
        noise_var,
        covariance_rank=covariance_rank,
        full_rank_floor=effective_reg_covar if covariance_rank is None else None,
    )

    return ProbeMarkMixture(
        weights=w_arr,
        means=means_arr,
        basis=basis,
        basis_variances=basis_variances,
        support_indices=sup_idx_arr,
        support_mask=sup_mask_arr,
        noise_variance=noise_var,
        background_mean=bg_mean,
        noise_whitener=whitener,
        log_det_whitener=log_det_whitener,
        contact_positions=contact_positions,
        component_peak_channels=peaks_arr,
        tail_df=tail_df,
    )


def _outside_support_mask(
    support_indices: jax.Array,
    support_mask: jax.Array,
    n_channels: int,
    dtype: Any,
    is_channel: jax.Array | None = None,
) -> jax.Array:
    """Return ``(K, C)`` mask with 1.0 on channels outside ``S_k`` and 0.0 inside.

    With ``is_channel``, shape (C,), also 0.0 on its False (padding) channels.
    """
    n_comp = support_indices.shape[0]
    in_sup = jnp.zeros((n_comp, n_channels + 1), dtype=dtype)
    idx = jnp.where(support_mask, support_indices, n_channels)
    k_idx = jnp.arange(n_comp)[:, None]
    in_sup = in_sup.at[k_idx, idx].set(jnp.asarray(1.0, dtype=dtype))
    outside = jnp.asarray(1.0, dtype=dtype) - in_sup[:, :n_channels]
    if is_channel is None:
        return outside
    return jnp.where(is_channel[None, :], outside, jnp.asarray(0.0, dtype=dtype))


def _channel_log_norm(
    n_channels: int,
    is_channel: jax.Array | None,
    dtype: Any,
    log_det_whitener: float | jax.Array = 0.0,
) -> jax.Array:
    """``-0.5 n log(2 pi) + log_det_whitener`` in ``dtype``, ``n`` the channels.

    ``n`` counts the True channels of ``is_channel``, shape (n_channels,),
    or every channel when it is None: the same float64 value, rounded to
    ``dtype``, with padding channels as without.
    """
    if is_channel is None:
        return jnp.asarray(
            -0.5 * n_channels * np.log(2.0 * np.pi) + log_det_whitener, dtype=dtype
        )
    return jnp.asarray(
        -0.5 * np.arange(n_channels + 1) * np.log(2.0 * np.pi) + log_det_whitener,
        dtype=dtype,
    )[jnp.sum(is_channel)]


class _OutsideSupport(NamedTuple):
    """Terms of the squared distance of the channels outside each support."""

    background_mean: jax.Array  # (n_channels,) mean of a channel off a support
    inverse_noise_std: jax.Array  # (n_channels,) 1 / its noise standard deviation
    # (n_components, n_channels) 1 on the channels outside each component's
    # support, 0 on the support and on padding channels
    mask: jax.Array


def _outside_support_distance(
    features: jax.Array, outside: _OutsideSupport
) -> jax.Array:
    """Squared scaled distance of each mark from the background off each support.

    Parameters
    ----------
    features : jax.Array, shape (n_spikes, n_channels)
        Marks, in channel order.
    outside : _OutsideSupport
        Background mean, noise scaling and each component's outside mask.

    Returns
    -------
    distance : jax.Array, shape (n_spikes, n_components)
        ``inf`` where a channel off the component's support has a square
        that is not finite.
    """
    dtype = features.dtype
    scaled = (features - outside.background_mean[None, :]) * outside.inverse_noise_std[
        None, :
    ]
    squared = scaled * scaled
    # A square that overflows is infinitely far for the components that score
    # its channel as background, and nothing to the others: in the product,
    # inf times their mask of 0 would be NaN.
    overflows = ~jnp.isfinite(squared)
    n_overflows = jnp.matmul(
        overflows.astype(dtype), outside.mask.T, precision=jax.lax.Precision.HIGHEST
    )
    distance = jnp.matmul(
        jnp.where(overflows, jnp.asarray(0.0, dtype=dtype), squared),
        outside.mask.T,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.where(n_overflows > 0.0, jnp.asarray(jnp.inf, dtype=dtype), distance)


def _woodbury_log_density(
    features: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    *,
    log_det_whitener: float = 0.0,
    all_full_support: bool = False,
    tail_df: float | None = None,
    is_channel: jax.Array | None = None,
) -> jax.Array:
    """Evaluate exact component log-densities via cancellation-free orthonormal Woodbury.

    When ``tail_df is None`` (default), evaluates exact Gaussians. When
    ``tail_df`` is set (``> 3.0``), evaluates the factored heavy-tailed density
    (5-point Gamma-quantile Gaussian scale mixture on ``S_k`` times independent
    1-D 5-point Gamma-quantile Gaussian scale mixtures outside ``S_k``).

    ``is_channel``, shape (C,), is False on padding channels, which no
    support holds and whose ``noise_variance`` is 1: the densities are then
    those of the True channels alone. None when every channel is one.
    """
    dtype = features.dtype
    n_channels = features.shape[1]
    log_norm_channels = _channel_log_norm(
        n_channels, is_channel, dtype, log_det_whitener
    )
    inv_std = jnp.reciprocal(jnp.sqrt(noise_variance))
    local_inv_std = inv_std[support_indices]

    y_local = features[:, support_indices]  # (B, K, C_loc)
    delta = jnp.where(
        support_mask[None, :, :],
        (y_local - means[None, :, :]) * local_inv_std[None, :, :],
        jnp.asarray(0.0, dtype=dtype),
    )
    proj = jnp.einsum("bkc,kcr->bkr", delta, basis, precision=jax.lax.Precision.HIGHEST)
    resid = delta - jnp.einsum(
        "bkr,kcr->bkc", proj, basis, precision=jax.lax.Precision.HIGHEST
    )
    inv_basis_var = jnp.reciprocal(basis_variances)
    d2_local = jnp.sum(resid * resid, axis=2) + jnp.sum(
        (proj * proj) * inv_basis_var[None, :, :], axis=2
    )
    log_det_basis = jnp.sum(jnp.log(basis_variances), axis=1)

    if tail_df is None:
        if all_full_support:
            d2_outside: jax.Array | float = jnp.asarray(0.0, dtype=dtype)
        else:
            d2_outside = _outside_support_distance(
                features,
                _OutsideSupport(
                    background_mean=background_mean,
                    inverse_noise_std=inv_std,
                    mask=_outside_support_mask(
                        support_indices, support_mask, n_channels, dtype, is_channel
                    ),
                ),
            )

        log_norm = log_norm_channels - jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            jnp.log(noise_variance)
        )
        log_density = log_norm - jnp.asarray(0.5, dtype=dtype) * (
            log_det_basis[None, :] + d2_local + d2_outside
        )
    else:
        nu = float(tail_df)
        log_w_np, scales_np = _tail_scale_quadrature(nu)
        log_w = jnp.asarray(log_w_np, dtype=dtype)
        scales = jnp.asarray(scales_np, dtype=dtype)
        log_s = jnp.asarray(np.log(scales_np), dtype=dtype)
        c_loc_k = jnp.sum(support_mask, axis=1).astype(dtype)  # (K,)
        log_terms = (
            log_w[None, None, :]
            + jnp.asarray(0.5, dtype=dtype)
            * c_loc_k[None, :, None]
            * log_s[None, None, :]
            - jnp.asarray(0.5, dtype=dtype)
            * d2_local[:, :, None]
            * scales[None, None, :]
        )
        log_p_loc = (
            jax.scipy.special.logsumexp(log_terms, axis=2)
            - jnp.asarray(0.5, dtype=dtype) * log_det_basis[None, :]
        )
        if all_full_support:
            log_p_off: jax.Array | float = jnp.asarray(0.0, dtype=dtype)
        else:
            bg_std = (features - background_mean[None, :]) * inv_std[None, :]
            bg_sq = bg_std * bg_std
            outside_mask = _outside_support_mask(
                support_indices, support_mask, n_channels, dtype, is_channel
            )
            safe_bg_sq = jnp.where(
                jnp.isfinite(bg_sq), bg_sq, jnp.asarray(0.0, dtype=dtype)
            )
            has_inf_out = (
                jnp.matmul(
                    (~jnp.isfinite(bg_sq)).astype(dtype),
                    outside_mask.T,
                    precision=jax.lax.Precision.HIGHEST,
                )
                > 0.0
            )
            # Independent 1-D 5-point Gamma scale mixture per off-support channel.
            off_terms = (
                log_w[None, None, :]
                + jnp.asarray(0.5, dtype=dtype) * log_s[None, None, :]
                - jnp.asarray(0.5, dtype=dtype)
                * safe_bg_sq[:, :, None]
                * scales[None, None, :]
            )
            per_ch_log = jax.scipy.special.logsumexp(off_terms, axis=2)  # (B, C)
            log_p_off = jnp.where(
                has_inf_out,
                jnp.asarray(-jnp.inf, dtype=dtype),
                jnp.matmul(
                    per_ch_log, outside_mask.T, precision=jax.lax.Precision.HIGHEST
                ),
            )
        log_norm = log_norm_channels - jnp.asarray(0.5, dtype=dtype) * jnp.sum(
            jnp.log(noise_variance)
        )
        log_density = log_norm + log_p_loc + log_p_off

    valid = is_component[None, :] & jnp.isfinite(log_density)
    return jnp.where(valid, log_density, jnp.asarray(-jnp.inf, dtype=dtype))


def _woodbury_candidate_log_density(
    features: jax.Array,
    candidate_indices: jax.Array,
    candidate_mask: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    *,
    log_det_whitener: float = 0.0,
    all_full_support: bool = False,
    tail_df: float | None = None,
    is_channel: jax.Array | None = None,
) -> jax.Array:
    """Evaluate exact Woodbury log-densities only on per-spike candidate components.

    ``is_channel`` is ``_woodbury_log_density``'s.
    """
    dtype = features.dtype
    n_channels = features.shape[1]
    inv_std = jnp.reciprocal(jnp.sqrt(noise_variance))

    c_means = means[candidate_indices]  # (B, k_cand, C_loc)
    c_basis = basis[candidate_indices]  # (B, k_cand, C_loc, R)
    c_var = basis_variances[candidate_indices]  # (B, k_cand, R)
    c_sup = support_indices[candidate_indices]  # (B, k_cand, C_loc)
    c_mask = support_mask[candidate_indices]  # (B, k_cand, C_loc)
    c_valid = is_component[candidate_indices] & candidate_mask  # (B, k_cand)
    c_inv_std = inv_std[c_sup]  # (B, k_cand, C_loc)

    y_local = jnp.take_along_axis(
        features[:, None, :], c_sup, axis=2
    )  # (B, k_cand, C_loc)
    delta = jnp.where(
        c_mask, (y_local - c_means) * c_inv_std, jnp.asarray(0.0, dtype=dtype)
    )
    proj = jnp.einsum(
        "bjc,bjcr->bjr", delta, c_basis, precision=jax.lax.Precision.HIGHEST
    )
    resid = delta - jnp.einsum(
        "bjr,bjcr->bjc", proj, c_basis, precision=jax.lax.Precision.HIGHEST
    )
    d2_local = jnp.sum(resid * resid, axis=2) + jnp.sum(
        (proj * proj) * jnp.reciprocal(c_var), axis=2
    )
    log_det_basis = jnp.sum(jnp.log(c_var), axis=2)

    if tail_df is None:
        if all_full_support:
            d2_outside: jax.Array | float = jnp.asarray(0.0, dtype=dtype)
        else:
            bg_std = (features - background_mean[None, :]) * inv_std[None, :]
            bg_sq = bg_std * bg_std  # (B, C)
            outside_mask = _outside_support_mask(
                support_indices, support_mask, n_channels, dtype, is_channel
            )
            c_outside = outside_mask[candidate_indices]  # (B, k_cand, C)
            safe_bg_sq = jnp.where(
                jnp.isfinite(bg_sq), bg_sq, jnp.asarray(0.0, dtype=dtype)
            )
            has_inf_out = (
                jnp.einsum(
                    "bc,bjc->bj",
                    (~jnp.isfinite(bg_sq)).astype(dtype),
                    c_outside,
                    precision=jax.lax.Precision.HIGHEST,
                )
                > 0.0
            )
            d2_outside = jnp.where(
                has_inf_out,
                jnp.asarray(jnp.inf, dtype=dtype),
                jnp.einsum(
                    "bc,bjc->bj",
                    safe_bg_sq,
                    c_outside,
                    precision=jax.lax.Precision.HIGHEST,
                ),
            )

        log_norm = _channel_log_norm(
            n_channels, is_channel, dtype, log_det_whitener
        ) - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
        log_density = log_norm - jnp.asarray(0.5, dtype=dtype) * (
            log_det_basis + d2_local + d2_outside
        )
    else:
        nu = float(tail_df)
        log_w_np, scales_np = _tail_scale_quadrature(nu)
        log_w = jnp.asarray(log_w_np, dtype=dtype)
        scales = jnp.asarray(scales_np, dtype=dtype)
        log_s = jnp.asarray(np.log(scales_np), dtype=dtype)
        c_loc_bj = jnp.sum(c_mask, axis=2).astype(dtype)  # (B, k_cand)
        log_terms = (
            log_w[None, None, :]
            + jnp.asarray(0.5, dtype=dtype)
            * c_loc_bj[:, :, None]
            * log_s[None, None, :]
            - jnp.asarray(0.5, dtype=dtype)
            * d2_local[:, :, None]
            * scales[None, None, :]
        )
        log_p_loc = (
            jax.scipy.special.logsumexp(log_terms, axis=2)
            - jnp.asarray(0.5, dtype=dtype) * log_det_basis
        )
        if all_full_support:
            log_p_off: jax.Array | float = jnp.asarray(0.0, dtype=dtype)
        else:
            bg_std = (features - background_mean[None, :]) * inv_std[None, :]
            bg_sq = bg_std * bg_std
            outside_mask = _outside_support_mask(
                support_indices, support_mask, n_channels, dtype, is_channel
            )
            c_outside = outside_mask[candidate_indices]
            safe_bg_sq = jnp.where(
                jnp.isfinite(bg_sq), bg_sq, jnp.asarray(0.0, dtype=dtype)
            )
            has_inf_out = (
                jnp.einsum(
                    "bc,bjc->bj",
                    (~jnp.isfinite(bg_sq)).astype(dtype),
                    c_outside,
                    precision=jax.lax.Precision.HIGHEST,
                )
                > 0.0
            )
            off_terms = (
                log_w[None, None, :]
                + jnp.asarray(0.5, dtype=dtype) * log_s[None, None, :]
                - jnp.asarray(0.5, dtype=dtype)
                * safe_bg_sq[:, :, None]
                * scales[None, None, :]
            )
            per_ch_log = jax.scipy.special.logsumexp(off_terms, axis=2)  # (B, C)
            log_p_off = jnp.where(
                has_inf_out,
                jnp.asarray(-jnp.inf, dtype=dtype),
                jnp.einsum(
                    "bc,bjc->bj",
                    per_ch_log,
                    c_outside,
                    precision=jax.lax.Precision.HIGHEST,
                ),
            )
        log_norm = _channel_log_norm(
            n_channels, is_channel, dtype, log_det_whitener
        ) - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
        log_density = log_norm + log_p_loc + log_p_off

    return jnp.where(
        c_valid & jnp.isfinite(log_density),
        log_density,
        jnp.asarray(-jnp.inf, dtype=dtype),
    )


class _FullRankProjection(NamedTuple):
    """Per-electrode terms of ``_full_rank_log_density``, computed once per E-step.

    For components without heavy tails whose orthonormal bases span their
    supports: the Woodbury residual is then zero, and the Mahalanobis
    distance of a mark ``y`` from component ``k`` on its support is ``sum_r
    proj_r**2 / basis_variances_r`` with ``proj = (y - mu_k)
    diag(noise_variance)**-0.5 Q_k``. In channel order ``Q_k`` is zero
    outside the support, so the product takes the whole mark.
    """

    pivot: jax.Array  # (n_channels,) centring point, in channel order
    # (n_channels, n_components * rank) noise-scaled bases, channel order, 0
    # on the channels outside each component's support
    bases: jax.Array
    mean_projection: jax.Array  # (n_components, rank) (mu_k - pivot) scaled Q_k
    inverse_variances: jax.Array  # (n_components, rank)
    log_norm: jax.Array  # (n_components,) log normalizer of each component
    # Components on local supports only; None when every component spans
    # every channel
    outside: _OutsideSupport | None


def _full_rank_projection(
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    pivot: jax.Array,
    is_channel: jax.Array | None = None,
    *,
    all_full_support: bool,
) -> _FullRankProjection:
    """Terms of ``_full_rank_log_density`` for components of full rank on their supports.

    Parameters
    ----------
    means : jax.Array, shape (n_components, local_width)
        In each component's support order (``support_indices``).
    basis : jax.Array, shape (n_components, local_width, rank)
        Rows in support order; the columns are an orthonormal basis of the
        component's support, and zero past its size.
    basis_variances : jax.Array, shape (n_components, rank)
        Variance along each basis column.
    support_indices : jax.Array, shape (n_components, local_width)
        Each component's channels.
    support_mask : jax.Array, shape (n_components, local_width)
        bool, False on the padding slots of ``support_indices``.
    noise_variance : jax.Array, shape (n_channels,)
        Per-channel noise variance that scales the marks.
    background_mean : jax.Array, shape (n_channels,)
        Mean of each channel outside a component's support.
    pivot : jax.Array, shape (n_channels,)
        Centring point near the marks, in channel order.
    is_channel : jax.Array or None, shape (n_channels,)
        As in ``_woodbury_log_density``.
    all_full_support : bool
        Whether every component spans every channel.

    Returns
    -------
    projection : _FullRankProjection
    """
    dtype = means.dtype
    n_comp, _, rank = basis.shape
    n_ch = noise_variance.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    rows = jnp.arange(n_comp)[:, None]
    # Means and bases in channel order, with the noise scaling folded into
    # the bases. Each channel of a support takes one value and padding slots
    # add zero, so the sums round nothing.
    channel_means = (
        jnp.zeros((n_comp, n_ch), dtype)
        .at[rows, support_indices]
        .add(jnp.where(support_mask, means, zero))
    )
    channel_basis = (
        jnp.zeros((n_comp, n_ch, rank), dtype)
        .at[rows, support_indices]
        .add(jnp.where(support_mask[:, :, None], basis, zero))
    )
    inverse_noise_std = jnp.reciprocal(jnp.sqrt(noise_variance))
    scaled_basis = channel_basis * inverse_noise_std[None, :, None]
    log_norm = (
        _channel_log_norm(n_ch, is_channel, dtype)
        - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
        - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(basis_variances), axis=1)
    )
    outside = (
        None
        if all_full_support
        else _OutsideSupport(
            background_mean=background_mean,
            inverse_noise_std=inverse_noise_std,
            mask=_outside_support_mask(
                support_indices, support_mask, n_ch, dtype, is_channel
            ),
        )
    )
    return _FullRankProjection(
        pivot=pivot,
        bases=jnp.transpose(scaled_basis, (1, 0, 2)).reshape(n_ch, n_comp * rank),
        # Off a support the basis is zero, so the pivot there adds nothing.
        mean_projection=jnp.einsum(
            "kc,kcr->kr",
            channel_means - pivot[None, :],
            scaled_basis,
            precision=jax.lax.Precision.HIGHEST,
        ),
        inverse_variances=jnp.reciprocal(basis_variances),
        log_norm=log_norm,
        outside=outside,
    )


def _full_rank_log_density(
    features: jax.Array, projection: _FullRankProjection
) -> jax.Array:
    """Component log densities when every component is of full rank on its support.

    The same Gaussian densities as ``_woodbury_log_density`` without heavy
    tails (see ``_FullRankProjection``). The projections of every component
    are one matrix product of the features with all the bases, minus each
    mean's projection; both sides are centred on ``projection.pivot``, a
    point near the marks, so the subtraction cancels no large common offset.
    It still cancels a component's own distance from the pivot, which the
    Woodbury form does not: in float32 the density loses accuracy for a
    component far from the pivot along a basis column of small variance.
    Components on local supports add the squared distance of the channels
    outside each support from the background mean, a second product. A mark
    with a value that is not finite gets no finite density.

    Parameters
    ----------
    features : jax.Array, shape (n_spikes, n_channels)
        Marks, in channel order.
    projection : _FullRankProjection
        From ``_full_rank_projection``.

    Returns
    -------
    log_density : jax.Array, shape (n_spikes, n_components)
        Log density without ``log_det_whitener``.
    """
    n_comp, rank = projection.mean_projection.shape
    proj = (
        jnp.matmul(
            features - projection.pivot[None, :],
            projection.bases,
            precision=jax.lax.Precision.HIGHEST,
        ).reshape(-1, n_comp, rank)
        - projection.mean_projection[None]
    )
    d2 = jnp.sum((proj * proj) * projection.inverse_variances[None], axis=2)
    if projection.outside is not None:
        d2 = d2 + _outside_support_distance(features, projection.outside)
    return projection.log_norm[None, :] - jnp.asarray(0.5, dtype=features.dtype) * d2


@partial(jax.jit, static_argnames=("all_full_support", "tail_df"))
def _e_step_block(
    features: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    log_rates_left: jax.Array,
    log_rates_right: jax.Array,
    left_share: jax.Array,
    right_share: jax.Array,
    log_det_whitener: jax.Array,
    log_background: jax.Array,
    *,
    all_full_support: bool,
    full_rank: _FullRankProjection | None = None,
    tail_df: float | None = None,
    is_channel: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split-position responsibilities and weighted spike log-likelihood for one block.

    Each spike is scored as prediction scores it, by its signal intensity
    ``sum_k lambda_k(x) g_k(m)`` plus its background intensity ``beta q(m)``
    (``log_background``), so the responsibilities of the components sum to the
    signal's share and a spike no component explains goes to the background.
    A signal intensity that is not finite (a density that overflowed float32)
    counts as no signal. Returns the number of positive-share spikes whose
    total intensity is still not finite, for the caller to refuse.
    With ``full_rank`` (components without heavy tails whose orthonormal
    bases span their supports) the densities are ``_full_rank_log_density``'s.
    ``is_channel`` is ``_woodbury_log_density``'s.
    """
    dtype = features.dtype
    if full_rank is not None:
        log_dens = _full_rank_log_density(features, full_rank)
    else:
        log_dens = _woodbury_log_density(
            features,
            means,
            basis,
            basis_variances,
            support_indices,
            support_mask,
            noise_variance,
            background_mean,
            is_component,
            log_det_whitener=0.0,
            all_full_support=all_full_support,
            tail_df=tail_df,
            is_channel=is_channel,
        )
    log_dens = log_dens + log_det_whitener.astype(dtype)
    log_dens = jnp.where(
        is_component[None, :] & jnp.isfinite(log_dens),
        log_dens,
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    log_bg = log_background.astype(dtype)

    def side(log_rates: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        joint = log_rates + log_dens
        log_signal = jax.scipy.special.logsumexp(joint, axis=1)
        log_signal = jnp.where(
            jnp.isfinite(log_signal), log_signal, jnp.asarray(-jnp.inf, dtype=dtype)
        )
        log_total = jnp.logaddexp(log_signal, log_bg)
        finite = jnp.isfinite(log_total)
        safe = jnp.where(finite, log_total, jnp.asarray(0.0, dtype=dtype))
        resp = jnp.where(
            finite[:, None],
            jnp.exp(joint - safe[:, None]),
            jnp.asarray(0.0, dtype=dtype),
        )
        return resp, safe, finite

    resp_l, safe_l, finite_l = side(log_rates_left)
    resp_r, safe_r, finite_r = side(log_rates_right)
    weighted_ll = jnp.sum(
        jnp.where((left_share > 0) & finite_l, left_share * safe_l, 0.0)
        + jnp.where((right_share > 0) & finite_r, right_share * safe_r, 0.0)
    )
    n_unscorable = jnp.sum((left_share > 0) & ~finite_l) + jnp.sum(
        (right_share > 0) & ~finite_r
    )
    return resp_l, resp_r, weighted_ll, n_unscorable


class _SpikeBatch(NamedTuple):
    """Several electrodes' EM spikes on the device, concatenated in E-step blocks.

    Each electrode's spikes fill whole blocks of ``block`` rows, its last
    block zero-padded, and the electrodes' blocks follow one another in
    electrode order. The batch ends in zero blocks (electrode 0's) up to a
    power of two, a size that batches of similar size share; the E-step
    skips those blocks (``_filled_block_loop``). Padding rows have zero
    shares, so they add nothing to the log likelihood or to the M-step
    statistics.
    """

    # (n_blocks, block, n_channels) float32, noise-whitened; 0 on the
    # padding channels of an electrode with fewer than the batch. None in a
    # pass, whose count layout holds them in float64 (``_CountLayout``).
    marks: jax.Array | None
    cells_left: jax.Array  # (n_blocks, block) int32 position cell
    cells_right: jax.Array
    left_share: jax.Array  # (n_blocks, block) float32
    right_share: jax.Array
    log_background: jax.Array  # (n_blocks, block) float32 log beta q(m)
    block_electrode: jax.Array  # (n_blocks,) int32 electrode of each block
    # (n_electrodes, n_channels) float32 median mark of each electrode's
    # spikes, the E-step's centring point. None in a pass, whose terms hold
    # it (``_batch_e_step_inputs``).
    pivot: jax.Array | None
    # () int32 number of blocks holding spikes
    n_filled: jax.Array


class _BatchLayout(NamedTuple):
    """Where each electrode's spikes are in a ``_SpikeBatch``, on the host."""

    n_spikes: tuple[int, ...]
    first_block: tuple[int, ...]
    n_blocks: tuple[int, ...]


def _e_step_blocks(
    n_spikes: Sequence[int], block: int | None = None
) -> tuple[int, tuple[int, ...]]:
    """Rows per E-step block of a batch, and each electrode's own blocks.

    ``_spike_batch`` lays a batch out by these, and ``_e_step_shapes`` and
    ``_EMRun`` size its calls by them, before any upload.

    Parameters
    ----------
    n_spikes : sequence of int
        Each electrode's spike count.
    block : int, optional
        Rows per block; by default the largest count rounded up to a power
        of two, at most ``_E_STEP_BLOCK``, so batches of similar size share
        compiled calls.

    Returns
    -------
    block : int
    own_blocks : tuple of int
        Blocks each electrode's spikes fill.
    """
    if block is None:
        block = min(_E_STEP_BLOCK, padded_repair_count(max(*n_spikes, 1)))
    return block, tuple(-(-n // block) for n in n_spikes)


def _median_pivots(medians: Sequence[np.ndarray | None], n_channels: int) -> np.ndarray:
    """Lay out the electrodes' ``_median_marks`` as the E-step's centring points.

    Parameters
    ----------
    medians : sequence of np.ndarray or None
        Per electrode, its median mark, shape (n_electrode_channels,), or
        None for an electrode without spikes.
    n_channels : int
        Channels of the batch, at least each electrode's.

    Returns
    -------
    pivots : np.ndarray, shape (n_electrodes, n_channels)
        Each electrode's median mark on its channels: zero for an electrode
        without spikes and past its own channels.
    """
    pivot = np.zeros((len(medians), n_channels))
    for row, median in zip(pivot, medians, strict=True):
        if median is not None:
            row[: len(median)] = median
    return pivot


def _median_marks(marks: Sequence[np.ndarray | None]) -> list[np.ndarray | None]:
    """Each electrode's median mark, the electrodes on a thread pool.

    The centring point of the E-step's mark sums (``_SpikeBatch.pivot``):
    the median, so a few artifact marks do not move it.

    Parameters
    ----------
    marks : sequence of np.ndarray or None
        Per electrode, its marks (n_spikes, n_channels), or None for an
        electrode without spikes.

    Returns
    -------
    medians : list of np.ndarray or None
        Per electrode, shape (n_channels,); None where it has no spikes.
    """
    return _map_in_threads(
        lambda values: (
            None if values is None or not len(values) else np.median(values, axis=0)
        ),
        marks,
    )


def _spike_batch(
    electrodes: Sequence[tuple[np.ndarray, ...] | None],
    n_channels: int,
    medians: Sequence[np.ndarray | None] | None = None,
    *,
    block: int | None = None,
    n_blocks: int | None = None,
    float32_marks: bool = True,
) -> tuple[_SpikeBatch, _BatchLayout]:
    """Upload one or more electrodes' EM spikes once, in one batch of E-step blocks.

    Parameters
    ----------
    electrodes : sequence of tuple of np.ndarray or None
        Per electrode, ``(marks_whitened, cells_left, cells_right,
        left_share, right_share, log_background)``: noise-whitened marks
        (n_spikes, n_channels), the position cells of each spike's bracketing
        tracking samples, its weights on them, and its background log
        intensity ``log beta + log q(m)``. None for an electrode without
        spikes.
    n_channels : int
        Number of mark channels of the batch, at least each electrode's own:
        an electrode with fewer ends in zero (padding) channels.
    medians : sequence of np.ndarray or None, optional
        The electrodes' ``_median_marks``, for a caller that computes those
        of several batches together, or once for several uploads; computed
        here by default.
    block : int, optional
        Rows per block; by default ``_e_step_blocks``'s.
    n_blocks : int, optional
        Blocks of the batch, at least the electrodes' own, those past them
        zero; by default their count rounded up to a power of two.
    float32_marks : bool, optional
        Whether to upload the float32 marks; a pass's E-step reads its count
        layout's float64 marks instead.

    Returns
    -------
    spikes : _SpikeBatch
    layout : _BatchLayout
    """
    n_spikes = tuple(0 if values is None else len(values[0]) for values in electrodes)
    # Rows per block and blocks per batch are powers of two, so batches of
    # similar size share compiled calls.
    block, own_blocks = _e_step_blocks(n_spikes, block)
    first_block = tuple(int(f) for f in np.cumsum((0, *own_blocks[:-1])))
    total_blocks = (
        padded_repair_count(sum(own_blocks)) if n_blocks is None else n_blocks
    )

    def blocks(index: int, dtype: DTypeLike, tail: tuple[int, ...] = ()) -> jax.Array:
        rows: np.ndarray = np.zeros((total_blocks * block, *tail), dtype=dtype)
        for values, first in zip(electrodes, first_block, strict=True):
            if values is not None:
                start = first * block
                value = values[index]
                # Marks fill the electrode's own channels, the batch's first.
                own = (slice(start, start + len(value)), *map(slice, value.shape[1:]))
                rows[own] = value
        return jnp.asarray(rows.reshape(total_blocks, block, *tail))

    block_electrode = np.zeros(total_blocks, dtype=np.int32)
    block_electrode[: sum(own_blocks)] = np.repeat(
        np.arange(len(own_blocks)), own_blocks
    )
    if medians is None:
        medians = _median_marks(
            [None if values is None else values[0] for values in electrodes]
        )
    spikes = _SpikeBatch(
        marks=blocks(0, np.float32, (n_channels,)) if float32_marks else None,
        cells_left=blocks(1, np.int32),
        cells_right=blocks(2, np.int32),
        left_share=blocks(3, np.float32),
        right_share=blocks(4, np.float32),
        log_background=blocks(5, np.float32),
        block_electrode=jnp.asarray(block_electrode),
        pivot=jnp.asarray(_median_pivots(medians, n_channels), dtype=jnp.float32),
        n_filled=jnp.asarray(sum(own_blocks), dtype=jnp.int32),
    )
    return spikes, _BatchLayout(n_spikes, first_block, own_blocks)


class _BatchParameters(NamedTuple):
    """Mark mixtures of a batch's electrodes, stacked on the device in float64.

    The E-step scores spikes with their float32 roundings; the M-step writes
    the float64 values the host M-step would hold. Mixtures with fewer
    components than the batch's ``n_components`` end in padding components
    (``is_component`` False) with a mean of 0 and the identity covariance,
    which score no spike and so never gain mass.

    Mixtures may also have fewer channels than the batch. Their padding
    channels (``is_channel`` False) have a noise variance of 1 and a mark of
    0, and are on no support, so they change no density. A mixture whose
    components span every channel spans the batch's channels in its
    support slots (``_batch_widths``), padding included: the padding slots
    are False in ``support_mask``, its mean and basis are zero on them, and
    its basis columns past its own channels have variance 1.
    """

    means: jax.Array  # (n_electrodes, n_components, local_width)
    basis: jax.Array  # (n_electrodes, n_components, local_width, rank)
    basis_variances: jax.Array  # (n_electrodes, n_components, rank)
    support_indices: jax.Array  # (n_electrodes, n_components, local_width) int32
    support_mask: jax.Array  # (n_electrodes, n_components, local_width) bool
    noise_variance: jax.Array  # (n_electrodes, n_channels)
    background_mean: jax.Array  # (n_electrodes, n_channels)
    log_det_whitener: jax.Array  # (n_electrodes,)
    is_component: jax.Array  # (n_electrodes, n_components) bool, False on padding
    is_channel: jax.Array  # (n_electrodes, n_channels) bool, False on padding


def _batch_parameters(
    mixtures: Sequence[ProbeMarkMixture],
    n_components: int,
    n_channels: int,
) -> _BatchParameters:
    """Stack one batch's mixtures on the device (call inside ``_float64_context()``).

    Parameters
    ----------
    mixtures : sequence of ProbeMarkMixture
        Mixtures of one ``_batch_signature``.
    n_components : int
        Component count each mixture is padded to.
    n_channels : int
        Channel count each mixture is padded to, at least the largest among
        the mixtures.

    Returns
    -------
    parameters : _BatchParameters
    """
    local_width, rank = _batch_widths(mixtures[0], n_channels)
    components = [_component_arrays(m, local_width, rank) for m in mixtures]
    padding = {
        "means": np.zeros(local_width),
        "basis": np.eye(local_width, rank),
        "basis_variances": np.ones(rank),
        "support_indices": np.arange(local_width),
        "support_mask": np.ones(local_width, dtype=bool),
    }

    def stacked(name: str) -> np.ndarray:
        return np.stack(
            [
                np.concatenate(
                    [
                        arrays[name],
                        np.broadcast_to(
                            padding[name],
                            (n_components - m.n_components, *padding[name].shape),
                        ),
                    ]
                )
                for m, arrays in zip(mixtures, components, strict=True)
            ]
        )

    def channels(name: str, value: float) -> jax.Array:
        return jnp.asarray(
            np.stack(
                [
                    np.pad(
                        getattr(m, name),
                        (0, n_channels - m.n_channels),
                        constant_values=value,
                    )
                    for m in mixtures
                ]
            ),
            dtype=jnp.float64,
        )

    return _BatchParameters(
        means=jnp.asarray(stacked("means"), dtype=jnp.float64),
        basis=jnp.asarray(stacked("basis"), dtype=jnp.float64),
        basis_variances=jnp.asarray(stacked("basis_variances"), dtype=jnp.float64),
        support_indices=jnp.asarray(stacked("support_indices"), dtype=jnp.int32),
        support_mask=jnp.asarray(stacked("support_mask"), dtype=bool),
        noise_variance=channels("noise_variance", 1.0),
        background_mean=channels("background_mean", 0.0),
        log_det_whitener=jnp.asarray(
            [m.log_det_whitener for m in mixtures], dtype=jnp.float64
        ),
        is_component=jnp.asarray(
            np.arange(n_components)[None, :]
            < np.array([m.n_components for m in mixtures])[:, None]
        ),
        is_channel=jnp.asarray(
            np.arange(n_channels)[None, :]
            < np.array([m.n_channels for m in mixtures])[:, None]
        ),
    )


def _batch_widths(mixture: ProbeMarkMixture, n_channels: int) -> tuple[int, int]:
    """Return the support slots and basis columns of a mixture in a batch of ``n_channels``.

    A mixture whose components span every channel spans the batch's
    channels, so mixtures with different channel counts share a batch's
    shapes; so does its basis rank if it is of full rank on its channels.
    A mixture on local supports keeps its own.

    Returns
    -------
    local_width, rank : int
    """
    if not mixture.all_full_support:
        return mixture.local_width, mixture.basis_rank
    if mixture.basis_rank == mixture.local_width:
        return n_channels, n_channels
    return n_channels, mixture.basis_rank


def _component_arrays(
    mixture: ProbeMarkMixture, local_width: int, rank: int
) -> dict[str, np.ndarray]:
    """Return a mixture's per-component arrays with ``local_width`` slots and ``rank`` columns.

    Slots past the mixture's own are padding (False in ``support_mask``) on
    the channels past its own, with zero means and bases; columns past its
    own are zero with variance 1. As on a local support's padding slots,
    the bases and the marks' deviations are zero there, so they change no
    density.

    Returns
    -------
    arrays : dict of np.ndarray
        ``means``, ``basis``, ``basis_variances``, ``support_indices`` and
        ``support_mask``, each with its leading axis over the components.
    """
    n_comp, c_loc = mixture.support_indices.shape
    extra = local_width - c_loc
    extra_rank = rank - mixture.basis_rank
    return {
        "means": np.pad(mixture.means, ((0, 0), (0, extra))),
        "basis": np.pad(mixture.basis, ((0, 0), (0, extra), (0, extra_rank))),
        "basis_variances": np.pad(
            mixture.basis_variances, ((0, 0), (0, extra_rank)), constant_values=1.0
        ),
        "support_indices": np.concatenate(
            [
                mixture.support_indices,
                np.broadcast_to(np.arange(c_loc, local_width), (n_comp, extra)),
            ],
            axis=1,
        ),
        "support_mask": np.pad(mixture.support_mask, ((0, 0), (0, extra))),
    }


@jax.jit
def _orthonormal_bases(basis: jax.Array, support_mask: jax.Array) -> jax.Array:
    """Whether each electrode's bases span their supports, orthonormal to 1e-6.

    Call inside ``_float64_context()``.

    Parameters
    ----------
    basis : jax.Array, shape (n_electrodes, n_components, local_width, rank)
        float64 bases.
    support_mask : jax.Array, shape (n_electrodes, n_components, local_width)
        bool, False on the padding slots of each component's support.

    Returns
    -------
    orthonormal : jax.Array, shape (n_electrodes,)
        Whether, for every component, the basis ``Q_k`` on its support has as
        many columns as the support has channels with every ``|Q_k^T Q_k -
        I|`` entry among them at most 1e-6, and its other columns zero to
        1e-6 (``Q_k Q_k^T`` is then the identity on the support), in float64.
    """
    on_support = jnp.where(support_mask[..., None], basis, 0.0)
    gram = jnp.einsum(
        "ekcr,ekcs->ekrs", on_support, on_support, precision=jax.lax.Precision.HIGHEST
    )
    used = jnp.diagonal(gram, axis1=-2, axis2=-1) > 0.5
    identity = jnp.eye(gram.shape[-1], dtype=bool)
    target = jnp.where(identity & used[..., None, :], 1.0, 0.0)
    orthonormal = jnp.all(jnp.abs(gram - target) <= 1e-6, axis=(-2, -1))
    spans = jnp.sum(used, axis=-1) == jnp.sum(support_mask, axis=-1)
    return jnp.all(orthonormal & spans, axis=1)


class _ScoringTerms(NamedTuple):
    """Per-electrode terms of one E-step, shared by every block of a batch."""

    parameters: _BatchParameters  # float32 roundings
    log_rates: jax.Array  # (n_electrodes, n_cells, n_components) float32
    # Stacked _full_rank_projection of each electrode, or None when the
    # batch's mixtures cannot use the full-rank densities.
    projections: _FullRankProjection | None


def _scoring_terms(
    pivot: jax.Array,
    parameters: _BatchParameters,
    log_rates: jax.Array,
    *,
    all_full_support: bool,
    full_rank: bool,
) -> _ScoringTerms:
    """Compute a batch's ``_ScoringTerms`` (inside a jit).

    Parameters
    ----------
    pivot : jax.Array, shape (n_electrodes, n_channels)
        float32 centring point of each electrode's spikes
        (``_SpikeBatch.pivot``).
    parameters : _BatchParameters
        float64 mixtures.
    log_rates : jax.Array, shape (n_electrodes, n_cells, n_components)
        float32 log rate of each electrode's components in each position cell.
    all_full_support : bool
        Whether every component spans every channel.
    full_rank : bool
        Whether to compute the terms of ``_full_rank_log_density``: some
        electrode's spikes are scored by it (``_electrode_e_step``).

    Returns
    -------
    terms : _ScoringTerms
    """
    float_fields = (
        "means",
        "basis",
        "basis_variances",
        "noise_variance",
        "background_mean",
        "log_det_whitener",
    )
    single = parameters._replace(
        **{name: getattr(parameters, name).astype(jnp.float32) for name in float_fields}
    )
    projections = (
        jax.lax.map(
            lambda args: _full_rank_projection(
                *args, all_full_support=all_full_support
            ),
            (
                single.means,
                single.basis,
                single.basis_variances,
                single.support_indices,
                single.support_mask,
                single.noise_variance,
                single.background_mean,
                pivot,
                single.is_channel,
            ),
        )
        if full_rank
        else None
    )
    return _ScoringTerms(single, log_rates, projections)


@partial(jax.jit, static_argnames=("all_full_support", "full_rank", "n_electrodes"))
def _batch_e_step_inputs(
    cell_rates: jax.Array,
    columns: jax.Array,
    pivot: jax.Array,
    parameters: _BatchParameters,
    *,
    all_full_support: bool,
    full_rank: bool,
    n_electrodes: int,
) -> tuple[_ScoringTerms, _BatchStatistics]:
    """Compute a batch's scoring terms and zero statistics, once per E-step, in one call.

    Call inside ``_float64_context()``. The terms (``_scoring_terms``, of
    the log rates ``_batch_log_rates`` gives) are shared by the batch's
    passes, and the statistics (``_zero_batch_statistics``) start its first.
    Both are of ``n_electrodes`` electrodes, the batch's followed by copies
    of its last, which no block is scored by, so that the passes of the
    runs' batches of one signature, whose electrodes differ in number,
    share compiled calls (``_EStepShape.n_electrodes``).

    Parameters
    ----------
    cell_rates : jax.Array, shape (n_cells, n_rate_maps)
        float32 rate of every rate map in each position cell.
    columns : jax.Array, shape (n_electrodes, n_components)
        int32 rate map of each electrode's components (``_batch_columns``).
    pivot : jax.Array, shape (n_electrodes, n_channels)
        float32 centring point of each electrode's spikes
        (``_SpikeBatch.pivot``).
    parameters : _BatchParameters
        float64 mixtures, ``(n_electrodes, n_components, ...)``
        (``_batch_parameters``).
    all_full_support : bool
        Whether every component spans every channel.
    full_rank : bool
        Whether to compute the terms of ``_full_rank_log_density``
        (``_scoring_terms``).
    n_electrodes : int
        Electrodes of the terms and statistics, at least the batch's.

    Returns
    -------
    terms : _ScoringTerms
        The parameters' float32 roundings, the log rates, shape
        ``(n_electrodes, n_cells, n_components)`` float32, and the full-rank
        projections (None unless ``full_rank``).
    statistics : _BatchStatistics
        float64 zeros: cell counts ``(n_electrodes, n_cells, n_components)``,
        masses ``(n_electrodes, n_components)``, mark sums
        ``(n_electrodes, n_components, n_channels)`` and scatter sums
        ``(n_electrodes, n_components, local_width, local_width)``.
    """

    def padded(values: jax.Array) -> jax.Array:
        return jnp.pad(
            values,
            [(0, n_electrodes - values.shape[0])] + [(0, 0)] * (values.ndim - 1),
            mode="edge",
        )

    columns, pivot = padded(columns), padded(pivot)
    parameters = jax.tree.map(padded, parameters)
    log_rates = _batch_log_rates(cell_rates, columns)
    return (
        _scoring_terms(
            pivot,
            parameters,
            log_rates,
            all_full_support=all_full_support,
            full_rank=full_rank,
        ),
        _zero_batch_statistics(log_rates, parameters),
    )


def _score_block(
    spikes: _SpikeBatch,
    terms: _ScoringTerms,
    index: jax.Array,
    electrode: jax.Array | int,
    *,
    all_full_support: bool,
    full_rank: bool,
    tail_df: float | None,
    marks: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """``_e_step_block`` on block ``index`` of a batch, scored by ``electrode``'s mixture.

    With ``full_rank``, by the full-rank densities (``terms.projections``).
    ``marks`` are the block's float32 marks, ``spikes.marks[index]`` by
    default.
    """
    p = jax.tree.map(lambda values: values[electrode], terms.parameters)
    log_rates = terms.log_rates[electrode]
    projection = (
        jax.tree.map(lambda values: values[electrode], terms.projections)
        if full_rank
        else None
    )
    out: tuple[jax.Array, jax.Array, jax.Array, jax.Array] = _e_step_block(
        cast(jax.Array, spikes.marks)[index] if marks is None else marks,
        p.means,
        p.basis,
        p.basis_variances,
        p.support_indices,
        p.support_mask,
        p.noise_variance,
        p.background_mean,
        p.is_component,
        log_rates[spikes.cells_left[index]],
        log_rates[spikes.cells_right[index]],
        spikes.left_share[index],
        spikes.right_share[index],
        p.log_det_whitener,
        spikes.log_background[index],
        all_full_support=all_full_support,
        full_rank=projection,
        tail_df=tail_df,
        is_channel=p.is_channel,
    )
    return out


def _filled_block_loop(
    step: Callable[[jax.Array], Any],
    n_blocks: int,
    n_filled: jax.Array,
) -> Any:
    """Run ``step`` over blocks ``0, ..., n_filled - 1`` of ``n_blocks``, in order.

    The loop has ``n_filled``'s length, so batches of one shape share a
    compiled loop whatever number of their blocks hold spikes. (Running
    the first ``n_blocks // 2`` blocks, which hold spikes in a batch of the
    default size, in a loop of fixed length did not change an RS58 fit's
    time on an A100.)

    Parameters
    ----------
    step : callable
        ``step(index) -> outputs``: a pytree of block ``index``'s outputs.
    n_blocks : int
        Number of blocks.
    n_filled : jax.Array, shape ()
        int32 number of leading blocks to run.

    Returns
    -------
    outputs : pytree
        ``step``'s outputs stacked over the blocks, zeros for those past
        ``n_filled``.
    """
    shapes = jax.eval_shape(step, jnp.zeros((), jnp.int32))
    outputs = jax.tree.map(
        lambda shape: jnp.zeros((n_blocks, *shape.shape), shape.dtype), shapes
    )

    def body(index: jax.Array, stacked: Any) -> Any:
        return jax.tree.map(
            lambda out, value: out.at[index].set(value), stacked, step(index)
        )

    return jax.lax.fori_loop(0, n_filled, body, outputs)


def _batch_columns(
    first_column: ArrayLike, n_components: ArrayLike, n_padded: int
) -> jax.Array:
    """Rate map of each component of a batch's electrodes, 0 for padding components.

    Parameters
    ----------
    first_column : array_like of int, shape (n_electrodes,)
        Rate map of each electrode's first component; its others follow.
    n_components : array_like of int, shape (n_electrodes,)
        Components of each electrode's mixture.
    n_padded : int
        The batch's padded component count.

    Returns
    -------
    columns : jax.Array, shape (n_electrodes, n_padded)
        int32 rate map of each component.
    """
    component = np.arange(n_padded)[None, :]
    return jnp.asarray(
        np.where(
            component < np.asarray(n_components)[:, None],
            np.asarray(first_column)[:, None] + component,
            0,
        ),
        dtype=jnp.int32,
    )


@jax.jit
def _batch_log_rates(cell_rates: jax.Array, columns: jax.Array) -> jax.Array:
    """float32 log rates of a batch's components, (n_electrodes, n_cells, n_components).

    Parameters
    ----------
    cell_rates : jax.Array, shape (n_cells, n_rate_maps)
        float32 rate of every rate map in each position cell.
    columns : jax.Array, shape (n_electrodes, n_components)
        Rate map of each electrode's components.
    """
    return jnp.log(jnp.transpose(cell_rates[:, columns], (1, 0, 2)))


@partial(jax.jit, static_argnames=("all_full_support", "full_rank_eligible", "tail_df"))
def _e_step_batch(
    spikes: _SpikeBatch,
    parameters: _BatchParameters,
    log_rates: jax.Array,
    full_rank_scoring: jax.Array | np.ndarray,
    *,
    all_full_support: bool,
    full_rank_eligible: bool,
    tail_df: float | None,
) -> tuple[jax.Array, jax.Array]:
    """Log likelihoods of every block of a batch, in one compiled call.

    Each block is scored by its electrode's mixture and rate maps (see
    ``_scoring_terms``); the responsibilities are not kept.

    Parameters
    ----------
    spikes : _SpikeBatch
        The batch's spikes.
    parameters : _BatchParameters
        float64 mixtures.
    log_rates : jax.Array, shape (n_electrodes, n_cells, n_components)
        From ``_batch_log_rates``.
    full_rank_scoring : jax.Array or np.ndarray, shape (n_electrodes,)
        bool, per electrode, ``full_rank`` of ``_electrode_e_step``: each
        block picks its electrode's density form on the device.
    all_full_support : bool
        As in ``_electrode_e_step``.
    full_rank_eligible : bool
        Whether the mixtures can use the full-rank densities
        (``_full_rank_on_supports``); if not, only the Woodbury form is
        compiled.
    tail_df : float or None
        As in ``_electrode_e_step``.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_blocks,)
        float32 share-weighted log intensity summed over each block's spikes.
    n_unscorable : jax.Array, shape (n_blocks,)
    """
    terms = _scoring_terms(
        cast(jax.Array, spikes.pivot),
        parameters,
        log_rates,
        all_full_support=all_full_support,
        full_rank=full_rank_eligible,
    )

    def one_block(index: jax.Array) -> tuple[jax.Array, jax.Array]:
        electrode = spikes.block_electrode[index]

        def score(*, use_projection: bool) -> tuple[jax.Array, jax.Array]:
            _, _, log_likelihood, n_unscorable = _score_block(
                spikes,
                terms,
                index,
                electrode,
                all_full_support=all_full_support,
                full_rank=use_projection,
                tail_df=tail_df,
            )
            return log_likelihood, n_unscorable

        if not full_rank_eligible:
            return score(use_projection=False)
        return cast(
            tuple[jax.Array, jax.Array],
            jax.lax.cond(
                full_rank_scoring[electrode],
                lambda: score(use_projection=True),
                lambda: score(use_projection=False),
            ),
        )

    return cast(
        tuple[jax.Array, jax.Array],
        _filled_block_loop(one_block, spikes.cells_left.shape[0], spikes.n_filled),
    )


@jax.jit
def _expected_count(cell_rates: jax.Array, cell_exposure: jax.Array) -> jax.Array:
    """float64 expected spike count of all rate maps (inside ``_float64_context()``).

    Parameters
    ----------
    cell_rates : jax.Array, shape (n_cells, n_rate_maps)
        Rates in Hz.
    cell_exposure : jax.Array, shape (n_cells,)
        float64 exposure of each cell, in seconds.

    Returns
    -------
    expected : jax.Array, shape ()
    """
    return jnp.matmul(
        jnp.sum(cell_rates.astype(jnp.float64), axis=1),
        cell_exposure,
        precision=jax.lax.Precision.HIGHEST,
    )


def _weighted_full_support_moments(
    marks_whitened: np.ndarray,
    gamma: np.ndarray,
    comp_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted means and covariances of every component over all channels.

    Equal to each component's two-pass ``sum_i gamma_ik (y_i - mu_k)(y_i -
    mu_k)^T / n_k`` up to float64 rounding, but computed for all components
    at once as matrix products over spike blocks: the second moments are
    taken about the spikes' weighted mean, so the subtraction of ``mu_k
    mu_k^T`` that turns them into covariances cancels digits only in
    proportion to the squared distance of ``mu_k`` from that mean.

    Parameters
    ----------
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Noise-whitened marks.
    gamma : np.ndarray, shape (n_spikes, n_components)
        Weighted responsibilities.
    comp_mass : np.ndarray, shape (n_components,)
        Column sums of ``gamma``.

    Returns
    -------
    means : np.ndarray, shape (n_components, n_channels)
        Weighted component means (0 for components without mass).
    covariances : np.ndarray, shape (n_components, n_channels, n_channels)
        Symmetric weighted component covariances (0 without mass).
    """
    n_spikes, n_ch = marks_whitened.shape
    n_comp = gamma.shape[1]
    spike_mass = np.sum(gamma, axis=1)
    pivot = (spike_mass @ marks_whitened) / max(
        float(np.sum(spike_mass)), _MIN_RESPONSIBILITY_MASS
    )
    upper_row, upper_col = np.triu_indices(n_ch)
    n_pairs = len(upper_row)
    first = np.zeros((n_comp, n_ch), dtype=np.float64)
    second = np.zeros((n_comp, n_pairs), dtype=np.float64)
    block = max(1, _M_STEP_BLOCK_ELEMENTS // n_pairs)
    products = np.empty((min(block, n_spikes), n_pairs), dtype=np.float64)
    for start in range(0, n_spikes, block):
        centered = marks_whitened[start : start + block] - pivot[None, :]
        n_rows = len(centered)
        # Row-major upper triangle of each spike's outer product, written one
        # row of the triangle at a time (contiguous slices, no index gathers).
        offset = 0
        for row in range(n_ch):
            np.multiply(
                centered[:, row : row + 1],
                centered[:, row:],
                out=products[:n_rows, offset : offset + n_ch - row],
            )
            offset += n_ch - row
        gamma_t = gamma[start : start + block].T
        first += gamma_t @ centered
        second += gamma_t @ products[:n_rows]
    has_mass = comp_mass > _MIN_RESPONSIBILITY_MASS
    inv_mass = np.where(has_mass, 1.0 / np.where(has_mass, comp_mass, 1.0), 0.0)
    shift = first * inv_mass[:, None]
    upper = second * inv_mass[:, None] - shift[:, upper_row] * shift[:, upper_col]
    covariances = np.zeros((n_comp, n_ch, n_ch), dtype=np.float64)
    covariances[:, upper_row, upper_col] = upper
    covariances[:, upper_col, upper_row] = upper
    means = np.where(has_mass[:, None], pivot[None, :] + shift, 0.0)
    return means, covariances


def _e_step_chunk(n_blocks: int, block_elements: int) -> int:
    """Blocks per iteration of a pass's loops (``_filled_chunk_loop``).

    At most ``_E_STEP_CHUNK`` and the pass's blocks, and few enough that
    the chunk's per-block workspace of ``block_elements`` elements stays
    within ``_E_STEP_CHUNK_ELEMENTS`` (at least one block): a power of two,
    so it divides the pass's power-of-two block count.

    Parameters
    ----------
    n_blocks : int
        The pass's blocks, a power of two.
    block_elements : int
        Elements of one block's largest workspace, e.g. block x
        n_components x n_channels.

    Returns
    -------
    chunk : int
    """
    budget = max(_E_STEP_CHUNK_ELEMENTS // max(block_elements, 1), 1)
    return power_of_two_below(min(_E_STEP_CHUNK, n_blocks, budget))


def _scoring_block_elements(
    block: int,
    n_components: int,
    n_channels: int,
    local_width: int,
    rank: int,
    *,
    full_rank: bool,
) -> int:
    """Float64 elements of one block's scoring workspace (``_e_step_block``).

    The chunk size of a pass's scoring loop (``_e_step_chunk``). Passes
    run only where a run takes the accelerator's E-step
    (``_EMRun._start_batches``), so this counts an accelerator's
    temporaries: the densities' hold, per spike, about ``rank`` float32 values per
    component for the full-rank densities and ``local_width + rank`` for
    the Woodbury densities, and up to ``2 n_channels`` more (XLA's
    temporary memory on an A100 for chunks of 4,096-spike blocks of 64
    components; see the measurements in the pull request adding this):
    half as many float64 elements.

    Parameters
    ----------
    block : int
        Spikes per block.
    n_components : int
        Components, padded as the device mixtures are.
    n_channels : int
        Channels of the batch.
    local_width, rank : int
        Support slots and basis columns of the batch's mixtures
        (``_batch_widths``).
    full_rank : bool
        Whether the pass scores by the full-rank densities
        (``_full_rank_log_density``); by the Woodbury densities otherwise.

    Returns
    -------
    block_elements : int
    """
    width = rank if full_rank else local_width + rank
    return -(-block * (n_components * width + 2 * n_channels) // 2)


def _filled_chunk_loop(
    compute: Callable[[jax.Array], tuple[Any, Any]],
    add: Callable[[Any, Any, jax.Array], Any],
    n_blocks: int,
    n_filled: jax.Array,
    accumulated: Any,
    chunk: int,
) -> tuple[Any, Any]:
    """Run blocks ``0, ..., n_filled - 1`` of ``n_blocks``, ``chunk`` at a time.

    Each iteration computes a chunk of consecutive blocks at once (``compute``
    vectorized over them) and then adds them to the sums one by one, in
    block order, so the sums are those of a loop over the blocks. On a GPU
    a block's kernels are too small to fill it, and every iteration of a
    loop whose length is known only on the device waits for the host to
    read its condition back: a chunk per iteration makes the kernels
    larger and the waits rarer. The loop has ``n_filled``'s length in
    chunks, so calls of one shape share it whatever number of their blocks
    hold spikes; the last chunk's blocks past ``n_filled`` are empty
    blocks, which must add nothing.

    Parameters
    ----------
    compute : callable
        ``compute(index) -> (outputs, values)``: pytrees of block
        ``index``'s outputs and of what it adds to the sums.
    add : callable
        ``add(accumulated, values, index) -> accumulated``: the sums with
        block ``index``'s values added.
    n_blocks : int
        Number of blocks, a multiple of ``chunk``.
    n_filled : jax.Array, shape ()
        int32 number of leading blocks to run.
    accumulated : pytree
        Initial sums.
    chunk : int
        Blocks per iteration (``_e_step_chunk``).

    Returns
    -------
    outputs : pytree
        ``compute``'s outputs stacked over the blocks: zeros past the last
        chunk run, and those of the empty blocks before it.
    accumulated : pytree
        The sums over the blocks run.
    """
    if n_blocks % chunk:
        # A chunk past the last block would clamp to it and add it again.
        msg = f"{n_blocks} blocks are not a whole number of chunks of {chunk}"
        raise ValueError(msg)
    batched = jax.vmap(compute)
    shapes, _ = jax.eval_shape(batched, jnp.zeros(chunk, jnp.int32))
    outputs = jax.tree.map(
        lambda shape: jnp.zeros((n_blocks, *shape.shape[1:]), shape.dtype), shapes
    )

    def body(position: jax.Array, carry: tuple[Any, Any]) -> tuple[Any, Any]:
        stacked, sums = carry
        first = position * chunk
        indices = first + jnp.arange(chunk, dtype=jnp.int32)
        chunk_outputs, values = batched(indices)
        # A loop of known length: no condition read back, and one compiled
        # addition whatever the chunk.
        sums = jax.lax.fori_loop(
            0,
            chunk,
            lambda j, sums: add(sums, jax.tree.map(lambda v: v[j], values), indices[j]),
            sums,
        )
        stacked = jax.tree.map(
            lambda out, value: jax.lax.dynamic_update_slice_in_dim(
                out, value, first, 0
            ),
            stacked,
            chunk_outputs,
        )
        return stacked, sums

    return cast(
        tuple[Any, Any],
        jax.lax.fori_loop(
            0, (n_filled + chunk - 1) // chunk, body, (outputs, accumulated)
        ),
    )


def _sum_over_filled_chunks(
    compute: Callable[[jax.Array], jax.Array],
    block_electrode: jax.Array,
    n_filled: jax.Array,
    initial: jax.Array,
    block_elements: int,
) -> jax.Array:
    """Add ``compute(b)`` to its block's electrode's sums for each block holding spikes.

    The blocks are added in order (``_filled_chunk_loop``), in chunks of
    ``_e_step_chunk`` blocks of ``block_elements`` workspace elements.

    Parameters
    ----------
    compute : callable
        ``compute(b) -> value``: block ``b``'s sums, of ``initial``'s shape
        without its electrode axis, ``(...)``.
    block_electrode : jax.Array, shape (n_blocks,)
        int32 position of each block's electrode in ``initial``.
    n_filled : jax.Array, shape ()
        int32 number of leading blocks holding spikes.
    initial : jax.Array, shape (n_electrodes, ...)
        The electrodes' sums before these blocks.
    block_elements : int
        Elements of one block's workspace (``_e_step_chunk``).

    Returns
    -------
    sums : jax.Array, shape (n_electrodes, ...)
        ``initial`` with each filled block's ``compute`` added to its
        electrode's.
    """
    n_blocks = block_electrode.shape[0]
    _, sums = _filled_chunk_loop(
        lambda b: ((), compute(b)),
        lambda sums, value, b: sums.at[block_electrode[b]].add(value),
        n_blocks,
        n_filled,
        initial,
        _e_step_chunk(n_blocks, block_elements),
    )
    return cast(jax.Array, sums)


def _one_pass_scatter_fits(n_channels: int, n_components: int) -> bool:
    """Whether a full-support block's one-pass scatter needs no more memory than two passes.

    ``_support_block_scatter`` holds, per spike of an E-step block, in one
    pass its deviations from the pivot and their channel-pair products, and
    the two concatenated: about ``2 (C + C^2)`` floats for ``C`` channels;
    in two passes its marks, deviations and weighted deviations on each of
    the ``K`` components' supports: ``3 K C``. XLA's temporary memory for
    4,096-spike blocks on a CPU follows both (one pass 68 MiB and two passes
    192 MiB at 32 channels and 64 components, 9.1 and 2.3 GiB at 384 and 64,
    16.0 and 0.4 GiB at 512 and 8), so one pass is taken when
    ``2 (C + 1) <= 3 K``. The shapes are static: this adds no compile key.
    """
    return 2 * (n_channels + 1) <= 3 * n_components


def _scatter_splits(block: int, c_loc: int) -> int:
    """Chunks of an E-step block's spikes whose two-pass scatter products are summed after.

    ``_support_block_scatter`` holds each chunk's product, ``(splits, K,
    c_loc, c_loc)`` floats for ``K`` components on supports of ``c_loc``
    slots, beside the block's deviations from the components' means,
    ``(block, K, c_loc)``. It takes the largest power of two up to
    ``_SCATTER_SPLITS`` whose products fit in the deviations' size,
    ``splits * c_loc <= block``, or 1: long blocks keep the 8 chunks that
    keep an accelerator busy, and short blocks of wide supports, where the
    products would be most of the memory (XLA's temporary memory for the
    whole ``_electrode_e_step`` on a CPU at 64 components: 1,152 MiB with 8
    chunks against 225 MiB with 1 for 128 spikes of 512 channels), take
    fewer. ``block`` is a power of two, so every chunk has as many spikes.
    The shapes are static: this adds no compile key.
    """
    return power_of_two_below(min(_SCATTER_SPLITS, block // c_loc))


def _support_block_scatter(
    marks: jax.Array,
    gamma: jax.Array,
    block_electrode: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    mass: jax.Array,
    first: jax.Array,
    scatter: jax.Array,
    n_filled: jax.Array,
    *,
    all_full_support: bool,
) -> jax.Array:
    """Float64 scatter sums of a pass's electrodes for a mark M-step from sums.

    What ``_mark_moments_from_sums`` (on the host) and
    ``_device_m_step_batch`` (on the device) need beside the masses and the
    weighted mark sums (``_pass_e_step``'s): each component's weighted
    scatter on its own channels about the mean those sums give. Each block
    adds to its own electrode's sums, in block order. Call inside
    ``_float64_context()``.

    Components that span every channel take their scatter in one pass
    about the spikes' weighted mean, as the host M-step does
    (``_weighted_full_support_moments``), where that needs no more memory
    than two passes (``_one_pass_scatter_fits``: channels at most about 1.5
    times the components): one matrix product per block of the
    responsibilities with every spike's channel-pair products (each pair once), from which
    each component's scatter about its own mean is its second moment less
    its mass times the outer product of its mean's offset. The subtraction
    rounds each entry by about float64 epsilon times the component's
    weighted second moment about the spikes' weighted mean ``p``, that is
    ``eps (1 + |mu_k - p|^2 / sigma_k^2)`` times its scatter about its own
    mean ``mu_k`` (``sigma_k^2``: that scatter's trace over the component's
    mass), so a component whose spread is small next to its distance from
    ``p`` keeps fewer digits. Components on local supports would need every
    channel pair of every spike, and wider full-support electrodes more
    memory, so their scatter is taken in two passes, about each component's
    own mean on its support (no cancellation), with each block's spikes
    split into chunks whose products are summed after (``_scatter_splits``).

    Parameters
    ----------
    marks : jax.Array, shape (n_blocks, block, n_channels)
        float64 whitened marks of the E-step blocks.
    gamma : jax.Array, shape (n_blocks, block, n_components)
        float64 share-weighted responsibilities of each block's spikes; zero
        on padding rows.
    block_electrode : jax.Array, shape (n_blocks,)
        int32 electrode of each block.
    support_indices : jax.Array, shape (n_electrodes, n_components, c_loc)
        int32 channels of each component's support.
    support_mask : jax.Array, shape (n_electrodes, n_components, c_loc)
        Whether each support slot is a channel (False on padding).
    mass : jax.Array, shape (n_electrodes, n_components)
        float64 sums of the weighted responsibilities over each electrode's
        spikes in this pass (zero for the electrodes not in it).
    first : jax.Array, shape (n_electrodes, n_components, n_channels)
        float64 weighted sums of the marks over this pass's spikes, over
        all channels.
    scatter : jax.Array, shape (n_electrodes, n_components, c_loc, c_loc)
        The scatter sums the pass's are added to: zero for the electrodes
        whose spikes are all in this pass. For one split across passes
        (``_run_passes``) its earlier passes' scatter about their own
        means, which ``_pass_e_step`` merges with this pass's afterwards
        (``scatter`` returned here is then the sum of the two, each about
        its own means).
    n_filled : jax.Array, shape ()
        int32 number of leading blocks holding spikes; the sums skip the
        others past the last chunk holding spikes (``_filled_chunk_loop``),
        and those before it, being empty, add nothing.
    all_full_support : bool
        Whether every component spans every channel (a padding slot past
        the mixture's own channels included).

    Returns
    -------
    scatter : jax.Array, shape (n_electrodes, n_components, c_loc, c_loc)
        Weighted sums of the outer products of each component's deviations
        on its support from ``first / mass`` there; 0 on padding slots, and
        unchanged for electrodes without blocks.
    """
    dtype = jnp.float64
    highest = jax.lax.Precision.HIGHEST
    _, block, n_channels = marks.shape
    n_electrodes, n_components, c_loc = support_indices.shape
    tiny = jnp.asarray(1e-300, dtype)

    mask = support_mask.astype(dtype)

    if all_full_support and _one_pass_scatter_fits(n_channels, n_components):
        pivot = (
            jnp.sum(first, axis=1)
            / jnp.maximum(
                jnp.sum(mass, axis=1), jnp.asarray(_MIN_RESPONSIBILITY_MASS, dtype)
            )[:, None]
        )

        # Each channel pair once: the second moments are symmetric.
        row, column = np.triu_indices(n_channels)
        pair = np.zeros((n_channels, n_channels), dtype=np.int32)
        pair[row, column] = pair[column, row] = np.arange(len(row))

        def about_pivot(b: jax.Array) -> jax.Array:
            # Each spike's deviation from its electrode's pivot and the
            # products of its channel pairs, one matrix product for every
            # component (two, one per operand, took twice as long on an
            # A100).
            centered = marks[b] - pivot[block_electrode[b]][None, :]
            products = centered[:, row] * centered[:, column]
            return jnp.matmul(
                gamma[b].T,
                jnp.concatenate([centered, products], axis=1),
                precision=highest,
            )

        sums = _sum_over_filled_chunks(
            about_pivot,
            block_electrode,
            n_filled,
            jnp.zeros(
                (n_electrodes, n_components, n_channels + len(row)),
                dtype,
            ),
            # A block's workspace: its marks and responsibilities taken
            # from the pass's, and the deviations and their channel-pair
            # products, held twice: on their own and concatenated.
            block * (n_channels + n_components + 2 * (n_channels + len(row))),
        )
        # The mean's offset from the pivot, from the deviations' sums, as the
        # host: no cancellation of the marks' own scale.
        offset = sums[..., :n_channels] / jnp.maximum(mass, tiny)[..., None]
        about_means = sums[..., n_channels:][..., pair] - mass[..., None, None] * (
            offset[..., :, None] * offset[..., None, :]
        )
        # Zero for the electrodes without blocks, whose sums are zero.
        added: jax.Array = jax.vmap(
            jax.vmap(lambda values, channels: values[channels][:, channels])
        )(about_means, support_indices)
        return scatter + added * mask[..., :, None] * mask[..., None, :]

    # As the host: a component's mean on its support is its sum over its mass.
    means = (
        jnp.take_along_axis(first, support_indices, axis=2)
        / jnp.maximum(mass, tiny)[..., None]
    )
    splits = _scatter_splits(block, c_loc)

    def second_pass(b: jax.Array) -> jax.Array:
        # Deviations from each component's own mean: no cancellation.
        electrode = block_electrode[b]
        dev = (marks[b][:, support_indices[electrode]] - means[electrode][None]) * (
            mask[electrode][None]
        )
        weighted = gamma[b][:, :, None] * dev  # (block, K, c_loc)
        shape = (splits, block // splits, n_components, c_loc)
        # One float64 product per chunk and component, summed after: a
        # GPU runs the chunks' products in parallel, where one product over
        # the whole block per component kept it a quarter busy.
        return jnp.sum(
            jnp.einsum(
                "sbkc,sbkd->skcd",
                weighted.reshape(shape),
                dev.reshape(shape),
                precision=highest,
            ),
            axis=0,
        )

    return _sum_over_filled_chunks(
        second_pass,
        block_electrode,
        n_filled,
        scatter,
        # A block's marks on the supports, their deviations and the weighted
        # deviations, and the chunks' products.
        3 * block * n_components * c_loc + splits * n_components * c_loc**2,
    )


class _BatchStatistics(NamedTuple):
    """M-step statistics of a batch's electrodes from the device E-step, stacked.

    The E-step on an accelerator computes them without keeping the
    responsibilities (``_EMRun._device_statistics``), in float64. Its
    statistics end in zeros of electrodes past the batch's, to its
    signature's ``_EStepShape.n_electrodes`` (``_batch_e_step_inputs``).
    """

    # (n_electrodes, n_cells, n_components) share-weighted responsibilities
    # summed per position cell
    cell_counts: jax.Array
    mass: jax.Array  # (n_electrodes, n_components) summed over the spikes
    # (n_electrodes, n_components, n_channels) weighted mark sums and
    # (n_electrodes, n_components, local_width, local_width) scatter sums
    # (_pass_e_step, _support_block_scatter)
    first: jax.Array
    scatter: jax.Array


@jax.jit
def _zero_batch_statistics(
    log_rates: jax.Array, parameters: _BatchParameters
) -> _BatchStatistics:
    """Return a batch's zero statistics, before its first pass (call inside ``_float64_context()``).

    ``log_rates`` are ``_batch_log_rates``'s, ``parameters`` the batch's
    mixtures. One compiled call per batch shape, where ``jnp.zeros``
    outside a jit compiles a broadcast for each array.
    """
    n_electrodes, n_cells, n_components = log_rates.shape
    n_channels = parameters.noise_variance.shape[1]
    width = parameters.support_indices.shape[2]
    return _BatchStatistics(
        cell_counts=jnp.zeros((n_electrodes, n_cells, n_components), jnp.float64),
        mass=jnp.zeros((n_electrodes, n_components), jnp.float64),
        first=jnp.zeros((n_electrodes, n_components, n_channels), jnp.float64),
        scatter=jnp.zeros((n_electrodes, n_components, width, width), jnp.float64),
    )


@partial(jax.jit, static_argnames=("all_full_support",))
def _device_m_step_batch(
    statistics: _BatchStatistics,
    parameters: _BatchParameters,
    variance_floor: jax.Array,
    *,
    all_full_support: bool,
) -> tuple[_BatchParameters, jax.Array, jax.Array]:
    """Full-covariance mark M-step of a batch's electrodes, on the device.

    Call inside ``_float64_context()``. For Gaussian components with a basis
    column per support channel, either on local supports with measured noise
    (unit noise variance, which the M-step keeps) or spanning every channel
    (whose noise variance becomes 1, as on the host, and whose variance
    floor is ``mark_reg_covar`` without measured noise). From the float64
    sums ``_pass_e_step`` gives, it computes what the host's
    ``_mark_update`` of ``_mark_moments_from_sums`` does, to float64
    rounding: each component with responsibility mass takes its weighted
    mean on its support and the eigenvectors of its weighted covariance
    there (eigenvalues floored at its electrode's ``variance_floor``,
    columns by descending eigenvalue, zero on the support's padding slots
    and past its size, where the variances are 1, as on the host); a
    component without mass keeps its previous parameters. Each channel outside some support takes as background mean
    its marks' mean weighted by the mass of the components it is outside
    of. Columns whose floored eigenvalues tie may come in another order than
    on the host, which leaves the covariance unchanged.

    Parameters
    ----------
    statistics : _BatchStatistics
        The electrodes' float64 component masses and mark and scatter sums
        (the counts are not used), followed by any of electrodes past the
        batch's (``_batch_e_step_inputs``), which are not used either.
    parameters : _BatchParameters
        The current float64 mixtures.
    variance_floor : jax.Array, shape (n_electrodes,)
        float64 smallest covariance eigenvalue of each electrode.
    all_full_support : bool
        Whether the components span every channel of their electrodes.

    Returns
    -------
    parameters : _BatchParameters
    mass : jax.Array, shape (n_electrodes, n_components)
        The statistics' masses.
    orthonormal : jax.Array, shape (n_electrodes,)
        ``_orthonormal_bases`` of the new bases.
    """
    # The statistics of the batch's electrodes, without the copies past them
    # (``_batch_e_step_inputs``).
    statistics = jax.tree.map(
        lambda values: values[: variance_floor.shape[0]], statistics
    )
    mass, first, scatter = statistics.mass, statistics.first, statistics.scatter
    support = parameters.support_indices
    mask = parameters.support_mask
    n_channels = first.shape[-1]
    width = support.shape[-1]
    has_mass = mass > _MIN_RESPONSIBILITY_MASS
    safe_mass = jnp.where(has_mass, mass, 1.0)

    off_support = jax.vmap(_outside_support_mask, in_axes=(0, 0, None, None))(
        support, mask, n_channels, first.dtype
    )  # (n_electrodes, K, n_channels)
    silent_sum = jnp.sum(mass[..., None] * off_support, axis=1)
    has_silent = silent_sum > _MIN_RESPONSIBILITY_MASS
    background_mean = jnp.where(
        has_silent,
        jnp.sum(off_support * first, axis=1) / jnp.where(has_silent, silent_sum, 1.0),
        parameters.background_mean,
    )

    means = jnp.take_along_axis(first, support, axis=-1) / safe_mass[..., None]
    cov = scatter / safe_mass[..., None, None]  # ``eigh`` symmetrizes it
    # On the padding slots' diagonal (their rows and columns are zero), minus
    # one more than twice the largest absolute row sum ``R``: every
    # eigenvalue of the covariance (symmetric to rounding) is within ``R`` of
    # zero (Gershgorin), also where rounding made it indefinite (a one-pass
    # scatter far from its pivot), so they are below every one by more than
    # half the matrix's norm, far beyond ``eigh``'s rounding at any scale;
    # their eigenvectors are the padding slots' unit vectors and come last in
    # descending order.
    padding_shift = 1.0 + 2.0 * jnp.max(jnp.sum(jnp.abs(cov), axis=-1), axis=-1)
    identity = jnp.eye(width, dtype=cov.dtype)
    cov = cov - jnp.where(mask, 0.0, padding_shift[..., None])[..., None] * identity
    eigenvalues, eigenvectors = jnp.linalg.eigh(cov)  # ascending
    eigenvalues = eigenvalues[..., ::-1]
    eigenvectors = eigenvectors[..., ::-1]
    in_rank = jnp.arange(width) < jnp.sum(mask, axis=-1, keepdims=True)
    basis = jnp.where(mask[..., :, None] & in_rank[..., None, :], eigenvectors, 0.0)
    # Columns past a support's size have variance 1, as on the host, so
    # they add nothing to the log normalizer.
    basis_variances = jnp.where(
        in_rank, jnp.maximum(eigenvalues, variance_floor[:, None, None]), 1.0
    )
    keep = ~has_mass[..., None]
    updated = parameters._replace(
        means=jnp.where(keep | ~mask, parameters.means, means),
        basis=jnp.where(keep[..., None], parameters.basis, basis),
        basis_variances=jnp.where(keep, parameters.basis_variances, basis_variances),
        background_mean=background_mean,
        # Where the components span every channel the host sets the noise
        # variance to 1.
        noise_variance=(
            jnp.ones_like(parameters.noise_variance)
            if all_full_support
            else parameters.noise_variance
        ),
    )
    return updated, mass, _orthonormal_bases(updated.basis, mask)


class _MarkMoments(NamedTuple):
    """What the mark M-step takes from one electrode's spikes.

    From the spikes and their responsibilities on the host
    (``_mark_moments``), or from sums the E-step computed on the device
    (``_mark_moments_from_sums``); ``_mark_update`` turns them into the new
    mixture.
    """

    mass: np.ndarray  # (n_components,) float64 weighted responsibility mass
    background_mean: np.ndarray  # (n_channels,) the new silent-channel mean
    # (n_components, c_loc) the new local means; the previous ones of
    # components without mass
    means: np.ndarray
    # Per component, its symmetric sample covariance on its valid channels
    # about its new mean; None without mass
    covariances: list[np.ndarray | None]
    # (n_channels,) weighted squared residuals of the silent channels about
    # the new background mean; None unless the noise variance is updated
    # from them (local supports without a noise whitener)
    silent_residual: np.ndarray | None


def _off_support(mixture: ProbeMarkMixture) -> np.ndarray:
    """1 where a channel is outside a component's support, shape (n_components, n_channels)."""
    off_support = np.ones((mixture.n_components, mixture.n_channels), dtype=np.float64)
    component = np.nonzero(mixture.support_mask)[0]
    off_support[component, mixture.support_indices[mixture.support_mask]] = 0.0
    return off_support


def _mark_moments(
    marks_whitened: np.ndarray,
    weights: np.ndarray,
    responsibilities: np.ndarray,
    previous: ProbeMarkMixture,
) -> _MarkMoments:
    """Compute the mark M-step's statistics from the spikes and their responsibilities.

    Parameters
    ----------
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Noise-whitened marks.
    weights : np.ndarray, shape (n_spikes,)
        Spike weights.
    responsibilities : np.ndarray, shape (n_spikes, n_components)
        Mark responsibilities of the components.
    previous : ProbeMarkMixture
        The mixture the responsibilities were computed under.

    Returns
    -------
    moments : _MarkMoments
    """
    n_comp = previous.n_components
    all_full = previous.all_full_support
    tail_df = previous.tail_df

    gamma = weights[:, None] * responsibilities  # (N, K)
    comp_mass = np.sum(gamma, axis=0)  # (K,)

    if tail_df is not None:
        psi_old = previous.noise_variance
        inv_std_old = 1.0 / np.sqrt(psi_old)
        log_w_q, scales_q = _tail_scale_quadrature(tail_df)
        log_s_q = np.log(scales_q)

    # 1. Update silent-channel background mean (exact closed form) when C_loc < C.
    if all_full:
        bg_mean = previous.background_mean.copy()
        silent_weight_per_spike = np.empty((0, 0), dtype=np.float64)
        silent_scale_weight = np.empty((0, 0), dtype=np.float64)
    else:
        off_support = _off_support(previous)
        # Channel c of spike i is silent under the components that leave c off
        # their support. The background beta q(m) has no silent channels, so
        # its share of the spike (1 - sum_k responsibilities) is left out.
        silent_weight_per_spike = gamma @ off_support  # (N, C)
        if tail_df is not None:
            # Exact E[s | y_{ic}] for the 1-D 5-point Gamma scale mixture on off-support channels.
            bg_z2 = ((marks_whitened - previous.background_mean[None, :]) ** 2) / (
                psi_old[None, :]
            )
            v_bg = _gsm_expected_scale(bg_z2, 1.0, log_w_q, log_s_q, scales_q)
            silent_scale_weight = silent_weight_per_spike * v_bg
        else:
            silent_scale_weight = silent_weight_per_spike
        silent_sum = np.sum(silent_scale_weight, axis=0)
        has_silent = silent_sum > _MIN_RESPONSIBILITY_MASS
        bg_mean = np.where(
            has_silent,
            np.sum(silent_scale_weight * marks_whitened, axis=0)
            / np.where(has_silent, silent_sum, 1.0),
            previous.background_mean,
        )

    # 2. Update local component means and sample covariances C_k on S_k.
    if tail_df is not None:
        inv_bvar_old = 1.0 / previous.basis_variances
    elif all_full:
        full_means, full_covs = _weighted_full_support_moments(
            marks_whitened, gamma, comp_mass
        )
    means = previous.means.copy()
    sample_covs: list[np.ndarray | None] = []
    for k in range(n_comp):
        mask_k = previous.support_mask[k]
        ch_k = previous.support_indices[k, mask_k]
        n_k = float(comp_mass[k])
        if n_k <= _MIN_RESPONSIBILITY_MASS:
            sample_covs.append(None)
            continue
        g_k = gamma[:, k]
        if tail_df is not None:
            # Exact E[s | y_{i, S_k}, k] on active spikes (skipping numerically zero gamma).
            active = g_k > (1e-25 * n_k)
            if not np.any(active):
                sample_covs.append(None)
                continue
            g_act = g_k[active]
            y_act = marks_whitened[active][:, ch_k]
            delta_old = (y_act - previous.means[k, mask_k][None, :]) * inv_std_old[
                None, ch_k
            ]
            q_old = previous.basis[k, mask_k, :]
            proj_old = delta_old @ q_old
            resid_old = delta_old - proj_old @ q_old.T
            d2_k = np.sum(resid_old * resid_old, axis=1) + np.sum(
                (proj_old * proj_old) * inv_bvar_old[k][None, :], axis=1
            )
            u_k = _gsm_expected_scale(
                d2_k, float(len(ch_k)), log_w_q, log_s_q, scales_q
            )
            g_eff = g_act * u_k
            eff_sum = float(np.sum(g_eff))
            if eff_sum <= _MIN_RESPONSIBILITY_MASS:
                sample_covs.append(None)
                continue
            mu_k = (g_eff @ y_act) / eff_sum
            means[k, mask_k] = mu_k
            diff = y_act - mu_k[None, :]
            # Exact scale-mixture Gaussian MLE divides by unweighted mass n_k.
            cov_k = (diff * g_eff[:, None]).T @ diff / n_k
        elif all_full:
            means[k, mask_k] = full_means[k, ch_k]
            cov_k = full_covs[k][np.ix_(ch_k, ch_k)]
        else:
            y_k = marks_whitened[:, ch_k]
            mu_k = (g_k @ y_k) / n_k
            means[k, mask_k] = mu_k
            diff = y_k - mu_k[None, :]
            cov_k = (diff * g_k[:, None]).T @ diff / n_k
        sample_covs.append(0.5 * (cov_k + cov_k.T))

    silent_residual = None
    if previous.noise_whitener is None and not all_full:
        silent_residual = np.sum(
            silent_scale_weight * (marks_whitened - bg_mean[None, :]) ** 2,
            axis=0,
        )
    return _MarkMoments(comp_mass, bg_mean, means, sample_covs, silent_residual)


def _mark_moments_from_sums(
    previous: ProbeMarkMixture,
    mass: np.ndarray,
    first: np.ndarray,
    scatter: np.ndarray,
) -> _MarkMoments:
    """Assemble the mark M-step's statistics from the E-step's device sums.

    For Gaussian components (no heavy tails) whose noise variance the M-step
    does not update from the silent channels' residuals (on local supports,
    only with a noise whitener); equal to ``_mark_moments`` of the same
    responsibilities up to float64 rounding.

    Parameters
    ----------
    previous : ProbeMarkMixture
        The mixture the responsibilities were computed under.
    mass : np.ndarray, shape (n_padded_components,)
        float64 share-weighted responsibility mass of each component.
    first : np.ndarray, shape (n_padded_components, n_padded_channels)
        float64 share-weighted sums of the marks, over all channels.
    scatter : np.ndarray, shape (n_padded_components, padded_width, padded_width)
        As ``_support_block_scatter`` returns it, its support slots past the
        mixture's own padding (``_batch_widths``).

    Returns
    -------
    moments : _MarkMoments
    """
    n_comp = previous.n_components
    width = previous.local_width
    comp_mass = np.asarray(mass[:n_comp], dtype=np.float64)
    first = np.asarray(first[:n_comp, : previous.n_channels], dtype=np.float64)
    scatter = scatter[:n_comp, :width, :width]
    if previous.all_full_support:
        bg_mean = previous.background_mean.copy()
    else:
        # A channel's silent weight is the mass of the components that leave
        # it off their support, and its weighted mark sum theirs.
        off_support = _off_support(previous)
        silent_sum = comp_mass @ off_support
        has_silent = silent_sum > _MIN_RESPONSIBILITY_MASS
        bg_mean = np.where(
            has_silent,
            np.sum(off_support * first, axis=0) / np.where(has_silent, silent_sum, 1.0),
            previous.background_mean,
        )
    means = previous.means.copy()
    sample_covs: list[np.ndarray | None] = []
    every_slot = np.all(previous.support_mask, axis=1)
    for k in range(n_comp):
        mask_k = previous.support_mask[k]
        ch_k = previous.support_indices[k, mask_k]
        n_k = float(comp_mass[k])
        if n_k <= _MIN_RESPONSIBILITY_MASS:
            sample_covs.append(None)
            continue
        means[k, mask_k] = first[k, ch_k] / n_k
        scatter_k = scatter[k] if every_slot[k] else scatter[k][np.ix_(mask_k, mask_k)]
        cov_k = scatter_k / n_k
        sample_covs.append(0.5 * (cov_k + cov_k.T))
    return _MarkMoments(comp_mass, bg_mean, means, sample_covs, None)


def _mark_update(
    previous: ProbeMarkMixture,
    moments: _MarkMoments,
    *,
    covariance_rank: int | None,
    mark_reg_covar: float,
) -> ProbeMarkMixture:
    """Return the mark M-step's new mixture from its statistics.

    The weights from the masses, and the factors (and, without a noise
    whitener, the shared noise variance) from the sample covariances, as
    ``_mark_m_step`` describes.
    """
    n_comp = previous.n_components
    n_ch = previous.n_channels
    all_full = previous.all_full_support
    tail_df = previous.tail_df
    is_unconstrained_full = all_full and (
        covariance_rank is None or covariance_rank >= n_ch
    )
    comp_mass = moments.mass
    total_mass = max(float(np.sum(comp_mass)), _MIN_RESPONSIBILITY_MASS)
    new_weights = np.maximum(comp_mass, 1e-12)
    new_weights = new_weights / np.sum(new_weights)
    psi_old = previous.noise_variance
    bg_mean = moments.background_mean
    means = moments.means
    sample_covs = moments.covariances

    # 3. Unconstrained full-covariance case (all channels, full rank).
    effective_reg = 1.0 if previous.noise_whitener is not None else mark_reg_covar
    if is_unconstrained_full:
        noise_var = np.ones(n_ch, dtype=np.float64)
        # A component without a covariance keeps its previous factors.
        basis = np.array(previous.basis, dtype=np.float64)
        basis_var = np.array(previous.basis_variances, dtype=np.float64)
        _factor_local_covariances(
            basis,
            basis_var,
            previous.support_indices,
            previous.support_mask,
            sample_covs,
            noise_var,
            covariance_rank=None,
            full_rank_floor=effective_reg,
        )
        return ProbeMarkMixture(
            weights=new_weights,
            means=means,
            basis=basis,
            basis_variances=basis_var,
            support_indices=previous.support_indices,
            support_mask=previous.support_mask,
            noise_variance=noise_var,
            background_mean=bg_mean,
            noise_whitener=previous.noise_whitener,
            log_det_whitener=previous.log_det_whitener,
            contact_positions=previous.contact_positions,
            component_peak_channels=previous.component_peak_channels,
            tail_df=tail_df,
        )

    # 4. Factor-analysis / local-support ECM step.
    # Step 4a: Tipping-Bishop update at old Psi (guarantees exact FA-EM residual).
    full_floor = effective_reg if covariance_rank is None else None
    # A component without a covariance keeps its previous factors; the
    # others' padding slots are zero in the previous basis too.
    basis = np.array(previous.basis, dtype=np.float64)
    basis_var = np.array(previous.basis_variances, dtype=np.float64)
    _factor_local_covariances(
        basis,
        basis_var,
        previous.support_indices,
        previous.support_mask,
        sample_covs,
        psi_old,
        covariance_rank=covariance_rank,
        full_rank_floor=full_floor,
    )

    # Step 4b: Constrained FA-EM update for shared diagonal Psi >= mark_reg_covar
    # when noise_whitener is None (and covariance_rank is finite, or C_loc < C).
    if previous.noise_whitener is None:
        residual_ss = np.zeros(n_ch, dtype=np.float64)
        if moments.silent_residual is not None:
            residual_ss += moments.silent_residual
        for k in range(n_comp):
            mask_k = previous.support_mask[k]
            ch_k = previous.support_indices[k, mask_k]
            cov_k = sample_covs[k]
            n_k = float(comp_mass[k])
            if cov_k is None or n_k <= _MIN_RESPONSIBILITY_MASS:
                continue
            if full_floor is not None:
                # Local full-rank components have arbitrary covariance on S_k;
                # only silent channels outside S_k inform Psi.
                residual_ss[ch_k] += n_k * psi_old[ch_k]
                continue
            q_k = basis[k, mask_k, :]
            lam_k = basis_var[k, :]
            psi_k = psi_old[ch_k]
            # Exact FA-EM expected squared residual at the Tipping-Bishop optimum:
            # e_j = psi_j * ((C_std)_jj - sum_a (lam_a - 1) Q_{j, a}^2) >= 0.
            c_std_diag = np.diag(cov_k) / psi_k
            explained = np.sum((lam_k - 1.0)[None, :] * (q_k * q_k), axis=1)
            e_k = psi_k * np.maximum(0.0, c_std_diag - explained)
            residual_ss[ch_k] += n_k * e_k

        psi_new = np.maximum(residual_ss / total_mass, mark_reg_covar)

        # Step 4c: Re-project factors via Tipping-Bishop at Psi_new (monotone).
        _factor_local_covariances(
            basis,
            basis_var,
            previous.support_indices,
            previous.support_mask,
            sample_covs,
            psi_new,
            covariance_rank=covariance_rank,
            full_rank_floor=full_floor,
        )
    else:
        psi_new = psi_old

    return ProbeMarkMixture(
        weights=new_weights,
        means=means,
        basis=basis,
        basis_variances=basis_var,
        support_indices=previous.support_indices,
        support_mask=previous.support_mask,
        noise_variance=psi_new,
        background_mean=bg_mean,
        noise_whitener=previous.noise_whitener,
        log_det_whitener=previous.log_det_whitener,
        contact_positions=previous.contact_positions,
        component_peak_channels=previous.component_peak_channels,
        tail_df=tail_df,
    )


def _mark_m_step(
    marks_whitened: np.ndarray,
    weights: np.ndarray,
    responsibilities: np.ndarray,
    previous: ProbeMarkMixture,
    *,
    covariance_rank: int | None,
    mark_reg_covar: float,
) -> ProbeMarkMixture:
    """Exact monotone ECM mark M-step for fixed local supports ``S_k``.

    Updates silent ``background_mean``, local means ``mu_{k, S_k}``, shared
    diagonal noise ``Psi`` (when ``noise_whitener`` is None, via exact
    constrained FA-EM), and orthonormal basis factors ``(Q_k, lam_k)`` via
    Tipping-Bishop eigendecomposition (or full covariance when unconstrained).
    """
    return _mark_update(
        previous,
        _mark_moments(marks_whitened, weights, responsibilities, previous),
        covariance_rank=covariance_rank,
        mark_reg_covar=mark_reg_covar,
    )


class _ElectrodeEvents(NamedTuple):
    """Positive-weight encoding spikes for one electrode."""

    left: np.ndarray
    right: np.ndarray
    left_share: np.ndarray
    right_share: np.ndarray
    total_weight: np.ndarray


def _collect_electrode_events(
    support: EncodingSupport,
    weights: np.ndarray,
    support_position: np.ndarray,
    electrode_times: np.ndarray,
    electrode_marks: np.ndarray,
    *,
    allowed_samples: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Extract positive-weight encoding spikes and their bracketing shares.

    When ``allowed_samples`` is supplied (for inner validation folds), each
    spike is first assigned to a single owning tracking sample (the endpoint
    with the larger full-data share, left on ties) and kept only when that
    owner lies in ``allowed_samples``. Any cross-boundary minor share on the
    non-allowed side is folded onto the owning endpoint so total spike weight
    is preserved and no spike can enter both training and validation.
    """
    spike_index, left, right, fraction = support.event_basis(electrode_times)
    validate_finite(electrode_marks[spike_index], "spike_waveform_features")
    left_share = (1.0 - fraction) * weights[left]
    right_share = fraction * weights[right]
    spike_weight = left_share + right_share
    positive = spike_weight > 0.0
    if not np.any(positive):
        return None
    sp_idx = spike_index[positive]
    l_orig = left[positive]
    r_orig = right[positive]
    l_sh = left_share[positive]
    r_sh = right_share[positive]
    owner_orig = np.where(
        (r_sh <= 0.0) | ((l_sh >= r_sh) & (l_sh > 0.0)), l_orig, r_orig
    )

    if allowed_samples is not None:
        owned = allowed_samples[owner_orig]
        if not np.any(owned):
            return None
        sp_idx = sp_idx[owned]
        l_orig = l_orig[owned]
        r_orig = r_orig[owned]
        l_sh = l_sh[owned]
        r_sh = r_sh[owned]
        l_in = allowed_samples[l_orig]
        r_in = allowed_samples[r_orig]
        total_sh = l_sh + r_sh
        l_sh = np.where(l_in & r_in, l_sh, np.where(l_in, total_sh, 0.0))
        r_sh = np.where(l_in & r_in, r_sh, np.where(r_in, total_sh, 0.0))

    return (
        electrode_marks[sp_idx],
        support_position[l_orig],
        support_position[r_orig],
        l_sh,
        r_sh,
    )


def _soft_counts_and_mass(
    events: _ElectrodeEvents,
    responsibilities: tuple[np.ndarray, np.ndarray],
    sample_cells: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum an electrode's responsibility-weighted spike shares per position cell and overall.

    Parameters
    ----------
    events : _ElectrodeEvents
        The electrode's spikes: each one's share at its left and at its
        right bracketing sample.
    responsibilities : tuple of 2 np.ndarray, each shape (n_spikes, n_components)
        The spikes' responsibilities at their left and right samples.
    sample_cells : np.ndarray, shape (n_support_samples,)
        Position cell of each sample.
    n_cells : int
        Number of position cells.

    Returns
    -------
    cell_counts : np.ndarray, shape (n_cells, n_components)
        float64 sums over the spikes' samples in each cell.
    mass : np.ndarray, shape (n_components,)
        float64 sums over all the spikes.
    """
    n_components = responsibilities[0].shape[1]
    counts = np.zeros((n_cells, n_components), dtype=np.float64)
    mass = np.zeros(n_components, dtype=np.float64)
    for sample, share, resp in (
        (events.left, events.left_share, responsibilities[0]),
        (events.right, events.right_share, responsibilities[1]),
    ):
        # One float64 copy for both products: each would otherwise make its
        # own of float32 responsibilities.
        resp = np.asarray(resp, dtype=np.float64)
        mass += share @ resp
        inside = (sample >= 0) & (share > 0.0)
        if not np.any(inside):
            continue
        # Sparse (n_cells, n_spikes) share matrix: one product sums every
        # component's responsibility-weighted shares per cell.
        spread = scipy.sparse.csr_matrix(
            (share[inside], (sample_cells[sample[inside]], np.flatnonzero(inside))),
            shape=(n_cells, len(sample)),
        )
        counts += spread @ resp
    return counts, mass


def _contiguous_exposure_blocks(
    exposure_weights: np.ndarray, n_blocks: int
) -> list[np.ndarray]:
    """Split positive-exposure samples into ``n_blocks`` contiguous equal-exposure masks.

    A sample belongs to the block that holds the midpoint of its exposure,
    so equal exposures give block sizes within one sample of each other.
    Every block gets at least one sample: where one sample's exposure spans
    several blocks' shares, the blocks after it take the next samples.

    Parameters
    ----------
    exposure_weights : np.ndarray, shape (n_samples,)
        Exposure of each sample; samples without exposure are in no block.
    n_blocks : int
        Number of blocks.

    Returns
    -------
    masks : list of np.ndarray, each shape (n_samples,)
        One boolean mask per block, in sample order; empty with fewer than
        two blocks or fewer exposed samples than blocks.
    """
    positive_idx = np.flatnonzero(exposure_weights > 0.0)
    n_positive = positive_idx.size
    if n_positive < n_blocks or n_blocks < 2:
        return []
    exposure = exposure_weights[positive_idx]
    cum = np.cumsum(exposure)
    midpoint = cum - 0.5 * exposure
    block_id = np.minimum(
        np.floor(midpoint / cum[-1] * n_blocks).astype(int), n_blocks - 1
    )
    # No block is skipped (a block's first sample follows the previous
    # block's), and the last blocks keep a sample each.
    order = np.arange(n_positive)
    block_id = np.minimum(order + np.minimum.accumulate(block_id - order), order)
    block_id = np.maximum(block_id, n_blocks - n_positive + order)
    masks: list[np.ndarray] = []
    for b in range(n_blocks):
        mask = np.zeros(len(exposure_weights), dtype=bool)
        mask[positive_idx[block_id == b]] = True
        masks.append(mask)
    return masks


def _local_covariances(mixture: ProbeMarkMixture) -> np.ndarray:
    """Each component's covariance on its padded local support, whitened units.

    Returns
    -------
    covariances : np.ndarray, shape (n_components, c_loc, c_loc)
        ``Psi^{1/2} ((I - Q Q^T) + Q diag(lam) Q^T) Psi^{1/2}`` on the valid
        channels and the identity on padded slots.
    """
    basis = mixture.basis  # (K, c_loc, R); 0 on padded rows
    standardized = np.einsum(
        "kcr,kr,kdr->kcd", basis, mixture.basis_variances - 1.0, basis
    ) + np.eye(mixture.local_width)
    scale = np.where(
        mixture.support_mask,
        np.sqrt(mixture.noise_variance[mixture.support_indices]),
        1.0,
    )
    return cast(np.ndarray, scale[:, :, None] * standardized * scale[:, None, :])


def _mixture_vector_size(mixture: ProbeMarkMixture) -> int:
    k, c_loc, c = mixture.n_components, mixture.local_width, mixture.n_channels
    return k + k * c_loc + k * c_loc * (c_loc + 1) // 2 + 2 * c


def _mixture_to_vector(mixture: ProbeMarkMixture) -> np.ndarray:
    """Unconstrained coordinates of a mixture's fitted parameters.

    Log weights, means, the log-Cholesky factor (log diagonal, strict lower
    triangle) of each local covariance, log residual variances and the
    silent-channel means.
    """
    chol = np.linalg.cholesky(_local_covariances(mixture))
    rows, cols = np.tril_indices(mixture.local_width)
    lower = chol[:, rows, cols]
    on_diagonal = rows == cols
    lower[:, on_diagonal] = np.log(lower[:, on_diagonal])
    return np.concatenate(
        [
            np.log(mixture.weights),
            mixture.means.ravel(),
            lower.ravel(),
            np.log(mixture.noise_variance),
            mixture.background_mean,
        ]
    )


def _vector_to_mixture(
    vector: np.ndarray,
    template: ProbeMarkMixture,
    *,
    covariance_rank: int | None,
    mark_reg_covar: float,
) -> ProbeMarkMixture:
    """Inverse of ``_mixture_to_vector``, projected onto the model's constraints.

    The weights are renormalized, the residual variances floored at
    ``mark_reg_covar`` (without a noise whitener) and each covariance
    re-factored by ``_factor_local_covariances`` with the mark M-step's
    floor and rank, so any vector maps to a valid mixture.
    """
    k, c_loc, c = template.n_components, template.local_width, template.n_channels
    n_tri = c_loc * (c_loc + 1) // 2
    parts = np.split(
        vector, np.cumsum([k, k * c_loc, k * n_tri, c])
    )  # log weights, means, Cholesky, log psi, background mean
    log_weights = parts[0] - np.max(parts[0])
    weights = np.exp(log_weights) / np.sum(np.exp(log_weights))
    is_unconstrained_full = template.all_full_support and (
        covariance_rank is None or covariance_rank >= c
    )
    effective_reg = 1.0 if template.noise_whitener is not None else mark_reg_covar
    if is_unconstrained_full:
        # The mark M-step fixes Psi = I here (the floor sits on the covariance).
        noise_variance = np.ones(c)
    elif template.noise_whitener is None:
        noise_variance = np.maximum(np.exp(parts[3]), mark_reg_covar)
    else:
        noise_variance = np.exp(parts[3])
    rows, cols = np.tril_indices(c_loc)
    lower = parts[2].reshape(k, n_tri).copy()
    on_diagonal = rows == cols
    lower[:, on_diagonal] = np.exp(lower[:, on_diagonal])
    chol = np.zeros((k, c_loc, c_loc))
    chol[:, rows, cols] = lower
    covariances = chol @ np.swapaxes(chol, 1, 2)
    floor = effective_reg if is_unconstrained_full or covariance_rank is None else None
    basis = np.zeros_like(template.basis)
    basis_variances = np.ones_like(template.basis_variances)
    every_slot = np.all(template.support_mask, axis=1)
    _factor_local_covariances(
        basis,
        basis_variances,
        template.support_indices,
        template.support_mask,
        [
            cov if whole else cov[np.ix_(mask, mask)]
            for cov, mask, whole in zip(
                covariances, template.support_mask, every_slot, strict=True
            )
        ],
        noise_variance,
        covariance_rank=covariance_rank,
        full_rank_floor=floor,
    )
    return dataclasses.replace(
        template,
        weights=weights,
        means=parts[1].reshape(k, c_loc),
        basis=basis,
        basis_variances=basis_variances,
        noise_variance=noise_variance,
        background_mean=parts[4],
    )


class _CountLayout(NamedTuple):
    """Where each E-step block's rows add to the position-cell counts, on the device.

    A block's entries are its rows' left sides followed by their right
    sides, ordered by position cell (stably), so each cell's entries form
    one run; entries outside the support, and padding, are in a run of the
    spare cell ``n_cells``. Each entry writes one row of the counts: a real
    cell's run sum from the entry that ends the run, every other entry to a
    spare row of its own, so a block's rows are distinct.
    """

    # (n_blocks, 2 block) int32 entry at each sorted position: row r's left
    # side is r, its right side block + r
    order: jax.Array
    # (n_blocks, 2 block) float64 share of each sorted entry; 0 outside the support
    weight: jax.Array
    # (n_blocks, 2 block) bool whether a sorted entry starts its cell's run
    run_start: jax.Array
    # (n_blocks, 2 block) int32 counts row a sorted entry writes: the real
    # cell whose run it ends, else n_cells plus its sorted position
    run_cell: jax.Array
    share_left: jax.Array  # (n_blocks, block) float64 left share
    share_right: jax.Array
    # (n_blocks, block, n_channels) float64 whitened marks the mark M-step's
    # float64 sums are taken of
    marks: jax.Array


def _side_cells(
    sample: np.ndarray,
    share: np.ndarray,
    sample_cells: np.ndarray,
    n_cells: int,
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Each spike side's position cell and share, where it counts in a cell.

    As ``_soft_counts_and_mass``: a side counts in a cell where its sample is
    in the support and it has a share.

    Parameters
    ----------
    sample : np.ndarray of int, shape (n_spikes,)
        The side's support sample of each spike; negative where it has none.
    share : np.ndarray, shape (n_spikes,)
        The spikes' shares at that side.
    sample_cells : np.ndarray, shape (n_samples,)
        Position cell of each support sample.
    n_cells : int
        Number of position cells.
    n_rows : int
        Rows to pad to, at least ``n_spikes``.

    Returns
    -------
    cells : np.ndarray of int, shape (n_rows,)
        Each side's cell; ``n_cells`` where it counts in none and on padding.
    shares : np.ndarray, shape (n_rows,)
        Each side's share where it counts in a cell, else 0.
    """
    inside = (sample >= 0) & (share > 0.0) & (sample_cells.size > 0)
    cells = np.where(
        inside,
        sample_cells[np.maximum(sample, 0)] if sample_cells.size else 0,
        n_cells,
    )
    return (
        np.concatenate([cells, np.full(n_rows - len(cells), n_cells)]),
        pad_rows(np.where(inside, share, 0.0), n_rows),
    )


def _count_blocks(
    events: _ElectrodeEvents,
    sample_cells: np.ndarray,
    n_cells: int,
    n_blocks: int,
    block: int,
) -> dict[str, np.ndarray]:
    """One electrode's ``_CountLayout`` fields but the marks, on the host, in ``n_blocks`` blocks."""
    n_rows = n_blocks * block
    cells_l, weight_l = (
        values.reshape(n_blocks, block)
        for values in _side_cells(
            events.left, events.left_share, sample_cells, n_cells, n_rows
        )
    )
    cells_r, weight_r = (
        values.reshape(n_blocks, block)
        for values in _side_cells(
            events.right, events.right_share, sample_cells, n_cells, n_rows
        )
    )
    cells = np.concatenate([cells_l, cells_r], axis=1)
    order = np.argsort(cells, axis=1, kind="stable")
    sorted_cells = np.take_along_axis(cells, order, axis=1)
    run_start = np.ones(cells.shape, dtype=bool)
    run_start[:, 1:] = sorted_cells[:, 1:] != sorted_cells[:, :-1]
    run_end = np.ones(cells.shape, dtype=bool)
    run_end[:, :-1] = run_start[:, 1:]

    def rows(values: np.ndarray) -> np.ndarray:
        return pad_rows(np.asarray(values, dtype=np.float64), n_rows).reshape(
            n_blocks, block, *np.shape(values)[1:]
        )

    return {
        "order": order.astype(np.int32),
        "weight": np.take_along_axis(
            np.concatenate([weight_l, weight_r], axis=1), order, axis=1
        ),
        "run_start": run_start,
        "run_cell": np.where(
            run_end & (sorted_cells < n_cells),
            sorted_cells,
            n_cells + np.arange(cells.shape[1]),
        ).astype(np.int32),
        "share_left": rows(events.left_share),
        "share_right": rows(events.right_share),
    }


def _count_layout(
    electrodes: Sequence[tuple[_ElectrodeEvents, np.ndarray]],
    sample_cells: np.ndarray,
    n_cells: int,
    block: int,
    n_blocks: int,
    n_channels: int,
) -> _CountLayout:
    """Lay out a pass's electrodes for their position-cell counts (call inside ``_float64_context()``).

    Its blocks are ``_spike_batch``'s with ``block`` rows and ``n_blocks``
    blocks: each electrode's spikes fill whole blocks, in electrode order,
    and empty blocks follow.

    Parameters
    ----------
    electrodes : sequence of tuple
        The pass's electrodes, in order: each one's EM spikes
        (``_ElectrodeEvents``) and their whitened marks, (n_spikes,
        n_own_channels).
    sample_cells : np.ndarray, shape (n_samples,)
        Position cell of each support sample.
    n_cells : int
        Number of position cells.
    block, n_blocks : int
        Rows per block and blocks of the pass, at least the electrodes' own.
    n_channels : int
        Channels of the batch: an electrode with fewer ends in zero
        channels.

    Returns
    -------
    layout : _CountLayout
    """
    own_blocks = [-(-len(marks) // block) for _, marks in electrodes]
    # The last electrode's blocks run on through the empty ones.
    own_blocks[-1] += n_blocks - sum(own_blocks)
    parts = [
        _count_blocks(events, sample_cells, n_cells, count, block)
        for (events, _), count in zip(electrodes, own_blocks, strict=True)
    ]
    # The marks, the largest field, written once into the pass's array.
    marks = np.zeros((n_blocks * block, n_channels))
    start = 0
    for (_, values), count in zip(electrodes, own_blocks, strict=True):
        marks[start : start + len(values), : values.shape[1]] = values
        start += count * block
    dtypes = {
        "order": jnp.int32,
        "weight": jnp.float64,
        "run_start": bool,
        "run_cell": jnp.int32,
        "share_left": jnp.float64,
        "share_right": jnp.float64,
    }
    return _CountLayout(
        **{
            name: jnp.asarray(
                np.concatenate([part[name] for part in parts]), dtype=dtype
            )
            for name, dtype in dtypes.items()
        },
        marks=jnp.asarray(marks.reshape(n_blocks, block, n_channels)),
    )


def _block_counts(
    resp_left: jax.Array, resp_right: jax.Array, layout: _CountLayout, index: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One E-step block's float64 position-cell sums and masses, for ``_add_counts``.

    The sums of ``_soft_counts_and_mass``, in float64 as on the host: within
    the block each cell's entries are summed by a segmented scan over the
    layout's runs.

    Parameters
    ----------
    resp_left, resp_right : jax.Array, shape (block, n_components)
        float32 responsibilities of the block's rows, padded rows included.
    layout : _CountLayout
        The pass's count layout.
    index : jax.Array, shape ()
        The block.

    Returns
    -------
    run_sums : jax.Array, shape (2 block, n_components)
        Each sorted entry's sum over its cell's run up to it.
    mass_left, mass_right : jax.Array, shape (n_components,)
        The left and right sides' share-weighted responsibilities summed
        over the block's rows.
    """
    highest = jax.lax.Precision.HIGHEST
    resp_left = resp_left.astype(jnp.float64)
    resp_right = resp_right.astype(jnp.float64)
    entries = (
        jnp.concatenate([resp_left, resp_right])[layout.order[index]]
        * layout.weight[index][:, None]
    )

    def add_within_runs(
        first: tuple[jax.Array, jax.Array], second: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        (first_sum, first_starts), (second_sum, second_starts) = first, second
        return (
            jnp.where(second_starts[..., None], second_sum, first_sum + second_sum),
            first_starts | second_starts,
        )

    # A work-efficient scan, not deterministic_row_sum's Hillis-Steele loop,
    # whose work grows as n log n over these (2 block, n_components) entries.
    run_sums, _ = jax.lax.associative_scan(
        add_within_runs, (entries, layout.run_start[index])
    )
    return (
        run_sums,
        jnp.matmul(layout.share_left[index], resp_left, precision=highest),
        jnp.matmul(layout.share_right[index], resp_right, precision=highest),
    )


def _add_counts(
    sums: tuple[jax.Array, jax.Array],
    block_counts: tuple[jax.Array, jax.Array, jax.Array],
    layout: _CountLayout,
    index: jax.Array,
    electrode: jax.Array | int,
) -> tuple[jax.Array, jax.Array]:
    """Add one block's ``_block_counts`` to its electrode's counts and masses.

    Blocks are added in order, instead of atomically, so the result does
    not vary from run to run.

    Parameters
    ----------
    sums : tuple of jax.Array
        ``(cell_counts, mass)`` so far: float64 counts, shape
        (n_electrodes * n_cells + 2 block, n_components), each electrode's
        n_cells rows in electrode order and the rows past them spares, and
        masses, shape (n_electrodes, n_components).
    block_counts : tuple of jax.Array
        The block's ``_block_counts``.
    layout : _CountLayout
        The pass's count layout.
    index : jax.Array, shape ()
        The block.
    electrode : jax.Array or int, shape ()
        The block's electrode.

    Returns
    -------
    sums : tuple of jax.Array
        ``(cell_counts, mass)`` with the block added.
    """
    counts, mass = sums
    run_sums, mass_left, mass_right = block_counts
    n_electrodes = mass.shape[0]
    n_cells = (counts.shape[0] - layout.run_cell.shape[1]) // n_electrodes
    # Each real cell ends one run; the other entries write to spare rows of
    # their own: on a GPU a scatter that repeats a row is far slower.
    cells = layout.run_cell[index]
    rows = jnp.where(
        cells < n_cells,
        electrode * n_cells + cells,
        (n_electrodes - 1) * n_cells + cells,
    )
    counts = counts.at[rows].set(counts[rows] + run_sums, unique_indices=True)
    mass = mass.at[electrode].set(mass[electrode] + mass_left + mass_right)
    return counts, mass


@jax.jit
def _electrode_inputs(
    parameters: _BatchParameters,
    cell_rates: jax.Array,
    columns: jax.Array,
) -> tuple[tuple[_BatchParameters, ...], tuple[jax.Array, ...]]:
    """Split a batch's mixtures and log rates into ``_electrode_e_step``'s inputs.

    Parameters
    ----------
    parameters : _BatchParameters
        float64 mixtures of the batch's electrodes.
    cell_rates : jax.Array, shape (n_cells, n_rate_maps)
        float32 rate of every rate map in each position cell.
    columns : jax.Array, shape (n_electrodes, n_components)
        Rate map of each electrode's components.

    Returns
    -------
    parameters : tuple of _BatchParameters
        Each electrode's mixture, a one-electrode batch.
    log_rates : tuple of jax.Array, shape (n_cells, n_components)
        Each electrode's float32 log rates.
    """
    n_electrodes = columns.shape[0]
    return (
        tuple(
            jax.tree.map(lambda values, e=e: values[e : e + 1], parameters)
            for e in range(n_electrodes)
        ),
        tuple(jnp.log(cell_rates[:, columns[e]]) for e in range(n_electrodes)),
    )


@partial(jax.jit, static_argnames=("all_full_support", "full_rank", "tail_df"))
def _electrode_e_step(
    spikes: _SpikeBatch,
    parameters: _BatchParameters,
    log_rates: jax.Array,
    *,
    all_full_support: bool,
    full_rank: bool,
    tail_df: float | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Exact split-position E-step of one electrode, with its responsibilities.

    Scores the electrode's blocks (``_score_block``), skipping the empty
    ones (``_filled_block_loop``). The inputs are the electrode's own
    (``_electrode_inputs``), so electrodes of one shape and density form
    share the call whatever their batch.

    Parameters
    ----------
    spikes : _SpikeBatch
        The electrode's spikes, a one-electrode batch.
    parameters : _BatchParameters
        The electrode's float64 mixture, a one-electrode batch.
    log_rates : jax.Array, shape (n_cells, n_components)
        float32 log rate of each component in each position cell.
    all_full_support : bool
        Whether every component spans every channel.
    full_rank : bool
        Whether the spikes are scored by the full-rank densities
        (``_full_rank_log_density``): the components have no heavy tails
        and as many basis columns as their supports are wide
        (``_full_rank_on_supports``), and the bases span the supports with
        orthonormal columns (``_orthonormal_bases``). Otherwise by the
        Woodbury densities.
    tail_df : float or None
        Heavy-tail degrees of freedom of the components.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_blocks,)
        float32 share-weighted log intensity summed over each block's spikes.
    n_unscorable : jax.Array, shape ()
        Positive-share spikes without a finite log intensity.
    resp_left, resp_right : jax.Array, shape (n_blocks, block, n_components)
        float32 responsibilities.
    """
    terms = _scoring_terms(
        cast(jax.Array, spikes.pivot),
        parameters,
        log_rates[None],
        all_full_support=all_full_support,
        full_rank=full_rank,
    )

    def step(index: jax.Array) -> tuple[jax.Array, ...]:
        return _score_block(
            spikes,
            terms,
            index,
            0,
            all_full_support=all_full_support,
            full_rank=full_rank,
            tail_df=tail_df,
        )

    resp_left, resp_right, log_likelihood, n_unscorable = _filled_block_loop(
        step, spikes.cells_left.shape[0], spikes.n_filled
    )
    return log_likelihood, jnp.sum(n_unscorable), resp_left, resp_right


@partial(
    jax.jit,
    static_argnames=("all_full_support", "full_rank", "tail_df"),
    donate_argnames=("statistics",),
)
def _pass_e_step(
    spikes: _SpikeBatch,
    layout: _CountLayout,
    terms: _ScoringTerms,
    statistics: _BatchStatistics,
    *,
    all_full_support: bool,
    full_rank: bool,
    tail_df: float | None,
) -> tuple[jax.Array, jax.Array, _BatchStatistics]:
    """Exact split-position E-step of a pass's electrodes and their M-step statistics.

    Call inside ``_float64_context()``. A pass holds electrodes of one
    batch, each whole or consecutive blocks of one split across passes
    (``_EStepPass``, ``_run_passes``); each block is scored by its electrode's mixture
    and rate maps (``_score_block``), a chunk of blocks at a time, the empty
    chunks skipped (``_filled_chunk_loop``). The responsibilities stay in the call: each
    block adds its float64 position-cell counts and masses to its
    electrode's as it is scored (``_block_counts``, ``_add_counts``), with
    its float64 weighted mark sums, and the float64 scatter sums of the
    mark M-step follow from the blocks' share-weighted responsibilities
    (``_support_block_scatter``).

    Parameters
    ----------
    spikes : _SpikeBatch
        The pass's spikes, without float32 marks; ``block_electrode``
        indexes the batch's electrodes.
    layout : _CountLayout
        The pass's count layout, whose float64 marks the blocks are scored
        by, rounded to float32.
    terms : _ScoringTerms
        The batch's (``_batch_e_step_inputs``), the projections None unless
        ``full_rank``.
    statistics : _BatchStatistics
        The statistics of the batch's earlier passes, to which this pass's
        electrodes' are added (zero before the first pass); donated. A
        split electrode's scatter is about the means of all its passes'
        spikes so far.
    all_full_support : bool
        Whether every component spans every channel.
    full_rank : bool
        Whether the spikes are scored by the full-rank densities
        (``_full_rank_log_density``), as ``_electrode_e_step``'s
        ``full_rank``; otherwise by the Woodbury densities.
    tail_df : float or None
        Heavy-tail degrees of freedom of the components.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_blocks,)
        float32 share-weighted log intensity summed over each block's spikes.
    n_unscorable : jax.Array, shape ()
        Positive-share spikes without a finite log intensity.
    statistics : _BatchStatistics
        ``statistics`` with this pass's electrodes' added.
    """
    n_electrodes, n_cells, n_components = terms.log_rates.shape
    n_blocks, block, n_channels = layout.marks.shape

    def compute(index: jax.Array) -> tuple[Any, Any]:
        resp_left, resp_right, log_likelihood, n_unscorable = _score_block(
            spikes,
            terms,
            index,
            spikes.block_electrode[index],
            all_full_support=all_full_support,
            full_rank=full_rank,
            tail_df=tail_df,
            # The float32 roundings of the float64 marks, as uploaded.
            marks=layout.marks[index].astype(jnp.float32),
        )
        dtype = layout.share_left.dtype
        gamma = layout.share_left[index][:, None] * resp_left.astype(
            dtype
        ) + layout.share_right[index][:, None] * resp_right.astype(dtype)
        return (
            (gamma, log_likelihood, n_unscorable),
            (
                _block_counts(resp_left, resp_right, layout, index),
                # The block's weighted mark sums.
                jnp.einsum(
                    "bk,bc->kc",
                    gamma,
                    layout.marks[index],
                    precision=jax.lax.Precision.HIGHEST,
                ),
            ),
        )

    def add(sums: Any, values: Any, index: jax.Array) -> Any:
        counts, mass, first = sums
        block_counts, block_first = values
        electrode = spikes.block_electrode[index]
        counts, mass = _add_counts(
            (counts, mass), block_counts, layout, index, electrode
        )
        return counts, mass, first.at[electrode].add(block_first)

    # The counts start from the earlier passes' (the spare rows follow the
    # electrodes'); the masses and mark sums from zero, so they are the
    # pass's own, which the scatter and its merge take. Differences of the
    # running sums would cancel: a component with a large mass before and
    # a tiny one in this pass would have no mass here but mark sums.
    initial = (
        jnp.concatenate(
            [
                statistics.cell_counts.reshape(n_electrodes * n_cells, n_components),
                jnp.zeros((2 * block, n_components), jnp.float64),
            ]
        ),
        jnp.zeros_like(statistics.mass),
        jnp.zeros_like(statistics.first),
    )
    (gamma, log_likelihood, n_unscorable), (counts, pass_mass, pass_first) = (
        _filled_chunk_loop(
            compute,
            add,
            n_blocks,
            spikes.n_filled,
            initial,
            _e_step_chunk(
                n_blocks,
                _scoring_block_elements(
                    block,
                    n_components,
                    n_channels,
                    *terms.parameters.basis.shape[2:],
                    full_rank=full_rank,
                ),
            ),
        )
    )
    mass = statistics.mass + pass_mass
    first = statistics.first + pass_first
    scatter = _support_block_scatter(
        layout.marks,
        gamma,
        spikes.block_electrode,
        terms.parameters.support_indices,
        terms.parameters.support_mask,
        pass_mass,
        pass_first,
        statistics.scatter,
        spikes.n_filled,
        all_full_support=all_full_support,
    )
    # A split electrode's scatter about the means of all its passes' spikes
    # so far: its earlier passes' and this pass's scatters, each about its
    # own spikes' means, plus the product of their masses over its sum
    # times the outer product of the means' difference (Chan, Golub and
    # LeVeque). Zero for the electrodes in one pass, with no mass before
    # it or none in it.
    tiny = jnp.asarray(1e-300, jnp.float64)
    support = terms.parameters.support_indices
    mask = terms.parameters.support_mask.astype(jnp.float64)
    delta = (
        jnp.take_along_axis(statistics.first, support, axis=2)
        / jnp.maximum(statistics.mass, tiny)[..., None]
        - jnp.take_along_axis(pass_first, support, axis=2)
        / jnp.maximum(pass_mass, tiny)[..., None]
    ) * mask
    weight = statistics.mass * pass_mass / jnp.maximum(mass, tiny)
    scatter = scatter + weight[..., None, None] * (
        delta[..., :, None] * delta[..., None, :]
    )
    return (
        log_likelihood,
        jnp.sum(n_unscorable),
        _BatchStatistics(
            cell_counts=counts[: n_electrodes * n_cells].reshape(
                n_electrodes, n_cells, n_components
            ),
            mass=mass,
            first=first,
            scatter=scatter,
        ),
    )


@partial(jax.jit, static_argnames=("rows",))
def _device_count_matrix(
    cell_counts: tuple[jax.Array, ...], rows: tuple[tuple[int, int, int], ...]
) -> jax.Array:
    """Join the electrodes' position-cell counts on the device, one row per rate map.

    Call inside ``_float64_context()``.

    Parameters
    ----------
    cell_counts : tuple of jax.Array, shape (n_electrodes, n_cells, n_padded_components)
        Each batch's float64 counts (``_BatchStatistics``).
    rows : tuple of tuple of int
        Per fitted electrode, in order, its batch, its position in the batch
        and its own component count; its later columns are padding.

    Returns
    -------
    counts : jax.Array, shape (n_rate_maps, n_cells)
        float64 counts of every rate map, the electrodes' in order.
    """
    return jnp.concatenate(
        [cell_counts[batch][position, :, :n].T for batch, position, n in rows],
        axis=0,
    )


class _EStepPass(NamedTuple):
    """Electrodes of one batch, whole or in pieces, whose training E-step is one call (``_pass_e_step``).

    A split electrode's pieces are consecutive blocks of its spikes
    (``_run_passes``); a pass may hold one beside whole electrodes.
    """

    spikes: _SpikeBatch  # block_electrode indexes the batch's electrodes
    counts: _CountLayout
    # The batch's electrodes' blocks in the pass (none for those outside it)
    layout: _BatchLayout
    positions: tuple[int, ...]  # the pass's electrodes' positions in the batch


def _pack_passes(
    n_blocks: Sequence[int], capacity: int
) -> list[tuple[tuple[int, ...], int]]:
    """Group electrodes into passes of at most ``capacity`` blocks.

    Largest first, each electrode goes into the first pass with room for it
    (first-fit decreasing), so small electrodes share a pass rather than
    each taking one beside a large electrode. Each pass has its filled
    blocks rounded up to a power of two, at most ``capacity``, so a nearly
    empty pass holds no more than twice its spikes' blocks. A pass has room
    for an electrode only where that rounding then holds no more blocks
    than its electrodes would each in a pass of their own, rounded up to a
    power of two: 64 blocks and 2 take passes of 64 and 2, not one of 128.
    So the passes never hold more blocks than the electrodes' own passes.
    An electrode with more blocks than ``capacity`` has a pass of its own,
    of its block count rounded up to a power of two.

    Parameters
    ----------
    n_blocks : sequence of int
        E-step blocks of each electrode.
    capacity : int
        Most blocks of a pass shared by electrodes.

    Returns
    -------
    passes : list of tuple
        The electrodes' positions in each pass, in order, and the pass's
        block count: the electrodes past ``capacity`` first, in order, then
        the shared passes.
    """
    passes: list[tuple[tuple[int, ...], int]] = [
        ((position,), padded_repair_count(count))
        for position, count in enumerate(n_blocks)
        if count > capacity
    ]
    shared: list[list[int]] = []
    filled: list[int] = []
    # The blocks of the pass's electrodes' own passes.
    own: list[int] = []
    for position in sorted(
        (p for p, count in enumerate(n_blocks) if count <= capacity),
        key=lambda p: -n_blocks[p],
    ):
        count = n_blocks[position]
        rounded = padded_repair_count(count)
        for index, used in enumerate(filled):
            if (
                used + count <= capacity
                and padded_repair_count(used + count) <= own[index] + rounded
            ):
                shared[index].append(position)
                filled[index] += count
                own[index] += rounded
                break
        else:
            shared.append([position])
            filled.append(count)
            own.append(rounded)
    passes.extend(
        (tuple(sorted(positions)), padded_repair_count(used))
        for positions, used in zip(shared, filled, strict=True)
    )
    return passes


def _run_passes(
    n_blocks: Sequence[int], capacity: int
) -> list[tuple[tuple[tuple[int, int, int], ...], int]]:
    """Group a run's electrodes of a batch into passes of at most ``capacity`` blocks.

    The passes ``_pack_passes`` gives with ``_E_STEP_PASS_BLOCKS``, where
    none is larger than ``capacity``. Otherwise each electrode with more
    blocks than ``capacity`` is split into pieces of consecutive blocks: as
    many of ``capacity`` blocks as it fills, each a pass of its own, and
    the rest. Each rest takes a pass of ``capacity`` blocks too, which its
    electrode's other passes compile, with the electrodes within the
    capacity that fit beside it (first fit, largest first), and the others
    are packed into passes of at most ``capacity`` (``_pack_passes``),
    unless those passes hold more blocks than the unsplit ones and packing
    the rests with the other electrodes holds fewer. (Whether a batch's
    runs split at all, ``_e_step_shapes`` decides.) The
    statistics of a split electrode add up across its passes
    (``_pass_e_step``), in its blocks' order.

    Parameters
    ----------
    n_blocks : sequence of int
        E-step blocks of each electrode of the batch.
    capacity : int
        Most blocks of a pass, a power of two (``_EStepShape.pass_capacity``).

    Returns
    -------
    passes : list of tuple
        Each pass's pieces, ``(position, first_block, n_blocks)`` of an
        electrode's blocks, in order, and the pass's block count: the
        split electrodes' whole pieces first, in order, then the rests' and
        the shared passes.
    """
    passes = _pack_passes(n_blocks, _E_STEP_PASS_BLOCKS)
    unsplit = [
        (tuple((p, 0, n_blocks[p]) for p in positions), size)
        for positions, size in passes
    ]
    if max((size for _, size in passes), default=0) <= capacity:
        return unsplit
    whole: list[tuple[tuple[tuple[int, int, int], ...], int]] = []
    # The pieces the shared passes take: the electrodes within the capacity
    # and the rest of each split one.
    shared: list[tuple[int, int, int]] = []
    for position, count in enumerate(n_blocks):
        n_whole = count // capacity
        whole.extend(
            (((position, index * capacity, capacity),), capacity)
            for index in range(n_whole)
        )
        if count > n_whole * capacity:
            first = n_whole * capacity
            shared.append((position, first, count - first))

    def packed(
        pieces: list[tuple[int, int, int]],
    ) -> list[tuple[tuple[tuple[int, int, int], ...], int]]:
        return [
            (tuple(pieces[i] for i in sorted(items, key=lambda i: pieces[i])), size)
            for items, size in _pack_passes([piece[2] for piece in pieces], capacity)
        ]

    # Each rest in a pass of the capacity, which its electrode's other
    # passes compile, with the electrodes within the capacity that fit
    # beside it (largest first).
    rest_passes = [[piece] for piece in shared if piece[1] > 0]
    room = [capacity - piece[2] for piece in shared if piece[1] > 0]
    left: list[tuple[int, int, int]] = []
    for piece in sorted(
        (piece for piece in shared if piece[1] == 0), key=lambda piece: -piece[2]
    ):
        index = next((i for i, r in enumerate(room) if piece[2] <= r), None)
        if index is None:
            left.append(piece)
        else:
            rest_passes[index].append(piece)
            room[index] -= piece[2]
    own = [
        *whole,
        *((tuple(sorted(pieces)), capacity) for pieces in rest_passes),
        *packed(left),
    ]
    rests_packed = whole + packed(shared)
    held = sum(size for _, size in own)
    if held <= sum(size for _, size in passes) or held <= sum(
        size for _, size in rests_packed
    ):
        return own
    return rests_packed


def _block_bytes(block: int, n_channels: int, *, n_components: int | None) -> int:
    """Device bytes of one E-step block.

    Those of the fields with a block axis of the batch ``_spike_batch``
    uploads, taken from their shapes (``jax.eval_shape``), nothing
    uploaded. A pass's block (``n_components`` given) also holds its
    ``_count_layout``, whose float64 marks the pass scores instead of the
    batch's float32 ones, and, while ``_pass_e_step`` runs, its float64
    responsibilities, which the call keeps for every block of the pass for
    the scatter sums (``_support_block_scatter``).

    Parameters
    ----------
    block : int
        Rows per block.
    n_channels : int
        Channels of the batch.
    n_components : int or None
        Components of a pass's responsibilities, padded as the device
        mixtures are; None for a batch's uploaded spikes alone.

    Returns
    -------
    block_bytes : int
    """
    count_layout = n_components is not None
    n_blocks = 2  # not the one electrode's count, to tell the fields apart
    empty = np.zeros(0)

    def inputs() -> Any:
        spikes, _ = _spike_batch(
            [None],
            n_channels,
            [None],
            block=block,
            n_blocks=n_blocks,
            float32_marks=not count_layout,
        )
        if not count_layout:
            return spikes
        events = _ElectrodeEvents(
            empty.astype(np.int64), empty.astype(np.int64), empty, empty, empty
        )
        layout = _count_layout(
            [(events, np.zeros((0, n_channels)))],
            empty.astype(np.int64),
            1,
            block,
            n_blocks,
            n_channels,
        )
        return spikes, layout

    with _float64_context():
        leaves = jax.tree.leaves(jax.eval_shape(inputs))
    total: int = sum(
        int(np.prod(leaf.shape)) * np.dtype(leaf.dtype).itemsize
        for leaf in leaves
        if leaf.shape[:1] == (n_blocks,)
    )
    responsibilities = 0 if n_components is None else block * n_components * 8
    return total // n_blocks + responsibilities


def _host_statistics_blocks(
    own_blocks: Sequence[int],
    shared_blocks: Sequence[int],
    block_bytes: Sequence[int],
) -> list[int]:
    """Blocks of each electrode's upload for the host-statistics E-step.

    On an accelerator each electrode's spikes stay uploaded for the run, so
    one padded to its signature's shared block count, to share that count's
    compiled call, holds the padding the whole run. Electrodes are padded
    while the run's padding takes at most ``_E_STEP_PADDING_BYTES`` in all,
    those needing the least first; the others keep their own count.

    Parameters
    ----------
    own_blocks : sequence of int
        Each electrode's blocks, rounded up to a power of two.
    shared_blocks : sequence of int
        Its signature's shared block count (``_EStepShape.training_blocks``).
    block_bytes : sequence of int
        Device memory of one block of its upload (``_block_bytes``).

    Returns
    -------
    n_blocks : list of int
    """
    n_blocks = list(own_blocks)
    padding = sorted(
        (max(shared - own, 0) * size, index)
        for index, (own, shared, size) in enumerate(
            zip(own_blocks, shared_blocks, block_bytes, strict=True)
        )
    )
    budget = _E_STEP_PADDING_BYTES
    for cost, index in padding:
        if cost > budget:
            break
        budget -= cost
        n_blocks[index] = max(own_blocks[index], shared_blocks[index])
    return n_blocks


def _padded_pass_sizes(
    runs_counts: Sequence[Sequence[int]],
    runs_budget: Sequence[int],
    budget: int,
    block_bytes: int,
) -> tuple[dict[int, int], int]:
    """Block counts the runs' passes of each size are padded to, to share compiled calls.

    Cheapest first, every pass of one size is padded to the next larger
    size of the passes, whose compiled call then serves both, while each
    run's padding takes at most its ``runs_budget`` and all of it at most
    ``budget`` bytes. The calls skip the chunks of blocks past the filled
    ones (``_filled_chunk_loop``), so the padding costs memory and at most
    one chunk's scoring. A padded pass may score its blocks in larger
    chunks (``_e_step_chunk``), which may round its sums differently.

    Parameters
    ----------
    runs_counts : sequence of sequence of int
        Each run's passes' own blocks.
    runs_budget : sequence of int
        Most device bytes each run's padding may take.
    budget : int
        Most device bytes the padding may take in all.
    block_bytes : int
        Device memory of one block of a pass (``_block_bytes``).

    Returns
    -------
    padded : dict of int to int
        The block count each pass size is padded to.
    budget : int
        The bytes of ``budget`` left.
    """
    numbers = [Counter(counts) for counts in runs_counts]
    left = list(runs_budget)
    sizes = sorted({n for counts in runs_counts for n in counts})
    padded = {n: n for n in sizes}
    while len(sizes) > 1:
        options = sorted(
            (sum(costs), size, larger, costs)
            for size, larger in itertools.pairwise(sizes)
            for costs in [
                [number[size] * (larger - size) * block_bytes for number in numbers]
            ]
        )
        choice = next(
            (
                option
                for option in options
                if option[0] <= budget
                and all(c <= b for c, b in zip(option[3], left, strict=True))
            ),
            None,
        )
        if choice is None:
            break
        cost, size, larger, costs = choice
        budget -= cost
        left = [b - c for b, c in zip(left, costs, strict=True)]
        for number in numbers:
            number[larger] += number.pop(size, 0)
        sizes.remove(size)
        padded = {n: larger if to == size else to for n, to in padded.items()}
    return padded, budget


def _own_upload_rows(n_spikes: int) -> int:
    """Rows of an electrode's spikes uploaded on their own, in its own blocks.

    Blocks of its spike count rounded up to a power of two, at most
    ``_E_STEP_BLOCK`` rows, and their count rounded up to a power of two, as
    an electrode's own E-step call takes them (``_e_step_blocks``): the
    rows a batch's passes of it must not exceed.

    Parameters
    ----------
    n_spikes : int
        The electrode's spikes.

    Returns
    -------
    n_rows : int
    """
    if not n_spikes:
        return 0
    block = min(_E_STEP_BLOCK, padded_repair_count(n_spikes))
    return block * padded_repair_count(-(-n_spikes // block))


def _held_blocks(
    runs_blocks: Sequence[Sequence[int]],
    capacity: int,
    block: int,
    block_bytes: int,
    runs_own_rows: Sequence[int],
    budget: int,
) -> tuple[int, dict[int, int], int] | None:
    """Blocks the runs' passes of a batch hold, padded to share compiled calls.

    Each run's passes of at most ``capacity`` blocks (``_run_passes``),
    padded as ``_padded_pass_sizes`` pads them, within ``budget`` and, for
    each run, the rows its passes save on its electrodes' own uploads, so
    that padded they hold no more.

    Parameters
    ----------
    runs_blocks : sequence of sequence of int
        Each run's E-step blocks of each electrode of the batch.
    capacity : int
        Most blocks of a pass (``_run_passes``).
    block : int
        Rows per block.
    block_bytes : int
        Device memory of one block of a pass (``_block_bytes``).
    runs_own_rows : sequence of int
        Rows of each run's electrodes' own uploads (``_own_upload_rows``).
    budget : int
        Most device bytes the padding may take in all.

    Returns
    -------
    held : tuple or None
        The blocks held, the block count each pass size is padded to, and
        the bytes of ``budget`` the padding leaves; None where a run's
        passes hold more rows unpadded than its electrodes' own uploads.
    """
    runs_counts = [[n for _, n in _run_passes(own, capacity)] for own in runs_blocks]
    savings = [
        rows - sum(counts) * block
        for rows, counts in zip(runs_own_rows, runs_counts, strict=True)
    ]
    if min(savings) < 0:
        return None
    padded, left = _padded_pass_sizes(
        runs_counts,
        [saving * (block_bytes // block) for saving in savings],
        budget,
        block_bytes,
    )
    return sum(padded[n] for counts in runs_counts for n in counts), padded, left


def _batch_pass_shapes(
    runs_blocks: Mapping[int, Sequence[Sequence[int]]],
    runs_own_rows: Mapping[int, Sequence[int]],
    block: int,
    n_components: int,
) -> tuple[dict[int, int], dict[int, dict[int, int]]] | None:
    """Pass capacities and padding of a signature's batches, in blocks of ``block``.

    By the batches' channels: the most blocks of a pass (the
    smallest of the runs' ``_pack_passes`` pass sizes, padded to share
    compiled calls, that is at least 1 / ``_E_STEP_PASS_SPLIT`` of the
    largest, where the runs' passes then hold no more blocks, padded, than
    unsplit; else the largest, so that no electrode is split) and the
    block count each size of the runs' passes is padded to
    (``_padded_pass_sizes``). The padding of all the batches' passes, of
    every run, takes at most ``_E_STEP_PADDING_BYTES`` in all, and each
    run's at most the rows its passes save on its electrodes' own uploads
    (``_own_upload_rows``), so it holds no more rows than they.

    Parameters
    ----------
    runs_blocks : mapping
        By the batches' channels, each run's E-step blocks of each electrode
        of the batch.
    runs_own_rows : mapping
        By the same keys, the rows of each run's electrodes' own uploads.
    block : int
        Rows per block.
    n_components : int
        Components of the signature's mixtures, padded.

    Returns
    -------
    shapes : tuple of dict, or None
        The pass capacities and paddings, or None where a run's passes hold
        more rows unpadded than its electrodes' own uploads (electrodes with
        fewer spikes than ``block`` each fill a block).
    """
    pass_capacity: dict[int, int] = {}
    pass_padding: dict[int, dict[int, int]] = {}
    budget = _E_STEP_PADDING_BYTES
    for key, own in sorted(runs_blocks.items()):
        block_bytes = _block_bytes(block, key, n_components=n_components)
        unsplit = max(
            n_blocks
            for o in own
            for _, n_blocks in _pack_passes(o, _E_STEP_PASS_BLOCKS)
        )
        whole = _held_blocks(
            own, unsplit, block, block_bytes, runs_own_rows[key], budget
        )
        if whole is None:
            return None
        sizes = set(whole[1].values())
        # The runs split electrodes into passes of the capacity only where
        # the batch's passes then hold no more blocks, padded, than unsplit.
        capacity = min(n for n in sizes if n * _E_STEP_PASS_SPLIT >= max(sizes))
        split = _held_blocks(
            own, capacity, block, block_bytes, runs_own_rows[key], budget
        )
        if split is None or split[0] > whole[0]:
            capacity, split = unsplit, whole
        pass_capacity[key] = capacity
        _, pass_padding[key], budget = split
    return pass_capacity, pass_padding


class _EStepShape(NamedTuple):
    """The training E-step's shapes for one batch signature, shared by the runs.

    Electrodes of other signatures compile apart anyway, so each signature
    has its own (``_e_step_shapes``).
    """

    # Spikes per block of the passes (``_EStepPass``)
    block: int
    # Electrodes of the passes' terms and statistics: the most of a run's
    # batch (``_batch_e_step_inputs``)
    n_electrodes: int
    # The block count each size of the runs' passes (``_run_passes``) is
    # padded to (``_padded_pass_sizes``), by the channels of their batch,
    # without which they share no compiled call
    pass_padding: dict[int, dict[int, int]]
    # Most blocks of a pass of a batch of those channels
    pass_capacity: dict[int, int]
    # Host statistics: _E_STEP_BLOCK blocks of each call of an electrode of
    # more than one and at most _E_STEP_PASS_BLOCKS of them
    training_blocks: int


def _e_step_shapes(
    runs_initial: Sequence[Sequence[_InitialFit]],
) -> dict[tuple[Any, ...], _EStepShape]:
    """Shapes of the runs' training E-step calls, per batch signature.

    Per signature (``_batch_signature``), over every run's electrodes: the
    rows per block, those of the largest electrode's spikes up to
    ``_E_STEP_BLOCK``, halved while a run's passes would hold more rows
    than its electrodes' own uploads (``_own_upload_rows``: an electrode
    with fewer spikes than a block fills one); the most electrodes of a
    run's batch; by their batch's channels, the most blocks of a pass and the block count each size
    of the runs' passes is padded to (``_batch_pass_shapes``); and, with
    the statistics on the host, ``_E_STEP_BLOCK`` blocks per call, those of
    the largest electrode of at most ``_E_STEP_PASS_BLOCKS`` of them
    rounded up to a power of two (a larger electrode's calls take its own).

    Parameters
    ----------
    runs_initial : sequence of sequence of _InitialFit
        Each run's electrodes' initial fits.

    Returns
    -------
    shapes : dict
        The shapes of each batch signature present.
    """
    # Each signature's batches, run by run: their electrodes' spike counts
    # and channels.
    batches: dict[tuple[Any, ...], list[list[tuple[int, int]]]] = {}
    for fits in runs_initial:
        run: dict[tuple[Any, ...], list[tuple[int, int]]] = {}
        for fit in fits:
            run.setdefault(_batch_signature(fit.mixture), []).append(
                (len(fit.marks_whitened), fit.mixture.n_channels)
            )
        for signature, electrodes in run.items():
            batches.setdefault(signature, []).append(electrodes)
    shapes = {}
    for signature, runs in batches.items():
        counts = [n for electrodes in runs for n, _ in electrodes]
        keys = [max(channels for _, channels in electrodes) for electrodes in runs]
        own_rows: dict[int, list[int]] = {}
        for key, electrodes in zip(keys, runs, strict=True):
            own_rows.setdefault(key, []).append(
                sum(_own_upload_rows(n) for n, _ in electrodes)
            )
        # In passes, the electrodes in the signature's blocks (with the
        # statistics on the host, each electrode in its own): those of the
        # largest electrode's spikes up to ``_E_STEP_BLOCK``, halved while
        # the passes would hold more rows than the electrodes' own uploads,
        # which they do not once no electrode has fewer spikes than a block.
        block, _ = _e_step_blocks(counts)
        while True:
            runs_blocks: dict[int, list[tuple[int, ...]]] = {}
            for key, electrodes in zip(keys, runs, strict=True):
                runs_blocks.setdefault(key, []).append(
                    _e_step_blocks([n for n, _ in electrodes], block)[1]
                )
            passes = _batch_pass_shapes(runs_blocks, own_rows, block, signature[0])
            if passes is not None:
                break
            block //= 2
        pass_capacity, pass_padding = passes
        host_blocks = [-(-n // _E_STEP_BLOCK) for n in counts]
        shapes[signature] = _EStepShape(
            block=block,
            n_electrodes=max(len(electrodes) for electrodes in runs),
            pass_padding=pass_padding,
            pass_capacity=pass_capacity,
            training_blocks=padded_repair_count(
                max(
                    (n for n in host_blocks if n <= _E_STEP_PASS_BLOCKS),
                    default=1,
                )
            ),
        )
    return shapes


class _ElectrodeStatistics(NamedTuple):
    """What the M-step needs from one electrode's E-step on the host.

    The host keeps the responsibilities until the mark M-step has used
    them. Iteration 0 (the position-free fit) keeps only the counts and
    masses. (On an accelerator, where the mark M-step needs only sums over
    the spikes, the E-step computes ``_BatchStatistics`` instead.)
    """

    cell_counts: np.ndarray  # (n_cells, n_components) float64
    mass: np.ndarray  # (n_components,) float64
    # (n_spikes, n_components) left and right responsibilities
    responsibilities: tuple[np.ndarray, np.ndarray] | None


class _InitialFit(NamedTuple):
    """One electrode's iteration-0 state, from ``_EMRun.fit_initial_mixture``."""

    electrode: int
    mixture: ProbeMarkMixture
    marks_whitened: np.ndarray  # (n_spikes, n_channels) float64
    events: _ElectrodeEvents
    # Counts and masses of the position-free fit (no responsibilities).
    statistics: _ElectrodeStatistics
    mark_reference: MarkReference | None
    log_background: np.ndarray  # (n_spikes,) log beta + log q(m)


def _host_mixture(
    template: ProbeMarkMixture,
    parameters: _BatchParameters,
    mass: np.ndarray,
    position: int,
) -> ProbeMarkMixture:
    """Host mixture of one electrode of a device mark M-step's result.

    Parameters
    ----------
    template : ProbeMarkMixture
        The mixture the M-step started from: its supports and whitener,
        which the M-step keeps.
    parameters : _BatchParameters
        ``_device_m_step_batch``'s result, read back to the host.
    mass : np.ndarray, shape (n_electrodes, n_components)
        float64 responsibility mass of each component; the weights are the
        normalized masses, as on the host.
    position : int
        The electrode's index in the batch.

    Returns
    -------
    mixture : ProbeMarkMixture
        Without the batch's padding components, channels, support slots and
        basis columns.
    """
    k = template.n_components
    n_channels = template.n_channels
    width = template.local_width
    rank = template.basis_rank
    weights = np.maximum(np.asarray(mass[position, :k], np.float64), 1e-12)
    return dataclasses.replace(
        template,
        weights=weights / weights.sum(),
        means=np.asarray(parameters.means[position, :k, :width]),
        basis=np.asarray(parameters.basis[position, :k, :width, :rank]),
        basis_variances=np.asarray(parameters.basis_variances[position, :k, :rank]),
        noise_variance=np.asarray(parameters.noise_variance[position, :n_channels]),
        background_mean=np.asarray(parameters.background_mean[position, :n_channels]),
    )


def _full_rank_on_supports(mixture: ProbeMarkMixture) -> bool:
    """Whether the components have no heavy tails and a basis column per support channel.

    Such a mixture's spikes are scored by the full-rank densities
    (``_full_rank_log_density``) while its bases span the supports with
    orthonormal columns (``_orthonormal_bases``).
    """
    return bool(mixture.tail_df is None and mixture.basis_rank == mixture.local_width)


class _ElectrodeBatch(NamedTuple):
    """A run's electrodes whose mixtures share one padded shape (``_batch_signature``).

    On an accelerator the training E-step runs one call per pass of the
    electrodes, whole or in pieces (``_EStepPass``), each of at most the
    batch's ``_EStepShape.pass_capacity`` blocks (``_run_passes``), so each
    call's scratch is bounded; otherwise one call per electrode on its own
    spikes (``_electrode_e_step``). The
    validation E-step runs one call over all of them.
    """

    fit_indices: tuple[int, ...]  # the electrodes' positions in the run's fitted list
    # Channels of the batch's marks and parameters: its widest mixture's
    n_channels: int
    # (n_electrodes, n_components) int32 rate map of each component, 0 for
    # padding components; n_components is the batch's padded count
    columns: jax.Array
    all_full_support: bool
    # Whether the mixtures can be scored by the full-rank densities
    # (``_full_rank_on_supports``)
    full_rank_eligible: bool
    tail_df: float | None
    # Device M-step only: (n_electrodes,) float64 smallest covariance eigenvalue
    variance_floor: jax.Array | None
    # The electrodes' validation spikes, one batch; None without validation
    # spikes
    validation: tuple[_SpikeBatch, _BatchLayout] | None


class _DeviceMixtures(NamedTuple):
    """A run's mixtures on the device, per batch."""

    parameters: list[_BatchParameters]
    # Whether each electrode's spikes are scored by the full-rank densities:
    # those of a ``full_rank_eligible`` batch whose bases span the supports
    # with orthonormal columns (the others by the Woodbury densities). The
    # E-step's density forms are chosen from these host flags when it is
    # traced.
    full_rank_scoring: list[tuple[bool, ...]]
    # The component masses of the device M-step that produced the mixtures;
    # None for mixtures uploaded from the host.
    m_step_mass: list[jax.Array] | None


def _shared_channel_count(mixture: ProbeMarkMixture) -> int:
    """Channel-count bucket of a mixture: its own count rounded up to a power of two.

    Mixtures in one bucket share a batch (``_batch_signature``), which is
    padded only to its widest mixture to save device memory
    (``_EMRun._start_batches``). The position-free responsibilities run
    one electrode at a time and have no batch, so they pad to the bucket
    itself, at most half of it padding.
    """
    return padded_repair_count(mixture.n_channels)


def _batch_signature(mixture: ProbeMarkMixture) -> tuple[Any, ...]:
    """Mixtures with equal signatures share one batch, and so compiled calls.

    Their component counts are padded to one of a few sizes
    (``padded_tile_count``), and their channel counts may differ within a
    power of two (``_shared_channel_count``): the batch has the channels of
    its widest mixture (``_ElectrodeBatch.n_channels``). Mixtures whose
    components span every channel then span the batch's channels, with
    padding slots on the channels past their own (``_batch_widths``).
    """
    n_channels = _shared_channel_count(mixture)
    return (
        padded_tile_count(mixture.n_components),
        n_channels,
        *_batch_widths(mixture, n_channels),
        mixture.all_full_support,
        mixture.tail_df,
    )


def _refuse_unscorable(n_unscorable: int) -> None:
    """Raise if any positive-share spike has no finite log intensity."""
    if n_unscorable:
        msg = (
            f"{n_unscorable} encoding spikes have a log intensity that is not "
            "finite (no finite signal or background density)"
        )
        raise ValidationError(
            msg,
            hint="Check the marks for non-finite or absurd values.",
        )


def _electrode_log_likelihoods(
    block_log_likelihood: np.ndarray, layout: _BatchLayout
) -> list[float]:
    """Each electrode's float64 sum of its blocks' log likelihoods, in block order."""
    return [
        float(
            np.add.accumulate(
                block_log_likelihood[first : first + count], dtype=np.float64
            )[-1]
        )
        if count
        else 0.0
        for first, count in zip(layout.first_block, layout.n_blocks, strict=True)
    ]


def _map_in_threads_on_default_device(
    function: Callable[..., Any],
    *iterables: Sequence[Any],
    max_workers: int | None = None,
) -> list[Any]:
    """``_map_in_threads`` in the caller's ``jax.default_device`` context, if any.

    The context is thread-local: without it, the threads' JAX work would
    take the process's default device, so a fit under the CPU's context on
    a GPU host would initialize on the GPU.
    """
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX
    if device is None:
        return _map_in_threads(function, *iterables, max_workers=max_workers)

    def on_device(*args: Any) -> Any:
        with jax.default_device(device):
            return function(*args)

    return _map_in_threads(on_device, *iterables, max_workers=max_workers)


def _sum_in_order(values: Sequence[float]) -> float:
    """Add ``values`` one after another, in order.

    Python's ``sum`` of floats compensates its rounding (from Python 3.12),
    so its result depends on the Python version.
    """
    total = 0.0
    for value in values:
        total += value
    return total


class _EMRun:
    """Lockstep generalized-EM state for one full or inner-validation fit.

    Construction collects the run's electrodes; ``_fit_initial_mixtures``
    then fits the initial mark mixtures of several runs together, and
    ``start`` sets a run up from its own.

    Electrodes whose mixtures share a shape form a batch
    (``_ElectrodeBatch``). The validation E-step runs one device call per
    batch. On an accelerator, where the mark M-step needs only sums over
    the spikes (``_device_sums_apply``: Gaussian components, on local
    supports only with a noise whitener), the training E-step computes the
    M-step statistics on the device, one call per pass of whole electrodes
    of a batch (``_EStepPass``). With full-covariance mixtures (``_device_m_step_applies``)
    the mark M-step (one call per batch) stays there too
    (``_device_mixtures``): only the log likelihoods and the position-cell
    counts are read back, and the host mixtures (``fitted``) only when asked
    for. With other mixtures the host finishes the mark M-step from each
    component's float64 mark sums. Otherwise the training E-step runs one
    call per electrode, whose responsibilities are read back for the host
    mark M-step.
    """

    def __init__(
        self,
        *,
        environment: Environment,
        interior_place_bin_centers: jax.Array,
        support: EncodingSupport,
        support_position: np.ndarray,
        encoding_positions: np.ndarray,
        spike_times: list[np.ndarray],
        spike_marks: list[np.ndarray],
        contact_positions: list[np.ndarray | None],
        noise_covariances: list[np.ndarray | None],
        weights: np.ndarray,
        exposure_weights: np.ndarray,
        tile_kwargs: dict[str, Any],
        init_kwargs: dict[str, Any],
        emission_knot_spacing: float,
        log_rate_prior_std: float,
        log_rate_smoothness_length: float | Literal["reml"] | None,
        log_rate_smoothness_std: float | None,
        rate_map_basis: RateMapBasis,
        n_rate_map_modes: int | None,
        covariance_rank: int | None,
        mark_reg_covar: float,
        warn_empty: bool,
        train_sample_mask: np.ndarray | None = None,
        validation: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.covariance_rank = covariance_rank
        self.mark_reg_covar = mark_reg_covar
        # Generalized-EM / SQUAREM bookkeeping. The E-step at the current
        # parameters: None until it runs (and again once the parameters
        # change), then its queued results (the calls' log likelihoods with
        # their layouts and electrodes, the expected count and the
        # coefficient penalty), then, once those are read back, the
        # penalized LL.
        self._e_step_result: (
            tuple[list[tuple[Any, _BatchLayout, tuple[int, ...]]], jax.Array, float]
            | float
            | None
        ) = None
        self._current_vector: np.ndarray | None = None
        self._snapshots: list[tuple[np.ndarray, list[ProbeMarkMixture], Any]] = []
        self._steplength = SquaremSteplength()
        self.n_map_evaluations = 0
        self.squarem_steplengths: list[float] = []
        self.squarem_fallbacks = 0
        weight_sum = float(exposure_weights.sum())
        # With "reml" the prior is selected on the iteration-0 rate maps
        # (``start``); until then the basis carries the ridge.
        reml = rate_map_prior.is_reml(log_rate_smoothness_length)
        self.prepared = prepare_rate_map_basis(
            environment,
            environment.place_bin_edges_,
            interior_place_bin_centers,
            encoding_positions,
            exposure_weights[support.indices],
            emission_knot_spacing=emission_knot_spacing,
            log_rate_prior_std=log_rate_prior_std,
            log_rate_smoothness_length=(
                None if reml else cast("float | None", log_rate_smoothness_length)
            ),
            log_rate_smoothness_std=log_rate_smoothness_std,
            rate_map_basis=rate_map_basis,
            n_rate_map_modes=n_rate_map_modes,
            sample_weights=weights[support.indices],
        )
        self._environment = environment
        self._reml_prior_std = log_rate_prior_std if reml else None
        self.log_rate_prior_selection: rate_map_prior.LogRatePriorSelection | None = (
            None
        )

        self._n_electrodes = len(spike_times)
        # Rates of the rate maps at the position cells, on the device once
        # fitted.
        self.cell_rates: np.ndarray | jax.Array
        self.mean_rates: list[float] = []
        self.fitted_indices: list[int] = []
        # Host mixtures of the fitted electrodes; None while the device M-step's
        # mixtures (``_device_mixtures``) have not been read back.
        self._fitted: list[ProbeMarkMixture] | None = []
        # The host mixtures the device mixtures were last updated from (their
        # supports and whitener, which the device M-step keeps),
        # or the initial ones: their component counts, which EM keeps, are
        # the fitted mixtures' (the device's are padded).
        self._templates: list[ProbeMarkMixture] = []
        self._device_mixtures: _DeviceMixtures | None = None
        self.events: list[_ElectrodeEvents] = []
        # Without the M-step's statistics on the device, per fitted
        # electrode: its E-step spikes on the device (a one-electrode batch)
        # and their layout; otherwise empty.
        self._spikes: list[_SpikeBatch] = []
        self._layouts: list[_BatchLayout] = []
        # With the M-step's statistics on the device (``_device_statistics``),
        # per batch: its electrodes' E-step passes; otherwise empty.
        self._passes: list[tuple[_EStepPass, ...]] = []
        # With _device_statistics, per batch: (n_electrodes, n_channels)
        # float32 centring points of its electrodes' spikes.
        self._pivots: list[jax.Array] = []
        # With _device_statistics, per batch: electrodes of its passes' terms
        # (its signature's ``_EStepShape.n_electrodes``).
        self._pass_electrodes: list[int] = []
        # Per fitted electrode, its whitened marks, float64 (n_spikes,
        # n_channels), for the host mark M-step on the responsibilities;
        # empty with the M-step's statistics on the device.
        self._marks_whitened: list[np.ndarray] = []
        self.batches: list[_ElectrodeBatch] = []
        # Each fitted electrode's batch and its position in the batch.
        self._batch_positions: list[tuple[int, int]] = []

        collected: list[tuple[int, tuple[np.ndarray, ...], Any, Any]] = []
        for electrode, (times, marks, pos_c, noise_c) in enumerate(
            zip(
                spike_times,
                spike_marks,
                contact_positions,
                noise_covariances,
                strict=True,
            )
        ):
            raw = _collect_electrode_events(
                support,
                weights,
                support_position,
                times,
                marks,
                allowed_samples=train_sample_mask,
            )
            if raw is None:
                if warn_empty:
                    warnings.warn(
                        f"Clusterless probe mixture: electrode {electrode} has no "
                        "effective encoding spikes (empty or zero total weight); it "
                        "is treated as zero-rate -- its observed decode spikes are "
                        "explained by the background rate.",
                        DataQualityWarning,
                        stacklevel=user_stacklevel(),
                    )
                self.mean_rates.append(0.0)
                continue
            self.mean_rates.append(weighted_mean_rate(raw[3] + raw[4], weight_sum))
            collected.append((electrode, raw, pos_c, noise_c))
        # The collected electrodes, until ``_fit_initial_mixtures`` replaces
        # them with their initial fits, which ``start`` consumes.
        self.collected = collected
        self.initial: list[_InitialFit] = []
        # Shared by the runs (``_fit_initial_mixtures``): the training
        # E-step's shapes per batch signature.
        self.e_step_shapes: dict[tuple[Any, ...], _EStepShape]
        self._tile_kwargs = tile_kwargs
        self._init_kwargs = init_kwargs
        self._support = support
        self._support_position = support_position
        self._spike_times = spike_times
        self._spike_marks = spike_marks
        self._validation = validation

    @property
    def fitted(self) -> list[ProbeMarkMixture]:
        """Mark mixtures of the fitted electrodes, read back from the device if needed."""
        if self._fitted is None:
            self._fitted = self._read_device_mixtures()
        return self._fitted

    @fitted.setter
    def fitted(self, mixtures: list[ProbeMarkMixture]) -> None:
        self._fitted = list(mixtures)
        self._device_mixtures = None

    @property
    def mark_mixtures(self) -> list[ProbeMarkMixture | None]:
        """Mark mixture of every electrode (None for those without spikes)."""
        mixtures: list[ProbeMarkMixture | None] = [None] * self._n_electrodes
        for fit_idx, electrode in enumerate(self.fitted_indices):
            mixtures[electrode] = self.fitted[fit_idx]
        return mixtures

    def tile_marks(
        self, entry: tuple[int, tuple[np.ndarray, ...], Any, Any]
    ) -> _TiledMarks:
        """Whiten a collected electrode's marks and route them to its tiles."""
        _, raw, pos_c, noise_c = entry
        return _tile_marks(
            raw[0],
            raw[3] + raw[4],
            contact_positions=pos_c,
            noise_covariance=noise_c,
            **self._tile_kwargs,
        )

    def fit_initial_mixture(
        self,
        entry: tuple[int, tuple[np.ndarray, ...], Any, Any],
        tiled: _TiledMarks,
        padded_widths: Mapping[int, int],
        *,
        on_accelerator: bool,
    ) -> _InitialFit:
        """Fit one collected electrode's initial mark mixture.

        The statistics are those of the marks' position-free responsibilities
        under the mixture (iteration 0); the responsibilities are not kept.
        ``tiled`` is the electrode's ``tile_marks``, ``padded_widths`` is
        passed to ``_initialize_probe_mixture`` and ``on_accelerator`` to
        ``_position_free_statistics``.
        """
        electrode, raw, _, _ = entry
        marks, left, right, left_share, right_share = raw
        total_weight = left_share + right_share
        mixture = _initialize_probe_mixture(
            marks,
            total_weight,
            tiled,
            covariance_rank=self.covariance_rank,
            mark_reg_covar=self.mark_reg_covar,
            padded_widths=padded_widths,
            **self._init_kwargs,
        )
        marks_whitened = mixture.whiten_marks(marks)
        events = _ElectrodeEvents(
            left=left,
            right=right,
            left_share=left_share,
            right_share=right_share,
            total_weight=total_weight,
        )
        # Each spike's background intensity beta q(m), from the same reference
        # mark density the detector fits for No-Spike (fit_mark_references on
        # the training marks at this algorithm's mark_reference_scale), so the
        # EM objective is the likelihood prediction uses.
        reference = fit_mark_references(
            [marks],
            mark_reference_scale(mark_reg_covar=self.mark_reg_covar),
            [total_weight],
        )[0]
        log_background = background_log_intensity(reference, marks, LOG_RATE_EPS_HZ)
        cell_counts, mass = _position_free_statistics(
            mixture,
            marks_whitened,
            np.log(max(self.mean_rates[electrode], RATE_EPS_HZ)),
            log_background,
            events,
            self.prepared.sample_cells,
            self.prepared.n_position_cells,
            on_accelerator=on_accelerator,
        )
        return _InitialFit(
            electrode=electrode,
            mixture=mixture,
            marks_whitened=marks_whitened,
            events=events,
            statistics=_ElectrodeStatistics(
                cell_counts=cell_counts,
                mass=mass,
                responsibilities=None,
            ),
            mark_reference=reference,
            log_background=log_background,
        )

    def start(self) -> None:
        """Set up the run from its electrodes' initial fits, which it takes over."""
        validation = self._validation
        initial, self.initial = self.initial, []
        self.mark_reference: list[MarkReference | None] = []
        for fit in initial:
            self.mark_reference.append(fit.mark_reference)
            self.fitted_indices.append(fit.electrode)
            self.fitted.append(fit.mixture)
            self.events.append(fit.events)

        self.total_spike_weight = sum(
            float(np.sum(ev.total_weight)) for ev in self.events
        )
        self._templates = list(self.fitted)
        validation_data = (
            self._validation_data(validation)
            if validation is not None and self.fitted
            else None
        )
        self._start_batches(
            initial, None if validation_data is None else validation_data[0]
        )
        # With the M-step's statistics on the device, only the device holds
        # them.
        self._marks_whitened = (
            [] if self._device_statistics else [fit.marks_whitened for fit in initial]
        )
        # Iteration 0: exact two-stage fit, from the position-free mark
        # responsibilities. Only their counts and masses were kept: every
        # mark M-step follows an E-step, which brings its own statistics.
        self._e_step_statistics: list[_ElectrodeStatistics] | list[_BatchStatistics] = [
            fit.statistics for fit in initial
        ]
        if self._reml_prior_std is not None and self.fitted:
            self._select_log_rate_prior(self._e_step_statistics)
        self._fit_rate_maps(
            self._e_step_statistics, warm_start=False, max_steps=None, warn=True
        )
        self.train_log_likelihood: list[float] = []
        self.validation_nats: list[float] = []
        self.validation_log_likelihood: list[float] = []
        with _float64_context():
            self._cell_exposure = jnp.asarray(
                self.prepared.cell_exposure, dtype=jnp.float64
            )

        self._val_data: dict[str, Any] | None = None
        if validation_data is not None:
            _, val_spikes, val_exp_cells = validation_data
            with _float64_context():
                val_exposure = jnp.asarray(val_exp_cells, dtype=jnp.float64)
            self._val_data = {"cell_exposure": val_exposure, "spikes": val_spikes}

    def _validation_data(
        self, validation: tuple[np.ndarray, np.ndarray, np.ndarray]
    ) -> tuple[list[tuple[np.ndarray, ...] | None], float, np.ndarray]:
        """Collect the fitted electrodes' validation spikes and exposure.

        Returns each fitted electrode's validation spikes as ``_spike_batch``
        takes them (None for an electrode without any), their total weight,
        and the validation exposure of each position cell.
        """
        val_w, val_exp, val_sample_mask = validation
        val_electrodes: list[tuple[np.ndarray, ...] | None] = []
        val_spikes = 0.0
        for fit_idx, electrode in enumerate(self.fitted_indices):
            raw_v = _collect_electrode_events(
                self._support,
                val_w,
                self._support_position,
                self._spike_times[electrode],
                self._spike_marks[electrode],
                allowed_samples=val_sample_mask,
            )
            if raw_v is None:
                val_electrodes.append(None)
                continue
            v_marks, v_left, v_right, v_l_sh, v_r_sh = raw_v
            val_spikes += float(np.sum(v_l_sh + v_r_sh))
            val_electrodes.append(
                (
                    self.fitted[fit_idx].whiten_marks(v_marks),
                    *self._spike_cells(v_left, v_right),
                    v_l_sh,
                    v_r_sh,
                    background_log_intensity(
                        self.mark_reference[fit_idx], v_marks, LOG_RATE_EPS_HZ
                    ),
                )
            )
        val_exp_cells = np.bincount(
            self.prepared.sample_cells,
            weights=val_exp[self._support.indices],
            minlength=self.prepared.n_position_cells,
        )
        return val_electrodes, val_spikes, val_exp_cells

    def _start_batches(
        self,
        initial: list[_InitialFit],
        validation_spikes: list[tuple[np.ndarray, ...] | None] | None,
    ) -> None:
        """Upload the fitted electrodes' spikes and batch them by mixture shape.

        ``initial`` are the fitted electrodes' initial fits.
        ``validation_spikes`` are ``_validation_data``'s, or None without
        validation.
        """
        groups: dict[tuple[Any, ...], list[int]] = {}
        for fit_idx, mixture in enumerate(self.fitted):
            groups.setdefault(_batch_signature(mixture), []).append(fit_idx)
        # Each batch's marks and parameters have its widest mixture's channels.
        widest = {
            signature: max(self.fitted[i].n_channels for i in fit_indices)
            for signature, fit_indices in groups.items()
        }
        n_channels = [widest[_batch_signature(mixture)] for mixture in self.fitted]
        # One pass over every electrode's marks, the electrodes in parallel.
        medians = _median_marks([fit.marks_whitened for fit in initial])
        validation_medians = (
            []
            if validation_spikes is None
            else _median_marks(
                [None if spikes is None else spikes[0] for spikes in validation_spikes]
            )
        )
        electrodes = [
            (
                fit.marks_whitened,
                *self._spike_cells(fit.events.left, fit.events.right),
                fit.events.left_share,
                fit.events.right_share,
                fit.log_background,
            )
            for fit in initial
        ]
        # On an accelerator the E-step computes the M-step's statistics on
        # the device where the mark M-step needs only sums over the spikes,
        # and the mark M-step runs there too where the device M-step applies
        # to every electrode (either holds for every iteration: the
        # mixtures' supports, ranks and tails do not change).
        on_accelerator = _default_device_is_accelerator()
        self._device_statistics = (
            bool(self.fitted)
            and on_accelerator
            and all(self._device_sums_apply(mixture) for mixture in self.fitted)
        )
        self._device_mark_m_step = self._device_statistics and all(
            self._device_m_step_applies(mixture) for mixture in self.fitted
        )
        offsets = np.cumsum([0, *(m.n_components for m in self.fitted)])
        variance_floors: list[jax.Array | None] = [None] * len(groups)
        if self._device_statistics:
            with _float64_context():
                self._pivots = [
                    jnp.asarray(
                        _median_pivots(
                            [medians[i] for i in fit_indices], widest[signature]
                        ),
                        dtype=jnp.float32,
                    )
                    for signature, fit_indices in groups.items()
                ]
                self._pass_electrodes = [
                    self.e_step_shapes[signature].n_electrodes for signature in groups
                ]
                self._passes = [
                    self._batch_passes(
                        [electrodes[i] for i in fit_indices],
                        [initial[i] for i in fit_indices],
                        widest[signature],
                        self.e_step_shapes[signature],
                        [medians[i] for i in fit_indices],
                    )
                    for signature, fit_indices in groups.items()
                ]
                if self._device_mark_m_step:
                    variance_floors = [
                        jnp.asarray(
                            [self._variance_floor(self.fitted[i]) for i in fit_indices],
                            dtype=jnp.float64,
                        )
                        for fit_indices in groups.values()
                    ]
        else:
            # On an accelerator, an electrode whose spikes fill whole blocks
            # may be uploaded once in its signature's shared
            # ``training_blocks``, zero blocks past its own that its E-steps
            # skip (``_filled_block_loop``), so the training E-steps of every
            # such electrode of the signature share one compiled call
            # (``_host_statistics_blocks``); a larger electrode keeps its own
            # count (``_e_step_shapes``). On the CPU each electrode keeps its
            # own blocks: its outputs, which are read back, would be
            # allocated at the shared count on every E-step.
            whole = [
                on_accelerator and len(values[0]) > _E_STEP_BLOCK // 2
                for values in electrodes
            ]
            block_bytes = {
                channels: _block_bytes(_E_STEP_BLOCK, channels, n_components=None)
                for channels in set(n_channels)
            }
            blocks = _host_statistics_blocks(
                [
                    padded_repair_count(-(-len(values[0]) // _E_STEP_BLOCK))
                    for values, fills in zip(electrodes, whole, strict=True)
                    if fills
                ],
                [
                    self.e_step_shapes[_batch_signature(mixture)].training_blocks
                    for mixture, fills in zip(self.fitted, whole, strict=True)
                    if fills
                ],
                [
                    block_bytes[channels]
                    for channels, fills in zip(n_channels, whole, strict=True)
                    if fills
                ],
            )
            shared = iter(blocks)
            uploads = [
                _spike_batch(
                    [values],
                    channels,
                    [median],
                    n_blocks=next(shared) if fills else None,
                )
                for values, channels, median, fills in zip(
                    electrodes, n_channels, medians, whole, strict=True
                )
            ]
            self._spikes = [spikes for spikes, _ in uploads]
            self._layouts = [layout for _, layout in uploads]
        self.batches = []
        for (signature, fit_indices), variance_floor in zip(
            groups.items(), variance_floors, strict=True
        ):
            first = self.fitted[fit_indices[0]]
            self.batches.append(
                _ElectrodeBatch(
                    fit_indices=tuple(fit_indices),
                    n_channels=widest[signature],
                    columns=_batch_columns(
                        offsets[fit_indices],
                        [self.fitted[i].n_components for i in fit_indices],
                        padded_tile_count(first.n_components),
                    ),
                    all_full_support=first.all_full_support,
                    full_rank_eligible=_full_rank_on_supports(first),
                    tail_df=first.tail_df,
                    variance_floor=variance_floor,
                    validation=(
                        _spike_batch(
                            [validation_spikes[i] for i in fit_indices],
                            widest[signature],
                            [validation_medians[i] for i in fit_indices],
                        )
                        if validation_spikes is not None
                        and any(validation_spikes[i] is not None for i in fit_indices)
                        else None
                    ),
                )
            )
        self._batch_positions = [(0, 0)] * len(self.fitted_indices)
        for b, fit_indices in enumerate(groups.values()):
            for position, fit_idx in enumerate(fit_indices):
                self._batch_positions[fit_idx] = (b, position)

    def _batch_passes(
        self,
        electrodes: list[tuple[np.ndarray, ...]],
        initial: list[_InitialFit],
        n_channels: int,
        shape: _EStepShape,
        medians: Sequence[np.ndarray | None],
    ) -> tuple[_EStepPass, ...]:
        """Upload one batch's training spikes in passes of whole electrodes, or of an electrode's piece.

        Call inside ``_float64_context()``. Every pass has the signature's
        ``block`` rows per block and its filled blocks rounded up to a power
        of two, at most the shape's ``pass_capacity`` (``_run_passes``, which
        splits an electrode with more blocks across passes), padded to a
        larger pass's of the runs as the shape's ``pass_padding`` pads it
        (``_padded_pass_sizes``), so the training E-steps of the runs'
        passes of one size share one compiled call.

        Parameters
        ----------
        electrodes : list of tuple of np.ndarray
            The batch's electrodes' spikes, as ``_spike_batch`` takes them.
        initial : list of _InitialFit
            The batch's electrodes' initial fits.
        n_channels : int
            Channels of the batch.
        shape : _EStepShape
            The batch signature's shapes.
        medians : sequence of np.ndarray or None
            The batch's electrodes' ``_median_marks``, taken once for its
            passes.

        Returns
        -------
        passes : tuple of _EStepPass
        """
        block = shape.block
        _, own_blocks = _e_step_blocks([len(values[0]) for values in electrodes], block)
        passes = []
        capacity = shape.pass_capacity[n_channels]
        for pieces, filled in _run_passes(own_blocks, capacity):
            n_blocks = shape.pass_padding[n_channels][filled]
            # Each piece's spikes: a split electrode's blocks in this pass.
            rows = {
                position: slice(first * block, (first + count) * block)
                for position, first, count in pieces
            }
            positions = tuple(rows)
            spikes, layout = _spike_batch(
                [
                    tuple(values[rows[position]] for values in electrode)
                    if position in rows
                    else None
                    for position, electrode in enumerate(electrodes)
                ],
                n_channels,
                medians,
                block=block,
                n_blocks=n_blocks,
                float32_marks=False,
            )
            # The pass is centred by its terms (``_batch_e_step_inputs``),
            # of its signature's electrodes, so that the passes of the
            # runs' batches of other electrode counts share its compiled call.
            spikes = spikes._replace(pivot=None)
            # The layout holds the float64 marks, of the mark M-step's sums
            # and, rounded, of the scoring.
            counts = _count_layout(
                [
                    (
                        _ElectrodeEvents(
                            *(
                                values[rows[position]]
                                for values in initial[position].events
                            )
                        ),
                        initial[position].marks_whitened[rows[position]],
                    )
                    for position in positions
                ],
                self.prepared.sample_cells,
                self.prepared.n_position_cells,
                block,
                n_blocks,
                n_channels,
            )
            passes.append(_EStepPass(spikes, counts, layout, positions))
        return tuple(passes)

    def _spike_cells(
        self, left: np.ndarray, right: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Position cells of the spikes' bracketing samples (0 when none exist)."""
        if self.prepared.sample_cells.size:
            return (
                self.prepared.sample_cells[np.maximum(left, 0)],
                self.prepared.sample_cells[np.maximum(right, 0)],
            )
        zeros = np.zeros(len(left), dtype=np.int64)
        return zeros, zeros

    def _select_log_rate_prior(self, statistics: list[_ElectrodeStatistics]) -> None:
        """Select the smoothness prior by REML and fix it for the rest of EM.

        The prior is chosen once, from the position-cell counts of
        ``statistics``, so every M-step refits under the same penalty and the
        generalized-EM objective stays fixed.
        """
        selection = rate_map_prior.select_log_rate_prior(
            self.prepared,
            self._environment,
            np.asarray(self._cell_count_matrix(statistics)),
            cast(float, self._reml_prior_std),
        )
        predict_matrix = np.asarray(self.prepared.emission_predict_matrix)
        penalty_matrix = _validate_penalty_matrix(
            rate_map_prior.rate_map_penalty_matrix(
                self.prepared.emission_design_info,
                self._environment,
                predict_matrix,
                selection.log_rate_smoothness_length,
                cast(float, self._reml_prior_std),
                selection.log_rate_smoothness_std,
            ),
            predict_matrix.shape[1],
        )
        self.prepared = dataclasses.replace(
            self.prepared, penalty_matrix=penalty_matrix, l2_penalty=0.0
        )
        self.log_rate_prior_selection = selection

    def _electrode_statistics(
        self, events: _ElectrodeEvents, responsibilities: tuple[np.ndarray, np.ndarray]
    ) -> _ElectrodeStatistics:
        """M-step statistics of one electrode from its host responsibilities."""
        cell_counts, mass = _soft_counts_and_mass(
            events,
            responsibilities,
            self.prepared.sample_cells,
            self.prepared.n_position_cells,
        )
        return _ElectrodeStatistics(
            cell_counts=cell_counts,
            mass=mass,
            responsibilities=responsibilities,
        )

    def _cell_count_matrix(
        self, statistics: list[_ElectrodeStatistics] | list[_BatchStatistics]
    ) -> np.ndarray | jax.Array:
        """float64 position-cell counts of every rate map, (n_rate_maps, n_cells).

        On the device where the E-step left the counts there
        (``_BatchStatistics``), so they reach the rate-map fit without a
        read-back; NumPy otherwise.
        """
        n_components = [template.n_components for template in self._templates]
        if isinstance(statistics[0], _BatchStatistics):
            rows = tuple(
                (b, position, n)
                for (b, position), n in zip(
                    self._batch_positions, n_components, strict=True
                )
            )
            with _float64_context():
                return cast(
                    jax.Array,
                    _device_count_matrix(
                        tuple(
                            cast(_BatchStatistics, stats).cell_counts
                            for stats in statistics
                        ),
                        rows,
                    ),
                )
        return np.concatenate(
            [
                np.asarray(
                    cast(_ElectrodeStatistics, stats).cell_counts[:, :n],
                    dtype=np.float64,
                ).T
                for stats, n in zip(statistics, n_components, strict=True)
            ],
            axis=0,
        )

    def component_mass(self, fit_idx: int) -> np.ndarray:
        """float64 share-weighted responsibility mass of a fitted electrode's components.

        From the last E-step.
        """
        statistics = self._e_step_statistics
        mass: np.ndarray | jax.Array
        if isinstance(statistics[0], _BatchStatistics):
            b, position = self._batch_positions[fit_idx]
            mass = cast(_BatchStatistics, statistics[b]).mass[position]
        else:
            mass = cast(_ElectrodeStatistics, statistics[fit_idx]).mass
        return np.asarray(
            mass[: self._templates[fit_idx].n_components], dtype=np.float64
        )

    def _fit_rate_maps(
        self,
        statistics: list[_ElectrodeStatistics] | list[_BatchStatistics],
        *,
        warm_start: bool,
        max_steps: int | None,
        warn: bool,
    ) -> None:
        if not self.fitted_indices:
            n_coef = int(self.prepared.emission_predict_matrix.shape[1])
            self.coefficients = np.zeros((0, n_coef), dtype=np.float32)
            self.cell_rates = np.zeros(
                (self.prepared.n_position_cells, 0), dtype=np.float32
            )
            return
        init_coef = self.coefficients if warm_start else None
        coef = fit_prepared_rate_maps(
            self.prepared,
            self._cell_count_matrix(statistics),
            initial_coefficients=init_coef,
            max_steps=max_steps,
            warn_on_nonconvergence=warn,
        )
        self.coefficients = np.asarray(coef)
        # Stay on the device: the E-step reads them there.
        self.cell_rates = glm_rates(self.prepared.emission_design_matrix, coef)

    def interior_rates(self) -> np.ndarray:
        """float32 rates of the rate maps at the interior bins, (n_interior_bins, n_rate_maps)."""
        if not self.fitted_indices:
            n_bins = int(self.prepared.emission_predict_matrix.shape[0])
            return np.zeros((n_bins, 0), dtype=np.float32)
        return np.asarray(
            glm_rates(
                self.prepared.emission_predict_matrix, jnp.asarray(self.coefficients)
            )
        )

    def rate_caps(self) -> np.ndarray:
        """Each rate map's largest rate over this run's training positions, in Hz."""
        return training_rate_caps(self.cell_rates, self.prepared.cell_weight)

    def converge_rate_maps(self) -> None:
        """Solve the rate maps to full GLM convergence at the last E-step's statistics."""
        self._fit_rate_maps(
            self._e_step_statistics, warm_start=True, max_steps=None, warn=True
        )
        self._current_vector = None
        self._e_step_result = None

    def _on_device(self) -> _DeviceMixtures:
        """Return the batches' mixtures on the device, uploaded from the host if needed."""
        if self._device_mixtures is None:
            with _float64_context():
                parameters = [
                    _batch_parameters(
                        [self.fitted[i] for i in batch.fit_indices],
                        batch.columns.shape[1],
                        batch.n_channels,
                    )
                    for batch in self.batches
                ]
                orthonormal = [
                    _orthonormal_bases(p.basis, p.support_mask) for p in parameters
                ]
            self._device_mixtures = _DeviceMixtures(
                parameters, self._full_rank_scoring(jax.device_get(orthonormal)), None
            )
        return self._device_mixtures

    def _full_rank_scoring(
        self, orthonormal: list[np.ndarray]
    ) -> list[tuple[bool, ...]]:
        """``_DeviceMixtures.full_rank_scoring`` from ``_orthonormal_bases``'s flags."""
        return [
            tuple(batch.full_rank_eligible and bool(flag) for flag in flags)
            for batch, flags in zip(self.batches, orthonormal, strict=True)
        ]

    def _read_device_mixtures(self) -> list[ProbeMarkMixture]:
        """Read the device M-step's mixtures back to the host."""
        mixtures = list(self._templates)
        device = cast(_DeviceMixtures, self._device_mixtures)
        parameters, masses = jax.device_get((device.parameters, device.m_step_mass))
        for batch, values, mass in zip(self.batches, parameters, masses, strict=True):
            for position, fit_idx in enumerate(batch.fit_indices):
                mixtures[fit_idx] = _host_mixture(
                    self._templates[fit_idx], values, mass, position
                )
        return mixtures

    def evaluate(self) -> None:
        """Record the penalized & validation LL at the current parameters.

        Runs the exact split-position E-step unless it already ran at them.
        """
        if not self.fitted_indices:
            return
        if self._e_step_result is None:
            self._e_step()
        validation = self._validation_e_step() if self._val_data is not None else None
        train_ll = self._penalized_log_likelihood()
        self.train_log_likelihood.append(train_ll / max(self.total_spike_weight, 1.0))
        if validation is not None:
            outputs, expected = validation
            host, val_expected = jax.device_get((outputs, expected))
            _refuse_unscorable(
                sum(int(np.sum(out[1])) for out in host if out is not None)
            )
            electrode_ll = [0.0] * len(self.fitted_indices)
            for batch, out in zip(self.batches, host, strict=True):
                if batch.validation is None:
                    continue
                for fit_idx, value in zip(
                    batch.fit_indices,
                    _electrode_log_likelihoods(out[0], batch.validation[1]),
                    strict=True,
                ):
                    electrode_ll[fit_idx] = value
            nats = _sum_in_order(electrode_ll) - float(val_expected)
            self.validation_nats.append(nats)
            val_spikes = cast(dict[str, Any], self._val_data)["spikes"]
            self.validation_log_likelihood.append(nats / max(float(val_spikes), 1.0))

    def _validation_e_step(
        self,
    ) -> tuple[list[tuple[jax.Array, jax.Array] | None], jax.Array]:
        """Start the validation spikes' E-step: per-block LL and the expected count."""
        mixtures = self._on_device()
        val_data = cast(dict[str, Any], self._val_data)
        # Prediction clamps each map at its largest rate over the cells it was
        # trained on, so the held-out score is of the clamped maps: a map's
        # extrapolation above that at cells only the held-out block visits
        # does not count for or against an iteration.
        val_rates = capped_rates(jnp.asarray(self.cell_rates), self.rate_caps())
        with _float64_context():
            outputs = [
                None
                if batch.validation is None
                else _e_step_batch(
                    batch.validation[0],
                    batch_parameters,
                    _batch_log_rates(val_rates, batch.columns),
                    # Each block picks its electrode's form on the device.
                    np.array(full_rank),
                    all_full_support=batch.all_full_support,
                    full_rank_eligible=batch.full_rank_eligible,
                    tail_df=batch.tail_df,
                )
                for batch, batch_parameters, full_rank in zip(
                    self.batches,
                    mixtures.parameters,
                    mixtures.full_rank_scoring,
                    strict=True,
                )
            ]
            expected = _expected_count(val_rates, val_data["cell_exposure"])
        return outputs, expected

    def _e_step(self) -> None:
        """Start the exact split-position E-step: M-step statistics and penalized LL.

        With the M-step's statistics on the device ``_device_e_step``,
        otherwise ``_host_e_step``. ``_penalized_log_likelihood`` reads back
        the log likelihoods.
        """
        mixtures = self._on_device()
        with _float64_context():
            log_likelihoods, statistics = (
                self._device_e_step(mixtures)
                if self._device_statistics
                else self._host_e_step(mixtures)
            )
            expected = _expected_count(self.cell_rates, self._cell_exposure)
        self._e_step_statistics = statistics
        self._e_step_result = (
            log_likelihoods,
            expected,
            self.prepared.coefficient_penalty(self.coefficients),
        )

    def _device_e_step(
        self, mixtures: _DeviceMixtures
    ) -> tuple[list[tuple[Any, _BatchLayout, tuple[int, ...]]], list[Any]]:
        """One queued device call per pass (``_pass_e_step``), which returns the statistics.

        Call inside ``_float64_context()``. Returns, per call, its per-block
        log likelihoods and unscorable count, its layout and its
        electrodes; and each batch's ``_BatchStatistics``. The
        responsibilities never leave the device.
        """
        log_likelihoods: list[tuple[Any, _BatchLayout, tuple[int, ...]]] = []
        statistics: list[Any] = []
        for batch, batch_parameters, full_rank, passes, pivot, n_electrodes in zip(
            self.batches,
            mixtures.parameters,
            mixtures.full_rank_scoring,
            self._passes,
            self._pivots,
            self._pass_electrodes,
            strict=True,
        ):
            # A pass whose electrodes do not all take the full-rank densities
            # takes the Woodbury ones, which are the same densities in
            # another rounding.
            pass_full_rank = [
                all(full_rank[position] for position in e_step_pass.positions)
                for e_step_pass in passes
            ]
            terms, sums = _batch_e_step_inputs(
                self.cell_rates,
                batch.columns,
                pivot,
                batch_parameters,
                all_full_support=batch.all_full_support,
                full_rank=any(pass_full_rank),
                n_electrodes=n_electrodes,
            )
            for e_step_pass, pass_rank in zip(passes, pass_full_rank, strict=True):
                log_likelihood, n_unscorable, sums = _pass_e_step(
                    e_step_pass.spikes,
                    e_step_pass.counts,
                    terms if pass_rank else terms._replace(projections=None),
                    sums,
                    all_full_support=batch.all_full_support,
                    full_rank=pass_rank,
                    tail_df=batch.tail_df,
                )
                log_likelihoods.append(
                    (
                        (log_likelihood, n_unscorable),
                        e_step_pass.layout,
                        batch.fit_indices,
                    )
                )
            statistics.append(sums)
        return log_likelihoods, statistics

    def _host_e_step(
        self, mixtures: _DeviceMixtures
    ) -> tuple[list[tuple[Any, _BatchLayout, tuple[int, ...]]], list[Any]]:
        """One call per electrode (``_electrode_e_step``), its statistics taken on the host.

        Call inside ``_float64_context()``. Each electrode's
        responsibilities are read back, and its statistics computed, before
        the next electrode's call, so the device holds one electrode's at a
        time. Returns as ``_device_e_step``, with each electrode's
        ``_ElectrodeStatistics``.
        """
        log_likelihoods: list[tuple[Any, _BatchLayout, tuple[int, ...]]] = []
        statistics: list[Any] = [None] * len(self.fitted_indices)
        for batch, batch_parameters, full_rank in zip(
            self.batches,
            mixtures.parameters,
            mixtures.full_rank_scoring,
            strict=True,
        ):
            electrode_parameters, electrode_log_rates = _electrode_inputs(
                batch_parameters, self.cell_rates, batch.columns
            )
            for fit_idx, *inputs, electrode_full_rank in zip(
                batch.fit_indices,
                electrode_parameters,
                electrode_log_rates,
                full_rank,
                strict=True,
            ):
                output = self._host_responsibilities(
                    fit_idx,
                    _electrode_e_step(
                        self._spikes[fit_idx],
                        *inputs,
                        all_full_support=batch.all_full_support,
                        full_rank=electrode_full_rank,
                        tail_df=batch.tail_df,
                    ),
                )
                # Kept as float32 on the host: every use promotes them
                # exactly to float64, and converting first would double the
                # transfer.
                statistics[fit_idx] = self._electrode_statistics(
                    self.events[fit_idx], (output[2], output[3])
                )
                log_likelihoods.append((output[:2], self._layouts[fit_idx], (fit_idx,)))
        return log_likelihoods, statistics

    def _host_responsibilities(
        self, fit_idx: int, output: tuple[jax.Array, ...]
    ) -> tuple[np.ndarray, ...]:
        """Read back one electrode's ``_electrode_e_step`` output.

        Returns the per-block log likelihoods, the unscorable count and the
        left and right responsibilities, shape (n_spikes, n_components):
        without the skipped blocks, the padding rows and the padding
        components.
        """
        layout, template = self._layouts[fit_idx], self._templates[fit_idx]
        log_likelihood, n_unscorable, *sides = jax.device_get(
            (
                *output[:2],
                *(
                    side[: layout.n_blocks[0], :, : template.n_components]
                    for side in output[2:]
                ),
            )
        )
        return (
            log_likelihood,
            n_unscorable,
            *(side.reshape(-1, side.shape[2])[: layout.n_spikes[0]] for side in sides),
        )

    def _penalized_log_likelihood(self) -> float:
        """Penalized LL (nats) of the last E-step, reading back its results once."""
        if isinstance(self._e_step_result, tuple):
            calls, expected, penalty = self._e_step_result
            host, expected_count = jax.device_get(
                ([out for out, _, _ in calls], expected)
            )
            _refuse_unscorable(sum(int(out[1]) for out in host))
            # An electrode's sum over its calls' blocks: the calls without
            # it add 0, and one split across passes (``_run_passes``) adds
            # its pieces' sums in its blocks' order.
            electrode_ll = [0.0] * len(self.fitted_indices)
            for out, (_, layout, fit_indices) in zip(host, calls, strict=True):
                for fit_idx, value in zip(
                    fit_indices,
                    _electrode_log_likelihoods(out[0], layout),
                    strict=True,
                ):
                    electrode_ll[fit_idx] += value
            self._e_step_result = (
                _sum_in_order(electrode_ll) - float(expected_count) - penalty
            )
        return cast(float, self._e_step_result)

    def parameters(self) -> np.ndarray:
        """Return the run's parameters as one unconstrained float64 vector.

        Each electrode's mixture (log weights, means, log-Cholesky factors of
        the local covariances, log residual variances, silent-channel means)
        followed by the rate-map coefficients. The vector of the current
        state is cached, and the last few vectors' states are kept so that
        ``set_parameters`` restores them exactly.
        """
        if self._current_vector is None:
            vector = np.concatenate(
                [_mixture_to_vector(m) for m in self.fitted]
                + [np.asarray(self.coefficients, dtype=np.float64).ravel()]
            )
            self._current_vector = vector
            self._snapshots = [
                *self._snapshots[-2:],
                (vector, list(self.fitted), self.coefficients),
            ]
        return self._current_vector

    def set_parameters(self, vector: np.ndarray) -> None:
        """Set the state from a ``parameters`` vector (e.g. an extrapolated one).

        Covariances are projected onto the model's constraint set exactly as
        the mark M-step does (eigenvalue floor or factor-analysis rank).
        """
        saved = next((s for s in self._snapshots if s[0] is vector), None)
        if saved is not None:
            _, fitted, coefficients = saved
        else:
            fitted = []
            start = 0
            for mixture in self.fitted:
                size = _mixture_vector_size(mixture)
                fitted.append(
                    _vector_to_mixture(
                        vector[start : start + size],
                        mixture,
                        covariance_rank=self.covariance_rank,
                        mark_reg_covar=self.mark_reg_covar,
                    )
                )
                start += size
            coefficients = vector[start:].reshape(self.coefficients.shape)
            coefficients = coefficients.astype(self.coefficients.dtype)
        self.fitted = fitted
        self.coefficients = coefficients
        coef = jnp.asarray(coefficients)
        self.cell_rates = glm_rates(self.prepared.emission_design_matrix, coef)
        self._current_vector = vector
        self._e_step_result = None

    def _e_step_at(self, vector: np.ndarray) -> float:
        """Penalized LL (nats) at ``vector``, leaving the state there, E-step done."""
        if vector is not self._current_vector:
            self.set_parameters(vector)
        if self._e_step_result is None:
            self._e_step()
        return self._penalized_log_likelihood()

    def squarem_step(self, *, max_glm_steps: int) -> None:
        """One SQUAREM cycle of the generalized-EM map, leaving the E-step done.

        The map is ``step`` (warm-started, ``max_glm_steps`` GLM steps) from the
        E-step at its input; the objective is the penalized training LL, which
        the next map evaluation's E-step reuses.
        """

        def em_map(vector: np.ndarray) -> np.ndarray:
            self._e_step_at(vector)
            self.step(max_glm_steps=max_glm_steps, warn_glm=False)
            return self.parameters()

        start = self.parameters()
        cycle = squarem_cycle(
            start,
            self._e_step_at(start),
            em_map,
            self._e_step_at,
            self._steplength,
            tol=0.0,
        )
        self._e_step_at(cycle.parameters)
        self.squarem_steplengths.append(cycle.steplength)
        self.squarem_fallbacks += int(not cycle.extrapolated)

    def _variance_floor(self, mixture: ProbeMarkMixture) -> float:
        """Smallest covariance eigenvalue of the device mark M-step."""
        return 1.0 if mixture.noise_whitener is not None else self.mark_reg_covar

    def _device_m_step_applies(self, mixture: ProbeMarkMixture) -> bool:
        """Whether a device M-step can compute this mixture's M-step, given device sums.

        ``_device_m_step_batch`` covers full-covariance components without
        heavy tails, on full supports or on local ones (whose device sums
        need measured noise, ``_device_sums_apply``). A fit's bases have a
        column per support
        channel exactly when its ``covariance_rank`` is None or at least the
        support width.
        """
        return _full_rank_on_supports(mixture)

    def _device_sums_apply(self, mixture: ProbeMarkMixture) -> bool:
        """Whether the E-step's device sums are all this mixture's mark M-step needs.

        They are each component's mass, mark sums and scatter on its support
        (``_mark_moments_from_sums``). Heavy tails weigh each spike by its
        own distance, and without a noise whitener the noise variance of
        components on local supports is updated from the silent channels'
        residuals about their new mean, so those keep the responsibilities.
        """
        return mixture.tail_df is None and (
            mixture.noise_whitener is not None or mixture.all_full_support
        )

    def step(self, *, max_glm_steps: int | None, warn_glm: bool) -> None:
        """Apply one generalized-EM M-step (marks + warm-started GLM rate maps)."""
        if not self.fitted_indices:
            return

        def mark_step(
            marks_whitened: np.ndarray,
            ev: _ElectrodeEvents,
            stats: _ElectrodeStatistics,
            mixture: ProbeMarkMixture,
        ) -> ProbeMarkMixture:
            resp_l, resp_r = cast(tuple[np.ndarray, np.ndarray], stats.responsibilities)
            # Combine split-position responsibilities using exact endpoint shares.
            gamma = ev.left_share[:, None] * resp_l + ev.right_share[:, None] * resp_r
            resp_mark = gamma / np.maximum(ev.total_weight[:, None], 1e-300)
            return _mark_m_step(
                marks_whitened,
                ev.total_weight,
                resp_mark,
                mixture,
                covariance_rank=self.covariance_rank,
                mark_reg_covar=self.mark_reg_covar,
            )

        # The device M-step runs only where the E-step's spikes live on an
        # accelerator; on the CPU the threaded float64 host M-step is faster.
        statistics = self._e_step_statistics
        if self._device_mark_m_step:
            # From the float64 sums the E-step computed on the device.
            updated, masses, orthonormal = [], [], []
            for batch, batch_parameters, batch_statistics in zip(
                self.batches, self._on_device().parameters, statistics, strict=True
            ):
                with _float64_context():
                    values, mass, flags = _device_m_step_batch(
                        cast(_BatchStatistics, batch_statistics),
                        batch_parameters,
                        cast(jax.Array, batch.variance_floor),
                        all_full_support=batch.all_full_support,
                    )
                updated.append(values)
                masses.append(mass)
                orthonormal.append(flags)
        elif self._device_statistics:
            # On the host, from the float64 sums the E-step computed on the
            # device.
            batch_sums = jax.device_get(
                [
                    (stats.mass, stats.first, stats.scatter)
                    for stats in cast(list[_BatchStatistics], statistics)
                ]
            )
            sums = [
                tuple(values[position] for values in batch_sums[b])
                for b, position in self._batch_positions
            ]
            self.fitted = _map_in_threads_on_default_device(
                lambda mixture, electrode_sums: _mark_update(
                    mixture,
                    _mark_moments_from_sums(mixture, *electrode_sums),
                    covariance_rank=self.covariance_rank,
                    mark_reg_covar=self.mark_reg_covar,
                ),
                self.fitted,
                sums,
            )
        else:
            self.fitted = _map_in_threads_on_default_device(
                mark_step,
                self._marks_whitened,
                self.events,
                statistics,
                self.fitted,
            )
            # That was the responsibilities' last use: without them the next
            # E-step's are not on the host together with these.
            statistics = self._e_step_statistics = [
                stats._replace(responsibilities=None)
                for stats in cast(list[_ElectrodeStatistics], statistics)
            ]
        self._fit_rate_maps(
            statistics,
            warm_start=True,
            max_steps=max_glm_steps,
            warn=warn_glm,
        )
        if self._device_mark_m_step:
            if self._fitted is not None:
                self._templates = self._fitted
            self._fitted = None
            # The flags are read once the rate-map fit has waited for the
            # device, which ran the mark M-step before it.
            self._device_mixtures = _DeviceMixtures(
                updated, self._full_rank_scoring(jax.device_get(orthonormal)), masses
            )
        self.n_map_evaluations += 1
        self._current_vector = None
        self._e_step_result = None


def _fit_initial_mixtures(runs: list[_EMRun]) -> None:
    """Fit the runs' initial mark mixtures on one thread pool.

    The fits (and each electrode's iteration-0 statistics) are independent,
    and each run's would be bounded by its slowest electrode's, so pooling
    every run's electrodes overlaps the runs (on an accelerator, at most
    ``_ACCELERATOR_INITIAL_FITS`` fits at once). On an accelerator the fits
    (each electrode's, or each tile's) are padded to the widest of the
    fits whose widths round up to the same power of two (``shared_widths``),
    so they compile once per power of two, and fits of one width are not
    padded. Each run then holds its electrodes' fits (``initial``) in
    place of the spikes it collected, and the runs' shared training
    E-step shapes (``_e_step_shapes``).
    """
    # Decided here, not in the threads: the check creates an array, outside
    # their accelerator turns.
    on_accelerator = _default_device_is_accelerator()
    tasks = [(run, entry) for run in runs for entry in run.collected]
    task_runs = [run for run, _ in tasks]
    entries = [entry for _, entry in tasks]
    tiled = _map_in_threads_on_default_device(
        lambda run, entry: run.tile_marks(entry), task_runs, entries
    )
    padded_widths = shared_widths(
        width for marks in tiled for width in marks.fit_widths()
    )
    initial = _map_in_threads_on_default_device(
        lambda run, entry, marks: run.fit_initial_mixture(
            entry, marks, padded_widths, on_accelerator=on_accelerator
        ),
        task_runs,
        entries,
        tiled,
        max_workers=_ACCELERATOR_INITIAL_FITS if on_accelerator else None,
    )
    runs_initial = []
    first = 0
    for run in runs:
        runs_initial.append(initial[first : first + len(run.collected)])
        first += len(run.collected)
    shapes = _e_step_shapes(runs_initial)
    for run, fits in zip(runs, runs_initial, strict=True):
        run.initial = fits
        run.collected = []
        run.e_step_shapes = shapes


def _choose_em_iterations(
    runs: list[_EMRun],
    *,
    n_em_iterations: int,
    accelerate: bool,
    em_glm_steps: int,
    em_patience: int,
    em_tol: float,
) -> tuple[int, list[float], list[float], list[dict[str, Any]]]:
    """Choose the EM iteration count by running the inner validation runs in lockstep.

    Parameters
    ----------
    runs : list of _EMRun
        The validation runs, with their initial mixtures fitted
        (``_fit_initial_mixtures``).
    n_em_iterations : int
        Most iterations (map evaluations with SQUAREM) to run.
    accelerate : bool
        Whether each iteration is a SQUAREM cycle.
    em_glm_steps : int
        Rate-map GLM steps per M-step.
    em_patience : int
        Iterations without a better pooled validation log likelihood
        before stopping.
    em_tol : float
        Stop when every run's training log likelihood per spike gains less.

    Returns
    -------
    chosen_iterations : int
        The iteration with the highest pooled validation log likelihood (0
        when no run has a fitted electrode).
    validation_trace : list of float
        Pooled validation log likelihood per validation spike, by iteration.
    validation_seconds : list of float
        Seconds from the first E-step to each entry of ``validation_trace``.
    run_diagnostics : list of dict
        Each run's count of map evaluations, its traces and its SQUAREM record.
    """
    for run in runs:
        run.start()
    active_runs = [r for r in runs if r.fitted]
    if not active_runs:
        return 0, [], [], []
    em_start = time.perf_counter()
    for run in active_runs:
        run.evaluate()
    pooled_spikes = max(
        sum(
            float(r._val_data["spikes"]) for r in active_runs if r._val_data is not None
        ),
        1.0,
    )
    pooled0 = sum(r.validation_nats[-1] for r in active_runs)
    validation_trace = [pooled0 / pooled_spikes]
    validation_seconds = [time.perf_counter() - em_start]
    best_iter = 0
    best_val = pooled0
    stale = 0
    for iteration in range(1, n_em_iterations + 1):
        if (
            accelerate
            and max(r.n_map_evaluations for r in active_runs) >= n_em_iterations
        ):
            break
        for run in active_runs:
            if accelerate:
                run.squarem_step(max_glm_steps=em_glm_steps)
            else:
                run.step(max_glm_steps=em_glm_steps, warn_glm=False)
            run.evaluate()
        pooled = sum(r.validation_nats[-1] for r in active_runs)
        validation_trace.append(pooled / pooled_spikes)
        validation_seconds.append(time.perf_counter() - em_start)
        if pooled > best_val + 1e-9:
            best_val = pooled
            best_iter = iteration
            stale = 0
        else:
            stale += 1
        gains = [
            r.train_log_likelihood[-1] - r.train_log_likelihood[-2]
            for r in active_runs
            if len(r.train_log_likelihood) >= 2
        ]
        if stale >= em_patience or (gains and all(g < em_tol for g in gains)):
            break
    run_diagnostics = [
        {
            "n_map_evaluations": int(r.n_map_evaluations),
            "train_log_likelihood": [float(v) for v in r.train_log_likelihood],
            "validation_log_likelihood": [
                float(v) for v in r.validation_log_likelihood
            ],
            "squarem_steplengths": r.squarem_steplengths,
            "squarem_fallbacks": r.squarem_fallbacks,
        }
        for r in active_runs
    ]
    return best_iter, validation_trace, validation_seconds, run_diagnostics


def _log_component_density_whitened(
    mixture: ProbeMarkMixture, marks_whitened: np.ndarray
) -> np.ndarray:
    """Evaluate exact component log-densities ``(N, K)`` in float64 on whitened marks."""
    n_spikes, n_ch = marks_whitened.shape
    n_comp = mixture.n_components
    inv_std = 1.0 / np.sqrt(mixture.noise_variance)
    log_det_psi_tot = float(np.sum(np.log(mixture.noise_variance)))
    log_det_basis = np.sum(np.log(mixture.basis_variances), axis=1)
    inv_basis_var = 1.0 / mixture.basis_variances
    all_full = mixture.all_full_support
    tail_df = mixture.tail_df

    if not all_full:
        bg_std = (marks_whitened - mixture.background_mean[None, :]) * inv_std[None, :]
        bg_sq = bg_std * bg_std
    else:
        bg_sq = np.empty((0, 0), dtype=np.float64)

    if tail_df is None:
        log_norm = (
            -0.5 * (n_ch * np.log(2.0 * np.pi) + log_det_psi_tot)
            + mixture.log_det_whitener
        )
        log_dens = np.empty((n_spikes, n_comp), dtype=np.float64)
        for k in range(n_comp):
            mask_k = mixture.support_mask[k]
            ch_k = mixture.support_indices[k, mask_k]
            delta = (
                marks_whitened[:, ch_k] - mixture.means[k, mask_k][None, :]
            ) * inv_std[None, ch_k]
            q_k = mixture.basis[k, mask_k, :]
            proj = delta @ q_k
            resid = delta - proj @ q_k.T
            d2_loc = np.sum(resid * resid, axis=1) + np.sum(
                (proj * proj) * inv_basis_var[k][None, :], axis=1
            )
            if all_full:
                d2_out: np.ndarray | float = 0.0
            else:
                out_mask = np.ones(n_ch, dtype=bool)
                out_mask[ch_k] = False
                d2_out = np.sum(bg_sq[:, out_mask], axis=1)
            log_dens[:, k] = log_norm - 0.5 * (log_det_basis[k] + d2_loc + d2_out)
        return log_dens

    nu = float(tail_df)
    log_w_q, scales_q = _tail_scale_quadrature(nu)
    log_s_q = np.log(scales_q)
    if not all_full:
        off_terms = (
            log_w_q[None, None, :]
            + 0.5 * log_s_q[None, None, :]
            - 0.5 * bg_sq[:, :, None] * scales_q[None, None, :]
        )
        per_ch_log = logsumexp(off_terms, axis=2)
    else:
        per_ch_log = np.empty((0, 0), dtype=np.float64)
    log_norm = (
        -0.5 * (n_ch * np.log(2.0 * np.pi) + log_det_psi_tot) + mixture.log_det_whitener
    )
    log_dens = np.empty((n_spikes, n_comp), dtype=np.float64)
    for k in range(n_comp):
        mask_k = mixture.support_mask[k]
        ch_k = mixture.support_indices[k, mask_k]
        c_loc_k = float(len(ch_k))
        delta = (marks_whitened[:, ch_k] - mixture.means[k, mask_k][None, :]) * inv_std[
            None, ch_k
        ]
        q_k = mixture.basis[k, mask_k, :]
        proj = delta @ q_k
        resid = delta - proj @ q_k.T
        d2_loc = np.sum(resid * resid, axis=1) + np.sum(
            (proj * proj) * inv_basis_var[k][None, :], axis=1
        )
        log_terms = (
            log_w_q[None, :]
            + 0.5 * c_loc_k * log_s_q[None, :]
            - 0.5 * d2_loc[:, None] * scales_q[None, :]
        )
        log_p_loc = logsumexp(log_terms, axis=1) - 0.5 * log_det_basis[k]
        if all_full:
            log_p_off: np.ndarray | float = 0.0
        else:
            out_mask = np.ones(n_ch, dtype=bool)
            out_mask[ch_k] = False
            log_p_off = np.sum(per_ch_log[:, out_mask], axis=1)
        log_dens[:, k] = log_norm + log_p_loc + log_p_off
    return log_dens


def _position_free_responsibilities(
    mixture: ProbeMarkMixture,
    marks_whitened: np.ndarray,
    log_mean_rate: float,
    log_background: np.ndarray,
) -> np.ndarray:
    """Position-free component responsibilities, sharing each spike with the background.

    The signal intensity of component ``k`` without position is the electrode's
    mean rate times ``w_k g_k(m)``, so ``r_ik = rate w_k g_k(m_i) / (rate sum_j
    w_j g_j(m_i) + beta q(m_i))``.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        The electrode's mark mixture.
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Marks as ``mixture.whiten_marks`` returns them.
    log_mean_rate : float
        Log mean rate of the electrode, in Hz.
    log_background : np.ndarray, shape (n_spikes,)
        Each spike's background log intensity ``log beta + log q(m)``.

    Returns
    -------
    responsibilities : np.ndarray, shape (n_spikes, n_components)
        Rows sum to each spike's signal share.
    """
    log_joint = (
        _log_component_density_whitened(mixture, marks_whitened)
        + np.log(np.maximum(mixture.weights, 1e-300))[None, :]
        + log_mean_rate
    )
    log_total = np.logaddexp(logsumexp(log_joint, axis=1), log_background)
    return cast(np.ndarray, np.exp(log_joint - log_total[:, None]))


def _position_free_statistics(
    mixture: ProbeMarkMixture,
    marks_whitened: np.ndarray,
    log_mean_rate: float,
    log_background: np.ndarray,
    events: _ElectrodeEvents,
    sample_cells: np.ndarray,
    n_cells: int,
    *,
    on_accelerator: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute iteration 0's position-cell counts and component masses.

    ``_soft_counts_and_mass`` of ``_position_free_responsibilities``, which
    are the same at both of a spike's bracketing samples.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        The electrode's mark mixture.
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Marks as ``mixture.whiten_marks`` returns them.
    log_mean_rate : float
        Log mean rate of the electrode, in Hz.
    log_background : np.ndarray, shape (n_spikes,)
        Each spike's background log intensity ``log beta + log q(m)``.
    events : _ElectrodeEvents
        The spikes' bracketing samples and shares.
    sample_cells : np.ndarray, shape (n_support_samples,)
        Position cell of each sample.
    n_cells : int
        Number of position cells.
    on_accelerator : bool
        Whether JAX's default device is an accelerator
        (``_default_device_is_accelerator``), decided by the caller: that
        check creates an array, which an initialization thread must not
        outside its accelerator turn.

    Returns
    -------
    cell_counts : np.ndarray, shape (n_cells, n_components)
    mass : np.ndarray, shape (n_components,)
        float64, as ``_soft_counts_and_mass`` returns them.

    Notes
    -----
    On an accelerator the responsibilities and their sums are computed
    there, in float64 (``_position_free_statistics_device``), and only the
    sums come back; they agree with the host's to float64 rounding.
    """
    if on_accelerator:
        return _position_free_statistics_device(
            mixture,
            marks_whitened,
            log_mean_rate,
            log_background,
            events,
            sample_cells,
            n_cells,
        )
    responsibilities = _position_free_responsibilities(
        mixture, marks_whitened, log_mean_rate, log_background
    )
    return _soft_counts_and_mass(
        events, (responsibilities, responsibilities), sample_cells, n_cells
    )


def _default_device_is_accelerator() -> bool:
    """Whether new arrays go to an accelerator.

    JAX's default device, a ``jax.default_device`` context's included:
    where ``_spike_batch`` uploads the E-step's spikes and the
    initialization's device paths run. Only on an accelerator does the
    E-step compute the M-step's statistics on the device (and, for
    full-covariance mixtures, the mark M-step run there); on the CPU the
    float64 host M-step, threaded over the electrodes, runs on the
    responsibilities instead because it is faster there.
    """
    return bool(_default_device().platform != "cpu")


@partial(jax.jit, static_argnames=("all_full_support", "tail_df", "n_cells"))
def _position_free_statistics_block(
    marks: jax.Array,
    parameters: _BatchParameters,
    log_weights: jax.Array,
    log_mean_rate: jax.Array,
    log_background: jax.Array,
    cells: jax.Array,
    cell_shares: jax.Array,
    shares: jax.Array,
    *,
    all_full_support: bool,
    tail_df: float | None,
    n_cells: int,
) -> tuple[jax.Array, jax.Array]:
    """One block of ``_position_free_statistics``: its spikes' cell counts and masses.

    In float64 when called inside ``_float64_context()`` with float64 inputs.
    ``parameters`` is the electrode's mixture, a one-electrode batch;
    padding components get no responsibility.

    Parameters
    ----------
    marks : jax.Array, shape (block, n_channels)
        Whitened marks, padded to the mixture's channels.
    parameters : _BatchParameters
        The electrode's mixture.
    log_weights : jax.Array, shape (n_components,)
        Log component weights.
    log_mean_rate : jax.Array, shape ()
        Log mean rate of the electrode, in Hz.
    log_background : jax.Array, shape (block,)
        Each spike's background log intensity.
    cells : jax.Array of int, shape (2, block)
        Position cell of each spike's left and right sample; ``n_cells``
        where it counts in no cell.
    cell_shares : jax.Array, shape (2, block)
        The spikes' left and right shares where they count in a cell, else 0.
    shares : jax.Array, shape (2, block)
        The spikes' left and right shares; 0 on padding rows.
    all_full_support, tail_df
        As ``_woodbury_log_density``'s.
    n_cells : int
        Number of position cells.

    Returns
    -------
    cell_counts : jax.Array, shape (n_cells, n_components)
    mass : jax.Array, shape (n_components,)
    """
    responsibilities = _position_free_responsibilities_block(
        marks,
        parameters,
        log_weights,
        log_mean_rate,
        log_background,
        all_full_support=all_full_support,
        tail_df=tail_df,
    )
    highest = jax.lax.Precision.HIGHEST
    # A one-hot product, not a scatter-add, so the sums do not vary from run
    # to run: cell n_cells is no column.
    spread = (
        jax.nn.one_hot(cells, n_cells, dtype=responsibilities.dtype)
        * (cell_shares[..., None])
    )
    cell_counts = jnp.einsum("sbc,bk->ck", spread, responsibilities, precision=highest)
    mass = jnp.matmul(shares.sum(axis=0), responsibilities, precision=highest)
    return cell_counts, mass


@partial(jax.jit, static_argnames=("all_full_support", "tail_df"))
def _position_free_responsibilities_block(
    marks: jax.Array,
    parameters: _BatchParameters,
    log_weights: jax.Array,
    log_mean_rate: jax.Array,
    log_background: jax.Array,
    *,
    all_full_support: bool,
    tail_df: float | None,
) -> jax.Array:
    """Compute one block of ``_position_free_responsibilities``.

    In float64 when called inside ``_float64_context()`` with float64 inputs.
    ``parameters`` is the electrode's mixture, a one-electrode batch;
    padding components get no responsibility.
    """
    p = jax.tree.map(lambda values: values[0], parameters)
    log_density = _woodbury_log_density(
        marks,
        p.means,
        p.basis,
        p.basis_variances,
        p.support_indices,
        p.support_mask,
        p.noise_variance,
        p.background_mean,
        p.is_component,
        all_full_support=all_full_support,
        tail_df=tail_df,
        is_channel=p.is_channel,
    )
    log_joint = log_density + p.log_det_whitener + log_weights[None, :] + log_mean_rate
    log_total = jnp.logaddexp(
        jax.scipy.special.logsumexp(log_joint, axis=1), log_background
    )
    return jnp.exp(log_joint - log_total[:, None])


def _padded_device_marks(
    mixture: ProbeMarkMixture, marks_whitened: np.ndarray, most_rows: int
) -> tuple[np.ndarray, int, int, int]:
    """Pad an electrode's whitened marks for a one-electrode device kernel.

    The spikes go through in blocks of ``most_rows`` rows, or one block
    padded to a power of two (``padded_spike_count``) when there are fewer,
    so electrodes with different spike counts share compiled kernels. The
    mixture's components are padded to one of a few sizes
    (``padded_tile_count``) and its channels to ``_shared_channel_count``,
    so mixtures of similar size share them too.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        The electrode's mark mixture.
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Marks as ``mixture.whiten_marks`` returns them.
    most_rows : int
        Most rows of a block; a power of two.

    Returns
    -------
    marks : np.ndarray, shape (n_padded, n_padded_channels)
        The marks, with zero padding rows and channels; ``n_padded`` is a
        multiple of ``block``.
    block : int
        Rows per block.
    n_components, n_channels : int
        The padded component and channel counts.
    """
    n_spikes = len(marks_whitened)
    block = padded_spike_count(min(n_spikes, most_rows), most_rows)
    n_padded = -(-n_spikes // block) * block
    n_components = padded_tile_count(mixture.n_components)
    n_channels = _shared_channel_count(mixture)
    marks = np.zeros((n_padded, n_channels))
    marks[:n_spikes, : mixture.n_channels] = marks_whitened
    return marks, block, n_components, n_channels


def _device_mixture(
    mixture: ProbeMarkMixture, n_components: int, n_channels: int
) -> tuple[_BatchParameters, jax.Array]:
    """Put the mixture on the device as a padded one-electrode batch, with its log weights.

    Call inside ``_float64_context()``: the log weights are float64, padded
    to ``n_components``.
    """
    log_weights = pad_rows(np.log(np.maximum(mixture.weights, 1e-300)), n_components)
    return (
        _batch_parameters([mixture], n_components, n_channels),
        jnp.asarray(log_weights, dtype=jnp.float64),
    )


def _position_free_statistics_device(
    mixture: ProbeMarkMixture,
    marks_whitened: np.ndarray,
    log_mean_rate: float,
    log_background: np.ndarray,
    events: _ElectrodeEvents,
    sample_cells: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``_position_free_statistics`` computed in float64 on the device.

    The parameters and results are ``_position_free_statistics``'s.

    Notes
    -----
    Padded by ``_padded_device_marks``, in blocks of at most
    ``_POSITION_FREE_BLOCK`` rows (fewer with many position cells:
    ``_POSITION_FREE_SPREAD_BYTES``); padding rows have no share. Each block's
    sums are one-hot products, and the blocks' sums are added in order, so
    they do not vary from run to run. Only the sums come back from the
    device. With more than ``_POSITION_FREE_ONE_HOT_MOST_CELLS`` position
    cells, whose one-hot products would take far more work than the spikes,
    the sums are ``_position_free_statistics_by_runs``'s instead.
    """
    if n_cells > _POSITION_FREE_ONE_HOT_MOST_CELLS:
        return _position_free_statistics_by_runs(
            mixture,
            marks_whitened,
            log_mean_rate,
            log_background,
            events,
            sample_cells,
            n_cells,
        )
    n_spikes = len(marks_whitened)
    most_rows = min(
        _POSITION_FREE_BLOCK,
        power_of_two_below(_POSITION_FREE_SPREAD_BYTES // (16 * n_cells)),
    )
    marks, block, n_components, n_channels = _padded_device_marks(
        mixture, marks_whitened, most_rows
    )
    n_padded = len(marks)
    background = pad_rows(np.asarray(log_background, dtype=np.float64), n_padded)
    cells = np.empty((2, n_padded), dtype=np.int32)
    cell_shares = np.empty((2, n_padded))
    shares = np.zeros((2, n_padded))
    for side, (sample, share) in enumerate(
        ((events.left, events.left_share), (events.right, events.right_share))
    ):
        cells[side], cell_shares[side] = _side_cells(
            sample, share, sample_cells, n_cells, n_padded
        )
        shares[side, :n_spikes] = share
    with _accelerator_turn(), _float64_context():
        parameters, log_weights = _device_mixture(mixture, n_components, n_channels)
        rate = jnp.asarray(log_mean_rate, dtype=jnp.float64)
        cell_counts = jnp.zeros((n_cells, n_components), dtype=jnp.float64)
        mass = jnp.zeros(n_components, dtype=jnp.float64)
        for start in range(0, n_padded, block):
            rows = slice(start, start + block)
            block_counts, block_mass = _position_free_statistics_block(
                jnp.asarray(marks[rows]),
                parameters,
                log_weights,
                rate,
                jnp.asarray(background[rows]),
                jnp.asarray(cells[:, rows]),
                jnp.asarray(cell_shares[:, rows]),
                jnp.asarray(shares[:, rows]),
                all_full_support=mixture.all_full_support,
                tail_df=mixture.tail_df,
                n_cells=n_cells,
            )
            cell_counts = cell_counts + block_counts
            mass = mass + block_mass
        cell_counts, mass = jax.device_get((cell_counts, mass))
    return (
        np.asarray(cell_counts)[:, : mixture.n_components],
        np.asarray(mass)[: mixture.n_components],
    )


@partial(jax.jit, static_argnames=("all_full_support", "tail_df"), donate_argnums=0)
def _position_free_run_block(
    sums: tuple[jax.Array, jax.Array],
    layout: _CountLayout,
    parameters: _BatchParameters,
    log_weights: jax.Array,
    log_mean_rate: jax.Array,
    log_background: jax.Array,
    *,
    all_full_support: bool,
    tail_df: float | None,
) -> tuple[jax.Array, jax.Array]:
    """Add one block of ``_position_free_statistics_by_runs`` to the counts and masses.

    In float64 when called inside ``_float64_context()`` with float64 inputs.
    ``parameters`` is the electrode's mixture, a one-electrode batch;
    padding components get no responsibility.

    Parameters
    ----------
    sums : tuple of jax.Array
        ``(cell_counts, mass)`` so far, as ``_add_counts`` takes them for
        one electrode, the masses of shape (n_components,).
    layout : _CountLayout
        The block's count layout: one block, its marks padded to the
        mixture's channels.
    parameters : _BatchParameters
        The electrode's mixture.
    log_weights : jax.Array, shape (n_components,)
        Log component weights.
    log_mean_rate : jax.Array, shape ()
        Log mean rate of the electrode, in Hz.
    log_background : jax.Array, shape (block,)
        Each spike's background log intensity.
    all_full_support, tail_df
        As ``_woodbury_log_density``'s.

    Returns
    -------
    sums : tuple of jax.Array
        ``(cell_counts, mass)`` with the block added.
    """
    responsibilities = _position_free_responsibilities_block(
        layout.marks[0],
        parameters,
        log_weights,
        log_mean_rate,
        log_background,
        all_full_support=all_full_support,
        tail_df=tail_df,
    )
    # A spike's responsibilities are the same at both bracketing samples.
    index = jnp.asarray(0)
    counts, mass = _add_counts(
        (sums[0], sums[1][None]),
        _block_counts(responsibilities, responsibilities, layout, index),
        layout,
        index,
        0,
    )
    return counts, mass[0]


def _position_free_statistics_by_runs(
    mixture: ProbeMarkMixture,
    marks_whitened: np.ndarray,
    log_mean_rate: float,
    log_background: np.ndarray,
    events: _ElectrodeEvents,
    sample_cells: np.ndarray,
    n_cells: int,
) -> tuple[np.ndarray, np.ndarray]:
    """``_position_free_statistics_device`` summed by cell runs, for many position cells.

    The parameters and results are ``_position_free_statistics``'s.

    Notes
    -----
    Padded by ``_padded_device_marks``, in blocks of ``_POSITION_FREE_BLOCK``
    rows; padding rows have no share. Each block's sums are the E-step's
    (``_count_layout``, ``_block_counts``, ``_add_counts``): each cell's entries are summed
    in sorted order, so the work does not grow with the position cells, and
    the blocks are added in order, so the sums do not vary from run to run.
    Only the sums come back from the device.
    """
    marks, block, n_components, n_channels = _padded_device_marks(
        mixture, marks_whitened, _POSITION_FREE_BLOCK
    )
    n_padded = len(marks)
    background = pad_rows(np.asarray(log_background, dtype=np.float64), n_padded)
    with _accelerator_turn(), _float64_context():
        parameters, log_weights = _device_mixture(mixture, n_components, n_channels)
        rate = jnp.asarray(log_mean_rate, dtype=jnp.float64)
        sums = (
            jnp.zeros((n_cells + 2 * block, n_components), dtype=jnp.float64),
            jnp.zeros(n_components, dtype=jnp.float64),
        )
        for start in range(0, n_padded, block):
            rows = slice(start, start + block)
            sums = _position_free_run_block(
                sums,
                _count_layout(
                    [
                        (
                            _ElectrodeEvents(*(values[rows] for values in events)),
                            marks[rows],
                        )
                    ],
                    sample_cells,
                    n_cells,
                    block,
                    1,
                    n_channels,
                ),
                parameters,
                log_weights,
                rate,
                jnp.asarray(background[rows]),
                all_full_support=mixture.all_full_support,
                tail_df=mixture.tail_df,
            )
        # Only the cells' and the mixture's own rows come back: the scratch
        # rows past ``n_cells`` would otherwise stay held by the result.
        cell_counts, mass = jax.device_get(
            (sums[0][:n_cells, : mixture.n_components], sums[1][: mixture.n_components])
        )
    return np.asarray(cell_counts), np.asarray(mass)


@partial(jax.jit, static_argnames=("all_full_support",))
def _best_component_distance_block(
    marks: jax.Array,
    parameters: _BatchParameters,
    log_weights: jax.Array,
    *,
    all_full_support: bool,
) -> jax.Array:
    """Compute one block of ``_best_component_distance_device``.

    In float64 when called inside ``_float64_context()`` with float64 inputs.
    ``parameters`` is the electrode's Gaussian mixture, a one-electrode
    batch; padding components are never the best.
    """
    p = jax.tree.map(lambda values: values[0], parameters)
    dtype = marks.dtype
    log_density = _woodbury_log_density(
        marks,
        p.means,
        p.basis,
        p.basis_variances,
        p.support_indices,
        p.support_mask,
        p.noise_variance,
        p.background_mean,
        p.is_component,
        all_full_support=all_full_support,
        is_channel=p.is_channel,
    )
    best = jnp.argmax(log_density + p.log_det_whitener + log_weights[None, :], axis=1)
    log_best = jnp.take_along_axis(log_density, best[:, None], axis=1)[:, 0]
    log_norm = _channel_log_norm(marks.shape[1], p.is_channel, dtype) - jnp.asarray(
        0.5, dtype=dtype
    ) * jnp.sum(jnp.log(p.noise_variance))
    log_det_basis = jnp.sum(jnp.log(p.basis_variances), axis=1)
    return jnp.asarray(-2.0, dtype=dtype) * (log_best - log_norm) - log_det_basis[best]


def _best_component_distance_device(
    mixture: ProbeMarkMixture, marks: np.ndarray
) -> np.ndarray:
    """``_best_component_distance`` of the mark-stationarity check, on the device.

    The squared Mahalanobis distance of each mark to its best component
    (largest weighted density), from the float64 densities of the fit's
    Woodbury kernel (``_woodbury_log_density``); equal to the host's to
    float64 rounding.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        A Gaussian mixture (``tail_df`` None).
    marks : np.ndarray, shape (n_spikes, n_channels)
        Marks in original units.

    Returns
    -------
    d2 : np.ndarray, shape (n_spikes,)

    Notes
    -----
    Padded by ``_padded_device_marks``, in blocks of at most
    ``_POSITION_FREE_BLOCK`` rows, so electrodes share compiled kernels.
    """
    n_spikes = len(marks)
    padded, block, n_components, n_channels = _padded_device_marks(
        mixture, mixture.whiten_marks(marks), _POSITION_FREE_BLOCK
    )
    with _accelerator_turn(), _float64_context():
        parameters, log_weights = _device_mixture(mixture, n_components, n_channels)
        parts = [
            _best_component_distance_block(
                jnp.asarray(padded[start : start + block]),
                parameters,
                log_weights,
                all_full_support=mixture.all_full_support,
            )
            for start in range(0, len(padded), block)
        ]
        return np.concatenate([np.asarray(part) for part in parts])[:n_spikes]


class ClusterlessProbeMixtureEncodingModel(ClusterlessEncodingModel, RateCapsKey):
    """The encoding model ``fit_clusterless_probe_mixture_encoding_model`` returns.

    Its keys are the encoding-model parameters of
    ``predict_clusterless_probe_mixture_log_likelihood``, documented there.
    """

    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis
    mark_mixtures: list[ProbeMarkMixture | None]
    rate_coefficients: list[np.ndarray | jax.Array | None]
    log_rate_maps: list[np.ndarray | None]
    summed_ground_process_intensity: np.ndarray
    spike_block_size: int
    max_candidate_components: int | None
    em_diagnostics: dict[str, Any]


def fit_clusterless_probe_mixture_encoding_model(
    position_time: ArrayLike,
    position: ArrayLike,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    environment: Environment,
    weights: ArrayLike | None = None,
    *,
    contact_positions: Sequence[ArrayLike | None] | ProbeGeometry | None = None,
    noise_covariances: Sequence[ArrayLike | None] | None = None,
    neighborhood_radius: float | None = None,
    max_local_channels: int | None = DEFAULT_MAX_LOCAL_CHANNELS,
    covariance_rank: int | None = None,
    tail_df: float | None = None,
    n_mark_components: int = 64,
    mark_weight_concentration: float | None = None,
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR,
    mark_fit_max_spikes: int = DEFAULT_MARK_FIT_MAX_SPIKES,
    mark_max_iter: int = 500,
    mark_tol: float = 1e-4,
    mark_random_state: int = 0,
    n_em_iterations: int = 100,
    em_validation_blocks: int = 4,
    em_validation_runs: int | None = None,
    em_patience: int = 5,
    em_tol: float = 1e-4,
    em_glm_steps: int = 2,
    em_acceleration: str | None = None,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    log_rate_smoothness_length: float | Literal["reml"] | None = None,
    log_rate_smoothness_std: float | None = None,
    rate_map_basis: RateMapBasis | None = None,
    n_rate_map_modes: int | None = None,
    spike_block_size: int = 1000,
    max_candidate_components: int | None = None,
    disable_progress_bar: bool = False,
    encoding_time_range: ArrayLike | None = None,
    valid_position_intervals: ArrayLike | None = None,
    _encoding_support: EncodingSupport | None = None,
) -> ClusterlessProbeMixtureEncodingModel:
    """Fit the probe-localized structured mark-mixture GLM encoding model.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
        Tracking timestamps in seconds.
    position : array_like, shape (n_time_position, n_position_dims)
        Animal position at each tracking sample.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Encoding spike times per electrode/shank.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_channels)
        Encoding spike waveform features (e.g. peak amplitudes) per electrode.
    environment : Environment
        Fitted spatial environment.
    weights : array_like, shape (n_time_position,), optional
        Per-sample weights (e.g. posterior state probabilities during EM), by
        default None (uniform).
    contact_positions : sequence of array_like or None, ProbeGeometry, or None, optional
        Per-electrode physical contact coordinates (each shape
        ``(n_channels, n_probe_dims)``), a ``ProbeGeometry`` whose
        ``shank_order`` names the shank of each electrode (required for more
        than one shank), or None (dense full-group support: every component
        spans every channel). Coordinates are in micrometers. Local supports
        keep the fit affordable on very many contacts but cost some position
        information where full support is affordable.
    noise_covariances : sequence of array_like or None, or None, optional
        Optional per-electrode measured channel noise covariance matrices (each
        shape ``(n_channels, n_channels)`` SPD with condition number at most
        1e6; see :func:`~non_local_detector.likelihoods.probe_geometry.validate_noise_covariance`).
        Applied via symmetric ZCA whitening. A common-average-referenced
        recording has a singular covariance and is refused: drop one channel
        of each referenced group or regularize the covariance. Effectively
        required for multi-contact shanks: without it the shared residual
        variance is learned from the spikes and absorbs correlated noise and
        neighbouring units' amplitudes, so a fit warns (``ParameterWarning``,
        once) when an electrode with more than 4 channels has none. When an
        electrode has both a noise covariance and ``contact_positions``, the
        fit also warns (``DataQualityWarning``, once per fit) if contacts far
        apart carry the same signal; see
        :func:`~non_local_detector.likelihoods.probe_geometry.find_copied_contacts`.
    neighborhood_radius : float or None, optional
        Physical contact radius for each component's local support ``S_k``, in
        micrometers. By default None (260 um, ``DEFAULT_NEIGHBORHOOD_RADIUS_UM``),
        a physical distance rather than a multiple of the pitch.
    max_local_channels : int or None, optional
        Maximum contacts in each component's local support ``S_k``, by default
        16. None keeps all contacts within ``neighborhood_radius``.
    covariance_rank : int or None, optional
        None (the default) gives each component an unconstrained full
        covariance on ``S_k``, floored only at ``mark_reg_covar`` (1.0 in
        whitened units). An integer ``r`` keeps the factor-analysis form
        ``Sigma_k = Psi + U_k U_k^T`` with rank ``min(r, len(S_k))``, so on
        ``S_k`` the covariance is never below the shared residual variance
        ``Psi``. The two agree when every component spans every channel (no
        ``contact_positions``, or a tetrode) and ``r`` is at least the
        channel count: both then fit the unconstrained full covariance. On
        local supports, ``r >= len(S_k)`` keeps all ``len(S_k)`` factors but
        also the ``Psi`` floor, so it does not behave like None.
    tail_df : float or None, optional
        Experimental. Heavy-tail degrees of freedom (must be strictly
        ``> 3.0`` when set, e.g. ``4.0``-``8.0``). When None (default), uses
        exact Gaussians. When set, models each component's local support
        ``S_k`` and each independent off-support channel with a 5-point
        Gamma-quantile Gaussian scale mixture, meant for complex-spike bursts,
        spike collisions, and overlapping MUA, while preserving exact
        normalization and exponential ``No-Spike`` tail dominance on every
        ray. A finite scale mixture is not a Student-t: its far tails are
        Gaussian (those of its widest scale).
    n_mark_components : int, optional
        Initial components per electrode, by default 64. Without tiling it
        is an upper bound. With ``contact_positions`` an electrode wider than
        one local neighborhood is split into probe tiles, and the components
        are distributed across the tiles with spikes in proportion to their
        spike weight, with at least 1 per tile, so an electrode with more
        active tiles than ``n_mark_components`` starts with one component per
        tile, more than ``n_mark_components``. On multi-contact probe shanks
        with waveform-PCA marks, 128 components can be worth trying, most of
        all at low detection thresholds, where there are many more spikes; on
        tetrodes 64 is enough. Fit time and memory grow roughly in proportion
        to the number of components, and components that no spikes claim are
        left near-empty.
    mark_weight_concentration : float or None, optional
        Dirichlet-process concentration for initialization, by default None.
    mark_reg_covar : float, optional
        Minimum residual noise variance floor in squared mark units when
        ``noise_covariances`` is not supplied (in ZCA-whitened coordinates the
        physical noise floor is fixed at 1.0), by default
        ``DEFAULT_GMM_REG_COVAR`` (1.0).
    mark_fit_max_spikes : int, optional
        Maximum spikes per electrode/tile used to initialize the mark mixture,
        by default 20,000. All spikes enter EM and rate maps.
    mark_max_iter : int, optional
        Maximum variational iterations during initialization, by default 500.
    mark_tol : float, optional
        Variational bound tolerance per weighted spike during initialization,
        by default 1e-4.
    mark_random_state : int, optional
        Seed for initialization subsampling and k-means, by default 0; the
        initial k-means runs single-threaded, so it does not depend on the
        machine's core count.
    n_em_iterations : int, optional
        Maximum joint generalized-EM iterations after iteration 0, by default
        100. Set 0 for pure two-stage fitting.
    em_validation_blocks : int, optional
        Number of contiguous equal-exposure inner validation blocks used to
        choose the EM iteration count, by default 4. Each block is scored
        under the fit to the other blocks with its rate maps clamped at that
        fit's ``rate_caps``, as prediction clamps them. Set 0 to run directly on
        all encoding data (useful for matched flat refits), stopping when the
        training gain per spike falls below ``em_tol``. With 1, or too little
        exposure to form 2 blocks, there is no inner validation either, and
        EM runs all ``n_em_iterations`` without early stopping.
    em_validation_runs : int or None, optional
        Experimental. Hold out only the first ``em_validation_runs`` of the
        ``em_validation_blocks`` blocks, one inner-validation fit each, by
        default None (every block). Each validation fit costs about one
        full-data fit, so 1 cuts the inner validation's cost by
        ``em_validation_blocks`` at the price of a noisier stopping choice.
    em_patience : int, optional
        Stop inner validation after this many consecutive iterations without
        validation improvement, by default 5.
    em_tol : float, optional
        Stopping tolerance on penalized training log-likelihood gain per
        weighted spike (nats), by default 1e-4.
    em_glm_steps : int, optional
        Warm-started damped Newton steps per intermediate EM iteration, by
        default 2. Iteration 0 and the final EM iteration solve to full GLM
        convergence.
    em_acceleration : {None, "squarem"}, optional
        Experimental. None (default) runs plain generalized EM. ``"squarem"``
        replaces each EM iteration by one SQUAREM cycle (Varadhan & Roland,
        2008; S3 steplength with the R ``SQUAREM`` package's monotonicity
        safeguard): two EM map evaluations, an extrapolation in unconstrained
        coordinates (log weights, log-Cholesky covariances, log residual
        variances, rate-map coefficients) projected onto the model's
        constraints, and one stabilizing map evaluation. Inner validation and
        ``em_tol`` then count cycles, ``n_em_iterations`` bounds each run's
        map evaluations, and the full-data run ends with one EM step that
        solves the rate maps to full GLM convergence.
    emission_knot_spacing : float, optional
        Requested spacing of rate-map spline knots in position units, by
        default ``sqrt(12.5) * 2``.
    log_rate_prior_std : float, optional
        Prior SD (nats) of each component's log-rate deviation from baseline,
        by default ``GLM_LOG_RATE_PRIOR_STD``.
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
        the units of the position data. About 10 cm (``10.0`` for positions in
        cm, ``0.1`` in metres) is a reasonable starting value on 2-D
        environments with sparse coverage.
        Every EM refit of the rate maps uses it and the EM objective
        subtracts it. ``"reml"`` selects ``ell`` and ``log_rate_smoothness_std`` together by
        restricted maximum likelihood, pooled over components, with
        ``log_rate_prior_std`` the scale of an exponential prior on the SD
        (see
        :func:`~non_local_detector.likelihoods.rate_map_prior.select_log_rate_prior`),
        once per EM run on its iteration-0 rate maps; the selection then stays
        fixed through EM and is recorded in ``em_diagnostics``.
    log_rate_smoothness_std : float, optional
        Marginal SD, in nats, of the Whittle-Matern term of the smoothness
        prior, by default None: ``log_rate_prior_std``. The ridge always uses
        ``log_rate_prior_std``. Needs a numeric ``log_rate_smoothness_length``.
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
    spike_block_size : int, optional
        Decode spikes scored per block at predict, by default 1000.
    max_candidate_components : int or None, optional
        An approximation for speed on electrodes with many components: at
        predict, score each decode spike against only this many components,
        those whose peak contacts are nearest the spike's peak contact (a
        static per-contact lookup table), by default None (score all K).
        Exact when it is at least an electrode's number of components;
        smaller values drop the other components from each spike's mark
        density and change the log likelihood. Requires ``contact_positions``
        for every electrode, because the table is defined by contact
        geometry. A model parameter, not an execution setting: a detector
        uses the value recorded at fit until it is refit.
    disable_progress_bar : bool, optional
        Stored for prediction's progress bars, by default False.
    encoding_time_range : array_like, shape (2,), optional
        Acquisition start/stop in seconds, replacing outer bounds of support.
    valid_position_intervals : array_like, shape (n_intervals, 2), optional
        Ordered, non-overlapping continuous tracking intervals in seconds.
    _encoding_support : EncodingSupport, optional
        Internal precomputed encoding support from detector.

    Returns
    -------
    encoding_model : ClusterlessProbeMixtureEncodingModel
        Fitted encoding model dict accepted by
        :func:`predict_clusterless_probe_mixture_log_likelihood`.

    Warns
    -----
    ParameterWarning
        Once, when an electrode with more than 4 channels has no
        ``noise_covariances``.
    DataQualityWarning
        For an electrode with no positive-weight encoding spikes. Also once,
        at the end of the fit, when an electrode's training marks have a
        transient span that does not fit the rest of the recording. This check
        uses each electrode's spikes with positive weight (counted once each),
        their times and marks, and its fitted mark mixture, never position. It
        cuts time into 60 s blocks from the start of the fit's time support,
        scores up to 600 random spikes (fixed seed) in each 30 s, and takes
        each scored spike's squared Mahalanobis distance, over all channels, to
        its best component (largest weighted density). A block with at least
        30 scored spikes and at least half its time in training is flagged
        when the binomial upper-tail probability of its count beyond the
        electrode's 99.9th percentile of that distance, at rate 0.001, is at
        most 1e-8. Electrodes with fewer than 1,000 training spikes are not
        checked, nor are fits with ``tail_df`` set, whose densities are not
        Gaussian, nor fits with soft ``weights`` (any weight strictly between
        0 and 1, by more than 1e-6 from both, such as a state probability);
        ``weights=None`` and a 0/1 training mask are checked. The check does
        not change the fit; if it fails, the warning says so and the fit is
        returned.
    """
    spike_block_size, max_candidate_components = _validate_predict_options(
        spike_block_size, max_candidate_components
    )
    validate_positive_int("n_mark_components", n_mark_components)
    validate_positive_int("mark_fit_max_spikes", mark_fit_max_spikes)
    validate_positive_int("mark_max_iter", mark_max_iter)
    validate_positive_int("em_patience", em_patience)
    validate_positive_int("em_glm_steps", em_glm_steps)
    validate_positive_int("covariance_rank", covariance_rank, allow_none=True)
    tail_df = _validate_tail_df(tail_df)
    rate_map_prior.validate_penalty_options(
        None,
        log_rate_smoothness_length,
        allow_reml=True,
        log_rate_smoothness_std=log_rate_smoothness_std,
    )
    validate_positive_int("max_local_channels", max_local_channels, allow_none=True)
    n_em_iterations = _validate_nonnegative_int("n_em_iterations", n_em_iterations)
    em_validation_blocks = _validate_nonnegative_int(
        "em_validation_blocks", em_validation_blocks
    )
    validate_positive_int("em_validation_runs", em_validation_runs, allow_none=True)
    if not (np.isfinite(mark_reg_covar) and mark_reg_covar > 0.0):
        msg = "mark_reg_covar must be finite and positive"
        raise ValidationError(msg, expected="> 0", got=repr(mark_reg_covar))
    if not (np.isfinite(mark_tol) and mark_tol > 0.0):
        msg = "mark_tol must be finite and positive"
        raise ValidationError(msg, expected="> 0", got=repr(mark_tol))
    if np.isnan(em_tol):
        msg = "em_tol must not be NaN"
        raise ValidationError(msg, got=repr(em_tol))
    if em_acceleration not in (None, "squarem"):
        msg = "em_acceleration must be None or 'squarem'"
        raise ValidationError(
            msg, expected="None or 'squarem'", got=repr(em_acceleration)
        )
    accelerate = em_acceleration == "squarem"

    position_time = as_array(position_time)
    spike_times_raw = as_arrays(spike_times)
    spike_marks_raw = as_arrays(spike_waveform_features)
    support, weights_arr, exposure_weights, position_arr = prepare_encoding_support(
        position_time,
        position,
        weights,
        encoding_time_range=encoding_time_range,
        valid_position_intervals=valid_position_intervals,
        _encoding_support=_encoding_support,
    )
    validate_population_lengths(
        "electrode",
        spike_times=spike_times_raw,
        spike_waveform_features=spike_marks_raw,
    )
    warn_if_no_encoding_exposure(
        exposure_weights, "Clusterless probe mixture", clusterless=True
    )

    host_times: list[np.ndarray] = []
    host_marks: list[np.ndarray] = []
    mark_dimensions: list[int] = []
    for electrode, (t_e, m_e) in enumerate(
        zip(spike_times_raw, spike_marks_raw, strict=True)
    ):
        validate_spike_feature_pair(t_e, m_e, electrode)
        t_np = np.asarray(t_e, dtype=np.float64)
        m_np = np.asarray(m_e, dtype=np.float64)
        host_times.append(t_np)
        host_marks.append(m_np)
        mark_dimensions.append(int(m_np.shape[1]))

    resolved_positions, resolved_covariances = resolve_probe_geometry(
        contact_positions, noise_covariances, mark_dimensions
    )
    missing_geometry = [
        electrode
        for electrode, positions in enumerate(resolved_positions)
        if positions is None
    ]
    if max_candidate_components is not None and missing_geometry:
        msg = (
            "max_candidate_components requires contact_positions for every "
            "electrode: the candidate table ranks components by the distance of "
            "their peak contact to the spike's peak contact"
        )
        raise ValidationError(
            msg,
            expected="contact positions for every electrode",
            got=f"none for electrodes {missing_geometry}",
            hint="Pass contact_positions, or set max_candidate_components=None "
            "to score every component.",
        )
    unmeasured_noise = [
        electrode
        for electrode, (n_channels, covariance) in enumerate(
            zip(mark_dimensions, resolved_covariances, strict=True)
        )
        if covariance is None and n_channels > _MAX_CHANNELS_WITHOUT_NOISE
    ]
    if unmeasured_noise:
        warnings.warn(
            f"Clusterless probe mixture: electrodes {unmeasured_noise} have more "
            f"than {_MAX_CHANNELS_WITHOUT_NOISE} channels and no "
            "noise_covariances, so the shared residual variance is learned from "
            "the spikes and absorbs correlated noise and neighbouring units. "
            "Pass measured noise covariances (from spike-free samples of the "
            "same recording) for multi-contact shanks.",
            ParameterWarning,
            stacklevel=user_stacklevel(),
        )
    # resolve_probe_geometry matched each electrode's contact positions to its
    # mark columns, so every covariance with positions is over the contacts.
    copied_contacts = []
    for electrode, (positions, covariance) in enumerate(
        zip(resolved_positions, resolved_covariances, strict=True)
    ):
        if positions is None or covariance is None:
            continue
        pairs, correlations, distances = find_copied_contacts(covariance, positions)
        if len(pairs):
            listed = ", ".join(
                f"{i} and {j} (r={r:.2f}, {d:.0f} um)"
                for (i, j), r, d in zip(pairs, correlations, distances, strict=True)
            )
            copied_contacts.append(f"electrode {electrode}: contacts {listed}")
    if copied_contacts:
        warnings.warn(
            "Clusterless probe mixture: contacts more than "
            f"{COPIED_CONTACT_MIN_DISTANCE_UM:.0f} um apart carry the same signal "
            "(noise correlation above "
            f"{COPIED_CONTACT_MIN_CORRELATION} after removing the shank "
            f"average): {'; '.join(copied_contacts)}. Possible causes are a "
            "channel-map error, bridged contacts, or pickup (such as line "
            "noise) that only some of the contacts share. The mixture can "
            "treat what the pair shares as real far-field structure of every "
            "unit. Check the channel map and the listed contacts' signals; if "
            "one contact of a pair is a copy of the other, drop one of them.",
            DataQualityWarning,
            stacklevel=user_stacklevel(),
        )

    is_track_interior = environment.is_track_interior_flat_
    interior_place_bin_centers = jnp.asarray(
        environment.place_bin_centers_[is_track_interior]
    )
    encoding_positions = environment.decoding_position(position_arr[support.indices])
    support_position = np.full(len(position_arr), -1, dtype=np.int64)
    support_position[support.indices] = np.arange(len(support.indices), dtype=np.int64)

    tile_kwargs: dict[str, Any] = {
        "neighborhood_radius": neighborhood_radius,
        "max_local_channels": max_local_channels,
    }
    init_kwargs: dict[str, Any] = {
        "n_mark_components": n_mark_components,
        "mark_weight_concentration": mark_weight_concentration,
        "mark_fit_max_spikes": mark_fit_max_spikes,
        "mark_max_iter": mark_max_iter,
        "mark_tol": mark_tol,
        "mark_random_state": mark_random_state,
        "tail_df": tail_df,
    }

    run_common: dict[str, Any] = {
        "environment": environment,
        "interior_place_bin_centers": interior_place_bin_centers,
        "support": support,
        "support_position": support_position,
        "encoding_positions": encoding_positions,
        "spike_times": host_times,
        "spike_marks": host_marks,
        "contact_positions": resolved_positions,
        "noise_covariances": resolved_covariances,
        "tile_kwargs": tile_kwargs,
        "init_kwargs": init_kwargs,
        "emission_knot_spacing": emission_knot_spacing,
        "log_rate_prior_std": log_rate_prior_std,
        "log_rate_smoothness_length": log_rate_smoothness_length,
        "log_rate_smoothness_std": log_rate_smoothness_std,
        "rate_map_basis": default_rate_map_basis(rate_map_basis, environment),
        "n_rate_map_modes": n_rate_map_modes,
        "covariance_rank": covariance_rank,
        "mark_reg_covar": mark_reg_covar,
    }

    # Choose EM iteration count by blocked inner validation when requested.
    validation_trace: list[float] = []
    chosen_iterations = n_em_iterations
    val_runs: list[_EMRun] = []
    if n_em_iterations > 0 and em_validation_blocks >= 2:
        block_masks = _contiguous_exposure_blocks(
            exposure_weights, em_validation_blocks
        )
        if len(block_masks) >= 2:
            block_masks = block_masks[:em_validation_runs]
            val_runs = [
                _EMRun(
                    **run_common,
                    weights=weights_arr,
                    exposure_weights=np.where(mask, 0.0, exposure_weights),
                    warn_empty=False,
                    train_sample_mask=~mask,
                    validation=(
                        weights_arr,
                        np.where(mask, exposure_weights, 0.0),
                        mask,
                    ),
                )
                for mask in block_masks
            ]
    # The full-data run, which runs for ``chosen_iterations`` generalized-EM
    # iterations after the inner validation; all runs' initial fits overlap.
    full_run = _EMRun(
        **run_common,
        weights=weights_arr,
        exposure_weights=exposure_weights,
        warn_empty=True,
        validation=None,
    )
    _fit_initial_mixtures([*val_runs, full_run])
    validated = bool(val_runs)
    validation_seconds: list[float] = []
    validation_run_diagnostics: list[dict[str, Any]] = []
    if validated:
        (
            chosen_iterations,
            validation_trace,
            validation_seconds,
            validation_run_diagnostics,
        ) = _choose_em_iterations(
            val_runs,
            n_em_iterations=n_em_iterations,
            accelerate=accelerate,
            em_glm_steps=em_glm_steps,
            em_patience=em_patience,
            em_tol=em_tol,
        )
    # The validation runs' spikes leave the host and the device before the
    # full-data run's are set up.
    del val_runs
    full_run.start()

    actual_iterations = 0
    full_start = time.perf_counter()
    train_seconds: list[float] = []
    if full_run.fitted and accelerate:
        full_run.evaluate()
        train_seconds.append(time.perf_counter() - full_start)
        while (
            actual_iterations < chosen_iterations
            if validated
            else full_run.n_map_evaluations < n_em_iterations
        ):
            full_run.squarem_step(max_glm_steps=em_glm_steps)
            full_run.evaluate()
            train_seconds.append(time.perf_counter() - full_start)
            actual_iterations += 1
            if (
                em_validation_blocks == 0
                and full_run.train_log_likelihood[-1]
                - full_run.train_log_likelihood[-2]
                < em_tol
            ):
                break
        if actual_iterations > 0:
            # Solve the rate maps to full GLM convergence at the final E-step.
            full_run.step(max_glm_steps=None, warn_glm=True)
            full_run.evaluate()
            train_seconds.append(time.perf_counter() - full_start)
    elif full_run.fitted:
        full_run.evaluate()
        train_seconds.append(time.perf_counter() - full_start)
        for iteration in range(1, chosen_iterations + 1):
            is_last = iteration == chosen_iterations
            full_run.step(
                max_glm_steps=None if is_last else em_glm_steps,
                warn_glm=is_last,
            )
            full_run.evaluate()
            train_seconds.append(time.perf_counter() - full_start)
            actual_iterations = iteration
            if (
                em_validation_blocks == 0
                and len(full_run.train_log_likelihood) >= 2
                and (
                    full_run.train_log_likelihood[-1]
                    - full_run.train_log_likelihood[-2]
                )
                < em_tol
            ):
                if not is_last:
                    # Solve the rate maps to full GLM convergence on early
                    # exit and redo the E-step, so the trace's last entry and
                    # the component masses are the returned model's.
                    full_run.converge_rate_maps()
                    full_run.train_log_likelihood.pop()
                    full_run.evaluate()
                    train_seconds[-1] = time.perf_counter() - full_start
                break

    # Prune dead components supported by fewer than _MIN_COMPONENT_SPIKES
    # (always retaining at least the strongest component per non-empty electrode).
    final_mixtures: list[ProbeMarkMixture | None] = []
    rate_coefficients: list[np.ndarray | jax.Array | None] = []
    log_rate_maps: list[np.ndarray | None] = []
    rate_caps: list[np.ndarray | None] = []
    # Each map is clamped at its largest rate over the training positions, so
    # no map extrapolates above it where the fit had no data.
    training_caps = full_run.rate_caps()
    capped_interior_rates = np.minimum(full_run.interior_rates(), training_caps)
    first = 0
    fit_pos = 0
    for mixture in full_run.mark_mixtures:
        if mixture is None:
            final_mixtures.append(None)
            rate_coefficients.append(None)
            log_rate_maps.append(None)
            rate_caps.append(None)
            continue
        k_count = mixture.n_components
        maps = slice(first, first + k_count)
        first += k_count
        counts = full_run.component_mass(fit_pos)
        fit_pos += 1
        keep = counts >= min(_MIN_COMPONENT_SPIKES, float(np.max(counts)))
        if not np.all(keep):
            w_kept = mixture.weights[keep]
            w_kept = w_kept / np.sum(w_kept)
            mixture = ProbeMarkMixture(
                weights=w_kept,
                means=mixture.means[keep],
                basis=mixture.basis[keep],
                basis_variances=mixture.basis_variances[keep],
                support_indices=mixture.support_indices[keep],
                support_mask=mixture.support_mask[keep],
                noise_variance=mixture.noise_variance,
                background_mean=mixture.background_mean,
                noise_whitener=mixture.noise_whitener,
                log_det_whitener=mixture.log_det_whitener,
                contact_positions=mixture.contact_positions,
                component_peak_channels=mixture.component_peak_channels[keep],
                tail_df=mixture.tail_df,
            )
            coef_e = full_run.coefficients[maps][keep]
            rates_e = capped_interior_rates[:, maps][:, keep]
            caps_e = training_caps[maps][keep]
        else:
            coef_e = full_run.coefficients[maps]
            rates_e = capped_interior_rates[:, maps]
            caps_e = training_caps[maps]
        final_mixtures.append(mixture)
        rate_coefficients.append(np.asarray(coef_e))
        log_rate_maps.append(np.log(rates_e))
        rate_caps.append(caps_e)

    # Position-free check of each electrode's training marks for transient
    # spans; it only warns.
    warn_on_transient_mark_blocks(
        support,
        weights_arr,
        host_times,
        host_marks,
        final_mixtures,
        distance=(
            _best_component_distance_device
            if _default_device_is_accelerator()
            else _best_component_distance
        ),
    )

    kept_rate_arrays = [
        np.exp(lr) for lr in log_rate_maps if lr is not None and lr.size
    ]
    if kept_rate_arrays:
        summed_gpi = np.sum([rates.sum(axis=1) for rates in kept_rate_arrays], axis=0)
    else:
        summed_gpi = np.zeros(len(interior_place_bin_centers), dtype=np.float32)

    em_diagnostics: dict[str, Any] = {
        "n_iterations": int(actual_iterations),
        "train_log_likelihood": [float(v) for v in full_run.train_log_likelihood],
        "validation_log_likelihood": [float(v) for v in validation_trace],
        "acceleration": em_acceleration,
        "n_map_evaluations": int(full_run.n_map_evaluations),
        "train_seconds": train_seconds,
        "validation_seconds": validation_seconds,
        "validation_runs": validation_run_diagnostics,
        "squarem_steplengths": full_run.squarem_steplengths,
        "squarem_fallbacks": full_run.squarem_fallbacks,
    }
    if full_run.log_rate_prior_selection is not None:
        em_diagnostics["log_rate_prior_selection"] = (
            full_run.log_rate_prior_selection._asdict()
        )
    return {
        "algorithm": "clusterless_probe_mixture",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "emission_design_info": full_run.prepared.emission_design_info,
        "mark_mixtures": final_mixtures,
        "rate_coefficients": rate_coefficients,
        "log_rate_maps": log_rate_maps,
        "rate_caps": rate_caps,
        "summed_ground_process_intensity": np.asarray(summed_gpi),
        "mean_rates": np.asarray(full_run.mean_rates, dtype=np.float32),
        "mark_dimensions": mark_dimensions,
        "spike_block_size": spike_block_size,
        "max_candidate_components": max_candidate_components,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
        "em_diagnostics": em_diagnostics,
    }


class _PaddedProbeElectrode(NamedTuple):
    """Padded per-electrode arrays for shared compiled predict kernels.

    Host arrays: the compiled kernels take them as arguments, which moves
    them to the device with the call instead of one transfer each.
    """

    mixture: ProbeMarkMixture
    means: np.ndarray
    basis: np.ndarray
    basis_variances: np.ndarray
    support_indices: np.ndarray
    support_mask: np.ndarray
    noise_variance: np.ndarray
    background_mean: np.ndarray
    is_component: np.ndarray
    coefficients: np.ndarray
    rate_caps: np.ndarray | None
    log_rates: np.ndarray | None
    n_components: int
    all_full_support: bool


def _pad_probe_mixture(
    mixture: ProbeMarkMixture, n_comp_pad: int, c_loc_pad: int, rank_pad: int
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Pad a ``ProbeMarkMixture`` to static ``(n_comp_pad, c_loc_pad, rank_pad)``."""
    k = mixture.n_components
    c_loc = mixture.local_width
    r = mixture.basis_rank
    dk = n_comp_pad - k
    dc = c_loc_pad - c_loc
    dr = rank_pad - r

    means = np.pad(mixture.means, ((0, dk), (0, dc)), constant_values=0.0)
    basis = np.pad(mixture.basis, ((0, dk), (0, dc), (0, dr)), constant_values=0.0)
    basis_var = np.pad(mixture.basis_variances, ((0, dk), (0, dr)), constant_values=1.0)
    sup_idx = np.pad(
        mixture.support_indices, ((0, dk), (0, dc)), constant_values=0
    ).astype(np.int32)
    sup_mask = np.pad(mixture.support_mask, ((0, dk), (0, dc)), constant_values=False)
    is_comp = np.arange(n_comp_pad) < k
    return (
        means.astype(np.float32),
        basis.astype(np.float32),
        basis_var.astype(np.float32),
        sup_idx,
        sup_mask,
        np.asarray(mixture.noise_variance, dtype=np.float32),
        np.asarray(mixture.background_mean, dtype=np.float32),
        is_comp,
    )


def _probe_paddings(
    mark_mixtures: Sequence[ProbeMarkMixture | None],
) -> tuple[int, int, int]:
    """Components, local channels and basis rank every electrode is padded to."""
    fitted = [m for m in mark_mixtures if m is not None]
    return (
        padded_repair_count(max((m.n_components for m in fitted), default=1)),
        padded_repair_count(max((m.local_width for m in fitted), default=1)),
        padded_repair_count(max((m.basis_rank for m in fitted), default=1)),
    )


def _padded_probe_electrode(
    mixture: ProbeMarkMixture,
    coefficients: np.ndarray,
    rate_caps: np.ndarray | None,
    log_rates: np.ndarray | None,
    paddings: tuple[int, int, int],
) -> _PaddedProbeElectrode:
    """One fitted electrode's terms, padded to ``paddings`` (see ``_probe_paddings``).

    Padded components get no rate cap.
    """
    (
        means,
        basis,
        basis_var,
        sup_idx,
        sup_mask,
        noise_var,
        bg_mean,
        is_comp,
    ) = _pad_probe_mixture(mixture, *paddings)
    return _PaddedProbeElectrode(
        mixture=mixture,
        means=means,
        basis=basis,
        basis_variances=basis_var,
        support_indices=sup_idx,
        support_mask=sup_mask,
        noise_variance=noise_var,
        background_mean=bg_mean,
        is_component=is_comp,
        coefficients=pad_rows(coefficients, paddings[0]).astype(np.float32),
        rate_caps=pad_rate_caps(rate_caps, paddings[0]),
        log_rates=log_rates,
        n_components=mixture.n_components,
        all_full_support=mixture.all_full_support,
    )


def _expected_rate(
    design: jax.Array | StencilDesign, model: _PaddedProbeElectrode
) -> jax.Array:
    """Sum the floored, capped component rates at each design row, in Hz.

    Parameters
    ----------
    design : jax.Array, shape (n_rows, n_basis), or StencilDesign
        Rate-map basis at the positions (``rate_map_design``), float32.
    model : _PaddedProbeElectrode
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
    model: _PaddedProbeElectrode,
    n_rows: int,
) -> jax.Array:
    """Log floored, capped rate of every padded component at positions, in Hz, float32.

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
    model : _PaddedProbeElectrode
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
                    dtype=jnp.float32,
                ),
                model.coefficients,
            ),
            model.rate_caps,
        )
    )


class _StackedProbeMixtures(NamedTuple):
    """Every electrode's padded mixture, padded to shared shapes for one pass.

    Electrodes already share their padded component count, local width and
    basis rank (``_probe_paddings``). Their channels are padded to the most
    any electrode has: padded channels have a noise variance of 1, a
    background mean of 0 and are on no support, and ``is_channel`` keeps
    them out of every normalizer and outside-support distance, so with
    zero-padded marks they change no density. Candidate tables are padded
    with invalid candidates. An electrode without a fitted mixture holds the
    first fitted electrode's terms, which no spike reads.

    Attributes
    ----------
    means : jax.Array, shape (n_electrodes, n_components, local_width)
    basis : jax.Array, shape (n_electrodes, n_components, local_width, rank)
    basis_variances : jax.Array, shape (n_electrodes, n_components, rank)
    support_indices : jax.Array of int32, shape (n_electrodes, n_components, local_width)
    support_mask : jax.Array of bool, shape (n_electrodes, n_components, local_width)
    noise_variance : jax.Array, shape (n_electrodes, n_channels)
    background_mean : jax.Array, shape (n_electrodes, n_channels)
    is_component : jax.Array of bool, shape (n_electrodes, n_components)
    is_channel : jax.Array of bool, shape (n_electrodes, n_channels)
    log_det_whitener : jax.Array, shape (n_electrodes,)
    candidates : jax.Array of int32, shape (n_electrodes, n_channels, n_candidates), or None
        Each contact's candidate components (``ProbeMarkMixture.candidate_table``);
        None without ``max_candidate_components``.
    candidate_mask : jax.Array of bool, shape (n_electrodes, n_channels, n_candidates), or None
        False on padded candidates.
    """

    means: jax.Array
    basis: jax.Array
    basis_variances: jax.Array
    support_indices: jax.Array
    support_mask: jax.Array
    noise_variance: jax.Array
    background_mean: jax.Array
    is_component: jax.Array
    is_channel: jax.Array
    log_det_whitener: jax.Array
    candidates: jax.Array | None
    candidate_mask: jax.Array | None


def _stacked_probe_mixtures(
    models: Sequence[_PaddedProbeElectrode | None],
    max_candidate_components: int | None,
) -> _StackedProbeMixtures:
    """Stack every electrode's padded mixture (see ``_StackedProbeMixtures``) on the host.

    Parameters
    ----------
    models : sequence of _PaddedProbeElectrode or None
        Per electrode; None for a zero-rate electrode. At least one is not.
    max_candidate_components : int or None
        Candidates scored per spike; None to score every component.

    Returns
    -------
    stacked : _StackedProbeMixtures
    """
    fitted = [model for model in models if model is not None]
    n_channels = max(len(model.noise_variance) for model in fitted)
    tables = (
        None
        if max_candidate_components is None
        else [
            model.mixture.candidate_table(max_candidate_components) for model in fitted
        ]
    )
    n_candidates = 0 if tables is None else max(table.shape[1] for table, _ in tables)

    def padded(model: _PaddedProbeElectrode, index: int) -> tuple[Any, ...]:
        channels = (0, n_channels - len(model.noise_variance))
        terms: tuple[Any, ...] = (
            model.means,
            model.basis,
            model.basis_variances,
            model.support_indices,
            model.support_mask,
            np.pad(model.noise_variance, channels, constant_values=1.0),
            np.pad(model.background_mean, channels),
            model.is_component,
            np.arange(n_channels) < len(model.noise_variance),
            np.float32(model.mixture.log_det_whitener),
        )
        if tables is None:
            return (*terms, None, None)
        table, mask = tables[index]
        pad = ((0, channels[1]), (0, n_candidates - table.shape[1]))
        return (*terms, np.pad(table, pad), np.pad(mask, pad))

    return _StackedProbeMixtures(
        *stacked_electrode_terms(
            models, [padded(model, index) for index, model in enumerate(fitted)]
        )
    )


def _block_log_density(
    marks: jax.Array,
    peak_channels: jax.Array | None,
    mixtures: _StackedProbeMixtures,
    electrode: jax.Array,
    *,
    all_full_support: bool,
    tail_df: float | None,
) -> tuple[jax.Array, jax.Array | None]:
    """Log density of a block's spikes under its electrode's components.

    Every component, or with candidate tables (``mixtures.candidates``) each
    spike's peak contact's candidates.

    Parameters
    ----------
    marks : jax.Array, shape (block_rows, n_channels)
        Whitened marks, zero on padded channels.
    peak_channels : jax.Array of int32, shape (block_rows,), or None
        Each spike's peak contact; read with candidate tables.
    mixtures : _StackedProbeMixtures
        Every electrode's mixture.
    electrode : jax.Array, scalar int
        The block's electrode.
    all_full_support : bool
        Whether every electrode's components cover all its channels.
    tail_df : float or None
        The mixtures' heavy-tail degrees of freedom; None for Gaussians.

    Returns
    -------
    log_density : jax.Array, shape (block_rows, n_components) or (block_rows, n_candidates)
        ``-inf`` on padded and invalid components and where not finite.
    candidates : jax.Array of int32, shape (block_rows, n_candidates), or None
        The components of each column, with candidate tables.
    """
    terms = (
        mixtures.means[electrode],
        mixtures.basis[electrode],
        mixtures.basis_variances[electrode],
        mixtures.support_indices[electrode],
        mixtures.support_mask[electrode],
        mixtures.noise_variance[electrode],
        mixtures.background_mean[electrode],
        mixtures.is_component[electrode],
    )
    is_channel = mixtures.is_channel[electrode]
    log_det_whitener = mixtures.log_det_whitener[electrode].astype(marks.dtype)
    if mixtures.candidates is None or mixtures.candidate_mask is None:
        log_density = _woodbury_log_density(
            marks,
            *terms,
            all_full_support=all_full_support,
            tail_df=tail_df,
            is_channel=is_channel,
        )
        valid = mixtures.is_component[electrode][None, :]
        candidates = None
    else:
        candidates = mixtures.candidates[electrode][peak_channels]
        valid = mixtures.candidate_mask[electrode][peak_channels]
        log_density = _woodbury_candidate_log_density(
            marks,
            candidates,
            valid,
            *terms,
            all_full_support=all_full_support,
            tail_df=tail_df,
            is_channel=is_channel,
        )
    log_density = log_density + log_det_whitener
    return jnp.where(
        valid & jnp.isfinite(log_density),
        log_density,
        jnp.asarray(-jnp.inf, dtype=marks.dtype),
    ), candidates


@partial(
    jax.jit,
    static_argnames=("indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_probe_intensities(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    peak_channels: jax.Array | None,
    mixtures: _StackedProbeMixtures,
    rates: ScaledRates,
    *,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None,
) -> jax.Array:
    """Add every electrode's non-local log intensities to their rows.

    One compiled pass over every electrode's spike blocks, each with its
    electrode's mixture and bin rates. The intensity is the matrix product
    of densities and rates, each scaled by its largest component
    (``clusterless_mark_glm.mixed_log_intensity``); with candidate tables,
    over each spike's candidates.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every electrode's decoding spikes, with whitened float32 marks.
    peak_channels : jax.Array of int32, shape (n_blocks, block_rows), or None
        Each spike's peak contact; None without candidate tables.
    mixtures : _StackedProbeMixtures
        Every electrode's mixture.
    rates : ScaledRates
        Every electrode's scaled bin rates.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.
    all_full_support, tail_df
        As ``_block_log_density``.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        log_density, candidates = _block_log_density(
            blocks.marks[block],
            None if peak_channels is None else peak_channels[block],
            mixtures,
            electrode,
            all_full_support=all_full_support,
            tail_df=tail_df,
        )
        electrode_rates = rates.rates[electrode]
        return mixed_log_intensity(
            log_density,
            electrode_rates if candidates is None else electrode_rates[candidates],
            rates.log_scale[electrode],
        )

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


@partial(
    jax.jit,
    static_argnames=("indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_probe_local_terms(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    peak_channels: jax.Array | None,
    mixtures: _StackedProbeMixtures,
    spike_design: tuple[jax.Array, ...],
    rate_terms: SpikeRateTerms,
    *,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None,
) -> jax.Array:
    """Add every electrode's local spike terms to their rows.

    One compiled pass over every electrode's spike blocks, as
    ``_add_probe_intensities``, at each spike's own position.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every electrode's decoding spikes, with whitened float32 marks.
    peak_channels : jax.Array of int32, shape (n_blocks, block_rows), or None
        Each spike's peak contact; None without candidate tables.
    mixtures : _StackedProbeMixtures
        Every electrode's mixture.
    spike_design : tuple of jax.Array, each shape (n_blocks, block_rows, ...)
        The rate-map basis at each spike's position (``spike_rate_design``),
        float32.
    rate_terms : SpikeRateTerms
        Every electrode's rate coefficients, float32.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.
    all_full_support, tail_df
        As ``_block_log_density``.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows,)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        log_density, candidates = _block_log_density(
            blocks.marks[block],
            None if peak_channels is None else peak_channels[block],
            mixtures,
            electrode,
            all_full_support=all_full_support,
            tail_df=tail_df,
        )
        log_rates = block_log_rates(spike_design, rate_terms, block, electrode)
        if candidates is not None:
            log_rates = jnp.take_along_axis(log_rates, candidates, axis=1)
        return jax.scipy.special.logsumexp(log_density + log_rates, axis=1)

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


def _add_probe_spike_terms(
    log_likelihood: jax.Array,
    spikes: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    models: Sequence[_PaddedProbeElectrode | None],
    n_channels: Sequence[int],
    *,
    spike_design: Sequence[tuple[np.ndarray, ...]] | None,
    rate_terms: SpikeRateTerms | None,
    spike_block_size: int,
    max_candidate_components: int | None,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add the spike terms of every electrode in ``spikes``, one compiled pass per tail.

    The electrodes whose mixtures share a heavy-tail setting (``tail_df``)
    are scored by one pass, non-local or, with ``spike_design``, local.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows, n_bins) or (n_rows,)
        Running log likelihood, float32.
    spikes : sequence of (electrode, marks, log_background, rows)
        Each fitted electrode's index, in increasing order, raw marks
        ``(n_spikes, n_features)``, log background ``(n_spikes,)`` and output
        rows ``(n_spikes,)``.
    models : sequence of _PaddedProbeElectrode or None
        Every electrode's padded terms; None for a zero-rate electrode.
    n_channels : sequence of int
        Every electrode's channel count, which its marks must have.
    spike_design : sequence of tuple of np.ndarray, or None
        For the local likelihood, the rate-map basis at each spike's position
        (``spike_rate_design``, float32), per electrode in ``spikes``; None
        for the non-local one.
    rate_terms : SpikeRateTerms or None
        For the local likelihood, every electrode's rate coefficients.
    spike_block_size : int
        The most spikes per block.
    max_candidate_components : int or None
        Candidates scored per spike; None to score every component.
    indices_are_sorted : bool
        Whether each electrode's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, same shape
    """
    mixtures = _stacked_probe_mixtures(models, max_candidate_components)
    fitted = [model for model in models if model is not None]
    is_local = spike_design is not None
    if not is_local:
        rates = stacked_scaled_rates(models, np.float32)
        if mixtures.candidates is not None:
            # The candidates' rates are gathered per spike: (block, candidates,
            # bins).
            spike_block_size = max(
                1,
                min(
                    spike_block_size,
                    _CANDIDATE_GATHER_ELEMENTS
                    // max(
                        mixtures.candidates.shape[2] * max(log_likelihood.shape[1], 1),
                        1,
                    ),
                ),
            )
    for tail_df in dict.fromkeys(model.mixture.tail_df for model in fitted):
        group = [
            index
            for index, (electrode, _, _, _) in enumerate(spikes)
            if cast(_PaddedProbeElectrode, models[electrode]).mixture.tail_df == tail_df
        ]
        if not group:
            continue
        whitened, peaks = [], []
        for index in group:
            electrode, marks, _, _ = spikes[index]
            mixture = cast(_PaddedProbeElectrode, models[electrode]).mixture
            # Whitened in float64 on the host so offset digits are preserved;
            # a mark beyond float32's range overflows in the cast.
            with np.errstate(over="ignore", invalid="ignore"):
                marks = mixture.whiten_marks(marks)
                if mixtures.candidates is not None:
                    peaks.append(
                        np.argmax(
                            np.abs(
                                np.where(
                                    np.isfinite(marks),
                                    marks - mixture.background_mean[None, :],
                                    0.0,
                                )
                            ),
                            axis=1,
                        ).astype(np.int32)
                    )
                whitened.append(marks.astype(np.float32))
        per_spike: list[Sequence[np.ndarray]] = []
        if mixtures.candidates is not None:
            per_spike.append(peaks)
        if spike_design is not None:
            per_spike.extend(
                zip(*(spike_design[index] for index in group), strict=True)
            )
        # Electrodes on full supports have no channel outside them, which
        # adds exactly zero beside the others too.
        all_full_support = all(
            model.all_full_support
            for model in fitted
            if model.mixture.tail_df == tail_df
        )
        for blocks, blocked in mixture_block_passes(
            [
                (
                    spikes[index][0],
                    marks,
                    np.asarray(spikes[index][2], dtype=np.float32),
                    spikes[index][3],
                )
                for index, marks in zip(group, whitened, strict=True)
            ],
            log_likelihood.shape[0],
            n_channels,
            spike_block_size,
            width=mixtures.is_channel.shape[-1],
            per_spike=per_spike,
        ):
            peak_channels, block_design = (
                (None, blocked)
                if mixtures.candidates is None
                else (blocked[0], blocked[1:])
            )
            if not is_local:
                log_likelihood = _add_probe_intensities(
                    log_likelihood,
                    blocks,
                    peak_channels,
                    mixtures,
                    rates,
                    indices_are_sorted=indices_are_sorted,
                    all_full_support=all_full_support,
                    tail_df=tail_df,
                )
            else:
                log_likelihood = _add_probe_local_terms(
                    log_likelihood,
                    blocks,
                    peak_channels,
                    mixtures,
                    block_design,
                    cast(SpikeRateTerms, rate_terms),
                    indices_are_sorted=indices_are_sorted,
                    all_full_support=all_full_support,
                    tail_df=tail_df,
                )
    return log_likelihood


@requires_time_edges
def predict_clusterless_probe_mixture_log_likelihood(
    position_time: ArrayLike | None,
    position: ArrayLike | None,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    *,
    environment: Environment,
    emission_design_info: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    mark_mixtures: list[ProbeMarkMixture | None],
    rate_coefficients: list[np.ndarray | None],
    log_rate_maps: list[np.ndarray | None],
    summed_ground_process_intensity: np.ndarray,
    mean_rates: np.ndarray,
    rate_caps: list[np.ndarray | None] | None = None,
    is_local: bool = False,
    spike_block_size: int = 1000,
    max_candidate_components: int | None = None,
    disable_progress_bar: bool = False,
    row_slice: slice | None = None,
    time_edges: np.ndarray,
    algorithm: str | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    mark_dimensions: list[int],
    mark_reference: list[MarkReference | None],
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    environment_grid: dict[str, Any] | None = None,
    em_diagnostics: dict[str, Any] | None = None,  # noqa: ARG001 -- fit diagnostic
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """Predict the non-local or local log likelihood of the probe mixture model.

    Parameters
    ----------
    position_time : array_like or None, shape (n_time_position,)
        Tracking timestamps in seconds; read only when ``is_local`` is True.
    position : array_like or None, shape (n_time_position, n_position_dims)
        Animal position; read only when ``is_local`` is True.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Decoding spike times per electrode.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_channels)
        Decoding spike marks per electrode.
    environment : Environment
        Environment the model was fit on.
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        Rate-map spline basis, from the fit.
    mark_mixtures : list of ProbeMarkMixture or None
        Fitted probe mixtures per electrode; None for zero-rate electrodes.
    rate_coefficients : list of np.ndarray or None
        Per electrode, shape ``(n_components, n_coefficients)``, from the fit.
    log_rate_maps : list of np.ndarray or None
        Per electrode, shape ``(n_interior_bins, n_components)``, from the fit.
    summed_ground_process_intensity : np.ndarray, shape (n_interior_bins,)
        Summed component rates in Hz, from the fit.
    mean_rates : np.ndarray, shape (n_electrodes,)
        Mean rate per electrode in Hz, from the fit.
    rate_caps : list of np.ndarray or None, optional
        Per electrode, shape ``(n_components,)``, in Hz, from the fit: the
        Local state's rates at the animal's position are clamped at them
        (``log_rate_maps`` already are). By default None, as models fit
        before caps were stored have it: no clamp.
    is_local : bool, optional
        If True, evaluate at the animal's interpolated position. By default False.
    spike_block_size : int, optional
        Decode spikes scored per block, by default 1000.
    max_candidate_components : int or None, optional
        Score each decode spike against only this many components, those
        whose peak contacts are nearest the spike's peak contact, from the
        fit. By default None (score all K). An approximation unless it is at
        least each electrode's number of components. Requires mixtures fit
        with ``contact_positions``.
    disable_progress_bar : bool, optional
        Hide per-electrode progress bar, by default False.
    row_slice : slice or None, optional
        Contiguous output bin slice, by default None (all bins).
    time_edges : np.ndarray, shape (n_bins + 1,), keyword-only
        Full decoding bin edges.
    algorithm : str, optional
        Registered algorithm name recorded by the fit; unused.
    mark_dimensions : list of int, keyword-only
        Mark feature dimension per electrode, from the fit.
    mark_reference : list of MarkReference or None, keyword-only
        Reference mark density per electrode for the background intensity.
    rate_units : str, default="Hz", keyword-only
        Rate units recorded by the fit; must be ``"Hz"``.
    encoding_exposure_seconds : float, optional, keyword-only
        Recorded by the fit; unused.
    environment_grid : dict or None, optional
        Fit-time environment grid fingerprint.
    em_diagnostics : dict or None, optional
        Fit-time EM convergence trace; unused.
    _spike_time_order : SpikeTimeOrder, optional
        Internal precomputed spike ordering.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode time grid.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_interior_bins) or (n_rows, 1)
        Float32 log likelihood per requested time bin.
    """
    validate_encoding_contract(rate_units, environment, environment_grid)
    spike_block_size, max_candidate_components = _validate_predict_options(
        spike_block_size, max_candidate_components
    )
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
    durations = jnp.asarray(rows.durations(), dtype=jnp.float32)
    if is_local:
        local_position_time, local_position = require_position(
            position_time, position, "local clusterless probe mixture likelihood"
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
        row_design = rate_map_design(
            emission_design_info, row_position, dtype=jnp.float32
        )
        expected_rate = jnp.zeros((n_rows,), dtype=jnp.float32)
        log_likelihood = jnp.zeros((n_rows,), dtype=jnp.float32)
    else:
        log_likelihood = -durations[:, None] * (
            jnp.asarray(summed_ground_process_intensity, dtype=jnp.float32)[None]
            + background_rate(len(spike_times))
        )

    paddings = _probe_paddings(mark_mixtures)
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

    def padded_model(
        terms: tuple[ProbeMarkMixture, Any, Any, Any],
    ) -> _PaddedProbeElectrode:
        mixture, coefficients, caps, log_rates = terms
        return _padded_probe_electrode(
            mixture, cast(np.ndarray, coefficients), caps, log_rates, paddings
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
        return _add_probe_spike_terms(
            log_likelihood,
            spikes,
            electrode_models,
            mark_dimensions,
            spike_design=(
                [
                    spike_rate_design(
                        emission_design_info,
                        environment,
                        get_position_at_time(
                            local_position_time,
                            local_position,
                            select_spike_rows(s.times, s.selection),
                            environment,
                        ),
                        jnp.float32,
                    )
                    for s in electrode_spikes
                ]
                if is_local
                else None
            ),
            # Stacked here, where an electrode is fitted.
            rate_terms=(
                stacked_rate_terms(electrode_models, emission_design_info, jnp.float32)
                if is_local
                else None
            ),
            spike_block_size=spike_block_size,
            max_candidate_components=max_candidate_components,
            indices_are_sorted=indices_are_sorted,
        )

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
        desc=f"{'Local' if is_local else 'Position-Bin'} Likelihood (probe mixture)",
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
) -> _PaddedProbeElectrode:
    """One electrode's padded terms, padded as predict pads every electrode."""
    mixtures = encoding_model["mark_mixtures"]
    mixture = mixtures[electrode]
    if mixture is None:
        msg = f"electrode {electrode} has no fitted encoding spikes"
        raise ValueError(msg)
    rate_caps = encoding_model.get("rate_caps")
    return _padded_probe_electrode(
        mixture,
        np.asarray(encoding_model["rate_coefficients"][electrode]),
        None if rate_caps is None else rate_caps[electrode],
        encoding_model["log_rate_maps"][electrode],
        _probe_paddings(mixtures),
    )


def electrode_ground_intensity(
    encoding_model: dict[str, Any], electrode: int, positions: ArrayLike
) -> np.ndarray:
    """One electrode's expected spike rate at positions, as the local likelihood.

    The sum of its components' floored, capped GLM rates at the positions, moved onto
    the track as ``predict_clusterless_probe_mixture_log_likelihood`` moves
    them, without the background rate; float32, as predict.

    Parameters
    ----------
    encoding_model : dict
        A fitted probe mixture encoding model.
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
        dtype=jnp.float32,
    )
    return np.asarray(_expected_rate(design, model))


def electrode_component_log_rates(
    encoding_model: dict[str, Any], electrode: int, positions: ArrayLike
) -> np.ndarray:
    """Log rate of each of an electrode's components at positions, as the local likelihood.

    Parameters
    ----------
    encoding_model : dict
        A fitted probe mixture encoding model.
    electrode : int
        Electrode index.
    positions : array_like, shape (n_positions, n_position_dims)
        Positions; off-track positions move to the nearest interior bin center.

    Returns
    -------
    log_rates : np.ndarray, shape (n_positions, n_components)
        Floored, capped log rates in Hz, float32, in the order of the mixture's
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
    lambda_k(x) g_k(m)`` over every component: at each spike's position (the
    local likelihood's spike term) or at every interior bin (the non-local
    one), from the same compiled float32 kernels as
    ``predict_clusterless_probe_mixture_log_likelihood`` without
    ``max_candidate_components``.

    Parameters
    ----------
    encoding_model : dict
        A fitted probe mixture encoding model.
    electrode : int
        Electrode index.
    marks : array_like, shape (n_spikes, n_features)
        Waveform features of the spikes, in raw (unwhitened) units.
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
    n_spikes = len(marks)
    block_size = int(encoding_model.get("spike_block_size", 1000))
    return np.asarray(
        _add_probe_spike_terms(
            jnp.zeros(
                (n_spikes,)
                if positions is not None
                else (n_spikes, len(cast(np.ndarray, model.log_rates))),
                dtype=jnp.float32,
            ),
            [
                (
                    0,
                    marks,
                    np.asarray(log_background, dtype=float),
                    own_rows(n_spikes, n_spikes),
                )
            ],
            [model],
            [len(model.noise_variance)],
            spike_design=(
                None
                if positions is None
                else [
                    spike_rate_design(
                        encoding_model["emission_design_info"],
                        encoding_model["environment"],
                        np.asarray(positions),
                        jnp.float32,
                    )
                ]
            ),
            rate_terms=(
                None
                if positions is None
                else stacked_rate_terms(
                    [model], encoding_model["emission_design_info"], jnp.float32
                )
            ),
            spike_block_size=block_size,
            max_candidate_components=None,
            indices_are_sorted=True,
        )
    )
