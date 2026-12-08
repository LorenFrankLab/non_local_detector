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
import os
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
from numpy.typing import ArrayLike
from scipy.optimize import minimize
from scipy.special import gammaincinv, logsumexp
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
    ParameterWarning,
    ValidationError,
)
from non_local_detector.likelihoods.clusterless_gmm import DEFAULT_GMM_REG_COVAR
from non_local_detector.likelihoods.clusterless_mark_glm import (
    _MIN_COMPONENT_SPIKES,
    MarkMixture,
    fit_mark_mixture,
)
from non_local_detector.likelihoods.clusterless_spikes import (
    ElectrodeSpikes,
    add_background_only,
    add_electrode_spike_terms,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    SpikeTimeOrder,
    as_array,
    as_arrays,
    deterministic_row_add,
    deterministic_row_sum,
    environment_grid_fingerprint,
    get_position_at_time,
    log_bin_duration_evidence,
    pad_rows,
    padded_spike_count,
    prepare_decode_rows,
    require_position,
    select_spike_rows,
    snap_off_track_positions,
    spike_row_ids,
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
    DEFAULT_MAX_LOCAL_CHANNELS,
    ProbeGeometry,
    build_probe_tiles,
    compute_local_neighborhoods,
    compute_zca_whitener,
    resolve_probe_geometry,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    EigenmodeBasis,
    RateMapBasis,
    TensorSplineBasis,
    TrackGraphBasis,
    default_rate_map_basis,
    fit_prepared_rate_maps,
    glm_rates,
    make_spline_predict_matrix,
    prepare_rate_map_basis,
)
from non_local_detector.time_edges import (
    _DecodeTimeGrid,
    decode_bin_centers,
    requires_time_edges,
)

__all__ = [
    "BiophysicalCovariance",
    "ClusterlessProbeMixtureEncodingModel",
    "ProbeGeometry",
    "ProbeMarkMixture",
    "fit_clusterless_probe_mixture_encoding_model",
    "predict_clusterless_probe_mixture_log_likelihood",
    "waveform_feature_time_derivative",
]

# Spikes processed per block during EM E-steps to bound device workspace.
_E_STEP_BLOCK = 4096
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
# Covariance structures of the components (``covariance_structure``).
_COVARIANCE_STRUCTURES = ("unstructured", "biophysical")
# Half-width, in prior standard deviations, of the box the biophysical log
# standard deviations are searched in (keeps the line search off overflow).
_BIOPHYSICAL_SEARCH_HALF_WIDTH = 8.0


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


def _validate_covariance_structure(
    covariance_structure: Any,
    covariance_rank: Any,
    zero_waveform_marks: Any,
    mark_time_derivatives: Any,
    gain_cv_prior: Any,
    jitter_std_prior: Any,
    prior_log_std: Any,
) -> bool:
    """Validate the covariance options; return whether the structure is biophysical."""
    if covariance_structure not in _COVARIANCE_STRUCTURES:
        msg = "covariance_structure must be 'unstructured' or 'biophysical'"
        raise ValidationError(
            msg, expected=repr(_COVARIANCE_STRUCTURES), got=repr(covariance_structure)
        )
    if covariance_structure == "unstructured":
        validate_positive_int("covariance_rank", covariance_rank, allow_none=True)
        if zero_waveform_marks is not None or mark_time_derivatives is not None:
            msg = (
                "zero_waveform_marks and mark_time_derivatives are used only "
                "with covariance_structure='biophysical'"
            )
            raise ValidationError(
                msg,
                expected="None for both",
                got="a value",
                hint="Set covariance_structure='biophysical', or drop them.",
            )
        return False
    if (
        isinstance(covariance_rank, (bool, np.bool_))
        or not isinstance(covariance_rank, (int, np.integer))
        or covariance_rank < 0
    ):
        msg = (
            "covariance_structure='biophysical' needs covariance_rank, the rank "
            "of each component's free covariance factor, as an integer >= 0"
        )
        raise ValidationError(
            msg,
            expected="int >= 0",
            got=repr(covariance_rank),
            hint="covariance_rank=0 fits gain and jitter only; a small rank "
            "(e.g. 2) adds free directions beyond them.",
        )
    for name, value in (
        ("gain_cv_prior", gain_cv_prior),
        ("jitter_std_prior", jitter_std_prior),
        ("biophysical_prior_log_std", prior_log_std),
    ):
        if isinstance(value, (bool, np.bool_)) or not (
            isinstance(value, (int, float, np.integer, np.floating))
            and np.isfinite(value)
            and value > 0
        ):
            msg = f"{name} must be finite and positive"
            raise ValidationError(msg, expected="> 0", got=repr(value))
    return True


def _biophysical_settings(
    mark_dimensions: list[int],
    noise_covariances: list[np.ndarray | None],
    zero_waveform_marks: Sequence[ArrayLike | None] | None,
    mark_time_derivatives: Sequence[ArrayLike | None] | None,
    *,
    free_rank: int,
    gain_cv_prior: float,
    jitter_std_prior: float,
    prior_log_std: float,
) -> _BiophysicalSettings:
    """Check the per-electrode biophysical inputs and collect the settings.

    Raises
    ------
    ValidationError
        If an electrode has no measured noise covariance, or a per-electrode
        list has the wrong length or an entry the wrong shape or non-finite.
    """
    missing_noise = [e for e, cov in enumerate(noise_covariances) if cov is None]
    if missing_noise:
        msg = (
            "covariance_structure='biophysical' builds each covariance on the "
            "measured recording noise, so every electrode needs noise_covariances"
        )
        raise ValidationError(
            msg,
            expected="a noise covariance for every electrode",
            got=f"none for electrodes {missing_noise}",
        )
    n_electrodes = len(mark_dimensions)
    validate_population_lengths(
        "electrode",
        spike_waveform_features=mark_dimensions,
        zero_waveform_marks=zero_waveform_marks,
        mark_time_derivatives=mark_time_derivatives,
    )

    def per_electrode(
        name: str, values: Sequence[ArrayLike | None] | None, ndim: int
    ) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = []
        for electrode in range(n_electrodes):
            value = None if values is None else values[electrode]
            if value is None:
                out.append(None)
                continue
            arr = np.asarray(value, dtype=np.float64)
            shape = (mark_dimensions[electrode],) * ndim
            if arr.shape != shape or not np.all(np.isfinite(arr)):
                msg = f"{name}[{electrode}] must be finite with shape {shape}"
                raise ValidationError(msg, expected=str(shape), got=str(arr.shape))
            out.append(arr)
        return out

    return _BiophysicalSettings(
        zero_waveform_marks=per_electrode(
            "zero_waveform_marks", zero_waveform_marks, 1
        ),
        time_derivatives=per_electrode(
            "mark_time_derivatives", mark_time_derivatives, 2
        ),
        free_rank=int(free_rank),
        gain_cv_prior=float(gain_cv_prior),
        jitter_std_prior=float(jitter_std_prior),
        prior_log_std=float(prior_log_std),
    )


def _power_of_two(n: int) -> int:
    """Smallest power of two >= max(n, 1)."""
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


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
) -> None:
    """Validate the options predict reads, at both fit and predict."""
    validate_positive_int("spike_block_size", spike_block_size)
    validate_positive_int(
        "max_candidate_components", max_candidate_components, allow_none=True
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


def _clip_time_derivative(clips: np.ndarray, sampling_frequency: float) -> np.ndarray:
    """Time derivative of clips along their last (sample) axis, per second.

    Fourth-order central differences in the interior and second-order
    one-sided differences at the two samples at each end.
    """
    deriv = np.gradient(clips, axis=-1, edge_order=2)
    if clips.shape[-1] >= 5:
        deriv[..., 2:-2] = (
            clips[..., :-4]
            - 8.0 * clips[..., 1:-3]
            + 8.0 * clips[..., 3:-1]
            - clips[..., 4:]
        ) / 12.0
    return cast(np.ndarray, deriv * sampling_frequency)


def waveform_feature_time_derivative(
    feature_map: ArrayLike, sampling_frequency: float
) -> np.ndarray:
    """Operator giving the features of a waveform's time derivative from its features.

    For marks that are a linear map of each spike's clip, ``m = F w + m0``
    (PCA projections, with ``m0`` the marks of a flat clip), a sub-sample
    shift ``delta`` of the clip moves its marks by ``-delta * F dw/dt`` to
    first order. The clip is reconstructed from its marks as the
    minimum-norm ``w = F^+ (m - m0)``, so the derivative's marks are
    ``(m - m0) @ D`` with ``D = (F (d/dt) F^+)^T``. Pass ``D`` per electrode as
    ``mark_time_derivatives`` of ``fit_clusterless_probe_mixture_encoding_model``
    with ``covariance_structure="biophysical"``.

    Parameters
    ----------
    feature_map : array_like, shape (n_features, n_clip_channels, n_samples)
        The linear map from a clip to its marks: mark ``i`` is ``sum_{c, t}
        feature_map[i, c, t] * clip[c, t]`` plus a constant. For PCA features
        these are the components, reshaped to the clip's layout; for PCA of
        noise-whitened clips, the components in whitened-clip space (whitening
        by a time-stationary noise covariance commutes with time shifts away
        from the clip's ends).
    sampling_frequency : float
        Clip sampling rate in Hz.

    Returns
    -------
    time_derivative : np.ndarray, shape (n_features, n_features)
        ``D`` in units of 1/s: the marks of ``dw/dt`` are ``(m - m0) @ D``.

    Raises
    ------
    ValidationError
        If ``feature_map`` is not a finite 3-D array with at least 3 samples,
        or ``sampling_frequency`` is not finite and positive.
    """
    fmap = np.asarray(feature_map, dtype=np.float64)
    if fmap.ndim != 3 or fmap.shape[2] < 3 or not np.all(np.isfinite(fmap)):
        msg = "feature_map must be a finite (n_features, n_clip_channels, n_samples) array with at least 3 samples"
        raise ValidationError(
            msg,
            expected="shape (n_features, n_clip_channels, n_samples >= 3)",
            got=f"shape {fmap.shape}",
        )
    if not (np.isfinite(sampling_frequency) and sampling_frequency > 0.0):
        msg = "sampling_frequency must be finite and positive"
        raise ValidationError(msg, expected="> 0 Hz", got=repr(sampling_frequency))
    n_features = fmap.shape[0]
    flat = fmap.reshape(n_features, -1)
    reconstruction = np.linalg.pinv(flat)  # (n_flat, n_features)
    # Row j: the time derivative of the clip reconstructed from feature j.
    derivatives = _clip_time_derivative(
        reconstruction.T.reshape(fmap.shape), float(sampling_frequency)
    ).reshape(n_features, -1)
    return derivatives @ flat.T


@dataclass(frozen=True, eq=False)
class BiophysicalCovariance:
    """Physically parameterized component covariances of a ``ProbeMarkMixture``.

    In the mixture's noise-whitened coordinates, component ``k``'s covariance
    on its support ``S_k`` is

        Sigma_k = I + s_k^2 a_k a_k^T + tau_k^2 d_k d_k^T + L_k L_k^T,

    where ``I`` is the measured recording noise, ``a_k = mu_k -
    zero_waveform_marks`` is the component's mean waveform (a per-spike gain
    with coefficient of variation ``s_k`` scales it), ``d_k = a_k @
    time_derivative`` is the marks of its time derivative (a sub-sample
    alignment jitter with standard deviation ``tau_k`` seconds moves the
    marks along it, to first order), and ``L_k`` is a free factor of rank
    ``free_rank``. ``mu_k`` is the component's mean on ``S_k`` and the
    mixture's ``background_mean`` off it. The mixture's ``basis`` and
    ``basis_variances`` hold ``Sigma_k`` itself; these fields hold its
    parameters and the priors they were fit under.

    Attributes
    ----------
    gain_cv : np.ndarray, shape (n_components,)
        Fitted gain coefficient of variation ``s_k`` (dimensionless).
    jitter_std : np.ndarray or None, shape (n_components,)
        Fitted jitter standard deviation ``tau_k`` in seconds, or None when
        the marks have no ``time_derivative`` (no jitter term).
    zero_waveform_marks : np.ndarray, shape (n_channels,)
        Marks of a flat (zero) clip, in the mixture's whitened coordinates.
    time_derivative : np.ndarray or None, shape (n_channels, n_channels)
        Time-derivative operator in whitened coordinates, in 1/s, or None.
    free_rank : int
        Rank of the free factor ``L_k`` (0 for gain and jitter only).
    gain_cv_prior : float
        Centre of the log-normal prior on ``s_k`` (dimensionless).
    jitter_std_prior : float
        Centre of the log-normal prior on ``tau_k``, in seconds.
    prior_log_std : float
        Standard deviation of both priors in natural-log units.
    """

    gain_cv: np.ndarray
    jitter_std: np.ndarray | None
    zero_waveform_marks: np.ndarray
    time_derivative: np.ndarray | None
    free_rank: int
    gain_cv_prior: float
    jitter_std_prior: float
    prior_log_std: float

    @property
    def n_directions(self) -> int:
        """Number of physical directions: 1 (gain), or 2 with jitter."""
        return 1 if self.time_derivative is None else 2

    @property
    def stored_rank(self) -> int:
        """Rank of ``Sigma_k - I`` before truncation to the support width."""
        return self.n_directions + self.free_rank

    def log_prior_centre(self) -> np.ndarray:
        """Log prior centres of the physical standard deviations, ``(n_directions,)``."""
        return np.log([self.gain_cv_prior, self.jitter_std_prior][: self.n_directions])

    def stds(self) -> np.ndarray:
        """Fitted physical standard deviations ``(n_components, n_directions)``."""
        if self.jitter_std is None:
            return self.gain_cv[:, None].copy()
        return np.column_stack([self.gain_cv, self.jitter_std])

    def directions(self, full_mean: np.ndarray) -> np.ndarray:
        """Physical directions of a component: its gain, then its jitter.

        Parameters
        ----------
        full_mean : np.ndarray, shape (n_channels,)
            The component's whitened mean on every channel.

        Returns
        -------
        directions : np.ndarray, shape (n_channels, n_directions)
            ``a = full_mean - zero_waveform_marks`` and, with a time
            derivative, ``a @ time_derivative`` (whitened mark units, and per
            second for the second).
        """
        gain = full_mean - self.zero_waveform_marks
        if self.time_derivative is None:
            return cast(np.ndarray, gain[:, None])
        return np.column_stack([gain, gain @ self.time_derivative])


def _biophysical_objective(
    log_std: np.ndarray,
    cov: np.ndarray,
    n_spikes: float,
    directions: np.ndarray,
    free_rank: int,
    prior_centre: np.ndarray,
    prior_log_std: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Negative profile log posterior of a biophysical covariance, over ``n + 1``.

    With ``B = I + V diag(theta) V^T`` (``theta = exp(2 log_std)``), the
    free factor maximizing the Gaussian log likelihood of sample covariance
    ``C`` over ``n`` spikes is closed form: with ``lambda_j`` the eigenvalues
    of ``B^{-1/2} C B^{-1/2}`` (descending, eigenvectors ``U``), ``L =
    B^{1/2} U_r diag(sqrt(max(lambda_j - 1, 0)))``. The negative profile log
    posterior is (constants dropped)

        n / 2 * (log|B| + sum_j log lambda'_j + sum_j lambda_j / lambda'_j)
        + sum_i (log_std_i - centre_i)^2 / (2 rho^2),

    with ``lambda'_j = max(lambda_j, 1)`` for the top ``r`` and 1 otherwise.
    Its gradient (envelope theorem) is ``n theta_i (v_i^T P v_i - v_i^T P C
    P v_i) + (log_std_i - centre_i) / rho^2`` with ``P = Sigma^{-1}``. Both
    are divided by ``n + 1`` so they stay of order one at any mass.

    Parameters
    ----------
    log_std : np.ndarray, shape (n_directions,)
        Natural logs of the physical standard deviations.
    cov : np.ndarray, shape (m, m)
        Weighted sample covariance about the component mean (whitened).
    n_spikes : float
        Responsibility mass of the component.
    directions : np.ndarray, shape (m, n_directions)
        Physical directions ``V`` (whitened).
    free_rank : int
        Rank ``r`` of the free factor.
    prior_centre : np.ndarray, shape (n_directions,)
        Log-normal prior centres (natural log).
    prior_log_std : float
        Prior standard deviation ``rho`` in natural-log units.

    Returns
    -------
    value : float
    gradient : np.ndarray, shape (n_directions,)
    sigma : np.ndarray, shape (m, m)
        The covariance ``B + L L^T`` at ``log_std``.
    """
    m = cov.shape[0]
    theta = np.exp(2.0 * log_std)
    b = np.eye(m) + (directions * theta[None, :]) @ directions.T
    b_vals, b_vecs = np.linalg.eigh(0.5 * (b + b.T))
    b_inv_sqrt = (b_vecs / np.sqrt(b_vals)[None, :]) @ b_vecs.T
    c_tilde = b_inv_sqrt @ cov @ b_inv_sqrt
    lam, u = np.linalg.eigh(0.5 * (c_tilde + c_tilde.T))
    lam_free = np.ones(m)
    if free_rank > 0:
        top = np.argsort(lam)[::-1][:free_rank]
        lam_free[top] = np.maximum(lam[top], 1.0)
    offset = log_std - prior_centre
    data_weight = n_spikes / (n_spikes + 1.0)
    prior_weight = 1.0 / (prior_log_std**2 * (n_spikes + 1.0))
    value = 0.5 * data_weight * float(
        np.sum(np.log(b_vals)) + np.sum(np.log(lam_free)) + np.sum(lam / lam_free)
    ) + 0.5 * prior_weight * float(offset @ offset)
    b_sqrt = (b_vecs * np.sqrt(b_vals)[None, :]) @ b_vecs.T
    inner = (u * lam_free[None, :]) @ u.T
    sigma = b_sqrt @ inner @ b_sqrt
    precision = b_inv_sqrt @ ((u / lam_free[None, :]) @ u.T) @ b_inv_sqrt
    pv = precision @ directions
    gradient = (
        data_weight
        * theta
        * (np.sum(directions * pv, axis=0) - np.sum(pv * (cov @ pv), axis=0))
        + prior_weight * offset
    )
    return value, gradient, 0.5 * (sigma + sigma.T)


def _fit_biophysical_covariance(
    cov: np.ndarray,
    n_spikes: float,
    directions: np.ndarray,
    free_rank: int,
    prior_centre: np.ndarray,
    prior_log_std: float,
    start: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Maximize the profile posterior of one component's biophysical covariance.

    L-BFGS-B over the log standard deviations from ``start`` (the previous
    fit), within ``prior_centre +- 8 prior_log_std``, with the free factor
    profiled out in closed form (see ``_biophysical_objective``).

    Parameters
    ----------
    cov : np.ndarray, shape (m, m)
        Weighted sample covariance about the component mean (whitened).
    n_spikes : float
        Responsibility mass of the component.
    directions : np.ndarray, shape (m, n_directions)
        Physical directions (whitened).
    free_rank : int
        Rank of the free factor.
    prior_centre : np.ndarray, shape (n_directions,)
        Natural-log prior centres.
    prior_log_std : float
        Prior standard deviation in natural-log units.
    start : np.ndarray, shape (n_directions,)
        Starting log standard deviations.

    Returns
    -------
    sigma : np.ndarray, shape (m, m)
        Fitted covariance (``>= I``).
    stds : np.ndarray, shape (n_directions,)
        Fitted physical standard deviations.
    value : float
        The minimized ``_biophysical_objective``.
    """
    half_width = _BIOPHYSICAL_SEARCH_HALF_WIDTH * prior_log_std
    lower = prior_centre - half_width
    upper = prior_centre + half_width
    result = minimize(
        lambda x: _biophysical_objective(
            x, cov, n_spikes, directions, free_rank, prior_centre, prior_log_std
        )[:2],
        np.clip(start, lower, upper),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper, strict=True)),
        options={"ftol": 1e-12, "gtol": 1e-9},
    )
    value, _, sigma = _biophysical_objective(
        result.x, cov, n_spikes, directions, free_rank, prior_centre, prior_log_std
    )
    return sigma, np.exp(result.x), value


def _covariance_objective(
    sigma: np.ndarray,
    cov: np.ndarray,
    n_spikes: float,
    log_std: np.ndarray,
    prior_centre: np.ndarray,
    prior_log_std: float,
) -> float:
    """``_biophysical_objective``'s value for a given covariance ``sigma``.

    ``(n / 2 (log|sigma| + tr(sigma^{-1} C)) + |log_std - centre|^2 / (2
    rho^2)) / (n + 1)``, with ``sigma`` and ``C`` of shape ``(m, m)``.
    """
    log_det = float(np.linalg.slogdet(sigma)[1])
    offset = log_std - prior_centre
    return (
        0.5 * n_spikes * (log_det + float(np.trace(np.linalg.solve(sigma, cov))))
        + 0.5 * float(offset @ offset) / prior_log_std**2
    ) / (n_spikes + 1.0)


def _fit_biophysical_components(
    mixture: ProbeMarkMixture,
    sample_covs: Sequence[np.ndarray | None],
    comp_mass: np.ndarray,
    *,
    keep_better_previous: bool,
) -> ProbeMarkMixture:
    """Fit every component's biophysical covariance to its sample covariance.

    The directions follow each component's current mean, so the fitted
    covariance can score below the previous one on the same statistics. With
    ``keep_better_previous`` a component then keeps its previous covariance
    and parameters, which can only score at least as well with the updated
    mean as with the previous one, so the update never lowers a component's
    expected complete-data log posterior (a generalized EM step). A component without a sample
    covariance keeps its covariance and parameters.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        Mixture with ``biophysical`` set, measured-noise whitening and the
        means the covariances are taken about.
    sample_covs : sequence of np.ndarray or None
        Per component, the weighted sample covariance on its valid support
        channels, shape ``(m_k, m_k)``, or None.
    comp_mass : np.ndarray, shape (n_components,)
        Responsibility mass of each component.
    keep_better_previous : bool
        Whether a component keeps its previous covariance when that scores
        better (EM steps), rather than always taking the fitted one (the
        projection of an unstructured initial mixture).

    Returns
    -------
    mixture : ProbeMarkMixture
    """
    bio = mixture.biophysical
    assert bio is not None
    n_comp = mixture.n_components
    rank = min(bio.stored_rank, mixture.local_width)
    basis = np.zeros((n_comp, mixture.local_width, rank), dtype=np.float64)
    basis_var = np.ones((n_comp, rank), dtype=np.float64)
    stds = bio.stds()
    centre = bio.log_prior_centre()
    for k in range(n_comp):
        cov = sample_covs[k]
        if cov is None:
            basis[k] = mixture.basis[k]
            basis_var[k] = mixture.basis_variances[k]
            continue
        mask_k = mixture.support_mask[k]
        ch_k = mixture.support_indices[k, mask_k]
        full_mean = mixture.background_mean.copy()
        full_mean[ch_k] = mixture.means[k, mask_k]
        previous_log_std = np.log(stds[k])
        sigma, fitted, value = _fit_biophysical_covariance(
            cov,
            float(comp_mass[k]),
            bio.directions(full_mean)[ch_k],
            bio.free_rank,
            centre,
            bio.prior_log_std,
            previous_log_std,
        )
        if keep_better_previous:
            q = mixture.basis[k, mask_k, :]
            previous = (
                np.eye(len(ch_k))
                + (q * (mixture.basis_variances[k] - 1.0)[None, :]) @ q.T
            )
            if value > _covariance_objective(
                previous,
                cov,
                float(comp_mass[k]),
                previous_log_std,
                centre,
                bio.prior_log_std,
            ):
                basis[k] = mixture.basis[k]
                basis_var[k] = mixture.basis_variances[k]
                continue
        stds[k] = fitted
        vals, vecs = np.linalg.eigh(sigma)
        r_k = min(rank, len(ch_k))
        top = np.argsort(vals)[::-1][:r_k]
        basis[k, mask_k, :r_k] = vecs[:, top]
        basis_var[k, :r_k] = np.maximum(vals[top], 1.0)
    return dataclasses.replace(
        mixture,
        basis=basis,
        basis_variances=basis_var,
        biophysical=dataclasses.replace(
            bio,
            gain_cv=stds[:, 0],
            jitter_std=None if bio.jitter_std is None else stds[:, 1],
        ),
    )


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
    biophysical : BiophysicalCovariance or None, optional
        Parameters of physically structured component covariances (gain,
        jitter, free factor over the measured noise), or None (default) for
        unstructured covariances. ``basis`` and ``basis_variances`` hold the
        covariances either way.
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
    biophysical: BiophysicalCovariance | None = None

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


def _eigendecompose_local_covariance(
    cov: np.ndarray,
    local_noise_var: np.ndarray,
    *,
    covariance_rank: int | None,
    max_rank: int,
    full_rank_floor: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Factor a local covariance ``cov`` into orthonormal ``(Q, lam)`` in noise units.

    Parameters
    ----------
    cov : np.ndarray, shape (m, m)
        Symmetric positive semi-definite sample covariance on the ``m`` valid
        channels of component ``k``.
    local_noise_var : np.ndarray, shape (m,)
        Diagonal residual noise variance ``Psi_{S_k}`` on those channels.
    covariance_rank : int or None
        Requested factor rank; None (or ``>= m``) keeps all ``m`` eigenmodes.
    max_rank : int
        Padded output rank ``R >= min(m, covariance_rank or m)``.
    full_rank_floor : float or None
        When not None and full-rank mode applies (``covariance_rank is None``
        or ``covariance_rank >= m``), adds ``full_rank_floor * I`` to ``cov``
        and allows arbitrary positive eigenvalues ``lam > 0`` (exact unconstrained
        full covariance). Otherwise applies the Tipping-Bishop factor-analysis
        floor ``lam >= 1.0`` (i.e. ``Sigma_k = Psi + U_k U_k^T``).

    Returns
    -------
    q_padded : np.ndarray, shape (m, max_rank)
        Orthonormal columns in ``local_noise_var``-standardized coordinates.
    lam_padded : np.ndarray, shape (max_rank,)
        Positive eigenvalues (1.0 on unused columns).
    """
    m = cov.shape[0]
    q_out = np.zeros((m, max_rank), dtype=np.float64)
    lam_out = np.ones(max_rank, dtype=np.float64)
    is_full = covariance_rank is None or covariance_rank >= m
    inv_sqrt = 1.0 / np.sqrt(local_noise_var)

    if is_full and full_rank_floor is not None:
        # Exact constrained Gaussian MLE under Sigma >= full_rank_floor * I:
        # clamp eigenvalues in the coordinate system where the floor is defined
        # rather than shifting eigenvalues that already exceed the floor.
        sym = 0.5 * (cov + cov.T)
        raw_vals, raw_vecs = np.linalg.eigh(sym)
        clamped_vals = np.maximum(raw_vals, float(full_rank_floor))
        if np.allclose(local_noise_var, 1.0, rtol=0.0, atol=1e-12):
            order = np.argsort(clamped_vals)[::-1]
            q_out[:, :m] = raw_vecs[:, order]
            lam_out[:m] = clamped_vals[order]
            return q_out, lam_out
        sym_clamped = (raw_vecs * clamped_vals[None, :]) @ raw_vecs.T
        std_cov = (inv_sqrt[:, None] * sym_clamped) * inv_sqrt[None, :]
        std_cov = 0.5 * (std_cov + std_cov.T)
        eigvals, eigvecs = np.linalg.eigh(std_cov)
        order = np.argsort(eigvals)[::-1]
        q_out[:, :m] = eigvecs[:, order]
        lam_out[:m] = np.maximum(eigvals[order], 1e-12)
        return q_out, lam_out

    r_eff = m if covariance_rank is None else min(int(covariance_rank), m)
    sym = 0.5 * (cov + cov.T)
    std_cov = (inv_sqrt[:, None] * sym) * inv_sqrt[None, :]
    std_cov = 0.5 * (std_cov + std_cov.T)
    eigvals, eigvecs = np.linalg.eigh(std_cov)
    order = np.argsort(eigvals)[::-1][:r_eff]
    top_vals = np.maximum(eigvals[order], 1.0)
    top_vecs = eigvecs[:, order]
    q_out[:, :r_eff] = top_vecs
    lam_out[:r_eff] = top_vals
    return q_out, lam_out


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

    for k in range(n_comp):
        mask_k = support_mask[k]
        ch_k = support_indices[k, mask_k]
        means[k, mask_k] = mixture.means[k, ch_k]
        peaks[k] = int(np.argmax(np.abs(mixture.means[k] - bg_mean)))
        q_k, lam_k = _eigendecompose_local_covariance(
            covs[k][np.ix_(ch_k, ch_k)],
            noise_var[ch_k],
            covariance_rank=covariance_rank,
            max_rank=rank,
            full_rank_floor=full_floor,
        )
        basis[k, mask_k, :] = q_k
        basis_variances[k, :] = lam_k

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


def _initialize_probe_mixture(
    marks: np.ndarray,
    weights: np.ndarray,
    *,
    contact_positions: np.ndarray | None,
    noise_covariance: np.ndarray | None,
    neighborhood_radius: float | None,
    max_local_channels: int | None,
    covariance_rank: int | None,
    n_mark_components: int,
    mark_weight_concentration: float | None,
    mark_reg_covar: float,
    mark_fit_max_spikes: int,
    mark_max_iter: int,
    mark_tol: float,
    mark_random_state: int,
    tail_df: float | None = None,
) -> ProbeMarkMixture:
    """Initialize a ``ProbeMarkMixture`` for one electrode (tiled or single-group)."""
    marks = np.asarray(marks, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    positive = weights > 0.0
    marks, weights = marks[positive], weights[positive]
    n_spikes, n_channels = marks.shape

    if noise_covariance is not None:
        whitener, log_det_whitener = compute_zca_whitener(noise_covariance)
        y = marks @ whitener
        # In ZCA-whitened coordinates, background noise covariance is I_C (variance 1.0).
        effective_reg_covar = 1.0
    else:
        whitener = None
        log_det_whitener = 0.0
        y = marks
        effective_reg_covar = mark_reg_covar

    if contact_positions is not None:
        nbr_indices, nbr_mask, radius = compute_local_neighborhoods(
            contact_positions,
            neighborhood_radius=neighborhood_radius,
            max_local_channels=max_local_channels,
        )
        c_loc = int(nbr_indices.shape[1])
        tiles, tile_supports = build_probe_tiles(
            contact_positions, radius=radius, max_local_channels=max_local_channels
        )
    else:
        nbr_indices = np.broadcast_to(
            np.arange(n_channels, dtype=np.int32)[None, :], (n_channels, n_channels)
        ).copy()
        nbr_mask = np.ones((n_channels, n_channels), dtype=bool)
        c_loc = n_channels
        tiles = [np.arange(n_channels, dtype=np.int32)]
        tile_supports = [np.arange(n_channels, dtype=np.int32)]

    has_silent_channels = not (c_loc == n_channels and np.all(nbr_mask))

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

    init_bg = (
        _estimate_channel_baseline(y, weights)
        if has_silent_channels
        else np.zeros(n_channels, dtype=np.float64)
    )

    # Single-tile path (no geometry, or electrode fits in one local neighborhood).
    if len(tiles) == 1:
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

    # Multi-tile dense shank: route spikes by baseline-relative peak contact to
    # disjoint tiles, budget n_mark_components across active tiles proportionally
    # to spike weight, fit local DP-VB mixtures on each tile's contact support,
    # and merge into one unified whole-shank ProbeMarkMixture.
    contact_to_tile = np.empty(n_channels, dtype=np.int32)
    for tile_idx, members in enumerate(tiles):
        contact_to_tile[members] = tile_idx

    spike_peaks = np.argmax(np.abs(y - init_bg[None, :]), axis=1)
    spike_tiles = contact_to_tile[spike_peaks]

    total_weight = float(np.sum(weights))
    active_tiles: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for tile_idx, support_ch in enumerate(tile_supports):
        in_tile = spike_tiles == tile_idx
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
    is_silent = silent_mask[spike_peaks]  # (N, C)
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
    full_floor = effective_reg_covar if covariance_rank is None else None
    for k in range(n_comp):
        mask_k = sup_mask_arr[k]
        ch_k = sup_idx_arr[k, mask_k]
        q_k, lam_k = _eigendecompose_local_covariance(
            comp_covs_local[k],
            noise_var[ch_k],
            covariance_rank=covariance_rank,
            max_rank=rank,
            full_rank_floor=full_floor,
        )
        basis[k, mask_k, :] = q_k
        basis_variances[k, :] = lam_k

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
) -> jax.Array:
    """Return ``(K, C)`` mask with 1.0 on channels outside ``S_k`` and 0.0 inside."""
    n_comp = support_indices.shape[0]
    in_sup = jnp.zeros((n_comp, n_channels + 1), dtype=dtype)
    idx = jnp.where(support_mask, support_indices, n_channels)
    k_idx = jnp.arange(n_comp)[:, None]
    in_sup = in_sup.at[k_idx, idx].set(jnp.asarray(1.0, dtype=dtype))
    return jnp.asarray(1.0, dtype=dtype) - in_sup[:, :n_channels]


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
) -> jax.Array:
    """Evaluate exact component log-densities via cancellation-free orthonormal Woodbury.

    When ``tail_df is None`` (default), evaluates exact Gaussians. When
    ``tail_df`` is set (``> 3.0``), evaluates the factored heavy-tailed density
    (5-point Gamma-quantile Gaussian scale mixture on ``S_k`` times independent
    1-D 5-point Gamma-quantile Gaussian scale mixtures outside ``S_k``).
    """
    dtype = features.dtype
    n_channels = features.shape[1]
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
            bg_std = (features - background_mean[None, :]) * inv_std[None, :]
            bg_sq = bg_std * bg_std  # (B, C)
            outside_mask = _outside_support_mask(
                support_indices, support_mask, n_channels, dtype
            )  # (K, C)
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
            d2_outside = jnp.where(
                has_inf_out,
                jnp.asarray(jnp.inf, dtype=dtype),
                jnp.matmul(
                    safe_bg_sq, outside_mask.T, precision=jax.lax.Precision.HIGHEST
                ),
            )

        log_norm = jnp.asarray(
            -0.5 * n_channels * np.log(2.0 * np.pi) + log_det_whitener, dtype=dtype
        ) - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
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
                support_indices, support_mask, n_channels, dtype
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
        log_norm = jnp.asarray(
            -0.5 * n_channels * np.log(2.0 * np.pi) + log_det_whitener, dtype=dtype
        ) - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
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
) -> jax.Array:
    """Evaluate exact Woodbury log-densities only on per-spike candidate components."""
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
                support_indices, support_mask, n_channels, dtype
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

        log_norm = jnp.asarray(
            -0.5 * n_channels * np.log(2.0 * np.pi) + log_det_whitener, dtype=dtype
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
                support_indices, support_mask, n_channels, dtype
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
        log_norm = jnp.asarray(
            -0.5 * n_channels * np.log(2.0 * np.pi) + log_det_whitener, dtype=dtype
        ) - jnp.asarray(0.5, dtype=dtype) * jnp.sum(jnp.log(noise_variance))
        log_density = log_norm + log_p_loc + log_p_off

    return jnp.where(
        c_valid & jnp.isfinite(log_density),
        log_density,
        jnp.asarray(-jnp.inf, dtype=dtype),
    )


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
    tail_df: float | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Split-position responsibilities and weighted spike log-likelihood for one block.

    Each spike is scored as prediction scores it, by its signal intensity
    ``sum_k lambda_k(x) g_k(m)`` plus its background intensity ``beta q(m)``
    (``log_background``), so the responsibilities of the components sum to the
    signal's share and a spike no component explains goes to the background.
    A signal intensity that is not finite (a density that overflowed float32)
    counts as no signal. Returns the number of positive-share spikes whose
    total intensity is still not finite, for the caller to refuse.
    """
    dtype = features.dtype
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
    ) + log_det_whitener.astype(dtype)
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


class _DeviceSpikes(NamedTuple):
    """One electrode's EM spikes on the device, in zero-padded E-step blocks.

    Every block holds ``block`` rows; the last is zero-padded (padded rows
    have zero shares, so they add nothing to the log likelihood).
    """

    marks: list[jax.Array]  # each (block, n_channels) float32, noise-whitened
    cells_left: list[jax.Array]  # each (block,) int32 position cell
    cells_right: list[jax.Array]
    left_share: list[jax.Array]  # each (block,) float32
    right_share: list[jax.Array]
    log_background: list[jax.Array]  # each (block,) float32 log beta q(m)
    n_spikes: int


def _device_spikes(
    marks_whitened: np.ndarray,
    cells_left: np.ndarray,
    cells_right: np.ndarray,
    left_share: np.ndarray,
    right_share: np.ndarray,
    log_background: np.ndarray,
) -> _DeviceSpikes:
    """Upload one electrode's EM spikes once, split into E-step blocks.

    Parameters
    ----------
    marks_whitened : np.ndarray, shape (n_spikes, n_channels)
        Noise-whitened marks.
    cells_left, cells_right : np.ndarray, shape (n_spikes,)
        Position cell of each spike's bracketing tracking samples.
    left_share, right_share : np.ndarray, shape (n_spikes,)
        Each spike's weight on its bracketing samples.
    log_background : np.ndarray, shape (n_spikes,)
        Each spike's background log intensity ``log beta + log q(m)``.

    Returns
    -------
    spikes : _DeviceSpikes
    """
    n_spikes = len(marks_whitened)
    block = min(_E_STEP_BLOCK, max(n_spikes, 1))

    def blocks(values: np.ndarray, dtype: type) -> list[jax.Array]:
        return [
            jnp.asarray(
                pad_rows(np.asarray(values[start : start + block], dtype), block)
            )
            for start in range(0, n_spikes, block)
        ]

    return _DeviceSpikes(
        marks=blocks(marks_whitened, np.float32),
        cells_left=blocks(cells_left, np.int32),
        cells_right=blocks(cells_right, np.int32),
        left_share=blocks(left_share, np.float32),
        right_share=blocks(right_share, np.float32),
        log_background=blocks(log_background, np.float32),
        n_spikes=n_spikes,
    )


@jax.jit
def _gather_block_log_rates(
    cell_log_rates: jax.Array, cells_left: jax.Array, cells_right: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Log rates ``(block, n_components)`` at a block's left and right cells.

    One compiled call per block: indexing a device array from Python costs
    more than the gather itself.
    """
    return cell_log_rates[cells_left], cell_log_rates[cells_right]


def _e_step_electrode(
    spikes: _DeviceSpikes,
    mixture: ProbeMarkMixture,
    cell_log_rates: jax.Array,
) -> tuple[jax.Array, jax.Array, float]:
    """Compute exact split-position responsibilities and weighted spike LL.

    Parameters
    ----------
    spikes : _DeviceSpikes
        The electrode's spikes, from :func:`_device_spikes`.
    mixture : ProbeMarkMixture
        The electrode's mark mixture.
    cell_log_rates : jax.Array, shape (n_position_cells, n_components)
        float32 log rate of each component in each position cell.

    Returns
    -------
    resp_left, resp_right : jax.Array, shape (n_padded_spikes, n_components)
        float32 responsibilities at each spike's left and right bracketing
        sample, on the device; rows past ``spikes.n_spikes`` are padding. They
        sum to each spike's signal share; the rest is the background's.
    log_likelihood : float
        Share-weighted sum of the spikes' log mark intensities, signal plus
        background, as prediction scores them.

    Raises
    ------
    ValidationError
        If a spike has neither a finite signal nor a finite background
        intensity.
    """
    n_comp = mixture.n_components
    all_full = mixture.all_full_support
    means = jnp.asarray(mixture.means, dtype=jnp.float32)
    basis = jnp.asarray(mixture.basis, dtype=jnp.float32)
    basis_var = jnp.asarray(mixture.basis_variances, dtype=jnp.float32)
    sup_idx = jnp.asarray(mixture.support_indices, dtype=jnp.int32)
    sup_mask = jnp.asarray(mixture.support_mask)
    noise_var = jnp.asarray(mixture.noise_variance, dtype=jnp.float32)
    bg_mean = jnp.asarray(mixture.background_mean, dtype=jnp.float32)
    is_comp = jnp.ones((n_comp,), dtype=bool)
    log_det_w = jnp.asarray(mixture.log_det_whitener, dtype=jnp.float32)

    resp_l_blocks: list[jax.Array] = []
    resp_r_blocks: list[jax.Array] = []
    ll_blocks: list[jax.Array] = []
    unscorable_blocks: list[jax.Array] = []
    # Dispatch every block before reading any result back, so the device
    # never waits on the host between blocks.
    for y_blk, cells_l, cells_r, ls_blk, rs_blk, bg_blk in zip(
        spikes.marks,
        spikes.cells_left,
        spikes.cells_right,
        spikes.left_share,
        spikes.right_share,
        spikes.log_background,
        strict=True,
    ):
        log_rates_l, log_rates_r = _gather_block_log_rates(
            cell_log_rates, cells_l, cells_r
        )
        rl_blk, rr_blk, ll_blk, bad_blk = _e_step_block(
            y_blk,
            means,
            basis,
            basis_var,
            sup_idx,
            sup_mask,
            noise_var,
            bg_mean,
            is_comp,
            log_rates_l,
            log_rates_r,
            ls_blk,
            rs_blk,
            log_det_w,
            bg_blk,
            all_full_support=all_full,
            tail_df=mixture.tail_df,
        )
        resp_l_blocks.append(rl_blk)
        resp_r_blocks.append(rr_blk)
        ll_blocks.append(ll_blk)
        unscorable_blocks.append(bad_blk)
    n_unscorable = int(np.sum(np.asarray(jnp.stack(unscorable_blocks))))
    if n_unscorable:
        msg = (
            f"{n_unscorable} encoding spikes have a log intensity that is not "
            "finite (no finite signal or background density)"
        )
        raise ValidationError(
            msg,
            hint="Check the marks for non-finite or absurd values.",
        )
    total_ll = 0.0
    for ll_blk in np.asarray(jnp.stack(ll_blocks)):
        total_ll += float(ll_blk)
    return jnp.concatenate(resp_l_blocks), jnp.concatenate(resp_r_blocks), total_ll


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


@jax.jit
def _full_moments_device(
    marks: jax.Array,
    left_share: jax.Array,
    right_share: jax.Array,
    resp_left: jax.Array,
    resp_right: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Responsibility-weighted moments of every component, two-pass, on the device.

    Parameters
    ----------
    marks : jax.Array, shape (n_blocks, block, n_channels)
        float32 whitened marks in E-step blocks (zero-share padding rows).
    left_share, right_share : jax.Array, shape (n_blocks, block)
        Each spike's weight on its bracketing samples.
    resp_left, resp_right : jax.Array, shape (n_blocks, block, n_components)
        E-step responsibilities at the bracketing samples.

    Returns
    -------
    mass : jax.Array, shape (n_components,)
    means : jax.Array, shape (n_components, n_channels)
    eigenvalues : jax.Array, shape (n_components, n_channels)
        Ascending eigenvalues of each component's weighted covariance.
    eigenvectors : jax.Array, shape (n_components, n_channels, n_channels)
        Matching eigenvectors (columns), in channel order.
    """
    highest = jax.lax.Precision.HIGHEST
    n_comp = resp_left.shape[2]
    n_ch = marks.shape[2]

    def gamma(i: jax.Array) -> jax.Array:
        return (
            left_share[i][:, None] * resp_left[i]
            + right_share[i][:, None] * resp_right[i]
        )

    def first_pass(
        carry: tuple[jax.Array, jax.Array], i: jax.Array
    ) -> tuple[tuple[jax.Array, jax.Array], None]:
        mass, first = carry
        g = gamma(i)
        return (
            mass + jnp.sum(g, axis=0),
            first + jnp.matmul(g.T, marks[i], precision=highest),
        ), None

    blocks = jnp.arange(marks.shape[0])
    (mass, first), _ = jax.lax.scan(
        first_pass,
        (jnp.zeros(n_comp, marks.dtype), jnp.zeros((n_comp, n_ch), marks.dtype)),
        blocks,
    )
    safe_mass = jnp.maximum(mass, jnp.asarray(1e-30, marks.dtype))
    means = first / safe_mass[:, None]

    def second_pass(scatter: jax.Array, i: jax.Array) -> tuple[jax.Array, None]:
        # Deviations from each component's own mean: no cancellation.
        dev = marks[i][:, None, :] - means[None, :, :]  # (block, K, C)
        weighted = gamma(i)[:, :, None] * dev
        return scatter + jnp.einsum(
            "bkc,bkd->kcd", weighted, dev, precision=highest
        ), None

    scatter, _ = jax.lax.scan(
        second_pass, jnp.zeros((n_comp, n_ch, n_ch), marks.dtype), blocks
    )
    cov = scatter / safe_mass[:, None, None]
    cov = 0.5 * (cov + jnp.swapaxes(cov, 1, 2))
    eigenvalues, eigenvectors = jnp.linalg.eigh(cov)
    return mass, means, eigenvalues, eigenvectors


def _mark_m_step_full_device(
    spikes: _DeviceSpikes,
    resp_left: np.ndarray,
    resp_right: np.ndarray,
    previous: ProbeMarkMixture,
    *,
    variance_floor: float,
) -> ProbeMarkMixture:
    """Mark M-step of a full-support full-covariance mixture on the device.

    The same update as ``_mark_m_step`` in that case (weights, means and the
    full covariance of each component with eigenvalues floored at
    ``variance_floor``; a component without responsibility mass keeps its
    previous parameters), computed from the E-step's device-resident spikes
    and the E-step's float32 responsibilities (uploaded one electrode at a
    time, so the device holds no run's responsibilities between steps) in
    float32 instead of host float64.

    Parameters
    ----------
    spikes : _DeviceSpikes
        The electrode's E-step spikes.
    resp_left, resp_right : np.ndarray, shape (n_spikes, n_components)
        The E-step's responsibilities at each spike's bracketing samples.
    previous : ProbeMarkMixture
        The current mixture: full support, full-rank basis, no heavy tails.
    variance_floor : float
        Smallest covariance eigenvalue: 1 for whitened marks (the measured
        noise), otherwise ``mark_reg_covar``, as in ``_mark_m_step``.

    Returns
    -------
    mixture : ProbeMarkMixture
    """
    n_comp, n_ch = previous.n_components, previous.n_channels
    block = spikes.marks[0].shape[0]
    n_blocks = len(spikes.marks)
    # Zero-share blocks pad the count to a power of two, so electrodes and
    # runs of similar size share one compiled kernel.
    extra = (1 << max(n_blocks - 1, 0).bit_length()) - n_blocks

    def stacked(arrays: list[jax.Array]) -> jax.Array:
        out = jnp.stack(arrays)
        return jnp.pad(out, [(0, extra)] + [(0, 0)] * (out.ndim - 1))

    def blocked(resp: np.ndarray) -> jax.Array:
        rows = (n_blocks + extra) * block - resp.shape[0]
        return jnp.pad(jnp.asarray(resp, jnp.float32), ((0, rows), (0, 0))).reshape(
            n_blocks + extra, block, n_comp
        )

    mass, means, eigenvalues, eigenvectors = _full_moments_device(
        stacked(spikes.marks),
        stacked(spikes.left_share),
        stacked(spikes.right_share),
        blocked(resp_left),
        blocked(resp_right),
    )
    mass = np.asarray(mass, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    eigenvalues = np.maximum(np.asarray(eigenvalues, dtype=np.float64), variance_floor)
    eigenvectors = np.asarray(eigenvectors, dtype=np.float64)

    new_means = previous.means.copy()
    basis = previous.basis.copy()
    basis_var = previous.basis_variances.copy()
    for k in np.flatnonzero(mass > _MIN_RESPONSIBILITY_MASS):
        support = previous.support_indices[k]
        order = np.argsort(eigenvalues[k])[::-1]
        new_means[k] = means[k, support]
        basis[k] = eigenvectors[k][np.ix_(support, order)]
        basis_var[k] = eigenvalues[k, order]
    weights = np.maximum(mass, 1e-12)
    return dataclasses.replace(
        previous,
        weights=weights / weights.sum(),
        means=new_means,
        basis=basis,
        basis_variances=basis_var,
        noise_variance=np.ones(n_ch, dtype=np.float64),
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
    A mixture with ``biophysical`` set instead fits each component's
    structured covariance to its sample covariance about the updated mean
    (``_fit_biophysical_components``; ``covariance_rank`` is then unused).
    """
    n_comp = previous.n_components
    n_ch = previous.n_channels
    c_loc = previous.local_width
    rank = previous.basis_rank
    all_full = previous.all_full_support
    tail_df = previous.tail_df
    is_unconstrained_full = all_full and (
        covariance_rank is None or covariance_rank >= n_ch
    )

    gamma = weights[:, None] * responsibilities  # (N, K)
    comp_mass = np.sum(gamma, axis=0)  # (K,)
    total_mass = max(float(np.sum(comp_mass)), _MIN_RESPONSIBILITY_MASS)
    new_weights = np.maximum(comp_mass, 1e-12)
    new_weights = new_weights / np.sum(new_weights)
    psi_old = previous.noise_variance
    inv_std_old = 1.0 / np.sqrt(psi_old)

    if tail_df is not None:
        log_w_q, scales_q = _tail_scale_quadrature(tail_df)
        log_s_q = np.log(scales_q)

    # 1. Update silent-channel background mean (exact closed form) when C_loc < C.
    if all_full:
        bg_mean = previous.background_mean.copy()
        silent_weight_per_spike = np.empty((0, 0), dtype=np.float64)
        silent_scale_weight = np.empty((0, 0), dtype=np.float64)
    else:
        in_support = np.zeros((n_comp, n_ch), dtype=np.float64)
        for k in range(n_comp):
            in_support[k, previous.support_indices[k, previous.support_mask[k]]] = 1.0
        # Channel c of spike i is silent under the components that leave c off
        # their support. The background beta q(m) has no silent channels, so
        # its share of the spike (1 - sum_k responsibilities) is left out.
        silent_weight_per_spike = gamma @ (1.0 - in_support)  # (N, C)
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

    # Biophysical covariances, about the updated means (measured noise fixed).
    if previous.biophysical is not None:
        return _fit_biophysical_components(
            dataclasses.replace(
                previous, weights=new_weights, means=means, background_mean=bg_mean
            ),
            sample_covs,
            comp_mass,
            keep_better_previous=True,
        )

    # 3. Unconstrained full-covariance case (all channels, full rank).
    effective_reg = 1.0 if previous.noise_whitener is not None else mark_reg_covar
    if is_unconstrained_full:
        noise_var = np.ones(n_ch, dtype=np.float64)
        basis = np.zeros((n_comp, c_loc, rank), dtype=np.float64)
        basis_var = np.ones((n_comp, rank), dtype=np.float64)
        for k in range(n_comp):
            cov_k = sample_covs[k]
            if cov_k is None:
                basis[k] = previous.basis[k]
                basis_var[k] = previous.basis_variances[k]
                continue
            q_k, lam_k = _eigendecompose_local_covariance(
                cov_k,
                noise_var,
                covariance_rank=None,
                max_rank=rank,
                full_rank_floor=effective_reg,
            )
            basis[k] = q_k
            basis_var[k] = lam_k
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
    basis = np.zeros((n_comp, c_loc, rank), dtype=np.float64)
    basis_var = np.ones((n_comp, rank), dtype=np.float64)
    for k in range(n_comp):
        mask_k = previous.support_mask[k]
        ch_k = previous.support_indices[k, mask_k]
        cov_k = sample_covs[k]
        if cov_k is None:
            basis[k] = previous.basis[k]
            basis_var[k] = previous.basis_variances[k]
            continue
        q_k, lam_k = _eigendecompose_local_covariance(
            cov_k,
            psi_old[ch_k],
            covariance_rank=covariance_rank,
            max_rank=rank,
            full_rank_floor=full_floor,
        )
        basis[k, mask_k, :] = q_k
        basis_var[k, :] = lam_k

    # Step 4b: Constrained FA-EM update for shared diagonal Psi >= mark_reg_covar
    # when noise_whitener is None (and covariance_rank is finite, or C_loc < C).
    if previous.noise_whitener is None:
        residual_ss = np.zeros(n_ch, dtype=np.float64)
        if not all_full:
            residual_ss += np.sum(
                silent_scale_weight * (marks_whitened - bg_mean[None, :]) ** 2,
                axis=0,
            )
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
        for k in range(n_comp):
            mask_k = previous.support_mask[k]
            ch_k = previous.support_indices[k, mask_k]
            cov_k = sample_covs[k]
            if cov_k is None:
                continue
            q_k, lam_k = _eigendecompose_local_covariance(
                cov_k,
                psi_new[ch_k],
                covariance_rank=covariance_rank,
                max_rank=rank,
                full_rank_floor=full_floor,
            )
            basis[k, mask_k, :] = q_k
            basis_var[k, :] = lam_k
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


def _map_in_threads(function: Any, *iterables: Sequence[Any]) -> list[Any]:
    """``list(map(function, *iterables))`` evaluated on a thread pool.

    For independent per-electrode NumPy work, which mostly runs outside the
    GIL, so the electrodes overlap. Results keep the input order.

    BLAS runs single-threaded meanwhile (restored afterwards), for two
    reasons. Concurrent calls share OpenBLAS's threads, and its float64
    results depend on how many threads a call gets, which would make the
    fit differ from run to run. And scikit-learn's k-means limits BLAS to one
    thread while it runs and then restores the limit it found, which
    concurrent fits would interleave, leaving the process limited.
    """
    items = list(zip(*iterables, strict=True))
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(
            max_workers=max(1, min(len(items), os.cpu_count() or 1))
        ) as pool,
    ):
        return list(pool.map(lambda args: function(*args), items))


class _ElectrodeEvents(NamedTuple):
    """Positive-weight encoding spikes for one electrode."""

    marks_whitened: np.ndarray
    left: np.ndarray
    right: np.ndarray
    left_share: np.ndarray
    right_share: np.ndarray
    total_weight: np.ndarray
    primary_sample: np.ndarray


def _collect_electrode_events(
    support: EncodingSupport,
    weights: np.ndarray,
    support_position: np.ndarray,
    electrode_times: np.ndarray,
    electrode_marks: np.ndarray,
    *,
    allowed_samples: np.ndarray | None = None,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
):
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

    l_pos = support_position[l_orig]
    r_pos = support_position[r_orig]
    primary = np.where((r_pos < 0) | ((l_pos >= 0) & (l_sh >= r_sh)), l_pos, r_pos)
    return (
        electrode_marks[sp_idx],
        l_pos,
        r_pos,
        l_sh,
        r_sh,
        primary,
    )


def _soft_cell_counts(
    events_list: list[_ElectrodeEvents],
    responsibilities_list: list[tuple[np.ndarray, np.ndarray]],
    sample_cells: np.ndarray,
    n_cells: int,
) -> np.ndarray:
    """Sum split-position responsibility-weighted spike shares into position cells."""
    rows: list[np.ndarray] = []
    for events, (resp_l, resp_r) in zip(
        events_list, responsibilities_list, strict=True
    ):
        n_comp = resp_l.shape[1]
        counts = np.zeros((n_cells, n_comp), dtype=np.float64)
        for sample, share, resp in (
            (events.left, events.left_share, resp_l),
            (events.right, events.right_share, resp_r),
        ):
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
        rows.append(counts.T)
    return np.concatenate(rows, axis=0) if rows else np.zeros((0, n_cells))


def _contiguous_exposure_blocks(
    exposure_weights: np.ndarray, n_blocks: int
) -> list[np.ndarray]:
    """Split positive-exposure samples into ``n_blocks`` contiguous equal-exposure masks."""
    positive_idx = np.flatnonzero(exposure_weights > 0.0)
    if positive_idx.size < n_blocks or n_blocks < 2:
        return []
    cum = np.cumsum(exposure_weights[positive_idx])
    total = float(cum[-1])
    if total <= 0.0:
        return []
    block_id = np.minimum(np.floor(cum / total * n_blocks).astype(int), n_blocks - 1)
    masks: list[np.ndarray] = []
    for b in range(n_blocks):
        mask = np.zeros(len(exposure_weights), dtype=bool)
        mask[positive_idx[block_id == b]] = True
        if np.any(mask):
            masks.append(mask)
    return masks if len(masks) >= 2 else []


class _BiophysicalSettings(NamedTuple):
    """Fit options of biophysical covariances (raw mark units, per electrode)."""

    zero_waveform_marks: list[np.ndarray | None]
    time_derivatives: list[np.ndarray | None]
    free_rank: int
    gain_cv_prior: float
    jitter_std_prior: float
    prior_log_std: float


def _with_biophysical_covariance(
    mixture: ProbeMarkMixture,
    settings: _BiophysicalSettings,
    electrode: int,
    total_weight: float,
) -> ProbeMarkMixture:
    """Project an initial mixture's covariances onto the biophysical family.

    Each component's structured covariance is fit to its initial covariance,
    as if that were its sample covariance over its share of ``total_weight``,
    starting at the prior centres. The raw-unit zero-waveform marks ``m0`` and
    time-derivative operator ``D`` are carried into the whitened coordinates
    ``y = m W`` as ``m0 W`` and ``W^{-1} D W``.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        Initial mixture fit with measured-noise whitening.
    settings : _BiophysicalSettings
        The fit's biophysical options.
    electrode : int
        Index of the mixture's electrode in ``settings``' lists.
    total_weight : float
        Total spike weight the mixture was fit to.

    Returns
    -------
    mixture : ProbeMarkMixture
    """
    whitener = mixture.noise_whitener
    assert whitener is not None
    n_comp, n_ch = mixture.n_components, mixture.n_channels
    zero = settings.zero_waveform_marks[electrode]
    derivative = settings.time_derivatives[electrode]
    bio = BiophysicalCovariance(
        gain_cv=np.full(n_comp, settings.gain_cv_prior),
        jitter_std=(
            None if derivative is None else np.full(n_comp, settings.jitter_std_prior)
        ),
        zero_waveform_marks=(
            np.zeros(n_ch) if zero is None else np.asarray(zero @ whitener)
        ),
        time_derivative=(
            None
            if derivative is None
            else np.linalg.solve(whitener, derivative @ whitener)
        ),
        free_rank=settings.free_rank,
        gain_cv_prior=settings.gain_cv_prior,
        jitter_std_prior=settings.jitter_std_prior,
        prior_log_std=settings.prior_log_std,
    )
    covs: list[np.ndarray | None] = []
    for k in range(n_comp):
        q = mixture.basis[k, mixture.support_mask[k], :]
        lam = mixture.basis_variances[k]
        covs.append(np.eye(len(q)) + (q * (lam - 1.0)[None, :]) @ q.T)
    return _fit_biophysical_components(
        dataclasses.replace(mixture, biophysical=bio),
        covs,
        mixture.weights * total_weight,
        keep_better_previous=False,
    )


class _EMRun:
    """Lockstep generalized-EM state for one full or inner-validation fit.

    Construction collects the run's electrodes; ``_start_runs`` then fits the
    initial mark mixtures of several runs together and starts each run.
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
        init_kwargs: dict[str, Any],
        emission_knot_spacing: float,
        log_rate_prior_std: float,
        rate_map_basis: RateMapBasis,
        n_rate_map_modes: int | None,
        covariance_rank: int | None,
        mark_reg_covar: float,
        warn_empty: bool,
        biophysical: _BiophysicalSettings | None = None,
        train_sample_mask: np.ndarray | None = None,
        validation: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.covariance_rank = covariance_rank
        self.mark_reg_covar = mark_reg_covar
        self.biophysical = biophysical
        weight_sum = float(exposure_weights.sum())
        self.prepared = prepare_rate_map_basis(
            environment,
            environment.place_bin_edges_,
            interior_place_bin_centers,
            encoding_positions,
            exposure_weights[support.indices],
            emission_knot_spacing=emission_knot_spacing,
            log_rate_prior_std=log_rate_prior_std,
            rate_map_basis=rate_map_basis,
            n_rate_map_modes=n_rate_map_modes,
        )

        self.mark_mixtures: list[ProbeMarkMixture | None] = []
        self.mean_rates: list[float] = []
        self.fitted_indices: list[int] = []
        self.fitted: list[ProbeMarkMixture] = []
        self.events: list[_ElectrodeEvents] = []
        self.device_spikes: list[_DeviceSpikes] = []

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
            self.mark_mixtures.append(None)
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
        self.collected = collected
        self._init_kwargs = init_kwargs
        self._support = support
        self._support_position = support_position
        self._spike_times = spike_times
        self._spike_marks = spike_marks
        self._validation = validation

    def fit_initial_mixture(
        self, entry: tuple[int, tuple[np.ndarray, ...], Any, Any]
    ) -> tuple[
        ProbeMarkMixture, np.ndarray, np.ndarray, MarkReference | None, np.ndarray
    ]:
        """Fit one collected electrode's initial mark mixture.

        Returns the mixture, the electrode's whitened marks, their
        position-free responsibilities under the mixture (iteration 0), the
        electrode's reference mark density and its spikes' background log
        intensities ``log beta + log q(m)``.
        """
        electrode, raw, pos_c, noise_c = entry
        mixture = _initialize_probe_mixture(
            raw[0],
            raw[3] + raw[4],
            contact_positions=pos_c,
            noise_covariance=noise_c,
            covariance_rank=self.covariance_rank,
            mark_reg_covar=self.mark_reg_covar,
            **self._init_kwargs,
        )
        if self.biophysical is not None:
            mixture = _with_biophysical_covariance(
                mixture,
                self.biophysical,
                electrode,
                float(np.sum(raw[3] + raw[4])),
            )
        marks_whitened = mixture.whiten_marks(raw[0])
        # Each spike's background intensity beta q(m), from the same reference
        # mark density the detector fits for No-Spike (fit_mark_references on
        # the training marks at this algorithm's mark_reference_scale), so the
        # EM objective is the likelihood prediction uses.
        reference = fit_mark_references(
            [raw[0]],
            mark_reference_scale(mark_reg_covar=self.mark_reg_covar),
            [raw[3] + raw[4]],
        )[0]
        log_background = background_log_intensity(reference, raw[0], LOG_RATE_EPS_HZ)
        responsibilities = _position_free_responsibilities(
            mixture,
            marks_whitened,
            np.log(max(self.mean_rates[electrode], RATE_EPS_HZ)),
            log_background,
        )
        return mixture, marks_whitened, responsibilities, reference, log_background

    def start(
        self,
        initial: list[
            tuple[
                ProbeMarkMixture,
                np.ndarray,
                np.ndarray,
                MarkReference | None,
                np.ndarray,
            ]
        ],
    ) -> None:
        """Set up the run from ``fit_initial_mixture``'s results (``collected`` order)."""
        support = self._support
        support_position = self._support_position
        spike_times = self._spike_times
        spike_marks = self._spike_marks
        validation = self._validation
        self.mark_reference: list[MarkReference | None] = []
        self.log_background: list[np.ndarray] = []
        for (electrode, kept, _, _), (
            mixture,
            marks_whitened,
            _,
            reference,
            log_background,
        ) in zip(self.collected, initial, strict=True):
            _, left, right, l_sh, r_sh, primary = kept
            self.mark_reference.append(reference)
            self.log_background.append(log_background)
            self.mark_mixtures[electrode] = mixture
            self.fitted_indices.append(electrode)
            self.fitted.append(mixture)
            self.events.append(
                _ElectrodeEvents(
                    marks_whitened=marks_whitened,
                    left=left,
                    right=right,
                    left_share=l_sh,
                    right_share=r_sh,
                    total_weight=l_sh + r_sh,
                    primary_sample=primary,
                )
            )
            self.device_spikes.append(
                _device_spikes(
                    self.events[-1].marks_whitened,
                    *self._spike_cells(left, right),
                    l_sh,
                    r_sh,
                    self.log_background[-1],
                )
            )

        self.total_spike_weight = sum(
            float(np.sum(ev.total_weight)) for ev in self.events
        )
        # Iteration 0: exact two-stage fit (position-free mark responsibilities,
        # identical on both bracketing endpoints).
        init_resp = [(r0, r0) for _, _, r0, _, _ in initial]
        self._fit_rate_maps(init_resp, warm_start=False, max_steps=None, warn=True)
        self.train_log_likelihood: list[float] = []
        self.validation_nats: list[float] = []
        self.validation_log_likelihood: list[float] = []
        self._responsibilities: list[tuple[np.ndarray, np.ndarray]] = init_resp

        # Prepare validation spikes & validation cell exposure if requested.
        self._val_data: dict[str, Any] | None = None
        if validation is not None and self.fitted:
            val_w, val_exp, val_sample_mask = validation
            val_events: list[tuple[int, _DeviceSpikes]] = []
            val_spikes = 0.0
            for fit_idx, electrode in enumerate(self.fitted_indices):
                raw_v = _collect_electrode_events(
                    support,
                    val_w,
                    support_position,
                    spike_times[electrode],
                    spike_marks[electrode],
                    allowed_samples=val_sample_mask,
                )
                if raw_v is None:
                    continue
                v_marks, v_left, v_right, v_l_sh, v_r_sh, _ = raw_v
                val_spikes += float(np.sum(v_l_sh + v_r_sh))
                val_events.append(
                    (
                        fit_idx,
                        _device_spikes(
                            self.fitted[fit_idx].whiten_marks(v_marks),
                            *self._spike_cells(v_left, v_right),
                            v_l_sh,
                            v_r_sh,
                            background_log_intensity(
                                self.mark_reference[fit_idx], v_marks, LOG_RATE_EPS_HZ
                            ),
                        ),
                    )
                )
            val_exp_support = val_exp[support.indices]
            val_exp_cells = np.bincount(
                self.prepared.sample_cells,
                weights=val_exp_support,
                minlength=self.prepared.n_position_cells,
            )
            self._val_data = {
                "events": val_events,
                "cell_exposure": val_exp_cells,
                "spikes": val_spikes,
            }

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

    def _fit_rate_maps(
        self,
        responsibilities: list[tuple[np.ndarray, np.ndarray]],
        *,
        warm_start: bool,
        max_steps: int | None,
        warn: bool,
    ) -> None:
        if not self.fitted:
            n_coef = int(self.prepared.emission_predict_matrix.shape[1])
            n_bins = int(self.prepared.emission_predict_matrix.shape[0])
            self.coefficients = np.zeros((0, n_coef), dtype=np.float32)
            self.interior_rates = np.zeros((n_bins, 0), dtype=np.float32)
            self.cell_rates = np.zeros(
                (self.prepared.n_position_cells, 0), dtype=np.float32
            )
            return
        cell_counts = _soft_cell_counts(
            self.events,
            responsibilities,
            self.prepared.sample_cells,
            self.prepared.n_position_cells,
        )
        init_coef = self.coefficients if warm_start else None
        coef, interior_rates = fit_prepared_rate_maps(
            self.prepared,
            cell_counts,
            initial_coefficients=init_coef,
            max_steps=max_steps,
            warn_on_nonconvergence=warn,
        )
        self.coefficients = np.asarray(coef)
        self.interior_rates = np.asarray(interior_rates)
        self.cell_rates = np.asarray(
            glm_rates(self.prepared.emission_design_matrix, coef)
        )

    def evaluate(self) -> None:
        """Run exact split-position E-step and record penalized & validation LL."""
        if not self.fitted:
            return
        # float32 log rates on the device, gathered there per spike block.
        cell_log_rates = jnp.asarray(np.log(self.cell_rates))  # (n_cells, total_K)
        offsets: list[slice] = []
        offset = 0
        for mixture in self.fitted:
            offsets.append(slice(offset, offset + mixture.n_components))
            offset += mixture.n_components
        responsibilities: list[tuple[np.ndarray, np.ndarray]] = []
        spike_ll = 0.0
        for mixture, spikes, maps in zip(
            self.fitted, self.device_spikes, offsets, strict=True
        ):
            resp_l, resp_r, e_ll = _e_step_electrode(
                spikes, mixture, cell_log_rates[:, maps]
            )
            # Kept as float32 on the host: every use promotes them exactly to
            # float64, and converting first would double the transfer's cost.
            responsibilities.append(
                (
                    np.asarray(resp_l)[: spikes.n_spikes],
                    np.asarray(resp_r)[: spikes.n_spikes],
                )
            )
            spike_ll += e_ll
        self._responsibilities = responsibilities

        expected_count = float(
            np.asarray(self.cell_rates, dtype=np.float64).sum(axis=1)
            @ np.asarray(self.prepared.cell_exposure, dtype=np.float64)
        )
        l2_term = self.prepared.l2_penalty * float(
            np.sum(np.asarray(self.coefficients[:, 1:], dtype=np.float64) ** 2)
        )
        penalized_ll = spike_ll - expected_count - l2_term
        self.train_log_likelihood.append(
            penalized_ll / max(self.total_spike_weight, 1.0)
        )

        if self._val_data is not None:
            val_ll = 0.0
            for fit_idx, spikes in self._val_data["events"]:
                _, _, e_vll = _e_step_electrode(
                    spikes, self.fitted[fit_idx], cell_log_rates[:, offsets[fit_idx]]
                )
                val_ll += e_vll
            val_expected = float(
                np.asarray(self.cell_rates, dtype=np.float64).sum(axis=1)
                @ np.asarray(self._val_data["cell_exposure"], dtype=np.float64)
            )
            nats = val_ll - val_expected
            self.validation_nats.append(nats)
            self.validation_log_likelihood.append(
                nats / max(float(self._val_data["spikes"]), 1.0)
            )

    def _device_m_step_applies(self, mixture: ProbeMarkMixture) -> bool:
        """Whether ``_mark_m_step_full_device`` can compute this mixture's M-step.

        It covers the full-support full-covariance case without heavy tails
        or biophysical structure.
        """
        return (
            mixture.all_full_support
            and mixture.tail_df is None
            and mixture.biophysical is None
            and mixture.basis_rank == mixture.n_channels
            and (
                self.covariance_rank is None
                or self.covariance_rank >= mixture.n_channels
            )
        )

    def step(self, *, max_glm_steps: int | None, warn_glm: bool) -> None:
        """Apply one generalized-EM M-step (marks + warm-started GLM rate maps)."""
        if not self.fitted:
            return

        def mark_step(
            ev: _ElectrodeEvents,
            responsibilities: tuple[np.ndarray, np.ndarray],
            mixture: ProbeMarkMixture,
        ) -> ProbeMarkMixture:
            resp_l, resp_r = responsibilities
            # Combine split-position responsibilities using exact endpoint shares.
            gamma = ev.left_share[:, None] * resp_l + ev.right_share[:, None] * resp_r
            resp_mark = gamma / np.maximum(ev.total_weight[:, None], 1e-300)
            return _mark_m_step(
                ev.marks_whitened,
                ev.total_weight,
                resp_mark,
                mixture,
                covariance_rank=self.covariance_rank,
                mark_reg_covar=self.mark_reg_covar,
            )

        # On CPU the threaded float64 host M-step is faster (RS58 scale, 11
        # electrodes: 0.4-0.6 s against 3.1 s per step), so the device M-step
        # runs only where the E-step's spikes live on an accelerator.
        on_accelerator = all(
            device.platform != "cpu"
            for spikes in self.device_spikes
            for device in spikes.marks[0].devices()
        )
        if on_accelerator and all(
            self._device_m_step_applies(mixture) for mixture in self.fitted
        ):
            self.fitted = [
                _mark_m_step_full_device(
                    spikes,
                    resp_l,
                    resp_r,
                    mixture,
                    variance_floor=(
                        1.0
                        if mixture.noise_whitener is not None
                        else self.mark_reg_covar
                    ),
                )
                for spikes, (resp_l, resp_r), mixture in zip(
                    self.device_spikes,
                    self._responsibilities,
                    self.fitted,
                    strict=True,
                )
            ]
        else:
            self.fitted = _map_in_threads(
                mark_step, self.events, self._responsibilities, self.fitted
            )
        for fit_idx, electrode in enumerate(self.fitted_indices):
            self.mark_mixtures[electrode] = self.fitted[fit_idx]
        self._fit_rate_maps(
            self._responsibilities,
            warm_start=True,
            max_steps=max_glm_steps,
            warn=warn_glm,
        )


def _start_runs(runs: list[_EMRun]) -> None:
    """Fit the runs' initial mark mixtures on one thread pool, then start each run.

    The fits (and each electrode's iteration-0 responsibilities) are
    independent, and each run's would be bounded by its slowest electrode's,
    so pooling every run's electrodes overlaps the runs.
    """
    tasks = [(run, entry) for run in runs for entry in run.collected]
    initial = _map_in_threads(
        lambda run, entry: run.fit_initial_mixture(entry),
        [run for run, _ in tasks],
        [entry for _, entry in tasks],
    )
    first = 0
    for run in runs:
        run.start(initial[first : first + len(run.collected)])
        first += len(run.collected)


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


class ClusterlessProbeMixtureEncodingModel(ClusterlessEncodingModel):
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
    covariance_structure: str = "unstructured",
    zero_waveform_marks: Sequence[ArrayLike | None] | None = None,
    mark_time_derivatives: Sequence[ArrayLike | None] | None = None,
    gain_cv_prior: float = 0.2,
    jitter_std_prior: float = 15e-6,
    biophysical_prior_log_std: float = 1.0,
    tail_df: float | None = None,
    n_mark_components: int = 64,
    mark_weight_concentration: float | None = None,
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR,
    mark_fit_max_spikes: int = 20_000,
    mark_max_iter: int = 500,
    mark_tol: float = 1e-4,
    mark_random_state: int = 0,
    n_em_iterations: int = 100,
    em_validation_blocks: int = 4,
    em_patience: int = 5,
    em_tol: float = 1e-4,
    em_glm_steps: int = 2,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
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
        once) when an electrode with more than 4 channels has none.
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
        also the ``Psi`` floor, so it does not behave like None. With
        ``covariance_structure="biophysical"`` it is the rank of the free
        factor ``L_k`` instead and must be an integer ``>= 0``.
    covariance_structure : {"unstructured", "biophysical"}, optional
        ``"unstructured"`` (the default) fits covariances as
        ``covariance_rank`` describes. ``"biophysical"`` parameterizes each
        component's covariance on ``S_k`` by how a unit's spikes vary, in
        measured-noise-whitened coordinates: ``Sigma_k = I + s_k^2 a_k a_k^T
        + tau_k^2 d_k d_k^T + L_k L_k^T``, with ``I`` the measured noise,
        ``a_k`` the component mean minus ``zero_waveform_marks`` (a per-spike
        gain with coefficient of variation ``s_k``), ``d_k`` the marks of its
        time derivative (a sub-sample alignment jitter with standard
        deviation ``tau_k`` seconds; only with ``mark_time_derivatives``) and
        ``L_k`` a free factor of rank ``covariance_rank``. It needs
        ``noise_covariances`` for every electrode. Each EM mark M-step takes
        the weighted means, then maximizes the log likelihood of each
        component's weighted sample covariance plus log-normal priors on
        ``s_k`` and ``tau_k`` over ``(log s_k, log tau_k)`` by L-BFGS-B, with
        ``L_k`` in closed form (the factor-analysis solution in the
        coordinates whitened by ``I + s^2 a a^T + tau^2 d d^T``). Because
        ``a_k`` and ``d_k`` follow the mean, the refit can score below the
        previous covariance on the same statistics; the component then keeps
        its previous covariance, so the update never lowers a component's
        expected complete-data log posterior (a generalized EM step). The
        initial covariances are projected
        onto the same family. The fitted values are in each mixture's
        ``biophysical`` (``BiophysicalCovariance``).
    zero_waveform_marks : sequence of array_like or None, or None, optional
        Per electrode, the marks of a flat (zero) clip, shape
        ``(n_channels,)`` in mark units, for ``"biophysical"``: the origin
        the gain scales from. By default None (zero for every electrode, as
        for amplitudes or uncentred projections; for mean-centred PCA it is
        minus the projected mean clip).
    mark_time_derivatives : sequence of array_like or None, or None, optional
        Per electrode, the operator ``D`` of shape ``(n_channels,
        n_channels)``, in 1/s, with which the marks of a waveform's time
        derivative are ``(m - m0) @ D`` (``waveform_feature_time_derivative``
        builds it for linear clip features such as PCA projections), or
        None for no jitter term on that electrode. Peak amplitudes have no
        such operator (their first-order change under a shift is zero), so
        they get the gain term only. By default None.
    gain_cv_prior : float, optional
        Centre of the log-normal prior on each component's gain coefficient of
        variation ``s_k`` (dimensionless), by default 0.2.
    jitter_std_prior : float, optional
        Centre of the log-normal prior on each component's jitter standard
        deviation ``tau_k``, in seconds, by default 15e-6 (15 µs).
    biophysical_prior_log_std : float, optional
        Standard deviation of both log-normal priors in natural-log units, by
        default 1.0 (a factor of e either way at one standard deviation).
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
        Seed for initialization subsampling and k-means, by default 0.
    n_em_iterations : int, optional
        Maximum joint generalized-EM iterations after iteration 0, by default
        100. Set 0 for pure two-stage fitting.
    em_validation_blocks : int, optional
        Number of contiguous equal-exposure inner validation blocks used to
        choose the EM iteration count, by default 4. Set 0 to run directly on
        all encoding data (useful for matched flat refits), stopping when the
        training gain per spike falls below ``em_tol``. With 1, or too little
        exposure to form 2 blocks, there is no inner validation either, and
        EM runs all ``n_em_iterations`` without early stopping.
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
    emission_knot_spacing : float, optional
        Requested spacing of rate-map spline knots in position units, by
        default ``sqrt(12.5) * 2``.
    log_rate_prior_std : float, optional
        Prior SD (nats) of each component's log-rate deviation from baseline,
        by default ``GLM_LOG_RATE_PRIOR_STD``.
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
    """
    _validate_predict_options(spike_block_size, max_candidate_components)
    validate_positive_int("n_mark_components", n_mark_components)
    validate_positive_int("mark_fit_max_spikes", mark_fit_max_spikes)
    validate_positive_int("mark_max_iter", mark_max_iter)
    validate_positive_int("em_patience", em_patience)
    validate_positive_int("em_glm_steps", em_glm_steps)
    biophysical = _validate_covariance_structure(
        covariance_structure,
        covariance_rank,
        zero_waveform_marks,
        mark_time_derivatives,
        gain_cv_prior,
        jitter_std_prior,
        biophysical_prior_log_std,
    )
    tail_df = _validate_tail_df(tail_df)
    validate_positive_int("max_local_channels", max_local_channels, allow_none=True)
    n_em_iterations = _validate_nonnegative_int("n_em_iterations", n_em_iterations)
    em_validation_blocks = _validate_nonnegative_int(
        "em_validation_blocks", em_validation_blocks
    )
    if not (np.isfinite(mark_reg_covar) and mark_reg_covar > 0.0):
        msg = "mark_reg_covar must be finite and positive"
        raise ValidationError(msg, expected="> 0", got=repr(mark_reg_covar))
    if not (np.isfinite(mark_tol) and mark_tol > 0.0):
        msg = "mark_tol must be finite and positive"
        raise ValidationError(msg, expected="> 0", got=repr(mark_tol))
    if np.isnan(em_tol):
        msg = "em_tol must not be NaN"
        raise ValidationError(msg, got=repr(em_tol))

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
    biophysical_settings = (
        _biophysical_settings(
            mark_dimensions,
            resolved_covariances,
            zero_waveform_marks,
            mark_time_derivatives,
            free_rank=cast(int, covariance_rank),
            gain_cv_prior=gain_cv_prior,
            jitter_std_prior=jitter_std_prior,
            prior_log_std=biophysical_prior_log_std,
        )
        if biophysical
        else None
    )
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

    is_track_interior = environment.is_track_interior_flat_
    interior_place_bin_centers = jnp.asarray(
        environment.place_bin_centers_[is_track_interior]
    )
    encoding_positions = environment.decoding_position(position_arr[support.indices])
    support_position = np.full(len(position_arr), -1, dtype=np.int64)
    support_position[support.indices] = np.arange(len(support.indices), dtype=np.int64)

    init_kwargs: dict[str, Any] = {
        "neighborhood_radius": neighborhood_radius,
        "max_local_channels": max_local_channels,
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
        "init_kwargs": init_kwargs,
        "emission_knot_spacing": emission_knot_spacing,
        "log_rate_prior_std": log_rate_prior_std,
        "rate_map_basis": default_rate_map_basis(rate_map_basis, environment),
        "n_rate_map_modes": n_rate_map_modes,
        # Biophysical fits start from full covariances, then project them.
        "covariance_rank": None if biophysical else covariance_rank,
        "mark_reg_covar": mark_reg_covar,
        "biophysical": biophysical_settings,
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
    _start_runs([*val_runs, full_run])
    if val_runs:
        active_runs = [r for r in val_runs if r.fitted]
        if active_runs:
            for run in active_runs:
                run.evaluate()
            pooled_spikes = max(
                sum(
                    float(r._val_data["spikes"])
                    for r in active_runs
                    if r._val_data is not None
                ),
                1.0,
            )
            pooled0 = sum(r.validation_nats[-1] for r in active_runs)
            validation_trace.append(pooled0 / pooled_spikes)
            best_iter = 0
            best_val = pooled0
            stale = 0
            for iteration in range(1, n_em_iterations + 1):
                for run in active_runs:
                    run.step(max_glm_steps=em_glm_steps, warn_glm=False)
                    run.evaluate()
                pooled = sum(r.validation_nats[-1] for r in active_runs)
                validation_trace.append(pooled / pooled_spikes)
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
            chosen_iterations = best_iter
        else:
            chosen_iterations = 0

    actual_iterations = 0
    if full_run.fitted:
        full_run.evaluate()
        for iteration in range(1, chosen_iterations + 1):
            is_last = iteration == chosen_iterations
            full_run.step(
                max_glm_steps=None if is_last else em_glm_steps,
                warn_glm=is_last,
            )
            full_run.evaluate()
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
                    # Polish rate maps to full GLM convergence on early exit.
                    full_run._fit_rate_maps(
                        full_run._responsibilities,
                        warm_start=True,
                        max_steps=None,
                        warn=True,
                    )
                break

    # Prune dead components supported by fewer than _MIN_COMPONENT_SPIKES
    # (always retaining at least the strongest component per non-empty electrode).
    final_mixtures: list[ProbeMarkMixture | None] = []
    rate_coefficients: list[np.ndarray | jax.Array | None] = []
    log_rate_maps: list[np.ndarray | None] = []
    first = 0
    fit_pos = 0
    for mixture in full_run.mark_mixtures:
        if mixture is None:
            final_mixtures.append(None)
            rate_coefficients.append(None)
            log_rate_maps.append(None)
            continue
        k_count = mixture.n_components
        maps = slice(first, first + k_count)
        first += k_count
        ev = full_run.events[fit_pos]
        resp_l, resp_r = full_run._responsibilities[fit_pos]
        fit_pos += 1
        counts = ev.left_share @ resp_l + ev.right_share @ resp_r
        keep = counts >= min(_MIN_COMPONENT_SPIKES, float(np.max(counts)))
        if not np.all(keep):
            w_kept = mixture.weights[keep]
            w_kept = w_kept / np.sum(w_kept)
            bio = mixture.biophysical
            if bio is not None:
                bio = dataclasses.replace(
                    bio,
                    gain_cv=bio.gain_cv[keep],
                    jitter_std=None if bio.jitter_std is None else bio.jitter_std[keep],
                )
            mixture = dataclasses.replace(
                mixture,
                weights=w_kept,
                means=mixture.means[keep],
                basis=mixture.basis[keep],
                basis_variances=mixture.basis_variances[keep],
                support_indices=mixture.support_indices[keep],
                support_mask=mixture.support_mask[keep],
                component_peak_channels=mixture.component_peak_channels[keep],
                biophysical=bio,
            )
            coef_e = full_run.coefficients[maps][keep]
            rates_e = full_run.interior_rates[:, maps][:, keep]
        else:
            coef_e = full_run.coefficients[maps]
            rates_e = full_run.interior_rates[:, maps]
        final_mixtures.append(mixture)
        rate_coefficients.append(np.asarray(coef_e))
        log_rate_maps.append(np.log(np.asarray(rates_e)))

    kept_rate_arrays = [
        np.exp(lr) for lr in log_rate_maps if lr is not None and lr.size
    ]
    if kept_rate_arrays:
        summed_gpi = np.sum([rates.sum(axis=1) for rates in kept_rate_arrays], axis=0)
    else:
        summed_gpi = np.zeros(len(interior_place_bin_centers), dtype=np.float32)

    return {
        "algorithm": "clusterless_probe_mixture",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "emission_design_info": full_run.prepared.emission_design_info,
        "mark_mixtures": final_mixtures,
        "rate_coefficients": rate_coefficients,
        "log_rate_maps": log_rate_maps,
        "summed_ground_process_intensity": np.asarray(summed_gpi),
        "mean_rates": np.asarray(full_run.mean_rates, dtype=np.float32),
        "mark_dimensions": mark_dimensions,
        "spike_block_size": spike_block_size,
        "max_candidate_components": max_candidate_components,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
        "em_diagnostics": {
            "n_iterations": int(actual_iterations),
            "train_log_likelihood": [float(v) for v in full_run.train_log_likelihood],
            "validation_log_likelihood": [float(v) for v in validation_trace],
        },
    }


class _PaddedProbeElectrode(NamedTuple):
    """Padded per-electrode arrays for shared compiled predict kernels."""

    mixture: ProbeMarkMixture
    means: jax.Array
    basis: jax.Array
    basis_variances: jax.Array
    support_indices: jax.Array
    support_mask: jax.Array
    noise_variance: jax.Array
    background_mean: jax.Array
    is_component: jax.Array
    coefficients: jax.Array
    log_rates: np.ndarray | None
    n_components: int
    all_full_support: bool


def _pad_probe_mixture(
    mixture: ProbeMarkMixture, n_comp_pad: int, c_loc_pad: int, rank_pad: int
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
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
        jnp.asarray(means, dtype=jnp.float32),
        jnp.asarray(basis, dtype=jnp.float32),
        jnp.asarray(basis_var, dtype=jnp.float32),
        jnp.asarray(sup_idx, dtype=jnp.int32),
        jnp.asarray(sup_mask),
        jnp.asarray(mixture.noise_variance, dtype=jnp.float32),
        jnp.asarray(mixture.background_mean, dtype=jnp.float32),
        jnp.asarray(is_comp),
    )


def _device_marks(marks: np.ndarray, n_rows: int) -> jax.Array:
    """Pad marks to ``n_rows`` on device in float32, ignoring float32 overflow."""
    with np.errstate(over="ignore"):
        return jnp.asarray(pad_rows(marks, n_rows), dtype=jnp.float32)


@partial(
    jax.jit,
    static_argnames=("block_size", "indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_electrode_intensities(
    log_likelihood: jax.Array,
    features: jax.Array,
    row_ids: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    log_det_whitener: jax.Array,
    scaled_rates: jax.Array,
    log_rate_scale: jax.Array,
    log_background: jax.Array,
    *,
    block_size: int,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None = None,
) -> jax.Array:
    """Add one electrode's non-local log intensities across all K components."""

    def add_block(number: int, ll: jax.Array) -> jax.Array:
        first = number * block_size
        block = jax.lax.dynamic_slice_in_dim(features, first, block_size)
        rows = jax.lax.dynamic_slice_in_dim(row_ids, first, block_size)
        background = jax.lax.dynamic_slice_in_dim(log_background, first, block_size)
        log_density = _woodbury_log_density(
            block,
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
        ) + log_det_whitener.astype(block.dtype)
        log_density = jnp.where(
            is_component[None, :] & jnp.isfinite(log_density),
            log_density,
            jnp.asarray(-jnp.inf, dtype=block.dtype),
        )
        log_scale = jnp.max(log_density, axis=1)
        log_scale = jnp.where(jnp.isfinite(log_scale), log_scale, 0.0)
        mixed = jnp.matmul(
            jnp.exp(log_density - log_scale[:, None]),
            scaled_rates,
            precision=jax.lax.Precision.HIGHEST,
        )
        log_intensity = jnp.log(mixed) + log_scale[:, None] + log_rate_scale[None]
        return deterministic_row_add(
            ll,
            jnp.logaddexp(log_intensity, background[:, None]),
            rows,
            indices_are_sorted=indices_are_sorted,
        )

    return cast(
        jax.Array,
        jax.lax.fori_loop(
            0, features.shape[0] // block_size, add_block, log_likelihood
        ),
    )


@partial(
    jax.jit,
    static_argnames=("block_size", "indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_electrode_candidate_intensities(
    log_likelihood: jax.Array,
    features: jax.Array,
    peak_channels: jax.Array,
    row_ids: jax.Array,
    contact_candidates: jax.Array,
    contact_candidate_mask: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    log_det_whitener: jax.Array,
    scaled_rates: jax.Array,
    log_rate_scale: jax.Array,
    log_background: jax.Array,
    *,
    block_size: int,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None = None,
) -> jax.Array:
    """Add one electrode's non-local log intensities via per-contact candidate LUT."""

    def add_block(number: int, ll: jax.Array) -> jax.Array:
        first = number * block_size
        block = jax.lax.dynamic_slice_in_dim(features, first, block_size)
        peaks = jax.lax.dynamic_slice_in_dim(peak_channels, first, block_size)
        rows = jax.lax.dynamic_slice_in_dim(row_ids, first, block_size)
        background = jax.lax.dynamic_slice_in_dim(log_background, first, block_size)
        cand_k = contact_candidates[peaks]  # (block, k_cand)
        cand_mask = contact_candidate_mask[peaks]  # (block, k_cand)
        log_density = _woodbury_candidate_log_density(
            block,
            cand_k,
            cand_mask,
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
        ) + log_det_whitener.astype(block.dtype)
        log_density = jnp.where(
            cand_mask & jnp.isfinite(log_density),
            log_density,
            jnp.asarray(-jnp.inf, dtype=block.dtype),
        )
        log_scale = jnp.max(log_density, axis=1)
        log_scale = jnp.where(jnp.isfinite(log_scale), log_scale, 0.0)
        exp_dens = jnp.exp(log_density - log_scale[:, None])
        cand_rates = scaled_rates[cand_k]  # (block, k_cand, n_bins)
        mixed = jnp.einsum(
            "bj,bjn->bn", exp_dens, cand_rates, precision=jax.lax.Precision.HIGHEST
        )
        log_intensity = jnp.log(mixed) + log_scale[:, None] + log_rate_scale[None]
        return deterministic_row_add(
            ll,
            jnp.logaddexp(log_intensity, background[:, None]),
            rows,
            indices_are_sorted=indices_are_sorted,
        )

    return cast(
        jax.Array,
        jax.lax.fori_loop(
            0, features.shape[0] // block_size, add_block, log_likelihood
        ),
    )


@partial(
    jax.jit,
    static_argnames=("indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_electrode_local_terms(
    log_likelihood: jax.Array,
    features: jax.Array,
    row_ids: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    log_det_whitener: jax.Array,
    spike_log_rates: jax.Array,
    log_background: jax.Array,
    *,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None = None,
) -> jax.Array:
    """Add one electrode's local spike terms across all K components."""
    log_density = _woodbury_log_density(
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
    ) + log_det_whitener.astype(features.dtype)
    log_density = jnp.where(
        is_component[None, :] & jnp.isfinite(log_density),
        log_density,
        jnp.asarray(-jnp.inf, dtype=features.dtype),
    )
    terms = jnp.logaddexp(
        jax.scipy.special.logsumexp(log_density + spike_log_rates, axis=1),
        log_background,
    )
    return log_likelihood + deterministic_row_sum(
        terms,
        row_ids,
        log_likelihood.shape[0],
        indices_are_sorted=indices_are_sorted,
    )


@partial(
    jax.jit,
    static_argnames=("indices_are_sorted", "all_full_support", "tail_df"),
    donate_argnums=0,
)
def _add_electrode_local_candidate_terms(
    log_likelihood: jax.Array,
    features: jax.Array,
    peak_channels: jax.Array,
    row_ids: jax.Array,
    contact_candidates: jax.Array,
    contact_candidate_mask: jax.Array,
    means: jax.Array,
    basis: jax.Array,
    basis_variances: jax.Array,
    support_indices: jax.Array,
    support_mask: jax.Array,
    noise_variance: jax.Array,
    background_mean: jax.Array,
    is_component: jax.Array,
    log_det_whitener: jax.Array,
    spike_log_rates: jax.Array,
    log_background: jax.Array,
    *,
    indices_are_sorted: bool,
    all_full_support: bool,
    tail_df: float | None = None,
) -> jax.Array:
    """Add one electrode's local spike terms via per-contact candidate LUT."""
    cand_k = contact_candidates[peak_channels]
    cand_mask = contact_candidate_mask[peak_channels]
    log_density = _woodbury_candidate_log_density(
        features,
        cand_k,
        cand_mask,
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
    ) + log_det_whitener.astype(features.dtype)
    log_density = jnp.where(
        cand_mask & jnp.isfinite(log_density),
        log_density,
        jnp.asarray(-jnp.inf, dtype=features.dtype),
    )
    cand_log_rates = jnp.take_along_axis(spike_log_rates, cand_k, axis=1)
    terms = jnp.logaddexp(
        jax.scipy.special.logsumexp(log_density + cand_log_rates, axis=1),
        log_background,
    )
    return log_likelihood + deterministic_row_sum(
        terms,
        row_ids,
        log_likelihood.shape[0],
        indices_are_sorted=indices_are_sorted,
    )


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
    _validate_predict_options(spike_block_size, max_candidate_components)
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
        row_design = jnp.asarray(
            make_spline_predict_matrix(emission_design_info, row_position),
            dtype=jnp.float32,
        )
        expected_rate = jnp.zeros((n_rows,), dtype=jnp.float32)
        log_likelihood = jnp.zeros((n_rows,), dtype=jnp.float32)
    else:
        log_likelihood = -durations[:, None] * (
            jnp.asarray(summed_ground_process_intensity, dtype=jnp.float32)[None]
            + background_rate(len(spike_times))
        )

    fitted_mixtures = [m for m in mark_mixtures if m is not None]
    n_comp_pad = _power_of_two(
        max((m.n_components for m in fitted_mixtures), default=1)
    )
    c_loc_pad = _power_of_two(max((m.local_width for m in fitted_mixtures), default=1))
    rank_pad = _power_of_two(max((m.basis_rank for m in fitted_mixtures), default=1))

    electrode_models: list[_PaddedProbeElectrode | None] = []
    for mixture, coefficients, log_rates in zip(
        mark_mixtures, rate_coefficients, log_rate_maps, strict=True
    ):
        if mixture is None:
            electrode_models.append(None)
            continue
        (
            means,
            basis,
            basis_var,
            sup_idx,
            sup_mask,
            noise_var,
            bg_mean,
            is_comp,
        ) = _pad_probe_mixture(mixture, n_comp_pad, c_loc_pad, rank_pad)
        padded_coef = jnp.asarray(
            pad_rows(cast(np.ndarray, coefficients), n_comp_pad), dtype=jnp.float32
        )
        if is_local:
            expected_rate = expected_rate + glm_rates(
                row_design, padded_coef
            ) @ is_comp.astype(row_design.dtype)
        electrode_models.append(
            _PaddedProbeElectrode(
                mixture=mixture,
                means=means,
                basis=basis,
                basis_variances=basis_var,
                support_indices=sup_idx,
                support_mask=sup_mask,
                noise_variance=noise_var,
                background_mean=bg_mean,
                is_component=is_comp,
                coefficients=padded_coef,
                log_rates=log_rates,
                n_components=mixture.n_components,
                all_full_support=mixture.all_full_support,
            )
        )

    def add_electrode(
        ll: jax.Array,
        spikes: ElectrodeSpikes,
        model: _PaddedProbeElectrode | None,
    ) -> jax.Array:
        if model is None:
            return add_background_only(ll, spikes)
        # Whiten marks in float64 on host so offset digits are preserved and
        # whitened/unwhitened electrodes share the exact same compiled kernel.
        with np.errstate(over="ignore", invalid="ignore"):
            whitened_marks = model.mixture.whiten_marks(spikes.marks)
        log_det_w = jnp.asarray(model.mixture.log_det_whitener, dtype=jnp.float32)
        use_candidates = max_candidate_components is not None

        if is_local:
            selected_times = select_spike_rows(spikes.times, spikes.selection)
            raw_row_ids = spike_row_ids(spikes.selection)
            if use_candidates:
                assert max_candidate_components is not None
                cand_tbl, cand_msk = model.mixture.candidate_table(
                    max_candidate_components
                )
                cand_tbl_j = jnp.asarray(cand_tbl, dtype=jnp.int32)
                cand_msk_j = jnp.asarray(cand_msk)

            for start in range(0, spikes.n_spikes, spike_block_size):
                stop = min(start + spike_block_size, spikes.n_spikes)
                n_cur = stop - start
                n_pad = padded_spike_count(n_cur, spike_block_size)
                blk_position = snap_off_track_positions(
                    get_position_at_time(
                        local_position_time,
                        local_position,
                        selected_times[start:stop],
                        environment,
                    ),
                    environment,
                )
                blk_log_rates = jnp.log(
                    glm_rates(
                        jnp.asarray(
                            pad_rows(
                                make_spline_predict_matrix(
                                    emission_design_info, blk_position
                                ),
                                n_pad,
                            ),
                            dtype=jnp.float32,
                        ),
                        model.coefficients,
                    )
                )
                blk_marks = _device_marks(whitened_marks[start:stop], n_pad)
                blk_ids_host = np.full((n_pad,), n_rows, dtype=raw_row_ids.dtype)
                blk_ids_host[:n_cur] = raw_row_ids[start:stop]
                blk_row_ids = jnp.asarray(blk_ids_host)
                blk_bg = jnp.asarray(
                    pad_rows(spikes.log_background[start:stop], n_pad),
                    dtype=jnp.float32,
                )
                if use_candidates:
                    blk_w = whitened_marks[start:stop]
                    with np.errstate(over="ignore", invalid="ignore"):
                        blk_peaks = np.argmax(
                            np.abs(
                                np.where(
                                    np.isfinite(blk_w),
                                    blk_w - model.mixture.background_mean[None, :],
                                    0.0,
                                )
                            ),
                            axis=1,
                        ).astype(np.int32)
                    ll = cast(
                        jax.Array,
                        _add_electrode_local_candidate_terms(
                            ll,
                            blk_marks,
                            jnp.asarray(pad_rows(blk_peaks, n_pad), dtype=jnp.int32),
                            blk_row_ids,
                            cand_tbl_j,
                            cand_msk_j,
                            model.means,
                            model.basis,
                            model.basis_variances,
                            model.support_indices,
                            model.support_mask,
                            model.noise_variance,
                            model.background_mean,
                            model.is_component,
                            log_det_w,
                            blk_log_rates,
                            blk_bg,
                            indices_are_sorted=spikes.selection.indices_are_sorted,
                            all_full_support=model.all_full_support,
                            tail_df=model.mixture.tail_df,
                        ),
                    )
                else:
                    ll = cast(
                        jax.Array,
                        _add_electrode_local_terms(
                            ll,
                            blk_marks,
                            blk_row_ids,
                            model.means,
                            model.basis,
                            model.basis_variances,
                            model.support_indices,
                            model.support_mask,
                            model.noise_variance,
                            model.background_mean,
                            model.is_component,
                            log_det_w,
                            blk_log_rates,
                            blk_bg,
                            indices_are_sorted=spikes.selection.indices_are_sorted,
                            all_full_support=model.all_full_support,
                            tail_df=model.mixture.tail_df,
                        ),
                    )
            return ll

        log_rates = jnp.asarray(model.log_rates, dtype=jnp.float32)
        log_rate_scale = jnp.max(log_rates, axis=1)
        scaled_rates = jnp.pad(
            jnp.exp(log_rates - log_rate_scale[:, None]).T,
            ((0, n_comp_pad - model.n_components), (0, 0)),
        )
        if use_candidates:
            assert max_candidate_components is not None
            cand_tbl, cand_msk = model.mixture.candidate_table(max_candidate_components)
            k_cand = cand_tbl.shape[1]
            n_bins = int(log_rates.shape[0])
            eff_block = max(
                1,
                min(
                    spike_block_size,
                    _CANDIDATE_GATHER_ELEMENTS // max(k_cand * max(n_bins, 1), 1),
                ),
            )
            n_padded = padded_spike_count(spikes.n_spikes, eff_block, fine=True)
            block_size = min(eff_block, n_padded)
            with np.errstate(over="ignore", invalid="ignore"):
                peaks = np.argmax(
                    np.abs(
                        np.where(
                            np.isfinite(whitened_marks),
                            whitened_marks - model.mixture.background_mean[None, :],
                            0.0,
                        )
                    ),
                    axis=1,
                ).astype(np.int32)
            return cast(
                jax.Array,
                _add_electrode_candidate_intensities(
                    ll,
                    _device_marks(whitened_marks, n_padded),
                    jnp.asarray(pad_rows(peaks, n_padded), dtype=jnp.int32),
                    jnp.asarray(spike_row_ids(spikes.selection, n_padded)),
                    jnp.asarray(cand_tbl, dtype=jnp.int32),
                    jnp.asarray(cand_msk),
                    model.means,
                    model.basis,
                    model.basis_variances,
                    model.support_indices,
                    model.support_mask,
                    model.noise_variance,
                    model.background_mean,
                    model.is_component,
                    log_det_w,
                    scaled_rates,
                    log_rate_scale,
                    jnp.asarray(
                        pad_rows(spikes.log_background, n_padded), dtype=jnp.float32
                    ),
                    block_size=block_size,
                    indices_are_sorted=spikes.selection.indices_are_sorted,
                    all_full_support=model.all_full_support,
                    tail_df=model.mixture.tail_df,
                ),
            )

        n_padded = padded_spike_count(spikes.n_spikes, spike_block_size, fine=True)
        return cast(
            jax.Array,
            _add_electrode_intensities(
                ll,
                _device_marks(whitened_marks, n_padded),
                jnp.asarray(spike_row_ids(spikes.selection, n_padded)),
                model.means,
                model.basis,
                model.basis_variances,
                model.support_indices,
                model.support_mask,
                model.noise_variance,
                model.background_mean,
                model.is_component,
                log_det_w,
                scaled_rates,
                log_rate_scale,
                jnp.asarray(
                    pad_rows(spikes.log_background, n_padded), dtype=jnp.float32
                ),
                block_size=min(spike_block_size, n_padded),
                indices_are_sorted=spikes.selection.indices_are_sorted,
                all_full_support=model.all_full_support,
                tail_df=model.mixture.tail_df,
            ),
        )

    log_likelihood = add_electrode_spike_terms(
        log_likelihood,
        spike_times,
        spike_waveform_features,
        mark_reference,
        electrode_models,
        add_electrode,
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
