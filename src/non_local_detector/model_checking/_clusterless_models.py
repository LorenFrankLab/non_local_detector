"""Fitted clusterless encoding models as marked point process intensities.

Every supported model has a joint mark intensity of the form

    lambda(x, m) = Lambda(x) * f(m | x),

where ``Lambda(x)`` is the ground intensity in Hz at position ``x`` and
``f(m | x)`` is a Gaussian mixture over marks:

- clusterless KDE: one component per encoding spike, centred on its mark,
  weighted by its encoding weight times the Gaussian position kernel at ``x``
  around its encoding position (its interpolated position, or the
  share-weighted mean of its two bracketing samples where their weights
  differ);
- clusterless diffusion: the same components, weighted by the decoder's
  spatial kernel ``H[x, b_i]`` from the spike's bin (clipped, cut and
  normalized heat-kernel columns) and zero where the decoder treats the
  occupancy as unresolved;
- clusterless GMM: the joint mixture's components conditioned on ``x``;
- clusterless mark GLM and probe mixture: the mark mixture's components
  weighted by their Poisson GLM rate maps at ``x``, ``sum_k lambda_k(x)
  g_k(m)``.

With the detector's mark reference the checked intensity is the decoder's,
``lambda(x, m) + beta q(m)`` (``beta = RATE_EPS_HZ``, ``q`` the reference's
Student-t density), with ground intensity ``Lambda(x) + beta``.

The intensities, ground intensities and component rates come from the
likelihood modules' own per-electrode functions (``electrode_ground_intensity``,
``electrode_spike_log_intensities``, ``electrode_component_log_rates``), which
run the compiled kernels of their predict functions. This package adds what
decoding does not compute: the sequential mark CDFs from the fitted
parameters, and the time-integrated component masses of the MDCI transform.
Each algorithm's registry record names its class here
(``ClusterlessLikelihoodAlgorithm.electrode_intensity``), by name so that the
likelihoods do not import this package. Time integrals for the MDCI transform
use the environment's interior place bins, as the non-local likelihood does.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from scipy.special import logsumexp

from non_local_detector.discrete_state_transitions import _float64_jax
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import (
    clusterless_gmm,
    clusterless_kde,
    clusterless_mark_glm,
    clusterless_probe_mixture,
)
from non_local_detector.likelihoods.clusterless_mark_glm import MarkMixture
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    ProbeMarkMixture,
    _tail_scale_quadrature,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    KDEModel,
    compute_log_mark_kernel_gemm,
    full_to_local_index,
    interior_bin_indices,
    kde_log_density,
    snap_off_track_positions,
)
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_log_intensity,
)
from non_local_detector.model_checking.conditional_marks import (
    GaussianMixtureConditionalCDF,
)

# Positions whose ground intensity is evaluated at once.
_POSITION_BLOCK = 1 << 16
# Query rows times mixture components evaluated together by the sequential
# CDFs of a mixture with many components.
_BLOCK_ELEMENTS = 1 << 22


_log_kernel = jax.jit(compute_log_mark_kernel_gemm)


def _gaussian_log_kernel(
    points: ArrayLike, centers: ArrayLike, std: ArrayLike
) -> jax.Array:
    """``log N(points_i; centers_j, diag(std**2))``, shape (n_points, n_centers).

    The likelihoods' ``compute_log_mark_kernel_gemm`` in float64, on JAX's
    default device: each coordinate is subtracted before it is squared, so a
    large common offset cannot cancel nearby differences.
    """
    with _float64_jax():
        return cast(
            jax.Array,
            _log_kernel(
                jnp.asarray(centers, dtype=float),
                jnp.asarray(points, dtype=float),
                jnp.asarray(std, dtype=float),
            ),
        )


@jax.jit
def _log_sum_exp_columns(row_terms: jax.Array, matrix: jax.Array) -> jax.Array:
    """``log sum_b exp(row_terms_b + matrix_bj)``, shape (n_columns,)."""
    return jax.nn.logsumexp(row_terms[:, None] + matrix, axis=0)


def _interior_bins(environment: Environment) -> tuple[np.ndarray, np.ndarray]:
    """Interior bin centers and a full-grid to interior index map."""
    interior = environment.is_track_interior_flat_
    full_to_local = full_to_local_index(np.flatnonzero(interior), interior.size)
    return np.asarray(environment.place_bin_centers_, float)[interior], full_to_local


def _require_interior_bins(
    environment: Environment, positions: np.ndarray, full_to_local: np.ndarray
) -> np.ndarray:
    """Interior-bin indices of ``positions``; raise if any is off the track."""
    bins = interior_bin_indices(environment, positions, full_to_local)
    if np.any(bins < 0):
        msg = "positions must lie in interior bins of the environment"
        raise ValueError(msg)
    return bins


def _in_blocks(
    function: Any, positions: np.ndarray, block: int = _POSITION_BLOCK
) -> np.ndarray:
    """``function(positions)`` evaluated ``block`` positions at a time."""
    return np.concatenate(
        [
            np.asarray(function(positions[first : first + block]), float)
            for first in range(0, len(positions), block)
        ]
        or [np.empty(0)]
    )


class _Background:
    """The decoder's background ``beta q(m)`` of one electrode, if checked.

    Without a mark reference the checked intensity leaves the background out.
    """

    reference: MarkReference | None

    def _set_reference(self, reference: MarkReference | None, n_features: int) -> None:
        if reference is not None and reference.location.shape != (n_features,):
            msg = (
                f"mark_reference has {reference.location.shape[0]} features; "
                f"the electrode's marks have {n_features}"
            )
            raise ValueError(msg)
        self.reference = reference

    @property
    def background_rate(self) -> float:
        """``beta`` in Hz, or zero without a reference."""
        return RATE_EPS_HZ if self.reference is not None else 0.0

    def _log_background(self, marks: np.ndarray) -> np.ndarray:
        """``log(beta q(m))`` of each mark in Hz, ``-inf`` without a reference."""
        if self.reference is None:
            return np.full(len(marks), -np.inf)
        return background_log_intensity(self.reference, marks, LOG_RATE_EPS_HZ)

    def _background_log_ratio(self, ground: np.ndarray) -> np.ndarray:
        """``log(beta / Lambda(x))`` at each row, ``+inf`` where ``Lambda`` is zero."""
        if self.reference is None:
            return np.full(len(ground), -np.inf)
        with np.errstate(divide="ignore"):
            return cast(np.ndarray, LOG_RATE_EPS_HZ - np.log(ground))

    def _time_integrated_background(
        self, time_in_bins: np.ndarray
    ) -> tuple[MarkReference | None, float]:
        """Return the background and its log mass ``log(beta T)`` over the period."""
        if self.reference is None:
            return None, -np.inf
        return self.reference, float(LOG_RATE_EPS_HZ + np.log(np.sum(time_in_bins)))


class _MarkKernelMixture(_Background):
    """Shared machinery for models whose components are encoding spikes.

    Marks use Gaussian kernels of bandwidth ``waveform_std``.
    """

    marks: np.ndarray
    weights: np.ndarray
    waveform_std: np.ndarray
    n_bins: int

    def _time_integrated_cdf(
        self,
        log_mass: np.ndarray,
        time_in_bins: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        """CDFs of the mark mixture with component masses ``w_j exp(log_mass_j)``.

        ``log_mass`` is in Hz times seconds per unit encoding weight, so that
        the background's mass ``beta T`` is on the same scale.
        """
        with np.errstate(divide="ignore"):
            log_weights = np.log(self.weights) + log_mass
        background, log_background_mass = self._time_integrated_background(time_in_bins)
        return _log_weighted_mixture_cdf(
            log_weights,
            self.marks,
            np.broadcast_to(self.waveform_std**2, self.marks.shape),
            "diag",
            marks,
            feature_order,
            background,
            log_background_mass,
        )


class KDEElectrode(_MarkKernelMixture):
    """Clusterless KDE: Gaussian position and mark kernels on encoding spikes.

    Ground intensities and intensities at the bins are the clusterless KDE
    likelihood's (``clusterless_kde.electrode_ground_intensity`` and
    ``electrode_spike_log_intensities``); at positions the mark CDFs condition
    on the position moved onto the track, as the local likelihood evaluates
    it.
    """

    def __init__(
        self,
        model: dict[str, Any],
        electrode: int,
        mark_reference: MarkReference | None = None,
    ) -> None:
        self.model = model
        self.electrode = electrode
        self.environment = model["environment"]
        self.mean_rate = float(model["mean_rates"][electrode])
        self.occupancy_model: KDEModel = model["occupancy_model"]
        self.positions = np.asarray(model["encoding_positions"][electrode], float)
        self.marks = np.asarray(
            model["encoding_spike_waveform_features"][electrode], float
        )
        weights = model["encoding_weights"][electrode]
        self.weights = (
            np.ones(len(self.marks)) if weights is None else np.asarray(weights, float)
        )
        if self.mean_rate <= 0 or not np.any(self.weights > 0):
            msg = f"electrode {electrode} has no fitted encoding spikes"
            raise ValueError(msg)
        self._set_reference(mark_reference, self.marks.shape[1])
        n_position_dims = self.positions.shape[1]
        self.position_std = np.broadcast_to(
            np.asarray(model["position_std"], float), (n_position_dims,)
        )
        self.waveform_std = np.broadcast_to(
            np.asarray(model["waveform_std"], float), (self.marks.shape[1],)
        )
        self.bin_centers, self.full_to_local = _interior_bins(self.environment)
        self.n_bins = len(self.bin_centers)
        self.conditional_cdf = GaussianMixtureConditionalCDF.from_kde(
            self.marks,
            self.waveform_std,
            weights=self.weights,
            encoding_positions=self.positions,
            position_std=self.position_std,
        )
        self._log_occupancy_at_bins = np.asarray(
            kde_log_density(self.occupancy_model, self.bin_centers), float
        )
        self._position_kernel_at_bins: jax.Array | None = None

    def _model_ground(self, positions: np.ndarray) -> np.ndarray:
        return _in_blocks(
            lambda block: clusterless_kde.electrode_ground_intensity(
                self.model, self.electrode, block
            ),
            positions,
        )

    def ground_intensity(self, positions: np.ndarray) -> np.ndarray:
        return self._model_ground(positions) + self.background_rate

    def conditional_mark_cdf(
        self,
        positions: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        return self.conditional_cdf.transform(
            marks,
            feature_order=feature_order,
            given_positions=snap_off_track_positions(positions, self.environment),
            background=self.reference,
            background_log_ratio=self._background_log_ratio(
                self._model_ground(positions)
            ),
        )

    def bin_indices(self, positions: np.ndarray) -> np.ndarray:
        return _require_interior_bins(self.environment, positions, self.full_to_local)

    def _log_position_kernel_at_bins(self) -> jax.Array:
        """``log K_x(b - x_j)``, shape (n_bins, n_encoding), float64.

        Built once per electrode model, on JAX's default device; use it
        inside ``_float64_jax()``.
        """
        if self._position_kernel_at_bins is None:
            self._position_kernel_at_bins = _gaussian_log_kernel(
                self.bin_centers, self.positions, self.position_std
            )
        return self._position_kernel_at_bins

    def log_intensity_at_bins(self, marks: np.ndarray) -> np.ndarray:
        """``log(lambda(b, m_i) + beta q(m_i))``, shape (n_bins, n_marks)."""
        with _float64_jax():
            return clusterless_kde.electrode_spike_log_intensities(
                self.model, self.electrode, marks, self._log_background(marks)
            ).T

    def time_integrated_mark_cdf(
        self,
        time_in_bins: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        """CDFs of ``Gamma(m) / integral(Gamma)``, ``Gamma(m) = int lambda dt``."""
        with np.errstate(divide="ignore"):
            log_time = np.log(time_in_bins)
        with _float64_jax():
            log_mass = np.asarray(
                _log_sum_exp_columns(
                    jnp.asarray(log_time - self._log_occupancy_at_bins),
                    self._log_position_kernel_at_bins(),
                )
            )
        # lambda(b, m) = mean_rate / (W occupancy(b)) sum_j w_j K_x K_m.
        log_mass = log_mass + np.log(self.mean_rate) - np.log(self.weights.sum())
        return self._time_integrated_cdf(log_mass, time_in_bins, marks, feature_order)


class DiffusionElectrode(_MarkKernelMixture):
    """Clusterless diffusion: heat-kernel position weights on encoding spikes.

    The model diffuses every source bin with one fixed, normalized spatial
    kernel, so its intensity is exactly this mixture of encoding-spike mark
    kernels weighted by the kernel's columns.
    """

    def __init__(
        self,
        model: dict[str, Any],
        electrode: int,
        mark_reference: MarkReference | None = None,
    ) -> None:
        from non_local_detector.likelihoods.clusterless_diffusion import (
            log_intensity_scale,
            spatial_kernel_columns,
        )
        from non_local_detector.likelihoods.diffusion import check_diffusion_operator

        # The kernel columns below are rebuilt from the environment.
        check_diffusion_operator(model.get("diffusion_operator"))
        self.environment = model["environment"]
        self.mean_rate = float(model["mean_rates"][electrode])
        self.weight_total = float(model["weight_total"][electrode])
        if self.mean_rate <= 0 or self.weight_total <= 0:
            msg = f"electrode {electrode} has no fitted encoding spikes"
            raise ValueError(msg)
        node_order = np.asarray(model["node_order"])
        self.n_bins = node_order.size
        self.full_to_local = full_to_local_index(
            node_order, len(self.environment.place_bin_centers_)
        )
        self.marks = np.asarray(model["encoding_marks"][electrode], float)
        self.weights = np.asarray(model["encoding_weights"][electrode], float)
        self._set_reference(mark_reference, self.marks.shape[1])
        self.waveform_std = np.broadcast_to(
            np.asarray(model["waveform_std"], float), (self.marks.shape[1],)
        )
        bins = np.asarray(model["encoding_bin_indices"][electrode])
        self.sources, self.source_index = np.unique(bins, return_inverse=True)
        # Encoding spikes grouped by source bin, for per-source reductions.
        self._by_source = np.argsort(self.source_index, kind="stable")
        self._sorted_source_index = self.source_index[self._by_source]
        self._source_starts = np.searchsorted(
            self._sorted_source_index, np.arange(self.sources.size)
        )
        rank = int(model["resolved_rank"])
        position_std = float(np.asarray(model["position_std"]))
        with np.errstate(divide="ignore"):
            # (n_bins, n_sources)
            self.log_heat = np.log(
                np.asarray(
                    spatial_kernel_columns(
                        self.environment, rank, position_std, self.sources
                    ),
                    float,
                )
            )
        # log of mean_rate / (sum w * dV(b) * occupancy(b)) per bin, -inf where
        # the decoder treats the occupancy as unresolved.
        self._log_bin_scale = np.asarray(
            log_intensity_scale(
                np.asarray(model["occupancy"], float),
                np.asarray(model["bin_sizes"], float),
                self.mean_rate,
                self.weight_total,
            ),
            float,
        )
        spike_field = np.bincount(bins, weights=self.weights, minlength=self.n_bins)
        self._ground_at_bins = np.exp(self._log_bin_scale) * (
            np.exp(self.log_heat) @ spike_field[self.sources]
        )

    def bin_indices(self, positions: np.ndarray) -> np.ndarray:
        return _require_interior_bins(self.environment, positions, self.full_to_local)

    def ground_intensity(self, positions: np.ndarray) -> np.ndarray:
        return cast(
            np.ndarray,
            self._ground_at_bins[self.bin_indices(positions)] + self.background_rate,
        )

    def conditional_mark_cdf(
        self,
        positions: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        bins = self.bin_indices(positions)

        def log_weights(first: int, last: int) -> np.ndarray:
            return cast(
                np.ndarray, self.log_heat[bins[first:last]][:, self.source_index]
            )

        return GaussianMixtureConditionalCDF(
            self.weights,
            self.marks,
            np.broadcast_to(self.waveform_std**2, self.marks.shape),
            "diag",
            batch_size=128,
        ).transform(
            marks,
            feature_order=feature_order,
            component_log_weights=log_weights,
            background=self.reference,
            background_log_ratio=self._background_log_ratio(self._ground_at_bins[bins]),
        )

    def log_intensity_at_bins(self, marks: np.ndarray) -> np.ndarray:
        """``log(lambda(b, m_i) + beta q(m_i))``, shape (n_bins, n_marks)."""
        with np.errstate(divide="ignore"):
            log_weights = np.log(self.weights)
        # log sum_{j in source} w_j K_m(m_i - m_j), shape (n_sources, n_marks),
        # shifted per source so that no source's sum underflows.
        mark = (
            np.asarray(_gaussian_log_kernel(self.marks, marks, self.waveform_std))
            + log_weights[:, None]
        )[self._by_source]
        shift = np.maximum.reduceat(mark, self._source_starts, axis=0)
        shift = np.where(np.isfinite(shift), shift, 0.0)
        by_source = np.add.reduceat(
            np.exp(mark - shift[self._sorted_source_index]),
            self._source_starts,
            axis=0,
        )
        with np.errstate(divide="ignore"):
            log_by_source = np.log(by_source) + shift
        return cast(
            np.ndarray,
            np.logaddexp(
                _log_matmul_exp(self.log_heat, log_by_source)
                + self._log_bin_scale[:, None],
                self._log_background(marks)[None],
            ),
        )

    def time_integrated_mark_cdf(
        self,
        time_in_bins: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        with np.errstate(divide="ignore"):
            log_time = np.log(time_in_bins)
        log_mass = logsumexp(
            (log_time + self._log_bin_scale)[:, None] + self.log_heat, axis=0
        )[self.source_index]
        return self._time_integrated_cdf(log_mass, time_in_bins, marks, feature_order)


def _full_covariances(model: Any) -> np.ndarray:
    """Return a fitted GMM's covariances as ``(n_components, n_dims, n_dims)``."""
    covariances = np.asarray(model.covariances_, dtype=np.float64)
    n_components, n_dims = np.shape(model.means_)
    if model.covariance_type == "full":
        return covariances
    if model.covariance_type == "tied":
        return np.repeat(covariances[None], n_components, axis=0)
    if model.covariance_type == "diag":
        return np.stack([np.diag(c) for c in covariances])
    return np.stack([np.eye(n_dims) * c for c in covariances])


class GMMElectrode(_Background):
    """Clusterless GMM: the ground-process mixture and the joint conditional.

    Fits store the joint mixture's position marginal as ``p_gpi``, so
    ``Lambda(x) = mu p_gpi(x) / p_occ(x)`` integrates the event intensity.
    The transforms use ``lambda(x, m) = mu p_joint(x, m) / p_occ(x)`` and
    the joint mixture's conditional mark density. Both are zero where the
    occupancy density is below the fit's ``log_occupancy_threshold``, as in
    decoding; a model stored without one has no threshold. Ground
    intensities, occupancies and intensities at the bins are the clusterless
    GMM likelihood's (``clusterless_gmm.electrode_ground_intensity``,
    ``electrode_log_occupancy`` and ``electrode_spike_log_intensities``), at
    positions moved onto the track.
    """

    def __init__(
        self,
        model: dict[str, Any],
        electrode: int,
        mark_reference: MarkReference | None = None,
    ) -> None:
        self.joint = model["joint_models"][electrode]
        if self.joint is None:
            msg = f"electrode {electrode} has no fitted encoding spikes"
            raise ValueError(msg)
        self.model = model
        self.electrode = electrode
        self.environment = model["environment"]
        self.mean_rate = float(model["mean_rates"][electrode])
        self.bin_centers, self.full_to_local = _interior_bins(self.environment)
        self.n_bins = len(self.bin_centers)
        p = self.n_position_dims = self.bin_centers.shape[1]
        self._set_reference(mark_reference, np.shape(self.joint.means_)[1] - p)
        self.conditional_cdf = GaussianMixtureConditionalCDF.from_gmm(
            self.joint, n_position_dims=p
        )
        weights = np.asarray(self.joint.weights_, float)
        keep = weights > 0
        self._weights = weights[keep]
        self._means = np.asarray(self.joint.means_, float)[keep]
        self._covariances = _full_covariances(self.joint)[keep]
        chol = np.linalg.cholesky(self._covariances[:, :p, :p])
        residual = self.bin_centers[:, None, :] - self._means[None, :, :p]
        whitened = np.linalg.solve(chol[None], residual[..., None])[..., 0]
        # log(pi_k N(b; position block of component k)), shape (n_bins, K).
        self._log_position_at_bins = (
            np.log(self._weights)[None]
            - 0.5 * np.sum(whitened**2, axis=2)
            - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)[None]
            - 0.5 * p * np.log(2 * np.pi)
        )
        with _float64_jax():
            self._log_rate_over_occupancy_at_bins = np.log(
                self.mean_rate
            ) - clusterless_gmm.electrode_log_occupancy(model, self.bin_centers)

    def unresolved_positions(self, positions: np.ndarray) -> np.ndarray:
        """Whether each position's occupancy is below the fit's threshold.

        The place intensity is zero there, so without the background the model
        gives a spike at such a position no probability; the transforms then
        refuse those spikes.

        Parameters
        ----------
        positions : np.ndarray, shape (n_positions, n_position_dims)
            Positions (or place bin centers), linearized as the fit's.

        Returns
        -------
        unresolved : np.ndarray of bool, shape (n_positions,)
        """
        with _float64_jax():
            return cast(
                np.ndarray,
                np.isposinf(
                    clusterless_gmm.electrode_log_occupancy(self.model, positions)
                ),
            )

    def _model_ground(self, positions: np.ndarray) -> np.ndarray:
        with _float64_jax():
            return _in_blocks(
                lambda block: clusterless_gmm.electrode_ground_intensity(
                    self.model, self.electrode, block
                ),
                positions,
            )

    def ground_intensity(self, positions: np.ndarray) -> np.ndarray:
        return self._model_ground(positions) + self.background_rate

    def conditional_mark_cdf(
        self,
        positions: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        return self.conditional_cdf.transform(
            marks,
            feature_order=feature_order,
            given_positions=snap_off_track_positions(positions, self.environment),
            background=self.reference,
            background_log_ratio=self._background_log_ratio(
                self._model_ground(positions)
            ),
        )

    def bin_indices(self, positions: np.ndarray) -> np.ndarray:
        return _require_interior_bins(self.environment, positions, self.full_to_local)

    def log_intensity_at_bins(self, marks: np.ndarray) -> np.ndarray:
        """``log(lambda(b, m_i) + beta q(m_i))``, shape (n_bins, n_marks)."""
        with _float64_jax():
            return clusterless_gmm.electrode_spike_log_intensities(
                self.model, self.electrode, marks, self._log_background(marks)
            ).T

    def time_integrated_mark_cdf(
        self,
        time_in_bins: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        """CDFs of the mixture over (bin, component) that ``Gamma(m)`` forms.

        ``Gamma(m) = sum_b time(b) Lambda(b) sum_k r_k(b) N(m; mu_k|b, S_k|b)``,
        with ``r_k(b)`` the joint components' responsibilities given position.
        """
        p = self.n_position_dims
        covariances = self._covariances
        gain = np.linalg.solve(covariances[:, :p, :p], covariances[:, :p, p:])
        gain = gain.transpose(0, 2, 1)
        mark_cov = covariances[:, p:, p:] - gain @ covariances[:, :p, p:]
        with np.errstate(divide="ignore"):
            log_weight = (np.log(time_in_bins) + self._log_rate_over_occupancy_at_bins)[
                :, None
            ] + self._log_position_at_bins
        bins, components = np.nonzero(~np.isneginf(log_weight))
        residual = self.bin_centers[bins] - self._means[components, :p]
        conditional_means = self._means[components, p:] + np.einsum(
            "nij,nj->ni", gain[components], residual
        )
        background, log_background_mass = self._time_integrated_background(time_in_bins)
        return _log_weighted_mixture_cdf(
            log_weight[bins, components],
            conditional_means,
            mark_cov[components],
            "full",
            marks,
            feature_order,
            background,
            log_background_mass,
        )


class ComponentGaussians(NamedTuple):
    """Gaussians in raw mark units whose mixtures are the mark components.

    Gaussian ``j`` belongs to mark component ``component[j]`` with weight
    ``exp(log_weights[j])``; each component's weights sum to one.

    Attributes
    ----------
    component : np.ndarray of int, shape (n_gaussians,)
    log_weights : np.ndarray, shape (n_gaussians,)
    means : np.ndarray, shape (n_gaussians, n_features)
    covariances : np.ndarray, shape (n_gaussians, n_features, n_features)
    """

    component: np.ndarray
    log_weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray


class _RateMapMixtureElectrode(_Background):
    """Shared machinery for mark mixtures with a Poisson GLM rate map per component.

    The intensity is ``lambda(x, m) = sum_k lambda_k(x) g_k(m)`` and the
    ground intensity ``Lambda(x) = sum_k lambda_k(x)``. Component rates and
    ground intensities at positions, and intensities at the interior bins,
    are the likelihood's (``electrode_component_log_rates``,
    ``electrode_ground_intensity`` and ``electrode_spike_log_intensities`` of
    the algorithm's module): floored GLM rates at positions moved onto the
    track, and the fit's stored ``log_rate_maps`` at the bins. The mark CDFs
    use the components as ``component_gaussians``, which subclasses build.
    """

    mixture: Any
    _likelihood: Any

    def __init__(
        self,
        model: dict[str, Any],
        electrode: int,
        mark_reference: MarkReference | None = None,
    ) -> None:
        mixture = model["mark_mixtures"][electrode]
        if mixture is None:
            msg = f"electrode {electrode} has no fitted encoding spikes"
            raise ValueError(msg)
        self.model = model
        self.electrode = electrode
        self.mixture = mixture
        self.environment = model["environment"]
        # (n_interior_bins, n_components)
        self.log_rate_maps = np.asarray(model["log_rate_maps"][electrode], float)
        self.bin_centers, self.full_to_local = _interior_bins(self.environment)
        self.n_bins = len(self.bin_centers)
        self.component_gaussians = self._component_gaussians()
        self._set_reference(mark_reference, self.component_gaussians.means.shape[1])
        self._conditional_cdf = GaussianMixtureConditionalCDF(
            np.ones(len(self.component_gaussians.component)),
            self.component_gaussians.means,
            self.component_gaussians.covariances,
            "full",
        )

    def _component_gaussians(self) -> ComponentGaussians:
        raise NotImplementedError

    def ground_intensity(self, positions: np.ndarray) -> np.ndarray:
        with _float64_jax():
            ground = _in_blocks(
                lambda block: self._likelihood.electrode_ground_intensity(
                    self.model, self.electrode, block
                ),
                positions,
            )
        return ground + self.background_rate

    def conditional_mark_cdf(
        self,
        positions: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        gaussians = self.component_gaussians
        with _float64_jax():
            log_rates = np.asarray(
                self._likelihood.electrode_component_log_rates(
                    self.model, self.electrode, positions
                ),
                float,
            )

        def log_weights(first: int, last: int) -> np.ndarray:
            return cast(
                np.ndarray,
                log_rates[first:last][:, gaussians.component]
                + gaussians.log_weights[None],
            )

        return self._conditional_cdf.transform(
            marks,
            feature_order=feature_order,
            component_log_weights=log_weights,
            background=self.reference,
            background_log_ratio=self._background_log_ratio(
                np.exp(logsumexp(log_rates, axis=1))
            ),
        )

    def bin_indices(self, positions: np.ndarray) -> np.ndarray:
        return _require_interior_bins(self.environment, positions, self.full_to_local)

    def log_intensity_at_bins(self, marks: np.ndarray) -> np.ndarray:
        """``log(sum_k lambda_k(b) g_k(m_i) + beta q(m_i))``, shape (n_bins, n_marks)."""
        with _float64_jax():
            return cast(
                np.ndarray,
                self._likelihood.electrode_spike_log_intensities(
                    self.model, self.electrode, marks, self._log_background(marks)
                ).T,
            )

    def time_integrated_mark_cdf(
        self,
        time_in_bins: np.ndarray,
        marks: np.ndarray,
        feature_order: Sequence[int] | np.ndarray | None,
    ) -> np.ndarray:
        """CDFs of ``Gamma(m) = sum_k (sum_b time(b) lambda_k(b)) g_k(m)``."""
        gaussians = self.component_gaussians
        with np.errstate(divide="ignore"):
            log_time = np.log(time_in_bins)
        log_mass = logsumexp(log_time[:, None] + self.log_rate_maps, axis=0)
        background, log_background_mass = self._time_integrated_background(time_in_bins)
        return _log_weighted_mixture_cdf(
            log_mass[gaussians.component] + gaussians.log_weights,
            gaussians.means,
            gaussians.covariances,
            "full",
            marks,
            feature_order,
            background,
            log_background_mass,
        )


class MarkGLMElectrode(_RateMapMixtureElectrode):
    """Clusterless mark GLM: dense Gaussian mark components with GLM rate maps."""

    mixture: MarkMixture
    _likelihood = clusterless_mark_glm

    def _component_gaussians(self) -> ComponentGaussians:
        # (m - mu) @ L is standard normal, so Sigma = (L L^T)^-1 = L^-T L^-1.
        inverse = np.linalg.inv(np.asarray(self.mixture.precisions_cholesky, float))
        covariances = np.swapaxes(inverse, 1, 2) @ inverse
        n_components = self.mixture.n_components
        return ComponentGaussians(
            np.arange(n_components),
            np.zeros(n_components),
            np.asarray(self.mixture.means, float),
            0.5 * (covariances + np.swapaxes(covariances, 1, 2)),
        )


class ProbeMixtureElectrode(_RateMapMixtureElectrode):
    """Clusterless probe mixture: probe-localized components with GLM rate maps.

    Component ``k`` is Gaussian in the noise-whitened coordinates
    ``y = m W`` (``y = m`` without a whitener): on its contact support ``S_k``
    with the fitted mean and covariance, and on every other channel
    independent around ``background_mean`` with variance ``noise_variance``.
    In raw mark units it is therefore one full-covariance Gaussian, with mean
    ``mu_y W^-1`` and covariance ``W^-T Sigma_y W^-1``; its density includes
    the whitener's Jacobian ``|det W|``, as the decoder's does.

    With ``tail_df`` each component is a five-point Gaussian scale mixture,
    exact as a Gaussian mixture only when the support spans every channel;
    heavy tails on local supports scale each off-support channel
    independently, so their mark CDFs are not available.

    The transforms score every component: the fit's
    ``max_candidate_components``, an approximation the decoder may apply,
    gives an intensity whose mark integral is not the ground intensity, so it
    has no marked point process to check.
    """

    mixture: ProbeMarkMixture
    _likelihood = clusterless_probe_mixture

    def _component_gaussians(self) -> ComponentGaussians:
        mixture = self.mixture
        if mixture.tail_df is not None and not mixture.all_full_support:
            msg = (
                "model checking does not support heavy-tailed probe mixture "
                "components (tail_df) on local contact supports: each "
                "off-support channel has its own scale mixture, so the "
                "components have no Gaussian-mixture mark CDF"
            )
            raise ValidationError(
                msg,
                expected="tail_df=None, or every component spanning every channel",
                got=f"tail_df={mixture.tail_df!r} with local contact supports",
                hint="Refit with tail_df=None, or without contact_positions.",
            )
        n_components, n_channels = mixture.n_components, mixture.n_channels
        std = np.sqrt(np.asarray(mixture.noise_variance, float))
        means = np.tile(np.asarray(mixture.background_mean, float), (n_components, 1))
        covariances = np.zeros((n_components, n_channels, n_channels))
        covariances[:, np.arange(n_channels), np.arange(n_channels)] = std**2
        for k in range(n_components):
            on_support = mixture.support_mask[k]
            channels = mixture.support_indices[k, on_support]
            basis = np.asarray(mixture.basis[k, on_support], float)
            # Standardized covariance (I - Q Q^T) + Q diag(lam) Q^T on S_k.
            local = (
                np.eye(channels.size)
                + (basis * (np.asarray(mixture.basis_variances[k], float) - 1.0))
                @ basis.T
            )
            means[k, channels] = mixture.means[k, on_support]
            covariances[k][np.ix_(channels, channels)] = (
                std[channels, None] * local * std[None, channels]
            )
        if mixture.noise_whitener is not None:
            unwhitener = np.linalg.inv(np.asarray(mixture.noise_whitener, float))
            means = means @ unwhitener
            covariances = unwhitener.T @ covariances @ unwhitener
        component = np.arange(n_components)
        log_weights = np.zeros(n_components)
        if mixture.tail_df is not None:
            log_scale_weights, scales = _tail_scale_quadrature(mixture.tail_df)
            component = np.repeat(component, scales.size)
            log_weights = np.tile(log_scale_weights, n_components)
            means = means[component]
            covariances = (
                covariances[component] / np.tile(scales, n_components)[:, None, None]
            )
        return ComponentGaussians(
            component,
            log_weights,
            means,
            0.5 * (covariances + np.swapaxes(covariances, 1, 2)),
        )


def _log_weighted_mixture_cdf(
    log_weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    covariance_type: str,
    marks: np.ndarray,
    feature_order: Sequence[int] | np.ndarray | None,
    background: MarkReference | None = None,
    log_background_mass: float = -np.inf,
) -> np.ndarray:
    """Sequential CDFs of a mixture whose component masses are given as logs.

    The masses stay in log space while the mixture is conditioned on each
    mark. A component of tiny mass can dominate once the first marks are
    observed, so only components of zero mass are dropped. A ``background``
    density with log mass ``log_background_mass``, on the components' scale,
    joins the mixture.
    """
    keep = ~np.isneginf(log_weights)
    log_weights = log_weights[keep]
    n_components = log_weights.size
    # Full covariances regress on every coordinate: a block holds rows x
    # components x coordinates residuals.
    per_row = n_components * (means.shape[1] if covariance_type == "full" else 1)
    mixture = GaussianMixtureConditionalCDF(
        np.ones(n_components),
        means[keep],
        covariances[keep],
        covariance_type,
        batch_size=max(1, min(128, _BLOCK_ELEMENTS // max(per_row, 1))),
    )
    return mixture.transform(
        marks,
        feature_order=feature_order,
        component_log_weights=log_weights,
        background=background,
        background_log_ratio=log_background_mass - logsumexp(log_weights),
    )


@jax.jit
def _shifted_log_matmul_exp(
    log_a: jax.Array, log_b: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """``log(exp(log_a) @ exp(log_b))`` by a product of shifted exponentials.

    Returns the logarithm and the shifted product, whose entries below 1e-250
    may have lost terms to underflow.
    """
    row_shift = jnp.max(log_a, axis=1)
    row_shift = jnp.where(jnp.isfinite(row_shift), row_shift, 0.0)
    column_shift = jnp.max(log_b, axis=0)
    column_shift = jnp.where(jnp.isfinite(column_shift), column_shift, 0.0)
    product = jnp.matmul(
        jnp.exp(log_a - row_shift[:, None]),
        jnp.exp(log_b - column_shift[None]),
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.log(product) + row_shift[:, None] + column_shift[None], product


@jax.jit
def _log_matmul_exp_entries(
    log_a: jax.Array, log_b: jax.Array, rows: jax.Array, columns: jax.Array
) -> jax.Array:
    """``log sum_j exp(log_a[r, j] + log_b[j, c])`` at index pairs (r, c)."""
    return jax.nn.logsumexp(log_a[rows] + log_b[:, columns].T, axis=1)


def _log_matmul_exp(log_a: ArrayLike, log_b: ArrayLike) -> np.ndarray:
    """``log(exp(log_a) @ exp(log_b))`` in float64 on JAX's default device.

    Rows of ``log_a`` and columns of ``log_b`` are shifted by their maxima
    for a matrix product. An entry whose terms are all small relative to
    both shifts underflows there, so entries whose shifted product is below
    1e-250 are recomputed with log-sum-exp. Above it, terms lost to
    underflow are below 1e-58 of the entry.

    Parameters
    ----------
    log_a : array_like, shape (n_rows, n_inner)
        Logarithm of the left factor.
    log_b : array_like, shape (n_inner, n_columns)
        Logarithm of the right factor.

    Returns
    -------
    log_product : np.ndarray, shape (n_rows, n_columns)
    """
    with _float64_jax():
        log_a, log_b = jnp.asarray(log_a), jnp.asarray(log_b)
        log_product, product = _shifted_log_matmul_exp(log_a, log_b)
        result = np.array(log_product)
        rows, columns = np.nonzero(np.asarray(product) < 1e-250)
        if rows.size:
            # Fixed power-of-two blocks, padded with the last entry, bound the
            # compiled shapes.
            block = min(
                max(1, _BLOCK_ELEMENTS // max(log_a.shape[1], 1)),
                1 << int(np.ceil(np.log2(rows.size))),
            )
            for first in range(0, rows.size, block):
                index = np.minimum(np.arange(first, first + block), rows.size - 1)
                values = np.asarray(
                    _log_matmul_exp_entries(
                        log_a,
                        log_b,
                        jnp.asarray(rows[index]),
                        jnp.asarray(columns[index]),
                    )
                )
                last = min(first + block, rows.size)
                result[rows[first:last], columns[first:last]] = values[: last - first]
    return result
