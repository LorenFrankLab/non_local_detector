"""
Clusterless decoding using Gaussian Mixture Models (GMM).

Spike log intensities are the raw ``log(rate) + log p(pos, mark) - log
p_occ(pos)`` and the ground process is ``rate * p_joint(pos) / p_occ(pos)``,
where ``p_joint(pos)`` is the analytical position marginal of the same joint
GMM. Both are formed in log space. Where the occupancy density is below
``FIELD_RESOLUTION`` of its maximum over the interior bins, the occupancy
mixture does not resolve the position and both are zero, as for the diffusion
likelihoods' unvisited bins. Each spike's intensity is combined with the
electrode's background ``RATE_EPS_HZ * q(mark)`` by ``logaddexp`` (``q`` is the
electrode's reference mark density, see ``mark_reference``), and each
electrode's expected count gains ``RATE_EPS_HZ``.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from functools import partial
from typing import Any, NamedTuple, TypedDict, cast

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike
from tqdm.autonotebook import tqdm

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
from non_local_detector.likelihoods.clusterless_spikes import (
    ElectrodeSpikes,
    add_background_only,
    add_batched_electrode_spike_terms,
    add_electrode_spike_terms,
)
from non_local_detector.likelihoods.common import (
    LOCAL_SPIKE_BLOCK,
    LOG_RATE_EPS_HZ,
    SpikeBlocks,
    SpikeTimeOrder,
    _mapped_in_threads,
    as_arrays,
    common_mark_dtype,
    deterministic_row_add,
    environment_grid_fingerprint,
    floating_dtype,
    fold_spike_blocks,
    get_position_at_time,
    host_floating,
    log_bin_duration_evidence,
    log_nonnegative,
    mixture_block_passes,
    own_rows,
    place_encoding_spikes,
    prepare_decode_rows,
    require_position,
    select_spike_rows,
    shared_sample_count,
    snap_off_track_positions,
    stacked_electrode_terms,
    validate_encoding_contract,
    validate_population_lengths,
    validate_positive_int,
    validate_spike_feature_pair,
    weighted_mean_rate,
)
from non_local_detector.likelihoods.diffusion import FIELD_RESOLUTION
from non_local_detector.likelihoods.encoding_model import ClusterlessEncodingModel
from non_local_detector.likelihoods.gmm import (
    CovType,
    GaussianMixtureModel,
    _compute_log_det_cholesky,
    as_floating,
    compute_precision_cholesky,
    effective_sample_count,
    estimate_log_gaussian_prob,
    estimate_log_prob_resp,
)
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_rate,
)
from non_local_detector.time_edges import (
    _DecodeTimeGrid,
    decode_bin_centers,
    requires_time_edges,
)

__all__ = [
    "ClusterlessGMMEncodingModel",
    "fit_clusterless_gmm_encoding_model",
    "predict_clusterless_gmm_log_likelihood",
]


# Default covariance regularization, in squared feature units.
DEFAULT_GMM_REG_COVAR = 1.0

# On an accelerator the electrodes' weighted joint fits pad their rows to one
# shared size, up to this many, so they share one compiled EM. An iteration
# there costs about the same for any size up to about this (launch-bound: on
# an A100, with 64 components and 5 features -- a linear position and 4
# marks -- 3 ms at 40k rows and 6 ms at 160k), while each extra compile costs
# about a second. Larger fits keep their own sizes so they do not slow every
# other electrode.
_ACCELERATOR_SHARED_FIT_MAX_ROWS = 2**17

# Joint fits' k-means run at once. scikit-learn's k-means iterations overlap on
# threads, but its k-means++ seeding, about a fifth of the time, holds the
# interpreter lock, which the calling thread's EM needs too: eight 200,000-spike
# seedings with 9 features took 8.4 s on 8 threads and 6.3 s in turn. Of 4, 8
# and one thread per electrode, 4 gave the fastest fits of three recordings, or
# tied.
_MAX_KMEANS_THREADS = 4

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


class _JointFit(NamedTuple):
    """One electrode's joint GMM fit inputs, placed before any is fitted."""

    electrode: int
    samples: np.ndarray  # (n_spikes, n_position_dims + n_features)
    sample_weight: np.ndarray | None  # (n_spikes,)
    n_spikes: int  # effective (positive-weight) spike count
    n_components: int
    n_position_dims: int


def _gmm_logp(gmm: GaussianMixtureModel, X: jax.Array | np.ndarray) -> jax.Array:
    """Log density under a fitted GMM.

    Parameters
    ----------
    gmm : GaussianMixtureModel
        Fitted Gaussian mixture model.
    X : jax.Array, shape (n_samples, n_features)
        Input samples to evaluate.

    Returns
    -------
    log_density : jax.Array, shape (n_samples,)
        Log probability density for each sample.
    """
    return gmm.score_samples(cast(jax.Array, X))


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_log_likelihood_block(
    log_likelihood: jax.Array,
    joint_logp: jax.Array,
    segment_ids: jax.Array,
    bin_ids: jax.Array,
    log_rate: jax.Array,
    log_occupancy: jax.Array,
    log_background: jax.Array,
) -> jax.Array:
    """Scatter one spike block into its observed time rows and spatial columns.

    The density difference is formed first: adding ``log_rate`` to a huge log
    density before subtracting the other would round the rate term away. Each
    spike's intensity then gains its background ``log_background``. A
    ``log_occupancy`` of ``+inf`` (an unresolved bin, ``_place_log_occupancy``)
    leaves the background alone.
    """
    log_contribution = jnp.logaddexp(
        log_rate + (joint_logp - log_occupancy), log_background[:, None]
    )
    if not bin_ids.shape[0]:
        return log_likelihood
    # Callers provide contiguous, unique spatial tile columns. Keep the initial
    # ground-process term and add the deterministically reduced contributions
    # without a full-row temporary or concurrent floating-point scatters.
    return deterministic_row_add(
        log_likelihood, log_contribution, segment_ids, bin_ids[0]
    )


def _gmm_parameters(gmm: GaussianMixtureModel) -> tuple[jax.Array, ...]:
    """Fitted means, Cholesky precisions and weights, for compiled scoring."""
    gmm._check_fitted()
    return cast(tuple[jax.Array, ...], (gmm.means_, gmm.precisions_chol_, gmm.weights_))


def _gmm_score(
    points: jax.Array, parameters: tuple[jax.Array, ...], covariance_type: CovType
) -> jax.Array:
    """Traceable ``GaussianMixtureModel.score_samples`` on fitted parameters."""
    means, precisions_chol, weights = parameters
    return cast(
        jax.Array,
        estimate_log_prob_resp(
            points, means, precisions_chol, covariance_type, weights
        )[0],
    )


# Joint-GMM components reduced together per step of the product evaluation.
# Each step compiles to one elementwise pass whose size, and GPU compile time,
# grows with the group size times the feature dimension.
_COMPONENT_GROUP = 2


def _gmm_score_bins_by_marks(
    bin_centers: jax.Array,
    marks: jax.Array,
    parameters: tuple[jax.Array, ...],
    covariance_type: CovType,
    n_dims: jax.Array | None = None,
) -> jax.Array:
    """Joint GMM log density at every (mark, bin) pair, without forming the pairs.

    The whitened residual of a point ``[x, m]`` is linear in it, so for each
    component it splits into a position part, formed once per bin, and a
    mark part, formed once per spike: ``([x, m] - mu) R = (x - mu_x) R_x +
    (m - mu_m) R_m`` (exact for full and tied covariances, including
    position-mark correlation). Their broadcast sum is squared, never
    expanded, so no large terms cancel. Diagonal and spherical Mahalanobis
    distances are the sum of a position and a mark distance.

    Components are reduced ``_COMPONENT_GROUP`` at a time into a running
    log density (one log-sum-exp per group), so the working arrays are a few
    ``(n_marks, n_bins)`` arrays whatever the component count and feature
    dimension. The result can differ from ``score_samples`` on the formed
    points by a few roundings in the working dtype.

    Parameters
    ----------
    bin_centers : jax.Array, shape (n_bins, n_position_dims)
        Place bin centers.
    marks : jax.Array, shape (n_marks, n_features)
        Waveform features of the spikes.
    parameters : tuple of jax.Array
        The joint GMM's means, Cholesky precisions and weights; the first
        ``n_position_dims`` dimensions are position.
    covariance_type : {"full", "tied", "diag", "spherical"}
        Covariance structure of the joint GMM.
    n_dims : jax.Array, scalar, optional
        The joint GMM's own dimension count when its trailing mark features
        are zero padding (see ``_StackedGMMs``); by default every dimension.

    Returns
    -------
    log_density : jax.Array, shape (n_marks, n_bins)
    """
    means, precisions_chol, weights = parameters
    n_components, width = means.shape
    dims = width if n_dims is None else n_dims
    n_position_dims = bin_centers.shape[1]
    log_det = jnp.broadcast_to(
        _compute_log_det_cholesky(precisions_chol, covariance_type, dims),
        (n_components,),
    )
    log_weights = jnp.log(weights)
    log_normalizer = dims * jnp.log(2.0 * jnp.pi)

    def mahalanobis(mean: jax.Array, chol: jax.Array) -> jax.Array:
        position = bin_centers - mean[:n_position_dims]  # (n_bins, n_position_dims)
        mark = marks - mean[n_position_dims:]  # (n_marks, n_features)
        if covariance_type in ("full", "tied"):
            # Whitened as elementwise products summed in a fixed order, not as
            # a matrix product, whose rounding can depend on how many spikes
            # are in the block.
            a = jnp.sum(position.T[:, None, :] * chol[:n_position_dims, :, None], 0)
            b = jnp.sum(mark.T[:, None, :] * chol[n_position_dims:, :, None], 0)
            # The squares are added one whitened dimension at a time, which
            # compiles to one elementwise pass. A reduction over a broadcast
            # (n_dims, n_marks, n_bins) array would also fuse, but the CPU
            # backend rewrites reductions over more than 32 elements into a
            # tree that materializes that array.
            distance = jnp.square(b[0][:, None] + a[0][None, :])
            for dim in range(1, width):
                distance = distance + jnp.square(b[dim][:, None] + a[dim][None, :])
            return distance  # (n_marks, n_bins)
        if covariance_type == "diag":
            a = position * chol[:n_position_dims]
            b = mark * chol[n_position_dims:]
            return jnp.sum(b * b, axis=1)[:, None] + jnp.sum(a * a, axis=1)[None, :]
        return (
            jnp.sum(mark * mark, axis=1)[:, None]
            + jnp.sum(position * position, axis=1)[None, :]
        ) * chol**2

    # Pad to whole groups with zero-weight components, which add nothing.
    n_groups = -(-n_components // _COMPONENT_GROUP)
    n_pad = n_groups * _COMPONENT_GROUP - n_components
    group_shape = (n_groups, _COMPONENT_GROUP)
    means = jnp.concatenate([means, jnp.broadcast_to(means[:1], (n_pad, width))])
    log_det = jnp.concatenate([log_det, jnp.zeros((n_pad,), log_det.dtype)])
    log_weights = jnp.concatenate(
        [log_weights, jnp.full((n_pad,), -jnp.inf, log_weights.dtype)]
    )
    if covariance_type == "tied":
        chols = jnp.broadcast_to(
            precisions_chol, (n_groups * _COMPONENT_GROUP, *precisions_chol.shape)
        )
    else:
        chols = jnp.concatenate(
            [
                precisions_chol,
                jnp.broadcast_to(
                    precisions_chol[:1], (n_pad, *precisions_chol.shape[1:])
                ),
            ]
        )

    def add_group(
        log_density: jax.Array, group: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, None]:
        group_means, group_chols, group_log_det, group_log_weights = group
        # The group's components are unrolled and only the log density is
        # carried, so each step compiles to one elementwise pass that forms
        # each component's density once. The constants are applied in
        # estimate_log_gaussian_prob's order and the weight last, as in
        # score_samples, so equal residuals give equal log densities.
        values = [
            (
                -0.5
                * (
                    log_normalizer
                    + mahalanobis(group_means[member], group_chols[member])
                )
                + group_log_det[member]
            )
            + group_log_weights[member]
            for member in range(_COMPONENT_GROUP)
        ]  # each (n_marks, n_bins)
        peak = log_density
        for value in values:
            peak = jnp.maximum(peak, value)
        # An all -inf peak shifts by 0, so the sum is 0 and the result -inf.
        shift = jnp.where(jnp.isneginf(peak), 0.0, peak)
        total = jnp.exp(log_density - shift)
        for value in values:
            total = total + jnp.exp(value - shift)
        return shift + jnp.log(total), None

    shape = (marks.shape[0], bin_centers.shape[0])
    dtype = jnp.result_type(marks, bin_centers, means)
    log_density, _ = jax.lax.scan(
        add_group,
        jnp.full(shape, -jnp.inf, dtype),
        (
            means.reshape(*group_shape, width),
            chols.reshape(*group_shape, *chols.shape[1:]),
            log_det.reshape(group_shape),
            log_weights.reshape(group_shape),
        ),
    )
    return log_density


class _StackedGMMs(NamedTuple):
    """Every electrode's joint GMM, padded to shared shapes for one compiled pass.

    Components are padded with copies of the first component with zero
    weight, whose ``-inf`` log weight adds exactly nothing. Mark features
    are padded with zero means and unit, uncorrelated precisions, so with
    zero-padded marks they add exactly zero to every Mahalanobis distance;
    ``n_dims`` keeps each electrode's own dimension count for the normalizer
    and the spherical log-determinant. An electrode without a fitted GMM
    holds the first fitted electrode's parameters, which no spike reads.

    Attributes
    ----------
    means : jax.Array, shape (n_electrodes, n_components, n_dims)
    precisions_chol : jax.Array
        Shape (n_electrodes, n_components, n_dims, n_dims) for ``"full"``,
        (n_electrodes, n_dims, n_dims) for ``"tied"``, (n_electrodes,
        n_components, n_dims) for ``"diag"`` and (n_electrodes, n_components)
        for ``"spherical"``.
    weights : jax.Array, shape (n_electrodes, n_components)
    n_dims : jax.Array, shape (n_electrodes,)
        Each electrode's own dimension count, in the parameters' dtype.
    """

    means: jax.Array
    precisions_chol: jax.Array
    weights: jax.Array
    n_dims: jax.Array

    def electrode(
        self, electrode: jax.Array
    ) -> tuple[tuple[jax.Array, ...], jax.Array]:
        """One electrode's means, Cholesky precisions and weights, and ``n_dims``."""
        return (
            self.means[electrode],
            self.precisions_chol[electrode],
            self.weights[electrode],
        ), self.n_dims[electrode]


def _stacked_gmms(
    models: Sequence[GaussianMixtureModel | None],
) -> tuple[_StackedGMMs, CovType]:
    """Stack every electrode's joint GMM, padded on the host (see ``_StackedGMMs``).

    Parameters
    ----------
    models : sequence of GaussianMixtureModel or None
        Joint GMM per electrode; None for a zero-rate electrode. At least one
        is fitted, and all share one covariance type.

    Returns
    -------
    stacked : _StackedGMMs
    covariance_type : {"full", "tied", "diag", "spherical"}
    """
    fitted = [model for model in models if model is not None]
    covariance_type = fitted[0].covariance_type
    if any(model.covariance_type != covariance_type for model in fitted):
        msg = "every electrode's joint GMM must have one covariance type"
        raise ValueError(msg)
    parameters = [
        tuple(np.asarray(array) for array in _gmm_parameters(model)) for model in fitted
    ]
    n_components = max(means.shape[0] for means, _, _ in parameters)
    width = max(means.shape[1] for means, _, _ in parameters)

    def padded(
        means: np.ndarray, chol: np.ndarray, weights: np.ndarray
    ) -> tuple[np.ndarray, ...]:
        n_pad, n_dims = n_components - means.shape[0], means.shape[1]
        if covariance_type in ("full", "tied"):
            chol = identity_padded(chol, width)
        elif covariance_type == "diag":
            chol = np.pad(chol, ((0, 0), (0, width - n_dims)), constant_values=1)
        if covariance_type != "tied":
            chol = np.concatenate([chol, np.repeat(chol[:1], n_pad, axis=0)])
        padded_means = np.pad(means, ((0, 0), (0, width - n_dims)))
        return (
            np.concatenate([padded_means, np.repeat(padded_means[:1], n_pad, axis=0)]),
            chol,
            np.pad(weights, (0, n_pad)),
            np.asarray(n_dims, dtype=means.dtype),
        )

    return (
        _StackedGMMs(
            *stacked_electrode_terms(models, [padded(*p) for p in parameters])
        ),
        covariance_type,
    )


def identity_padded(factors: np.ndarray, width: int) -> np.ndarray:
    """Cholesky precision factors padded with identity to ``width`` features.

    With zero-padded points and means, the padded features add exactly zero
    to every Mahalanobis distance and nothing to the log-determinant.

    Parameters
    ----------
    factors : np.ndarray, shape (..., n_features, n_features)
        Cholesky precision factors.
    width : int
        At least ``n_features``.

    Returns
    -------
    padded : np.ndarray, shape (..., width, width)
    """
    n_features = factors.shape[-1]
    padded = np.broadcast_to(
        np.eye(width, dtype=factors.dtype), (*factors.shape[:-2], width, width)
    ).copy()
    padded[..., :n_features, :n_features] = factors
    return padded


@partial(
    jax.jit,
    static_argnames=("covariance_type", "indices_are_sorted"),
    donate_argnums=0,
)
def _add_gmm_intensities(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    bin_centers: jax.Array,
    joint: _StackedGMMs,
    log_rates: jax.Array,
    log_occupancy: jax.Array,
    *,
    covariance_type: CovType,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add every electrode's non-local log intensities to their rows.

    One compiled pass over every electrode's spike blocks: each block is
    scored at every bin by its electrode's joint GMM
    (``_gmm_score_bins_by_marks``) and its terms are added to their rows
    (``deterministic_row_accumulate``), block after block.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every fitted electrode's decoding spikes; marks zero on padded
        features.
    bin_centers : jax.Array, shape (n_bins, n_position_dims)
        Place bin centers.
    joint : _StackedGMMs
        Every electrode's joint GMM.
    log_rates : jax.Array, shape (n_electrodes,)
        Log of each electrode's mean rate.
    log_occupancy : jax.Array, shape (n_bins,)
        Log occupancy density at each bin, ``+inf`` where it is unresolved
        (``_place_log_occupancy``), so spikes there add their background alone.
    covariance_type : {"full", "tied", "diag", "spherical"}
        Covariance structure of the joint GMMs.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_bins)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        parameters, n_dims = joint.electrode(electrode)
        log_density = _gmm_score_bins_by_marks(
            bin_centers, blocks.marks[block], parameters, covariance_type, n_dims
        )
        # Density difference first (see _accumulate_log_likelihood_block).
        return log_rates[electrode] + (log_density - log_occupancy)

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


def _local_working_dtype(
    position: np.ndarray,
    marks: Iterable[np.ndarray | jax.Array],
    occupancy_model: GaussianMixtureModel,
    joint: _StackedGMMs | None,
    mean_rates: ArrayLike,
) -> np.dtype:
    """Return the dtype the local likelihood is formed in.

    The result type of the positions, marks, occupancy GMM, fitted joint
    GMMs and mean rates, canonicalized, integer positions and marks as
    floats. The expected counts, the spikes' positions and backgrounds and
    the running sum are all held in it, so no input rounds the others'
    terms. A sum started in it is never promoted by a spike
    (``deterministic_row_accumulate`` casts each term to the sum's dtype),
    so the terms keep their precision whichever electrodes fire in the rows.

    Parameters
    ----------
    position : np.ndarray, shape (n_positions, n_position_dims)
        The positions.
    marks : iterable of np.ndarray or jax.Array, each shape (n_spikes, n_features)
        Each electrode's marks (``common_mark_dtype``).
    occupancy_model : GaussianMixtureModel
        The occupancy GMM.
    joint : _StackedGMMs or None
        Every fitted electrode's joint GMM (``_stacked_gmms``); None when no
        electrode is fitted.
    mean_rates : array_like, shape (n_electrodes,)
        Each electrode's mean rate.

    Returns
    -------
    dtype : np.dtype
    """
    return jax.dtypes.canonicalize_dtype(
        np.result_type(
            floating_dtype(position.dtype),
            common_mark_dtype(marks),
            np.asarray(mean_rates).dtype,
            *(parameter.dtype for parameter in _gmm_parameters(occupancy_model)),
            *(() if joint is None else (parameter.dtype for parameter in joint)),
        )
    )


@partial(
    jax.jit,
    static_argnames=("joint_type", "occupancy_type", "indices_are_sorted"),
    donate_argnums=0,
)
def _add_gmm_spike_terms(
    log_likelihood: jax.Array,
    blocks: SpikeBlocks,
    spike_positions: jax.Array,
    joint: _StackedGMMs,
    occupancy: tuple[jax.Array, ...],
    log_occupancy_threshold: jax.Array,
    mean_rates: jax.Array,
    *,
    joint_type: CovType,
    occupancy_type: CovType,
    indices_are_sorted: bool,
) -> jax.Array:
    """Add every electrode's local spike terms to their rows.

    One compiled pass over every electrode's spike blocks, as
    ``_add_gmm_intensities``, scoring each spike at its own position.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,)
        Running log likelihood; donated.
    blocks : SpikeBlocks
        Every fitted electrode's decoding spikes; marks zero on padded
        features.
    spike_positions : jax.Array, shape (n_blocks, block_rows, n_position_dims)
        Position at each decoding spike; padding rows are zero.
    joint : _StackedGMMs
        Every electrode's joint GMM.
    occupancy : tuple of jax.Array
        Fitted means, Cholesky precisions and weights of the occupancy GMM.
    log_occupancy_threshold : jax.Array, scalar
        Log occupancy density below which a spike position is unresolved and
        the spike scores its background alone (see ``_place_log_occupancy``).
    mean_rates : jax.Array, shape (n_electrodes,)
        Each electrode's mean rate.
    joint_type : {"full", "tied", "diag", "spherical"}
        Covariance structure of the joint GMMs.
    occupancy_type : {"full", "tied", "diag", "spherical"}
        Covariance structure of the occupancy GMM.
    indices_are_sorted : bool
        Whether every block's rows are nondecreasing.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows,)
    """

    def block_terms(block: jax.Array, electrode: jax.Array) -> jax.Array:
        (means, precisions_chol, weights), n_dims = joint.electrode(electrode)
        positions = spike_positions[block]
        joint_logp = jax.nn.logsumexp(
            estimate_log_gaussian_prob(
                jnp.concatenate([positions, blocks.marks[block]], axis=1),
                means,
                precisions_chol,
                joint_type,
                n_dims,
            )
            + jnp.log(weights),
            axis=1,
        )
        occupancy_logp = _place_log_occupancy(
            _gmm_score(positions, occupancy, occupancy_type),
            log_occupancy_threshold,
        )
        # Density difference first (see _accumulate_log_likelihood_block).
        return log_nonnegative(mean_rates[electrode]) + (joint_logp - occupancy_logp)

    return fold_spike_blocks(
        log_likelihood, blocks, block_terms, indices_are_sorted=indices_are_sorted
    )


@partial(jax.jit, static_argnames=("gpi_type",), donate_argnums=0)
def _add_gmm_expected_counts(
    expected_counts: jax.Array,
    gpi: tuple[jax.Array, ...],
    positions: jax.Array,
    log_occupancy: jax.Array,
    mean_rate: jax.Array,
    *,
    gpi_type: CovType,
) -> jax.Array:
    """Add one electrode's expected count rate at the animal's position.

    Electrodes with and without spikes in a chunk use this same compiled
    function, so their expected counts round identically.

    Parameters
    ----------
    expected_counts : jax.Array, shape (n_rows,)
        Running sum over electrodes; donated.
    gpi : tuple of jax.Array
        Fitted means, Cholesky precisions and weights of the electrode's GPI GMM.
    positions : jax.Array, shape (n_rows, n_position_dims)
        Animal position at each row.
    log_occupancy : jax.Array, shape (n_rows,)
        Log occupancy density at ``positions``, ``+inf`` where it is unresolved
        (``_place_log_occupancy``).
    mean_rate : jax.Array, scalar
        Electrode's mean rate.
    gpi_type : {"full", "tied", "diag", "spherical"}
        Covariance structure of the ground-process-intensity GMM.

    Returns
    -------
    expected_counts : jax.Array, shape (n_rows,)
    """
    return expected_counts + _ground_process_intensity(
        mean_rate, _gmm_score(positions, gpi, gpi_type), log_occupancy
    )


def _ground_process_intensity(
    mean_rate: jax.Array, gpi_logp: jax.Array, log_occupancy: jax.Array
) -> jax.Array:
    """Return expected spike intensity ``rate * p_gpi(x) / p_occ(x)``, formed in log space.

    Parameters
    ----------
    mean_rate : jax.Array, scalar
        Fitted mean firing rate of the electrode (positive).
    gpi_logp : jax.Array, shape (n_points,)
        Log density of the electrode's spike positions at the evaluation points.
    log_occupancy : jax.Array, shape (n_points,)
        Log occupancy density at the same points, ``+inf`` where it is
        unresolved (``_place_log_occupancy``), which gives zero intensity.

    Returns
    -------
    intensity : jax.Array, shape (n_points,)
        ``exp(log(rate) + gpi_logp - log_occupancy)``. Keeping every factor in
        the exponent preserves a finite ratio of two densities that each
        underflow (``exp(-800) / exp(-790)`` is ``0 / 0`` in float32; the
        ratio is ``e^-10``), and a representable product such as
        ``1e-15 * exp(95)`` whose separate ``exp`` overflows. A NaN in either
        density propagates. Unresolved points (``+inf`` log occupancy) give
        zero. The threshold does not bound the ratio at resolved points: just
        above it the two mixtures' tails can already differ by several orders
        of magnitude. Without a threshold (an encoding model stored before
        fits kept one, or a direct caller leaving ``log_occupancy_threshold``
        as None) a ratio beyond the dtype's range overflows to ``inf``, a
        ``-inf`` log likelihood. Both the fit-time bin intensities and the
        local expected counts use this function.
    """
    # Difference first: two nearly equal large log densities subtract exactly,
    # whereas adding log(rate) to one of them first rounds at their magnitude.
    return jnp.exp(jnp.log(mean_rate) + (gpi_logp - log_occupancy))


def _place_log_occupancy(
    log_occupancy: jax.Array, log_occupancy_threshold: jax.Array | float
) -> jax.Array:
    """Log occupancy for the place ratios, ``+inf`` where it is unresolved.

    Below ``log_occupancy_threshold`` the occupancy mixture does not resolve
    the position: the spike-position and occupancy mixtures are tails of
    different Gaussians there, and their ratio is not a rate. The place
    intensity is then zero, so a spike there is scored by its background
    alone. An infinite log occupancy gives exactly that in every use:
    ``exp(gpi_logp - inf) = 0``, and ``log_rate + (joint_logp - inf) = -inf``,
    which ``logaddexp`` with the background leaves as the background.

    Parameters
    ----------
    log_occupancy : jax.Array, shape (n_points,)
        Log occupancy density at the evaluation points.
    log_occupancy_threshold : jax.Array or float, scalar
        The fit's ``log_occupancy_threshold``; ``-inf`` (an encoding model
        stored without one) leaves every point resolved.

    Returns
    -------
    place_log_occupancy : jax.Array, shape (n_points,)
        ``log_occupancy``, or ``+inf`` where it is below the threshold. A NaN
        stays NaN.
    """
    return jnp.where(log_occupancy < log_occupancy_threshold, jnp.inf, log_occupancy)


def _log_occupancy_threshold(log_occupancy: jax.Array) -> float:
    """Log occupancy density below which a position is unresolved.

    ``FIELD_RESOLUTION`` of the maximum over the interior bins, the rule the
    diffusion likelihoods apply to their diffused occupancy
    (``resolved_occupancy``). The constant is shared on purpose, so both treat
    a position as unvisited below the same fraction of peak occupancy; a change
    to it changes GMM fits too. The maximum is taken at the bin centers, so
    it depends on where the grid falls relative to the occupancy components,
    the more so the sharper they are (the smaller ``gmm_reg_covar``).

    Parameters
    ----------
    log_occupancy : jax.Array, shape (n_interior_bins,)
        Log occupancy density at the interior bin centers.

    Returns
    -------
    log_occupancy_threshold : float
        Formed in ``log_occupancy``'s dtype, so comparisons in that dtype and
        in float64 (model checking) classify every point alike.
    """
    log_occupancy = jnp.asarray(log_occupancy)
    log_floor = jnp.asarray(np.log(FIELD_RESOLUTION), dtype=log_occupancy.dtype)
    return float(jnp.max(log_occupancy) + log_floor)


def _fit_gmm_density(
    X: jax.Array | np.ndarray,
    weights: jax.Array | np.ndarray | None,
    n_components: int,
    random_state: int | None,
    covariance_type: CovType = "full",
    reg_covar: float = 1e-6,
    max_iter: int = 200,
    tol: float = 1e-3,
    min_padded_samples: int = 0,
    initial_labels: np.ndarray | None = None,
) -> GaussianMixtureModel:
    """Fit a GMM density model on samples X (optionally weighted).

    Parameters
    ----------
    X : jax.Array, shape (n_samples, n_features)
        Input samples for fitting.
    weights : jax.Array, shape (n_samples,), optional
        Sample weights, by default None (uniform weights). ``fit`` validates
        them and drops the zero-weight samples itself, so they influence
        neither the KMeans initialization nor EM and the fit equals a hard
        subset fit.
    n_components : int
        Number of Gaussian components in the mixture.
    random_state : int, optional
        Random seed for reproducible initialization, by default None.
    covariance_type : {"full", "tied", "diag", "spherical"}, optional
        Covariance parameterization {'full', 'tied', 'diag', 'spherical'},
        by default "full".
    reg_covar : float, optional
        Regularization term added to diagonal of covariance matrices,
        by default 1e-6.
    max_iter : int, optional
        Maximum EM iterations, by default 200.
    tol : float, optional
        Convergence threshold, by default 1e-3.
    min_padded_samples : int, optional
        Minimum padded row count of a weighted fit, by default 0 (see
        ``GaussianMixtureModel.fit``).
    initial_labels : np.ndarray, shape (n_kept,), optional
        The fit's k-means labels, from ``_initial_joint_labels``; by default
        the fit runs its k-means itself.

    Returns
    -------
    gmm : GaussianMixtureModel
        Fitted Gaussian mixture model.
    """
    key = jax.random.PRNGKey(0 if random_state is None else random_state)
    gmm = GaussianMixtureModel(
        n_components=n_components,
        covariance_type=covariance_type,
        reg_covar=reg_covar,
        max_iter=max_iter,
        tol=tol,
        init_params="kmeans",
        kmeans_init="k-means++",
        kmeans_n_init=1,
        random_state=random_state,
    )
    gmm.fit(
        X,
        key,
        sample_weight=weights,
        min_padded_samples=min_padded_samples,
        _initial_labels=initial_labels,
    )
    return gmm


def _initial_joint_labels(
    joint_fits: Sequence[_JointFit], random_state: int | None
) -> AbstractContextManager[Iterable[np.ndarray | None]]:
    """Run the k-means that starts each joint fit on a thread pool.

    k-means runs on the host, on one core per electrode, and with EM on an
    accelerator takes up to two thirds of a refit. At most
    ``_MAX_KMEANS_THREADS`` run at once. The pool returns only the labels: each
    electrode's responsibilities are still built and uploaded when it is its
    turn to be fitted, one electrode at a time. The tasks must stay off the
    device, which the calling thread's EM uses meanwhile (see
    ``_mapped_in_threads``).

    Parameters
    ----------
    joint_fits : sequence of _JointFit, length n_fits
        The fits' samples, weights and component counts.
    random_state : int or None
        Their random state. Without one, k-means draws from NumPy's global
        generator, and the order in which threads draw from it varies; each
        fit then runs its own k-means in turn, so ``np.random.seed`` still
        reproduces the fits.

    Returns
    -------
    labels : context manager of an iterable of np.ndarray or None
        Each fit's ``initial_labels`` for ``_fit_gmm_density``, in order, as
        they become available. The pool runs inside the context.
    """
    if random_state is None:
        return nullcontext([None] * len(joint_fits))
    # ``_fit_gmm_density`` sets ``init_params``, ``kmeans_init`` and
    # ``kmeans_n_init`` to the class defaults this relies on; the fits' other
    # settings do not affect the labels.
    return _mapped_in_threads(
        lambda joint_fit: GaussianMixtureModel(
            n_components=joint_fit.n_components, random_state=random_state
        )._initial_kmeans_labels(joint_fit.samples, joint_fit.sample_weight),
        joint_fits,
        max_workers=_MAX_KMEANS_THREADS,
    )


def _position_marginal(
    joint: GaussianMixtureModel, n_position_dims: int
) -> GaussianMixtureModel:
    """Derive a position-only GMM without fitting a second distribution.

    Parameters
    ----------
    joint : GaussianMixtureModel
        Fitted mixture over leading position coordinates followed by marks.
    n_position_dims : int
        Number of leading position coordinates to retain.

    Returns
    -------
    marginal : GaussianMixtureModel
        Same weights and component count, with the position mean and covariance
        blocks. Precision factors are recomputed: a precision subblock would
        instead describe a conditional Gaussian. Solver settings and convergence
        metadata describe the source joint fit; no marginal EM fit is performed
        and ``lower_bound_`` is None.
    """
    assert joint.means_ is not None
    assert joint.covariances_ is not None
    # Sliced on the host: an eager device slice compiles for every shape.
    covariance = np.asarray(joint.covariances_)
    if joint.covariance_type == "full":
        covariance = covariance[:, :n_position_dims, :n_position_dims]
    elif joint.covariance_type == "tied":
        covariance = covariance[:n_position_dims, :n_position_dims]
    elif joint.covariance_type == "diag":
        covariance = covariance[:, :n_position_dims]
    marginal = replace(joint)
    marginal.weights_ = joint.weights_
    marginal.means_ = jax.device_put(np.asarray(joint.means_)[:, :n_position_dims])
    marginal.covariances_ = jax.device_put(covariance)
    marginal.precisions_chol_ = compute_precision_cholesky(
        marginal.covariances_, joint.covariance_type
    )
    marginal.converged_ = joint.converged_
    marginal.n_iter_ = joint.n_iter_
    return marginal


# ---------------------------------------------------------------------
# Encoding (fit) — GMM
# ---------------------------------------------------------------------


def _gmm_sample_weight(
    weights: np.ndarray, *, weights_was_none: bool
) -> np.ndarray | None:
    """sample_weight for a GMM EM fit, or None to take the unweighted path.

    Returns None when the caller passed no weights (keeps a direct unweighted
    fit byte-identical; detectors always pass their group mask as weights) or
    when the weights sum to 0; otherwise the weights. An
    all-zero ``sample_weight`` is rejected by ``GaussianMixtureModel.fit`` (it
    leaves no effective training data), so a fully de-weighted encoding group
    deliberately degrades to an unweighted occupancy fit after the caller's
    zero-exposure warning rather than raising; detectors pass the full
    position timeline, so that fallback occupancy covers every supplied sample,
    not only the group's. Because the unweighted
    fallback keeps every position row, the caller's ``occupancy_n_samples < 1``
    check below is then reachable only for a zero-row position array.
    """
    if weights_was_none or float(np.sum(weights)) == 0.0:
        return None
    return weights


def _validate_execution_settings(
    spike_block_size: Any, bin_tile_size: Any
) -> tuple[int, int | None]:
    """Reject block and tile settings the fit and the prediction cannot use.

    Returns them as Python ints (or None).
    """
    return (
        validate_positive_int("spike_block_size", spike_block_size),
        validate_positive_int("bin_tile_size", bin_tile_size, allow_none=True),
    )


def mark_reference_scale(
    gmm_reg_covar: float = DEFAULT_GMM_REG_COVAR, **_fit_params: object
) -> float:
    """Mark-kernel width the reference adds in quadrature to each feature's spread.

    Parameters
    ----------
    gmm_reg_covar : float, optional
        The fit's covariance regularization, a variance in squared feature
        units.
    **_fit_params
        Other fit parameters, ignored.

    Returns
    -------
    scale : float
        ``sqrt(gmm_reg_covar)``.
    """
    return float(np.sqrt(gmm_reg_covar))


class _OccupancyThreshold(TypedDict, total=False):
    """Keys that encoding models stored by earlier versions lack."""

    log_occupancy_threshold: float


class ClusterlessGMMEncodingModel(ClusterlessEncodingModel, _OccupancyThreshold):
    """The encoding model ``fit_clusterless_gmm_encoding_model`` returns.

    Its keys are the encoding-model parameters of
    ``predict_clusterless_gmm_log_likelihood``, documented there. The
    component counts (``gmm_requested_components``,
    ``gmm_effective_components``) are fit diagnostics that predict ignores.
    Every fit stores ``log_occupancy_threshold``; a model stored without it
    decodes with no threshold, as it was fitted.
    """

    occupancy_model: GaussianMixtureModel
    interior_place_bin_centers: np.ndarray
    log_occupancy: jax.Array
    gpi_models: list[GaussianMixtureModel | None]
    joint_models: list[GaussianMixtureModel | None]
    summed_ground_process_intensity: np.ndarray
    spike_block_size: int
    bin_tile_size: int | None
    gmm_requested_components: dict[str, int]
    gmm_effective_components: dict[str, int | list[int]]


def fit_clusterless_gmm_encoding_model(
    position_time: ArrayLike,
    position: ArrayLike,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    environment: Environment,
    weights: ArrayLike | None = None,
    *,
    gmm_components_occupancy: int = 32,
    gmm_components_joint: int = 64,
    gmm_covariance_type_occupancy: CovType = "full",
    gmm_covariance_type_joint: CovType = "full",
    gmm_random_state: int | None = 0,
    gmm_reg_covar: float = DEFAULT_GMM_REG_COVAR,
    gmm_max_iter: int = 200,
    gmm_tol: float = 0.001,
    spike_block_size: int = 1000,
    bin_tile_size: int | None = None,
    disable_progress_bar: bool = False,
    encoding_time_range: ArrayLike | None = None,
    valid_position_intervals: ArrayLike | None = None,
    _encoding_support: EncodingSupport | None = None,
) -> ClusterlessGMMEncodingModel:
    """
    Fit the clusterless encoding model using GMMs.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
        Time of each position sample, in seconds.
    position : array_like, shape (n_time_position, n_position_dims)
        Position samples.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Encoding spike times per electrode.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_features)
        Encoding spike waveform features per electrode.
    environment : Environment
        The spatial environment (must be fitted).
    weights : array_like, shape (n_time_position,), optional
        Per-sample weights (e.g. posterior state probabilities during EM). None means
        uniform. Weights the occupancy and joint (position+mark) GMMs (via
        ``sample_weight``), and the mean firing rate. GPI is the joint marginal.
        Each spike's weight is the weight interpolated to its time. A spike
        sits at its interpolated position, except where its two bracketing
        samples differ in weight: there it sits at the mean of their positions
        weighted by its share of each sample's weight, so a spike next to an
        unweighted sample sits on its weighted sample.
    gmm_components_occupancy : int, default=32
        Number of mixture components for occupancy GMM.
    gmm_components_joint : int, default=64
        Number of mixture components for joint (position+mark) GMM.
    gmm_covariance_type_occupancy : {"full", "tied", "diag", "spherical"}, default="full"
        Covariance type for occupancy GMM. Options: "full", "tied", "diag", "spherical".
    gmm_covariance_type_joint : {"full", "tied", "diag", "spherical"}, default="full"
        Covariance type for joint GMM. Options: "full", "tied", "diag", "spherical".
    gmm_random_state : int | None, default=0
        Seed of every fit's k-means initialization. With None, k-means draws
        from NumPy's global generator and runs one electrode at a time, which
        is slower for large recordings.
    gmm_reg_covar : float, default=1.0
        Nonnegative covariance regularization used by the occupancy and joint
        GMMs, added to each covariance diagonal in squared feature units
        (cm^2 for positions, squared mark units for waveform features). It must
        exceed the float32 rounding of the covariances, about
        ``feature_magnitude**2 * 1e-7``: positions repeated during a pause 500 cm
        from the origin need more than about 0.02 cm^2. Scale it with the
        features if they are not in cm and microvolts.
    gmm_max_iter : int, default=200
        Maximum EM iterations for every fitted GMM.
    gmm_tol : float, default=1e-3
        Convergence tolerance for every fitted GMM.
    spike_block_size : int, default=1000
        Decode spikes scored per block at predict. Stored in the encoding model,
        which is how a detector's ``clusterless_algorithm_params`` reach
        ``predict_clusterless_gmm_log_likelihood``.
    bin_tile_size : int | None, default=None
        Position bins scored per tile at predict (None: all bins at once).
        Stored in the encoding model like ``spike_block_size``.
    disable_progress_bar : bool, default=False
        If True, disable progress bar.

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
    encoding_model : ClusterlessGMMEncodingModel
        Dictionary containing the fitted encoding model with keys:
        - algorithm ("clusterless_gmm")
        - environment
        - occupancy_model
        - interior_place_bin_centers
        - log_occupancy
        - log_occupancy_threshold
        - gpi_models (analytical position marginals of joint_models)
        - joint_models
        - mean_rates
        - summed_ground_process_intensity
        - disable_progress_bar
        - spike_block_size
        - bin_tile_size
        - gmm_requested_components
        - gmm_effective_components
        - mark_dimensions
        - rate_units ("Hz")
        - encoding_exposure_seconds (weighted encoding occupancy time, seconds)
    """
    spike_block_size, bin_tile_size = _validate_execution_settings(
        spike_block_size, bin_tile_size
    )
    spike_times = as_arrays(spike_times)
    spike_waveform_features = as_arrays(spike_waveform_features)
    weights_was_none = weights is None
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
    # The occupancy fit and spike placement both use it on the host.
    position = host_floating(position)
    # NOTE: Do NOT convert position_time to JAX! It causes float64→float32 precision loss
    # with large timestamp values (e.g., Unix timestamps), creating apparent duplicates.
    # Keep as numpy for interpolation (scipy.interpolate.interpn requires numpy anyway).
    position_time = np.asarray(position_time)

    # Weighted occupancy time in seconds: per-sample weight times the tracking
    # time each sample covers (its integrated interpolation exposure).
    weight_sum = float(exposure_weights.sum())
    warn_if_no_encoding_exposure(exposure_weights, "Clusterless GMM", clusterless=True)
    occupancy_sample_weight = _gmm_sample_weight(
        exposure_weights, weights_was_none=False
    )

    is_track_interior = environment.is_track_interior_flat_

    # Occupancy/GPI position: linear position on a track graph.
    pos_for_occ = host_floating(environment.decoding_position(position))

    # Count the rows the GMM will actually fit on, using the array it fits: its
    # zero-weight cutoff depends on that array's dtype, so counting every
    # positive weight here could reserve more components than there are rows.
    occupancy_n_samples = effective_sample_count(pos_for_occ, occupancy_sample_weight)
    if occupancy_n_samples < 1:
        msg = "clusterless GMM has no position samples to fit the occupancy density"
        raise ValidationError(
            msg,
            expected="at least one position sample in the encoding period",
            got=f"{occupancy_n_samples} effective position samples",
            hint="Provide position data covering the encoding period.",
        )
    effective_occupancy_components = min(gmm_components_occupancy, occupancy_n_samples)
    if effective_occupancy_components < gmm_components_occupancy:
        warnings.warn(
            "Clusterless GMM: reduced occupancy components from "
            f"{gmm_components_occupancy} to {effective_occupancy_components} "
            f"because only {occupancy_n_samples} effective position samples are "
            "available.",
            ParameterWarning,
            stacklevel=user_stacklevel(),
        )

    interior_place_bin_centers = environment.place_bin_centers_[is_track_interior]
    # Uploaded once: every density below is evaluated at the bin centers.
    device_bin_centers = jax.device_put(interior_place_bin_centers)

    # Fit occupancy GMM and precompute per-bin terms
    occupancy_model = _fit_gmm_density(
        X=pos_for_occ,
        weights=occupancy_sample_weight,
        n_components=effective_occupancy_components,
        random_state=gmm_random_state,
        covariance_type=gmm_covariance_type_occupancy,
        reg_covar=gmm_reg_covar,
        max_iter=gmm_max_iter,
        tol=gmm_tol,
    )
    log_occupancy = _gmm_logp(occupancy_model, device_bin_centers)
    log_occupancy_threshold = _log_occupancy_threshold(log_occupancy)
    place_log_occupancy = _place_log_occupancy(log_occupancy, log_occupancy_threshold)

    n_electrodes = len(spike_times)
    gpi_models: list[GaussianMixtureModel | None] = [None] * n_electrodes
    joint_models: list[GaussianMixtureModel | None] = [None] * n_electrodes
    mean_rates: list[float | jax.Array] = [0.0] * n_electrodes
    # The position marginal keeps the joint fit's components.
    effective_joint_components: list[int] = [0] * n_electrodes
    mark_dimensions: list[int] = []

    summed_ground_process_intensity = jnp.zeros_like(log_occupancy)

    # Place every electrode's encoding spikes before fitting any, so the fits
    # can share one padded size.
    joint_fits: list[_JointFit] = []
    for electrode, (elect_feats, elect_times) in enumerate(
        tqdm(
            zip(spike_waveform_features, spike_times, strict=True),
            desc="Encoding spike positions (GMM)",
            unit="electrode",
            total=n_electrodes,
            disable=disable_progress_bar,
        )
    ):
        validate_spike_feature_pair(elect_times, elect_feats, electrode)
        mark_dimensions.append(elect_feats.shape[1])
        # Clip to encoding window
        in_bounds = support.contains(elect_times)
        elect_times = elect_times[in_bounds]
        elect_feats = host_floating(elect_feats[in_bounds])
        # Each encoding spike, weighted by the posterior weight at its spike
        # time, sits at its interpolated position or, where its bracketing
        # samples differ in weight, at their share-weighted mean.
        enc_pos, elect_weights = place_encoding_spikes(
            position_time,
            position,
            elect_times,
            weights,
            environment,
            support,
        )

        # An electrode with no effective encoding spikes has no data to fit, so
        # its rate is zero. This covers two cases: the electrode had no spikes in
        # the encoding window, or every supplied weight for it is zero. Fitting a
        # GMM on zero (or fully de-weighted) spikes would both fail and, for the
        # de-weighted case, leak the excluded spatial pattern into decoding via
        # the joint density. Mark it zero-rate (mean rate 0, None GPI/joint
        # sentinels) and add no ground-process intensity (the rate is zero).
        # Predict explains each of its observed decode spikes by the background
        # alone -- the marked-point-process likelihood of a spike under a
        # zero-rate model -- rather than skipping the electrode (which would drop
        # that negative evidence), matching the KDE path. An electrode that has
        # spikes and no supplied weights still takes the normal unweighted fit
        # below.
        if not np.any(elect_weights > 0.0):
            warnings.warn(
                f"Clusterless GMM: electrode {electrode} has no effective encoding "
                "spikes (empty or zero total weight); it is treated as "
                "zero-rate -- its observed decode spikes are explained by the background rate "
                "rather than fit on the de-weighted spikes.",
                DataQualityWarning,
                stacklevel=user_stacklevel(),
            )
            continue

        # Weighted mean firing rate: weighted spike count / weighted occupancy time.
        mean_rates[electrode] = jnp.asarray(
            weighted_mean_rate(elect_weights, weight_sum)
        )

        # Cast before joining, so a float64 placement is not copied at float64.
        joint_samples = np.concatenate([host_floating(enc_pos), elect_feats], axis=1)
        elect_sample_weight = None if weights_was_none else elect_weights
        n_joint_spikes = effective_sample_count(joint_samples, elect_sample_weight)
        n_joint_components = min(gmm_components_joint, n_joint_spikes)
        effective_joint_components[electrode] = n_joint_components
        if n_joint_components < gmm_components_joint:
            warnings.warn(
                f"Clusterless GMM: electrode {electrode} has {n_joint_spikes} "
                "effective encoding spikes; reduced "
                f"joint components {gmm_components_joint}->{n_joint_components}.",
                ParameterWarning,
                stacklevel=user_stacklevel(),
            )
        joint_fits.append(
            _JointFit(
                electrode,
                joint_samples,
                elect_sample_weight,
                n_joint_spikes,
                n_joint_components,
                enc_pos.shape[1],
            )
        )

    # Zero-weight padding rows let weighted fits share a compiled EM.
    min_padded_samples = shared_sample_count(
        (joint_fit.n_spikes for joint_fit in joint_fits),
        max_rows=_ACCELERATOR_SHARED_FIT_MAX_ROWS,
    )

    # Fit per-electrode models; with a random state, the later electrodes'
    # k-means run meanwhile.
    with _initial_joint_labels(joint_fits, gmm_random_state) as initial_labels:
        for joint_fit, labels in zip(
            tqdm(
                joint_fits,
                desc="Encoding models (GMM)",
                unit="electrode",
                disable=disable_progress_bar,
            ),
            initial_labels,
            strict=True,
        ):
            electrode = joint_fit.electrode
            # Joint GMM over [position, waveform]
            joint_gmm = _fit_gmm_density(
                X=joint_fit.samples,
                weights=joint_fit.sample_weight,
                n_components=joint_fit.n_components,
                random_state=gmm_random_state,
                covariance_type=gmm_covariance_type_joint,
                reg_covar=gmm_reg_covar,
                max_iter=gmm_max_iter,
                tol=gmm_tol,
                min_padded_samples=min_padded_samples,
                initial_labels=labels,
            )
            joint_models[electrode] = joint_gmm
            gpi_gmm = _position_marginal(joint_gmm, joint_fit.n_position_dims)
            gpi_models[electrode] = gpi_gmm

            # Expected-counts term at bins: mean_rate * (gpi / occupancy), in log
            # space; zero at unresolved bins.
            summed_ground_process_intensity += _ground_process_intensity(
                mean_rates[electrode],
                _gmm_logp(gpi_gmm, device_bin_centers),
                place_log_occupancy,
            )

    return {
        "algorithm": "clusterless_gmm",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "occupancy_model": occupancy_model,
        "interior_place_bin_centers": interior_place_bin_centers,
        "log_occupancy": log_occupancy,
        "log_occupancy_threshold": log_occupancy_threshold,
        "gpi_models": gpi_models,
        "joint_models": joint_models,
        "mean_rates": np.asarray(jnp.asarray(mean_rates)),
        "summed_ground_process_intensity": np.asarray(summed_ground_process_intensity),
        "disable_progress_bar": disable_progress_bar,
        "spike_block_size": spike_block_size,
        "bin_tile_size": bin_tile_size,
        "gmm_requested_components": {
            "occupancy": gmm_components_occupancy,
            "gpi": gmm_components_joint,
            "joint": gmm_components_joint,
        },
        "gmm_effective_components": {
            "occupancy": effective_occupancy_components,
            "gpi": list(effective_joint_components),
            "joint": effective_joint_components,
        },
        "mark_dimensions": mark_dimensions,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
    }


# ---------------------------------------------------------------------
# Decoding (non-local + local) — GMM
# ---------------------------------------------------------------------


def _validate_decoding_electrodes(
    spike_times: Sequence[np.ndarray | jax.Array],
    spike_waveform_features: Sequence[np.ndarray | jax.Array],
    *,
    occupancy_model: GaussianMixtureModel,
    gpi_models: Sequence[GaussianMixtureModel | None],
    joint_models: Sequence[GaussianMixtureModel | None],
    mean_rates: np.ndarray,
    mark_reference: Sequence[MarkReference | None],
    mark_dimensions: Sequence[int] | None,
) -> None:
    """Check every electrode's decoding spikes against the fit, before any row.

    The per-electrode collections must have one entry per electrode, and
    each electrode's marks must pair with its spike times and have its
    encoding mark features, whether or not it spikes in the requested rows.

    Parameters
    ----------
    spike_times, spike_waveform_features, mean_rates, mark_reference
        As ``predict_clusterless_gmm_log_likelihood``.
    occupancy_model, gpi_models, joint_models
        As ``predict_clusterless_gmm_log_likelihood``.
    mark_dimensions : sequence of int or None
        Each electrode's encoding mark features. None, for a direct local
        call: each fitted joint GMM's features past the occupancy GMM's
        position features; a zero-rate electrode's marks are then not
        checked.

    Raises
    ------
    ValidationError
        If the collections' lengths differ, or an electrode's marks do not
        pair with its spike times or have other features than its encoding
        marks.
    """
    validate_population_lengths(
        "electrode",
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
        gpi_models=gpi_models,
        joint_models=joint_models,
        mean_rates=mean_rates,
        mark_dimensions=mark_dimensions,
        mark_reference=mark_reference,
    )
    if mark_dimensions is None:
        n_position_dims = _gmm_parameters(occupancy_model)[0].shape[1]
        widths: Sequence[int | None] = [
            None
            if model is None
            else _gmm_parameters(model)[0].shape[1] - n_position_dims
            for model in joint_models
        ]
    else:
        widths = mark_dimensions
    for electrode, (times, features, width) in enumerate(
        zip(spike_times, spike_waveform_features, widths, strict=True)
    ):
        validate_spike_feature_pair(times, features, electrode)
        if width is not None and np.shape(features)[1] != width:
            msg = f"waveform feature dimension changed for electrode {electrode}"
            raise ValidationError(
                msg,
                expected=f"{width} features per spike",
                got=f"{np.shape(features)[1]} features",
                hint="Use the same waveform feature representation at fit and predict.",
            )


@requires_time_edges
def predict_clusterless_gmm_log_likelihood(
    position_time: ArrayLike | None,
    position: ArrayLike | None,
    spike_times: Sequence[ArrayLike],
    spike_waveform_features: Sequence[ArrayLike],
    *,
    environment: Environment,
    occupancy_model: GaussianMixtureModel,
    interior_place_bin_centers: jax.Array,
    log_occupancy: jax.Array,
    gpi_models: list[GaussianMixtureModel | None],
    joint_models: list[GaussianMixtureModel | None],
    mean_rates: np.ndarray,
    summed_ground_process_intensity: np.ndarray,
    log_occupancy_threshold: float | None = None,
    is_local: bool = False,
    spike_block_size: int = 1000,
    bin_tile_size: int | None = None,
    disable_progress_bar: bool = False,
    row_slice: slice | None = None,
    time_edges: np.ndarray,
    algorithm: str | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    gmm_requested_components: dict[str, Any] | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    gmm_effective_components: dict[str, Any] | None = None,  # noqa: ARG001 -- fit diagnostic, unused
    mark_dimensions: list[int],
    mark_reference: list[MarkReference | None],
    environment_grid: dict[str, Any] | None = None,
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """
    Predict the (non-local or local) log likelihood using the fitted GMM model.

    Parameters
    ----------
    position_time : array_like or None, shape (n_time_position,)
        Time of each position sample for the decoding period (used only by the
        local path; accepted for signature parity when ``is_local`` is False).
        May be None when ``is_local`` is False.
    position : array_like or None, shape (n_time_position, n_position_dims)
        Position samples during the decoding period (used only by the local
        path; accepted for signature parity when ``is_local`` is False).
        May be None when ``is_local`` is False.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Decoding spike times per electrode.
    spike_waveform_features : sequence of array_like, each shape (n_spikes, n_features)
        Decoding spike waveform features per electrode.
    environment : Environment
        Fitted environment. Its grid must be the one the model was fit on
        (see ``environment_grid``). The local path uses its track graph, if
        any, to linearize the animal's position, and moves positions off the
        track to the nearest interior bin.
    occupancy_model : GaussianMixtureModel
        Occupancy density over position (1-D linearized position when the
        environment has a track graph and position is multi-dimensional).
    interior_place_bin_centers : jax.Array, shape (n_interior_bins, n_position_dims)
        Centers of the environment's interior place bins.
    log_occupancy : jax.Array, shape (n_interior_bins,)
        Log occupancy density at ``interior_place_bin_centers``.
    gpi_models : list of GaussianMixtureModel or None, length n_electrodes
        Position marginal of each electrode's joint GMM; None for a zero-rate
        electrode.
    joint_models : list of GaussianMixtureModel or None, length n_electrodes
        Joint (position, mark) GMM per electrode; None for a zero-rate electrode.
    mean_rates : np.ndarray, shape (n_electrodes,)
        Weighted mean firing rate per electrode, in Hz.
    summed_ground_process_intensity : np.ndarray, shape (n_interior_bins,)
        Sum over electrodes of ``rate * p_gpi(x) / p_occ(x)`` at the interior
        bins, in Hz (without the background rate); zero at unresolved bins.
    log_occupancy_threshold : float | None, optional
        Log occupancy density below which the occupancy mixture does not
        resolve a position: ``log(FIELD_RESOLUTION)`` (``log(1e-6)``) below
        the maximum of ``log_occupancy`` over the bin centers. The place
        intensity is zero there, so spikes at unresolved bins (non-local) or
        positions (local) are scored by their background alone. None, for an
        encoding model stored before fits recorded it, applies no threshold,
        so it decodes as it was fitted, including any overflow of the ratio to
        ``inf``.
    is_local : bool, default=False
        If True, compute local likelihood at the animal's position.
        Else compute non-local likelihood across interior bins.
    spike_block_size : int, default=1000
        Process spikes in blocks of this size to reduce peak memory.
        Reduces memory from O(n_spikes × n_bins) to O(spike_block_size × n_bins).
        A fitted encoding model supplies it and ``bin_tile_size`` (both are
        fit parameters).
    bin_tile_size : int | None, default=None
        If provided, tile computation over position bins in chunks of this size.
        Reduces memory from O(spike_block_size × n_bins) to O(spike_block_size × bin_tile_size).
        Useful for very large position grids (> 2000 bins).
    disable_progress_bar : bool, default=False
        Turn off the progress bar.
    row_slice : slice | None, optional
        Contiguous range of output rows to compute, by default None (all rows).
        ``time_edges`` always stay the FULL decoding edges: spikes are binned
        against them and only those owned by the requested rows are evaluated, so
        the result equals the full-time result sliced by ``row_slice`` while the
        spatial workspaces scale with the requested rows and selected spikes.
    time_edges : np.ndarray, shape (n_bins + 1,)
        Decoding bin edges.
    algorithm : str, optional
        The algorithm the fit recorded. Accepted so the encoding dictionary
        can be passed as keywords; unused.
    rate_units : str, default="Hz", keyword-only
        Rate units recorded by the encoding fit; anything other than ``"Hz"``
        raises ``ValidationError`` (refit legacy encoding models).
    encoding_exposure_seconds : float, optional, keyword-only
        Weighted encoding occupancy time in seconds, recorded by the fit.
        Accepted so the encoding dictionary can be passed as keywords; unused.
    gmm_requested_components, gmm_effective_components : dict, optional
        The fit's requested and fitted component counts, kept in the encoding
        model as diagnostics; unused.
    mark_dimensions : list[int], keyword-only
        Fitted waveform-feature count per electrode, taken from the encoding
        model. Predict rejects decode spikes whose feature dimension differs, so
        every electrode (including zero-rate ones) must have a recorded count.
    mark_reference : list of MarkReference or None, keyword-only
        Normalized reference mark density per electrode, from
        ``fit_mark_references`` (a detector passes its ``mark_reference_``).
        Each spike's intensity gains ``RATE_EPS_HZ * q(mark)`` and each
        electrode's expected count ``RATE_EPS_HZ``, so likelihood ratios between
        states do not depend on the waveform units. None for an electrode means
        no training marks; its background is the bare rate.
    environment_grid : dict | None, optional
        The fit's record of the environment's grid (see
        ``environment_grid_fingerprint``), by default None, which skips the
        check (a model fitted before the grid was recorded). Prediction raises
        if the environment has since been refit to another grid.
    _spike_time_order : SpikeTimeOrder | None, optional
        Internal ordering preparation that a detector prediction shares across
        observation states and chunks. Direct callers omit it; the spike-time
        ordering is then verified on this call.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode grid shared across a detector's states and
        chunks; direct callers omit it.

    Returns
    -------
    log_likelihood :
        If non-local: jax.Array, shape (n_rows, n_interior_bins)
        If local    : jax.Array, shape (n_rows, 1)
        ``n_rows`` is ``n_bins`` unless ``row_slice`` is given.
    """
    validate_encoding_contract(rate_units, environment, environment_grid)
    spike_block_size, bin_tile_size = _validate_execution_settings(
        spike_block_size, bin_tile_size
    )
    rows = prepare_decode_rows(time_edges, row_slice, _time_grid, _spike_time_order)
    spike_times = as_arrays(spike_times)
    spike_waveform_features = as_arrays(spike_waveform_features)

    # The position arrays are read only by compute_local_log_likelihood, which
    # keeps them on the host. Converting them to device arrays here would copy
    # the FULL-recording position on every call -- once per chunk under chunked
    # prediction -- for a non-local likelihood that never reads it. It checks
    # the electrodes itself.
    if is_local:
        position_time, position = require_position(
            position_time, position, "local clusterless GMM likelihood"
        )
        local = compute_local_log_likelihood(
            time_edges=rows.time_edges,
            position_time=position_time,
            position=position,
            spike_times=spike_times,
            spike_waveform_features=spike_waveform_features,
            environment=environment,
            occupancy_model=occupancy_model,
            gpi_models=gpi_models,
            joint_models=joint_models,
            mean_rates=mean_rates,
            log_occupancy_threshold=log_occupancy_threshold,
            mark_reference=mark_reference,
            mark_dimensions=mark_dimensions,
            disable_progress_bar=disable_progress_bar,
            row_slice=row_slice,
            _spike_time_order=rows.spike_time_order,
            _time_grid=rows.time_grid,
        )

        return (
            local
            + log_bin_duration_evidence(
                spike_times,
                rows.time_edges,
                row_slice,
                rows.spike_time_order,
                _time_grid=rows.time_grid,
            )[:, None]
        )

    _validate_decoding_electrodes(
        spike_times,
        spike_waveform_features,
        occupancy_model=occupancy_model,
        gpi_models=gpi_models,
        joint_models=joint_models,
        mean_rates=mean_rates,
        mark_reference=mark_reference,
        mark_dimensions=mark_dimensions,
    )
    n_bins = interior_place_bin_centers.shape[0]
    if log_occupancy_threshold is not None:
        log_occupancy = _place_log_occupancy(
            jnp.asarray(log_occupancy), log_occupancy_threshold
        )

    def add_electrode(
        log_likelihood: jax.Array,
        spikes: ElectrodeSpikes,
        model: tuple[GaussianMixtureModel | None, Any],
    ) -> jax.Array:
        joint_gmm, mean_rate = model
        # A None model marks a zero-rate electrode: it has no effective encoding
        # spikes, so no density was fit and each observed spike is explained by
        # the background alone, uniformly across position bins. This is *not*
        # the same as skipping the electrode: skipping would drop the negative
        # evidence an observed spike carries (e.g. against a state whose
        # encoding de-weighted this electrode).
        if joint_gmm is None:
            return add_background_only(log_likelihood, spikes)

        log_mean_rate = log_nonnegative(mean_rate)
        n_spikes = spikes.n_spikes
        assert bin_tile_size is not None  # only bin tiling scores one electrode

        # Bin tiling: accumulate per spike block and position tile directly.
        # Memory: O(spike_block_size × tile_size), with no full block×bins array.
        # Select FIRST, then convert: converting the whole array would
        # device-copy every decoding spike in the recording on every chunk call.
        elect_feats = as_floating(spikes.marks)
        log_background = jnp.asarray(spikes.log_background)
        for spike_start in range(0, n_spikes, spike_block_size):
            spike_end = min(spike_start + spike_block_size, n_spikes)
            block_feats = elect_feats[spike_start:spike_end]
            block_seg_ids = spikes.selection.bin_ind[spike_start:spike_end]
            block_size = block_feats.shape[0]
            for bin_start in range(0, n_bins, bin_tile_size):
                bin_end = min(bin_start + bin_tile_size, n_bins)
                n_tile = bin_end - bin_start

                # Build eval points for this tile
                tiled_bins_tile = jnp.tile(
                    interior_place_bin_centers[bin_start:bin_end], (block_size, 1)
                )
                repeated_feats_tile = jnp.repeat(block_feats, n_tile, axis=0)
                eval_points_tile = jnp.concatenate(
                    [tiled_bins_tile, repeated_feats_tile], axis=1
                )

                # GMM evaluation, dispatched per tile
                joint_logp_tile = _gmm_logp(joint_gmm, eval_points_tile).reshape(
                    block_size, n_tile
                )

                # Scatter this block directly into the tile columns. The
                # working arrays remain O(block_size × tile_size); the only
                # recording-length array is the returned likelihood itself.
                log_likelihood = _accumulate_log_likelihood_block(
                    log_likelihood,
                    joint_logp_tile,
                    block_seg_ids,
                    jnp.arange(bin_start, bin_end),
                    log_mean_rate,
                    log_occupancy[bin_start:bin_end],
                    log_background[spike_start:spike_end],
                )
        return log_likelihood

    # Start with the expected-counts (ground process) term, broadcast over
    # time, then add each electrode's spikes in log space.
    log_likelihood = -jnp.asarray(rows.durations())[:, None] * (
        summed_ground_process_intensity + background_rate(len(spike_times))
    )
    desc = "Position-Bin Likelihood (GMM, log-space)"
    if bin_tile_size is not None and bin_tile_size < n_bins:
        log_likelihood = add_electrode_spike_terms(
            log_likelihood,
            spike_times,
            spike_waveform_features,
            mark_reference,
            list(zip(joint_models, mean_rates, strict=True)),
            add_electrode,
            rows=rows,
            log_background_floor=LOG_RATE_EPS_HZ,
            desc=desc,
            disable_progress_bar=disable_progress_bar,
        )
    else:

        def add_fitted(
            log_likelihood: jax.Array,
            spikes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
            _electrode_spikes: list[ElectrodeSpikes],
            *,
            indices_are_sorted: bool,
        ) -> jax.Array:
            # Every fitted electrode's spikes, in blocks of one shape, are
            # scored by one compiled pass; a few block counts and block rows
            # let electrodes and chunks share it. Each spike is scored at
            # every bin, so a block holds at most spike_block_size spikes.
            joint, covariance_type = _stacked_gmms(joint_models)
            log_mean_rates = log_nonnegative(jnp.asarray(mean_rates))
            for blocks, _ in mixture_block_passes(
                spikes,
                log_likelihood.shape[0],
                mark_dimensions,
                spike_block_size,
                # The stacked joint GMMs' mark features, past the position's.
                width=joint.means.shape[-1] - interior_place_bin_centers.shape[1],
            ):
                log_likelihood = _add_gmm_intensities(
                    log_likelihood,
                    blocks,
                    interior_place_bin_centers,
                    joint,
                    log_mean_rates,
                    log_occupancy,
                    covariance_type=covariance_type,
                    indices_are_sorted=indices_are_sorted,
                )
            return log_likelihood

        log_likelihood = add_batched_electrode_spike_terms(
            log_likelihood,
            spike_times,
            spike_waveform_features,
            mark_reference,
            [model is not None for model in joint_models],
            add_fitted,
            rows=rows,
            log_background_floor=LOG_RATE_EPS_HZ,
            desc=desc,
            disable_progress_bar=disable_progress_bar,
        )

    return (
        log_likelihood
        + log_bin_duration_evidence(
            spike_times,
            rows.time_edges,
            row_slice,
            rows.spike_time_order,
            _time_grid=rows.time_grid,
        )[:, None]
    )


def compute_local_log_likelihood(
    time_edges: np.ndarray,
    position_time: jax.Array | np.ndarray,
    position: jax.Array | np.ndarray,
    spike_times: Sequence[np.ndarray | jax.Array],
    spike_waveform_features: Sequence[np.ndarray | jax.Array],
    environment: Environment,
    occupancy_model: GaussianMixtureModel,
    gpi_models: list[GaussianMixtureModel | None],
    joint_models: list[GaussianMixtureModel | None],
    mean_rates: np.ndarray,
    *,
    log_occupancy_threshold: float | None = None,
    disable_progress_bar: bool = False,
    row_slice: slice | None = None,
    mark_reference: list[MarkReference | None],
    mark_dimensions: Sequence[int] | None = None,
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """Local log-likelihood at the animal's interpolated position.

    Computes the likelihood of observing spikes at the animal's true position
    at each time bin, using the fitted GMM encoding model.

    Parameters
    ----------
    time_edges : np.ndarray, shape (n_bins + 1,)
        Decoding bin edges.
    position_time : np.ndarray or jax.Array, shape (n_time_position,)
        Timestamps for position samples.
    position : np.ndarray or jax.Array, shape (n_time_position, n_position_dims)
        Position samples during decoding period.
    spike_times : sequence of np.ndarray or jax.Array
        Spike times per electrode during decoding.
    spike_waveform_features : sequence of np.ndarray or jax.Array
        Spike waveform features per electrode during decoding.
    environment : Environment
        Fitted environment; its track graph, if any, linearizes the position.
    occupancy_model : GaussianMixtureModel
        Occupancy density over (possibly linearized) position.
    gpi_models : list of GaussianMixtureModel or None, length n_electrodes
        Position marginal of each electrode's joint GMM; None for a zero-rate
        electrode.
    joint_models : list of GaussianMixtureModel or None, length n_electrodes
        Joint (position, mark) GMM per electrode; None for a zero-rate electrode.
    mean_rates : np.ndarray, shape (n_electrodes,)
        Weighted mean firing rate per electrode, in Hz.
    log_occupancy_threshold : float | None, optional
        Log occupancy density below which a position is unresolved, so its
        place intensity is zero and its spikes score the background alone;
        None applies no threshold (see
        ``predict_clusterless_gmm_log_likelihood``).
    disable_progress_bar : bool, optional
        Turn off progress bar display, by default False.
    row_slice : slice | None, optional
        Contiguous range of output rows to compute, by default None (all rows).
        ``time_edges`` stay the FULL decoding edges (see
        ``predict_clusterless_gmm_log_likelihood``).
    mark_reference : list of MarkReference or None
        Reference mark density per electrode for the background intensity (see
        ``predict_clusterless_gmm_log_likelihood``).
    mark_dimensions : sequence of int, optional
        Each electrode's encoding mark features, the encoding model's
        ``mark_dimensions``. By default each fitted joint GMM's mark
        features; a zero-rate electrode's marks are then not checked.
    _spike_time_order : SpikeTimeOrder | None, optional
        Internal ordering preparation that a detector prediction shares across
        observation states and chunks. Direct callers omit it; the spike-time
        ordering is then verified on this call.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode grid shared across a detector's states and
        chunks; direct callers omit it.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, 1)
        Log likelihood at the animal's position for each requested time bin.
    """
    # NOTE: Keep position_time and position as numpy to avoid float64→float32
    # precision loss. Every consumer below is host-side (``get_position_at_time``
    # interpolates with scipy), so converting the recording-length position to a
    # device array would copy the whole recording on every chunk call for an
    # array this path never evaluates on device.
    position_time = np.asarray(position_time)
    position = np.asarray(position)
    position = position if position.ndim > 1 else position[:, None]
    _validate_decoding_electrodes(
        spike_times,
        spike_waveform_features,
        occupancy_model=occupancy_model,
        gpi_models=gpi_models,
        joint_models=joint_models,
        mean_rates=mean_rates,
        mark_reference=mark_reference,
        mark_dimensions=mark_dimensions,
    )
    # Stacked once; without a fitted electrode no spike reaches add_fitted.
    fitted_joint = (
        _stacked_gmms(joint_models)
        if any(model is not None for model in joint_models)
        else None
    )
    working_dtype = _local_working_dtype(
        position,
        spike_waveform_features,
        occupancy_model,
        None if fitted_joint is None else fitted_joint[0],
        mean_rates,
    )

    rows = prepare_decode_rows(time_edges, row_slice, _time_grid, _spike_time_order)
    n_rows = rows.stop - rows.start

    # Interpolate position at the requested rows' bin times (use bin centers)

    interp_pos = snap_off_track_positions(
        get_position_at_time(
            position_time,
            position,
            decode_bin_centers(rows.time_edges, rows.start, rows.stop),
            environment,
        ),
        environment,
    )  # (n_rows, pos_dims)

    # Log occupancy density at the animal's position, +inf where unresolved.
    threshold = -np.inf if log_occupancy_threshold is None else log_occupancy_threshold
    log_occ_at_pos = _place_log_occupancy(
        _gmm_logp(occupancy_model, interp_pos), threshold
    )  # (n_rows,)

    summed_expected_counts = jnp.zeros((n_rows,), dtype=working_dtype)
    for gpi_gmm, mean_rate in zip(gpi_models, mean_rates, strict=True):
        if gpi_gmm is not None:
            summed_expected_counts = _add_gmm_expected_counts(
                summed_expected_counts,
                _gmm_parameters(gpi_gmm),
                interp_pos,
                log_occ_at_pos,
                mean_rate,
                gpi_type=gpi_gmm.covariance_type,
            )

    def add_fitted(
        log_likelihood: jax.Array,
        spikes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
        electrode_spikes: list[ElectrodeSpikes],
        *,
        indices_are_sorted: bool,
    ) -> jax.Array:
        # Every fitted electrode's spikes, in blocks of one shape, are scored
        # by one compiled pass at the animal's position at each spike.
        assert fitted_joint is not None  # only fitted electrodes' spikes
        joint, joint_type = fitted_joint
        occupancy = _gmm_parameters(occupancy_model)
        for blocks, (block_positions,) in mixture_block_passes(
            [
                (electrode, marks, np.asarray(log_background, working_dtype), rows)
                for electrode, marks, log_background, rows in spikes
            ],
            n_rows,
            # Checked against the fit above.
            [np.shape(features)[1] for features in spike_waveform_features],
            LOCAL_SPIKE_BLOCK,
            # The stacked joint GMMs' mark features, past the position's.
            width=joint.means.shape[-1] - interp_pos.shape[1],
            per_spike=(
                [
                    np.asarray(
                        snap_off_track_positions(
                            get_position_at_time(
                                position_time,
                                position,
                                select_spike_rows(spikes.times, spikes.selection),
                                environment,
                            ),
                            environment,
                        ),
                        dtype=working_dtype,
                    )
                    for spikes in electrode_spikes
                ],
            ),
        ):
            log_likelihood = _add_gmm_spike_terms(
                log_likelihood,
                blocks,
                block_positions,
                joint,
                occupancy,
                jnp.asarray(threshold, dtype=working_dtype),
                jnp.asarray(mean_rates),
                joint_type=joint_type,
                occupancy_type=occupancy_model.covariance_type,
                indices_are_sorted=indices_are_sorted,
            )
        return log_likelihood

    # A zero-rate electrode (None model) has no effective encoding spikes: each
    # observed spike is explained by the background alone. It is not skipped --
    # an observed spike is negative evidence, not "no data".
    log_likelihood = add_batched_electrode_spike_terms(
        jnp.zeros((n_rows,), dtype=working_dtype),
        spike_times,
        spike_waveform_features,
        mark_reference,
        [model is not None for model in joint_models],
        add_fitted,
        rows=rows,
        log_background_floor=LOG_RATE_EPS_HZ,
        desc="Local Likelihood (GMM, log-space)",
        disable_progress_bar=disable_progress_bar,
    )

    log_likelihood = log_likelihood - jnp.asarray(rows.durations()) * (
        summed_expected_counts + background_rate(len(spike_times))
    )

    return log_likelihood[:, None]


def _electrode_models(
    encoding_model: dict[str, Any], electrode: int
) -> tuple[GaussianMixtureModel, GaussianMixtureModel, float, float]:
    """One electrode's joint and ground-process GMMs, mean rate and threshold."""
    joint = encoding_model["joint_models"][electrode]
    if joint is None:
        msg = f"electrode {electrode} has no fitted encoding spikes"
        raise ValueError(msg)
    threshold = encoding_model.get("log_occupancy_threshold")
    return (
        joint,
        encoding_model["gpi_models"][electrode],
        float(encoding_model["mean_rates"][electrode]),
        -np.inf if threshold is None else float(threshold),
    )


def electrode_log_occupancy(
    encoding_model: dict[str, Any], positions: ArrayLike
) -> np.ndarray:
    """Log occupancy density at positions for the place ratios, as the local likelihood.

    At the positions moved onto the track; ``+inf`` where the occupancy is
    below the fit's ``log_occupancy_threshold`` (``_place_log_occupancy``),
    where the intensity is zero.

    Parameters
    ----------
    encoding_model : dict
        A fitted clusterless GMM encoding model.
    positions : array_like, shape (n_positions, n_position_dims)
        Positions.

    Returns
    -------
    log_occupancy : np.ndarray, shape (n_positions,)
    """
    threshold = encoding_model.get("log_occupancy_threshold")
    points = snap_off_track_positions(
        np.asarray(positions), encoding_model["environment"]
    )
    return np.asarray(
        _place_log_occupancy(
            _gmm_logp(encoding_model["occupancy_model"], points),
            -np.inf if threshold is None else threshold,
        )
    )


def electrode_ground_intensity(
    encoding_model: dict[str, Any], electrode: int, positions: ArrayLike
) -> np.ndarray:
    """One electrode's expected spike rate at positions, as the local likelihood.

    ``mean_rate * p_gpi(x) / p_occupancy(x)`` (``_add_gmm_expected_counts``)
    at the positions moved onto the track, zero where the occupancy is
    unresolved; without the background rate.

    Parameters
    ----------
    encoding_model : dict
        A fitted clusterless GMM encoding model.
    electrode : int
        Electrode index.
    positions : array_like, shape (n_positions, n_position_dims)
        Positions.

    Returns
    -------
    ground_intensity : np.ndarray, shape (n_positions,)
        Hz.
    """
    _, gpi, mean_rate, _ = _electrode_models(encoding_model, electrode)
    points = snap_off_track_positions(
        np.asarray(positions), encoding_model["environment"]
    )
    log_occupancy = electrode_log_occupancy(encoding_model, positions)
    return np.asarray(
        _add_gmm_expected_counts(
            jnp.zeros(len(points), dtype=as_floating(points[:0]).dtype),
            _gmm_parameters(gpi),
            points,
            log_occupancy,
            mean_rate,
            gpi_type=gpi.covariance_type,
        )
    )


def electrode_spike_log_intensities(
    encoding_model: dict[str, Any],
    electrode: int,
    marks: ArrayLike,
    log_background: ArrayLike,
    positions: ArrayLike | None = None,
) -> np.ndarray:
    """Each spike's log marked intensity plus its background, as predict scores it.

    ``log(mean_rate * p_joint(x, m) / p_occupancy(x) + exp(log_background))``
    at each spike's position moved onto the track (the local likelihood's
    spike term, ``_add_gmm_spike_terms``) or at every interior bin (the
    non-local one, ``_add_gmm_intensities``); zero intensity
    where the occupancy is unresolved.

    Parameters
    ----------
    encoding_model : dict
        A fitted clusterless GMM encoding model.
    electrode : int
        Electrode index.
    marks : array_like, shape (n_spikes, n_features)
        Waveform features of the spikes.
    log_background : array_like, shape (n_spikes,)
        Log background intensity of each spike in Hz, ``-inf`` for none
        (predict uses ``background_log_intensity`` with ``LOG_RATE_EPS_HZ``).
    positions : array_like, shape (n_spikes, n_position_dims), optional
        Each spike's position for the local term. None for every interior
        bin.

    Returns
    -------
    log_intensity : np.ndarray, shape (n_spikes,) or (n_spikes, n_interior_bins)
        Hz.
    """
    joint, _, mean_rate, threshold = _electrode_models(encoding_model, electrode)
    marks = np.asarray(marks)
    log_background = np.asarray(log_background, dtype=float)
    n_spikes = len(marks)
    stacked, covariance_type = _stacked_gmms([joint])
    if positions is not None:
        points = np.asarray(
            snap_off_track_positions(
                np.asarray(positions), encoding_model["environment"]
            )
        )
        occupancy = encoding_model["occupancy_model"]
        dtype = _local_working_dtype(points, [marks], occupancy, stacked, [mean_rate])
        log_intensity = jnp.zeros((n_spikes,), dtype=dtype)
        for blocks, (block_positions,) in mixture_block_passes(
            [(0, marks, log_background.astype(dtype), own_rows(n_spikes, n_spikes))],
            n_spikes,
            [marks.shape[1]],
            LOCAL_SPIKE_BLOCK,
            per_spike=([points.astype(dtype, copy=False)],),
        ):
            log_intensity = _add_gmm_spike_terms(
                log_intensity,
                blocks,
                block_positions,
                stacked,
                _gmm_parameters(occupancy),
                jnp.asarray(threshold, dtype=dtype),
                jnp.asarray([mean_rate]),
                joint_type=covariance_type,
                occupancy_type=occupancy.covariance_type,
                indices_are_sorted=True,
            )
        return np.asarray(log_intensity)
    block_size = int(encoding_model.get("spike_block_size", 1000))
    log_occupancy = jnp.asarray(encoding_model["log_occupancy"])
    if encoding_model.get("log_occupancy_threshold") is not None:
        log_occupancy = _place_log_occupancy(log_occupancy, threshold)
    bin_centers = jnp.asarray(encoding_model["interior_place_bin_centers"])
    log_intensity = jnp.zeros((n_spikes, bin_centers.shape[0]))
    for blocks, _ in mixture_block_passes(
        [(0, marks, log_background, own_rows(n_spikes, n_spikes))],
        n_spikes,
        [marks.shape[1]],
        block_size,
    ):
        log_intensity = _add_gmm_intensities(
            log_intensity,
            blocks,
            bin_centers,
            stacked,
            log_nonnegative(jnp.asarray([mean_rate])),
            log_occupancy,
            covariance_type=covariance_type,
            indices_are_sorted=True,
        )
    return np.asarray(log_intensity)
