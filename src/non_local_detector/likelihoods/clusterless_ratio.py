"""Clusterless density-ratio likelihood.

Each electrode's joint mark intensity is learned as a ratio to a reference
measure. A classifier separates encoding spikes, ``(x, m)`` pairs, from
negatives that pair a position drawn from the exposure-weighted occupancy with
an independent mark drawn from the electrode's mark reference ``q(m)`` (the
same ``q`` the detector's background ``beta * q(m)`` uses; see
``mark_reference``). Its class-balanced logit is

    s(x, m) = a(m) . phi(x),

where ``phi`` is the sorted-spikes GLM's spatial spline basis (branch splines on
a track graph, a tensor spline otherwise), which includes a constant, and
``a`` is a mark encoder. At the optimum
``s = log lambda(x, m) - log q(m) - log(mean rate)``. The intensity is then
calibrated to a ground-rate map ``Lambda(x)`` (a Poisson GLM fit to all of the
electrode's spikes on the same basis):

    log lambda(x, m) = log q(m) + s(x, m) + log Lambda(x) - log Z(x),
    Z(x) = E_q[exp s(x, .)],

so the expected count is exactly ``integral lambda(x, m) dm = Lambda(x)``
whatever the classifier learned. ``Z`` is estimated by importance sampling
from a fixed bank of reference marks drawn half from ``q`` and half from a
kernel estimate around the encoding marks, and is cached at the interior bins.

The encoder starts with a layer of Gaussian radial basis functions of the mark,
whose centres and widths are learned. Far from every centre its output tends to
an offset on the constant basis function, so the score is bounded (``exp s``
stays integrable against ``q``'s Student-t tails, where a score linear in ``m``
would make ``Z`` infinite) and spatially flat for marks unlike any encoding
spike, instead of extrapolating a learned place field to them. Half of each
batch of negatives draws its marks from a widened reference, importance-weighted
back to ``q``, so the classifier also sees ``q``'s tails.

Training uses optax, an optional dependency: install
``non_local_detector[neural]``.

Limitations:

- ``Z(x)`` is a Monte Carlo estimate; the fit records its effective sample size
  and its change between bank sizes.
- Off a track graph the spatial basis is a patsy spline, which cannot be
  pickled, as for ``sorted_spikes_glm``.
- ``model_checking.clusterless`` does not support it.
"""

from __future__ import annotations

import inspect
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln  # type: ignore[import-untyped]
from tqdm.autonotebook import tqdm  # type: ignore[import-untyped]

from non_local_detector.encoding_time import (
    prepare_encoding_support,
    warn_if_no_encoding_exposure,
)
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_mark_glm import (
    MarkMixture,
    fit_mark_mixture,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    _pad_rows,
    _padded_spike_count,
    _SpikeTimeOrder,
    decode_bin_centers,
    deterministic_row_add,
    deterministic_row_sum,
    environment_grid_fingerprint,
    get_position_at_time,
    interpolate_weights_at_spike_times,
    log_bin_duration_evidence,
    resolve_row_slice,
    select_decode_marks,
    select_spike_rows,
    select_spikes_in_rows,
    snap_off_track_positions,
    spike_row_ids,
    sum_spikes_into_rows,
    validate_encoding_contract,
    validate_finite,
    validate_population_lengths,
    validate_spike_feature_pair,
    weighted_mean_rate,
)
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_log_intensity,
    background_rate,
    fit_mark_reference,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    DesignInfo,
    SelectedColumnsDesign,
    TrackGraphBasis,
    _fit_rate_maps,
    _glm_rates,
    make_spline_predict_matrix,
)
from non_local_detector.time_edges import (
    _DecodeTimeGrid,
    _resolve_time_grid,
    requires_time_edges,
)

# Occupancy positions drawn, by exposure, for the classifier's negatives.
_OCCUPANCY_POOL = 200_000
# Occupancy positions averaging each mark's score over position, for
# ``negative_marks="spikes"``.
_OCCUPANCY_AVERAGE_POSITIONS = 1024
NEGATIVE_MARKS = ("reference", "spikes")
# Encoding marks the reference bank's kernel proposal is centred on.
_PROPOSAL_CENTERS = 2048
# Spike rows per block when scoring positions against the reference bank.
_BANK_BLOCK = 512
# Marks encoded per block outside the jitted predict kernel; the RBF layer's
# workspace is (rows, n_centers, n_features).
_ENCODE_BLOCK = 2048
# Bank marks per block when evaluating the kernel proposal's density; the
# workspace is (rows, _PROPOSAL_CENTERS, n_features) float64.
_PROPOSAL_BLOCK = 64
# Half of each negative batch draws its marks from the reference widened by this
# factor, importance-weighted back to the reference, so the classifier sees the
# reference's tails, where a bounded score would otherwise stay at whatever value
# it extrapolates to.
_TAIL_WIDTH = 3.0


def _require_optax():
    """Import optax or explain how to install it."""
    try:
        import optax
    except ImportError as error:
        raise ImportError(
            "clusterless_ratio trains its classifier with optax, which is not "
            "installed. Install it with `pip install non_local_detector[neural]`."
        ) from error
    return optax


def mark_reference_scale(
    mark_kernel_scale: float = 1.0, **_fit_params: object
) -> float:
    """Mark-kernel width the reference adds in quadrature to each feature's spread.

    Parameters
    ----------
    mark_kernel_scale : float, optional
        In waveform units, by default 1.0. The ratio model has no mark kernel;
        this only keeps a feature without training variance from a zero scale.
    **_fit_params
        Other fit parameters, ignored.

    Returns
    -------
    scale : float
    """
    return float(mark_kernel_scale)


# --- mark encoder -----------------------------------------------------------


def _init_encoder(key, centers: np.ndarray, n_basis: int, hidden_units: tuple) -> dict:
    """Encoder parameters: RBF layer, bias-free tanh layers and output.

    Parameters
    ----------
    key : jax.Array
    centers : np.ndarray, shape (n_centers, n_features)
        Initial RBF centres (encoding marks in the reference's units).
    n_basis : int
        Spatial basis functions.
    hidden_units : tuple of int

    Returns
    -------
    params : dict
        ``centers``, ``log_widths`` (n_centers, n_features), ``hidden``
        (list of weight matrices), ``output`` (n_last, n_basis) and ``offset``
        (scalar, on the constant basis function).
    """
    n_centers, n_features = centers.shape
    spread = np.maximum(np.std(centers, axis=0), 1e-2)
    # Silverman-like widths for the centres' count, doubled to start smooth.
    widths = (
        2.0
        * spread
        * (4.0 / ((n_features + 2) * n_centers)) ** (1.0 / (n_features + 4))
    )
    sizes = [n_centers, *hidden_units]
    keys = jax.random.split(key, len(sizes))
    hidden = [
        jax.random.normal(layer_key, (n_in, n_out)) / np.sqrt(n_in)
        for layer_key, n_in, n_out in zip(keys[:-1], sizes[:-1], sizes[1:], strict=True)
    ]
    return {
        "centers": jnp.asarray(centers, dtype=jnp.float32),
        "log_widths": jnp.asarray(
            np.log(np.tile(widths, (n_centers, 1))), dtype=jnp.float32
        ),
        "hidden": hidden,
        "output": 0.1
        * jax.random.normal(keys[-1], (sizes[-1], n_basis))
        / np.sqrt(sizes[-1]),
        "offset": jnp.zeros(()),
    }


def _rbf_features(params: dict, z: jnp.ndarray) -> jnp.ndarray:
    """Gaussian RBF activations, shape (n_marks, n_centers), in [0, 1]."""
    scaled = (z[:, None, :] - params["centers"][None]) / jnp.exp(params["log_widths"])[
        None
    ]
    return jnp.exp(-0.5 * jnp.sum(scaled**2, axis=2))


def _encode(params: dict, z: jnp.ndarray) -> jnp.ndarray:
    """Mark encoder ``a(m)``, shape (n_marks, n_basis).

    Gaussian RBF features, then bias-free tanh layers and a bias-free output,
    plus an offset on the constant basis function. Far from every centre the
    RBF features vanish, so ``a(m)`` tends to ``(offset, 0, ..., 0)``: the score
    becomes spatially flat instead of extrapolating a learned spatial pattern
    to marks no spike has, and it stays bounded, so ``exp s`` is integrable
    against the reference's Student-t tails.
    """
    hidden = _rbf_features(params, z)
    for weight in params["hidden"]:
        hidden = jnp.tanh(hidden @ weight)
    codes = hidden @ params["output"]
    return codes.at[:, 0].add(params["offset"])


def _encode_blocked(params: dict, z) -> jnp.ndarray:
    """``_encode`` over row blocks of ``_ENCODE_BLOCK``, for unjitted callers."""
    z = jnp.asarray(z, dtype=jnp.float32)
    if z.shape[0] <= _ENCODE_BLOCK:
        return _encode(params, z)
    return jnp.concatenate(
        [
            _encode(params, z[start : start + _ENCODE_BLOCK])
            for start in range(0, z.shape[0], _ENCODE_BLOCK)
        ]
    )


def _standardize(reference: MarkReference, marks: np.ndarray) -> np.ndarray:
    """Marks in the reference's units, ``(m - location) / scale``, in float64."""
    return (np.asarray(marks, dtype=np.float64) - reference.location) / reference.scale


def _log_standard_t(z: np.ndarray, nu: float) -> np.ndarray:
    """Log density of the standard Student-t product at ``z``, shape (n,)."""
    log_normalizer = (
        gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi)
    )
    return z.shape[1] * log_normalizer - 0.5 * (nu + 1.0) * np.sum(
        np.log1p(z * z / nu), axis=1
    )


# --- training ---------------------------------------------------------------


def _l2(params: dict) -> jnp.ndarray:
    """Squared weights of the hidden and output encoder."""
    return sum(jnp.sum(weight**2) for weight in params["hidden"]) + jnp.sum(
        params["output"] ** 2
    )


def _balanced_loss(
    encoder, phi_positive, z_positive, phi_negative, z_negative, negative_weights, l2
):
    """Class-balanced logistic loss plus an L2 penalty on the weights.

    ``negative_weights`` are importance weights to the reference with mean one.
    """
    s_positive = jnp.sum(_encode(encoder, z_positive) * phi_positive, axis=1)
    s_negative = jnp.sum(_encode(encoder, z_negative) * phi_negative, axis=1)
    return (
        jnp.mean(jax.nn.softplus(-s_positive))
        + jnp.mean(negative_weights * jax.nn.softplus(s_negative))
        + l2 * _l2(encoder)
    )


def _validation_loss(encoder, validation):
    return _balanced_loss(encoder, *validation, 0.0)


def _log_standard_t_jax(z, nu):
    """``_log_standard_t`` in JAX."""
    log_normalizer = (
        jax.scipy.special.gammaln(0.5 * (nu + 1.0))
        - jax.scipy.special.gammaln(0.5 * nu)
        - 0.5 * jnp.log(nu * jnp.pi)
    )
    return z.shape[1] * log_normalizer - 0.5 * (nu + 1.0) * jnp.sum(
        jnp.log1p(z * z / nu), axis=1
    )


def _defensive_negative_marks(key, nu, shape):
    """Reference marks from ``g = (q + q_wide) / 2`` and weights ``q / g``.

    ``q_wide`` is the reference widened by ``_TAIL_WIDTH``. The weights are at
    most 2 in any dimension, so every draw stays informative, and their mean
    under ``g`` is one.
    """
    narrow_key, wide_key, pick_key = jax.random.split(key, 3)
    narrow = jax.random.t(narrow_key, nu, shape)
    wide = _TAIL_WIDTH * jax.random.t(wide_key, nu, shape)
    is_wide = jax.random.bernoulli(pick_key, 0.5, shape[:1])
    z = jnp.where(is_wide[:, None], wide, narrow)
    log_q = _log_standard_t_jax(z, nu)
    log_wide = _log_standard_t_jax(z / _TAIL_WIDTH, nu) - shape[1] * jnp.log(
        _TAIL_WIDTH
    )
    log_proposal = jnp.logaddexp(log_q, log_wide) - jnp.log(2.0)
    return z, jnp.exp(log_q - log_proposal)


def _train_classifier(
    key,
    hidden_units: tuple,
    positive_phi: np.ndarray,
    positive_z: np.ndarray,
    positive_weights: np.ndarray,
    pool_phi: np.ndarray,
    nu: float,
    validation: tuple | None,
    *,
    negatives_from_spikes: bool,
    n_centers: int,
    min_steps_per_epoch: int,
    l2_penalty: float,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
) -> tuple[dict, float, dict]:
    """Fit the encoder by minibatch Adam with early stopping on validation loss.

    Each step draws a minibatch of positives in proportion to their weights and
    as many negatives: occupancy positions from the pool, each paired with an
    independent mark. With ``negatives_from_spikes`` the mark is another
    encoding spike's, drawn by weight; otherwise it is a fresh reference mark
    (standard Student-t in the reference's units, see
    ``_defensive_negative_marks``).

    Returns
    -------
    encoder : dict
        The encoder with the lowest validation loss (the last one without
        validation data).
    validation_loss : float
        Its validation loss, or NaN without validation data.
    schedule : dict
        ``epochs`` run, ``best_epoch`` and ``steps_per_epoch``.
    """
    optax = _require_optax()
    positive_phi = jnp.asarray(positive_phi)
    positive_z = jnp.asarray(positive_z)
    pool_phi = jnp.asarray(pool_phi)
    log_probability = jnp.log(jnp.asarray(positive_weights / positive_weights.sum()))
    n_positive, n_features = positive_z.shape
    batch_size = int(min(batch_size, n_positive))
    steps_per_epoch = max(min_steps_per_epoch, -(-n_positive // batch_size))
    key, init_key, center_key = jax.random.split(key, 3)
    center_rows = jax.random.categorical(
        center_key, log_probability, shape=(min(n_centers, n_positive),)
    )
    encoder = _init_encoder(
        init_key,
        np.asarray(positive_z[center_rows]),
        positive_phi.shape[1],
        hidden_units,
    )
    optimizer = optax.adam(learning_rate)
    state = optimizer.init(encoder)

    @jax.jit
    def epoch(encoder, state, key, positive_phi, positive_z, log_probability, pool_phi):
        # The data are arguments, not closed-over constants of the compiled graph.
        def step(carry, key):
            encoder, state = carry
            positive_key, pool_key, mark_key = jax.random.split(key, 3)
            rows = jax.random.categorical(
                positive_key, log_probability, shape=(batch_size,)
            )
            pool_rows = jax.random.randint(
                pool_key, (batch_size,), 0, pool_phi.shape[0]
            )
            if negatives_from_spikes:
                z_negative = positive_z[
                    jax.random.categorical(
                        mark_key, log_probability, shape=(batch_size,)
                    )
                ]
                negative_weights = jnp.ones((batch_size,), positive_z.dtype)
            else:
                z_negative, negative_weights = _defensive_negative_marks(
                    mark_key, nu, (batch_size, n_features)
                )
            loss, gradient = jax.value_and_grad(_balanced_loss)(
                encoder,
                positive_phi[rows],
                positive_z[rows],
                pool_phi[pool_rows],
                z_negative,
                negative_weights,
                l2_penalty,
            )
            updates, state = optimizer.update(gradient, state, encoder)
            return (optax.apply_updates(encoder, updates), state), loss

        (encoder, state), _ = jax.lax.scan(
            step, (encoder, state), jax.random.split(key, steps_per_epoch)
        )
        return encoder, state

    validate = jax.jit(_validation_loss)
    best_layers, best_loss, since_best, best_epoch = encoder, np.inf, 0, 0
    for epoch_number in range(1, max_epochs + 1):
        key, epoch_key = jax.random.split(key)
        encoder, state = epoch(
            encoder,
            state,
            epoch_key,
            positive_phi,
            positive_z,
            log_probability,
            pool_phi,
        )
        if validation is None:
            best_layers, best_epoch = encoder, epoch_number
            continue
        loss = float(validate(encoder, validation))
        if loss < best_loss:
            best_layers, best_loss, since_best, best_epoch = (
                encoder,
                loss,
                0,
                epoch_number,
            )
        else:
            since_best += 1
            if since_best >= patience:
                break
    schedule = {
        "epochs": epoch_number,
        "best_epoch": best_epoch,
        "steps_per_epoch": steps_per_epoch,
    }
    return (
        best_layers,
        (float(best_loss) if validation is not None else np.nan),
        schedule,
    )


# --- reference bank -----------------------------------------------------------


def _reference_bank(
    rng: np.random.Generator,
    positive_z: np.ndarray,
    positive_weights: np.ndarray,
    nu: float,
    bank_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference marks and log importance weights for ``E_q[f] ~ sum w f``.

    Half the bank is drawn from ``q`` and half from a Gaussian kernel estimate
    around encoding marks, interleaved, so every prefix is a sample from the
    same proposal ``g = (q + kde) / 2``. Weights are ``q / g / bank_size``.

    Returns
    -------
    bank_z : np.ndarray, shape (bank_size, n_features)
        Marks in the reference's units.
    log_weights : np.ndarray, shape (bank_size,)
    """
    n_features = positive_z.shape[1]
    probability = positive_weights / positive_weights.sum()
    centers = positive_z[
        rng.choice(
            len(positive_z), size=min(_PROPOSAL_CENTERS, len(positive_z)), p=probability
        )
    ]
    # Silverman's rule per feature; floored so coincident marks keep a width.
    spread = np.maximum(np.std(centers, axis=0), 1e-3)
    bandwidth = spread * (4.0 / ((n_features + 2) * len(centers))) ** (
        1.0 / (n_features + 4)
    )
    from_q = rng.standard_t(nu, size=(bank_size - bank_size // 2, n_features))
    from_kernel = centers[rng.integers(len(centers), size=bank_size // 2)] + (
        bandwidth * rng.standard_normal((bank_size // 2, n_features))
    )
    bank_z = np.empty((bank_size, n_features))
    bank_z[0::2] = from_q
    bank_z[1::2] = from_kernel
    log_q = _log_standard_t(bank_z, nu)
    # log kde(z): mean over centers of the product Gaussian kernel.
    log_kernel_normalizer = -np.sum(np.log(bandwidth)) - 0.5 * n_features * np.log(
        2.0 * np.pi
    )
    log_kde = np.empty(bank_size)
    for start in range(0, bank_size, _PROPOSAL_BLOCK):
        block = bank_z[start : start + _PROPOSAL_BLOCK]
        squared = np.sum(
            ((block[:, None, :] - centers[None, :, :]) / bandwidth) ** 2, axis=2
        )
        log_kde[start : start + _PROPOSAL_BLOCK] = (
            np.logaddexp.reduce(-0.5 * squared, axis=1)
            - np.log(len(centers))
            + log_kernel_normalizer
        )
    log_proposal = np.logaddexp(log_q, log_kde) - np.log(2.0)
    return bank_z, log_q - log_proposal - np.log(bank_size)


@jax.jit
def _log_reference_integral(bank_codes, log_weights, phi):
    """``log Z(x) = log sum_b w_b exp(a(m_b) . phi(x))``, shape (n_positions,)."""
    return jax.scipy.special.logsumexp(
        bank_codes @ phi.T + log_weights[:, None], axis=0
    )


def _log_reference_integral_blocked(bank_codes, log_weights, phi) -> jnp.ndarray:
    """``_log_reference_integral`` over position blocks of bounded size."""
    phi = jnp.asarray(phi)
    if phi.shape[0] == 0:
        return jnp.zeros((0,))
    return jnp.concatenate(
        [
            _log_reference_integral(
                bank_codes, log_weights, phi[start : start + _BANK_BLOCK]
            )
            for start in range(0, phi.shape[0], _BANK_BLOCK)
        ]
    )


def _effective_sample_size(bank_codes, log_weights, phi) -> np.ndarray:
    """Importance-sampling ESS of ``Z(x)`` at each position, shape (n_positions,)."""
    log_terms = np.asarray(bank_codes @ jnp.asarray(phi).T + log_weights[:, None])
    return np.exp(
        2.0 * np.logaddexp.reduce(log_terms, axis=0)
        - np.logaddexp.reduce(2.0 * log_terms, axis=0)
    )


def _mixture_log_density(mixture: MarkMixture, marks: np.ndarray) -> np.ndarray:
    """``log sum_k w_k N(m; mu_k, Sigma_k)``, shape (n_marks,), in float64."""
    log_joint = mixture.log_component_density(marks) + np.log(mixture.weights)[None]
    return np.logaddexp.reduce(log_joint, axis=1)


def _sample_mixture(
    rng: np.random.Generator, mixture: MarkMixture, n_samples: int
) -> np.ndarray:
    """Draws from a mark mixture, shape (n_samples, n_features)."""
    component = rng.choice(mixture.n_components, size=n_samples, p=mixture.weights)
    standard = rng.standard_normal((n_samples, mixture.means.shape[1]))
    # (m - mu) @ L is standard normal, so m = mu + eps @ inv(L).
    inverse_factors = np.linalg.inv(mixture.precisions_cholesky)
    return mixture.means[component] + np.einsum(
        "nd,nde->ne", standard, inverse_factors[component]
    )


def _log_occupancy_average(codes: jnp.ndarray, occupancy_phi: jnp.ndarray):
    """``log E_occ[exp a(m) . phi(x)]``, shape (n_marks,), over fixed positions."""
    return jax.scipy.special.logsumexp(codes @ occupancy_phi.T, axis=1) - jnp.log(
        occupancy_phi.shape[0]
    )


def _log_base_density(reference, mixture, occupancy_phi, marks, codes):
    """The mark factor of ``log lambda`` besides the score, shape (n_marks,).

    ``log q(m)`` for reference negatives; ``log p(m) - log E_occ[exp s(., m)]``
    for spike negatives, with ``p`` the mark mixture.
    """
    if mixture is None:
        return jnp.asarray(reference.log_density(marks), dtype=codes.dtype)
    return jnp.asarray(
        _mixture_log_density(mixture, marks), dtype=codes.dtype
    ) - _log_occupancy_average(codes, occupancy_phi)


# --- fit -----------------------------------------------------------------------


def _score_basis(design: np.ndarray, spatially_flat: bool) -> np.ndarray:
    """The classifier's spatial features: the design, or its intercept alone."""
    return design[:, :1] if spatially_flat else design


def _validation_mask(times: np.ndarray, start: float, block_seconds: float, every: int):
    """Every ``every``-th block of ``block_seconds`` (the last of each group)."""
    block = np.floor((np.asarray(times) - start) / block_seconds).astype(int)
    return block % every == every - 1


def fit_clusterless_ratio_encoding_model(
    position_time: np.ndarray,
    position: np.ndarray,
    spike_times: list[np.ndarray],
    spike_waveform_features: list[np.ndarray],
    environment: Environment,
    weights: np.ndarray | None = None,
    *,
    mark_reference: list[MarkReference | None] | None = None,
    negative_marks: str = "reference",
    mark_density_components: int = 32,
    n_mark_centers: int = 128,
    encoder_hidden_units: tuple | list = (64,),
    spatially_flat: bool = False,
    l2_penalty: float = 1e-4,
    learning_rate: float = 3e-3,
    batch_size: int = 4096,
    max_epochs: int = 100,
    min_steps_per_epoch: int = 25,
    patience: int = 5,
    validation_block_seconds: float = 30.0,
    validation_every: int = 10,
    reference_bank_size: int = 8192,
    mark_kernel_scale: float = 1.0,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    random_state: int = 0,
    spike_block_size: int = 1000,
    disable_progress_bar: bool = False,
    encoding_time_range: np.ndarray | None = None,
    valid_position_intervals: np.ndarray | None = None,
    waveform_std: object = None,
    position_std: object = None,
    block_size: object = None,
    _encoding_support: object = None,
    **kwargs: object,
) -> dict:
    """Fit the clusterless density-ratio encoding model.

    Parameters
    ----------
    position_time : np.ndarray, shape (n_time_position,)
        Tracking timestamps in seconds.
    position : np.ndarray, shape (n_time_position, n_position_dims)
        Animal position at each tracking sample.
    spike_times : list of np.ndarray, each shape (n_spikes,)
        Encoding spike times per electrode.
    spike_waveform_features : list of np.ndarray, each shape (n_spikes, n_features)
        Encoding spike marks per electrode.
    environment : Environment
        The fitted spatial environment.
    weights : np.ndarray, shape (n_time_position,), optional
        Per-sample weights (e.g. posterior state probabilities during EM), by
        default None (uniform). They weight the exposure, the ground-rate map
        and each encoding spike, by the weight interpolated at its time.
    mark_reference : list of MarkReference or None, optional
        The reference ``q(m)`` per electrode. A detector passes its
        ``mark_reference_`` so the classifier's negatives, the intensity and the
        background share one measure. By default None: fit from this fit's
        weighted encoding marks with ``mark_kernel_scale``, as the detector
        does from its training spikes.
    negative_marks : {"reference", "spikes"}, optional
        Where the negatives' marks come from, by default ``"reference"``.

        - ``"reference"``: the mark reference ``q``. The classifier learns
          ``log lambda(x, m) - log q(m)``, and ``lambda = q exp(s) Lambda / Z``.
        - ``"spikes"``: other encoding spikes' marks, independent of position.
          The classifier learns only the spatial modulation
          ``log lambda(x, m) - log lambda_bar(m)``, and
          ``lambda = p(m) exp(s) / E_occ[exp s(., m)] * Lambda(x) / W(x)``,
          with ``p`` a mark mixture (``mark_density_components``, as in
          ``clusterless_mark_glm``) and ``W`` estimated from the mixture's
          draws. With many mark dimensions the reference is far from the marks,
          the classifier then separates them by mark alone, and ``Z`` is
          dominated by a tiny region; spike negatives avoid both.
    mark_density_components : int, optional
        Upper bound on the mark mixture's components for
        ``negative_marks="spikes"``, by default 32.
    n_mark_centers : int, optional
        Gaussian RBF centres of the mark encoder, initialized at encoding marks
        and then learned with their widths, by default 128.
    encoder_hidden_units : tuple of int, or list of tuples, optional
        Widths of the bias-free tanh layers after the RBF layer, by default
        ``(64,)``; ``()`` makes the score linear in the RBF features. A list
        gives candidates, and each electrode keeps the one with the lowest
        validation loss.
    spatially_flat : bool, optional
        Remove all spatial structure: the score uses only the constant basis
        function and the ground rate is the mean rate. The flat reference of
        the information metric. By default False.
    l2_penalty : float, optional
        Penalty on the encoder's squared weights, by default 1e-4.
    learning_rate : float, optional
        Adam step size, by default 3e-3.
    batch_size : int, optional
        Positives (and as many negatives) per step, by default 4096.
    max_epochs : int, optional
        At most this many passes over the positives, by default 100.
    min_steps_per_epoch : int, optional
        An epoch is a pass over the positives but at least this many steps, so
        early stopping does not judge a few steps' noise, by default 25.
    patience : int, optional
        Stop after this many epochs without a lower validation loss, by
        default 5.
    validation_block_seconds, validation_every : float, int, optional
        Training time is cut into blocks of ``validation_block_seconds`` (30 by
        default); every ``validation_every``-th block (10 by default) is held
        out of training to choose the epoch and encoder.
    reference_bank_size : int, optional
        Reference marks estimating ``Z(x)``, by default 8192.
    mark_kernel_scale : float, optional
        Added in quadrature to each feature's spread when fitting the
        reference here (see ``mark_reference_scale``), by default 1.0.
    emission_knot_spacing : float, optional
        Spline knot spacing in position units, by default ``sqrt(12.5) * 2``.
    log_rate_prior_std : float, optional
        Prior SD of the ground-rate map's log-rate deviation, by default
        ``GLM_LOG_RATE_PRIOR_STD``.
    random_state : int, optional
        Seed of the initialization, minibatches, negatives and reference bank,
        by default 0.
    spike_block_size : int, optional
        Decode spikes scored per block at predict, by default 1000.
    disable_progress_bar : bool, optional
        Hide the per-electrode progress bar, by default False.
    encoding_time_range, valid_position_intervals : optional
        Encoding support, as for the other clusterless fits.
    waveform_std, position_std, block_size : optional
        Ignored; a detector's default KDE parameters.
    _encoding_support : EncodingSupport, optional
        Internal: the detector's precomputed encoding support.
    **kwargs
        Any other name raises a ``ValidationError``.

    Returns
    -------
    encoding_model : dict
        Keys ``environment``, ``environment_grid``, ``emission_design_info``,
        ``spatially_flat``, ``negative_marks``, ``mark_densities`` (mark
        mixtures for spike negatives, else None), ``occupancy_phi`` (the
        occupancy positions' basis for spike negatives, else None),
        ``encoders``, ``mark_references``, ``bank_codes``,
        ``bank_log_weights``, ``ground_rate_coefficients``,
        ``log_ground_rate_maps``, ``log_correction_maps`` (per electrode; None
        for a zero-rate electrode), ``summed_ground_process_intensity`` (Hz at
        the interior bins), ``mean_rates``, ``mark_dimensions``,
        ``diagnostics``, ``spike_block_size``, ``disable_progress_bar``,
        ``rate_units`` and ``encoding_exposure_seconds``.
    """
    if kwargs:
        valid = [
            name
            for name, parameter in inspect.signature(
                fit_clusterless_ratio_encoding_model
            ).parameters.items()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and not name.startswith("_")
        ]
        raise ValidationError(
            f"unknown clusterless_ratio fit parameter(s): {', '.join(sorted(kwargs))}",
            expected=f"parameters among: {', '.join(valid)}",
            got=", ".join(f"{name}={value!r}" for name, value in kwargs.items()),
            hint="Check the spelling. A detector passes its "
            "clusterless_algorithm_params to this fit.",
        )
    _require_optax()
    if negative_marks not in NEGATIVE_MARKS:
        raise ValidationError(
            "Unknown negative_marks",
            expected=f"one of {NEGATIVE_MARKS}",
            got=repr(negative_marks),
        )
    candidates = (
        [tuple(units) for units in encoder_hidden_units]
        if isinstance(encoder_hidden_units, list)
        else [tuple(encoder_hidden_units)]
    )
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
        mark_reference=mark_reference,
    )
    position = position if position.ndim > 1 else position[:, None]
    weight_sum = float(exposure_weights.sum())
    warn_if_no_encoding_exposure(
        exposure_weights, "Clusterless ratio", clusterless=True
    )

    if environment.is_track_interior_ is not None:
        is_track_interior = environment.is_track_interior_.ravel()
    else:
        is_track_interior = np.ones(len(environment.place_bin_centers_), dtype=bool)
    interior_place_bin_centers = jnp.asarray(
        environment.place_bin_centers_[is_track_interior]
    )
    occupancy_positions = position[support.indices]
    occupancy_times = np.asarray(position_time)[support.indices]
    if (
        environment.track_graph is not None
        and occupancy_positions.shape[1] > 1
        and len(occupancy_positions)
    ):
        occupancy_positions = environment._linear_position(occupancy_positions)[:, None]
    occupancy_exposure = exposure_weights[support.indices]

    # Ground-rate maps: one Poisson GLM per electrode on the shared basis.
    event_counts = (
        np.stack(
            [
                np.asarray(support.event_counts(times, weights))[support.indices]
                for times in spike_times
            ]
        ).reshape(len(spike_times), -1)
        if len(support.indices) and len(spike_times)
        else np.zeros((len(spike_times), 0))
    )
    emission_design_info, ground_coefficients, ground_rates = _fit_rate_maps(
        environment,
        environment.place_bin_edges_,
        interior_place_bin_centers,
        occupancy_positions,
        event_counts,
        occupancy_exposure if len(support.indices) else np.zeros(0),
        emission_knot_spacing=emission_knot_spacing,
        log_rate_prior_std=log_rate_prior_std,
    )
    ground_coefficients = np.asarray(ground_coefficients, dtype=float)
    ground_rates = np.asarray(ground_rates, dtype=float)
    bin_design = np.asarray(
        make_spline_predict_matrix(emission_design_info, interior_place_bin_centers)
    )
    bin_phi = jnp.asarray(_score_basis(bin_design, spatially_flat))

    rng = np.random.default_rng(random_state)
    key = jax.random.PRNGKey(random_state)
    start = float(occupancy_times[0]) if len(occupancy_times) else 0.0
    occupancy_is_validation = _validation_mask(
        occupancy_times, start, validation_block_seconds, validation_every
    )

    def occupancy_pool(mask):
        exposure = np.where(mask, occupancy_exposure, 0.0)
        if exposure.sum() <= 0:
            return None
        rows = rng.choice(
            len(exposure), size=_OCCUPANCY_POOL, p=exposure / exposure.sum()
        )
        return _score_basis(
            np.asarray(
                make_spline_predict_matrix(
                    emission_design_info, occupancy_positions[rows]
                )
            ),
            spatially_flat,
        )

    train_pool = occupancy_pool(~occupancy_is_validation)
    validation_pool = occupancy_pool(occupancy_is_validation)
    # Pool rows are drawn by exposure, so any rows average over occupancy.
    occupancy_phi = (
        jnp.asarray(train_pool[:_OCCUPANCY_AVERAGE_POSITIONS])
        if negative_marks == "spikes" and train_pool is not None
        else None
    )

    encoders, references, bank_codes_list, bank_log_weights_list = [], [], [], []
    mark_densities: list[MarkMixture | None] = []
    coefficient_list, log_ground_maps, log_corrections, diagnostics = [], [], [], []
    mean_rates, mark_dimensions = [], []
    summed_ground = np.zeros(len(interior_place_bin_centers))
    for electrode, (electrode_times, electrode_marks) in enumerate(
        tqdm(
            list(zip(spike_times, spike_waveform_features, strict=True)),
            desc="Encoding models (ratio)",
            unit="electrode",
            disable=disable_progress_bar,
        )
    ):
        validate_spike_feature_pair(electrode_times, electrode_marks, electrode)
        electrode_times = np.asarray(electrode_times, dtype=float)
        electrode_marks = np.asarray(electrode_marks, dtype=float)
        mark_dimensions.append(int(electrode_marks.shape[1]))
        in_support = np.asarray(support.contains(electrode_times), dtype=bool)
        electrode_times = electrode_times[in_support]
        electrode_marks = electrode_marks[in_support]
        validate_finite(electrode_marks, "spike_waveform_features")
        spike_weights = np.asarray(
            interpolate_weights_at_spike_times(
                electrode_times,
                position_time,
                np.asarray(weights),
                encoding_support=support,
            ),
            dtype=float,
        )
        positive = spike_weights > 0
        reference = (
            mark_reference[electrode]
            if mark_reference is not None
            else fit_mark_reference(
                electrode_marks, spike_weights, mark_kernel_scale, electrode
            )
            if positive.any()
            else None
        )
        if not positive.any() or reference is None or train_pool is None:
            warnings.warn(
                f"Clusterless ratio: electrode {electrode} has no effective encoding "
                "spikes (empty or zero total weight); it is treated as zero-rate -- "
                "its observed decode spikes are explained by the background rate.",
                UserWarning,
                stacklevel=2,
            )
            for collection in (
                encoders,
                mark_densities,
                bank_codes_list,
                bank_log_weights_list,
                coefficient_list,
                log_ground_maps,
                log_corrections,
                diagnostics,
            ):
                collection.append(None)
            references.append(reference)
            mean_rates.append(0.0)
            continue
        mean_rate = weighted_mean_rate(spike_weights, weight_sum)
        mean_rates.append(mean_rate)
        references.append(reference)
        nu = reference.degrees_of_freedom

        spike_positions = np.asarray(
            get_position_at_time(
                position_time,
                position,
                electrode_times[positive],
                environment,
                encoding_support=support,
            )
        )
        spike_z = _standardize(reference, electrode_marks[positive]).astype(np.float32)
        spike_phi = _score_basis(
            np.asarray(
                make_spline_predict_matrix(emission_design_info, spike_positions)
            ),
            spatially_flat,
        )
        spike_weights = spike_weights[positive]
        spike_is_validation = _validation_mask(
            electrode_times[positive], start, validation_block_seconds, validation_every
        )
        has_validation = (
            validation_pool is not None
            and spike_is_validation.any()
            and (~spike_is_validation).any()
        )
        train_rows = (
            ~spike_is_validation if has_validation else np.ones(len(spike_z), bool)
        )
        validation = None
        if has_validation:
            n_validation = int(spike_is_validation.sum())
            validation_negative_rows = rng.integers(
                len(validation_pool), size=n_validation
            )
            key, validation_key = jax.random.split(key)
            if negative_marks == "spikes":
                validation_negatives = (
                    jnp.asarray(
                        spike_z[spike_is_validation][rng.permutation(n_validation)]
                    ),
                    jnp.ones((n_validation,), jnp.float32),
                )
            else:
                validation_negatives = _defensive_negative_marks(
                    validation_key, nu, (n_validation, spike_z.shape[1])
                )
            validation = (
                jnp.asarray(spike_phi[spike_is_validation]),
                jnp.asarray(spike_z[spike_is_validation]),
                jnp.asarray(validation_pool[validation_negative_rows]),
                *validation_negatives,
            )
        best = None
        for hidden_units in candidates:
            key, train_key = jax.random.split(key)
            encoder, loss, schedule = _train_classifier(
                train_key,
                hidden_units,
                spike_phi[train_rows],
                spike_z[train_rows],
                spike_weights[train_rows],
                train_pool,
                nu,
                validation,
                negatives_from_spikes=negative_marks == "spikes",
                n_centers=n_mark_centers,
                min_steps_per_epoch=min_steps_per_epoch,
                l2_penalty=l2_penalty,
                learning_rate=learning_rate,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
            )
            if best is None or loss < best[1]:
                best = (encoder, loss, hidden_units, schedule)
        encoder, validation_loss, hidden_units, schedule = best
        encoders.append(encoder)

        if negative_marks == "spikes":
            mixture = fit_mark_mixture(
                electrode_marks[positive],
                spike_weights,
                n_components=mark_density_components,
                reg_covar=mark_kernel_scale**2,
                random_state=random_state,
            )
            # W(x) = E_p[exp s(x, m) / E_occ exp s(., m)]: draws from p.
            bank_codes = _encode_blocked(
                encoder,
                _standardize(
                    reference, _sample_mixture(rng, mixture, reference_bank_size)
                ),
            )
            bank_log_weights = -_log_occupancy_average(
                bank_codes, occupancy_phi
            ) - np.log(reference_bank_size)
        else:
            mixture = None
            bank_z, bank_log_weights = _reference_bank(
                rng,
                _standardize(reference, electrode_marks[positive]),
                spike_weights,
                nu,
                reference_bank_size,
            )
            bank_codes = _encode_blocked(encoder, bank_z)
            bank_log_weights = jnp.asarray(bank_log_weights, dtype=bank_codes.dtype)
        mark_densities.append(mixture)
        bank_codes_list.append(bank_codes)
        bank_log_weights_list.append(bank_log_weights)

        if spatially_flat:
            coefficients = np.zeros(ground_coefficients.shape[1])
            coefficients[0] = np.log(mean_rate)
            log_ground = np.full(len(interior_place_bin_centers), np.log(mean_rate))
        else:
            coefficients = ground_coefficients[electrode]
            log_ground = np.log(ground_rates[:, electrode])
        coefficient_list.append(coefficients)
        log_ground_maps.append(jnp.asarray(log_ground))
        summed_ground += np.exp(log_ground)
        log_z = np.asarray(
            _log_reference_integral_blocked(bank_codes, bank_log_weights, bin_phi)
        )
        log_corrections.append(jnp.asarray(log_ground - log_z))

        # Diagnostics.
        ess = _effective_sample_size(bank_codes, bank_log_weights, bin_phi)
        log_z_change = {}
        for fraction in (4, 2):
            size = reference_bank_size // fraction
            partial_log_z = np.asarray(
                _log_reference_integral_blocked(
                    bank_codes[:size],
                    bank_log_weights[:size] + np.log(fraction),
                    bin_phi,
                )
            )
            log_z_change[f"bank/{fraction}"] = float(
                np.max(np.abs(partial_log_z - log_z))
            )
        # Uncalibrated ground rate: mean_rate * Z(x) at the balanced optimum.
        mismatch = np.log(mean_rate) + log_z - log_ground
        record = {
            "hidden_units": hidden_units,
            **schedule,
            "validation_loss": validation_loss,
            "chance_validation_loss": float(2.0 * np.log(2.0)),
            "ground_rate_log_mismatch": {
                "median_abs": float(np.median(np.abs(mismatch))),
                "max_abs": float(np.max(np.abs(mismatch))),
            },
            "reference_effective_sample_size": {
                "min": float(np.min(ess)),
                "median": float(np.median(ess)),
            },
            "reference_log_integral_change": log_z_change,
            "validation_spatial_information": np.nan,
        }
        if has_validation:
            record["validation_spatial_information"] = _spatial_information(
                encoder,
                bank_codes,
                bank_log_weights,
                emission_design_info,
                coefficients,
                spatially_flat,
                spike_phi[spike_is_validation],
                spike_positions[spike_is_validation],
                spike_z[spike_is_validation],
                validation_pool,
                occupancy_positions,
                occupancy_exposure * occupancy_is_validation,
                rng,
            )
        diagnostics.append(record)

    return {
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "emission_design_info": emission_design_info,
        "spatially_flat": spatially_flat,
        "negative_marks": negative_marks,
        "mark_densities": mark_densities,
        "occupancy_phi": occupancy_phi,
        "encoders": encoders,
        "mark_references": references,
        "bank_codes": bank_codes_list,
        "bank_log_weights": bank_log_weights_list,
        "ground_rate_coefficients": coefficient_list,
        "log_ground_rate_maps": log_ground_maps,
        "log_correction_maps": log_corrections,
        "summed_ground_process_intensity": jnp.asarray(summed_ground),
        "mean_rates": jnp.asarray(mean_rates),
        "mark_dimensions": mark_dimensions,
        "diagnostics": diagnostics,
        "spike_block_size": spike_block_size,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
    }


def _log_intensity_at(
    encoder,
    bank_codes,
    bank_log_weights,
    design_info,
    coefficients,
    spatially_flat,
    codes,
    positions,
):
    """``s(x_i, m_i) + log Lambda(x_i) - log Z(x_i)`` for paired spikes and positions.

    ``log lambda`` without its mark factor (see ``_log_base_density``);
    ``codes`` are the spikes' encoder outputs, shape (n_spikes, n_basis).
    """
    del encoder
    design = np.asarray(make_spline_predict_matrix(design_info, positions))
    phi = jnp.asarray(_score_basis(design, spatially_flat))
    log_z = _log_reference_integral_blocked(bank_codes, bank_log_weights, phi)
    log_ground = jnp.log(
        _glm_rates(jnp.asarray(design), jnp.asarray(coefficients)[None])
    )[:, 0]
    score = jnp.sum(codes * phi, axis=1)
    return score + log_ground - log_z


def _spatial_information(
    encoder,
    bank_codes,
    bank_log_weights,
    design_info,
    coefficients,
    spatially_flat,
    spike_phi,
    spike_positions,
    spike_z,
    validation_pool_phi,
    occupancy_positions,
    validation_exposure,
    rng,
    n_positions: int = 256,
) -> float:
    """Held-out spatial score: mean of ``log lambda(x_i, m_i) - log E_occ lambda(., m_i)``.

    Nats per validation spike; zero for a model without spatial structure. The
    occupancy average uses ``n_positions`` validation positions drawn by
    exposure. The mark factor cancels.
    """
    del spike_phi, validation_pool_phi
    codes = _encode_blocked(encoder, spike_z)
    at_spike = np.asarray(
        _log_intensity_at(
            encoder,
            bank_codes,
            bank_log_weights,
            design_info,
            coefficients,
            spatially_flat,
            codes,
            spike_positions,
        )
    )
    rows = rng.choice(
        len(validation_exposure),
        size=n_positions,
        p=validation_exposure / validation_exposure.sum(),
    )
    positions = occupancy_positions[rows]
    design = np.asarray(make_spline_predict_matrix(design_info, positions))
    phi = jnp.asarray(_score_basis(design, spatially_flat))
    log_correction = jnp.log(
        _glm_rates(jnp.asarray(design), jnp.asarray(coefficients)[None])
    )[:, 0] - _log_reference_integral_blocked(bank_codes, bank_log_weights, phi)
    log_average = jax.scipy.special.logsumexp(
        codes @ phi.T + log_correction[None], axis=1
    ) - np.log(n_positions)
    return float(np.mean(at_spike - np.asarray(log_average)))


def log_marked_intensity(
    encoding_model: dict, electrode: int, marks: np.ndarray, positions: np.ndarray
) -> jnp.ndarray:
    """``log lambda(x, m)`` in Hz per mark unit volume, without the background.

    Parameters
    ----------
    encoding_model : dict
        From ``fit_clusterless_ratio_encoding_model``.
    electrode : int
    marks : np.ndarray, shape (n_marks, n_features)
    positions : np.ndarray, shape (n_positions, n_position_dims)
        Linear position on a track graph.

    Returns
    -------
    log_intensity : jnp.ndarray, shape (n_marks, n_positions)
    """
    encoder = encoding_model["encoders"][electrode]
    reference = encoding_model["mark_references"][electrode]
    design_info = encoding_model["emission_design_info"]
    design = np.asarray(make_spline_predict_matrix(design_info, positions))
    phi = jnp.asarray(_score_basis(design, encoding_model["spatially_flat"]))
    log_correction = jnp.log(
        _glm_rates(
            jnp.asarray(design),
            jnp.asarray(encoding_model["ground_rate_coefficients"][electrode])[None],
        )
    )[:, 0] - _log_reference_integral_blocked(
        encoding_model["bank_codes"][electrode],
        encoding_model["bank_log_weights"][electrode],
        phi,
    )
    codes = _encode_blocked(encoder, _standardize(reference, marks))
    log_base = _log_base_density(
        reference,
        encoding_model["mark_densities"][electrode],
        encoding_model["occupancy_phi"],
        marks,
        codes,
    )
    return codes @ phi.T + log_correction[None] + log_base[:, None]


# --- predict ---------------------------------------------------------------------


@partial(
    jax.jit,
    static_argnames=("block_size", "indices_are_sorted", "average_over_occupancy"),
    donate_argnums=0,
)
def _add_electrode_intensities(
    log_likelihood: jnp.ndarray,
    z: jnp.ndarray,
    log_q: jnp.ndarray,
    row_ids: jnp.ndarray,
    encoder: list,
    bin_phi: jnp.ndarray,
    log_correction: jnp.ndarray,
    log_background: jnp.ndarray,
    occupancy_phi: jnp.ndarray,
    *,
    block_size: int,
    indices_are_sorted: bool,
    average_over_occupancy: bool,
) -> jnp.ndarray:
    """Add one electrode's non-local spike terms to their rows.

    Parameters
    ----------
    log_likelihood : jnp.ndarray, shape (n_rows, n_bins)
        Running sum over electrodes; donated.
    z : jnp.ndarray, shape (n_padded_spikes, n_features)
        Marks in the reference's units; a multiple of ``block_size`` rows.
    log_q : jnp.ndarray, shape (n_padded_spikes,)
        Log reference density (or mark-mixture density) of each mark.
    row_ids : jnp.ndarray, shape (n_padded_spikes,)
        Local rows; padding uses ``n_rows``, which the row sum drops.
    encoder : dict
        The electrode's encoder.
    bin_phi : jnp.ndarray, shape (n_bins, n_basis)
    log_correction : jnp.ndarray, shape (n_bins,)
        ``log Lambda(x) - log Z(x)``.
    log_background : jnp.ndarray, shape (n_padded_spikes,)
        ``log(beta * q(m))`` in Hz.
    occupancy_phi : jnp.ndarray, shape (n_occupancy, n_basis)
        Occupancy positions' basis; used with ``average_over_occupancy``.
    average_over_occupancy : bool
        Subtract ``log E_occ[exp s(., m)]`` from each spike (spike negatives).

    Returns
    -------
    log_likelihood : jnp.ndarray, shape (n_rows, n_bins)
    """

    def add_block(number: int, log_likelihood: jnp.ndarray) -> jnp.ndarray:
        first = number * block_size
        block_z = jax.lax.dynamic_slice_in_dim(z, first, block_size)
        rows = jax.lax.dynamic_slice_in_dim(row_ids, first, block_size)
        block_log_q = jax.lax.dynamic_slice_in_dim(log_q, first, block_size)
        background = jax.lax.dynamic_slice_in_dim(log_background, first, block_size)
        codes = _encode(encoder, block_z)
        if average_over_occupancy:
            block_log_q = block_log_q - _log_occupancy_average(codes, occupancy_phi)
        log_intensity = (
            jnp.matmul(codes, bin_phi.T, precision=jax.lax.Precision.HIGHEST)
            + log_correction[None]
            + block_log_q[:, None]
        )
        return deterministic_row_add(
            log_likelihood,
            jnp.logaddexp(log_intensity, background[:, None]),
            rows,
            indices_are_sorted=indices_are_sorted,
        )

    return jax.lax.fori_loop(0, z.shape[0] // block_size, add_block, log_likelihood)


@requires_time_edges
def predict_clusterless_ratio_log_likelihood(
    position_time: np.ndarray,
    position: np.ndarray,
    spike_times: list[np.ndarray],
    spike_waveform_features: list[np.ndarray],
    environment: Environment,
    emission_design_info: DesignInfo | TrackGraphBasis | SelectedColumnsDesign,
    spatially_flat: bool,
    encoders: list,
    mark_references: list[MarkReference | None],
    mark_densities: list,
    occupancy_phi: jnp.ndarray | None,
    bank_codes: list,
    bank_log_weights: list,
    ground_rate_coefficients: list,
    log_ground_rate_maps: list,
    log_correction_maps: list,
    summed_ground_process_intensity: jnp.ndarray,
    mean_rates: jnp.ndarray,
    is_local: bool = False,
    spike_block_size: int = 1000,
    disable_progress_bar: bool = False,
    row_slice: slice | None = None,
    *,
    time_edges: np.ndarray,
    mark_dimensions: list[int],
    mark_reference: list[MarkReference | None],
    diagnostics: list | None = None,
    negative_marks: str = "reference",
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,
    environment_grid: dict | None = None,
    _spike_time_order: _SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jnp.ndarray:
    """Predict the (non-local or local) log likelihood of the density-ratio model.

    Each spike's term is ``logaddexp(log lambda(x, m), log(beta * q(m)))``, with
    the intensity ``lambda = q(m) exp(s(x, m)) Lambda(x) / Z(x)`` (see the
    module docstring) and the background from ``mark_reference``. Each bin's
    expected count is ``sum_e Lambda_e(x)`` plus the background rates.

    Parameters
    ----------
    position_time, position : np.ndarray
        Tracking; read only for the local likelihood.
    spike_times : list of np.ndarray, each shape (n_spikes,)
    spike_waveform_features : list of np.ndarray, each shape (n_spikes, n_features)
    environment : Environment
    emission_design_info, spatially_flat, encoders, mark_references,
    mark_densities, occupancy_phi, bank_codes,
    bank_log_weights, ground_rate_coefficients, log_ground_rate_maps,
    log_correction_maps, summed_ground_process_intensity, mean_rates
        From the fit.
    is_local : bool, optional
        Evaluate at the animal's position, by default False.
    spike_block_size : int, optional
        Decode spikes scored per block, by default 1000.
    disable_progress_bar : bool, optional
    row_slice : slice, optional
        Contiguous output rows to compute; ``time_edges`` stay the full edges.
    time_edges : np.ndarray, shape (n_bins + 1,), keyword-only
    mark_dimensions : list of int, keyword-only
    mark_reference : list of MarkReference or None, keyword-only
        The background's reference per electrode (a detector's
        ``mark_reference_``).
    diagnostics, negative_marks, rate_units, encoding_exposure_seconds, environment_grid
        From the fit; ``rate_units`` must be ``"Hz"``.

    Returns
    -------
    log_likelihood : jnp.ndarray, shape (n_rows, n_interior_bins) or (n_rows, 1)
    """
    del diagnostics, encoding_exposure_seconds, negative_marks
    validate_encoding_contract(rate_units, environment, environment_grid)
    _time_grid = _resolve_time_grid(time_edges, _time_grid)
    time_edges = _time_grid.edges
    if _spike_time_order is None:
        _spike_time_order = _SpikeTimeOrder()
    validate_population_lengths(
        "electrode",
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
        encoders=encoders,
        mean_rates=mean_rates,
        mark_dimensions=mark_dimensions,
        mark_reference=mark_reference,
    )
    for electrode, (electrode_times, electrode_marks, expected) in enumerate(
        zip(spike_times, spike_waveform_features, mark_dimensions, strict=True)
    ):
        validate_spike_feature_pair(electrode_times, electrode_marks, electrode)
        if np.shape(electrode_marks)[1] != expected:
            raise ValidationError(
                f"waveform feature dimension changed for electrode {electrode}",
                expected=f"{expected} features per spike",
                got=f"{np.shape(electrode_marks)[1]} features",
                hint="Use the same waveform feature representation at fit and predict.",
            )

    row_start, row_stop = resolve_row_slice(row_slice, time_edges.shape[0] - 1)
    n_rows = row_stop - row_start
    durations = jnp.asarray(_time_grid.durations(row_start, row_stop))
    if environment.is_track_interior_ is not None:
        is_track_interior = environment.is_track_interior_.ravel()
    else:
        is_track_interior = np.ones(len(environment.place_bin_centers_), dtype=bool)
    interior_place_bin_centers = environment.place_bin_centers_[is_track_interior]
    if is_local:
        position = np.asarray(position)
        position = position if position.ndim > 1 else position[:, None]
        row_position = snap_off_track_positions(
            get_position_at_time(
                np.asarray(position_time),
                position,
                decode_bin_centers(time_edges, row_start, row_stop),
                environment,
            ),
            environment,
        )
        row_design = jnp.asarray(
            make_spline_predict_matrix(emission_design_info, row_position)
        )
        expected_rate = jnp.zeros((n_rows,))
        log_likelihood = jnp.zeros((n_rows,))
    else:
        bin_phi = jnp.asarray(
            _score_basis(
                np.asarray(
                    make_spline_predict_matrix(
                        emission_design_info, interior_place_bin_centers
                    )
                ),
                spatially_flat,
            )
        )
        log_likelihood = -durations[:, None] * (
            jnp.asarray(summed_ground_process_intensity)[None]
            + background_rate(len(spike_times))
        )

    for electrode, (
        electrode_times,
        electrode_marks,
        encoder,
        reference,
        mixture,
        background_reference,
    ) in enumerate(
        tqdm(
            zip(
                spike_times,
                spike_waveform_features,
                encoders,
                mark_references,
                mark_densities,
                mark_reference,
                strict=True,
            ),
            desc=f"{'Local' if is_local else 'Non-Local'} Likelihood (ratio)",
            unit="electrode",
            disable=disable_progress_bar,
        )
    ):
        if encoder is not None and is_local:
            expected_rate = (
                expected_rate
                + _glm_rates(
                    row_design, jnp.asarray(ground_rate_coefficients[electrode])[None]
                )[:, 0]
            )
        selection = select_spikes_in_rows(
            electrode_times,
            row_start,
            row_stop,
            time_edges=time_edges,
            _spike_time_order=_spike_time_order,
        )
        n_spikes = selection.bin_ind.shape[0]
        if n_spikes == 0:
            continue
        marks = select_decode_marks(electrode_marks, selection, electrode)
        log_background = background_log_intensity(
            background_reference, marks, LOG_RATE_EPS_HZ
        )
        if encoder is None:
            contribution = sum_spikes_into_rows(log_background, selection)
            log_likelihood = log_likelihood + (
                contribution if is_local else contribution[:, None]
            )
            continue
        z = _standardize(reference, marks).astype(np.float32)
        # The mark factor's host part: log q, or the mark mixture's log density
        # (the occupancy average of the score is subtracted on device).
        log_q = (
            reference.log_density(marks)
            if mixture is None
            else _mixture_log_density(mixture, marks)
        ).astype(np.float32)
        if is_local:
            spike_position = snap_off_track_positions(
                get_position_at_time(
                    np.asarray(position_time),
                    position,
                    select_spike_rows(electrode_times, selection),
                    environment,
                ),
                environment,
            )
            codes = _encode_blocked(encoder, z)
            log_intensity = _log_intensity_at(
                encoder,
                bank_codes[electrode],
                bank_log_weights[electrode],
                emission_design_info,
                ground_rate_coefficients[electrode],
                spatially_flat,
                codes,
                spike_position,
            ) + _log_base_density(reference, mixture, occupancy_phi, marks, codes)
            terms = jnp.logaddexp(
                jnp.asarray(log_intensity),
                jnp.asarray(log_background, dtype=jnp.float32),
            )
            log_likelihood = log_likelihood + deterministic_row_sum(
                terms,
                jnp.asarray(spike_row_ids(selection)),
                n_rows,
                indices_are_sorted=selection.indices_are_sorted,
            )
            continue
        n_padded = _padded_spike_count(n_spikes, spike_block_size, fine=True)
        log_likelihood = _add_electrode_intensities(
            log_likelihood,
            jnp.asarray(_pad_rows(z, n_padded)),
            jnp.asarray(_pad_rows(log_q, n_padded)),
            jnp.asarray(spike_row_ids(selection, n_padded)),
            encoder,
            bin_phi,
            jnp.asarray(log_correction_maps[electrode]),
            jnp.asarray(_pad_rows(log_background.astype(np.float32), n_padded)),
            occupancy_phi if mixture is not None else bin_phi[:1],
            block_size=min(spike_block_size, n_padded),
            indices_are_sorted=selection.indices_are_sorted,
            average_over_occupancy=mixture is not None,
        )

    duration_evidence = log_bin_duration_evidence(
        spike_times, time_edges, row_slice, _spike_time_order, _time_grid=_time_grid
    )
    if is_local:
        log_likelihood = log_likelihood - durations * (
            expected_rate + background_rate(len(spike_times))
        )
        return (log_likelihood + duration_evidence)[:, None]
    return log_likelihood + duration_evidence[:, None]
