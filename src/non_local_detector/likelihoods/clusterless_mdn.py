"""Clusterless mixture density network: a jointly fitted mark-mixture intensity.

Each electrode's joint mark intensity is

    lambda_e(x, m) = Lambda_e(x) sum_k pi_ek(x) N(m; mu_ek, Sigma_ek),

the total rate ``Lambda_e(x)`` times a mixture over marks whose weights depend
on position. With ``lambda_ek(x) = exp(phi(x) . u_ek)`` on the rate maps' spline
basis ``phi``, ``pi_ek(x) = softmax_k(phi(x) . u_ek)`` and
``Lambda_e(x) = sum_k lambda_ek(x)``, so the intensity is
``sum_k lambda_ek(x) N(m; mu_ek, Sigma_ek)``: the ``clusterless_mark_glm``
intensity. It is normalized over marks exactly, so the expected count is
``Lambda_e(x)`` with no reference bank, and prediction is the mark GLM's.

What differs is the fit. The mark GLM fits the mark mixture to the marks alone
and then the rate maps to the spikes' position-free responsibilities. Here both
maximize the marked Poisson likelihood together, by EM:

1.  **Initialize** with the mark GLM's fit (its mixture and rate maps).
2.  **E-step.** Each spike's responsibilities use its position:
    ``r_ik ∝ lambda_ek(x_i) N(m_i; mu_ek, Sigma_ek)``.
3.  **M-step, marks.** Each component's mean and covariance are the
    spike-weighted, responsibility-weighted moments, plus ``mark_reg_covar``
    on the diagonal.
4.  **M-step, space.** Each component's rate map is refit to the soft counts
    ``r_ik`` with the sorted-spikes GLM's basis, position-cell sums and
    log-rate prior (``_fit_rate_maps``).

The marked log likelihood rises each iteration, up to the position-cell
approximation of the rate maps' fit. Where two units' marks overlap but their
place fields differ, position separates their spikes, which the mark GLM's
position-free responsibilities cannot do. Iteration 0 is the mark GLM exactly,
so any difference from it comes from the joint fit.

Component means do not depend on position; a position-dependent mean (or a
neural mark encoder) would need gradient-based fitting and its own predict path.
"""

from __future__ import annotations

import functools
import inspect
import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import solve_triangular  # type: ignore[import-untyped]

from non_local_detector.encoding_time import (
    prepare_encoding_support,
    warn_if_no_encoding_exposure,
)
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_gmm import DEFAULT_GMM_REG_COVAR
from non_local_detector.likelihoods.clusterless_mark_glm import (
    MarkMixture,
    _electrode_spike_events,
    _rate_map_positions,
    _soft_cell_counts,
    _split_rate_maps,
    fit_mark_mixture,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.common import (
    environment_grid_fingerprint,
    validate_population_lengths,
    weighted_mean_rate,
)
from non_local_detector.likelihoods.gmm import _estimate_log_gaussian_prob
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    _fit_rate_maps,
    _glm_rates,
    make_spline_predict_matrix,
)

# Spikes per block of the E-step's Gaussian densities, bounding its
# (spikes x components x features) workspace.
_E_STEP_BLOCK = 16_384


@jax.jit
def _e_step_block(marks, means, precisions_cholesky, log_rates, weights):
    """Responsibilities and weighted log likelihood of one block of spikes.

    Parameters
    ----------
    marks : jnp.ndarray, shape (n_spikes, n_features)
    means : jnp.ndarray, shape (n_components, n_features)
    precisions_cholesky : jnp.ndarray, shape (n_components, n_features, n_features)
    log_rates : jnp.ndarray, shape (n_spikes, n_components)
        Log rate of each component at each spike's position, in Hz.
    weights : jnp.ndarray, shape (n_spikes,)
        Spike weights; zero for padding.

    Returns
    -------
    responsibilities : jnp.ndarray, shape (n_spikes, n_components)
    log_likelihood : jnp.ndarray, shape ()
        ``sum_i w_i log sum_k lambda_k(x_i) N(m_i; mu_k, Sigma_k)``.
    """
    joint = log_rates + _estimate_log_gaussian_prob(
        marks, means, precisions_cholesky, "full"
    )
    log_total = jax.scipy.special.logsumexp(joint, axis=1)
    responsibilities = jnp.exp(joint - log_total[:, None])
    return responsibilities, jnp.sum(jnp.where(weights > 0, weights * log_total, 0.0))


def _e_step(marks, mixture, log_rates, weights):
    """Responsibilities, shape (n_spikes, n_components), and weighted log likelihood."""
    n_spikes = len(marks)
    means = jnp.asarray(mixture.means)
    precisions_cholesky = jnp.asarray(mixture.precisions_cholesky)
    block = min(_E_STEP_BLOCK, n_spikes)
    responsibilities = np.empty((n_spikes, mixture.n_components))
    log_likelihood = 0.0
    for start in range(0, n_spikes, block):
        stop = min(start + block, n_spikes)
        # Pad the last block so every block shares one compiled kernel.
        pad = block - (stop - start)
        rows = np.r_[start:stop, np.full(pad, start)]
        block_weights = np.r_[weights[start:stop], np.zeros(pad)]
        block_responsibilities, block_log_likelihood = _e_step_block(
            jnp.asarray(marks[rows]),
            means,
            precisions_cholesky,
            jnp.asarray(log_rates[rows]),
            jnp.asarray(block_weights),
        )
        responsibilities[start:stop] = np.asarray(block_responsibilities)[
            : stop - start
        ]
        log_likelihood += float(block_log_likelihood)
    return responsibilities, log_likelihood


def _gaussian_m_step(
    marks: np.ndarray,
    weights: np.ndarray,
    responsibilities: np.ndarray,
    mixture: MarkMixture,
    reg_covar: float,
) -> MarkMixture:
    """Weighted means and covariances of each component.

    A component without responsibility keeps its previous mean and covariance;
    its rate map, fit to no spikes, falls to the rate floor.

    Parameters
    ----------
    marks : np.ndarray, shape (n_spikes, n_features)
    weights : np.ndarray, shape (n_spikes,)
    responsibilities : np.ndarray, shape (n_spikes, n_components)
    mixture : MarkMixture
        The current mixture.
    reg_covar : float
        Added to each covariance diagonal, in squared mark units.

    Returns
    -------
    mixture : MarkMixture
        ``weights`` are the components' shares of the total soft count.
    """
    soft = weights[:, None] * responsibilities
    counts = soft.sum(axis=0)
    n_features = marks.shape[1]
    means = mixture.means.copy()
    precisions_cholesky = mixture.precisions_cholesky.copy()
    for k in np.flatnonzero(counts > 0):
        means[k] = soft[:, k] @ marks / counts[k]
        centred = marks - means[k]
        covariance = (soft[:, k, None] * centred).T @ centred / counts[k]
        covariance[np.diag_indices(n_features)] += reg_covar
        covariance_cholesky = np.linalg.cholesky(covariance)
        precisions_cholesky[k] = solve_triangular(
            covariance_cholesky, np.eye(n_features), lower=True
        ).T
    total = counts.sum()
    return MarkMixture(
        weights=counts / total if total > 0 else mixture.weights,
        means=means,
        precisions_cholesky=precisions_cholesky,
    )


@dataclass(frozen=True)
class _FitContext:
    """What every EM pass of one fit shares: data, support and settings."""

    environment: Environment
    support: object
    support_position: np.ndarray
    interior_place_bin_centers: jnp.ndarray
    encoding_positions: np.ndarray
    spike_times: list
    spike_waveform_features: list
    mixture_options: dict
    emission_knot_spacing: float
    log_rate_prior_std: float
    reg_covar: float


@dataclass
class _FitResult:
    mark_mixtures: list
    mean_rates: list
    mark_dimensions: list
    emission_design_info: object
    coefficients: np.ndarray
    interior_rates: np.ndarray
    log_likelihood: list
    validation_log_likelihood: list


def _training_blocks(
    support, exposure_weights: np.ndarray, n_blocks: int
) -> list[np.ndarray]:
    """Contiguous blocks holding equal shares of the weighted encoding exposure.

    With the encoding data a recording minus one blocked test fold, equal
    exposure shares put each block boundary at a fold boundary, so the inner
    held-out blocks mimic the outer test fold.

    Parameters
    ----------
    support : EncodingSupport
    exposure_weights : np.ndarray, shape (n_time_position,)
    n_blocks : int

    Returns
    -------
    blocks : list of np.ndarray of bool, each shape (n_time_position,)
        Tracking samples of each block, in time order.
    """
    indices = np.asarray(support.indices)
    cumulative = np.cumsum(exposure_weights[indices])
    total = cumulative[-1] if len(cumulative) else 0.0
    # Each sample's block: the share of exposure up to and including it.
    block = np.minimum(
        (n_blocks * (cumulative - 0.5 * exposure_weights[indices]))
        // max(total, np.finfo(float).tiny),
        n_blocks - 1,
    ).astype(int)
    masks = []
    for b in range(n_blocks):
        mask = np.zeros(len(exposure_weights), dtype=bool)
        mask[indices[block == b]] = True
        masks.append(mask)
    return masks


def _spike_design(design_info, encoding_positions, events) -> jnp.ndarray:
    """Basis rows at each spike's larger-share bracketing sample inside the support."""
    _, left, right, left_share, right_share = events
    sample = np.where(
        (right < 0) | ((left >= 0) & (left_share >= right_share)), left, right
    )
    return jnp.asarray(
        make_spline_predict_matrix(design_info, encoding_positions[sample]),
        dtype=jnp.float32,
    )


def _marked_log_likelihood(
    mixtures, designs, events, coefficients, interior_rates, bin_exposure
):
    """Each electrode's responsibilities and the total marked log likelihood.

    ``sum_i w_i log sum_k lambda_k(x_i) N(m_i; mu_k, Sigma_k)`` minus the
    expected count, the rates summed over interior bins at their exposure.
    """
    responsibilities, log_likelihood, first = [], 0.0, 0
    for mixture, design, (marks, _, _, left_share, right_share) in zip(
        mixtures, designs, events, strict=True
    ):
        maps = slice(first, first + mixture.n_components)
        first += mixture.n_components
        log_rates = np.log(
            np.asarray(_glm_rates(design, jnp.asarray(coefficients[maps])))
        )
        electrode_responsibilities, electrode_log_likelihood = _e_step(
            marks, mixture, log_rates, left_share + right_share
        )
        responsibilities.append(electrode_responsibilities)
        log_likelihood += electrode_log_likelihood
    expected_count = float(np.asarray(interior_rates).sum(axis=1) @ bin_exposure)
    return responsibilities, log_likelihood - expected_count


class _EMRun:
    """One EM fit: the mark GLM initialization, then iterations on demand.

    ``evaluate`` computes the E-step at the current parameters and records the
    marked log likelihood of the fit's spikes and, if given, of the validation
    spikes; ``step`` then applies the M-step. Several runs can advance in
    lockstep, so inner validation folds share one stopping rule.

    Parameters
    ----------
    context : _FitContext
    weights, exposure_weights : np.ndarray, shape (n_time_position,)
        Sample weights and their exposure in seconds for this fit.
    validation : tuple of np.ndarray, optional
        Validation sample weights and exposure.
    """

    def __init__(self, context, weights, exposure_weights, validation=None):
        self.context = context
        support = context.support
        weight_sum = float(exposure_weights.sum())
        self.exposure = exposure_weights[support.indices]
        self.mark_mixtures: list[MarkMixture | None] = []
        self.mean_rates, self.mark_dimensions = [], []
        self.events, electrodes = [], []
        for electrode, (electrode_times, electrode_marks) in enumerate(
            zip(context.spike_times, context.spike_waveform_features, strict=True)
        ):
            self.mark_dimensions.append(int(np.shape(electrode_marks)[1]))
            events = _electrode_spike_events(
                support,
                weights,
                context.support_position,
                electrode,
                electrode_times,
                electrode_marks,
            )
            if events is None:
                warnings.warn(
                    f"Clusterless MDN: electrode {electrode} has no effective "
                    "encoding spikes (empty or zero total weight); it is treated "
                    "as zero-rate -- its observed decode spikes are explained by "
                    "the background rate.",
                    UserWarning,
                    stacklevel=4,
                )
                self.mark_mixtures.append(None)
                self.mean_rates.append(0.0)
                continue
            marks, _, _, left_share, right_share = events
            self.mean_rates.append(
                weighted_mean_rate(left_share + right_share, weight_sum)
            )
            self.mark_mixtures.append(
                fit_mark_mixture(
                    marks, left_share + right_share, **context.mixture_options
                )
            )
            self.events.append(events)
            electrodes.append(electrode)
        self.fitted = [m for m in self.mark_mixtures if m is not None]
        # Iteration 0: the mark GLM, with position-free responsibilities.
        self._fit_rate_maps(
            [
                functools.partial(mixture.responsibilities, events[0])
                for mixture, events in zip(self.fitted, self.events, strict=True)
            ]
        )
        self.log_likelihood: list[float] = []
        self.validation_log_likelihood: list[float] = []
        self.validation_nats: list[float] = []
        self._responsibilities = None
        if not self.fitted:
            return
        self.bin_exposure = _interior_bin_exposure(
            context.environment, context.encoding_positions, self.exposure
        )
        # The basis is rebuilt identically at every refit, so these rows hold.
        self.designs = [
            _spike_design(self.design_info, context.encoding_positions, events)
            for events in self.events
        ]
        self.total_weight = sum(float((e[3] + e[4]).sum()) for e in self.events)
        self.validation = None
        if validation is not None:
            validation_weights, validation_exposure = validation
            kept, rows, first = [], [], 0
            for electrode, mixture in zip(electrodes, self.fitted, strict=True):
                events = _electrode_spike_events(
                    support,
                    validation_weights,
                    context.support_position,
                    electrode,
                    context.spike_times[electrode],
                    context.spike_waveform_features[electrode],
                )
                if events is not None:
                    kept.append((len(rows), events))
                rows.append(np.arange(first, first + mixture.n_components))
                first += mixture.n_components
            self.validation = {
                "electrodes": [index for index, _ in kept],
                "events": [events for _, events in kept],
                "rows": rows,
                "designs": [
                    _spike_design(self.design_info, context.encoding_positions, events)
                    for _, events in kept
                ],
                "bin_exposure": _interior_bin_exposure(
                    context.environment,
                    context.encoding_positions,
                    validation_exposure[support.indices],
                ),
                "spikes": sum(float((e[3] + e[4]).sum()) for _, e in kept),
            }

    def _fit_rate_maps(self, responsibilities_of):
        context = self.context
        spike_events = [
            (responsibility, mixture.n_components, left, right, left_share, right_share)
            for responsibility, mixture, (
                _,
                left,
                right,
                left_share,
                right_share,
            ) in zip(responsibilities_of, self.fitted, self.events, strict=True)
        ]
        self.design_info, coefficients, interior_rates = _fit_rate_maps(
            context.environment,
            context.environment.place_bin_edges_,
            context.interior_place_bin_centers,
            context.encoding_positions,
            _soft_cell_counts(spike_events),
            self.exposure,
            emission_knot_spacing=context.emission_knot_spacing,
            log_rate_prior_std=context.log_rate_prior_std,
            n_maps=sum(mixture.n_components for mixture in self.fitted),
        )
        self.coefficients = np.asarray(coefficients)
        self.interior_rates = np.asarray(interior_rates)

    def evaluate(self) -> None:
        """E-step at the current parameters; record the marked log likelihoods."""
        if not self.fitted:
            return
        self._responsibilities, total = _marked_log_likelihood(
            self.fitted,
            self.designs,
            self.events,
            self.coefficients,
            self.interior_rates,
            self.bin_exposure,
        )
        self.log_likelihood.append(total / self.total_weight)
        if self.validation is None:
            return
        validation = self.validation
        _, spike_term = _marked_log_likelihood(
            [self.fitted[e] for e in validation["electrodes"]],
            validation["designs"],
            validation["events"],
            np.concatenate(
                [
                    self.coefficients[validation["rows"][e]]
                    for e in validation["electrodes"]
                ]
            )
            if validation["electrodes"]
            else self.coefficients[:0],
            np.zeros((len(validation["bin_exposure"]), 0)),
            validation["bin_exposure"],
        )
        # Every fitted electrode pays its expected count, spiking or not.
        nats = spike_term - float(
            self.interior_rates.sum(axis=1) @ validation["bin_exposure"]
        )
        self.validation_nats.append(nats)
        self.validation_log_likelihood.append(nats / max(validation["spikes"], 1.0))

    def step(self) -> None:
        """M-step from the last ``evaluate``'s responsibilities."""
        self.fitted = [
            _gaussian_m_step(
                events[0],
                events[3] + events[4],
                responsibilities,
                mixture,
                self.context.reg_covar,
            )
            for events, responsibilities, mixture in zip(
                self.events, self._responsibilities, self.fitted, strict=True
            )
        ]
        self._fit_rate_maps(
            [functools.partial(np.asarray, r) for r in self._responsibilities]
        )
        self._responsibilities = None

    def run(self, n_iterations: int, tol: float | None = None) -> None:
        """Up to ``n_iterations`` iterations, recording the objective after each.

        With ``tol``, stop once an iteration raises the marked log likelihood
        by less than ``tol`` nats per weighted spike.
        """
        if not self.fitted or n_iterations == 0:
            return
        self.evaluate()
        for _ in range(n_iterations):
            self.step()
            self.evaluate()
            if (
                tol is not None
                and self.log_likelihood[-1] - self.log_likelihood[-2] < tol
            ):
                break

    def result(self) -> _FitResult:
        fitted = iter(self.fitted)
        return _FitResult(
            mark_mixtures=[
                None if mixture is None else next(fitted)
                for mixture in self.mark_mixtures
            ],
            mean_rates=self.mean_rates,
            mark_dimensions=self.mark_dimensions,
            emission_design_info=self.design_info,
            coefficients=self.coefficients,
            interior_rates=self.interior_rates,
            log_likelihood=self.log_likelihood,
            validation_log_likelihood=self.validation_log_likelihood,
        )


def _select_iterations(
    context, weights, exposure_weights, n_blocks, max_iterations, patience
) -> tuple[int, list[float]]:
    """EM iterations chosen by leave-one-block-out validation inside the encoding data.

    One inner fit per block leaves that block out; the fits advance together,
    and the iteration count with the highest pooled held-out marked log
    likelihood per spike wins. They stop ``patience`` iterations after the
    best, or at ``max_iterations``.

    Returns
    -------
    n_iterations : int
    pooled : list of float
        Pooled held-out log likelihood per spike at each iteration count.
    """
    runs = [
        _EMRun(
            context,
            weights * ~block,
            exposure_weights * ~block,
            validation=(weights * block, exposure_weights * block),
        )
        for block in _training_blocks(context.support, exposure_weights, n_blocks)
    ]
    runs = [run for run in runs if run.fitted and run.validation["spikes"] > 0]
    if not runs:
        return 0, []
    spikes = sum(run.validation["spikes"] for run in runs)
    pooled: list[float] = []
    best = 0
    for iteration in range(max_iterations + 1):
        for run in runs:
            run.evaluate()
        pooled.append(sum(run.validation_nats[-1] for run in runs) / spikes)
        if pooled[-1] > pooled[best]:
            best = iteration
        if iteration == max_iterations or iteration - best >= patience:
            break
        for run in runs:
            run.step()
    return best, pooled


def fit_clusterless_mdn_encoding_model(
    position_time: np.ndarray,
    position: np.ndarray,
    spike_times: list[np.ndarray],
    spike_waveform_features: list[np.ndarray],
    environment: Environment,
    weights: np.ndarray | None = None,
    *,
    n_mark_components: int = 32,
    mark_weight_concentration: float | None = None,
    mark_reg_covar: float = DEFAULT_GMM_REG_COVAR,
    mark_fit_max_spikes: int = 20_000,
    mark_max_iter: int = 500,
    mark_tol: float = 1e-4,
    mark_random_state: int = 0,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    n_em_iterations: int = 50,
    em_tol: float = 1e-4,
    em_validation_blocks: int = 4,
    em_patience: int = 5,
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
    """Fit the clusterless mixture density network by EM.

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
        default None (uniform). A spike counts by the weight interpolated at its
        time.
    n_mark_components : int, optional
        Upper bound on each electrode's components, by default 32. The
        initializing mark mixture's variational prior sets the number used.
    mark_weight_concentration, mark_fit_max_spikes, mark_max_iter, mark_tol, mark_random_state : optional
        Settings of the initializing mark mixture (see
        ``fit_clusterless_mark_glm_encoding_model``).
    mark_reg_covar : float, optional
        Added to each component covariance diagonal, in squared mark units, in
        the initial mixture and every M-step, by default
        ``DEFAULT_GMM_REG_COVAR`` (1.0).
    emission_knot_spacing : float, optional
        Spacing of the rate-map spline knots in position units, by default
        ``sqrt(12.5) * 2``.
    log_rate_prior_std : float, optional
        Prior SD, in nats, of each component's log-rate deviation from its
        baseline, by default ``GLM_LOG_RATE_PRIOR_STD``. A tiny value (e.g.
        1e-3) removes the spatial structure. The flat version of a fitted
        model also keeps its EM iteration count: refit with
        ``n_em_iterations=em_diagnostics["n_iterations"]``,
        ``em_validation_blocks=0`` and ``em_tol=-inf``. Letting the flat refit
        choose its own count compares the model with a different mark fit.
    n_em_iterations : int, optional
        Maximum EM iterations after the mark GLM initialization, by default
        50. Zero returns the mark GLM fit.
    em_tol : float, optional
        Without validation blocks, stop when an iteration raises the marked log
        likelihood by less than this many nats per weighted spike, by default
        1e-4.
    em_validation_blocks : int, optional
        Choose the number of iterations by leave-one-block-out validation, by
        default 4. The encoding data are cut into this many contiguous blocks
        of equal weighted exposure (with one blocked test fold held out of a
        recording, the remaining folds); one inner fit per block leaves it out,
        and the iteration count with the highest pooled held-out marked log
        likelihood is then run on all the encoding data. Zero (the mark GLM)
        is a candidate. 0 disables validation: up to ``n_em_iterations`` run,
        stopping at ``em_tol``.
    em_patience : int, optional
        Inner fits stop this many iterations after the best pooled held-out
        log likelihood, by default 5.
    spike_block_size : int, optional
        Decode spikes scored per block at predict, by default 1000.
    disable_progress_bar : bool, optional
        Stored for prediction's progress bars, by default False.
    encoding_time_range, valid_position_intervals : optional
        Encoding support (see ``fit_clusterless_mark_glm_encoding_model``).
    waveform_std, position_std, block_size : optional
        Ignored. A detector's default ``clusterless_algorithm_params`` hold
        these KDE parameters and are passed to every clusterless algorithm.
    _encoding_support : EncodingSupport, optional
        Internal: the detector's precomputed encoding support.
    **kwargs
        Any other name raises a ``ValidationError`` that lists the valid
        parameters.

    Returns
    -------
    encoding_model : dict
        The keys of ``fit_clusterless_mark_glm_encoding_model``, and
        ``em_diagnostics``, a dict of ``log_likelihood``, the marked log
        likelihood per weighted spike before each EM iteration and after the
        last, in nats (the expected count summed over interior bins at their
        exposure); ``validation_log_likelihood``, the pooled held-out log
        likelihood per spike of the inner fits at each iteration count (empty
        without validation); and ``n_iterations``, the iterations run on all
        the data.
    """
    if kwargs:
        valid = [
            name
            for name, parameter in inspect.signature(
                fit_clusterless_mdn_encoding_model
            ).parameters.items()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and not name.startswith("_")
        ]
        raise ValidationError(
            f"unknown clusterless_mdn fit parameter(s): {', '.join(sorted(kwargs))}",
            expected=f"parameters among: {', '.join(valid)}",
            got=", ".join(f"{name}={value!r}" for name, value in kwargs.items()),
            hint="Check the spelling. A detector passes its "
            "clusterless_algorithm_params to this fit.",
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
    )
    position = position if position.ndim > 1 else position[:, None]
    warn_if_no_encoding_exposure(exposure_weights, "Clusterless MDN", clusterless=True)
    interior_place_bin_centers, encoding_positions, support_position = (
        _rate_map_positions(environment, position, support)
    )

    context = _FitContext(
        environment=environment,
        support=support,
        support_position=support_position,
        interior_place_bin_centers=interior_place_bin_centers,
        encoding_positions=encoding_positions,
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
        mixture_options={
            "n_components": n_mark_components,
            "weight_concentration_prior": mark_weight_concentration,
            "reg_covar": mark_reg_covar,
            "max_spikes": mark_fit_max_spikes,
            "max_iter": mark_max_iter,
            "tol": mark_tol,
            "random_state": mark_random_state,
        },
        emission_knot_spacing=emission_knot_spacing,
        log_rate_prior_std=log_rate_prior_std,
        reg_covar=mark_reg_covar,
    )
    validation_log_likelihood: list[float] = []
    n_iterations = n_em_iterations
    if em_validation_blocks > 1 and n_em_iterations > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            n_iterations, validation_log_likelihood = _select_iterations(
                context,
                weights,
                exposure_weights,
                em_validation_blocks,
                n_em_iterations,
                em_patience,
            )
    fit_run = _EMRun(context, weights, exposure_weights)
    fit_run.run(n_iterations, tol=None if em_validation_blocks > 1 else em_tol)
    fit = fit_run.result()
    mark_mixtures = fit.mark_mixtures
    emission_design_info = fit.emission_design_info
    coefficients, interior_rates = fit.coefficients, fit.interior_rates
    rate_coefficients, log_rate_maps, summed_ground_process_intensity = (
        _split_rate_maps(
            mark_mixtures, coefficients, interior_rates, len(interior_place_bin_centers)
        )
    )
    return {
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "emission_design_info": emission_design_info,
        "mark_mixtures": mark_mixtures,
        "rate_coefficients": rate_coefficients,
        "log_rate_maps": log_rate_maps,
        "summed_ground_process_intensity": summed_ground_process_intensity,
        "mean_rates": jnp.asarray(fit.mean_rates),
        "mark_dimensions": fit.mark_dimensions,
        "spike_block_size": spike_block_size,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
        "em_diagnostics": {
            "log_likelihood": fit.log_likelihood,
            "validation_log_likelihood": validation_log_likelihood,
            "n_iterations": n_iterations,
        },
    }


def _interior_bin_exposure(
    environment: Environment, positions: np.ndarray, exposure: np.ndarray
) -> np.ndarray:
    """Exposure in seconds summed into each interior bin.

    Parameters
    ----------
    environment : Environment
    positions : np.ndarray, shape (n_samples, n_bin_dims)
        Positions in the environment's binning coordinates: linear position on
        a track graph.
    exposure : np.ndarray, shape (n_samples,)

    Returns
    -------
    bin_exposure : np.ndarray, shape (n_interior_bins,)
    """
    if environment.is_track_interior_ is not None:
        is_interior = environment.is_track_interior_.ravel()
    else:
        is_interior = np.ones(len(environment.place_bin_centers_), dtype=bool)
    interior_index = np.cumsum(is_interior) - 1
    bins = np.asarray(environment.get_bin_ind(positions)).ravel()
    on_interior = is_interior[bins]
    return np.bincount(
        interior_index[bins[on_interior]],
        weights=exposure[on_interior],
        minlength=int(is_interior.sum()),
    )


@functools.wraps(predict_clusterless_mark_glm_log_likelihood)
def predict_clusterless_mdn_log_likelihood(
    *args, em_diagnostics: dict | None = None, **kwargs
):
    """Predict the (non-local or local) log likelihood of the clusterless MDN.

    The intensity has the mark GLM's form, so this is
    ``predict_clusterless_mark_glm_log_likelihood``; ``em_diagnostics``, the
    fit's convergence record, is accepted and unused.
    """
    return predict_clusterless_mark_glm_log_likelihood(*args, **kwargs)
