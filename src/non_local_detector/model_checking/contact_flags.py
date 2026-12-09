"""Flag contacts whose readings no longer match the fitted mark model.

A contact can fail during a recording: it goes dead (its reading stops
following the spikes), noisy (its noise grows), or hot (it adds detections of
its own noise). ``flag_contacts`` tests each contact of an electrode in
windows of decoding time against the fitted Gaussian mark mixture, and
``mask_flagged_contacts`` marks the flagged readings unobserved (NaN), which
the clusterless likelihoods that support it integrate out exactly (see
``non_local_detector.likelihoods.mark_marginals``).

The test reads each contact through the other contacts. For spike ``i`` and
contact ``c``, the fitted mixture gives the predictive distribution of the
contact's reading given the electrode's other readings,

    F_c(m_c | m_-c) = sum_k p(k | m_-c) Phi((m_c - E_k[m_c | m_-c]) / sd_k),

where ``p(k | m_-c)`` weighs each component by its density on the other
contacts and the conditional mean and standard deviation are those of the
component's Gaussian (its covariance includes the measured noise). The score
``z = Phi^-1(F_c)`` is standard normal if the contact behaves as it did in
training, whatever unit fired the spike. A noisy contact spreads ``z``; a
dead contact reads near zero where the other contacts predict a spike, which
shifts ``z`` (and spreads it where the predicted spike is large); a hot
contact adds spikes whose reading on it is far from what the quiet other
contacts predict. Each changes the spread or the centre of ``z``.

In each window the spread and the centre are estimated robustly,
``s = median|z| / 0.6745`` and ``median z`` (collisions and other rare misfit
spikes do not move them), and the contact is flagged when ``log s`` is
outside ``[-log(scale_tolerance), log(scale_tolerance)]`` or ``median z``
outside ``[-location_tolerance, location_tolerance]`` by more than its
sampling error allows: with ``n`` spikes, ``log s`` has standard error
``1.166 / sqrt(n)`` and ``median z`` ``1.253 / sqrt(n)`` under the model.
The false-flag rate is split equally between the two tests. The tolerances
absorb the model's own misfit.

A corrupted contact also enters every other contact's prediction. Within a
window the contact with the largest test statistic is flagged first; the
others are then retested conditioning only on the unflagged contacts, until
no contact exceeds the threshold.

Only the mark density is used (mixture weights, not position), so a flag does
not depend on the decode. The test needs per-contact features (amplitudes): a
feature that mixes contacts cannot be read through the other contacts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from scipy.stats import norm

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_mark_glm import MarkMixture
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    ProbeMarkMixture,
    _tail_scale_quadrature,
)
from non_local_detector.likelihoods.mark_marginals import (
    mark_mixture_gaussians,
    probe_mixture_gaussians,
)

__all__ = ["flag_contacts", "mask_flagged_contacts"]

# median |z| of a standard normal.
_MEDIAN_ABS_NORMAL = float(norm.ppf(0.75))
# Asymptotic standard error of log(median|z| / 0.6745) times sqrt(n):
# var(median) = 1 / (4 n f(m)^2) with f the half-normal density at its median.
_LOG_SCALE_SE = float(
    np.sqrt(0.25 / (2.0 * norm.pdf(_MEDIAN_ABS_NORMAL)) ** 2) / _MEDIAN_ABS_NORMAL
)
# Asymptotic standard error of the median of n standard normals times sqrt(n).
_MEDIAN_SE = float(np.sqrt(np.pi / 2.0))
# Spikes per block of the predictive scores; bounds the (block, n_gaussians,
# n_contacts) float64 workspace.
_BLOCK_SPIKES = 512


def _mark_gaussians(
    encoding_model: dict[str, Any], electrode: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log weights, means and covariances of the position-free mark density."""
    mixtures = encoding_model.get("mark_mixtures")
    mixture = None if mixtures is None else mixtures[electrode]
    if isinstance(mixture, MarkMixture):
        means, covariances = mark_mixture_gaussians(mixture)
        return np.log(np.asarray(mixture.weights, float)), means, covariances
    if isinstance(mixture, ProbeMarkMixture):
        means, covariances = probe_mixture_gaussians(mixture)
        log_weights = np.log(np.asarray(mixture.weights, float))
        if mixture.tail_df is None:
            return log_weights, means, covariances
        log_scale_weights, scales = _tail_scale_quadrature(mixture.tail_df)
        component = np.repeat(np.arange(mixture.n_components), scales.size)
        return (
            log_weights[component] + np.tile(log_scale_weights, mixture.n_components),
            means[component],
            covariances[component]
            / np.tile(scales, mixture.n_components)[:, None, None],
        )
    msg = (
        f"flag_contacts needs a Gaussian mark mixture for electrode {electrode}: "
        "an encoding model fitted by clusterless_mark_glm or "
        "clusterless_probe_mixture"
    )
    raise ValidationError(
        msg,
        expected="a fitted MarkMixture or ProbeMarkMixture",
        got=type(mixture).__name__,
    )


def predictive_scores(
    log_weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    marks: np.ndarray,
    observed: np.ndarray | None = None,
) -> np.ndarray:
    """Score each reading by its predictive CDF given the other readings.

    Parameters
    ----------
    log_weights : np.ndarray, shape (n_gaussians,)
        Log mixture weights.
    means : np.ndarray, shape (n_gaussians, n_contacts)
        Gaussian means.
    covariances : np.ndarray, shape (n_gaussians, n_contacts, n_contacts)
        Gaussian covariances.
    marks : np.ndarray, shape (n_spikes, n_contacts)
        Readings in the mixture's units.
    observed : np.ndarray of bool, shape (n_contacts,), optional
        Contacts read; the others are integrated out. All by default.

    Returns
    -------
    scores : np.ndarray, shape (n_spikes, n_contacts)
        ``Phi^-1(F_c(m_c | m_O without c))`` for each observed contact ``c``;
        NaN for the others. Standard normal under the mixture.
    """
    n_contacts = means.shape[1]
    observed = (
        np.ones(n_contacts, dtype=bool) if observed is None else np.asarray(observed)
    )
    scores = np.full((marks.shape[0], n_contacts), np.nan)
    if observed.sum() < 2:
        return scores
    mu = means[:, observed]
    block = covariances[:, observed][:, :, observed]
    precision = np.linalg.inv(block)
    precision = 0.5 * (precision + np.swapaxes(precision, 1, 2))
    log_det_precision = -2.0 * np.sum(
        np.log(np.diagonal(np.linalg.cholesky(block), axis1=1, axis2=2)), axis=1
    )
    diagonal = np.diagonal(precision, axis1=1, axis2=2)  # (J, d)
    log_sd = -0.5 * np.log(diagonal)
    n_observed = mu.shape[1]
    x_all = marks[:, observed]
    for first in range(0, marks.shape[0], _BLOCK_SPIKES):
        x = x_all[first : first + _BLOCK_SPIKES]
        delta = x[:, None, :] - mu[None]  # (n, J, d)
        gradient = np.swapaxes(np.swapaxes(delta, 0, 1) @ precision, 0, 1)
        log_density = (
            0.5 * log_det_precision[None]
            - 0.5 * n_observed * np.log(2.0 * np.pi)
            - 0.5 * np.sum(gradient * delta, axis=2)
        )  # (n, J)
        # Standardized residual of contact c given the other contacts:
        # (P (m - mu))_c / sqrt(P_cc).
        t = gradient / np.sqrt(diagonal)[None]
        log_rest = (
            log_density[:, :, None]
            + 0.5 * t * t
            + log_sd[None]
            + 0.5 * np.log(2.0 * np.pi)
        )
        log_posterior = log_weights[None, :, None] + log_rest
        log_posterior -= logsumexp(log_posterior, axis=1, keepdims=True)
        log_lower = logsumexp(log_posterior + log_ndtr(t), axis=1)
        log_upper = logsumexp(log_posterior + log_ndtr(-t), axis=1)
        with np.errstate(over="ignore"):
            z = np.where(
                log_lower < log_upper, ndtri_exp(log_lower), -ndtri_exp(log_upper)
            )
        scores[first : first + x.shape[0], observed] = z
    return scores


def _score_summaries(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``log(median|z| / 0.6745)`` and ``median z`` per column."""
    with np.errstate(divide="ignore"):
        log_scale = np.log(np.median(np.abs(z), axis=0) / _MEDIAN_ABS_NORMAL)
    return cast(np.ndarray, log_scale), cast(np.ndarray, np.median(z, axis=0))


def _test_window(
    gaussians: tuple[np.ndarray, np.ndarray, np.ndarray],
    marks: np.ndarray,
    scores: np.ndarray,
    log_tolerance: float,
    location_tolerance: float,
    critical: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flag a window's contacts, worst first; return log scales, medians, flags."""
    n_spikes, n_contacts = marks.shape
    flagged = np.zeros(n_contacts, dtype=bool)
    log_scale, median = _score_summaries(scores)
    root_n = np.sqrt(n_spikes)
    while True:
        statistic = np.maximum(
            (np.abs(log_scale) - log_tolerance) * root_n / _LOG_SCALE_SE,
            (np.abs(median) - location_tolerance) * root_n / _MEDIAN_SE,
        )
        statistic[flagged] = -np.inf
        worst = int(np.argmax(statistic))
        if not statistic[worst] > critical or flagged.sum() >= n_contacts - 2:
            return log_scale, median, flagged
        flagged[worst] = True
        retested = _score_summaries(
            predictive_scores(*gaussians, marks, observed=~flagged)
        )
        log_scale = np.where(flagged, log_scale, retested[0])
        median = np.where(flagged, median, retested[1])


def flag_contacts(
    encoding_model: dict[str, Any],
    electrode: int,
    spike_times: ArrayLike,
    spike_waveform_features: ArrayLike,
    *,
    window_duration: float = 10.0,
    false_flag_rate: float = 1e-3,
    scale_tolerance: float = 1.5,
    location_tolerance: float = 0.25,
    min_spikes: int = 30,
    time_range: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Test each contact of an electrode in windows of time against the mark model.

    See the module docstring for the test.

    Parameters
    ----------
    encoding_model : dict
        A fitted clusterless encoding model of ``clusterless_mark_glm`` or
        ``clusterless_probe_mixture`` (a detector's ``encoding_model_``
        value).
    electrode : int
        Electrode index.
    spike_times : array_like, shape (n_spikes,)
        The electrode's spike times in seconds, ascending.
    spike_waveform_features : array_like, shape (n_spikes, n_contacts)
        Its per-contact waveform features (amplitudes), in the units of the
        fit.
    window_duration : float, optional
        Window length in seconds, by default 10.
    false_flag_rate : float, optional
        Probability of flagging a contact in a window when its scores' spread
        or centre is at the edge of its tolerance, by default 1e-3, split
        equally between the two tests. Lower inside them.
    scale_tolerance : float, optional
        Spread of the scores, as a ratio to one, that is not flagged
        whatever the spike count, by default 1.5. It absorbs the model's
        misfit; a contact whose noise standard deviation doubles spreads the
        scores by more.
    location_tolerance : float, optional
        Shift of the scores' median, in standard deviations of the predictive
        distribution, that is not flagged whatever the spike count, by
        default 0.25. A dead contact shifts it.
    min_spikes : int, optional
        Windows with fewer spikes are not tested, by default 30.
    time_range : sequence of two floats, optional
        ``(start, stop)`` of the windows, by default the first to the last
        spike time.

    Returns
    -------
    flags : pd.DataFrame
        One row per window and contact: ``window_start``, ``window_stop``
        (seconds, the window owns ``[start, stop)``), ``contact``,
        ``n_spikes``, ``score_scale`` (the robust spread ``s`` of the scores),
        ``score_median`` (their median; both NaN if untested), ``flagged``
        (bool).

    Raises
    ------
    ValidationError
        If the encoding model has no Gaussian mark mixture for the electrode.
    """
    gaussians = _mark_gaussians(encoding_model, electrode)
    times = np.asarray(spike_times, dtype=float)
    marks = np.asarray(spike_waveform_features, dtype=float)
    n_contacts = gaussians[1].shape[1]
    if marks.ndim != 2 or marks.shape != (times.size, n_contacts):
        msg = (
            "spike_waveform_features must pair with spike_times and the fit's contacts"
        )
        raise ValidationError(
            msg,
            expected=f"shape ({times.size}, {n_contacts})",
            got=f"shape {marks.shape}",
        )
    if not (
        window_duration > 0
        and 0 < false_flag_rate < 1
        and scale_tolerance >= 1
        and location_tolerance >= 0
    ):
        msg = (
            "window_duration must be positive, false_flag_rate in (0, 1), "
            "scale_tolerance at least 1 and location_tolerance non-negative"
        )
        raise ValidationError(msg)
    start, stop = (
        (float(times[0]), float(times[-1])) if time_range is None else time_range
    )
    n_windows = max(1, int(np.ceil((stop - start) / window_duration)))
    edges = start + window_duration * np.arange(n_windows + 1)
    window = np.searchsorted(edges, times, side="right") - 1
    in_range = (times >= start) & (times <= stop) & (times < edges[-1])
    scores = predictive_scores(*gaussians, marks[in_range])
    window = window[in_range]
    marks = marks[in_range]
    log_tolerance = float(np.log(scale_tolerance))
    # Two two-sided tests, each at half the false-flag rate.
    critical = float(norm.isf(false_flag_rate / 4.0))

    log_scale = np.full((n_windows, n_contacts), np.nan)
    median = np.full((n_windows, n_contacts), np.nan)
    flagged = np.zeros((n_windows, n_contacts), dtype=bool)
    counts = np.bincount(window, minlength=n_windows)
    for w in np.flatnonzero(counts >= min_spikes):
        rows = window == w
        log_scale[w], median[w], flagged[w] = _test_window(
            gaussians,
            marks[rows],
            scores[rows],
            log_tolerance,
            location_tolerance,
            critical,
        )
    return pd.DataFrame(
        {
            "window_start": np.repeat(edges[:-1], n_contacts),
            "window_stop": np.repeat(edges[1:], n_contacts),
            "contact": np.tile(np.arange(n_contacts), n_windows),
            "n_spikes": np.repeat(counts, n_contacts),
            "score_scale": np.exp(log_scale).ravel(),
            "score_median": median.ravel(),
            "flagged": flagged.ravel(),
        }
    )


def mask_flagged_contacts(
    spike_times: ArrayLike,
    spike_waveform_features: ArrayLike,
    flags: pd.DataFrame,
) -> np.ndarray:
    """Mark the readings of flagged contacts unobserved (NaN).

    Parameters
    ----------
    spike_times : array_like, shape (n_spikes,)
        One electrode's spike times in seconds.
    spike_waveform_features : array_like, shape (n_spikes, n_contacts)
        Its waveform features.
    flags : pd.DataFrame
        Rows with ``window_start``, ``window_stop``, ``contact`` and
        ``flagged``, as ``flag_contacts`` returns, or written by hand to mark
        a contact unobserved over ``[window_start, window_stop)``.

    Returns
    -------
    features : np.ndarray, shape (n_spikes, n_contacts)
        A float copy with NaN for each flagged contact of each spike in a
        flagged window. Every spike is kept.
    """
    times = np.asarray(spike_times, dtype=float)
    features = np.array(spike_waveform_features, dtype=float, copy=True)
    for row in flags.loc[flags["flagged"].astype(bool)].itertuples(index=False):
        in_window = (times >= row.window_start) & (times < row.window_stop)
        features[in_window, int(row.contact)] = np.nan
    return features
