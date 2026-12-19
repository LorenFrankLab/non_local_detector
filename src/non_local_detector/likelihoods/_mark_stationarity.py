"""Position-free check of a probe mixture's training marks for transient spans.

At the end of a ``clusterless_probe_mixture`` fit, each electrode's own
training spikes are scored against its fitted mark mixture: a 60 s block is
reported when too many of its spikes lie farther from their best component
than the electrode's in-sample 99.9th percentile of that distance. Only the
marks, the spike times and the fitted mixture enter the statistic, never
position or any other covariate, so non-local activity cannot trigger it.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom

from non_local_detector._warnings import user_stacklevel
from non_local_detector.exceptions import DataQualityWarning

if TYPE_CHECKING:
    from non_local_detector.encoding_time import EncodingSupport
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        ProbeMarkMixture,
    )

# The rule and its constants were calibrated on real recordings (16-dimensional
# waveform-PCA marks, 20-60 minute sessions, full-support full-covariance
# Gaussian mixtures): 60 s blocks resolve a one-minute event (300 s blocks
# diluted it away); the 99.9th percentile defines a 0.001 base rate of
# outlying spikes; and a binomial upper-tail probability of 1e-8 against that
# rate flagged no clean block, with a margin of several orders of magnitude.
BLOCK_SECONDS = 60.0
OUTLIER_QUANTILE = 0.999
TAIL_PROBABILITY = 1e-8
# Calibrated scoring details: at most 600 randomly chosen spikes in each 30 s
# of training time are scored, so a block is tested on at most 1,200 spikes;
# the cut weights each scored spike by its 30 s's spikes per scored spike, so
# it is the percentile over all the electrode's training spikes; a block is
# tested only with at least 30 scored spikes and half its time in training,
# and an electrode only with at least 1,000 training spikes.
_SCORING_SECONDS = 30.0
_MAX_SCORED_PER_SCORING_SPAN = 600
_MIN_SCORED_PER_BLOCK = 30
_MIN_BLOCK_TRAINING_FRACTION = 0.5
_MIN_TRAINING_SPIKES = 1000
# A weight farther than this from both 0 and 1 makes the training weights soft
# (a state probability, as in the detector's EM refits), which the rule was not
# calibrated on; the check is then skipped. Exact 0/1 weights cannot round past
# it, and it is far above float32 rounding of a value near 1.
_HARD_WEIGHT_TOLERANCE = 1e-6
# Spikes per host log-density evaluation, bounding its (spikes, components)
# float64 workspace.
_SCORE_CHUNK = 20_000
# Squared distance of each mark to its best component (`_best_component_distance`).
_Distance = Callable[["ProbeMarkMixture", np.ndarray], NDArray[np.float64]]


class TransientMarkBlock(NamedTuple):
    """One flagged block of an electrode's training spikes.

    Attributes
    ----------
    start, stop : float
        Block bounds in seconds from the block origin.
    n_scored : int
        Training spikes scored in the block.
    n_beyond : int
        Scored spikes beyond the electrode's cut.
    expected : float
        ``(1 - OUTLIER_QUANTILE) * n_scored``.
    tail_probability : float
        Binomial probability of at least ``n_beyond`` of ``n_scored`` spikes
        beyond the cut at rate ``1 - OUTLIER_QUANTILE``.
    """

    start: float
    stop: float
    n_scored: int
    n_beyond: int
    expected: float
    tail_probability: float


def _best_component_distance(
    mixture: ProbeMarkMixture, marks: np.ndarray
) -> NDArray[np.float64]:
    """Squared Mahalanobis distance of each mark to its best component.

    The best component maximizes ``log w_k + log g_k(m)``. Each component is a
    Gaussian over all channels (its local covariance on its support, the
    background mean and noise variance off it), so its log density is
    ``log_norm - (log det of its standardized covariance + d2) / 2`` and the
    full-channel distance ``d2`` follows from the float64 host density.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        A Gaussian mixture (``tail_df`` None).
    marks : np.ndarray, shape (n_spikes, n_channels)
        Marks in original units.

    Returns
    -------
    d2 : np.ndarray, shape (n_spikes,)
        Squared distance of each mark to its best component.
    """
    n_channels = mixture.n_channels
    log_norm = (
        -0.5
        * (n_channels * np.log(2.0 * np.pi) + np.sum(np.log(mixture.noise_variance)))
        + mixture.log_det_whitener
    )
    log_det_basis = np.sum(np.log(mixture.basis_variances), axis=1)
    log_weights = np.log(np.maximum(mixture.weights, 1e-300))
    d2 = np.empty(len(marks), dtype=np.float64)
    for start in range(0, len(marks), _SCORE_CHUNK):
        chunk = slice(start, start + _SCORE_CHUNK)
        log_density = mixture.log_component_density(marks[chunk])
        best = np.argmax(log_density + log_weights, axis=1)
        log_best = np.take_along_axis(log_density, best[:, None], axis=1)[:, 0]
        d2[chunk] = -2.0 * (log_best - log_norm) - log_det_basis[best]
    return d2


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Return the first sorted value whose cumulative weight reaches ``q`` of the total."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, q * cumulative[-1])])


def transient_mark_blocks(
    spike_times: np.ndarray,
    marks: np.ndarray,
    mixture: ProbeMarkMixture,
    block_training_seconds: np.ndarray,
    distance: _Distance = _best_component_distance,
) -> list[TransientMarkBlock]:
    """Find the blocks of one electrode's training spikes whose marks do not fit the rest.

    Time is cut into ``BLOCK_SECONDS`` blocks from the block origin (time 0).
    Up to 600 spikes of each 30 s are scored, chosen at random with a fixed
    seed. A scored spike lies beyond the cut when its squared Mahalanobis
    distance to its best component (largest weighted component density)
    exceeds the electrode's ``OUTLIER_QUANTILE`` of that distance, taken over
    the scored spikes with each weighted by its 30 s's spikes per scored
    spike. A block with at least 30 scored spikes and at least half its time
    in training is flagged when the binomial upper-tail probability of its
    number of scored spikes beyond the cut, at rate ``1 - OUTLIER_QUANTILE``,
    is at most ``TAIL_PROBABILITY``. The scored spikes are a random sample
    within each 30 s, so that number is binomial at one rate when every
    training spike is beyond the cut at that rate, however the spike rate
    differs between a block's two 30 s.

    The electrode is not checked (no blocks are returned) when it has fewer
    than 1,000 training spikes or its mixture has ``tail_df`` set: a scale
    mixture's log density does not give the Gaussian distance.

    Parameters
    ----------
    spike_times : np.ndarray, shape (n_spikes,)
        Training spike times in seconds from the block origin, nonnegative.
    marks : np.ndarray, shape (n_spikes, n_channels)
        The spikes' marks in original units.
    mixture : ProbeMarkMixture
        The electrode's fitted mark mixture.
    block_training_seconds : np.ndarray, shape (n_blocks,)
        Training time in each block, in seconds; blocks past its end have none.
    distance : callable, optional
        ``_best_component_distance`` or an equivalent (the fit passes its
        accelerator's, ``_best_component_distance_device``, where JAX's
        default device is one).

    Returns
    -------
    blocks : list of TransientMarkBlock
        The flagged blocks in time order.
    """
    if mixture.tail_df is not None or len(spike_times) < _MIN_TRAINING_SPIKES:
        return []
    span = np.floor(spike_times / _SCORING_SECONDS).astype(np.int64)
    # Keep the first spikes of each 30 s in a random order: a uniform sample
    # without replacement of min(600, count) spikes.
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(span)), span))
    span_sorted = span[order]
    first = np.searchsorted(span_sorted, span_sorted, side="left")
    rank = np.arange(len(span_sorted)) - first
    scored = np.sort(order[rank < _MAX_SCORED_PER_SCORING_SPAN])
    span_counts = np.bincount(span)
    span_scored = np.minimum(span_counts, _MAX_SCORED_PER_SCORING_SPAN)
    weight = span_counts[span[scored]] / span_scored[span[scored]]

    d2 = distance(mixture, marks[scored])
    beyond = d2 > _weighted_quantile(d2, weight, OUTLIER_QUANTILE)

    spans_per_block = round(BLOCK_SECONDS / _SCORING_SECONDS)
    block = span[scored] // spans_per_block
    n_blocks = int(block.max()) + 1
    n_scored = np.bincount(block, minlength=n_blocks)
    n_beyond = np.bincount(block[beyond], minlength=n_blocks)
    coverage = np.zeros(n_blocks)
    available = min(n_blocks, len(block_training_seconds))
    coverage[:available] = block_training_seconds[:available] / BLOCK_SECONDS

    rate = 1.0 - OUTLIER_QUANTILE
    flagged = []
    for b in np.flatnonzero(
        (n_scored >= _MIN_SCORED_PER_BLOCK) & (coverage >= _MIN_BLOCK_TRAINING_FRACTION)
    ):
        n, k = int(n_scored[b]), int(n_beyond[b])
        if k == 0:
            continue
        log_p = float(binom.logsf(k - 1, n, rate))
        if log_p <= np.log(TAIL_PROBABILITY):
            flagged.append(
                TransientMarkBlock(
                    start=float(b * BLOCK_SECONDS),
                    stop=float((b + 1) * BLOCK_SECONDS),
                    n_scored=n,
                    n_beyond=k,
                    expected=rate * n,
                    tail_probability=float(np.exp(log_p)),
                )
            )
    return flagged


def _interpolant_integral(
    times: np.ndarray, sample_times: np.ndarray, values: np.ndarray
) -> NDArray[np.float64]:
    """Integral from the first sample to each time of the samples' linear interpolant.

    The interpolant holds its first value before the first sample and its last
    value after the last one.

    Parameters
    ----------
    times : np.ndarray, shape (n_times,)
        Upper limits of the integral, in seconds.
    sample_times : np.ndarray, shape (n_samples,)
        Increasing sample times in seconds.
    values : np.ndarray, shape (n_samples,)
        Value at each sample.

    Returns
    -------
    integral : np.ndarray, shape (n_times,)
        Negative before the first sample when the first value is positive.
    """
    at_samples = np.concatenate(
        [[0.0], np.cumsum(np.diff(sample_times) * (values[:-1] + values[1:]) / 2.0)]
    )
    inside = np.clip(times, sample_times[0], sample_times[-1])
    left = np.clip(
        np.searchsorted(sample_times, inside, side="right") - 1,
        0,
        max(len(sample_times) - 2, 0),
    )
    within = (
        at_samples[left]
        + (inside - sample_times[left])
        * (values[left] + np.interp(inside, sample_times, values))
        / 2.0
    )
    held = np.where(times < sample_times[0], values[0], values[-1])
    integral: NDArray[np.float64] = within + (times - inside) * held
    return integral


def training_seconds_by_block(
    support: EncodingSupport, is_training: np.ndarray
) -> NDArray[np.float64]:
    """Training time in each block of the fit's time support.

    Within a supported segment the training share of a moment is the linear
    interpolant of its samples' training indicators, held at the segment's
    first and last sample out to the segment's bounds: the same sample basis
    whose integrals are ``support.exposure``. A block's training time is the
    integral of that share over the block, so a sample whose basis spans a
    block boundary (position held over a long stretch, or samples far apart)
    is split between the blocks, and the blocks sum to the exposure of the
    training samples.

    Parameters
    ----------
    support : EncodingSupport
        The fit's encoding support.
    is_training : np.ndarray of bool, shape (n_samples,)
        Whether each position sample is in training.

    Returns
    -------
    seconds : np.ndarray, shape (n_blocks,)
        Training seconds in each ``BLOCK_SECONDS`` block from the start of the
        support.
    """
    origin, end = (float(bound) for bound in support.bounds)
    seconds = np.zeros(max(int(np.ceil((end - origin) / BLOCK_SECONDS)), 1))
    share = np.asarray(is_training, dtype=np.float64)
    for start, stop, indices in support.segments:
        first = int((start - origin) // BLOCK_SECONDS)
        last = min(int(np.ceil((stop - origin) / BLOCK_SECONDS)), len(seconds))
        edges = np.clip(
            origin + BLOCK_SECONDS * np.arange(first, last + 1), start, stop
        )
        seconds[first:last] += np.diff(
            _interpolant_integral(edges, support.time[indices], share[indices])
        )
    return seconds


def _clock(seconds: float) -> str:
    """``m:ss`` from seconds."""
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02d}"


def _transient_block_lines(
    support: EncodingSupport,
    weights: np.ndarray,
    spike_times: Sequence[np.ndarray],
    spike_marks: Sequence[np.ndarray],
    mark_mixtures: Sequence[ProbeMarkMixture | None],
    distance: _Distance = _best_component_distance,
) -> list[str]:
    """Describe every electrode's flagged blocks, one line each.

    Nothing is checked when the weights are soft: when any weight lies
    strictly between 0 and 1 (by more than 1e-6 from both). Otherwise each
    electrode's training spikes are those with positive weight, as the fit
    counts them (their weights are not otherwise used), and a block's training
    time is that of the samples with positive weight (see
    `training_seconds_by_block`). Blocks start at the start of the fit's time
    support. See `transient_mark_blocks` for the statistic and when an
    electrode is skipped.

    Parameters
    ----------
    support : EncodingSupport
        The fit's encoding support.
    weights : np.ndarray, shape (n_samples,)
        The fit's validated sample weights.
    spike_times : sequence of np.ndarray, each shape (n_spikes,)
        Every spike time per electrode, in seconds.
    spike_marks : sequence of np.ndarray, each shape (n_spikes, n_channels)
        Every spike's marks per electrode.
    mark_mixtures : sequence of ProbeMarkMixture or None
        The fitted mixture per electrode, None for an electrode without one.
    distance : callable, optional
        As in `transient_mark_blocks`.

    Returns
    -------
    lines : list of str
        One line per flagged electrode and block, in electrode then time order.
    """
    if np.any(
        (weights > _HARD_WEIGHT_TOLERANCE) & (weights < 1.0 - _HARD_WEIGHT_TOLERANCE)
    ):
        return []
    origin = float(support.bounds[0])
    training_seconds = training_seconds_by_block(support, weights > 0.0)
    lines: list[str] = []
    for electrode, (times, marks, mixture) in enumerate(
        zip(spike_times, spike_marks, mark_mixtures, strict=True)
    ):
        if mixture is None:
            continue
        spike_index, left, right, fraction = support.event_basis(times)
        spike_weight = (1.0 - fraction) * weights[left] + fraction * weights[right]
        training = spike_index[spike_weight > 0.0]
        lines.extend(
            f"- electrode {electrode}: {block.n_beyond:,} of "
            f"{block.n_scored:,} scored spikes between {_clock(block.start)} "
            f"and {_clock(block.stop)} from the start of the training data "
            f"(t = {origin + block.start:.1f} to {origin + block.stop:.1f} s) "
            "lie beyond the fitted mixture's 99.9th-percentile distance "
            f"({block.expected:.1f} expected, p = "
            f"{max(block.tail_probability, 1e-300):.0e});"
            for block in transient_mark_blocks(
                times[training] - origin,
                marks[training],
                mixture,
                training_seconds,
                distance,
            )
        )
    return lines


def warn_on_transient_mark_blocks(
    support: EncodingSupport,
    weights: np.ndarray,
    spike_times: Sequence[np.ndarray],
    spike_marks: Sequence[np.ndarray],
    mark_mixtures: Sequence[ProbeMarkMixture | None],
    distance: _Distance = _best_component_distance,
) -> None:
    """Warn once if any electrode's training marks have a transient span.

    See `_transient_block_lines` for what is checked. The check runs on a
    finished fit, so an error inside it is reported as a warning and the fit
    is kept.

    Parameters
    ----------
    support : EncodingSupport
        The fit's encoding support.
    weights : np.ndarray, shape (n_samples,)
        The fit's validated sample weights.
    spike_times : sequence of np.ndarray, each shape (n_spikes,)
        Every spike time per electrode, in seconds.
    spike_marks : sequence of np.ndarray, each shape (n_spikes, n_channels)
        Every spike's marks per electrode.
    mark_mixtures : sequence of ProbeMarkMixture or None
        The fitted mixture per electrode, None for an electrode without one.
    distance : callable, optional
        As in `transient_mark_blocks`.

    Warns
    -----
    DataQualityWarning
        Naming each flagged electrode and block, or saying that the check
        could not run and why.
    """
    try:
        lines = _transient_block_lines(
            support, weights, spike_times, spike_marks, mark_mixtures, distance
        )
    except Exception as error:
        warnings.warn(
            "Clusterless probe mixture: the mark-stationarity check could not run "
            f"({type(error).__name__}: {error}). The fit is not affected.",
            DataQualityWarning,
            stacklevel=user_stacklevel(),
        )
        return
    if lines:
        warnings.warn(
            "Clusterless probe mixture: mark-stationarity check (position-free, "
            "on the training spikes):\n"
            + "\n".join(lines)
            + "\nSpans whose marks do not fit the rest of the recording (noise or "
            "reference changes, settling, artifacts) can raise held-out "
            "information while degrading decoding. Consider inspecting these "
            "electrodes and times before interpreting the results. This is a "
            "check of the marks only; it does not use position and does not "
            "change the fit.",
            DataQualityWarning,
            stacklevel=user_stacklevel(),
        )
