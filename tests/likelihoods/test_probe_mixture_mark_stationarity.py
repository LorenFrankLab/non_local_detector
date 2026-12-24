"""The position-free check for transient mark spans at the end of a probe-mixture fit."""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import numpy as np
import pytest
from scipy.stats import binom, multivariate_normal

from non_local_detector import Environment, time_edges_from_centers
from non_local_detector.encoding_time import EncodingSupport
from non_local_detector.exceptions import DataQualityWarning
from non_local_detector.likelihoods import _mark_stationarity, clusterless_probe_mixture
from non_local_detector.likelihoods._mark_stationarity import (
    BLOCK_SECONDS,
    TransientMarkBlock,
    _best_component_distance,
    training_seconds_by_block,
    transient_mark_blocks,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    ProbeMarkMixture,
    _best_component_distance_device,
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from tests.conftest import EXACT, FLOAT64_RELATIVE, FLOAT64_ROUNDING, approx

_DURATION = 900.0  # 15 blocks of 60 s
_POSITION_RATE = 30.0  # Hz
_BAD_START = 300.0  # the planted minute starts 5 minutes in
_N_UNITS = 3
# The planted minute's spike excess is highly significant (fixture premise).
PLANTED_BLOCK_TAIL_PROBABILITY_MAX = 1e-8


def _simulate_tetrodes(
    *,
    seed: int = 0,
    duration: float = _DURATION,
    unit_peak_rate: float = 21.0,
    unit_base_rate: float = 0.5,
    n_planted: int = 0,
    gain_drift: float = 0.0,
) -> dict[str, Any]:
    """Two 4-channel groups of three units on a 1-D track.

    Each unit's mark is its template times a gain near 1 plus channel noise
    (SD 5). ``gain_drift`` raises every gain linearly over the recording, by
    that fraction at the end. ``n_planted`` adds that many spikes to group 0
    between ``_BAD_START`` and ``_BAD_START + 60`` s with marks drawn from a
    broad Gaussian (SD 60) around the group's mean template, far from every
    unit.
    """
    rng = np.random.default_rng(seed)
    time = np.arange(int(duration * _POSITION_RATE)) / _POSITION_RATE
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 20.0))[:, None]
    spike_times, spike_marks = [], []
    for group in range(2):
        templates = rng.uniform(40.0, 120.0, size=(_N_UNITS, 4))
        place_means = rng.uniform(10.0, 90.0, size=_N_UNITS)
        times, marks = [], []
        for unit in range(_N_UNITS):
            rate = unit_base_rate + unit_peak_rate * np.exp(
                -0.5 * ((position[:, 0] - place_means[unit]) / 10.0) ** 2
            )
            counts = rng.poisson(rate / _POSITION_RATE)
            t = np.repeat(time, counts) + rng.uniform(
                -0.5 / _POSITION_RATE, 0.5 / _POSITION_RATE, counts.sum()
            )
            gain = (
                1.0
                + rng.normal(0.0, 0.08, size=(len(t), 1))
                + gain_drift * t[:, None] / duration
            )
            times.append(t)
            marks.append(
                gain * templates[unit] + rng.normal(0.0, 5.0, size=(len(t), 4))
            )
        if group == 0 and n_planted:
            times.append(rng.uniform(_BAD_START, _BAD_START + 60.0, n_planted))
            marks.append(templates.mean(axis=0) + rng.normal(0.0, 60.0, (n_planted, 4)))
        t = np.concatenate(times)
        order = np.argsort(t)
        spike_times.append(np.clip(t[order], time[0], time[-1]))
        spike_marks.append(np.concatenate(marks)[order])
    return {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "spike_waveform_features": spike_marks,
        "environment": Environment(place_bin_size=5.0).fit_place_grid(position),
    }


def _fit(
    recording: dict[str, Any], weights: np.ndarray | None = None
) -> tuple[dict[str, Any], list[Warning]]:
    """Fit the probe mixture with one component per simulated unit.

    With as many components as units, the mixture has no component to spare
    for the planted minute, which a dedicated component would absorb.
    Returns the encoding model and the warnings the fit raised.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit_clusterless_probe_mixture_encoding_model(
            recording["position_time"],
            recording["position"],
            recording["spike_times"],
            recording["spike_waveform_features"],
            recording["environment"],
            weights=weights,
            n_mark_components=_N_UNITS,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
    return model, [w.message for w in caught]


def _stationarity_warnings(caught: list[Warning]) -> list[str]:
    return [
        str(w)
        for w in caught
        if isinstance(w, DataQualityWarning) and "mark-stationarity" in str(w)
    ]


@pytest.fixture(scope="module")
def planted_recording() -> dict[str, Any]:
    return _simulate_tetrodes(n_planted=60)


@pytest.fixture(scope="module")
def planted_fit(planted_recording) -> tuple[dict[str, Any], list[Warning]]:
    return _fit(planted_recording)


def test_planted_bad_minute_warns_once_naming_its_group_and_minute(planted_fit):
    _, caught = planted_fit
    messages = _stationarity_warnings(caught)
    assert len(messages) == 1
    message = messages[0]
    assert "electrode 0:" in message
    assert "electrode 1" not in message
    # The fit's time support starts half a position sample before 0 s, so the
    # sixth 60 s block holds the planted minute.
    assert message.count("between") == 1
    assert "between 5:00 and 6:00 from the start of the training data" in message
    origin = -0.5 / _POSITION_RATE
    assert f"t = {origin + 300.0:.1f} to {origin + 360.0:.1f} s" in message
    assert "does not use position and does not change the fit" in message


def test_soft_training_weights_skip_the_check(planted_recording):
    # A state probability as weights (as the detector's EM refits pass): every
    # spike still has positive weight, but the check was not calibrated there.
    weights = np.full(len(planted_recording["position_time"]), 0.9)
    _, caught = _fit(planted_recording, weights)
    assert _stationarity_warnings(caught) == []


def test_hard_training_mask_keeping_the_bad_minute_still_warns(planted_recording):
    # A 0/1 training mask that leaves out the last two minutes.
    weights = (planted_recording["position_time"] < _DURATION - 120.0).astype(float)
    _, caught = _fit(planted_recording, weights)
    messages = _stationarity_warnings(caught)
    assert len(messages) == 1
    assert "electrode 0:" in messages[0]
    assert "electrode 1" not in messages[0]
    assert "between 5:00 and 6:00" in messages[0]


def test_clean_recording_does_not_warn():
    _, caught = _fit(_simulate_tetrodes())
    assert _stationarity_warnings(caught) == []


def test_slow_drift_the_mixture_follows_does_not_warn():
    # Every unit's amplitude grows by 40% over the 15 minutes; each component's
    # covariance spreads along its template to cover it.
    _, caught = _fit(_simulate_tetrodes(gain_drift=0.4))
    assert _stationarity_warnings(caught) == []


def test_groups_with_few_spikes_per_block_neither_warn_nor_fail():
    # 40 minutes at 0.45 Hz per group: blocks hold about 27 spikes, many under
    # the 30 a block needs, and with about 1,100 spikes in a group only one
    # lies beyond its cut, so even the 20 planted distant spikes cannot flag.
    recording = _simulate_tetrodes(
        duration=2400.0, unit_peak_rate=0.0, unit_base_rate=0.15, n_planted=20
    )
    model, caught = _fit(recording)
    assert _stationarity_warnings(caught) == []
    assert all(mixture is not None for mixture in model["mark_mixtures"])


# Wall-clock entries of the fit's EM diagnostics: they differ between any two fits.
_WALL_CLOCK_KEYS = {"train_seconds", "validation_seconds"}


def _assert_identical(left: Any, right: Any, path: str = "model") -> None:
    """Bitwise equality of nested encoding-model values, wall-clock times aside."""
    if isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left.keys() - _WALL_CLOCK_KEYS:
            _assert_identical(left[key], right[key], f"{path}[{key!r}]")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for i, (a, b) in enumerate(zip(left, right, strict=True)):
            _assert_identical(a, b, f"{path}[{i}]")
    elif isinstance(left, ProbeMarkMixture):
        for field in left.__dataclass_fields__:
            _assert_identical(
                getattr(left, field), getattr(right, field), f"{path}.{field}"
            )
    elif isinstance(left, np.ndarray) or hasattr(left, "__array__"):
        a, b = np.asarray(left), np.asarray(right)
        assert a.dtype == b.dtype, path
        assert a.shape == b.shape, path
        assert np.array_equal(a, b, equal_nan=True), path
    elif isinstance(left, (int, float, str, bool, type(None))):
        assert left == right or (left != left and right != right), path


def test_fit_and_prediction_are_bitwise_identical_with_the_check(
    planted_recording, planted_fit, monkeypatch
):
    checked, caught = planted_fit
    assert len(_stationarity_warnings(caught)) == 1
    monkeypatch.setattr(
        clusterless_probe_mixture,
        "warn_on_transient_mark_blocks",
        lambda *args, **kwargs: None,
    )
    unchecked, caught_unchecked = _fit(planted_recording)
    assert _stationarity_warnings(caught_unchecked) == []

    skipped = {"environment", "emission_design_info"}
    _assert_identical(
        {k: v for k, v in checked.items() if k not in skipped},
        {k: v for k, v in unchecked.items() if k not in skipped},
    )
    decode_time = planted_recording["position_time"][::30]
    kwargs = {
        "position_time": planted_recording["position_time"],
        "position": planted_recording["position"],
        "spike_times": planted_recording["spike_times"],
        "spike_waveform_features": planted_recording["spike_waveform_features"],
        "time_edges": time_edges_from_centers(decode_time),
        "mark_reference": fit_mark_references(
            planted_recording["spike_waveform_features"], kernel_scale=1.0
        ),
        "is_local": False,
    }
    predicted = [
        np.asarray(predict_clusterless_probe_mixture_log_likelihood(**kwargs, **m))
        for m in (checked, unchecked)
    ]
    assert np.all(np.isfinite(predicted[0]))
    assert np.array_equal(predicted[0], predicted[1])


def _unit_gaussian_mixture() -> ProbeMarkMixture:
    """One standard-normal component on two channels: the distance is ``|m|^2``."""
    return ProbeMarkMixture(
        weights=np.array([1.0]),
        means=np.zeros((1, 2)),
        basis=np.eye(2)[None],
        basis_variances=np.ones((1, 2)),
        support_indices=np.array([[0, 1]], dtype=np.int32),
        support_mask=np.ones((1, 2), dtype=bool),
        noise_variance=np.ones(2),
        background_mean=np.zeros(2),
        noise_whitener=None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(1, dtype=np.int32),
    )


def _marks_at_distances(rng: np.random.Generator, d2: np.ndarray) -> np.ndarray:
    """Two-channel marks whose squared norms are ``d2``."""
    angle = rng.uniform(0.0, 2.0 * np.pi, len(d2))
    return np.sqrt(d2)[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])


def _clean_blocks(
    rng: np.random.Generator, n_blocks: int, per_block: int
) -> tuple[np.ndarray, np.ndarray]:
    """Spike times filling ``n_blocks`` blocks and distances below 10."""
    times = np.concatenate(
        [
            b * BLOCK_SECONDS + rng.uniform(0.0, BLOCK_SECONDS, per_block)
            for b in range(n_blocks)
        ]
    )
    return times, rng.uniform(0.0, 10.0, len(times))


def _blocks(
    rng: np.random.Generator,
    times: np.ndarray,
    d2: np.ndarray,
    training_seconds: np.ndarray,
) -> list[TransientMarkBlock]:
    order = np.argsort(times)
    return transient_mark_blocks(
        times[order],
        _marks_at_distances(rng, d2[order]),
        _unit_gaussian_mixture(),
        training_seconds,
    )


def test_block_counts_and_tail_probabilities_match_the_binomial():
    rng = np.random.default_rng(1)
    # 500 spikes per 30 s, under the 600 scored per 30 s: every spike counts.
    times, d2 = _clean_blocks(rng, 12, 1000)
    # Block 3 gets 20 extra spikes at distances above every clean one.
    times = np.concatenate([times, 3 * BLOCK_SECONDS + rng.uniform(0, 60, 20)])
    d2 = np.concatenate([d2, 1e4 + np.arange(20.0)])

    blocks = _blocks(rng, times, d2, np.full(12, BLOCK_SECONDS))

    # Of 12,020 distances the cut is the 12,008th smallest (the first whose
    # cumulative count reaches 0.999 of the total), so the 12 largest, all
    # planted in block 3, lie beyond it.
    n_beyond = len(d2) - int(np.ceil(0.999 * len(d2)))
    assert n_beyond == 12
    assert blocks == [
        TransientMarkBlock(
            start=3 * BLOCK_SECONDS,
            stop=4 * BLOCK_SECONDS,
            n_scored=1020,
            n_beyond=12,
            expected=approx(1020 * 0.001, FLOAT64_ROUNDING),
            tail_probability=approx(binom.sf(11, 1020, 0.001), FLOAT64_RELATIVE),
        )
    ]
    assert blocks[0].tail_probability < PLANTED_BLOCK_TAIL_PROBABILITY_MAX

    # The same block with under half its time in training is not scored.
    training_seconds = np.full(12, BLOCK_SECONDS)
    training_seconds[3] = 25.0
    assert _blocks(rng, times, d2, training_seconds) == []


def test_blocks_with_under_30_spikes_are_not_scored():
    rng = np.random.default_rng(2)
    times, d2 = _clean_blocks(rng, 11, 1000)
    # Block 11 holds only 25 spikes, all beyond every clean distance: the
    # spikes beyond the cut are all there, but the block is too small to test.
    times = np.concatenate([times, 11 * BLOCK_SECONDS + rng.uniform(0, 60, 25)])
    d2 = np.concatenate([d2, 1e4 + np.arange(25.0)])
    assert _blocks(rng, times, d2, np.full(12, BLOCK_SECONDS)) == []


def test_groups_with_under_1000_training_spikes_are_not_scored():
    rng = np.random.default_rng(3)
    times, d2 = _clean_blocks(rng, 3, 300)
    times = np.concatenate([times, rng.uniform(0, 60, 40)])
    d2 = np.concatenate([d2, 1e4 + np.arange(40.0)])
    assert len(times) < 1000
    assert _blocks(rng, times, d2, np.full(3, BLOCK_SECONDS)) == []


def test_busy_blocks_score_at_most_600_spikes_per_30_s():
    rng = np.random.default_rng(4)
    times, d2 = _clean_blocks(rng, 30, 1000)
    # Block 5 holds 2,000 spikes, 60 of them distant; 1,200 are scored. With
    # 31,000 spikes in all, about 31 (by subsampling weight) lie beyond the
    # cut, enough to flag a block of 1,200.
    times = np.concatenate(
        [
            times,
            5 * BLOCK_SECONDS + rng.uniform(0, 60, 940),
            5 * BLOCK_SECONDS + rng.uniform(0, 60, 60),
        ]
    )
    d2 = np.concatenate([d2, rng.uniform(0.0, 10.0, 940), 1e4 + np.arange(60.0)])

    blocks = _blocks(rng, times, d2, np.full(30, BLOCK_SECONDS))

    assert len(blocks) == 1
    block = blocks[0]
    assert (block.start, block.n_scored) == (5 * BLOCK_SECONDS, 1200)
    assert block.expected == approx(1.2, FLOAT64_ROUNDING)
    assert block.n_beyond > 0
    assert block.tail_probability == approx(
        binom.sf(block.n_beyond - 1, 1200, 0.001), FLOAT64_RELATIVE
    )


def test_unequal_rates_within_a_block_count_the_scored_spikes_beyond_the_cut():
    rng = np.random.default_rng(5)
    # 11 clean blocks of 500 spikes per 30 s (all scored), distances below 10.
    times, d2 = _clean_blocks(rng, 11, 1000)
    # Block 11: its first 30 s holds 18,000 spikes (600 scored, each standing
    # for 30) and its second 30 s holds 600 (all scored). Its clean distances
    # are below 5, so none of them is beyond the cut; 12 of the second 30 s's
    # spikes are distant.
    start = 11 * BLOCK_SECONDS
    times = np.concatenate(
        [
            times,
            start + rng.uniform(0.0, 30.0, 18_000),
            start + 30.0 + rng.uniform(0.0, 30.0, 600),
        ]
    )
    d2 = np.concatenate(
        [d2, rng.uniform(0.0, 5.0, 18_000 + 588), 1e4 + np.arange(12.0)]
    )

    blocks = _blocks(rng, times, d2, np.full(12, BLOCK_SECONDS))

    # Exactly the 12 distant spikes are scored and beyond the cut. They are
    # 12 of 1,200 scored spikes, whatever share of the block's 18,600 spikes
    # they stand for.
    assert blocks == [
        TransientMarkBlock(
            start=start,
            stop=start + BLOCK_SECONDS,
            n_scored=1200,
            n_beyond=12,
            expected=approx(1.2, FLOAT64_ROUNDING),
            tail_probability=approx(binom.sf(11, 1200, 0.001), FLOAT64_RELATIVE),
        )
    ]


def test_training_seconds_by_block_splits_a_held_position_across_blocks():
    # Tracking starts 100 s into the encoding range, so the first sample's
    # position is held over (0, 100) and its exposure covers blocks 0 and 1.
    position_time = 100.0 + 0.1 * np.arange(1001)
    support = EncodingSupport(
        position_time, np.zeros(len(position_time)), encoding_time_range=(0.0, 200.0)
    )
    assert support.exposure[0] > BLOCK_SECONDS

    seconds = training_seconds_by_block(
        support, np.ones(len(position_time), dtype=bool)
    )

    np.testing.assert_allclose(seconds, [60.0, 60.0, 60.0, 20.0], **FLOAT64_ROUNDING)

    # Training from the sample at 150 s on: the samples either side of 150 s
    # share the 0.1 s between them, half of it training.
    is_training = position_time >= 150.0
    seconds = training_seconds_by_block(support, is_training)
    np.testing.assert_allclose(seconds, [0.0, 0.0, 30.05, 20.0], **FLOAT64_ROUNDING)
    np.testing.assert_allclose(
        seconds.sum(), support.exposure[is_training].sum(), **FLOAT64_RELATIVE
    )


def test_training_seconds_by_block_integrates_sparse_samples_across_blocks():
    # Three samples in one tracking interval; the last is not training, so the
    # training share falls linearly from 1 at 50 s to 0 at 130 s.
    support = EncodingSupport(
        np.array([0.0, 50.0, 130.0]),
        np.zeros(3),
        valid_position_intervals=[[0.0, 130.0]],
    )
    is_training = np.array([True, True, False])

    seconds = training_seconds_by_block(support, is_training)

    # Block 0 (0-60 s): 50 + (10 - 10**2 / 160); block 1 (60-120 s):
    # 60 - (70**2 - 10**2) / 160; block 2 (120-130 s): 10 - (80**2 - 70**2) / 160.
    np.testing.assert_allclose(seconds, [59.375, 30.0, 0.625], **EXACT)
    np.testing.assert_allclose(
        seconds.sum(), support.exposure[is_training].sum(), **FLOAT64_RELATIVE
    )


def test_training_seconds_by_block_leaves_untracked_gaps_out():
    # Two tracking intervals with 90 s between them: block 1 (60-120 s) holds
    # 10 s of the second interval only.
    position_time = np.concatenate(
        [np.arange(0.0, 20.5, 0.5), np.arange(110.0, 180.5, 0.5)]
    )
    support = EncodingSupport(
        position_time,
        np.zeros(len(position_time)),
        valid_position_intervals=[[0.0, 20.0], [110.0, 180.0]],
    )

    seconds = training_seconds_by_block(
        support, np.ones(len(position_time), dtype=bool)
    )

    np.testing.assert_allclose(seconds, [20.0, 10.0, 60.0], **FLOAT64_ROUNDING)


def test_device_distances_share_a_kernel_and_bound_its_rows(monkeypatch):
    """The device scores electrodes of any spike count in full blocks, so 40,
    130 and 260 spikes compile one kernel. Blocks hold fewer rows where a
    (rows, components, local width) array would exceed
    ``_POSITION_FREE_ARRAY_BYTES``; the distances are the host's."""
    cpm = clusterless_probe_mixture
    rng = np.random.default_rng(0)
    n_channels, n_padded_components = 4, 6
    support = np.tile(np.arange(n_channels, dtype=np.int32), (2, 1))
    mixture = ProbeMarkMixture(
        weights=np.array([0.3, 0.7]),
        means=rng.normal(0.0, 10.0, support.shape),
        basis=np.tile(np.eye(n_channels), (2, 1, 1)),
        basis_variances=rng.uniform(1.0, 4.0, support.shape),
        support_indices=support,
        support_mask=np.ones(support.shape, dtype=bool),
        noise_variance=np.ones(n_channels),
        background_mean=np.zeros(n_channels),
        noise_whitener=None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=support[:, 0],
    )
    marks = rng.normal(0.0, 10.0, (260, n_channels))
    kernel = cpm._best_component_distance_block
    rows = []

    def spy(marks_block, *args, **kwargs):
        rows.append(len(marks_block))
        return kernel(marks_block, *args, **kwargs)

    monkeypatch.setattr(cpm, "_best_component_distance_block", spy)
    monkeypatch.setattr(cpm, "_POSITION_FREE_BLOCK", 512)
    # One byte under the array of 256 rows.
    monkeypatch.setattr(
        cpm,
        "_POSITION_FREE_ARRAY_BYTES",
        8 * 256 * n_padded_components * n_channels - 1,
    )
    kernel.clear_cache()
    for n in (40, 130, 260):
        np.testing.assert_allclose(
            _best_component_distance_device(
                mixture, marks[:n], n_padded_components=n_padded_components
            ),
            _best_component_distance(mixture, marks[:n]),
            **FLOAT64_RELATIVE,
        )
    assert rows == [128] * (1 + 2 + 3)
    assert kernel._cache_size() == 1


@pytest.mark.parametrize(
    "distance",
    [
        _best_component_distance,
        partial(_best_component_distance_device, n_padded_components=2),
        partial(_best_component_distance_device, n_padded_components=7),
    ],
    ids=["host", "device", "device, padded components"],
)
@pytest.mark.parametrize(
    ("support_size", "rank", "with_whitener"),
    [(6, 6, False), (3, 3, False), (6, 2, False), (3, 2, True)],
    ids=["full support", "local supports", "low rank", "local, low rank, whitened"],
)
def test_distance_is_the_mahalanobis_distance_to_the_best_component(
    support_size, rank, with_whitener, distance
):
    rng = np.random.default_rng(7)
    n_channels = 6
    support = (
        np.tile(np.arange(n_channels), (2, 1))
        if support_size == n_channels
        else np.array([[0, 1, 2], [3, 4, 5]])
    )
    weights = np.array([0.02, 0.98])
    noise_variance = rng.uniform(1.0, 4.0, n_channels)
    background_mean = rng.normal(0.0, 2.0, n_channels)
    means = rng.normal(0.0, 10.0, (2, support_size))
    basis = np.stack(
        [np.linalg.qr(rng.normal(size=(support_size, rank)))[0] for _ in range(2)]
    )
    basis_variances = rng.uniform(0.3, 12.0, (2, rank))
    if with_whitener:
        raw = rng.normal(size=(n_channels, n_channels))
        eigenvalues, eigenvectors = np.linalg.eigh(
            raw @ raw.T / n_channels + 0.5 * np.eye(n_channels)
        )
        whitener = (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T
        unwhitener = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
        log_det_whitener = -0.5 * float(np.sum(np.log(eigenvalues)))
    else:
        whitener, unwhitener, log_det_whitener = None, np.eye(n_channels), 0.0
    mixture = ProbeMarkMixture(
        weights=weights,
        means=means,
        basis=basis,
        basis_variances=basis_variances,
        support_indices=support.astype(np.int32),
        support_mask=np.ones(support.shape, dtype=bool),
        noise_variance=noise_variance,
        background_mean=background_mean,
        noise_whitener=whitener,
        log_det_whitener=log_det_whitener,
        contact_positions=None,
        component_peak_channels=support[:, 0].astype(np.int32),
    )

    # Each component as a Gaussian over all channels in mark units: on its
    # support D^(1/2) [I + Q diag(lambda - 1) Q^T] D^(1/2) with D the noise
    # variances, off it the background mean and noise variance, then unwhitened.
    dense_means, dense_covariances = [], []
    for k in range(2):
        mean = background_mean.copy()
        mean[support[k]] = means[k]
        scaled_basis = np.sqrt(noise_variance[support[k]])[:, None] * basis[k]
        covariance = np.diag(noise_variance)
        covariance[np.ix_(support[k], support[k])] += (
            scaled_basis @ np.diag(basis_variances[k] - 1.0) @ scaled_basis.T
        )
        dense_means.append(mean @ unwhitener)
        dense_covariances.append(unwhitener.T @ covariance @ unwhitener)
    marks = np.concatenate(
        [
            rng.multivariate_normal(mean, 4.0 * covariance, size=200)
            for mean, covariance in zip(dense_means, dense_covariances, strict=True)
        ]
    )
    best = np.argmax(
        np.column_stack(
            [
                np.log(weight) + multivariate_normal.logpdf(marks, mean, covariance)
                for weight, mean, covariance in zip(
                    weights, dense_means, dense_covariances, strict=True
                )
            ]
        ),
        axis=1,
    )
    assert set(best.tolist()) == {0, 1}
    residual = marks - np.asarray(dense_means)[best]
    precision = np.linalg.inv(np.asarray(dense_covariances))[best]
    expected = np.einsum("si,sij,sj->s", residual, precision, residual)

    np.testing.assert_allclose(distance(mixture, marks), expected, **FLOAT64_ROUNDING)


def test_device_distance_flags_the_blocks_the_host_distance_flags(
    planted_recording, planted_fit
):
    """On an accelerator the fit passes the device distances
    (``_best_component_distance_device``), computed there in float64 by the
    fit's density kernel, on the same scored spikes: they agree with the
    host's to float64 rounding, and every electrode's flagged blocks (the
    planted minute's on electrode 0) are the host's, counts and tail
    probabilities included. The device kernel runs on whatever JAX's default
    device is."""
    model, _ = planted_fit
    device_distance = partial(
        _best_component_distance_device,
        n_padded_components=max(m.n_components for m in model["mark_mixtures"]),
    )
    flagged = {}
    for on_accelerator, distance in (
        (False, _best_component_distance),
        (True, device_distance),
    ):
        flagged[on_accelerator] = [
            transient_mark_blocks(
                times - planted_recording["position_time"][0],
                marks,
                mixture,
                np.full(15, BLOCK_SECONDS),
                distance,
            )
            for times, marks, mixture in zip(
                planted_recording["spike_times"],
                planted_recording["spike_waveform_features"],
                model["mark_mixtures"],
                strict=True,
            )
        ]
    assert [len(blocks) for blocks in flagged[False]] == [1, 0]
    assert flagged[True] == flagged[False]
    for marks, mixture in zip(
        planted_recording["spike_waveform_features"],
        model["mark_mixtures"],
        strict=True,
    ):
        np.testing.assert_allclose(
            device_distance(mixture, marks),
            _best_component_distance(mixture, marks),
            **FLOAT64_ROUNDING,
        )


def test_the_fit_checks_with_the_device_distance_on_an_accelerator(
    planted_recording, monkeypatch
):
    """Where JAX's default device is an accelerator (forced on the CPU), the
    fit passes the check its device distances, and the planted minute is
    still the one block flagged."""
    scored = []
    device_distance = clusterless_probe_mixture._best_component_distance_device

    def recording_distance(mixture, marks, **kwargs):
        scored.append(len(marks))
        return device_distance(mixture, marks, **kwargs)

    monkeypatch.setattr(
        clusterless_probe_mixture, "_default_device_is_accelerator", lambda: True
    )
    monkeypatch.setattr(
        clusterless_probe_mixture,
        "_best_component_distance_device",
        recording_distance,
    )
    _, caught = _fit(planted_recording)

    assert len(scored) == len(planted_recording["spike_times"])
    messages = _stationarity_warnings(caught)
    assert len(messages) == 1
    assert "electrode 0:" in messages[0]
    assert "electrode 1" not in messages[0]


def test_an_error_inside_the_check_warns_and_keeps_the_fit(
    planted_recording, monkeypatch
):
    def failing_check(*args, **kwargs):
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(_mark_stationarity, "transient_mark_blocks", failing_check)

    model, caught = _fit(planted_recording)

    assert all(mixture is not None for mixture in model["mark_mixtures"])
    messages = [str(w) for w in caught if isinstance(w, DataQualityWarning)]
    assert len(messages) == 1
    assert "mark-stationarity check could not run" in messages[0]
    assert "RuntimeError: boom" in messages[0]
    assert "fit is not affected" in messages[0]
