"""The probe mixture scores every electrode's spikes in one compiled pass.

Electrodes of different channel counts share the pass: the narrower one's
channels are padded and masked out. Its spike terms must equal each
electrode's own density, computed in float64 on the host.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector import time_edges_from_centers
from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    electrode_component_log_rates,
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.common import LOG_RATE_EPS_HZ
from non_local_detector.likelihoods.mark_reference import (
    background_log_intensity,
    fit_mark_references,
)
from tests.conftest import FLOAT32_ROUNDING
from tests.likelihoods.conftest import assert_passes_score_as_one, count_compilations
from tests.likelihoods.test_clusterless_probe_mixture import (
    _make_dense_probe_recording,
)

# The simulated shanks have no measured noise; the warning asking for it is
# incidental here.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Clusterless probe mixture. electrodes .* no noise_covariances:UserWarning"
)

# Two shanks of 16 and 12 channels on the same track and clock.
_CHANNELS = (16, 12)


@pytest.fixture(scope="module")
def two_shanks():
    shanks = [
        _make_dense_probe_recording(
            n_channels=n_channels, n_units=4, duration=12.0, seed=seed
        )
        for seed, n_channels in enumerate(_CHANNELS, start=40)
    ]
    first = shanks[0]
    return {
        "environment": first["environment"],
        "position_time": first["position_time"],
        "position": first["position"],
        "spike_times": [s["spike_times"][0] for s in shanks],
        "spike_waveform_features": [s["spike_waveform_features"][0] for s in shanks],
        "contact_positions": [s["contact_positions"][0] for s in shanks],
    }


_FITS: dict[tuple[str, float | None, str | None], dict] = {}


def _encoding(
    recording, support: str, tail_df: float | None, rate_map_basis: str | None = None
) -> dict:
    """A fit with local (8-channel) or full supports, cached across tests."""
    key = (support, tail_df, rate_map_basis)
    if key not in _FITS:
        _FITS[key] = fit_clusterless_probe_mixture_encoding_model(
            recording["position_time"],
            recording["position"],
            recording["spike_times"],
            recording["spike_waveform_features"],
            recording["environment"],
            contact_positions=recording["contact_positions"],
            max_local_channels=8 if support == "local" else max(_CHANNELS),
            neighborhood_radius=None if support == "local" else 1e6,
            covariance_rank=3,
            tail_df=tail_df,
            n_mark_components=6,
            n_em_iterations=2,
            em_validation_blocks=0,
            spike_block_size=64,
            rate_map_basis=rate_map_basis,
            disable_progress_bar=True,
        )
        mixtures = _FITS[key]["mark_mixtures"]
        assert [m.n_channels for m in mixtures] == list(_CHANNELS)
        assert all(m.all_full_support == (support == "full") for m in mixtures)
    return _FITS[key]


def _decoding_spikes(recording):
    """A 4 s window with 5 spikes on the first shank and every spike on the second."""
    time = recording["position_time"]
    lo, hi = time[200], time[600]
    spike_times, features = [], []
    for electrode, (times, marks) in enumerate(
        zip(
            recording["spike_times"],
            recording["spike_waveform_features"],
            strict=True,
        )
    ):
        inside = np.flatnonzero((times >= lo) & (times < hi))
        if electrode == 0:
            inside = inside[:5]
        spike_times.append(times[inside])
        features.append(marks[inside])
    return spike_times, features, time_edges_from_centers(time[200:600])


def _predict(recording, encoding, spike_times, features, edges, reference, **kwargs):
    return np.array(
        predict_clusterless_probe_mixture_log_likelihood(
            recording["position_time"],
            recording["position"],
            spike_times,
            features,
            time_edges=edges,
            mark_reference=reference,
            **{**encoding, **kwargs},
        )
    )


@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("max_candidates", [None, 3])
@pytest.mark.parametrize(
    ("support", "tail_df"), [("local", None), ("local", 6.0), ("full", None)]
)
def test_shanks_of_different_channel_counts_match_their_own_densities(
    two_shanks, support, tail_df, max_candidates, is_local
):
    """Each spike adds its own mixture's float64 intensity, with or without
    candidates, although the 12-channel shank is padded to 16 channels."""
    recording = two_shanks
    encoding = _encoding(recording, support, tail_df)
    spike_times, features, edges = _decoding_spikes(recording)
    reference = fit_mark_references(
        recording["spike_waveform_features"], kernel_scale=1.0
    )
    options = {"is_local": is_local, "max_candidate_components": max_candidates}
    result = _predict(
        recording, encoding, spike_times, features, edges, reference, **options
    )
    # Without spikes: the expected counts and background alone.
    expected = _predict(
        recording,
        encoding,
        [t[:0] for t in spike_times],
        [f[:0] for f in features],
        edges,
        reference,
        **options,
    )
    if is_local:
        expected = expected[:, 0]
    durations = np.diff(edges)
    for electrode, mixture in enumerate(encoding["mark_mixtures"]):
        marks = features[electrode]
        log_density = mixture.log_component_density(marks)
        if max_candidates is not None:
            table, valid = mixture.candidate_table(max_candidates)
            peaks = mixture.peak_channels(marks)
            is_candidate = np.zeros_like(log_density, dtype=bool)
            for spike, peak in enumerate(peaks):
                is_candidate[spike, table[peak][valid[peak]]] = True
            log_density = np.where(is_candidate, log_density, -np.inf)
        background = np.asarray(
            background_log_intensity(reference[electrode], marks, LOG_RATE_EPS_HZ)
        )
        if is_local:
            positions = np.interp(
                spike_times[electrode],
                recording["position_time"],
                recording["position"][:, 0],
            )[:, None]
            log_rates = electrode_component_log_rates(encoding, electrode, positions)
            terms = np.logaddexp(logsumexp(log_density + log_rates, axis=1), background)
        else:
            log_rates = np.asarray(encoding["log_rate_maps"][electrode], float)
            terms = np.logaddexp(
                logsumexp(log_density[:, None, :] + log_rates[None], axis=2),
                background[:, None],
            )
        rows = np.searchsorted(edges, spike_times[electrode], side="right") - 1
        log_durations = np.log(durations[rows])
        np.add.at(
            expected,
            rows,
            terms + (log_durations if is_local else log_durations[:, None]),
        )
    if is_local:
        result = result[:, 0]
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, expected, **FLOAT32_ROUNDING)

    # Chunks of rows score each spike as the whole does.
    n_rows = len(edges) - 1
    chunks = np.concatenate(
        [
            _predict(
                recording,
                encoding,
                spike_times,
                features,
                edges,
                reference,
                row_slice=slice(start, min(start + 150, n_rows)),
                **options,
            )
            for start in range(0, n_rows, 150)
        ]
    )
    np.testing.assert_allclose(
        chunks[:, 0] if is_local else chunks, result, **FLOAT32_ROUNDING
    )


def test_shanks_of_different_channel_counts_share_one_compiled_pass(two_shanks):
    """A kernel per shank compiled once per padded spike count and channel
    count; one pass per path serves both shanks, and chunks of one row count
    with different spike counts."""
    recording = two_shanks
    encoding = _encoding(recording, "local", None)
    spike_times, features, edges = _decoding_spikes(recording)
    reference = fit_mark_references(
        recording["spike_waveform_features"], kernel_scale=1.0
    )
    kernels = (cpm._add_probe_intensities, cpm._add_probe_local_terms)
    for kernel in kernels:
        kernel.clear_cache()
    half = (len(edges) - 1) // 2
    for is_local in (False, True):
        for rows in (slice(0, half), slice(half, 2 * half)):
            _predict(
                recording,
                encoding,
                spike_times,
                features,
                edges,
                reference,
                is_local=is_local,
                row_slice=rows,
            )
    assert [kernel._cache_size() for kernel in kernels] == [1, 1]


@pytest.mark.parametrize("rate_map_basis", ["spline", "eigenmodes"])
def test_local_predictions_of_new_spike_counts_compile_nothing(
    two_shanks, rate_map_basis
):
    """The rate-map basis at each decoding spike is evaluated on the host, so
    local predictions whose shanks have new spike counts, in blocks of the
    same shape, compile nothing, eager operations included."""
    recording = two_shanks
    encoding = _encoding(recording, "local", None, rate_map_basis)
    spike_times, features, edges = _decoding_spikes(recording)
    reference = fit_mark_references(
        recording["spike_waveform_features"], kernel_scale=1.0
    )

    def predict(n_dropped: int) -> np.ndarray:
        # The second shank's last spikes dropped.
        stop = len(spike_times[1]) - n_dropped
        return _predict(
            recording,
            encoding,
            [spike_times[0], spike_times[1][:stop]],
            [features[0], features[1][:stop]],
            edges,
            reference,
            is_local=True,
        )

    predict(0)
    with count_compilations() as compiled:
        for n_dropped in (1, 2, 3):
            assert np.all(np.isfinite(predict(n_dropped)))
    assert compiled == []


@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("max_candidates", [None, 3])
def test_passes_of_a_bounded_spike_count_score_as_one(
    two_shanks, max_candidates, is_local, monkeypatch
):
    """A call whose spikes exceed the pass size is scored in passes of one
    compiled shape, which add every spike as the one pass does."""
    recording = two_shanks
    encoding = _encoding(recording, "local", None)
    spike_times, features, edges = _decoding_spikes(recording)
    reference = fit_mark_references(
        recording["spike_waveform_features"], kernel_scale=1.0
    )
    options = {
        "is_local": is_local,
        "max_candidate_components": max_candidates,
        "spike_block_size": 16,
    }
    kernel = cpm._add_probe_local_terms if is_local else cpm._add_probe_intensities
    assert_passes_score_as_one(
        monkeypatch,
        kernel,
        lambda: _predict(
            recording, encoding, spike_times, features, edges, reference, **options
        ),
    )
