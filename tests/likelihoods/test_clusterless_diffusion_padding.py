"""Padded, compiled clusterless diffusion kernels share executables across sizes."""

import numpy as np
import pytest

from non_local_detector import time_edges_from_centers
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_diffusion
from non_local_detector.likelihoods.clusterless_diffusion import (
    _dense_kernel_fits,
    _electrode_layout,
    _source_tile_size,
    fit_clusterless_diffusion_encoding_model,
    predict_clusterless_diffusion_log_likelihood,
)
from non_local_detector.likelihoods.common import (
    padded_spike_count,
)
from tests.conftest import FLOAT32_ROUNDING
from tests.likelihoods.conftest import training_mark_references

# Fits under different memory budgets group the float32 sums differently:
# 9.3e-6 at magnitudes up to 22 (0.47 of FLOAT32_ROUNDING here, too close to it
# for that default).
MEMORY_BUDGET_RTOL = 1e-5
# Ground intensities as fractions of the peak: 5e-7 (0.50 of FLOAT32_ROUNDING
# here, too close to it for that default).
PEAK_FRACTION_ATOL = 1e-5


@pytest.fixture(scope="module")
def nearby_sizes_recording():
    """Two electrodes whose encoding and decoding counts differ but pad alike."""
    rng = np.random.default_rng(12)
    position_time = np.arange(0, 20.0, 1 / 30)
    position = (50 + 45 * np.sin(position_time / 3))[:, None]
    env = Environment(place_bin_size=2.0, position_range=((0.0, 100.0),))
    env = env.fit_place_grid(position, infer_track_interior=False)
    encoding_times = [np.sort(rng.uniform(0, 20, n)) for n in (200, 210)]
    encoding_features = [rng.normal(0, 30, (len(t), 4)) for t in encoding_times]
    encoding = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        encoding_times,
        encoding_features,
        env,
        position_std=6.0,
        waveform_std=24.0,
        block_size=16,
        disable_progress_bar=True,
    )
    decode_times = [np.sort(rng.uniform(0, 2, n)) for n in (40, 45)]
    decode_features = [rng.normal(0, 30, (len(t), 4)) for t in decode_times]
    time_edges = time_edges_from_centers(np.arange(0, 2.0 + 1e-9, 0.02))
    mark_reference = training_mark_references(
        position_time, encoding_times, encoding_features, 24.0, position=position
    )
    return (
        position_time,
        position,
        encoding,
        mark_reference,
        decode_times,
        decode_features,
        time_edges,
    )


@pytest.fixture(scope="module")
def encoding_recording():
    """Three electrodes whose spikes fall in very different numbers of bins."""
    rng = np.random.default_rng(3)
    position_time = np.arange(0, 20.0, 1 / 30)
    position = (50 + 45 * np.sin(position_time / 3))[:, None]
    env = Environment(place_bin_size=2.0, position_range=((0.0, 100.0),))
    env = env.fit_place_grid(position, infer_track_interior=False)
    spike_times = [np.sort(rng.uniform(0, 20, n)) for n in (5, 60, 300)]
    features = [rng.normal(0, 30, (len(t), 4)) for t in spike_times]
    return position_time, position, env, spike_times, features


def _fit_encoding(recording, **kwargs):
    position_time, position, env, spike_times, features = recording
    return fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        spike_times,
        features,
        env,
        position_std=6.0,
        waveform_std=24.0,
        disable_progress_bar=True,
        **kwargs,
    )


@pytest.fixture
def padded_tile_widths(monkeypatch):
    """The padded width of each kernel tile requested while the test runs."""
    widths: list[int] = []
    pad_sources = clusterless_diffusion._pad_sources

    def recording_pad_sources(sources, n_padded):
        widths.append(int(n_padded))
        return pad_sources(sources, n_padded)

    monkeypatch.setattr(clusterless_diffusion, "_pad_sources", recording_pad_sources)
    return widths


def test_the_fit_tile_is_no_wider_than_the_grid(encoding_recording, padded_tile_widths):
    """With a memory budget that allows more kernel columns than the grid has
    bins, the fit and the ground intensity compute at most one column per bin."""
    _, _, env, _, _ = encoding_recording
    encoding = _fit_encoding(encoding_recording)
    clusterless_diffusion.electrode_ground_intensity(
        encoding, 0, env.place_bin_centers_
    )
    n_bins = encoding["occupancy"].shape[0]
    budget_tile = _source_tile_size(
        encoding["memory_budget"], n_bins, encoding["resolved_rank"]
    )
    assert budget_tile > n_bins
    # One tile for the fit's fields and one for the electrode's field.
    assert len(padded_tile_widths) == 2
    assert max(padded_tile_widths) <= n_bins


def test_the_fitted_model_does_not_depend_on_the_memory_budget(
    encoding_recording, padded_tile_widths
):
    """Diffusing the fit's fields in many small kernel tiles gives the same model,
    and the same per-electrode ground intensity, as the default budget."""
    default = _fit_encoding(encoding_recording)
    n_bins = default["occupancy"].shape[0]
    small_budget = 2 * 4 * 4 * (3 * n_bins + default["resolved_rank"])
    padded_tile_widths.clear()
    small = _fit_encoding(encoding_recording, memory_budget=small_budget)
    # The small budget streams the fit's fields in several tiles.
    assert len(padded_tile_widths) > 4
    assert set(padded_tile_widths) == {
        _source_tile_size(small_budget, n_bins, default["resolved_rank"])
    }

    for key in ("occupancy", "summed_ground_process_intensity"):
        assert np.all(np.isfinite(default[key])), key
        np.testing.assert_allclose(
            small[key], default[key], rtol=MEMORY_BUDGET_RTOL, err_msg=key
        )
    _, _, env, spike_times, _ = encoding_recording
    bin_centers = env.place_bin_centers_
    for electrode in range(len(spike_times)):
        default_intensity = clusterless_diffusion.electrode_ground_intensity(
            default, electrode, bin_centers
        )
        assert np.all(np.isfinite(default_intensity)), f"electrode {electrode}"
        assert default_intensity.max() > 0, f"electrode {electrode}"
        # The float32 kernel rounds relative to its peak, so the near-zero
        # intensity far from an electrode's few spikes is compared on the scale
        # of the largest intensity.
        peak = default_intensity.max()
        np.testing.assert_allclose(
            clusterless_diffusion.electrode_ground_intensity(
                small, electrode, bin_centers
            )
            / peak,
            default_intensity / peak,
            rtol=0,
            atol=PEAK_FRACTION_ATOL,
            err_msg=f"electrode {electrode}",
        )


@pytest.mark.slow
def test_fits_and_ground_intensities_share_one_compiled_kernel(encoding_recording):
    """Refits on a grid and every electrode's ground intensity, whatever its
    number of occupied bins, reuse one kernel executable."""
    kernel = clusterless_diffusion._kernel_columns
    kernel.clear_cache()
    for _ in range(2):
        encoding = _fit_encoding(encoding_recording)
    _, _, env, spike_times, _ = encoding_recording
    for electrode in range(len(spike_times)):
        clusterless_diffusion.electrode_ground_intensity(
            encoding, electrode, env.place_bin_centers_
        )
    assert kernel._cache_size() == 1


@pytest.mark.slow
def test_electrodes_with_nearby_sizes_share_compiled_kernels(nearby_sizes_recording):
    (
        position_time,
        position,
        encoding,
        mark_reference,
        decode_times,
        decode_features,
        time_edges,
    ) = nearby_sizes_recording
    n_bins = encoding["occupancy"].shape[0]
    tile_budget = _source_tile_size(
        encoding["memory_budget"], n_bins, encoding["resolved_rank"]
    )
    dense = _dense_kernel_fits(n_bins, encoding["memory_budget"])
    layouts = [
        _electrode_layout(bins, marks, weights, n_bins, tile_budget, dense=dense)
        for bins, marks, weights in zip(
            encoding["encoding_bin_indices"],
            encoding["encoding_marks"],
            encoding["encoding_weights"],
            strict=True,
        )
    ]
    # Different encoding and source counts, padded to the same shapes.
    assert [layout[0].shape for layout in layouts] == [layouts[0][0].shape] * 2
    assert [layout[2].shape for layout in layouts] == [layouts[0][2].shape] * 2
    assert [layout[4] for layout in layouts] == [layouts[0][4]] * 2
    assert padded_spike_count(40, 16) == padded_spike_count(45, 16)

    scorer = clusterless_diffusion._add_electrode_diffusion_terms
    scorer.clear_cache()
    for is_local in (False, True):
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            decode_times,
            decode_features,
            time_edges=time_edges,
            is_local=is_local,
            mark_reference=mark_reference,
            **encoding,
        )
    # One executable each for the non-local and local intensities.
    assert scorer._cache_size() == 2


@pytest.mark.parametrize("is_local", [False, True])
def test_a_smaller_memory_budget_only_changes_the_tiling(
    nearby_sizes_recording, is_local
):
    """Streamed kernel tiles and smaller spike blocks give the same likelihood
    as the default budget's dense kernel."""
    (
        position_time,
        position,
        encoding,
        mark_reference,
        decode_times,
        decode_features,
        time_edges,
    ) = nearby_sizes_recording
    n_bins = encoding["occupancy"].shape[0]
    small_budget = 2 * 4 * 4 * (3 * n_bins + encoding["resolved_rank"])
    assert _source_tile_size(small_budget, n_bins, encoding["resolved_rank"]) == 4
    assert _dense_kernel_fits(n_bins, encoding["memory_budget"])
    assert not _dense_kernel_fits(n_bins, small_budget)
    default, small = (
        np.asarray(
            predict_clusterless_diffusion_log_likelihood(
                position_time,
                position,
                decode_times,
                decode_features,
                time_edges=time_edges,
                is_local=is_local,
                mark_reference=mark_reference,
                **{**encoding, "memory_budget": budget},
            )
        )
        for budget in (encoding["memory_budget"], small_budget)
    )
    assert np.all(np.isfinite(default))
    np.testing.assert_allclose(small, default, **FLOAT32_ROUNDING)
