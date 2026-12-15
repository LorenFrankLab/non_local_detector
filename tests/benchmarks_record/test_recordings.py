import dataclasses

import numpy as np
import pytest
from record import recordings


@pytest.mark.parametrize("n_bins", [5, 6, 9, 11, 13, 10_001])
def test_split_rows_never_overlap_and_cover_every_row(n_bins):
    fit, heldout = recordings.split_rows(n_bins)
    assert fit.start == 0
    assert fit.stop == heldout.start
    assert heldout.stop == n_bins
    assert set(range(n_bins)) == set(range(fit.start, fit.stop)) | set(
        range(heldout.start, heldout.stop)
    )
    assert not set(range(fit.start, fit.stop)) & set(range(heldout.start, heldout.stop))
    # The held-out part is the last fifth, rounded up to whole bins.
    assert heldout.stop - heldout.start == n_bins - (4 * n_bins) // 5


@pytest.fixture(scope="module")
def simulated():
    return recordings.load("simulated_clusterless", None)


def test_fit_inputs_hold_no_held_out_data(simulated):
    edges = recordings.time_edges(simulated.position_time)
    n_bins = len(edges) - 1
    assert n_bins % 5 != 0  # the split must round, not divide exactly
    fit_rows, heldout_rows = recordings.split_rows(n_bins)
    fit = recordings.fit_inputs(simulated, edges, fit_rows)
    heldout = recordings.decode_inputs(simulated, edges, heldout_rows)
    boundary = edges[heldout_rows.start]

    fit_spikes = np.concatenate(fit["spike_times"])
    heldout_spikes = np.concatenate(heldout["spike_times"])
    assert fit_spikes.max() < boundary
    assert heldout_spikes.min() >= boundary
    assert np.all(fit["position_time"] < boundary)
    assert len(fit["is_training"]) == len(fit["position_time"])
    # Marks travel with their spikes.
    for times, marks in zip(
        fit["spike_times"], fit["spike_waveform_features"], strict=True
    ):
        assert len(times) == len(marks)
    # Together the two parts hold every spike inside the decode grid once.
    inside = [
        times[(times >= edges[0]) & (times < edges[-1])]
        for times in simulated.spike_times
    ]
    assert len(fit_spikes) + len(heldout_spikes) == sum(map(len, inside))
    np.testing.assert_array_equal(
        heldout["time_edges"], edges[heldout_rows.start : heldout_rows.stop + 1]
    )


def test_decode_tracking_covers_every_bin_center(simulated):
    edges = recordings.time_edges(simulated.position_time)
    _, heldout_rows = recordings.split_rows(len(edges) - 1)
    heldout = recordings.decode_inputs(simulated, edges, heldout_rows)
    centers = (heldout["time_edges"][:-1] + heldout["time_edges"][1:]) / 2
    assert heldout["position_time"][0] <= centers[0]
    assert heldout["position_time"][-1] >= centers[-1]


def test_time_edges_are_uniform_at_the_sampling_frequency(simulated):
    edges = recordings.time_edges(simulated.position_time)
    np.testing.assert_allclose(
        np.diff(edges), 1 / recordings.SAMPLING_FREQUENCY, rtol=1e-9
    )
    assert edges[0] == simulated.position_time[0]
    assert edges[-1] <= simulated.position_time[-1]


def test_simulated_recordings_are_deterministic():
    first = recordings.load("simulated_sorted", None)
    second = recordings.load("simulated_sorted", None)
    assert first.sha256 == second.sha256
    assert first.spike_waveform_features is None
    assert len(first.spike_times) <= 30


@pytest.mark.parametrize("environment", ["track", "2d"])
def test_place_bin_size_is_the_cases_else_the_recordings(simulated, environment):
    assert simulated.place_bin_size is not None
    own = recordings.environment_kwargs(simulated, environment, None)
    assert own["place_bin_size"] == simulated.place_bin_size
    given = recordings.environment_kwargs(simulated, environment, 5.0)
    assert given["place_bin_size"] == 5.0
    without = dataclasses.replace(simulated, place_bin_size=None)
    assert (
        recordings.environment_kwargs(without, environment, 3.0)["place_bin_size"]
        == 3.0
    )
    with pytest.raises(ValueError, match="place_bin_size"):
        recordings.environment_kwargs(without, environment, None)
