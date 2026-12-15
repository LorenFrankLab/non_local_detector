import dataclasses

import numpy as np
import pytest
from record import recordings


@pytest.mark.parametrize("n_bins", [5, 6, 13, 10_001, 709_321])
def test_every_bin_is_held_out_by_exactly_one_fold(n_bins):
    held_out = np.zeros(n_bins, dtype=int)
    folds = [recordings.heldout_rows(n_bins, f) for f in range(recordings.N_FOLDS)]
    for rows in folds:
        assert rows.stop > rows.start  # every fold holds something out
        held_out[rows] += 1
    np.testing.assert_array_equal(held_out, 1)
    # Contiguous fifths, in time order, of equal size to one bin.
    assert (folds[0].start, folds[-1].stop) == (0, n_bins)
    assert [f.start for f in folds[1:]] == [f.stop for f in folds[:-1]]
    sizes = {f.stop - f.start for f in folds}
    assert max(sizes) - min(sizes) <= 1


@pytest.fixture(scope="module")
def simulated():
    return recordings.load("simulated_clusterless", None)


@pytest.mark.parametrize("fold", range(recordings.N_FOLDS))
def test_no_training_sample_of_a_fold_is_in_its_held_out_bins(simulated, fold):
    edges = recordings.time_edges(simulated.position_time)
    rows = recordings.heldout_rows(len(edges) - 1, fold)
    fit = recordings.fit_inputs(simulated, edges, rows)
    time = fit["position_time"]
    inside = np.flatnonzero((time >= edges[rows.start]) & (time < edges[rows.stop]))
    held_out = np.zeros(len(time), dtype=bool)
    # The samples bracketing the first and last held-out spikes.
    held_out[max(inside[0] - 1, 0) : inside[-1] + 2] = True
    assert not np.any(fit["is_training"] & held_out)
    # Outside the held-out bins and their neighbours the speed rule decides.
    running = simulated.speed > recordings.SPEED_THRESHOLD
    np.testing.assert_array_equal(fit["is_training"][~held_out], running[~held_out])
    # A spike takes the weight interpolated from its bracketing samples.
    spikes = np.concatenate(fit["spike_times"])
    held_out_spikes = spikes[
        (spikes >= edges[rows.start]) & (spikes < edges[rows.stop])
    ]
    assert held_out_spikes.size
    weight = np.interp(held_out_spikes, time, fit["is_training"].astype(float))
    np.testing.assert_array_equal(weight, 0.0)
    # The fit gets the whole recording; marks travel with their spikes.
    np.testing.assert_array_equal(time, simulated.position_time)
    assert sum(map(len, fit["spike_times"])) == sum(map(len, simulated.spike_times))
    for times, marks in zip(
        fit["spike_times"], fit["spike_waveform_features"], strict=True
    ):
        assert len(times) == len(marks)


def test_a_decode_of_some_bins_holds_their_spikes_and_covers_them(simulated):
    edges = recordings.time_edges(simulated.position_time)
    rows = recordings.heldout_rows(len(edges) - 1, 2)
    decode = recordings.decode_inputs(simulated, edges, rows)
    np.testing.assert_array_equal(
        decode["time_edges"], edges[rows.start : rows.stop + 1]
    )
    spikes = np.concatenate(decode["spike_times"])
    assert spikes.min() >= edges[rows.start]
    assert spikes.max() < edges[rows.stop]
    centers = (decode["time_edges"][:-1] + decode["time_edges"][1:]) / 2
    assert decode["position_time"][0] <= centers[0]
    assert decode["position_time"][-1] >= centers[-1]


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
