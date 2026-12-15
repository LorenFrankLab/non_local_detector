import dataclasses

import numpy as np
import pytest
from record import recordings


@pytest.mark.parametrize("n_bins", [5, 6, 13, 10_001, 709_321])
def test_every_bin_is_held_out_by_exactly_one_fold(n_bins):
    held_out = np.zeros(n_bins, dtype=int)
    for fold in range(recordings.N_FOLDS):
        blocks = recordings.heldout_blocks(n_bins, fold)
        assert blocks  # every fold holds something out
        for block in blocks:
            held_out[block] += 1
    np.testing.assert_array_equal(held_out, 1)
    blocks = recordings.fold_blocks(n_bins)
    assert len(blocks) >= recordings.N_FOLDS
    assert [b.start for b in blocks[1:]] == [b.stop for b in blocks[:-1]]
    sizes = {b.stop - b.start for b in blocks}
    assert max(sizes) - min(sizes) <= 1
    block_bins = recordings.FOLD_BLOCK_SECONDS * recordings.SAMPLING_FREQUENCY
    if n_bins >= recordings.N_FOLDS * block_bins:
        assert all(0.5 * block_bins < size < 1.5 * block_bins for size in sizes)


def test_blocks_alternate_between_folds():
    blocks = recordings.fold_blocks(709_321)
    for fold in range(recordings.N_FOLDS):
        assert (
            recordings.heldout_blocks(709_321, fold)
            == blocks[fold :: recordings.N_FOLDS]
        )


@pytest.fixture(scope="module")
def simulated():
    return recordings.load("simulated_clusterless", None)


@pytest.mark.parametrize("fold", range(recordings.N_FOLDS))
def test_no_training_sample_of_a_fold_is_in_its_held_out_blocks(simulated, fold):
    edges = recordings.time_edges(simulated.position_time)
    blocks = recordings.heldout_blocks(len(edges) - 1, fold)
    fit = recordings.fit_inputs(simulated, edges, blocks)
    time = fit["position_time"]
    held_out = np.zeros(len(time), dtype=bool)
    for block in blocks:
        inside = np.flatnonzero(
            (time >= edges[block.start]) & (time < edges[block.stop])
        )
        # The samples bracketing the block's first and last spikes.
        held_out[max(inside[0] - 1, 0) : inside[-1] + 2] = True
    assert not np.any(fit["is_training"] & held_out)
    # Outside the held-out blocks and their neighbours the speed rule decides.
    running = simulated.speed > recordings.SPEED_THRESHOLD
    np.testing.assert_array_equal(fit["is_training"][~held_out], running[~held_out])
    # A spike takes the weight interpolated from its bracketing samples.
    spikes = np.concatenate(fit["spike_times"])
    in_blocks = np.zeros(len(spikes), dtype=bool)
    for block in blocks:
        in_blocks |= (spikes >= edges[block.start]) & (spikes < edges[block.stop])
    assert in_blocks.any()
    weight = np.interp(spikes[in_blocks], time, fit["is_training"].astype(float))
    np.testing.assert_array_equal(weight, 0.0)
    # The fit gets the whole recording; marks travel with their spikes.
    np.testing.assert_array_equal(time, simulated.position_time)
    assert sum(map(len, fit["spike_times"])) == sum(map(len, simulated.spike_times))
    for times, marks in zip(
        fit["spike_times"], fit["spike_waveform_features"], strict=True
    ):
        assert len(times) == len(marks)


def test_a_block_decode_holds_its_spikes_and_covers_its_bins(simulated):
    edges = recordings.time_edges(simulated.position_time)
    block = recordings.heldout_blocks(len(edges) - 1, 2)[0]
    decode = recordings.decode_inputs(simulated, edges, block)
    np.testing.assert_array_equal(
        decode["time_edges"], edges[block.start : block.stop + 1]
    )
    spikes = np.concatenate(decode["spike_times"])
    assert spikes.min() >= edges[block.start]
    assert spikes.max() < edges[block.stop]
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
