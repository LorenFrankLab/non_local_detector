import dataclasses

import numpy as np
import pytest
from record import cases, recordings, run_case

import non_local_detector
from tests.conftest import FLOAT64_ROUNDING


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
        np.diff(edges), 1 / recordings.SAMPLING_FREQUENCY, **FLOAT64_ROUNDING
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


def _rs58_cache_with_a_gap(recording, path, gap):
    """Write ``recording`` in the RS58 cache's format, without the samples in ``gap``.

    RS58 epoch 6 has one such gap: 0.62 s between two 30 Hz samples.
    """
    keep = (recording.position_time < gap[0]) | (recording.position_time > gap[1])
    graph = recording.track_graph
    np.savez(
        path,
        time=recording.position_time[keep],
        xy=recording.position[keep],
        speed=recording.speed[keep],
        sort_groups=np.arange(len(recording.spike_times)),
        node_positions=np.array([graph.nodes[node]["pos"] for node in graph.nodes]),
        edges=np.array(list(graph.edges)),
        linear_edge_order=np.array(recording.edge_order),
        linear_edge_spacing=np.float64(recording.edge_spacing),
        **{f"times_{i}": times for i, times in enumerate(recording.spike_times)},
        **{
            f"marks_{i}": marks
            for i, marks in enumerate(recording.spike_waveform_features)
        },
    )


def test_rs58_tracking_intervals_leave_out_its_gap(simulated, tmp_path):
    path = tmp_path / "rs58.npz"
    _rs58_cache_with_a_gap(simulated, path, (2.0, 2.6))
    recording = recordings.load("rs58_probe", str(path))
    time = recording.position_time
    before = time[time < 2.0][-1]
    after = time[time > 2.6][0]
    np.testing.assert_array_equal(
        recording.valid_position_intervals,
        [[time[0], before], [after, time[-1]]],
    )
    edges = recordings.time_edges(time)
    n_bins = len(edges) - 1
    for fold in range(recordings.N_FOLDS):
        rows = recordings.heldout_rows(n_bins, fold)
        for inputs in (
            recordings.fit_inputs(recording, edges, rows),
            recordings.decode_inputs(recording, edges, rows),
        ):
            np.testing.assert_array_equal(
                inputs["valid_position_intervals"], recording.valid_position_intervals
            )


def test_uniform_tracking_is_one_interval_from_first_to_last_sample(simulated):
    time = simulated.position_time
    np.testing.assert_array_equal(
        recordings.tracking_intervals(time), [[time[0], time[-1]]]
    )


@pytest.mark.parametrize("name", ["simulated_sorted", "simulated_clusterless"])
def test_recordings_without_declared_intervals_pass_none(name):
    recording = recordings.load(name, None)
    assert recording.valid_position_intervals is None
    edges = recordings.time_edges(recording.position_time)
    rows = recordings.heldout_rows(len(edges) - 1, 0)
    assert "valid_position_intervals" not in recordings.fit_inputs(
        recording, edges, rows
    )
    assert "valid_position_intervals" not in recordings.decode_inputs(
        recording, edges, rows
    )


@pytest.mark.filterwarnings("error::non_local_detector.exceptions.DataQualityWarning")
def test_a_recording_with_a_gap_fits_and_decodes_the_gap_as_missing(
    simulated, tmp_path
):
    """Without the intervals the fit refuses the gap; with them the decode
    does not read position across it (no gap warning)."""
    path = tmp_path / "rs58.npz"
    _rs58_cache_with_a_gap(simulated, path, (2.0, 2.6))
    recording = recordings.load("rs58_probe", str(path))
    edges = recordings.time_edges(recording.position_time)
    rows = recordings.heldout_rows(len(edges) - 1, 0)  # holds the gap
    case = dataclasses.replace(
        cases.find("simulated/clusterless_kde"),
        recording="rs58_probe",
        recording_path=str(path),
        place_bin_size=2.0,
    )
    model = run_case.build_model(case, recording)
    assert isinstance(model, non_local_detector.NonLocalClusterlessDetector)
    model.fit(**recordings.fit_inputs(recording, edges, rows))
    result = model.predict(**recordings.decode_inputs(recording, edges, rows))
    assert result.acausal_state_probabilities.shape[0] == rows.stop - rows.start
    assert np.all(np.isfinite(result.acausal_state_probabilities.values))
