"""EM encoding refits when tracking is sampled less often than the decode bins.

The refit then runs on the decode bins: each bin's position is read from the
samples of its own tracked span, as the refit on the samples reads it, its
weight is its Local posterior, and the per-sample training mask and labels
are those of the span's sample nearest the bin center.
"""

import warnings

import numpy as np
import pytest

from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    calculate_time_edges,
    time_edges_from_centers,
)
from non_local_detector.encoding_time import EncodingSupport
from non_local_detector.likelihoods.common.weights import (
    interpolate_weights_at_spike_times,
)
from non_local_detector.models._em import _encoding_arguments_on_bins
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data
from tests.conftest import em_stops_at_max_iter

pytestmark = [pytest.mark.integration, em_stops_at_max_iter]

SIMULATION_RATE = 1500.0  # Hz, position and spikes of make_simulated_data
BIN_RATE = 500.0  # Hz, 2 ms decode bins


@pytest.fixture(scope="module")
def replay_recording():
    """First 25 s of a simulation with replay events, at 1500 Hz."""
    _, position, spike_times, time, event_times, _, _, _ = make_simulated_data(
        seed=0, n_neurons=15
    )
    keep = time <= 25.0
    return time[keep], position[keep], spike_times, event_times


def _camera(replay_recording, step):
    """Tracking every ``step`` simulation samples, spikes within it, 2 ms bins."""
    time, position, spike_times, event_times = replay_recording
    position_time, position = time[::step], position[::step]
    spikes = [
        times[(times >= position_time[0]) & (times <= position_time[-1])]
        for times in spike_times
    ]
    n_bins = int((position_time[-1] - position_time[0]) * BIN_RATE)
    edges = calculate_time_edges(
        [position_time[0], position_time[0] + n_bins / BIN_RATE], BIN_RATE
    )
    return position_time, position, spikes, edges, event_times


def _estimate_one_iteration(monkeypatch, detector, **kwargs):
    """Run one EM iteration; return its Local posterior and refit arguments."""
    posteriors, refits = [], []
    predict, refit = detector._predict, detector._refit_encoding_model

    def record_predict(*args, **predict_kwargs):
        result = predict(*args, **predict_kwargs)
        posteriors.append(np.asarray(result.acausal_state_probabilities))
        return result

    def record_refit(weights, arguments):
        refits.append((np.array(weights), arguments))
        return refit(weights, arguments)

    monkeypatch.setattr(detector, "_predict", record_predict)
    monkeypatch.setattr(detector, "_refit_encoding_model", record_refit)
    detector.estimate_parameters(
        **kwargs,
        max_iter=1,
        estimate_encoding_model=True,
        transition_representation="dense",
    )
    local = detector.state_names.index("Local")
    (refit_call,) = refits
    return posteriors[0][:, local], refit_call


def _refit_support(arguments):
    return EncodingSupport(
        arguments["position_time"],
        arguments["position"],
        encoding_time_range=arguments["encoding_time_range"],
        valid_position_intervals=arguments["valid_position_intervals"],
    )


@pytest.mark.parametrize("step", [50, 12], ids=["30Hz", "125Hz"])
def test_spikes_carry_their_bins_posterior_and_occupancy_is_weighted_time(
    replay_recording, monkeypatch, step
):
    """Inside replay events, where the Local posterior changes within a camera
    frame, the spikes' total weight is within 10% of their own bins' posterior
    (2.7 times too large at 30 Hz when the posterior was sampled at the
    frames), and occupancy is the posterior-weighted time of the bins."""
    position_time, position, spikes, edges, event_times = _camera(
        replay_recording, step
    )
    detector = NonLocalSortedSpikesDetector(
        sampling_frequency=BIN_RATE,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )
    local_posterior, (weights, arguments) = _estimate_one_iteration(
        monkeypatch,
        detector,
        position_time=position_time,
        position=position,
        spike_times=spikes,
        time_edges=edges,
    )

    support = _refit_support(arguments)
    is_tracked = np.all(np.isfinite(arguments["position"]), axis=1)
    weights = np.where(is_tracked, weights, 0.0)
    in_event_weight = in_event_exact = 0.0
    for times in spikes:
        in_event = np.any(
            (times[:, None] >= event_times[:, 0])
            & (times[:, None] <= event_times[:, 1]),
            axis=1,
        )
        own_bin = np.searchsorted(edges, times, side="right") - 1
        in_event_exact += local_posterior[own_bin][in_event].sum()
        in_event_weight += interpolate_weights_at_spike_times(
            times, arguments["position_time"], weights, encoding_support=support
        )[in_event].sum()

    assert in_event_exact > 1.0
    np.testing.assert_allclose(in_event_weight, in_event_exact, rtol=0.1)
    np.testing.assert_allclose(
        np.sum(weights * support.exposure),
        np.sum(local_posterior * np.diff(edges)),
        rtol=1e-6,
    )


def test_bins_outside_tracking_get_no_weight_and_labels_follow_the_owning_sample(
    replay_recording, monkeypatch
):
    """The refit's tracked spans are those of the sample refit (each
    ``valid_position_intervals`` span, split at NaN runs): a bin whose center
    is outside them adds no occupancy and owns no spikes, a bin inside reads
    position from its own span's samples only, the spans' total exposure is
    the sample refit's within the decoded edges, and each bin takes
    ``is_training`` from the sample of its span owning its center. The
    caller's ``is_missing`` does not exclude encoding data."""
    position_time, position, spikes, edges, _ = _camera(replay_recording, 50)
    position = position.astype(float).copy()
    position[300:310] = np.nan
    intervals = np.array([[position_time[0], 13.99], [15.0, position_time[-1]]])
    position[(position_time > 13.99) & (position_time < 15.0)] += 60.0
    is_training = np.ones(len(position_time), dtype=bool)
    is_training[100:200] = False
    is_missing = np.zeros(len(edges) - 1, dtype=bool)
    is_missing[1000:1100] = True
    detector = NonLocalSortedSpikesDetector(
        sampling_frequency=BIN_RATE,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )
    _, (weights, arguments) = _estimate_one_iteration(
        monkeypatch,
        detector,
        position_time=position_time,
        position=position,
        spike_times=spikes,
        time_edges=edges,
        is_training=is_training,
        valid_position_intervals=intervals,
        is_missing=is_missing,
    )

    centers = 0.5 * (edges[:-1] + edges[1:])
    np.testing.assert_array_equal(arguments["position_time"], centers)
    sample_support = EncodingSupport(
        position_time, position[:, None], valid_position_intervals=intervals
    )
    span = np.full(len(centers), -1)
    for index, (start, stop, _) in enumerate(sample_support.segments):
        span[(centers >= start) & (centers <= stop)] = index
    is_tracked = np.all(np.isfinite(arguments["position"]), axis=1)
    np.testing.assert_array_equal(is_tracked, span >= 0)
    assert np.all(weights[~is_tracked] == 0.0)
    assert is_tracked[1000:1100].all()
    np.testing.assert_allclose(
        arguments["position"][is_tracked, 0],
        sample_support.interpolate(position[:, None], centers[is_tracked])[:, 0],
        rtol=1e-12,
    )
    exposure = _refit_support(arguments).exposure
    assert np.all(exposure[~is_tracked] == 0.0)
    spans_within_edges = sum(
        max(min(stop, edges[-1]) - max(start, edges[0]), 0.0)
        for start, stop, _ in sample_support.segments
    )
    np.testing.assert_allclose(exposure.sum(), spans_within_edges, rtol=1e-9)

    for index, (_, _, samples) in enumerate(sample_support.segments):
        in_span = span == index
        nearest = samples[
            np.abs(centers[in_span, None] - position_time[None, samples]).argmin(axis=1)
        ]
        np.testing.assert_array_equal(
            arguments["is_training"][in_span], is_training[nearest]
        )


def _bin_arguments(position_time, position, edges, **arguments):
    return _encoding_arguments_on_bins(
        {
            "position_time": position_time,
            "position": np.asarray(position, dtype=float).reshape(
                len(position_time), -1
            ),
            "spike_data": ([],),
            "is_training": None,
            "encoding_group_labels": None,
            "environment_labels": None,
            "encoding_time_range": None,
            "valid_position_intervals": None,
            **arguments,
        },
        edges,
    )[0]


@pytest.mark.parametrize("stop", [9.99, 10.0], ids=["between-samples", "on-a-sample"])
def test_no_bin_reads_position_across_a_tracking_gap(replay_recording, stop):
    """Moving the samples inside a declared gap, or those of the next
    interval, moves no bin of the first interval."""
    position_time, position, _, edges, _ = _camera(replay_recording, 50)
    intervals = np.array([[position_time[0], stop], [12.0, position_time[-1]]])
    in_gap = (position_time > stop) & (position_time < 12.0)
    position = position.astype(float).copy()
    position[in_gap] += 60.0
    reference = _bin_arguments(
        position_time, position, edges, valid_position_intervals=intervals
    )["position"]

    for moved_samples in (in_gap, position_time >= 12.0):
        moved = position.copy()
        moved[moved_samples] += 37.0
        positions = _bin_arguments(
            position_time, moved, edges, valid_position_intervals=intervals
        )["position"]
        first_interval = np.isfinite(reference[:, 0]) & (edges[1:] <= 11.0)
        np.testing.assert_array_equal(
            positions[first_interval], reference[first_interval]
        )
    centers = 0.5 * (edges[:-1] + edges[1:])
    assert not np.any(np.isfinite(reference[(centers > stop) & (centers < 12.0)]))


def test_bins_past_the_last_sample_hold_its_position(replay_recording):
    """Within half a frame past the tracking, position is held, as ``fit``
    holds it, not extrapolated."""
    position_time, position, _, _, _ = _camera(replay_recording, 50)
    frame = position_time[1] - position_time[0]
    n_bins = int((position_time[-1] - position_time[0] + frame) * BIN_RATE)
    edges = calculate_time_edges(
        [
            position_time[0] - frame / 2,
            position_time[0] - frame / 2 + n_bins / BIN_RATE,
        ],
        BIN_RATE,
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    positions = _bin_arguments(position_time, position, edges)["position"][:, 0]

    before, after = centers < position_time[0], centers > position_time[-1]
    assert before.sum() > 0
    assert after.sum() > 0
    np.testing.assert_array_equal(positions[before], position[0])
    np.testing.assert_array_equal(positions[after], position[-1])


def test_bins_do_not_blend_position_across_an_environment_switch():
    """Each bin reads position only from samples of its own environment: the
    bins between the last sample of one environment and the first of the
    next hold their owner's position."""
    position_time = np.arange(60) / 30.0
    position = np.where(
        position_time < 1.0, 10.0 + position_time, 210.0 + position_time
    )
    labels = np.where(position_time < 1.0, "A", "B")
    edges = calculate_time_edges([0.0, 1.9], BIN_RATE)
    arguments = _bin_arguments(
        position_time, position, edges, environment_labels=labels
    )

    switch = (arguments["position_time"] > position_time[29]) & (
        arguments["position_time"] < position_time[30]
    )
    assert switch.sum() > 0
    held = np.where(
        arguments["environment_labels"][switch] == "A", position[29], position[30]
    )
    np.testing.assert_array_equal(arguments["position"][switch, 0], held)


# At 40 times the speed, consecutive bins are farther apart than the
# bandwidth, so the bins themselves would warn.
@pytest.mark.parametrize("scale", [1.0, 40.0], ids=["recorded", "fast"])
def test_refit_on_bins_adds_no_sparse_tracking_warning(
    replay_recording, monkeypatch, scale
):
    """``fit`` warns about the real samples; the refit on the bins, whose rows
    are not tracking samples, adds no warning of its own."""
    position_time, position, spikes, edges, _ = _camera(replay_recording, 50)
    intervals = np.array([[position_time[0], 9.99], [12.0, position_time[-1]]])
    position = scale * position.astype(float)
    position[(position_time > 9.99) & (position_time < 12.0)] += 60.0
    arguments = {
        "position_time": position_time,
        "position": position,
        "spike_times": spikes,
        "valid_position_intervals": intervals,
    }

    def detector():
        return NonLocalSortedSpikesDetector(
            environments=Environment(place_bin_size=2.5 * scale),
            sampling_frequency=BIN_RATE,
            sorted_spikes_algorithm_params={"disable_progress_bar": True},
        )

    def sparse_warnings(caught):
        return [w for w in caught if "Tracking moves up to" in str(w.message)]

    with warnings.catch_warnings(record=True) as from_fit:
        warnings.simplefilter("always")
        detector().fit(**arguments)
    with warnings.catch_warnings(record=True) as from_em:
        warnings.simplefilter("always")
        _estimate_one_iteration(monkeypatch, detector(), **arguments, time_edges=edges)
    assert len(sparse_warnings(from_em)) == len(sparse_warnings(from_fit))


def test_bin_refit_matches_the_sample_refit_when_bins_are_the_samples(
    replay_recording,
):
    """At one bin per position sample the two refit timelines coincide, so
    the refits agree: no step between the regimes."""
    time, position, spike_times, _ = replay_recording
    position_time, position = time[::3], position[::3]
    spikes = [
        times[(times >= position_time[0]) & (times <= position_time[-1])]
        for times in spike_times
    ]
    edges = time_edges_from_centers(position_time)
    detector = NonLocalSortedSpikesDetector(
        sampling_frequency=SIMULATION_RATE / 3,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    ).fit(position_time, position, spikes)
    weights = np.random.default_rng(0).uniform(size=len(position_time))
    sample_arguments = {
        "position_time": position_time,
        "position": position[:, None],
        "spike_data": (spikes,),
        "is_training": None,
        "encoding_group_labels": None,
        "environment_labels": None,
        "encoding_time_range": None,
        "valid_position_intervals": None,
    }
    bin_arguments, is_tracked = _encoding_arguments_on_bins(sample_arguments, edges)
    assert is_tracked.all()

    on_samples = detector.copy()
    on_samples._refit_encoding_model(weights, sample_arguments)
    on_bins = detector.copy()
    on_bins._refit_encoding_model(weights, bin_arguments)

    ((_, sample_model),) = on_samples.encoding_model_.items()
    ((_, bin_model),) = on_bins.encoding_model_.items()
    for name in ("occupancy", "mean_rates", "place_fields"):
        np.testing.assert_allclose(
            np.asarray(bin_model[name]), np.asarray(sample_model[name]), rtol=1e-6
        )
