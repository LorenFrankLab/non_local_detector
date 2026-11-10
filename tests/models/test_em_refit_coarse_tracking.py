"""EM encoding refits when tracking is sampled less often than the decode bins.

The refit then runs on the decode bins: each bin's position is read as
decoding reads it, its weight is its Local posterior, and the per-sample
training mask and labels are those of the sample that owns the bin center.
"""

import numpy as np
import pytest

from non_local_detector import (
    NonLocalSortedSpikesDetector,
    calculate_time_edges,
    time_edges_from_centers,
)
from non_local_detector.encoding_time import EncodingSupport
from non_local_detector.likelihoods.common.weights import (
    interpolate_weights_at_spike_times,
)
from non_local_detector.models._em import _encoding_arguments_on_bins
from non_local_detector.models._input_validation import _missing_bins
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


def test_untracked_bins_get_no_weight_and_labels_follow_the_owning_sample(
    replay_recording, monkeypatch
):
    """A bin that decoding treats as missing for lack of tracking (a NaN run,
    a gap between ``valid_position_intervals``) adds no occupancy and owns no
    spikes, and each bin takes ``is_training`` from the sample owning its
    center. The caller's ``is_missing`` does not exclude encoding data."""
    position_time, position, spikes, edges, _ = _camera(replay_recording, 50)
    position = position.astype(float).copy()
    position[300:310] = np.nan
    intervals = np.array(
        [
            [position_time[0], position_time[400]],
            [position_time[450], position_time[-1]],
        ]
    )
    is_training = np.ones(len(position_time), dtype=bool)
    is_training[100:200] = False
    is_missing = np.zeros(len(edges) - 1, dtype=bool)
    is_missing[1000:1100] = True
    detector = NonLocalSortedSpikesDetector(
        sampling_frequency=BIN_RATE,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )
    _, (_, arguments) = _estimate_one_iteration(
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
    untracked = _missing_bins(
        edges, None, position_time, position, valid_position_intervals=intervals
    )
    assert untracked.sum() > 0
    np.testing.assert_array_equal(
        ~np.all(np.isfinite(arguments["position"]), axis=1), untracked
    )
    exposure = _refit_support(arguments).exposure
    assert np.all(exposure[untracked] == 0.0)
    np.testing.assert_allclose(exposure[~untracked], np.diff(edges)[~untracked])

    owner = np.abs(centers[:, None] - position_time[None, :]).argmin(axis=1)
    np.testing.assert_array_equal(arguments["is_training"], is_training[owner])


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
