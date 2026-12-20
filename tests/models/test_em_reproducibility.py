"""Fitting the same detector twice on the same data gives the same fit.

EM's discrete-transition M-step sums the expected transitions between state
bins into transitions between discrete states. As a scatter-add, a GPU added
those float32 sums in a different order on every call (50 of 50 calls of one
compiled function differed on an A100), so two fits of one detector differed
by about 1e-7 relative in the transition counts and up to 2e-6 in the
posteriors. XLA:CPU applies a scatter's updates in order, so on a CPU these
tests pass with or without that scatter; they guard the contract on every
backend and can only catch the scatter on one with floating-point atomics.
"""

import numpy as np
import pytest

from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data
from tests.conftest import em_stops_at_max_iter


@pytest.fixture(scope="module")
def recording():
    """Three seconds of 12 simulated place cells at 1500 Hz."""
    _, position, spike_times, time, _, fs, _, _ = make_simulated_data(
        n_neurons=12, seed=0
    )
    time = np.asarray(time)[:4_500]
    return (
        {
            "position_time": time,
            "position": np.asarray(position).reshape(-1, 1)[:4_500],
            "spike_times": [
                st[(st >= time[0]) & (st <= time[-1])] for st in spike_times
            ],
        },
        float(fs),
    )


def _fit(recording):
    data, fs = recording
    # 2 cm bins: two non-local states of 88 bins each, so each discrete-state
    # pair sums thousands of bin pairs.
    detector = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=2.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sampling_frequency=fs,
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )
    results = detector.estimate_parameters(
        **data,
        time_edges=time_edges_from_centers(data["position_time"]),
        max_iter=2,
    )
    return detector, results


@em_stops_at_max_iter
def test_estimate_parameters_twice_gives_bit_identical_fits(recording):
    """Two EM fits of the same detector on the same data are bit for bit equal."""
    first, first_results = _fit(recording)
    second, second_results = _fit(recording)

    np.testing.assert_array_equal(
        second.discrete_state_transitions_, first.discrete_state_transitions_
    )
    np.testing.assert_array_equal(
        second_results.acausal_posterior.values, first_results.acausal_posterior.values
    )
