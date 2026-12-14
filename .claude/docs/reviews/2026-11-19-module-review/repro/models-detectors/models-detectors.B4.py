"""models-detectors.B4 -- covariates given to a detector with stationary transitions.

Claim: discrete_transition_covariate_data passed to fit or estimate_parameters
has no effect, and gives no error or warning, when discrete_transition_type is
stationary (the default of every ready-made model). predict and
most_likely_sequence raise ConfigurationError for the same argument on the same
detector.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B4.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)

speed, position, spike_times, time, _, fs, _, _ = make_simulated_data(n_neurons=8, seed=0)
n = 4_500
time, position, speed = time[:n], np.asarray(position)[:n, None], np.asarray(speed)[:n]
spike_times = [st[st <= time[-1]] for st in spike_times]
edges = time_edges_from_centers(time)
covariates = {"speed": speed}


def make():
    return NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sampling_frequency=float(fs),
        sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
    )


def run(label, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = call()
            print(f"{label}: returns normally")
        except Exception as error:  # noqa: BLE001 -- the error type is the result
            value = None
            print(f"{label}: raises {type(error).__name__}: {str(error).splitlines()[0][:140]}")
    mentioning = [str(w.message)[:120] for w in caught if "covariate" in str(w.message).lower()]
    print(f"    warnings that mention covariates: {mentioning}")
    return value


print("discrete_transition_type.is_stationary:", make().discrete_transition_type.is_stationary)

plain = make().fit(time, position, spike_times)
with_cov = make()
run(
    "fit(..., discrete_transition_covariate_data=...)",
    lambda: with_cov.fit(
        time, position, spike_times, discrete_transition_covariate_data=covariates
    ),
)
print(
    "    discrete_transition_coefficients_:",
    with_cov.discrete_transition_coefficients_,
    "| transitions identical to a fit without covariates:",
    np.array_equal(with_cov.discrete_state_transitions_, plain.discrete_state_transitions_),
)

em_plain = make()
r_plain = em_plain.estimate_parameters(
    time, position, spike_times, time_edges=edges, max_iter=2
)
em_cov = make()
r_cov = run(
    "estimate_parameters(..., discrete_transition_covariate_data=...)",
    lambda: em_cov.estimate_parameters(
        time,
        position,
        spike_times,
        time_edges=edges,
        max_iter=2,
        discrete_transition_covariate_data=covariates,
    ),
)
print(
    "    estimated transitions shape:",
    em_cov.discrete_state_transitions_.shape,
    "| identical to the run without covariates:",
    np.array_equal(em_cov.discrete_state_transitions_, em_plain.discrete_state_transitions_),
    "| posteriors identical:",
    np.array_equal(
        r_cov.acausal_state_probabilities.values, r_plain.acausal_state_probabilities.values
    ),
)

run(
    "predict(..., discrete_transition_covariate_data=...)",
    lambda: with_cov.predict(
        spike_times,
        time_edges=edges,
        position=position,
        position_time=time,
        discrete_transition_covariate_data=covariates,
    ),
)
run(
    "most_likely_sequence(..., discrete_transition_covariate_data=...)",
    lambda: with_cov.most_likely_sequence(
        spike_times,
        time_edges=edges,
        position=position,
        position_time=time,
        discrete_transition_covariate_data=covariates,
    ),
)

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# discrete_transition_type.is_stationary: True
# fit(..., discrete_transition_covariate_data=...): returns normally
#     warnings that mention covariates: []
#     discrete_transition_coefficients_: None | transitions identical to a fit without covariates: True
# estimate_parameters(..., discrete_transition_covariate_data=...): returns normally
#     warnings that mention covariates: []
#     estimated transitions shape: (4, 4) | identical to the run without covariates: True | posteriors identical: True
# predict(..., discrete_transition_covariate_data=...): raises ConfigurationError: discrete_transition_coefficients_ is None but covariate data provided
# most_likely_sequence(..., discrete_transition_covariate_data=...): raises ConfigurationError: discrete_transition_coefficients_ is None but covariate data provided
#
# A fixed detector treats the argument the same way in all four methods.
