"""Initial conditions: sums before/after EM; continuous IC after the IC M-step."""

import numpy as np

from non_local_detector import (
    Environment,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)

rng = np.random.default_rng(1)
fs = 100.0
n = 800
t = np.arange(n) / fs
labels = np.where(t < 4, "env1", "env2")
pos = np.where(labels == "env1", 50 + 45 * np.sin(2 * np.pi * t / 5.0), 30 + 20 * np.sin(2 * np.pi * t / 4.0))
spike_times = []
for c in np.linspace(5, 95, 8):
    rate = 2 + 30 * np.exp(-((pos - c) ** 2) / 50)
    k = rng.poisson(rate / fs)
    spike_times.append(np.sort(np.repeat(t, k) + rng.uniform(-0.5 / fs, 0.5 / fs, k.sum())))
edges = time_edges_from_centers(t)

det = MultiEnvironmentSortedSpikesClassifier(
    environments=[
        Environment(environment_name="env1", place_bin_size=5.0, position_range=((0, 100),)),
        Environment(environment_name="env2", place_bin_size=4.0, position_range=((0, 60),)),
    ],
    discrete_initial_conditions=np.array([0.6, 0.4]),
    infer_track_interior=True,
    sampling_frequency=fs,
    sorted_spikes_algorithm_params={"disable_progress_bar": True},
)
det.fit(t, pos, spike_times, environment_labels=labels)
sind = det.state_space_.state_ind
cic = det.continuous_initial_conditions_
print("continuous IC dtype", cic.dtype, "per-state sums", [cic[sind == s].sum() - 1 for s in range(2)])
print("bin sizes", det.state_space_.bin_sizes, "interior", [det.state_space_.is_track_interior[sind == s].sum() for s in range(2)])
print("cic values env1 interior unique", np.unique(cic[sind == 0][det.state_space_.is_track_interior[sind == 0]]))

# IC M-step: discrete IC tiny for some states
nl = NonLocalSortedSpikesDetector(
    environments=Environment(place_bin_size=5.0, position_range=((0, 100),)),
    infer_track_interior=False,
    sampling_frequency=fs,
    sorted_spikes_algorithm_params={"disable_progress_bar": True},
    discrete_initial_conditions=np.array([1 - 3e-12, 1e-12, 1e-12, 1e-12]),
)
pos1 = 50 + 45 * np.sin(2 * np.pi * t / 5.0)
nl.estimate_parameters(position_time=t, position=pos1, spike_times=spike_times, time_edges=edges, max_iter=1)
sind = nl.state_space_.state_ind
print("discrete IC after EM", nl.discrete_initial_conditions_)
print("continuous IC per-state sums after EM", [nl.continuous_initial_conditions_[sind == s].sum() for s in range(4)])

# Defaults: discrete IC [1, 0, 0, 0]; fit vs estimate_parameters
d = NonLocalSortedSpikesDetector(environments=Environment(place_bin_size=5.0, position_range=((0, 100),)),
                                 infer_track_interior=False, sampling_frequency=fs,
                                 sorted_spikes_algorithm_params={"disable_progress_bar": True})
d.fit(t, pos1, spike_times)
s = d.state_space_.state_ind
print("default after fit(): per-state continuous IC sums", [float(d.continuous_initial_conditions_[s == k].sum()) for k in range(4)])
d.estimate_parameters(position_time=t, position=pos1, spike_times=spike_times, time_edges=edges, max_iter=1)
print("default after EM:    per-state continuous IC sums", [float(d.continuous_initial_conditions_[s == k].sum()) for k in range(4)])
