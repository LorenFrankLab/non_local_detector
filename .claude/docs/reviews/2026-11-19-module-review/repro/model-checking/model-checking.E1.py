"""model-checking.E1 (performance): call counts only, no timing.

Claim: every ircm_transform call on a clusterless KDE model evaluates the
electrode-independent occupancy KDE along the whole trajectory
(n_time x n_occupancy_samples kernels), again at the spike positions, and at
the bins in the KDEElectrode constructor, although the bin values are stored
in the model as "log_occupancy".

This records each kde_log_density call made by model checking: which model
(occupancy or the electrode's ground process), and its (n_points, n_samples).
Kernel evaluations are counted as n_points * n_samples. The size of the
effect in seconds is NOT measured here.

Observed (main at 23369aa3), ``uv run python <this file>``; 3 electrodes,
2,000 encoding position samples, a 1,500-sample checked period:

  per electrode, five kde_log_density calls (n_points, n_samples):
      occupancy at bins (36, 2000); ground process at the trajectory
      (1500, n_enc_e) with n_enc_e = 117, 84, 127; occupancy at the trajectory
      (1500, 2000); ground process at spikes (n_test_e, n_enc_e); occupancy at
      spikes (n_test_e, 2000) with n_test_e = 73, 59, 104
  occupancy kernel evaluations, 3 electrodes: 9,688,000 (3 x 3,000,000 along
      the trajectory, the rest at bins and spikes);
      electrode-specific ground-process evaluations: 518,705
  the constructor's occupancy at bins equals the stored model["log_occupancy"]
      exactly (max abs difference 0.0)
  occupancy along the trajectory is identical for the three electrodes
  Only the (1500, 2000) shape repeats across electrodes; the other four
  (n_points, n_samples) shapes are new for each electrode, so each compiles.
"""

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import fit_clusterless_kde_encoding_model
from non_local_detector.model_checking import _clusterless_models
from non_local_detector.model_checking.clusterless import ircm_transform

rng = np.random.default_rng(0)
frequency = 100.0
time = np.arange(2000) / frequency
position = (50.0 + 45.0 * np.sin(2 * np.pi * time / 10.0))[:, None]
environment = Environment(place_bin_size=2.5).fit_place_grid(
    position, infer_track_interior=False
)


def spikes_for(center: float, n_time: np.ndarray, pos: np.ndarray):
    rate = 25.0 * np.exp(-0.5 * ((pos[:, 0] - center) / 8.0) ** 2) + 1.0
    is_spike = rng.uniform(size=n_time.size) < rate / frequency
    times = np.sort(n_time[is_spike] + rng.uniform(0, 0.5 / frequency, is_spike.sum()))
    times = times[times <= n_time[-1]]
    return times, rng.normal(0.0, 1.0, (times.size, 2))


centers = (25.0, 50.0, 75.0)
encoding = [spikes_for(c, time, position) for c in centers]
model = fit_clusterless_kde_encoding_model(
    time,
    position,
    [s for s, _ in encoding],
    [m for _, m in encoding],
    environment,
    position_std=5.0,
    waveform_std=1.0,
    disable_progress_bar=True,
)

test_time = np.arange(1500) / frequency
test_position = (50.0 + 45.0 * np.sin(2 * np.pi * test_time / 10.0 + 1.0))[:, None]
test = [spikes_for(c, test_time, test_position) for c in centers]

calls = []
occupancy_values = []
original = _clusterless_models.kde_log_density


def recording(kde_model, points):
    result = original(kde_model, points)
    is_occupancy = kde_model is model["occupancy_model"]
    calls.append((is_occupancy, np.shape(points)[0], int(kde_model.samples_.shape[0])))
    if is_occupancy and np.shape(points)[0] == test_time.size:
        occupancy_values.append(np.asarray(result))
    return result


_clusterless_models.kde_log_density = recording
try:
    for electrode in range(3):
        start = len(calls)
        ircm_transform(model, electrode, test_time, test_position, *test[electrode])
        print(f"electrode {electrode}:")
        for is_occupancy, n_points, n_samples in calls[start:]:
            print(
                f"    {'occupancy     ' if is_occupancy else 'ground process'} "
                f"(n_points, n_samples) = ({n_points}, {n_samples})"
            )
finally:
    _clusterless_models.kde_log_density = original

occupancy_evals = sum(p * s for is_occ, p, s in calls if is_occ)
other_evals = sum(p * s for is_occ, p, s in calls if not is_occ)
print("occupancy kernel evaluations, 3 electrodes:", occupancy_evals)
print("electrode-specific ground-process evaluations:", other_evals)

electrode_object = _clusterless_models.KDEElectrode(model, 0)
print(
    "constructor's occupancy at bins vs stored model['log_occupancy']: max abs difference",
    float(np.max(np.abs(electrode_object._log_occupancy_at_bins - np.asarray(model["log_occupancy"], float)))),
)
print(
    "occupancy along the trajectory identical across electrodes:",
    all(np.array_equal(occupancy_values[0], v) for v in occupancy_values[1:]),
)
