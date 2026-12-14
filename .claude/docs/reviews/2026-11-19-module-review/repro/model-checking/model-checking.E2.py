"""model-checking.E2 (performance): call counts and array shapes only, no timing.

Claim: inside mdci_transform's 512-spike loop, KDEElectrode.log_intensity_at_bins
rebuilds the mark-independent float64 position kernel of shape
(n_bins, n_encoding) and _time_in_bins re-accumulates every trajectory
interval from the start, in every chunk; time_integrated_mark_cdf builds the
kernel once more.

This counts calls to _gaussian_log_kernel that return the (n_bins, n_encoding)
position kernel, and calls to _time_in_bins with the number of trajectory
samples each one scans, for 1,100 test spikes (3 chunks). It also checks the
kernel is the same array every time. Seconds and peak memory are NOT measured.

Observed (main at 23369aa3), ``uv run python <this file>``:

  n_bins 36, n_encoding 174, 1,100 test spikes, 1,500 trajectory samples
  position-kernel builds of shape (36, 174): 4 (3 chunks + 1 for the mark CDFs);
      all four arrays identical
  _time_in_bins calls: 4, each over all 1,500 samples (query counts 1, 512, 512, 76)
  bytes per kernel copy at this size: 50,112 (n_bins * n_encoding * 8);
      _log_matmul_exp adds log_a - row_shift and its exp, so 3 such arrays coexist
"""

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import fit_clusterless_kde_encoding_model
from non_local_detector.model_checking import _clusterless_models, clusterless
from non_local_detector.model_checking.clusterless import mdci_transform

rng = np.random.default_rng(0)
frequency = 100.0
time = np.arange(2000) / frequency
position = (50.0 + 45.0 * np.sin(2 * np.pi * time / 10.0))[:, None]
environment = Environment(place_bin_size=2.5).fit_place_grid(
    position, infer_track_interior=False
)
rate = 25.0 * np.exp(-0.5 * ((position[:, 0] - 50.0) / 15.0) ** 2) + 1.0
is_spike = rng.uniform(size=time.size) < rate / frequency
spike_times = np.sort(time[is_spike] + rng.uniform(0, 0.5 / frequency, is_spike.sum()))
spike_times = spike_times[spike_times <= time[-1]]
marks = rng.normal(0.0, 1.0, (spike_times.size, 2))
model = fit_clusterless_kde_encoding_model(
    time,
    position,
    [spike_times],
    [marks],
    environment,
    position_std=5.0,
    waveform_std=1.0,
    disable_progress_bar=True,
)

test_time = np.arange(1500) / frequency
test_position = (50.0 + 45.0 * np.sin(2 * np.pi * test_time / 10.0 + 1.0))[:, None]
test_spikes = np.sort(rng.uniform(test_time[0], test_time[-1], 1100))
test_marks = rng.normal(0.0, 1.0, (1100, 2))

electrode = _clusterless_models.KDEElectrode(model, 0)
kernel_shape = (electrode.n_bins, len(electrode.positions))

kernels = []
original_kernel = _clusterless_models._gaussian_log_kernel


def recording_kernel(points, centers, std, *args, **kwargs):
    result = original_kernel(points, centers, std, *args, **kwargs)
    if result.shape == kernel_shape and np.shape(points)[1] == 1 and len(points) == electrode.n_bins:
        # The mark kernel is (n_marks, n_encoding) with 2-D points; this is
        # the position kernel at the bins.
        kernels.append(result.copy())
    return result


time_in_bins_calls = []
original_time_in_bins = clusterless._time_in_bins


def recording_time_in_bins(sample_times, sample_bins, n_bins, query_times):
    time_in_bins_calls.append((len(sample_times), len(query_times)))
    return original_time_in_bins(sample_times, sample_bins, n_bins, query_times)


_clusterless_models._gaussian_log_kernel = recording_kernel
clusterless._time_in_bins = recording_time_in_bins
try:
    u, v = mdci_transform(model, 0, test_time, test_position, test_spikes, test_marks)
finally:
    _clusterless_models._gaussian_log_kernel = original_kernel
    clusterless._time_in_bins = original_time_in_bins

print("n_bins", kernel_shape[0], "n_encoding", kernel_shape[1], "test spikes", len(test_spikes), "trajectory samples", len(test_time))
print(
    f"position-kernel builds of shape {kernel_shape}: {len(kernels)}; all identical:",
    all(np.array_equal(kernels[0], k) for k in kernels[1:]),
)
print("_time_in_bins calls (n_samples scanned, n_queries):", time_in_bins_calls)
print("bytes per kernel copy:", kernel_shape[0] * kernel_shape[1] * 8)
print("u, v finite:", bool(np.isfinite(u).all() and np.isfinite(v).all()))
