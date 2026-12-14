"""model-checking.E4 (performance): peak memory multiples at small size, no timing.

Claim: the HPD threshold functions process all time bins at once and hold
several full-size copies of the posterior (mass path: NaN-filled copy,
boolean-indexed copy, sorted copy, normalised copy, cumulative sum; density
path: float64 density, its negation, int64 argsort, two gathered copies), with
no chunking over time although rows are independent.

Measured with tracemalloc (NumPy reports its buffers to it) on a float32
posterior of 20,000 x 500 (40 MB). "Peak" is memory allocated inside the
call, on top of the input. The chunked loop is 2,000 rows at a time.

Observed (main at 23369aa3), ``uv run python <this file>``:

  input: 40.0 MB float32
  get_highest_posterior_threshold:               peak 130.3 MB = 3.26 x input
      in 2,000-row chunks:                        peak  13.2 MB; thresholds identical
  get_HPD_spatial_coverage(threshold):            peak 270.0 MB = 6.75 x input
      (xarray: boolean mask times a float is a float64 array, then summed)
  get_HPD_spatial_coverage(bin_width, coverage):  peak 400.3 MB = 10.01 x input
      in 2,000-row chunks:                        peak  40.2 MB; sizes identical
  posterior_consistency_hpd_overlap(bin_width):   peak 400.4 MB = 10.01 x one input
  posterior_consistency_hpd_overlap(no bin_width): peak 130.4 MB = 3.26 x one input

Scaled to the reviewer's 4 GB posterior (1e6 x 1000 float32) these are 13 GB
and 40 GB on top of the input, which agrees with the estimated 17 GB and 44 GB
totals. Not run at that size.
"""

import tracemalloc

import numpy as np
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from non_local_detector.model_checking.posterior_consistency import (
    posterior_consistency_hpd_overlap,
)

n_time, n_bins, chunk = 20_000, 500, 2_000
rng = np.random.default_rng(0)
values = rng.random((n_time, n_bins), dtype=np.float32)
values /= values.sum(axis=1, keepdims=True)
posterior = xr.DataArray(
    values,
    dims=("time", "position"),
    coords={"position": np.arange(n_bins) * 2.0 + 1.0},
)
bin_width = np.full(n_bins, 2.0)
input_mb = values.nbytes / 1e6
print(f"input: {input_mb:.1f} MB {values.dtype}")


def peak_of(function):
    tracemalloc.start()
    tracemalloc.reset_peak()
    result = function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1e6


threshold, peak = peak_of(lambda: get_highest_posterior_threshold(values))
print(f"get_highest_posterior_threshold: peak {peak:.1f} MB = {peak / input_mb:.2f} x input")
chunked, peak = peak_of(
    lambda: np.concatenate(
        [get_highest_posterior_threshold(values[i : i + chunk]) for i in range(0, n_time, chunk)]
    )
)
print(f"    in {chunk}-row chunks: peak {peak:.1f} MB; identical: {np.array_equal(threshold, chunked)}")

size, peak = peak_of(lambda: get_HPD_spatial_coverage(posterior, threshold))
print(f"get_HPD_spatial_coverage(threshold): peak {peak:.1f} MB = {peak / input_mb:.2f} x input")

density_size, peak = peak_of(
    lambda: get_HPD_spatial_coverage(posterior, bin_width=bin_width, coverage=0.95)
)
print(f"get_HPD_spatial_coverage(bin_width, coverage): peak {peak:.1f} MB = {peak / input_mb:.2f} x input")
chunked, peak = peak_of(
    lambda: np.concatenate(
        [
            get_HPD_spatial_coverage(
                posterior[i : i + chunk], bin_width=bin_width, coverage=0.95
            )
            for i in range(0, n_time, chunk)
        ]
    )
)
print(f"    in {chunk}-row chunks: peak {peak:.1f} MB; identical: {np.array_equal(density_size, chunked)}")

likelihood = np.roll(values, 3, axis=1)
_, peak = peak_of(
    lambda: posterior_consistency_hpd_overlap(values, likelihood, bin_width=bin_width)
)
print(f"posterior_consistency_hpd_overlap(bin_width): peak {peak:.1f} MB = {peak / input_mb:.2f} x one input")
_, peak = peak_of(lambda: posterior_consistency_hpd_overlap(values, likelihood))
print(f"posterior_consistency_hpd_overlap(no bin_width): peak {peak:.1f} MB = {peak / input_mb:.2f} x one input")
