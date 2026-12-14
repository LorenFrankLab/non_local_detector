"""model-checking.B4.

Claim: posterior_consistency_hpd_overlap returns 0.0 (the value for disjoint
regions) for a row whose posterior or likelihood has no mass (all NaN or all
zero), where get_highest_posterior_threshold and get_HPD_spatial_coverage
return NaN for the same row.

Observed (main at 23369aa3), ``uv run python <this file>``:

  overlap (no bin_width):   [0. 1.]   mean 0.5, nanmean of the defined row would be 1.0
  overlap (bin_width=ones): [0. 1.]
  all-zero row:             [0. 1.]
  threshold of the posterior:        [nan 0.125]
  get_HPD_spatial_coverage:          [nan  4.]
"""

import numpy as np
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from non_local_detector.model_checking.posterior_consistency import (
    posterior_consistency_hpd_overlap,
)

posterior = np.array([[np.nan] * 4, [0.125, 0.125, 0.25, 0.5]])
likelihood = np.array([[0.25] * 4, [0.125, 0.125, 0.25, 0.5]])

overlap = posterior_consistency_hpd_overlap(posterior, likelihood)
print("overlap (no bin_width):", overlap, "mean", overlap.mean())
print(
    "overlap (bin_width=ones):",
    posterior_consistency_hpd_overlap(posterior, likelihood, bin_width=np.ones(4)),
)
zero = posterior.copy()
zero[0] = 0.0
print("all-zero row:", posterior_consistency_hpd_overlap(zero, likelihood))
threshold = get_highest_posterior_threshold(posterior)
print("threshold of the posterior:", threshold)
post = xr.DataArray(
    posterior, dims=("time", "position"), coords={"position": [0.5, 1.5, 2.5, 3.5]}
)
print("get_HPD_spatial_coverage:", get_HPD_spatial_coverage(post, threshold))
