"""model-checking.B2.

Claim: get_highest_posterior_threshold, and posterior_consistency_hpd_overlap
without bin_width, accept any coverage (95, 0, negative, NaN) silently, while
the same request with bin_width raises ValueError.

Observed (main at 23369aa3), ``uv run python <this file>``:

  overlap(p, q, coverage=0.5)          -> [0.]
  overlap(p, q, coverage=95)           -> [1.]   (whole support, reads as agreement)
  overlap(p, q, coverage=nan)          -> [1.]
  overlap(p, q, coverage=0)            -> [0.]   (top bin of each)
  overlap(p, q, coverage=95, bin_width=ones) -> ValueError: coverage must be in (0, 1]; got 95.
  threshold(p, coverage=95)  -> [0.125]  (the row minimum)
  threshold(p, coverage=nan) -> [0.125]
  threshold(p, coverage=0)   -> [0.5]
  threshold(p, coverage=-1)  -> [0.5]
  get_HPD_spatial_coverage(post, threshold(post, coverage=95)) -> [4.] (4 bins of 1 cm: the full track)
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

p = np.array([[0.5, 0.25, 0.125, 0.125]])
q = np.array([[0.125, 0.125, 0.25, 0.5]])

for coverage in (0.5, 95, np.nan, 0):
    print(f"overlap coverage={coverage}:", posterior_consistency_hpd_overlap(p, q, coverage=coverage))
try:
    posterior_consistency_hpd_overlap(p, q, coverage=95, bin_width=np.ones(4))
except ValueError as error:
    print("overlap coverage=95 with bin_width: ValueError:", error)

for coverage in (95, np.nan, 0, -1):
    print(f"threshold coverage={coverage}:", get_highest_posterior_threshold(p, coverage=coverage))

post = xr.DataArray(p, dims=("time", "position"), coords={"position": [0.5, 1.5, 2.5, 3.5]})
print(
    "spatial coverage with coverage=95 threshold:",
    get_HPD_spatial_coverage(post, get_highest_posterior_threshold(post, coverage=95)),
)
try:
    get_HPD_spatial_coverage(post, bin_width=np.ones(4), coverage=95)
except ValueError as error:
    print("get_HPD_spatial_coverage(bin_width, coverage=95): ValueError:", error)
