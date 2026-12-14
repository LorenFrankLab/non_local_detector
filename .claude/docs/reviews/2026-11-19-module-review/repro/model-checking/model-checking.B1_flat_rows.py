"""model-checking.B1, worst case: rows whose boundary bin is tied with many bins.

Claim under test: because get_highest_posterior_threshold returns
(x / const) * const, a row whose bins are all equal (a flat per-state slice,
row sum = the state's probability) can get a threshold one ulp above every
bin, so ``posterior >= threshold`` is empty and the "95% region" has size 0.

Reference: for a flat row the 95% region is ceil(0.95 * n_bins) bins or, with
the tie rule (all tied bins in or out), the whole row.

Observed (main at 23369aa3), ``uv run python <this file>``:

  flat rows, 50 bins, 20000 state probabilities drawn U(0.01, 0.99):
    float64: empty region in 5.73% of rows (reference: 0%); sizes seen 0 or 50
    float32: empty region in 5.53% of rows (reference: 0%); sizes seen 0 or 50
  get_HPD_spatial_coverage on the float32 rows (2 cm bins): 0.0 cm in 5.53% of
    rows, 100 cm in the rest
  rows normalised to sum 1 (1/50 in every bin): never empty
"""

import numpy as np
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)

n_bins = 50
rng = np.random.default_rng(0)
state_probability = rng.uniform(0.01, 0.99, 20000)

for dtype in (np.float64, np.float32):
    flat = (state_probability[:, None] / n_bins * np.ones((1, n_bins))).astype(dtype)
    threshold = get_highest_posterior_threshold(flat, 0.95)
    n_in_region = (flat >= threshold[:, None]).sum(axis=1)
    print(
        f"{np.dtype(dtype).name}: empty region in {(n_in_region == 0).mean():.2%} "
        f"of flat rows; region sizes seen {np.unique(n_in_region)}"
    )
    if dtype is np.float32:
        posterior = xr.DataArray(
            flat,
            dims=("time", "position"),
            coords={"position": 2.0 * np.arange(n_bins) + 1.0},
        )
        size = get_HPD_spatial_coverage(posterior, threshold)
        print(
            f"  get_HPD_spatial_coverage: {np.unique(size)} cm; "
            f"0 cm in {(size == 0).mean():.2%} of rows"
        )

normalised = np.full((1, n_bins), 1.0 / n_bins)
t = get_highest_posterior_threshold(normalised, 0.95)
print("normalised flat row: bins in region", int((normalised >= t[:, None]).sum()))
