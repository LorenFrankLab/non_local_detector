"""HPD with unequal bin widths; map-speed boundary; sample_posterior NaN bins."""

import numpy as np
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_HPD_spatial_coverage,
    get_highest_posterior_threshold,
)
from non_local_detector.analysis.posterior import sample_posterior
from non_local_detector.environment import gaussian_smooth

# --- HPD with unequal bin widths -------------------------------------------
# Uniform density (1/150 per cm) on a track whose arm A has 50 bins of 2 cm
# and arm B has 50 bins of 1 cm (total length 150 cm). Density is constant, so
# any 95%-mass region has length >= 142.5 cm; the HPD (density >= c) is the
# whole track if we must include ties, and the *smallest* 50%-mass region has
# length 75 cm whatever bins are chosen.  Use a density that varies instead:
# density f(x) decreasing linearly; bins of different widths.
widths = np.concatenate([np.full(50, 2.0), np.full(50, 1.0)])
edges = np.concatenate([[0.0], np.cumsum(widths)])
centers = 0.5 * (edges[:-1] + edges[1:])
# A density on [0,150] that is flat: arm A (wide bins) density 1/150, arm B
# density slightly higher, 1.2/150 (renormalised).
density = np.where(centers < 100, 1.0, 1.5)
density = density / np.sum(density * widths)
mass = density * widths
post = xr.DataArray(mass[None], dims=("time", "position"), coords={"position": centers})
thr = get_highest_posterior_threshold(post, coverage=0.5)
cov = get_HPD_spatial_coverage(post, thr, bin_width=widths)
in_hpd = mass >= thr[0]
print("mass in reported HPD:", mass[in_hpd].sum(), "length:", cov[0])
print("reported HPD bins in arm A (low density, wide):", in_hpd[:50].sum(),
      " arm B (high density, narrow):", in_hpd[50:].sum())
# Brute-force smallest-length region with mass >= 0.5: take bins by density.
order = np.argsort(-density, kind="stable")
cum = np.cumsum(mass[order])
k = np.searchsorted(cum, 0.5) + 1
sel = order[:k]
print("true HPD (sort by density): mass", mass[sel].sum(), "length", widths[sel].sum())

# --- get_map_speed / gaussian_smooth boundary -------------------------------
fs = 500.0
speed = np.full(50, 100.0)  # constant decoded speed 100 cm/s over a 100 ms event
sm = gaussian_smooth(speed, 0.0025, fs)
print("smoothed constant speed, first 4 / last 2 samples:", sm[:4].round(2), sm[-2:].round(2))

# --- sample_posterior with NaN (off-track) bins -----------------------------
p = np.array([[0.2, np.nan, 0.8]])
try:
    s = sample_posterior(p, np.array([0.0, 1.0, 2.0, 3.0]), n_samples=5, rng=0)
    print("sample_posterior with a NaN bin ->", s)
except Exception as e:  # noqa: BLE001
    print("sample_posterior with a NaN bin raised", type(e).__name__, e)
