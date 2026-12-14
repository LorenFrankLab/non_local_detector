"""model-checking.B6.

Claim: get_HPD_spatial_coverage rejects a stacked 2-D posterior
(dims (time, state_bins), with x_position / y_position as index levels) with
a message that states the naming rule but not the remedy
(``posterior.unstack("state_bins")``); and the message says any name ending
in ``_position`` qualifies while the check accepts a closed list.

Part 1 is the reviewer's synthetic array. Part 2 uses a real 2-D detector's
get_conditional_non_local_posterior(results).

Observed (main at 23369aa3), ``uv run python <this file>``:

  synthetic stacked: ValueError: posterior must have a 'position' dim or dims
      ending in '_position'; got ('time', 'state_bins')
  synthetic unstacked: [4. 4.]
  dim named 'linear_position': ValueError: ... got ('time', 'linear_position')
  detector (NonLocalSortedSpikesDetector, 2-D): conditional posterior dims
      ('time', 'state_bins'); threshold finite in every row;
      get_HPD_spatial_coverage -> the same ValueError;
      after .unstack('state_bins') -> works: areas 110 to 113.3 cm^2
"""

import numpy as np
import pandas as pd
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)

idx = pd.MultiIndex.from_product([[0.0, 1.0], [0.0, 1.0]], names=["x_position", "y_position"])
post = xr.DataArray(
    np.full((2, 4), 0.25),
    dims=("time", "state_bins"),
    coords=xr.Coordinates.from_pandas_multiindex(idx, "state_bins"),
)
try:
    get_HPD_spatial_coverage(post, np.array([0.25, 0.25]))
except ValueError as error:
    print("synthetic stacked: ValueError:", error)
print("synthetic unstacked:", get_HPD_spatial_coverage(post.unstack("state_bins"), np.array([0.25, 0.25])))

linear = xr.DataArray(
    np.full((2, 4), 0.25),
    dims=("time", "linear_position"),
    coords={"linear_position": [0.5, 1.5, 2.5, 3.5]},
)
try:
    get_HPD_spatial_coverage(linear, np.array([0.25, 0.25]))
except ValueError as error:
    print("dim named 'linear_position': ValueError:", error)

# --- through a detector ------------------------------------------------------
from non_local_detector import Environment, NonLocalSortedSpikesDetector  # noqa: E402

time = np.linspace(0.0, 1.0, 11)
position = np.column_stack((10.0 * time, 5.0 * time))
spikes = [np.array([0.1, 0.3, 0.6, 0.8])]
detector = NonLocalSortedSpikesDetector(
    sampling_frequency=10.0,
    environments=Environment(place_bin_size=2.0),
    infer_track_interior=False,
).fit(time, position, spikes)
results = detector.predict(spikes, time_edges=time, position=position, position_time=time)
posterior = detector.get_conditional_non_local_posterior(results)
threshold = get_highest_posterior_threshold(posterior)
print("detector conditional posterior dims:", posterior.dims, "threshold finite:", bool(np.isfinite(threshold).all()))
try:
    get_HPD_spatial_coverage(posterior, threshold)
except ValueError as error:
    print("detector stacked: ValueError:", error)
try:
    area = get_HPD_spatial_coverage(posterior.unstack("state_bins"), threshold)
    print("detector unstacked: area (cm^2)", area)
except Exception as error:  # noqa: BLE001 - report whatever the remedy does
    print("detector unstacked:", type(error).__name__, error)
