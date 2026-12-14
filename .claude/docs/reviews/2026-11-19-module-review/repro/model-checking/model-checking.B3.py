"""model-checking.B3.

Claim: (n_time, 1) column inputs are mishandled without an error by two
paths that commit a8913e33 did not cover:
  (a) point_process_residuals with a column intensity and 1-D spikes returns
      a length n_time**2 array;
  (b) uniform_rescaled_ISIs(..., discrete_time_correction=False) with two
      columns integrates along the length-1 axis and returns zeros (NaN with
      the default short-trial adjustment).

Reference: the 1-D call of the same function, and for (a) the plain NumPy
cumulative sum of observed minus expected.

Observed (main at 23369aa3), ``uv run python <this file>``:

  (a) 1-D: shape (5,)   values [-0.1 -0.2 -0.3 -0.4 -0.5] (equals the reference)
      column intensity, 1-D spikes: shape (25,), last value -2.5
      column intensity, column spikes: ValueError "is_spike must match
          conditional_intensity rows" (they do match; the integral was flattened)
      Hz, column intensity: ValueError "conditional_intensity must have nonempty
          one-dimensional rows" (the clear message)
  (b) corrected (default), columns: [0.27580118 0.22130848 0.18735016]
      uncorrected, columns, adjust_for_short_trials=False: [0. 0. 0.]
      uncorrected, columns, default adjustment: [nan nan nan] + RuntimeWarning
          "invalid value encountered in divide"
      uncorrected, 1-D, adjust_for_short_trials=False: [0.18126925 0.32967995 0.32967995]
  TimeRescaling (always squeezes) with columns and discrete_time_correction=False:
      [0.18126925 0.32967995 0.32967995]
"""

import warnings

import numpy as np

from non_local_detector.model_checking.sorted_spikes import (
    TimeRescaling,
    point_process_residuals,
    uniform_rescaled_ISIs,
)

# (a) residuals
ci = np.full(5, 0.1)
spikes = np.zeros(5, bool)
one_d = point_process_residuals(ci, spikes)
print("(a) 1-D:", one_d.shape, one_d, "reference", np.cumsum(spikes - ci))
mixed = point_process_residuals(ci[:, None], spikes)
print("    column intensity, 1-D spikes:", mixed.shape, "last value", mixed[-1])
try:
    both = point_process_residuals(ci[:, None], spikes[:, None])
    print("    column intensity, column spikes:", both.shape, both.ravel())
except ValueError as error:
    print("    column intensity, column spikes: ValueError:", error)
try:
    hz = point_process_residuals(
        ci[:, None], spikes, rate_units="Hz", time=np.arange(5.0)
    )
    print("    Hz column intensity:", hz.shape)
except ValueError as error:
    print("    Hz column intensity: ValueError:", error)

# (b) uncorrected transform
ci6 = np.full((6, 1), 0.2)
sp6 = np.array([0, 1, 0, 1, 0, 1])[:, None]
print("(b) corrected, columns:", uniform_rescaled_ISIs(ci6, sp6, adjust_for_short_trials=False))
print(
    "    uncorrected, columns, no adjustment:",
    uniform_rescaled_ISIs(
        ci6, sp6, adjust_for_short_trials=False, discrete_time_correction=False
    ),
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = uniform_rescaled_ISIs(ci6, sp6, discrete_time_correction=False)
print("    uncorrected, columns, default adjustment:", out, [str(w.message) for w in caught])
print(
    "    uncorrected, 1-D, no adjustment:",
    uniform_rescaled_ISIs(
        ci6[:, 0],
        sp6[:, 0],
        adjust_for_short_trials=False,
        discrete_time_correction=False,
    ),
)
print(
    "    TimeRescaling, columns, uncorrected:",
    TimeRescaling(ci6, sp6, discrete_time_correction=False).uniform_rescaled_ISIs(),
)
