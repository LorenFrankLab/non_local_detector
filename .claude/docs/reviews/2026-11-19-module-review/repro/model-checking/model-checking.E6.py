"""model-checking.E6 (tests): the comparison the missing test would make.

Claim: with discrete_time_correction=False, adjust_for_short_trials=True runs
_max_transformed_interval and divides by its expon.cdf (sorted_spikes.py
lines 428-452 and 691-696), and no test executes those lines: every test
that passes discrete_time_correction=False also passes
adjust_for_short_trials=False (grep of tests/: test_sorted_spikes.py lines
141, 509, 685; test_physical_rate_units.py lines 100, 127, 155, 178, 284).

This script does not show a defect in src. It evaluates that path against the
closed form, so the values are known to be right today and a test can start
from it.

Reference (constant expected count c per bin, unit-spaced trapezoids, spikes
in bins k_1 < k_2 < ...): Lambda(k) = c * k;
    u_i = (1 - exp(-(Lambda(k_i) - Lambda(k_{i-1})))) / (1 - exp(-(Lambda(n-1) - Lambda(k_{i-1}))))
with Lambda(k_0) = 0.

Observed (main at 23369aa3), ``uv run python <this file>``:

  function, uncorrected, default adjustment: [0.45873551 0.5894576  0.87919634]
  closed form:                               [0.45873551 0.5894576  0.87919634]
  max abs difference 2.2e-16 (function) and 2.2e-16 (TimeRescaling with the flag on)
  with `+ rescaled_ISIs` dropped from _max_transformed_interval the values
      would be [0.51405026 0.78798486 3.61409565] (the last is above 1)
"""

import numpy as np

from non_local_detector.model_checking.sorted_spikes import (
    TimeRescaling,
    uniform_rescaled_ISIs,
)

c, n = 0.05, 40
ci = np.full(n, c)
spike_bins = np.array([10, 22, 36])
spikes = np.zeros(n, bool)
spikes[spike_bins] = True

observed = uniform_rescaled_ISIs(ci, spikes, discrete_time_correction=False)
from_class = TimeRescaling(
    ci, spikes, adjust_for_short_trials=True, discrete_time_correction=False
).uniform_rescaled_ISIs()

cumulative = c * np.arange(n)  # trapezoid of a constant at unit spacing
at_spike = cumulative[spike_bins]
previous = np.concatenate(([0.0], at_spike[:-1]))
expected = -np.expm1(-(at_spike - previous)) / -np.expm1(-(cumulative[-1] - previous))
print("function, uncorrected, default adjustment:", observed)
print("closed form:                              ", expected)
print(
    "max abs difference",
    float(np.abs(observed - expected).max()),
    "(function) and",
    float(np.abs(from_class - expected).max()),
    "(TimeRescaling with the flag on)",
)
wrong = -np.expm1(-(at_spike - previous)) / -np.expm1(-(cumulative[-1] - at_spike))
print("with `+ rescaled_ISIs` dropped the values would be", wrong)
