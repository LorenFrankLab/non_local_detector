"""model-checking.B7 (and the same engineering one-liner).

Claim: uniform_rescaled_ISIs defaults to adjust_for_short_trials=True and
TimeRescaling to False, so the same data give different uniform values (and
KS statistics) from the two entry points.

Reference: the documented formula, in plain NumPy with the same seed-0 draw:
    xi = sum(q between spikes) - log(1 - r (1 - exp(-q_spike)))
    u = 1 - exp(-xi);  adjusted: u / (1 - exp(-sum(q after previous spike))).

Observed (main at 23369aa3), ``uv run python <this file>``:

  function default : [0.44918234 0.72091511]
  class default    : [0.41231121 0.61834758]
  reference unadjusted [0.41231121 0.61834758]; adjusted [0.44918234 0.72091511]
  ratio class/function = the divisor: [0.917915 0.85772593]
  with adjust_for_short_trials passed explicitly to both: identical
  KS statistic (2 spikes): function 0.199, class 0.162
  long recording, 20000 bins, q = 0.02, 416 spikes: KS 0.0360 from both; 12 of
      416 values differ by more than 1e-6 (the last intervals), max 0.035
"""

import numpy as np

from non_local_detector.model_checking.sorted_spikes import (
    TimeRescaling,
    ks_statistic,
    uniform_rescaled_ISIs,
)

ci = np.full(50, 0.05)
s = np.zeros(50, bool)
s[[10, 30]] = True

function_default = uniform_rescaled_ISIs(ci, s)
class_default = TimeRescaling(ci, s).uniform_rescaled_ISIs()
print("function default :", function_default)
print("class default    :", class_default)

# Independent reference with the documented formula and the seed-0 draw.
r = np.random.default_rng(0).uniform(size=2)
spike_bins = np.array([10, 30])
between = np.array([ci[:10].sum(), ci[11:30].sum()])
xi = between - np.log1p(-r * (1 - np.exp(-ci[spike_bins])))
unadjusted = 1 - np.exp(-xi)
remaining = np.array([ci.sum(), ci[11:].sum()])
adjusted = unadjusted / (1 - np.exp(-remaining))
print("reference unadjusted", unadjusted, "adjusted", adjusted)
print("ratio class/function:", class_default / function_default, "divisor", 1 - np.exp(-remaining))
print(
    "explicit True on both identical:",
    np.array_equal(
        uniform_rescaled_ISIs(ci, s, adjust_for_short_trials=True),
        TimeRescaling(ci, s, adjust_for_short_trials=True).uniform_rescaled_ISIs(),
    ),
    "| explicit False on both identical:",
    np.array_equal(
        uniform_rescaled_ISIs(ci, s, adjust_for_short_trials=False),
        TimeRescaling(ci, s, adjust_for_short_trials=False).uniform_rescaled_ISIs(),
    ),
)


def ks(u: np.ndarray) -> float:
    return float(ks_statistic(np.sort(u), (np.arange(u.size) + 0.5) / u.size))


print("KS (2 spikes): function", ks(function_default), "class", ks(class_default))

# A long single recording: how much does the default matter there?
rng = np.random.default_rng(3)
q = np.full(20000, 0.02)
spikes = rng.random(q.size) < -np.expm1(-q)
f = uniform_rescaled_ISIs(q, spikes)
c = TimeRescaling(q, spikes).uniform_rescaled_ISIs()
print(
    f"long recording, {int(spikes.sum())} spikes: KS function {ks(f):.4f} class {ks(c):.4f}; "
    f"values differing by more than 1e-6: {(np.abs(f - c) > 1e-6).sum()}; max diff {np.abs(f - c).max():.3g}"
)
