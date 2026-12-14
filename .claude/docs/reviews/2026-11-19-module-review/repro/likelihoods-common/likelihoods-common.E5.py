"""likelihoods-common.E5 -- No-Spike likelihood needs only each bin's total spike count.

Claim
-----
With one rate for every neuron, ``predict_no_spike_log_likelihood``
(likelihoods/no_spike.py:140-178) equals ``N_bin * log(rate * dt) - n_neurons *
rate * dt``. It instead builds an ``(n_rows, n_neurons)`` int64 count matrix per
block on the host, moves it to the device and scans over neurons
(``poisson_row_log_likelihood``, common/poisson.py:269-286). ``_time_bin_sizes``
duplicates ``rows.durations()``.

This is a maintainability finding, so nothing is timed. The script only shows
how far the function is from the closed form (float64 NumPy, total counts from
``np.histogram``), which is what a simplification would have to stay within.

Run from the repository root:

    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E5.py

Observed (main at 23369aa3, 2026-11-19, macOS arm64 CPU, float32):

    rate 1e-10 Hz: function vs float64 closed form max |diff| 3.8e-05 on values up to 321.6 (relative 1.2e-07); float32 closed form vs function max |diff| 3.1e-05, bitwise equal rows 18359/20000
    rate 0.001 Hz: function vs float64 closed form max |diff| 5.7e-05 on values up to 144.3 (relative 3.9e-07); float32 closed form vs function max |diff| 5.3e-05, bitwise equal rows 2454/20000
    rate 0 Hz: rows with spikes are -inf in both: True ; rows without spikes equal 0 in both: True
    _time_bin_sizes=np.diff(edges) gives a bitwise identical result: True
    rows.durations() equals np.diff(edges)[start:stop] bitwise: True

(20,000 bins of about 2 ms with jittered edges, 32 neurons, 200-4,000 spikes each.)

So the function matches the float64 closed form to float32 rounding (1e-7 to
4e-7 of the largest row value), and a float32 closed form is within the same
distance of the function but is not bitwise equal to it: the two exact-equality
tests named in the report would need a tolerance, and the golden regression
would have to be checked before changing the arithmetic.
"""

import jax.numpy as jnp
import numpy as np
from scipy.special import xlogy

import non_local_detector
from non_local_detector.likelihoods.common import prepare_decode_rows
from non_local_detector.likelihoods.no_spike import predict_no_spike_log_likelihood

print("non_local_detector.__file__ =", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

rng = np.random.default_rng(0)
n_bins, n_neurons = 20_000, 32
edges = np.arange(n_bins + 1) * 0.002 + rng.uniform(0, 1e-5, n_bins + 1).cumsum()
spike_times = [
    np.sort(rng.uniform(edges[0], edges[-1], size=rng.integers(200, 4_000)))
    for _ in range(n_neurons)
]
durations = np.diff(edges)
total_counts = np.histogram(np.concatenate(spike_times), bins=edges)[0]

for rate in (1e-10, 1e-3):
    value = np.asarray(
        predict_no_spike_log_likelihood(
            spike_times, rate, time_edges=edges, disable_progress_bar=True
        )
    )[:, 0]
    reference = xlogy(total_counts, rate * durations) - n_neurons * rate * durations
    closed_float32 = np.asarray(
        jnp.asarray(total_counts) * jnp.log(rate * jnp.asarray(durations))
        - n_neurons * rate * jnp.asarray(durations)
    )
    difference = np.abs(value - reference).max()
    print(
        f"rate {rate:g} Hz: function vs float64 closed form max |diff| "
        f"{difference:.1e} on values up to {np.abs(reference).max():.1f} "
        f"(relative {difference / np.abs(reference).max():.1e}); float32 closed "
        f"form vs function max |diff| {np.abs(closed_float32 - value).max():.1e}, "
        f"bitwise equal rows {int((closed_float32 == value).sum())}/{n_bins}"
    )

zero = np.asarray(
    predict_no_spike_log_likelihood(
        spike_times, 0.0, time_edges=edges, disable_progress_bar=True
    )
)[:, 0]
print(
    "rate 0 Hz: rows with spikes are -inf in both:",
    bool(np.all(np.isneginf(zero[total_counts > 0]))),
    "; rows without spikes equal 0 in both:",
    bool(np.all(zero[total_counts == 0] == 0.0)),
)

default = predict_no_spike_log_likelihood(
    spike_times, 1e-10, time_edges=edges, disable_progress_bar=True
)
prepared = predict_no_spike_log_likelihood(
    spike_times,
    1e-10,
    time_edges=edges,
    disable_progress_bar=True,
    _time_bin_sizes=durations,
)
print(
    "_time_bin_sizes=np.diff(edges) gives a bitwise identical result:",
    bool(np.array_equal(np.asarray(default), np.asarray(prepared))),
)
rows = prepare_decode_rows(edges, slice(123, 4_567))
print(
    "rows.durations() equals np.diff(edges)[start:stop] bitwise:",
    bool(np.array_equal(rows.durations(), durations[123:4_567])),
)
