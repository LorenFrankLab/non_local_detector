"""model-checking.B1 through a detector's public fit/predict.

Claim under test: the one-ulp threshold excess of
get_highest_posterior_threshold shows up on real detector output when the
rows do not sum to 1, i.e. on one state's slice of a multi-state posterior,
``results.acausal_posterior.sel(state=...)``.

Reference: the boundary bin's own mass from a float64 loop (sort descending,
accumulate until the fraction of the row's mass reaches coverage).

Observed (main at 23369aa3), ``uv run python <this file>``;
ContFragSortedSpikesClassifier, 1-D track, 8 cells, 4,000 decoded bins:

  state 'Continuous' (float32, row sums 0.7755 to 0.9998):
      threshold above the boundary bin in 1.05% of rows; region short of 95%
      of the row's mass in 1.05%; smallest fraction held 0.8876;
      get_HPD_spatial_coverage smaller than the reference by 2 cm (one bin) in
      each of those rows
  state 'Fragmented' (row sums 0.0002 to 0.2245):
      4.52% of rows; smallest fraction held 0.9344; 2 cm smaller in each
  sum over states (rows sum to 1.0000): 0.00% of rows
"""

import numpy as np

from non_local_detector import ContFragSortedSpikesClassifier
from non_local_detector.model_checking import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)

rng = np.random.default_rng(0)
frequency = 500.0
n_time = 12_000
time = np.arange(n_time) / frequency
position = 50.0 + 45.0 * np.sin(2 * np.pi * time / 6.0)
spikes = []
for center in np.linspace(10, 90, 8):
    rate = 40.0 * np.exp(-0.5 * ((position - center) / 7.0) ** 2) + 0.5
    spikes.append(time[rng.random(n_time) < rate / frequency])

detector = ContFragSortedSpikesClassifier().fit(time, position, spikes)
decode_edges = time[:4001]
results = detector.predict(spikes, time_edges=decode_edges)


def reference_threshold(row: np.ndarray, coverage: float = 0.95) -> float:
    row = np.where(np.isnan(row), 0.0, row).astype(np.float64)
    order = np.sort(row)[::-1]
    total = order.sum()
    if not total > 0:
        return np.nan
    running = 0.0
    for value in order:
        running += value
        if running / total >= coverage:
            return float(value)
    return float(order[order > 0][-1])


def report(name: str, posterior) -> None:
    values = posterior.to_numpy()
    threshold = get_highest_posterior_threshold(values)
    reference = np.array([reference_threshold(row) for row in values])
    values64 = np.where(np.isnan(values), 0.0, values).astype(np.float64)
    sums = values64.sum(1)
    held = np.where(values >= threshold[:, None], values64, 0.0).sum(1) / sums
    above = threshold > reference
    print(
        f"{name} ({values.dtype}, row sums {sums.min():.4f} to {sums.max():.4f}): "
        f"threshold above boundary bin {above.mean():.2%}; region short of 95% "
        f"{(held < 0.95 - 1e-6).mean():.2%}; min fraction held {np.nanmin(held):.4f}"
    )
    if "position" in posterior.dims:
        size = get_HPD_spatial_coverage(posterior, threshold)
        reference_size = get_HPD_spatial_coverage(posterior, reference)
        short = size < reference_size
        if short.any():
            print(
                f"    HPD size smaller than reference in {short.mean():.2%} of rows, by "
                f"{np.unique(np.round(reference_size[short] - size[short], 6))} cm"
            )


per_state = {
    str(state): results.acausal_posterior.sel(state=state)
    for state in dict.fromkeys(results.state.values)
}
print("states:", list(per_state), "dims:", results.acausal_posterior.dims)
for name, posterior in per_state.items():
    report(f"state {name!r}", posterior)
report("sum over states", sum(per_state.values()))
