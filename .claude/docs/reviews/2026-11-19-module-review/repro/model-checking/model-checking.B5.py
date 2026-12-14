"""model-checking.B5.

Claim: posterior_consistency_kl_divergence returns NaN for every row when
the posterior has NaN (non-interior) bins, as detector results do for
track-graph gap bins and off-track bins of a 2-D grid, while the HPD siblings
skip NaN bins.

Part 1 is the direct call. Part 2 goes through a detector's public
fit/predict on a 2-D open field with an inferred track interior, to see what
the stored posterior and log likelihood hold in non-interior bins.

Reference: sum(p * log(p / q)) in float64 over the bins that are not NaN.

Observed (main at 23369aa3), ``uv run python <this file>``:

  direct: KL [nan]; HPD overlap [1.]; reference over finite bins 0.0
  detector (SortedSpikesDecoder, 2-D L-shaped track, 5 cm bins, 1000 decoded
  bins, predict(..., return_outputs="log_likelihood")):
    posterior dims ('time', 'state_bins'), shape (1000, 81)
    posterior NaN bins per row: 67 of 81; log_likelihood NaN bins per row: 67
    KL rows that are NaN: 1000 of 1000
    KL after dropping the NaN columns: 0 NaN rows, max abs difference from the
        float64 reference 5.5e-07
    HPD overlap on the same arrays, NaN bins left in: 0 NaN rows
"""

import numpy as np

from non_local_detector.model_checking.posterior_consistency import (
    posterior_consistency_hpd_overlap,
    posterior_consistency_kl_divergence,
)

p = np.array([[0.5, np.nan, 0.5]])
print("direct: KL", posterior_consistency_kl_divergence(p, p))
print("        HPD overlap", posterior_consistency_hpd_overlap(p, p))

# --- through a detector ------------------------------------------------------
from non_local_detector import Environment, SortedSpikesDecoder  # noqa: E402

rng = np.random.default_rng(0)
n_time = 4000
time = np.arange(n_time) / 500.0
# An L-shaped path in a 2-D field, so the bounding grid has off-track bins.
s = np.abs(((np.arange(n_time) / 800.0) % 2.0) - 1.0) * 60.0  # 0..60 cm
x = np.where(s < 30.0, s, 30.0)
y = np.where(s < 30.0, 0.0, s - 30.0)
position = np.column_stack((x, y)) + rng.normal(0, 0.3, (n_time, 2))
centers = np.linspace(0, 60, 6)
spikes = []
for center in centers:
    rate = 30.0 * np.exp(-0.5 * ((s - center) / 6.0) ** 2)
    spikes.append(time[rng.random(n_time) < rate / 500.0])

decoder = SortedSpikesDecoder(
    environments=Environment(place_bin_size=5.0), sorted_spikes_algorithm="sorted_spikes_kde"
).fit(time, position, spikes)
edges = np.concatenate((time, [time[-1] + 1 / 500.0]))[:1001]
results = decoder.predict(spikes, time_edges=edges, return_outputs="log_likelihood")

posterior = results.acausal_posterior.sel(state=results.state.values[0])
posterior_array = np.asarray(posterior).reshape(posterior.shape[0], -1)
log_likelihood = np.asarray(results.log_likelihood).reshape(posterior_array.shape[0], -1)
print("posterior dims", posterior.dims, "shape", posterior_array.shape)
print(
    "posterior NaN bins per row:",
    np.unique(np.isnan(posterior_array).sum(1)),
    "of",
    posterior_array.shape[1],
)
print("log_likelihood shape", log_likelihood.shape, "NaN bins per row:", np.unique(np.isnan(log_likelihood).sum(1)))
if log_likelihood.shape == posterior_array.shape:
    likelihood = np.exp(log_likelihood - np.nanmax(log_likelihood, axis=1, keepdims=True))
    likelihood /= np.nansum(likelihood, axis=1, keepdims=True)
    kl = posterior_consistency_kl_divergence(posterior_array, likelihood)
    print("KL rows that are NaN:", int(np.isnan(kl).sum()), "of", kl.size)
    keep = ~np.isnan(posterior_array).all(axis=0)
    kl_kept = posterior_consistency_kl_divergence(
        posterior_array[:, keep], likelihood[:, keep]
    )
    p64 = posterior_array[:, keep].astype(np.float64)
    q64 = likelihood[:, keep].astype(np.float64)
    p64 = p64 / p64.sum(1, keepdims=True)
    q64 = q64 / q64.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        reference = np.where(p64 > 0, p64 * np.log(p64 / q64), 0.0).sum(1)
    print(
        "KL after dropping NaN columns: NaN rows",
        int(np.isnan(kl_kept).sum()),
        "max abs difference from float64 reference",
        float(np.nanmax(np.abs(kl_kept - reference))),
    )
    overlap = posterior_consistency_hpd_overlap(posterior_array, likelihood)
    print("HPD overlap on the same arrays with NaN bins: NaN rows", int(np.isnan(overlap).sum()))
