"""clusterless-kde-diffusion.E4: kernel evaluations of the clusterless KDE Local path.

Claim
-----
Per chunk the Local path evaluates the occupancy KDE (one sample per tracked
position sample with positive weight) at every decode spike of every electrode
and at every time bin, and every electrode's ground-process KDE at every time
bin. With T bins, about T occupancy samples and S spikes on E electrodes that
is T**2 + 2 S T kernel evaluations against S**2 / E for the marked term.

What this script does (counts kernel evaluations; no timing)
------------------------------------------------------------
Fits 8 electrodes on a simulated run with position sampled at the 500 Hz
decode rate, then runs one Local prediction over the same recording (what EM
and a decode of the training epoch do), with wrappers that add up
points x samples for every density call and the padded spikes x padded
encoding samples of the marked kernel. Two recording lengths show the scaling.

Observed (2026-11-19, main at 23369aa3, macOS arm64, JAX 0.9.0)
---------------------------------------------------------------
   T bins   occ@rows   occ@spikes   ground@rows    marked   position-only / marked
    5,000    2.50e7      1.04e7       8.00e6      4.59e5           95
   10,000    1.00e8      4.14e7       3.20e7      1.84e6           95

(occ@rows = occupancy KDE at the time bins, T x T; occ@spikes = occupancy KDE
at the decode spikes, padded spikes x padded occupancy samples summed over
electrodes; ground@rows = each electrode's ground-process KDE at the time
bins; marked = the joint position-mark kernel.)

Doubling the recording multiplies every term by about 4, so the ratio holds:
about 99% of the Local path's kernel evaluations are position-only densities.
At the finding's sizes (T = 709,000, S = 530,000, E = 22) the same formulas
give 5.0e11 + 3.8e11 + 3.8e11 against 1.3e10.

Not measured: seconds per term (a position-only evaluation is one exp, a
marked one is a GEMM over the features). To measure at small size, time the
warm Local predict here at the two lengths: about 4x means these terms set
the time.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E4.py
"""

import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
    predict_clusterless_kde_log_likelihood,
)
from non_local_detector.likelihoods.common import kernel_density

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)

counts: dict[str, float] = {}

original_true = clusterless_kde.true_kde_log_density
original_kde = kernel_density.kde_log_density
original_marked = clusterless_kde._add_electrode_local_terms


def counting_true(points, samples, *args, **kwargs):
    counts["occ@spikes"] += points.shape[0] * samples.shape[0]
    return original_true(points, samples, *args, **kwargs)


def counting_kde(model, points):
    key = "occ@rows" if model is counts["occupancy_model"] else "ground@rows"
    counts[key] += np.shape(points)[0] * model.samples_.shape[0]
    return original_kde(model, points)


def counting_marked(log_likelihood, expected, spike_positions, features, row_ids,
                    encoding_positions, *args, **kwargs):
    counts["marked"] += spike_positions.shape[0] * encoding_positions.shape[0]
    return original_marked(
        log_likelihood, expected, spike_positions, features, row_ids,
        encoding_positions, *args, **kwargs,
    )


clusterless_kde.true_kde_log_density = counting_true
kernel_density.kde_log_density = counting_kde
clusterless_kde._add_electrode_local_terms = counting_marked

N_ELECTRODES, RATE, DT = 8, 20.0, 0.002
print(
    f"{'T bins':>8} {'occ@rows':>10} {'occ@spikes':>11} {'ground@rows':>12} "
    f"{'marked':>9} {'position-only / marked':>23}"
)
for n_bins in (5_000, 10_000):
    rng = np.random.default_rng(0)
    duration = n_bins * DT
    position_time = (np.arange(n_bins) + 0.5) * DT  # tracking at the decode rate
    position = (50 + 45 * np.sin(2 * np.pi * position_time / 5))[:, None]
    environment = Environment(
        place_bin_size=2.0, position_range=[(0.0, 100.0)]
    ).fit_place_grid(position, infer_track_interior=False)
    n_spikes = int(RATE * duration)
    spike_times = [
        np.sort(rng.uniform(DT, duration - DT, n_spikes)) for _ in range(N_ELECTRODES)
    ]
    features = [rng.normal(0, 30, (n_spikes, 4)) for _ in range(N_ELECTRODES)]
    model = fit_clusterless_kde_encoding_model(
        position_time,
        position,
        spike_times,
        features,
        environment,
        disable_progress_bar=True,
    )
    for key in ("occ@rows", "occ@spikes", "ground@rows", "marked"):
        counts[key] = 0.0
    # predict swaps in a block-size copy of the model, memoised per prediction;
    # the fitted block size already matches, so the model itself is evaluated.
    counts["occupancy_model"] = model["occupancy_model"]
    predict_clusterless_kde_log_likelihood(
        position_time,
        position,
        spike_times,
        features,
        time_edges=np.arange(n_bins + 1) * DT,
        is_local=True,
        mark_reference=[None] * N_ELECTRODES,
        **model,
    )
    position_only = counts["occ@rows"] + counts["occ@spikes"] + counts["ground@rows"]
    print(
        f"{n_bins:8d} {counts['occ@rows']:10.3g} {counts['occ@spikes']:11.3g} "
        f"{counts['ground@rows']:12.3g} {counts['marked']:9.3g} "
        f"{position_only / counts['marked']:23.0f}"
    )

T, S, E = 709_000, 530_000, 22
print(
    f"finding's sizes: T*T = {T * T:.2g}, S*T (occupancy at spikes) = {S * T:.2g}, "
    f"T*S (ground at rows) = {T * S:.2g}, marked S*S/E = {S * S / E:.2g}"
)
