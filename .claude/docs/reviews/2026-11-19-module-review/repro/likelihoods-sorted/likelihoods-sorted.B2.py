# likelihoods-sorted.B2
#
# Claim: the diffusion and MRF local likelihoods give a decode row whose
# interpolated position is NaN a finite log likelihood, computed from the rates
# of the interior bin nearest coordinate 0, where the KDE and GLM local
# likelihoods return NaN for the same row. Direct calls only: a detector marks
# such bins missing before the likelihood is used.
#
# Reference: the Poisson term sum_n [count_n * log(rate_n * dt) - rate_n * dt]
# in float64 NumPy with rate_n = place_fields[n, get_bin_ind(0.0)].
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B2.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import warnings

import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    fit_sorted_spikes_diffusion_encoding_model,
    predict_sorted_spikes_diffusion_log_likelihood,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
    predict_sorted_spikes_glm_log_likelihood,
)
from non_local_detector.likelihoods.sorted_spikes_kde import (
    fit_sorted_spikes_kde_encoding_model,
    predict_sorted_spikes_kde_log_likelihood,
)
from non_local_detector.likelihoods.sorted_spikes_mrf import (
    fit_sorted_spikes_mrf_encoding_model,
    predict_sorted_spikes_mrf_log_likelihood,
)
from non_local_detector.models._input_validation import _missing_bins

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
warnings.simplefilter("ignore")

rng = np.random.default_rng(0)
dt = 0.002
time = np.arange(10_000) * dt  # 20 s at 500 Hz
# The track runs 40-140 cm, so coordinate 0 is outside it and the nearest
# interior bin is the first one.
position = 90 + 50 * np.sin(2 * np.pi * time / 4.0)
field_centers = (60.0, 90.0, 120.0)
spike_times = [
    time[rng.random(time.size) < 20.0 * np.exp(-((position - c) ** 2) / 200.0) * dt]
    for c in field_centers
]

env = Environment(place_bin_size=2.0)
env.fit_place_grid(position[:, None])
interior = env.is_track_interior_.ravel()

# Decode grid: one bin per position sample over 1 s, with sample 250 missing.
start = 200
n_bins = 100
time_edges = time[start] - dt / 2 + dt * np.arange(n_bins + 1)
decode_position = position.copy()
nan_sample = start + 50
decode_position[nan_sample] = np.nan
centers = 0.5 * (time_edges[:-1] + time_edges[1:])
counts = np.stack([np.histogram(s, time_edges)[0] for s in spike_times], axis=1)

fits = {
    "sorted_spikes_diffusion": (
        fit_sorted_spikes_diffusion_encoding_model,
        predict_sorted_spikes_diffusion_log_likelihood,
        {"position_std": 6.0},
    ),
    "sorted_spikes_mrf": (
        fit_sorted_spikes_mrf_encoding_model,
        predict_sorted_spikes_mrf_log_likelihood,
        {},
    ),
    "sorted_spikes_kde": (
        fit_sorted_spikes_kde_encoding_model,
        predict_sorted_spikes_kde_log_likelihood,
        {"position_std": 6.0},
    ),
    "sorted_spikes_glm": (
        fit_sorted_spikes_glm_encoding_model,
        predict_sorted_spikes_glm_log_likelihood,
        {},
    ),
}

bin_at_zero = int(np.asarray(env.get_bin_ind(np.zeros((1, 1))))[0])
print(
    f"get_bin_ind(0.0) = {bin_at_zero}, centre "
    f"{env.place_bin_centers_[bin_at_zero, 0]:.1f} cm, interior = {interior[bin_at_zero]}; "
    f"animal at {position[nan_sample]:.1f} cm at the missing sample"
)

for name, (fit, predict, params) in fits.items():
    model = fit(
        time, position[:, None], spike_times, env, disable_progress_bar=True, **params
    )
    local = np.asarray(
        predict(
            time,
            decode_position[:, None],
            spike_times,
            **model,
            time_edges=time_edges,
            is_local=True,
        ),
        dtype=np.float64,
    )[:, 0]
    # Rows 49-51 are centred on the samples before, at and after the NaN one.
    bad_rows = np.array([49, 50, 51])
    line = (
        f"{name}: local log likelihood on rows {bad_rows.tolist()} "
        f"{np.array2string(local[bad_rows], precision=4)}"
    )
    if name in ("sorted_spikes_diffusion", "sorted_spikes_mrf"):
        rates = np.asarray(model["place_fields"], dtype=np.float64)[:, bin_at_zero]
        durations = np.diff(time_edges)[bad_rows]
        expected = (
            counts[bad_rows] * np.log(rates[None] * durations[:, None])
            - rates[None] * durations[:, None]
        ).sum(axis=1)
        line += (
            f"; Poisson term at the bin of coordinate 0: "
            f"{np.array2string(expected, precision=4)} "
            f"(abs difference per row "
            f"{np.array2string(np.abs(local[bad_rows] - expected), precision=2)})"
        )
    print(line)

flagged = _missing_bins(time_edges, None, time, decode_position[:, None])
print(
    "detector: _missing_bins marks rows",
    np.flatnonzero(flagged).tolist(),
    "as missing, so a detector never uses the rows above",
)

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# get_bin_ind(0.0) = 0, centre 41.0 cm, interior = True; animal at 125.4 cm at the missing sample
# sorted_spikes_diffusion: local log likelihood on rows [49, 50, 51] [-0.011 -0.011 -0.027]; Poisson term at the bin of coordinate 0: [-0.011 -0.011 -0.011] (abs difference per row [8.21e-10 8.21e-10 1.61e-02])
# sorted_spikes_mrf: local log likelihood on rows [49, 50, 51] [-0.0072 -0.0072 -0.0332]; Poisson term at the bin of coordinate 0: [-0.0072 -0.0072 -0.0072] (abs difference per row [4.58e-10 4.58e-10 2.60e-02])
# sorted_spikes_kde: local log likelihood on rows [49, 50, 51] [    nan     nan -0.0279]
# sorted_spikes_glm: local log likelihood on rows [49, 50, 51] [    nan     nan -0.0328]
# detector: _missing_bins marks rows [49, 50, 51] as missing, so a detector never uses the rows above
