"""clusterless-kde-diffusion.E2: one compiled density kernel per electrode in the KDE Local path.

Claim
-----
``compute_local_log_likelihood`` evaluates each electrode's ground-process
density with ``prepared_kde_log_density`` -> ``kde_log_density`` ->
``_compiled_scaled_kde_log_density`` on that electrode's unpadded samples, so
each distinct encoding-spike count and each distinct row count compiles its
own kernel. The marked kernel next to it pads and is shared; the fit batches
the same models over padded sizes with ``kde_log_densities``.

What this script does (counts compiled specializations; no timing)
------------------------------------------------------------------
Six electrodes with 200, 202, ..., 210 encoding spikes (one padded sample
size) on a 1-D arena; Local prediction of 1,000 rows, then of 600 rows.
Counts the jit cache entries of the kernels involved.

Observed (2026-11-19, main at 23369aa3, macOS arm64, JAX 0.9.0)
---------------------------------------------------------------
after Local predict, 1,000 rows:
  _add_electrode_local_terms (marked kernel, padded)      1
  _compiled_scaled_kde_log_density                        8
     = 6 ground-process models (one per electrode's sample count)
     + 1 occupancy at the rows + 1 occupancy at the spikes (padded)
after a second Local predict, 600 rows:
  _add_electrode_local_terms                              2
  _compiled_scaled_kde_log_density                       15  (+7: 6 + 1 + 0)
kde_log_densities(gpi_models, same 1,000 points), from a cleared cache:
  _compiled_batched_scaled_kde_log_density                1
  largest |difference| from the six per-model log densities   9.5e-07

So the ground-process density compiles once per electrode per row count,
while one batched kernel serves all six to float32 rounding.

Not measured: compile seconds. To measure at small size, time the first and
second Local predict of 32 electrodes with distinct encoding counts, then
with equal counts.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E2.py
"""

import jax
import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
    predict_clusterless_kde_log_likelihood,
)
from non_local_detector.likelihoods.common import (
    kde_log_densities,
    kde_log_density,
    kernel_density,
    padded_sample_count,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)
print("jax", jax.__version__)

rng = np.random.default_rng(0)
position_time = np.arange(0, 40.0, 1 / 100)
position = (50 + 45 * np.sin(2 * np.pi * position_time / 10))[:, None]
environment = Environment(
    place_bin_size=2.0, position_range=[(0.0, 100.0)]
).fit_place_grid(position, infer_track_interior=False)

counts = (200, 202, 204, 206, 208, 210)
assert len({padded_sample_count(n) for n in counts}) == 1
encoding_times = [np.sort(rng.uniform(0.5, 39.5, n)) for n in counts]
encoding_marks = [rng.normal(0, 30, (n, 4)) for n in counts]
model = fit_clusterless_kde_encoding_model(
    position_time,
    position,
    encoding_times,
    encoding_marks,
    environment,
    disable_progress_bar=True,
)
decode_times = [np.sort(rng.uniform(0.0, 1.2, 40)) for _ in counts]
decode_marks = [rng.normal(0, 30, (40, 4)) for _ in counts]


def predict_local(n_rows: int) -> None:
    predict_clusterless_kde_log_likelihood(
        position_time,
        position,
        decode_times,
        decode_marks,
        time_edges=np.arange(n_rows + 1) * 0.002,
        is_local=True,
        mark_reference=[None] * len(counts),
        **model,
    )


scaled = kernel_density._compiled_scaled_kde_log_density
batched = kernel_density._compiled_batched_scaled_kde_log_density
marked = clusterless_kde._add_electrode_local_terms
for kernel in (scaled, batched, marked):
    kernel.clear_cache()

predict_local(1000)
print(
    "after Local predict, 1000 rows: marked kernel",
    marked._cache_size(),
    "| scaled KDE density",
    scaled._cache_size(),
)
predict_local(600)
print(
    "after Local predict, 600 rows:  marked kernel",
    marked._cache_size(),
    "| scaled KDE density",
    scaled._cache_size(),
)

# What the fit does for the same models: one batched kernel per padded size.
points = np.interp(
    (np.arange(1000) + 0.5) * 0.002, position_time, position[:, 0]
)[:, None]
separate = [np.asarray(kde_log_density(m, points)) for m in model["gpi_models"]]
batched.clear_cache()
together = [np.asarray(v) for v in kde_log_densities(model["gpi_models"], points)]
print(
    "kde_log_densities over the six models: batched kernel entries",
    batched._cache_size(),
    "| max |batched - per model|",
    float(max(np.max(np.abs(a - b)) for a, b in zip(separate, together, strict=True))),
)
