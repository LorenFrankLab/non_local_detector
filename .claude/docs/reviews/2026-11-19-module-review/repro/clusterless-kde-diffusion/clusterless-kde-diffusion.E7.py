"""clusterless-kde-diffusion.E7: enc_tile_size docstrings and the published reduction page.

Claim
-----
(a) The fit docstring says an ``enc_tile_size`` bounds the workspace "by the
    tile rather than the encoding count", and predict's says a smaller value
    "selects the block-wise path". In the code any non-None ``enc_tile_size``
    leaves the compiled default kernel, and without ``use_streaming`` the full
    (n_encoding, n_bins) position kernel is still built.
(b) docs/likelihood_kde_reductions.md (published, mkdocs.yml:151) says the
    estimator's output is floored at ``LOG_EPS``. The code returns
    ``logaddexp(log intensity, log_background)`` with no floor.

What this script does
---------------------
(a) Records the sample count ``log_kde_distance`` receives and which kernel
    runs, for ``enc_tile_size`` None, 1024 and 4096 (above the 2,048 cap),
    all with ``use_streaming=False``, on one electrode with 3,000 encoding
    spikes.
(b) Calls ``estimate_log_joint_mark_intensity`` with marks 20 bandwidths from
    every encoding mark and a background of -inf, then of -200.

Observed (2026-11-19, main at 23369aa3, macOS arm64, JAX 0.9.0)
---------------------------------------------------------------
(a) enc_tile_size=None : compiled default kernel 1 call, block-wise path 0
    enc_tile_size=1024 : compiled default kernel 0, block-wise path 1
    enc_tile_size=4096 : compiled default kernel 0, block-wise path 1
    In all three ``log_kde_distance`` is given 3072 samples: every encoding
    sample, padded (traced inside the default kernel for None, called per
    electrode on the block-wise path for the other two).
    The three results agree to 7.6e-06 (max |difference|).
(b) LOG_EPS = -34.5388. With log_background = -inf the estimator returns
    values from -201.554 to -200.939, equal to a float64 brute-force
    evaluation of the intensity (-201.554 to -200.939); with
    log_background = -200 it returns -199.808 to -199.670
    (logaddexp of the two). Nothing is floored at LOG_EPS.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E7.py
"""

import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_kde import (
    estimate_log_joint_mark_intensity,
    fit_clusterless_kde_encoding_model,
    log_kde_distance,
    predict_clusterless_kde_log_likelihood,
)
from non_local_detector.likelihoods.common import LOG_EPS

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)

# ---- (a) which path runs, and what position kernel is built ---------------
rng = np.random.default_rng(0)
position_time = np.arange(0, 60.0, 1 / 100)
position = (50 + 45 * np.sin(2 * np.pi * position_time / 10))[:, None]
environment = Environment(
    place_bin_size=2.0, position_range=[(0.0, 100.0)]
).fit_place_grid(position, infer_track_interior=False)
encoding_times = [np.sort(rng.uniform(0.5, 59.5, 3000))]
encoding_marks = [rng.normal(0, 30, (3000, 4))]
model = fit_clusterless_kde_encoding_model(
    position_time,
    position,
    encoding_times,
    encoding_marks,
    environment,
    disable_progress_bar=True,
)
decode_times = [np.sort(rng.uniform(0.0, 1.0, 60))]
decode_marks = [rng.normal(0, 30, (60, 4))]

calls = {"default": 0, "blockwise": 0, "kernel_samples": []}
original_default = clusterless_kde._add_electrode_log_mark_intensities
original_block = clusterless_kde.block_estimate_log_joint_mark_intensity
original_distance = clusterless_kde.log_kde_distance


def counting_default(*args, **kwargs):
    calls["default"] += 1
    return original_default(*args, **kwargs)


def counting_block(*args, **kwargs):
    calls["blockwise"] += 1
    return original_block(*args, **kwargs)


def counting_distance(eval_points, samples, std):
    calls["kernel_samples"].append(int(samples.shape[0]))
    return original_distance(eval_points, samples, std)


clusterless_kde._add_electrode_log_mark_intensities = counting_default
clusterless_kde.block_estimate_log_joint_mark_intensity = counting_block
clusterless_kde.log_kde_distance = counting_distance

results = {}
for enc_tile_size in (None, 1024, 4096):
    calls.update(default=0, blockwise=0, kernel_samples=[])
    results[enc_tile_size] = np.asarray(
        predict_clusterless_kde_log_likelihood(
            None,
            None,
            decode_times,
            decode_marks,
            time_edges=np.arange(501) * 0.002,
            mark_reference=[None],
            **{**model, "enc_tile_size": enc_tile_size, "use_streaming": False},
        )
    )
    print(
        f"enc_tile_size={enc_tile_size}: compiled default kernel calls "
        f"{calls['default']}, block-wise path calls {calls['blockwise']}, "
        f"log_kde_distance sample counts {calls['kernel_samples']}"
    )
print(
    "max |difference| between the three results:",
    float(
        max(
            np.max(np.abs(results[None] - results[1024])),
            np.max(np.abs(results[None] - results[4096])),
        )
    ),
)
clusterless_kde.log_kde_distance = original_distance

# ---- (b) no LOG_EPS floor ---------------------------------------------------
encoding = np.zeros((50, 1))
encoding_position = np.linspace(0, 10, 50)[:, None]
bins = np.linspace(0, 10, 11)[:, None]
decoding = np.full((2, 1), 20.0)  # 20 bandwidths from every encoding mark
std = np.ones(1)
log_position = np.asarray(
    log_kde_distance(jnp.asarray(bins), jnp.asarray(encoding_position), jnp.ones(1))
)
occupancy = np.full(len(bins), 0.1)
brute = (
    np.log(1.0)
    + np.log(
        np.mean(
            np.exp(
                -0.5 * (decoding[0, 0] - encoding[:, 0]) ** 2
                - 0.5 * np.log(2 * np.pi)
            )[:, None]
            * np.exp(log_position.astype(float)),
            axis=0,
        )
    )
    - np.log(occupancy)
)
for background in (-np.inf, -200.0):
    out = np.asarray(
        estimate_log_joint_mark_intensity(
            jnp.asarray(decoding, jnp.float32),
            jnp.asarray(encoding, jnp.float32),
            jnp.asarray(std, jnp.float32),
            jnp.asarray(occupancy, jnp.float32),
            1.0,
            jnp.asarray(log_position),
            log_background=jnp.full(2, background, jnp.float32),
        )
    )
    print(
        f"log_background={background}: estimator min {out.min():.4f}, max "
        f"{out.max():.4f}; float64 brute-force intensity min {brute.min():.4f}, "
        f"max {brute.max():.4f}; LOG_EPS {LOG_EPS:.4f}"
    )
