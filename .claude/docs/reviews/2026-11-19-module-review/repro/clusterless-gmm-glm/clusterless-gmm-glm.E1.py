# Finding clusterless-gmm-glm.E1
#
# Claim: on CPU, each spike block in the mark-GLM and GMM non-local kernels
# builds (zero-fills and adds) an (n_rows, n_bins) array although the block
# touches at most block_size rows, so the cost per electrode is
# n_blocks x n_rows x n_bins.
#
# This script COMPILES the kernels for abstract shapes and reads XLA's memory
# analysis and optimized HLO. It allocates no data, executes nothing and times
# nothing.
# Run from the repository root (about 15 s):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E1.py
#
# Result (XLA CPU, JAX 0.9.0): REFUTED for the two default (untiled) kernels,
# CONFIRMED for the GMM bin_tile_size kernel only.
# - _add_electrode_intensities (mark GLM) and _add_electrode_gmm_intensities
#   (GMM, untiled): the compiled workspace is the same at 2,000 and 200,000
#   output rows. XLA folds add(output, scatter_add(zeros, ...)) into one scatter
#   into the loop-carried output, so no (n_rows, n_bins) array is built.
# - _accumulate_log_likelihood_block (GMM with bin_tile_size < n_bins): the
#   workspace grows by n_rows * tile_columns * 4 bytes; each call copies that
#   slice out, scatters into it and writes it back.
# Run time is unmeasured. Observed output is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

import non_local_detector
from non_local_detector.likelihoods import clusterless_gmm, clusterless_mark_glm

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
print("jax", jax.__version__, "backend", jax.default_backend())

f32, i32 = jnp.float32, jnp.int32
S = jax.ShapeDtypeStruct
N_SPIKES, BLOCK, N_BINS = 16_000, 1_000, 500
MB = 1024**2


def mark_glm_temp(n_rows, n_components=8, n_features=4):
    compiled = clusterless_mark_glm._add_electrode_intensities.lower(
        S((n_rows, N_BINS), f32),
        S((N_SPIKES, n_features), f32),
        S((N_SPIKES,), i32),
        S((n_components, n_features), f32),
        S((n_components, n_features, n_features), f32),
        S((n_components,), jnp.bool_),
        S((n_components, N_BINS), f32),
        S((N_BINS,), f32),
        S((N_SPIKES,), f32),
        block_size=BLOCK,
        indices_are_sorted=True,
    ).compile()
    return compiled.memory_analysis().temp_size_in_bytes


def gmm_temp(n_rows, n_components=8, n_features=4, n_position_dims=1):
    n_dims = n_position_dims + n_features
    compiled = clusterless_gmm._add_electrode_gmm_intensities.lower(
        S((n_rows, N_BINS), f32),
        S((N_SPIKES, n_features), f32),
        S((N_SPIKES,), i32),
        S((N_BINS, n_position_dims), f32),
        (
            S((n_components, n_dims), f32),
            S((n_components, n_dims, n_dims), f32),
            S((n_components,), f32),
        ),
        S((), f32),
        S((N_BINS,), f32),
        S((N_SPIKES,), f32),
        covariance_type="full",
        block_size=BLOCK,
        indices_are_sorted=True,
    ).compile()
    return compiled.memory_analysis().temp_size_in_bytes


def tiled_gmm(n_rows, n_tile):
    return clusterless_gmm._accumulate_log_likelihood_block.lower(
        S((n_rows, N_BINS), f32),
        S((BLOCK, n_tile), f32),
        S((BLOCK,), i32),
        S((n_tile,), i32),
        S((), f32),
        S((n_tile,), f32),
        S((BLOCK,), f32),
    ).compile()


print(
    f"\n{N_SPIKES} padded spikes in blocks of {BLOCK}, {N_BINS} bins, 8 components, "
    "4 mark features: compiled temporary workspace (MB)"
)
print("   n_rows   output   mark GLM   GMM untiled   GMM tiled, one call, 100 of 500 columns")
for n_rows in (2_000, 20_000, 200_000):
    print(
        f"  {n_rows:7d}  {n_rows * N_BINS * 4 / MB:7.1f}  {mark_glm_temp(n_rows) / MB:9.1f}  "
        f"{gmm_temp(n_rows) / MB:12.1f}  "
        f"{tiled_gmm(n_rows, 100).memory_analysis().temp_size_in_bytes / MB:9.1f}"
        f"   (n_rows x 100 x 4 bytes = {n_rows * 100 * 4 / MB:.1f})"
    )

print("\nOptimized HLO, 2,000 rows: operations on a full-height array")
for name, text in (
    (
        "mark GLM kernel",
        clusterless_mark_glm._add_electrode_intensities.lower(
            S((2_000, N_BINS), f32),
            S((N_SPIKES, 4), f32),
            S((N_SPIKES,), i32),
            S((8, 4), f32),
            S((8, 4, 4), f32),
            S((8,), jnp.bool_),
            S((8, N_BINS), f32),
            S((N_BINS,), f32),
            S((N_SPIKES,), f32),
            block_size=BLOCK,
            indices_are_sorted=True,
        )
        .compile()
        .as_text(),
    ),
    ("GMM tiled kernel", tiled_gmm(2_000, 100).as_text()),
):
    lines = [line.strip() for line in text.splitlines()]
    for operation in ("scatter(", "dynamic-slice(", "dynamic-update-slice(", "broadcast("):
        shapes = sorted(
            {
                line.split(" = ")[1].split("{")[0]
                for line in lines
                if operation in line and " = f32[2000," in line
            }
        )
        print(f"  {name}: {operation[:-1]:22s} results {shapes or 'none'}")

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# jax 0.9.0 backend cpu
#
# 16000 padded spikes in blocks of 1000, 500 bins, 8 components, 4 mark features: compiled temporary workspace (MB)
#    n_rows   output   mark GLM   GMM untiled   GMM tiled, one call, 100 of 500 columns
#      2000      3.8        3.8          45.8        1.1   (n_rows x 100 x 4 bytes = 0.8)
#     20000     38.1        3.8          45.8        8.0   (n_rows x 100 x 4 bytes = 7.6)
#    200000    381.5        3.8          45.8       76.7   (n_rows x 100 x 4 bytes = 76.3)
#
# Optimized HLO, 2,000 rows: operations on a full-height array
#   mark GLM kernel: scatter                results ['f32[2000,500]']
#   mark GLM kernel: dynamic-slice          results none
#   mark GLM kernel: dynamic-update-slice   results none
#   mark GLM kernel: broadcast              results none
#   GMM tiled kernel: scatter                results ['f32[2000,100]']
#   GMM tiled kernel: dynamic-slice          results ['f32[2000,100]']
#   GMM tiled kernel: dynamic-update-slice   results ['f32[2000,500]']
#   GMM tiled kernel: broadcast              results none
