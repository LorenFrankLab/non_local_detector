# Finding clusterless-gmm-glm.E8
#
# Claim: predict_clusterless_gmm_log_likelihood documents spike_block_size as
# bounding memory at O(spike_block_size x n_bins) and bin_tile_size at
# O(spike_block_size x bin_tile_size) (clusterless_gmm.py:1088-1096, comments at
# 1263-1264 and 1292-1294), but the scoring intermediate is n_components times
# larger, and on CPU the tiled path also builds an (n_rows, tile) array.
#
# This script COMPILES the kernels for abstract shapes and reads XLA's memory
# analysis. It allocates no data, executes nothing and times nothing.
# Run from the repository root (about 15 s):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E8.py
#
# Result (XLA CPU, JAX 0.9.0): CONFIRMED. Observed output is pasted at the
# bottom of this file. The (n_rows, tile) part is shown by
# clusterless-gmm-glm.E1.py.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp

import non_local_detector
from non_local_detector.likelihoods import clusterless_gmm, gmm

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
print("jax", jax.__version__, "backend", jax.default_backend())

f32, i32 = jnp.float32, jnp.int32
S = jax.ShapeDtypeStruct
MB = 1024**2
BLOCK, N_ROWS, N_FEATURES, N_POSITION_DIMS = 1_000, 1_000, 6, 1
N_DIMS = N_POSITION_DIMS + N_FEATURES


def mixture(n_components):
    return (
        S((n_components, N_DIMS), f32),
        S((n_components, N_DIMS, N_DIMS), f32),
        S((n_components,), f32),
    )


print(
    f"\nUntiled kernel _add_electrode_gmm_intensities, one block of {BLOCK} spikes, "
    f"{N_FEATURES} mark features, 1-D position"
)
print("   n_bins  components  documented block x n_bins x 4 B   compiled workspace   ratio")
for n_bins in (500, 2_000):
    for n_components in (1, 8, 64):
        temp = (
            clusterless_gmm._add_electrode_gmm_intensities.lower(
                S((N_ROWS, n_bins), f32),
                S((BLOCK, N_FEATURES), f32),
                S((BLOCK,), i32),
                S((n_bins, N_POSITION_DIMS), f32),
                mixture(n_components),
                S((), f32),
                S((n_bins,), f32),
                S((BLOCK,), f32),
                covariance_type="full",
                block_size=BLOCK,
                indices_are_sorted=True,
            )
            .compile()
            .memory_analysis()
            .temp_size_in_bytes
        )
        documented = BLOCK * n_bins * 4
        print(
            f"  {n_bins:7d}  {n_components:10d}  {documented / MB:28.1f} MB  "
            f"{temp / MB:15.1f} MB  {temp / documented:6.1f}"
        )

print(
    f"\nTiled path: one gmm.estimate_log_prob_resp call on {BLOCK} spikes x 500-bin tile"
)
print("   components  documented block x tile x 4 B   workspace + returned arrays")
for n_components in (1, 8, 64):
    analysis = (
        gmm.estimate_log_prob_resp.lower(
            S((BLOCK * 500, N_DIMS), f32), *mixture(n_components)[:2], "full",
            mixture(n_components)[2],
        )
        .compile()
        .memory_analysis()
    )
    total = analysis.temp_size_in_bytes + analysis.output_size_in_bytes
    print(
        f"  {n_components:10d}  {BLOCK * 500 * 4 / MB:26.1f} MB  {total / MB:24.1f} MB"
        f"   (returned, incl. the unused (N, K) log responsibilities: "
        f"{analysis.output_size_in_bytes / MB:.1f} MB)"
    )

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# jax 0.9.0 backend cpu
#
# Untiled kernel _add_electrode_gmm_intensities, one block of 1000 spikes, 6 mark features, 1-D position
#    n_bins  components  documented block x n_bins x 4 B   compiled workspace   ratio
#       500           1                           1.9 MB             26.7 MB    14.0
#       500           8                           1.9 MB             55.3 MB    29.0
#       500          64                           1.9 MB            249.9 MB   131.0
#      2000           1                           7.6 MB            106.8 MB    14.0
#      2000           8                           7.6 MB            221.3 MB    29.0
#      2000          64                           7.6 MB            999.5 MB   131.0
#
# Tiled path: one gmm.estimate_log_prob_resp call on 1000 spikes x 500-bin tile
#    components  documented block x tile x 4 B   workspace + returned arrays
#            1                         1.9 MB                      30.5 MB   (returned, incl. the unused (N, K) log responsibilities: 3.8 MB)
#            8                         1.9 MB                      43.9 MB   (returned, incl. the unused (N, K) log responsibilities: 17.2 MB)
#           64                         1.9 MB                     259.4 MB   (returned, incl. the unused (N, K) log responsibilities: 124.0 MB)
