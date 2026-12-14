"""clusterless-kde-diffusion.E6: three implementations of the position log kernel.

Claim
-----
``clusterless_kde.log_kde_distance`` (vmap over dimensions),
``clusterless_kde.log_kde_distance_streaming`` (fori_loop over dimensions) and
``common.kernel_density._log_kernel_matrix`` (trace-time loop) compute the
same (n_samples, n_eval) Gaussian log kernel; they differ in bandwidth
clamping and accumulator dtype. The reviewer left unverified whether the vmap
form, which builds the largest array of the default non-local path, holds an
(n_dims, n_samples, n_eval) intermediate as the streaming form's docstring
says ("O(D x n_samp x n_eval) peak").

What this script does (no timing)
---------------------------------
1. Compares the three on random 1-, 2- and 3-D inputs.
2. Compiles each for 2,000 points x 20,000 samples x 2 dimensions (a 152.6 MiB
   output) and reads XLA's ``temp_size_in_bytes``: a stacked intermediate
   would be 305 MiB.
3. Shows the one behavioural difference, a zero bandwidth.

Observed (2026-11-19, main at 23369aa3, macOS arm64, XLA:CPU, JAX 0.9.0)
------------------------------------------------------------------------
max |difference| from log_kde_distance on 300 points x 500 samples
(largest |value| 679, 3.8e3 and 2.7e3 in 1, 2 and 3 dimensions):
  1-D: streaming 0, _log_kernel_matrix 0
  2-D: streaming 0, _log_kernel_matrix 0
  3-D: streaming 0, _log_kernel_matrix 0
so the three are the same function, bit for bit, on valid bandwidths.
workspace for a (20000, 2000) kernel in 2-D (output 152.6 MiB):
  log_kde_distance (vmap)            0.0 MiB
  log_kde_distance_streaming         0.0 MiB
  _log_kernel_matrix (jitted)        0.0 MiB
so XLA fuses the vmap stack into the sum: the memory part of the finding, and
the streaming docstring's "O(D x n_samp x n_eval) peak" for the vmap form, do
not hold on XLA:CPU (not checked on GPU).
zero bandwidth: log_kde_distance and the streaming form clamp at EPS
([33.6, -5e29, -2e30, -5e29]); _log_kernel_matrix returns NaN. Fits validate
bandwidths, so production never passes one.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E6.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector.likelihoods.clusterless_kde import (
    log_kde_distance,
    log_kde_distance_streaming,
)
from non_local_detector.likelihoods.common.kernel_density import _log_kernel_matrix

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)
print("backend:", jax.default_backend(), "| jax", jax.__version__)

rng = np.random.default_rng(0)
for n_dims in (1, 2, 3):
    points = jnp.asarray(rng.uniform(0, 200, (300, n_dims)), jnp.float32)
    samples = jnp.asarray(rng.uniform(0, 200, (500, n_dims)), jnp.float32)
    std = jnp.asarray(rng.uniform(2, 6, n_dims), jnp.float32)
    reference = np.asarray(log_kde_distance(points, samples, std))
    streaming = np.asarray(log_kde_distance_streaming(points, samples, std))
    common = np.asarray(jax.jit(_log_kernel_matrix)(points, samples, std))
    print(
        f"{n_dims}-D: max |streaming - vmap| = {np.max(np.abs(streaming - reference)):.3g},"
        f" max |_log_kernel_matrix - vmap| = {np.max(np.abs(common - reference)):.3g},"
        f" largest |value| = {np.max(np.abs(reference)):.3g}"
    )

f32 = jnp.float32
shapes = (
    jax.ShapeDtypeStruct((2000, 2), f32),
    jax.ShapeDtypeStruct((20000, 2), f32),
    jax.ShapeDtypeStruct((2,), f32),
)
print(f"workspace for a (20000, 2000) kernel in 2-D; output {20000 * 2000 * 4 / 2**20:.1f} MiB")
for name, function in (
    ("log_kde_distance (vmap)", log_kde_distance),
    ("log_kde_distance_streaming", log_kde_distance_streaming),
    ("_log_kernel_matrix (jitted)", jax.jit(_log_kernel_matrix)),
):
    analysis = function.lower(*shapes).compile().memory_analysis()
    print(f"  {name:30s} temp {analysis.temp_size_in_bytes / 2**20:8.1f} MiB")

points = jnp.asarray([[0.0], [1.0]], f32)
samples = jnp.asarray([[0.0], [2.0]], f32)
zero = jnp.zeros(1, f32)
print(
    "zero bandwidth: vmap",
    np.asarray(log_kde_distance(points, samples, zero)).ravel(),
    "| streaming",
    np.asarray(log_kde_distance_streaming(points, samples, zero)).ravel(),
    "| _log_kernel_matrix",
    np.asarray(_log_kernel_matrix(points, samples, zero)).ravel(),
)
