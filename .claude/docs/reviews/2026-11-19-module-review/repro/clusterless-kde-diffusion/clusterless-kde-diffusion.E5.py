"""clusterless-kde-diffusion.E5: the estimator's workspace bound is tested in a mode production does not use.

Claim
-----
Production always calls ``estimate_log_joint_mark_intensity`` with
``log_occupancy`` (clusterless_kde.py:2049, the encoding-tiled and streaming
paths). With it, and without streaming, line 1070 forms
``log_position_distance - normalizer[None, :]``, a full
(n_encoding, n_position_bins) array, so temporaries grow with the encoding
count. The docstring (lines 969-972) and
tests/likelihoods/test_log_kde_batch_invariance.py::
test_large_encoding_sets_keep_compiled_kernel_workspace_bounded say they do
not, and that test lowers the estimator without ``log_occupancy``.

What this script does (compiles for abstract shapes; nothing is executed)
-------------------------------------------------------------------------
Repeats the test's lowering with and without ``log_occupancy`` and reads
XLA's ``temp_size_in_bytes``.

Observed (2026-11-19, main at 23369aa3, macOS arm64, XLA:CPU, JAX 0.9.0)
------------------------------------------------------------------------
512 decoding spikes, 512 bins, 4 features, default tiles:

  encoding rows   position kernel   temp, as tested   temp, with log_occupancy
       8,192         16.0 MiB          17.7 MiB            33.7 MiB
      16,000         31.2 MiB          17.7 MiB            49.0 MiB
      64,000        125.0 MiB          17.9 MiB           142.9 MiB

Without ``log_occupancy`` the workspace does not depend on the encoding count
(what the test asserts, <= 32 MiB). With it, the workspace is that plus one
copy of the position kernel: above the test's 32 MiB bound at both of the
test's sizes. This is the tiled, non-streaming path only
(``enc_tile_size`` set, ``use_streaming=False``), where the caller already
holds the position kernel itself, so the peak roughly doubles; the default
path (``_add_electrode_log_mark_intensities``) normalizes once per electrode
and the streaming path never forms the kernel.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E5.py
"""

import jax
import jax.numpy as jnp

import non_local_detector
from non_local_detector.likelihoods.clusterless_kde import (
    estimate_log_joint_mark_intensity,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)
print("backend:", jax.default_backend(), "| jax", jax.__version__)

f32 = jnp.float32


def workspace(encoding_count: int, *, with_log_occupancy: bool) -> int:
    extra = (
        {"log_occupancy": jax.ShapeDtypeStruct((512,), f32)}
        if with_log_occupancy
        else {}
    )
    compiled = estimate_log_joint_mark_intensity.lower(
        jax.ShapeDtypeStruct((512, 4), f32),
        jax.ShapeDtypeStruct((encoding_count, 4), f32),
        jax.ShapeDtypeStruct((4,), f32),
        jax.ShapeDtypeStruct((512,), f32),
        1.0,
        jax.ShapeDtypeStruct((encoding_count, 512), f32),
        log_background=jax.ShapeDtypeStruct((512,), f32),
        **extra,
    ).compile()
    return int(compiled.memory_analysis().temp_size_in_bytes)


print(
    f"{'encoding rows':>14} {'position kernel MiB':>20} {'temp as tested MiB':>19} "
    f"{'temp with log_occupancy MiB':>28}"
)
for encoding_count in (8192, 16000, 64000):
    print(
        f"{encoding_count:14d} {encoding_count * 512 * 4 / 2**20:20.1f} "
        f"{workspace(encoding_count, with_log_occupancy=False) / 2**20:19.1f} "
        f"{workspace(encoding_count, with_log_occupancy=True) / 2**20:28.1f}"
    )
