"""clusterless-kde-diffusion.E1: per-block output-sized temporary in the diffusion scorer.

Claim (refuted on XLA:CPU by this script)
-----------------------------------------
Inside the per-block loop of ``_add_electrode_diffusion_terms`` each block
forms ``deterministic_row_sum(log_intensity, block_row_ids, total.shape[0])``,
a zero-filled array of the whole output's shape, and adds it to the running
total. Every block would therefore read and write the whole (n_rows, n_bins)
output, and the compiled kernel would hold an output-sized temporary that
``memory_budget`` / ``_effective_block`` do not count. The reviewer predicted
``temp_size_in_bytes`` above 1.6 GB for a (100_000, 4096) total.

What this script does (no timing; nothing is executed on data)
--------------------------------------------------------------
1. Compiles the production kernel for abstract shapes, as
   tests/likelihoods/test_clusterless_diffusion.py::
   test_dense_scorer_stays_within_its_memory_budget does, but with 8, 20,000
   and 200,000 output rows, and reads XLA's memory analysis.
2. Shows where the output-shaped scatter sits in the traced StableHLO (what
   the source says) and in XLA's optimized module (what runs).
3. Repeats 1 with the off-CPU reduction (``deterministic_segment_sum``) forced,
   still compiled by XLA:CPU, since no GPU is available here.
4. Evaluates the block count of the reviewer's scenario with the package's
   own sizing helpers.

Observed (2026-11-19, main at 23369aa3, macOS arm64, XLA:CPU, JAX 0.9.0)
------------------------------------------------------------------------
512 bins, 4,096 encoding samples, 4 blocks of 1,024 spikes, 128 MiB budget:

  n_rows    output (MiB)   temp_size (MiB)   peak - arguments (bytes)
       8        0.0             84.1                    66
  20,000       39.1             84.1                    66
 200,000      390.6             84.1                    66

The workspace does not depend on the number of rows (at 200,000 rows it is a
fifth of the 390.6 MiB output), so no output-sized temporary exists, and a
scatter that was not in place would need one for its result.

Why: the traced StableHLO does contain what the finding describes, inside the
block loop's body,
    %215 = broadcast_in_dim 0 -> tensor<200000x512xf32>
    %217 = scatter(%215, ids, block) -> tensor<200000x512xf32>
    %218 = add %arg12, %217
but XLA's algebraic simplifier rewrites ``x + scatter_add(zeros, ids, u)`` to
``scatter_add(x, ids, u)``. The optimized module has one output-shaped
instruction in the loop body,
    %wrapped_scatter = scatter(%get-tuple-element(loop carry, index=1), ...)
no output-shaped broadcast and no output-shaped add, so each block updates
only its own rows of the carried total, in place.

Forcing the off-CPU reduction (the segmented scan plus a unique-index
scatter-add into zeros, then ``total + ...``) gives the same picture on
XLA:CPU: temp 84.2 MiB at 8, 20,000 and 200,000 rows. Whether XLA:GPU applies
the same rewrite was not checked on a GPU; lower the kernel there with the
same shapes to settle it.

Scenario of the finding (22 electrodes, about 24,000 encoding and 24,000
decoding spikes each, 500 bins, default 512 MiB budget): effective block
2,048 (the finding says 1,024), 12 blocks per electrode, 264 blocks per
prediction (the finding says about 530).

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E1.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector.likelihoods.clusterless_diffusion import (
    _add_electrode_diffusion_terms,
    _dense_kernel_fits,
    _effective_block,
    _electrode_layout,
    _source_tile_size,
)
from non_local_detector.likelihoods.common import (
    padded_sample_count,
    padded_spike_count,
    reductions,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)
print("backend:", jax.default_backend(), "| jax", jax.__version__)

n_bins, rank, n_samples, block = 512, 64, 4096, 1024
budget = 128 * 2**20
assert _dense_kernel_fits(n_bins, budget)
_, _, sources, _, tile = _electrode_layout(
    np.arange(n_samples) % n_bins,
    np.zeros((n_samples, 4)),
    np.ones(n_samples),
    n_bins,
    _source_tile_size(budget, n_bins, rank),
    dense=True,
)
n_sources = sources.shape[0]
f32, i32 = jnp.float32, jnp.int32


def lowered(n_rows: int):
    return _add_electrode_diffusion_terms.lower(
        jax.ShapeDtypeStruct((n_rows, n_bins), f32),
        jax.ShapeDtypeStruct((4 * block, 4), f32),
        jax.ShapeDtypeStruct((4 * block,), i32),
        None,
        jax.ShapeDtypeStruct((n_samples, 4), f32),
        jax.ShapeDtypeStruct((n_samples,), f32),
        jax.ShapeDtypeStruct((n_samples,), i32),
        jax.ShapeDtypeStruct((n_sources,), i32),
        jax.ShapeDtypeStruct((4,), f32),
        jax.ShapeDtypeStruct((rank,), f32),
        jax.ShapeDtypeStruct((n_bins, rank), f32),
        jax.ShapeDtypeStruct((n_bins,), i32),
        jax.ShapeDtypeStruct((n_bins, n_sources), f32),
        jax.ShapeDtypeStruct((n_bins,), f32),
        (jax.ShapeDtypeStruct((n_sources,), f32),) * 2,
        jax.ShapeDtypeStruct((4 * block,), f32),
        position_std=1.0,
        n_components=1,
        tile=tile,
        block_size=block,
        indices_are_sorted=True,
    )


def workspace_table(label: str):
    print(f"\n{label}: {n_bins} bins, {n_samples} encoding samples, 4 blocks of {block}")
    print(f"{'n_rows':>8} {'output MiB':>11} {'temp MiB':>9} {'peak - arguments (bytes)':>26}")
    for n_rows in (8, 20_000, 200_000):
        module = lowered(n_rows)
        compiled = module.compile()
        analysis = compiled.memory_analysis()
        print(
            f"{n_rows:8d} {n_rows * n_bins * 4 / 2**20:11.1f} "
            f"{analysis.temp_size_in_bytes / 2**20:9.1f} "
            f"{analysis.peak_memory_in_bytes - analysis.argument_size_in_bytes:26d}"
        )
    return module, compiled


module, compiled = workspace_table("production reduction (segment_sum on CPU)")

shape = "200000x512xf32"
print("\ntraced StableHLO, output-shaped instructions in the block loop body:")
for line in module.as_text().splitlines():
    if shape in line and ("broadcast_in_dim" in line or "stablehlo.add" in line):
        print("   ", line.strip()[:150])
    if ") -> tensor<200000x512xf32>" in line and "tensor<1024x1xi32>" in line:
        print("    scatter result:", line.strip()[:150])
print("XLA optimized module, output-shaped instructions that are not parameters/tuples:")
for line in compiled.as_text().splitlines():
    stripped = line.strip()
    if "= f32[200000,512]" in stripped and not any(
        kind in stripped for kind in (" parameter(", "get-tuple-element(%while")
    ):
        print("   ", stripped[:190])

# The traced off-CPU path, compiled here by XLA:CPU.
reductions._reduces_sequentially = lambda values: False
jax.clear_caches()  # the first table's traces would otherwise be reused
assert not reductions._reduces_sequentially(None)
workspace_table("off-CPU reduction forced (segmented scan + unique scatter-add)")

# The reviewer's scenario, with the package's own sizing helpers.
n_enc = padded_sample_count(24_000)
scenario_bins = 500
scenario_budget = 536_870_912
assert _dense_kernel_fits(scenario_bins, scenario_budget)
_, _, scenario_sources, _, _ = _electrode_layout(
    np.arange(24_000) % scenario_bins,
    np.zeros((24_000, 4)),
    np.ones(24_000),
    scenario_bins,
    _source_tile_size(scenario_budget, scenario_bins, scenario_bins),
    dense=True,
)
effective = _effective_block(
    scenario_budget, n_enc, scenario_sources.shape[0], scenario_bins, 10_000
)
n_padded = padded_spike_count(24_000, effective)
print(
    f"\nscenario: padded encoding samples {n_enc}, sources "
    f"{scenario_sources.shape[0]}, effective block {effective}, padded decode "
    f"spikes {n_padded}, blocks per electrode {n_padded // effective}, "
    f"blocks for 22 electrodes {22 * (n_padded // effective)}"
)
