# Speed 5: the fused operator's rank-one blocks as per-state products

## Goal

Make `FusedBlockTransition`'s rank-one part cheaper in every step of the structured filter and
smoother, with results changing by float32 rounding only.

Today every rank-one block (uniform blocks, scalar identity blocks, and restrictions of them) is
one column of `sources` (n_bins, n_rank_one) and one row of `destinations` (n_rank_one, n_bins):

- `forward`: `(p @ sources) * w[weight_index] @ destinations`.
- `backward`, `pair_products` and `backward_and_pairs`: the same products transposed, plus a
  scatter-add into the (S, S) pair statistics.

But the factors repeat:

- a block's source vector is its source state's `source_mask` times a per-block normalization;
- its destination is its target state's `destination_mask`.

So the rank-one part is `M_src · C · M_dst`, at most one column per distinct source mask and one
row per distinct destination mask:

- `C` is the (S, S) matrix of normalizations times discrete weights.
- When a mask is 1 on its whole state segment (the usual case), its product is that segment's
  sum, and the destination product is a per-state broadcast.

## Evidence (main 95479de3, A100, real data)

The data is j1620210710 epoch 02_r1, 709,321 bins, 2-D at 2 cm. Structured EM chunk: 20,348
rows. The operator has states of sizes (1, 1, 1648, 1648):

- one 1648² `DenseBlock` (Cont→Cont);
- 15 rank-one blocks, each with a constant source over its whole source segment and a
  whole-segment destination mask.

A microbenchmark ran the driver's own chunk kernels (`ci._forward_chunk`, and
`ci._backward_chunk(..., pair_statistics=True)`) on one captured real chunk, comparing the
operator as built with a variant. The variant computes per-state sums, then a 4×4 product with
`C`, then a per-state broadcast:

| per step | forward | backward with pairs |
|---|---|---|
| as built | 28.0 µs | 33.2–34.2 µs |
| per-state products | 25.9 µs | 28.1–29.0 µs |
| dense block only (no rank-one part; lower bound) | 19.3 µs | 27.4 µs |

- **Saving:** about 7 µs per step, about 5 s per E-step (of about 45 s) at 709,321 rows.
- **Differences from as built:** filtered rows 3.6e-7, log-normalizer increments 1.9e-6, pair
  statistics 3.9e-7 relative.
- **Harness:** `.claude/docs/plans/module-review-fixes/scratch/speed-wave/bench_structured_step.py`
  (its `SegmentTransition` is a sketch that asserts the whole-segment case; it is not the
  design). The captured inputs are on the GPU host only, so you cannot run it; read it for the
  idea.

## Code on main

- `src/non_local_detector/transition_operators.py`:
  - `_rank_one_factors` (~l. 1032)
  - `BlockTransitionOperator.fused` (~l. 863-918)
  - `FusedBlockTransition` (~l. 1066-1335): `forward`, `backward`, `pair_products`,
    `backward_and_pairs`, `_flat_weights`, `_nan_result`
  - `UniformBlock` (~l. 150), `IdentityBlock`, `RestrictedBlock`
- The only construction site is `src/non_local_detector/models/_checkpointed.py:238`
  (`operator.fused(...)`), used by structured EM and checkpointed structured predict. The fused
  operator is built at run time.
- Tests: `tests/transitions/test_transition_operators.py` (`assert_products` against the dense
  matrix; fused cases at ~l. 448-494, 1122-1184, 1401) and
  `tests/core/test_transition_operator_protocol.py` (the `"fused"` operator cases).

## Done when

1. **General, not tuned to this recording.** The new form covers every rank-one block
   `_rank_one_factors` accepts:
   - masks that are 0 on some bins;
   - restricted blocks;
   - scalar identity blocks;
   - several targets sharing a source mask with different normalizations;
   - per-step discrete weights (covariate transitions);
   - states with no rank-one blocks.

   Use the cheap segment-sum and broadcast form only where a mask is 1 on its whole segment.
   Otherwise use a product with the distinct masks. Tests cover each of these against the dense
   matrix, in float32 and float64.
2. **Rounding only.**
   - Products match the dense matrix within the existing `assert_products` tolerances; do not
     change them.
   - The NaN rule is unchanged: any NaN input makes the whole output NaN.
   - Structured EM and checkpointed structured predict on simulated 2-D data change by float32
     rounding only. Report the largest differences in state probabilities, marginal log
     likelihood and fitted discrete transitions (both "counts" and "responses"), and whether any
     bin's most likely state changes.
   - `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`
     pass unchanged. If either fails, stop and report: what changed, by how much, and why. Do not
     regenerate data.
3. **One implementation.** Remove the `sources`/`destinations`/`weight_index` form and any code
   only it used. Don't leave two paths.
4. **Measured.** CPU, simulated 2-D structured EM (a few hundred state bins per continuous state,
   enough rows for several chunks): main against the branch, alternating processes, median of 3,
   steady E-step time. The orchestrator measures on the GPU afterwards.
5. **Docs.**
   - Update `FusedBlockTransition`'s and `fused`'s docstrings.
   - Add a CHANGELOG entry under `[Unreleased]` in the file's style (`### heading`, bullets
     starting `**Changed:**`), with the measured numbers and the rounding differences.

## Fixed constraints (and why)

- **Never loosen a tolerance**, and never modify `tests/golden_data/` or `tests/compat_data/`.
  The change is meant to be rounding-level; a tolerance change would hide a real difference.
- **No new public parameter.** `fused(max_dense_bytes)` keeps its signature. The dense and
  Gaussian blocks are out of scope.
- **Machine limits.** Run one pytest or JAX process at a time, with small simulated sizes and
  targeted tests only; never the ~20-minute full suite. The machine is shared and often loaded.
- **Environment.** Use `uv run`. In a fresh worktree, run `uv sync`, then check that
  `non_local_detector.__file__` points into the worktree.

## Validation to run

- `tests/transitions/test_transition_operators.py`, `tests/core/test_transition_operator_protocol.py`
- `tests/models/test_checkpointed_em.py`, `tests/core/test_checkpointed_inference.py`
- `tests/test_golden_regression.py`, `tests/models/test_stored_artifact_compatibility.py`
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/`, `uv run --no-sync mypy`

## Branch and commits

Make branch `perf/fused-rank-one-state-products` off `origin/main`, fetching first; main must be
f32d8c9e or later. Local commits are approved; do not push. Commit the tests first, then the
change, then the docs.

## Report

Write the full report as `speed-5-rank-one-state-products-report.md` in your worktree root,
untracked, and give its absolute path. Include:

- the design;
- the generality cases and their tests;
- the differences (products, EM, predict) and golden status;
- CPU times;
- the commands you ran and their results;
- anything you could not verify.

Return only: status, worktree path and branch, commits, a one-line test summary, the report
path, and concerns.
