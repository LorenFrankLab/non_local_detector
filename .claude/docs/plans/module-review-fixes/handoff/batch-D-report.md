# Batch D report: one clusterless KDE non-local driver

**Status:** DONE_WITH_CONCERNS (concerns listed at the end)
**Branch:** `refactor/clusterless-kde-one-nonlocal-path`, in worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-ae1ee32a2c1e103bf`
**Base:** `refactor/kde-one-density-path` at `1b557c1c` (approved, not merged). Every comparison below is against that base, not origin/main.

## Commits

| Commit | What |
| --- | --- |
| `d4d9138e` | Yield each electrode's spikes in the rows from one generator (`clusterless_spikes.electrode_spikes_in_rows`; `add_electrode_spike_terms` folds its callback over it) |
| `9bfad162` | Run the clusterless KDE's opt-in tilings through the batched pass; delete the per-electrode driver; move its tests onto the batched pass; docs and CHANGELOG |

## What changed and why

The non-local KDE had two drivers. The batched pass (`_add_log_mark_intensities`) ran by default. A second, per-electrode driver ran whenever `enc_tile_size` or `use_streaming` was set. That driver was `block_estimate_log_joint_mark_intensity`, then `estimate_log_joint_mark_intensity`, `_score_spikes`, `_estimate_with_enc_chunking`, `log_kde_distance_streaming` and `_tiled_position_peak`, with the `collected` side channel in `predict`.

The batched pass now serves every setting:

- **`enc_tile_size`** maps onto the pass's tile grouping. `_nonlocal_sizes` takes it and caps `group_tiles`, the tiles one GEMM reads, at `power_of_two_below(enc_tile_size // 256)` (one tile at least). The block rows are sized before that cap, so a smaller value never holds more memory. A first version let the rows grow to fill the budget: 164 MiB against 114 MiB on base at enc 512 / pos 500. I changed it.
- **`pos_tile_size`** works as it already did in the batched pass.
- **`use_streaming`** is a new static flag, `stream_positions`, on `_add_log_mark_intensities`:
  - When it is False, behaviour is the same as before. Each electrode's scaled position factors, `(widest_tiles, 256, n_bins)`, are formed once.
  - When it is True, there is no factor carry. A first fold over the electrode's tiles still finds the per-bin peak and the support flag, but stores nothing. Each GEMM's `position_factor(pos_start)` then forms its group of tiles' scaled factors at `pos_tile_size` bins.
  - The two use the same expression (a shared helper, `weighted_positions`), so streamed and held factors are elementwise the same. Streamed values match the default bitwise in the 2-D detector comparison.
  - The exact repair already formed position kernels per tile, so it is unchanged.
- **Validation is unchanged.** All three settings are still accepted, validated and stored in the same way. `use_streaming=True` still requires `enc_tile_size`, and none of the settings raises anything new.
- **`predict_clusterless_kde_log_likelihood`** no longer uses a callback with a side channel. It lists `electrode_spikes_in_rows(...)` directly and makes one batched call. It no longer converts `occupancy`, which nothing reads now. The parameter is kept as part of the shared encoding-dict signature, marked `noqa: ARG001`, and its docstring says so.
- **Docstrings** of `enc_tile_size`, `use_streaming`, `block_size` and `occupancy` were updated in both the fit and predict docstrings. `_log_joint_from_log_marginal` and `log_kde_distance` no longer name deleted functions.
- **Docs.** `docs/likelihood_kde_reductions.md` now describes the single pass and the streaming option. `docs/performance_prediction.md` got a one-sentence update.
- **CHANGELOG.** New section "One clusterless KDE non-local pass" under Unreleased, with the numbers below. Its development note records that the removed estimator was differentiable in the marks and the batched pass is not.

### Dead code deleted (src)

From `clusterless_kde.py`:

- public module-level names: `estimate_log_joint_mark_intensity` (and its jit rebinding), `block_estimate_log_joint_mark_intensity`, `log_kde_distance_streaming`;
- private helpers: `_estimate_with_enc_chunking`, `_score_spikes`, `_tiled_position_peak`, `_encoding_log_weights`;
- now-unused imports: `ElectrodeSpikes`, `add_electrode_spike_terms`, `padded_samples`, `sum_spikes_into_rows`.

`padded_samples` itself still has callers elsewhere. `_SpikeBlocks` is used as it was.

### Tests

- **New helper.** `tests/likelihoods/_kde_nonlocal.py` provides `nonlocal_log_terms(...)`, which runs the batched pass for one electrode with each decoding spike in its own row, and `TILINGS`. The per-electrode estimator tests (oracle exactness, deep tails, repair groups, NaN and zero-weight propagation, empty tiles, mark offsets, position tiles, blocking, x64 dtypes, mixed precision) now run against the batched pass. Most are parametrized over default, `enc_tile_size`, `pos_tile_size`, streamed, and streamed with position tiles.
- **References for position inputs.** Tests that passed a raw `log_position_distance` now pass positions. Where a specific kernel value was needed, the bandwidth is `1/sqrt(2π)` and the samples are placed to give that value.
- **Reference function.** The padding test's per-electrode reference now uses the float64 `reference_log_joint_mark_intensity` instead of `block_estimate_log_joint_mark_intensity`.
- **Deleted, because they tested only the deleted driver's internals:**
  - gradient tests (4) of the deleted estimator, and the now-unused `reference_log_joint_mark_intensity_gradient`;
  - the "no eager full-output copy per block" and "oversized blocks don't allocate padding" checks of `block_estimate`;
  - the jit-cache-size, monkeypatched `log_kde_distance_streaming`, and per-electrode workspace tests;
  - the argument-validation tests of the deleted function.
  - `test_estimate_intensity_gemm_matches_float64_reference` in `test_clusterless_kde_gemm.py` is also gone; the oracle tests in `test_clusterless_kde_optimization.py` cover it.
- **Added:**
  - a streamed workspace test at 300,000 samples × 2,500 bins in `test_clusterless_kde_batched_workspace.py`, which must stay within the 256 MiB budget (the unstreamed pass takes 2.9 GiB);
  - a `non-local-streamed` case in `test_clusterless_kde_electrode_compiles.py::test_row_chunks_and_repeated_decodes_reuse_marked_kernels`.

## Tests run (targeted only)

- **Brief's set plus the files I touched**, last run on the final tree: `tests/likelihoods/test_clusterless_kde*.py`, `test_clusterless_mark_background.py`, `test_clusterless_weights.py`, `tests/test_golden_regression.py`, `tests/models/test_stored_artifact_compatibility.py`, `test_algorithm_contract.py`, `test_kde_streaming_tiles.py`, `test_kde_tail_density_ratios.py`, `test_local_kde_log_stability.py`, `test_log_kde_batch_invariance.py`, `test_streaming_integration.py`, `test_kde_empty_tiles.py`, `test_marked_kde_blocks.py`. Result: **769 passed** (80 s, peak RSS 2.2 GB).
- **Earlier on the same code, before a variable rename and a docstring edit:**
  - `tests/models/test_algorithm_selection.py`, `test_kde_common.py`, `test_local_poisson_accumulation.py`, `test_clusterless_diffusion.py` (in a 760-pass run with the above);
  - other users of `add_electrode_spike_terms` and related tests: `test_clusterless_gmm_log_intensity.py`, `test_clusterless_gmm_padding.py`, `test_clusterless_mark_glm.py`, `test_clusterless_diffusion_integration.py`, `test_clusterless_diffusion_padding.py`, `test_kde_nonlocal_profiles.py`, `test_kde_gmm_equivalence.py`, `test_row_slice_edge_cases.py`, `test_warning_categories.py`. Result: **314 passed**.
- Golden regression and stored-artifact compatibility pass unchanged. No golden data or tolerance was touched.
- `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` are all clean. `numpydoc lint` on `clusterless_spikes.py` shows only codes that were already there (RT02/RT03 house style, SA01, EX01).

## Numerical comparison (branch vs base 1b557c1c)

**Inputs** (script at `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/compare.py`; the scratchpad may be wiped):

- 1-D (45 bins) and 2-D (484 bins) simulated recordings;
- 5 electrodes with 4, 2, 3, 4 and 1 features; electrode 3 has no encoding spikes but does have decoding spikes;
- uniform and non-uniform weights (the first 10% of samples have zero weight);
- full rows and `row_slice=slice(300, 1100)`;
- settings: default, `enc_tile_size` 512 and 100, `pos_tile_size=7`, streamed with `enc_tile_size=512`, and streamed with `enc_tile_size=256, pos_tile_size=9`;
- plus `NonLocalClusterlessDetector` fit/predict per setting, 1-D and 2-D: log likelihood and acausal state probabilities.

| Output | Default and `pos_tile_size` alone | Opt-in settings: max abs | Opt-in: max rel |
| --- | --- | --- | --- |
| Predict log likelihood (1-D/2-D, weighted/uniform, slices) | bitwise identical | 3.8e-5 | 1.6e-6 |
| Detector log likelihood | bitwise identical | 9.2e-5 (2-D streamed) | 1.6e-6 |
| Detector state probabilities | bitwise identical | 4.1e-5 (2-D streamed) | (only on tiny probabilities) |
| Most likely state | unchanged | 0 changes | |

- **Accuracy against float64** (same script under `JAX_ENABLE_X64=1`, default setting as the reference). Base was off by up to 6.1e-5 in log likelihood and 2.9e-5 in state probability; the branch by up to 4.6e-5 and 1.8e-5. Both trees are at the same float32 accuracy, and the branch is equal or closer on most outputs.
- **Where the differences come from.** On base, the opt-in settings already differed from base's own default by the same amounts (9.2e-5 and 1.6e-6). The change simply moves those settings onto the default pass's rounding. On the branch, every setting is within 1.5e-5 to 3e-5 of the default, the same spread `pos_tile_size` already had.
- **End-to-end at scale**: 300,000 encoding samples, 2,704 bins, 2,000 decoding spikes, streamed. Max abs difference 4.6e-5, max rel 5.5e-7.

## Memory (workspace) and compiles

**Compiled workspace** (`memory_analysis().temp_size_in_bytes`, CPU, float32, one electrode, 100,000 decoding spikes; compile only, script `mem.py` in the scratchpad):

| Shape and setting | Base (per-electrode driver) | Branch (batched) |
| --- | --- | --- |
| E=300k, P=2,500, 2-D, default | 2,980 MiB | 2,980 MiB (unchanged) |
| E=300k, P=2,500, `enc_tile_size=2048` | 3,576 MiB temp + 2,861 MiB position kernel input | 2,980 MiB |
| E=300k, P=2,500, streamed, enc 2048 | 194 MiB | 119 MiB |
| E=300k, P=2,500, streamed, enc 512, pos 500 | 114 MiB | 105 MiB |
| E=300k, P=2,500, streamed, enc 2048, pos 500 | 117 MiB | 105 MiB |
| E=40k, P=300, 1-D, streamed, enc 512 | 32 MiB | 44 MiB (within the 256 MiB budget) |

- **The 3 GB case from the earlier speed round** (the widest electrode's factors at 300k × 2,500) was measured at full size, compile-only. It fits easily on this 16 GB machine, so I did not scale it down. Streamed, those factors are gone.
- **End-to-end run, full size** (300k samples, 2,704 bins, 2,000 decoding spikes, streamed): peak RSS 1.05 GB on the branch against 1.14 GB on base; predict 3.5 s against 3.3 s, one run each.

**Compiles** (40 electrodes, 12 row chunks sharing one preparation, non-local, CPU, script `compiles.py`):

| Setting | Base | Branch |
| --- | --- | --- |
| default | 6 marked kernels (15 programs) | 6 (15) |
| `enc_tile_size=512` | 72 (916) | 6 (15) |
| streamed | 72 (886) | 6 (15) |

**Time** (CPU, 4 electrodes × 30,000 samples, 2,500 bins, 20,000 decoding spikes, two alternating runs, warm). Run-to-run noise was large: the default, which is unchanged code, ranged from 3.1 to 4.3 s.

| Setting | Base | Branch |
| --- | --- | --- |
| `enc_tile_size=512` | 5.9 / 6.1 s | 3.5 / 4.6 s |
| streamed, enc 2048 | 4.8 / 6.0 s | 3.0 / 4.3 s |
| streamed, enc 512 | 5.4 / 7.3 s | 3.5 / 4.9 s |

## Line counts (branch vs base)

| Area | Added | Removed | Net |
| --- | --- | --- | --- |
| `src/` | 235 | 933 | -698 (the brief estimated about 600 removed) |
| `tests/` | 791 | 1,303 | -512 |
| docs and CHANGELOG | 30 | 16 | |
| Total | 1,056 | 2,252 | |

## Concerns

1. **Size of the opt-in differences.** The opt-in settings change by up to 9.2e-5 abs and 1.6e-6 rel in log likelihood, and 4.1e-5 abs in state probability. That is above the shared brief's "about 1e-7 relative" guideline, though brief D accepts rounding-level differences. I proceeded because:
   - the difference equals the gap that already existed on base between its two drivers;
   - default and `pos_tile_size` alone are bitwise unchanged;
   - against float64 the branch is as accurate as or more accurate than base;
   - no most likely state changes.

   Please confirm this is acceptable.
2. **Gradients.** The deleted estimator was differentiable in the decoding marks, and 4 tests checked that. The batched pass is not differentiable: it uses fori loops with traced bounds. No src path used those gradients, so I removed the tests and noted it in the CHANGELOG's development entry.
3. **Small 1-D streamed workspace.** At one small 1-D streamed shape the workspace grew from 32 to 44 MiB. The batched pass sizes its rows against the 256 MiB budget and holds a few more buffers per row. It is still bounded, and it does not grow with the encoding count.
4. **`use_streaming=True` still requires `enc_tile_size`.** The batched pass no longer needs that, but I kept the existing public validation unchanged. Relaxing it would be a separate, small, user-visible change.
5. **Shared module.** `clusterless_spikes.add_electrode_spike_terms` now indexes `electrode_models[spikes.electrode]` instead of zipping with `strict=True`. Every caller (KDE, GMM, mark GLM, diffusion) validates population lengths first.

## Unrelated issues noticed (not fixed)

- `compute_local_log_likelihood` (Local path) still has its own select/check/background loop, which duplicates `electrode_spikes_in_rows`. It also needs every electrode's selections for positions, so folding it in is a separate change.
- `docs/performance_validation.md` and `docs/kde_tail_density_ratios.md` still mention "encoding chunked and streaming paths" as historical records. I left them alone.
- `_nonlocal_sizes`'s new `enc_tile_size` parameter has a `None` default. Every caller passes it explicitly, and the default could become required.

## Report location

The harness refused the shared-checkout path. This report is inside the worktree at the same relative path: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-ae1ee32a2c1e103bf/.claude/docs/plans/module-review-fixes/handoff/batch-D-report.md`. It is not committed.

## Fix round 1

**Status:** DONE. Three new commits on `refactor/clusterless-kde-one-nonlocal-path`:

| Commit | Item | What |
| --- | --- | --- |
| `40c12fc3` | 1 | Remove `padded_samples` (`common/kernel_density.py`) and its re-export. The helpers it used, `padded_sample_count` and `pad_rows`, keep other callers in `clusterless_diffusion.py`. |
| `2467754c` | 3 | Port or drop the scripts that called the per-electrode reduction (details below). |
| `62d1a2ba` | 2, 4, 5, 6, 7 | Wording on tile rounding, accuracy statement in the CHANGELOG, stale docs paragraph, test rename, required `enc_tile_size` argument. |

### Item 3: scripts outside `src`

| File | Choice | Check |
| --- | --- | --- |
| `benchmarks/qualify_long_encoding.py` | **Ported.** The joint-intensity comparison now runs `_add_log_mark_intensities` through a new `nonlocal_log_intensity` helper: streamed and tiled (encoding 1024, position 2, blocks of 3) against held and untiled. I also fixed an existing bug that predates this branch: the script passed a fifth argument to the four-argument `_local_sizes`, so its Local section raised `TypeError` on base too. | Runs end to end on CPU in 6 s with its seeded inputs. Float32 joint error is 5.9e-6, and tiled vs untiled is 0. Float64 error is 1.8e-14. The `docs/performance_validation.md` link and the `benchmarks/README.md` row stay valid. |
| `benchmarks/benchmark_chunk_likelihood_memory.py` | **Ported** section C (`xla_memory_analysis`), which a `grep` found inside a function. It now runs `memory_analysis()` of `_add_log_mark_intensities` for one electrode, sized as predict sizes it. Docstring and table title updated. | `--sweep xla --quick` runs: temp is 2.2 / 4.9 / 18.1 MiB at 125 / 500 / 2,000 selected spikes. |
| `benchmarks/benchmark_kde_buckets.py` | **Dropped** the marked-kernel calls, the fixture fields only they used, and `marked_executable_shapes`. The plain KDE bucket comparison stays. | Runs; max abs difference across policies is 3e-8. |
| `benchmarks/benchmark_likelihood_kernels.py` | **Dropped** the `clusterless_blocks` comparison, its fixture, its saved inputs, its dimensions entries, and the baseline load of `clusterless_kde`. | Imports cleanly. I did not run it, for two reasons that predate this branch. It needs a `--baseline-dir` of single-file `likelihoods/common.py` modules, but `common` is now a package. And its removed clusterless fixture used a keyword (`position_distance`) the old function did not accept. The `benchmarks/README.md` row is still accurate. |
| `scripts/inspect_jaxpr.py`, `scripts/profile_jax_detailed.py` | **Deleted**; they only measured `estimate_log_joint_mark_intensity`. In `scripts/README_PROFILING.md` I removed the `profile_jax_detailed.py` quick-start line and its section, and renumbered the sections. Its HLO example now lowers `log_kde_distance`, checked on a tiny input. | |
| `scripts/investigate_extreme_values.py`, `scripts/profile_feature_dimensions_simple.py` | **Deleted**. These were not in the review's list, but they failed at import on the branch for the same reason and only measured the removed estimator. No doc references them. | |
| `scripts/profile_optimized_kde.py`, `scripts/test_optimized_kde.py` | **Deleted**. They already failed at import on base, because they import `*_logspace` / `*_vectorized` variants that no longer exist. They also call `estimate_log_joint_mark_intensity`. No doc references them. | |

After these changes, I parsed every top-level import in `scripts/*.py` and `benchmarks/*.py` on the branch, with `benchmarks` and `scripts` on the path. Only `scripts/profile_log_kde_optimization.py` fails: it imports `kde_distance`, which was gone before this branch, and it does not use any function this branch removed. I left it alone (out of scope).

### Item 2: CHANGELOG precision

I checked the reviewer's fixture using its saved outputs (`reviewD/base32.npz`, `br32.npz`, `base64.npz`; no `src` numerics changed since then). That fixture is 2-D with 4 electrodes of 3/1/4/2 features, one empty electrode, and exponential weights with a zero block.

- **Difference from base on that fixture:** the opt-in settings move by up to 5.3e-5 abs and 2.7e-6 rel; default and `pos_tile_size` alone are bitwise identical.
- **Distance from float64:** base is 3.8e-5 to 5.2e-5 away, the branch 4.2e-5 to 5.2e-5. So on this fixture base is the closer one, which reverses what my fixture showed.
- **New CHANGELOG wording:** every setting now has the default pass's float32 accuracy. Log likelihoods moved from before by at most 9.2e-5 (2.7e-6 relative) across both fixtures, and detector state probabilities by at most 4.1e-5, with no change of most likely state. Against float64 the two are equally accurate; which is closer depends on the recording.
- **Removal entry:** it now also lists `padded_samples`.
- **Correction to the table above:** the max relative difference is 2.7e-6 over both fixtures, not 1.6e-6.

### Items 4 to 7

- **Item 4 (tile rounding):** "Whole tiles" now says "the largest power of two of tiles, at least one; 768 reads 512 samples". This is fixed in the `_nonlocal_sizes` docstring, the predict `enc_tile_size` docstring, the `CHANGELOG.md` entry, and the "Predict path" paragraph of `docs/likelihood_kde_reductions.md`.
- **Item 5 (test name):** renamed to `test_streamed_nonlocal_pass_workspace_stays_within_the_kernel_budget`.
- **Item 6 (stale docs):** the "Algorithm" paragraph of `docs/likelihood_kde_reductions.md` now says the GEMM's temporaries do not depend on the encoding count, but the scaled position factors are held for a whole electrode unless streamed.
- **Item 7 (unused default):** `_nonlocal_sizes(..., enc_tile_size)` is now a required argument. The one test call that relied on the default now passes `None`.

### Tests

- **925 passed, 20 skipped.** That run covers the brief's KDE set, every test file touched earlier, golden regression, stored-artifact compatibility, `test_kde_common.py`, `test_clusterless_diffusion_padding.py`, `test_public_api.py`, `test_benchmark_scripts.py` and `test_import_side_effects.py`. The 20 skips are `test_public_api.py`'s "internal module without `__all__`", which predate this branch.
- `ruff check` on `src`, `tests`, `benchmarks` and `scripts`, `ruff format --check`, and strict `mypy` are all clean.
