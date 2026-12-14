# Batch C report: one KDE log-density implementation

**Status:** DONE_WITH_CONCERNS
**Branch:** `refactor/kde-one-density-path` (worktree `.claude/worktrees/agent-aab4b5114151f7b4b`), based on origin/main 8f709198
**Commits:**
- `141e3f93` Search 1-D KDE keys and check flags inside the tiled pass (bitwise identical to main)
- `52d97a65` Route single-model KDE log densities through the tiled pass

## What changed and why

### Commit 1 (`141e3f93`)
Routing single-model calls through the tiled path at first made the compile count grow. Two programs were compiling separately for each point shape:
- `_bracketing_keys`, for 1-D single-model calls;
- an eager `_reduce_any`, from `bool(jnp.any(needs_log_space))`.

Changes:
- `_tiled_scaled_kde_log_densities` now takes `sorted_keys`, the arguments of `_bracketing_keys`, and runs the key search inside its own program.
- It returns a third output, `any_needs_log_space`.
- A group with no keys at all (every model has zero samples) now passes `None`. Infinite keys already reduced to the kernel's peak, so the result is the same.

This commit touches only the existing multi-model path. It is bitwise identical to main on all 32 comparison outputs.

### Commit 2 (`52d97a65`)
- `kde_log_density`: an exact `KDEModel` now goes through `kde_log_densities([model], points)[0]`. Custom subclasses keep their `predict_log` branch, unchanged.
- `clusterless_kde._log_occupancy_at_spikes` now takes the occupancy model and calls `kde_log_density_rows([model], padded_points, log_floor=(0, point_floor), tiles=...)`.
  - Padding rows get a `+inf` floor, so they are never repaired. This replaces `n_valid`.
  - The tiles dict is memoised per prediction with `spike_time_order.memo`. It replaces the `padded_samples(count=padded_occupancy_count)` cache.
  - In 1-D, the occupancy at spikes now uses the exact sorted-key scale. Before, it was scaled by the kernel's peak.
- Deleted, since nothing in `src` calls them any more:
  - `true_kde_log_density`, `_repair_in_log_space`, `log_space_kde_log_density`, `_compiled_log_space_kde_log_density`;
  - `_scaled_kde_log_density`, `_compiled_scaled_kde_log_density`, `_sorted_sample_keys`, `_nearest_sample_log_kernel`, `_kde_log_scale`;
  - `padding.padded_index` and `padding.padded_occupancy_count`, which only the single-model path used;
  - their exports from `likelihoods.common`, and an unused `NDArray` import.
- The integer-key dtype rule from #290 (`np.result_type(..., np.float16)`) survives in `_sorted_model_keys`.
- The scaled pass's description moved into the `_tiled_scaled_kde_log_densities` docstring. References to the single-model pass were removed from the `_tiled_kde_rows` and `_repair_sizes` docstrings.
- `docs/kde_tail_density_ratios.md`: one sentence said occupancy at spikes was scaled by the peak; it now matches the new behavior.
- CHANGELOG entry "One KDE log-density path", with Changed and Removed (development) items.

### Traced callers
No `src` caller ran any removed function inside jit.
- `log_space_kde_log_density` was used only as the body of `_compiled_log_space_kde_log_density`, plus by tests. Its "traced callers use it directly" docstring had no callers in `src`.
- The traced kernels `log_kde`, `block_log_kde`, `_traced_block_log_kde`, `traced_block_kde` and `KDEModel.predict_log` are unchanged.
- Callers checked:
  - sorted KDE: fit, Local;
  - clusterless KDE: fit, non-local, Local occupancy at rows and at spikes;
  - model checking (`_clusterless_models.py`): `kde_log_density`;
  - GMM: none.

### Overlap with the other agent
- Deleting `_sorted_sample_keys` also deleted its docstring's hardware-timing note ("XLA's GPU sort took 0.7-1.6 s ... (A100, JAX 0.9.0)", about line 1298 on main).
- I did not change the `_PASS_POINT_ARRAYS*` "measured 6.3 on CPU" comment (about lines 1056-1064).

## Tests
- **780 passed** in 179 s. The run covered:
  - every `tests/likelihoods/test_kde_*.py`;
  - `test_sorted_spikes_kde.py` and every `test_clusterless_kde*.py`;
  - `test_sorted_kde_local_compiles.py`, `test_local_kde_log_stability.py`, `test_local_poisson_accumulation.py`;
  - `test_log_kde_batch_invariance.py`, `test_log_kde_empty_samples.py`, `test_padding_helpers.py`;
  - `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`.
- The tree at commit 1 alone: 372 passed (Local compiles, tail ratios, density compiles, clusterless padding, golden, compatibility).
- ruff check, ruff format --check and strict mypy are clean.
- Golden data and tolerances are untouched.

### Test edits
- `test_kde_tail_density_ratios.py`:
  - References that used `log_space_kde_log_density` or `true_kde_log_density` now use `KDEModel.predict_log`, an independent log-space implementation.
  - The 1-D "no log space" test now monkeypatches the tiled repair to raise.
  - The compile-sharing test now calls `kde_log_density`.
  - The dtype-precision test compares against `predict_log`. Its old reference had become the very same call.
  - **Deleted** `test_unvalidated_true_log_density_keeps_nan_weights_visible`. Its premise, an unvalidated clusterless occupancy path, no longer exists.
  - **Workspace test bound replaced.** The test is renamed `test_tiled_kernel_workspace_stays_within_the_kernel_budget`.
    - New bound: `scaled <= _KDE_BLOCK_KERNEL_BYTES` (256 MiB).
    - Old bound: the deleted single-model pass's workspace plus the outputs.
    - Measured: 184.7 MiB at 1000 models (old bound 213.7) and 197.8 MiB at 22 models (old bound 273.5).
- `test_sorted_kde_local_compiles.py`:
  - Mocks and recorders handle the pass's third output.
  - The separate `_bracketing_keys` capture is gone; the pass's footprint now includes it.
  - The two compile-count tests pre-evaluate the occupancy density at the prediction's rows (`compile_occupancy_density`). They still count only the Local likelihood's kernels, now that the occupancy model shares the pass.
  - The units-never-mix and workspace tests filter to the units' pass by model count.
- `test_kde_density_compiles.py::..._chunks_share_tiled_density_kernels`:
  - Still asserts at most 5 repair compiles across chunks 1-11.
  - The scaled pass now compiles once for each new padded count of occupancy-at-spike points. That count is recorded through `clusterless_kde.kde_log_density_rows`.
  - Main had the same 4 extra compiles, under the single-path name. Chunks 1-11 total 11 programs on both trees; chunk 0 is 22 on main and 21 on the branch.
- `test_clusterless_kde_padding.py`: the `local_occupancy` fixture now records `kde_log_density_rows` calls and the flags of the scaled pass.
- `test_padding_helpers.py`: dropped the `padded_occupancy_count` test.

## Numerical comparison (detached origin/main, `PYTHONPATH=<main>/src`)
Setup:
- NonLocal sorted KDE detectors, and NonLocal clusterless KDE detectors with 4 electrodes and 4-D marks.
- Simulated 30 s at 500 Hz, 1-D and 2-D.
- Fit on 10,000 samples, with x > 85 cm excluded from encoding, so the decode has more than 1,000 occupancy-tail rows.
- `predict(n_chunks=3)`, plus `compute_log_likelihood`.

All outputs are float32 with the same shapes, and identical inf and NaN positions.

| output | bitwise | max abs | max rel |
|---|---|---|---|
| direct, integer samples 1D/2D (points to 1000 bandwidths out) | no | 9.5e-7 | 2.1e-7 |
| direct, zero weights (200 of 700) 1D/2D | no | 9.5e-7 | 1.6e-7 |
| direct, all-zero weights; empty models 1D/2D | yes (-inf) | 0 | 0 |
| direct, far points 1D/2D (to 2000 cm) | no | 4.8e-7 | 9.3e-8 |
| sorted 1D LL / posterior / state probs | no | 2.1e-5 / 3.6e-6 / 3.6e-6 | 1.1e-5 / 3.2e-5 / 2.3e-5 |
| clusterless 1D LL / posterior / state probs | no | 1.5e-5 / 3.6e-6 / 3.6e-6 | 8.7e-6 / 2.8e-5 / 2.1e-5 |
| sorted 2D LL / posterior / state probs | no | 3.8e-6 / 4.8e-7 / 6.3e-7 | 2.1e-6 / 6.0e-6 / 4.7e-6 |
| clusterless 2D LL / posterior / state probs | no | 1.5e-5 / 2.3e-6 / 4.1e-6 | 4.7e-6 / 3.0e-5 / 1.5e-5 |

- The direct cases were run at `block_size` None and 64, with identical results.
- No bin's most likely state changed in any detector.
- Against a float64 run (the same script with `JAX_ENABLE_X64=1`), the branch is as close or closer than main in every output. For example: sorted 1D LL 1.1e-5 against 2.1e-5; sorted 1D state probabilities 7.2e-7 against 4.1e-6.
- The branch at commit 1 and the final branch are bitwise identical on every output.
- **Occupancy at rows:** 140k samples and 233k points, 1-D float32, `std=sqrt(12.5)`, `block_size=10_000`, with tail points.
  - Main and branch differ by at most 6.2e-5 (1.5e-5 relative), at a value of -4.22.
  - Against float64, main's error is up to **6.24e-5** and the branch's at most **1.14e-6**. The difference is main's float32 accumulation over a single 140k-term product.

## Timing: occupancy at rows, CPU, 3 alternating processes, median
| | main | branch |
|---|---|---|
| first call (incl. compile) | 4.20 s | 3.50 s |
| repeat call | 4.08 s | 3.45 s |

Individual runs: main 4.00/4.20/4.20 (repeat 3.83/4.11/4.08); branch 3.46/3.50/3.66 (repeat 3.32/3.45/4.02).

## Compiles (lowered programs, fresh process, compilation cache off)
| phase | main | branch |
|---|---|---|
| sorted 1D fit / 3-chunk decode | 34 / 45 | 32 / 43 |
| clusterless 1D fit / decode | 16 / 92 | 14 / 88 |
| sorted 2D fit / decode | 29 / 29 | 28 / 29 |
| clusterless 2D fit / decode | 15 / 43 | 14 / 43 |

A second decode compiles nothing on either tree. Before commit 1, the branch had 36 / 49, 18 / 96, and so on.

## Workspace (temp_size_in_bytes, float32, 140k occupancy samples)
| shape | main scaled / repair | branch scaled / repair |
|---|---|---|
| occupancy rows 1D, 233k points | 258.7 / 1416.7 MiB | 156.1 / 98.8 MiB |
| occupancy rows 2D, 233k points | 259.6 / 1416.7 | 155.1 / 130.8 |
| local rows 1D / 2D, 50k points | 257.1 / 1416.7 | 153.5 / 98.8 ; 153.2 / 130.8 |
| spikes 1D / 2D, 40k padded points | 256.6 / 1426.6 | 153.4 / 98.8 ; 153.2 / 130.8 |
| bins 1D (120) | 65.2 / 20.5 | 39.0 / 37.4 |
| bins 2D (2000) | 256.5 / 271.3 | 131.2 / 108.0 |

- The peak per shape never grows.
- Many-model Local pass with keys fused in: 1-D, 180 units of 14 to 42,000 samples, sized by `tiled_kde_block`.

  | block size | main temp + args + out | branch temp + args + out |
  |---|---|---|
  | 10,000 | 235.4 MiB | 230.7 MiB |
  | 300 | 228.7 MiB | 209.1 MiB |

  - The main figures exclude its separate `_bracketing_keys` program.
  - At block size 10,000, temp alone rose by 1.6 MiB (205.0 to 206.6 MiB) while arguments fell by 6.3 MiB.
  - Every case is within the 256 MiB budget.

## Lines
- src: +83 / -463 (kernel_density +59/-381, clusterless_kde +24/-35, `__init__` -22, padding -25).
- Whole branch: 11 files, +223 / -567.

## Concerns
1. On my synthetic occupancy case the difference is 6.2e-5, slightly above the brief's 5.8e-5. I did not stop: the float64 check shows the difference is main's own error, and the branch is within 1.1e-6 of float64. Please confirm.
2. The workspace test's bound changed from "single-model pass plus outputs" to "the kernel budget". This is a memory bound, not a numerical tolerance. It is looser for 1000 models (256 against 213.7 MiB) and tighter for 22.
3. One test was deleted (the unvalidated NaN-weight test). The tiled pass's handling of a NaN total is now only reachable through fitted models, and fitting rejects NaN weights.
4. In 1-D, the clusterless occupancy at spikes now uses the exact keys. The fused pass therefore compiles per key count, so an EM occupancy refit with a different sample count recompiles it. Main also recompiled `kde_log_density` per sample count.
5. Removed public names from `likelihoods.common.__all__`: `true_kde_log_density`, `log_space_kde_log_density`, `padded_index` and `padded_occupancy_count`. They are listed in the CHANGELOG.
6. The worktree isolation guard refused writes to the shared checkout. This report is therefore in the scratchpad, not at the requested path `.claude/docs/plans/module-review-fixes/handoff/batch-C-report.md`.

## Unrelated issues noticed (not fixed)
- Main's single-path log-space repair compiled to about 1.4 GiB of workspace at occupancy shapes, more than 5x the 256 MiB kernel budget. This branch removes it; released versions still have it.
- The `_PASS_POINT_ARRAYS_1D` comment ("the two bracketing keys ... measured 6.3") was measured with the keys as arguments; they are now internal. The Local budget test passes, but I did not re-measure the constant.

## Fix round 1

**Status:** DONE. Five new commits on `refactor/kde-one-density-path`, not pushed:

| commit | fix |
|---|---|
| `9e1db897` | Pad 1-D KDE sample keys to few sizes (item 1) |
| `ea6f8446` | Drop the unused count parameter of `padded_samples` (item 2) |
| `813d578a` | Fold `_octave_size` into `_quarter_octave` (item 3) |
| `89e27eca` | Describe what the tiled pass holds per point now (item 4) |
| `1b557c1c` | Give the 1-D repair workspace in the KDE changelog entry (item 5) |

### 1. Extra compile after an occupancy refit (`9e1db897`)
**Change:** `_GroupTiles.keys_on_device` now pads the concatenated keys up to `padded_sample_count(n_keys)`, which allows four sizes per octave.
- Padding keys are `+inf` and belong to model `n_models`.
- The scatter in `_bracketing_keys` now has `mode="drop"` (it was already the default), so padding keys add no counts.
- Per-model `key_start` and `key_count` are unchanged, so lookups only touch each model's own keys.
- The `_bracketing_keys` and `_GroupTiles` docstrings now describe the padding.

**Reproduction** (`scratchpad/revC/refit_compiles.py`, compilation cache off). Programs lowered by the decode after the refit:

| tree | programs | which |
|---|---|---|
| main | 2 | `_compiled_scaled_kde_log_density`, `broadcast_in_dim` |
| round 0 (`52d97a65`) | 3 | 2 × `_tiled_scaled_kde_log_densities`, `broadcast_in_dim` |
| after fix | 1 | `broadcast_in_dim` |

**Results are bitwise equal to round 0:**
- the refit decode's log likelihoods, against round 0's (main differs from both by at most 4.6e-5);
- all 32 outputs of `compare_kde.py` (direct densities, and sorted and clusterless detectors in 1-D and 2-D), against the round-0 branch outputs.

**Compiles per fit and decode** (recounted, unchanged from round 0):

| phase | main fit / decode | branch fit / decode |
|---|---|---|
| sorted 1D | 34 / 45 | 32 / 43 |
| clusterless 1D | 16 / 92 | 14 / 88 |
| sorted 2D | 29 / 29 | 28 / 29 |
| clusterless 2D | 15 / 43 | 14 / 43 |

**CHANGELOG:** "never more" now reads "no case compiled more". A new sentence gives the refit case: 1 program against 2.

### 2. Dead parameter (`ea6f8446`)
`padded_samples` no longer takes `count`. It always pads to `padded_sample_count`, and its memo key is now `"padded_samples"`. The two remaining callers in `clusterless_kde.py` never passed `count`.

### 3. Dead generality (`813d578a`)
`_quarter_octave` now computes its step directly, `1 << max((n - 1).bit_length() - 3, 0)`. `_octave_size` and its re-export in `likelihoods.common` are gone; nothing else used them. The sizes are identical to before for every n from 1 to 2,000,000.

### 4. Stale comment (`89e27eca`)
**Method:** `scratchpad/point_arrays.py` measures the slope of the pass's temp + arguments + outputs between 20,000 and 40,000 points. The setup is 180 models of 14 to 42,000 samples, `block_size=300` (constant rows), on CPU.

**Result,** in (model, point) arrays:

| case | main | branch |
|---|---|---|
| 1-D float32 | 6.33 | 6.31 |
| 1-D float64 | 6.15 | 4.18 |
| 2-D float32 | 2.34 | 2.34 |
| 2-D float64 | 2.16 | 2.16 |

The constants, `_PASS_POINT_ARRAYS_1D = 7` and `_PASS_POINT_ARRAYS = 3`, still bound these and are unchanged. The comment now describes the key search's counts and bracketing keys as temporaries inside the pass, and gives the new measurements.

### 5. CHANGELOG figure (`1b557c1c`)
The entry now states both shapes:
- 1-D: 156 MiB for the pass against 259 MiB, and 99 MiB for the repair of 2,000 flagged points against 1.4 GiB;
- 2-D: 155 against 260 MiB for the pass, and 131 MiB against 1.4 GiB for the repair.

I re-measured with the padded key length; nothing changed.

### Tests
- **780 passed:** the same targeted KDE set as round 0, plus golden regression and stored-artifact compatibility.
- ruff check, ruff format --check and strict mypy are clean.
- No test edits were needed in this round.

### Lines in `src` against main (whole branch)
+110 / −490:

| file | added | removed |
|---|---|---|
| `kernel_density.py` | 84 | 399 |
| `clusterless_kde.py` | 24 | 35 |
| `__init__.py` | 0 | 24 |
| `padding.py` | 2 | 32 |

The temporary main and round-0 worktrees have been removed.
