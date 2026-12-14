# Review: speed 3b, clusterless KDE marked kernels compile a few times per decode

Branch `perf/clusterless-electrode-compiles` (worktree `.claude/worktrees/agent-a458c0a7f2c902b46`),
commits `5ea5aedc` (test), `f07e15bd` (fix), `10367cec` (docs), against origin/main `ccb6e343`.
Line numbers refer to the worktree at `10367cec`. Every check was run on CPU (JAX 0.9.0, x64 off
unless stated, load average 3 to 7). Main was run from the detached checkout
`scratchpad/mainref` (ccb6e343) with a `PYTHONPATH` override, and `non_local_detector.__file__` was
checked each time. Scratch scripts are in
`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/review-3b/`.

## Verdicts

- **Spec compliance: passes, with gaps.** Items 1, 2 and 5 are met and were reproduced. Item 3
  holds for the detector predicts, but the non-local pass is about 20% slower on repeat calls on
  the small simulated case. Item 4 holds for the grids the tests use, but the "factors + budget"
  bound fails on large place grids (I-2). No correctness bug was found. Electrodes stay isolated in
  every case I ran, multi-block groups included, but the isolation test never runs a multi-block
  group (I-1).
- **Code quality: acceptable, with Important cleanups.** The design is sound: every per-electrode
  quantity is reached only through the electrode index, part a's helpers are reused, and the tests
  compare against an independent per-electrode reference. Against that, the non-local pass is a
  second, parallel implementation of `_estimate_with_enc_chunking`'s scaled-GEMM and exact-repair
  reduction (I-4), `local_kde_log_ratio` is left orphaned in src (I-5), and the worst-case GEMM
  padding is not bounded (I-3).

Findings: **0 Critical, 5 Important, 7 Minor**, plus 3 items marked ⚠️ Cannot verify.

## Done-when checklist

| # | Item | Status | Evidence |
| --- | --- | --- | --- |
| 1 | Compile test fails on main, passes on branch; count independent of electrode count; bounded over chunks | ✅ | On main (mainref src + branch test file): `4 failed, 1 passed`, counts `[8, 34]` per predict and 72 / 88 over 12 chunks. On the branch: 5 passed. The test varies spike counts, encoding counts (at least 20 padded sizes, asserted) and feature counts (2 and 4). It counts compiles through JAX monitoring events, not timing. Over the 12 chunks, my run with the test's procedure gives **4** marked compiles for 40 electrodes. That is the test's upper bound, and the CHANGELOG says 3 (see M-1). |
| 2 | Results match main within float rounding; golden unchanged | ✅ (log likelihoods reproduced; state probabilities taken from the report) | 40-electrode 2-D recording, whole and in 12 chunks, branch vs main: non-local max abs 2.4e-4 and max rel 9.2e-7 on values down to -1,296 (about 2 ulp); Local 3.1e-5 abs, 2.1e-7 rel. Non-finite patterns are identical. `tests/test_golden_regression.py`: 4 passed. `git diff origin/main..HEAD -- tests/golden_data tests/compat_data` is empty. Float64 parity: `test_padded_kernels_match_the_per_electrode_formulation[float64-*]` passes. I did not rerun the report's detector state-probability table (⚠️ taken from the report). |
| 3 | Steady state not noticeably worse; padding waste bounded and stated | ⚠️ Partial | Alternating repeat timings (median of 5, two rounds): non-local whole predict 0.119/0.132 s on the branch vs 0.102/0.108 s on main (+17 to 22%); 12 chunks 0.237/0.257 s vs 0.193/0.203 s (+23 to 27%). Local whole 0.204/0.217 s vs 0.248/0.255 s (-15 to 18%); Local chunks 0.318/0.331 s vs 0.411/0.415 s (-21 to 23%). The report has detector predicts at parity and a 16-tetrode case faster. Padding is stated in spikes, but the GEMM pair work is unbounded in the worst case (I-3). |
| 4 | Peak workspace within `_KDE_BLOCK_KERNEL_BYTES`; workspace test fails at 4x | ⚠️ Partial | I reran the 4x check: with `clusterless_kde._KDE_BLOCK_KERNEL_BYTES` raised 4x and the tests keeping the real bound, all three cases fail (2,454.5 / 317.7 / 900.7 MiB). At 1x all pass. But the bound "widest electrode's factors + budget" fails on large grids (I-2): at 20,000 bins the workspace beyond the factors is 352 MiB, and at 60,000 bins it is 1,056 MiB, against a 256 MiB budget. Main is far worse on the same shapes (4,068 and 12,047 MiB), so this is not a regression. |
| 5 | CHANGELOG entry under [Unreleased], `### heading`, `**Changed:**` bullets, compile counts and padding bounds | ✅ | Present and in the file's style. The compile counts over chunks do not match the committed code (M-1), and the worst-case pair-work padding is not stated (I-3). |

Fixed constraints:
- Public signatures and the results schema: ✅. The only signature change is an optional
  `feature_mask=None` on `compute_log_mark_kernel_gemm`, and `deterministic_row_accumulate` and
  `padded_block_count` are added to `common.__all__`. All of this is additive. The new
  `ValidationError` subclasses `ValueError`.
- Golden and compat data untouched; no tolerance loosened: ✅.
- Electrodes never mix: ✅ by construction and in every case run. The isolation test does not
  cover multi-block groups (I-1).
- Part a's helpers reused: mostly ✅ (`_sample_tiles`, `_bucketed_tiles`, `_sum_over_tiles`,
  `padded_tile_count`, `_log_kernel_matrix`, `_KDE_SAMPLE_TILE`, `_KDE_BLOCK_KERNEL_BYTES`). The
  exceptions are I-4 and M-3.
- Lint and types: ✅. `ruff check src/ tests/` passes, `ruff format --check` reports 353 files
  formatted, and `mypy` reports no issues in 93 files.

## Edge cases checked against the per-electrode reference

`edges.py` and `edges_scan.py` use the isolation recording and compare with the test file's
`reference`, which is built from `block_estimate_log_joint_mark_intensity` / `block_log_kde` per
electrode.

| Case | Non-local | Local |
| --- | --- | --- |
| Single electrode (4 features; 1 feature) | match, 3.1e-5 / 1.5e-5 abs | match, 7.6e-6 / 1.4e-6 |
| Electrode with no spikes in the rows | match, 1.9e-5 | match, 3.8e-6 |
| NaN in one encoding mark (CPU scatter) | identical NaN pattern (720 entries) | identical (5) |
| Same, off-CPU segmented-scan row sums | identical NaN pattern, no leak into other rows | identical |
| Ragged row slice (1234:1999) | match | match |
| NaN in a decoding mark | `ValidationError` before the kernel (existing validation) | same |
| Zero weights, zero rate, no encoding samples | covered by `test_degenerate_electrodes_match_the_per_electrode_formulation` (passes) | same |
| Multi-block groups (block_size 128 and 10,000; `_group_sizes` gives (16, 8, 2)) | match, 3.1e-5 | match, 7.6e-6 |

Padding rows checked by reading the code. Non-local pads with the last spike, Local with zeros.
Every padding row has row id `n_rows`, which `.at[].add(mode="drop")` on CPU and
`deterministic_row_add` elsewhere drop. Padding blocks after the last real one are never visited
(`_fold_groups` runs only over `first_block[e]..first_block[e+1]`). Padding tiles have weight 0,
which gives `log_w = -inf`, and padding features add exactly 0 to each distance, with the
normalizer masked. Every `dynamic_slice` in the passes stays within `[first, stop)` for tiles and
`[start, end)` for blocks, so the clamping of `dynamic_slice` can never pull in a neighbour's data.

## Important

### I-1. The isolation test never runs a multi-block group
`tests/likelihoods/test_clusterless_kde_padding.py:367` (`make_isolation_recording` fits with
`block_size=16`), and the same in `make_recording` at :102.

- **Scenario:** with `block_size=16`, `cap = min(16, row_limit) = 16`, so `block_rows = 16` and
  `group_blocks = _power_of_two_below(min(8, 16 // 16, n)) = 1`. I confirmed this with a spy on
  `_group_sizes`, which returns `(16, 1, 2)`. Every numerical test in this file (isolation, parity,
  degenerate) therefore reduces one block at a time. The 8/4/2 block-group branches of
  `_fold_groups(add_blocks, ...)` (`clusterless_kde.py:2063`, `:2159`) run with the default
  `block_size=10,000`, which is the production path, but only the compile tests run them, and
  those never check values. A mixing bug confined to grouped blocks would pass the suite. One
  example is an index update in `_fold_groups` that advances by `n_groups` instead of
  `n_groups * size`: it is invisible when `largest == 1`, because then the two are equal. The
  brief requires that "the tests must check it".
- **Evidence the code itself is right:** `groups.py` reruns the isolation comparison with
  `block_size` 128 and 10,000 (groups of 8), non-local and Local, and both match within
  3.1e-5 / 7.6e-6.
- **Fix:** parametrize `test_batched_electrodes_never_mix` over `block_size` in (16, 128), and
  assert `group_blocks > 1` for the 128 case through `_group_sizes`, so the test cannot silently
  stop covering grouped blocks.

### I-2. The workspace bound does not hold on large place grids
`clusterless_kde.py:1384` (`_nonlocal_sizes`), `:1848-1880` (`weighted_tiles`: a `vmap` of
`log_kde_distance` over up to 8 tiles), `:1925-1935` (`add_tile_group`: a 2,048 × n_bins slice of
`factors`). Test: `tests/likelihoods/test_clusterless_kde_batched_workspace.py:66-70`, which only
uses 2,500 and 300 bins.

- **Scenario:** the row limit counts only buffers per spike. Each tile group also holds about
  three (`group_tiles · 256`) × n_bins arrays (log position kernels, weighted terms, the factor
  slice), and nothing bounds them. Measured with `bigbins.py` (2 electrodes of 20,000 spikes and
  5,000 samples, `block_size=10,000`):

  | n_bins | workspace | factors | beyond factors | budget |
  | --- | --- | --- | --- | --- |
  | 2,500 | 197 MiB | 49 MiB | 148 MiB | 256 MiB |
  | 20,000 | 743 MiB | 391 MiB | **352 MiB** | 256 MiB |
  | 60,000 | 2,228 MiB | 1,172 MiB | **1,056 MiB** | 256 MiB |

  Main's per-electrode kernel on the same shapes needs 577, 4,068 and 12,047 MiB
  (`bigbins_main.py`), so this is an improvement and not a regression. But the CHANGELOG ("Its
  rows are limited so these fit `_KDE_BLOCK_KERNEL_BYTES`") and the workspace test's docstring
  claim a bound that a 60,000-bin 2-D grid exceeds 4x, and the test cannot catch that.
- **Fix:** cap `group_tiles` so that about 3 · `group_tiles` · 256 · n_bins · itemsize stays
  within the budget, or count it in `row_limit`. Add a large-`n_bins` case (for example 40,000)
  to the workspace test.

### I-3. GEMM padding work is unbounded when quiet electrodes have large encoding sets
`clusterless_kde.py:1482-1514` (`_block_rows`).

- **Scenario:** the 25% rule is applied to spike counts summed over electrodes, but the GEMM cost
  of an electrode's padded spikes scales with that electrode's encoding samples. Measured with
  `_nonlocal_sizes` and arithmetic (`pairwork.py`):
  - 1 electrode with 100,000 spikes and 1,000 samples, next to 24 electrodes with 1 spike and
    300,000 samples each: the rule picks `block_rows = 1024`, spikes grow 25%, and the pair work
    is **68.2x** the real work (main: 2.1x).
  - 11 electrodes with 5,000 spikes and 50,000 samples, next to 11 with 40 spikes and 250,000
    samples: 1.97x (main 1.87x).
  - 22 electrodes alike (3,000 spikes, 200,000 samples): 1.02x (main 1.57x).

  Balanced chunks are better than on main. A chunk where some electrodes are nearly silent but
  were busy during encoding pays for up to `block_rows` spikes against each of their full
  encoding sets. This is plausible in rest and sleep periods, which are where replay decoding
  happens. The brief asks for padding waste bounded and stated in the worst case, and the
  CHANGELOG states the worst case in spikes only.
- **Fix:** weight the rule by each electrode's tile count:
  `4 * sum(ceil(n_e/size)*size*tiles_e) <= 5 * sum(n_e*tiles_e)`. `_nonlocal_sizes` and
  `_local_sizes` already have `widest_tiles`, and per-electrode tile counts come from
  `np.diff(first_tile)`. Then state the bound on pair work in the CHANGELOG.

### I-4. The non-local pass is a second implementation of the scaled-GEMM and exact-repair reduction
`clusterless_kde.py:1680-2069` (`_add_log_mark_intensities`, about 390 lines and 6 levels of
nested closures) against `_estimate_with_enc_chunking` (`:585-886`), which the opt-in
`enc_tile_size` / `use_streaming` paths still use.

- **Scenario:** the window and gate, the floor, the scaled numerator, the logsumexp repair over
  encoding × position tiles and the overlapping-last-position-tile `is_new` logic
  (`position_tiles` / `add_tile_columns`, `:1787-1835`) now exist twice. A future fix to the gate,
  the shift or the NaN contract in one copy will not reach the other: the default and opt-in
  paths silently diverge, and only the parity tests between them would notice. The brief says to
  reuse helpers rather than write parallel ones, and the global CLAUDE.md says never to leave
  parallel v1/v2 implementations. The report acknowledges this, but no follow-up with a trigger is
  recorded.
- **Fix:** either route the non-streaming `enc_tile_size` path through the batched pass (with one
  electrode it is the same computation, at tiles of at most 2,048), or extract the per-tile-group
  linear step and the per-tile exact step as shared functions that both call. At the least, open
  an issue with a concrete trigger, for example "before the next change to the gate, shift or
  repair in either copy".

### I-5. `local_kde_log_ratio` is orphaned in src
`src/non_local_detector/likelihoods/common/kernel_density.py:2151`. It is still exported from
`common/__init__.py:52,243`.

- **Scenario:** no src caller and no test remains. Its only references are two docstrings in
  `clusterless_kde.py` (`:2119`, `:2155`) and `benchmarks/qualify_long_encoding.py:291`. The
  project rule is to keep code in src only for a purpose in src. The new Local pass
  re-implements its logic (concatenation dtype, dividing the position kernel by occupancy before
  adding the marks), so the two will drift.
- **Fix:** delete it and its export in this change. Port the benchmark to
  `compute_local_log_likelihood`, or drop that benchmark step. Reword the two docstrings to
  describe the behaviour without naming the removed function.

## Minor

- **M-1. CHANGELOG and report compile counts over chunks do not match the committed code.**
  `CHANGELOG.md:12` says 40 electrodes in 12 chunks compile "3 and 3 after". With the test's own
  procedure (`chunkkeys.py`, `allcompiles.py`) I get **4** for non-local and 4 for Local, from 4
  distinct keys: (16 rows, 256 blocks), (64, 64), (64, 256) and (16, 64). For 8 electrodes I get
  5 for each (the report says 6). The test asserts `<= 4`
  (`test_clusterless_kde_electrode_compiles.py:113`), so it passes exactly at its bound. The count
  over chunks is the number of distinct (`block_rows`, padded block count) pairs, and it depends
  on the data: `block_rows` flips between 16 and 64 from chunk to chunk depending on the
  small-electrode mix. Fix: correct the numbers. Optionally, choose `block_rows` once per
  prediction, memoized on the `SpikeTimeOrder` (for example from the first chunk's counts), which
  would remove one factor of the product.
- **M-2. The non-local pass is about 20% slower on repeat calls on small electrodes (CPU).** See
  item 3. The pass is faster on larger recordings and at parity on detector predicts, and the
  CHANGELOG states the slowdown. Note only. GPU behaviour is unmeasured (see ⚠️ below).
- **M-3. `_masked_log_mark_kernel` duplicates `_log_kernel_matrix`.** At
  `clusterless_kde.py:2072` it is `_log_kernel_matrix` plus a per-dimension `where`. Fix: add an
  optional `mask` to `_log_kernel_matrix` in `kernel_density.py` and call that.
- **M-4. Padded block counts can make the spike arrays up to 4x longer than the real data.**
  `padded_block_count` (`padding.py:35`) rounds up to a power of four. Padding blocks are never
  reduced, but they are built on the host and transferred every chunk, and that memory is not in
  `memory_analysis`. Example: (64 rows, 256 blocks) for about 70 real blocks in the run above.
  The CHANGELOG says "memory only" but gives no factor. Fix: state "up to 4x the chunk's spike
  arrays", or pad to powers of two and accept more compiles.
- **M-5. Two edited tests now pass trivially and their names overstate them.**
  `test_electrodes_with_nearby_sizes_share_compiled_kernels` (`test_clusterless_kde_padding.py:508`)
  always sees 1 compile now, whatever the sizes, so it adds nothing beyond the new compile test.
  `test_occupancy_refit_with_one_fewer_sample_reuses_the_local_kernel` (`:609`) checks
  `_add_local_terms`, which takes no occupancy samples. The kernel that an occupancy refit could
  recompile is `_log_occupancy_at_spikes`, and nothing checks it. The second test was already weak
  on main. Fix: delete the first, and point the second at `_log_occupancy_at_spikes`.
- **M-6. New helpers have no direct tests.** `deterministic_row_accumulate` (`reductions.py:340`),
  `padded_block_count` and the `feature_mask` argument of `compute_log_mark_kernel_gemm` are
  covered only through the end-to-end isolation test. A small unit test would pin their
  contracts: dropping id `n_rows` and the 1-D/2-D shapes; powers of four; a masked kernel equal to
  the kernel on the unpadded features.
- **M-7. Stale docstrings and naming.** The `_log_marginal_floor` docstring (`clusterless_kde.py:195`)
  still types `mean_rate : float` although it now takes an array. Two progress bars ("Position-Bin
  Likelihood", "Local Likelihood") now cover only the host-side selection, so the bar finishes
  before the reduction starts. The report notes this; the user-facing docs do not.

## Deleted and edited tests

- `test_clusterless_kde_streaming.py::test_local_terms_keep_compiled_workspace_bounded_without_tiling`
  was deleted. It lowered `_add_electrode_local_terms`, which no longer exists, for (40k, 200k),
  (400k, 200k) and (40k, 2M) spikes × samples, against 8x the budget. Its replacement,
  `test_local_pass_workspace_stays_within_the_kernel_budget`, covers 2 × 2^18 spikes and
  2 × 2,000,000 samples against 1x the budget, and fails at 4x (verified). The spike count now
  only changes input lengths, because blocks bound the work. The default `block_size=10,000` gives
  the same `cap = 4096` as the test's 10^7. The deletion is justified and the replacement is
  stricter.
- In `test_clusterless_kde_padding.py`, two tests had their kernel names renamed (see M-5), and
  two new tests were added: isolation and feature-count rejection. The rejection test sets
  electrode 1's `mark_reference` to None so that the new check, not `background_log_intensity`,
  is what raises. It checks the right thing.

## ⚠️ Cannot verify

- **GPU first-call and steady-state times.** The pass runs `while` loops with traced trip counts
  inside a `scan` over electrodes: factor folds, block groups, tile groups and repair tiles. On
  real data (22 tetrodes, about 10^5 samples each) that is on the order of 10^4 loop iterations
  per chunk. Whether XLA:GPU executes them without paying per-iteration overhead needs the
  orchestrator's breeze run. Suggested check: an xprof trace of one chunk, comparing the kernel
  launch count and idle gaps with main.
- **GPU workspace.** The `factors` scan carry is updated in place on CPU: the measured workspace
  equals factors plus about 148 MiB. Whether XLA:GPU double-buffers it needs
  `memory_analysis()` on a GPU.
- **Decoded state probabilities against main** (report's `bench.py detectors` table). I did not
  rerun them. The log-likelihood parity I reproduced makes the report's numbers plausible.

## Commands run

- `uv run --no-sync pytest tests/likelihoods/test_clusterless_kde_electrode_compiles.py
  tests/likelihoods/test_clusterless_kde_batched_workspace.py tests/likelihoods/test_clusterless_kde_padding.py`:
  44 passed.
- The same compile test file with main's src: 4 failed, 1 passed (`[8, 34]`, 72, 88).
- `pytest tests/test_golden_regression.py tests/likelihoods/test_clusterless_kde_streaming.py
  tests/likelihoods/test_kde_density_compiles.py`: 20 passed.
- `looser.py 1` / `looser.py 4`: all pass / all fail.
- `parity.py` on the branch and on main, compared with `compare.py`: numbers in item 2.
- `groups.py`, `edges.py`, `edges_scan.py`, `chunkkeys.py`, `allcompiles.py`, `steady.py`,
  `bigbins.py`, `bigbins_main.py`, `pairwork.py`: numbers above.
- `ruff check`, `ruff format --check`, `mypy`: clean.

## Fix round 1 re-review

Scope: `10367cec..b0cc771a` (6 commits). I ran everything on CPU, at load average 3 to 7, one
process at a time. The new scripts are in the same scratch folder as round 0; a copy of
`10367cec`'s src is in `review-3b/rev10367/`. At `b0cc771a`, the targeted tests pass: compiles,
workspace, padding, the new helpers, streaming and golden, 74 passed. `ruff check` (src, tests
and the benchmark), `ruff format --check` and `mypy` are clean.

### Verdicts

| Finding | Verdict | Evidence |
| --- | --- | --- |
| I-1 grouped blocks untested | **ADDRESSED** | `test_batched_electrodes_never_mix` is now parametrized over `block_size` 16 and 128. A spy asserts `group_blocks > 1` exactly in the 128 case, and a new `test_grouped_blocks_match_the_per_electrode_formulation` covers the mixed-dimension recording. Mutation check (`mutate_blocks.py`): I broke only the block-group fold, making `add_blocks` advance by `n_groups` instead of `n_groups * size`. At `block_size=16` the isolation comparison still passes, which confirms the old blind spot. At 128 it fails, by 303.8 non-local and 111.7 Local. |
| I-2 tile-group buffers not budgeted | **ADDRESSED** | `_nonlocal_sizes` now counts 3 floats per (sample, bin) for a group of tiles, within half the budget, and the GEMM rows get the rest. `looser2.py`: at the shipped budget the 2-D, 1-D and 40k-bin cases pass, and so do 20k- and 60k-bin cases I added. At a 4x budget every case fails: 2,423, 410, 1,216, 825 and 1,675 MiB, and Local 901 MiB. The 16-row floor for grids above about 87,000 bins is stated in the CHANGELOG. |
| I-3 pair-work padding unbounded | **ADDRESSED** | `_block_rows` applies the 25% rule to (spike, tile) pairs. Property check (`pairbound.py`), 20,000 random configurations (1 to 39 electrodes, log-normal spike and tile counts, varied `block_size`, row limit and prior `used` sizes): 0 violations. Wherever a size meets the bound, the worst ratio is exactly 1.2500. The other 5,740 configurations take the stated fallback: 16-row blocks, fewer than 16 padded spikes per electrode. A reused size is drawn from the sizes that meet the bound, so reuse cannot break it. |
| I-4 duplicated reduction | **ADDRESSED** (small residual) | The per-tile numerical steps now exist once and both drivers call them: `_scaled_factor`, `_add_scaled_tile`, `_add_exact_tile`, `_fold_position_tiles`, `_combine_tile_columns`, `_linear_log_marginal`, `_exact_threshold` and `_repair_group_size`. `_position_scale_terms` and `position_terms` are gone. Bitwise check (`policies.py` / `bitwise.py`, mixed 2/4/4-feature recording, rows 0:2000, float32 and float64): the non-local `enc_tile_size=64`, `+pos_tile_size=7`, streaming, and streaming with `pos_tile_size=7` runs are **bitwise equal to main**. The default path at all of {plain, `pos_tile_size=7`, `block_size=128`} × {non-local, Local} × {float32, float64} is **bitwise equal to `10367cec`**. Two caveats on the claim. First, the Local state ignores `enc_tile_size` / `use_streaming` both on main and here, and always runs the batched pass, so the CHANGELOG's "opt-in paths' outputs are bitwise unchanged" holds for non-local only. Local differs from main by 3.8e-6 (float32) and 3.6e-15 (float64), as the original commit intended. Second, some glue is still written twice: the `supported` test (inline in `weighted_tiles` vs `_encoding_supported`), the unsupported-electrode `cond` (vs `_score_spikes`), and the floor, repair and joint composition in `estimate()`. That is a few lines each with no arithmetic, so it does not block (deferred). |
| I-5 orphaned `local_kde_log_ratio` | **ADDRESSED** | It and its export are deleted, and no reference remains in src, tests, benchmarks or docs. The benchmark's Local step now goes through the Local pass. I did not run the full benchmark (deferred). `_masked_log_mark_kernel` is folded into `_log_kernel_matrix(mask=...)`; the masked expression is identical to the old one and the unmasked path is unchanged. |
| M-1 compile counts | **ADDRESSED** (see new finding N-1) | The chunk test now shares one `SpikeTimeOrder`, as a detector does. I measure 4 marked compiles for 40 electrodes and 3 for 8, which matches the new CHANGELOG. The bound is 6, against 72 and 88 on main, so it still separates the designs. Repeating the chunks compiles nothing. The block-size reuse never violates the pair bound (above). But it changes performance and rounding in a way the round did not intend; that is N-1. |

### New findings in the fix diff

**N-1 (Important). Block-size reuse can only shrink the block size during a prediction, so one
sparse chunk pins small GEMMs on all later dense chunks.**
`clusterless_kde.py`, `_block_rows` (`rows = max(reused or meeting or ...)`), with the `used`
lists memoized per prediction in `predict_clusterless_kde_log_likelihood` and
`compute_local_log_likelihood`.

- **Cause:** padding to a multiple of 16 never adds more than padding to a multiple of 64 or
  more. So whenever any size meets the bound, 16 does too. Once 16 is in `used`, every later
  chunk takes the largest used size that meets the bound. A size larger than every used size is
  never chosen again while some used size still meets the bound.
- **Measured** (`pin.py`; rows 0:3 first, then rows 3:6000 with the same `SpikeTimeOrder`,
  against a fresh one; warm caches, median of 4):

  | Recording | fresh `block_rows` | after the sparse chunk | repeat time fresh → pinned |
  | --- | --- | --- | --- |
  | 8 electrodes, non-local | 1,024 | 16 | 0.029 → 0.060 s |
  | 8 electrodes, Local | 1,024 | 16 | 0.052 → 0.060 s |
  | 40 electrodes, non-local | 256 | 16 | 0.102 → **0.225 s** |
  | 40 electrodes, Local | 256 | 16 | 0.227 → 0.270 s |

  In the 12-chunk sequence of the compile test (`reuse.py`), 8 electrodes run every chunk at
  16 rows; on its own, each chunk would pick 64 or 256 in 6 of 11 chunks.
- **Second effect:** a chunk's values now depend on which chunks the prediction decoded
  before it. `reuse_diff.py`: the same 500-row chunk, decoded with a shared and with a fresh
  preparation, differs in 46 entries, by at most 3.1e-5 abs and 2.7e-7 rel, with the same
  NaN and infinity pattern. `pin.py` shows 6.1e-5 on the 40-electrode dense chunk. That is float
  rounding only, and the results are deterministic for a given chunk order. But a row slice
  decoded on its own no longer reproduces the same rows of a full decode bitwise, even on CPU.
- **Real-data relevance:** a detector's chunks are equal in length, so a sparse first chunk
  needs a quiet stretch at the start of the decode, or a probe call with a short
  `row_slice` that shares the preparation. The 2x slowdown is real when it happens.
- **Suggested fix:** reuse a used size only when it is within one power of four of the
  chunk's own choice (`used >= fresh // 4`). That bounds the GEMM shrink to 4x and stops the
  ratchet. Alternatively, choose `block_rows` once per prediction from the whole decode's
  per-electrode spike counts. Add a test: a sparse chunk followed by a dense one must not
  drop `block_rows` below `fresh // 4`.

No other new Critical or Important problems. Electrode isolation still holds after the
refactor:
- The isolation and parity tests pass at both block sizes, with and without position tiling,
  on both reduction paths.
- The default path is bitwise equal to `10367cec` on every policy and precision I ran.
- The bitwise checks in the I-4 row above.

The two tests deleted in `4cb53c2d`:
- `test_electrodes_with_nearby_sizes_share_compiled_kernels` is fully superseded by
  `test_clusterless_kde_electrode_compiles.py`. Deleting it is fine.
- `test_occupancy_refit_with_one_fewer_sample_reuses_the_local_kernel` checked a kernel that
  takes no occupancy samples, so it passed trivially. It was also the only test stating the
  EM intent that an occupancy refit of one fewer sample should not recompile. The implementer
  found that such a refit recompiles `_compiled_scaled_kde_log_density` on main as well, so the
  intent is unmet on both versions, and only `test_padding_helpers.py` still covers
  `padded_occupancy_count`. The deletion is acceptable, but the gap should be tracked
  (deferred).

The new `test_batched_kde_helpers.py` is non-trivial:
- row accumulation, 1-D and 2-D, on both reduction paths, with id `n_rows` dropped;
- powers of four for `padded_block_count`;
- masked kernels bitwise equal to the kernels on the unpadded features.

### Deferred (out of scope for this round)

- GPU first-call, steady-state and workspace numbers at `b0cc771a`, which the orchestrator will
  measure on breeze.
- The remaining glue written twice (I-4 residual): the `supported` test, the
  unsupported-electrode `cond`, and the composition in `estimate()`.
- The CHANGELOG wording "opt-in paths' outputs are bitwise unchanged" should say non-local
  (Local ignores those options).
- A pre-existing problem on main: an occupancy refit of one fewer sample recompiles
  `_compiled_scaled_kde_log_density`, and no test now states the intent.
- `benchmarks/qualify_long_encoding.py` was not run in full after its Local step was ported.
- The `enc_tile_size` / `use_streaming` paths still compile once per electrode (unchanged,
  stated).

## Fix round 2 re-review

Scope: `b0cc771a..c06ce7f3` (3 commits). I ran everything on CPU, at load average 7 to 8, one
process at a time. The new scripts are in the same scratch folder: `round2.py`, `steady12.py`,
`why16.py`, `pairbound2.py`, and `revb0cc/` (a copy of `b0cc771a`'s src). At `c06ce7f3`, the
targeted tests pass: compiles (including the new sparse-then-dense test), workspace, padding,
helpers, streaming and golden, 76 passed. `ruff check`, `ruff format --check` and `mypy` are
clean, and the golden and compat data are untouched.

### Verdicts

| Item | Verdict | Evidence |
| --- | --- | --- |
| N-1: block size depends on chunk history | **ADDRESSED** (but see N-2) | The `used` lists are gone. `_block_rows` is now a pure function of the chunk's spike and tile counts, `block_size`, `row_limit`, and `_expected_chunk_spikes`. That last input is the whole decode's per-electrode totals (memoized on `SpikeTimeOrder`, built from the spike times and the full edges only) times the chunk's share of rows. `round2.py history` (8 and 40 electrodes, non-local and Local, 12 × 500 rows): the block sizes are identical with a shared, a fresh and a reversed-order preparation, and every chunk's output is bitwise equal across the three. The ratchet case from round 1: a 3-row chunk then rows 3:6000 now gives 1,024 rows (8 electrodes) and 256 (40), the same as the dense chunk alone, and the outputs are bitwise equal. Before, it gave 16 rows. The new test `test_a_sparse_chunk_does_not_change_the_next_chunks_block_size` checks exactly this, sizes and bitwise values, for both states. |
| Is the size a function of the chunk alone? | Yes, given the decode | The expected counts depend on the whole decode (its spike times and edges), so the same rows inside a different decode window, or a different chunk length, can get another block size. That is a different property from history, and it does not matter in practice. Block size changes values only by float rounding (at most 6.1e-5 abs seen in round 1), and main already shows chunking-dependent rounding: in `round2.py chunking`, rows 3000:3500 alone vs inside 0:6000 differ by 3.8e-6 on main for the 40-electrode Local case. On the branch the same comparisons are bitwise equal for all four cases. |
| 25% pair-work bound | Holds | The result is always taken from the chunk's own sizes that meet the bound, or the 16-row fallback; the preferred size is accepted only when it is one of those. `pairbound2.py`: 20,000 random configurations, with independent random expected counts: 0 violations. Wherever a size meets the bound, the worst ratio is 1.2500; the other 5,855 configurations take the stated fallback. |
| Memory budget | Holds (by construction) | Every candidate size is still at most `cap = min(block_size, row_limit)`, and `row_limit` and `group_tiles` are unchanged from round 1. The workspace tests now pass the chunk's own counts as the expected counts and still pass. I did not rerun the 4x sensitivity check, because the sizing code it exercises did not change; the report says it was rerun. |
| CHANGELOG "bitwise unchanged" wording | **ADDRESSED** | It now reads "The opt-in paths' non-local outputs are bitwise unchanged; the Local state ignores those options and runs the batched pass." |
| I-4 glue fold (`e794782c`) | **ADDRESSED** | `_supported_spike_terms` and `_repaired_log_joint` are shared by `_score_spikes` / `_estimate_with_enc_chunking` and the batched pass. The batched pass's inline support test now calls `_encoding_supported` (the extra per-tile `isnan(stds)` term is redundant with the carry's initial value, so the result is the same). Bitwise check (`policies.py` / `bitwise.py`, mixed 2/4/4-feature recording, float32 and float64): the non-local opt-in paths (`enc_tile_size=64`, `+pos_tile_size=7`, streaming, streaming with `pos_tile_size=7`) are bitwise equal to main, and all 28 policy, state and precision outputs are bitwise equal to `b0cc771a`. In these whole-decode runs the expected counts equal the chunk's own, so the comparison isolates the glue refactor. |

### New finding

**N-2 (Important). The expected-count rule biases every chunk towards the smallest block size.
On place-tuned recordings this makes chunked decodes about 35% slower than rounds 0 and 1.**
`clusterless_kde.py`, `_block_rows` (`preferred = max(meeting(*expected) or [smallest]); if
preferred in own: return preferred`) and `_expected_chunk_spikes`.

- **Cause:** padding to 16 never adds more than padding to 64 or more. So when the preferred
  size is smaller than the chunk's own largest acceptable size, it is always among the chunk's
  acceptable sizes and wins. The rule therefore returns min(preferred, own choice), never more
  than the chunk would pick alone.
- **Why the preferred size is small:** the expected counts spread every electrode's spikes
  evenly over the decode, at least 1 each. Place-tuned electrodes are silent in most chunks, so
  the expected profile has many tiny electrodes that a real chunk does not. `why16.py`
  (40 electrodes, 12 × 500 rows): each real chunk has 5 to 18 active electrodes, but the expected
  profile has all 40. At 64 rows the expected profile's pair ratio is 1.292, above 1.25, while
  the real chunks' ratios are 1.06 to 1.22 in 9 of 12. So preferred = 16 in every chunk. The
  chunks' own choices were 64 or 256 in 9 of 12, but all 12 run at 16.
- **Measured** (`steady12.py`, 12 × 500 rows sharing one preparation, warm caches, median of
  5, run twice in alternation):

  | Version | 40 electrodes non-local | 40 electrodes Local | 8 electrodes non-local / Local |
  | --- | --- | --- | --- |
  | `c06ce7f3` | 0.344 / 0.319 s (all 16 rows) | 0.393 / 0.376 s | 0.082 / 0.079 s, 0.104 / 0.103 s |
  | `b0cc771a` | 0.234 / 0.244 s | 0.335 / 0.347 s | 0.093 / 0.111 s, 0.095 / 0.096 s |
  | `10367cec` | 0.241 / 0.256 s | 0.330 / 0.343 s | 0.080 / 0.080 s, 0.088 / 0.087 s |

  For the 40-electrode non-local case that is +35 to 45% over rounds 0 and 1. Main measured
  0.19 to 0.20 s in round 0, so this is about +65% over main.
- **Stale docs:** the CHANGELOG's steady-state line ("12 chunks of 500 rows with 40
  electrodes: 0.19 s before and 0.26 s after") predates this rule and is now stale.
- **Real-data impact:** unknown. Long chunks with many spikes per electrode make the expected
  profile closer to the real one. But the downward bias is structural, and short chunks or
  sparse, place-tuned electrodes reproduce it.
- **Suggested fix, still history-free:**
  - Accept the preferred size only within one power of four of the chunk's own choice:
    `if preferred in own and 4 * preferred >= max(own): return preferred`, else `max(own)`.
  - Or build the expected profile from the electrodes active in a typical chunk, for example
    expected counts below 1 dropped rather than rounded up.

  Then update the CHANGELOG timings and add a timing-free assertion to the sparse/dense test,
  for example that a chunk never runs below `own // 4`.

No other new Critical or Important problems. Electrode isolation is unaffected: the isolation
and parity tests pass, and the outputs are bitwise equal to `b0cc771a` on whole decodes.

### Deferred

- GPU first-call, steady-state and workspace numbers at the final commit, which the
  orchestrator will measure on breeze. Rerun the j16 CPU repeat decode too, given N-2.
- Pre-existing on main: an occupancy refit of one fewer sample recompiles
  `_compiled_scaled_kde_log_density`, and no test states that intent.
- `benchmarks/qualify_long_encoding.py` has not been run in full since its Local step was
  ported.
- The `enc_tile_size` / `use_streaming` paths still compile once per electrode (unchanged and
  stated).
- The non-local pass's CPU repeat slowdown on small electrodes (M-2), left alone as
  instructed.

## Fix round 3 re-review

Scope: `c06ce7f3..dee46720` (2 commits). I ran everything on CPU, at load average 7 to 10,
one process at a time. The new scripts are `count12.py` and `pairbound3.py`; I reused
`round2.py`, `policies.py`, `bitwise.py` and `steady12.py`. At `dee46720` the targeted tests
pass: compiles (including the sparse-then-dense test), workspace, padding, helpers, streaming
and golden, 76 passed. `ruff check` (src, tests and the benchmark), `ruff format --check` and
`mypy` are clean, and the golden and compat data are untouched.

### Verdict

**N-2: ADDRESSED.**

| Check | Result |
| --- | --- |
| Cross-chunk logic or orphaned code left | None. `_block_rows` is now `max(meeting or [smallest])` over the chunk's own (spike, tile) counts, with no other input. `_expected_chunk_spikes`, every `expected` parameter, the per-prediction `used` lists (gone since round 2) and the `DecodeRows` import are all deleted. Grepping src, tests and docs finds no trace of `expected`, `used`, `_expected_chunk_spikes` or the two memo names, and ruff reports no unused imports. The docs (`likelihood_kde_reductions.md`, CHANGELOG) describe the per-chunk choice and nothing else. |
| History-free | Yes. `round2.py history` (8 and 40 electrodes, non-local and Local, 12 × 500 rows): the block sizes are identical with a shared, a fresh and a reversed-order preparation, and every chunk's output is bitwise equal across the three. The ratchet case (3 rows, then rows 3:6000) gives the same size as the dense chunk alone (1,024 for 8 electrodes, 256 for 40), with bitwise-equal output. The sparse-then-dense test is kept and passes. |
| 25% bound | Holds. `pairbound3.py`: 20,000 random configurations, 0 violations. Wherever a size meets the bound, the worst ratio is 1.2500; the other 5,740 configurations take the stated 16-row fallback. |
| Memory budget | Holds. Every candidate size is still at most `cap = min(block_size, row_limit)`, and `row_limit` and `group_tiles` are unchanged since round 1. The workspace tests pass. The report says the 4x and uncapped sensitivity checks were rerun; I did not rerun them, because the code they exercise is unchanged. |
| Compile test bound (8, measured 6) | Still separates the design from main. `count12.py`, run with the test's procedure (one shared preparation, fresh caches): this branch gives 2-D 40 electrodes 6 / 6 (non-local / Local) and 8 electrodes 5 / 5; main gives 72 / 88 and 17 / 21. The bound of 8 is 9x and 11x below main's counts for the 40-electrode case it tests. The count over chunks is still data-dependent: the distinct (block size, padded block count) pairs, both powers of four. |
| CHANGELOG matches the code | Yes, for every number I could check. Compile counts: 2-D 5 / 5 for 8 electrodes and 6 / 6 for 40, main 17 / 21 and 72 / 88; my measurements agree exactly. The 1-D counts (4 / 4, 2 / 2) I did not measure. The "test allows 8" line and the "each chunk chooses its block size from its own spikes" wording are correct. Steady state: `steady12.py` gives 0.244 s non-local and 0.334 s Local for the 12 × 500-row 2-D decode with 40 electrodes, against 0.241 s and 0.351 s at `b0cc771a` in the same session. Round 2's 0.32 to 0.34 s is gone. My machine was more loaded (load 10) than the CHANGELOG's 0.22 s / 0.36 s run, and the two agree within that noise. |
| Numerics | The non-local opt-in paths are still bitwise equal to main (`enc_tile_size=64`, with `pos_tile_size=7`, streaming, streaming with `pos_tile_size=7`; float32 and float64). All 28 policy, state and precision outputs of the mixed-dimension recording are bitwise equal to `b0cc771a`. |

No new Critical or Important problems in this diff. Electrode isolation is unaffected: the
isolation and parity tests pass at both block sizes, and outputs are bitwise equal to the
round-1 code.

### Deferred

- GPU first-call, steady-state and workspace numbers at `dee46720`, which the orchestrator will
  measure on breeze.
- The compile count over chunks is still data-dependent. On a long real decode it is bounded by
  the distinct (block size, padded block count) pairs, and the CPU tests cannot pin it. The
  j16 rerun should record it.
- The non-local pass's CPU repeat slowdown on small electrodes (M-2, about 15 to 20% over
  main on 12 × 500-row chunks), left alone as instructed.
- Pre-existing on main: an occupancy refit of one fewer sample recompiles
  `_compiled_scaled_kde_log_density`, and no test states that intent.
- `benchmarks/qualify_long_encoding.py` has not been run in full since its Local step was
  ported.
- The `enc_tile_size` / `use_streaming` paths still compile once per electrode (unchanged and
  stated).
