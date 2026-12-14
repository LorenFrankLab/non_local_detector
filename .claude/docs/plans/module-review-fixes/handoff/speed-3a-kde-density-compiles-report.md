# Speed 3a report: KDE density kernels compile a few times per fit or decode

- Worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a5ffbacbae716bcd4`
- Branch: `perf/kde-density-compile-buckets`, based on `1b0fdcb3` (origin/main when I branched). origin/main has since moved to `eb8583ec` (#260). I have not rebased; the CHANGELOG will probably conflict.
- Commits (local, not pushed):
  - `c67da827` test: KDE density kernels compile independent of unit and electrode count
  - `5b4896ef` perf: evaluate batched KDE densities over fixed-size sample tiles
  - `209c78ab` docs: CHANGELOG entry for tiled KDE density kernels
- Skills used: `jax` (recompilation diagnosis, `memory_analysis`) and `numerical-validation` (equivalence checks). All runs were on CPU (macOS arm64, float32 unless stated). The machine was heavily loaded, at a load average of about 158 during the final timing.

## Confirmed cause

I measured this on main with a script that counts JAX lowering events by function name. The script is `kde_compiles.py` in the scratchpad. It uses a 120 s simulated recording, units with different spike counts, a detector fit, and a predict of 3,000 bins.

- **Fit** (`kde_log_densities`). It compiled `_compiled_batched_scaled_kde_log_density` once for each distinct padded sample count: 7 times for 8 units (7 distinct padded counts), and 20 times for 40 units (20 distinct padded counts). Each group already has its own `n_padded`, so the number of models per group and `batch_size` are not the cause. The cause is the sample-count bucket. On real data, 182 units spanning about 11.5 octaves times four sizes per octave gives about 46 groups, which matches the 45 measured.
- **Repairs** (2-D fits). Each flagged model also compiled `log_space_kde_log_density`, plus eager `gather`, `scatter`, `select_n`, `broadcast` and `squeeze` kernels, once per (padded sample size, gather bucket). The 2-D, 40-unit fit on main lowered 27 `log_space_kde_log_density` programs and about 14 of each indexing op, 186 programs in total.
- **Clusterless Local predict.** `_compiled_scaled_kde_log_density` was compiled once for each electrode's raw (unpadded) encoding count: the ground-process model through `prepared_kde_log_density`, finding E2. On top of that came one compile for occupancy at the rows, and one per padded decoding-spike count for occupancy at the spikes. With 40 electrodes that made 42 compiles: 38 distinct raw counts, plus 1, plus 3.
- likelihoods-common.E2: `_repair_in_log_space` already gathers and scatters through `padded_index` on main, so it no longer compiles per flagged count. On the single-model path it still compiles per bucket.

## What changed

`src/non_local_detector/likelihoods/common/kernel_density.py`:
- **Tiled pass in `kde_log_densities`.** The function cuts each model's samples into tiles of `_KDE_SAMPLE_TILE = 256` rows, with the last tile zero-padded (`_sample_tiles`). It groups models by (block size, std, dtypes) only, no longer by padded count.
- **`_tiled_scaled_kde_log_densities`** (jit). This is the scaled pass of `_scaled_kde_log_density` for all models at once:
  - Per-tile partial sums are reduced per model with `deterministic_row_sum`. That is sequential `segment_sum` on CPU and a segmented scan elsewhere, so the order is fixed on every backend.
  - Relative weights use each model's maximum (`segment_max` over its tiles, then `_weights_relative_to`, factored out of `_relative_weights`).
  - For 1-D points, the per-point scale uses each model's bracketing keys. A binary search on the host (`_bracketing_keys`) copies them, and the device then applies the same `_nearer_key_log_kernel` and `_bounded_log_scale` as the single-model path.
  - The loss threshold uses each model's true sample count.
- **`_tiled_log_space_kde_log_densities`** (jit). This is `log_kde` per model, tiled: a max pass for the offset and NaN flag (`segment_max`), then a sum pass. It runs once per call, on the union of flagged points (gathered through `padded_index`) of the flagged models only. Results are written back on the host, so no eager device indexing is left to compile.
- **`_tiled_kde_rows`.** Rows per block are at most `block_size`. One block's tile sums `(n_tiles, rows)` fit `_KDE_BLOCK_KERNEL_BYTES`. One step evaluates at most half the kernel entries of the widest model's own block (minimum one tile), within the budget.
- **Removed:** `_batched_kde_rows` and `_compiled_batched_scaled_kde_log_density`.
- **Added:** `prepared_kde_log_densities`, the memoized several-model form of `prepared_kde_log_density`, exported from `likelihoods.common`.

`src/non_local_detector/likelihoods/clusterless_kde.py` (`compute_local_log_likelihood`):
- Each electrode's ground-process density at the chunk rows comes from one `prepared_kde_log_densities(gpi_models, ...)` call.
- The occupancy density at all electrodes' decoding spikes comes from one `true_kde_log_density` call (`_log_occupancy_at_spikes`). It uses the concatenated positions, padded with `padded_spike_count` and `n_valid`, and is split on the host. Per-electrode padding rows now hold 0, and their row ids are dropped as before.
- `_add_electrode_local_terms` and `_add_electrode_log_mark_intensities` are unchanged; I only edited one docstring line about the padding values.

Tests:
- New: `tests/likelihoods/test_kde_density_compiles.py`. It counts lowerings whose names contain `kde_log_densit`, with `jax.clear_caches()` before each case, on 8 versus 40 units with spike counts geometrically spread from 17 to 3,000 in 2-D place fields (needs ≥ 20 padded sizes).
- `test_kde_tail_density_ratios.py`: the workspace test now tests `_tiled_kde_rows` (`test_tiled_kernels_stay_within_the_widest_model_workspace`).
- `test_clusterless_kde_padding.py`: the local-occupancy fixture and two tests now expect one occupancy pass for all electrodes instead of one per electrode. The assertions are the same, reindexed: no padding row is repaired, and the far real spike is repaired.
- `test_kde_density_preparation.py`: the block-size test also records the block sizes passed to `kde_log_densities`, because the Local ground-process densities go through it now.

## Compile counts (KDE density kernels)

| case | main | branch |
|---|---|---|
| new test: sorted KDE fit, 8 / 40 units (2-D place cells) | 17 / 69 | 3 / 3 |
| new test: clusterless KDE Local predict, 8 / 40 electrodes | 18 / 75 | 4 / 4 |
| detector script, sorted 1-D fit, 8 / 40 units: batched kernel | 7 / 20 | 0 (1 tiled) |
| detector script, clusterless 1-D predict, 40 electrodes: `_compiled_scaled_kde_log_density` | 42 | 2 (+1 tiled) |
| detector script, sorted 2-D fit, 40 units: all lowerings | 186 | 34 |
| detector script, clusterless 2-D predict, 40 electrodes: all lowerings | 167 | 71 |

I confirmed that the new test fails on main by running it against an extracted copy of main's `src` (`PYTHONPATH` override, `__file__` checked). It passes on the branch.

## Numerical differences (CPU)

Direct density check (`density_check.py`). It compares `kde_log_densities` with the unchanged single-model `kde_log_density` on 38 models: 0 to 5,000 samples, with zero, partly zero and 1e30-scaled weights, and log densities down to -1,348.

| mode | 1-D max abs / rel | 2-D max abs / rel | non-finite pattern |
|---|---|---|---|
| x64 | 2.8e-14 / 1.05e-15 | 1.1e-13 / 9.0e-16 | equal |
| float32 | 1.5e-5 / 9.7e-7 | 6.1e-5 / 6.7e-7 | equal |

Detector fit and predict, main versus branch, with the same seeds (`compare.py`; 3,000 decode bins):

| case | fitted fields max rel | state probs max abs (rel) | posterior max abs | argmax changes |
|---|---|---|---|---|
| sorted 1-D, 8 units | place fields 3.8e-6 | 2.4e-7 (2.5e-6) | 2.4e-7 | 0 |
| sorted 1-D, 40 units | place fields 3.9e-6 | 1.5e-7 (2.3e-6) | 1.5e-7 | 0 |
| clusterless 1-D, 8 el. | summed GPI 2.7e-7 | 3.0e-7 (1.4e-6) | 3.0e-7 | 0 |
| clusterless 1-D, 40 el. | summed GPI 3.4e-7 | 6.6e-7 (2.2e-6) | 6.6e-7 | 0 |
| sorted 2-D, 40 units | place fields 3.9e-6 | 3.0e-7 (1.4e-6) | 3.0e-7 | 0 |
| clusterless 2-D, 40 el. | summed GPI 5.8e-7 | 2.4e-7 (1.7e-6) | 2.4e-7 | 0 |

- `log_occupancy` is bitwise unchanged, because it uses the single-model path.
- The place-field relative change of about 3.9e-6 equals the absolute change in the log density. A log density of about -30 has a float32 ulp of 3.8e-6, so this is about 1 ulp of the log value.
- The golden regression tests pass unchanged (4 tests).

## Steady-state CPU time and padding cost

Main and branch alternated, two repetitions each, minimum of 3 second calls in one process (`run_timing.sh`), with the machine heavily loaded:

| case | main fit / predict (s) | branch fit / predict (s) |
|---|---|---|
| sorted 2-D, 40 units | 1.09-1.36 / 2.50-2.73 | 1.17-1.27 / 2.55-2.56 |
| clusterless 2-D, 40 el. | 1.23-1.29 / 2.70-2.71 | 1.23 / 2.66-2.70 |
| clusterless 1-D, 40 el. | 0.20-0.22 / 0.28-0.30 | 0.19-0.20 / 0.24-0.25 |

First call in a fresh process, same runs:
- Fit: 17.9-18.4 → 3.4-3.6 s (sorted 2-D), 16.6-16.9 → 3.0-3.1 s (clusterless 2-D), 8.6-8.8 → 1.5-1.6 s (clusterless 1-D).
- Predict: 24.5-24.8 → 13.4-13.5 s (clusterless 2-D), 39.3-40.0 → 27.8-28.1 s (clusterless 1-D). The rest is mostly `_add_electrode_local_terms` and `_add_electrode_log_mark_intensities`, which are out of scope.

Padding worst case:
- Each model gets at most 255 zero-weight rows. A model with fewer than 256 samples is evaluated at 256; the old padding used 16 to 256.
- Total extra rows ≤ `n_models × 255`.
  - j16-like case (179 models, 970,202 samples): 995,584 tiled rows, 2.6% above the sample count. The old padding used 1,064,532 rows, 9.7% above, so the tiled pass evaluates fewer rows.
  - Tiny simulated cases have more waste. Example: 8 units with 19-738 spikes give 3,584 tiled rows against 2,408 padded rows before, but those passes take milliseconds.

Compiled workspace (`memory_analysis().temp_size_in_bytes`, `memory_check.py`). The case is 179 units with counts log-spread from 14 to 42,000, `block_size=300`, at 1,000 1-D or 4,000 2-D points:

| kernel | main | branch |
|---|---|---|
| scaled pass, 1-D / 2-D | 56.5 / 56.6 MiB (largest per-group kernel) | 43.9 / 50.8 MiB |
| log-space pass, 1-D / 2-D, worst case (every model at every point) | 226.3 / 111.5 MiB (widest model's repair kernel) | 79.0 / 123.2 MiB |

My first version allowed one step the widest model's full block. Its log-space pass needed 226 MiB in 2-D, twice main's, so I halved the step. Workspace scaled linearly with tiles per step (measured at 165, 82 and 41 tiles). The 2-D log-space worst case is still +12 MiB over main. In practice the repair runs only on the flagged models and points.

## Commands and results

- `uv sync`. `non_local_detector.__file__` points into the worktree.
- `uv run --no-sync pytest tests/likelihoods/test_kde_density_compiles.py` on main's `src`: 2 failed. Sorted gives `[17, 69]` and clusterless `[18, 75]`.
- The same test on the branch: 3 passed.
- Targeted selection, run before the step-halving change: all KDE-related files under `tests/likelihoods` (23 files: `test_clusterless_kde*.py`, `test_kde_*.py`, `test_local_kde_log_stability.py`, `test_log_kde_*.py`, `test_marked_kde_blocks.py`, `test_sorted_spikes_kde.py`). Result: 405 passed and 2 failed, the two per-electrode occupancy tests, which I then adapted.
- After the adaptation and the step change: the tail-density, compile, preparation, padding and sorted-KDE test files plus golden gave 88 passed.
- Final run on the committed code: the full targeted selection plus `tests/test_golden_regression.py`. Result: 411 passed, 0 failed (216 s).
- `uv run --no-sync ruff check src/ tests/`: passed. `ruff format --check src/ tests/`: passed. `uv run --no-sync mypy`: no issues in 93 files.

## Not verified / notes

- Nothing was run on GPU. Off CPU, the tile sums use the segmented-scan path of `deterministic_row_sum` and `segment_max` (scatter-max, which is order-independent). Only the CPU path was executed. The orchestrator's GPU measurement is the first test of the GPU path's speed and memory. GPU step sizes are about half main's per-step kernel entries, so more steps per pass.
- The wall times above are on CPU under heavy load, and are noisy at about ±15%.
- The single-model `kde_log_density` still compiles per model shape. Its remaining callers are:
  - the occupancy model, once per fit or chunk length;
  - `model_checking/_clusterless_models.py`, which calls it per electrode (outside fit and decode). Not changed.
- `docs/hardware_settings.md` reports first-prediction times that predate this change. I did not re-measure them.
- The Local path now concatenates all electrodes' decoding spikes for one occupancy pass. Its kernel compiles per padded total-spike bucket, so the compile count does not grow with the electrode count; the work is the same as before (finding E4 is unchanged).
- No public signatures or results schema changed. Private names removed: `_batched_kde_rows` and `_compiled_batched_scaled_kde_log_density`. Private names added: `_KDE_SAMPLE_TILE` and `_tiled_kde_rows`. Public name added: `prepared_kde_log_densities` in `likelihoods.common`.

## Fix round 1

Built on the coordinator's rebase onto `eb8583ec`. The rebased commits are `113cca59` (test), `7bfa159d` (perf) and `d0244784` (docs). New commits:
- `eb4a8102` fix: share tiled KDE repair kernels across flagged sets; count tile buffers in the budget
- `cf307378` docs: CHANGELOG for shared repair kernels and the tile-buffer budget

### What changed

- **I-1, repair recompiles.** I followed the suggestion and then measured. Padding the flagged tiles to four sizes per octave still compiled the log-space pass in 5 of the 11 chunks after the first, because small flagged counts (2 to 28 tiles) stay distinct under that padding. The shipped rule:
  - The scaled pass's tile count is padded to four sizes per octave (`padded_tile_count`, new in `padding.py`).
  - The log-space pass keeps every model's id and uses the full model count as `n_models`.
  - Its flagged tiles are padded to a quarter, a half or all of the scaled pass's tiles, whichever is the smallest that holds them. That gives at most 3 tile shapes. **Corrected in round 2:** the waste is not "up to 4x". It is unbounded relative to the flagged work: one flagged tile of 851 evaluated 230 tiles (see Fix round 2).
  - The gathered points are padded to a power of two (at least 16) by repeating the last.
  - `widest` (and so `batch_size`) comes from the full model set.
  - Padding tiles have zero weight and id `n_models`, which `segment_max` and `deterministic_row_sum` drop.
- **I-2, budget.** `_tiled_kde_rows(block_size, points, n_tiles, std, tile_samples, tile_weights, widest, *, log_space=False)` now returns `(rows, batch_size, n_tiles)`:
  - `rows <= budget // (4 * n_buffers * n_tiles)`, with 1 buffer in the scaled pass and 2 (offset and NaN flag) in the log-space pass. The tile-term buffers then take at most a quarter of `_KDE_BLOCK_KERNEL_BYTES`.
  - The step's kernel is at most `min(budget / 2, widest model's block)`.
  - Each pass's tile count is rounded up to a whole number of steps. A smaller remainder batch made `lax.map` compile a second batched program: on the 179-unit 2-D log-space pass, 4,096 tiles needed 141.7 MiB and 4,100 tiles (no remainder) needed 101.5 MiB.
- **M-1.** Halving now applies only to the log-space pass: its step is half of `min(budget / 2, widest block)`.
- **M-2.** Without keys (2-D), the scaled pass scales by the scalar peak instead of a full `(n_models, n_points)` array.
- **M-3.** CHANGELOG wording fixed: "the points this pass flags", "a fixed order on each backend: sequentially on CPU, by a segmented scan elsewhere". The budget and memory text is rewritten to match the code.
- **Tests.**
  - `test_tiled_kernels_stay_within_the_widest_model_workspace` is replaced by `test_tiled_kernel_workspace_stays_within_the_kernel_budget`, a `memory_analysis` test sized as the driver sizes the passes, in 2 cases:
    - Both cases: the scaled and log-space temps must be at most `2 * _KDE_BLOCK_KERNEL_BYTES + 8 * n_models * n_points * 4` (two kernel budgets plus 8 copies of the output).
    - The 22-model case must also need no more workspace than the widest model's single-model pass.
  - The pre-fix sizing fails it: case (a) log-space 887 MiB > 640; case (b) scaled 280 > 257 (single) and log-space 812 > 578.
  - New `test_clusterless_kde_local_chunks_share_tiled_density_kernels`: 8 electrodes, 12 Local chunks of 500 rows; `_tiled_*` compiles after the first chunk must be ≤ 3. On the pre-fix source it fails with 5 (run with `PYTHONPATH` set to an extracted copy of `d0244784`); on the fix it passes with 2.

### Compile counts

| case | main | before fix | after fix |
|---|---|---|---|
| sorted KDE fit, 8 / 40 units (new test) | 17 / 69 | 3 / 3 | 3 / 3 |
| clusterless Local predict, 8 / 40 electrodes | 18 / 75 | 4 / 4 | 4 / 4 |
| 12 Local chunks of 500 rows, 8 electrodes: `_tiled_log_space` compiles over the decode | n/a | 7 (in 6 chunks) | 3 (in 3 chunks; tile counts 30, 18, 12) |
| same: `_tiled_*` compiles in chunks 2-12 | n/a | 5 | 2 |

- `_compiled_scaled_kde_log_density` still compiles in about 7 of 12 chunks. These are the single occupancy-at-spikes pass: each chunk's total spike count is padded by `padded_spike_count` (powers of two up to `block_size`, then block multiples at four per octave).
- These compiles are bounded by those sizes (about 10 below one block) and do not depend on the number of electrodes. Main compiled the same kernel per electrode bucket.
- The reviewer did not raise this; I left it.

### Workspace (`memory_analysis().temp_size_in_bytes`, CPU, MiB)

Scaled / log-space; the log-space pass is sized for every model flagged at every point.

| case | main | before fix | after fix |
|---|---|---|---|
| (a) 1,000 models × 10,000 samples, 4,000 2-D points, `block_size=10_000` | 389.4 / 344.6 | 595.7 / 886.9 | 184.7 / 193.9 |
| (b) 22 × 40,000, 50,000 2-D points, `block_size=10_000` | 266.5 / 578.5 | 279.6 / 811.6 | 197.8 / 290.1 |
| 179 units, 14 to 42,000 samples, 4,000 2-D points, `block_size=300` | 56.6 / 111.5 | 50.8 / 123.2 | 60.5 / 101.5 |
| same, 1,000 1-D points | 56.5 / 226.3 | 43.9 / 79.0 | 60.4 / 71.3 |

- "Main" is the old largest per-group batched kernel for the scaled pass, and the old single-model log-space kernel of the widest model for the log-space pass. Case (b) main log-space is measured at 40,000 samples; main would pad to 40,960.
- The 179-unit scaled pass is +4 MiB over main: M-1 removed the halving there.

### Numerics and timing

- `density_check.py`: x64 within 1.1e-15 relative, float32 within 9.7e-7, identical to before the fix.
- `density_edges.py` (70 edge-case models, sequential and segmented reductions): max abs 7.6e-6, max rel 2.9e-7, no pattern mismatches.
- 12-chunk Local log likelihoods: bitwise equal to the pre-fix branch, max abs 1.5e-5 (rel 3.9e-6) from main, all finite.
- One interleaved timing repetition (load average about 60-95):
  - 2-D sorted: steady fit 0.63 s main against 0.60 s branch; predict 2.43 against 2.37 s.
  - 2-D clusterless: steady fit 0.59 against 0.64 s; predict 2.36 against 2.35 s.
  - First fit 9.9 against 2.0 s, and 9.8 against 1.5 s.

### Commands and results

- Targeted selection (the 23 KDE test files) plus `tests/test_golden_regression.py`: 410 passed, 0 failed. The count went down from 411 because the old 4-case workspace test became a 2-case one, and the chunk test was added.
- `ruff check`, `ruff format --check` and `mypy` (93 files): clean.

## Fix round 2

Built on `cf307378`. New commits:
- `b3f6cd71` perf: bound tiled KDE padding by the flagged work and by the step count
- `edf0198c` docs: CHANGELOG padding bounds for the tiled KDE passes

### What changed

1. **Repair padding.** The flagged models' tile count is padded with `padded_tile_count`: four sizes per octave, the `padded_sample_count` rule without the 16 minimum.
   - Exact bound, computed for every n up to 10^6: at most 25% more tiles than flagged (padding at most 20% of the pass), whatever the flagged fraction.
   - The "about 19%" in your message does not hold.
2. **Even steps (N-1).** In `_tiled_kde_rows`, with `largest = min(n_tiles, step // (tile * rows))`:
   - `k = ceil(n_tiles / largest)` steps, `batch = ceil(n_tiles / k)`, and the pass gets `k * batch` tiles.
   - This adds fewer than `k` zero tiles and is still one static shape per padded tile count. It applies to both passes.
3. **Memory test, tightened.** Each pass's `memory_analysis` workspace must now be at most the widest model's single-model pass of the same kind plus 4 copies of the `(n_models, n_points)` output, in both cases.
   - Mutation check: with the factor of 4 on the tile-term buffers dropped, it fails in both cases. Case (a): 605 MB > 64 + 160 MB. Case (b): 292 MB > 18 + 269 MB.
4. **Chunk compile test, adjusted.**
   - With four-per-octave repair padding, the 8-electrode case compiles 5 tiled kernels in chunks 2–12, the same as before round 1, so it no longer separates the fix.
   - It now uses 40 electrodes with a bound of 5: 8 before round 1 (fails), 4 now (passes).
   - It also clears the JAX caches first. Run after the 40-electrode compile test, its first chunk compiled nothing because the shapes were already compiled.

### Waste bounds (both passes)

- **Per model:** fewer than 256 zero-weight rows. A model below 256 samples is evaluated at 256.
- **Scaled pass:** total tile count padded by at most 25%, then fewer than `k` (number of steps) zero tiles to even the steps.
- **Log-space pass:** flagged tiles padded by at most 25%, then fewer than `k` zero tiles; flagged points padded to a power of two (at most 2x, at least 16).

| N-1 case (units of 100k and 300 spikes, 4,000 points, `block_size=300`) | round 1 | round 2 |
|---|---|---|
| scaled pass tiles (393 needed) | 782 (1.99x, reviewer) | 448 (1.14x; batch 224, 2 steps) |
| log-space pass tiles | 1.49x (reviewer) | 450 (1.145x; batch 150, 3 steps) |

### One unit flagged everywhere

`flagged_one.py`: 2-D, 179 broad units with 50–5,000 samples plus one corner unit of 200 samples, 2,500 bins, std 4, `block_size=10_000`. Minimum steady-state time of calls 2–6, CPU, loaded machine.

| | round 1 (`cf307378`) | round 2 |
|---|---|---|
| scaled pass | 900 tiles × 2,500 points, 147 ms | 900 tiles × 2,500 points, 117 ms |
| log-space pass | 230 tiles × 2,048 points, 68.0 ms (46% of the scaled pass) | 1 tile × 2,048 points, 1.1 ms (about 0.9%) |

The scaled pass is identical between the rounds (900 tiles), so 147 vs 117 ms is machine noise.

### Compile counts: the cost of the bounded waste

Log-space kernels compiled per run of 12 calls:

| scenario | before round 1 (`d0244784`) | round 1 (quarter/half/all) | round 2 (four per octave) | two per octave | powers of two |
|---|---|---|---|---|---|
| 12-chunk 2-D Local decode, 40 electrodes (`chunk_compiles.py`) | 9 (8 in chunks 2–12) | 1 | 5 (4 in chunks 2–12) | 3 | 1 |
| EM-like: 12 calls, 180 broad models, a random 1–30 localized each call (`em_like.py`) | not run | 1 | 6 | 4 | 2 |
| 12-chunk decode, 8 electrodes: tiled compiles in chunks 2–12 | 5 | 2 | 5 | not run | not run |

- The two-per-octave and power-of-two columns were measured by swapping `padded_tile_count` for those rules in `kernel_density`.
- A floor of 16 tiles changed nothing in the EM-like run (6), because the flagged sets there span about 1 to 300 tiles.
- One log-space compile takes 0.2–0.3 s on CPU here (lowering and compiling 32 to 160 tiles); GPU compiles are usually several times that.
- Main compiled 253 KDE density kernels in the 40-electrode 12-chunk decode.

**Proposal (not applied):** pad the flagged tiles to powers of two instead.
- Repair padding: at most 2x of the flagged work, against 1.25x now. Like four per octave, and unlike round 1, it stays proportional to the flagged work, so one flagged unit still costs 1 tile.
- Compiles in these runs: 1 and 2, as round 1, against 5 and 6.
- The change is one line: the `padded_tile_count(n_flagged_tiles)` call.

I committed four per octave as you asked. The choice is yours or the maintainer's.

### Workspace (`memcheck2.py`, CPU, MiB; scaled / log-space, all models flagged)

| case | main | round 1 | round 2 |
|---|---|---|---|
| (a) 1,000 × 10k, 4,000 2-D points, `block_size=10_000` | 389.4 / 344.6 | 184.7 / 196.2 | 184.7 / 196.2 |
| (b) 22 × 40k, 50,000 2-D points | 266.5 / 578.5 | 197.8 / 294.3 | 197.8 / 294.3 |
| 179 units, 14 to 42,000 samples, 4,000 2-D points, `block_size=300` | 56.6 / 111.5 | 60.5 / 101.5 | 60.1 / 101.5 |
| same, 1,000 1-D points | 56.5 / 226.3 | 60.4 / 71.3 | 60.0 / 71.3 |

- `memcheck2.py` gathers log-space points to a power of two, so its case (a) and (b) log-space numbers differ slightly from round 1's script (193.9 and 290.1).

### Numerics and timing

- `flagged_subsets.py` (sequential and segmented reductions): max rel 3.75e-7, 0 finite-pattern mismatches. The repair uses exactly the flagged tiles (1 and 14) with no padding tiles.
- `density_edges.py`: max rel 2.9e-7 (1-D) and 1.9e-7 (2-D), no mismatches, on both reduction paths.
- `density_check.py`: x64 within 1.05e-15 and float32 within 9.7e-7, unchanged.
- 40-electrode 12-chunk Local log likelihoods: bitwise equal to round 1, 1.5e-5 max abs (8.9e-7 rel) from main.
- One interleaved timing repetition (load average about 10–50):
  - 2-D sorted: steady fit 0.51 s main and 0.51 s branch; predict 1.12 and 1.14 s.
  - 2-D clusterless: steady fit 0.46 and 0.43 s; predict 1.28 and 1.25 s.
  - First fit 7.7 → 1.4 s and 6.5 → 1.0 s; first clusterless predict 9.6 → 5.3 s.

### Commands and results

- Targeted selection plus golden, run before committing: 409 passed and 1 failed. The failure was the old 8-electrode chunk test, then adjusted as above.
- The two changed test files after the adjustment: 41 passed.
- Final run on `edf0198c` (23 KDE test files plus golden): 410 passed, 0 failed.
- `ruff check`, `ruff format --check` and `mypy` (93 files): clean.

## Fix round 3 (PR #270 review)

Built on `edf0198c`. New commits (not pushed):
- `405417fe` fix: keep 1-D KDE keys in the samples' dtype; repair each model at its own points
- `2db3cbf7` docs: CHANGELOG for per-model KDE repairs and padding bounds

### What changed

1. **P1, key dtype.** `_bracketing_keys` now allocates `left` and `right` in `np.result_type(samples dtype, float16)`: the samples' own floating dtype, with integer samples promoted to a float. The keys are exact sample coordinates, and `inf` stays representable.
   - New test `test_batched_1d_scale_keeps_sample_precision_at_other_point_dtypes` covers the reviewer's four repros against `kde_log_density`, including x64 through `precision_mode`.
   - All four fail on `edf0198c` (an extracted copy, run with `PYTHONPATH`) and pass on the fix.
   - Other host-side helpers checked: `_sample_tiles` and `_bucketed_tiles` keep the samples' and weights' dtypes. Gathered points keep the points' dtype, which is what the device sees on main too. `_log_occupancy_at_spikes` concatenates float positions. None has the issue.
2. **P2, repair work.** The union-of-flagged-points repair is replaced by `_paired_log_space_kde_log_densities`.
   - Each flagged model is evaluated only at its own flagged points, in blocks of `_KDE_REPAIR_POINTS = 16`, where the last block repeats its last point. One item is one tile at one block.
   - Pass 1 takes per-block offsets and NaN flags by scatter-max, which does not depend on order. Pass 2 adds per-block masses through `deterministic_row_add` (sequential on CPU, segmented scan elsewhere), chunk by chunk inside a `lax.scan`.
   - Block and item counts are padded to powers of two (`padded_repair_count`, new in `padding.py`). Items per step and per chunk come from `_repair_sizes`, with chunks and steps evened out.
   - The repair reuses the scaled pass's device tiles, so it uploads none of its own.
   - Removed: the old tiled log-space kernel and the `log_space` option of `_tiled_kde_rows`.
3. **Cache key.** `prepared_kde_log_densities` now memoizes under `kde_log_densities:{block sizes}`. New test: mutating one model's `block_size` recomputes. It fails on `edf0198c`.
4. **`std` key.** The grouping key now includes `std.dtype.str`. New test: float32 1.0 against int32 1065353216. It fails on `edf0198c`.
5. **Workspace test.** The repair is lowered at production shapes: every model flagged at every point, with blocks and items as the driver pads them. Its bound is the single-model log-space pass of the widest model plus four copies of the block outputs.
6. **CHANGELOG.** Rewritten padding and memory bullets:
   - per model: fewer than 256 zero-weight rows, and a model without samples evaluates one tile of 256;
   - scaled pass: tile count padded by at most 25%, plus fewer zero tiles than steps;
   - repair: 16-point blocks, power-of-two padding (at most 2x), plus less than one step per chunk;
   - new measured numbers, and a **Fixed:** bullet for the `std` key.
   - The sentence on power-of-two padding of gathered points (up to 2x points) no longer applies: points are not gathered to a power of two any more, and blocks of 16 replace them.

### The work and compile tradeoff (measured, then chosen explicitly)

Repair compiles, by design:

| design | uneven-case work | tiled compiles, chunks 2-12 of the 40-electrode chunk test | repair compiles, 40-electrode 12-chunk decode | repair compiles, EM-like (12 calls) | 8 / 40 electrode Local predict |
|---|---|---|---|---|---|
| `edf0198c` (union of flagged points) | 161 tiles × 2,048 points | 4 | 5 | 6 | 4 / 4 |
| per-model points, one pass per power-of-two flagged count (tried) | small | 38 | not measured | not measured | 4 / 8 (grows with electrodes) |
| paired, items and blocks at four sizes per octave (tried) | ≤ 1.25x own | not measured | 10 | 11 | not measured |
| paired, items four per octave, blocks powers of two (tried) | ≤ 1.25x own | 6 | 7 | 7 | 4 / 4 |
| **paired, items and blocks powers of two (committed)** | **≤ 2x own** | **3** | **3** | **7** | **4 / 4** |

- Before round 1 (`d0244784`), the chunk test counted 8.
- "Own" means each model's tiles times its 16-point blocks of its own flagged points.
- I chose powers of two: they keep compiles at or below `edf0198c` except +1 in the EM-like sequence, and bound the repair at 2x its own work.
- Switching to four sizes per octave for items is one line: the `padded_repair_count(item_tile.size)` call. It gives ≤ 1.25x work and about twice the compiles.
- Sorted fit 8 / 40 units: 3 / 3. Clusterless Local predict 8 / 40 electrodes: 4 / 4.

### P2 numbers (reviewer's uneven case: 32 × 64 grid, std 0.05, block_size 10,000)

| | main | `edf0198c` | fix |
|---|---|---|---|
| warm `kde_log_densities`, min of 10 (load avg about 6) | 18.0–18.6 ms | 44.6–44.9 ms | 10.1–10.2 ms (measured before the final sizing change) |
| same, final code (load avg about 14) | 35.0–43.0 ms | 78.2–87.5 ms | 18.0–18.6 ms |
| repair work | per-model repair kernels | 161 tiles × 2,048 points | 288 items × 16 points (padded to 512) |

- Results equal `kde_log_density` in every run.
- The uneven case is now a test (`test_repair_evaluates_each_model_at_its_own_flagged_points`): one repair call with between 288 and 576 items, and values matching `kde_log_density`.

### Other measurements (CPU)

- **One unit flagged at nearly every bin** (180 units, 2,500 2-D bins): the repair is 128 items × 16 points in 0.5 ms (1.1 ms in round 2); the scaled pass takes 69 ms.
- **Workspace** (MiB; the repair sized for every model flagged everywhere):

| case | main scaled / log-space | `edf0198c` (reviewer's production-shape numbers) | fix scaled / repair |
|---|---|---|---|
| (a) 1,000 × 10k, 4,000 2-D points | 389.4 / 344.6 | 184.7 / 196.2 | 184.7 / 203.5 |
| (b) 22 × 40k, 50,000 2-D points | 266.5 / 578.5 | 197.8 / 294.3 | 197.8 / 141.9 |
| 179 units, `block_size=300`, 4,000 2-D points | 56.6 / 111.5 | 60.1 / 101.5 | 60.1 / 67.8 |
| same, 1,000 1-D points | 56.5 / 226.3 | 60.0 / 71.3 | 60.0 / 45.9 |

  - The first paired sizing (step a quarter of the budget, chunk buffers a quarter) gave 360 / 298 / 161.5 / 110.5 MiB, worse than main in two cases.
  - The final `_repair_sizes`: step at most an eighth of the budget and a quarter of the widest model's block at `block_size`; chunk buffers a sixteenth.
- **Numerics:**
  - `density_check.py`: x64 within 1.05e-15 and float32 within 9.7e-7, unchanged.
  - `density_edges.py` (both reduction paths): 2.9e-7 / 1.9e-7, no mismatches.
  - `flagged_subsets.py` (updated to spy the paired kernel): max rel 3.75e-7, 0 mismatches.
  - 40-electrode 12-chunk Local log likelihoods: bitwise equal to `edf0198c`, 1.53e-5 max abs (8.9e-7 rel) from main.
- **Detector timing** (interleaved, load average about 12–15):
  - 2-D sorted: steady fit 0.63 s main / 0.55 s fix; predict 1.73 / 1.56 s.
  - 2-D clusterless, 3 runs: steady predict 1.31 / 1.50 s in the first run, then 1.15 / 1.15 and 1.15 / 1.17 s on repetition, so the first reading was noise. Fit 0.43–0.45 / 0.43–0.48 s.
  - First fit about 5x faster, as before.

### Tests

- The three changed test files: 58 passed.
- Full targeted selection (23 KDE test files) plus golden: 417 passed, 0 failed.
- `ruff check`, `ruff format --check` and `mypy`: clean.

### Not changed, as instructed

`batch_size=1` for many one-tile models, and the 32 MiB single-entry cache budget.

## Fix round 4

Built on `2db3cbf7`; powers of two for the pair padding left as committed. New commits (not pushed):
- `b1b5ea79` perf: derive KDE repair item indices on the device; bound the repair by the budget
- `fe730e8e` docs: CHANGELOG repair index memory and step-rounding wording

- **N-1, index arrays.** I took the device-side option; it added no compiles.
  - `_paired_log_space_kde_log_densities` now takes `block_first_item` (int32, `n_blocks + 1` entries: each block's first item, then the item count) and `block_first_tile` (int32, the first tile of each block's model), with a static `n_chunks`.
  - Each chunk computes its items as `index * chunk + arange(chunk)`, the block as `searchsorted(block_first_item, item, "right") - 1`, and the tile as the block's first tile plus the item's offset within the block.
  - Items past the last real one fall in block `n_blocks`, which the reductions drop.
  - Host storage is now 8 bytes per block (2 MiB for 262,144 blocks); per-item storage is none. The old index arrays would take 128 MiB in cases (a) and (b) and 2 GiB for 22 × 200k 1-D points (268M items × 8 bytes).
  - The CHANGELOG memory bullet states this.
  - Results: 12-chunk 40-electrode Local log likelihoods bitwise equal to round 3. Compile counts unchanged: 3 repair compiles in that decode, 7 in the EM-like sequence. `density_check`, `density_edges` and `flagged_subsets` match round 3.
  - Workspace unchanged (MiB): case (a) 203.5, case (b) 141.9, 179-unit 67.8 (2-D) and 45.9 (1-D); 22 × 200k 1-D points 178.5.
- **N-2, repair bound.** The workspace test now bounds the repair by `_KDE_BLOCK_KERNEL_BYTES + 4 × n_blocks × 16 × 4` (320 MiB in case (a), 288 MiB in case (b)) instead of the single-model pass. Mutated scratchpad copies (`run_mutations_r4.sh`):
  - reviewer's 4x loosening: 568 and 506 MiB, both cases fail;
  - my first, rejected sizing: 360 and 298 MiB, both cases fail;
  - shipped sizing: 203.5 and 141.9 MiB, both pass.
- **N-3, wording.** The `_repair_sizes` docstring and the CHANGELOG now say "fewer pairs than one step per chunk, plus one step".
- **P2 timing check** (warm minimum, CPU): main 21.1 ms, `edf0198c` 48.2–49.9 ms, fix 11.1–11.2 ms.
- **Tests:** the edited test files plus `test_clusterless_kde_padding.py` and golden gave 88 passed. ruff, format and mypy are clean.
