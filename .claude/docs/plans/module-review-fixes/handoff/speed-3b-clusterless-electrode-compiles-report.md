# Speed 3b: clusterless KDE marked kernels compile a few times per decode

Branch `perf/clusterless-electrode-compiles` off `origin/main` ccb6e343, worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a458c0a7f2c902b46`.
All numbers are CPU (Apple Silicon, 18 cores, shared and loaded: load average 5 to 13),
JAX 0.9.0, x64 off unless stated. Main was run from a detached worktree of origin/main
(`PYTHONPATH` override, verified by `non_local_detector.__file__`) with the same venv.

Commits (local, not pushed):
- `5ea5aedc` test: clusterless KDE marked kernels compile independent of electrode count
  (fails on main: [8, 34] per predict, 72/88 over 12 chunks)
- `f07e15bd` perf: reduce every clusterless KDE electrode in one compiled pass
- `10367cec` docs: changelog and reduction note for the batched clusterless KDE passes

## Confirmed cause

Logged the shapes and static arguments of every `_add_electrode_log_mark_intensities`
and `_add_electrode_local_terms` call on main (simulated 2-D, 40 electrodes, first
500-row chunk):

- Non-local: 8 calls, 7 distinct compile keys. Padded spike counts 16, 32, 64, 128, 1024,
  2048 (powers of two, which also set the static `block_size=min(block_size, n_padded)`),
  padded encoding counts 20, 32, 80, 160, 512, 1792, 3072 (four per octave), and feature
  counts 2 and 4 all varied. `indices_are_sorted` was constant (True).
- Local: 40 calls (electrodes with no spikes still call it), 34 distinct keys, from the
  same three sources.

So nearly every electrode compiled its own kernel, and each new chunk brought new spike
counts: 74 non-local and 94 Local marked-kernel compiles for 40 electrodes in 12 chunks.

The default path is `use_streaming=False, enc_tile_size=None` (the registry and detector
defaults), which is `_add_electrode_log_mark_intensities` / `_add_electrode_local_terms`.

## Design

One compiled pass per mode covers every electrode (`clusterless_kde.py`):

- **Encoding tiles** (`_encoding_tiles`, memoized per prediction in `SpikeTimeOrder`, keyed
  by the identities of every features, positions and weights array and `waveform_std`):
  each electrode's samples are cut into tiles of 256 rows with part a's `_sample_tiles` /
  `_bucketed_tiles` (last tile zero-weight padded; an electrode without samples has one
  tile). Marks are padded with zero features to the widest electrode; per-electrode
  bandwidths are padded with 1 and a feature mask. `compute_log_mark_kernel_gemm` gained a
  `feature_mask`: padded features add exactly 0 to every squared distance (0/1 squared),
  and the normalizer counts only real features. The Local mark kernel masks per feature
  with `where(keep, term, 0.0)`, also exact. Tile count padded to four sizes per octave.
  `first_tile` (int32, n_electrodes + 1) gives each electrode's tile range.
- **Spike blocks** (`_spike_blocks`): each electrode's spikes are cut into blocks of one
  shared size B; non-local pads the last block with the last spike (as main), Local with
  zeros; padding rows have row id `n_rows`, which the row sums drop. `first_block` gives
  each electrode's block range; the block count is padded to a power of four and padding
  blocks are never visited. A mark whose feature count differs from its electrode's
  encoding raises `ValidationError` (padding would otherwise score it silently).
- **Sizes** (`_nonlocal_sizes`, `_local_sizes`, `_group_sizes`, `_block_rows`): B is the
  largest of 16, 64, 256, ... (powers of four), or the cap, with spike padding at most
  25%, else 16; cap = `min(block_size, row_limit)`. `row_limit` comes from
  `_KDE_BLOCK_KERNEL_BYTES` (256 MiB) counting 4 floats per spike per place bin plus 2 per
  spike per GEMM sample (non-local, GEMM width 2,048), or 8 floats per spike per sample
  (Local). Groups of up to `_GROUP_BLOCKS = 8` blocks and 8 tiles (2,048 samples) are
  reduced together, folded as 8, 4, 2, 1 (`_fold_groups`), so electrodes with many spikes
  keep large GEMMs while padding stays under one block and one tile per electrode.
- **Non-local pass** `_add_log_mark_intensities`: `lax.scan` over electrodes. Per
  electrode: weighted log position kernels of its tiles into a factor buffer sized by the
  widest electrode (`widest_tiles` static), the per-bin peak, the support flag, then the
  scaled factors `exp(LPD + log_w - peak + shift)` (same expression order as
  `_position_scale_terms`). Then its block groups: scaled GEMM over its own tile groups,
  `_repair_flagged_in_groups` exact logsumexp for flagged spikes over its own tiles,
  `_log_joint_from_log_marginal` with its own mean rate, `logaddexp` with each spike's
  background, and `deterministic_row_accumulate`. The scaled-sum shift and window use the
  electrode's own sample count (padding rows have zero weight). Unsupported electrodes
  (no positive weight, no NaN) give the background alone, as `_score_spikes`.
- **Local pass** `_add_local_terms`: scan over electrodes; each block group's logsumexp
  over its electrode's tile groups, carried with a running maximum, position kernels over
  occupancy before marks are added (as `local_kde_log_ratio`). Expected counts are summed
  in electrode order by `_summed_expected_counts`.
- **Row sums**: new `deterministic_row_accumulate` (reductions.py): in-place sequential
  scatter on CPU, `deterministic_row_add` (segmented scan) elsewhere, so many blocks add
  into one running output paying only for their rows.
- **Isolation by construction**: the only link from a spike to encoding data is its
  block's electrode index, which selects the tile range, bandwidths, mask, shift, window,
  mean rate and weight total from per-electrode arrays; tiles are never shared between
  electrodes. Tested with an adversarial recording (below) and three mixing mutations.
- Removed: `_add_electrode_log_mark_intensities`, `_add_electrode_local_terms`. The opt-in
  `enc_tile_size` / `use_streaming` paths are unchanged.

## Compile counts (marked kernels, CPU, fresh caches)

Simulated 2-D arena, electrodes with 17 to 3,000 spikes (geometric), every fifth with 2
features instead of 4 (`bench.py compiles`, test file `test_clusterless_kde_electrode_compiles.py`).

| Case | main | branch |
| --- | --- | --- |
| One predict, 8 / 40 electrodes, non-local | 8 / 34 | 1 / 1 |
| One predict, 8 / 40 electrodes, Local | 8 / 34 | 1 / 1 |
| 12 chunks of 500 rows, 40 electrodes, non-local 2-D | 74 | 3 |
| same, Local 2-D | 94 | 3 |
| same, 8 electrodes, non-local / Local 2-D | 19 / 21 | 6 / 6 |
| 12 chunks, 40 electrodes, 1-D non-local / Local | 68 / 80 | 2 / 2 |
| 12 chunks, 8 electrodes, 1-D non-local / Local | 19 / 23 | 4 / 4 |
| Repeating the 12 chunks | 0 | 0 |

Across chunks the key varies only with B (powers of four) and the block-count bucket
(powers of four), plus `n_rows` for a ragged last chunk.

## CPU times (main and branch run alternately; machine shared, load 4 to 15)

First call (fresh process, includes all compiles):

| Case | main | branch |
| --- | --- | --- |
| 12 chunks x 500 rows, 40 electrodes, 2-D non-local | 15.5 s (83 programs) | 3.1 s (12) |
| same, 2-D Local | 9.1 s (113) | 3.7 s (27) |
| same, 1-D non-local / Local | 14.2 s / 6.6 s | 2.1 s / 2.0 s |
| NonLocalClusterlessDetector predict, 2,000 bins, 4 chunks, 2-D / 1-D | 12.4 s / 15.4 s | 7.1 s / 4.3 s |
| 16 tetrodes 4k-16k spikes, 4 chunks, 2-D non-local / Local | 6.4 s / 8.9 s | 3.5 s / 6.2 s |

Steady state (repeat calls):

| Case | main | branch |
| --- | --- | --- |
| Detector predict above, 2-D / 1-D | 0.16 s / 0.14-0.16 s | 0.15-0.16 s / 0.14 s |
| 16 tetrodes, non-local / Local | 3.0 s / 7.3 s | 2.5 s / 4.7 s |
| Whole 40-electrode predict, non-local 2-D / 1-D | 0.10 s / 0.043 s | 0.13 s / 0.055 s |
| Whole 40-electrode predict, Local 2-D / 1-D | 0.23 s / 0.105 s | 0.21 s / 0.088 s |
| 12 chunks x 500 rows, non-local 2-D / 1-D | 0.19 s / 0.13 s | 0.24 s / 0.17 s |
| 12 chunks x 500 rows, Local 2-D / 1-D | 0.39 s / 0.25 s | 0.33 s / 0.22 s |

The non-local pass on the small simulated recording (spikes per electrode 17 to 3,000)
is about 25-30% slower on repeat: XLA:CPU runs elementwise work inside loops on one
thread and pays a fixed cost per loop step, while main's per-electrode kernels had
single-trip loops that XLA removed. With more spikes per electrode (16 tetrodes) it is
faster than main; detector predicts are at parity.

Tuning notes (measured, not shipped): block sizes from powers of two instead of four cut
whole-decode time a little but doubled compiles across chunks; groups of 8 blocks
(binary 8/4/2/1) beat base-4 groups of up to 64 (0.25 s vs 0.9 s for the 12 chunks) and
binary groups of 16/64 by little while compiling faster; forming every electrode's
position factors at once (outside the loop) gave no measurable gain and was removed.

## Numerical differences against main (CPU, float32)

`bench.py likelihoods` (40 electrodes, 6,000 rows, whole and in 4 chunks):

| Output | max abs | max rel |
| --- | --- | --- |
| 1-D non-local log likelihood (6000 x 100) | 1.2e-4 | 1.08e-6 |
| 1-D Local (6000 x 1) | 3.1e-5 | 2.2e-7 |
| 2-D non-local (6000 x 484) | 1.2e-4 | 9.7e-7 |
| 2-D Local | 3.1e-5 | 2.3e-7 |

Values range down to -951, so 1.2e-4 is about 2 float32 ulp. Non-finite patterns equal.

`bench.py detectors` (12 electrodes, fit on 40 s, decode 2,000 bins at 100 Hz):

| Detector | state probabilities max abs (rel) | posterior max abs | argmax changes |
| --- | --- | --- | --- |
| NonLocalClusterlessDetector (Local state) 1-D | 5.1e-6 (2.9e-5) | 5.1e-6 | 0 |
| NonLocalClusterlessDetector 2-D | 2.4e-7 (5.7e-6) | 1.8e-7 | 0 |
| ClusterlessDecoder (no Local) 1-D | 3.6e-7 | 4.5e-6 | 0 |
| ClusterlessDecoder 2-D | 3.6e-7 | 1.8e-6 | 0 |

NaN (off-track) posterior patterns identical. `tests/test_golden_regression.py`: 4 passed,
unchanged data. Float64 (x64) parity is covered by the existing
`test_padded_kernels_match_the_per_electrode_formulation[float64]` cases (passed at
1e-10).

## Padding bounds

Worst case:
- Encoding rows: fewer than 256 zero-weight rows per electrode (its last tile); an electrode
  without samples is one tile. Tile count padded to four sizes per octave; padding tiles
  are never reduced.
- Decoding spikes: at most 25% of the chunk's spikes, or fewer than 16 rows per electrode
  when no block size meets 25% (many small electrodes next to large ones). Block count
  padded to a power of four; padding blocks are never reduced (memory only: B x (features
  + 2) numbers each).
- Features: an electrode with fewer features than the widest pays for the zero features in
  its mark kernel (not the GEMM).
- Main for reference: spikes padded to powers of two (at least 16, up to 2x per electrode),
  samples to four per octave (at least 16, up to 25%).

Simulated 40-electrode recording (`padding_stats.py`): encoding rows +26% (main +10%);
decoding spikes +5% whole, +15% in 12 chunks (main +44%, +50%); GEMM pair work +10% and
+14% (main +58%, +65%).

## Workspace (`memory_analysis().temp_size_in_bytes`, CPU, block_size=10,000)

Main's largest per-electrode kernel vs the batched pass (`memory.py`):

| Case | main | branch |
| --- | --- | --- |
| 40 electrodes x (2,000 spikes, 5,000 samples), 2-D 2,500 bins, 10,000 rows | 172.3 MiB | 178.7 MiB |
| 2 electrodes x (100,000 spikes, 200,000 samples), 2,500 bins, 50,000 rows | 5,876 MiB | 2,057 MiB (1,909 factors) |
| 30 x (20, 30) next to 2 x (50,000, 100,000), 1-D 300 bins | 451.4 MiB | 137.7 MiB |
| One 500-row chunk of the 40-electrode simulation (484 bins) | 28.0 MiB | 22.5 MiB |

New `tests/likelihoods/test_clusterless_kde_batched_workspace.py` (block_size 10^7 so the
budget binds): bound = widest electrode's factors + `_KDE_BLOCK_KERNEL_BYTES` (non-local),
`_KDE_BLOCK_KERNEL_BYTES` (Local).

| Test case | shipped | sized for a 4x budget (test must fail) |
| --- | --- | --- |
| non-local 2-D (factors 1,909 MiB) | 2,057 MiB, 4,760 rows | 2,455 MiB, 19,043 rows: fails |
| non-local 1-D (factors 1.2 MiB) | 80.3 MiB, 12,671 rows | 317.7 MiB, 50,686 rows: fails |
| Local | 225.2 MiB, 4,096 rows | 900.7 MiB, 16,384 rows: fails |

(4x check: `looser.py` raised the passes' `_KDE_BLOCK_KERNEL_BYTES` 4x while the tests kept
the real bound.)

## Commands run and results

- `uv sync`; `non_local_detector.__file__` in the worktree.
- New compile test on main: 4 failed, 1 passed (counts [8, 34], 72 and 88 chunks); on the
  branch: 5 passed.
- `pytest tests/likelihoods/test_clusterless_kde_batched_workspace.py
  tests/likelihoods/test_clusterless_kde_electrode_compiles.py
  tests/likelihoods/test_clusterless_kde_padding.py tests/test_golden_regression.py`:
  48 passed (the isolation test runs on CPU's sequential scatter and on the off-CPU
  segmented scan via the `reduction_path` fixture).
- Mixing mutations (next electrode's bandwidths; Local over the next electrode's tiles;
  one extra tile of the next electrode): each failed every isolation case of its mode
  (run before the `reduction_path` parametrization was added).
- `pytest tests/test_golden_regression.py`: 4 passed.
- Targeted KDE tests (test_clusterless_kde, _padding, _streaming, _position_tiling,
  _optimization, _optimization_parity, _mark_offsets, test_kde_density_compiles, new
  tests, test_clusterless_weights, test_marked_kde_blocks, test_clusterless_mark_background,
  test_local_kde_log_stability, test_kde_nonlocal_profiles, test_kde_empty_tiles,
  test_kde_streaming_tiles, test_kde_tail_density_ratios): 319 passed.
- test_row_slice_edge_cases, test_prepared_decode_grid, test_likelihood_cross_model,
  test_ground_truth_likelihoods, test_algorithm_contract, test_kde_gmm_equivalence,
  test_likelihood_edge_cases, models/test_no_spike_mark_reference,
  models/test_clusterless_population_validation, integration/test_chunk_boundary_edge_cases,
  integration/test_local_spatial_uncertainty, test_oracle_correctness: 570 passed.
- Final rerun on the committed code: first batch above plus
  test_deterministic_spike_reduction and golden: 446 passed; second batch: 570 passed.
- `uv run --no-sync ruff check src/ tests/`: all checks passed;
  `ruff format --check src/ tests/`: 353 files already formatted;
  `uv run --no-sync mypy`: no issues in 93 source files.

Scratch scripts: `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/`
(`bench.py`, `memory.py`, `padding_stats.py`, `firstcall.py`, `large.py`, `looser.py`,
`mutate.py`, `keys.py`, `cause.py`).

## Not verified / concerns

- GPU: not run. The pass loops over electrodes, block groups and tile groups with
  traced trip counts (`while` loops); on GPU each iteration launches its kernels, and an
  electrode with many small groups pays that per iteration. Real data (large chunks) should
  get large groups, but first-call and steady-state GPU times need the orchestrator's run.
- The non-local pass holds the widest electrode's full position factors (widest samples x
  bins), outside the 256 MiB budget, as main held two such arrays. For a 300,000-sample
  tetrode at 2,500 bins that is about 3 GB.
- CPU steady state: the non-local pass is 25-30% slower than main on the small simulated
  recording (whole and chunked); Local is faster, detector predicts are at parity and the
  16-tetrode recording is faster. Whether that counts as "noticeably worse" is the
  reviewer's call.
- The `enc_tile_size` / `use_streaming` paths still compile per electrode (74 compiles of
  `estimate_log_joint_mark_intensity` for 40 electrodes in 12 chunks, 860 to 890 programs
  in all, mostly eager ops in `block_estimate_log_joint_mark_intensity`'s Python loop).
  They cannot simply join the batched pass, which materializes an electrode's factors.
- `local_kde_log_ratio` (common/kernel_density.py) is no longer used by src; only
  `benchmarks/qualify_long_encoding.py` calls it. Left in place; remove it with a benchmark
  update as a follow-up.
- `_estimate_with_enc_chunking` (opt-in paths) and the batched pass now hold two copies of
  the scaled-GEMM / repair loop structure (shared helpers: `_scaled_gemm_*`,
  `_log_marginal_floor`, `_repair_flagged_in_groups`, `_log_joint_from_log_marginal`).
- The "Position-Bin Likelihood" and "Local Likelihood" progress bars now cover only the
  host-side spike selection; the reduction runs after them in one call.
- The 40-electrode 2-D workspace is 3.7% above main (178.7 vs 172.3 MiB), within the
  budget.

## Fix round 1

Review: `.claude/docs/plans/module-review-fixes/handoff/speed-3b-review.md` (5 Important,
7 Minor). New commits, on top of `10367cec`:

- `f84ac13b` refactor: share the scaled-GEMM and exact-repair steps of the KDE reductions (I-4)
- `a00fafc7` perf: bound tile-group buffers and GEMM pair work of the batched KDE passes (I-2, I-3, M-1)
- `ee850986` test: run the KDE electrode isolation and parity checks on grouped blocks (I-1)
- `370f65db` refactor: remove local_kde_log_ratio; mask features in _log_kernel_matrix (I-5, M-3, M-7 docstrings)
- `4cb53c2d` test: pin the batched-pass helpers; drop two compile tests that check nothing now (M-5, M-6)
- `b0cc771a` docs: update the batched clusterless KDE changelog after review (M-1, M-4, M-7)

### I-1: grouped blocks in the value tests
`test_batched_electrodes_never_mix` is parametrized over `block_size` 16 (one block per
GEMM) and 128 (16-spike blocks, groups of up to 8). A spy on `_group_sizes` asserts
`block_rows == 16` and `group_blocks > 1` exactly in the 128 case. New
`test_grouped_blocks_match_the_per_electrode_formulation` runs the mixed-dimension parity
recording at `block_size=128` (asserts a group > 1). Mutation check: making `_fold_groups`
advance by `n_groups` instead of `n_groups * size` fails all 4 sequential isolation cases
(`mutate_fold.sh`).

### I-2: tile-group buffers counted
`_nonlocal_sizes` now counts a group of tiles as `_NONLOCAL_TILE_BUFFERS = 3` floats per
sample per bin, capped at half the budget (one tile at least), and gives the GEMM rows the
rest (16 rows at least). Workspace test gains a 40,000-bin case.

| Case | workspace | factors | beyond factors |
| --- | --- | --- | --- |
| 40,000 bins, 2 x (20,000 spikes, 5,000 samples) | 930.7 MiB (1 tile/group, 226 rows) | 781.2 | 149.5 |
| same, groups of 8 tiles forced (uncapped) | 1,485.0 MiB | 781.2 | 703.8: **test fails** |
| 60,000 bins, same electrodes | 1,332.4 MiB (87 rows) | 1,171.9 | 160.5 |
| main, 40,000 / 60,000 bins | 8,057.6 / 12,047.1 MiB | | |

4x-looser budget check (`looser.py`): all four workspace cases fail (2-D 2,423 MiB, 1-D
410 MiB, 40k bins 1,216 MiB, Local 901 MiB); at the shipped budget all pass (2,028 /
128 / 931 / 225 MiB). The 1-D case's spike count was changed to 2^18 per electrode so
its blocks stay budget-bound at 4x (with 50,000 spikes the 4x run was capped by the spike
count and passed).

### I-3: pair work bounded
`_block_rows` now applies the 25% rule to (spike, tile) pairs: padded spikes weighted by
their electrode's tile count. Worst case and others (`pairwork2.py`; real = spikes x real
samples, padded = block-padded spikes x tile-padded samples, 2,500 bins):

| Case | before | after | main |
| --- | --- | --- | --- |
| 1 x (100k spikes, 1k samples) + 24 x (1 spike, 300k samples) | x68.2 (block 1,024) | x2.03 (block 16) | x2.13 |
| 22 x (3k spikes, 200k samples) | x1.02 | x1.22 (block 3,671) | x1.57 |
| 11 x (5k, 50k) + 11 x (40, 250k) | x1.97 | x1.23 (block 256) | x1.87 |
| Simulated 40 electrodes, whole / 12 chunks | x1.10 / x1.14 | x1.18 / x1.22 | x1.58 / x1.65 |

Stated bound (CHANGELOG): over tile-padded samples, at most 1.25x the real work, or the
real work plus fewer than 16 spikes per electrode against its samples when no block size
of at least 16 meets 25%.

### M-1: compile counts
To keep chunk-to-chunk variation down, a prediction now reuses a block size it has already
compiled when that size meets the bound (memoized on `SpikeTimeOrder`). The chunk test now
shares one `SpikeTimeOrder` across its chunks, as a detector does, and its bound is 6 with
a comment (measured 4). Counts with the test procedure (`chunk_counts.py`, fresh caches,
shared preparation), main vs branch:

| 12 chunks x 500 rows | main non-local / Local | branch |
| --- | --- | --- |
| 2-D, 8 electrodes | 17 / 21 | 3 / 3 |
| 2-D, 40 electrodes | 72 / 88 | 4 / 4 |
| 1-D, 8 electrodes | 19 / 23 | 3 / 3 |
| 1-D, 40 electrodes | 68 / 80 | 2 / 2 |
| One predict, 8 / 40 electrodes | 8 / 34 | 1 / 1 |

Without a shared preparation (direct calls, `firstcall.py`) the 12 chunks compile 5.

### I-4: one implementation of the reduction steps
Chose "share the per-group steps". Module-level `_scaled_factor`, `_add_scaled_tile` (one
encoding tile's scaled GEMM over position tiles), `_add_exact_tile` (one tile of the exact
logsumexp), `_fold_position_tiles` / `_combine_tile_columns` (position tiles with the
overlapping last tile), `_linear_log_marginal`, `_exact_threshold` and `_repair_group_size`
are used by both `_estimate_with_enc_chunking` and `_add_log_mark_intensities`; only the
loop drivers differ (static tiles of one electrode vs traced tile ranges of many). The now
unused `_position_scale_terms` and `position_terms` option were deleted. Routing the
non-streaming `enc_tile_size` path through the batched pass was not chosen: that path's
public building blocks (`estimate_log_joint_mark_intensity`,
`block_estimate_log_joint_mark_intensity`) would keep their own driver anyway, and the
option's per-tile memory semantics would change.
Verification: opt-in paths (enc_tile_size 64; with 7-bin position tiles; streaming, 1-D
and 2-D) **bitwise identical to main**; default path bitwise identical to `10367cec`
(`run_policy.sh`).

### I-5, M-3
`local_kde_log_ratio` and its export deleted; the benchmark's Local step now calls the
Local pass (`local_log_intensity` helper in `benchmarks/qualify_long_encoding.py`); on
small inputs it matches a float64 oracle within 9.6e-7 abs (`bench_local_check.py`). The
full benchmark was not run (72,000 encoding x 108,001 tracking samples).
`_log_kernel_matrix` takes an optional mask; `_masked_log_mark_kernel` deleted; outputs
bitwise unchanged.

### Other Minor findings
- M-2 (CPU repeat slowdown): not worked on, per instructions. After the I-3 rule, the whole
  2-D non-local predict is at parity (0.106 vs 0.107 s); 1-D 0.051 vs 0.044 s; 12 chunks
  0.26 vs 0.19 s; Local faster everywhere; 16 tetrodes 3.1 vs 3.2-3.3 s (non-local), 5.9 vs
  8.5 s (Local); detector predicts 0.15-0.16 vs 0.17-0.18 s (2-D), 0.16 vs 0.15-0.16 s (1-D).
- M-4: stated in the CHANGELOG ("up to 4 times the chunk's spikes"); padding unchanged.
- M-5: both tests deleted. Checking the whole Local predict for the occupancy refit instead
  showed that the refit recompiles `_compiled_scaled_kde_log_density`, **on main as on the
  branch** (pre-existing; not fixed here, follow-up candidate).
- M-6: new `tests/likelihoods/test_batched_kde_helpers.py` (row accumulate, 1-D and 2-D,
  both reduction paths, id n_rows dropped; padded_block_count; masked kernels bitwise equal
  to unpadded for `compute_log_mark_kernel_gemm` and `_log_kernel_matrix`).
- M-7: `mean_rate` docstrings fixed; progress bars noted in the CHANGELOG.

### Numerics after the round (CPU, vs main)
Log likelihoods (40 electrodes, 1-D and 2-D, whole and in chunks): non-local max 1.2e-4 abs
/ 1.08e-6 rel, Local 3.1e-5 / 2.3e-7. Detector state probabilities: max 5.1e-6 abs
(NonLocal 1-D), no argmax change in states or posteriors. Golden regression: 4 passed,
golden/compat data untouched.

### Workspace vs main (CPU, `memory.py`)
40 x (2,000, 5,000) 2,500 bins: 172.3 -> 123.6 MiB; 2 x (100k, 200k): 5,876 -> 2,028 MiB;
skewed 1-D: 451.4 -> 218.4 MiB; one 500-row simulated chunk: 28.0 -> 22.5 MiB; 40k and 60k
bins above.

### Commands and results
- `run_policy.sh`: opt-in paths vs main and default vs 10367cec, all max_abs 0.
- `pytest test_clusterless_kde_batched_workspace.py test_clusterless_kde_electrode_compiles.py
  test_clusterless_kde_padding.py tests/test_golden_regression.py`: 59 passed (before the
  M-5 deletions); `-k "never_mix or grouped_blocks"`: 18 passed.
- `ws_checks.sh` (shipped numbers, 4x looser, uncapped tiles): as above.
- Covering tests (`fix_tests.sh`): KDE/clusterless batch incl. golden and new helper tests
  580 passed; second batch (row slices, prepared grid, cross-model, ground truth, contract, KDE-GMM, edge cases, No-Spike reference, population validation, chunk boundaries, Local spatial uncertainty, oracle) 570 passed.
- `ruff check src/ tests/ benchmarks/qualify_long_encoding.py`: all checks passed; `ruff format --check src/ tests/`: 354 files formatted; `mypy`: no issues in 93 files; `git diff origin/main -- tests/golden_data tests/compat_data`: empty.

### Concerns
- GPU not re-measured after this round. The I-3 rule picks larger blocks on balanced data
  and the I-2 cap shrinks groups of 8 tiles only above about 5,500 float32 bins, so real-data GPU behaviour should
  be similar, but it needs your rerun.
- The compile count over chunks still depends on the data mix (B and the padded block
  count); the test bound (6) leaves room over the measured 4.
- Pre-existing: an occupancy refit recompiles `_compiled_scaled_kde_log_density` (main too).
- `use_streaming` / `enc_tile_size` still compile per electrode (unchanged; shared steps
  now, so a later move of the non-streaming path onto the batched driver is mechanical).

## Fix round 2

New commits on top of `b0cc771a`:
- `74dc90aa` fix: choose the batched KDE block size from the chunk alone (N-1)
- `e794782c` refactor: share the support, background and repair glue of the KDE reductions (I-4 residual)
- `c06ce7f3` docs: describe the history-free block-size choice; say non-local for bitwise

### N-1: history-free block size
The per-prediction `used` list is gone. `_block_rows` now takes `expected` counts from
`_expected_chunk_spikes`: each electrode's spikes over the whole decode (memoized per
prediction), scaled to the chunk's share of the decode's rows and rounded up. The size the
25% pair-work rule gives for those expected counts is taken when it meets the chunk's own
bound; otherwise the chunk's own choice. Both inputs depend only on the chunk (its rows
and spikes) and on the whole decode, never on which chunks ran before, so a chunk's block
size and values are history-free. The pair-work bound is unchanged (the result is always
a size that meets it, or the 16-row fallback).

Why not the quarter-of-own-choice rule: the history-free rule costs no more compiles where
it matters. Compiles over 12 chunks x 500 rows, shared preparation, fresh caches
(`chunk_counts.py`):

| Case | main | round 1 (reuse) | round 2 (history-free) |
| --- | --- | --- | --- |
| 2-D, 40 electrodes, non-local / Local | 72 / 88 | 4 / 4 | 3 / 3 |
| 2-D, 8 electrodes | 17 / 21 | 3 / 3 | 5 / 5 |
| 1-D, 40 electrodes | 68 / 80 | 2 / 2 | 1 / 1 |
| 1-D, 8 electrodes | 19 / 23 | 3 / 3 | 3 / 3 |

The chunk test's bound (6, 40 electrodes) is unchanged and now sits 3 above the measured
value.

New test `test_a_sparse_chunk_does_not_change_the_next_chunks_block_size` (non-local and
Local, 40 electrodes): rows 3:6000 decoded alone, then rows 0:3 followed by rows 3:6000
on one shared `SpikeTimeOrder`. It asserts that the sparse chunk picks a smaller block
size, that the dense chunk picks the same size as alone, and that the dense chunk's output
is bitwise equal (`assert_array_equal`). It passes. Under round 1's reuse rule the dense
chunk took 16 rows after the sparse one (reviewer's `pin.py`).

### I-4 residual glue
`_supported_spike_terms` (the background-only branch unless a mark is NaN, plus
`logaddexp` with the background) and `_repaired_log_joint` (query floor, exact repair,
joint) are now shared by `_score_spikes` / `_estimate_with_enc_chunking` and the batched
pass; the batched pass's inline support test now calls `_encoding_supported`.

### Numerics (CPU)
- Opt-in non-local paths (`enc_tile_size` 64, plus 7-bin position tiles, streaming; 1-D
  and 2-D) vs main: bitwise equal.
- Default path (40 electrodes, 1-D and 2-D, whole and in 4 chunks) vs round 1: bitwise
  equal. Vs main: non-local 1.2e-4 abs / 1.08e-6 rel, Local 3.1e-5 / 2.3e-7.
- Detector state probabilities vs main: max 5.1e-6 abs, no argmax change.
- CHANGELOG: "the opt-in paths' non-local outputs are bitwise unchanged; the Local state
  ignores those options and runs the batched pass."

### Commands and results
- `round2_numerics.sh`: numbers above.
- `round2_tests.sh`: compile (incl. the new sparse/dense test), isolation and parity,
  workspace, helpers, clusterless KDE, streaming, position tiling, optimization and
  parity, marked blocks, tail ratios, streaming tiles, mark background, density compiles,
  row slices, chunk boundaries, golden: 521 passed. Workspace sensitivity: shipped budget
  passes, 4x budget fails all cases, uncapped tile groups fail at 40,000 bins.
- `ruff check src/ tests/ benchmarks/qualify_long_encoding.py`: all checks passed; `ruff format --check src/ tests/`: 354 files formatted; `mypy`: no issues in 93 files; golden/compat diff against origin/main: empty.

### Concerns
- A chunk whose spikes are far from its expected counts (a burst or a silence) takes its
  own size, so a decode with very uneven chunks can still compile a few block sizes (8
  electrodes: 5 over 12 chunks).
- GPU not re-measured after rounds 1 and 2.
- Pre-existing (main too): an occupancy refit recompiles `_compiled_scaled_kde_log_density`.

## Fix round 3

New commits on top of `c06ce7f3`:
- `08e3f79e` fix: let each chunk choose its own KDE block size (N-2)
- `dee46720` docs: changelog compile counts and times for per-chunk block sizes

### N-2: expected-count preference removed
`_block_rows` returns the chunk's own choice under the 25% pair-work rule: the largest
power-of-four size (or the cap) that meets the bound, else 16. `_expected_chunk_spikes`, the
`expected` parameters of `_nonlocal_sizes` / `_local_sizes` / `_group_sizes`, and the
`DecodeRows` import that only served it are deleted, so no cross-chunk block-size logic is
left. The rule is history-free by construction. The sparse-then-dense test still passes:
the dense chunk takes its own size and gives bitwise equal output after the sparse chunk.

### Compiles over 12 chunks x 500 rows (shared preparation, fresh caches, `chunk_counts.py`)

| Case | main | round 0/1 | round 2 | now |
| --- | --- | --- | --- | --- |
| 2-D, 40 electrodes, non-local / Local | 72 / 88 | 4 / 4 (round 1, reuse) | 3 / 3 | **6 / 6** |
| 2-D, 8 electrodes | 17 / 21 | 3 / 3 | 5 / 5 | 5 / 5 |
| 1-D, 40 electrodes | 68 / 80 | 2 / 2 | 1 / 1 | 2 / 2 |
| 1-D, 8 electrodes | 19 / 23 | 3 / 3 | 3 / 3 | 4 / 4 |

The own-choice rule with the I-3 pair weighting gives 6 for 40 electrodes in 2-D, against
about 4 at round 0 (spike-count rule) and round 1 (reuse). That is 2 above round 0, not
"well above"; main compiles 72 and 88. The chunk test's bound is now 8 (measured 6), with
the reason in a comment.

### 12-chunk repeat times (median of 5, two alternating runs per version; `chunk_repeat.sh`)

| Case | main | round 1 (b0cc771a) | now |
| --- | --- | --- | --- |
| 2-D non-local | 0.175 / 0.189 s | 0.211 / 0.219 s | 0.215 / 0.215 s |
| 2-D Local | 0.438 / 0.449 s | 0.345 / 0.355 s | 0.359 / 0.355 s |
| 1-D non-local | 0.117 / 0.130 s | 0.142 / 0.129 s | 0.161 / 0.135 s |
| 1-D Local | 0.247 / 0.261 s | 0.231 / 0.202 s | 0.258 / 0.207 s |

Now is at round 1's speed: round 2's 0.32-0.34 s non-local is gone. Non-local is still about
15-20% slower than main on these small chunks; Local is 20% faster in 2-D.

Other timings (CPU, this round): detector predict (2,000 bins, 4 chunks) first call 12.3 ->
7.7 s (2-D), 15.5 -> 4.5 s (1-D); repeat 0.16-0.17 vs 0.15-0.17 s (2-D), 0.14-0.15 vs 0.15 s
(1-D). 12-chunk first call 15.8 -> 5.2 s (non-local 2-D), 9.5 -> 5.5 s (Local). The
CHANGELOG has these numbers.

### Numerics
- Opt-in non-local paths vs main: bitwise equal.
- Default path (40 electrodes, whole and in 4 chunks, 1-D and 2-D) vs round 1: bitwise
  equal. Vs main: non-local 1.2e-4 abs / 1.08e-6 rel, Local 3.1e-5 / 2.3e-7.
- Detector state probabilities vs main: max 5.1e-6 abs, no argmax change.

### Commands and results
- `round3.sh`: the numerics above; `round2_tests.sh`: compile (incl. sparse-then-dense),
  isolation and parity, workspace, helpers and the other KDE-related files, golden: 521
  passed. Workspace checks: shipped budget passes, 4x budget fails, uncapped tile groups
  fail. `ruff check src/ tests/ benchmarks/qualify_long_encoding.py`: all checks passed;
  `ruff format --check src/ tests/`: 354 files formatted; `mypy`: no issues in 93 files;
  golden/compat diff against origin/main: empty.

### Concerns
- 12-chunk compiles for 40 electrodes (2-D) are 6, two more than round 0's 4.
- The non-local pass on small chunks is still 15-20% slower than main on CPU (M-2, not
  worked on).
- GPU not re-measured on 08e3f79e.
