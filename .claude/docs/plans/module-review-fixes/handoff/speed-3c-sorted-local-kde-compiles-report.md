# Speed 3c report: the sorted-spikes KDE Local likelihood compiles a few times, quickly

Branch `perf/sorted-local-kde-compiles` off origin/main `ccb6e343`, worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-afe0d9676f9468ef9`.
All measurements on CPU (macOS, JAX 0.9.0, x64 off unless stated), on a shared machine with load
averages 4 to 14 during the runs. Main was run from the detached checkout
`scratchpad/mainref` (ccb6e343) with `PYTHONPATH` pointing at its `src`; every script prints
`non_local_detector.__file__` and each output was checked. Scratch scripts and outputs:
`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/s3c/`.

## Commits

- `9393afdb` test: sorted KDE Local kernels compile independent of units and chunks
- `4e720c7d` perf: evaluate every sorted KDE Local unit in one tiled density pass
- `41d5d2cc` docs: changelog for the sorted KDE Local compiles

## Confirmed causes (main)

Measured with `confirm_main.py` and `compiles.py` (simulated place cells, spike counts spread
geometrically from 17 to 30,000, `block_size=300`, 60,000 bins).

**Compile time grows with the number of sample-count groups.** `_kde_leaf_groups` built 44
groups for 120 units (four padded sizes per octave over 11 octaves). Each group traces its own
`lax.map` with a `traced_block_kde` and, when the block has tail rows, a
`log_space_kde_log_density`. Same 120 units, same rows:

| units' spike counts | groups | XLA compile per call | trace per call |
| --- | --- | --- | --- |
| all 3,000 | 1 | 0.18 / 0.24 s | 0.05 / 0.11 s |
| 17 to 30,000 | 44 | 1.69 / 2.69 s | 1.03 / 0.39 s |

**Compile count: the static and shape keys change between row chunks.** Each call's
`(points shape, tail_rows shape)`:
- 120 units, 1-D, one call: `((34944, 1), (10240,))` then `((25055, 1), (5120,))`: the ragged last
  count block and a different padded tail size, 2 compiles.
- 180 units, 2-D: `((23296, 2), (768,))`, `((23296, 2), (512,))`, `((13407, 2), None)`: two full
  blocks with different padded tail sizes, then a ragged block without tails, 3 compiles.
- 40 units, 2-D, 13 detector-like chunks (12 × 500 rows, 1 × 200): 7 compiles, one per distinct
  padded tail count (and None).
So both suspected keys are real: `tail_rows` None or not, its `padded_index` size, and the ragged
last block's row count.

## Design

- `sorted_spikes_kde.predict_sorted_spikes_kde_log_likelihood(is_local=True)`: for each
  spike-count block (`concatenate_row_blocks`, unchanged), the block's rows are padded on the host
  to `min(_count_block_rows(n_units), padded_sample_count(n_rows))` (full blocks unpadded, a
  shorter one to four sizes per octave, edge-repeated, zero counts). Then:
  1. `kde_log_density_rows(marginal_models, points, log_floor=...)`, the host-array form of #270's
     `kde_log_densities` (which now delegates to it), gives every unit's true log density at the
     rows in one tiled scaled pass plus the flagged-point log-space repair.
  2. `_local_kde_log_likelihood(log_marginals, log_occupancy, counts, mean_rates, durations)`, a
     small jit: rates via `_kde_rates` (`clip(exp(log_density_intensity(...)), RATE_EPS_HZ)`, now
     shared with the place fields at fit), then `poisson_row_log_likelihood` (the existing
     neuron-order scan used by No-Spike), so there is one implementation of that reduction.
  3. The padded rows are dropped.
- **Rate-floor skip (`log_floor`).** On 2-D data, the tiled pass scales by the kernel peak, so it
  flags every (unit, row) pair more than ~12 sigma from all of the unit's spikes: 60% of pairs in the
  180-unit 2-D case, and the repair took 4.45 of 5.74 s per 15,360-row block. For the Local
  likelihood, such a density only matters if its rate could exceed the floor `RATE_EPS_HZ`.
  `_tiled_scaled_kde_log_densities` takes an optional `log_floor` `(n_models, n_points)` and leaves
  a flagged point unflagged when an upper bound on its true log density is below the floor. The
  bound: a flagged scaled sum `S < lost`; each sample's term that flushed lost `< tiny`; rounding
  at most halves the sum and doubles its normalizer (valid below ~4M tiles per model); so the true
  density `< exp(scale) (4 lost + n tiny) / relative_total`. The Local caller passes
  `log(RATE_EPS_HZ / 2) - log(mean_rate) + log_occupancy` (`+inf` for silent units and padding
  rows), so a skipped point's rate is below half the floor whether repaired or not, and both clip
  to `RATE_EPS_HZ`. NaN floors (NaN occupancy) leave points flagged. Checked bitwise: with and
  without the floor, the 180-unit 2-D Local log likelihoods are `array_equal` (12.8 s vs 25.6 s;
  2.55M vs 7.17M repaired tile-block items), and the 40-unit 1-D case too (no repairs either way).
- Deleted: `_kde_leaf_groups`, `_LeafGroup`, the grouped kernel with its probability-input
  contract, the per-chunk `tail_rows`/`padded_index` path and the `occupancy = exp(log_occupancy)`
  linear branch. `traced_block_kde`, `log_space_kde_log_density` and `padded_index` remain: they
  still serve `block_kde`, `kde_log_density`'s repair and `_repair_in_log_space`.
- `kernel_density.py` edits are local: `kde_log_densities` body moved into `kde_log_density_rows`
  (+ `log_floor` passthrough), and 8 lines plus a docstring paragraph in
  `_tiled_scaled_kde_log_densities` (new keyword `log_floor=None` after `bracketing_keys`;
  existing positional callers unchanged). `_tiled_kde_log_densities` passes it through. No edits
  near `_log_kernel_matrix` or `local_kde_log_ratio` (#276's areas).

## Compile counts and times

`compiles.py`: 180 units (17 to 30,000 spikes), 60,000 bins decoded in 4 `row_slice` chunks
(14,999-15,000 rows, so one spike-count block each), fresh process. Per kernel: count, then trace +
lowering + XLA seconds.

| case | main `_local_kde_log_likelihood` | branch density pass + Poisson | branch log-space repair |
| --- | --- | --- | --- |
| 1-D, `block_size=300` | 3, 8.94 s | 1 + 1, 0.24 s | none |
| 2-D, `block_size=300` | 3, 10.65 s | 1 + 1, 0.23 s | 2, 2.29 s |
| 2-D, `block_size=10_000` | 3, 14.17 s | 1 + 1, 0.30 s | 2, 2.10 s |

(The 4 chunks pad to the same 15,360 rows, hence one compile each.) First/repeat predict times in
those runs: 1-D 23.7/15.1 s main vs 7.6/7.6 s branch; 2-D 300: 56.1/43.1 vs 20.4/17.6 s; 2-D 10,000:
147.8/116.0 vs 21.1/19.1 s.

Chunk test (40 units, 2-D, 13 chunks with and without tail rows, ragged last chunk): main 7
compiles of the Local kernel; branch 2 density-pass + 2 Poisson compiles (one per row size) and 5
repair compiles (power-of-two flagged-set sizes). Unit-count test: 8 and 40 units give the same
count (3) on the branch.

## Numerical differences

`num.py`: 40 units (17 to 10,000 spikes), 30,000 bins, `block_size=10_000`; Local LL from a
direct predict; state probabilities from `NonLocalSortedSpikesDetector` (`n_chunks=3`).

| case | LL branch vs main (f32) | probs branch vs main (f32) | LL err vs f64, branch / main | probs err vs f64, branch / main |
| --- | --- | --- | --- | --- |
| 1-D tail | 5.4e-5 | 4.9e-5 | 7.5e-5 / 4.2e-5 | 3.4e-5 / 3.3e-5 |
| 1-D no tail | 6.8e-5 | 2.3e-5 | 9.1e-5 / 6.0e-5 | 4.2e-5 / 5.2e-5 |
| 2-D tail | 9.3e-5 | 2.7e-5 | 1.1e-4 / 6.1e-5 | 3.4e-5 / 4.4e-5 |
| 2-D no tail | 1.1e-4 | 4.1e-5 | 6.3e-5 / 1.0e-4 | 4.1e-5 / 5.3e-5 |

Max absolute differences; LL values reach |21|. Relative differences are large only where the LL
is near 0. Under `JAX_ENABLE_X64=1` branch and main agree within 1.5e-13 (LL) and the state
probabilities are identical (max abs 0). No argmax-state flips (vs f64 or between branch and main).
NaN patterns identical: 303 NaN rows from NaN positions; all rows NaN with a NaN occupancy sample
and with a NaN weight in one unit (both on main and branch). Golden regression passes unchanged.
The float32 LL error is up to ~1.8× main's in three cases (the exp/log round trip of the rates)
and smaller in the fourth; it is float32 rounding of the same quantity.

## CPU steady-state times

`bench.py` via `bench_ab.sh` (main, branch, main, branch; each process fits, makes one warm-up
predict, then 5 timed whole-recording Local predicts of 60,000 bins; median reported).
`block_size=300` (the real-data setting). Load averages at the run starts ranged 8.9 to 16.8.

| case | main medians | branch medians | main first call | branch first call |
| --- | --- | --- | --- | --- |
| 180 units, 17-30,000 spikes, 1-D | 15.46, 15.40 s | 7.47, 7.63 s | 21.5, 22.1 s | 7.50, 7.49 s |
| 5 units, 80,000-120,000 spikes, 1-D | 10.90, 10.62 s | 4.23, 4.19 s | 11.4, 10.6 s | 4.37, 4.24 s |
| 180 units, 2-D (tails) | 39.64, 41.37 s | 17.44, 17.54 s | 46.3, 47.0 s | 18.6, 21.2 s |

`block_size=10_000` (detector default): I started the alternation for 180 units 1-D, but main's
process reached 13 GB RSS and was still in its first runs after 14 minutes on the loaded machine,
so I stopped it. Single runs from `compiles.py` (2-D, 4 chunks): repeat 116.0 s main vs 19.1 s
branch.

## Workspace

`memory.py` (a real predict, every distinct call lowered), 180 units, 2-D, `memory_analysis`
temp bytes:

| `block_size` | main Local kernel | branch density pass | branch repair | branch Poisson |
| --- | --- | --- | --- | --- |
| 300 | 377 / 376 / 361 MiB | 51.7 / 48.1 MiB | 65.0 / 56.1 / 50.5 MiB | 32.0 / 19.7 MiB |
| 10,000 | 74,126 / 67,340 / 54,607 MiB | 209.8 / 208.9 MiB | 141.9 / 133.9 / 129.9 MiB | 32.0 / 19.7 MiB |

(per call: full blocks of 23,296 rows, then the ragged/padded block). Branch arguments and
outputs per call are about 27 MiB and 20 MiB (density pass), 32 MiB (Poisson). Large place grid:
a 1 cm grid (10,404 bins) gives exactly the same numbers on both, for every
kernel (main 377.3 / 376.0 / 360.9 MiB; branch 51.7 / 48.1, 65.0 / 56.1 / 50.5, 32.0 / 19.7 MiB). The Local pass never reads the place grid.

Workspace test `test_local_workspace_stays_within_the_kernel_budget[1|2]` (180 KDE models of 14 to
42,000 samples, `block_size=10_000`, a full count block plus 100 rows, sizes captured from a real
predict): density pass ≤ `_KDE_BLOCK_KERNEL_BYTES` (measured 246.2 MiB in 1-D, 210.8 MiB in 2-D; the padded rest 25 MiB), Poisson ≤
`COUNT_BLOCK_BYTES`. Mutations, each fails both parametrizations: 4× count-block rows (409 / 272
MiB > 256 MiB), 4× row padding (same), 4× looser `_tiled_kde_rows` rows (393 / 355 MiB).

## Padding bounds

- Rows: full spike-count blocks unpadded; a shorter block padded by ≤ 25% (edge-repeated, zero
  counts, `+inf` floor so never repaired, dropped).
- Samples: < 256 zero-weight samples per unit (a unit with < 256 samples evaluated at 256; main
  padded to ≥ 16); tile total padded ≤ 25% plus < 1 tile per step.
- Worst case work: ≤ 1.25 × 1.25 × rows × Σ(unit tiled samples) + < 1 tile per step. Relative to
  real work this is unbounded only for units with very few samples (1 sample → 256), the same
  per-tile padding #270 accepted at fit.
- Simulated (`padding.py`, rows × samples vs real): 180 units 17 to 30,000 spikes: 1.157 full
  block, 1.237 padded ragged block, main 1.095 (main excluding its extra log-space work at tail
  rows); 5 units 80,000 to 120,000 spikes: 1.059 / 1.157, main 1.059.
- Repair: as `kde_log_densities` (blocks of 16 of a unit's flagged rows; blocks and items to
  powers of two, ≤ 2×).

## Commands and results

- `uv run --no-sync pytest tests/likelihoods/test_sorted_kde_local_compiles.py`: 5 passed on the
  branch; on main (worktree tests, `PYTHONPATH` main src) 4 failed, 1 passed: the chunk, isolation
  and both workspace tests fail (`Counter({'jit(_local_kde_log_likelihood)': 7})`; no tiled pass called), the unit-count
  test passes (main also compiles once per key; its problem is compile time).
- Targeted: `test_local_poisson_accumulation.py test_sorted_spikes_kde.py
  test_kde_tail_density_ratios.py test_kde_density_compiles.py test_kde_density_preparation.py
  test_sorted_kde_local_compiles.py test_row_slice_edge_cases.py test_likelihood_cross_model.py
  tests/integration/test_chunk_boundary_edge_cases.py tests/test_golden_regression.py
  test_kde_common.py tests/test_warning_categories.py`: 500 passed (67 s), golden regression
  included and unchanged. An earlier run of the same list without warning categories: 477 passed.
- `uv run --no-sync ruff check src/ tests/`: all checks passed. `ruff format --check src/ tests/`:
  all formatted. `uv run --no-sync mypy`: no issues in 93 source files.
- Isolation test detail: full predict vs sum of single-unit predicts, max abs 1.9e-6 (rel 3.8e-6),
  while reversing the mean rates changes the LL by 30.6 and rotating the densities by 160.3. It
  runs with the default `block_size=10_000`, count blocks of 14,976 rows (two point blocks of
  10,000), 24 tiles in two steps of 12, a padded ragged block (10,240 rows), and the repair.

## Changed and deleted tests

- `test_local_poisson_accumulation.py`: `test_compiled_local_kde_graph_does_not_grow_with_rows` and
  `test_compiled_local_kde_accepts_vector_positions` deleted (they tested the removed kernel's row
  blocking and its position input; the new kernel takes densities and has no row blocking).
  `test_compiled_local_kde_preserves_each_model_and_addition_order` now feeds the new kernel true
  log densities and checks it against a per-unit log-ratio loop (same tolerance), and asserts the
  missing row is NaN. `test_large_local_kde_request_uses_bounded_compiled_blocks` records rows from
  the kernel's second argument.

## Could not verify / concerns

- GPU: not run. The pass copies each block's `(n_units, n_rows)` values and flags to the host and
  uploads the floor (and in 1-D the bracketing keys) and the log densities back: about 16 MiB per
  array per block (≈ 80 MiB of PCIe traffic per 23,040-row block at 182 units). Main had no such
  round trip. The orchestrator's GPU run will show whether it matters.
- 2-D with deep occupancy tails still runs #270's log-space repair, whose kernel compiles once per
  power-of-two flagged-set size and takes ~1 s of XLA per compile on this CPU (2 to 5 compiles per
  decode here). It is the largest remaining Local compile cost in 2-D; 1-D (bracketing-key scale)
  had no repairs at all in these cases. Coarser repair buckets would be a #270-level change.
- The 1-D density pass at a full count block of 180 units needs 246.2 MiB of the 256 MiB
  budget (2-D 210.8 MiB): the per-point scale and its `(n_units, n_rows)` temporaries add to
  #270's tile buffers. Within budget, but the workspace test has only 4% margin in 1-D; a JAX
  fusion change could trip it.
- The rate-floor bound assumes fewer than ~4 million tiles (1e9 samples) per unit.
- Main at `block_size=10_000` reports 54-74 GB `memory_analysis` temp on CPU (yet ran); I did not
  check what GPU would allocate there.

## Fix round 1

Base `41d5d2cc`; review at `.claude/docs/plans/module-review-fixes/handoff/speed-3c-review.md`.
Commits: `f6f9b996`, `0303f396`, `c49f973e`, `a8ae769b`, `9338334a`, `b94f6866`. CPU, loads 4 to 15.
Round-1 Local log likelihoods and state probabilities are bit-identical to round 0 on all `num.py`
cases (`num_branch_f1.npz` vs `num_branch.npz`, max abs 0), so the round-0 comparisons with main
and float64 still hold.

### I1: block sizing counts every (n_units, n_rows) array, at any dtype (`c49f973e`)

- What it counts: `slope.py` lowers the density pass at 8,192 and 16,384 points with fixed tile
  sizing; the slope gives the whole-call arrays per (unit, row) in itemsize units. Float32 1-D:
  2.68 temp + 3.01 args (keys 2, floor matrix 1) + 1.25 out; 2-D: 0.68 + 1.01 + 1.25. Float64
  1-D: 2.84 + 3.01 + 1.12. The tile buffers are a constant ~200 MiB (intercept). Poisson: 2.00
  temp. With the floor now two vectors (`0303f396`), 1-D holds about six such arrays, 2-D about
  three; the Poisson terms four (two temporaries, log densities, counts).
- Rule (`sorted_spikes_kde._LOCAL_ARRAY_BYTES = _KDE_BLOCK_KERNEL_BYTES // 64`, 4 MiB):
  each (n_units, n_rows) array ≤ 4 MiB in the default float dtype, within the spike-count block;
  rounded down to whole point blocks of the tiled pass (new `tiled_kde_point_rows`), so a full
  block is never padded by the pass. 180 units: 5,700 rows (`block_size=300`) or 4,681 rows
  (`block_size=10_000`) in float32, half that under x64. `concatenate_row_blocks` gained
  `block_rows`.
- Shorter blocks (`_padded_block_rows`): up to one point block, four sizes per octave; above it,
  four numbers of point blocks per octave. ≤ 25% plus < 1 point block. While checking this I found
  that the round-0 padding bound left out the tiled pass's own padding of points to whole point
  blocks (`_tiled_model_reduce`): e.g. 5,761 rows in point blocks of 4,681 would have been
  evaluated at 9,362. The alignment removes it for full blocks; the CHANGELOG bound now includes
  it.
- Workspace test, now `[n_dims] × [x64]`: each array ≤ budget/64; density pass temp + args +
  outputs ≤ `_KDE_BLOCK_KERNEL_BYTES`; Poisson temp + args + outputs ≤ 5 arrays. Measured (180
  units, 14 to 42,000 samples, `block_size=10_000`, full block): density pass 217.0 MiB (1-D f32),
  212.6 (2-D f32), 229.2 (1-D f64), 228.8 (2-D f64), so 10 to 17% under the budget with arguments
  and outputs counted; Poisson 11.3 MiB against a 20 MiB bound. Also passes with
  `JAX_ENABLE_X64=1` in the environment (the reviewer's command): 4 passed.
- 4x mutations, each fails all four cases: `_LOCAL_ARRAY_BYTES` ×4 (`(180·20480)·4 ≤ 4194304`),
  `n_padded` ×4. (`_tiled_kde_rows` rows ×4 fails 1 of 4: that is #270's sizing, whose own test
  covers it.)

### I2: tests of the floor (`9338334a`)

- `test_log_floor_unflags_only_points_whose_density_is_below_it`: 2-D models of 1, 3 and 20
  samples, points 10 to 15 bandwidths away, so flagged points' true densities sit within the
  bound's factor of four; floors = true log density (single-model `kde_log_density`) + U(−3, 3).
  Asserts every unflagged point had a positive margin, some points are unflagged, and NaN or
  `-inf` floors leave the flags unchanged. A bound 400x too low (`0.01·lost`) fails it; with the
  first, looser case (floors −5 to +80, points anywhere) a 1e-30 bound did not fail, which is why
  the points sit near the threshold. 1-D (nearest-key scale) did not flag any point even with
  weights down to 1e-37, so the test is 2-D.
- `test_log_floor_skips_repairs_without_changing_the_local_likelihood`: the 40-unit 2-D recording
  with deep tails; predict with and without the floor (monkeypatching `kde_log_density_rows`) is
  `array_equal`, and `0 < repaired items with floor < without`.
- `test_log_floor_leaves_every_local_rate_bit_identical`: the `_kde_rates` of floored and fully
  repaired densities, all units × all rows, `array_equal`; the clip is active at > 1% of pairs.
  Mutations: floor sign flipped → 1,390 mismatches; the clip lowered 1000x with the floor unchanged
  → 1 mismatch (fails). A floor 200x or 1e8x too high does not fail any test: the bound sits
  ~e^18 or more above the true density wherever terms have flushed (scaled values at shell points
  are exact, so skipping them changes nothing), so a floor error under that slack cannot change a
  rate. Stated here because it means the reviewer's "floor from a smaller mean rate" scenario is
  harmless unless the error exceeds that slack.

### I3: per-block host work (`f6f9b996`, `0303f396`, `a8ae769b`)

Measured with `host_block.py` (182 units of 17 to 30,000 samples, the device pass replaced by
zeros so only host work, uploads and copies are timed; median of 5; trajectory-ordered and random
points):

| change | 1-D 23,040 rows traj / random | 1-D 4,681 rows | 2-D 23,040 | 2-D 4,681 |
| --- | --- | --- | --- | --- |
| round 0 (matrix floor) | 71.5 / 206.2 ms | (5,760: 31.8 / 66.1) | 12.5 | (5,760: 8.9) |
| + search sorted points (`f6f9b996`) | 74.6 / 78.9 | | 14.3 | |
| + floor as two vectors (`0303f396`) | 75.8 / 80.1 | 27.2 / 28.7 | 8.5 | 7.3 |
| + tiles and keys once per prediction | 60.2 / 65.3 | 16.8 / 18.8 | 4.7 | 4.3 |
| + one search per key when fewer keys than points (`a8ae769b`) | 38.6 / 41.6 | 15.6 / 16.9 | 4.7 | 4.3 |

Options I measured and rejected: the per-key count alone at small blocks was slower (18.4 ms at
4,681 rows), hence the per-model choice. Building the floor on the device removed 2.5 ms and a
16 MiB float32 upload (33 MiB float64 host matrix) per 23k-row block; it also fixes M3.

Bytes per block now (182 units, float32, 4,681 rows): uploads: points 19 KB, 1-D bracketing keys
2 × 3.4 MB, floor terms 19 KB, log densities 3.4 MB, counts 3.4 MB (int32); downloads: values
3.4 MB, flags 0.85 MB; tiles 0 (once per prediction, ~7 MB). ≈ 17.9 MB per block in 1-D (3.8 KB
per row), 11.1 MB in 2-D (2.4 KB per row); round 0 was ≈ 112 MB per 23,040-row block in 1-D
(4.9 KB per row). Per 709k-bin decode at 182 units: ≈ 152 blocks; 1-D host time ≈ 2.4 s
(trajectory points), round 0 ≈ 2.2 s (trajectory) to 6.4 s (random). The smaller blocks of I1 cost
back most of what the host fixes saved for ordered points; the GPU repeat decode still needs the
orchestrator's comparison.

### M1–M7

- M1 (`0303f396`): the bound is `4·lost + 2·n·tiny`; the docstring derives it and states the tile
  count (≈10M tiles, 2.6e9 samples per model) it holds for.
- M2 (`9338334a`): `test_local_kernel_graphs_do_not_grow_with_unit_count` lowers the Local kernels
  captured from 8- and 40-unit predicts and compares `stablehlo` op counts. Branch: equal. Main:
  `{'_local_kde_log_likelihood': 3443}` vs `12812`, fails.
- M3 (`0303f396`): the floor is added on the device; `inf + -inf` is NaN there without a NumPy
  warning, and NaN keeps the point flagged.
- M4 (`0303f396`): `_RATE_FLOOR_HZ` is the clip in `_kde_rates` and the source of
  `_unit_log_density_floor` (`log(_RATE_FLOOR_HZ / 2) - log(mean_rate)`), with the factor 2
  documented as the rounding margin.
- M5: relative differences over rows with |LL| > 1 (`rel.py`):

  | case | rows | branch vs main | f32 vs f64, branch / main | max abs / LL range |
  | --- | --- | --- | --- | --- |
  | 1-D tail | 20,053 | 2.0e-5 | 1.8e-5 / 1.3e-5 | 2.4e-6 |
  | 1-D no tail | 21,269 | 2.2e-5 | 2.0e-5 / 2.5e-5 | 3.4e-6 |
  | 2-D tail | 21,736 | 5.1e-5 | 6.2e-5 / 3.4e-5 | 3.9e-6 |
  | 2-D no tail | 18,476 | 4.4e-5 | 2.7e-5 / 2.7e-5 | 4.5e-6 |

- M6 (`0303f396`): `kde_log_densities` returns each model's array in its own dtype
  (`_kde_log_density_list`); only `kde_log_density_rows` stacks.
- M7 (`9338334a`): the accumulation test is renamed
  `test_compiled_local_kde_matches_probability_space_rates_away_from_tails` and its reference is
  `mean_rate * model.predict(points) / exp(log_occupancy)` (EPS at zero occupancy, NaN where
  either is NaN), unchanged tolerance; a rate formula with `0.9 * log_occupancy` fails it.

### Steady state and compiles after round 1

Alternating, median of 5, `block_size=300`, 60,000 bins: 180 units 1-D main 13.82 / 14.30 s,
branch 6.37 / 6.35 s; 5 units 1-D main 10.89 / 10.97 s, branch 4.33 / 4.43 s; 180 units 2-D
main 40.19 s, branch 15.83 s (one round). Compiles, 180 units, 4 chunks: 1-D 2 + 2, 0.46 s (main
3, 8.94 s); 2-D 2 + 2, 0.41 s, plus 6 repair compiles, 5.19 s (main 3, 10.65 s).

### Commands

- Targeted list (as before, plus the new tests): 507 passed. `JAX_ENABLE_X64=1 ... -k workspace`:
  4 passed. New tests against main: the graph-size test fails as shown.
- `ruff check src/ tests/`, `ruff format --check src/ tests/`: clean. `mypy` (strict): no issues.

### Remaining concerns

- In 2-D with deep tails, the smaller blocks give the log-space repair more distinct flagged-set
  sizes: 6 compiles (5.2 s CPU) where round 0 had 2 (2.3 s) on the 180-unit case. Still under
  main's 10.7 s, but it is now the largest Local compile cost in 2-D. Coarser repair buckets
  (#270) would cut it; 1-D has no repairs here.
- Host time per 709k-bin 1-D decode is about 2.4 s, about the same as round 0 for ordered points,
  because there are now ~5x more blocks. GPU repeat-decode time against main is still unmeasured.
- A floor error smaller than the bound's slack cannot be detected by tests, and cannot change a
  result either (I2).

## Fix round 2

Base `b94f6866`; review section "Re-review 1". Commits: `2f918bf7` (N1, N3, N4), `56afcd88` (N2),
`860b0549` (CHANGELOG). Local log likelihoods and state probabilities on all `num.py` cases are
bit-identical to round 1 (`num_branch_f2.npz` vs `num_branch_f1.npz`, max abs 0, NaN patterns
equal).

### N1 and N3: rows from the budget the tile buffers leave (`2f918bf7`)

- `tiled_kde_block` (replaces `tiled_kde_point_rows`) bisects for the largest point count whose
  tiled pass fits `_KDE_BLOCK_KERNEL_BYTES`, counting (`_tiled_pass_bytes`):
  - the tile buffers `_tiled_kde_rows` allocates at that count: `rows · (n_pass_tiles +
    batch · 256)` itemsizes (per-tile sums plus one step's kernel matrix);
  - the tile arguments, `n_pass_tiles · 256 · (n_dims + 1)` itemsizes plus int32 tile ids;
  - 7 (1-D) or 3 (2-D) `(n_models, n_points)` arrays;
  - 8 MiB slack for smaller temporaries.
  The constants come from `slope.py` measurements (block sizes 300, 2,000 and 10,000, float32 and
  float64). Tile temp intercept ≈ sums + kernel + 0.3 to 6 MiB (52.0 vs 52.7 MiB at bs 300 f32;
  196.5 vs 192 at bs 10,000). Per-(unit, row) slope 6.26 (1-D f32), 6.15 (1-D f64), 2.27 / 2.14
  (2-D).
- The Local caller also caps rows at the spike-count block and at five Poisson
  `(n_units, n_rows)` arrays per budget.
- N3: the count is split into `m = ceil(L / point_block)` equal blocks of `L // m` points,
  and the models are evaluated in blocks of that size (`kde_model_with_block_size`). That loses
  fewer than `m` rows (52 of 23,296 at 180 units, bs 300), and the pass pads none of a full
  block's rows. Ragged blocks are padded as in round 1 (≤ 25% plus < 1 point block).
- Block rows, 180 units of 14 to 42,000 samples (`block_rows.py`):

  | | bs 300 1-D | bs 300 2-D | bs 10,000 1-D | bs 10,000 2-D |
  | --- | --- | --- | --- | --- |
  | f32, round 1 | 5,700 | 5,700 | 4,681 | 4,681 |
  | f32, round 2 | 23,244 | 23,244 | 9,981 | 21,348 |
  | x64, round 2 | 13,156 | 23,244 | 4,158 | 7,760 |

- 2-D at bs 300, CPU (`run_f2.sh`: 180 units, 60,000 bins in 4 chunks, fresh process each):

  | | block rows | repair compiles / time | density + Poisson compiles / time | host per 709k-bin decode |
  | --- | --- | --- | --- | --- |
  | round 1 | 5,700 | 6 / 3.93 s | 2 + 2 / 0.33 s | 125 blocks × 4.4–4.6 ms ≈ 0.57 s |
  | round 2 | 23,244 | 2 / 1.46 s | 1 + 1 / 0.18 s | 31 blocks × 4.9–5.2 ms ≈ 0.16 s |

  1-D at bs 300: compiles 2 + 2 / 0.41 s → 1 + 1 / 0.21 s (no repairs). Host per decode:
  125 × 17.5–18.6 ms ≈ 2.3 s → 31 × 39.4–42.2 ms ≈ 1.3 s.
  The 4-chunk test decode has 15,000-row chunks, so one block per chunk. Round 1 split each
  chunk into 3 blocks, which is where its extra compiles came from.

### N4: workspace test over block size × dtype × dims (`2f918bf7`)

`test_local_workspace_stays_within_the_kernel_budget[n_dims-x64-block_size]`: 8 cases, 180 units,
two spike-count blocks plus 100 rows. It asserts:
- the density pass's and the Poisson terms' temp + arguments + outputs are each ≤ the budget;
- a full block is ≤ the spike-count block;
- at bs 300 in float32, the largest block is within 1/200 of the spike-count block.

Measured largest density-pass footprints (`ws_cases.sh`):

| | 1-D f32 | 2-D f32 | 1-D x64 | 2-D x64 |
| --- | --- | --- | --- | --- |
| bs 300 | 160.6 MiB | 100.6 | 232.4 | 197.2 |
| bs 10,000 | 235.4 | 227.7 | 233.5 | 236.6 |

Poisson at most 128.2 MiB (2-D x64 bs 300).

Mutations:
- `_PASS_POINT_ARRAYS*` / 4 fails 4 of 8 cases (`[1-False-10000]`, `[1-True-300]`,
  `[1-True-10000]`, `[2-True-10000]`).
- `4 * _count_block_rows` fails 3 of 8 (`[1-False-300]`, `[2-False-300]`, `[2-True-300]`).

Under `JAX_ENABLE_X64=1`: 8 passed. The isolation test now records the pass's own sizes: blocks
of 24,960 rows in three point blocks of 8,320, and a ragged 20,040 padded to three blocks.

### N2: bounded tile cache (`56afcd88`)

The group tiles go through `memo_kde`. `_GroupTiles.nbytes` counts the host tiles twice (for
the device copy) plus the keys. With their sources, 182 units of 17 to 30,000 samples count
20.2 MiB (1-D) and 26.1 MiB (2-D) against the 32 MiB budget (`cache_size.py`), so they are
cached: host 2-D 4.9 ms per 23k block, against 8.5 ms uncached in round 1. A larger group (about
1M samples in 2-D) is not cached and is rebuilt per block.

### Commands

- Targeted list as before: 511 passed. `JAX_ENABLE_X64=1 … -k workspace`: 8 passed.
- `ruff check src/ tests/`, `ruff format --check src/ tests/`: clean. Strict `mypy`: no issues.

### Concerns

- On this CPU the larger blocks are slower per row. Alternating round-1 and round-2 sources,
  180 units 1-D, bs 300, 60,000 bins: 5.06 / 6.07 s vs 5.79 / 6.75 s (+11 to 14%).
  `per_row.py`: the density pass takes 75 µs per row at 5,700 rows and 100–107 µs at 11,400 to
  23,244. The block size (298 vs 300) has no effect, so this points to cache effects at larger
  `(n_units, n_rows)` arrays. Still 2x faster than main, but the round-1 1-D CPU steady state was
  better. GPU is unmeasured.
- The byte model over-counts measured CPU `memory_analysis` by 0.7 to 20%; where the budget binds, the measured footprint is 7.6 to 9.4% under it (corrected in round 3; this line said "10 to 37% margin"). It is an estimate
  (sums + kernel + 8 MiB slack and a fixed array count); a JAX/XLA change that adds a
  temporary per (unit, row) would be caught by the workspace test, not by the sizing.
- The bounded tile cache holds one group up to the 32 MiB budget shared with the other KDE
  preparations. Larger groups fall back to per-block rebuilds (round-0 host cost).

## Fix round 3

Base `860b0549`; review section "Re-review 2". Commits: `b1fbb829` (N5), `0517e417` (CHANGELOG:
N6 and the margin). Local log likelihoods and state probabilities on all `num.py`
cases are bit-identical to round 2 (`num_branch_f3.npz` vs `num_branch_f2.npz`: max abs 0, NaN
patterns equal).

### N5 (and round-2 concern 3): tiles per call, not in `memo_kde` (`b1fbb829`)

- `kde_log_density_rows` takes a caller-owned `tiles` dict in place of `spike_time_order`. The
  `_GroupTiles` of each group are built into it on first use, keyed by point dimensions and
  member indices.
- The Local branch of `predict_sorted_spikes_kde_log_likelihood` makes one dict per call. Every
  block of the call reuses its tiles whatever their size, they never enter the prediction's
  32 MiB `memo_kde`, and they are freed at return. So they no longer evict, or get evicted by,
  the per-chunk position and occupancy entries.
- Groups above the old budget are no longer rebuilt per block. The cost left is one build per
  predict call (per chunk).
- Removed: the `memo_kde` call and `_GroupTiles.nbytes`, which only it read.
- Tests: 98 passed on the Local, accumulation and preparation files before the commit.

### N6: CHANGELOG times re-measured on the final sizing

Alternating main and branch (`run_bench_f3.sh`: two processes each, median of 5 repeat calls,
`block_size=300`, 60,000 bins, the branch's 23,244-row blocks). Load averages at the run starts
were 3.0 to 15.4.

| case | main medians | branch medians | main first call | branch first call |
| --- | --- | --- | --- | --- |
| 180 units, 1-D | 11.86, 13.84 s | 5.57, 7.44 s | 14.77, 16.29 s | 5.84, 7.45 s |
| 5 units, 80k–120k spikes, 1-D | 12.69, 11.66 s | 5.31, 4.96 s | 12.49, 11.89 s | 5.86, 5.29 s |
| 180 units, 2-D | 43.53, 43.14 s | 17.58, 17.52 s | 51.87, 50.20 s | 20.27, 19.93 s |

The CHANGELOG's times bullet now gives these numbers, labelled with the 23,244-row sizing. The
round-1 comparison (5,700-row blocks) is no longer quoted, except for the 1-D note that
5,700-row blocks were 11–14% faster on this CPU (round-2 alternation of round-1 against round-2
source). The earlier report sections keep their round-0 and round-1 tables as history.

### Sizing margin, corrected

Round 2's report said the byte model fits `memory_analysis` "with a 10 to 37% margin". That was
wrong: those were margins of the model's estimate. Where the budget binds (`block_size=10_000`,
and 1-D x64 at `block_size=300`), the measured footprint is 233.5–236.6 MiB at `block_size=10_000`,
which is 7.6–9.4% under 256 MiB (1-D x64 at 300: 232.4 MiB, 9.2%). The reviewer's table has the
model over-counting by 0.7% (x64 1-D bs 10,000: 235.1 vs 233.5 MiB) to 20%. The CHANGELOG
memory bullet now says "7.6 to 9.4% under the budget where it binds", and that the workspace tests,
not the model, check compiled sizes. No docstring stated a margin.

### Commands

- Targeted list as before: 511 passed (golden regression included). `JAX_ENABLE_X64=1 … -k
  workspace`: 8 passed.
- `ruff check src/ tests/`, `ruff format --check src/ tests/`: clean. Strict `mypy`: no issues in
  93 source files.

### Concerns

- The 1-D CPU per-row cost of large blocks (round-2 concern 1) is unchanged; the reviewer
  accepted it pending the GPU run.
- The tiles are now built once per predict call: once per detector chunk, about 10 ms plus one
  upload of the tiles (7–11 MB at 182 units), instead of once per prediction.

## Round 4: GPU repeat decode

Base `0517e417`. Commits:
- `08b0dbe1` device bracketing keys
- `add190e8` log densities stay on the device
- `b86f0714` N7 test
- `b7385b90` CHANGELOG

All GPU runs were on breeze GPU 0 (A100), with `CUDA_VISIBLE_DEVICES=0` and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`, one process at a time, in tmux. The data was real sorted
j16 epoch 02_r1: 182 units, 709,321 bins, 1-D, `block_size=300`. Scripts are in
`/cumulus/edeno/nld-review-2026-11-20/s3c_profile/`; local copies are in `scratchpad/s3c/gpu/`.

### Measured cause

`local_time.py` times the Local likelihood alone: the detector is fitted, then
`predict_sorted_spikes_kde_log_likelihood(is_local=True)` runs on the whole recording, with
2 warm-up calls and 3 timed calls. In `stages` mode each stage is wrapped in
`jax.block_until_ready`.

| tree | Local likelihood (3 calls × 2 processes) |
| --- | --- |
| main | 3.99, 4.01, 3.99; 4.05, 4.05, 4.03 s (later runs: 4.00 / 3.96–4.02) |
| round 3 | 6.93, 6.85, 6.89; 7.00, 7.06, 6.88 s |

So the Local likelihood alone accounts for the whole ~3 s repeat-decode gap.

Stage split, round 3 (synchronised, wall 6.14 s):
- `kde_log_density_rows` 4.61 s in all, made of:
  - `_tiled_scaled_kde_log_densities` (device) 2.23 s;
  - the host `_bracketing_keys` 1.96 s (31 blocks, 63 ms each on breeze's host);
  - about 0.4 s of transfers and copies: the values and flags downloaded, the rows stacked on
    the host, the keys uploaded.
- `prepare_kde_local_inputs` (occupancy) 0.88 s;
- `spike_counts_matrix` 0.27 s;
- the Poisson kernel 0.27 s.

Main's split: Local kernel 2.66 s, occupancy 0.88 s, counts 0.31 s.

The branch's device work (2.23 + 0.27 s) was already below main's (2.66 s). The regression was
host work plus the round trip of each block's `(n_units, n_rows)` values. Point-block count and
block size were not the cause, as the coordinator's round-1 and round-3 runs had already
shown: the scaled pass's device time is below main's.

### Fixes

1. **Device bracketing keys (`08b0dbe1`).**
   - `_bracketing_keys` is now a jitted kernel. Each predict call moves every unit's sorted keys
     to the device once (`_GroupTiles.keys_on_device`). Each block sorts its points on the host,
     uploads them and their order (23k floats and ints), and runs
     `searchsorted(sorted points, all keys)`, a scatter-add of integer counts into
     `(n_units, n_rows + 1)`, a cumsum, and two gathers.
   - These are the same keys as the NumPy search, with NaN points last; integer counts are
     order-independent.
   - The workspace test now also bounds this kernel in 1-D.
   - Breeze stage split: keys 0.031 s per decode, down from 1.96 s.
   - CPU (Mac): 11.2 ms per 23,244-row block at 182 units, against about 39 ms on the host.
2. **Log densities stay on the device (`add190e8`).**
   - `_tiled_kde_log_densities` checks `jnp.any(flags)`, a scalar sync. When nothing is flagged
     it returns the device values.
   - `kde_log_density_rows` returns a `jax.Array`. For one group of models in order, as one
     fit's are, it passes the group's array through. Otherwise it stacks host rows and uploads
     them.
   - Points given on the host are no longer round-tripped through the device.
   - Full blocks no longer copy their count matrix through `pad_rows`.
   - Grouping and the per-group call are shared helpers (`_model_groups`,
     `_group_log_densities`). `kde_log_densities` still returns each model's row in its own
     dtype.
   - Stage split after both fixes (wall 3.84 s): density rows 2.32 s, of which the scaled pass
     2.12 s and keys 0.03 s; occupancy 0.88 s; counts 0.31 s; Poisson 0.30 s.

Local likelihood after both: 3.75, 3.75, 3.80; 3.71, 3.70, 3.80 s, against main's 4.00, 3.97,
4.02 s in the same queue. After the keys fix alone: 4.69, 4.57, 4.54; 4.54, 4.59, 4.46 s.

### Full decode on GPU (done-when)

`run_full_r4.sh` alternates main and `add190e8` (whose src matches HEAD), three processes each,
each fitting twice and predicting twice (`first_call_profile.py`). The load was logged by
`log_load_until.sh` to `s3c_profile/logs/load_full_r4.log`: 34.2 to 41.5.

| | main | branch |
| --- | --- | --- |
| first decode | 63.6, 70.2, 64.4 s (median 64.4) | 41.5, 41.1, 47.9 s (median 41.5) |
| repeat decode | 24.8, 25.5, 25.2 s (median 25.2) | 25.0, 24.6, 25.7 s (median 25.0) |

- The repeat decode is at parity: medians 25.0 against 25.2 s, inside the 0.7–1.1 s spread of
  each.
- The first decode is 22.9 s faster at the median.
- x64 (`run_x64_r4.sh`, one process): repeat decode 29.7 s, against the coordinator's main x64
  32.1 s. Its state probabilities and MAP bins are bit-identical to x64 main.

Accuracy (`compare_r4.py`), float32 state probabilities against x64 main:
- branch, round 4: 1.5e-5, 1.4e-5, 1.4e-5 (MAP bins differing: 6, 7, 5);
- round 3: 1.5e-5 (7 and 6);
- main: 3.8e-4 (18).

GPU float32 runs are not bit-identical to each other even within one tree (round 3's two runs
differ in MAP bins), so the GPU check is against x64. The CPU check is bitwise.

### CPU (Mac) checks

- `num.py` outputs are bit-identical to round 3 after each commit (max abs 0, NaN patterns
  equal).
- Steady state, round 3 against round 4 (median of 5, `block_size=300`). Forward order, with
  the round-3 source first and the load rising from 3 to 14:
  - 1-D 180 units: 4.86 / 5.48 s against 5.33 / 5.53 s;
  - 5 units: 3.85 / 4.37 s against 4.06 / 4.65 s;
  - 2-D: 18.94 / 17.58 s against 18.05 / 17.80 s.
- Reversed order, with the round-4 source first:
  - 1-D: 6.39 / 6.54 s against round 3's 6.44 / 6.80 s;
  - 5 units: 4.84 / 4.97 s against 4.97 / 4.97 s.
- In each order, whichever source ran second was slower, so the differences track the rising
  load. Round 4 is not worse than round 3 on CPU; the 1-D keys kernel itself is faster than the
  host search (11 against 39 ms per block).

### N7 (`b86f0714`)

The isolation test, which runs two blocks, counts `_GroupTiles.build` calls during a predict
and asserts there is 1. Passing a new dict per block (`tiles={}`) fails it.

### Commands

- Targeted list: 511 passed. `JAX_ENABLE_X64=1 … -k workspace`: 8 passed.
- `ruff check`, `ruff format --check`: clean. Strict `mypy`: no issues in 93 source files.

### Remaining, unverified

- Each block still syncs once on `jnp.any(flags)`, so host work for the next block (counts
  about 10 ms, padding, uploads) does not overlap the device pass. It was not needed for
  parity; overlapping it would mean restructuring the block loop.
- In 2-D with repairs, the values still go to the host for the repair and come back. That case
  was not measured on GPU, since the real data is 1-D.
