# Review: speed 3c, sorted-spikes KDE Local likelihood compiles

Branch `perf/sorted-local-kde-compiles` (worktree `agent-afe0d9676f9468ef9`), commits
`9393afdb` (test), `4e720c7d` (perf), `41d5d2cc` (docs), against main `ccb6e343`.
I read the brief, the report, the full diff and the surrounding code in
`likelihoods/common/kernel_density.py`, `common/poisson.py`, `common/padding.py` and
`sorted_spikes_kde.py`. I ran three small processes (listed at the end). I did not re-run the
implementer's suite.

## Verdicts

**Spec compliance: ⚠️ mostly met.** Five of six "Done when" items are met. Item 5 (memory) holds
only in float32. Under `JAX_ENABLE_X64=1` the 1-D density pass at a full count block goes over
`_KDE_BLOCK_KERNEL_BYTES`. I measured this (I1), and it breaks the binding "every buffer counts"
constraint.

| Done when | Verdict | Notes |
| --- | --- | --- |
| 1. Compile test | ✅ | `test_local_chunks_share_compiled_kernels` fails on main (7 compiles) and passes on the branch (2 + 2, repair ≤ 6). The unit-count test passes on main too, so it does not guard the graph growth that caused main's compile time (M2). |
| 2. Compile time | ✅ | 180 units: 8.94 s → 0.24 s (1-D), 10.65 s → 0.23 s + 2.29 s repair (2-D). |
| 3. Results | ✅ | x64 agreement within 1.5e-13 and identical state probabilities. f32 max abs diffs reported. NaN patterns identical. Golden passes. Relative differences are described in words only, with no numbers (M5). |
| 4. Steady state | ✅ | Alternating medians of 5 on CPU, many-unit and few-unit cases, padding bounds stated. The CPU number hides a host-serial per-block cost that could matter on GPU (I3). |
| 5. Memory | ⚠️ | Within budget in f32: 246.2 MiB of 256 in 1-D. Over budget in x64: **296.1 MiB in 1-D** (measured). The Poisson assertion is about 8 KiB under its bound in f32 and 2x over in x64 (I1). There is a workspace test that fails on 4x-looser sizing. |
| 6. CHANGELOG | ✅ | Right style and content. Every number I spot-checked matches the report. |

Binding constraints:
- Signatures and schema unchanged ✅.
- No changes to golden or compat data ✅.
- Units isolated and tested ✅.
- Sizing depends only on the current chunk ✅.
- One implementation of each reduction, reusing #270 ✅: `poisson_row_log_likelihood`, `_kde_rates` shared with fit, `kde_log_density_rows` behind `kde_log_densities`.
- Replaced code deleted ✅: `_kde_leaf_groups` and `_LeafGroup` are gone. `traced_block_kde`, `log_space_kde_log_density` and `padded_index` still have src callers.
- "Every buffer counts" ❌ in float64 (I1).

**Task quality: good; approve after I1 and I2.** The design is the one the brief asked for, and it
is clean: one tiled density pass per block, then a small Poisson jit, with no static keys that
depend on the data. The deletions are complete, and the `log_floor` rule is sound (derivation
below). The problems are a memory accounting that works in float32 only by accident of
`COUNT_BLOCK_BYTES`, and a new numerical shortcut with no test of its own.

Counts: **Critical 0, Important 3, Minor 7.**

## Implementer's flagged points, checked

### `log_floor` bound: sound, and skipping cannot change a result

Notation: `w'` are weights relative to the model's largest, `R` is their sum, `s` is the shift
(the kernel peak in 2-D, the nearest-key log kernel in 1-D), and `S` is the computed scaled sum.
The true density is `p = e^s · S_true / R_true`.

- A flushed product `w'·exp(logK − s)` has a true value below `tiny`, so the flushed terms add
  at most `n·tiny`.
- The retained terms are positive, so their computed sum is at least half the true sum when
  `(T + 255)·u ≤ ln 2` with `u = 2^-24`. That allows about 11M tiles, so the stated "4M" is
  conservative.
- The same argument gives `R_true ≥ R_comp / 2`.
- Hence `p < e^s (2S + n·tiny) · 2 / R_comp < e^s (4·lost + 2·n·tiny) / R_comp`.

The code uses `4·lost + n·tiny` (`kernel_density.py:1715`), which is short by one `n·tiny`.
`lost = n·tiny·2^21`, so the gap is 2^-22 relative. In float32 the added term is one or two ulp
of `4·lost`. The factor-2 slack in each rounding step (real rounding is about 1e-4) swamps it.
This is not a correctness issue, only the docstring derivation (M1).

Why the output is bit-identical:
- A skipped point has `upper < floor`, with `floor = log(RATE_EPS_HZ/2) − log(mean) + log_occ`.
- Its unrepaired value is `s + log(S/R_comp) < upper`, because `S < lost < bound`.
- Its repaired value is also below `upper`.
- So `log_density_intensity` gives a log rate below `log(RATE_EPS_HZ/2)` both ways, with a
  margin of ln 2 for the float32 rounding of the floor and of the log. Both clip to exactly
  `RATE_EPS_HZ` at `sorted_spikes_kde.py:135`.

Edge cases:
- `-inf` values clip to the floor.
- NaN values are never flagged (`NaN < lost` is False), so NaN patterns cannot change.
- NaN floors keep points flagged.
- `-inf` occupancy gives a `-inf` floor, and those points are never skipped.
- Silent units (`+inf` floor) are always skipped. Their rate is `-inf` through
  `log_density_intensity`, which clips to the floor either way.
- Padding rows (`+inf`) are never repaired.

The claim holds. Nothing guards it in tests (I2).

### Host round trip per block

Per count block at 182 units and about 23k rows, these arrays move:
- uploaded: floor (16 MiB as f32, built as 33 MiB f64 on the host), 1-D bracketing keys
  (2 × 16 MiB), log marginals (16 MiB);
- downloaded: values (16 MiB) and flags (4 MiB).

That is about 84 MiB per block in 1-D and 52 MiB in 2-D. PCIe traffic is not the main cost. On
this Mac, building the 1-D bracketing keys took **189 ms per block**, measured with random
points (`host_cost.py`). Of that, `np.searchsorted` is 174 ms over unsorted points against
42 ms over sorted points, and the per-block re-sort of every unit's keys is 6 ms
(`host_split.py`). The work is host-serial and synchronous with the device (`np.array(values)`
syncs). About 31 blocks per 709k-bin decode makes roughly 1.3–6 s per 1-D decode, depending on
how ordered the trajectory's points are. CPU benchmarks hide this because device compute
dominates there. See I3.

### 1-D workspace margin of about 4%

Confirmed and worse than stated. It is 4% in f32 and over budget in x64 (I1).

### Deleted and rewritten tests

- `test_compiled_local_kde_graph_does_not_grow_with_rows` guarded main's in-kernel row
  blocking. The new Local jit is elementwise work plus a unit scan with no row blocks, and the
  tiled pass blocks rows with `lax.map`. Deleting it is justified.
- `test_compiled_local_kde_accepts_vector_positions`: the kernel no longer takes positions.
  1-D positions now go through `predict` (`points[:, None]`, l. 521). Deleting it is justified.
- The rewritten `test_compiled_local_kde_preserves_each_model_and_addition_order` checks that
  units are paired with their means and densities, and the NaN row. Its reference re-implements
  `_kde_rates`, so it cannot catch a formula error. At rtol 1e-6 it also cannot tell apart two
  addition orders (M7).

## Findings

### Important

**I1. The density pass's `(n_units, n_rows)` buffers are outside its sizing: the budget is
exceeded in float64, and the float32 margin is 4%.**
- Where: `sorted_spikes_kde.py:533,546` sets the block rows from `_count_block_rows` alone.
  `kernel_density.py:1432-1487`, `_tiled_kde_rows`, sizes only the per-tile buffer (¼ budget)
  and the kernel matrix (½ budget).
- The pass also holds several whole-call `(n_models, n_points)` temporaries: scale, padded and
  transposed per-block values, the reduced output transposed, average, values and flags. Their
  size is set only by `COUNT_BLOCK_BYTES`, at 16 MiB each in f32, and doubles to 32 MiB each
  in f64, while the tile buffers stay at the same bytes.
- Measured by running the branch's own workspace test with `JAX_ENABLE_X64=1`:
  - `[1]` fails with `assert 310488464 <= 268435456`: 296.1 MiB for the 1-D density pass.
  - `[2]` passes the density pass, then fails the Poisson assertion with
    `67094024 <= 33554432` (64 MiB).
- In f32 the Poisson workspace at 23,296 rows × 180 units is 2 × 16,773,120 B, which is
  8 KiB under `COUNT_BLOCK_BYTES`. That assertion has essentially no margin, and any extra
  unfused temporary trips it.
- Arguments and outputs of the pass (keys, floor, values, flags: about 47 MiB, per the report)
  are not counted either. That follows #270's temp-only convention, but the brief says every
  buffer counts.
- Failure scenario: anyone decoding with x64 enabled, which this user does for numerical
  validation, gets a 16% overrun of the kernel budget in 1-D. A JAX or XLA fusion change, or
  one more `(n_units, n_rows)` temporary, overruns it in f32. CI does not run x64, so CI does
  not see it.
- Fix: bound the Local block's rows by the budget as well as by the count block. One way is
  `rows ≤ _KDE_BLOCK_KERNEL_BYTES // (k · n_units · itemsize)` with k ≈ 16, so the whole-call
  arrays take at most 1/16 of the budget each. It is chunk-independent: it depends only on
  `n_units` and dtype. Another way is to have `_tiled_kde_rows` reserve the
  `(n_models, n_points)` share before dividing the rest. Then either parametrize the workspace
  test over x64, or document it as f32-only and state the x64 bound. Relax the Poisson
  assertion to the quantity it actually bounds: 2 × count block in the accumulator dtype, or
  `≤ 2 * COUNT_BLOCK_BYTES * itemsize / 8`.

**I2. The `log_floor` shortcut has no test of its invariant.**
- Where: `kernel_density.py:1642-1650,1714-1719`, `kde_log_density_rows`, `sorted_spikes_kde.py:526-530,559-562`.
- `git grep log_floor tests/` is empty. The bit-identity claim (180-unit 2-D: `array_equal`;
  2.55M vs 7.17M repaired items) rests on a scratch script.
- The isolation test only partly guards it, because the single-unit predicts use the same rule.
  Nothing checks:
  - that the bound is an upper bound on the true density at flagged points;
  - that NaN floors keep points flagged;
  - that `+inf` padding rows are never repaired;
  - that the rule actually removes repairs (which the 2x speed-up depends on).
- Failure scenario: someone later changes the clip in `_kde_rates` (l. 135), changes `lost`,
  or changes the scale. Or someone passes a floor computed with another unit's mean rate:
  floors from a smaller mean skip more. Results then change silently in occupancy tails, and
  no test fails.
- Fix: add a unit test on a 2-D case with deep tails that makes three checks.
  1. `predict(... )` with the floor is `array_equal` to a run with `log_floor=None`
     (monkeypatch `kde_log_density_rows` to drop it).
  2. The floor removes at least some repairs (count `_paired_log_space_kde_log_densities`
     items), so the test is not vacuous.
  3. Directly: for random models and points, every point the floor unflags has a true
     (`kde_log_density`) log density `< upper`, and NaN or `-inf` floors leave flags unchanged.

**I3. The per-block host work is serial with the device and unmeasured on GPU; 1-D bracketing
keys cost about 0.04–0.19 s per block.**
- Where: `kernel_density.py:1966-1969`. `_bracketing_keys` runs on every Local block, where it
  used to run only at fit over a few hundred place bins. Also `sorted_spikes_kde.py:559`, the
  host floor matrix, and `_tiled_kde_log_densities` l. 1981, the host copy of values and flags
  before the Poisson jit.
- Measured above: 189 ms per 23k-row block at 182 units with random points, 42 ms with sorted
  points. Each unit's keys are re-sorted every block, and `_sample_tiles` and the tile upload
  are redone every block. Main memoized its groups through `spike_time_order.memo`.
- Failure scenario: on GPU the device pass is fast, so about 31 blocks × (searchsorted + sync
  + about 84 MiB of transfers) could add a few seconds to a 1-D repeat decode of
  j1620210710. The repeat decode on main is 26 s. The CPU steady-state win (2x) would then not
  carry over. The first-decode win (about 25 s of compile) is safe either way.
- Fix: have the orchestrator's GPU run compare repeat-decode time to main explicitly, in 1-D.
  Cheap mitigations if it regresses:
  - `argsort` the block's points once and search in sorted order (4x in my measurement);
  - memoize the per-prediction sorted keys and device tiles through `spike_time_order.memo`;
  - pass the floor as `(n_units, 1)` and `(1, n_rows)` operands that broadcast inside the jit,
    instead of a host matrix.

### Minor

**M1. The bound's docstring is off by a factor on the `tiny` term** (`kernel_density.py:1642-1650`,
code l. 1715). The derivation gives `4·lost + 2·n·tiny` (the factor 2 from the normalizer also
multiplies the flushed terms). The code and docstring say `4·lost + n·tiny`. The effect is
numerically nil (2^-22 relative, inside the factor-2 slack). Fix the docstring, or use `2·n·tiny`.
The "4 million tiles" assumption has no guard and is unreachable (about 1e9 spikes per unit).
One line saying so is enough.

**M2. The unit-count compile test passes on main and does not guard main's defect**
(`test_sorted_kde_local_compiles.py:95-104`). Main's problem was a graph that grew with the
number of sample-count groups (44 groups at 120 units), not the compile count. If a later change
reintroduced a per-unit or per-group loop, this test would still pass. Fix: also assert that
the lowered HLO of the density pass and the Local jit (for example
`len(fn.lower(...).as_text())` or its op count) is equal for 8 and 40 units of varied counts.
That stays a count, not a timing.

**M3. Possible `RuntimeWarning` from `inf + -inf`** (`sorted_spikes_kde.py:559`). A silent unit
(floor `+inf`) at a row with `log_occupancy = -inf` makes NumPy warn "invalid value encountered
in add". The pytest config makes warnings errors, and users see it as noise. The NaN that
results is the right outcome, since a NaN floor keeps the point flagged. The case is rare: an
occupancy with no mass at a row, or infinite positions. Fix: compute l. 559 inside
`np.errstate(invalid="ignore")` too.

**M4. The floor is coupled to the rate clip by convention only.** `RATE_EPS_HZ / 2` at l. 529
must stay at or below half of the clip at l. 135 for bit-identity, and nothing ties the two.
Fix: derive both from one module-level helper next to `_kde_rates` (for example
`_kde_rate_log_floor(mean_rates)`), with a comment that the factor 2 is the rounding margin.

**M5. The results report gives no relative differences** (Done-when 3 asks for max absolute
*and* relative). The report only says relative differences are large near LL = 0. Report the
relative difference over rows with |LL| > 1, or the absolute difference scaled by the LL range.

**M6. `kde_log_densities` dtype can change** (`kernel_density.py:1052-1057`). `np.stack` promotes
all rows to the common dtype. Under x64, with one group of float32 weights and another of
float64, the float32 rows now come back as float64, where before each kept its own dtype.
Values are unchanged. Fix: return the list of per-model rows from `kde_log_density_rows`
internally, and stack only in the Local caller, or note the change.

**M7. The rewritten accumulation test's reference copies `_kde_rates`**
(`test_local_poisson_accumulation.py:~384-401`). It catches pairing errors (means 0, 1e-10, 2,
7.5) and the NaN row. It cannot catch an error in the rate formula, and at rtol 1e-6 it cannot
tell addition orders apart, despite its name. Option: compare against the old
probability-space formula on rows away from the tails, which is a semantically independent
reference, or rename the test.

Not a finding: in 2-D, #270's repair still compiles 2–5 times per decode at about 1 s each.
The implementer flagged this as residual, and it is a #270-level change. Coarser repair
buckets, or the `log_floor` already cutting most flagged sets, would be the lever.

## Things I checked that are fine

- Padding:
  - `n_padded = min(max_rows, padded_sample_count(n_rows)) ≥ n_rows`, and full blocks are
    unpadded.
  - Edge padding is used for points, log occupancy and durations, and zero counts via
    `pad_rows`.
  - `log_floor[:, n_rows:] = inf`, and the result is sliced to `n_rows`.
  - `concatenate_row_blocks` never calls with an empty block.
- Unit isolation in `kde_log_density_rows`: `log_floor[members]` follows the same `members`
  order as the samples, weights and `results[index]` mapping. The Local jit pairs
  `mean_rates[:, None]` with `log_marginals` rows and `counts` columns.
  `poisson_row_log_likelihood` scans units in order.
- NaN handling:
  - A NaN position gives a NaN scale, which falls back to the peak, so the value is NaN and
    never flagged.
  - A NaN occupancy gives a NaN floor, so the point is never skipped, and the rate is NaN.
  - A NaN weight gives a NaN total, so the model's values are NaN and never flagged.
  - xlogy with count 0 and a NaN expected count is 0 − NaN = NaN, the same as main.
- Compile keys:
  - The tiled pass: shapes `(n_units, n_padded)`; static `rows` and `batch_size` from
    `block_size`, `n_points` and `n_tiles`, which depend only on the model and the block.
  - The Local jit: shapes only.
  - Tail rows no longer reach any key.
  - `log_floor=None` (fit) and an array (Local) are separate pytrees, and so separate
    compiles, as intended.
- The fit path is bit-identical: `_kde_rates` is the same expression, and the values pass
  through `np.stack` and `jnp.asarray` without change.
- Deletions: nothing in src still references `_kde_leaf_groups` or the old keywords. The only
  references are historical JSON in `docs/performance_artifacts/`, which nothing validates
  against source.

## Commands run

1. `uv run --no-sync python -c "import non_local_detector; print(non_local_detector.__file__)"` printed the worktree's src.
2. `JAX_ENABLE_X64=1 uv run --no-sync pytest tests/likelihoods/test_sorted_kde_local_compiles.py -k workspace -x`
   failed on `[1]` with `310488464 <= 268435456`. Run alone, `[2]` failed with `67094024 <= 33554432`
   (Poisson).
3. Scratch scripts `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rev3c/host_cost.py`
   and `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rev3c/host_split.py`
   (182 units, 17–30,000 samples, 23,040 rows):
   - bracketing keys 189 ms per block;
   - `_sample_tiles` 1 ms;
   - building the floor 2.5 ms;
   - searchsorted 174 ms with unsorted points, 42 ms with sorted points;
   - sorting the keys 6 ms.

---

## Re-review 1 (fix round 1, `41d5d2cc..b94f6866`)

Commits:
- `f6f9b996`: sorted-point search
- `0303f396`: floor as unit and row terms, model dtypes
- `c49f973e`: block sizing
- `a8ae769b`: tiles and keys once per prediction
- `9338334a`: tests
- `b94f6866`: CHANGELOG

I read the round diff, the implementer's "Fix round 1" section and the new code in place at
`b94f6866`. I ran one measurement script, twice (f32, then x64), listed at the end.

### Verdicts

**Spec compliance: ✅.** Done-when 5 is now met in float32 and float64. The workspace test
counts temporaries, arguments and outputs, and is parametrized over x64. Every other item still
holds. No golden data or tolerances changed.

**Task quality: good. One new Important finding.** The I1 sizing is correct, but it costs more
than it needs to at `block_size=300`, the setting the real-data decode uses (N1). I3 stays open
until the GPU run.

Counts this round: **Critical 0, Important 2 open** (N1 new; I3 partly fixed). **Minor 3 new**
(N2–N4). All earlier Minor findings (M1–M7) are fixed.

### Status of the earlier findings

| Finding | Status | Evidence |
| --- | --- | --- |
| I1: memory | **Fixed** (cost: see N1) | See the I1 notes below. |
| I2: floor tests | **Fixed** | Three new tests (see the I2 notes below). Each would fail on the result-changing errors it targets. |
| I3: host work | **Partly fixed** | Per-block host cost is down: about 39–42 ms at 23k rows in 1-D, against 189 ms before; tiles and sorted keys are built once per prediction. The I1 blocks are 4–5x smaller, though, so total host time per 709k-bin 1-D decode is still about 2.4 s, and the GPU repeat decode is still unmeasured. N1's fix would cut it to about 31 blocks × 40 ms ≈ 1.2 s. |
| M1: bound docstring | **Fixed** | `bound = 4·lost + 2·n·tiny` (`kernel_density.py`, in `_tiled_scaled_kde_log_densities`). The docstring states the tile range it holds for. |
| M2: graph size | **Fixed** | `test_local_kernel_graphs_do_not_grow_with_unit_count` compares lowered `stablehlo` op counts at 8 and 40 units. It fails on main (3,443 vs 12,812), per the report. |
| M3: numpy warning | **Fixed** | The floor is now added on the device (`floor = model_floor[:, None] + point_floor[None, :]`). There, `inf + -inf` gives NaN with no warning, and NaN keeps the point flagged. |
| M4: floor tied to clip | **Fixed** | `_RATE_FLOOR_HZ` is both the clip in `_kde_rates` and the source of `_unit_log_density_floor`, and the factor 2 is documented. |
| M5: relative diffs | **Fixed** | A table over rows with abs(LL) > 1 is in the report and the CHANGELOG. The largest difference, 5.1e-5, is 2-D with tails. |
| M6: dtype | **Fixed** | `_kde_log_density_list` keeps each model's dtype. Only `kde_log_density_rows` stacks. |
| M7: test reference | **Fixed** | The reference is now independent: probability-space `mean·predict/occupancy`, with EPS at zero occupancy and NaN propagation. The test is renamed, and its tolerance is unchanged. |

I1, details:
- Each `(n_units, n_rows)` array is limited to `_KDE_BLOCK_KERNEL_BYTES // 64` in the default
  float dtype (`_local_block_rows`).
- The workspace test (`[n_dims] × [x64]`) asserts temp + arguments + output ≤ the budget for
  the density pass, and ≤ 5 arrays for the Poisson kernel.
- My measurement at `block_size=10_000`, 180 units, full block: 217.0 / 212.6 MiB (f32 1-D /
  2-D) and 229.2 / 228.8 MiB (x64). That matches the report.

I2, the three new tests:
- The bound test uses true densities ± U(−3, 3) at points 10–15 bandwidths away, and checks
  that NaN and `-inf` floors change nothing.
- One test checks that the predict result is `array_equal` with and without the floor, and
  that the floor removes some but not all repairs (`0 < with < without`).
- One test checks that every unit's rate at every row is bit-identical, with the clip active
  at more than 1% of pairs.

On I2's limit: a floor that is too high by less than the bound's slack is undetected. As the
implementer says, it is then also harmless: test 3 compares every rate bitwise on a recording
with deep tails, so on that data it catches exactly the errors that change a result. I agree.

Other checks on the touched code that pass:
- `_bracketing_keys`, search per key: `index[j] = #keys with (#sorted points ≤ key) ≤ j`,
  which equals `#keys < p_j`, ties included. NaN points sort last, consistently between
  `argsort` and `searchsorted`, and `inf` keys count below them. The new test covers ties,
  repeated points, infinite keys and NaN or infinite points.
- Padding: `_padded_block_rows` never returns fewer rows than given, nor more than `max_rows`.
  A full block is a whole number of point blocks whenever the limit is at least one point
  block, so the tiled pass adds no padding.
- `tiled_kde_point_rows` reproduces `_tiled_kde_rows`'s inputs (canonical point dtype,
  `padded_tile_count` of the summed tiles, widest model). Its `rows` therefore matches the
  real call for a single group.
- In the isolation test, the count block of 24,960 rows rounds to 20,000-row blocks plus a
  ragged 5,000 → 5,120, as asserted.
- Compile keys still depend only on the block and the fitted model: `point_rows` and
  `max_rows` come from the models, the unit count and the dtype. The tile cache holds data,
  not sizes.

### New findings

**N1 (Important). The fixed 1/64 split is about 3x stricter than the budget requires at
`block_size=300`. It is what drives the extra repair compiles and the 5x block count.**
- Where: `sorted_spikes_kde.py`, `_LOCAL_ARRAY_BYTES = _KDE_BLOCK_KERNEL_BYTES // 64` and
  `_local_block_rows`.
- The 1/64 share assumes the tile buffers take about 200 MiB. That is true at
  `block_size=10_000`, where `_tiled_kde_rows` is bound by the budget. At `block_size=300`,
  `rows = 300` is bound by the block size, and the tile buffers are far smaller.
- Measured with `footprint.py` (180 units of 14–42,000 samples, the density pass lowered at
  the sizes a predict calls it with, temp + arguments + outputs, budget 256 MiB):

  | case | current rows → footprint | about 4x rows → footprint |
  | --- | --- | --- |
  | f32 1-D, bs 300 | 5,700 → **90.8 MiB** | 22,800 → **159.0 MiB** |
  | f32 2-D, bs 300 | 5,700 → 78.1 | 22,800 → 100.2 |
  | x64 1-D, bs 300 | 2,700 → 154.2 | 22,800 → 314.0 (over) |
  | x64 2-D, bs 300 | 2,700 → 146.4 | 22,800 → 196.6 |
  | f32 1-D, bs 10,000 | 4,096 → 217.0 | 20,480 → 292.6 (over) |
  | x64 1-D, bs 10,000 | 2,048 → 229.2 | 22,528 → 402.5 (over) |

- So at `block_size=300` in float32, round 0's block size (the full 23k-row count block) fits
  in 159 MiB. The 4x smaller blocks buy nothing there, and they cost:
  - 2-D repair compiles rise from 2 to 6, from 2.3 s to 5.2 s on CPU;
  - about 125 instead of 31 blocks per 709k-bin decode, with their per-block host work,
    transfers and syncs.
- At `block_size=10_000` the cap is needed, and it is about right.
- Better split: size the arrays from the budget left after the tile buffers that
  `_tiled_kde_rows` actually allocates for these models:
  - `tile_bytes ≈ itemsize · rows · (n_pass_tiles + c · batch_size · 256)`, with c the
    kernel-matrix copies (about 2–3 from the intercepts above);
  - `free = _KDE_BLOCK_KERNEL_BYTES − tile_bytes`;
  - `max_rows = min(count block, free // (k · n_units · itemsize))`, with k ≈ 8. That covers
    the measured slope of about 7 itemsizes per (unit, row) in 1-D: 2.7 temporaries, 3.0
    arguments, 1.25 outputs.
- It still depends only on the fitted models, the unit count and the dtype, so the sizing
  stays chunk-independent. Estimated from the table, it gives:
  - f32, `block_size=300`: the full count block (about 23k rows, about 160 MiB in 1-D);
  - x64, `block_size=300`: about 10–13k rows, against 2,700 now;
  - `block_size=10_000`: unchanged.
- Add `block_size=300` to the workspace test's parameters, where the budget would then bind.
- If the coordinator prefers to keep 1/64 for simplicity, the CHANGELOG and report should at
  least say that the 4–5x block count at `block_size=300` comes from the sizing rule, not
  from the budget.

**N2 (Minor). The new tile cache uses the unbounded, identity-keyed `memo`**
(`kernel_density.py`, `_kde_log_density_list`, `spike_time_order.memo("kde_group_tiles:…", leaves, build)`).
- Each entry keeps alive the source leaves, the host tiles, the sorted keys, and one set of
  device tiles per distinct padded tile count (`_GroupTiles.device`). That is about 10–20 MB
  at 182 units.
- `memo_kde` exists to bound exactly this case ("bounds old fitted leaves retained after a
  model is refitted").
- I found no path where one `SpikeTimeOrder` spans an encoding refit: decode contexts are
  built per likelihood callback, `models/base.py:1786`. So this is a latent risk, not a
  defect.
- Fix: use `memo_kde`. Or add a one-line comment that the prediction scope bounds it.

**N3 (Minor). Rounding down to whole point blocks can drop up to about half of the allowed
rows** (`_local_block_rows`: `limit // point_rows * point_rows`). This happens when the limit
lies between one and two point blocks. Example: 2,000 units at `block_size=300` gives a limit
of 524, which rounds to 300. Fix: allow a full block of `limit` rows when
`limit < 2 · point_rows`. The tiled pass would then pad that one block inside itself, and it
is still at most one block. Or accept the loss and say so in the docstring.

**N4 (Minor). The workspace test covers only `block_size=10_000`.** Today the budget binds
only there, so that is enough. With N1's fix the budget would bind at `block_size=300` too,
and the test should cover it.

### Out of scope (code this round did not touch)

- `models/base.py:3054`: `_refit_encoding_model` has no caller in `src/` that `git grep`
  finds. It may be dead, or called through `getattr`. This is unrelated to 3c; check
  separately.

### Command run this round

`uv run --no-sync python /private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rev3c/footprint.py 0`, then `... 1` for x64.
It builds 180 models of 14 to 42,000 samples and captures the density pass's call through
`kde_log_density_rows` with a floor; the pass is stubbed so nothing runs at full size. It then
lowers and compiles at the current and about 4x block rows and prints
`memory_analysis` temp, argument and output sizes. The numbers are in the N1 table.

---

## Re-review 2 (fix round 2, `b94f6866..860b0549`)

Commits:
- `2f918bf7`: sizing from the budget the tiled pass leaves (N1, N3, N4)
- `56afcd88`: tiles in `memo_kde` (N2)
- `860b0549`: CHANGELOG

I read the round diff, the implementer's "Fix round 2" section, and the touched code at
`860b0549`. To check the sizing, I ran one script twice (f32, then x64); it is listed at the
end.

### Verdicts

**Spec compliance: ✅.** Every "Done when" item and binding constraint still holds. Measured
in float32 and float64, at both block sizes, the density pass's footprint (temporaries,
arguments and outputs) is within `_KDE_BLOCK_KERNEL_BYTES`. Sizing still depends only on the
fitted models, the unit count and the dtype. Results are bit-identical to round 1, per the
report.

**Task quality: good; ready to merge pending the orchestrator's GPU run.** The new sizing is
the one Re-review 1 asked for. It recovers the full spike-count block at `block_size=300`, and
the repair compiles fall back to 2. What is left is minor cache behaviour (N5) and one
CHANGELOG nit (N6).

Counts this round: **Critical 0, Important 0 open.** N1 is fixed. I3 is fixed on the host side;
its GPU confirmation is left to the orchestrator, as planned. **Minor 2 new** (N5, N6). N2–N4
are fixed.

### Status of the open findings

| Finding | Status | Evidence |
| --- | --- | --- |
| N1: 1/64 split too strict | **Fixed** | See the N1 notes below. |
| N3: rounding loses rows | **Fixed** | The limit is now split into `m = ceil(fits / pass_block)` equal blocks of `fits // m`, losing fewer than `m` rows. My run: 23,244 of 23,296 at `block_size=300`. A full block is never padded by the pass. |
| N4: workspace test, one block size | **Fixed** | The test is now `[n_dims] × [x64] × [block_size ∈ {300, 10_000}]`. It asserts the footprint of each kernel ≤ the budget and a full block ≤ the spike-count block. At `block_size=300` in f32 it also asserts the largest block is within 1/200 of the spike-count block, so a regression back to small blocks fails. Mutations reported: the per-point array count ÷4 fails 4 of 8 cases; a 4x count block fails 3 of 8. |
| N2: unbounded memo | **Fixed** | `memo_kde` with `_GroupTiles.nbytes`: host tiles ×2 (for the device copy), plus keys and counts. It now drops tiles of refit leaves. Side effects: N5. |
| I3: host work per block | **Fixed on the host; GPU pending** | Host time per 709k-bin decode, from the report: 1-D about 1.3 s (31 × 39–42 ms), against round 0's 2.2–6.4 s and round 1's 2.3 s. 2-D about 0.16 s. Whether the GPU repeat decode beats main is still for the orchestrator's run. I no longer consider that a blocker. |

N1, details:
- `tiled_kde_block` bisects for the largest point count whose modelled bytes
  (`_tiled_pass_bytes`) fit the budget. The model counts the tile buffers `_tiled_kde_rows`
  actually allocates at that count, the tile arguments, 7 (1-D) or 3 (2-D)
  `(n_models, n_points)` arrays, and 8 MiB of slack.
- `_local_block_rows` additionally caps rows at the spike-count block and at five Poisson
  arrays per budget.

My measurement (`footprint2.py`; 180 units of 14–42,000 samples; at the block rows and point
block a predict uses; temporaries + arguments + outputs):

| case | rows (point block) | measured | byte model | budget |
| --- | --- | --- | --- | --- |
| f32 1-D, bs 300 | 23,244 (298) | 160.6 MiB | 180.1 | 256 |
| f32 2-D, bs 300 | 23,244 (298) | 100.6 | 120.3 | 256 |
| f32 1-D, bs 10,000 | 9,981 (3,327) | 235.4 | 243.2 | 256 |
| f32 2-D, bs 10,000 | 21,348 (3,558) | 227.7 | 244.8 | 256 |
| x64 1-D, bs 300 | 13,156 (299) | 232.4 | 255.6 | 256 |
| x64 2-D, bs 300 | 23,244 (298) | 197.2 | 232.6 | 256 |
| x64 1-D, bs 10,000 | 4,158 (1,386) | 233.5 | 235.1 | 256 |
| x64 2-D, bs 10,000 | 7,760 (1,940) | 236.6 | 250.2 | 256 |

Every measured value matches the report's.
- At `block_size=300` in f32, the full spike-count block (less 52 rows) is back. That is 4x
  round 1's rows, and 2-D repair compiles drop from 6 to 2 (3.9 s → 1.5 s, per the report).
- At `block_size=10_000` the budget binds, as intended.

Other checks on the touched code that pass:
- Evaluating with `block` (≤ the pass's own block) cannot raise the footprint above the
  modelled one. The per-tile sums shrink with `rows`. The kernel step is either `widest`
  tiles (independent of `rows`) or `budget/2` (constant bytes).
- `_tiled_kde_rows(block, m·block)` returns `rows = block`, since `block` ≤ the budget's rows,
  so the pass pads no points of a full block.
- Bisection returns a count that passed the byte check (or 1, documented).
- `kde_model_with_block_size` makes shallow copies that share `samples_` and `weights_`, so
  the `memo_kde` key (leaf identities) is the same for every chunk. The copied block size
  never exceeds the user's.
- The isolation test now records the pass's real sizes: two calls of 24,960 rows, point block
  8,320; the ragged 20,040 pads to the same shape.
- No leftover references to `tiled_kde_point_rows` or `_LOCAL_ARRAY_BYTES`.

### The implementer's three concerns

1. **1-D CPU repeat decodes are 11–14% slower than round 1, and still about 2x faster than
   main. Accept.** The larger blocks buy fewer compiles (2-D repair 6 → 2), 4x fewer host
   round trips, and less host time per decode (2.3 → 1.3 s). A slowdown per row at large
   `(n_units, n_rows)` arrays (75 → 100 µs) is a CPU cache effect, and GPUs usually favour
   the larger blocks. Capping rows for CPU caches would make sizing depend on the backend,
   with no GPU evidence that it helps. Revisit only if the GPU run shows the same per-row
   penalty.
2. **The sizing is fitted to measured `memory_analysis`. Accept, with a correction to the
   stated margin.** Where the budget binds, the measured footprint is 7.6–9.4% under the
   budget (233.5–236.6 MiB), not 10–37%. The model's own over-estimate at the evaluated
   configuration ranges from 0.7% (x64 1-D bs 10,000: 235.1 vs 233.5) to 20%. The spare
   room comes mostly from the m-block split. That is fine because the parametrized workspace
   test, not the model, guards the budget: a new per-(unit, row) temporary would fail it in
   the binding cases. Suggest correcting the report's "10 to 37%" to "about 8% under the
   budget where it binds" so readers do not over-trust the model.
3. **Groups above the 32 MiB `memo_kde` budget rebuild tiles on every block. Real, minor.**
   See N5 for the same root cause and one fix for both. The threshold, from the report's
   sizes, is about 0.9–1.2M samples per group (182 units with 741k samples count as
   20–26 MiB). Above it, each block repeats round 0's host work: tiling, the 1-D key sort,
   and re-uploading the tiles. That is roughly 10–20 ms plus tens of MB per block.

### New findings

**N5 (Minor). Local tiles compete in the prediction's shared 32 MiB `memo_kde` budget with
the per-chunk position and occupancy caches.**
- Where: `kernel_density.py:1208`, in `_kde_log_density_list`.
- `memo_kde` counts source leaves as well as values. The per-chunk
  `kde_local_position:{start}:{stop}` entry counts the full `position_time` and `position`
  arrays. That is about 17 MB for a 709k-sample 2-D recording in float64. The occupancy
  `kde_log_density:` entry counts the occupancy model's samples and weights (several MB).
- Beside a 20–26 MiB tile entry, either chunk entry overflows the budget. So each chunk's
  position entry evicts the tiles, and the tile rebuild then evicts that chunk's position and
  occupancy entries.
- Costs:
  - tiles are rebuilt once per chunk, which is cheap;
  - a second evaluation of the same chunk loses its cached occupancy density and re-runs it.
    Examples are a checkpointed replay of the last chunk(s), or another state that reads
    positions. That density costs about rows × position samples kernel evaluations. Main kept
    at most about one chunk's entries in 32 MiB, so the loss is bounded by that.
- Groups over budget (concern 3) are never cached and rebuild on every block.
- I did not measure the occupancy loss end to end. The eviction order follows from the LRU
  code (`spike_rows.py:124-149`) and the entry sizes above.
- Fix that covers N5 and concern 3: build the `_GroupTiles` once per
  `predict_sorted_spikes_kde_log_likelihood` call, as a local in the Local branch passed into
  `kde_log_density_rows` (for example a `group_tiles=` argument). Its lifetime is then one
  call: every block of the call reuses it whatever its size, it never competes with the chunk
  caches, and it is freed at return. The remaining cost is one rebuild per chunk (about
  10 ms plus one upload).

**N6 (Minor). The CHANGELOG's main-vs-branch times are measured with round 1's
5,700-row blocks** ("Times on CPU … with 5,700-row blocks"), not with the 23,244-row blocks
this release ships.
- The note that follows gives the shipped 1-D numbers (5.8 and 6.8 s, against main's 13.8 and
  14.3 s).
- The 2-D and 5-unit rows and the first-call numbers are still for round 1's sizing.
- Fix: re-run the alternating main-vs-final benchmark, or label those rows as round 1's
  sizing. The orchestrator's GPU run may replace them anyway.

### Out of scope (code this round did not touch)

- No new items. The earlier item still stands: `_refit_encoding_model` has no caller in `src/`.

### Command run this round

`uv run --no-sync python /private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rev3c/footprint2.py 0`, then `… 1` for x64.
For each case, the script takes the rows and point block from `_local_block_rows` and copies
the models to that block size. It captures the density pass's arguments through
`kde_log_density_rows` with a floor (stubbed, so nothing runs at full size), and prints the
compiled `memory_analysis` total next to `_tiled_pass_bytes`. The numbers are in the N1
table.

---

## Re-review 3 (fix round 3, `860b0549..0517e417`)

Commits:
- `b1fbb829`: build the Local tiles once per call, outside the prediction cache (N5, and
  round-2 concern 3)
- `0517e417`: CHANGELOG times on the final sizing (N6), and the margin wording

I read the round diff (3 files, +22/−39), the implementer's "Fix round 3" section and the
touched code at `0517e417`. I ran nothing this round: the changes are a cache-lifetime
refactor and documentation, and I could settle every claim by reading.

### Verdicts

**Spec compliance: ✅.** Nothing this round changes sizing, results or compile keys. The
report says the `num.py` results are bit-identical to round 2, and that the targeted suite,
golden regression and x64 workspace tests pass.

**Task quality: good; nothing in the code is open.**

Counts this round: **Critical 0, Important 0, Minor 1 new** (N7). N5, N6 and the margin
wording are fixed.

### Status of the open findings

| Item | Status | Evidence |
| --- | --- | --- |
| N5: tiles crowd the shared cache (and round-2 concern 3) | **Fixed** | See the N5 notes below. |
| N6: CHANGELOG times on round 1's sizing | **Fixed** | See the N6 notes below. |
| Margin wording | **Fixed** | The CHANGELOG memory bullet now says "7.6 to 9.4% under the budget where it binds". It says the byte model over-counts by 0.7 to 20%, and that the workspace tests check compiled sizes. Those figures match my Re-review 2 table (233.5–236.6 MiB where the budget binds; model over measured 235.1/233.5 = 0.7% to 120.3/100.6 = 19.6%). The report's correction says the earlier "10–37%" was a margin of the estimate. No docstring stated a margin. |

N5, details:
- `kde_log_density_rows` takes a caller-owned `tiles` dict in place of `spike_time_order`.
  `_kde_log_density_list` fills it on first use, keyed by `(n_dims, *members)`
  (`kernel_density.py`, around l. 1182–1194).
- The Local branch creates one dict per `predict_sorted_spikes_kde_log_likelihood` call
  (`sorted_spikes_kde.py`, `tiles: dict[...] = {}` before `evaluate`) and passes it to every
  block's call.
- The `memo_kde` call and `_GroupTiles.nbytes` (read only by it) are removed. So the tiles no
  longer count against the shared 32 MiB budget, and cannot evict or be evicted by the
  per-chunk position and occupancy entries.
- Groups of any size are built once per call and reused by every block, so the per-block
  rebuild above the budget (concern 3) is gone. They are freed when the call returns.
- Cost left: one build and upload per call (per detector chunk), about 10 ms plus 7–11 MB at
  182 units. That is what I suggested.

N5, checks that pass:
- The key `(n_dims, *members)` is safe for its only caller. The dict lives inside one call,
  every block passes the same `block_models` in the same order, and member index lists are
  unique per group. The docstring states the contract ("calls that pass the same dict with
  the same `models`").
- `_tiled_kde_log_densities` still reads `group.on_device(n_pass_tiles)`. Its per-size device
  cache now also lives one call: the full block size plus at most one ragged size.
- The floor-skip test wraps `kde_log_density_rows` with `lambda *args, log_floor=None, **kwargs`,
  which still passes `tiles=` through.
- `SpikeTimeOrder` is still imported and used elsewhere in `kernel_density.py`, so nothing is
  orphaned.
- `kde_log_densities` (the fit path) passes no dict, so each call builds its own tiles, as
  before round 1.

N6, details:
- The times bullet now gives an alternating main-vs-final benchmark with the 23,244-row blocks:
  two processes each, median of 5. The 1-D, 2-D and 5-unit repeat and first-call numbers all
  match the report's round-3 table. For example, 180 units 1-D: 11.9 and 13.8 s before,
  5.6 and 7.4 s after.
- The round-1 numbers survive only as the labelled note that 5,700-row blocks were 11–14%
  faster in 1-D on this CPU.
- The host-work bullet now says "each predict call builds … once, for all its blocks", which
  matches the new lifetime.

### New finding

**N7 (Minor). No test checks that the tiles are built once per call.** If a later change went
back to building them per block, for example by dropping `tiles=tiles` or recreating the dict
inside `evaluate`, results would be identical and no test would fail; the only symptom would be
round 0's host cost. Fix: in an existing multi-block Local test (such as the isolation test,
which has two blocks), count `_GroupTiles.build` calls with a monkeypatch and assert 1 per
predict call.

### On the GPU result (context, not a finding against this round)

The A100 run of round-2 code shows the first decode at 42–45 s against main's 63–70 s, which is
the goal. The repeat decode is about 12% slower than main: 28.3–30.0 s against 25.5–26.0 s.
Round 3 does not change device work. Its tile rebuild per call adds about 10 ms per chunk on
the host, which is negligible. So the regression is an open item for the breeze run, not a
defect of this round.

From the code, three things could explain a gap of 2.3–4.5 s. I have not measured any of them.
1. Host-serial work per block in 1-D: bracketing keys at about 40 ms per 23k-row block,
   roughly 1.3 s per 709k-bin decode (if j16 is decoded in 1-D).
2. A device-to-host sync per block (`np.array(values)` in `_tiled_kde_log_densities`). It
   stops host work from overlapping device work, which main's fully on-device Local kernel
   never did.
3. At `block_size=300`, the tiled pass runs about 78 sequential point blocks of 298 rows per
   count block, each a `lax.map` over tile batches. That is about 2,400 small sequential steps
   per decode, which may underuse an A100.

Suggested split for the breeze run: time the host side of `kde_log_density_rows` (keys,
copies) apart from the device pass, and compare the repeat decode at `block_size=300` with a
larger `block_size` (or point block). If (1) and (2) dominate, the fix is in the host path.
If (3) dominates, the point block is too small for GPU.

### Command run this round

None. Every claim was settled by reading the diff and the code at `0517e417`.

---

## Re-review 4 (round 4, `0517e417..b7385b90`)

Commits:
- `08b0dbe1`: 1-D bracketing keys searched on the device
- `add190e8`: Local log densities stay on the device; `kde_log_density_rows` returns a `jax.Array`
- `b86f0714`: N7 test
- `b7385b90`: CHANGELOG

I read the round diff, the implementer's "Round 4" section and the touched code at `b7385b90`.
I ran one script in f32 and x64 to check the device key search and its footprint; it is listed
at the end. The coordinator checked the GPU numbers from the run files, so I did not re-measure
GPU.

### Verdicts

**Spec compliance: ✅.** On the A100 with real data, the repeat decode is now at parity with
main: medians 25.0 s against 25.2 s. The first decode is about 23 s faster: median 41.5 s
against 64.4 s. The x64 results are bitwise equal to main's. Every earlier "Done when" item and
binding constraint still holds.

**Task quality: good. Ready to merge.** No Critical or Important finding is open or new.

Counts this round: **Critical 0, Important 0, Minor 2 new** (N8, N9). N7 is fixed.

### Device bracketing keys (`08b0dbe1`)

**Correctness: ✅.** The algorithm is unchanged from round 1's NumPy version: a running count of
where each key falls among the sorted points, then two gathers and an unsort scatter. Only the
search and count moved to the device.

What I checked, in the kernel:
- **Ties and repeats.** `index[j] = #keys with (#sorted points ≤ key) ≤ j`, which equals
  `#keys < p_j`. This is the argument from Re-review 1, and the integer counts are
  order-independent.
- **NaN and inf.** NaN points sort last, both in the host `argsort` and in `jnp.searchsorted`.
  `inf` keys (zero-weight samples) count below NaN points, as in NumPy. The direct test covers
  NaN and ±inf points, infinite keys and ties.
- **The sorted-scatter hint is valid.** `.at[key_model, where].add(1, indices_are_sorted=True)`
  needs indices in row-major order. `key_model` is nondecreasing, and within a model `where` is
  nondecreasing because the keys are sorted with `inf` and then NaN last, and `searchsorted`
  is monotone in the key. No `unique_indices` is claimed, and duplicates exist.
- **Width and empty models.** The count width `n_points + 1` holds `where ∈ [0, n]`. For a
  model with no keys, `clip(pos, 0, -1)` gives −1, so the gather reads a neighbouring model's
  key, and `where(empty, inf, …)` masks it. The all-models-empty case builds `inf` arrays
  without calling the kernel.
- **The unsort.** `.at[:, order].set(...)` is a permutation, so it writes each entry once.

What I checked, at the call site:
- **Padding rows** are edge copies of the last row. With a stable sort they are ties, which
  the count handles exactly.
- **Point dtype.** Host points now stay float64 into `_tiled_kde_log_densities`. The `argsort`
  runs on float64, then the sorted points are uploaded (float32 under x64-off). Rounding is
  monotone, so they stay sorted. The search, the scale and the density pass all see the same
  float32 points, so their inputs are consistent.
- `_kernel_itemsize` uses `jnp.result_type`, which canonicalizes. So float64 host points do
  not change the sizing: itemsize 4 under x64-off.

My check against NumPy at full Local size (180 units of 14–42,000 samples, 1-D, the rows
`_local_block_rows` gives): **0 mismatches** in left and right keys, in f32 and x64, at block
sizes 300 and 10,000. Points were compared at the device dtype. My first attempt compared
float64 host points against float32 keys and showed spurious mismatches; that was the
reference's dtype, not the kernel. #270's mixed-dtype precision test
(`test_batched_1d_scale_keeps_sample_precision_at_other_point_dtypes`: int32 and float16
points, x64 with float32 points) is in the targeted list that passed.

**Memory: ✅.** The key kernel is a separate jit, so it peaks on its own, before the density
pass. Its outputs (left and right) are pass arguments that the byte model already counts. The
workspace test now lowers every distinct key-kernel call in 1-D and asserts its footprint is
within `_KDE_BLOCK_KERNEL_BYTES`, in all four 1-D cases. My measurement (temporaries +
arguments + outputs):

| case | rows | key kernel |
| --- | --- | --- |
| f32, bs 300 | 23,244 | 66.3 + 7.5 + 31.9 = 105.7 MiB |
| f32, bs 10,000 | 9,981 | 60.0 MiB |
| x64, bs 300 | 13,156 | 109.0 MiB |
| x64, bs 10,000 | 4,158 | 62.3 MiB |

All are well under 256 MiB, and far below the density pass at the same rows, since the kernel
holds no tile buffers. It scales with the same `(n_units, n_rows)` arrays as the pass plus
O(n_keys) vectors, so the pass's sizing bounds it too. The persistent device keys (keys plus
each key's model, 8 B per sample) are about 6 MB at 741k samples.

**Compile count.** The kernel's shapes are `(n_points,)`, `(n_keys,)` and `(n_models,)`.
`n_keys` is fixed for a prediction, so it compiles once per block size, like the pass.

### Log densities on the device (`add190e8`)

**Correctness: ✅.**
- When nothing is flagged, `_tiled_kde_log_densities` returns the pass's device values after one
  scalar sync (`bool(jnp.any(needs_log_space))`).
- Otherwise it takes the same host repair path as before. The only change there is that the
  `any` check moved before the copy.
- `kde_log_density_rows` passes one group's array through only when the models are one group
  in order (`members == list(range(len(models)))`). Otherwise it stacks host rows as before.
  Empty input returns a `jnp.empty` of the canonical float dtype.
- The fit path (`kde_log_densities` → `_kde_log_density_list`) still returns per-model rows in
  each model's own dtype.
- `counts if n_padded == n_rows else pad_rows(...)` is a copy removed with no change in
  meaning.

**The 2-D flagged-repair path.** The code is unchanged apart from the early return. Values and
flags go to the host, are repaired, and the result is uploaded once by `jnp.asarray` in
`kde_log_density_rows`. Several tests still exercise it after the change:
- the isolation test (2-D, `6 in repairs`);
- `test_log_floor_skips_repairs_without_changing_the_local_likelihood` (bitwise with and
  without the floor; repairs present);
- the floor bound test.

All of them are in the 511 that passed. On GPU this path is not measured (N9). Per 23k-row
block at 182 units it moves about 16 MiB of values and 4 MiB of flags down, and 16 MiB up,
roughly 3 ms of PCIe, plus the repair kernels, which were device work on main too.

### N7 (`b86f0714`): **Fixed**

The isolation test (two blocks) counts `_GroupTiles.build` calls, through a monkeypatched
classmethod, and asserts 1 per predict call. Per the report, passing a fresh dict per block
fails it.

### Would the tests catch a regression?

- **Key search:** yes. The direct test compares against NumPy, with ties, NaN and inf, and
  models with fewer and more keys than points. The #270 precision test covers mixed dtypes,
  and the Local results tests cover 1-D end to end.
- **Device-resident densities:** a correctness regression in the fast path, such as returning
  unrepaired values, would fail the floor and isolation tests. A performance regression back to
  host round trips would not fail anything. Like N7, that is a performance-only property, and I
  would not add machinery for it.
- **Key kernel memory:** yes. The 1-D workspace cases assert its footprint.

### New findings

**N8 (Minor). Stale docstring summary.** `kernel_density.py:999` still says
"`:func:kde_log_densities` as one host array". The function now returns a `jax.Array`; its
Returns section and the CHANGELOG are already updated. Fix: "as one array, one row per model".

**N9 (Minor, unverified). The 2-D repair path is not measured on GPU.** Its correctness is
covered (see above), and its transfer cost is small: about 3 ms per block, about 0.1 s per
709k-bin decode. Whether repeat-decode parity with main holds for 2-D data with deep occupancy
tails on GPU has not been shown, because the real data is 1-D. Suggest one 2-D GPU decode
before release, if a 2-D dataset is at hand. Not a merge blocker: on CPU, 2-D with tails is
2.5x faster than main.

### Out of scope

No new items. Still open from earlier: `_refit_encoding_model` has no caller in `src/`.

### Command run this round

`uv run --no-sync python /private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rev3c/keys_footprint.py 0`, then `… 1` for x64.
For each block size, the script builds 180 1-D models of 14–42,000 samples and takes the rows
from `_local_block_rows`. It lowers `_bracketing_keys` with those rows and the group's device
keys and prints `memory_analysis`. It then compares left and right against
`np.searchsorted(keys, points)` with the points at the device dtype.
