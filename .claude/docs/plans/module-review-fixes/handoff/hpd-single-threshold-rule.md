# Handoff: hpd-single-threshold-rule

Branch `fix/hpd-single-threshold-rule`, worktree `.claude/worktrees/mrf-hpd`, HEAD `38a0ddc5`. There are two commits on top of `main` (23369aa3). Nothing has been pushed.

Scratch folder (all the scripts and outputs cited below): `.claude/docs/plans/module-review-fixes/scratch/hpd-single-threshold-rule/`

## Commits

1. **`1ed50780` HPD mass thresholds are the boundary bin's own value, from the density rule.** This covers findings B1 and E5.
   - `get_highest_posterior_threshold` now calls `_highest_density_threshold(posterior, coverage)`, where `bin_width=None` means unit widths. The `(x / const) * const` round trip is gone.
   - The mass path sorts the mass directly with `np.sort`. The density path is unchanged: `argsort` plus gathers. Both share the normalisation, the cumulative-sum cutoff and the last-positive-bin fallback, and both return a value of the row.
   - Which quantity a call ranks by is unchanged.
   - Docstrings are updated. The CHANGELOG "Added" line no longer says "return exactly what they did", and a new **Fixed (changes results)** entry follows it.
   - New tests are in `TestHPDThresholdOnUnnormalisedRows`.
2. **`38a0ddc5` Mass-ranked HPD calls reject a coverage outside (0, 1].** This covers finding B2.
   - The coverage check moved into `_highest_density_threshold`, so all four entry points validate it the same way. The four are the threshold, the overlap with and without `bin_width`, and `get_HPD_spatial_coverage(coverage=...)`.
   - `_check_density_coverage` lost its last caller and is deleted.
   - There is a CHANGELOG **Fixed (now raises)** entry, and the "Added" line now says the coverage range applies with or without the new arguments.

## Evidence (before → after, on worktree code)

| Script (scratch copy) | Before | After |
|---|---|---|
| `model-checking.B1.py`, float64 `[[1.5234375, 0.2265625]]` | threshold 0.22656250000000003, mask `[T, F]`, 87.1% held | 0.2265625, `[T, T]` |
| same, float32 `[[1.52734375, 0.22265625]]` | spatial coverage 1.0 | 2.0 |
| same, ties row, coverage 0.8 | 74.1% held | 100%, all 4 bins |
| same, 20k×50 rows short of 95%: uniform×0.3 f64 / f32, Dirichlet×U f64 / f32 | 4.45 / 4.32 / 3.20 / 4.09% | 0.00% in all four |
| `model-checking.B1_detector.py`, per-state slices | Continuous 1.05%, Fragmented 4.52% one bin (2 cm) short | 0.00%, 0.00% |
| `model-checking.B1_flat_rows.py` | empty region in 5.73% (f64) and 5.53% (f32) of rows | 0%, always 50 bins |
| `b2_all_values.py` (95, 1.5, −1, 0, NaN on 4 entry points) | mass paths returned values | 20/20 raise ValueError; 0.5 and 1.0 unchanged |

The outputs are in `B1_before.txt` / `B1_after.txt`, `B1_detector_before.txt` / `_after.txt`, `B1_flat_before.txt` / `_after.txt`, and `B2_before.txt` / `B2_after.txt`.

The B1 script still reports 0.01% "short" for float32 rows normalised in float32. That figure is the same before and after, and the density path shows it too. The review attributes it to the float32 cumulative sum meeting float32(0.95), not to the round trip, and the new test's bound of `n_bins * eps` covers it.

**Normalised rows (numerical-validation).** `compare_normalised.py` runs the old module (`old_hpd.py`, from HEAD before the change) against the new one. It covers 240,000 row comparisons:
- six generators: Dirichlet(1), Dirichlet(0.1), uniform/sum, Gaussian bumps, flat, and Dirichlet with NaN bins;
- float32 and float64;
- coverage 0.5, 0.8, 0.95, 0.99 and 1.0.

The threshold changed in 0 rows, the largest difference is 0.0, and region membership changed in 0 rows. This meets the brief's target ("identical"). The golden regression does not touch HPD (grep finds no reference), so I did not run it.

**Cost** (`cost.txt`), on a 20,000 × 1,000 float32 Dirichlet array:
- old: 0.25 s, tracemalloc peak 260 MB;
- new: 0.23 s, peak 320 MB.

My first version passed `np.ones(n_bins)` widths. It took 1.02 s with an 800 MB peak, because of the argsort, two gathers and a float64 copy. That is why `bin_width=None` sorts directly. One extra row-sized copy remains at peak. HPD memory and chunking are an out-of-scope finding.

## Tests added, and how each was shown to fail

All of these are in `tests/model_checking/test_model_checking.py`. The red run before any src change is in `red_tests.txt`: 13 failed.

- **`TestHPDThresholdOnUnnormalisedRows::test_threshold_is_the_boundary_bin`** takes three literal rows:
  - the brief's row, expecting exactly 0.2265625;
  - the ties row, expecting 0.056640625;
  - a flat 50-bin row of 0.006074353054532741, which has row sum about 0.30 and was one of the empty-region rows. It expects exactly that value, with every bin in the region.

  Before the fix all three failed, with thresholds 0.22656250000000003, 0.05664062500000001 and 0.006074353054532742.
- **`test_float32_region_keeps_the_boundary_bin`** expects threshold == float32(0.22265625) and spatial coverage 2.0. It failed before.
- **`test_threshold_is_a_row_value_and_region_holds_coverage[uniform|state_slice × float64|float32]`** uses 2,000 × 50 rows. It asserts that the threshold is a value of its row, and that the float64 fraction held is at least `coverage - n_bins*eps(dtype)`. All four cases failed before on the row-value assertion. I also checked separately that the mass assertion alone fails on the old code: 3.3–4.3% of rows are below the bound, with a minimum held fraction of 0.940.
- **`TestGetHighestPosteriorThreshold::test_rejects_coverage_outside_unit_interval[95, 1.5, -0.1, 0, nan]`** covers the threshold and the overlap without `bin_width`. All 5 failed before with DID NOT RAISE.
- **`TestHPDUnequalBinWidths::test_rejects_coverage_outside_unit_interval`** (the `bin_width` paths) now uses the same five values; 95 was added. That path already raised, so the added case passed before as well. It guards the shared check.

No existing test pinned a rescaled threshold, and no existing expectation changed.

## Validation run last

- `uv run --no-sync pytest tests/model_checking`: 250 passed (`model_checking_tests.log`).
- `tests/test_position_dims.py`: 21 passed.
- `ruff check src/` and `ruff format --check src/` pass, as does ruff on the test file.
- The package path was confirmed to be the worktree.

## Not done / concerns

- I did not run the whole suite (not required) or `tests/test_golden_regression.py`, which does not exercise HPD.
- Order of errors in `posterior_consistency_hpd_overlap(..., bin_width=...)`: an invalid width is now reported before an invalid coverage, because the width check runs first and the coverage check runs inside the threshold rule. Tests that pass valid widths are unaffected.
- `get_HPD_spatial_coverage(posterior, hpd_threshold=...)` takes no coverage, so nothing changed there.

## Unrelated problems noticed

None beyond the out-of-scope findings the brief lists: HPD copies and chunking, B4, B5, and the 2-D error message.
