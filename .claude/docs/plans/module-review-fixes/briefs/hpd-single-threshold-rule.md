# Highest-posterior-density regions use one threshold rule

Branch `fix/hpd-single-threshold-rule`, from `main`.

Findings `model-checking.B1`, `model-checking.E5` and `model-checking.B2`, sections in `.claude/docs/reviews/2026-11-19-module-review/model-checking.md` of the main checkout; script `repro/model-checking/model-checking.B1.py`.

## Goal

| Item | Finding | Today | Wanted |
|---|---|---|---|
| A | `B1` | The mass threshold is computed as `(x / const) * const`, which can land one ulp above the boundary bin's value and drop that bin. `[[1.5234375, 0.2265625]]` gives 0.22656250000000003. On per-state slices of a two-state detector result, 1.05% and 4.52% of rows lose one 2 cm bin; flat unnormalised rows get an empty region in 5.5% of cases. Rows that sum to 1 are unaffected. | The threshold always equals a value of the row, and the region holds at least `coverage` of the row's mass. |
| B | `E5` | There are two copies of the threshold rule, mass and density, and they have diverged. | One rule. |
| C | `B2` | The mass-path functions accept any `coverage` (95, 0, NaN) silently; the `bin_width` path raises. | Both paths validate `coverage` the same way. |

The maintainer has accepted that thresholds move by one ulp in the affected rows.

## Suggested approach

From the review: take the threshold from the unnormalised sorted row, or compute the mass threshold with the density function at unit bin widths so there is one rule. Either removes the rescaling.

## Done when

- A test on unnormalised rows asserts that the threshold equals a value of the row and that the region's mass is at least `coverage` of the row's total. It failed before. It includes the literal row above (expected threshold exactly 0.2265625) and a flat row (expected a non-empty region).
- The script shows no row losing its boundary bin on the per-state slices.
- For rows that sum to 1, results are unchanged: report the largest threshold difference against the code before your change over a few thousand random normalised rows (target: identical; hard: region membership identical for every row).
- Item C has a test for each rejected value on both paths.
- `tests/model_checking` passes.

## Constraints specific to this task

- An earlier decision stands: calls without the density arguments keep ranking by mass, and density ranking is an explicit opt-in that cannot be half-applied. Unifying the rule must not change which quantity a call ranks by.
- The CHANGELOG has a line from that earlier change saying calls without the new arguments return exactly what they did. Amend it to say what is true now, and add this fix as "**Fixed (changes results):**" with the measured row fractions and who is affected (unnormalised rows only).
- If an existing test pins a rescaled threshold value that is not a bin of its row, it pins the defect: change only that expectation and explain it in the commit.
- Use the `numerical-validation` skill for the before-and-after comparison.

## Out of scope

- The performance findings on HPD (several full-size copies, no time chunking), `model-checking.B4` and `B5` (overlap and KL consistency), and the 2-D stacked-posterior error message.
