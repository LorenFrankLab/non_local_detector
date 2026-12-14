## Summary

The mass-ranked highest-posterior-density threshold was computed as `(x / const) * const`, which can land one ulp above the value of the boundary bin and so drop that bin from the region. The row `[[1.5234375, 0.2265625]]` gave a threshold of 0.22656250000000003 and a region of one bin instead of two. Rows that sum to 1 were not affected. Found in a review of the package on 2026-11-19.

There were also two copies of the threshold rule, one for mass ranking and one for density ranking, and they had diverged. Mass ranking now goes through the density rule, so the threshold is always a value of the row.

| On unnormalised rows | Before | After |
|---|---|---|
| Threshold for `[[1.5234375, 0.2265625]]` | 0.22656250000000003 | 0.2265625 |
| 20,000 x 50 random rows whose region holds less than 95% | 3.2% to 4.5% | 0.00% |
| Per-state slices of a two-state detector result losing their boundary bin | 1.05% and 4.52% | 0% and 0% |
| Flat rows with an empty region | 5.5% to 5.7% | 0% |

Also:

- **`coverage` is validated alike on every entry point.** The mass-ranked functions accepted any value (95, 0, NaN) silently while the `bin_width` path raised. An out-of-range coverage now raises `ValueError` on all four entry points.
- **Which quantity a call ranks by is unchanged.** Calls without the density arguments still rank by mass.
- **Cost** at 20,000 x 1,000 float32: 0.25 s before, 0.23 s after; peak memory 260 MB before, 320 MB after.
- **CHANGELOG.** The earlier line saying calls without the density arguments return exactly what they did is amended to say what is true now.

## Tests

- New tests in `tests/model_checking/test_model_checking.py` assert that the threshold equals a value of the row and that the region holds at least `coverage` of the row's mass, on unnormalised rows including the literal row above and a flat row. 13 failed before the change.
- `uv run pytest tests/model_checking`: 250 passed.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Only for rows that do not sum to 1, where the region can gain the boundary bin it was wrongly losing (table above). For rows that sum to 1, 240,000 comparisons of the old code against the new (float32 and float64, coverage 0.5 to 1) show no threshold and no region changed. Invariant checked: every region holds at least `coverage` of its row's mass. No golden or compatibility data is involved.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
