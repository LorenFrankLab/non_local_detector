## Summary

"Test latest dependencies" fails on main's dependency set since JAX 0.12.1, and so on every open PR (#234 to #243). Two separate causes, both in tests; the package is unchanged (`git diff main -- src/` is empty).

**1. Four blocked-KDE tests** (`test_block_kde_rows_are_bounded_by_kernel_bytes`, `test_block_kde_runs_many_blocks_in_one_compiled_loop`, linear and log). jaxlib 0.12.1 runs the direct KDE's dot (300 or 1,000 rows here) on a different CPU kernel that sums in another order, and more accurately: 2.8 to 9.5 times less error against float64 in the measured cases. The blocked path is as accurate as before. The tests compared the two at `rtol=1e-6`, and CI failed at up to 4.3 times that.

- The tests now allow float32 summation rounding, entrywise: `1e-6 |direct| + 2 eps sqrt(n) T`, with `n` the number of samples and `T` each point's summed terms over the total weight (1 for a log KDE). This is the change you approved; it covers only these four tests.
- Under 0.12.1 the differences use at most 24% of the bound (0.241, 0.200, 0.214, 0.193). Under the locked 0.9 the two paths are bitwise equal.
- The bound still catches a broken blocked KDE: dropping the last block, starting a block one row off, or missing one sample per block each failed all four tests in both environments.

**2. A false GLM convergence warning in the cross-model fixture.** In some float32 orders of the fit rows, the GLM's line search stalls near the optimum (a step's decrease is below the rounding of the float32 loss), so a cell stops above the warning's gradient threshold and the fixture errors on the warning. Row permutations reproduce CI's message exactly (19 of 40 orders). The stalled fits are within 1.7e-3 nats of a float64 solve.

- The fixture now ignores that one warning while it fits: matched by message and category, on the fixture only. Any other `NumericalWarning` still fails it (checked).
- This is a stopgap. The stacked PR (line search on per-row loss changes) removes it.

Found in the review's diagnosis of the CI failures on 2026-11-19.

## Tests

- `tests/likelihoods/test_kde_common.py` and `tests/likelihoods/test_likelihood_cross_model.py`: 93 passed under JAX 0.9.0 (project lock) and 93 passed under CI's latest set (JAX 0.12.1, NumPy 2.5.5, SciPy 1.18.1) on arm64.
- All 40 GLM row orders pass in both environments.
- Only an x86 run on CI can confirm the bound usage there; arm64 reproduced CI's KDE values bit for bit.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [ ] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Test tolerances only, for the four tests above. No source, golden or compatibility data changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
