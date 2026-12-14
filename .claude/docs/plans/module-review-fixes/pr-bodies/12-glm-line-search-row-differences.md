## Summary

Stacked on #244 (`test/latest-jax-tolerances`); merge that first.

`fit_poisson_regressions`, the Newton solver behind the `sorted_spikes_glm` and `clusterless_mark_glm` encoding fits, accepted a step when the float32 total of its objective went down. Near the optimum a step lowers that total by less than the total's own rounding: on the cross-model fixture, 9.6e-7 against about 4e-6 per second of exposure. In some float32 summation orders every step halving was then rejected, and the cell stopped with its gradient above `GLM_GRADIENT_TOL` (1e-5), sometimes above the 1e-3 warning. This caused the intermittent "may not have converged" errors in the latest-dependencies CI job (3 of 7 runs).

**The fix**
- The Armijo test now uses the objective's change summed row by row: `spikes * (x @ step) - weights * rate * expm1(x @ step)` in float32, with `x @ step` computed directly, plus the penalty's change in float64. Its rounding scales with the change, not with the objective.
- The coefficients stay float32 values (the precision of the sums), and each trial step is judged after rounding. So a step too small to change the coefficients has exactly zero change and is rejected. Without this, high-rate cells ran all 50 Newton steps; the review caught it, with a test that failed first.
- `GLM_GRADIENT_TOL`, the iteration limits, the Armijo constant and the warning threshold are unchanged.
- The stopgap warning filter from #244 is removed.

**Results** (simulated and test fixtures; all fits checked against a float64 Newton solve)
- Cross-model fixture, 40 row orders: before, 34 orders left a cell above 1e-5 and 19 warned (final gradients up to 1.3e-2, log-rates up to 1.6e-3 nats off). After, every cell reaches 1e-5 in every order, within 1.7e-6 nats of float64.
- The 93 fits the GLM, mark-GLM and cross-model tests run Newton steps on:
  - The 47 that stalled now all converge, moving up to 9.3e-3 nats toward float64 (worst error 9.3e-3 before, 3.0e-4 after).
  - Of the 46 that converged before, 7 are bit-identical and 39 move by at most 3.2e-6 nats.
- High rates: one-cell fits at 20 to 2000 Hz never reach the step limit (at most 22 steps) and never warn. 26 of 70 stop at the float32 limit with gradients up to 3.0e-4, within 5.4e-7 nats of float64. The old test warned in 24 of 70. Above about 3000 Hz the nearest float32 intercept can still give a gradient above 1e-3, so such a cell can still warn.
- Speed: 14 device passes on the fixture, against 63 on average. A 75,000-row, 12-cell fit takes 0.87 s instead of 1.27 s.

**Affected:** sorted GLM and clusterless mark-GLM fits, including EM refits of their encoding. Pickled and saved models decode from their stored coefficients, unchanged.

## Tests

- New in `tests/likelihoods/test_sorted_spikes_glm.py`:
  - a fit in 20 row orders that warned in 13 of them and was off by more than 3e-4 nats in 15 on the old line search; now none warn, worst error 1.0e-6;
  - a 1000 Hz intercept-only cell whose optimum sits a quarter float32 spacing from a float32 value: it ran 50 steps on the first version of the fix and stops after 1 now.
- The cross-model module passes without the filter in all 40 row orders, under JAX 0.9.0 and 0.12.1.
- Every test file that reaches the GLM (33 files) passes: 1,402 tests. So do `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`, neither changed; neither uses the GLM.
- The whole suite (7,323 passed, 27 skipped) passed before the fix round's float32-rounding change; the GLM-reaching files were run again after it.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Fitted GLM coefficients, by the amounts above. No golden or compatibility data changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
