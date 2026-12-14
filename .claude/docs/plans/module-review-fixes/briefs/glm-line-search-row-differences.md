# The GLM line search accepts a step on the summed per-row change of the loss

Branch `fix/glm-line-search-row-differences`. Create it in your worktree from the branch now checked out there, `test/latest-jax-tolerances` (the previous task, which adds a temporary warning filter you will remove). Check `git status` is clean and `git branch --show-current` prints that name, then run `git checkout -b fix/glm-line-search-row-differences`. Your diff base is `test/latest-jax-tolerances`.

## Read first

- `handoff/diagnose-latest-dependencies-ci.md`, section 3: the convergence criterion, why a fit stalls, its accuracy against float64, and a prototype of this fix (`scratch/diagnose-latest-dependencies-ci/work/glm_difference_linesearch.py`).
- `handoff/latest-jax-test-tolerances.md`: what the previous task changed.

## Goal

`fit_poisson_regressions` (`likelihoods/sorted_spikes_glm.py`; the note cites lines 972-980 and 1184-1273) runs Newton steps with an Armijo line search. The Armijo test compares two float32 sums of the whole loss. Near convergence the decrease a step brings is smaller than the rounding of those sums (the note measured 9.6e-7 against a rounding σ of 3.8e-6). The search then rejects every step, the fit stops with its gradient above `GLM_GRADIENT_TOL`, and the function warns. Whether a cell ends above the threshold depends on summation order: 17 of the note's 40 orders did. The stalled fits are within 1.6e-3 nats of a float64 solve, so the warning was a false positive, but the fits also stopped short of the tolerance.

Wanted (the maintainer chose the note's option 6): the Armijo test uses the change in loss computed row by row, `y * Δη - w * Δrate`, with `Δη = X @ step` computed directly and `Δrate = rate * expm1(Δη)`, summed in float32. The rounding then scales with the change, not with the loss. The note's prototype converged in 40 of 40 orders.

## Done when

**Find every caller of the changed line search first.** The clusterless mark GLM may share it (`fit_rate_maps`). Say in your handoff note how you checked.

**Convergence over row orders.** On the note's 40-row-order experiment, every fit reaches `GLM_GRADIENT_TOL`, against 23 of 40 before. Report the final gradients.

**Accuracy.** Fits move toward the float64 solution. Report the largest change in log rate against `main` on the cross-model fixture and on the GLM test fixtures; the note expects up to 1.6e-3 nats. Report the largest error against a float64 Newton solve, before and after.

**Unchanged where they should be.** Hard: fits that converged on `main` without stalling move only by float32 rounding. Show the largest change on a fixture that never stalled.

**Remove the stopgap.** Remove the warning filter that `test/latest-jax-tolerances` added. The cross-model tests then pass without it in the row orders that failed, under both `scratch/diagnose-latest-dependencies-ci/venv-latest` and the project environment.

**A test, in the style of the existing GLM tests, that:**
- fails on `main`'s line search on a case where the whole-loss Armijo test stalls; the note's fixture or a smaller one that reproduces the stall;
- passes after the change.

**Validation.**
- The GLM test files, the mark-GLM test files, `tests/likelihoods/test_likelihood_cross_model.py`, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass, then the whole suite once.
- The GLM is used widely, so a change can reach distant tests. Run the suite in pieces with the tool timeout raised, as `constraints.md` says.
- If a protected test moves, stop and report.

**CHANGELOG.** One entry, "**Fixed (changes results):**", with the measured numbers and who is affected: sorted GLM fits, and mark-GLM fits if they share the line search.

## Constraints specific to this task

- `likelihoods/` is on the `numerical-validation` list in `CLAUDE.md`; use that skill.
- `GLM_GRADIENT_TOL`, the iteration limit, the Armijo constant and the warning threshold do not change. Only the quantity the Armijo test compares changes.
- Stored GLM coefficients are arrays, so a pickled or saved model decodes from what it stored. Refitting gives the improved fit.

## Out of scope

- The REML penalty search.
- The MRF fit.
- Anything in the KDE.
