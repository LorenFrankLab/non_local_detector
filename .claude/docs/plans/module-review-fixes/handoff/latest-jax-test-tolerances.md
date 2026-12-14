# Handoff: tests pass under JAX 0.12.1 (KDE rounding bound, GLM warning stopgap)

Status: DONE. Branch `test/latest-jax-tolerances` in worktree `mrf-main`, two commits on top of main (23369aa3). Head is `2919cbb0`. Only test files and `CHANGELOG.md` change: `git diff main -- src/` is empty. The worktree is clean.

Scratch (scripts, logs, patches): `.claude/docs/plans/module-review-fixes/scratch/latest-jax-test-tolerances/`.
- `run_latest.sh` runs pytest on the worktree's code under `venv-latest` (jax 0.12.1, numpy 2.5.5, scipy 1.18.1). It works as the diagnosis did: `PYTHONPATH=<worktree>/src:<worktree>`, `NLD_TEST_JAX_CACHE=0`, `PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`.
- `run_project.sh` runs it under the project's own environment (`uv run --no-sync`, jax 0.9.0).
- Both printed a package path inside the worktree.

## Commits

1. `bae63d92` **test: bound blocked-vs-direct KDE differences by their summation rounding**
   - `tests/likelihoods/test_kde_common.py` gets a new helper, `assert_kde_within_summation_rounding(actual, desired, points, samples, std, weights, log_space)`. The four tests call it in place of `assert_allclose(rtol=1e-6, atol=0)`.
   - The bound, entrywise: `1e-6 |direct_j| + 2 eps sqrt(n) T_j`, with eps the float32 epsilon and n the number of samples. `T_j` is the point's float64 weighted KDE of the inputs; this equals its summed |terms| / W, because every term is positive. In log space `T_j` is 1.
   - A comment explains the random-walk rounding model in words. There is no citation: the Higham & Mary reference was not checked, so it is left out.
   - `_gaussian_kde_reference` takes optional `weights` (`np.average`; without weights it computes exactly the `.mean` it computed before). The helper uses it for `T`.
   - It adds a CHANGELOG bullet under "Test suite and CI".
2. `2919cbb0` **test: ignore the GLM convergence warning while the cross-model fixture fits**
   - In `tests/likelihoods/test_likelihood_cross_model.py`, the `cross_model_data` fixture wraps its `fit_registered_backends` call in `warnings.catch_warnings()` with `filterwarnings("ignore", message="GLM Poisson regression may not have converged", category=NumericalWarning)`.
   - The comment gives the reason: the float32 line search stalls at the loss's rounding, and the fits are accurate. It also says when to remove the filter.
   - The filter sits on the fixture, not the module. Pytest marks cannot be applied to fixtures, and this way only the fits are covered, not later tests in the module.
   - It adds a CHANGELOG bullet.

## Evidence

### Failure 1: KDE, before the change
- `venv-latest`: 4 failed, with 128/300, 2/300, 201/1000 and 68/1000 mismatches (`before-kde-latest.log`). The first mismatches print CI's values exactly, e.g. `[16]: 0.08024130761623383 (ACTUAL), 0.08024141937494278 (DESIRED)`.
- Project environment: 4 passed.

### Failure 1: KDE, after the change
Fraction of the bound used, max_j |blocked − direct| / bound_j (`report_bound_usage.py`, logs `after-kde-usage-*.log`):

| test | JAX 0.12.1 (venv-latest) | JAX 0.9.0 (project) | old rtol 1e-6 usage, 0.12.1 |
|---|---|---|---|
| rows_bounded[False] (n=5000) | 0.241 | 0 (bitwise equal) | 4.298 |
| rows_bounded[True] | 0.200 | 0 | 1.168 |
| many_blocks[False] (n=2000) | 0.214 | 0 | 2.497 |
| many_blocks[True] | 0.193 | 0 | 1.853 |

The 0.12.1 numbers match the diagnosis's (0.24, 0.20, 0.21, 0.19).

### The bound still catches a wrong blocked KDE
Three temporary wrong changes were made to `src/.../common/kernel_density.py`. Each was applied to the eager `block_kde` loop, the eager `block_log_kde` loop and the compiled loop `_traced_blocks`. Under each one, all four tests failed at the new comparison in both environments, with the other assertions still passing. Patches: `wrong{1,2,3}-*.patch`; logs: `wrong{1,2,3}-run_{project,latest}.log`.

| wrong change | entries over the bound (rows_bounded F/T, many_blocks F/T) |
|---|---|
| 1. last block dropped (slots keep 0 / LOG_EPS) | 44, 44, 8, 8 |
| 2. block boundary one row off (eager: second block starts a row late; compiled: every block shifted by one row) | 64, 64, 1000, 1000 |
| 3. every block's sum misses the last of the n samples | 272, 269–270, 992, 991–993 (worst 28–89x the bound) |

- Each change was reverted with `git apply -R`.
- `git diff --quiet -- src/` reported no change, and the file is byte-identical to a backup taken first.
- At the end, `git diff main -- src/` is empty.

### Failure 2: GLM warning, before the change
I used the diagnosis's method, permuting the fit rows. `permute_glm_rows.py` is a pytest plugin that wraps `sorted_spikes_glm.fit_poisson_regressions` and permutes the design rows, count columns and exposure with `default_rng(seed).permutation`. Both GLM backends reach the fit through that function. `sweep_glm_orders.sh` runs the module once per seed, 0–39.
- `venv-latest` (`before-sweep-latest.txt`): **19 of 40 orders gave 24 setup errors**, the same count as the diagnosis. Final gradients ran from 1.590e-3 to 1.276e-2.
- Seed 35 printed CI's message exactly: "1 of 3 cells (indices [1]) ... 1.753e-03".
- Project environment: seeds 35 and 28 also gave 24 errors, with the same values (`before-cross-model-project-seed*.log`).

### Failure 2: GLM warning, after the change
- All 40 orders pass (24 passed each) under both `venv-latest` (`after-sweep-latest.txt`) and the project environment (`after-sweep-project.txt`). The default order passes in both.
- The filter cannot hide other warnings. `emit_other_warning.py` makes each GLM fit also emit `NumericalWarning("GLM design matrix is rank deficient")`, and that still gives 24 setup errors (`other-warning-project.log`).

### Validation (last runs)
- `tests/likelihoods/test_kde_common.py` and `tests/likelihoods/test_likelihood_cross_model.py`: 93 passed under JAX 0.9.0 and 93 passed under 0.12.1 (`final-run_*.log`).
- `uv run --no-sync ruff check src/ tests/`: all checks passed (ruff 0.17.2).
- `ruff format --check src/ tests/`: 343 files already formatted.
- `mypy`: no issues in 93 source files.

## Tests added and how each was shown to fail

No new test functions. The four KDE comparisons were shown to fail under the three wrong changes above. The fixture filter was shown to stop the warning in the 19 failing orders and to let a different `NumericalWarning` through.

## Not done
- Nothing from the brief is left undone.
- I did not run a "before" sweep of all 40 orders under JAX 0.9. Only seeds 28 and 35 were checked there before the change; all 40 were checked after.

## Concerns
- The √n bound is a probabilistic rounding model, not a guarantee. It has 4x margin on today's kernels. A future kernel that sums very differently could still exceed it, but the worst-case bound would be 22–35x looser and could not catch much.
- The fixture comment's accuracy figure (1.7e-3 nats; the diagnosis's 1.63e-3 worst over 40 orders and 3 cells) and the about-0.2-nat standard error come from the diagnosis's `glm-diagnose-jax0121.json`. I did not recompute them.
- The filter is a stopgap. Users still get the false warning on such fits until the line-search task lands, and that change should delete the filter and its comment.

## Unrelated observations
- None.
