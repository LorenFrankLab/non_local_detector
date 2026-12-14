# Diagnosis: why "Test latest dependencies" fails on main's code under JAX 0.12.1

This task changes no tracked file and makes no commits. Its product is a note the maintainer can decide from. Tolerances and convergence criteria change only with the maintainer's approval, which this task does not have.

## What is known

CI's "Test latest dependencies" job resolves the newest release of every dependency. On every open pull request from this review (#234 to #241) it failed. The pull requests change unrelated code; one changes only plotting and one only tests. Main's last scheduled run passed on 2026-11-16.

**Versions.** Between main's passing run and today's runs these changed:

| Package | Before | Now |
|---|---|---|
| jax and jaxlib | 0.12.0.1 | 0.12.1 |
| cloudpickle | 3.1.2 | 3.1.3 |
| narwhals | 2.28.0 | 2.29.0 |

**Failure 1, on all seven runs.** Four tests in `tests/likelihoods/test_kde_common.py`:
- `test_block_kde_rows_are_bounded_by_kernel_bytes[False]` and `[True]`
- `test_block_kde_runs_many_blocks_in_one_compiled_loop[False]` and `[True]`

They compare a blocked KDE with a direct one at `rtol=1e-6, atol=0`. 128 of 300 elements differ, by at most 2.24e-7 absolute and 4.3e-6 relative.

**Failure 2, on three of seven runs.** The runs for #234, #235 and #238 also had 24 setup errors in `tests/likelihoods/test_likelihood_cross_model.py`. #238 changes no source. Those three runs took 30 to 37 minutes where the others took 48 to 55, which suggests faster runner hardware.

The setup fits the sorted GLM, and `fit_poisson_regressions` (`likelihoods/sorted_spikes_glm.py`, about line 1264) raises `NumericalWarning`, which the project's pytest configuration turns into an error:

> GLM Poisson regression may not have converged for 1 of 3 cells (indices [1]): largest final gradient inf-norm 1.753e-03 vs tolerance 1.0e-03

**Logs.** The job logs are saved in `scratch/diagnose-latest-dependencies-ci/ci-logs/`, one per pull request, plus main's passing run. The runner's logs contain literal `^[[..m` colour codes; strip them with `sed -E 's/\^\[\[[0-9;]*m//g'`.

## What to establish

**1. Reproduce both failures locally on main's code, if this machine can.**
- Worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/mrf-main` (detached at main; its project environment holds the locked versions).
- Make a scratch environment under your scratch folder with CI's latest versions (at least jax and jaxlib 0.12.1, numpy 2.5.5, scipy 1.18.1). Run main's code in it without installing into the worktree, for example with `PYTHONPATH` pointing at the worktree's `src`.
- Run the failing tests there and in the worktree's own environment (JAX 0.9).
- This machine is arm64 and CI is x86, so a failure may not reproduce; say which did.

**2. Failure 1.**
- Against a float64 reference, how accurate are the blocked and the direct paths under each JAX version? Is one less accurate, or are both within float32 rounding of the sums they compute?
- Derive an error bound for the comparison from that rounding, entrywise from the sizes of the summed terms, as PR #228 did for the operator products (`git show 80c84464`).
- Report what the bound is on CI's numbers.

**3. Failure 2.**
- What is the GLM convergence criterion: an absolute gradient inf-norm of 1e-3, scaled or not, after how many iterations?
- Why does cell 1 of the test's fixture stop at 1.75e-3: maximum iterations reached, a line search stalled, or poor conditioning?
- Is its solution accurate? Compare with a float64 solve.
- Is the fixture realistic, or a degenerate cell?
- The project's other runs are on CPU with float32 by default; say whether x64 matters here.

**4. Options for each failure, with your recommendation.** Examples, not limits:
- a rounding-based test tolerance;
- a change to the compared computation;
- more solver iterations or a scaled criterion;
- a different fixture;
- a targeted warning filter in the test.

For each option say what it changes for users, if anything. Flag clearly which options change a tolerance or a convergence criterion.

## Rules

- `.claude/docs/plans/module-review-fixes/constraints.md` applies, with one addition. You may create and install into a scratch virtual environment inside your scratch folder, never into the project's `.venv` and never touching `uv.lock`. Use `uv venv` and `uv pip install` with explicit versions.
- One Python process at a time. Small sizes. No edits to tracked files.
- Return status `NEEDS_DECISION`, with the options and the recommendation in `decision_needed` (about 250 words). The full analysis goes in your handoff note.
