# Tests pass under JAX 0.12.1: a rounding-based KDE comparison, and a stopgap for one GLM warning

Branch `test/latest-jax-tolerances`. Create it in your worktree from `main`. The worktree is checked out detached at `main`, so check `git status` is clean, then run `git checkout -b test/latest-jax-tolerances`. Tests only: this branch changes nothing under `src/`.

## Read first

`handoff/diagnose-latest-dependencies-ci.md`, a diagnosis of both failures, with its scripts and logs in `scratch/diagnose-latest-dependencies-ci/work/`. It also built two scratch environments, `scratch/diagnose-latest-dependencies-ci/venv-latest` and `scratch/diagnose-latest-dependencies-ci/venv-jax0120`. `venv-latest` holds CI's latest-dependency versions (jax 0.12.1, numpy 2.5.5, scipy 1.18.1). Its section 1 says how it ran the worktree's code in them without writing into the worktree; do the same.

## Goal

The maintainer approved both changes below. They are the diagnosis note's option A for failure 1 and its option 1 for failure 2.

**Failure 1: four tests in `tests/likelihoods/test_kde_common.py`.**
- The tests are `test_block_kde_rows_are_bounded_by_kernel_bytes[False]`, `[True]`, `test_block_kde_runs_many_blocks_in_one_compiled_loop[False]` and `[True]`.
- They compare a blocked KDE with a direct one at `rtol=1e-6, atol=0`.
- In jaxlib 0.12.1 the direct call's dot goes to a different kernel and became about 10x more accurate. The blocked path kept the accuracy every version had.
- Replace the comparison with the note's entrywise bound, `rtol 1e-6 + 2 * eps * sqrt(n) * T_j`, where `T_j` is entry j's summed absolute terms; in log space it is `2 * eps * sqrt(n)`. The note found CI's numbers use 24% of it.
- Put the bound in one small helper shared by the four tests, in the style of commit `80c84464` (PR #228), with a comment that explains the rounding model in words.
- The note cites a paper from memory and asks that it be checked before quoting. Do not cite it unless you have verified the reference.

**Failure 2: the cross-model fixture in `tests/likelihoods/test_likelihood_cross_model.py`.**
- The fixture fits the sorted GLM, which can raise the false-positive "GLM Poisson regression may not have converged" `NumericalWarning`; the project's pytest configuration turns it into an error.
- Add a filter for exactly that warning, on that fixture or test module only, not project-wide.
- Give it a comment saying why: the float32 line search stalls at the loss's rounding, and the fits are accurate. A follow-up change to the line search removes the filter.

## Done when

**Under `venv-latest`:**
- The four KDE tests pass.
- The cross-model tests pass in the row orders that failed. The note found summation order decides it; use its way of reproducing the warning.

**Under the project's own environment (JAX 0.9):** the same tests pass.

**The new bound still catches a wrong blocked KDE.**
- Make at least two wrong changes, temporarily, in your worktree's source: for example, drop the last block, or misalign a block boundary by one row.
- Show the four tests fail under each, then revert.
- Confirm `git diff main -- src/` is empty.

**Report** the fraction of the bound used, per test, in both environments.

**Validation:** `tests/likelihoods/test_kde_common.py`, `tests/likelihoods/test_likelihood_cross_model.py`, and CI's three Code Quality commands.

## Constraints specific to this task

- This is a tolerance change, which the maintainer approved for these four tests only. Do not change any other tolerance.
- The warning filter matches the message text, so it cannot hide a different warning.

## Out of scope

- The GLM line-search fix itself, which is the next task on this worktree.
- The XLA-flag option the note describes.
