# Fix the reviewers' minor findings that are factual errors, on six finished branches

Six task branches passed review with minor findings left open. This task fixes the ones that leave something untrue in the deliverable: a wrong statement in the CHANGELOG, a test whose name or docstring says the opposite of what it checks, an annotation narrower than what the code documents as accepted, an unhelpful error. It does not reopen any design choice.

The full text of every finding is in `.claude/docs/plans/module-review-fixes/wave-1-result.json` (main checkout): for each task, `review.minor`, `fix.declined` and `re_review.new_minor`. Read the entries for the items below before changing anything. Each branch's own brief is in `briefs/`, and its handoff note is in `handoff/`.

Worktrees are under `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/`. Work through them one at a time, in this order.

## 1. `mrf-env`: two stacked branches

The worktree has `fix/environment-grid-dtype-and-labels` checked out, which is stacked on `fix/environment-argument-types`. Items a to d belong to the lower branch.

On `fix/environment-argument-types` (`git checkout fix/environment-argument-types`):

- a. `tests/environment/test_environment_validation.py`: `test_edge_order_must_be_list` now passes only because the error hint happens to contain the word "list"; tuples are accepted. Rename it and make it assert the rule that is actually enforced.
- b. `src/non_local_detector/environment.py`: the field annotations for `edge_order`, `edge_spacing` and `position_range` are narrower than what the class docstring and CHANGELOG now say is accepted. Widen them to match, and remove any `type: ignore` that this makes unnecessary. `uv run --no-sync mypy src/non_local_detector/environment.py` must not get worse than it is on the branch before your change (record both outputs).
- c. `tests/environment/test_environment_argument_forms.py`: the docstring of `test_track_argument_forms_survive_the_parameter_round_trip` says `get_params` and a pickle "keep the form", but the test never checks the form. Add the assertion (type and value of the field after each round trip); if the claim turns out false, stop and report instead of editing the docstring to match.
- d. `CHANGELOG.md`: the entry about a list of `np.float32` spacings calls the 9.5e-7 cm shift "one float32 ulp at 25.3 cm". Check the arithmetic (float32 spacing near 25.3 is about 1.9e-6) and state it correctly.

Then bring the lower branch's new commits into the upper one. This one merge is authorised for this task: `git checkout fix/environment-grid-dtype-and-labels`, then `git merge --no-edit fix/environment-argument-types`. If it conflicts, stop and report; do not resolve by guessing.

On `fix/environment-grid-dtype-and-labels`:

- e. `CHANGELOG.md`: the float32-position entry states what float32 position "gave" without saying it depends on the NumPy version. Read the finding and the implementer's note on NumPy 1.26 in `handoff/environment-grid-dtype-and-labels.md`, and say only what was established (which NumPy it was observed on).

Validation for this worktree, on the upper branch after the merge: `uv run --no-sync pytest -q tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py tests/test_golden_regression.py` (1207 passed before your change, plus whatever you add).

## 2. `mrf-kde-perf`: two independent branches

- f. On `perf/kde-padding-row-flags` (`git checkout perf/kde-padding-row-flags`): `CHANGELOG.md` uses a label, "**Fixed (performance):**", that no other entry uses. Look at how the file labels earlier performance changes and use that; keep the measured numbers.
- g. On `perf/sorted-kde-default-block-size` (`git checkout perf/sorted-kde-default-block-size`): the `CHANGELOG.md` entry reports the fit's step counts and the Local predict's block counts under one stated size, but they were measured at different configurations. Read the finding and `handoff/sorted-kde-default-block-size.md`, and give each count with the size it was measured at. Use the same label you chose in f if this entry has the same problem.

No tests need to run for f and g (CHANGELOG only). Leave the worktree on `perf/sorted-kde-default-block-size`.

## 3. `mrf-viz`: `fix/movie-frames-and-plot-units`

- h. `CHANGELOG.md`: the entry says the frames at one quarter, one half and three quarters of every movie of four or more frames were wrong. What was wrong is the first frame each worker renders after the first worker; how many frames that is depends on the number of workers and the movie length. Say that.
- i. `src/non_local_detector/visualization/movie.py`: an empty `time_slice` such as `slice(250, 250)` now fails with NumPy's "zero-size array to reduction operation" error. Raise a clear error that says the slice selects no rows. Test first.

Validation: `uv run --no-sync pytest -q tests/visualization tests/models/test_plot_discrete_state_transition.py` (75 passed before your change).

## 4. `mrf-tests`: `test/reference-values`

- j. `tests/likelihoods/test_gmm_numerical_hardening.py`: read the finding about the weighted full-covariance test's tolerance (5e-6 times the largest reference entry) at the large-offset parametrization. Decide by running: temporarily make the wrong change that test is meant to catch (a diagonal-only full-covariance estimator) and see whether every parametrization fails. If one passes, tighten the tolerance for it from the observed agreement, with a comment giving the observed number, and show it now fails under the wrong change. If all already fail, change nothing and say so. Revert the wrong change either way and confirm nothing under `src/` differs from the branch.

Validation: the touched test file passes.

## Rules

`.claude/docs/plans/module-review-fixes/constraints.md` binds this task, with one exception: the single merge authorised in section 1. In particular: `uv run --no-sync` only; one Python process at a time (another agent may be running one); stage files by name; one small commit per item with a plain-sentence subject; read your staged diff before each commit; never push; leave every worktree clean and on the branch named above. `uv run --no-sync ruff check src/` and `uv run --no-sync ruff format --check src/` must pass on each branch you changed source on, and ruff must pass on touched tests.

Not in this task: the HPD error-order finding, the detector branch, and anything not listed above. If an item turns out to be wrong or larger than described, skip it and say why.

## Handoff

Write a note to `.claude/docs/plans/module-review-fixes/handoff/polish-reviewer-minors.md`: for each item a to j, the commit (branch and short hash) or the reason it was skipped, and the test output for the worktrees where tests ran. If that write is refused, return the note as your final message instead.
