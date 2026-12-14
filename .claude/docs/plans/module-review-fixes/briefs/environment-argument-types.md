# Environment accepts the container and scalar types it documents, and validates them all alike

Branch `fix/environment-argument-types`. It starts from `fix/bin-edges-and-dilation` (open PR 229, which changes `environment.py`), not from `main`; your diff base is that branch.

Review reports are in `.claude/docs/reviews/2026-11-19-module-review/` of the main checkout; each finding id below has a section in the named report and usually a script under `repro/<unit>/`.

## Goal

`Environment` checks some arguments by exact Python type. That rejects forms its own docstring and release v0.6.9 accept, and lets other forms skip validation.

| Item | Finding (report) | Today | Wanted |
|---|---|---|---|
| A | `environment-time.B2` (environment-time.md) | A tuple `edge_order` (the documented type) raises; so do an ndarray or list-of-lists `position_range`. A v0.6.9-style parameter row with a tuple `edge_order` fails in `Environment(**row)`. | Tuples, lists and arrays of the right shape are all accepted and behave identically, for `edge_order` and `position_range`. |
| B | `environment-time.B6` (environment-time.md) | `edge_spacing` given as a NumPy scalar or a tuple skips validation and silently overlays the arms. | Every accepted form goes through the same validation. |
| C | `environment-time.B7` (environment-time.md) | An `edge_order` that omits a graph edge fails with a bare `KeyError`. | A package error naming the missing edge. |
| D | `model-format-storage.B2` (model-format-storage.md) | `save_model` raises a bare JSON `TypeError` when `infer_track_interior` is a NumPy bool. | It saves, and the loaded model equals the original. |

This matters most for Spyglass: parameter rows pass through DataJoint, which is where tuples become lists or arrays and Python scalars become NumPy scalars. The maintainer's rule is that no stored Spyglass row may start failing.

## Prior work to look at first

- `git show abeaff48` ("Accept NumPy scalar endpoints in position_range") on the local branch `fix/spatial-input-validation`. That branch is unreviewed and based on a main 92 commits old. If the commit is right, bring its change over (cherry-pick with `-x` if it applies, otherwise port it and name the commit in your message). Do not bring the branch's other commits.
- Release behaviour: `git show v0.6.9:src/non_local_detector/environment.py`, if the tag exists locally (`git tag --list 'v0.6.9'`); otherwise say in your report that you could not compare.

## Done when

- Each item has a test that failed before and passes after. For A, the test builds the environment from each accepted form and checks the fitted grids are identical to one another.
- The script for A (`repro/environment-time/environment-time.B2.py`, and its table in the report) shows every listed form accepted.
- `tests/environment`, `tests/model_format` and `tests/models/test_stored_artifact_compatibility.py` pass untouched, then the whole suite passes once (construction-time checks can break distant fixtures).

## Constraints specific to this task

- Find out how `Environment` parameters are stored and compared before choosing where to convert: Spyglass round-trips an environment through `vars()` and `Environment(**d)`, saved models encode the parameters as JSON, and a loaded model's rebuilt grid is compared with stored fingerprints (`model_format/_detector.py`). Whatever you choose, an environment built from a list, a tuple or an array must produce the same fitted grid, the same saved file content for the grid, and an equal object after the round trip. State your choice and its reason in the report.
- For every input that was accepted before, the fitted grid is bit-identical to before. The frozen-file tests in `tests/model_format` are the check.
- An environment unpickled from an older release carries whatever types were stored then; it must still work without being rebuilt.

## Out of scope

- The float32 grid dtype and track-graph node labels: the next task on this worktree does those.
- `environment-time.B8` (1-D grids ignoring `fill_holes` and `dilate`) and everything else on `fix/spatial-input-validation`.
