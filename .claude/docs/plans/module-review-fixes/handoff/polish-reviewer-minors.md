# Handoff: polish-reviewer-minors

Scratch (logs, wrong-change outputs, mypy outputs): `.claude/docs/plans/module-review-fixes/scratch/polish-reviewer-minors/`.
Each run used `uv run --no-sync`, and before each I checked that `non_local_detector.__file__` was inside the worktree. Nothing was pushed. Every worktree is clean and on the branch the brief names.

## Commits

| Item | Branch | Commit | What it changes |
| --- | --- | --- | --- |
| a | fix/environment-argument-types | dcfa3cb4 | `test_edge_order_must_be_list` is renamed `test_edge_order_of_bare_nodes_is_rejected_at_its_first_edge`. It keeps the input `(0, 1)` and asserts `"edge_order[0] must be a 2-tuple"`, the rule that rejects it, instead of `"list"`, which matched only the hint. |
| b | fix/environment-argument-types | 500efc20 | The field annotations now cover every accepted form: `edge_order: Sequence[Sequence[Any]] \| np.ndarray \| None`, `edge_spacing: _RealNumber \| Sequence[_RealNumber] \| np.ndarray \| None`, `position_range: Sequence[Sequence[_RealNumber]] \| np.ndarray \| None`, with a module alias `_RealNumber = float \| np.integer[Any] \| np.floating[Any]`. No `type: ignore` was removed (see below). |
| c | fix/environment-argument-types | 342f4d4e | The round-trip test now asserts the type and value of `edge_order` after `get_params` and after a pickle (for an array, the dtype too), and that `edge_spacing` is still the tuple `(15.0,)`. The docstring's claim held. |
| d | fix/environment-argument-types | 9a3032a7 | CHANGELOG: the 9.5e-7 cm shift is 2^-20 cm, half the float32 spacing of 1.9e-6 cm at 25.3 cm (it comes from rounding the sum to float32). The old text called it one ulp. |
| merge | fix/environment-grid-dtype-and-labels | e79f0c56 | `git merge --no-edit fix/environment-argument-types` merged without conflicts (auto-merged CHANGELOG.md and environment.py). |
| e | fix/environment-grid-dtype-and-labels | a68d62d5 | CHANGELOG: the float32-position entry now says the float32 edges and the measured shifts were observed on NumPy 2.4.1, and that NumPy 1.x was not run. |
| f | perf/kde-padding-row-flags | f4939d16 | CHANGELOG: the label `**Fixed (performance):**` becomes `**Changed:**`, the label the file gives its earlier performance changes ("Faster clusterless KDE likelihood step", "Faster compilation of clusterless spike sums on GPU", "Faster grid setup for Cartesian environments"). The blank line after the entry, which made the list loose, is removed. The numbers are unchanged. |
| g | perf/sorted-kde-default-block-size | d02acffb | CHANGELOG: each count now states the size it was measured at. Fit: 1,667 -> 16 steps per batch of 16 neurons, at 10,000 bins and 4,096 spikes per neuron. Local predict: 140 -> 2 KDE blocks per neuron in each spike-count block, with 300 neurons (13,952 time bins per count block) and 4,096 spikes per neuron. The sizes come from `scratch/sorted-kde-default-block-size/counts_before.log`, `counts_after.log` and `E1_counts.py`. The label is `**Changed:**`, as in f. |
| h | fix/movie-frames-and-plot-units | a5eeb338 | CHANGELOG: the movie renders in up to 4 chunks of `ceil(n_frames / 4)` frames, and the frame that was wrong is the first of every chunk after the first. That is up to 3 frames, and which ones depends on the movie's length: 1000/2000/3000 of 4,000 frames, 2 and 4 of 5, 1 of 2. |
| i | fix/movie-frames-and-plot-units | 10852cfa | `make_single_environment_movie` resolves `frame_rows` right after the row-count check. If the slice selects no rows it raises `ValidationError("make_single_environment_movie: time_slice selects no rows")`, with Expected, Got (the slice repr) and a Hint. Also in this commit: the Raises docstring, one CHANGELOG sentence, and a new 3-case test. |
| j | test/reference-values | none | Skipped: every parametrization already fails under the wrong change (see below). |

## Evidence

**a.** The renamed test passes. To show it can fail, I replaced `if not _is_pair(edge):` with `if False:`, and the test failed with `TypeError: 'int' object is not iterable`. I reverted the change, and `git status` then showed no change under `src/`.

**b.** mypy on `src/non_local_detector/environment.py` printed `Success: no issues found in 1 source file` both before the change (`b_mypy_before.txt`) and after it (`b_mypy_after.txt`, which also covers `likelihoods/sorted_spikes_glm.py`, the only other reader of these fields). The config is strict, so unused ignores are reported. To test whether the widening made either remaining `arg-type` ignore unnecessary, I removed both temporarily, and mypy flagged both:
- environment.py:1248 `enumerate(self.position_range)`: the `None` in the union, which `_is_sequence` does not narrow.
- environment.py:1506: the float64 array passed to `get_grid`, whose `position_range: Sequence[tuple[float, float]] | None` signature this item does not touch.

So neither ignore was made unnecessary, and both stay. `tests/environment/test_environment_validation.py` and `test_environment_argument_forms.py` passed (117) with the new annotations. They are evaluated at import, since the module has no `from __future__ import annotations`.

**c.** I made two wrong changes and reverted each:
- `get_params` returning `_edge_order_tuples(edge_order)`: the tuple, list-of-lists and array cases failed (for example `assert <class 'list'> is <class 'tuple'>` and `assert [(0, 1), (1, 2)] == [[0, 1], [1, 2]]`).
- `__getstate__` normalising `edge_order` and turning `edge_spacing` into a list: all 4 cases failed.

**d.** On NumPy 2.4.1, `10.0 + np.float32(15.3)` gives float32 25.299999237, while `10 + float(np.float32(15.3))` gives 25.300000191. The difference is -9.5367e-07, exactly 2^-20. `np.spacing(np.float32(25.3))` is 1.9073e-06 = 2^-19.

**e.** The upper branch's handoff says it ran NumPy 2.4.1 and did not run 1.26. The entry now says only that.

**h.** `[s for s in range(0, n, ceil(n/4))][1:]` gives these chunk starts:

| n | chunk starts after the first |
| --- | --- |
| 1 | none |
| 2 | 1 |
| 3 | 1, 2 |
| 4 | 1, 2, 3 |
| 5 | 2, 4 |
| 6 | 2, 4 |
| 9 | 3, 6 |
| 10 | 3, 6, 9 |
| 4,000 | 1000, 2000, 3000 |

This is the split in `create_parallel_video` with `max_workers=4`, which the movie fixes, and the bug was the mesh built from `isel(time=0)` on each fresh chunk figure (commit 4fe2ebc7). So the old "four or more frames" was wrong in both directions: movies of 2 and 3 frames were affected, and some lengths had only 2 wrong frames.

**i.** I wrote the test before the fix. Before the fix all three cases (`slice(250, 250)`, `slice(600, 700)` on 500 rows, `slice(300, 200)`) failed with `ValueError: cannot reshape array of size 0 into shape (0,newaxis)` (`i_fail_before.txt`). The failure is raised in `maximum_a_posteriori_estimate` (movie.py:120), not at `frame_rows.min()` as the finding guessed. After the fix they pass.

**j.** I ran the brief's wrong change: `per_component` returns `jnp.diag(jnp.diag(full))`. All 5 full-covariance cases failed, including both `test_weighted_full_covariance_m_step_matches_float64_reference` parametrizations: offset 0 with max abs diff 1.44e-3, and offset 1e3 with 3.17e5 (`j_diagonal_only.txt`). Per the brief, I changed nothing. I reverted the change, and `git diff HEAD` is empty.

As extra information I also ran the uncentered estimator the finding mentions: `(X.T * r) @ X / n - outer(mu, mu)`. Both weighted parametrizations passed under it, at offset 0 and at offset 1e3. It was caught by `test_covariance_updates_are_exact_for_tight_distant_components[full]` (max abs 0.51) and `test_covariance_updates_match_centered_reference[100000.0-full]` (max abs 4.0) (`j_uncentered_informational.txt`). So the file as a whole catches it, but the weighted test does not.

## Test output

- **mrf-env** (`fix/environment-grid-dtype-and-labels`, after the merge): `pytest -q tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py tests/test_golden_regression.py` gave **1207 passed** in 21 s (`mrf-env-tests.log`). That equals the 1207 before: I renamed or extended tests and added none.
- **mrf-viz**: `pytest -q tests/visualization tests/models/test_plot_discrete_state_transition.py` gave **78 passed** (75 + 3 new) (`mrf-viz-tests.log`).
- **mrf-tests**: `tests/likelihoods/test_gmm_numerical_hardening.py` gave **71 passed** on the unchanged branch.
- **mrf-kde-perf**: only the CHANGELOG changed; no tests run (per the brief).
- `ruff check src/` and `ruff format --check src/` pass on every branch where I changed source (mrf-env lower and upper, mrf-viz), and ruff passes on the touched test files.

## For the maintainer

- **j:** the weighted test passes under an uncentered (second-moment identity) estimator at both offsets. Its tolerance (5e-6 x max entry) is loose enough for that, at offset 0 as well as 1e3. Two other tests in the file catch it. Tightening this test against that estimator is a decision outside this brief's rule, which is keyed to the diagonal-only change.
- **f/g:** I used `**Changed:**`, which the file uses for earlier speedups. The g entry also fixes behaviour (a params dict without `block_size` fell back to 100). If you would rather label it `**Fixed:**`, as the reviewer of f suggested, it is a one-word change.

## Unrelated problems noticed

- `likelihoods/sorted_spikes_glm.py:681,684` casts `environment.edge_order` to `list[tuple[Any, ...]]` and `edge_spacing` to `float | list[float]`. Those casts are now narrower than the fields. They run correctly, because they iterate rows and use `np.ndim`, but they are a typing claim that is no longer true.
- `get_grid` and `get_n_bins` still annotate `position_range: Sequence[tuple[float, float]] | None`, although `fit_place_grid` passes an array to `get_grid` (hence the remaining ignore).
- The f and g branches both edit the top of `### One-off fixes` in CHANGELOG.md, so merging both will need a trivial CHANGELOG merge. That was already true before this task.
- The merge commit e79f0c56 has git's default message, from `--no-edit` as the brief instructed, and no attribution line.
