# Handoff: environment-argument-types

Branch `fix/environment-argument-types` in worktree `.claude/worktrees/mrf-env`, based on `fix/bin-edges-and-dilation` (20ec61e1). Not pushed.

Scratch (logs, adjusted repro copies): `.claude/docs/plans/module-review-fixes/scratch/environment-argument-types/`.

## Commits

| Commit | Change |
|---|---|
| 63046fcd | Cherry-pick (`-x`) of abeaff48 from `fix/spatial-input-validation`: `position_range` endpoints are checked with `numbers.Real`, so NumPy scalars are accepted. I resolved the CHANGELOG conflict by adding a "Spatial input checks" section, and renamed its test class (`TestGridDimensionValidation` -> `TestPositionRangeEndpointTypes`) because the old name described other commits on that branch. No other commit from that branch was brought over. |
| 9d5a2ddc | Items A and B. `edge_order`, `edge_spacing` and `position_range` are accepted as a list, a tuple or an array of the right shape, holding any real numbers except bools. All of these forms go through the same validation, and anything else raises `ValidationError`. The values are converted at the point of use: `Environment._linearization_arguments()` gives a list of tuples plus a Python float or a list of floats, and `position_range` reaches `get_grid` as a float64 array. The `contextlib.suppress(IndexError)` in `_calculate_linear_position` is replaced by an explicit stop at the last edge. The docstrings and CHANGELOG are updated. |
| e7a37422 | Item C. An `edge_order` that leaves out a graph edge now raises `ValidationError` at construction, naming the missing edges (for example `edge_order omits track_graph edges [(1, 3)]`). Edges match in either direction. |
| cb1adfb7 | Item D. `_environment_state` writes `infer_track_interior` through the encoder, and `_environment_from_state` reads it back through the decoder. A Python bool or None encodes to itself, so existing files are byte-identical. |

## Where the conversion happens, and why

The fields are **not rewritten** on construction. Everything that uses them converts them in one place.

- **sklearn clone:** `clone` checks that the constructor stores each parameter by identity (`test_sklearn_clone_gives_an_unfitted_copy_of_the_configuration`, and detector clones, which clone their environments). Normalising in `__post_init__` would need an identity-preserving "already canonical" check, which is fragile.
- **Spyglass rows:** a row round-tripped through `vars()` / `get_params()` and `Environment(**row)` keeps exactly what the user passed. A saved model's `config` also decodes to the same types; the encoder keeps tuples, arrays and NumPy scalars.
- **Old pickles:** `__setstate__` does not run validation, so an environment unpickled from an older release keeps the types it was stored with. Because the conversion happens at use, such an environment works without a refit. The test `test_unpickled_environment_with_stored_tuples_decodes_without_a_refit` builds a state laid out the way pre-PlaceGrid releases pickled it, with a tuple `edge_order` and a tuple `edge_spacing`.
- **Same grid for every form:** the converted values are Python floats and float64 arrays, so every form produces the same fitted grid and the same saved grid arrays. `_same_configuration` already compared lists with tuples and arrays with sequences by value, so the "configuration changed" check is unaffected.

The GLM basis (`likelihoods/sorted_spikes_glm.py:680-689`) reads `environment.edge_order` and `edge_spacing` itself. It already handles every form (`tuple(edge)`, `np.ndim(spacing)`), so I left it alone.

## Evidence

Repro scripts were copied to the scratch folder, with the package-path assertion pointed at the worktree.

**Before** (`scratch/.../before.log`):
- B2: a tuple `edge_order`, an ndarray or list-of-lists `position_range` and np.float32 endpoints all raised `ValidationError`. An `edge_spacing` of `(15.0,)` failed in `decoding_position` with `TypeError`. The v0.6.9 row and `Environment(**unpickled.get_params())` both raised `ValidationError`.
- B6: `np.int64(15)`, `np.float32(15)` and `np.array(15.0)` gave edges `0..10, 0..10`. `()` overlaid the edges and `(-5.0,)` gave `5..15`, both silently.
- B7: `KeyError: np.int64(2)` at fit and in `SortedSpikesDecoder.fit`.
- model-format-storage.B2: `TypeError: Object of type bool is not JSON serializable` for both `np.True_` and `np.False_`.

**After:**
- B2 (`after_commit1.log`): every listed form prints `ok`, including the v0.6.9 row, the unpickled `get_params` rebuild, and `decoding_position` with `(15.0,)`.
- B6: every numeric form gives `0..10, 25..35`. `()`, `(-5.0,)` and `[15, 15]` raise `ValidationError`, and the detector fit with `np.int64(15)` succeeds.
- B7 (`after_commit2_B7.log`): `ValidationError: edge_order omits track_graph edges [(1, 3)]` at construction. After that the script itself stops with an `AttributeError`, because it expected construction to succeed.
- model-format-storage.B2 (`after_commit3_mfsB2.log`): `np.True_` and `np.False_` both save and load, and the loaded value is `np.True_` / `np.False_`.

**Bit-identical grids for inputs that were accepted before:** `tests/model_format` (frozen files, cross-platform grid) plus `tests/models/test_stored_artifact_compatibility.py` gave 829/829 passed after commit 1 and 831/831 after commit 3. Logs: `commit1_model_format_compat.log`, `commit3_model_format_compat.log`.

**Release comparison:** the `v0.6.9` tag exists locally. `git show v0.6.9:src/non_local_detector/environment.py` has no validation, `edge_order: Optional[tuple]`, `edge_spacing: Optional[tuple]` and `position_range: Optional[np.ndarray]`, and the same `isinstance(int|float)` expansion with the swallowed `IndexError`.

## Tests added, and how each was shown to fail

- **`tests/environment/test_environment_argument_forms.py` (new, unit, 72 cases).**
  - Covers: 4 `edge_order` forms x 10 `edge_spacing` forms, each checked against the literal edges `0..10, 25..35`, the reference grid (dtype, node table, distances) and the literal linear positions; the `get_params` and pickle round trip; the v0.6.9 row; the unpickled tuples; the invalid forms of each argument; the omitted edge; and 8 `position_range` forms checked against literal edges `arange(-10, 111, 10)` / `arange(-10, 61, 10)` and the reference grid, including dtype.
  - Before the fix, 57 of the 75 selected cases failed (summary in `tests_before_summary.txt`). For example, the np.float32 endpoints case failed with `assert dtype('float32') == dtype('float64')`.
  - The invalid-form cases that already passed were mutation-checked. Letting bools count as real numbers fails the two `bool` cases. Letting `_is_pair` accept any length fails `position_range[triple]` and the two validation tests changed below. Both mutations were reverted, and `git status` was clean afterwards.
- **`tests/model_format/test_scenarios.py::test_track_graph_argument_forms_save_the_same_grid` (integration).** Fits a detector with lists, tuples, arrays and an `np.int64` spacing, then checks the save/load round trip (same state, same posterior) and that the reloaded grids are identical. It failed before with `TypeError` / `ValidationError`.
- **`tests/model_format/test_scenarios.py::test_numpy_bool_infer_track_interior[np.True_, np.False_]`.** Failed before with the JSON `TypeError`.

## Concern: two tests in `tests/environment` were edited, against "pass untouched"

The brief's done-when says `tests/environment` passes untouched. But two tests in `test_environment_validation.py` used exactly the forms item A says to accept as their invalid input:

- `test_edge_order_elements_must_be_tuples` used `[[0, 1]]`.
- `test_position_range_elements_must_be_tuples` used `[[0, 100]]`.

Goal A and "untouched" conflict here, so I followed the goal. I kept both tests' intent (each element must be a pair) and changed the invalid input to a 3-item tuple: `[(0, 1, 2)]` and `[(0, 50, 100)]`. The review report had already pointed at these lines.

`test_edge_order_must_be_list` (input `(0, 1)`) passes unedited: the new hint still contains "list". Its name is now out of date, since tuples are accepted, but I did not rename it.

None of the protected tests (golden regression, stored-artifact compatibility) moved.

## Full suite

See the result at the end of this note.

## Not done / out of scope

- **Duplicate edges in `edge_order`:** the review's fix direction said "covers every graph edge once", but the brief asks only for missing edges, so a duplicated edge still constructs.
- **NaN `position_range` endpoints:** `min >= max` is False for NaN, so they pass validation. This is unrelated to this task.
- **Infinite `edge_spacing`:** passes `ensure_positive_scalar`. Also unrelated.
- **`environment-time.B8` and the float32 position grid dtype:** left for the next task, as the brief says.

## Unrelated problems noticed

- **Repro script B7** crashes with an `AttributeError` once construction refuses the input, because it assumes construction succeeds. Its message is still informative.
- **CI mypy** is strict over `src` (`test_package_build.yml`), so I ran it: `uv run --no-sync mypy` reports success on 93 files.

## Fix round

Base `cb1adfb7`. One commit added: `6ef99ef1` (CHANGELOG only; no `src/` or test change). Logs are in `scratch/environment-argument-types/` with the prefix `fixround_`, plus `full_suite.log` (overwritten by this round's complete run). The package path was confirmed to be the worktree (`.claude/worktrees/mrf-env/src/non_local_detector/__init__.py`). No other pytest or JAX process was running.

### Blocking: no full-suite result, no after-fix count for tests/environment — fixed (evidence added)

- **Full suite**, run once with no other Python running: `uv run --no-sync pytest -p no:cacheprovider > scratch/.../full_suite.log 2>&1`, exit 0. Final line: `================ 7404 passed, 27 skipped in 1092.86s (0:18:12) =================`. No `FAILED` or `ERROR` lines in the log. The skips are 20 `tests/test_public_api.py:70: internal module without __all__`, 1 `CPU flushes subnormal predictions to zero`, and the rest are pre-existing platform skips. So no distant fixture builds a partial `edge_order` or an invalid `edge_spacing`.
- **Targeted suites after the fix** (`fixround_targeted.log`): `tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py` gave `1168 passed in 18.82s`.
- **tests/environment alone:** `337 passed in 2.77s`. `test_environment_argument_forms.py` + `test_environment_validation.py` (the 72 new cases and the two edited tests): `117 passed in 0.33s`.

### Cannot-verify: list of np.float32 spacings, bit-identity — grids differ; recorded in the CHANGELOG (not reverted)

I ran the reviewer's command on the branch (`fixround_float32_spacing_branch.log`) and against `git archive 20ec61e1 src` (the `fix/bin-edges-and-dilation` tip) put first on `sys.path` (`fixround_float32_spacing_base.log`; it printed the base path from `__file__`). Both are float64. The first edge is identical. The second edge differs:

- base:   `0x1.94cccc0000000p+4` ... (25.299999237060547, the float32 sum `np.float32(10.0) + np.float32(15.3)`)
- branch: `0x1.94cccd0000000p+4` ... (25.300000190734863 = `10 + float(np.float32(15.3))`, exact in float64)

The difference is 9.5367e-07 cm (relative 3.8e-08), the same for every bin edge on the second edge. Mechanism: the base runs `counter += track_graph.edges[edge]["distance"] + edge_spacing[ind]` (base `environment.py:2498`). A Python float plus `np.float32` gives `np.float32` under NumPy 2.4.1. The branch converts the spacings to Python floats first.

For graphs from `track_linearization.make_track_graph` (`scratch/.../float32_spacing_make_track_graph.py`, `fixround_float32_spacing_make_track_graph.log`), `distance` is `numpy.float64`. Both branch and base print identical hex values for `[np.float32(15.3)]` and for `[15.3]`. So the Spyglass and `make_track_graph` path is bit-identical. Only a hand-built graph with Python-float distances plus np.float32 spacings changes, and the new value is the exact float64 sum.

What I did, as the reviewer suggested: I added a **Fixed (changes results)** CHANGELOG line giving the measured before and after and who is affected (`6ef99ef1`). I did not revert. **Maintainer:** this is a departure from the brief's "bit-identical for every input accepted before". The old value was a float32 rounding artifact, and keeping it would mean summing in float32 on purpose. Please confirm.

### Minor findings

- **Two edited tests in `test_environment_validation.py` (lines 168, 275):** no change. The edit is needed for goal A, and both tests keep their intent and pass (part of the 117 above). The maintainer should acknowledge it.
- **`test_edge_order_must_be_list` name/assertion:** declined in this round. It is in a test file this round does not touch, and the fix is a rename plus an assertion change (more than one line). The test does still fail if `(0, 1)` were accepted. Suggest a follow-up: rename it to `test_edge_order_of_bare_nodes_is_refused` and assert on `'edge_order[0]'` / `'2-tuple'`.
- **Stale field annotations / two `# type: ignore[arg-type]`:** declined in this round. This round does not touch `environment.py`, and widening three annotations and dropping the ignores is a multi-line change that needs a mypy re-check. Still a valid follow-up.
- **Round-trip test docstring claims "keep the form":** declined in this round, for the same reason (a file this round does not touch, and a two-line assertion). Pickles restore `__dict__` as is, so the claim holds, but the test does not check it. Suggest adding `assert type(unpickled.edge_order) is type(edge_order)` plus a value comparison in a follow-up.
- **np.float32 spacing bit-identity:** settled by the run above. See the previous section.

### Validation

- `uv run --no-sync ruff check src/`: `All checks passed!`. `uv run --no-sync ruff format --check src/`: `92 files already formatted`.
- Full suite and targeted suites: as above. Golden regression and stored-artifact compatibility both passed inside the full run. No protected file or tolerance was touched.
- Worktree clean after the commit (`git status --short` empty).
