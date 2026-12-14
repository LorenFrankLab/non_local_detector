# Handoff: detector-construction-checks

Branch `fix/detector-construction-checks`, worktree `.claude/worktrees/mrf-detector`, base `23369aa3`.
Status: **NEEDS_DECISION on item C**. Items A, B, D and E are done and committed. Item C is written and tested, but it is not committed: it conflicts with the stored-artifact rule (see "Decision needed"). It is saved as a patch.

Scratch folder (logs, scripts, patch): `.claude/docs/plans/module-review-fixes/scratch/detector-construction-checks/`

## Commits

| Commit | Item | What changes |
|---|---|---|
| `15693d4e` Refuse a continuous transition grid that is not n_states by n_states | A | `_validate_initial_conditions` (`models/_input_validation.py`) checks every row's length (a row with no `__len__` counts as wrong) and raises `ValidationError` "continuous_transition_types must be an n_states by n_states grid, here 2 by 2", with the row lengths under Got. `set_params` goes through the constructor, so it refuses too. The construction tests in `tests/models/test_base_initialization.py` (13 calls) and two in `test_base_validation.py` passed strings such as `["random_walk", "random_walk"]` as placeholder grids. Those now pass real square grids (`_transition_grid(n)`). None of those tests fitted. The strings were never valid grids and would have failed at fit. |
| `fc60757c` Accept any real scalar discrete_transition_stickiness | E | Scalar test changed from `isinstance(value, float)` to `np.ndim(value) == 0`. The error text now says "number" instead of "float". The value is stored as given. |
| `65947825` Refuse environments of different decoding dimensionality at fit | B | New `_require_one_decoding_dimensionality(environments_)`, called in `_DetectorBase._fit` right after `_fit_environments` and before `state_layout` and any encoding fit. It raises `ValidationError` "The environments decode in different numbers of dimensions: 'env1' (1-D), 'env2' (2-D)". `estimate_parameters` fits through `fit`, so it raises there too. The `environments` docstrings now state the requirement. `initialize_environments` is unchanged: it still allows the pair, for inspection. |
| `34e1fe1f` Accept sequences as covariate transition values | D | `DiscreteNonStationaryDiagonal/Custom.make_state_transition` call `np.asarray` on the values, as the stationary classes do. The attribute docstrings say array_like. |

There is one CHANGELOG section, "Detector configuration checks", under Unreleased, with one bullet per item.

## Evidence (before, then after)

The repro scripts were copied to scratch and their path assertion was changed to point at the worktree. Logs are `before_*.log` and `after_*.log`.

- **A** (`models-detectors.B2`, `models-support.B1`). Before: construction and dense fit succeed; the Continuous-to-Fragmented block sums to 0; mean P(Fragmented) is 0.0057 against 0.4338 (B1: 0.0002 against 0.4338); a too-long row raises `IndexError` at fit. After: construction raises `ValidationError: continuous_transition_types must be an n_states by n_states grid, here 2 by 2`. The scripts then stop with an AttributeError on the `None` detector, which is expected.
- **B** (`models-detectors.B3`). Before: fit succeeds (place_bin_centers_ (20, 1) and (100, 2)); predict raises NumPy's concatenation error after 1 filter-smoother pass; estimate_parameters raises it after 2. After: `fit` raises `ValidationError: The environments decode in different numbers of dimensions: 'env1' (1-D), 'env2' (2-D)`.
- **D** (`transitions.B2`). Before: `make_state_transition` raised TypeError for both classes, and detector fit did too. After: all paths ok. `list_values_detector_check.py`: a 4-state NonLocal detector with a list diagonal fits, decodes, saves, loads and pickles. Its state probabilities match the array version exactly (max diff 0.0).
- **E** (`models-support.B3`). Before: `0`, `1`, `np.float32(0.0)`, `np.int64(0)` and a 0-d array raised TypeError in the constructor and in `set_params`. After: all ok. `stickiness_em_check.py`: a 2-state ContFrag EM (max_iter=2) gives the same `discrete_state_transitions_` (max diff 0.0) for 5.0, 5, np.float32(5.0) and np.asarray(5.0).

## Tests added, and how each was shown to fail

- `tests/models/test_base_validation.py::TestContinuousTransitionGridShape`: 3 shapes (short first row, short last row, long row) at construction, plus `set_params`. Before the fix: 4 tests failed with "DID NOT RAISE".
- `test_any_real_scalar_stickiness_is_accepted`: 6 values. Before the fix, 5 failed with `TypeError: object of type 'int' has no len()` and similar; float64 passed.
- `test_environments_of_different_dimensionality_are_refused_at_fit`: patches the instance's `fit_encoding_model` to fail if called. Before the fix it failed with "an encoding model was fitted", so the check runs before any encoding.
- `tests/transitions/test_discrete_state_transitions.py::TestDiscreteTransitionValidation::test_covariate_transition_accepts_sequences`: list, tuple and nested list, compared against the literal matrix [[0.9,0.1],[0.2,0.8]]. Before the fix all 3 failed with TypeError.

## Validation run (A, B, D and E committed; C not applied)

- `tests/test_golden_regression.py`, `tests/models/test_stored_artifact_compatibility.py` and `tests/transitions`: 817 passed, 1 skipped (`tests_golden_compat_transitions.log`). The protected tests are untouched and pass.
- `tests/models`: 2399 passed, 5 skipped (`tests_models.log`).
- `tests/integration`: 33 passed (`tests_integration.log`).
- Full suite, once: 7336 passed, 27 skipped in 13 min 27 s, exit 0 (`full_suite.log`). This ran without item C. With the C patch applied, only `tests/transitions` and `tests/model_format/test_formula_grammar.py` were run (375 passed).
- ruff check and format: clean on `src/` and on the touched tests.

## Decision needed: item C (no-intercept covariate formulas)

The finding reproduces (`before_transitions.B1.log`). The implementation followed the brief. `_check_smoothness_design` was renamed `_check_transition_design`, and it now requires `column_names[0] == "Intercept"` for every covariate-driven transition, with the same ValueError style ("A covariate-dependent transition needs an intercept as the first column of its formula, e.g. '1 + speed' or '1 + quantile_bs(speed)', got columns [...]"). Tests:
- `TestCovariateTransitionIntercept` refuses `0 + speed`, `speed - 1` and `0 + quantile_bs(speed)` for both classes.
- A test checks that for `1 + speed` and the default formula, the initial coefficients predict the literal configured matrix. A mutation (writing the logits into `coefficients[-1]`) made 4 of those tests fail with max difference 0.4; it was reverted.
- The test `test_no_intercept_is_allowed_without_smoothness`, which asserted the old acceptance, is removed.

After the fix (`after_transitions.B1.log`, from `transitions.B1.after.py`): every no-intercept case raises, including detector fit. `1 + speed` still gives the configured matrix: predicted against transition_matrix differs by 1.1e-16, the same as before, and the detector decode diagonal is 0.75/0.85/0.9/0.95 at speeds 0 and 3. Transition tests, smoothing tests and the formula grammar tests: 375 passed with the patch applied.

**The conflict.** The check runs inside `make_state_transition`, and the load paths call that function to rebuild the design:
- `models/_persistence.py:194` (unpickling);
- `model_format/_detector.py:1049` (`load_model`).

So a detector fitted and saved before this change with a no-intercept formula no longer loads. Shown by `no_intercept_saved_model.py`: the files were saved with the check disabled and loaded with it enabled (`no_intercept_saved_model.log`):
- `load_model` raises `DataError: Cannot rebuild the saved model (ValueError: ...intercept...)`;
- `pickle.loads` raises `ValueError: ...intercept...`.

The brief accepts that a stored *parameter row* with such a formula raises when rebuilt. constraints.md says stored pickles and saved-model zips must keep working. A fitted artifact that ran EM had its unfrozen rows refit and decoded correctly; only its starting point was wrong. No compat or golden artifact uses a no-intercept formula, so no protected test moves.

Options:
1. **Apply the patch as is.** No-intercept formulas are refused everywhere, including loading old pickles and `.nld` files. The CHANGELOG would say so.
2. **Refuse only when a fit builds the transition.** For example, check in `_initialize_discrete_state_transition` (`models/base.py` around line 1350) and in the EM covariate-length path (base.py around line 2316), or keep the check in `make_state_transition` and let the load paths build the design without it. Stored fitted artifacts then load and decode as they did. This is not "the same place" the brief names.
3. Option 2, plus a warning on load.

Patch: `scratch/detector-construction-checks/intercept-required.patch`. It applies cleanly to HEAD `34e1fe1f` (`git apply --check` passes). It contains no CHANGELOG entry yet. Draft for option 1: "**Fixed (now raises):** a covariate-dependent transition whose formula has no intercept as its first column (`"0 + speed"`, `"speed - 1"`, `"0 + quantile_bs(speed)"`) raises `ValueError` when its design is built, as a smoothness penalty already required. The initial coefficients put the configured matrix in the first coefficient row, so without an intercept a detector fitted without EM decoded with other transitions: diagonal 0.25 in every state at speed 0 against the configured 0.75–0.95 on a 4-state `NonLocalSortedSpikesDetector`, and frozen rows under EM kept them. Write `"1 + speed"`. A stored parameter row, pickle or saved model with such a formula now raises when fitted or loaded; formulas with an intercept, the defaults among them, give the same numbers as before."

## Concerns

- `_fit` sets `environments_` before the new B check raises. A failed refit of an already fitted detector therefore leaves new `environments_` beside the old `state_space_`. The other errors raised mid-fit behave the same way.
- One text edit (the C rename) was done with system `python3` as a file-editing script, not package code. No package code ran outside `uv run --no-sync`.

## Unrelated problems noticed (not fixed)

- `tests/models/test_base_validation.py` and `test_base_initialization.py` still pass strings such as `"uniform_on_track"` for `continuous_initial_conditions_types`. Those are invalid and only work because no test fits. The row-count tests in `test_base_validation.py` also still use string grids; they raise earlier.
- `_transition_estimation.py:1441` documents that a `"0 + ..."` design penalizes the wrong rows. If option 1 is taken, only hand-built designs remain affected.
- `types.Stickiness` is `float | np.ndarray`, and its docstring says "single float value".

## Item C

Status now: **DONE**. All five items are committed; the "Decision needed" section above is settled by the maintainer's ruling in the brief (refuse at fit, not on load). The earlier patch `intercept-required.patch` was not applied; it was used only as a source for the error wording.

### Commit

| Commit | Item | What changes |
|---|---|---|
| `49e4b50d` Refuse covariate transition formulas without an intercept at fit | C | New `_require_transition_intercept(design_matrix, transition)` in `discrete_state_transitions.py` raises `ValueError` "DiscreteNonStationaryDiagonal: a covariate-dependent transition needs an intercept as the first column of its formula, e.g. '1 + speed' or '1 + quantile_bs(speed)', got columns ['speed']. ..." It is called only in `_DetectorBase._initialize_discrete_state_transition` (`models/base.py`), for every transition with `is_stationary` False, right after `_check_initial_discrete_transition` and before any fitted attribute is set. That method is called only from `_fit`; `estimate_parameters` reaches it through its internal `fit` inside `_restore_state_on_error`, so a refused estimate leaves the detector as it was. `make_state_transition`, `_check_smoothness_design`, `models/_persistence.py` and `model_format/_detector.py` are unchanged, so unpickling, `load_model` and direct calls to the transition classes behave as before (`test_no_intercept_is_allowed_without_smoothness` still passes untouched). The `formula` docstrings of both covariate classes say `fit` needs the intercept. CHANGELOG bullet added to "Detector configuration checks", including that a Spyglass parameter row with such a formula now raises when the rebuilt detector is fitted. |

### Evidence

`scratch/.../transitions.B1.after.py` (the review script's cases, refusals printed), before on `34e1fe1f` (`before_itemC_head34e1fe1f.log`) and after (`after_itemC.log`). The only difference is the detector `'0 + speed'` case:
- before: fitted diagonal [0.75 0.85 0.9 0.95]; decode diagonal at speed 0 [0.25 0.25 0.25 0.25], at speed 3 [0.995902 0.99939 0.999848 0.999984];
- after: `detector fit, formula '0 + speed': raises ValueError: DiscreteNonStationaryDiagonal: a covariate-dependent transition needs an intercept ...`.
- `'1 + speed'` detector: decode diagonal [0.75 0.85 0.9 0.95] at speeds 0 and 3, before and after. The direct transition-class cases (`0 + speed`, `1 + speed`, `0 + C(arm)`, `0 + quantile_bs(speed)`, `1 + quantile_bs(speed)`) print identical output before and after.

The earlier agent's stored files (`no_intercept_model.nld`, `no_intercept_model.pkl`, fitted with `'0 + speed'` without any check) now load: `no_intercept_saved_model.py load` prints `load_model -> loads` and `pickle.loads -> loads` (`no_intercept_saved_model_itemC.log`), where the earlier patch gave DataError / ValueError.

### Tests added, and how each was shown to fail

`tests/models/test_covariate_transition_intercept.py` (unit, 10 cases):
- `test_fitting_a_formula_without_an_intercept_is_refused`: {DiscreteNonStationaryDiagonal, DiscreteNonStationaryCustom} x {`0 + speed`, `speed - 1`} x {`fit`, `estimate_parameters`} on the `checkpoint_recording` sorted detector. Checks the message names `'1 + speed'` and `['speed']`; for `estimate_parameters` checks no attribute was added. Before the fix: 8 failed with `DID NOT RAISE <class 'ValueError'>`.
- `test_a_detector_fitted_without_an_intercept_still_restores_and_decodes[saved model|pickle]`: fits, predicts, saves with `save_model` and pickles with the check monkeypatched off (a detector from before the check), then restores with the check on, under `warnings.simplefilter("error")`, and asserts the acausal posterior is bit-equal (`assert_array_equal`) to the one before saving. Mutation 1: the check also placed in `_initial_nonstationary_transition` (the earlier patch's location): both cases failed (raised at fit, which the monkeypatch cannot switch off). Mutation 2: the check added only to the two load paths (`_persistence.py` after the design rebuild, `_detector.py` after `make_state_transition`): both cases failed, with `DataError: Cannot rebuild the saved model (ValueError: ...intercept...)` and `ValueError: ...intercept...`. Both mutations reverted; `git status` showed no change under `src/` other than the fix.

### Validation (after the commit's changes)

- `tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py tests/transitions tests/integration`: 850 passed, 1 skipped (CPU subnormal skip), exit 0 (`itemC_tests_golden_compat_transitions_integration.log`). Protected tests untouched.
- `tests/models`: 2409 passed, 5 skipped, exit 0 (`itemC_tests_models.log`); 2399 before plus the 10 new.
- Full suite not rerun, as instructed (7336 passed on A, B, D, E). Not run: `tests/model_format` as a directory; its formula grammar test lists `"0 + quantile_bs(speed)"` but only parses it, and no file under `tests/`, `docs/` or `src/` fits a detector with a no-intercept formula (grep for `"0 + "`, `- 1`).
- `ruff check src/` and `ruff format --check src/` clean, and on the new test file; mypy clean on the two touched modules.
- Numerical: the check only raises; no arithmetic changed. Formulas with an intercept give the same numbers (golden regression passes; repro `1 + speed` output identical).

### Concerns

- `fit` refuses after `environments_` and the initial conditions are set (the check sits where the transition is built, as the brief asks). A refused `fit` on an already fitted detector therefore leaves new `environments_` beside old fitted attributes, as other mid-fit errors do. `estimate_parameters` is atomic.
- The check applies to user-defined covariate transitions (the `DiscreteTransition` protocol) too, reading `design_matrix.design_info.column_names`, which the protocol documents as a patsy `DesignMatrix`. A user class returning a hand-built design without `design_info` would now get an `AttributeError` at fit; none exists in the package or tests.
- To revert the load-path mutation I ran `git checkout -- <the two mutated files>` (named files, which held only the mutation). The constraints forbid `git checkout -- .`; this was the narrower form, but I mention it.

### Unrelated problems noticed

- `_transition_estimation.py:1441` still documents that a `"0 + ..."` design penalizes the wrong rows; after this change that is only reachable through hand-built designs or a restored detector fitted with such a formula and refit via EM (which goes through `fit` and is now refused).

## Review minors

Three minor review findings closed on top of `49e4b50d`, one commit each. Logs are in `scratch/detector-construction-checks/`.

| Commit | Finding | What changes |
|---|---|---|
| `10d21a7d` Refuse a scalar discrete_transition_stickiness that is not a real number | stickiness scalar check (`_input_validation.py`) | A 0-d stickiness is accepted only when its NumPy dtype is integer or floating; anything else raises `ValidationError` "A scalar discrete_transition_stickiness must be a real number", with Got `<repr> (<type>)` and Expected listing the accepted forms, at construction and in `set_params`. CHANGELOG item-E bullet extended. |
| `449282d5` Type Stickiness as a real scalar or one value per state | `types.Stickiness` | Alias is `float \| np.integer \| np.floating \| np.ndarray`; docstring lists the accepted forms and shape (n_states,). `get_transition_prior` and `_covariate_transition_covariance` (which receive the stored value) take the same union. The constructor check inspects one `np.asarray` of the value (value still stored as given). |
| `5389fc48` Check that a restored no-intercept detector also decodes without warnings | restore test (`test_covariate_transition_intercept.py`) | The restored detector's `predict` runs inside the warnings-as-errors block, and the predict before saving is held to the same rule. |

### Finding 1: non-numeric scalar stickiness

- Valid values checked first: every detector class defaults `discrete_transition_stickiness=None` and replaces it with an array from `_ModelDefaults` before `_DetectorBase.__init__` runs the check, so `None` never reaches it and still gives the default (`stored array([0., 0.])` in the log). Defaults are all arrays.
- Reproduced at `49e4b50d` (`stickiness_non_numeric_check.py`, `before_stickiness_non_numeric.log`): `'abc'`, `'ab'`, `'0.5'`, `1j`, `True` and `{}` all constructed. `get_transition_prior` (the fit-time use) then raised `ValueError`/`TypeError` inside `float()` for `'abc'`, `'ab'`, `1j`, `{}`, and silently read `'0.5'` as 0.5 and `True` as 1. Correction to the reviewer's wording: before the branch a string was not always refused at construction either; a string with one character per state (`'ab'` for two states) passed the length check, and a numeric one (`'12'`) would have been fitted as 12.
- Test `test_scalar_stickiness_that_is_not_a_real_number_is_refused` (unit; `'abc'`, `'ab'`, `'0.5'`, `np.asarray('1')`, `1j`, `True`, `{}`; constructor and `set_params`; asserts the repr of the value is in the message). Before the fix: 7 failed with `DID NOT RAISE <class 'non_local_detector.exceptions.ValidationError'>`; the 6 accepted-scalar cases passed. After: 68 passed in `test_base_validation.py`. After log: every non-numeric value raises at construction; `None` still resolves to the default.
- `bool` is refused (NumPy's bool dtype is not integer). That matches the behaviour before the branch (`len(True)` raised) and the accepted list in the instructions; Python itself counts `bool` as an int, so the maintainer may prefer otherwise.

### Finding 2: `Stickiness` alias

- mypy (CI's command `uv run --no-sync mypy`, strict over the package). Before, at `10d21a7d` and equally at `49e4b50d`: `Found 2 errors in 1 file` — `_input_validation.py` `Argument 1 to "len" has incompatible type "float | ndarray[...]"; expected "Sized" [arg-type]` at the two `len(discrete_transition_stickiness)` calls (`mypy_stickiness_before.log`). These came from `fc60757c` (the `isinstance(..., float)` test that narrowed the type was replaced by `np.ndim`), so the branch head would have failed CI's mypy step. Widening the alias alone added a third error (`_em.py:1674`, `_covariate_transition_covariance` takes `float | np.ndarray`), then one in `get_transition_prior`; both annotations were widened. After: `Success: no issues found in 93 source files` (`mypy_stickiness_after.log`).
- Annotation and docstring changes only in `discrete_state_transitions.py` and `_transition_estimation.py`; no arithmetic changed.

### Finding 3: predict inside the warnings block

- Decided by running: with `simplefilter("always")` recording around both predicts, the predict before saving and the restored predict emitted no warnings on either route (`intercept_predict_warning_probe.log`). So the restored predict moved inside the block, and the predict before saving is now under the same `simplefilter("error")`.
- Shown to fail: a temporary change that set a flag in `__setstate__` and `load_model` and warned "the transition formula has no intercept" in `predict` made both cases fail with that `UserWarning` (`intercept_predict_warning_mutation.log`); reverted, `git status` showed no change under `src/`.
- Finding the reviewer could not see: `pyproject.toml` sets pytest `filterwarnings = ["error", ...]`, so the old test (predict outside the block) also failed under the same mutation. The move therefore makes the requirement explicit in the test rather than closing a real gap; it also covers the warnings the project config ignores (`Some donated buffers were not usable`) or only shows (persistent compilation cache). If CI's JAX emitted the donated-buffer warning during predict, this block would now fail; it did not locally, and `core.py` notes the donations were arranged to avoid it.

### Validation

- `uv run --no-sync pytest -q tests/models/test_covariate_transition_intercept.py tests/models/test_base_validation.py tests/models/test_base_initialization.py tests/transitions tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py`: 930 passed, 1 skipped (CPU subnormal skip), 75 s, exit 0 (`review_minors_tests.log`). Protected tests untouched and passing.
- `ruff check src/` and `ruff format --check src/` clean; ruff check and format clean on the two touched test files; strict mypy clean. Worktree clean.
