## Summary

Three detector configurations decoded with wrong numbers or failed late, and two argument forms that should work raised a bare error. Found in a review of the package on 2026-11-19.

- **Transition grid shape.** A `continuous_transition_types` grid with a short row was accepted: the dense fit left the missing block zero and decoded (mean P(Fragmented) 0.0057 against 0.4338 for the square grid), while the structured fit raised. A row that was too long raised `IndexError`. A grid that is not n_states by n_states now raises `ValidationError` at construction and in `set_params`.
- **Environments of different dimensionality.** A detector with a 1-D track and a 2-D arena fitted and ran the whole decode, then failed while building results with a NumPy concatenation error. It is now refused at `fit`, before any encoding model is fitted, naming the environments and their dimensions.
- **Covariate transition formula without an intercept.** With `'0 + speed'` the initial coefficients put the intercept's logits on the first covariate column, so a detector reported a fitted diagonal of 0.75 to 0.95 but decoded with 0.25 at speed 0. `fit` and `estimate_parameters` now raise and ask for an intercept, as the smoothness penalty already requires. `'1 + speed'` is unchanged.
  - The refusal is at fit only. A detector already fitted and saved with such a formula still unpickles, loads with `load_model` and decodes as before; tests cover both routes.
  - A stored parameter row with a no-intercept formula now raises when it is refitted.
- **Covariate transition values** accept any 1-D sequence of numbers. A list used to construct and then fail in `make_state_transition`.
- **`discrete_transition_stickiness`** accepts any real scalar (Python `int`, NumPy integer and floating scalars, 0-d arrays); an integer used to raise a bare `TypeError`. A scalar that is not a real number, such as a string or a bool, raises `ValidationError` at construction. The public `Stickiness` alias and its docstring say what is accepted.

## Tests

- Each item has tests that failed before the change, in `tests/models/test_base_validation.py`, `tests/models/test_base_initialization.py`, `tests/models/test_covariate_transition_intercept.py` (new) and `tests/transitions/test_discrete_state_transitions.py`.
- The two restore tests for the no-intercept formula also fail if the check is moved to `make_state_transition` or onto the load paths.
- `uv run pytest` (whole suite) at the branch head: 7,353 passed, 27 skipped. `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` are untouched.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

Outputs are unchanged for configurations that fitted correctly before. The configurations now refused used to decode with wrong transitions or fail later.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
