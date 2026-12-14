## Summary

`Environment` checked `edge_order`, `edge_spacing` and `position_range` by exact Python type. That rejected forms its own docstring and release 0.6.9 accept, and let other forms skip validation. Found in a review of the package on 2026-11-19. Stacked on #229.

- **Accepted forms.** `edge_order` may be a list, tuple or array of pairs; `position_range` may be tuples, lists or an array, with Python or NumPy numbers; `edge_spacing` may be a Python or NumPy number or a sequence of them. Every form fits the same grid. Before, a tuple `edge_order` (the documented type) and an array or list-of-lists `position_range` raised `ValidationError`, so a parameter row holding them could not be rebuilt with `Environment(**row)`.
- **`edge_spacing` validation.** A NumPy integer, an `np.float32` or a 0-d array skipped validation and laid every edge of the linearized track on top of the first: two 10 cm edges with spacing `np.int64(15)` got bin edges 0..10 and 0..10 instead of 0..10 and 25..35, with no error. Every form is now validated the same way.
- **Missing edge.** An `edge_order` that leaves out an edge of the track graph raises `ValidationError` naming the edge when the `Environment` is built. It used to construct and then fail at fit with a bare `KeyError`.
- **Saving.** `save_model` saves a detector whose `infer_track_interior` is a NumPy bool. It raised a JSON `TypeError` after a successful fit.

Values are converted where they are used. The fields keep the form they were given, so `clone`, the `get_params` round trip, parameter rows and environments unpickled from older releases behave as before.

The first commit is a cherry-pick of `abeaff48` ("Accept NumPy scalar endpoints in position_range") from the local branch `fix/spatial-input-validation`; the rest of that branch is not included.

## Tests

- New `tests/environment/test_environment_argument_forms.py` and additions to `tests/model_format/test_scenarios.py`: 75 cases, 57 of which failed before the change.
- `uv run pytest tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py`: 1,168 passed. The frozen saved-model files are among them, so grids for inputs that were accepted before are unchanged.
- Full suite once: 7,404 passed, 27 skipped.
- Two existing tests in `tests/environment/test_environment_validation.py` used a list of lists as their invalid input. That form is now valid, so their inputs became 3-item tuples; what they check is unchanged. A third was renamed and now asserts the rule that is enforced.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Two cases, neither touching golden or compatibility data:

1. **`edge_spacing` given as a NumPy scalar or a tuple.** These used to overlay the edges (see above). They now give the grid of the same Python value.
2. **A list of `np.float32` spacings on a track graph whose `distance` attributes are Python floats.** Positions along the track are now summed in float64, as for every other form. With two 10 cm edges and `edge_spacing=[np.float32(15.3)]` the second edge's bin edges move by 9.5e-7 cm, half the float32 spacing at 25.3 cm. Graphs from `track_linearization.make_track_graph`, which store NumPy float64 distances, give identical grids before and after.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
