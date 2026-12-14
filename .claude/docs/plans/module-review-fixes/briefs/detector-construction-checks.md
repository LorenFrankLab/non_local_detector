# Detectors refuse three malformed configurations, and accept two argument forms

Branch `fix/detector-construction-checks`, from `main`.

Review reports are in `.claude/docs/reviews/2026-11-19-module-review/` of the main checkout; each finding id below has a section in the named report and usually a script under `repro/<unit>/`.

## Goal

Three configurations currently decode with wrong numbers or fail late. Each must be refused early with a package error that says what is wrong and what to do. Two argument forms that should work currently raise a bare error.

| Item | Finding (report) | Today | Wanted |
|---|---|---|---|
| A | `models-detectors.B2`, `models-support.B1` (models-detectors.md, models-support.md) | A `continuous_transition_types` grid with a short row is accepted; the dense fit leaves the missing block zero and decodes (mean P(Fragmented) 0.0057 against 0.4338). The structured fit raises. A too-long row raises `IndexError`. | Any grid that is not n_states by n_states is refused with the same package error on every path, including `set_params`. |
| B | `models-detectors.B3` (models-detectors.md) | Environments of different dimensionality fit and run the whole decode, then result building raises a NumPy concatenation error. | Refused at `fit`, before any encoding model is fitted, with an error naming the environments and their dimensions. The maintainer decided to refuse this combination, not support it. |
| C | `transitions.B1` (transitions.md) | A covariate transition formula with no intercept (`'0 + speed'`) decodes with transitions that disagree with the fitted matrix (0.25 at speed 0 against 0.75 to 0.95). | Refused when a detector is fitted: where `fit` and `estimate_parameters` build the transitions, for every covariate-driven transition, with the same style of error the smoothness-penalty rule uses. The maintainer decided to refuse no-intercept formulas, not to solve for initial coefficients. **Not refused when a saved detector is loaded** (maintainer's ruling, 2026-11-19): `make_state_transition`, where the smoothness check lives, also runs on unpickle (`models/_persistence.py`) and in `load_model` (`model_format/_detector.py`), so the check must not live there. A detector already fitted with such a formula still unpickles, loads with `load_model` and decodes exactly as before, with no warning. Calling a transition class directly is unchanged. |
| D | `transitions.B2` (transitions.md) | Covariate transition classes accept list values at construction and fail later in `make_state_transition`. | Any 1-D sequence of numbers works. |
| E | `models-support.B3` (models-support.md) | An integer or NumPy-scalar `discrete_transition_stickiness` raises a bare `TypeError`. | Any real scalar works. |

## Done when

- Each item has a test that failed before your change for the reason above and passes after.
- The reproduction scripts for A (`repro/models-detectors/models-detectors.B2.py`, `repro/models-support/models-support.B1.py`) and C (`repro/transitions/transitions.B1.py`) show the refusal instead of the wrong numbers. For C, the detector part of the script is refused at fit and `'1 + speed'` still gives the configured matrix; the part that calls the transition class directly is unchanged.
- For C, two tests: `fit` and `estimate_parameters` refuse `'0 + speed'`; and a detector fitted with such a formula before the check existed (build it in the test with the check disabled, then pickle it and save it with `save_model`) still unpickles, loads, and gives the same posterior as before saving.
- For valid configurations nothing changes: `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass untouched.
- `tests/models`, `tests/transitions` and `tests/integration` pass, and then the whole suite passes once (new construction-time checks can break distant fixtures; this is the one case where a full run is wanted).

## Constraints specific to this task

- The detectors are scikit-learn estimators. A constructor must store its arguments exactly as given, or `clone` and the `get_params` round trip break, and Spyglass rebuilds detectors from `get_params()`. So raising at construction is fine where the code already does (the review says the row count is checked there), but converting an argument is done where it is used, not in the constructor.
- A stored parameter row with a no-intercept formula will now raise when rebuilt. That is the accepted consequence of the decision; say so in the CHANGELOG entry. A row with an intercept (the default formulas) must rebuild exactly as before.
- `discrete_state_transitions.py` is on the `numerical-validation` list in `CLAUDE.md`. No numbers should change for formulas with an intercept; show that.

## Out of scope

- `models-detectors.B4` (covariates silently ignored when the transition is stationary): needs a decision.
- `Environment` argument types (another task owns `environment.py`).
- Restructuring how the state space or joint transition is assembled.
