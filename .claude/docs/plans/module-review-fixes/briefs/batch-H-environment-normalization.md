# H: Normalize the environment argument once

Branch: `refactor/environment-argument-once`

## Goal
A 2026-11-28 review noted that detectors normalize their `environments` argument in more than one place. That covers turning one `Environment` or a sequence into a tuple, defaulting it, and checking names, types and dimensions.

Find every place this normalization happens: grep `models/`, `environment.py` and `models/_input_validation.py` for where `environments` is converted, defaulted or checked. Make one function do it, called once per entry point.

## Fixed constraints
- **Constructors stay sklearn-compatible:** `__init__` stores parameters as given, and `clone()` round-trips. Normalization happens where it happens now, at fit, predict or property access.
- **Same behaviour,** including errors and messages.
- **Stored models load:** old pickled detectors, whose environments may be stored in an older form, must still load and predict. Run `tests/models/test_stored_artifact_compatibility.py`.
- **Stop if there's no duplication:** if what you find is not really duplicated, because each place normalizes something different, report that and make no change.

## Validation
- Run the tests for detector construction, environment validation and multi-environment models (`tests/models/test_base_initialization.py`, `test_multienvironment*`, and the environment-argument tests).
- Run golden regression and stored-artifact compatibility.
