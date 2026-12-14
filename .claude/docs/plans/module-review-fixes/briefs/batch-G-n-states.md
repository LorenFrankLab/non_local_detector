# G: Resolve the number of discrete states in one place

Branch: `refactor/n-states-once`

## Goal
The number of discrete states is worked out in two places with separate rules:

- `discrete_state_transitions.py` ~454: `n_states = max(...)`;
- `core._validate_hmm_inputs` (~2399, with `n_states = minimum_states` ~2577).

Find every place the count is derived. Make one function own the rule, and have the other callers use it or receive its result.

## Fixed constraints
- **Same results:** identical behaviour, including error types and messages for bad inputs. Any message that changes must be listed in your report.
- **Pure refactor:** outputs bitwise identical.

## Validation
- Run the tests for discrete transitions, `core` input validation and detector construction: grep `tests/` for `n_states` and `_validate_hmm_inputs`.
- Run golden regression.
