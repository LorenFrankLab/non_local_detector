# Batch G: discrete state count in one place

Status: DONE_WITH_CONCERNS (concern: the unification is partial, see below)
Branch: refactor/n-states-once (renamed from worktree-agent-a47864654a4963fde; based on 8f709198 = origin/main at start)
Commit: 21122f96 "Derive the minimum discrete state count in one place"

## What changed
Searched `src/` for every derivation of the discrete state count from `state_ind`. There were exactly two:
- `discrete_state_transitions._n_states_from_state_ind` (`max(state_ind) + 1`, used in the stationary expected transition counts function's `n_states = max(...)`)
- `core._validate_hmm_inputs` (`minimum_states = int(state_ind.max()) + 1`)

Added `core._minimum_n_states(state_ind)` and made both call it; removed `_n_states_from_state_ind` (its only caller was the one above). Other `n_states` sites only read a shape/length/attribute or pass an already-resolved count (checkpointed_inference, models, transition_operators, _transition_estimation), so they were left alone.

Why partial: the two sites combine the minimum with the declared count by different rules, and the brief forbids changing error types or messages.
- core: declared (explicit or from matrix) else minimum; a declared count below the minimum raises `ValidationError`.
- discrete_state_transitions: `max(minimum, matrix.shape[-1])`; a square 2-D matrix below the minimum raises `ValueError`, other bad shapes are caught later by `_validate_stationary_discrete_transition_shape`.
Folding these into one resolver would change which error is raised for some bad inputs (non-square, 3-D, 0-d matrices), so only the shared minimum rule is unified. No error message changed.

## Tests
`tests/test_golden_regression.py`, `tests/models/test_stored_artifact_compatibility.py`, `tests/transitions`, `tests/core`: 1556 passed, 2 skipped. ruff check, ruff format --check and mypy clean. Golden and compat data untouched.

## Numerical comparison
Detached worktree of origin/main (8f709198) under /tmp (removed afterwards); `PYTHONPATH` verified to import main's source. Small 2-D recording (61 samples, 100 decode bins, 4 states), `acausal_posterior`, `np.array_equal`:
- sorted, no covariates: identical
- sorted, covariate transitions (`DiscreteNonStationaryDiagonal`, `1 + speed`): identical
- clusterless, no covariates: identical
- clusterless, covariate transitions: identical
All finite. Max abs/rel difference 0 in all four.

## Lines
+19 / -8 in `src/non_local_detector/core.py` and `discrete_state_transitions.py` (includes a numpydoc docstring). No CHANGELOG entry (pure refactor).

## Unrelated notes
None. No tests referenced `_n_states_from_state_ind`.

## Note on location
The harness refused writes to the shared-checkout path, so this report is at the worktree copy of the same relative path (untracked, not committed).
