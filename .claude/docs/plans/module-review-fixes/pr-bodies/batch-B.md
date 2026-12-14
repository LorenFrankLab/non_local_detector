Tests for behaviour that no test pinned, found by a review of recent changes, plus a cheaper simulator test. Test files only.

## New tests

- **Uniform-Local initial conditions:**
  - A multi-bin Local state's initial conditions pass at 0.99 × `PROBABILITY_SUM_TOLERANCE` relative departure and are refused at 1.01 ×.
  - A Local state whose discrete initial probability is 0 is not checked.
- **A detector whose EM estimated its initial conditions keeps them.** This uses the existing stored ContFrag fit from main 11d9b3de, which predates #282. Its EM-estimated discrete initial conditions are [0.871, 0.129], against the constructor's [0.5, 0.5].
  - Its pickle and its saved-model file both load those values.
  - Its `initial_conditions_` is their product with each state's distribution.

  The existing walk test checks its decode; decoding from the constructor's values instead would move that posterior by up to 4.3e-3. No files were added to `tests/compat_data/`. This is the only stored artifact whose estimated values differ from the constructor's.

Each new test was shown to fail when its behaviour is broken: tightening or loosening the tolerance by 5%, removing the zero-weight skip, resetting the initial conditions on unpickle, or dropping them from the saved fields.

## Cheaper test

`test_sorted_simulation_puts_one_event_in_each_pause` now runs 7 chosen seeds instead of 100: 0.37 s instead of 5.4 s.

- Of seeds 0–199, 29 split off one extra one-sample run near a pause.
- The chosen seeds cover a split before and after the first, middle and last pause, plus seed 0, which has no split.
- With the old logic restored, all six split seeds fail.

## Tests

- 90 passed in the two model and simulator files; 262 in stored-artifact compatibility.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
