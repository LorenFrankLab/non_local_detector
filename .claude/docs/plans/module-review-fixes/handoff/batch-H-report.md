# Batch H: environment argument normalization

Status: DONE (closed with no change; no duplication found).
Branch: refactor/environment-argument-once (created from origin/main 8f709198, no commits).

## Findings (src/non_local_detector, grep of `environments` conversions)
- Defaulting (None -> (Environment(),)), single -> tuple, sequence -> tuple: only in
  `models/base.py::_initialize_environments`, called once, from `__init__` (base.py:567).
  `set_params` goes through the constructor, so it reuses this.
- Name/type/dimension checks are separate, each on a different object and at a different time:
  `_require_labeled_environments` (fit labels vs names), `_require_one_decoding_dimensionality`
  (fitted `environments_`, base.py:1521), `_require_position_columns` / `_warn_if_off_grid`
  (position vs fitted envs). None repeats the normalization.
- `models/_persistence.py:226` `tuple(detector.environments)` is a legacy-unpickle backfill for
  old list-valued, pre-`environments_` models; it must stay (stored-artifact compatibility), and
  merging it with the constructor path would not reduce lines or keep behaviour.
- `_state_space.py:236` builds a tuple of `get_params()` dicts (a fingerprint), not normalization.

Conclusion: the one normalization function already exists and is called once per entry point.
Per the brief's stop condition, no change made. No tests run (no src changes).
Lines removed/added: 0/0. Unrelated issues: none noticed.

Note: the harness refused writing to the main-checkout report path from this worktree-isolated
agent, so this report is at the same relative path inside the worktree.
