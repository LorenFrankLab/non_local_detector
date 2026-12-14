## Summary

Stacked on #235, which is stacked on #234 and #229.

`get_ahead_behind_distance2D` and its helpers in `analysis/distance2D.py` found graph distances and directions with networkx. By default that was one search per time point; with `precomputed_distance=True` it was two all-pairs searches per call. Nothing was cached, although a fitted N-D `Environment` already holds the distances between its bins. Found in a review of the package on 2026-11-19.

**The change:**
- **`environment=` argument.** A new keyword-only `environment=` argument on the public functions that take `track_graph`. With a fitted environment, distances come from its `distance_between_nodes_`.
  - An all-pairs table is only read.
  - A deferred table, which structured and "auto" detectors build, computes one SciPy row per distinct MAP bin. It reads in workspace-sized blocks, so it is not limited by the detector's dense-transition budget.
- **Direction.** The direction is the neighbour `n` of the head bin `a` that minimises `w(a, n) + D[n, b]`. Ties go to the lowest node id.
- **Callers passing only `track_graph` and `edges`.** These keep working, with one SciPy row per distinct MAP bin and no networkx search.
- **`precomputed_distance`.** It now defaults to `None` and has no effect. Passing any value raises a `FutureWarning`.
- **Position binning.** Positions are binned with the module's grid rule as before, so results stay the same. `Environment.get_bin_ind`, which snaps off-track positions, would change them.
- **NaN positions.** A position with a NaN or infinite coordinate now gives NaN on the track-graph path. It used to give a distance from the last grid bin (61.54 cm in the example), 0.0 for NaN against NaN, or inf.
- **Spyglass migration patches.** Both patches in `docs/spyglass_migration/` now pass `environment=classifier.environments_[0]` to the 2-D ahead/behind call. Before, they passed a track graph without `edges`, which raises `ValueError`, so that path did not work. Without an environment or `edges` the call still raises.

Measured with the fastest of 5 runs on a shared machine, so the times are indicative:

| Case | Before: per point | Before: all pairs | After: `environment=` | After: `track_graph` + `edges` |
|---|---|---|---|---|
| 1,764-bin open field, 200 pairs | 0.49 s | 8.76 s | 0.9 ms | 63 ms |
| W track, 1,369 bins, 500 pairs | 0.24 s | 0.34 s | 2.3 ms | 13 ms |

Traced peak memory on the field went from 0.30 MiB (per point) and 25.1 MiB (all pairs) to 0.08 and 5.6 MiB.

## Tests

- **New tests in `tests/test_analysis_distance.py`:**
  - a value test against a brute-force networkx computation on a small grid;
  - tests that a call with an environment, and one with `track_graph` + `edges`, run no networkx search;
  - the `FutureWarning`, and that passing `precomputed_distance` changes no result;
  - NaN positions;
  - a deferred table under a small budget;
  - a track graph smaller than the grid;
  - the migration patches' call, rebuilt with the patches' arguments.
- **Checked against the old code:** run against the previous `distance2D.py`, 39 of the tests fail. Five deliberate breakages of the new code are each caught.
- `uv run pytest tests/test_analysis_distance.py tests/environment tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py`: 714 passed.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

- **Distances:** equal to before within 8.8e-16 relative.
- **Ahead/behind signs:** they change only at exact shortest-path ties, 23 of 200 pairs on the open field and 20 of 500 on the W track. Each one was checked to have at least two shortest first steps, within 2.8e-14, that give the two signs; the old per-point and all-pairs paths already disagreed with each other on 6 of 200.
- **NaN and infinite positions:** these now give NaN (above).

No golden or compatibility data changes.

**Not addressed here:** `distance2D.get_bin_ind` gives C-order flat indices. Grids pickled before 0.5.11 store bins x-fastest (see the CHANGELOG), so for those old models the bins do not line up. The behaviour is the same as before this change.

**CI note:** "Test latest dependencies" fails on every open PR because of JAX 0.12.1, not because of this change; a separate PR fixes it.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
