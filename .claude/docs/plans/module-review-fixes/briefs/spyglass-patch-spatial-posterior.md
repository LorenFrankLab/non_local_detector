# The Spyglass migration patches build the position posterior with `get_spatial_posterior`

Branch `docs/spyglass-patch-spatial-posterior`. Create it in your worktree from `main`, not from the branch now checked out there. Check `git status` is clean, then run `git checkout -b docs/spyglass-patch-spatial-posterior main`.

## Goal

The files in `docs/spyglass_migration/` are patches against Spyglass's decoding code. Both of them build the position posterior with

```python
posterior = results.acausal_posterior.unstack("state_bins").sum("state")
```

in two places each: about lines 801 and 1264 of `spyglass-current-explicit-time-grid.patch`, and 610 and 1057 of `spyglass-explicit-time-grid.patch`.

States without a position, Local and No-Spike, have NaN position levels in `state_bins`. A plain `unstack` puts their probability on the last grid bin. The package's `analysis.get_spatial_posterior` exists to avoid this, and its docstring explains it.

The orchestrator checked on the locked versions (pandas 3.0.0, xarray 2026.1.0) with a small 2-D non-local detector result whose mean P(Local) was 0.89. With Spyglass's construction, the MAP position was the last x and last y bin in 100% of time bins. The script is `scratch/spyglass-posterior-check/check.py`; its last part uses the helpers wrongly, so ignore its final error.

Wanted: wherever the patches add these lines, they build the posterior with the package's helper so that the position-less states' probability is not placed on a grid bin.

## How

1. Read every place in both patches where the posterior is built and then used. Check `maximum_a_posteriori_estimate`, the figurl views, and the distance calls. Then choose between `get_spatial_posterior(...).sum("state")`, `get_position_posterior(...)` and something else. The choice depends on what each use needs.
   - Note that `get_spatial_posterior` leaves out the position-less states, so its sum over states does not sum to 1 over position.
   - Say what each use receives before and after.
2. Edit only the lines the patches add (`+`). The `-` lines are Spyglass's own code and must stay as they are.
   - Keep each patch applicable: if a line count changes, update its hunk header.
   - Check the patch still parses, for example with `git apply --check` against a reconstruction of the original lines, or with a patch parser. Say how you checked.
3. Find any test that builds or exercises the patches' code (`git grep -n spyglass_migration tests`; `tests/test_analysis_distance.py` rebuilds one patch call).
   - If one exercises the posterior construction, extend it to assert the MAP is not on the last bin when Local dominates.
   - If none does, add one small test that rebuilds the patches' new posterior lines on a 2-D non-local result and checks the MAP against the animal's position. Show it fails with the old line.
4. Add a CHANGELOG entry in the style the file uses for the migration patches (search it for `spyglass_migration`).

## Done when

- **Patches:** both patches build the posterior with the package helper at every place that used the plain `unstack`, and both still parse.
- **Test:** the test above fails with the old construction and passes with the new.
- **On `check.py`'s data:** report the fraction of MAP positions on the last bin and their median distance from the animal, before and after.
- **Validation:** `tests/test_analysis_posterior.py`, `tests/test_analysis_distance.py`, and CI's three Code Quality commands pass.

## Constraints specific to this task

- Do not change anything under `src/`. The helper already does the right thing.
- Another open branch, `perf/analysis-distances-from-environment-table` (PR #243), edits a different place in the same two patch files: the 2-D ahead/behind call. Do not touch that call.
- The maintainer will raise this with Spyglass themselves. Write nothing for Spyglass, and post nothing anywhere.

## Out of scope

- Spyglass's own repository.
- The figurl views' internals.
