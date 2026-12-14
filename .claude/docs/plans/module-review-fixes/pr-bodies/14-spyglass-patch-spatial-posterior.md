## Summary

The Spyglass companion patches in `docs/spyglass_migration/` build the posterior that the sorted-spikes and clusterless `get_ahead_behind_distance` read with

```python
posterior = results.acausal_posterior.unstack("state_bins").sum("state")
```

Local and No-Spike have NaN position levels in `state_bins`. A plain `unstack` puts their probability on the last grid bin (pandas 3.0.0, xarray 2026.1.0), so wherever those states hold most of the probability, the MAP position is that bin.

- **2-D example:** a simulated non-local decode with mean P(Local) 0.89. The MAP was the last x and last y bin, which is off the track, in 100% of time bins, a median 38.6 cm from the animal.
- **1-D example:** on a track graph with mean P(Local) 0.93, the mental position was the track's last bin in 100% of time bins, and the ahead/behind distance a median 47.4 cm.

**The fix.** The four added lines (two per patch) now read `posterior = analysis.get_position_posterior(results.acausal_posterior)`.
- `get_position_posterior` keeps the position-less states off the grid.
- 2-D: the MAP is now never the last bin, a median 10.1 cm from the animal.
- 1-D: the median distance is now 3.7 cm.
- A result whose states are in more than one environment now raises, as `get_position_posterior` does, instead of having their positions summed.
- Where Local or No-Spike dominates, the MAP, and so the distance, is that of the non-local content, as with the package's own `maximum_a_posteriori_estimate` and `get_trajectory_data` on raw results. It does not follow the animal in those bins, so gate such distances by the non-local states' probability. Counting Local's probability at the animal's position instead would be a new package convention, so it was left out of this patch.

**Scope**
- Only `+` lines change; Spyglass's own (`-`) lines and the hunk headers do not. Both patches pass `git apply --check` against pre-images rebuilt from their hunks, which match main's.
- The 2-D ahead/behind call that #243 edits is untouched; a three-way merge with #243's version has no conflicts.
- #243's `test_spyglass_2d_ahead_behind_call_with_a_stored_model` copies the old line by hand. Whichever PR merges second should update that copy.

## Tests

- New `test_spyglass_patch_posterior_map_follows_the_animal` in `tests/test_analysis_posterior.py`. It reads each patch's added `posterior = ...` line and evaluates it on a Local-dominated 2-D decode. It fails with main's patch lines (MAP on the last bin in 100% of bins) and passes with the new ones.
- The patched line works on all 24 stored results files in `tests/compat_data` (v0.5.0 to v0.6.9 and the main snapshots).
- `tests/test_analysis_posterior.py` and `tests/test_analysis_distance.py`: 90 passed. The patches' own Spyglass tests need a Spyglass checkout and were not run.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [ ] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

The package is unchanged (`git diff main -- src/` is empty). Spyglass installations with these patches applied get the corrected distances.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
