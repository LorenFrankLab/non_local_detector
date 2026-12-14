## Summary

Two defects in how the place grid is built, plus value tests for options that had none. Found in a review of the package on 2026-11-19. Stacked on #234 (which is stacked on #229); this branch contains a merge of that one.

- **float32 position.** Without a `track_graph` or `position_range`, a float32 `position` gave float32 bin edges and centers (observed on NumPy 2.4.1). A model saved with `save_model` rebuilds its grid in float64 on load: 38 of 96 centers differed, by at most 1.9e-6, so `predict` on the loaded model raised `ValidationError: Encoding model was fit on a different environment grid`. The grid is now computed in float64 whatever the position dtype.
- **Track-graph node labels.** Bin nodes were numbered from `n_nodes` upward, which assumes the graph's own labels are 0..N-1. With other integer labels the new ids collided with the graph's nodes: labels (1, 2) on a 10 cm edge with 2 cm bins gave centers 3, 5, 7, 9 (4 bins but 5 center rows) instead of 1, 3, 5, 7, 9. Added nodes are now numbered clear of the graph's labels.
- **Value tests.** `fill_holes`, `dilate`, `bin_count_threshold` and the extent of a 2-D grid whose size is not a multiple of the bin size are now checked against literal expected values. Before, a no-op `binary_fill_holes` would have passed the suite.

## Tests

- 34 new tests. Before the fixes, the float32 tests and 16 of the 26 label tests failed. Each of the six interior and grid tests fails when its option is disabled in the source.
- `uv run pytest tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py tests/test_golden_regression.py`: 1,207 passed.
- Not run on NumPy 1.26. The fix casts before any NumPy call, so by reading it does not depend on NumPy's histogram dtype rules; the lowest-dependencies CI job is the check.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

No golden or compatibility data changed.

- **float64 or integer position, or any fit with `position_range`:** grids are bit-identical to before. The frozen saved-model files pass.
- **float32 position:** bin edges and centers move by at most 1.42e-7 times the extent over 200 fits, with no change in the number of bins. A detector pickled after a float32 fit with the old code decodes as it did (posterior difference 0.0).
- **Track graphs labelled 0..N-1 or with strings:** 0 of 220 compared fields differ (centers, edges, node ids, center rows, distances). Other integer labellings get the corrected grid.
- **Saved-model files written earlier** after a float32 fit, or after a fit on a track graph with other integer labels, are still refused on load. They never decoded correctly; the CHANGELOG says to refit.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
