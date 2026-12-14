# Handoff: environment-grid-dtype-and-labels

Worktree `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/mrf-env`, branch `fix/environment-grid-dtype-and-labels`, based on `fix/environment-argument-types` (6ef99ef1). Three commits, not pushed. NumPy 2.4.1 (macOS arm64). Scratch scripts and logs are in `.claude/docs/plans/module-review-fixes/scratch/environment-grid-dtype-and-labels/`.

## Commits

| Commit | Item | What it changes |
| --- | --- | --- |
| 2132ca3b Fit the grid in float64 whatever the position dtype | A | `get_grid` casts `position` to float64 before `get_n_bins` and `np.histogramdd`. Docstring says so. Tests: `tests/environment/test_fit_place_grid_from_edges.py::test_float32_position_fits_the_grid_of_its_float64_values[1,2]`, `tests/model_format/test_round_trip.py::test_a_fit_on_float32_position_decodes_after_loading`. CHANGELOG entry. |
| 179adbca Number added track-graph nodes clear of the graph's own labels | B | `make_track_graph_with_bin_centers_edges` takes new node ids from `count(len(track_graph.nodes))`, skipping ids that are labels of the original graph. The ids are still built as a NumPy int array (`np.array(list(islice(...)))`), the same dtype as `n_nodes + np.arange(...)`. The per-edge `n_nodes = len(...)` update is removed. Docstring notes it. New `tests/environment/test_track_graph_labels.py` (26 cases). CHANGELOG entry. |
| fc58973b Test the inferred interior options and the 2-D grid extent by value | C | New `tests/environment/test_track_interior_options.py` (6 cases). CHANGELOG line (development). No source change. |

## Evidence

### A: float32 position
Before (`before_A_B1.log`): `environment-time.B3.py` gave float32 edges and centres, 38 of 96 centres differing by up to 1.91e-6 from the rebuild, and fingerprint equal False. `loaded.predict` raised `ValidationError: Encoding model was fit on a different environment grid`. `model-format-storage.B1.py` failed the same way for `SortedSpikesDecoder` and `NonLocalSortedSpikesDetector`, 1-D and 2-D.

After (`after_A.log`): both scripts print float64 edges and centres, 0 differing, fingerprint True, and `loaded.predict OK; max abs posterior difference: 0.0`. All five Environment-level cases give the same grid hash: True.

The new tests failed before the fix (`A_fail.txt`: `assert dtype('float32') == np.float64`; the round-trip test raised the ValidationError above). They pass after it.

- **Bit identity (hard constraint).** `bit_identity_check.py` compares the old `get_grid` (no cast) with the new one. Edges, flat edges, centres and shape are dtype- and bit-identical for float64 2-D, int64 1-D/2-D, and float32 with `position_range` (1-D and 2-D). The frozen-file tests in `tests/model_format` pass.
- **Float32 grids move.** `measure_float32_shift.py`, 200 random 1-D/2-D fits: the maximum centre change is 1.42e-7 × extent, about one float32 eps (1.19e-7); for example, 1.3e-5 on a 195 cm extent. No fit changed its bin count. On the review's 54 × 32 cm path the change is 1.9e-6 cm.
- **Float32 pickle path.** `float32_pickle.py write` ran with the pre-fix code: it fitted a `SortedSpikesDecoder` on float32 2-D position, pickled it and saved its posterior. `check` ran with the fixed code: the unpickled grid is still float32, the NaN mask is the same, and the max posterior difference is 0.0.
- **Old saved files.** `old_float32_file.py` patches in the old `get_grid`, fits, saves, then restores the fix and loads. The file still raises the "different environment grid" error. Such files never decoded; the CHANGELOG tells users to refit. I did not try to rescue them (not in the brief).
- **NumPy dependence.** The fix casts before any NumPy call, so it does not depend on histogram or linspace dtype rules. On NumPy 1.26 (not run), by reading, float32 position already gave float64 edges through linspace promotion. There the fix could only change `n_bins`, because `ceil(ptp / bin_size)` is now taken in float64 rather than float32. That change is a rounding edge case; it did not occur in the 200 fits on NumPy 2.

### B: node labels
Before (`before_A_B1.log`, `B_fail.txt`): labels (1, 2) gave centres 3, 5, 7, 9, 4 bins against 5 centre rows, and a distance of 4.0. Labels (5, 9) gave 3 centre rows and an IndexError. The L-track got 9 bins instead of 10. 16 of the 26 new tests failed: every 1-based, non-contiguous and skip-2 case, plus offset-100 on the W track. The 0-based, string and offset-100 Y cases passed.

After (`after_B.log`): `environment-time.B1.py` gives centres 1, 3, 5, 7, 9, 5/5 rows and distance 8.0 for every labelling, and the L-track 10/10. The script's last line asserts that the bug is present, so it now fails, which is expected. `B1_scan.py` shows grid ok / dist ok True on every row. `B1_detector.py` with (1, 2) labels fits and decodes 5 bins, with both RandomWalk and Uniform.

- **Hard constraint (0..N-1 and string labels unchanged).** `track_snapshot.py write` ran before the fix and `check` after it. It covers 5 tracks (2- and 3-node lines, L, Y, W), spacing 0 and 15, and 0..N-1 and string labels. It compares 11 fields: edges, place_bin_edges, centres, interior, graph nodes and graph edges with their attributes (compared as pickle bytes, so the id type is checked too), the distance dict, and the four node DataFrames (`.equals` plus index). Result: 20 snapshots × 11 fields compared, 0 differ.
- **Old artifacts.** `old_label_file.py` patches in the old function, fits a Uniform-only decoder on a (1, 2) graph, then pickles and saves it. The unpickled model keeps centres 3, 5, 7, 9 and decodes with max difference 0.0. The `.nld` file is refused on load ("rebuilt structures differ"). The CHANGELOG says to refit.

### C: interior options
The tests pass on the starting code: the hand-derived masks match after the base branch's closing and its padding cleared at both ends. They do not test 1-D fill_holes or dilate (B8). `mutate_interior_options.py` applies each break, runs the file, and restores the source; `git status` showed no change under `src/` afterwards. Results (`C_mutations.log`):

| Break | Failing tests |
| --- | --- |
| fill_holes made a no-op | `test_fill_holes...[True]` fails |
| dilate made a no-op | `test_dilate...[True]` fails |
| threshold ignored (`> 0`) | the threshold test fails |
| threshold `>=` | 4 fail, including the threshold test |
| `get_n_bins` floor instead of ceil | the 2-D extent test fails |
| padding dropped | all 6 fail |

### Final validation
- **Package path.** It is inside the worktree.
- **Tests.** `uv run --no-sync pytest -q tests/environment tests/model_format tests/models/test_stored_artifact_compatibility.py tests/test_golden_regression.py`: 1207 passed (`final_tests.log`). The protected tests are untouched and pass.
- **Ruff.** `ruff check src/` and `ruff format --check src/` pass, as do ruff check and format on the 4 touched test files.

## Not done / concerns
- I did not run NumPy 1.26 (see A above).
- Two kinds of file saved with an earlier version still need a refit: `.nld` files from a float32 fit, and `.nld` files from a fit on an affected graph. Both are documented, not migrated.

## Unrelated problems noticed (not fixed)
- `get_track_grid` gives the off-track (gap) bin rows of `place_bin_centers_nodes_df` the `node_id` -1. A graph with a node labelled -1 would share that id. I found this by reading and did not test it.
- The review's `environment-time.B1.py` ends with `assert bad.shape != reference.shape`, so it will fail on any fixed code.
