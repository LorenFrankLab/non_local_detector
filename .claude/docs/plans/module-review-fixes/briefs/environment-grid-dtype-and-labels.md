# Environment grids: one dtype, correct track graphs for any node labels, and value tests for interior inference

Branch `fix/environment-grid-dtype-and-labels`. Create it in your worktree from the tip of `fix/environment-argument-types` (the previous task on this worktree, already checked out): `git checkout -b fix/environment-grid-dtype-and-labels`. Your diff base is `fix/environment-argument-types`.

Review reports are in `.claude/docs/reviews/2026-11-19-module-review/` of the main checkout; each finding id below has a section in the named report and usually a script under `repro/<unit>/`.

## Goal

| Item | Finding (report) | Today | Wanted |
|---|---|---|---|
| A | `environment-time.B3` (environment-time.md), `model-format-storage.B1` (model-format-storage.md): one defect seen from two sides | A float32 `position` gives float32 bin edges and centres. A loaded saved model rebuilds the grid in float64 (38 of 96 centres differ, at most 1.9e-6), the fingerprint differs, and `predict` raises "fit on a different environment grid". | The fitted grid's dtype does not depend on the position dtype, so fit, `save_model`, `load_model`, `predict` works for float32 position. |
| B | `environment-time.B1` (environment-time.md) | A track graph whose integer node labels are not 0..N-1 builds a corrupted grid: labels (1, 2) on a 10 cm edge give 4 bins but 5 centre rows. | The grid for any labelling equals the grid of the same track labelled 0..N-1. |
| C | `environment-time.E3` (environment-time.md) | No test checks `fill_holes`, `dilate` or `bin_count_threshold` by value, or N-D grid construction. A no-op `binary_fill_holes` would pass the suite. | One small value test per option, plus one N-D grid test. |

## Done when

- A: a test fits on float32 position, saves, loads and predicts, and the posterior matches the unsaved model's. It failed before. The scripts `repro/environment-time/environment-time.B3.py` and `repro/model-format-storage/model-format-storage.B1.py` show the round trip working.
- B: a test builds the same track with 0-based, 1-based, non-contiguous and string labels and checks bin centres, edges, the number of centre rows and a graph distance against the closed form (a 10 cm edge with 2 cm bins has centres 1, 3, 5, 7, 9; the distance between the centres at 1 and 9 is 8). It failed before for the non-0-based labellings. `repro/environment-time/environment-time.B1.py` and its two companion scripts show the corrected grids.
- C: each option has a test on a hand-built occupancy with a literal expected mask (the review suggests a ring with a hole for `fill_holes`, a one-bin growth for `dilate`, a bin with exactly `threshold` samples for the strict inequality), and a 2-D grid whose extent is not a multiple of the bin size has its centre shape and first and last edges asserted. Show each can fail by temporarily disabling the option in the source.
- `tests/environment`, `tests/model_format`, `tests/models/test_stored_artifact_compatibility.py` and `tests/test_golden_regression.py` pass untouched.

## Constraints specific to this task

- Hard: for float64 position the fitted grid is bit-identical to before. Saved models compare a rebuilt grid with stored fingerprints, so any change there makes existing files refuse to decode. The frozen-file tests in `tests/model_format` are the check.
- Hard: for track graphs labelled 0..N-1 and for string labels, everything derived from the graph is exactly as before: bin centres, edges, the node ids in the graph with bin centres, the centre-row table, and distances. Pickled detectors and stored fingerprints depend on those ids. A fix that renumbers nodes for the already-correct case is not acceptable.
- For float32 position the grid values will move by about 2e-6. State the measured change. A detector pickled after a float32 fit holds its float32 grid and decodes from it; confirm that path is unaffected and say how you checked.
- The review ran item A on NumPy 2.4.1 only. Say which NumPy you ran, and whether the fix depends on NumPy's histogram dtype rules (CI's lowest job runs NumPy 1.26).
- The base branch changes dilation padding at walls. The value tests in C must describe the behaviour of the code you start from; read that branch's two commits to `environment.py` first.
- Do not write a test that pins the behaviour reported in `environment-time.B8` (1-D grids ignoring `fill_holes` and `dilate`); that is an open defect, out of scope here.

## Out of scope

- A shared distance table, `get_bin_ind`, and anything in `fix/spatial-input-validation`.
