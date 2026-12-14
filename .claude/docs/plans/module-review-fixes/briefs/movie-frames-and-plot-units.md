# Movies draw the right frame, accept early time slices, and the transition plot shows real seconds

Branch `fix/movie-frames-and-plot-units`, from `main`.

Review reports are in `.claude/docs/reviews/2026-11-19-module-review/` of the main checkout; each finding id below has a section in the named report and a script under `repro/<unit>/`.

## Goal

| Item | Finding (report) | Today | Wanted |
|---|---|---|---|
| A | `analysis-viz-sim-misc.B1` (analysis-viz-sim-misc.md) | On a fresh figure rendered at frame 50, the posterior mesh shows frame 0 (`movie.py:275` uses `isel(time=0)`); frame 51 is right. With `max_workers=4`, three frames of every movie are wrong. | The mesh is built from the frame being rendered. |
| B | `analysis-viz-sim-misc.B3` (analysis-viz-sim-misc.md) | With a `time_slice` that starts within 250 rows of the start, the firing-rate lookup is empty and rendering raises, or the rate panel is empty. `slice(None, 500)` raises `TypeError`. Results and position rows of different lengths are accepted. | Early and open-ended slices work with the rate window clipped at the start and the per-frame lookup still centred; mismatched row counts raise a clear error. |
| C | `models-support.B4` and `models-support.E2` (models-support.md) | `plot_discrete_state_transition(convert_to_seconds=True)` on the default 500 Hz detector draws the diagonal as 100, 50, 25, 25 under a "Seconds" label, where the dwell times are 0.2, 0.1, 0.05, 0.05 s, and labels off-diagonal values as seconds. The existing test restates the plot's own formula. | The diagonal shows expected dwell time in seconds and nothing that is not a duration is labelled as one. |

## Done when

- A: a test renders a non-first frame on a fresh figure and asserts `mesh.get_array()` equals that frame's posterior. It failed before. The existing test at `tests/visualization/test_movie_parallel_chunk.py:59` asserts only axis limits; extend or sit beside it.
- B: tests for a slice starting at row 0, one starting inside the first 250 rows, `slice(None, n)`, and mismatched row counts. They failed before. The review's suggestion is to resolve the slice with `time_slice.indices(n_rows)` and keep the offset of the first row.
- C: a test compares the plotted diagonal with the closed form, expected dwell `1 / (1 - p)` bins divided by the sampling frequency, computed in the test, not with the plot's own expression. It failed before. Decide what the off-diagonal cells should show when converting (the review section discusses it) and say what you chose and why.
- `tests/visualization` and `tests/models/test_plot_discrete_state_transition.py` pass.

## Constraints specific to this task

- Tests use the Agg backend and render a handful of frames at most; they must not need ffmpeg or write a video.
- These are plotting functions: no change to any decoded quantity. Do not touch detector or likelihood code.
- For C, check the function's docstring and any tutorial or documentation page that shows this plot, and keep them true.

## Out of scope

- The module import switching the global matplotlib backend (`analysis-viz-sim-misc.B7`, `E5`), the multi-unit firing-rate edge effect mentioned in the report's notes, and figurl.
