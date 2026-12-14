## Summary

Three defects in plotting code. No decoded quantity changes. Found in a review of the package on 2026-11-19.

- **Movie frames.** `make_single_environment_movie` renders in up to 4 chunks, each drawn by a worker process on a fresh figure, and the posterior mesh was built from frame 0 of the recording instead of the chunk's first frame. The first frame of every chunk after the first therefore showed frame 0's posterior under its own time, position and MAP dot: up to 3 wrong frames per movie, for example frames 1000, 2000 and 3000 of a 4,000-frame movie. Each worker now builds the mesh from the frame it renders first.
- **`time_slice`.** A slice starting within 250 rows of the start took the firing-rate window from the wrong rows: `slice(0, 500)` or `slice(100, 600)` on 5,000 rows raised `ValueError` while rendering, and `slice(None, n)` raised `TypeError`. The slice is now resolved against the rows, and the rate panel shows the 250 rows on either side of each frame, cut at the start and end of the recording. Results and position tables with different numbers of rows raise `ValidationError`, as does a slice that selects no rows.
- **Transition plot in seconds.** `plot_discrete_state_transition(convert_to_seconds=True)` on the default 500 Hz detector drew the diagonal as 100, 50, 25, 25 under a "Seconds" label, where the expected dwell times are 0.2, 0.1, 0.05, 0.05 s. The diagonal now shows expected dwell time in seconds, `1 / (1 - p)` bins divided by the sampling frequency.

Three things a reviewer should know about the plot change:

- `sampling_frequency` now defaults to `None`, meaning the detector's own rate, instead of 1.
- In seconds mode the off-diagonal cells are left blank, because they are not durations.
- One test was removed, `test_ax1_limits_initialized_even_when_rate_update_raises`: it relied on an `IndexError` fallback that no longer exists. The new end-of-recording case covers what it checked.

## Tests

- A non-first frame rendered on a fresh figure has `mesh.get_array()` equal to that frame's posterior (largest difference before the fix: 0.0537).
- Early, open-ended, mismatched and empty slices each have a case.
- The plotted diagonal is compared with the closed-form dwell time computed in the test, not with the plot's own expression.
- All of these failed before the fixes. `uv run pytest tests/visualization tests/models/test_plot_discrete_state_transition.py`: 78 passed.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

🤖 Generated with [Claude Code](https://claude.com/claude-code)
