## Summary

The `clusterless_kde` Local state pads each electrode's decoding spikes with zero rows. When the arena does not include the coordinate origin, as 2-D arenas in camera coordinates often do not, those padding rows look like positions far from all data: their occupancy density underflows the one-pass estimate, so they were flagged for the log-space repair, recomputed against every occupancy sample and then dropped. Each distinct number of flagged rows also compiled new kernels. Found in a review of the package on 2026-11-19.

Padding rows are now left out of the repair, and repairs are written back through the padded index so repairs of different sizes share compiled kernels.

Measured through `NonLocalClusterlessDetector.predict` on a 6,000-bin, 4-electrode 2-D decode (`n_chunks=10`), with the arena moved from [0, 90]^2 to [105, 195]^2, on JAX 0.9.0:

| | Before | After |
|---|---|---|
| Padding rows repaired, of 2,080 | 736 | 0 |
| Programs compiled in a fresh process, shifted arena | 239 | 75 |
| Programs compiled in a fresh process, origin arena | 75 | 75 |
| Extra programs when the shifted arena follows the origin arena in one process | 164 | 0 |
| Programs lowered for real-row repairs of 2 to 40 of 1,024 points | 278 | 45 |

Wall time was not measured; the evidence is repaired-row and compile counts. Linear tracks were not affected.

The flags are masked with a new keyword-only `n_valid` argument on `true_kde_log_density`. Padding with the last real row was the alternative; it still flags every padding row when the last real spike is far from occupancy, and it cannot pad an electrode with no spikes.

## Tests

- Three new tests: padding rows far from occupancy are not repaired; a real row far from all occupancy still is; repairs of different counts share compiled kernels. The counts come from JAX's lowering events around the test's own calls, so the tests pass alone and in either order.
- The new tests pass on JAX 0.6.2, 0.9.0 and 0.12.0 (the first and last in scratch environments).
- `uv run pytest tests/likelihoods tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py`: 2,335 passed.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

None. The Local log likelihood, the occupancy densities of real rows and the state probabilities are bit-identical before and after in both arenas, and the values of real-row repairs are bit-identical.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
