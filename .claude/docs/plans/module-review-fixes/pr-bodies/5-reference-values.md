## Summary

A review of the package on 2026-11-19 found seven numerical behaviours where a wrong implementation would pass the whole suite: the existing tests asserted shape or finiteness, compared the code with itself, or replaced the function under test. The code is right today in each case. This PR adds one focused test per behaviour against an independent reference. It changes nothing under `src/`.

Each test was run on the unchanged code and again with the code made wrong in the way named below, one change at a time, then reverted.

| Behaviour | Reference | Agreement observed | Wrong change, and what the test then reports |
|---|---|---|---|
| Which steps a directional `RandomWalk` allows | A literal expected mask on a line | exact | Inward and outward swapped: 16 of 25 entries wrong |
| Width of the Local position kernel and size of the non-local penalty | Closed forms | 2.4e-7 | The 0.5 dropped from the exponent, or -0.25 used: off by 4.9 and 2.4 |
| MRF REML score and selected penalty | float64 NumPy | 3.1e-5 in the score, 4.4e-4 in log(lambda) | Rank term dropped: off by up to 120 |
| Full-covariance GMM M-step (the default) | float64 | 3.8e-7 and 6.6e-7 relative | Diagonal-only estimator: 0.32 and 1.0 |
| Mark-mixture responsibilities where components overlap | SciPy | 2.9e-15 | Weights dropped: 0.41. Log-determinant dropped: 0.15 |
| IRCM rescaled intervals | The integrated ground intensity | 6.8e-6 (KDE), 1.4e-8 (diffusion) | Intensity times 1.05: 0.018 |
| figurl sparse encodings, 1-D and 2-D | `np.nonzero` on the same array | exact | x and y swapped: 13 of 18 and 49,840 of 100,000 entries wrong |

**What to look at in CI.** The tolerances were set with about ten times headroom from the agreement measured on macOS arm64 with JAX 0.9. The ubuntu and latest-dependency jobs on this PR are the first check on x86 and newer JAX. The tightest are the IRCM diffusion case (atol 1.5e-7) and the kernel and penalty cases (atol 3e-6). The REML score tolerance is 1e-3.

The MRF smooth-field fixture became a shared helper used by the existing test and the new one; the existing test's assertions are unchanged.

## Tests

`uv run pytest tests/transitions/test_continuous_transitions.py tests/models/test_local_position_std.py tests/models/test_non_local_penalty_topology.py tests/likelihoods/test_sorted_spikes_mrf.py tests/likelihoods/test_gmm_numerical_hardening.py tests/likelihoods/test_clusterless_mark_glm.py tests/model_checking/test_marked_point_process_gof.py tests/visualization/test_figurl_1D_states.py tests/visualization/test_figurl_2D_overflow_guard.py`: 396 passed in about 35 s.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch, and the codespell, trailing-whitespace and end-of-file checks pass on the changed files.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

🤖 Generated with [Claude Code](https://claude.com/claude-code)
