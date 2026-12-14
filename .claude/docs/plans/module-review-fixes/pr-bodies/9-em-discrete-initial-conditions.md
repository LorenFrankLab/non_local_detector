## Summary

Addresses #232.

With `estimate_initial_conditions=True` (the default), `estimate_parameters` replaced every initial condition with the smoothed posterior at the first time bin of the fitted recording. That posterior is concentrated on a few state bins, which caused two problems:

1. **Multi-bin Local state (`local_position_std` set).**
   - The update undid the kernel's compensation for its number of bins, so the marginal log-likelihood after EM was too high by log(n_bins): 3.555 nats for 35 bins, 4.454 for 86.
   - The other states' initial probabilities collapsed toward 1e-28.
   - `predict` on a window that starts elsewhere gave Local zero probability for 15 to 40 bins.
2. **Every detector class.** The stored initial conditions belonged to the fitted recording, so predicting another window started from that recording's first-bin position.

EM now estimates only the discrete-state initial probabilities, from the first bin's smoothed state probabilities. Each state's distribution over its bins stays as configured at fit, and the joint initial conditions are that distribution times the estimated state probability. This is the exact maximizer of the initial-condition term with the within-state distribution fixed, so EM stays monotone.

The all-zero posterior in #232 does not reproduce on current main. What does reproduce is Local at zero probability on a window that starts elsewhere, which this fixes.

On the review's data (35 bins, a window starting 60 cm from where the recording starts):

| | Before | After |
|---|---|---|
| P(Local) at bin 0, `local_position_std` 0 / 5 | 0 / 7.5e-18 | 0.9976 / 0.9976 |
| Bins with P(Local) below 0.5 | 17 / 18 | 0 / 0 |
| First-bin Local evidence ratio | 35.000 | 1.0000 |
| Marginal log-likelihood after default EM, `local_position_std` 0 | -473.383 | -476.938 (lower by log 35) |
| Discrete initial probabilities after default EM | [1, 5.4e-13, 5.7e-28, 1.7e-28] | [1, 2.8e-5, 3.0e-20, 1.6e-20] |
| `SortedSpikesDecoder` on another window: summed difference from the fitted decoder at bin 0 | 1.78 | 0 |

On #232's own data (86 bins), the marginal log-likelihood drops by 4.454 = log 86, and P(Local) at the window's first bin is 1.0 with no bins below 0.5. It was 0, with 22 to 40 bins below 0.5.

- **Code paths.** The only caller of the update is the EM loop, which every detector class and every EM path (dense, row-chunked, structured or checkpointed) runs through.
- **Stored fields.** No constructor argument or stored field changes. `_EMEStep.first_smoothed` and `CheckpointedResult.first_smoothed` had no other reader and are removed; no release had them.

## Tests

- New `tests/models/test_em_initial_conditions.py`, with eight tests:
  - one for each problem: Local's probability on another window, the marginal-likelihood offset against a closed form, and a decoder's first bins on another window;
  - one that runs dense, row-chunked and structured EM.

  All eight fail on main and pass here.
- `tests/test_initial_conditions.py::TestContinuousICUpdate::test_zero_probability_states_get_zero_not_nan` pinned the old update. It is now `..._keep_their_configured_distribution`: a state with zero probability keeps its configured distribution, scaled by zero.
- The whole suite once: 7,330 passed, 27 skipped. Then `tests/models/test_em_initial_conditions.py`, `tests/test_initial_conditions.py`, `tests/core/test_checkpointed_inference.py`, `tests/models/test_checkpointed_em.py`, `tests/models/test_em_monotonicity.py`, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` at the head: 491 passed.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Results change after `estimate_parameters`; `fit` alone is unchanged, and the golden tests use `fit` only.

**On the fitted recording, against main:**
- State probabilities move by at most 4.6e-3 when EM estimates only the initial conditions, and by 8.9e-6 with default EM.
- For decoders and ContFrag, the position posterior over the first bins moves by up to 0.17 per position bin (decoder, bins 0 to 106) and 0.22 (ContFrag, bins 0 to 212). Those bins now start from the configured distribution instead of one fitted to the same recording.

**Invariants checked:**
- The EM objective rose or stayed equal at every step of every run. The smallest nonzero step was +7.4e-5; measured float32 noise is about 1e-5.
- Initial conditions sum to 1 within 7e-8, and all values are finite.

**Stored artifacts.** Detectors pickled and saved with `save_model` after EM on main reload on this branch and decode bitwise as before, from the initial conditions they stored. There is no decode-time repair.

**Not run:** clusterless detectors and covariate-transition EM. They go through the same update.

**CI note:** "Test latest dependencies" fails on every open PR because of JAX 0.12.1, not because of this change; a separate PR fixes it.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
