# EM estimates only the discrete initial probabilities

Branch `fix/em-discrete-initial-conditions`, from `main`. GitHub issue 232.

## Read first

`.claude/docs/plans/module-review-fixes/handoff/diagnose-initial-conditions-after-em.md` (main checkout). An earlier agent diagnosed this defect without changing code and measured four options by patching from scripts; its scripts and logs are in `scratch/diagnose-initial-conditions-after-em/`. The maintainer chose its option O1. Section 4 of that note gives O1's measured numbers and the code it touches; your evidence should reproduce them.

## Goal

With `estimate_initial_conditions=True` (the default), `estimate_parameters` replaces every initial condition with the smoothed posterior at the first time bin of the fitted recording. That posterior is concentrated on a few state bins, which causes two harms:

1. **Multi-bin Local state broken.** With `local_position_std` set, this undoes the kernel's compensation for its number of bins. The marginal log-likelihood after EM comes out too high by log(n_bins) (3.555 nats for 35 bins, 4.454 for 86). The other states' initial probabilities collapse toward 1e-28. `predict` on a window that starts elsewhere gives Local zero probability for 15 to 40 bins.
2. **Every detector class tied to one recording.** The stored initial conditions belong to the fitted recording, so predicting another window starts from that recording's first-bin position. The note measured a summed absolute difference of 1.78 at bin 0 for a decoder.

**Wanted (the maintainer's decision, option O1):** EM updates the discrete-state initial probabilities, and every continuous within-state initial distribution stays as configured at fit. The joint initial conditions are the configured continuous initial conditions times the estimated discrete probability of each state.

## Done when

**Reproduction.** On the data of the review's script `repro/models-detectors/models-detectors.B1.py` and the diagnosis scripts, before and after:
- P(Local) at bin 0 of a window starting 60 cm away, and the number of bins below 0.5. Target, from the note: 0.9976 and 0 bins, for `local_position_std` 0 and 5.
- First-bin Local evidence ratio. Target 1.000; it was 35.
- Marginal log-likelihood after EM. Hard: no longer above the fit-only value by log(n_bins). Report both numbers.
- Discrete initial probabilities after EM. Target: no state collapses to about 1e-28; the note saw `[1, 2.8e-5, 3.0e-20, 1.6e-20]`.

**Hard invariants.**
- EM's objective is non-decreasing at every iteration in the tests you add. Allow float32 noise, and state the noise level you measured.
- Initial conditions sum to 1.
- All values are finite.

**Report.**
- The largest change in posteriors on the fitted recording, against main. The note saw at most 4.6e-3 for initial-conditions-only EM and 8.9e-6 for default EM.

**Tests.**
- One test fails before and passes after on each harm: Local's probability on another window, the marginal-likelihood offset, and a decoder's first bin on another window.
- `tests/test_initial_conditions.py::TestContinuousICUpdate::test_zero_probability_states_get_zero_not_nan` pins the old behaviour. Rewrite only what that requires: a state with zero probability now keeps its configured distribution, scaled by zero. Explain the change in the commit.

**Every EM path.** Dense, structured and checkpointed EM, and any other place `estimate_parameters` updates initial conditions: find them all, and say in your handoff note how you found them.

**Validation.**
- `tests/models`, `tests/integration`, `tests/test_initial_conditions.py`, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass, then the whole suite once.
- The note says golden tests use `fit` only. If a protected test moves anyway, stop and report.

## Constraints specific to this task

- `models/` and `initial_conditions.py` are on the `numerical-validation` list in `CLAUDE.md`. Use that skill and state which invariants you checked.
- **Stored artifacts.** A detector pickled or saved after EM by the current code holds EM-estimated continuous initial conditions. It must keep decoding exactly as it does now, from what it stored. Add no decode-time repair; the note's option O4 was not chosen. Say how you checked.
- **No new constructor argument and no new stored field.** No field gets a new meaning; only what EM writes into the existing fields changes. Docstrings that describe what EM writes must be updated, starting with `continuous_initial_conditions_` (the note cites `models/base.py:381-389`).
- **CHANGELOG.** One entry: "**Fixed (changes results):**" with the measured before and after, who is affected, and a reference to issue 232. Every detector after `estimate_parameters` with `estimate_initial_conditions=True` is affected, multi-bin Local most. The issue's all-zero posterior does not reproduce on current code; say what does.

## Out of scope

- Whether the discrete initial probabilities should stop being estimated, or be regularised. The note's "Not settled" item 1 leaves this to the maintainer.
- The plan `docs/plans/2026-04-20-predict-time-local-state-initial-conditions.md`.
- The documentation line about the raw marginal log-likelihood falling while the penalised objective rises.
