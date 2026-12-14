# `make_simulated_data` places its replay events inside pauses for every seed

Branch `fix/simulated-replay-event-placement`, from `main`.

Findings `analysis-viz-sim-misc.B2` and `analysis-viz-sim-misc.E4`: sections in `.claude/docs/reviews/2026-11-19-module-review/analysis-viz-sim-misc.md` of the main checkout; script `repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B2.py`.

## Goal

`make_simulated_data` (`simulate/sorted_spikes_simulation.py`, about line 602) is meant to put five replay events into pauses of the simulated run. For 29 of seeds 0 to 199 it returns six event rows instead of five. With seed 7 the inbound event overwrites the fragmented one; with seed 9 the no-spike event sits at 35.52 s while the animal is running at 134 cm. Seeds 0, 1 and 42 are unaffected. The review traced it to pause detection on a signal after noise was added.

Wanted: for every seed, five events, each inside a pause, none overwriting another.

## Suggested approach

From the review: find the pauses before the noise is added, where the comparison is exact, or return the pause indices from `simulate_linear_distance_with_pauses`.

## Done when

- A test over a range of seeds (at least 0 to 49, more if it stays fast) asserts five event rows, each starting and ending inside a pause, with no two overlapping. It failed before, on seed 7 among others.
- Hard: for seeds 0, 1 and 42, with the default arguments and with each argument combination the test suite uses (search `tests/` for the calls), every array the function returns is bit-identical to before. The suite and the golden data are built on those seeds. Save a snapshot before you change anything and compare after.
- The count from the review's script goes from 29 of 200 seeds to 0.
- `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass untouched, and so do the test files that call `make_simulated_data` (find them by search and list them in your handoff note). If the number of such files makes that run long, run it once, in the foreground in pieces, within the machine limits.

## Constraints specific to this task

- Public signatures and return shapes of the simulators do not change. If a helper has to hand back pause indices, do it without changing what existing callers receive, and check every caller.
- This is simulator code only; nothing under `likelihoods/`, `models/` or `core.py` changes.
- CHANGELOG entry: "**Fixed:**", saying which seeds were affected and that seeds 0, 1 and 42 are unchanged.

## Out of scope

- The other simulator findings in that report (pause simulators that insert no pause at their default sampling frequency; simulator code that only tests call).
