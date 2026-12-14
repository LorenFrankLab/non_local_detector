# Sorted-spikes KDE keeps its block size when the user passes other parameters

Branch `perf/sorted-kde-default-block-size`, from `main`.

Finding `likelihoods-common.E1`, section in `.claude/docs/reviews/2026-11-19-module-review/likelihoods-common.md` of the main checkout; script `repro/likelihoods-common/likelihoods-common.E1.py` if present (list the folder).

## Goal

A sorted-spikes KDE detector uses `block_size` 10,000 when no algorithm parameters are given and 100 as soon as any parameter dict is passed, for example `{'position_std': 3.54}`. The review measured 1,667 instead of 16 steps per fit batch and 140 instead of 2 KDE blocks per neuron in the Local predict at its test size. Release v0.6.9 behaves the same way. The slowdown has not been timed.

Wanted: the sorted KDE gets 10,000 unless the user sets `block_size`, whatever else they pass.

## Suggested approach

The review's direction: give the sorted KDE fit function 10,000 as its own default, as the clusterless KDE fit already has, so the registry's `default_params` for this entry has nothing left to say and is removed. Do not instead merge defaults under a user dict: "a user dict replaces the defaults" is a documented and tested rule. If you find a better way that keeps that rule, use it and say why.

## Done when

- Measured before and after, with identical inputs (this is an optimisation, so the baseline is recorded first):
  - the stored `block_size`, and the step and block counts above, with and without a parameter dict (hard: with `{'position_std': ...}` they equal the no-dict values after your change);
  - wall time of fit and of predict at block sizes 100 and 10,000, at a small size within the machine limits, minimum of 5 repeats after a warm-up call. Another agent may be using the machine, so report this as indicative, not as a benchmark;
  - peak memory at both block sizes (`/usr/bin/time -l`), since a larger block holds more at once;
  - the largest absolute and relative difference in the log likelihood between block sizes 100 and 10,000 on the same inputs. Target: float32 rounding. If the relative difference exceeds 1e-5, stop and report.
- A test shows the default is applied when a parameter dict omits `block_size`, and that an explicit `block_size` in the dict is kept. It failed before.
- `tests/likelihoods` files for the sorted KDE and the algorithm registry pass, and `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass untouched.

## Constraints specific to this task

- `likelihoods/` is on the `numerical-validation` list in `CLAUDE.md`.
- A fitted model stores the block size it was fitted with, and pickled or saved models keep theirs; a stored parameter row that names `block_size` keeps it. Confirm both and say how.
- If an existing test asserts that a parameter dict yields block size 100, that test pins the behaviour being fixed: change only that expectation and explain it in the commit. Do not touch a test of the "user dict replaces defaults" rule for other parameters.
- CHANGELOG entry: a performance fix with the measured numbers; say results are unchanged up to the rounding you measured.

## Out of scope

- The clusterless KDE (already fixed, per the CHANGELOG), `likelihoods-common.E2` (the next task on this worktree) and `likelihoods-common.E6`.
