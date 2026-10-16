# Phase 6 — Real-data evaluation

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [appendix](appendix.md)

Applies the models to real recordings on breeze, from simplest to hardest:

1. **Running periods, decoder only.** Does the decoded velocity match the
   animal's measured velocity? This is the only real-data check with ground
   truth.
2. **Full detector.** How do local/non-local labels change against the
   standard detector?
3. **Evidence.** Do non-local events favour momentum over diffusion?
4. **Direction.** What do the direction measures show, using classic
   forward/reverse on the W-track as a sanity check?

The deliverable is a reproducible report plus scripts. Package code changes
are not expected; any bug found becomes its own PR.

**Inputs to read first:**

- [appendix](appendix.md): data paths, GPU hosts and session details.
- Phase 3 `docs/performance_artifacts/momentum/README.md`: costs, chosen S,
  wall rule and geometry exports.
- Phase 4 and 5 docs: `docs/velocity_transitions.md` and
  `docs/replay_direction.md`.
- `docs/performance_artifacts/em/real-track/README.md`: reporting format.

**Contracts referenced:** [Result variables](shared-contracts.md#5-result-variables).

**Designs referenced:** none new.

## Tasks

- **Running-period velocity check.** On j1620210710_02_r1 (305 sorted CA1
  units) and Jaq_03_16 (sorted):
  - Fit a one-state `Momentum` decoder on the first 70% of each run epoch.
  - Decode the held-out 30% at speed > 10 cm/s.
  - Report decoded vs measured velocity: heading error distribution, speed
    Spearman, and the lag of best agreement. Theta sequences can make the
    mental velocity lead.
  - Repeat with `RandomWalk` and report position error side by side.
- **Detector comparison.** Run `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalSortedSpikesDetector` with matched settings on both sessions (and
  `NonLocalMomentumClusterlessDetector` on Jaq clusterless). Report:
  - per-row label agreement;
  - where the two disagree, as a function of animal speed and distance to
    the animal;
  - per-event log-evidence (momentum vs standard vs 3-speed diffusion null
    from Phase 4);
  - mental-speed distributions within events, as the compression factor.
- **Direction measures.** All four frames on both sessions. For Jaq W-track
  events, compare the experienced-flow forward/reverse with a classic
  linearized ahead/behind measure (`analysis/distance1D.py:395`) as a sanity
  check: agreement rate, and inspected disagreements. For j16, report
  toward-goal by port value. Apply the rotation null to every event-level
  claim.
- **Sensitivity.** Rerun the detector comparison with `persistence` and
  `acceleration_std` at ×0.5 and ×2. If headline numbers change materially
  (label agreement ±5 points, or the event-evidence winner flips for > 10% of
  events), record it as the trigger for EM of velocity parameters
  ([overview Q5](overview.md#open-questions)).
- **Execution discipline** (long jobs):
  1. Smoke-test a 5-minute window per session first.
  2. Extrapolate time and memory.
  3. Check `nvidia-smi` and free cores.
  4. Run full sessions in tmux with the session names recorded.
  5. Fix seeds and record code hashes.
- **Report.** `docs/velocity_real_data_evaluation.md` contains:
  - the questions;
  - methods (sessions, windows, settings);
  - results tables and figures, with figures saved under
    `docs/performance_artifacts/momentum/real_data/`;
  - spot-checked example events (typical, outlier, and disagreements);
  - limitations;
  - which deferred items fired their triggers.

  Scripts go in `docs/performance_artifacts/momentum/real_data/`. Data stays
  on breeze.

## Deliberately not in this phase

- Implementing any deferred extension, even if its trigger fires. Record the
  trigger and propose a follow-up plan instead.
- Package code changes beyond bug fixes, and each bug fix is a separate PR
  following the bug-fix workflow (reproduce, failing test, fix).
- Publication-style statistics across animals. This phase evaluates the
  method on two sessions.

## Validation slice

| Test | Asserts |
| --- | --- |
| Smoke runs (manual) | Finish within the Phase 3 extrapolation ±50%; outputs finite; velocity posteriors sum to the hidden-state probability |
| Running-period check (manual) | Heading error and speed correlation are reported with bootstrap CIs; a shuffled-time control (velocity decoded vs measured with a 10 s offset) is reported alongside |
| Detector comparison (manual) | Every aggregate is spot-checked against at least 5 example events plotted with spikes, position posterior and velocity posterior |
| Report review | Every number in the report traces to a script and code hash in `docs/performance_artifacts/momentum/real_data/` |

## Fixtures

Real data on breeze only (paths in the [appendix](appendix.md)). Nothing new
is checked in except scripts, small figures and the report.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Run `scientific-writing-revision` on the report and `scientific-reference-checker` on any citations it contains.
