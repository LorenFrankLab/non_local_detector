# Phase 8 — Real-data evaluation

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [appendix](appendix.md)

This phase applies the models to real recordings on breeze, from simplest to
hardest:

1. **Running, decoder only.** Does decoded mental velocity show the expected
   theta-sequence structure?
   - Averaged over a theta cycle, it should track the animal.
   - Within a cycle, it should sweep forward faster than the animal and reset
     at a consistent theta phase.

   This is the closest thing to ground truth for velocity decoding on real
   data.
2. **Full detector.** How do Local/Non-Local labels change against the
   standard detector, by running state, theta phase and distance ahead?
3. **Evidence.** Within events, does the data favour momentum, diffusion or
   hover-and-jump? Results are stratified by brain state.
4. **Direction.** What do the direction measures show?

The deliverable is a reproducible report plus scripts. Package code changes
are not expected; any bug found becomes its own PR.

**Inputs to read first:**

- [appendix](appendix.md): data paths, GPU hosts and cached session keys
  (`theta_phase`, `ripple_times`, `well_visits`, `trials`). Jaq has no theta
  in its pickles.
- Phase 3 `docs/performance_artifacts/momentum/README.md`: costs,
  representation, grids, wall and dead-end rules, branch weights.
- Phase 4 `docs/encoding_structure.md`. Phases 5–7 docs:
  `docs/velocity_transitions.md` and `docs/replay_direction.md`.
- [designs D11](designs.md#d11-theta-sweeps-simulation-and-labels): the
  theta-sweep decision and labels.
- `docs/performance_artifacts/em/real-track/README.md`: reporting format.

**Contracts referenced:** [Result variables](shared-contracts.md#5-result-variables).

**Designs referenced:** [D11](designs.md#d11-theta-sweeps-simulation-and-labels).

## Tasks

- **Running-period theta check** (j1620210710_02_r1, with theta; other cached
  j16 run epochs as replication).
  - Fit a one-state `Momentum` decoder on the first 70% of the epoch, with
    the Phase 3 representation and Phase 4/5 field coupling. Decode the
    held-out 30% at speed > 10 cm/s.
  - **Cycle-averaged.** Mental displacement per theta cycle vs animal
    displacement: slope, R², and lag of best agreement.
  - **Within-cycle.** Mental speed and direction relative to the animal
    against theta phase. Expect forward sweeps faster than running speed and
    a reset at a consistent phase. Report the phase histogram of resets and
    the sweep length vs running speed. Gupta et al. 2012 predicts sweeps
    reach further ahead at higher speed.
  - **Junctions.** Branch entered per cycle near a choice point, and the
    alternation rate across consecutive cycles (Kay et al. 2020).
  - **Controls.**
    - `theta_phase_null`: an independent random phase offset per cycle, with
      the cut phase re-optimized inside each draw if it was optimized. This
      replaces "shuffling phase across cycles", which leaves within-cycle
      alignment intact and so does not remove phase locking.
    - A 10 s time offset between decode and behaviour.
  - **Physical velocity only.** Within-cycle direction and sweep vectors use
    `acausal_mental_velocity`, never the graph's edge-relative velocity
    marginal.
  - **Jaq.** Without theta, report only the cycle-free checks: displacement
    over 125 ms windows, and direction relative to running.
- **Detector comparison.** Run `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalSortedSpikesDetector` with matched settings on both sessions (and
  `NonLocalMomentumClusterlessDetector` on Jaq clusterless). Report per-row
  label agreement and non-local fraction:
  - by running vs immobility;
  - by theta phase, during running;
  - by decoded distance ahead of the animal.

  Spot-check typical, outlier and disagreeing examples.
- **Evidence within events** (ripple-defined, from `ripple_times`). Per-event
  log-evidence: momentum detector vs standard vs 3-speed diffusion null.
  - Within momentum events, the spectrum of decoded speed. Look for
    slow-gamma (25–50 Hz) hover-and-jump structure, reporting it against
    the Phase 6 simulated identifiability result.
  - `event_start_distance` from the animal. This decides the overview Q4
    trigger.
  - Stratify by brain state. The cached bandit sessions are run epochs, so
    the strata are running vs awake immobility. Sleep is out of reach unless
    sleep epochs are exported; record that.
- **Direction measures.** All four frames on both sessions.
  - **Jaq W-track.** Compare experienced-flow forward/reverse with a classic
    linearized ahead/behind measure (`analysis/distance1D.py:395`) as a
    sanity check.
  - **j16.** Report toward-goal by port reward probability.
  - **If Phase 5 ran.** Report `direction_agreement` between the
    experienced-flow reading and the forward/reverse-consistent states.
  - Apply the rotation null to every event-level claim.
- **Sensitivity.**
  - Rerun the detector comparison with the velocity persistence timescale
    `tau = dt / (1 - persistence)` at ×0.5 and ×2 (persistence
    `1 - dt / tau'`; at 500 Hz, 0.98 = 100 ms → 0.96 and 0.99).
  - Separately, rerun with `acceleration_std` ×0.5 and ×2, skipping and
    reporting combinations the kernel check rejects.
  - If headline numbers change materially (label agreement ±5 points, or the
    event-evidence winner flips for > 10% of events), record it as the
    trigger for EM of velocity parameters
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
  - spot-checked example events (typical, outlier and disagreements);
  - limitations (no sleep; Jaq has no theta);
  - which deferred items fired their triggers.

  Scripts go in `docs/performance_artifacts/momentum/real_data/`. Data stays
  on breeze.

## Deliberately not in this phase

- Implementing any deferred extension, even if its trigger fires. Record the
  trigger and propose a follow-up plan instead.
- Package code changes beyond bug fixes, and each bug fix is a separate PR
  following the bug-fix workflow (reproduce, failing test, fix).
- Publication-style statistics across animals. This phase evaluates the
  method on two animals' sessions.

## Validation slice

| Test | Asserts |
| --- | --- |
| Smoke runs (manual) | Finish within the Phase 3 extrapolation ±50%; outputs finite; velocity posteriors sum to the hidden-state probability |
| Running-period theta check (manual) | Cycle-averaged slope, within-cycle phase profiles and alternation rates are reported with bootstrap CIs, beside the `theta_phase_null` (per-cycle random offset) and time-offset controls |
| Detector comparison (manual) | Every aggregate is spot-checked against at least 5 example events plotted with spikes, position posterior, velocity posterior and theta phase |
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
