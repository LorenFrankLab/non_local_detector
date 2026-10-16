# Phase 8 — Real-data evaluation

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [appendix](appendix.md)

## Goal

Apply the momentum decoder and detector from Phases 2–7 to real recordings on
breeze and answer a short list of scientific questions, ordered from the one
with the most ground truth to the most open-ended. The product is a
reproducible report plus the scripts behind it. It tells the user whether
momentum decoding behaves sensibly on real data, how it changes the detector's
labels, what within-event dynamics the data favour, and which deferred
extensions have fired their triggers. Package code changes are not expected.

## Done when

- `docs/velocity_real_data_evaluation.md` answers each question below with
  results, uncertainty and the controls beside them. A null or negative result
  is a valid answer when the evidence supports it.
- Every aggregate in the report has been spot-checked against example events,
  and the report shows typical, outlier and disagreeing examples.
- Every number in the report traces to a script and code hash under
  `docs/performance_artifacts/momentum/real_data/`.
- The report lists its limitations (no sleep; Jaq has no theta) and, for each
  deferred item below, whether its trigger fired, with the evidence.
- Any bug found in package code is filed or fixed as its own PR.

## Fixed decisions and constraints

- **Theta structure is the ground truth for real data.** There is no true
  mental position on real recordings. Theta sequences have known structure
  during running, so they are the closest available check on decoded
  velocity. Question 1 comes first and the later questions are read in its
  light.
- **Physical velocity only.** Within-cycle direction and sweep vectors use
  `acausal_mental_velocity`, not the velocity marginal. On a track graph the
  `velocity` coordinate is edge-relative signed speed and cannot be turned
  into a heading ([shared-contracts §5](shared-contracts.md#5-result-variables)).
- **Theta-phase null is per-cycle random offsets** (Phase 7's
  `theta_phase_null`; specification and locking statistic in
  [D9](designs.md#d9-direction-measures)). Each cycle's phase gets an
  independent uniform offset, and if the cut phase was chosen by optimizing,
  it is re-optimized inside each draw so the null pays the same selection
  cost. Shuffling or permuting phase across cycles is not a valid null: each
  cycle keeps its own phase trace aligned with its own decoded activity, so
  the permutation leaves phase locking intact.
- **Theta sweeps away from the animal count as non-local**
  ([D11](designs.md#d11-theta-sweeps-simulation-and-labels), decided
  2026-10-16). Labels switching within a theta cycle are expected, which is
  why every detector comparison is reported by running state, theta phase and
  distance ahead. Report the non-local position penalty setting, because it
  moves the decoded boundary (D11).
- **Data limits.** Jaq has no theta in its pickles, so theta-locked analyses
  use j16 only. The cached bandit sessions are run epochs, so brain-state
  strata are running vs awake immobility; sleep is out of reach unless sleep
  epochs are exported. Record both as limitations rather than working around
  them.
- **Deferred items are recorded, not implemented.** If a trigger fires, record
  the evidence and propose a follow-up plan.
- **Bug fixes are separate PRs** following the bug-fix workflow (reproduce,
  failing test, fix), so this phase's PR stays analysis-only.
- **Data stays on breeze.** Only scripts, small figures and the report are
  checked in.

## Context to read

Line numbers are from commit 9344c321 and drift; locate by symbol name.

- [appendix](appendix.md): data paths, GPU hosts, cached session keys
  (`theta_phase`, `ripple_times`, `well_visits`, `trials`) and references.
- Phase 3 `docs/performance_artifacts/momentum/README.md`: measured costs,
  chosen representation, grids, wall and dead-end rules, branch weights.
- Phase 4 `docs/encoding_structure.md`; Phases 5–7
  `docs/velocity_transitions.md` and `docs/replay_direction.md`. These
  describe what was actually shipped; D9 and D11 in
  [designs.md](designs.md) are interface sketches.
- Phase 6's simulated identifiability result for hover-and-jump events, as
  the reference for Question 3.
- `docs/performance_artifacts/em/real-track/README.md`: reporting format to
  follow.

## Questions and the evidence for each

Ordered simple to hard. The analysis design within each question (windows,
binning, statistics, figure choices) is the executor's call; the evidence
listed is what the answer needs. The executor may add, merge or reorder
analyses when it has a reason, as long as the fixed items hold, and should
record notable deviations in the PR description.

### 1. Running, decoder only: does decoded mental velocity show theta-sequence structure?

Session `j1620210710_02_r1` (with theta), replicated on other cached j16 run
epochs. A one-state `Momentum` decoder with the Phase 3 representation and
Phase 4/5 field coupling, fit on the first 70% of the epoch and decoded on the
held-out 30% at speed > 10 cm/s, so the decoded spikes were not used to fit
the fields.

Expected signatures, each to be tested against the controls:

- **Cycle-averaged agreement.** Mental displacement per theta cycle tracks
  animal displacement: slope, R² and the lag of best agreement.
- **Within-cycle sweeps.** Mental speed and direction relative to the animal,
  against theta phase: forward sweeps faster than running speed that reset at
  a consistent phase. Evidence: the phase histogram of resets, and sweep
  length vs running speed (Gupta et al. 2012 predicts sweeps reach further
  ahead at higher speed).
- **Junctions.** The branch entered per cycle near a choice point, and the
  alternation rate across consecutive cycles (Kay et al. 2020).
- **Controls.** `theta_phase_null` for every phase-locking claim, and a 10 s
  time offset between decode and behaviour for the cycle-averaged agreement,
  which shows how much agreement survives when decode and behaviour are
  misaligned.
- **Jaq (no theta).** Only the cycle-free checks: displacement over 125 ms
  windows, and direction relative to running.

### 2. Full detector: how do labels change against the standard detector?

`NonLocalMomentumSortedSpikesDetector` vs `NonLocalSortedSpikesDetector` with
matched settings on both sessions, plus `NonLocalMomentumClusterlessDetector`
on Jaq clusterless. Evidence: per-row label agreement and non-local fraction
by running vs immobility, by theta phase during running, and by decoded
distance ahead of the animal; with typical, outlier and disagreeing examples.

### 3. Within events: momentum, diffusion or hover-and-jump?

Ripple-defined events from `ripple_times`, stratified by running vs awake
immobility. Evidence:

- per-event log-evidence for the momentum detector vs the standard detector
  vs a 3-speed diffusion null;
- within momentum events, the spectrum of decoded speed, looking for
  slow-gamma (25–50 Hz) hover-and-jump structure, read against the Phase 6
  simulated identifiability result;
- the distribution of `event_start_distance` from the animal.

### 4. Direction: what do the direction measures show?

All four frames (experienced flow, toward goal, animal heading, radial) on
both sessions, with the rotation null applied to every event-level claim.

- **Jaq W-track.** Experienced-flow forward/reverse against a classic
  linearized ahead/behind measure (`get_ahead_behind_distance`,
  `analysis/distance1D.py:395`) as a sanity check.
- **j16.** Toward-goal by port reward probability.
- **If Phase 5 ran.** `direction_agreement` between the experienced-flow
  reading and the forward/reverse-consistent states.

### 5. Sensitivity: do the headline results depend on the velocity kernel?

Rerun the Question 2 comparison (and the Question 3 evidence winner) with:

- the velocity persistence timescale `tau = dt / (1 - persistence)` at ×0.5
  and ×2, i.e. persistence `1 - dt / tau'`. At 500 Hz, 0.98 is 100 ms, so the
  range is 0.96 to 0.99;
- separately, `acceleration_std` at ×0.5 and ×2, skipping and reporting any
  combination the kernel irreducibility check rejects.

"Material change" is defined as label agreement moving by more than 5
percentage points, or the event-evidence winner flipping for more than 10% of
events. This definition is the Q5 trigger, so use it as stated.

## Deferred-item triggers to evaluate

Record each as fired or not, with the evidence. Do not implement any of them.

| Item | Trigger evaluated here |
| --- | --- |
| [Q4](overview.md#open-questions) Local → Momentum entry centred on the animal | Most momentum events start within 20 cm of the animal (`event_start_distance`, Question 3) |
| [Q5](overview.md#open-questions) EM for persistence and acceleration_std | Material change across the Question 5 sweep |
| [Q7](overview.md#open-questions) Theta-phase-dependent velocity dynamics | Forward sweeps reset at a consistent phase (Question 1), and the stationary kernel fits them poorly: sweep length or reset timing biased vs the `theta_phase_null` control |
| Flow-following (direction-biased) dynamics ([non-goals](overview.md#non-goals), Phase 7) | Experienced-flow structure in Question 4 |

## Suggested approach

These are long GPU jobs on shared hosts, so order matters:

1. Smoke-test a 5-minute window per session.
2. Extrapolate time and memory to full sessions and compare with the Phase 3
   extrapolation.
3. Check `nvidia-smi` and free cores, and pin a free GPU (appendix).
4. Run full sessions in tmux, recording the session names.

Fix seeds and record code hashes for every run, so each report number can be
regenerated. Before reporting any aggregate, plot example events (spikes,
position posterior, velocity posterior, theta phase) and check that the
aggregate is not an artifact of filtering, windowing or alignment.

Scripts and figures go in `docs/performance_artifacts/momentum/real_data/`.
The report contains the questions; methods (sessions, windows, settings);
results tables and figures; spot-checked examples; limitations; and the
trigger table.

## Validation

| Behaviour to establish | Evidence |
| --- | --- |
| Runs are sound | Smoke runs finish within ±50% of the Phase 3 extrapolation (a target: if missed, investigate and report the measurement); outputs are finite; velocity posteriors sum to the hidden-state probability |
| Theta-structure claims are real | Cycle-averaged slope, within-cycle phase profiles and alternation rates reported with bootstrap CIs, beside the `theta_phase_null` (per-cycle random offset) and 10 s time-offset controls |
| Aggregates reflect the events | Every aggregate spot-checked against at least 5 example events plotted with spikes, position posterior, velocity posterior and theta phase |
| Report is reproducible | Every number traces to a script and code hash in `docs/performance_artifacts/momentum/real_data/` |

## Out of scope

- Implementing any deferred extension, even if its trigger fires; this phase
  records triggers and proposes follow-ups.
- Package code changes beyond bug fixes (each its own PR).
- Publication-style statistics across animals. This phase evaluates the method
  on two animals' sessions.

## Review

Before opening the PR, dispatch `code-reviewer` (or an equivalent independent
reviewer) against the diff. Confirm every question is answered with its
evidence and controls, scope stayed within this phase, and scripts don't
reference this plan or its milestones. Run `scientific-writing-revision` on the
report and `scientific-reference-checker` on any citations it contains.
