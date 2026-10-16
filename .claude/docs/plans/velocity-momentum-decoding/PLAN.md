# Velocity-Augmented (Momentum) Decoding Implementation Plan

**Status:** Not started.

This plan adds decoding of a latent **position × velocity** state: position
moves with a hidden velocity that changes slowly ("momentum"). There are two
representations:

- **graph-aware 1-D** on linearized tracks, which branches at junctions;
- **2-D** grids, with wall rules and velocity-grid edge rules.

It builds up from simple to hard:

1. A tested transition operator and simulators.
2. A single-state momentum decoder validated on simulated linear-track,
   W-track and open-field data.
3. Measured cost on one A100, with simulated spikes on real track geometries
   and real behavioural paths.
4. A measurement on real running data of whether place fields depend on
   travel direction.
5. If they do, forward- and reverse-consistent momentum states.
6. A non-local detector in which momentum replaces Non-Local Continuous.
   The part of a theta sweep that moves away from the animal counts as
   non-local.
7. Generalized forward/reverse and theta-sweep measures.
8. An evaluation on real recordings.

Existing models are unchanged. Work happens in the worktree
`.claude/worktrees/velocity-decoding` on branch `feat/velocity-decoding`.

## Why this exists

The package decodes hippocampal spiking as a hidden position that follows a
random walk. Replay and theta sequences are better described as trajectories:
they move with a speed and direction, often compressed in time, and sometimes
hover and jump. This plan lets the decoder represent that velocity explicitly,
then uses it to ask scientific questions the current model cannot answer.

- Does awake replay carry momentum or look like diffusion?
- How fast and in which direction does it move, relative to the animal, to
  its past paths, and to goals?
- What do theta sweeps look like cycle by cycle?

The intended users are the lab's analyses of the W-track and spatial-bandit
recordings. Results should be trustworthy enough to report, which is why every
phase is validated on simulations with known ground truth before real data.

## How to work with this plan

**What is fixed.** The items below are commitments that other phases or the
user rely on. If one looks wrong, stop and raise it rather than working
around it.

- The decision log in [overview.md](overview.md#decision-log).
- The contracts and invariants in [shared-contracts.md](shared-contracts.md).
- The phase order and the Phase 5 gate.
- Anything the repo's `CLAUDE.md` reserves for the user: snapshot and golden
  updates, tolerance changes, commits and pushes.

**What is yours.** Everything else:

- internal design;
- names other than the public API in the contracts;
- test structure and file layout;
- the order of work inside a phase;
- whether to delegate independent pieces (benchmarks on breeze, literature
  checks) to sub-agents.

Phase files describe a suggested approach. Use your judgment where you have
a better one, and note notable deviations in the PR description.

**Code in [designs.md](designs.md).** Some sections are verified reference
implementations that were executed on test geometries; the rest are interface
sketches whose interfaces and invariants matter more than their internals.
The legend at the top of designs.md says which is which.

**When reality disagrees with the plan.** Code drifts: line numbers are from
commit `9344c321`, so locate code by symbol. Measurements can also contradict
an assumption. Prefer the evidence. Make the smallest sensible adjustment and
record it, either in the phase's PR description or, if it changes a decision,
in the overview's decision log after asking. When a phase's results trigger a
deferred item ([overview open questions](overview.md#open-questions)), record
the trigger and propose a follow-up instead of implementing it.

**Thresholds.** These come in two kinds:

- **Hard.** Mathematical invariants, regression reproductions and bitwise
  equality must hold exactly.
- **Target.** Statistical recovery numbers in validation tables are starting
  targets, each with a rationale. If a target is missed, investigate, and
  report the measurement and your diagnosis. Tolerance changes need the
  user's approval.

**Reporting.** Each phase ends with a PR and a short summary for the user:
what was done, what the evidence shows, what was not verified, and anything
that needs their decision. Update `Status:` above as phases land.

## Reading order

For agent invocation, **load only the slice you need**:

1. **Working a specific phase?** Open the matching phase file. Each phase file is self-contained: it lists upstream files to read, contracts/designs it depends on, tasks, validation slice, and fixtures.
2. **Need shared semantics?** [shared-contracts.md](shared-contracts.md).
3. **Need a per-component design?** [designs.md](designs.md).
4. **Need broader scope / risks / dependency policy?** [overview.md](overview.md).
5. **Need data paths, GPU hosts or references?** [appendix.md](appendix.md).

## Files

- [overview.md](overview.md): integration points (file:line), goals and non-goals, tractability estimates, metrics, risks, open questions.
- [shared-contracts.md](shared-contracts.md): the `Momentum` API, detector layout attributes, projection protocol, result variables, simulator API and invariants.
- [designs.md](designs.md): velocity grids and kernel, 2-D and graph drift stencils, `MomentumBlock`, detector hidden layout, driver projections, simulators, direction measures, direction-coupled likelihood, theta sweeps.
- Phases (each ships as a separable PR):
  - [phase-1-velocity-operator.md](phase-1-velocity-operator.md): velocity grids, kernel, 2-D and graph drift stencils, `MomentumBlock` and simulators, tested in isolation.
  - [phase-2-velocity-augmented-decoder.md](phase-2-velocity-augmented-decoder.md): the `Momentum` transition, detector inference layout, driver projections and velocity outputs; simulated linear-track, W-track and open-field recovery.
  - [phase-3-tractability-real-geometry.md](phase-3-tractability-real-geometry.md): A100 benchmarks; 1-D graph vs 2-D on real geometries and paths; velocity grids, wall and dead-end rules, branch weights; triggered optimizations.
  - [phase-4-encoding-structure.md](phase-4-encoding-structure.md): held-out comparison of pooled vs direction- and journey-conditioned place fields on real running data; decides Phase 5.
  - [phase-5-direction-coupled-momentum.md](phase-5-direction-coupled-momentum.md): conditional; forward- and reverse-consistent momentum states with direction-conditioned fields.
  - [phase-6-non-local-momentum-detector.md](phase-6-non-local-momentum-detector.md): momentum non-local detector; replay-session simulator with theta sweeps and hover-and-jump; comparison against today's detector and a diffusion null.
  - [phase-7-replay-direction-measures.md](phase-7-replay-direction-measures.md): generalized forward/reverse (experienced flow, goal, heading, radial), novel and holding categories, theta-sweep descriptors.
  - [phase-8-real-data-evaluation.md](phase-8-real-data-evaluation.md): theta-structure check on running, detector comparison by theta phase, within-event evidence, direction analyses; report.
- [appendix.md](appendix.md): GPU hosts, real-data locations and cached keys, references.
