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
