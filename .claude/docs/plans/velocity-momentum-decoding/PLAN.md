# Velocity-Augmented (Momentum) Decoding Implementation Plan

**Status:** Not started.

This plan adds decoding of a latent **position × velocity** state. Position
(1-D or 2-D) then moves with a hidden velocity that changes slowly
("momentum"), with explicit rules for walls and for the edges of the velocity
grid. It builds up in stages:

1. A tested transition operator and simulators.
2. A single-state momentum decoder, validated on simulated 1-D and 2-D data.
3. Measured cost on one A100, with simulated spikes on real track geometries
   (W-track, spatial-bandit maze).
4. A non-local detector in which momentum replaces the Non-Local Continuous
   state.
5. Generalized forward/reverse replay and theta-sweep measures computed from
   the joint posterior.
6. An evaluation on real recordings.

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
- [designs.md](designs.md): joint layout, velocity grids, velocity kernel, drift stencil and wall rules, `MomentumBlock`, detector hidden layout, driver projections, simulators, direction measures.
- Phases (each ships as a separable PR):
  - [phase-1-velocity-operator.md](phase-1-velocity-operator.md): velocity grids, kernel, drift stencil, `MomentumBlock` and simulators, tested in isolation.
  - [phase-2-velocity-augmented-decoder.md](phase-2-velocity-augmented-decoder.md): the `Momentum` transition, detector inference layout, driver projections and velocity outputs; simulated 1-D/2-D recovery, calibration and model selection.
  - [phase-3-tractability-real-geometry.md](phase-3-tractability-real-geometry.md): A100 benchmarks, simulated spikes on real geometries and paths, wall-rule decision, triggered optimizations.
  - [phase-4-non-local-momentum-detector.md](phase-4-non-local-momentum-detector.md): momentum non-local detector, replay-session simulator, comparison against the current detector and a diffusion null.
  - [phase-5-replay-direction-measures.md](phase-5-replay-direction-measures.md): generalized forward/reverse (experienced flow, goal, heading, radial), novel and holding categories, theta-sweep descriptors.
  - [phase-6-real-data-evaluation.md](phase-6-real-data-evaluation.md): running-period velocity check, detector comparison, evidence and direction analyses on real recordings; report.
- [appendix.md](appendix.md): GPU hosts, real-data locations and columns, references.
