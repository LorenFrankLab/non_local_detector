# Phase 6 — Non-local detector with momentum

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D8, D11](designs.md#d8-simulators)

## Goal

Put momentum where it matters scientifically: in the non-local state of the
Local / No-Spike / Non-Local detector. This phase adds momentum variants of
the non-local detectors in which the Non-Local Continuous state is
velocity-augmented, while Local, No-Spike and Non-Local Fragmented stay as
they are. If Phase 5 ran, a variant uses its forward/reverse-consistent pair
instead. The representation is the one Phase 3 chose: graph-aware 1-D on
tracks, 2-D in open fields.

It also adds the replay-session simulator (labelled events plus theta sweeps
during running) and uses it to compare the momentum detector against today's
detector and a multi-speed diffusion null. Phase 7 builds direction measures
on these detectors, and Phase 8 runs them on real recordings, so this phase
fixes the detector defaults and establishes on simulated data what the
detector can and cannot distinguish.

## Done when

- `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalMomentumClusterlessDetector` exist, are exported, and with a
  zero-velocity grid reproduce `NonLocalSortedSpikesDetector` within float32
  rounding.
- The group-level entry probability into continuous non-local equals today's,
  and the conditional non-local posterior helpers work on momentum results
  (pooled and, if Phase 5 ran, coupled).
- `simulate_replay_session` produces sessions whose truth table and spikes
  match the requested events and sweeps.
- Classification on simulated W-track and open-field sessions is measured and
  reported by running state, theta phase and distance ahead, against the
  targets in the validation table; hover-and-jump identifiability is measured
  and reported.
- EM runs on the momentum detector with the velocity prior held fixed.
- `docs/velocity_transitions.md`, README and CHANGELOG describe the new
  detectors; existing detectors' golden and snapshot outputs are unchanged.

## Fixed decisions and constraints

Line numbers below are from commit `9344c321` and drift; locate code by
symbol name.

- **Theta-sweep labels (user decision,
  [D11](designs.md#d11-theta-sweeps-simulation-and-labels)).** The part of a
  theta sweep that moves away from the animal counts as non-local; the part
  near the animal stays Local. Labels are therefore expected to switch within
  a theta cycle, and every evaluation reports them by running state, theta
  phase and distance ahead, so the relabelling of running time is measured
  rather than hidden.
- **State name stays "Non-Local Continuous"** in the pooled detector.
  Downstream code selects states by name: spyglass does, and
  `_get_conditional_non_local_posterior` (`models/non_local_model.py:62-63`)
  takes the third and fourth unique state names and then `.sel(state=name)`.
  Keeping the name and position means both keep working unchanged on the
  output layout.
- **Coupled variant renames the state.** With `direction_coupled=True` (only
  meaningful if Phase 5 ran), the momentum state is replaced by
  "Non-Local Forward" and "Non-Local Reverse". This shifts unique-state
  positions, so `_get_conditional_non_local_posterior` (and its public
  `get_conditional_non_local_posterior` wrappers) must sum the pair as the
  continuous non-local group. The CHANGELOG records the rename and says
  name-based selection on this variant must go through the group helper.
- **Group-level entry probability equals today's.** Discrete transitions and
  stickiness are copied unchanged from `non_local_defaults` (Local →
  Non-Local Continuous is (1 − 0.99 − 0.005)/2 = 0.0025 per step today).
  Entry into a momentum state is spread over velocity bins by the velocity
  prior ([D6](designs.md#d6-hidden-layout-in-the-detector)); in the coupled
  variant it is split equally between forward and reverse. This keeps the
  comparison with today's detector about dynamics, not about entry rates.
- **Existing detectors are unchanged** (invariant 4): no change to
  `NonLocalSortedSpikesDetector`, `NonLocalClusterlessDetector` or
  `non_local_defaults`, and their golden/snapshot outputs stay bitwise
  identical. The momentum detectors are new classes.
- **Kernel and prior.** The velocity kernel passes the float32
  irreducibility check (invariant 8), and the velocity prior is explicit:
  uniform unless measurements justify another symmetric choice. The Phase 2
  placeholder kernel (persistence 0.98, acceleration_std 20 cm/s) is
  reducible on coarse speed grids ([overview Q1](overview.md#open-questions)),
  so it cannot simply be inherited. Velocity grid (log-spaced
  compressed-speed), kernel, wall/dead-end rules and branch weights come from
  Phase 3's recorded choices.
- **Representation.** Dense transitions are rejected for velocity-augmented
  states (D6, invariant 9), so the classes default to
  `transition_representation="auto"`.
- **Hover-and-jump identifiability is measured, not assumed.** The test
  asserts only that outputs are finite and the report is produced
  ([overview risks](overview.md#risks-and-mitigations)); Phase 8 follows up
  with decoded-speed spectra.
- **The 3-speed diffusion null** is a generic `SortedSpikesDetector` with
  states Local, No-Spike, three `RandomWalk` non-local states with variances
  {6, 60, 600} cm² per step, and Fragmented. On graphs it uses `RandomWalk`
  with `use_manifold_distance` (or its graph equivalent). It is built in one
  fixture so every comparison uses the same null.
- **Classification thresholds in the validation table are initial targets.**
  If a measured value misses, investigate and report the measurement; do not
  loosen the threshold without user approval (CLAUDE.md tolerance rule).

## Context to read

- `src/non_local_detector/models/_defaults.py:124-201` (`non_local_defaults`):
  the states, discrete transition matrix (`:147-176`) and stickiness
  (`:179-181`) to mirror; `:255-274` (`_initialize_params`).
- `src/non_local_detector/models/non_local_model.py:231-291` and `:417-477`:
  the `NonLocalSortedSpikesDetector` / `NonLocalClusterlessDetector`
  constructors; `:24-76` (`_get_conditional_non_local_posterior`).
- `src/non_local_detector/models/base.py:1394-1471`
  (`_compute_non_local_position_penalty`). It is added in the output layout
  before expansion, so it applies equally to every velocity bin. It shapes
  where the Local/Non-Local boundary falls inside a sweep, so evaluations
  report its setting (D11).
- Phase 2 `docs/velocity_transitions.md`; Phase 3
  `docs/performance_artifacts/momentum/README.md` (representation, wall and
  dead-end rules, velocity grid, branch weights, costs); Phase 4
  `docs/encoding_structure.md`; Phase 5's docs section, if it ran.
- Contracts: [Momentum](shared-contracts.md#1-momentum-transition-type),
  [result variables](shared-contracts.md#5-result-variables),
  [simulator API](shared-contracts.md#6-simulator-api) (this phase adds
  `simulate_replay_session`), [invariants](shared-contracts.md#7-invariants).
- Designs: [D6](designs.md#d6-hidden-layout-in-the-detector) (entry weights),
  [D8 item 4](designs.md#d8-simulators) and
  [D11](designs.md#d11-theta-sweeps-simulation-and-labels). These are
  interface sketches: the signatures, truth-table columns and invariants
  matter; internals are flexible.

## Suggested approach

The pieces below are a suggested decomposition. You may restructure, rename
or choose a different method when you have a reason, as long as the fixed
decisions hold; record notable deviations in the PR description.

- **Defaults.** A `_ModelDefaults.non_local_momentum_defaults(representation,
  direction_coupled=False)` in `models/_defaults.py` that copies
  `non_local_defaults` and sets `continuous_transition_types[2][2]` to a
  `Momentum` built from Phase 3's choices. In the coupled variant, the pair
  replaces that state as described above.
- **Classes.** `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalMomentumClusterlessDetector` in `models/non_local_model.py`,
  following the existing constructors, exported from `models/__init__.py`
  and the package root.
- **Replay-session simulator.** `simulate_replay_session` in
  `simulate/momentum.py` (D8 item 4, D11). Running rows carry theta sweeps
  that scale with speed and alternate at junctions. Event kinds are momentum,
  diffusion, stationary, hover-and-jump, fragmented and no-spike, with
  participation, gain variability and overdispersion. The truth table
  includes `distance_ahead`, `theta_phase` and `event_start_distance`.
- **EM.** Check that `estimate_parameters` on the momentum detector with a
  simulated session updates discrete transitions and the encoding refit
  (local weights), with the velocity part of the initial conditions held at
  the prior.
- **Documentation.** A "Non-local momentum detector" section in
  `docs/velocity_transitions.md` covering: the state mapping and why Local is
  unchanged; entry probabilities; the theta-sweep decision and how to read
  labels by theta phase and distance ahead; what the velocity posterior means
  during events; how to compare against the standard detector; and the
  multi-environment limitation (remote replay of another environment still
  needs the existing multi-environment models). README's model list gains the
  momentum detectors; CHANGELOG entry (including the coupled-variant rename).

## Validation

Test names are suggestions. `slow` tests run in CI, so keep each under about
a minute or move it to `benchmarks/` ([overview](overview.md#current-codebase-integration-points)).

| Behaviour to establish | Evidence | Kind |
| --- | --- | --- |
| Momentum detector reduces to today's detector | 2-D detector with `Momentum(VelocityGrid([[0,0]]), position_std=sqrt(6))` (matching `RandomWalk`'s default `movement_var=6.0`) vs `NonLocalSortedSpikesDetector` (structured, same data): state probabilities and posteriors equal within float32 rounding (rtol 1e-5). E.g. `tests/models/test_non_local_momentum.py::test_reduces_to_non_local` | Hard |
| Conditional posterior helpers work | `_get_conditional_non_local_posterior` and `get_conditional_non_local_posterior` run on momentum results (pooled and coupled variants) and give normalized output | Hard |
| Entry probability unchanged | One-step predicted probability of entering the continuous non-local group from Local equals the standard detector's | Hard |
| EM runs (`integration`) | 3 iterations: log-likelihood non-decreasing, discrete transition rows stochastic, velocity initial-condition part equals the prior | Hard |
| Simulator is correct (`unit`, e.g. `tests/simulate/test_replay_session.py`) | Truth labels and positions are consistent; momentum events have the requested speed (±10%); hover-and-jump events hold and jump at the requested period; sweeps scale with speed and alternate at junctions when asked; spikes are centre-jittered; no-spike events have zero spikes | Hard |
| Classification on a track graph (`slow`) | Simulated W-track session (graph representation), 40 events (about 7 per kind), theta sweeps on, 5 seeds. **Immobility rows:** per-row Local/Non-Local/No-Spike accuracy within 2 points of the standard detector on non-momentum events, and higher on momentum events. **Running rows:** non-local recall for `distance_ahead > local_radius_cm` reported at 5/10/20 cm, and ≥ the standard detector's at 20 cm. Mean decoded mental speed on momentum events within 25% of the truth. | Target (metrics in [overview](overview.md#metrics)) |
| Classification in an open field (`slow`) | The same criteria in a 2-D open field | Target |
| Hover-and-jump identifiability (`slow`) | Per-event evidence difference of hover-and-jump events vs smooth momentum and diffusion, reported as a table. Assert only finite outputs and that the table is produced. | Measurement |
| Real geometries (manual, breeze; e.g. `docs/performance_artifacts/momentum/run_detector_sim.py`) | Both real geometries with real paths, 200 events, theta sweeps on. Table: accuracy by state, theta phase and distance ahead; per-event log-evidence (momentum detector vs standard vs 3-speed diffusion null); `event_start_distance` distribution; run time and memory. | Measurement |

The 5/10/20 cm radii follow D11: no single `local_radius_cm` is privileged.
The `event_start_distance` distribution feeds the deferred animal-centred
entry decision ([overview Q4](overview.md#open-questions)).

**Fixtures.** `replay_session_w_track` and `replay_session_open_field` in
`tests/models/conftest.py`, synthesized and seeded: the W-track is a graph at
2 cm, the open field 100×100 cm at 4 cm; both have 80 cells, 60 s at 500 Hz.
The diffusion null is also a fixture. Real-geometry sessions are generated on
breeze from the Phase 3 exports and are not checked in.

## Out of scope

- Entry centred on the animal (a time-varying entry block): measure first
  ([overview Q4](overview.md#open-questions)). This phase reports
  `event_start_distance` so that trigger can fire.
- An animal-anchored theta-sweep *state*: deferred, because sweeps are
  handled by the labelling decision above.
- Direction measures (forward/reverse frames, sweep descriptors): Phase 7.
- Real spikes in the detector: Phase 8.
- Changes to the existing non-local detectors or their defaults
  (invariant 4).

## Review

Before opening the PR, dispatch `code-reviewer` (or an equivalent
independent reviewer) against the diff. Beyond the global checklist, confirm:

- The fixed decisions hold, in particular the state name, the coupled-variant
  rename in the CHANGELOG, and the unchanged entry probability.
- No scope creep into the out-of-scope items.
- Validation tests exercise the asserted behaviour (no tautologies or
  mock-only assertions; `testing-anti-patterns`), shared setup is in
  fixtures, and slow/integration tests are marked. Target misses are
  reported with measurements, not hidden.
- Docstrings, test names and module names don't reference this plan or its
  milestones.
- User-facing docs (velocity_transitions.md, README, CHANGELOG) are updated.
- The existing non-local detectors' golden/snapshot outputs are unchanged.
