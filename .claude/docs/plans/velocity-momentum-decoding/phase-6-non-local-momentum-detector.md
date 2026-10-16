# Phase 6 — Non-local detector with momentum

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D8, D11](designs.md#d8-simulators)

This phase puts momentum where it matters scientifically. The Non-Local
Continuous state becomes velocity-augmented, and Local, No-Spike and
Non-Local Fragmented are unchanged. If Phase 5 ran, a variant uses the
forward/reverse-consistent pair. The representation comes from Phase 3:
graph-aware 1-D on tracks, 2-D in open fields.

Validation uses simulated sessions with labelled events and theta sweeps
during running. Running follows real behavioural paths in the Phase 3
geometries, plus a simulated open field. The model is compared against the
current detector and a multi-speed diffusion null.

**Decision ([D11](designs.md#d11-theta-sweeps-simulation-and-labels)).** The
part of a theta sweep that moves away from the animal counts as non-local.
Expect labels to switch within a theta cycle; every evaluation reports them by
running state, theta phase and distance ahead.

**Inputs to read first:**

- `src/non_local_detector/models/_defaults.py:124-201` (`non_local_defaults`):
  the states, discrete transition matrix (`:147-176`) and stickiness
  (`:179-181`) to mirror.
- `src/non_local_detector/models/_defaults.py:255-274` (`_initialize_params`).
- `src/non_local_detector/models/non_local_model.py:231-291` and `:417-477`:
  the `NonLocalSortedSpikesDetector` / `NonLocalClusterlessDetector`
  constructors. Also `:24-76` (`_get_conditional_non_local_posterior`,
  which uses states 2 and 3).
- `src/non_local_detector/models/base.py:1394-1471`
  (`_compute_non_local_position_penalty`). It is added in the output layout
  before expansion, so it applies equally to every velocity bin. It shapes
  where the Local/Non-Local boundary falls inside a sweep.
- Phase 2 `docs/velocity_transitions.md`. Phase 3
  `docs/performance_artifacts/momentum/README.md` (representation, wall and
  dead-end rules, velocity grid, branch weights, costs). Phase 4
  `docs/encoding_structure.md` and Phase 5 (if it ran).

**Contracts referenced:**

- [Momentum](shared-contracts.md#1-momentum-transition-type).
- [Result variables](shared-contracts.md#5-result-variables).
- [Simulator API](shared-contracts.md#6-simulator-api): adds
  `simulate_replay_session` with theta sweeps and hover-and-jump events.
- [Invariant 4](shared-contracts.md#7-invariants-do-not-weaken).

**Designs referenced:** [D6](designs.md#d6-hidden-layout-in-the-detector)
(entry weights), [D8 item 4](designs.md#d8-simulators),
[D11](designs.md#d11-theta-sweeps-simulation-and-labels).

## Tasks

- **Defaults.** Add `_ModelDefaults.non_local_momentum_defaults(representation,
  direction_coupled=False)` in `models/_defaults.py`. It copies
  `non_local_defaults` with these changes:
  - `continuous_transition_types[2][2] = Momentum(...)`, with velocity grid,
    kernel, wall/dead-end rules and branch weights from Phase 3. Use the
    log-spaced compressed-speed grid. The kernel parameters must pass the
    float32 irreducibility check (invariant 8), and the velocity prior is
    explicit (uniform unless measurements justify another symmetric choice).
  - The state name stays **"Non-Local Continuous"**, so downstream code that
    selects states by name (`non_local_model.py:62-63`, spyglass) keeps
    working.
  - With `direction_coupled=True` (only if Phase 5 ran), the momentum state is
    replaced by **"Non-Local Forward"** and **"Non-Local Reverse"**, and
    `get_posterior` / `_get_conditional_non_local_posterior` sum them as the
    continuous non-local group. The CHANGELOG records that this variant
    renames the state, so name-based selection must use the group helper.
  - Discrete transitions and stickiness are identical. Entry into a momentum
    state is spread over velocity bins by the prior (D6), and in the coupled
    variant split equally between forward and reverse, so the group-level
    entry probability equals today's.
- **Classes.** Add `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalMomentumClusterlessDetector` in `models/non_local_model.py`,
  following the existing constructors. They default to
  `transition_representation="auto"` at fit (dense is rejected). Export them
  from `models/__init__.py` and the package root.
- **Replay-session simulator.** Add `simulate_replay_session` to
  `simulate/momentum.py` (D8 item 4, D11). Running rows carry theta sweeps,
  scaled with speed and alternating at junctions. Events are momentum,
  diffusion, stationary, hover-and-jump, fragmented and no-spike, with
  participation, gain variability and overdispersion. The truth table
  includes `distance_ahead`, `theta_phase` and `event_start_distance`.
- **EM check.** Run `estimate_parameters` on the momentum detector with a
  simulated session. Discrete transitions and the encoding refit (local
  weights) must work, with the velocity part of the initial conditions fixed
  at the prior.
- **Documentation:**
  - `docs/velocity_transitions.md`: a "Non-local momentum detector" section
    covering:
    - the state mapping, and why Local is unchanged;
    - entry probabilities;
    - the theta-sweep decision and how to read labels by theta phase and
      distance ahead;
    - what the velocity posterior means during events;
    - how to compare against the standard detector;
    - the multi-environment limitation (remote replay of another environment
      still needs the existing multi-environment models).
  - README: the models list gains the momentum detectors.
  - CHANGELOG.

## Deliberately not in this phase

- Entry centred on the animal (a time-varying entry block): measure first
  ([overview Q4](overview.md#open-questions)). This phase reports
  `event_start_distance` so the trigger can fire.
- An animal-anchored theta-sweep *state*: deferred. Sweeps are handled by the
  decision above.
- Direction measures (forward/reverse frames, sweep descriptors): Phase 7.
- Real spikes in the detector: Phase 8.
- Any change to `NonLocalSortedSpikesDetector` / `NonLocalClusterlessDetector`
  or their defaults (invariant 4).

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/models/test_non_local_momentum.py::test_reduces_to_non_local` | 2-D momentum detector with `Momentum(VelocityGrid([[0,0]]), position_std=sqrt(6))` vs `NonLocalSortedSpikesDetector` (structured, same data): state probabilities and posteriors equal within float32 rounding (rtol 1e-5) |
| `::test_conditional_non_local_posterior` | `_get_conditional_non_local_posterior` and `get_posterior` run on momentum results (pooled and coupled variants) and give normalized output |
| `::test_entry_probability_matches` | One-step predicted probability of entering the continuous non-local group from Local equals the standard detector's |
| `::test_em_runs` (`integration`) | EM over 3 iterations: log-likelihood non-decreasing, discrete transition rows stochastic, velocity initial-condition part equals the prior |
| `tests/simulate/test_replay_session.py` (`unit`) | Truth labels and positions are consistent; momentum events have the requested speed (±10%); hover-and-jump events hold and jump at the requested period; sweeps scale with speed and alternate at junctions when asked; spikes are centred-jittered; no-spike events have zero spikes |
| `::test_classification_track_graph` (`slow`) | Simulated W-track session (graph representation), 40 events (about 7 per kind), theta sweeps on, 5 seeds. **Immobility rows:** per-row Local/Non-Local/No-Spike accuracy within 2 points of the standard detector on non-momentum events, and higher on momentum events. **Running rows:** non-local recall for `distance_ahead > local_radius_cm` (5/10/20 cm) is reported, and must be ≥ the standard detector's at 20 cm. Mean decoded mental speed on momentum events is within 25% of the truth. |
| `::test_classification_open_field` (`slow`) | The same criteria in a 2-D open field |
| `::test_hover_jump_vs_momentum` (`slow`) | Hover-and-jump events: report the per-event evidence difference vs smooth momentum and diffusion. Assert only that outputs are finite and the report table is produced; this measures identifiability, it does not assume it. |
| `docs/performance_artifacts/momentum/run_detector_sim.py` (manual, breeze) | Both real geometries with real paths, 200 events, theta sweeps on. The table records accuracy by state, theta phase and distance ahead; per-event log-evidence (momentum detector vs standard vs 3-speed diffusion null); `event_start_distance` distribution; run time and memory. |

Define the 3-speed diffusion null as a generic `SortedSpikesDetector`. Its
states are Local, No-Spike, three `RandomWalk` non-local states with variances
{6, 60, 600} cm² per step, and Fragmented. On graphs use `RandomWalk` with
`use_manifold_distance`, or its graph equivalent. Build it in a fixture so
every comparison uses the same null.

## Fixtures

- `replay_session_w_track` and `replay_session_open_field`: in
  `tests/models/conftest.py`, synthesized and seeded. The W-track is a graph
  at 2 cm; the open field is 100×100 cm at 4 cm; both have 80 cells, 60 s at
  500 Hz.
- Real-geometry sessions are generated on breeze from the Phase 3 exports and
  are not checked in.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- The existing non-local detectors' golden/snapshot outputs are unchanged.
