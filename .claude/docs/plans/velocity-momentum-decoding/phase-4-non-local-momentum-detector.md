# Phase 4 — Non-local detector with momentum

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D8.4](designs.md#d8-simulators)

Puts momentum where it matters scientifically. The Non-Local Continuous state
becomes a velocity-augmented state, and Local, No-Spike and Non-Local
Fragmented are unchanged. Validation uses simulated sessions with labelled
events: Local behaviour plus momentum, diffusion, stationary-remote,
fragmented and no-spike events. It runs first in an open field and then in
the Phase 3 real geometries. The model is compared against the current
detector and a multi-speed diffusion null.

**Inputs to read first:**

- `src/non_local_detector/models/_defaults.py:124-201` (`non_local_defaults`):
  the states, discrete transition matrix (`:147-176`) and stickiness
  (`:179-181`) to mirror.
- `src/non_local_detector/models/_defaults.py:255-274` (`_initialize_params`).
- `src/non_local_detector/models/non_local_model.py:231-291` and `:417-477`
  (`NonLocalSortedSpikesDetector` / `NonLocalClusterlessDetector`
  constructors), and `:24-76` (`_get_conditional_non_local_posterior`, which
  uses states 2 and 3).
- `src/non_local_detector/models/base.py:1394-1471`
  (`_compute_non_local_position_penalty`). It is added in the output layout
  before expansion, so it applies equally to every velocity bin.
- Phase 2 `docs/velocity_transitions.md`; Phase 3
  `docs/performance_artifacts/momentum/README.md` (chosen wall rule, S,
  costs).

**Contracts referenced:**

- [Momentum](shared-contracts.md#1-momentum-transition-type).
- [Result variables](shared-contracts.md#5-result-variables).
- [Simulator API](shared-contracts.md#6-simulator-api): adds
  `simulate_replay_session`.
- [Invariant 4](shared-contracts.md#7-invariants-do-not-weaken).

**Designs referenced:** [D6](designs.md#d6-hidden-layout-in-the-detector)
(entry weights), [D8 item 4](designs.md#d8-simulators).

## Tasks

- **Defaults.** Add `_ModelDefaults.non_local_momentum_defaults()` in
  `models/_defaults.py`. It is a copy of `non_local_defaults` with these
  differences:
  - `continuous_transition_types[2][2] = Momentum(...)`. Its velocity grid,
    kernel and wall rule come from Phase 2 and 3 measurements
    ([overview Q1, Q2](overview.md#open-questions)). The speeds cover the
    compressed non-local range; the provisional choice is polar, 8 headings
    × {25, 100, 400, 1000} cm/s plus stationary.
  - The state name stays **"Non-Local Continuous"**, so downstream code that
    selects states by name (`non_local_model.py:62-63`, spyglass) works
    unchanged.
  - Discrete transitions and stickiness are identical. Entry into the state
    is spread over velocity bins by the velocity prior (D6), so the
    group-level entry probability equals today's.
- **Classes.** Add `NonLocalMomentumSortedSpikesDetector` and
  `NonLocalMomentumClusterlessDetector` in `models/non_local_model.py`,
  following the existing constructors and using the new defaults. They
  default to `transition_representation="auto"` at fit, since dense is
  rejected. Export them from `models/__init__.py` and the package root.
- **Replay-session simulator.** Add `simulate_replay_session` to
  `simulate/momentum.py` (D8 item 4).
  - Local rows follow a behaviour path: simulated for the open field, or the
    Phase 3 exported real path.
  - Each event kind has its generator:
    - momentum: continuous model at compressed speed;
    - diffusion: a Gaussian random walk;
    - stationary: a fixed remote position;
    - fragmented: a uniform redraw every row;
    - no_spike: zero rates.
  - Returns spikes plus a per-row truth table.
- **EM check.** Run `estimate_parameters` on the momentum detector with the
  simulated session. It must fit the discrete transitions and refit the
  encoding model (local weights), with the velocity part of the initial
  conditions fixed at the prior (Phase 2 behaviour).
- **Documentation:**
  - `docs/velocity_transitions.md`: a "Non-local momentum detector" section
    covering the state mapping (Local unchanged and why), entry
    probabilities, what the velocity posterior means during non-local
    events, and how to compare against the standard detector.
  - README: the models list gains the momentum detectors.
  - CHANGELOG.

## Deliberately not in this phase

- Entry centred on the animal (time-varying entry block):
  [overview Q4](overview.md#open-questions).
- Direction measures (forward/reverse, sweeps): Phase 5.
- Real spikes: Phase 6.
- Any change to `NonLocalSortedSpikesDetector` / `NonLocalClusterlessDetector`
  or their defaults (invariant 4).

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/models/test_non_local_momentum.py::test_reduces_to_non_local` | Momentum detector with `Momentum(VelocityGrid([[0,0]]), position_std=sqrt(6))` vs `NonLocalSortedSpikesDetector` (structured, same data): state probabilities and posteriors equal within float32 rounding (rtol 1e-5). |
| `tests/models/test_non_local_momentum.py::test_conditional_non_local_posterior` | `_get_conditional_non_local_posterior` and `get_posterior` run on momentum results and give normalized output. |
| `tests/models/test_non_local_momentum.py::test_entry_probability_matches` | One-step predicted probability of entering Non-Local Continuous from Local equals the standard detector's (velocity prior sums to 1). |
| `tests/models/test_non_local_momentum.py::test_em_runs` (`integration`) | EM over 3 iterations: log-likelihood non-decreasing, discrete transition rows stochastic, velocity initial-condition part equals the prior. |
| `tests/simulate/test_replay_session.py` (`unit`) | Truth labels and positions are consistent. Momentum events have the requested speed (±10%). Spikes are centred-jittered. No-spike events have zero spikes. |
| `tests/models/test_non_local_momentum.py::test_classification_open_field` (`slow`) | Simulated open-field session, 40 events (8 per kind), 5 seeds. Per-row Local/Non-Local/No-Spike accuracy within 2 points of the standard detector on non-momentum events and higher on momentum events. Mean decoded mental speed on momentum events within 25% of the truth. |
| `docs/performance_artifacts/momentum/run_detector_sim.py` (manual, breeze) | Same as above on both real geometries with 200 events. The table records accuracy, per-event log-evidence differences (momentum detector vs standard vs 3-speed diffusion null), and run time and memory. |

Define the 3-speed diffusion null as a generic `SortedSpikesDetector`. Its
states are Local, No-Spike, three `RandomWalk` non-local states with variances
{6, 60, 600} cm² per step, and Fragmented. Build it in a fixture so every
comparison uses the same null.

## Fixtures

- `replay_session_open_field`: in `tests/models/conftest.py`, synthesized and
  seeded; 100×100 cm, 4 cm bins, 80 cells, 60 s at 500 Hz.
- Real-geometry sessions are generated on breeze from the Phase 3 exports
  (`/cumulus/edeno/non_local_detector_artifacts/momentum/`) and are not
  checked in.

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
