# Phase 7 — Generalized forward/reverse and theta-sweep measures

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D9](designs.md#d9-direction-measures)

Adds per-row direction measures computed from the joint (position, velocity)
posterior. These generalize forward/reverse replay to track graphs and 2-D
with four reference frames: experienced flow, goal, animal heading and
radial-from-animal. The categories include novel paths and holding still.
Theta-sweep descriptors are added as post-hoc functions using theta phase. The
velocity prior stays direction-neutral, so any direction found comes from the
spikes. If Phase 5 ran, the forward/reverse-consistent state posterior is
reported beside the experienced-flow measure as an independent reading.
Validation is on simulations with known direction, including mid-event
reversals, novel paths and alternating theta sweeps.

**Inputs to read first:**

- [designs D9](designs.md#d9-direction-measures): frames, categories,
  thresholds and the null.
- [designs D7](designs.md#d7-driver-projections) and the Phase 2
  `HiddenMarginal`/`WeightedSums`. The `row_start` argument is what per-row
  covariate projections use.
- `src/non_local_detector/analysis/distance2D.py:284`
  (`head_direction_simliarity`) and `:437` (`get_velocity`): reuse them for
  head direction and behavioural velocity.
- `src/non_local_detector/analysis/distance1D.py:395`
  (`get_ahead_behind_distance`): the existing 1-D ahead/behind convention.
  New measures must use the same sign convention when restricted to a line.
- Environment distances: `environment.py` `get_distances_to_interior_bins`
  and `distance_between_nodes_` (graph or Euclidean), for the goal field.

**Contracts referenced:** [Projection protocol](shared-contracts.md#4-projection-protocol),
[Result variables](shared-contracts.md#5-result-variables) (adds
`direction_<frame>`), [Detector layout attributes](shared-contracts.md#3-detector-layout-attributes)
(`inference_velocity_`, `inference_to_output_`).

**Designs referenced:** [D9](designs.md#d9-direction-measures).

## Tasks

- **`analysis/replay_direction.py`**, implementing D9:
  - `experienced_flow_field(environment, position, velocity, heading_bins,
    min_speed, smoothing_std)`;
  - `goal_direction_field(environment, goal_bins)`;
  - `direction_projection(model, frame, **params)`, returning a projection
    plus category labels for the frame;
  - `animal_heading_direction(...)`:
    - on 2-D grids, post hoc from the velocity marginal;
    - on track graphs, a per-row projection on the joint using
      `graph_bin_tangents`, because the edge-relative velocity marginal cannot
      give a heading (D7, D9);
  - `theta_phase_null(theta_phase, cycle_ids, rng)`: a random phase offset
    per cycle (D9 theta-phase null), used by every theta-locked statistic;
  - `theta_sweep_descriptors(results, theta_phase, head_direction,
    environment)`. Cycles are cut at a fixed theta phase, chosen by maximizing
    the mean sweep length (report the phase). On graphs, the lateral sign is
    replaced by *which branch* the sweep enters past a junction;
  - `rotate_reference(...)` and `direction_null(...)`;
  - `direction_agreement(direction_measure, forward_reverse_state_probability)`,
    available when Phase 5 ran: agreement rate and a confusion table between
    the experienced-flow reading and the coupled-state reading.
- **Predict hook.** Add `direction_measures: dict[str, Projection] | None` to
  both `predict` methods. The detector forwards them as projections with
  source `"acausal"`, and the results gain variables `direction_<frame>` with
  dims `(time, <frame>_category)` and category coordinates. Without a hidden
  state this raises `ValidationError`.
- **Simulated validation scenes** in the test fixtures:
  - Straight runs along a corridor, both directions, with a known
    experienced-flow field from simulated back-and-forth behaviour.
  - Runs toward and away from a goal well.
  - A mid-event reversal (forward 50 ms, then reverse 50 ms).
  - A novel diagonal path through an open field whose behaviour was only
    along the axes.
  - Stationary remote events.
- **Documentation:**
  - `docs/replay_direction.md`, covering:
    - the frames and what each one asks;
    - why direction comes from velocity rather than fitted lines;
    - the categories (including novel and holding);
    - thresholds;
    - the rotation null;
    - frames can disagree, illustrated by reverse replay at the end of a
      track;
    - theta-sweep descriptors;
    - a worked example.
  - README and CHANGELOG.

## Deliberately not in this phase

- Direction-biased (flow-following) *dynamics*: a model-comparison extension,
  deferred until Phase 8 shows experienced-flow structure
  ([overview non-goals](overview.md#non-goals)). The forward/reverse-consistent
  *likelihood* states are Phase 5, not this phase.
- An animal-centred sweep *state* with theta-phase-dependent drift: deferred.
- Event detection and segmentation. Measures are per row; event-level
  summaries are a sum over rows inside events given by the caller.

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/analysis/test_replay_direction.py::test_flow_field_two_directions` | Back-and-forth behaviour on a corridor gives H with two peaks (0° and 180°) per interior bin. Velocity bins along the corridor are "both"; perpendicular ones are "novel". |
| `::test_category_weights_partition` | For every frame, category weights over each inference bin sum to 1 (a partition). Holding equals the zero-velocity and low-speed bins. |
| `::test_projection_matches_numpy` | Static and per-row projections equal NumPy references computed from a stored joint posterior on a small model. |
| `::test_forward_reverse_recovery` (`slow`) | Simulated forward and reverse events on a corridor with one-way experienced flow: P(forward) > 0.7 on forward events and P(reverse) > 0.7 on reverse ones (median over rows after 20 ms). |
| `::test_mid_event_reversal` (`slow`) | P(forward) − P(reverse) changes sign within ±15 ms of the true reversal. |
| `::test_novel_path` (`slow`) | A diagonal path through axis-only experience: P(novel) > 0.5 median. |
| `::test_goal_and_radial_frames` (`slow`) | Toward-goal events have P(toward) > 0.7. An event launched outward from the animal's position has P(outward) > 0.7. |
| `::test_rotation_null` | With rotations in (30°, 330°), the null distribution of event-level P(forward) is below the true value for clean forward events in ≥ 95% of rotations. |
| `::test_theta_sweep_descriptors` | 2-D: simulated sweeps (`simulate_replay_session` with `theta`) alternating ±30° from the heading each 125 ms cycle; recovered lateral sign alternates in ≥ 80% of cycles, and length is within 25%. Graph: at a W-track junction with `alternate=True`, the recovered branch alternates in ≥ 80% of cycles. |
| `::test_graph_heading_needs_joint` | On a graph with physically opposed edges, two joints with identical position and signed-speed marginals but opposite physical velocity get different animal-heading categories and opposite sweep vectors. A marginal-only implementation would fail this test. |
| `::test_theta_phase_null_removes_locking` | On simulated sweeps phase-locked at a fixed-frequency 8 Hz (`simulate_replay_session` with `theta`), the Rayleigh resultant length of reset phases is far above the null. Under `theta_phase_null` the null distribution's median is at chance (Rayleigh p > 0.05 in ≥ 90% of draws). A cycle *permutation* is shown to leave the statistic unchanged, documenting why it is not used. |
| `::test_graph_flow_field` | On a W-track graph with back-and-forth behaviour, both travel directions are "both". On an edge travelled one way only, the opposite direction is "reverse" and never "novel". |
| `::test_direction_agreement` (`slow`, only if Phase 5 ran) | On simulated direction-tuned data, the experienced-flow reading and the forward/reverse-consistent state reading agree on ≥ 80% of moving event rows |
| `::test_requires_hidden_state` | Passing direction measures to a model without a velocity-augmented state raises `ValidationError`. |

## Fixtures

The scenes are synthesized in `tests/analysis/conftest.py` with Phase 1 and 6
simulators: a corridor 4 bins wide and 60 bins long, and a 100×100 open field
at 4 cm. All are seeded.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Run `scientific-code-change-audit` on the category weights: angle conventions, sign of cross products, and heading-bin alignment are easy to get silently wrong.
