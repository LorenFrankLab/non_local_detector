# Phase 7 — Generalized forward/reverse and theta-sweep measures

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D9](designs.md#d9-direction-measures)

## Goal

Give users a way to ask which direction a replay or theta sweep moves, on
linear tracks, track graphs and 2-D arenas. Today "forward/reverse" means a
fitted line on a 1-D track. This phase computes per-row direction measures
from the joint (position, velocity) posterior in four reference frames:
experienced flow, toward goal, animal heading and radial from the animal. It
also adds post-hoc theta-sweep descriptors that use theta phase. Phase 8 uses
these measures for its direction analyses on real recordings. When Phase 5
ran, its forward/reverse-consistent state posterior is a second, independent
reading of direction, and this phase reports the two side by side.

## Done when

- `analysis/replay_direction.py` computes all four frames and the
  theta-sweep descriptors, and returns per-row category probabilities that
  sum to 1 in every frame.
- `predict` accepts `direction_measures` and returns `direction_<frame>`
  variables on both detector paths.
- On simulated scenes with known direction (forward and reverse runs, a
  mid-event reversal, a novel path, goal-directed and outward events,
  alternating theta sweeps), the measures recover that direction; the
  validation table below gives the evidence for each.
- The graph-heading test and the theta-phase-null test pass. Both are hard
  requirements from code review.
- `docs/replay_direction.md`, README and CHANGELOG describe the measures.

## Fixed decisions and constraints

- **The velocity prior stays direction-neutral.** Any direction the measures
  report then comes from the spikes, not from the model. Direction-biased
  dynamics are out of scope (see below).
- **Measures return category probabilities, not a single angle.** Every frame
  reports per-row probabilities over its categories, and the categories always
  include *holding* (`|v_k| < min_mental_speed`, including zero velocity) and,
  for experienced flow, *novel*. An average angle hides holding still, novel
  paths and bimodal posteriors.
- **On track graphs, physical direction comes from the joint.** The `velocity`
  coordinate on a graph is signed speed relative to each bin's edge, so its
  physical direction depends on position. Two joints can share position and
  signed-speed marginals yet have opposite physical velocities (D7, "Physical
  mental velocity"). Animal-heading on graphs is therefore a per-row
  projection on the joint using `graph_bin_tangents`, and sweep vectors use
  `acausal_mental_velocity`, never the velocity marginal. On 2-D grids the
  heading frame may be computed post hoc from `acausal_velocity_posterior`,
  because `v_phys` does not depend on position there.
- **Theta-phase null uses a random phase offset per cycle.** Permuting whole
  cycles leaves phase locking intact: each cycle keeps its own phase trace
  aligned with its own decoded activity, and with a fixed-frequency simulator
  every trace is identical, so a permutation changes nothing. Every
  theta-locked statistic uses `theta_phase_null` (D9). If the cut phase is
  chosen by maximizing sweep length, it is re-optimized inside each null draw
  so the null pays the same selection cost.
- **Event-level claims use the rotation null** (`rotate_reference`, rotations
  uniform in (30°, 330°), D9), so a reported direction is compared with what
  the same posterior gives against a rotated reference.
- **Sign convention matches the existing 1-D ahead/behind measure.** Restricted
  to a line, new measures use the sign convention of
  `distance1D.py` `get_ahead_behind_distance`, so results agree with existing
  analyses.
- **Projections follow the protocol** in
  [shared-contracts §4](shared-contracts.md#4-projection-protocol): pure,
  bitwise repeatable, no `segment_sum` or scatter-add (invariant 5).
- **Thresholds are documented defaults, not mandates.** The 45° angle cut and
  `consistency_threshold=0.5` are explicit arguments with defaults (D9). The
  executor may choose other defaults with a reason, documented in
  `docs/replay_direction.md` and the PR.

## Context to read

Line numbers are from commit 9344c321 and drift; locate by symbol name.

- [designs D9](designs.md#d9-direction-measures): frames, category
  definitions, experienced-flow field, angle categories, theta-sweep
  descriptors, theta-phase null and rotation null. D9 is an *interface
  sketch*: the interfaces and invariants matter, internals are flexible.
- [designs D7](designs.md#d7-driver-projections) (also a sketch) and the
  Phase 2 `HiddenMarginal` / `WeightedSums`. The `row_start` argument is what
  per-row covariate projections use to slice their `(n_time, ...)` arrays.
- [designs D11](designs.md#d11-theta-sweeps-simulation-and-labels): the
  theta-sweep simulator used by the validation scenes.
- Contracts: [projection protocol](shared-contracts.md#4-projection-protocol),
  [result variables](shared-contracts.md#5-result-variables) (this phase adds
  `direction_<frame>`), and
  [detector layout attributes](shared-contracts.md#3-detector-layout-attributes)
  (`inference_velocity_`, `inference_to_output_`).
- Reuse for head direction and behavioural velocity:
  `src/non_local_detector/analysis/distance2D.py:284`
  (`head_direction_simliarity`) and `:437` (`get_velocity`).
- `src/non_local_detector/analysis/distance1D.py:395`
  (`get_ahead_behind_distance`): the 1-D ahead/behind sign convention.
- Environment distances for the goal field: `environment.py`
  `get_distances_to_interior_bins` and `distance_between_nodes_` (graph or
  Euclidean).

## Suggested approach

The executor may restructure, rename or choose a different method when it has
a reason, as long as the fixed decisions hold; record notable deviations in
the PR description.

**Measures module** (`analysis/replay_direction.py`, implementing D9). The
pieces, with the interfaces the plan has assumed so far:

- `experienced_flow_field(environment, position, velocity, heading_bins,
  min_speed, smoothing_std)` builds the field `H[i, h]` from behaviour. On a
  graph, H has two columns per bin, one per travel direction along the edge.
- `goal_direction_field(environment, goal_bins)`: goal direction is minus the
  gradient of the path distance to the nearest goal.
- `direction_projection(model, frame, **params)` returns a projection plus the
  category labels for that frame.
- `animal_heading_direction(...)`: post hoc on 2-D grids; per-row projection
  on the joint on track graphs (see fixed decisions).
- `theta_phase_null(theta_phase, cycle_ids, rng)`: a random phase offset per
  original cycle (D9).
- `theta_sweep_descriptors(results, theta_phase, head_direction,
  environment)`. Cycles are cut at a fixed theta phase, chosen by maximizing
  the mean sweep length; report the chosen phase. On graphs the lateral sign
  is replaced by *which branch* the sweep enters past a junction.
- `rotate_reference(...)` and `direction_null(...)` for the rotation null.
- `direction_agreement(direction_measure, forward_reverse_state_probability)`,
  available when Phase 5 ran: agreement rate and a confusion table between the
  experienced-flow reading and the coupled-state reading.

**Predict hook.** Add `direction_measures: dict[str, Projection] | None` to
both `predict` methods. The detector forwards them as projections with source
`"acausal"`. Results gain `direction_<frame>` with dims
`(time, <frame>_category)` and category coordinates. A model without a
velocity-augmented state raises `ValidationError`, because there is no
velocity to measure direction from.

**Simulated validation scenes**, synthesized in `tests/analysis/conftest.py`
with the Phase 1 and Phase 6 simulators, all seeded. Geometries: a corridor 4
bins wide and 60 bins long, and a 100×100 open field at 4 cm. Scenes:

- straight runs along the corridor in both directions, with a known
  experienced-flow field from simulated back-and-forth behaviour;
- runs toward and away from a goal well;
- a mid-event reversal (forward 50 ms, then reverse 50 ms);
- a novel diagonal path through an open field whose behaviour was only along
  the axes;
- stationary remote events.

**Documentation.** `docs/replay_direction.md` covers: the frames and what each
one asks; why direction comes from velocity rather than fitted lines; the
categories, including novel and holding; the thresholds; the rotation null;
that frames can disagree, illustrated by reverse replay at the end of a track;
the theta-sweep descriptors; and a worked example. Update README and
CHANGELOG.

## Validation

Test names are suggestions (file `tests/analysis/test_replay_direction.py`).
*Hard* rows are exact requirements. *Target* rows are initial targets for
recovery on simulations; if a measured value misses, investigate and report
the measurement rather than loosening the threshold (tolerance changes need
user approval per CLAUDE.md). Mark `slow` rows as slow.

| Behaviour to establish | Evidence | Kind |
| --- | --- | --- |
| Flow field captures two-way behaviour (e.g. `test_flow_field_two_directions`) | Back-and-forth behaviour on a corridor gives H with two peaks (0° and 180°) per interior bin. Velocity bins along the corridor are "both"; perpendicular ones are "novel". | Hard |
| Categories partition each bin (e.g. `test_category_weights_partition`) | For every frame, category weights over each inference bin sum to 1. Holding equals the zero-velocity and low-speed bins. | Hard |
| Projections are correct (e.g. `test_projection_matches_numpy`) | Static and per-row projections equal NumPy references computed from a stored joint posterior on a small model. | Hard |
| Forward and reverse are recovered (e.g. `test_forward_reverse_recovery`, `slow`) | Simulated forward and reverse events on a corridor with one-way experienced flow: P(forward) > 0.7 on forward events and P(reverse) > 0.7 on reverse ones (median over rows after 20 ms). | Target |
| A mid-event reversal is localized (e.g. `test_mid_event_reversal`, `slow`) | P(forward) − P(reverse) changes sign within ±15 ms of the true reversal. | Target |
| Novel paths are flagged (e.g. `test_novel_path`, `slow`) | A diagonal path through axis-only experience: median P(novel) > 0.5. | Target |
| Goal and radial frames work (e.g. `test_goal_and_radial_frames`, `slow`) | Toward-goal events have P(toward) > 0.7. An event launched outward from the animal's position has P(outward) > 0.7. | Target |
| Rotation null separates real direction (e.g. `test_rotation_null`) | With rotations in (30°, 330°), the null event-level P(forward) is below the true value for clean forward events in ≥ 95% of rotations. | Target |
| Theta-sweep descriptors recover simulated sweeps (e.g. `test_theta_sweep_descriptors`) | 2-D: sweeps from `simulate_replay_session` with `theta`, alternating ±30° from the heading each 125 ms cycle; the recovered lateral sign alternates in ≥ 80% of cycles and length is within 25%. Graph: at a W-track junction with `alternate=True`, the recovered branch alternates in ≥ 80% of cycles. | Target |
| Graph heading needs the joint (e.g. `test_graph_heading_needs_joint`) | On a graph with physically opposed edges, two joints with identical position and signed-speed marginals but opposite physical velocity get different animal-heading categories and opposite sweep vectors. A marginal-only implementation fails this test. Required by code review. | Hard |
| Theta-phase null removes locking (e.g. `test_theta_phase_null_removes_locking`) | On sweeps phase-locked at a fixed 8 Hz (`simulate_replay_session` with `theta`), the Rayleigh resultant length of reset phases is far above the null. Under `theta_phase_null` the null distribution's median is at chance (Rayleigh p > 0.05 in ≥ 90% of draws). A cycle *permutation* is shown to leave the statistic unchanged, documenting why it is not used. Required by code review. | Hard |
| Graph flow field handles one-way edges (e.g. `test_graph_flow_field`) | On a W-track graph with back-and-forth behaviour, both travel directions are "both". On an edge travelled one way only, the opposite direction is "reverse" and never "novel". | Hard |
| Two direction readings agree (e.g. `test_direction_agreement`, `slow`; only when Phase 5 ran) | On simulated direction-tuned data, the experienced-flow reading and the forward/reverse-consistent state reading agree on ≥ 80% of moving event rows. | Target |
| Misuse is rejected (e.g. `test_requires_hidden_state`) | Passing direction measures to a model without a velocity-augmented state raises `ValidationError`. | Hard |

## Out of scope

- Direction-biased (flow-following) *dynamics*: a model-comparison extension,
  deferred until Phase 8 shows experienced-flow structure
  ([overview non-goals](overview.md#non-goals)); adding it now would break the
  direction-neutral prior. The forward/reverse-consistent *likelihood* states
  are Phase 5.
- An animal-centred sweep *state* with theta-phase-dependent drift: deferred
  (overview non-goals); sweeps are handled by the non-local decision (D11) and
  only *described* here.
- Event detection and segmentation. Measures are per row; event-level
  summaries are a sum over rows inside events the caller supplies.

## Review

Before opening the PR, dispatch `code-reviewer` (or an equivalent independent
reviewer) on the diff and confirm that the Done-when criteria hold, the
out-of-scope items stayed out, the hard validation rows pass and slow tests
are marked. Run `scientific-code-change-audit` on the category weights: angle
conventions, the sign of cross products and heading-bin alignment are easy to
get silently wrong.
