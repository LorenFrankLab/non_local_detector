# Phase 5 — Direction-coupled momentum (conditional)

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D10](designs.md#d10-direction-coupled-likelihood)

## Goal

Let the momentum decoder use direction-conditioned place fields without
naming maps. A model gets a forward-consistent and a reverse-consistent
momentum state. Each velocity bin of the forward state evaluates the fields
of its own direction group; each velocity bin of the reverse state evaluates
the opposite group. On a linear track this is exactly "outbound map,
outbound motion" and "outbound map, inbound motion", but nothing in the
design refers to inbound/outbound, so it works on any track graph or 2-D
grid. The pair is validated at decoder level on simulated data. Phase 6
decides whether its detector defaults and classes use it.

**This phase is conditional.** It runs only if Phase 4's decision record
(`docs/encoding_structure.md`) says a direction-conditioned model beats
pooled fields on at least one track (population gain CI excluding 0). If it
does not, close the phase with a short note in `docs/velocity_transitions.md`
that links Phase 4's result. Later phases then use pooled fields, and this
phase contributes no code.

## Done when

- The gate is resolved: either the skip note is written, or the rest of this
  list holds.
- A model with a forward/reverse coupled pair recovers which way simulated
  replays run relative to the direction tuning, on a W-track graph and on a
  2-D heading-sector grid.
- On simulated direction-free (pooled) fields, the pair shows no preference
  for either state.
- `direction_coupling=None` gives results bitwise equal to the Phase 2
  decoder, and golden and snapshot tests pass with no data update
  ([invariant 4](shared-contracts.md#7-invariants)).
- The two-state layout produces correct per-state `HiddenMarginal` outputs
  and a `velocity_state` dimension of length 2.
- `docs/velocity_transitions.md` has a "Direction-coupled momentum" section
  and the CHANGELOG has an entry.

## Fixed decisions and constraints

- **Maps are never named.** Fields are conditioned on direction of travel,
  and the two states differ only in how that direction relates to the
  replayed motion. Reason: inbound/outbound maps are established on linear
  tracks and the W-track but not on tracks in general (e.g. the bandit
  maze), so a design that names maps would not transfer. It still reduces
  to inbound/outbound on linear tracks.
- **Both the forward- and reverse-consistent states are always present** in
  a coupled model. Reason: with only one, the model would penalize whichever
  replay direction it lacks. Each model may hold at most this one pair.
- **The zero-velocity bin always uses the pooled likelihood**, in both
  states, because a stationary bin has no direction of travel.
- **`direction_coupling=None` is bitwise unchanged** from the Phase 2
  decoder: every velocity bin uses the pooled likelihood. Reason: coupling is
  opt-in, and momentum models built in Phases 2–4 must not shift. Models
  without a velocity-augmented state stay bitwise unchanged too (invariant
  4); golden or snapshot updates go through the approval process in
  `CLAUDE.md`.
- **The two coupled states share environment, velocity grid, kernel and
  `direction_groups`**, and the model validates this with a clear error.
  Reason: "opposite group" is only defined when both states index the same
  velocity bins against the same set of groups (also a D6 restriction).
- **Direction groups follow [D10](designs.md#d10-direction-coupled-likelihood):**
  `"graph"` gives `G = 2`, the two travel directions along an edge (D4b
  sign); an integer `H` gives `G = H` heading sectors. `H` must be even so
  the opposite sector `(h + H/2) mod H` exists.
- **API** is fixed by the [Momentum contract](shared-contracts.md#1-momentum-transition-type):
  `direction_coupling` in `{None, "forward", "reverse"}`, `direction_groups`
  (`"graph"` or an even int), `direction_min_speed` (cm/s, default 4.0).
  Training samples slower than `direction_min_speed` fit only the pooled
  model, since their direction is unreliable.
- **Encoding labels and shrinkage come from Phase 4.** Training samples are
  labelled with `graph_direction_labels` / `heading_sector_labels` from
  `analysis/encoding_structure.py`, and `shrink_toward_pooled` is applied
  when Phase 4's decision record says plain per-group fits overfit. Reason:
  a sector with low occupancy at a position must not invent a field, and
  Phase 4 already measured which estimator holds up on held-out spikes.
- **Storage key:** direction-group models live under
  `encoding_model_[(environment_name, ("direction", g))]`, beside the pooled
  `encoding_model_[(environment_name, encoding_group)]` (D10).
- **Likelihood cost is `G + 1` evaluations** (pooled plus `G` groups),
  computed once per chunk and shared by both coupled states, not once per
  state. On graphs this is 3× today's likelihood work
  ([overview Tractability](overview.md#tractability)).
- **Result and projection contracts:** `HiddenMarginal` takes a tuple of
  static `(start, n_velocity, n_position)` slices, one per velocity-augmented
  state ([projection protocol](shared-contracts.md#4-projection-protocol));
  `acausal_velocity_posterior` has `velocity_state` of length 2
  ([result variables](shared-contracts.md#5-result-variables)). Projections
  stay bitwise repeatable on GPU (gathers, reshapes, matmuls; no scatter-add
  or `segment_sum`, invariant 5).

## Context to read

Line numbers are from commit `9344c321` and drift; locate code by symbol
name.

- `docs/encoding_structure.md` (Phase 4): the winning direction groups `G`
  per track and whether shrinkage is needed. This determines what is built.
- [D10](designs.md#d10-direction-coupled-likelihood) and
  [D6](designs.md#d6-hidden-layout-in-the-detector). Both are interface
  sketches: the interfaces, layout and invariants matter; internals are
  flexible.
- `src/non_local_detector/models/base.py`: the encoding fit, and the
  likelihood-assembly cache key `likelihood_name = (environment_name,
  encoding_group, effective_is_local, is_no_spike)` (sorted `:6400-6405`,
  clusterless `:5132-5137`). States that share a key share one likelihood
  computation, so the direction-group likelihoods need keys of their own.
  Also the Phase 2 likelihood expansion (`_likelihood_expand_index_`) and
  `HiddenMarginal` ([D7](designs.md#d7-driver-projections)).
- `analysis/encoding_structure.py` (Phase 4): label helpers and
  `shrink_toward_pooled`.
- `likelihoods/sorted_spikes_kde.py`: `fit_sorted_spikes_kde_encoding_model`
  takes `weights` to select a group's training samples.
- [shared-contracts §1, §4, §5, §7](shared-contracts.md).

## Suggested approach

The pieces below are the work as currently understood. The executor may
restructure, rename or choose a different method when it has a reason, as
long as the fixed items above hold; record notable deviations in the PR
description.

- **`Momentum` options.** Accept `"forward"` and `"reverse"` for
  `direction_coupling` (earlier phases raise for non-None), and validate
  `direction_groups` and the pair constraints.
- **Encoding fit.** When any state has a coupling, fit the pooled model as
  today plus one model per direction group, on the samples labelled with
  that group, shrunk toward pooled if Phase 4 requires it.
- **Likelihood assembly.** Compute pooled plus `G` direction likelihoods in
  the output layout as `(G + 1) * n_int` columns. Each coupled state then
  expands by its own gather: inference bin `(k, i)` reads column
  `group_column(k, coupling) * n_int + i`, where `group_column` gives the
  pooled column for the zero-velocity bin, `g(k)` for `"forward"` and the
  opposite group for `"reverse"`. This generalizes the single
  `_likelihood_expand_index_` to one index per velocity-augmented state.
- **Two hidden states.** Raise the D6 limit from one velocity-augmented
  state to two when they form a forward/reverse pair, generalize
  `HiddenMarginal` to the tuple of slices, and emit both states in the
  velocity outputs.
- **Documentation.** The "Direction-coupled momentum" section in
  `docs/velocity_transitions.md` should cover why maps are not named, the
  forward/reverse definitions, the reduction to inbound/outbound on linear
  tracks, the cost (`G + 1` likelihoods), and when to use it (point to
  Phase 4's result).

## Validation

Tests live in e.g. `tests/models/test_direction_coupled.py`, with fixtures
(Phase 1 simulators with `direction_fields` / `mental_direction`, on
synthetic W-track and open-field environments) in
`tests/models/conftest.py`. CI runs `slow` tests, so keep each under about a
minute ([overview](overview.md#current-codebase-integration-points)).

Hard checks (exact):

| Behaviour | Evidence |
| --- | --- |
| None coupling is unchanged (e.g. `test_none_coupling_unchanged`) | With `direction_coupling=None`, results equal the Phase 2 decoder bitwise |
| Gather indices are right (e.g. `test_gather_indices`) | For G = 2 (graph) and G = 8 (heading): forward bins read group `g(k)`, reverse bins read the opposite group, the zero-velocity bin reads pooled |
| Two-state layout is consistent (e.g. `test_two_state_layout`) | Two coupled states: layout attributes are right, and `HiddenMarginal` outputs and velocity posteriors sum correctly per state |
| No regression elsewhere | Golden and snapshot tests pass with no data update (invariant 4) |

Recovery checks (`slow`, realism options on). The numbers are initial
targets. If a measured value misses, investigate and report the measurement
rather than loosening the threshold; tolerance changes need user approval
per `CLAUDE.md`.

| Behaviour | Evidence (initial target) |
| --- | --- |
| Forward/reverse recovery on a graph (e.g. `test_forward_reverse_recovery`) | W-track graph, simulated direction-tuned fields, momentum replays played forward or backward relative to the tuning, 5 seeds: median P(forward state) > 0.7 on forward events and P(reverse state) > 0.7 on reverse events |
| No spurious preference (e.g. `test_no_spurious_preference`) | Pooled (direction-free) simulated fields: median P(forward) within 0.5 ± 0.1 over events. This is the key control: it shows the forward/reverse split comes from direction tuning, not from an asymmetry in the gather, the layout or the fitted group fields. |
| Heading groups in 2-D (e.g. `test_open_field_heading_groups`) | Open field, H = 8, heading-tuned simulated fields: the same recovery criteria, at 3× chance for heading (as in [overview Metrics](overview.md#metrics)) |

## Out of scope

- Detector defaults and classes that use the pair: Phase 6.
- Journey-conditioned maps: deferred ([overview Q6](overview.md#open-questions)),
  because they are only triggered if Phase 4 finds journey fields beat
  direction-conditioned ones.
- Clusterless direction-conditioned encoding, unless Phase 4 recorded it as
  needed, because Phase 4's decision is based on sorted units.

## Review

Before opening the PR, dispatch `code-reviewer` (or an equivalent
independent reviewer) against the diff. Beyond the global checks, confirm:

- The fixed decisions above hold, and scope stays out of Phase 6.
- The no-spurious-preference control is a real test on pooled fields, not a
  case where both states see identical likelihoods by construction.
- The `None`-coupling bitwise test compares against the Phase 2 decoder
  output, and golden and snapshot tests pass with no data update
  (invariant 4).
- The `docs/velocity_transitions.md` section and CHANGELOG entry ship with
  the change.
