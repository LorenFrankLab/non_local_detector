# Phase 5 — Direction-coupled momentum (conditional)

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D10](designs.md#d10-direction-coupled-likelihood)

**Runs only if Phase 4's decision record says direction-conditioned fields
win on at least one track.** Otherwise this phase is closed with a note in
`docs/velocity_transitions.md` linking Phase 4's result, and later phases use
pooled fields.

This phase adds a forward-consistent and a reverse-consistent momentum
state. Velocity bins evaluate direction-conditioned fields at their own
direction, or at the opposite one. No map is ever named, so the design works
on any track, and on linear tracks it reduces to inbound/outbound. Both states
are always present, so neither forward nor reverse replay is penalized. It is
validated at decoder level on simulated data before the detector uses it.

**Inputs to read first:**

- `docs/encoding_structure.md` (Phase 4): the winning direction groups `G`
  per track and whether shrinkage is needed.
- [designs D10](designs.md#d10-direction-coupled-likelihood) and
  [D6](designs.md#d6-hidden-layout-in-the-detector).
- `src/non_local_detector/models/base.py`: encoding fit and the cache key of
  the likelihood assembly (`:6400-6405` sorted, `:5132-5137` clusterless).
  Also the Phase 2 likelihood expansion and `HiddenMarginal`.
- Phase 4 helpers in `analysis/encoding_structure.py` (labels, shrinkage).

**Contracts referenced:** [Momentum](shared-contracts.md#1-momentum-transition-type)
(`direction_coupling`), [Projection protocol](shared-contracts.md#4-projection-protocol)
(multi-state `HiddenMarginal`), [Result variables](shared-contracts.md#5-result-variables)
(`velocity_state` of length 2), [invariant 4](shared-contracts.md#7-invariants-do-not-weaken).

**Designs referenced:** [D10](designs.md#d10-direction-coupled-likelihood).

## Tasks

- **`Momentum.direction_coupling`.** Accept `"forward"` and `"reverse"`.
  Add `direction_groups` (`"graph"` or an even integer H) and
  `direction_min_speed` (cm/s). Validate that the two coupled states in a
  model share environment, velocity grid, kernel and `direction_groups`.
- **Encoding fit.** When any state has a coupling, the detector fits the
  pooled model as today plus one model per direction group. It labels the
  training samples with Phase 4's `graph_direction_labels` /
  `heading_sector_labels`, and applies `shrink_toward_pooled` when the
  Phase 4 decision requires it. Store the models under
  `encoding_model_[(environment_name, ("direction", g))]`.
- **Likelihood assembly.** Compute pooled plus `G` direction likelihoods
  once per chunk, with output-layout columns. Each coupled state uses its own
  gather index `group_column(k, coupling) * n_int + i`, and the zero-velocity
  bin always uses pooled. This generalizes `_likelihood_expand_index_` to one
  index per velocity-augmented state.
- **Two hidden states.** Raise the restriction to two velocity-augmented
  states when they form a forward/reverse pair. Generalize `HiddenMarginal`
  to a tuple of state slices. `acausal_velocity_posterior` gets
  `velocity_state` of length 2.
- **Documentation:**
  - `docs/velocity_transitions.md`: a "Direction-coupled momentum" section
    covering why maps are not named, the forward/reverse definitions, the
    reduction to inbound/outbound, cost (`G + 1` likelihoods), and when to
    use it (Phase 4 result).
  - CHANGELOG.

## Deliberately not in this phase

- Detector defaults and classes using the pair: Phase 6.
- Journey-conditioned maps: deferred ([overview Q6](overview.md#open-questions)).
- Clusterless direction-conditioned encoding, unless Phase 4 recorded it as
  needed.

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/models/test_direction_coupled.py::test_none_coupling_unchanged` | With `direction_coupling=None`, results equal the Phase 2 decoder bitwise |
| `::test_gather_indices` | For G = 2 (graph) and G = 8 (heading), forward bins read group `g(k)`, reverse bins read the opposite group, and the zero-velocity bin reads pooled |
| `::test_forward_reverse_recovery` (`slow`) | W-track graph with simulated direction-tuned fields; momentum replays played forward or backward relative to the tuning (realism options on, 5 seeds). Median P(forward state) > 0.7 on forward events and P(reverse state) > 0.7 on reverse events. |
| `::test_no_spurious_preference` (`slow`) | Pooled (direction-free) simulated fields: median P(forward) within 0.5 ± 0.1 over events |
| `::test_open_field_heading_groups` (`slow`) | 2-D, H = 8, heading-tuned simulated fields: the same recovery criteria at 3× chance for heading |
| `::test_two_state_layout` | Two coupled states: layout attributes, `HiddenMarginal` outputs and velocity posteriors sum correctly per state |

## Fixtures

Phase 1 simulators with `direction_fields`, on synthetic W-track and open-field
environments (`tests/models/conftest.py`).

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Golden and snapshot tests pass with no data update (invariant 4).
