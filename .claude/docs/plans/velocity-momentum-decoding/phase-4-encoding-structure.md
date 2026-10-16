# Phase 4 — Encoding structure on real running data

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D10](designs.md#d10-direction-coupled-likelihood) · [appendix](appendix.md)

## Goal

Measure whether, and how, place fields depend on direction of travel on each
real track, by how well each candidate encoding model predicts held-out
running spikes. Inbound/outbound maps are established on linear tracks and
the W-track, but not on tracks in general (for example the spatial-bandit
maze). Building direction into the decoder where fields are not directional
would add parameters with no gain, and could penalize one replay direction
([overview risks](overview.md#risks-and-mitigations)). So this phase measures first, and its
decision record determines what Phase 5 builds, or whether Phase 5 is
skipped.

This phase does not depend on momentum. It is the first phase that uses real
spikes, and it uses running periods only. Its consumers are Phase 5, which
reads the decision record and reuses the label and shrinkage helpers, and
[overview Q6](overview.md#open-questions), which is triggered by the journey
result.

## Done when

- `src/non_local_detector/analysis/encoding_structure.py` provides direction,
  heading and journey labels, a held-out spike log-likelihood comparison and
  a shrinkage estimator, each with a public docstring.
- On simulated data, the comparison detects directional fields and does not
  flag pooled ones (validation table below).
- The real-data comparison has run on both sessions with contiguous-block
  cross-validation, and every headline number in `docs/encoding_structure.md`
  traces to the script and a code hash.
- `docs/encoding_structure.md` records the question, methods, results and
  the decision: which model wins on each track, whether Phase 5 proceeds,
  the chosen `G`, and whether shrinkage is needed. A journey result on the
  bandit maze, if any, is recorded as a finding.
- CHANGELOG has an entry for the analysis helpers.

## Fixed decisions and constraints

- **Decision rule for Phase 5.** Phase 5 proceeds if a direction-conditioned
  model (graph direction or heading sectors) beats pooled with a population
  bits/spike gain whose block-bootstrap CI excludes 0 on at least one track.
  The record states `G` and whether shrinkage is needed, because Phase 5
  builds exactly those direction groups ([D10](designs.md#d10-direction-coupled-likelihood)).
- **Leakage-safe cross-validation.** Train and test sets are 5 contiguous
  time blocks, so train and test samples are never adjacent. Position and
  spiking are strongly autocorrelated at the 2 ms sample rate, so with
  interleaved samples each test sample would have near-copies in training,
  inflating every conditioned model's apparent gain. Any inner cross-validation (for
  example choosing `kappa`) uses only training blocks, for the same reason.
  CIs are block bootstraps for the same reason.
- **Held-out metric.** Per-cell held-out Poisson log-likelihood of 2 ms spike
  counts at the animal's true position bin, each sample evaluated with the
  model for its own label, reported as bits per spike relative to pooled.
  Running samples only.
- **Graph direction sign** follows the D4b convention (+ means increasing
  linear position along the current edge; [D4b](designs.md#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph)),
  so that Phase 5's velocity-bin direction groups line up with the labels
  measured here. Samples below `min_speed` are unlabelled.
- **Journey model is bandit-only.** Journeys are (from-port, to-port) runs.
  It is used on the bandit task because "inbound/outbound" is undefined
  there. If journey wins, it is recorded as a finding and not built into the
  decoder; that is deferred ([overview Q6](overview.md#open-questions)).
- **False-positive control.** The method is shown, on simulated pooled
  fields, not to flag direction dependence where there is none (≤ 10% of
  cells flagged). The decision rule is only meaningful if this holds.
- **Sorted units only.** The decision uses sorted units; see Out of scope.
- **Fixed paths.** The helpers live in
  `src/non_local_detector/analysis/encoding_structure.py` and the decision
  record in `docs/encoding_structure.md`, because Phase 5 reads both. Helper
  names below are suggestions; if they change, the decision record names the
  functions Phase 5 should use.
- **Real data stays on breeze** and is not committed ([appendix](appendix.md#real-data)).

## Context to read

Line numbers are from commit 9344c321 and drift; locate by symbol name.

- [appendix: real data](appendix.md#real-data):
  sessions, cached keys (`position_info` with `head_orientation` /
  `track_segment_id`, `trials`, `well_visits`) and Jaq column names.
- `src/non_local_detector/likelihoods/sorted_spikes_kde.py:266-452`,
  `fit_sorted_spikes_kde_encoding_model`. Its `weights` argument (`:271`)
  selects a group's training samples; it returns `place_fields`,
  `mean_rates` and the environment (`:443-452`).
- `src/non_local_detector/model_checking/sorted_spikes.py:21`
  (`TimeRescaling`), a goodness-of-fit check to report beside held-out
  likelihood.
- `src/non_local_detector/analysis/distance2D.py:437` (`get_velocity`).
- Phase 3's geometry exports (`/cumulus/edeno/non_local_detector_artifacts/momentum/`)
  and its representation decision.
- [D10](designs.md#d10-direction-coupled-likelihood) (direction groups and
  shrinkage; an interface sketch, so the groups and shrinkage behaviour
  matter, not its internals) and [D8](designs.md#d8-simulators) item 3
  (`simulate_spikes_at_positions` with `direction_fields`).

No contracts are created; this phase feeds D10.

## Suggested approach

The executor may restructure, rename or choose a different method where it
has a reason, as long as the fixed items above hold. Record notable
deviations in the PR description.

**Analyses the module needs** (names are suggestions):

- *Graph direction labels*, e.g. `graph_direction_labels(environment,
  linear_position, track_segment_id, time, min_speed)`: +1 or −1 per sample,
  the sign of travel along the current edge (D4b convention); 0 below
  `min_speed`.
- *Heading sector labels*, e.g. `heading_sector_labels(velocity, n_sectors,
  min_speed)`: sector index of the travel direction, or −1 below
  `min_speed`.
- *Journey labels*, e.g. `journey_labels(time, well_visits_or_trials)`: an
  integer id per (from-port, to-port) pair, or −1 outside runs.
- *Held-out comparison*, e.g. `held_out_spike_log_likelihood(train_mask,
  test_mask, labels, ...)`: fits the pooled model and one model per label
  value on training running samples via `weights`, and returns the per-cell
  held-out metric defined above.
- *Shrinkage toward pooled*, e.g. `shrink_toward_pooled(group_fields,
  pooled_field, group_occupancy, kappa)`: per bin,
  `(n_g * f_g + kappa * f_pooled) / (n_g + kappa)`, with `kappa` chosen by
  inner cross-validation. It stops sectors with low occupancy from inventing
  fields.

**Real-data comparison**, a script such as
`docs/performance_artifacts/encoding_structure/run_comparison.py`, run on
breeze.

- Sessions: j16 02_r1 (`j1620210710_02_r1`, spatial bandit, sorted CA1) and
  Jaq_03_16 (W-track, sorted).
- Models, each fit in the Phase 3 representation:
  - pooled;
  - graph direction (`G = 2`);
  - heading sectors (`G = 8` and `12`, raw and shrunk);
  - journey (bandit only).
- Report:
  - population bits/spike gain over pooled, with block-bootstrap CIs;
  - per-cell gains and the fraction of cells whose gain CI excludes 0;
  - time-rescaling KS for the best model and for pooled;
  - occupancy per direction group, to show where shrinkage matters.

Write `docs/encoding_structure.md` from these results, then apply the
decision rule.

## Validation

Fixtures: synthetic W-track and open-field environments with the Phase 1
simulators (directional and pooled field variants), e.g. in
`tests/analysis/conftest.py`. Test names are suggestions, e.g. in
`tests/analysis/test_encoding_structure.py`.

| Behaviour to establish | Evidence |
| --- | --- |
| Graph direction labels are correct, including across junctions | On a W-track graph with a simulated back-and-forth path, labels match the true travel sign on every edge, including after crossing a junction; samples below `min_speed` are 0 (e.g. `test_graph_direction_labels`). Hard. |
| Heading and journey labels are correct | Sector indices for known headings; journey ids for a synthetic sequence of port visits; −1 outside runs (e.g. `test_heading_and_journey_labels`). Hard. |
| The comparison detects real direction dependence | Simulated directional fields (`simulate_spikes_at_positions` with `direction_fields`) on the W-track: the graph-direction model beats pooled with a CI excluding 0, and ≥ 80% of the directional cells are flagged (`slow`; e.g. `test_detects_directional_fields`). The 80% is an initial target for sensitivity. |
| The comparison does not invent direction dependence (false-positive control) | Simulated pooled fields: the gain CI includes 0 and ≤ 10% of cells are flagged, by block bootstrap over 5 seeds (`slow`; e.g. `test_no_false_direction`). The 10% matches the [overview metric](overview.md#metrics). |
| Shrinkage helps where occupancy is sparse | With 12 sectors and sparse occupancy on simulated pooled data, shrunk fields have higher held-out likelihood than raw per-sector fields (e.g. `test_shrinkage_limits_sparse_sectors`). |
| Cross-validation does not leak | Train and test masks are disjoint and separated by at least one block boundary (e.g. `test_blocks_do_not_leak`). Hard. |
| Real-data results are reproducible | `docs/encoding_structure.md` tables are complete and carry a code hash; every headline number traces to the script (manual, on breeze). |

If a target threshold misses, investigate and report the measured value
rather than loosening it; tolerance changes need user approval.

## Out of scope

- Any decoder or detector change. That is Phase 5, and only if the decision
  says so.
- Replay or theta analyses: Phases 6–8.
- Clusterless encoding comparison. The decision uses sorted units; a
  clusterless analogue is a follow-up if Phase 5 proceeds and clusterless
  decoding needs it.

## Review

Before opening the PR, dispatch `code-reviewer` (or an equivalent independent
reviewer) against the diff. Confirm:

- The fixed decisions above hold, deviations are recorded, and nothing from
  Out of scope crept in.
- Validation tests pass, slow tests are marked, and tests exercise the
  stated behaviour rather than tautologies or mocks (`testing-anti-patterns`
  covers the failure modes); shared setup is in fixtures.
- `docs/encoding_structure.md` and the CHANGELOG entry ship in this PR.
- Run `scientific-code-change-audit` on the label helpers and the held-out
  likelihood: sign conventions, time alignment of spikes to samples, and
  train/test leakage are where silent errors hide.
