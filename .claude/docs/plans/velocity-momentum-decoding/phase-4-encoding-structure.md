# Phase 4 — Encoding structure on real running data

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D10](designs.md#d10-direction-coupled-likelihood) · [appendix](appendix.md)

Before direction is built into the decoder, this phase measures **whether and
how place fields depend on direction of travel** on each real track. It does
so by predicting held-out running spikes. Inbound/outbound maps are established
on linear tracks and the W-track but not on tracks in general, so this phase
decides what Phase 5 builds, or that Phase 5 is skipped.

It does not depend on momentum. It is the first phase with real spikes, and it
uses running periods only.

**Inputs to read first:**

- [appendix](appendix.md#real-data): sessions, cached keys (`position_info`
  with `head_orientation` / `track_segment_id`, `trials`, `well_visits`) and
  Jaq column names.
- `src/non_local_detector/likelihoods/sorted_spikes_kde.py:266-452`:
  `fit_sorted_spikes_kde_encoding_model`. It accepts `weights` (`:271`),
  which select a group's training samples. It returns `place_fields`,
  `mean_rates` and the environment (`:443-452`).
- `src/non_local_detector/model_checking/sorted_spikes.py:21`
  (`TimeRescaling`), for a goodness-of-fit check beside held-out likelihood.
- `src/non_local_detector/analysis/distance2D.py:437` (`get_velocity`).
- Phase 3 geometry exports and representation decision.

**Contracts referenced:** none created; feeds [D10](designs.md#d10-direction-coupled-likelihood).

**Designs referenced:** [D10](designs.md#d10-direction-coupled-likelihood)
(direction groups and shrinkage).

## Tasks

- **`src/non_local_detector/analysis/encoding_structure.py`**, with:
  - `graph_direction_labels(environment, linear_position, track_segment_id,
    time, min_speed)`: +1 or −1 per sample, the sign of travel along the
    current edge, using the same convention as D4b. Samples below
    `min_speed` get 0.
  - `heading_sector_labels(velocity, n_sectors, min_speed)`: sector index,
    or −1 below `min_speed`.
  - `journey_labels(time, well_visits_or_trials)`: (from-port, to-port)
    integer id per sample, or −1 outside runs. Used on the bandit task, where
    "inbound/outbound" is undefined.
  - `held_out_spike_log_likelihood(train_mask, test_mask, labels, ...)`: fits
    the pooled model plus one model per label value on training running
    samples, by `weights`. It returns per-cell held-out Poisson
    log-likelihood of 2 ms spike counts at the animal's true bin, evaluated
    with the model for the sample's label. Reports bits per spike relative to
    pooled.
  - `shrink_toward_pooled(group_fields, pooled_field, group_occupancy,
    kappa)`: `(n_g * f_g + kappa * f_pooled) / (n_g + kappa)` per bin, with
    `kappa` chosen by inner cross-validation. It stops sectors with low
    occupancy from inventing fields.
- **Comparison on real running data** (`docs/performance_artifacts/encoding_structure/run_comparison.py`,
  run on breeze).
  - Sessions: j16 02_r1 (sorted CA1) and Jaq_03_16 (sorted).
  - Models, each in the Phase 3 representation:
    - pooled;
    - graph direction (G = 2);
    - heading sectors (G = 8 and 12, raw and shrunk);
    - journey (bandit only).
  - Cross-validation uses 5 contiguous time blocks, so train and test are
    never adjacent samples.
  - Report:
    - population bits/spike gain over pooled, with block-bootstrap CIs;
    - per-cell gains and the fraction of cells whose gain CI excludes 0;
    - time-rescaling KS for the best model and for pooled;
    - occupancy per direction group, to show where shrinkage matters.
- **Decision record.** In `docs/encoding_structure.md`, record which model
  wins on each track and whether Phase 5 proceeds.
  - Phase 5 proceeds if a direction-conditioned model (graph or heading)
    beats pooled with a population gain CI excluding 0 on at least one
    track. Record G and whether shrinkage is needed.
  - If journey wins on the bandit task, record it as a finding and do not
    build it into the decoder
    ([overview Q6](overview.md#open-questions)).
- **Documentation:** a public docstring for each helper; `docs/encoding_structure.md`
  (question, methods, results, decision); CHANGELOG entry for the analysis
  helpers.

## Deliberately not in this phase

- Any decoder or detector change: Phase 5 (and only if the decision says so).
- Replay or theta analyses: Phases 6–8.
- Clusterless encoding comparison. The decision uses sorted units; the
  clusterless analogue is a follow-up if Phase 5 proceeds and clusterless
  decoding needs it.

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/analysis/test_encoding_structure.py::test_graph_direction_labels` | On a W-track graph with a simulated back-and-forth path: labels match the true travel sign on every edge, including after crossing a junction. Samples below `min_speed` are 0. |
| `::test_heading_and_journey_labels` | Sector indices for known headings; journey ids for a synthetic sequence of port visits; −1 outside runs |
| `::test_detects_directional_fields` (`slow`) | Simulated directional fields (`simulate_spikes_at_positions` with `direction_fields`) on the W-track: the graph-direction model beats pooled with CI excluding 0 and ≥ 80% of the directional cells flagged |
| `::test_no_false_direction` (`slow`) | Simulated pooled fields: the gain CI includes 0 and ≤ 10% of cells are flagged (block bootstrap, 5 seeds) |
| `::test_shrinkage_limits_sparse_sectors` | With 12 sectors and sparse occupancy, shrunk fields have higher held-out likelihood than raw per-sector fields on simulated pooled data |
| `::test_blocks_do_not_leak` | Train and test masks are disjoint and separated by at least one block boundary |
| Real-data comparison (manual, breeze) | `docs/encoding_structure.md` tables are complete, with code hash; every headline number traces to the script |

## Fixtures

Synthetic W-track and open-field environments with Phase 1 simulators
(directional and pooled field variants), in `tests/analysis/conftest.py`.
Real data stays on breeze.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Run `scientific-code-change-audit` on the label helpers and held-out likelihood: sign conventions, time alignment of spikes to samples, and train/test leakage are where silent errors hide.
