# Phase 4 — Staged runs and the report

[← back to PLAN.md](PLAN.md) · [overview](overview.md#metrics-works-on-a-wider-range)

**Goal:** run the model × feature panel across the dataset panel in two stages and write the report that answers "which likelihoods and features work across recordings".

**Done when:** the pilot results have been shown to the user and approved; every kept panel dataset has the full model × feature set on folds 0, 2, 4 (plus 1, 3 where a comparison is within 2× seed noise); `benchmark/REPORT.md` exists with the tables and conclusions; the findings note is updated.

**Inputs to read first:**

- [overview.md](overview.md) — model × feature panel, metrics, budget, fixed constraints.
- `/cumulus/edeno/lowocc/benchmark/data/PANEL.md` — kept datasets and spike counts.
- `/cumulus/edeno/lowocc/benchmark/eval/README.md` — harness, runner, aggregator.
- `.claude/docs/clusterless-model-findings.md` — RS58 results to compare against.

## Tasks

- **Budget check:** recompute GPU-hours from the phase-2 spike counts and phase-3 smoke timings; if above ~250 GPU-hours, propose cuts (folds, prior arms, threshold arms) to the user before launching.
- **Pilot stage** on RS58, SFA03 and j16: full model × feature panel, both thresholds, ± prior arms, folds 0/2/4. Aggregate; write a one-page pilot summary (rankings, catastrophic folds, fit times, surprises) and **stop for the user's review**. Carry forward only what the user approves (e.g. drop the threshold arm if 60 µV is settled).
- **Before the full stage:** mask per-shank artifact-removed intervals (sidecar `data/<session>/artifacts.npz`) as unobserved for that shank — spikes and expected-count term excluded in those bins. Not needed for the pilot (j16's artifact time equals its recording gap; RS58 ≤ 0.09% per shank; SFA03 0), but Jacob has 12–14% per shank and SC104 sg12/sg13 266 s.
- **Before the full stage, line pickup (user-approved 2026-12-03):** shanks the gate flags `strong` in `shanks[i].line_noise` (`extract/line_noise.py`) are excluded as whole electrodes in the primary arm; a secondary "with them" arm runs for any affected session. `mild` and "300 Hz only" flags stay in and are noted as caveats. In the pilot only SFA03 CA1 sg14/sg15 are strong; removing them as electrodes (not just their spikes) improved MAP error in 3 of 4 cells.
- **Full stage** on the remaining kept datasets with the approved panel; add folds 1/3 where comparisons are within 2× seed noise.
- **Report** `benchmark/REPORT.md`: per-category tables (CA1 probes, re-extracted probes, tetrodes, PFC), cross-dataset mean rank / wins / within-noise fractions, feature and threshold effects, catastrophic-fold counts, fit times, caveats (region labels, position quality), and which conclusions from RS58 hold or fail elsewhere.
- **Update** `.claude/docs/clusterless-model-findings.md` with the cross-dataset results (status line, "Where we stand", and a new section), keeping evidence out of package docstrings.
- **Optional movies:** for one dataset per category, save posteriors (`--save-posterior`) for the best two models and render the 30 s middle-stretch conditional-posterior movie with `/cumulus/edeno/lowocc/pr271/movie2d/render_movie2d.py`.

## Deliberately not in this phase

- New model families or per-dataset tuning beyond the fixed panel.
- Seed ensembles.
- Changing the protocol mid-run (if something looks wrong, stop and report).

## Validation slice

| Test | Asserts |
| --- | --- |
| Completeness | Every (dataset, model, feature, fold) in the approved queue has a json with finite scores, or a logged failure with the reason. |
| Flat checks | All eigenmode fits pass `FLAT_DIAG`. |
| Reproducibility spot check (slow) | One fit per category re-run gives the identical score (deterministic at fixed seed). |
| Report numbers | Report tables regenerate exactly from `aggregate.py` output. |

## Fixtures

The phase-2 caches and phase-3 harness; no new fixtures.

## Review

Dispatch an independent reviewer over `REPORT.md` and the aggregated tables. Confirm:
- Conclusions are supported by fold-paired numbers; within-noise differences are not called wins.
- Every failed or dropped run is accounted for.
- The findings note update matches the report.
