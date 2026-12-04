# Cross-dataset clusterless likelihood benchmark

**Status:** Approved by the user 2026-12-01 to execute through the phase-4 pilot (stop there for review). Phase 1 done 2026-12-02 (RS58 bit parity, RS45 spike-time parity; `/cumulus/edeno/lowocc/benchmark/extract/`). Phase 3 done 2026-12-02 (exact parity; harness in `/cumulus/edeno/lowocc/benchmark/eval/`; flat check limit 1e-3 per the phase file). Phase 2 done 2026-12-02 with 9 kept sessions (`/cumulus/edeno/lowocc/benchmark/data/PANEL.md`); Berke lab IM-1994 (20-min window) and IM-1871 (pynwb read fix) being added; SC104 PFC (187–360 Hz per shank) and L14 (no whole-shank recordings) dropped by the user 2026-12-02. Phase 4 pilot (RS58, SFA03 CA1, j16) launched 2026-12-02 without waiting for the rest of phase 2, at the user's suggestion; estimate ~115 GPU-hours. Features decided, threshold not (overview open question 1). Decision 2026-12-02: new sessions detect on kept channels only (dead-channel peaks were 23% of RS45 sg9 at 100 µV); the RS58/RS45 parity caches keep the Spyglass rule.

**Status 2026-12-04:** pilot fits complete on RS58, SFA03 CA1 and j16 (KDE, mark GLM ± ℓ=10, probe ± ℓ=10, flow, flow + ℓ=10 via local branch `bench/flow-l10`; KDE kernel sweep and unwhitened 24 µV KDE on amp and pca16); results and 17 diagnostic investigations are summarized in `.claude/docs/clusterless-model-findings.md` ("Cross-dataset pilot and diagnostics", "Overnight results"). Awaiting the user's review; PILOT.md on hold. Running: a feature/combination panel (width, locations, ptp, by-channel PCA, pca32, combinations, local neighbourhoods; `/cumulus/edeno/lowocc/benchmark/features2/`), then the last GOF pass. User decisions 2026-12-03/04: full stage excludes `strong` line-pickup shanks as whole electrodes (phase 4); held-out information outranks calibration at the tracked position (NB shared gain not adopted); flow + ℓ=10 is the probe recommendation and the prior goes into #272 properly; EM speed-ups as PRs #308 (faster fits, rounding-level, approved) and #309 (SQUAREM, `em_validation_runs`, defaults unchanged). Open decisions: rate-cap PR (`feat/mixture-rate-cap`; exposure > 0 vs relative threshold); pca8 for tetrodes; artifact flag + ±10 ms decode drop for the full stage; PILOT.md sign-off; #275-before-#272 order for the flow prior; candidates for large gains (lower threshold, theta/speed covariates, flow ensembles).

Every clusterless-likelihood decision so far was tuned on one probe recording (RS58), and the one tetrode check (j16) showed RS58's biggest gains don't transfer. This benchmark runs a small, fixed panel of likelihoods (KDE, mark GLM, probe mixture, flow mixture) on amplitude and waveform features across about ten sessions: CA1 probes from three teams, re-extracted older probe sets, tetrodes, and prefrontal probes. Every session is extracted the same way, read-only, and scored with one fixed 2-D protocol, so we learn which models and features work across recordings rather than on RS58. The output is a results table and a short report, plus reusable caches and scripts on `/cumulus`; no package code changes.

## Reading order

For agent invocation, **load only the slice you need**:

1. **Working a specific phase?** Open the matching phase file. Each phase file lists its inputs, constraints, tasks, and validation.
2. **Need goals, the dataset panel, the scoring protocol, risks or budget?** [overview.md](overview.md).

## Files

- [overview.md](overview.md) — goals, fixed constraints and why, dataset panel, evaluation protocol, metrics, risks, compute budget, open questions.
- Phases (each is a reviewable deliverable; later phases depend on earlier ones):
  - [phase-1-extraction-pipeline.md](phase-1-extraction-pipeline.md) — one read-only extraction pipeline (detection at 60/100 µV, clips, noise, feature sets) that works for any session, generalized from the RS58 re-extraction.
  - [phase-2-dataset-panel.md](phase-2-dataset-panel.md) — run it on the panel sessions and register each cache.
  - [phase-3-evaluation-harness.md](phase-3-evaluation-harness.md) — one harness and job runner implementing the fixed protocol for every dataset and model.
  - [phase-4-staged-runs.md](phase-4-staged-runs.md) — staged runs (pilot on 3 datasets, then the rest) and the final report.
