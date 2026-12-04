# Cross-dataset clusterless likelihood benchmark

**Status:** Approved by the user 2026-12-01 to execute through the phase-4 pilot (stop there for review). Phase 1 done 2026-12-02 (RS58 bit parity, RS45 spike-time parity; `/cumulus/edeno/lowocc/benchmark/extract/`). Phase 3 done 2026-12-02 (exact parity; harness in `/cumulus/edeno/lowocc/benchmark/eval/`; flat check limit 1e-3 per the phase file). Phase 2 done 2026-12-02 with 9 kept sessions (`/cumulus/edeno/lowocc/benchmark/data/PANEL.md`); Berke lab IM-1994 (20-min window) and IM-1871 (pynwb read fix) being added; SC104 PFC (187–360 Hz per shank) and L14 (no whole-shank recordings) dropped by the user 2026-12-02. Phase 4 pilot (RS58, SFA03 CA1, j16) launched 2026-12-02 without waiting for the rest of phase 2, at the user's suggestion; estimate ~115 GPU-hours. Features decided, threshold not (overview open question 1). Decision 2026-12-02: new sessions detect on kept channels only (dead-channel peaks were 23% of RS45 sg9 at 100 µV); the RS58/RS45 parity caches keep the Spyglass rule.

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
