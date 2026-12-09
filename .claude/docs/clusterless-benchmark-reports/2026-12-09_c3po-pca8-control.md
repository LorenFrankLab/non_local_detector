# PCA-8 control for the C3PO pipeline (RS58 06_r3 fold 0) — FINAL

Folder `/cumulus/edeno/lowocc/benchmark/priors/c3po_pipeline_pca8/` (RULE.md frozen pre-features, sha OK;
out/RESULTS_DRAFT.md, AGENT_REPORT.md). 09:50–10:50 PST, 1.0 GPU-h.

Reading under RULE.md: **"dimension reduction explains it"** (descriptive; C3PO stays parked).

Features: PCA-8 of the exact C3PO input (per-spike channel mean removed, /1000, padded to 32), fit on the same 2.69 M
fold-0 training spikes; (a) P8SH per-shank PCA as per-shank streams (explained var 0.81–0.97); (b) P8 one global PCA
(shank id excluded) as one pooled stream (0.86). Bandwidth: same inner-fold Local-information search as z; all arms
picked 1/2 of the feature SD (P8SH 0.0189, P8 0.0223, per-shank z 0.0275 — same as the pooled-z width).
Validation: one-shank PCA cache vs independent KDE LL rel 3.0e-5; reproduces c3po_pipeline rows exactly.

| pair (nats/s, 95% CI) | identity running | rate-adjusted full |
|---|---|---|
| per-shank z − P8SH (deciding) | −15.5 [−25.5, −5.7] | −14.1 [−19.3, −8.8] |
| pooled z − P8 | −2.4 [−13.0, +8.2] | −7.0 [−12.4, −1.6] |
| P8SH − amp KDE | +45.4 [+34.7, +56.1] | +18.0 [+12.4, +24.3] |
| P8 − amp KDE | +25.1 [+16.1, +33.8] | +7.2 [+2.5, +12.3] |
| P8 − P8SH (pooling cost) | −20.3 [−26.2, −14.3] | −10.8 [−13.9, −7.8] |
| P8SH − probe K64 | −35.9 [−42.6, −28.4] | −18.9 [−24.4, −13.3] |
| churn seed − K64 | −0.8 | +0.5 |
Supported events lost (of amp KDE's 342; seed churn 15): P8SH 21 (+6 [−4, +16] vs churn), P8 39, pooled z 38,
per-shank z 35.

Inferred: 8-D explains z's identity gain; plain per-shank PCA-8 beats z on both scores and keeps content within
churn; the C3PO encoder discards information a linear projection keeps. The amp KDE's deficit is partly its fixed
3-noise-SD width in 26–32-D (8-D arms had widths searched).

Cross-study note (inferred, different scoring sets — verify before relying): P8SH trails K64 by ~36 (ID) on RS58 fold
0, while the panel's pca16 benchmark KDE trails K64 by ~117 pooled on RS58 — so a per-shank PCA-8 KDE with a searched
width may be a much stronger KDE baseline than the benchmark KDE. Next (not run): SFA03 fold 0 P8SH vs amp KDE
(~15 GPU-min); a direct P8SH vs pca16-KDE comparison would settle the baseline question.
