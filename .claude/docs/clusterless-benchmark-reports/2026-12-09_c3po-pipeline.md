# C3PO pipeline (Spyglass PR #1590 recipe) on RS58 — FINAL: gate failed, parked (null)

Folder `/cumulus/edeno/lowocc/benchmark/priors/c3po_pipeline/` (breeze): RULE.md (frozen pre-training, sha256),
out/RESULTS_DRAFT.md, out/results.json, AGENT_REPORT.md. Finished 08:48 PST, ~1.5 GPU-h.

## Built
Input: per-shank 60 µV amplitudes, PR `by_const` with c=1000 (subtract per-spike across-channel mean, /1000), padded
to 32 cols + shank id, merged in time. Model: notebook "wallie_decoding_dim3_v1" (8-D latent/context, MLP [16,32,32],
wavenet smoothing 10/decay 0.9, sharedSpace, poisson); training "wallie_v0", seed 42, c3po 4c06ff88. z for every spike
(exact float64 times). Decode: z as ONE pooled stream into package clusterless_kde via the benchmark harness (2-D 3 cm,
2 ms, position_std 2 cm); per split direction the pooled KDE is fit on group A shanks only.
Arms: (1) pooled-z KDE; (2) stored amplitude KDE (thr60_amp_kde_f0); (3) stored pca16 probe_l10 K=64; churn = seed refit.

Deviations from the PR: trained on fold-0 training spikes only (2.69 M, 672 windows); tied times kept (sub-sample
offsets; PR drops Δt=0 spikes); no NaN-z drops; windows never cross held-out span; z bandwidth chosen on inner folds 1/3
by Local information (0.5·σ_z = 0.0275; finest two catastrophic); benchmark decode parameters, not Spyglass's.

## Validation
One-shank custom cache reproduces stored amp KDE (LL rel 1.2e-7); pooled-stream path matches independent pooled KDE
(1.2e-7); arm-2 decode matches kde_kernel_shape rows to 3e-14. Training 112 epochs / 17 min; loss 5.393 vs chance 5.549
at n_neg 256 (ratio 0.972 — learned, weakly).

## Deciding scores (RS58 fold 0, both directions, 10 s block CI, nats/s)
| pair | identity running | rate-adjusted full |
|---|---|---|
| arm1 − arm2 (z vs amplitudes, same KDE) | +22.6 [+6.6, +38.3] | +0.3 [−6.7, +8.0] |
| arm1 − arm3 (z vs probe K=64) | −58.7 [−73.4, −44.3] | −36.7 [−44.4, −28.7] |
| churn (seed − K64) | −0.8 [−3.7, +2.0] | +0.5 [−1.4, +2.7] |
| arm2 − arm3 | −81.3 | −37.0 |
| z per shank − arm2 (descriptive) | +29.9 [+14.8, +44.3] | +3.9 [−2.8, +11.4] |
| pooled z − per-shank z | −7.3 [−9.8, −5.0] | −3.7 [−5.1, −2.5] |
Content: z loses 38 [25, 52] of the amplitude KDE's 342 supported events vs seed churn 15 [7, 23] of K64's → +23
[+13, +34], FAIL. Against K64's 610: z loses 121, amp KDE 153, seed 15.

## Verdict
FAIL (rate-adjusted tie, content worse than churn); SFA03 not run. Parked, not rejected. z beats raw amplitudes in
the KDE on identity, but both KDEs are far behind the probe mixture; pooling shanks costs a little.
Inferred, untested: the identity gain may be dimensionality (8-D vs 26–32-D in a KDE), not C3PO — control = plain
8-D PCA of the same normalised amplitudes in the same KDE.
