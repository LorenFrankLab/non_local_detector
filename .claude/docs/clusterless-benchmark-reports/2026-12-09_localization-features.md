# Localization features as clusterless marks (gate stage: RS58 06_r3 + SFA03 CA1, fold 0, 60 µV)

Folder `/cumulus/edeno/lowocc/benchmark/priors/localization_features/` (breeze). Rule `RULE.md` (frozen before any fit;
sha256 in `RULE.sha256`) plus `RULE_ADDENDUM.md` (two changes, both made before any localization decode score was read).
Scripted tables: `out/RESULTS_DRAFT.md`, `out/results.json`. Drift: `out/drift_table.md`, `out/drift.png`.
Nothing was done in the repo, on GitHub or in Spyglass. CPU cores 32–35; at most 2 GPUs (one per session track).

## Verdict (RULE.md)

**No arm passes on either session. Localization features are not shown to improve on pca16 K=64 (mixture) or on the
best KDE baseline (KDE).** Parked, not rejected.

| arm | reference | RS58 ID | RS58 RA | SFA03 ID | SFA03 RA | content (RS58 / SFA03) |
|---|---|---|---|---|---|---|
| PL3: probe K=64 on (z, ρ, λ) | K64 | −10.6 [−14.2, −6.6] | −12.1 [−16.9, −7.5] | −23.4 [−29.2, −18.3] | −8.5 [−11.7, −5.5] | worse / worse |
| PL5: + 2 shape PCs | K64 | −4.1 [−7.3, −0.6] | −6.7 [−10.9, −3.1] | −14.2 [−19.1, −10.0] | −3.4 [−6.3, −1.0] | worse / worse |
| KL3: KDE on (z, ρ, λ) | best KDE (RS58 C, SFA03 A) | −0.9 [−8.3, +7.0] | −8.2 [−11.6, −4.5] | −42.1 [−48.9, −35.2] | −22.6 [−27.2, −18.4] | ok / worse |
| KL5: KDE + 2 shape PCs | best KDE | **+7.9 [+1.7, +14.7]** | +0.0 [−3.3, +3.3] | −25.2 [−29.0, −20.8] | −14.0 [−17.1, −11.1] | ok / worse |

nats/s, both split directions summed, 10 s block bootstrap 95% CI. Churn (Seed − K64): RS58 ID −0.8, RA +0.5; SFA03
ID −2.1, RA −0.5. Best KDE baseline = kde_baseline_check's arm with the highest ID vs flat among those with decodes
(A, C, D; B was not decoded): RS58 C (per-shank PCA-8), SFA03 A (benchmark pca16 KDE).

The only positive cell: on RS58 the 5-D localization KDE beats the per-shank PCA-8 KDE on identity while running
(+7.9) and ties it on RA; it beats the benchmark pca16 KDE by ID +89.1 [+71.5, +106.9], RA +29.6. It loses on SFA03.

## What was built (measured)

- **Marks used**: the cache's detection-sample voltages per contact (µV, negative spikes; equal to clip sample 14 to
  0.12 µV). Amplitude a_c = −mark_c, not clipped.
- **Geometry**: every shank of both sessions is one column (26 µm pitch; 40 µm on the 1240 µm shanks). Lateral x and
  distance from the probe plane y are not identifiable separately; only depth z and radial distance from the shank
  axis are fitted.
- **Model** per spike on the K nearest contacts to its peak (K = 11 at 26 µm, 7 at 40 µm; ≈130 µm):
  a_c = s (1 + ((z − z_c)/h)²)^(−g/2), i.e. α / d^g with d = √(h² + (z − z_c)²). g = 1 is Boussard's monopole.
  g is chosen per shank by total GLS χ² on ≤ 20,000 training spikes ≥ 150 µV, grid {1,2,3,4,5,6,8}.
  Chosen g: RS58 2–8 (median 6), SFA03 1–8. g = 1 won on only 2 of 25 shanks. On RS58, χ²/dof at the best g is 2.6–20 per shank, so
  footprints are not exactly point-source shaped.
- **Fit**: generalized least squares in the measured channel-noise metric, s profiled out, grid then 40
  Levenberg–Marquardt steps, JAX vmapped. CPU: 3.37 M RS58 spikes ≈ 21 min, 4.94 M SFA03 spikes ≈ 40 min on 4 cores.
- **Features (units)**:
  - z: depth along the shank (µm);
  - ρ = 100 ln(h/µm): log distance from the shank axis (1 unit = 1% change);
  - λ = 100 ln(a_fit/µV): log fitted amplitude at the contact nearest the source (1 unit = 1%);
  - plz5 adds 2 shape dims (µV): the peak-contact clip projected on the 2nd and 3rd noise-whitened temporal
    eigenvectors.
- **Noise**: injection of measured noise-bank windows into 20,000 training spikes × 4 draws per shank, full map
  recomputed; covariance = MCD over pairs where neither fit is on a bound (RULE_ADDENDUM change 2).
  - Median noise SD (RS58 / SFA03): z 2.5 / 2.2 µm, ρ 15 / 22, λ 9 / 11, shape 9 / 9–10 µV.
  - Training SDs: z 133 / 175 µm, ρ 104 / 105, λ 39 / 44.
  - Noise is strongly heteroscedastic. Median robust depth noise SD by peak amplitude: 4.2 / 2.1 / 1.4 / 0.8 µm
    (RS58) and 3.2 / 1.5 / 0.9 / 0.6 µm (SFA03) for 60–100 / 100–150 / 150–250 / > 250 µV. One covariance per
    shank is used, so large spikes are over-smoothed.

## Checks

- **Simulation** (`out/sim_check.json`; RS58 geometry, real noise-bank noise, known sources, detection at ≥ 60 µV):
  - Well-specified g, median |Δz| at 26 µm pitch: 2.2 / 1.5 / 0.9 / 0.6 µm for 60–100 / 100–150 / 150–250 / > 250 µV.
    RMS 8.6 / 5.6 / 4.2 / 3.5 µm. Unbiased (median Δz ≤ 0.05 µm).
  - At 40 µm pitch: 2.6 / 1.9 / 1.2 / 0.8 µm.
  - h error 14–15% falling to 3–4%. Amplitude error 5% falling to 1.4%. 0 failures.
  - Monopole data fitted with g = 1: |Δz| 3.5 µm falling to 0.8 µm. Comparable to the motion study's 5.0 µm at
    60–100 µV.
  - Wrong g (4 ↔ 6) biases h by 25–31%. z and amplitude are unaffected.
- **Real fits**: no spike dropped.
  - Fit failures (flagged, fallback to the centre of mass): RS58 0.68% (22,792; per shank 0.04–2.4%), SFA03 0.38%
    (18,897; 0.02–1.1%).
  - h on its 2 µm lower bound: RS58 10.9% (1.6–25% per shank), SFA03 23% (0.3–69%). This is the faster-than-point
    decay pinning the source to the shank on some shanks. h on the upper bound 0.7–1.0%; z at the edge 0.1–0.6%.
- **Decode-path gate**: my zdecode copy re-decoding the stored seed fit over the whole held-out fold reproduces
  panel_kde_churn's rows to 8.5e-5 nats (scores) and 3.0e-5 (state) on both sessions. The stored Seed − K64 rows
  reproduce panel_kde_churn to 1e-15.

## KDE widths (inner folds 1 and 3, Local info vs refit flat; noise-SD units of the propagated noise)

- RS58 plz3 3.74 (m = 1/16), plz5 2.90 (1/16). SFA03 plz3 5.65 (1/16), plz5 4.38 (1/16). None at the grid edge.
- The inner score peaks sharply at m = 1/16. For example RS58 plz5 scores 103 / 417 / 368 / 292 / 258 nats/s at
  m = 1/32 … 1/2.

## Content (supported non-local events lost; churn = seed refit)

- Mixture arms, face K64:
  - RS58 (610 supported events): PL3 loses 126, PL5 111; churn loses 15.
  - SFA03 (557 supported events): PL3 loses 94, PL5 91; churn loses 21.
  - All are well beyond churn: L − churn lower bounds +50 to +80.
- KDE arms vs their best baseline:
  - RS58, face C: KL5 is within churn (share − churn −0.000 [−0.008, +0.009]) and KL3 is borderline
    (+0.009 [−0.002, +0.035]).
  - SFA03, face A: KL3 and KL5 are worse than churn (+0.029 / +0.035, lower bounds > 0).

## Harness numbers (report only, never deciding)

| fit | RS58 own-flat | RS58 Local running | RS58 MAP err (cm) | RS58 cov95 | SFA03 own-flat | SFA03 MAP err (cm) | SFA03 cov95 |
|---|---|---|---|---|---|---|---|
| PL3 | 409.5 | 439.1 | 6.8 | 0.706 | 271.2 | 10.7 | 0.733 |
| PL5 | 462.2 | 490.1 | 6.4 | 0.677 | 293.1 | 9.3 | 0.735 |
| KL3 | 411.6 | 277.2 | 7.1 | 0.690 | 218.4 | 13.0 | 0.705 |
| KL5 | 473.3 | 291.5 | 6.6 | 0.651 | 230.6 | 10.5 | 0.733 |
| K64 (pca16) | 727.7 | 739.9 | 5.9 | 0.594 | 412.1 | 7.2 | 0.716 |

## Drift (descriptive; spikes ≥ 150 µV; 60 s bins)

Method: a unit-referenced depth trace. Each 10-cluster GMM label's median depth per bin, minus its session median,
then the median over clusters. Labels only.

- **Linear drift over the epoch is ≤ 1.2 µm on every shank**: RS58 −0.5 to +1.2 µm over 20 min; SFA03 −0.8 to
  +1.1 µm over 57 min. The time-permutation floors are 0.01–0.4 µm.
- **Within-epoch range (p95 − p5)**: RS58 0.4–1.9 µm (floor 0.1–1.5). SFA03 0.3–7.0 µm, above the floor on sg1
  (3.7 vs 0.3), sg2 (3.3 vs 0.9), sg3 (5.3 vs 2.1) and sg15 (6.2 vs 1.8).
- Agreement with earlier work: this matches priors/motion (DREDge: RS58 / SFA03 range 1–2 µm, linear ≤ 1.1 µm; SFA03
  shanks 0–2 share a non-monotone trace).
- Reading: drift on these sessions is a few µm at most. That is the same order as the per-spike depth noise of the
  60–100 µV spikes, and about 1/10 of the contact pitch.
- The raw median-depth trace is dominated by which units fire. It jumps by up to 700 µm on SFA03 sg5/sg7, so it is
  not a drift measure.
- The early-session over-prediction seen in the time-rescaling check is therefore not explained by electrode drift
  on these sessions (inferred).

## Inferred (not measured directly)

- Localization alone keeps where a source is and how big it is. It drops waveform shape and the parts of the footprint
  that the point-source family does not describe: χ²/dof 2.6–20 on RS58 even for spikes ≥ 150 µV.
- Adding just 2 shape PCs recovers +5 to +9 nats/s on every comparison (PL5 − PL3, KL5 − KL3, both sessions), so
  shape carries identity that location does not.
- The 3–5-D space helps the KDE on RS58, where the KDE baselines are weak. It does not help the probe mixture: the
  mixture already exploits the 16-D pca16 structure with fitted covariances.
- SFA03 is worse for localization: 23% of fits sit on the h bound, g varies 1–8 across shanks, and some shanks have
  multi-peaked footprints (footprint study).

## Caveats

- Fold 0 only, one seed per arm. Four arms were tested with no multiplicity correction; requiring both sessions is
  the guard.
- One noise covariance per shank, while depth noise varies about 5× with amplitude.
- h is a distance only under the fitted power law. Its noise and bound-pinning make ρ the weakest coordinate.
- **RULE_ADDENDUM change 1**: the decode check on a 60 s slice failed because the truncated smoother differs only in
  the slice's last 0.01–0.1 s. It was replaced by the whole-fold check with the same thresholds.
- **RULE_ADDENDUM change 2**: the RULE.md MCD noise estimator was singular on SFA03 (69% of one shank's fits on the
  bound), and the probe refused it. Noise was re-estimated on interior fits and every arm was rerun on both sessions.
  The first-pass outputs were moved unread to `v1_invalid/`.
- kde_baseline_check's arm B (pca16 searched width) had no decodes, so "best KDE" is chosen from A, C and D.

## Timings

- CPU: features RS58 21 min, SFA03 40 min; noise re-estimation 5 + 6 min; drift 38 s.
- GPU, rerun:
  - probe fits: RS58 18 min per arm, SFA03 23 min per arm;
  - KDE: inner search 4–5.5 min, fit 2–4.5 min;
  - decodes: 1–2 min each;
  - total 8,078 GPU step seconds.
- GPU, invalid first pass: 5,068 s.
- **Total 13,146 s ≈ 3.65 GPU-h** (budget 6).

## Resume / regenerate

`ssh breeze 'tmux new -d -s localization_features -n main "bash /cumulus/edeno/lowocc/benchmark/priors/localization_features/scripts/run_all.sh"'`

All steps have `logs/done/*.done` markers, so a rerun only regenerates the tables.

## Next (only if wanted; nothing launched)

- No extension: the gate failed, so folds 2 and 4 and other sessions are not run.
- If localization is revisited, the measured levers are:
  - amplitude-dependent noise: a per-spike noise model in place of one covariance per shank;
  - a footprint family that does not pin h to the shank;
  - localization added to pca16 rather than replacing it. The 100 µV tier-1 panel found that this cost 2–3 nats/s
    of own-flat information.
