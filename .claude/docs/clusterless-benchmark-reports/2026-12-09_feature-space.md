# Feature space study: agent report (gate stage, fold 0)

2026-12-09. Folder `/cumulus/edeno/lowocc/benchmark/priors/feature_space/` (breeze). All numbers below come from
`out/RESULTS_DRAFT.md` / `out/results.json` (scripted by `scripts/tables.py`); "measured" means read from those files,
"inferred" is marked.

## Verdict under RULE.md (frozen before any score, sha256 in RULE.sha256)

- **Probe mixture: not shown to improve the probe mixture.** The best new feature set (sup12, a 12-dimensional
  position-supervised projection per shank) at K=64 beats the stored pca16 K=64 on both deciding scores, on both gate
  sessions, with 95% lower bounds above seed churn. It fails the content condition on both: it loses more supported
  non-local events of the K64 reference than a seed refit does (+29 [+18, +41] RS58, +33 [+20, +46] SFA03).
- **KDE: not shown to improve the KDE over its best kde_baseline_check arm.** RS58 sup12 vs arm C: ID −2.9 [−7.4, +2.2]
  (fails); SFA03 sup12 vs arm A: ID +2.0 [+0.2, +4.1], RA +1.1 [−0.2, +2.5] (RA fails), and content fails on both.
- The extension stage (folds 2/4, panel sessions) was **not** triggered.

## What was built

Input: the stored per-spike clips (28 samples × C contacts, µV, 60 µV threshold), fold 0 of the benchmark split, the
measured space-time noise covariance `cov_st` per shank (µV²), the stored whitener (`features.whitener`) and the stored
PCA basis (`clipinfo.pca_proj`, fitted on fold≠0 spikes at all speeds). Nothing about spikes was dropped or merged; the
projections are applied to every spike.

- **Y**: the first 128 noise-whitened principal components of the clips (noise covariance exactly I: checked
  6.8e-15 RS58, 1.5e-14 SFA03).
- **SUP (new)**: per shank, solve S_b v = λ N v in Y coordinates (N = I there), with
  S_b = Σ_h p_h (m_h − m)(m_h − m)ᵀ over 8 cm position cells h (clipinfo.Bins, cells with ≥ 50 spikes),
  p_h = n_h/N, using **training running spikes only** (speed > 4 cm/s, folds ≠ held-out), bias-corrected by
  subtracting (1/N) Σ_h scatter_h/(n_h − 1) (the expected sampling-noise contribution of cell means). λ is the
  position-driven variance of the cell mean along v in units of noise variance. The leading d eigenvectors are mapped
  back to clip space, scaled to unit training SD (as pca16) with fixed signs; the feature noise covariance is
  Vᵀ cov_st V (µV-propagated, passed to probe_l10 as noise_covariances). Code: `scripts/fslib.py`, `scripts/make_features.py`.
- **SIR**: the existing `clipinfo.sdr_fit` (S_b relative to total covariance) re-fitted the same way; outer fit
  reproduces projection_replication's SIR16 to 1.2e-7.
- **PCA-d**: the first d columns of the stored pca16 (control).
- d ∈ {4, 8, 12, 16}. For inner-fold scoring the supervised projections are re-fitted excluding the inner fold being
  scored (inner1 = folds 2,3,4; inner3 = folds 1,2,4), so no selection score sees its own training data.

Position supervises the projection (training data only); no covariate (speed, theta, state) enters any likelihood.
Speed is used only to pick the running spikes that define S_b.

## Validation

- Simulation (`scripts/sim_check.py`, `out/sim_check.json`): planted position-tuned subspace under correlated noise;
  recovered subspace within 1.8° (max principal angle), eigenvalues within 0.8%; on a position-free null the bias
  correction removes 98% of the spurious between-cell variance (corrected/raw eigenvalue sum 0.018); noise
  propagation within 0.5%; PCA misses the planted subspace (87°).
- Reproduction gates (all pass): pca16 recomputed vs stored 1.5e-5; SIR vs projection_replication 1.2e-7; ivp2 at
  3 noise SD = kde_kernel_shape inner score (diff 0.0, both sessions); zdecode copy re-decodes the stored K64 within
  1.3e-4 nats/row (RS58) / 5.1e-5 (SFA03) away from the last 2 s of the 60 s window (gate amended before any score, see
  STATUS.md); kde_baseline_check rows (Seed-K64, A, K64, C) reproduced exactly (0.0).
- Width-search sanity (coordinator's saturated-regime note): grid in noise SD {1.5, 2, 3, 4.5}, extended to 1.0/0.7
  and 6/9 when the best sat at an edge. Every chosen width is ≥ 1.5 SD (saturated regime 0.06/0.053 SD) and scores
  ≥ 96 nats/s vs saturated 131/−42; no choice at a grid edge.

## Selection (training folds only; inner Local info, model − refit flat, nats/s)

| set | RS58 width (SD) | RS58 score | SFA03 width | SFA03 score |
|---|---|---|---|---|
| pca8 | 3 | 492.7 | 3 | 107.7 |
| pca12 | 4.5 | 469.2 | 3 | 103.1 |
| pca16 | 4.5 | 470.2 | 4.5 | 104.6 |
| sir12 | 2 | 558.3 | 2 | 120.8 |
| sup8 | 3 | 545.4 | 3 | 118.1 |
| **sup12** | **3** | **569.2** | **3** | **121.8** |
| sup16 | 3 | 555.6 | 3 | 121.0 |

(Full 12-set tables in RESULTS_DRAFT.md.) Both sessions choose **sup12 at 3 noise SD**; d = 12 and the width agree
across sessions without being forced to. Probe fits: P1 = sup12 K=64 (deciding), P2 = pca12 K=64 (equal-d PCA
control), P3 = sup12 K=128 (context). KDE arms fitted: sup12, sir12, pca8 (family bests).

## Scores (fold 0, both split directions, probe_l10 thr100 judge, 95% 10 s block bootstrap)

Held-out: RS58 242 s (91 s running, 25 blocks); SFA03 300 s (117 s running, 31 blocks).

### Probe mixture

| pair | RS58 ID | RS58 RA | SFA03 ID | SFA03 RA |
|---|---|---|---|---|
| Seed−K64 (churn) | −0.8 [−3.7, +2.0] | +0.5 [−1.4, +2.7] | −2.1 [−4.6, +0.0] | −0.5 [−1.5, +0.5] |
| **P1 sup12 K64 − pca16 K64** | **+10.3 [+6.8, +13.7]** | **+5.7 [+3.7, +7.6]** | **+6.1 [+3.4, +9.6]** | **+6.8 [+5.4, +8.5]** |
| P2 pca12 K64 − pca16 K64 | −0.5 [−3.8, +2.8] | +0.3 [−1.3, +2.0] | −2.2 [−6.1, +0.5] | −1.8 [−3.5, −0.6] |
| P1 − P2 (supervision at equal d) | +10.8 [+7.8, +13.5] | +5.4 [+3.5, +7.1] | +8.3 [+3.4, +15.4] | +8.6 [+6.3, +11.8] |
| P1 − pca16 K128 | +7.6 [+5.2, +10.0] | +2.3 [+0.5, +4.1] | +2.7 [−0.5, +7.6] | +3.6 [+1.9, +5.7] |
| P3 sup12 K128 − pca16 K128 | +9.6 [+6.3, +13.0] | +4.6 [+2.7, +6.6] | +4.5 [+1.7, +8.1] | +5.1 [+3.5, +6.9] |
| P3 − P1 (K128 vs K64 on sup12) | +2.1 [+0.4, +3.6] | +2.3 [+1.1, +3.4] | +1.8 [−0.1, +3.6] | +1.6 [+0.4, +2.6] |

Rule thresholds: ID lower bound > churn (0.8 RS58, 2.1 SFA03) and RA lower bound > churn (0.5) — met on both.

### Content (supported K64 non-local events lost, minus seed-refit churn)

| model | RS58 | SFA03 |
|---|---|---|
| P1 sup12 K64 | +29 [+18, +41] | +33 [+20, +46] |
| P2 pca12 K64 | +21 [+12, +31] | +17 [+5, +29] |
| P3 sup12 K128 | +34 [+19, +51] | +41 [+25, +58] |
| stored pca16 K128 (no feature change) | +14 [+5, +23] | +20 [+7, +33] |
| KDE sup12 | +98 [+49, +162] | +164 [+131, +200] |

Seed churn itself loses 15 (RS58) / 21 (SFA03) of 610 / 557 supported events.

### KDE (vs best kde_baseline_check arm: C on RS58, A on SFA03)

| pair | RS58 ID | RS58 RA | SFA03 ID | SFA03 RA |
|---|---|---|---|---|
| **KDE sup12 − best arm** | **−2.9 [−7.4, +2.2]** | **+1.6 [−0.8, +4.0]** | **+2.0 [+0.2, +4.1]** | **+1.1 [−0.2, +2.5]** |
| KDE sup12 − KDE pca8 (same harness, inner-chosen widths) | +2.6 [−1.1, +6.5] | +0.8 [−1.5, +2.8] | +6.0 [+3.3, +9.2] | +6.0 [+4.4, +7.8] |
| KDE sup12 − KDE sir12 | +14.8 [+11.0, +19.8] | +6.3 [+4.7, +8.0] | +8.6 [+5.3, +12.3] | +4.8 [+3.1, +6.6] |
| KDE sup12 − probe pca16 K64 | −38.8 [−46.5, −29.9] | −17.3 [−22.7, −11.9] | +6.0 [+3.5, +8.5] | +7.5 [+6.1, +9.1] |
| probe P1 − KDE sup12 | +49.1 [+40.1, +58.1] | +23.0 [+17.7, +28.4] | +0.1 [−4.0, +5.7] | −0.8 [−2.9, +1.8] |

## Plain-language reading

Measured:
- Projecting each shank's clips onto the 12 directions along which the mean waveform changes most with position,
  relative to the measured noise, gives the probe mixture more held-out position information than the stored
  16-dimensional PCA, on both sessions and both deciding scores, by more than a seed refit moves the scores
  (RS58 +10.3 ID / +5.7 RA; SFA03 +6.1 / +6.8 nats/s). A 12-dimensional PCA does not (−0.5 / −2.2 ID), so the gain
  is from the supervision, not from the lower dimension. sup12 at K=64 also beats pca16 at K=128 on RS58 on both
  scores and on SFA03 on RA (ID interval crosses 0), at about a third of the K64 fit time.
- It nonetheless changes which non-local events are found more than a seed refit does, so under the pre-stated rule it
  is "not shown to improve". The same content condition is also failed by the stored pca16 K=128 and the pca12
  control, i.e. by every model change tested here; seed churn is a strict bar that any change of features or K
  exceeds.
- For the KDE, the supervised space beats the KDE's own PCA-8 and SIR-12 spaces in the same harness, but does not beat
  the best kde_baseline_check arm on RS58 (arm C), and on SFA03 beats arm A on ID only.

Inferred (not tested):
- The content failure looks like "different events" rather than "worse events": P1 is better on held-out information
  while losing ~30 more K64 events. Whether the lost events are real non-local content or K64 false positives is not
  decided by this study; the content check is anchored on K64 (the coordinator's symmetric content check exists for
  this question).

## Caveats

- Fold 0 only; two sessions; held-out windows are 242 s and 300 s (91 s / 117 s running).
- SUP is fitted on running spikes with 8 cm cells; on SFA03 the held-out above-noise share of the 12th direction is
  weak on some shanks (median 0.55, min −0.24 on one shank; RS58 median 0.80, min 0.60), so d = 12 may overshoot on
  low-count shanks. A per-shank d was not tried (RULE fixes one d per session).
- SUP directions are noise-referenced and far from PCA (max principal angle to pca16 83–90° at d = 12 on RS58);
  feature noise condition numbers 8–65, handled by passing the propagated noise covariance to probe_l10.
- The KDE comparison to kde_baseline_check arms mixes harnesses (that study's arm C uses its own feature/width choices);
  its B arm's width grid had the saturated-regime flaw the coordinator flagged, so B45 rows are context only.
- Every probe fit (mine and the stored references) stops at 100 EM iterations; the comparisons are at equal
  iteration budget, not at convergence.
- The runner was killed at 15:33:49 mid SFA03 P3 (ssh drop stopped the systemd user manager; not deliberate). That
  attempt left a .pkl but no .json/.done; the coordinator's restart (15:36, same tmux name) re-fitted P3 from scratch
  (new fit 2246 s, log has no "loaded" line; harness never passes --load-model). Logged in STATUS.md.
- Gate amendment (decode gate tolerance / last-2 s exclusion) was made before any score and is logged in STATUS.md.

## Next step (not run; needs a decision)

The rule's content condition fails for every model change, including K=128 on the same features. Options: (a) judge
content with the symmetric content check (lost and gained, both references) before reading sup12 as a content
regression; (b) if accepted on scores, extend sup12 to folds 2/4 and the panel sessions (estimated ~1.5 GPU-h per
session-fold for P1 + decodes on breeze).

## Timings and resources

- GPU: 18,859 s logged by completed steps + ~2,440 s for the killed SFA03 K128 attempt ≈ 5.9 GPU-h (budget ~6). Probe fits: RS58 P1 1037 s, P2 1032 s, P3 1816 s; SFA03 P1 1367 s, P2 1465 s, P3 2246 s
  (the stored pca16 K64 fits took 2873 s RS58 / 4790 s SFA03). KDE fits 5–8 s each (table column); inner width points ~60 s.
- breeze only; GPUs 7/8/9 via eval/gpulock_breeze, at most 2 at once; CPU cores 84–87, nice 19, ionice idle.
- Resume (idempotent, .done markers):
  `ssh breeze 'tmux new -d -s feature_space "bash /cumulus/edeno/lowocc/benchmark/priors/feature_space/scripts/run_all.sh"'`
