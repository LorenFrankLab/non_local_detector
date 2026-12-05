# SFA03 PFC artifact audit: folds 0, 2, 4 (thr60_pca16_probe_l10)

Agent `artifact_audit`, 2026-12-05. Dir `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/pfc/`, tmux `prior_artifact_audit`
(zephyr, cores 88-91, nice 19, CPU only). Fits: `pilot/runs_pfc/sfa03_0904_08_r4_pfc/thr60_pca16_probe_l10_f{0,2,4}`.
This replaces the batch-1 message sent during the network outage (2026-12-05, about 00:30 EST). The jobs pending then have all
finished, and two conclusions change (sections 4 and 6).

Method. Decodes cover the first 300 s of each held-out fold on CPU (decodelib, with the pilot fit's frozen-mark flat).
Artifact arms drop spikes at decode. Each is compared with controls matched in spike count inside the same span: uniform
random windows, and the same events circularly shifted within the span. Flag = state-covariance common-mode z > 4.51 (noise
bins from `noise_bins.py`, read-only). Electrode subsets restrict the model, its flat and the spikes to the listed shanks.

## 1. Score per fold, and the non-local share

| fold | info full fold / 300 s | Local full / 300 s | Local running (300 s) | non-local share of info, full / 300 s |
|---|---|---|---|---|
| f0 | 219.9 / 202.4 | 76.4 / 49.1 | +57.9 | 65% / 76% |
| f2 | 176.7 / 146.3 | 48.2 / 11.4 | +108.3 | 73% / 92% |
| f4 | 354.1 / 420.7 | 42.1 / 39.1 | -62.0 | 88% / 91% |

## 2. Artifact share (cost beyond the matched controls, nats/s, share of the 300 s score)

| fold | flagged spikes | +-10 ms around flagged spikes | +-10 ms around jerk samples |
|---|---|---|---|
| f0 | -3.6 (1.8%) | -15.0 to -20.2 (7-10%) | -20.6 to -28.7 (10-14%) |
| f2 | -7.7 (5.3%) | -13.6 to -16.0 (9-11%) | -12.4 to -13.5 (8-9%) |
| f4 | -32.4 (7.7%) | -39.6 to -104.7 (9-25%) | -18.0 to -26.5 (4-6%) |

- Jerks are rare in folds 2 and 4: 385 and 457 jerk samples against 1767 in fold 0.
- Jerk-locked components (at least 75% of spikes within 20 ms of a jerk): f0 8 (+1.2% of component information),
  f2 17 (-8.8 nats/s), f4 7 (-0.6%).
- Local in jerk-free time (more than 100 ms from a jerk): f0 80.8 (overall 76.4), f2 44.1 (48.2), f4 49.9 (42.1).
  In fold 4 the near-jerk moments have Local -437 nats/s.

## 3. Top-15 components without spikes in flagged windows (empirical held-out map, r against all spikes)

f0 0.918-0.999 (low end: the jerk-associated component (6,16)); f2 0.958-0.999; f4 0.854-1.000 (13 of 15 at 0.96 or more).

## 4. The shank split (the main new result)

Electrode-subset decodes, 300 s:

| fold | all 7: info / Local / Local running / cov95 | sg21-23 only | sg16-19 only |
|---|---|---|---|
| f0 | 202.4 / 49.1 / +57.9 / 0.442 | 141.6 / 42.9 / +75.7 / 0.804 | 133.4 / 6.2 / -17.8 / 0.237 |
| f2 | 146.3 / 11.4 / +108.3 / 0.621 | 98.3 / 47.5 / +92.0 / 0.851 | 86.6 / -36.1 / +16.3 / 0.554 |
| f4 | 420.7 / 39.1 / -62.0 / 0.489 | 115.2 / 42.3 / +35.5 / 0.766 | 344.0 / -3.2 / -97.6 / 0.425 |

- sg16-19 carry almost no Local evidence in any fold (6, -36 and -3 nats/s) and poor coverage (0.24-0.55), yet their info
  alone is 87-344 nats/s. They contribute non-local-state explanation, not position at the animal. That is true in fold 0
  too, before their common-mode events start. Fold 4 is the extreme of a problem those shanks always had.
- sg21-23 alone: Local 43-48 nats/s, Local running +36 to +92, cov95 0.77-0.85 in every fold.
- Dropping flagged windows on sg21-23 only: f0 104.3 against 119.0 for random windows (-14.7, 10%); f2 88.7 against 93.3
  (-4.6); f4 98.4 against 98.2 (none).

Common-mode flags per shank (flags/s by fold, f0 / f1 / f2 / f3 / f4):

| shank | flags/s | note |
|---|---|---|
| sg16 | 0.01 / 0.88 / 1.37 / 3.07 / 2.41 | 41-69% near a jerk in f3-f4 |
| sg17 | 0.00 / 0.76 / 1.31 / 3.73 / 2.51 | 48-76% near a jerk in f3-f4 |
| sg18 | 0.01 / 0.49 / 0.87 / 0.70 / 1.74 | about 5% near a jerk |
| sg19 | 0.01 / 0.67 / 1.09 / 0.93 / 2.37 | about 5% near a jerk |
| sg21-23 | 1.9-2.4 in f0, falling to 0.45-0.87 | |

The fold-4 decode span runs at 4.1 and 4.3 flags/s on sg16 and sg17. Fold-4 identity / multi-unit per electrode (nats/s):
sg16 2.5 / 0.9, sg17 -4.1 / +4.5, sg18 -1.9 / +3.1, sg19 2.0 / 2.5. sg16-19 give 11.0 of the 14.1 multi-unit term.

## 5. Can a bad shank be seen from the marks alone? (`mark_fit_stats.py`, `out/markfit_*.json`)

Held-out minus training mean position-free mark log density under the fitted mixture (nats per spike) / share of held-out
spikes beyond the training 99th percentile of squared Mahalanobis distance to the best component (1% expected):

| shank | f0 | f2 | f4 |
|---|---|---|---|
| sg16 | +4.23 / 0.1% | -0.62 / 1.0% | -1.86 / 1.8% |
| sg17 | +1.33 / 0.4% | +0.20 / 1.3% | -0.46 / 1.8% |
| sg18 | +1.49 / 0.6% | +0.32 / 1.2% | -0.10 / 1.5% |
| sg19 | -1.49 / 1.0% | +1.03 / 0.8% | -1.49 / 1.6% |
| sg21 | +0.17 / 0.9% | -0.03 / 1.0% | -0.07 / 1.0% |
| sg22 | +0.20 / 1.0% | -0.04 / 1.0% | +0.01 / 0.9% |
| sg23 | +0.34 / 1.1% | -0.30 / 1.1% | -0.22 / 1.3% |

- Yes, roughly. The held-minus-training log-density gap is 0.1-4.2 nats on sg16-19 and at most 0.34 on sg21-23 in every
  fold. The sign depends on the fold: in fold 0 the held-out marks are denser than training (the training folds contain
  the later, broader, artifact-laden marks); in fold 4 they are sparser.
- The tail share separates the two groups only in fold 4 (1.5-1.8% against 0.9-1.3%).
- A position-free stationarity check per shank (a gap above 0.5 nats per spike between a fold and the rest) flags sg16-19
  in every fold except sg17/sg18 in fold 2 (0.2-0.3), and none of sg21-23.

## 6. Do the fold-0 conclusions hold?

- "Artifacts explain 2-14% of the score": holds for flagged events and jerk windows in folds 0 and 2; fold 4 is 4-25%.
  But it misses the bigger effect: sg16-19 supply 30% (f0), 33% (f2) and 73% (f4) of the 7-shank info while carrying
  almost no Local evidence.
- "About 75% of information is non-local": holds or is stronger (65-92%).
- "The Local part is real": holds for sg21-23 in every fold. sg16-19 add little or negative Local evidence and lower
  coverage when combined with them.

## 7. Whole-session treatment, measured post hoc (no refits)

Drop sg16-19 for the whole session; optionally also drop flagged +-10 ms windows at decode on sg21-23.

| fold | info | Local | Local running | cov95 |
|---|---|---|---|---|
| f0 | 202.4 -> 141.6 | 49.1 -> 42.9 | 57.9 -> 75.7 | 0.44 -> 0.80 |
| f2 | 146.3 -> 98.3 | 11.4 -> 47.5 | 108.3 -> 92.0 | 0.62 -> 0.85 |
| f4 | 420.7 -> 115.2 | 39.1 -> 42.3 | -62.0 -> +35.5 | 0.49 -> 0.77 |

- Cost on the clean fold 0: -61 info and -6 Local, with better running Local and coverage.
- Dropping flagged windows on all 7 shanks without removing sg16-19 is not enough (fold 4: info 290, Local running -38,
  cov95 0.57).

Scripts (scripts/): cm_state.py, analyze_cm.py, flag_timecourse.py, comp_tables.py, jerk_split.py, comp_jerkfree.py,
comp_flagfree.py, make_drops.py, make_span_controls.py, decode_arms_pfc.py (--keep for electrode subsets),
analyze_decodes_pfc.py, mark_fit_stats.py, run_fold_pipeline.sh, run_f0_keep.sh. Outputs: out/dec*, out/markfit_*,
out/comp_*, out/flag_timecourse_*, logs/.

---

# Batch 2: James PFC (james_0914_02_r1_pfc, thr60_pca16_probe_l10, folds 0 / 2 / 4) and the cross-session statement

2026-12-05. Run on breeze (cores 88-91, nice 19) after zephyr's load reached ~150.

- James has no headstage accelerometer and no hippocampal LFP. Flags are therefore common-mode only (state covariance,
  z > 4.51), with speed-only state labels (`labels/binlabels_james_0914_02_r1_pfc.npz`). No jerk or ripple classes.
- Decodes cover the whole held-out fold (about 242 s) and apply the run's union-of-shanks artifact masking.
  decodelib omits that masking by default; my scripts now add it when the run JSON says so.

## 1. Score per fold, artifact share, non-local share

| fold | info | Local | Local running | cov95 | non-local share of info |
|---|---|---|---|---|---|
| f0 | 123.9 | 3.6 | -8.1 | 0.50 | 97% |
| f2 | 46.9 | 14.9 | +13.4 | 0.86 | 68% |
| f4 | 46.2 | 27.4 | +29.0 | 0.89 | 41% |

Cost beyond matched controls (nats/s, share of score):

| fold | flagged spikes | +-10 ms around flagged spikes | +-10 ms around extreme-amplitude spikes (> q99.9) |
|---|---|---|---|
| f0 | -8.0 (6.5%) | -13.8 to -21.3 (11-17%) | -0.7 (0.6%) |
| f2 | -0.1 (0%) | +1.5 to -1.3 (about 0) | about 0 |
| f4 | -0.4 (1%) | -1.4 to -2.5 (3-5%) | -0.3 |

- In fold 0, dropping the flagged windows removes info but does not raise Local (-2.2 against +0.2 for random windows).
- Top-15 rate maps without spikes in flagged windows: r = 0.81-1.00 (f0), 0.93-1.00 (f2), 0.73-1.00 (f4). The low ends
  are single components with many flagged spikes, e.g. f0 (7,16) has 20% flagged spikes and r = 0.81.
- Common-mode flags per shank (flags/s, f0 to f4): sg10 3.3 / 1.5 / 1.0 / 1.2 / 0.45 (11% of its spikes flagged in f0),
  sg11 2.9-3.9 throughout, the others 0.3-1.6 and steady.
- Without an accelerometer, these flags cannot be validated as head-motion artifacts; confidence that they are artifacts
  is low.
- Hemisphere subsets (info / Local / Local running / cov95): no hemisphere dominates the way sg16-19 dominate SFA03.

| fold | left (sg4-7) | right (sg8-11) |
|---|---|---|
| f0 | 40.8 / 2.1 / -3.6 / 0.64 | 68.0 / 1.5 / -4.5 / 0.60 |
| f2 | 20.7 / 11.5 / +11.0 / 0.92 | 24.7 / 3.4 / +2.5 / 0.92 |
| f4 | 19.7 / 14.4 / +15.9 / 0.96 | 24.8 / 13.0 / +13.1 / 0.92 |

## 2. Why James fold 0 is weak: the first ~2 minutes of the session

Fold-0 Local per 20 s block (nats/s): -21, -55, -7, -16, -18, -13, then +25, +24, +58, +8, +45, -7, +80.
Fold 4 blocks are all +18 to +48. Each candidate explanation:

- **Training coverage: not the cause.** Early fold-0 rows are negative in every class of training occupancy at the
  animal's 6 cm bin: >= 5 s -14.9, 1-5 s -30.0, < 1 s -16.1 nats/s. Late fold-0 rows in well-visited bins are +27,
  like fold 4 (+30) and fold 2 (+17). Fold 0 has no more unvisited-bin time than the other folds: 14.8% of its time is in
  bins the training folds visited for < 1 s, against 18.6% for fold 1 and 2.6-10.6% for folds 2-4
  (`fold_diag.py`, `local_by_coverage.py`).
- **Behaviour: a minor factor.** Fold 0 is 71% running against 57-64%, and the first 2 minutes are 77-86% running at
  similar speeds. Running is not otherwise Local-negative (fold 4 running Local +29).
- **Recording changes at session start: yes.** In the first 120 s, every shank's marks deviate from the rest of the
  session (`mark_fit_stats.py --early-s 120`):
  - median log-density shift -0.04 to -0.66 nats/spike, against -0.19 to +0.37 in the rest of fold 0;
  - 0.4-5.0% of spikes beyond the training 99.9th Mahalanobis percentile (0.1% expected), against 0.07-0.4% later;
  - large-amplitude events (|peak| > q99.9) up to 24/s per 20 s block early, against at most 1.3/s later; fold 0 has
    714 such spikes against 171-179 in folds 2 and 4;
  - common-mode flags 10-42/s early, against 2-16/s later;
  - 11 s of the union artifact mask falls in the first 2 minutes (13.2 s masked in all of fold 0, at most 4 s elsewhere).
  - Noise RMS is only slightly higher in fold 0 (+0.2 to +0.9 uV), and spike rates are stable.
- **Residual artifacts after masking: they add non-local info, but they are not why Local is negative.** The flagged
  windows carry 11-17% of fold-0 info, but dropping them or the extreme-amplitude windows leaves Local unchanged or lower.
- **Conclusion.** Fold 0 is weak because the session's first ~2 minutes record marks and firing that the models trained on
  the later folds do not explain: the recording had not settled, possibly together with a distinct state at session
  start. Late fold 0 behaves like the other folds.
- **The bad segment is detectable without position** by the per-shank mark outlier share and the event rates.
- **Pilot pattern confirmed** (all models weak in fold 0; KDE and amplitude models Local-negative): KDE, which uses the
  marks most directly, suffers most from out-of-distribution marks (thr100 pca16 kde Local -44.1).

## 3. Cross-session statement (SFA03 PFC and James PFC, folds 0 / 2 / 4; pilot run JSONs plus the audits above)

**Stable across both animals and every fold:**
- A large share of info vs flat comes from the non-local states (thr60 probe_l10: SFA03 65-88% full fold, James
  41-97%). The share is highest exactly where Local is weakest.
- Local is small for PFC mixtures and positive on clean data: SFA03 sg21-23 alone 43-48; James folds 2 / 4 15-27;
  compare CA1 thr60 probe_l10 Local 206. It collapses (near 0 or negative) on non-stationary data (SFA03 sg16-19, James
  first 2 minutes).
- KDE is the most fragile: pca16 KDE goes Local-negative on the bad data in both sessions (SFA03 thr60 -15 / -178 in
  f2 / f4; James f0 -29 / -44 at thr60 / thr100).
- Common-mode or jerk-locked artifact windows explain at most ~15% of info in the clean folds. The exceptions are the
  bad segments: SFA03 f4 up to 25%, James f0 11-17%.
- Top components keep their rate maps without flagged spikes; r is at least about 0.93 for most of the top 15 in
  every fold.
- The bad data can be detected from marks alone (position-free mark density / outlier share, noise RMS, rates):
  - SFA03 sg16-19: |mark log-density shift| 0.1-4.2 nats against <= 0.34 for sg21-23; noise up 15-25% after fold 0.
  - James first 2 minutes: outlier share 4-50x the training rate.

**Not stable:**
- Coverage at 60 uV: about 0.5 in SFA03 every fold (0.44-0.62, all models) and in James fold 0 (0.50), but 0.79-0.92
  in James folds 2 and 4. "Coverage about 0.5 at 60 uV" is a property of contaminated or non-stationary data, not of PFC.
- Where the problem sits: SFA03 is a shank-level, whole-session problem (sg16-19, noisier after fold 0, little Local
  evidence in any fold). James is a time-level problem (the first 2 minutes, all shanks).
- Size of the score: James info is 46-124 at thr60 and 8-20 at thr100; SFA03 is 124-420 at thr60. Raw info is not
  comparable across sessions or folds without the non-local share and the Local / coverage numbers next to it.

**Recommendation for PFC in the benchmark:**
1. Before decoding, run a position-free stationarity QC per shank and per time block: mark log density under a
   model fitted elsewhere, outlier share, noise RMS, rate. Exclude bad shanks or blocks; for SFA03, drop sg16-19 and
   the James session start.
2. Drop common-mode flagged +-10 ms windows at decode.
3. Report Local, Local running and coverage next to info vs flat.

New scripts: make_binlabels.py, save_jerk_events.py, fold_diag.py, fold_blocks.py, local_by_coverage.py,
local_by_artifact_time.py, make_xwin.py, run_james*.sh. Outputs: out/james_dec_f*/, out/markfit_james_*, out/fold_diag_*,
logs/james_*, logs/fold_blocks_james_f*.log, logs/local_by_cov_james_f*.log.
