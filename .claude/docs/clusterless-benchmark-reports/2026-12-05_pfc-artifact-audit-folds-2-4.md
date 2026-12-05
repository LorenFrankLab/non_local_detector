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
