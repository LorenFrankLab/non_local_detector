# RS58 re-decoded with origin/main's rate caps on the stored fits: did the runaway rates move the reported numbers?

Study run 2026-12-13 (approved by the user 2026-12-13 07:33 EST, recorded in breeze `learned/STUDY.md`). CPU only:
0 GPU-h, about 32 core-hours (breeze, nice 19 / ionice idle, at most 44 threads). No refits; the package was not
modified. Sessions: RS58 `rs58_06_r3` folds 0/2/4 (fold 0 is the negative control) and SFA03
`sfa03_0904_08_r4_ca1` fold 0 (second control). No confirmation or reserve session was touched.

Working folder: breeze `/cumulus/edeno/lowocc/benchmark/priors/rs58_capped_redecode/` (`scripts/`, `caps/`, `out/`,
`logs/`, `markers/`, frozen `RULE.md`). origin/main 55d6052c is exported to `pkg_origin_main/` for the verification.
The folder holds 60 GB, mostly the saved per-row posteriors (`*__q.npy`); they can be deleted if not wanted.

## Answer

1. **No reported RS58 conclusion about scores changes.** Every labelled score cell of the Track S stress tables, the
   Track S KDE-minus-mixture table, both judging-v2 tuned-KDE comparisons (2- and 3-seed) and the gap-decomposition
   a1 table keeps its label and its ordering. Every magnitude is "unchanged" under the frozen rule: no cell moves by
   10% of its reported value under both judges. The largest moves are about 2 nats/s, against reported values of
   9–417 nats/s.
2. **Two content labels change, both in the same direction.** Capping adds mixture-supported near non-local content
   while running: +4.5 s [−0.3, +9.1] under the probe judge and +8.4 s [+3.8, +12.9] under the 6 cm KDE judge, out of
   about 170–200 s (3 seeds, 3 folds). Two consequences:
   - The benchmark KDE's near-running content, which judging v2 reported as "fewer than the mixture, judge-dependent
     (−0−−)", becomes **worse under all four judges (−−−−)**.
   - The inner-tuned KDE's 6 cm-judge "+" in the same cell becomes 0.
   - In comparison 2 (refitted transitions), the KDE arms' 6 cm-judge "+" for remote running content becomes 0.
   These cells were near their thresholds. The published sentence "Remote supported seconds are not distinguishable
   for any arm, except the RS58 KDE under the 6 cm KDE judge alone (+45 s)" holds (capped +44 s, still "+").
3. **The prediction was wrong.** I froze a prediction that the cap would help the RS58 mixture by +2 to +15 nats/s
   (identity while running), mostly on fold 4, with fold 0 and SFA03 unchanged. Measured: +0.09 [−0.24, +0.43] under
   the probe judge and +1.16 [+0.67, +1.67] under the 6 cm KDE judge, with fold 0 and SFA03 moving as much as fold 4.
   Of 8 predictions, 2 held (P5, P8), 2 held in part (P4, P6) and 4 failed (P1, P2, P3, P7).
4. **Why (exploratory).** The cap does two things, and I predicted from only one.
   - **Local state at the animal's position (fold-dependent).** The cap removes 38–52 nats/s of Local expected count
     on fold 4 (82% of it in training-unvisited bins). The rows where it exceeds 0.1 nats cover only 3.7 s, and the
     decoder is non-local there anyway (P(Local) 0.026 → 0.029).
     After capping, those rows still pay 8.7 nats per row of Local expected count, against a typical row's 6.2. So
     the decoder does not switch to Local there.
   - **Non-local state everywhere (fold-independent).** The capped non-local maps reopen a few wall-corner bins that
     the runaway rates had closed. These are 7–12 of RS58's 548 bins (and 3 of SFA03's 485) where the summed rate
     falls by ≥ 1 nat per 2 ms row. Non-local MAPs in those bins roughly double: RS58 fold 0 0.6% → 1.1% of
     non-local rows, fold 4 1.2% → 2.2%, SFA03 1.1% → 3.4%. This change is present on every fold. It moves the
     scores by ±1–4 nats/s, with judge-dependent sign.
5. **Held-out information rises as the earlier rate-cap study found.** Against the model's own flat fit, the gain is
   +0.4 to +1.2 nats/s on RS58 (every fold). The Local information gain is largest on fold 4: +32 to +44 nats/s for
   the probe mixture, +135 for the mark GLM.

## What was done

- **Caps.** For each stored fit I rebuilt the fit's own rate-map basis (the stored detector's `fit` on its own
  training mask, intercepted before any EM step, ~10 s). I then computed origin/main #310's cap: per electrode and
  mark component, the largest fitted rate over the position cells with training weight ≥ 0.5. At predict time the
  stored fit gets:
  - its non-local log-rate maps clamped at the cap, with the summed intensity rebuilt as origin/main stores them;
  - its Local rates clamped by wrapping `glm_rates` in the probe-mixture and mark-GLM modules, with caps looked up by
    a hash of the fitted coefficients.

  Nothing was refitted. (`scripts/capslib.py`, `mkcaps.py`.)
- **Fits.** Stored probe mixture K=64 pca16 ℓ=10, seeds 0/1/2; RS58 folds 0/2/4 and SFA03 fold 0; both shank
  splits. Also stored mark GLM (same folds), the Track S little-data refits (10/25/50%), and the
  refitted-transition arms `k64_tr`/`seed1_tr` (gap decomposition and judging v2, comparison 2). KDE decodes are
  unchanged by construction and were reused.
- **Decodes.**
  - Clean decodes, capped and (for the mark GLM) uncapped.
  - The Track S test-time stresses on the capped RS58 fits, with the Track S harness (`sdec.py` copied to
    `scripts/sdec_cap.py` with a `--caps` option; same stress draws, same judges): drift 2/5/10/20/26/30 µm; dead
    noise k = 1/2/4/8; dead flat k = 4; marginalised k = 1/2/4/8; transients 0.1/0.5/2 per s; line 40/70/100 µV.
- **Scoring**, all with the established machinery and its own RNG streams:
  - Track S `sscore.py` on a capped view (`out/view_capped`, `final_capped.json`), against Track S's
    `final_old.json`.
  - judging-v2 `v2score.py` and gap-decomposition `scorebreak.py`/`stategroups.py`, via a wrapper that points the
    mixture arms at the capped decodes (`scripts/v2wrap.py`).
  - Paired capped − uncapped changes with intervals (`scripts/ddscore.py`): the judging-v2 / Track S estimator
    (10 s blocks within fold, 2000 draws, seed term from the K=64 seeds). Label "+"/"−" when the interval excludes 0
    and |change| exceeds the clean seed spread SS.
  - Held-out information vs the model's own frozen-mark flat fit (`scripts/info_cap.py`; the flat fit uses the capped
    rates when capped).
- **Runtime.** One decode condition took about 2 min on 4 threads (7 GB). The full set took 2 h wall on 10–11
  lanes, so nothing was cut.

## Verification

| check | result |
|---|---|
| my caps vs origin/main's own `training_rate_caps` on origin/main's cells (RS58 f4 seed 0) | max \|Δ log cap\| 0.0 (12517 cells, 11513 trained) |
| origin/main's basis reproduces the stored maps | 6.2e-6 (log rate) |
| origin/main capped predict vs my patched snapshot predict, 18.5 s span | max \|Δ\| 1.2e-4 nats per bin (uncapped main vs snapshot: 2.1e-4); the cap itself moves bins by up to 81.7 nats |
| marginal LL on that span: snapshot uncapped / capped, main uncapped / capped | −715945.233 / −715841.011, −715945.233 / −715841.010 |
| stored maps reproduced from the rebuilt basis, every fit | < 1e-5 |
| uncapped `sdec_cap.py` vs Track S `k64__clean` (RS58 f4 alt_AB) | identical (0.0); vs the judging-v2 stored decode, state ≤ 1.96e-5 |
| cap wrapper | every Local-rate call of a capped fit hit a registered cap (0 misses); misses only for the flat reference fit, as intended |
| uncapped reruns reproduce the published point estimates | scorebreak/stategroups identical (comparisons 1 and 2); v2score points identical; info_cap matches stored info to 0.02 |

One caveat on the judging-v2 rerun. With RS58 alone, the content-interval RNG stream differs from the published
two-session run. Point estimates are identical, but some content-cell intervals differ. Capped labels are therefore
compared with my uncapped rerun, which uses the same stream. Where a published content label differs from my
uncapped rerun, the table says so.

## Prediction vs measurement (frozen `RULE.md`, sha256 a75c67e9…5eae7b, 2026-12-13 05:05:51 PST)

| | prediction | measured | verdict |
|---|---|---|---|
| P1 | clean RS58 mixture improves under every judge, ID_run +2 to +15 pooled, ≥ 60% from fold 4, fold 0 \|Δ\| < 1 | ID_run +0.09 [−0.24, +0.43] (probe), +1.16 [+0.67, +1.67] (6 cm), −1.53 [−2.42, −0.73] (curated GLM), +1.11 [+0.51, +1.73] (curated KDE); fold 4 is not dominant (6 cm: f0 +0.95, f2 +1.35, f4 +1.17); fold 0 curated KDE +1.59 | **fails** |
| P2 | RS58 f0 and SFA03 f0 change < 1 under every judge | SFA03 ID_run probe +2.49 [+0.75, +4.77] "+", RA_all probe −1.85 "−", curated GLM +2.75 "+" | **fails** |
| P3 | mark GLM fold-4 change larger than the probe mixture's | fold 4 ID_run 6 cm +2.66 vs +1.17, probe +0.25 vs −0.61; far below the 150 : 50 count ratio, no fold-4 label | **fails** (sign only) |
| P4 | stress deltas move less than the clean gain; severe stresses grow more negative; mild < 3 | all mild < 0.6; dead noise k = 4 −1.0 / −1.4 (more negative), but drift 20 +1.5 / +1.9 (less negative), dead noise k = 1 −0.3 / +0.2 | **holds in part** |
| P5 | KDE − mixture cells move by minus the mixture change; no bold cell loses its label | as predicted; no KDE − mixture label changes at all | **holds** |
| P6 | gaps grow, keep "+"; a1 "KDE remote" class keeps the largest share | gaps +0.1 / +1.1; labels kept; KDE-remote class 59.1 of 99.1 (probe) | **holds** (growth ≈ 0 under the probe judge) |
| P7 | capped little-data cost larger in magnitude by roughly the full fit's gain | 10%: +0.65 [+0.10, +1.19] probe (smaller cost), −0.82 [−1.47, −0.21] 6 cm; 50% −0.26 / −0.58 | **fails** (the premise, a large full-fit gain, failed) |
| P8 | held-out info capped ≥ uncapped by +0.5 to +1 on f2/f4; Local info gain largest on f4 | +0.43 to +1.23 on f2/f4; Local +32 to +44 on f4 vs +10 to +11 on f2 | **holds** |

## Clean decodes: capped − uncapped

Paired change in nats/s (3 K=64 seeds, both splits; [95%] and label against SS). Columns: probe judge / 6 cm KDE
judge / curated GLM / curated KDE.

| fit | ID_run | ID_imm | RA_all |
|---|---|---|---|
| RS58 mixture, 3 folds | +0.09 [−0.24, +0.43] / **+1.16** [+0.67, +1.67] / −1.53 [−2.42, −0.73] / +1.11 [+0.51, +1.73] | +0.24 / +0.79 / −0.26 / +1.03 | **−0.67** [−0.96, −0.37] / +0.70 / **−1.41** / **+1.37** |
| RS58 mixture, fold 0 only | +0.70 / +0.95 / +0.73 / +1.59 | +0.42 / +0.79 / +0.44 / +0.93 | +0.11 / +0.81 / +0.10 / +1.36 |
| RS58 mixture, fold 4 only | −0.61 / +1.17 / −4.19 / −0.13 | −0.16 / +1.28 / −1.43 / +1.01 | −1.65 / +0.57 / −2.39 / +0.85 |
| RS58 mark GLM, 3 folds (1 fit) | +0.25 / **+2.05** [+1.07, +3.11] / −1.96 / +1.59 | +0.43 / +1.16 / −0.09 / +1.30 | −0.40 / **+1.26** / **−1.94** / **+1.78** |
| SFA03 mixture, fold 0 | **+2.49** [+0.75, +4.77] / +0.09 / +0.88 / +0.44 | **−1.70** / +1.10 / **+2.71** / **+1.41** | **−1.85** / +0.59 / **+2.75** / **+1.18** |
| SFA03 mark GLM, fold 0 | **+4.24** / +2.23 / **+2.56** / **+2.25** | −0.33 / **+1.94** / **+1.60** / **+1.47** | **+1.72** / **+2.10** / **+3.02** / **+2.05** |

Bold: "+" or "−" (interval excludes 0 and |change| > SS). The mark GLM has one fit, so its intervals have no seed
term.

Descriptive (Track S `describe`, seed 0, all folds): MAP error while running 7.80 → 7.71 cm; P(non-local) while
running 0.623 → 0.630, immobile 0.338 → 0.338. Event time 557 → 564 s; supported seconds 413 → 419 (probe judge) and
343 → 356 (6 cm judge). Seeds 1 and 2 are the same within 0.1 cm and 0.01.

Supported non-local content, capped − uncapped seconds (3 seeds, 3 folds; probe / 6 cm judge):
- **RS58 mixture:**
  - near running +4.5 [−0.3, +9.1] / **+8.4** [+3.8, +12.9];
  - near immobile +0.2 / +2.4 [−0.3, +5.4];
  - remote running +0.1 / −0.2;
  - remote immobile −0.5 / −0.3.
- **RS58 mark GLM:** near running **+7.3** [+0.9, +13.7] / +4.2.
- **SFA03 mixture:** near running **+2.6** [+0.7, +4.7] / +2.0; remote immobile −1.4 [−2.8, −0.1] / +0.7.

## Held-out information vs own flat (nats/s of held observed time, 242 s per fold)

| fit | fold 0 | fold 2 | fold 4 |
|---|---|---|---|
| RS58 K=64 seeds 0/1/2, all states | +0.97 / +0.76 / +0.93 | +0.47 / +0.43 / +0.45 | +0.98 / +1.07 / +1.23 |
| same, Local state at the tracked position | +0.06 / +0.05 / +0.05 | +10.8 / +10.0 / +10.8 | +44.4 / +37.1 / +31.7 |
| RS58 mark GLM, all states / Local | +0.21 / +0.10 | +0.40 / +12.4 | +0.44 / +135.2 |
| SFA03 K=64 seeds 0/1/2, all states (fold 0) | +4.75 / +3.57 / +3.30 | | |
| SFA03 mark GLM, all states (fold 0) | −5.13 | | |

The marginal-likelihood gain is as large on RS58 fold 0 as on fold 4, and largest on SFA03, where the Local term
barely changes. The cap's effect on the whole model therefore comes from the non-local side. The SFA03 mark GLM is
the one fit whose held-out information drops (−5.1).

## Recomputed comparisons

### (a) Mixture vs KDE on RS58

**Judging v2, comparison 1 (default transitions), identity while running**, KDE − mixture, nats/s
(probe / 6 cm / curated GLM / curated KDE):

| arm | reported (2 seeds) | capped (2 seeds) | capped (3 seeds) | label |
|---|---|---|---|---|
| inner-tuned KDE | −99.0 / −25.3 / −162.2 / −141.5 | −99.1 / −26.4 / −160.6 / −142.6 | −98.9 / −26.3 / −160.0 / −142.1 | worse (−−−−), unchanged |
| benchmark KDE | −116.8 / −31.7 / −183.7 / −171.0 | −116.9 / −32.8 / −182.1 / −172.1 | −116.7 / −32.7 / −181.5 / −171.7 | worse (−−−−), unchanged |

- Every score label of both KDE arms is unchanged, with 2 seeds and with 3: ID_run, RA_all, ID_imm, RA_run and
  RA_imm.
- The changes are minus the mixture's clean change (table above), so the 6 cm gap grows by 1.16 [0.67, 1.67]. That
  is 3.5–4.6% of the reported value, so "unchanged".
- The reading rule "the mixture beats a tuned KDE baseline on RS58 for identity while running and rate-adjusted
  running" **holds**.

**Comparison 2 (refitted transitions).** The uncapped rerun reproduces the published points. Capped, the inner-tuned
KDE identity while running goes −96.0 / −32.9 → −96.0 / −34.0 (probe / 6 cm), and the benchmark KDE −112.2 / −51.4 →
−112.2 / −52.4. Every score label is unchanged (ID_run, RA_all and RA_run "worse" for both arms; immobile scores
judge-dependent with the same patterns).

**Content labels (judging v2), changed cells:**

| cell | published | my uncapped rerun | capped | |
|---|---|---|---|---|
| comp. 1, benchmark KDE, near running supported s | −0−− | −0−− | **−−−−** (6 cm: −10.3 → −18.7 s) | changes: judge-dependent → worse |
| comp. 1, inner-tuned KDE, near running | (not reported) | −+−− | −0−− (6 cm: +21.9 → +13.5 s) | changes under the 6 cm judge |
| comp. 1, benchmark KDE, remote immobile | (not reported) | 0000 (2 seeds), −000 (3 seeds) | −000 in both | changes with 2 seeds only |
| comp. 2, remote running: inner-tuned / benchmark KDE | (not reported) | 0+00 / 0+00 | 0000 / 00−0 (6 cm: +11.7 → +10.3 s, +10.6 → +9.2 s) | changes under the 6 cm judge (and the curated GLM for the benchmark KDE) |
| comp. 1, benchmark KDE, remote running (published "+45 s, 0+00") | 0+00 | 0+00 | 0+00 (+44.4 s) | holds |

All of these come from the same mechanism: the capped mixture claims a little more near non-local content. Each
changed cell sat within one or two seconds of its threshold.

**Gap decomposition a1** (identity while running, mixture − KDE, nats/s; probe / 6 cm judge). The uncapped rerun
reproduces the published table exactly.

| class (share of running time, uncapped → capped) | inner-tuned KDE, reported | capped |
|---|---|---|
| KDE remote, mixture Local or near (18.0% → 18.1%) | +58.8 [52.1, 66.3] / +31.6 [25.9, 37.9] | +59.1 [52.4, 66.5] / +31.9 [26.3, 38.2] |
| mixture remote, KDE Local or near (4.3% → 4.2%) | −0.8 / −4.9 | −0.7 / −4.5 |
| both remote (12.4% → 12.2%) | +9.7 / +7.2 | +9.5 / +7.4 |
| near disagreement or both near (48.7% → 49.0%) | +30.5 / −6.4 | +30.4 / −6.3 |
| both Local (16.6% → 16.4%) | +0.9 / −2.1 | +0.9 / −2.0 |
| total | +99.0 / +25.3 | +99.1 / +26.4 |

- The curated judges give: KDE-remote class +88.1 → +88.0 (GLM) and +89.5 → +90.0 (KDE); totals +162.2 → +160.6 and
  +141.5 → +142.6.
- The benchmark KDE gives: KDE-remote class +72.7 → +73.0 / +36.2 → +36.6.
- Comparison 2 gives: +57.0 → +57.0 / +32.7 → +32.8.
- The share statements hold. The KDE-remote class carries 60% of the probe-judge gap and 121% of the 6 cm one
  (reported 59% and 125%).
- Parts (b) and (c) of the gap decomposition use fold 0, first 120 s, of stored fits. There the cap removes
  0.11 nats/s of Local count. I did not recompute them; the fold-0 clean change of ≤ 1.6 nats/s bounds their judged
  part.
- The a2 covariate cuts were not recomputed. Their totals moved by ≤ 1.1 and the class shares by ≤ 0.3 points.

### (b) Track S: mixture stressed − clean on RS58, and KDE − mixture

Track S cells (3 seeds, 3 folds; probe / 6 cm judge) before and after capping. "Δ" is the paired change of the stress
delta (capped − uncapped), from `ddscore.py` with the block + seed interval. The KDE − mixture change is −Δ.

| stress | reported mixture delta | capped | Δ probe | Δ 6 cm | label |
|---|---|---|---|---|---|
| clean level vs oracle | +34 / +42 | +34 / +43 | +0.09 [−0.24, +0.43] | +1.16 [+0.67, +1.67] | unchanged |
| drift 2 µm | −0.7 / −1.6 (0/−) | −0.7 / −1.6 (0/−) | +0.08 [−0.06, +0.23] | +0.02 | unchanged |
| drift 5 µm | −2.5 / −7.1 | −2.2 / −7.1 | +0.27 [+0.01, +0.54] | +0.02 | unchanged |
| drift 10 µm | −37 / −60 | −37 / −60 | +0.28 [−0.06, +0.63] | −0.16 | unchanged |
| drift 20 µm | −285 / −417 | −283 / −415 | **+1.52** [+0.31, +2.69] | +1.89 [−0.25, +4.08] | unchanged |
| dead noise k = 1 | −196 / −282 | −196 / −281 | −0.34 [−0.89, +0.21] | +0.22 [−0.84, +1.24] | unchanged |
| marginalised k = 1 | −20 / −6.3 | −20 / −6.8 | −0.04 | −0.51 [−0.82, −0.19] | unchanged |
| dead noise k = 4 | −213 / −306 | −214 / −307 | −1.01 [−1.59, −0.43] | **−1.40** [−2.76, −0.06] | unchanged |
| marginalised k = 4 | −53 / −15 | −54 / −15 | −0.56 [−1.14, +0.02] | −0.55 [−1.06, −0.05] | unchanged |
| transient 2/s | −2.5 / −3.0 | −2.5 / −3.1 | −0.00 | −0.10 | unchanged |
| line 70 µV | −3.4 / −3.0 | −3.3 / −2.7 | +0.09 | +0.31 [+0.05, +0.57] | unchanged |
| little data 10% (3 folds, seed 0) | −44 / −9.0 | −43 / −9.8 | **+0.65** [+0.10, +1.19] | **−0.82** [−1.47, −0.21] | unchanged |
| little data 10% (fold 0, 3 seeds) | −47 / −11 | −47 / −12 | +0.20 [−0.54, +0.90] | −0.92 [−1.82, −0.03] | unchanged |
| little data 25% (fold 0, seed 0) | −30 / −3.1 (0) | −30 / −3.4 (0) | +0.22 [−0.36, +0.80] | −0.26 [−0.98, +0.43] | unchanged |
| little data 50% (3 folds, seed 0) | −10 / −1.0 (0) | −10 / −1.6 (0) | −0.26 [−0.75, +0.20] | **−0.58** [−1.06, −0.16] | unchanged |

- Bold Δ: labelled "+"/"−" against SS.
- The 6 cm change at little data 50% is 58% of a reported −1.0. It is "unchanged" by the rule, because the rule needs
  both judges.
- Δ under the curated judges is ≤ 1.5 in every row except drift 20 µm under the curated GLM (+3.6 [+1.4, +5.9]).
- In `final_capped.json` one RS58 mixture label that Track S did not report moves at its threshold: transient 0.5/s,
  6 cm, 0 → − (−0.5 against SS 0.56 → 0.54). The capped run's SS comes from the capped seeds; the KDE-own line 70
  probe label moves the same way.

KDE − mixture (Track S final table, probe / 6 cm):

| stress | reported | capped |
|---|---|---|
| dead noise k = 1 | **+85 / +197** | **+86 / +196** |
| dead noise k = 4 | **+75 / +196** | **+76 / +198** |
| marginalised k = 1 | **+25 / +8.8** | **+25 / +9.3** |
| marginalised k = 4 | **+45 / +14** | **+45 / +15** |
| drift 5 µm | −4.2 / +3.3 | −4.4 / +3.3 |
| drift 10 µm | +4.7 (0) / +38 | +4.4 (0) / +38 |
| drift 20 µm | **+113 / +236** | **+112 / +234** |
| line 70 µV | +1.5 (0) / +2.6 | +1.4 (0) / +2.3 |
| transients 0.5/s | 0 / 0 | 0 / 0 |
| little data 10% | −37 / −61 | −38 / −60 |
| little data 50% | −4.4 / −12 | −4.2 / −12 |

- Every label is unchanged.
- The stated orderings hold:
  - on RS58 the unrecognised dead contact and drift ≥ 20 µm remain the costliest stresses;
  - the KDE degrades less under an unrecognised dead contact (both judges), and under drift 10 µm (6 cm judge only);
  - little data hurts the KDE more.

## Mechanism (exploratory; not in the frozen rule)

- **Local side.** On RS58 fold 4 (3 seeds), rows where the cap removes > 0.1 nats of Local expected count cover
  3.7 s (2.0 s running).
  - Their judged change is small: +0.21 (6 cm) and −0.01 (probe) nats/s of fold time.
  - P(Local) there goes 0.026 → 0.029, and P(non-local) 0.966 → 0.963.
  - The share of those rows decoded ≥ 20 cm away falls 0.48 → 0.39.
  - After capping, the Local expected count in those rows is still 8.7 nats per row (11.3 uncapped), against a
    typical fold-4 row's 6.2 (fold 2: 7.6 against 5.2). The cap is the largest rate the component reaches anywhere
    in training, so it removes only part of the excess at an unvisited corner.
- **Non-local side.** Summed intensity per 2 ms row falls by ≥ 1 nat in 7 / 12 / 11 bins (RS58 folds 0 / 2 / 4; max
  5.3 / 30 / 82 nats). On SFA03 fold 0 it falls in 3 bins (max 304 nats). By ≥ 0.1 nat it falls in about 70–80 RS58
  bins.
  - The share of non-local rows with the MAP in a ≥ 1 nat bin goes:

    | fold | uncapped | capped |
    |---|---|---|
    | RS58 fold 0 | 0.61% | 1.13% |
    | RS58 fold 2 | 1.31% | 2.10% |
    | RS58 fold 4 | 1.23% | 2.15% |
    | SFA03 fold 0 | 1.14% | 3.40% |

  - Most score change comes from rows where the Local cut is < 0.01 nats (fold 4: curated GLM −3.7, probe RA_all
    −1.9 nats/s). Those rows change through the non-local term.
  - This is why fold 0 and SFA03 move as much as fold 4.
- **Judge dependence.** Whether a reopened corner claim is credited depends on the judge. Under the probe judge
  RS58 RA_all goes down and the SFA03 immobile scores go down; under the curated KDE and 6 cm judges both go up.
  - The probe judge is itself an uncapped GLM-rate mixture (the cap would remove 3.8 nats/s from it on fold 4).
  - Hypothesis, not tested: GLM-family judges with their own runaway corners penalise claims at those corners.

## Limits

- Caps were applied to fits made without them. origin/main also caps during EM. A refit with caps could reach
  different mark components, so this measures the stored models' predict-time sensitivity, not a capped refit.
- The mark GLM and the little-data refits have one fit each, so their intervals have no seed term. The little-data
  25% row is fold 0 only.
- The judging-v2 content intervals use an RNG stream that differs from the published two-session run (see
  Verification). Changed content labels are relative to my uncapped rerun; the one published content label that
  changes (benchmark KDE near running) also reads −0−− in that rerun.
- The mechanism section was chosen after reading the scores. Its row and bin cuts are exploratory.
- Not recomputed: gap-decomposition parts (b), (c) and a2; Track S event-agreement ("clean in stressed") between the
  capped and uncapped clean decodes; driftc (fold 0 only, unaffected by construction).

## Files (breeze study folder)

- Code:
  - `scripts/capslib.py`, `mkcaps.py`, `verify_main.py`, `sdec_cap.py`, `info_cap.py`, `ddscore.py`, `v2wrap.py`,
    `mkviews.py`, `rowsplit.py`, `nlmap.py`;
  - runners `run_caps.sh`, `run_dec.sh`, `run_info.sh`, `run_v2s3.sh`, `run_post.sh` (the log is
    `logs/runner.log`).
- Caps: `caps/<session>/<arm>_f<fold>.{npz,json}`, with per-electrode binding counts, the Local count removed and
  the reproduction checks.
- Decodes: `out/capped/dec/`, `out/uncapped/dec/` (mark GLM), and the views `out/view_capped/` and `out/v2view/`.
- Scores:
  - `out/view_capped/final_capped.json`;
  - `out/v2score/{capped,uncapped}/results_{tunedkde,tunedkde_3seeds,trrefit}.json`;
  - `out/scorebreak/{capped,uncapped}/stategroups.json`;
  - `out/dd/*.json` (paired changes);
  - `out/info/*.json`;
  - `out/rowsplit_rs58_06_r3.json`, `out/nlmap_{rs58,sfa03}.json`;
  - `out/verify_main/main.json`.
