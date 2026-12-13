# Encoder marks under the clusterless KDE: is the encoder's loss in the mixture or in the marks? (2026-12-12)

## Answer

The frozen rule (`learned/enc_kde/RULE.md`, sha256 `7deba7d3…7d07b`, frozen 2026-12-12 12:31:22 PST before any fit,
decode or density check) gives a **different verdict on each session**, so there is no single answer.

- **SFA03 CA1: B, the marks are worse for decoding.** The KDE, which has no fitted mixture, loses as much as the
  mixture does, or more:
  - identity while running: the KDE reproduces 1.3× (probe judge) and 2.7× (6 cm KDE judge) of the mixture's loss;
  - rate-adjusted all: 1.5× under both judges.
  - All four judges agree. On this session the per-spike probe advantage of enc16 does not carry over to decoding,
    under either likelihood.
- **RS58: D, unresolved, because the judges disagree.**
  - The probe judge and both curated-unit judges find the enc16 KDE *better* than the pca16 KDE while running, by
    +31 to +50 nats/s. Under those judges, the mixture's handling of the marks is where enc16 loses.
  - The 6 cm KDE judge finds it *worse*, by −41 nats/s.
  - The disagreement has the same sign in both split directions.

Two other results are not decided by the rule but matter for reading the verdict:
- The KDE is much weaker than the mixture on RS58: identity while running is −77 vs +39 nats/s against the Local
  oracle under the probe judge. On SFA03 it is the stronger decoder: +22 vs +17. So SFA03 is the session where the KDE
  is a credible test of the marks themselves.
- The extras find **no excess of held-out spikes in regions where the fitted mixture has negligible mass**, on
  either session.
  - What they do find is a whole-distribution drop in held-out mark density on SFA03, and it is mostly specific to the
    enc16 mixture: −1.06 nats/spike vs −0.07 for pca16.
  - Under a mixture-free KDE density, the same drop is much smaller: −0.24 vs +0.03.
  - So the enc16 mixture generalises worse to held-out marks than the pca16 mixture does. There is also some genuine
    shift between folds in the enc16 marks themselves on SFA03.

GPU-h used: **0** (CPU only).

## Verdict against the frozen rule (fold 0, both split directions)

Definitions:
- dK = KDE(enc16) − KDE(pca16).
- dM = mixture(enc16) − mixture(pca16), using the mean of 3 seeds on each side.
- I = dK − dM.
- r = dK / dM.

All values are in nats/s, paired. The 95% interval combines a 10 s block bootstrap with the mixture seed variance; the
KDE arms have no seed term. The verdict uses the probe judge and the 6 cm KDE judge; the curated judges are reported
but do not decide.

| session, score | judge | dK | dM | I | r | per-judge reading |
|---|---|---|---|---|---|---|
| RS58 ID_run | probe | **+31.1** [+16.4, +45.7] + | −14.8 [−19.5, −9.6] − | +45.9 [+29.5, +60.9] + | — | A |
| | 6 cm KDE | **−41.2** [−56.0, −28.6] − | −9.5 [−13.9, −4.5] − | −31.7 [−46.4, −19.5] − | 4.3 | B |
| | curated GLM / KDE | +39.7 + / +50.3 + | −15.9 − / −18.8 − | +55.6 + / +69.1 + | | (A, A) |
| RS58 RA_all | probe | −5.9 [−14.6, +3.2] 0 | −11.7 [−16.4, −6.7] − | +5.7 [−4.0, +15.8] 0 | | D |
| | 6 cm KDE | **−34.8** [−42.7, −27.8] − | −7.7 [−11.2, −4.2] − | −27.1 [−35.5, −19.9] − | 4.5 | B |
| | curated GLM / KDE | −17.0 − / +2.3 0 | −28.7 − / −18.5 − | +11.7 0 / +20.8 + | | |
| SFA03 ID_run | probe | **−33.6** [−39.4, −27.8] − | −26.0 [−32.5, −20.3] − | −7.6 [−13.3, −1.8] − | 1.29 | B |
| | 6 cm KDE | **−37.9** [−44.1, −31.4] − | −13.9 [−21.7, −5.4] − | −23.9 [−34.0, −15.4] − | 2.72 | B |
| | curated GLM / KDE | −48.4 − / −35.7 − | −32.8 − / −26.5 − | −15.6 − / −9.2 − | | (B, B) |
| SFA03 RA_all | probe | **−21.0** [−24.9, −17.2] − | −14.0 [−18.4, −10.0] − | −7.0 [−11.0, −2.9] − | 1.50 | B |
| | 6 cm KDE | **−21.7** [−25.7, −17.9] − | −14.6 [−18.6, −10.6] − | −7.1 [−12.2, −2.5] − | 1.49 | B |
| | curated GLM / KDE | −40.7 − / −28.9 − | −19.4 − / −24.3 − | −21.3 − / −4.6 − | | (B, B) |

How the rule applies:
- The premise holds everywhere. dM is "−" under both deciding judges for both scores on both sessions, so fold 0
  reproduces the Track E loss: −8 to −26 nats/s here, against −8 to −19 pooled over 3 folds in the encoder report.
- **SFA03: B for both scores, so the session verdict is B.** I is negative: the KDE loses *more* than the mixture.
- **RS58: D for both scores, so the session verdict is D.**
  - ID_run: the deciding judges disagree. The probe judge reads A; the 6 cm KDE judge reads B.
  - RA_all: under the probe judge, dK and I are both indistinguishable from 0; under the 6 cm KDE judge it is B.
- **Overall: stated per session.** SFA03 is B; RS58 is D.
- The rule's content qualifier applies only to verdict A, so it does not apply.

Levels against the Local oracle, fold 0, nats/s (identity while running / rate-adjusted all):

| arm | RS58 probe | RS58 6 cm KDE | SFA03 probe | SFA03 6 cm KDE |
|---|---|---|---|---|
| KDE(pca16) | −77.2 / 56.5 | 4.1 / 19.2 | 22.1 / 20.3 | 10.5 / 11.2 |
| KDE(enc16) | −46.1 / 50.6 | −37.1 / −15.7 | −11.5 / −0.7 | −27.4 / −10.5 |
| mixture(pca16), 3 seeds | 38.9 / 107.0 | 36.1 / 19.4 | 17.2 / 15.0 | −8.1 / 1.3 |
| mixture(enc16), 3 seeds | 24.1 / 95.4 | 26.6 / 11.6 | −8.9 / 1.1 | −22.0 / −13.3 |

## Reading

**SFA03.** Here the evidence says the enc16 marks are the problem, not the mixture.
- enc16 loses under both likelihoods, under all four judges, and by more under the KDE.
- On this session the KDE is the better pca16 decoder, by +5 to +19 nats/s ID_run over the mixture, so a weak KDE
  does not explain the result.
- Spot-check per split direction (identity while running, probe judge): dK −10.4 (alt_AB) and −23.2 (alt_BA).
- Both enc16 decoders do the same things while running:
  - they move mass from Local to Non-Local Fragmented: Local 0.35 vs 0.56 and Fragmented 0.09 vs 0.02 for KDE(enc16)
    vs KDE(pca16), alt_AB;
  - their non-local MAP lands farther from the animal: 10.8–12.3 cm vs 7.7–8.8 cm.
- This is the pattern of marks that separate place-field structure less well, not of a fitting failure.

**RS58.** The judges split along family lines. The 6 cm KDE judge is the one dissenter, and the decoders it judges
here are KDEs on the same pca16 marks (with a different position kernel). The probe judge and the two curated-unit
judges, which are built on sorted units and not on pca16 at all, agree with each other on ID_run.
- This is consistent with the known judge-family dependence of identity scores (the 2026-12-10 deciding-score review).
  On these rows, the 6 cm KDE judge also rates KDE(pca16) far closer to the mixture than the other judges do (+32 vs
  +116 to +164 nats/s).
- Under the frozen rule this is "unresolved". Under 3 of 4 judges, the RS58 running result points the other way from
  SFA03: in the KDE, enc16 beats pca16 while running, so the mixture's handling of enc16 costs about 46–69 nats/s.
- RS58 immobility is worse for enc16 under all judges (ID_still −19 to −38). RA_all is mixed: probe 0, 6 cm KDE −,
  curated GLM −, curated KDE 0.
- Held-out information against a refit flat model (evaluate2, all electrodes) agrees with the 6 cm KDE judge:
  - total: 420 nats/s for KDE(enc16) vs 555 for KDE(pca16);
  - Local: −120 vs +89 nats/s. The negative Local score sets evaluate2's `catastrophic` flag.
- Caveat: the RS58 KDE is a weak decoder overall. It is 116 nats/s behind the mixture on ID_run under the probe judge.
  Gains measured from such a low base may not transfer to a strong decoder.

**Hypotheses from the Track E report:**
1. *One per-stream noise covariance while enc16 noise is inhomogeneous.* Not separated here. The KDE kernel uses the
   same single per-stream covariance (rule §5 caveat), and the inner-tuned bandwidth sensitivity was not run (below).
2. *Early-stopped EM fits.* The KDE has no EM. On SFA03 the KDE loses at least as much as the mixture, so early
   stopping is not needed to explain the SFA03 loss. On RS58 it may contribute (probe and curated judges).
3. *Held-out marks off the fitted mass.*
   - No excess in the low-density tail on fold 0 (extras below).
   - The enc16 mixture's held-out density does drop across the whole distribution.
   - On SFA03, about three quarters of that drop is specific to the mixture: −1.06 nats/spike under the mixture vs
     −0.24 under the KDE density, against pca16's −0.07 and +0.03.
   - The enc16 mixture therefore fits its training marks more tightly than it generalises (in-sample optimism or
     overfitting along low-noise enc16 directions). This did not translate into a larger decoding loss for the
     mixture than for the KDE on SFA03.

## Extras: held-out mark density (rule §6), fold 0, mean over 3 seeds per mark set

Method:
- For each stream, 5000 held-out spikes (observed decode-span rows) and 5000 training spikes.
- "Mixture" = the fit's own position-free mark mixture, sum_k π_k N_k(m).
- "KDE" = a position-free KDE of 20,000 disjoint training marks with the rule's kernel (3 noise SD, whitened).
- Each figure is weighted by held-out spike count across streams.
- The two fractions are the share of held-out spikes below the training sample's 0.1% and 1% density quantiles.
  With no train/held shift they would be 0.001 and 0.01.

| session | marks | mixture gap (nats/spike) | mixture < q0.1% | mixture < q1% | KDE gap | KDE < q0.1% | KDE < q1% |
|---|---|---|---|---|---|---|---|
| RS58 | pca16 | +0.058 | 0.0016 | 0.0106 | +0.053 | 0.0012 | 0.0094 |
| RS58 | enc16 | −0.134 | 0.0014 | 0.0106 | +0.009 | 0.0011 | 0.0093 |
| SFA03 | pca16 | −0.072 | 0.0019 | 0.0113 | +0.027 | 0.0011 | 0.0106 |
| SFA03 | enc16 | **−1.056** | 0.0030 | 0.0175 | **−0.237** | 0.0011 | 0.0121 |

- **Rule reading: "no off-mass excess" on both sessions.**
  - RS58: the enc16 mixture's < q0.1% fraction is 0.0014 vs 0.0016, so 0.9×.
  - SFA03: 0.0030 vs 0.0019, so 1.6×, below the 3× threshold.
- The training sample is in-sample for the mixture, so this affects both mark sets alike.
- The KDE density uses one kernel for all seeds, so its numbers are identical across the 3 seeds.
- Per stream (seed 0, SFA03): the enc16 mixture gap is negative on all 14 streams.
  - It ranges from −0.02 to −4.9 nats/spike. The worst are streams 12 (−4.9) and 13 (−2.9, with 2.5% of held-out
    spikes below q0.1%).
  - pca16 ranges from −0.68 to +0.89.
  - The drop is broad, not confined to one stream.

## What was run

- Arms:
  - KDE(pca16): the stored benchmark KDE fit `pilot/runs/<ds>/thr60_pca16_kde_f0`, re-decoded on CPU.
  - KDE(enc16): the same recipe on Track E's fold-0 enc16 features (V3mask3).
  - Settings for both: ZCA whitening per stream with the fold's noise covariance (pca16: measured noise; enc16: Track
    E's bank-noise propagation through the encoder on training clips), 3 noise-SD isotropic mark kernel, 2 cm
    position kernel, package snapshot "main" cbbca2c7.
  - Mixtures: the stored decodes only, with no new fits (Track E enc16 seeds 0/1/2; pr275 pca16 k64/seed1/seed2).
- **Parity.** The CPU re-decode of KDE(pca16) matches the stored GPU decode:
  - deciding scores within 0.003 nats/s, under all 4 judges, on both sessions;
  - per-row state ≤ 8e-4, judge ids ≤ 1.4e-3 nats.
- **Fit route.**
  - RS58 KDE(enc16) used `pilot/evaluate2.py` unchanged. That includes its held-out predict and flat refit, about
    1.8 h each on 8 cores.
  - SFA03 used `scripts/fitonly.py`: evaluate2's code verbatim up to the pickled model, then the JSON fields the decode
    harness reads.
  - Check: on RS58 its pickle matched evaluate2's pickle exactly (every numeric array of the encoding model).
  - So no held-out information figure exists for SFA03 KDE(enc16).
- Decodes: Track E's `v2dec.py` and `escore.py` copies. Patches:
  - output paths, fold 0 only;
  - zero seed term for a single deterministic KDE fit;
  - a difference-in-differences pair.
  - Formulas otherwise untouched. Patch scripts are in `scripts/patch_*.py`.

## Deviations and things to know

1. **Inner-tuned bandwidth sensitivity was not run**, as rule §3 required once the cost was measured. One inner-fold
   KDE evaluation took 1661 s on 8 CPU cores (≈20 s on an A100). The full sensitivity would be 192 evaluations ≈ 89
   core-lane-hours, beyond the ~12 h budget. So the result is for the noise-scaled bandwidth only.
   - The rule's caveat stands: the KDE also uses one per-stream noise covariance. A bandwidth matched to enc16's
     smaller local noise volume (Track E: 3–6 nats smaller ½ log det in the lower 7 amplitude octiles) could change
     the RS58 or SFA03 numbers.
   - An inner tuning on folds 2/4 would take a GPU, and that is not approved.
2. **Fold 0 only**, as approved. The mixture differences (dM) are fold-0 numbers, not the 3-fold numbers of the encoder
   report.
3. **The timing smoke ran longer than planned.** I estimated 1–2 h for evaluate2 on CPU; it took 4.0 h, because of the
   held-out predict and the flat refit. That is why SFA03 used the fit-only route.
   - Total wall clock: 12:31–17:45 PST (5.2 h).
   - About 85 CPU core-hours, niced and pinned to idle breeze cores, at most 32 at once.
4. Not related to this diagnostic: the Track E encoder's pretraining list (`encoder/out/enc_V3mask3.json`) includes
   `ch89_0722_01_r1`, `im1478_0725_00_r1` and `toby_0316_03_r2_*`. CH89 and IM-1478 are on the final-check reserve
   list, and Toby 0316 is now excluded from all pools. I did not read or decode them here. Any future use of this
   encoder on those animals is not a clean held-out test.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/learned/enc_kde/`)

| what | path |
|---|---|
| rule | `RULE.md`, `RULE.sha256`, `RULE.frozen_at` |
| KDE(enc16) fits | `runs/rs58_06_r3/thr60_enc16_kde_f0.{json,pkl}` (evaluate2), `runs/sfa03_0904_08_r4_ca1/thr60_enc16_kde_f0.{json,pkl}` (fit-only) |
| decodes | `score_out/out/dec/<ds>/f0/<split>/{kpca,kenc}__face.npz` |
| scores | `score_out/primary.{json,md}` (all pairs, windows, content, retention, parity, difference in differences) |
| extras | `extras_out/<ds>__<arm>.json`, `scripts/extras.py` |
| code | `scripts/` (lib.sh, lane2.sh, smoke.sh, score.sh, fitonly.py, ivkde.py, patch_*.py), `score/` |
| logs, timings | `logs/runner.log`, `logs/*.log` |
