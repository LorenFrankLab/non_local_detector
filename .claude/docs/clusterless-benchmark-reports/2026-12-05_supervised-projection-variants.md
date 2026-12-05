# Supervised projection variants: appended to pca16, and fitted on all states

Subagent report section, copied 2026-12-05 from `priors/clip_information/AGENT_REPORT.md` on the server. Text is the agent's own.

---

## 2026-12-05 (later): projection variants, appended and all states (probe_l10, RS58 fold 0, 60 µV)

Everything is in `decoder_test/`:
- features: `features/thr60_pcares_f0.npz`, `thr60_sirall_f0.npz` and `thr60_variants_f0.json`, built by `scripts/make_sir_variants.py`;
- fits: `runs/rs58_06_r3/thr60_{pcares32,sirall16}_probe_l10{,_k128}_f0.*`;
- tables: `compare_variants.md`, built by `scripts/ft_copy/compare_variants.py`.

Settings are identical to the decoder test above:
- the baselines' queue lines with only the features changed;
- K = 64 pinned to pr275, K = 128 on pr275_emcost;
- my copied fixed-target scorer and the per-row information.

### Answer

**Neither variant beats pca16 on the deciding full common-events score.**

| variant | K | probe judge | mark-GLM judge |
|---|---|---|---|
| appended | 64 | +1.4 [−0.2, +2.8] | +1.5 [+0.1, +2.7] |
| appended | 128 | +1.1 [−1.1, +3.0] | +1.1 [−0.7, +2.7] |
| all states | 64 | +1.0 [−2.2, +3.6] | +1.2 [−1.3, +3.3] |

**The appended variant keeps about half of the identity gain without either cost.**
- Identity while running: +3.8 [+1.4, +6.0] at K = 64 and +4.6 [+0.7, +7.9] at K = 128, against +9 for the replaced projection.
- Count: −0.0 [−0.5, +0.4] and +0.0 [−0.4, +0.5].
- Non-local events stay at the level any model change produces:
  - appended keeps 96% [94, 98] of pca16's events at K = 64 and 93% [91, 95] at K = 128;
  - pca16 at K = 128 keeps 93% [90, 95] of pca16 at K = 64.
- Ripple-proxy P(non-local) is unchanged: −0.002 at K = 64, −0.005 at K = 128.

**The all-states fit reproduces the replaced projection**: identity +8.2, count −4.1, events kept 88% [85, 91]. Against the replaced fit, every common-events difference is within ±1.1 nats/s.

**Phase 2.** The appended variant met the second criterion at K = 64 (identity gain excluding zero; count and events no worse), so its K = 128 fit was run. The all-states variant met neither criterion, so it stops at K = 64.

### Features

**Appended (pca16 + residual SIR16, 32 dimensions).**
- Columns 1–16 are the stored pca16 features, unchanged.
- Columns 17–32 are SIR on whitened PCs 17–128 of the training-fold running spikes, d = 16.
- The joint floor is [Vp, Vr]′ cov_st [Vp, Vr]. Its pca16 block equals the baseline's stored noise to within 6e-9 on every shank.
- The noise cross-covariance between the blocks is 0: the residual directions are whitened-orthogonal to pca16.
- Noise-bank cross-check: 4–7% (relative Frobenius norm). Condition number ≤ 129.

**All states (SIR16).**
- The same construction as SIR16 but fitted on all training-fold spikes, slices by tracked position.
- Bank check 3–7%; condition number ≤ 10.

**Per-dimension share of spike-feature variance above noise** (held-out spikes, median over 11 shanks; dims 1 → 16 of the new block):

| block | dims 1–4 | 5–8 | 9–12 | 13–16 | minimum |
|---|---|---|---|---|---|
| pca16 (reference) | 0.98, 0.96, 0.94, 0.93 | 0.91, 0.90, 0.88, 0.86 | 0.85, 0.84, 0.84, 0.81 | 0.80, 0.80, 0.78, 0.77 | 0.66 |
| SIR16, running fit (earlier) | 0.86, 0.84, 0.80, 0.75 | 0.76, 0.72, 0.74, 0.70 | 0.71, 0.68, 0.66, 0.62 | 0.61, 0.58, 0.60, 0.57 | 0.33 |
| appended residual block | 0.62, 0.59, 0.59, 0.59 | 0.56, 0.54, 0.56, 0.53 | 0.51, 0.50, 0.54, 0.49 | 0.47, 0.46, 0.47, 0.48 | 0.29 |
| SIR16, all states | 0.85, 0.82, 0.79, 0.75 | 0.75, 0.71, 0.74, 0.67 | 0.67, 0.70, 0.65, 0.60 | 0.62, 0.62, 0.60, 0.59 | 0.38 |

- In the residual block, noise SD over total SD is 0.49–0.82 per dimension.
- No dimension is within a few percent of noise. The residual block is the noisiest, as expected: it is what pca16 leaves out.

### K = 64 results (paired 10 s block bootstrap 95%; probe judge / mark-GLM judge)

| | appended − pca16 | appended − SIR16 (replaced) | all states − pca16 | all states − SIR16 (replaced) | SIR16 (replaced) − pca16, from above |
|---|---|---|---|---|---|
| common events, full | +1.4 [−0.2, +2.8] / +1.5 [+0.1, +2.7] | +0.4 [−1.6, +2.7] / +0.3 [−1.3, +2.1] | +1.0 [−2.2, +3.6] / +1.2 [−1.3, +3.3] | +0.0 [−1.4, +1.6] / +0.0 [−1.2, +1.3] | +1.0 [−2.2, +3.8] / +1.1 [−1.5, +3.5] |
| identity while running | +3.8 [+1.4, +6.0] / +3.5 [+1.3, +5.3] | −5.3 [−7.3, −3.2] / −5.5 [−7.5, −3.5] | +8.2 [+5.0, +11.1] / +7.9 [+5.0, +10.4] | −1.0 [−2.8, +0.9] / −1.1 [−2.5, +0.4] | +9.2 [+5.9, +12.0] / +9.0 [+6.2, +11.4] |
| count | −0.0 [−0.5, +0.4] / +0.0 [−0.4, +0.4] | +3.6 [+3.0, +4.3] / +3.5 [+2.8, +4.2] | −4.1 [−5.2, −3.1] / −4.0 [−5.0, −3.0] | −0.4 [−1.1, +0.1] / −0.5 [−1.1, +0.0] | −3.7 [−4.5, −2.9] / −3.5 [−4.3, −2.7] |
| full, running / still (probe) | +4.2 / −0.3 | −1.4 / +1.6 | +4.8 / −1.3 | −0.8 / +0.5 | +5.6 / −1.8 |
| own-flat info, all | +66.5 [+56.3, +76.1] | +39.5 [+31.7, +47.6] | +39.3 [+20.4, +56.7] | +12.3 [+9.1, +15.2] | +27.0 [+9.9, +43.1] |
| own-flat info, running | +109.5 [+95.3, +124.1] | +31.0 | +97.7 [+79.0, +117.2] | +19.1 | +78.5 |
| own-flat info, immobile | +40.7 [+34.1, +47.4] | +44.6 | +4.3 [−12.9, +21.9] | +8.1 | −3.9 |
| Local, all / running | +38.3 / +83.5 | −25.9 / −24.2 | +73.5 / +119.2 | +9.3 / +11.5 | +64.2 / +107.7 |
| 95% coverage, running | −0.021 | −0.025 | +0.002 | −0.001 | +0.003 |
| median MAP error, running (cm) | −0.09 | +0.33 | −0.39 | +0.02 | −0.41 |
| P(non-local), running | +0.011 | +0.038 | −0.021 | +0.006 | −0.027 |
| ripple-proxy P(non-local) | −0.002 | +0.030 | −0.022 | +0.010 | −0.032 |
| non-local events (pca16: 540) | 535; keeps 519 / 540 = 96% [94, 98] | | 497; keeps 476 / 540 = 88% [85, 91] | | 516; keeps 482 / 540 = 89% [87, 92] |
| fit time | 3825 s, ×1.33 | | 2928 s, ×1.02 | | 3046 s, ×1.06 |
| peak GPU memory | 2.85 vs 2.69 GB | | 2.69 GB | | 2.69 GB |

- **Reference for "events kept".** Any model change moves events. pca16 at K = 128 keeps only 502 / 540 = 93% [90, 95] of the K = 64 pca16 events, and pca16 at K = 64 keeps 94% of the K = 128 events.
  - Appended keeps 96%, at or above that churn level.
  - The replaced and all-states projections keep 88–89%, about 4–5 points below it.

**Per-spike Local evidence at the tracked position, difference from pca16 (nats per held-out second, all states; K = 64)**

| amplitude (µV) | appended | all states | replaced SIR16 (earlier) |
|---|---|---|---|
| 60–80 | +17.2 | +30.7 | +29.0 |
| 80–100 | +8.4 | +14.1 | +14.1 |
| 100–150 | +8.2 | +17.4 | +15.7 |
| 150–250 | +2.7 | +8.3 | +5.9 |
| > 250 | +1.0 | +3.0 | +2.5 |
| total | +37.6 | +73.5 | +67.2 |

The identity part of Local rises from 196.6 to 234.5 (appended) and 267.1 (all states); the multi-unit part is unchanged (63–66).

### Phase 2: appended at K = 128 (the only variant that qualified)

| | appended − pca16, K = 128 | appended − SIR16 (replaced), K = 128 |
|---|---|---|
| common events, full | +1.1 [−1.1, +3.0] / +1.1 [−0.7, +2.7] | +1.8 [−0.8, +4.4] / +1.1 [−1.0, +3.2] |
| identity while running | +4.6 [+0.7, +7.9] / +3.8 [+1.0, +6.3] | −4.3 [−7.8, −1.2] / −4.5 [−7.5, −1.8] |
| count | +0.0 [−0.4, +0.5] / +0.1 [−0.3, +0.5] | +4.0 [+3.1, +5.0] / +3.8 [+2.9, +4.8] |
| full, running / still (probe) | +4.0 [−0.1, +7.4] / −0.7 | −0.9 / +3.5 [+0.6, +6.4] |
| own-flat info, all / running / immobile | +73.1 [+62.3, +83.6] / +114.0 / +48.6 | +67.1 / +70.7 / +64.9 |
| Local, all / running | +38.6 / +82.2 | −28.1 / −1.0 |
| 95% coverage, running / MAP error | −0.018 / −0.10 cm | −0.036 / +0.24 cm |
| P(non-local), running / ripple proxy | +0.012 / −0.005 | +0.052 / +0.036 |
| non-local events (pca16: 525) | 548; keeps 490 / 525 = 93% [91, 95] | |
| fit time | 1847 s against 2285 s (×0.81) | |
| peak GPU memory | 6.69 against 5.30 GB | |

- Per-spike Local evidence against pca16, K = 128: +19.7 / +7.7 / +7.3 / +3.3 / +0.6 nats/s for 60–80 / 80–100 / 100–150 / 150–250 / > 250 µV (total +38.7). All of it is identity (225.5 → 264.6); the multi-unit part is unchanged.
- **Verdict.** At matched K the appended variant ties pca16 on the full score at both K. It is consistently, though modestly, positive (+1.1 to +1.5), with the interval excluding zero only under the mark-GLM judge at K = 64.
- On the stated criteria it is not a win. It is the only variant that adds identity without losing count or events.

### Plain statements

**Dimension confound (appended, 32 against 16 dimensions).**
- The appended model's large own-flat gain (+66.5, +40.7 even while immobile) fits the earlier pattern that more mark dimensions raise own-flat information: 64 clip PCs raised own-flat but not common events. So own-flat is not evidence for the supervised directions here.
- On the common-events score, the appended gain is small: identity +3.8, full +1.4. At 100 µV, 32 wide PCs gave identity +0.5 and full +0.9 over pca16 (checks2 `runs_panel_std__thr100_pcawide32_probe_l10_f0`). That suggests extra unsupervised dimensions alone add little to identity.
- But that comparison is at the other threshold, so dimension alone cannot be excluded at 60 µV.
- The control that would settle it (not run) is unsupervised pca32 at 60 µV: the first 32 whitened PCs, K = 64, fold 0, same harness. If pca32 matches the appended identity gain, the gain is dimension. If it does not, the supervised residual directions carry it.

**Do the count loss and the non-local-event loss move together? On these three variants, yes.**
- Both appear when the 16 supervised directions replace pca16, whether fitted on running spikes (count −3.7, events 89%) or on all states (−4.1, 88%).
- Both disappear when pca16 is kept and the supervised directions are appended (count −0.0, events 96%, ripple P(NL) unchanged).
- That is consistent with one effect: losing pca16's high-variance directions costs count / shared-gain content and non-local calls.
- Two of the three points are near-identical constructions, so this is weak evidence, not a dissociation test.
- Fitting on all states changed nothing relative to the running-only fit (all differences within ±1 nats/s except own-flat +12).

### Unknown

- One fold only.
- The pca32-at-60 µV dimension control was not run.
- Why replacing pca16 lowers the count part, when the spike counts are the same and only the marks change, was not tested.
