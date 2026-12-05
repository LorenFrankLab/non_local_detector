# Dimension control for the appended supervised projection: unsupervised pca32

Subagent report section, copied 2026-12-05 from `priors/clip_information/AGENT_REPORT.md` on the server. Text is the agent's own.

---

## 2026-12-05 (evening): dimension control, unsupervised pca32 (probe_l10, RS58 fold 0, 60 µV, K = 64)

Files are in `decoder_test/`:
- features: `features/thr60_pcatop_f0.npz` / `.json` (from `scripts/make_pca32.py`);
- fit: `runs/rs58_06_r3/thr60_pcatop32_probe_l10_f0.*`;
- tables: `compare_pca32.md`.

### Answer

**Yes: appended − pca32 on identity while running is different from zero.** It is +8.1 [+5.5, +10.3] with the probe judge and +7.8 [+5.4, +9.8] with the mark-GLM judge.
- At 32 dimensions, unsupervised PCs 17–32 lower identity relative to pca16: −4.3 [−7.3, −1.0] (−4.3 [−6.8, −1.6] with the mark-GLM judge). They raise count by +1.7 [+1.2, +2.2].
- So the appended variant's identity gain comes from the supervised residual directions, not from having 32 dimensions.
- At matched dimension, appended also beats pca32 on the full common-events score: +2.8 [+0.9, +4.8] (probe judge) and +2.7 [+0.9, +4.4] (mark-GLM judge).

**Replaced 16-D projection, in one line:** its identity gain over pca16 (+9.2) is at equal dimension and cannot be a dimension effect. Against pca32 it is +13.4 [+10.5, +16.2], bought at a count cost of −5.4 [−6.3, −4.5], and its full score ties: +2.4 [−0.6, +5.1].

### Construction and checks

- **Columns 1–16** are the stored pca16 features, unchanged, as in the appended variant.
- **Columns 17–32** are whitened PCs 17–32 of the same training-fold basis (harness `pca_proj`, k = 32, unit training SD).
  - The recomputed PCs 1–16 match the stored features to ≤ 1.5e-5.
  - The 16 × 16 noise block matches the stored pca16 noise to ≤ 6e-9.
  - Noise is V32′ cov_st V32. The noise-bank cross-check agrees to 6–11%; condition number is ≤ 68.
- **Existing 32-PC family.** features2 already has a 32-PC family at this threshold (`features2/panel/rs58_06_r3/thr60_pcawide_f0.npz`) with the same construction. Its columns correlate 1.000 with mine at SD ratio 1.000, and differ only by a constant offset (different centring).
  - I used my own file so that columns 1–16 are bit-identical to the baselines' pca16.
- **Variance above noise per dimension:** median 0.98 → 0.65 over dims 1–32 (dims 17–32: 0.76 → 0.65, minimum 0.55).

### Results (paired 10 s block bootstrap 95%; probe judge / mark-GLM judge)

| | pca32 − pca16 | appended − pca32 | SIR16 (replaced) − pca32 |
|---|---|---|---|
| common events, full | −1.4 [−3.3, +0.5] / −1.2 [−2.9, +0.4] | +2.8 [+0.9, +4.8] / +2.7 [+0.9, +4.4] | +2.4 [−0.6, +5.1] / +2.4 [−0.1, +4.6] |
| identity while running | −4.3 [−7.3, −1.0] / −4.3 [−6.8, −1.6] | +8.1 [+5.5, +10.3] / +7.8 [+5.4, +9.8] | +13.4 [+10.5, +16.2] / +13.3 [+10.4, +15.9] |
| count | +1.7 [+1.2, +2.2] / +1.8 [+1.3, +2.3] | −1.8 [−2.2, −1.4] / −1.8 [−2.2, −1.4] | −5.4 [−6.3, −4.5] / −5.3 [−6.1, −4.4] |
| full, running / still (probe) | −2.1 / −1.0 | +6.2 [+3.4, +8.9] / +0.8 | +7.7 / −0.8 |
| own-flat info, all | +43.5 [+39.9, +47.2] | +23.0 [+12.6, +32.8] | −16.5 [−33.9, +0.2] |
| own-flat info, running | +48.8 | +60.7 | +29.7 |
| own-flat info, immobile | +40.4 | +0.3 | −44.3 |
| Local, all / running | −1.0 / +15.1 | +39.3 / +68.4 | +65.2 / +92.6 |
| 95% coverage, running | −0.015 | −0.006 | +0.018 |
| median MAP error, running (cm) | +0.17 | −0.26 | −0.58 |
| P(non-local), running | +0.023 | −0.012 | −0.050 |
| ripple-proxy P(non-local) | +0.014 | −0.016 | −0.046 |
| non-local events | 558 vs 540; pca32 keeps 517 / 540 of pca16's (96% [94, 97]) | appended keeps 515 / 558 of pca32's (92% [90, 95]) | SIR16 keeps 479 / 558 of pca32's |
| fit time | 97 vs 48 min (×2.02) | 64 vs 97 min | 51 vs 97 min |
| peak GPU memory | 2.85 vs 2.69 GB | same | 2.69 vs 2.85 GB |

- **pca32 against pca16, per-spike Local evidence:** −0.6 nats/s in total, with class changes of +3.2 / −0.4 / −3.8 / −0.1 / +0.4. Identity is 196.6 → 195.7.
- **Appended against pca32, per-spike Local evidence:** +38.2 in total, with class changes of +14.0 / +8.8 / +12.0 / +2.8 / +0.6. Identity is 195.7 → 234.5.
- **Fit time.** The pca32 fit took 97 min against 64 min for the appended fit with the same dimension and package. The GPU was otherwise idle (only my process, 58% utilization), so the cause was not established.

### Reading

**Measured**
- Adding 16 unsupervised whitened PCs to pca16 at 60 µV raises own-flat information (+43.5) but not the common-events score.
  - Identity falls (−4.3) and count rises (+1.7).
  - Local is flat, MAP error is slightly worse, and the decoder is slightly more non-local.
- Adding 16 supervised residual directions instead raises identity (+3.8 over pca16, +8.1 over pca32) with no count loss against pca16, and beats pca32 on the full score.

**Inference**
- The supervised residual directions carry identity / position information that unsupervised dimension does not.
- But against pca16 itself, the appended full score still ties: +1.4 [−0.2, +2.8], with only the mark-GLM judge's interval excluding zero. Part of the margin over pca32 is therefore pca32 being worse than pca16, not appended being better.
- The adoption decision (appended against pca16 at matched K) is unchanged: a consistent but small positive, not a win.

**Unknown**
- One fold only.
- Why extra unsupervised dimensions lower identity: plausibly mixture capacity spent on low-variance noise-like directions, but that was not tested.
