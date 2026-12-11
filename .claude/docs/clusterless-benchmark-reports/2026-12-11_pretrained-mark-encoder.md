# Pretrained geometry-aware mark encoder vs session-fitted pca16 (Track E), 2026-12-11

## Answer

**FAIL at stage 1, against the pre-stated rule** (`learned/encoder/RULE.md`, frozen 06:54 PST before training).
On RS58 and SFA03 CA1, encoder marks in the probe mixture were **worse than pca16** on both deciding scores. Every
counted judge agreed: probe mixture, 6 cm KDE, curated-unit GLM and curated-unit KDE. Each arm had 3 seeds, and
all differences are beyond seed spread.

The encoder also **fails the content gate**:
- Total supported non-local seconds were worse on both sessions, under all 4 judges.
- Near-immobile supported seconds were worse on SFA03 (4/4 judges) and on RS58 (3/4 judges).

The stop rule (RULE §6) applied, so stage 2 was not launched:
- no development sessions beyond RS58 and SFA03;
- no unseen-session decodes;
- no cortex decodes;
- no stress decodes.

Where the encoder did well:
- On its own training-style objective, it beat pca16 by a wide margin on held-out validation windows and on 2
  sessions it never saw. That objective is cross-shank prediction of which window a spike came from, scored with
  frozen marks.
- It carried more noise-relative capacity than pca16.

That gain did not transfer to decoding. The masked cross-shank objective does not predict decoder value at
these settings. On cortex, it rewards structure that carries no position information (below).

| deciding score (encoder − pca16, nats/s, mean of 3 seeds each) | probe judge | 6 cm KDE judge | curated GLM | curated KDE | label |
|---|---|---|---|---|---|
| RS58 identity while running | −11.9 [−14.2, −9.5] | −10.1 [−12.5, −7.6] | −9.6 [−13.3, −5.8] | −14.7 [−17.9, −11.7] | **worse** |
| RS58 rate-adjusted all | −9.9 [−11.8, −8.1] | −7.6 [−9.6, −5.6] | −12.2 [−19.0, −6.1] | −12.2 [−15.7, −8.9] | **worse** |
| SFA03 CA1 identity while running | −19.1 [−22.2, −16.2] | −17.6 [−22.1, −13.2] | −23.3 [−26.5, −20.3] | −22.3 [−26.1, −18.7] | **worse** |
| SFA03 CA1 rate-adjusted all | −12.6 [−14.4, −11.0] | −14.1 [−16.3, −11.9] | −16.5 [−18.3, −14.7] | −18.8 [−20.8, −16.7] | **worse** |

- Intervals combine the 10 s block bootstrap with each arm's own seed variance (σ²_A/3 + σ²_B/3).
- Seed spreads are 0.6–6 nats/s.
- The immobile and running windows of both scores are worse too, under every judge.
- Baseline levels against the Local oracle, identity while running, probe judge:
  - RS58: 33.8 (pca16) vs 21.9 (encoder);
  - SFA03: 8.9 vs −10.2.

## Development sessions vs unseen sessions

- **Decoder level:** only the stage-1 development sessions were scored (RS58, SFA03 CA1). Both fail as above.
  SC137, Jacob, IM-1947, BraveLu and James PFC were not decoded (stop rule).
- **Objective level (RULE §7, frozen marks, freshly trained predictors):**
  - **Hippocampal pool validation windows**, 14 sessions: the mark-over-count cross-shank gain averaged
    +0.077 nats per held-out-group spike for the chosen encoder, against +0.011 for pca16.
    - Every session's interval excludes 0 for the encoder.
    - RS58: +0.033 vs +0.001. SFA03: +0.113 vs +0.005. RS64: +0.226 vs +0.052.
  - **Unseen sessions**, never in pretraining:
    - IM-1947: +0.112 [+0.097, +0.127] vs pca16 +0.014.
    - BraveLu: +0.032 [+0.026, +0.039] vs +0.010.
    - The objective-level advantage transfers to new animals and probes. The decoding consequence was not tested
      there.

## Population-rate control

Each mark set gets two predictors trained on the same windows: a mark-context predictor and a count-only control
(which group-A streams fired, and how often). The gain is the control's NCE minus the mark predictor's.

| marks | hippocampal pool (14) | unseen (2) | cortex pool (5, reported separately) |
|---|---|---|---|
| chosen encoder (λ_mask = 3) | +0.077 | +0.072 | +0.165 |
| ablation (λ_mask = 0, same training otherwise) | +0.025 | +0.030 | +0.055 |
| pca16 | +0.011 | +0.012 | +0.011 |

Credit to the masked objective (RULE §7):
- (a) Met. The encoder's gain is > 0 with intervals excluding 0 on validation and unseen windows. The only
  exceptions are a few window classes: running windows on CH105 and RN2.
- (b) Met. The gain is about 3× the ablation's.
- (c) Not run. That is the decoder ablation; stage 1 failed first.

So the credit is objective-level only. The decoder result shows that this credit does not buy decoding
information.

**Cortex warning.** On cortex, the masked gain is largest (James PFC +0.29) while the position information of
the same marks is ≈ 0 (James −0.09 nats per running spike). The masked objective therefore rewards cross-shank
structure that is not spatial. A plausible source is shared or common-mode waveform features; the artifact
intervals were excluded from the windows, but this was not separated further. It is the likely reason the
objective and the decoder disagree.

## Replay content

Content is supported seconds of non-local events (P(NL) > 0.8 for ≥ 40 ms whose judge evidence is > 0), summed
over folds 0/2/4 and both split directions.

| class | RS58 pca16 → encoder (probe judge) | label (4 judges) | SFA03 pca16 → encoder | label |
|---|---|---|---|---|
| total | 415 → 360 s | **worse** (− − − −) | 349 → 301 s | **worse** (− − − −) |
| near, running | | worse | | worse |
| near, immobile | | judge-dependent (− − − 0) | | **worse** (− − − −) |
| remote (≥ 20 cm), all | 99 → 114 s | judge-dependent (+ 0 + +) | 140 → 143 s | not distinguishable |

- **Retention of the baseline's seed-0 supported rows:** the encoder keeps 0.63–0.77 (RS58) and 0.59–0.65
  (SFA03), per judge. A baseline seed refit keeps 0.83–0.90. The loss of content is far beyond seed-refit churn.
- The encoder finds slightly more remote content on RS58 under 3 of 4 judges. That is not enough to offset the
  near-event loss. No label on remote content is "worse".

## Stress tests

**Not run.**
- Stage 1 failed. RULE §8 covers the chosen encoder, and there is no decoder worth stressing.
- What is ready:
  - Track S's `sdec.py` only accepts `stem:` fits with pca16 or amp features; its `pkl:` route is "planned".
  - I wrote a Track E copy, `learned/encoder/stress/sdec_enc.py`. It adds encoder marks through
    `scripts/encmarks.py`, a marks function with the INTERFACE.md signature, and leaves Track S's folder untouched.
  - The copy has not been executed.
  - Dead-contact marginalisation (`dead_marg`) has no encoder implementation.

## What was built and checked

### Encoder
- One set of weights serves every probe layout and the tetrodes. Inputs:
  - the 16 contacts nearest a soft amplitude centre, each with its waveform (µV), measured noise SD, and Fourier
    features of µm coordinates relative to the centre;
  - 3 attention layers.
- Output: 15 shift-invariant dimensions plus 1 drift-equivariant along-shank centre (µm/100).
- Pretrained on 19 pool sessions (hippocampus and cortex), folds 1/3 only, 8.8 M spikes.
- Confirmation sessions were never read. IM-1947 and BraveLu were held out entirely.

### Physics augmentations
Validated on real clips from 6 sessions (`out/aug_validation.json`, `figs/aug_*.png`):

| augmentation | evidence |
|---|---|
| noise bank | SD 0.96–1.00 of measured |
| amplitude U(0.85, 1) | burst-pair amplitude ratio (same stream, 1.5–10 ms) medians 0.80–0.98 vs 20–45 ms controls 0.81–0.98. Same-stream pairs are not same-unit, so the measured decrement is diluted. |
| overlap at measured lags | synthetic secondary-trough statistic 0.90–1.20 vs real-with-neighbour 0.98–1.03 vs isolated 0.33–0.64 |
| drift interpolation | leave-one-out midpoint error 1.0–2.2 noise SD at 2× pitch (an upper bound). Soft-centre equivariance holds on dense probes (RS58 slope 0.8–1.1) but not on sparse layouts (IM-1478 0.03, Lily 1.9). |
| sub-sample jitter | 93–100% of real sub-sample offsets within ±0.5 sample |
| dropout 5% | database bad-channel fraction 0–8%, but 35% on IM-1478 |

### Noise model
- Measured bank noise is propagated through the encoder, which is nonlinear, per stream and fold.
- The Gaussian (cov_st) and bank propagations agree to 2–3% (Frobenius).
- The noise is not homogeneous in mark space:
  - within amplitude octiles, total power matches the global value (trace ratio 0.82–1.19);
  - but the local covariance is 3–6 nats smaller in ½ log det (lower rank, rotated) in the lower 7 octiles, and
    2–3 nats larger in the top octile.
- So the single per-stream noise covariance that the probe mixture uses overstates local noise volume for most
  spikes. That is one candidate reason a high-capacity encoder still decodes worse.

### Fits
- The encoder fits early-stopped after 5–8 EM iterations.
- Their own held-out information against the flat model was lower than pca16's. Examples:
  - RS58 fold 0: 518–592 vs 728 nats/s;
  - SFA03 fold 0: 392–396 vs 412.
- On RS58 fold 4, the encoder fits have a strongly negative Local score: −3300 to −5900 nats/s, against +405 for
  pca16. Some held-out marks fall where the fitted mixture has almost no mass. This is consistent with
  fold-to-fold mark shift that pca16 tolerates better.

### Parity
- The Track E package snapshot is origin/main 3a5bf42f, about 4× faster per fit than the stored pr275 fits.
- It reproduced the stored seed-0 pca16 fit on RS58 fold 0 to ≤ 0.002 nats/s under all 4 judges; the gate
  tolerance was 0.5.
- The stored pr275 seeds 0/1/2 therefore served as the baseline.
- Decodes through the Track E copy of the FT library were bit-identical to the checks2 library.

## Deviations and things to know

1. **GPU contention rule.** Every GPU on both hosts carries idle 3×420 MiB notebook contexts from other users. I read
   STUDY.md's "skip GPUs where another user uses more than 500 MiB" per process, not as the GPU total.
2. **Rule file.** The `RULE.md` header timestamp was corrected seconds after the first freeze, before any training,
   and re-frozen. The current sha256 is in `RULE.sha256`.
3. **Training NaNs.** Two variants (the ablation and λ_mask = 3) hit non-finite losses.
   - Cause: the moment matrices of the capacity term ran as TF32 matmuls on A100. They lost PSD, the Cholesky
     returned NaN, and the run reproduced exactly with the saved batch and key.
   - Fix: full float32 precision for those matrices, plus two-pass centring.
   - Both variants were retrained, and λ_mask = 1 was retrained as V1b to check the fix. V1 and V1b selection scores
     agree to 3e-5, so the fix did not change results.
   - V4 (λ_pos = 3) kept the TF32 loss code. It finished without NaN, and the rule did not choose it.
4. **Training budget.** Training plus smoke plus debugging GPU time was 4.21 GPU-h, over my own pre-stated 4 GPU-h
   training budget (RULE §9) by 0.21. The overrun was the NaN debugging and the retrains.
5. **Choice of variant.**
   - Selection was by RULE §2. The pick was the variant with the highest masked gain among all 5 trained variants;
     all met the capacity constraint. That was λ_mask = 3.
   - pca16's capacity median over 219 pool streams: 12.0 nats. The chosen encoder: 14.3.
6. **Evaluation sessions.** The cross-animal study's confirmation animals (CH105, Caius, RS64, IM-1478, Lewis) were
   pretraining-only and were never evaluation sessions. SC137 uses sort groups 8–14, per the user's 2026-12-10
   region decision.
7. **Clip timing.** SC137 is sampled at 19,973 Hz. The encoder treats its 28-sample clips as if sampled at 30 kHz,
   so it sees time compressed by about 1.5×.
8. **pca16 in the probe evaluation.** pca16 marks came from the fold-0 feature file, whose PCA was fitted on folds
   1–4, which includes the validation windows. That is unsupervised and slightly favours pca16.
9. **Infrastructure.**
   - breeze rebooted at about 11:31 PST, after stage 1 had finished and been scored at 10:36. Nothing was lost.
   - No lock directories were left behind.
   - /cumulus was not yet mounted on breeze at hand-back; files were read from zephyr.

## Compute

- **Total:** 10.04 GPU-h of the 30 GPU-h budget, all in `learned/GPU_LEDGER.tsv` (54 Track E rows).
- **Breakdown:**
  - training, smoke and debugging: 4.21;
  - 18 encoder fits: 4.87;
  - parity fit, probe evaluations and embedding: 0.96.
- **Fit timings on the snapshot:**
  - encoder RS58: 345–1150 s per fit;
  - encoder SFA03: 1256–2195 s;
  - pca16 RS58, parity fit: 720 s;
  - decode: 355–590 s CPU per fit (both splits).

## Files (breeze / zephyr, `/cumulus/edeno/lowocc/benchmark/learned/encoder/`)

| what | path |
|---|---|
| rule | `RULE.md`, `RULE.sha256`, `RULE.frozen_at` |
| log, commands, timings | `AGENT_REPORT.md` |
| encoder code | `scripts/enc.py`, `scripts/data.py`, `scripts/train.py` |
| checkpoints | `out/enc_<variant>.{npz,json}` |
| selection | `out/probe_sel_*.json`, `out/selection.json` |
| unseen and cortex probes | `out/probe_unseen_*.json`, `out/probe_ctx_*.json` |
| augmentation validation | `out/aug_validation*.json`, `figs/` |
| encoder features and noise check | `features/<ds>/thr60_enc_f{0,2,4}.npz`, `enc_noisecheck.json` |
| fits | `runs/<ds>/thr60_enc16_s{0,1,2}_f{0,2,4}.*`, parity fit `runs/rs58_06_r3/thr60_pca16_snap_s0_f0.*` |
| decodes | `score_out/out/dec/` |
| scores | `score_out/stage1.{json,md}`, parity `score_out/p0.json` |
| stage-2 plumbing (built, not run) | `ft/`, `scripts/judge_fit_job.sh`, `scripts/judge_cpu.sh`, `score/v2judge.py --part probe` |
| stress plumbing (built, not run) | `stress/sdec_enc.py`, `scripts/encmarks.py` |
