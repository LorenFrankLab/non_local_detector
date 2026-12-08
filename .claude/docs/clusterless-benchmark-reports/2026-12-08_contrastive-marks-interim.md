# Contrastive (InfoNCE) spike embeddings as marks: pre-reboot report (2026-12-08, 08:00 PST)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/contrastive_marks/` (breeze). Resume instructions: `STATUS.md`.
Rule: `RULE_prestated.txt` (rule 05:35 PST; addendum 1 = arm choice by model-free checks; addendum 2 = Euclidean arm;
all before any contrastive decoder score existed).

## Answer so far

- **The first encoder (v1) loses to pca16 on RS58 fold 0 on both deciding scores.** Identity while running
  −9.4 [−13.8, −5.3] nats/s; gain-adjusted full −7.2 [−10.2, −4.5]. It also changes non-local content more than refit
  churn does: it keeps 3.1 points fewer of pca16's non-local events [−6.4, −0.2], and 9.7 points fewer of the jointly
  non-local MAPs fall within 10 cm [−11.2, −8.5]. It fails the gate on every criterion. Measured; one fold.
- **The arm the rule picked (`meas`) has not been fitted.** Per the coordinator, no GPU stage of the runner was
  launched before the reboot. The runner fits it first after the reboot.
- **The model-free checks predict `meas` will also lose, by less than v1.** This is inference. Its cross-fitted Pillai
  is 0.979 of pca16's (median over 11 shanks; 0.863 summed), against 0.961 for v1. Its noise-relative spread is
  5.4 nats/spike below pca16, against 5.9 for v1.
- **On simulated spikes the embeddings beat whitened PCA by a wide margin. On real spikes they do not.** The simulation
  uses the same nuisance model as the augmentations, so the comparison is partly circular.

## What was built

**Mark.** m = [g(w(x)), c], with 16 columns.
- x is a spike's whole-shank clip: 28 samples × C contacts, in µV. It is the same clip pca16 is built from.
- c is a continuous centre depth in µm. A soft argmax of contact energies (energy⁴ weights, samples 8–20) gives c₀. c is
  then the energy-weighted depth within a 60 µm Gaussian of c₀. It has no hard argmax, so it is continuous in x.
- w(x) is the clip linearly interpolated across contacts onto c + (−260…260 µm, 13 µm steps): 28 × 41 values,
  divided by 50 µV. It is the same in µm for 26 and 40 µm pitch shanks and for other probes.
- g is an MLP 1148 → 512 → 256 → 15 with GELU.

**Training.**
- SimCLR NT-Xent at temperature 0.1, through a projection head 15 → 128 → 64. Arm oursE instead puts the loss on the
  marks themselves.
- Each batch is 1024 spikes of one shank, so the negatives are other spikes on the same shank.
- Adam with lr 1e-3, cosine decay and weight decay 1e-4; 40,000 steps.
- The pool is 40,000 spikes per shank drawn from all training-fold detections (fold ≠ 0, all speeds).
- No position or sorter labels are used. About 3–8 min per encoder on one A100.

**Marks for the decoder.**
- The encoder is applied to every spike.
- Columns are centred and scaled to unit SD on the fold's training spikes, as pca16 is.
- The mark noise covariance is cov(f(x + n) − f(x)) over 20,000 training spikes, with n a random spike-free
  noise-bank window (measured noise).
- With Gaussian n ~ N(0, cov_st) instead, the matrix differs by 4–22% (Frobenius).

**Where things are.**
- Code: `scripts/cle.py` and `scripts/v2/cle.py` (encoder and augmentations), `train.py`, `embed.py`, `checks.py`,
  `build_rs45.py`, `xe_cle.py`, `choose_arm.py`, `results_draft.py`, `score/` (copies of projection_replication's
  scoring with output paths changed, plus `compare_cle.py`).
- Encoders: `out/enc_rs58_f0_<arm>.{npz,json}` (v1 = `enc_rs58_f0_d16`).
- Features: `features/rs58_06_r3/thr60_cle<arm>_f0.npz` (v1 = `thr60_cleb_f0.npz`).

## CEED, and how much each difference matters

See the table in "How this differs from CEED" below. Each difference was an arm. All arms are d = 16, use the same
encoder and input, and train on RS58 fold-0 training spikes. They were scored on RS58 fold-0 held-out spikes only,
model-free.

| arm | median Pillai / pca16 | summed Pillai / pca16 | median unit 5-NN (pca16 0.929) | noise-relative spread, median vs pca16 (nats/spike) | simulated templates 5-NN, s3 / s5 (pca16 0.871 / 0.608) |
|---|---|---|---|---|---|
| ceed (CEED defaults, Kronecker noise) | 0.938 | 0.782 | 0.906 | −6.4 | 0.956 / 0.937 |
| ceedfull (+ full space-time noise) | 0.956 | 0.794 | 0.907 | −6.4 | 0.953 / 0.941 |
| meas (+ measured gain CV 0.21 and jitter 15 µs, noise always) | **0.979** | **0.863** | **0.929** | **−5.4** | **0.983** / 0.961 |
| measemp (+ measured collision rate and lags) | 0.934 | 0.812 | 0.924 | −5.5 | 0.976 / 0.952 |
| ours (+ 5% contact dropout, continuous ±½-pitch depth shift) | 0.801 | 0.727 | 0.918 | −6.6 | 0.972 / 0.966 |
| oursE (ours with the loss on the marks, Euclidean) | 0.624 | 0.633 | 0.907 | −7.5 | 0.974 / 0.940 |
| v1 (first encoder; no gain augmentation) | 0.961 | 0.792 | 0.925 | −5.9 | 0.978 / 0.963 |

Measured, one fold, RS58:
- **Full vs Kronecker noise:** small. Pillai +0.02, other measures equal.
- **Measured gain and jitter, applied every time:** the largest gain. Pillai +0.02 median and +0.07 summed; unit 5-NN
  +0.02; spread +1.0 nat. It is the only arm that ties pca16 on unit 5-NN.
- **Measured collision rate and lags:** slightly worse than CEED-style uniform collisions. Pillai −0.05, spread −0.1.
  The measured overlap rate is 16–24% on RS58 shanks. Lags peak at ±5–7 samples, with a dead zone at 0–2.
- **Contact dropout plus continuous depth shift:** clearly worse (Pillai −0.13). The invariance it buys removes
  position information.
- **Euclidean loss on the marks:** worst on every real-data measure.
- **All detected spikes vs CEED's unit-curated training sets:** not tested. Curation needs a sorter in the loop.
- Window width and collision presence were also ablated on v1. A ±520 µm window did not help (summed Pillai ratio 0.79,
  same as v1). Removing collisions changed Pillai on single shanks by −0.01 to +0.01. Files: `out/pillai_rs58_f0_abl.json`.

**Arm choice (mechanical, addendum 1).** Highest median Pillai ratio, which is `meas` (`out/arm_choice.md`).

## Checks

**Simulated clips** (`out/sim_rs58_f0_arms.json`). Sorted-reference templates with default_pass and peak ≥ 60 µV, ×
gain (1 + 0.06 N), with sub-sample jitter, plus Gaussian noise from the measured cov_st; 300 spikes per template;
shanks 0/3/5/7. Held-out template accuracy, each mark set whitened by its own noise covariance:
- 5-NN: pca16 0.904 / 0.871 / 0.608 / 0.793; meas 0.918 / 0.983 / 0.961 / 0.924; every arm ≥ pca16 on shanks 3, 5
  and 7.
- The pca16 projection was recomputed from the training clips. It matches the stored pca16 to ≤ 8.5e-6.
- The brief's simulated check passes.

**Real clips, model-free** (`out/pillai_rs58_f0_arms.json`, `out/units_rs58_f0_arms.json`,
`out/capacity_rs58_f0_arms.json`).
- **Cross-fitted Pillai vs position** (clip_information's definition, 8 cm cells, running spikes, 19 shift nulls). meas
  − pca16 by shank:
  - below the shift null on s0 (−0.040), s1 (−0.106), s5 (−0.014) and s6 (−0.018);
  - above it on s4 (+0.010), s9 (+0.019) and s10 (+0.007);
  - inside it on the rest.
  - The big losses are the two shanks with the most position signal.
- **Sorted units as reference labels**, held-out 5-NN: meas ties pca16 at the median. It is lower on s0 (0.857 vs
  0.909) and s6 (0.883 vs 0.944). The sorter itself works on PCA-like features, which favours pca16.
- **Noise-relative spread** (sum of ½ log of the generalized eigenvalues of (mark covariance, mark noise covariance)).
  Every contrastive arm is 5.4–7.5 nats/spike below pca16, on every shank (pca16 median 17.2). The embeddings put
  measured noise at a larger fraction of their spread than whitened PCA does. This is the clearest model-free
  predictor of v1's decoder loss.

**Reproduction.**
- My scoring copies give pca16 fold-0 values equal to projection_replication's: identity running 34.7, gain-adjusted
  full 101.1, own-flat 727.7, churn +2.7 / +3.3.
- The count-split c matches the FT count part to 6e-8.
- The fit's sum check closes (diff −0.04 nats).

## Decoder result: v1, RS58 fold 0, probe_l10, K=64 (`out/tables_cleb16_k64_gate.md`)

| measure (v1 − pca16, nats/s, 95% block bootstrap) | value | v1 / pca16 |
|---|---|---|
| identity while running | −9.4 [−13.8, −5.3] | 25.3 / 34.7 |
| gain-adjusted full, all | −7.2 [−10.2, −4.5] | 93.8 / 101.1 |
| raw full, all | −9.0 [−12.2, −6.1] | 124.8 / 133.9 |
| count part, all | −2.1 [−3.2, −1.1] | 64.2 / 66.3 |
| identity while still | −6.2 [−10.3, −2.8] | |
| own-flat info (reported, does not decide) | −72.1 [−82.6, −61.4] | 655.6 / 727.7 |
| events kept, v1 minus churn (pp) | −3.1 [−6.4, −0.2] | 89.8% vs churn 93.0% |
| non-local MAPs within 10 cm, v1 minus churn (pp) | −9.7 [−11.2, −8.5] | 71.6% vs churn 81.3% |
| P(non-local) running, v1 − pca16 (pp) | −1.7 [−3.4, −0.3] | churn +0.5 |

- Coverage (95%, running) is 0.613 vs 0.594, and median MAP error 6.3 vs 5.9 cm.
- The fit took 6281 s against 2873 s for pca16, because my CPU checks shared its 4 cores.
- **Verdict for v1 (descriptive extra under addendum 1):** the gate fails on all four criteria. The result is parked.

## Not yet run (the runner does it after the reboot)

1. Gate fit for `meas` on RS58 fold 0, then its scoring.
2. If it passes: RS58 folds 2/4 and SFA03 folds 0/2/4 with the RS58 encoder unchanged.
3. Always: RS45 cross-epoch for pca16 and `meas` (12 small fits).
4. `out/RESULTS_DRAFT.md`, with the verdict computed by script.

## Caveats

- **One fold, one session** for every decoder number so far.
- **Deviation in criterion C.** It names held-out information, which has no per-block value under cross_epoch's
  protocol. `xe_cle.py` therefore decides C on the block-paired Local and identity-while-running losses, and reports
  information only as totals. This changes the pre-stated rule; I am flagging it rather than hiding it.
- **RS45 noise.** RS45 features use epoch 6's measured cov_st for both epochs, because epoch 8 has no space-time noise
  estimate. RS45 mark noise for the contrastive marks is Gaussian-propagated, since epoch 8 has no noise bank.
- **The simulation is partly circular.** Its nuisances are the augmentations' nuisances.
- **Unit 5-NN uses sorter labels.** Reference only, and biased toward PCA-like features.

## Process notes

- **Shared scratchpad collision.** The session scratchpad is shared by parallel agents. My `STATUS.md` draft there was
  overwritten by the c3po_marks agent. My `Write` of `run_all.sh` there overwrote a file of theirs that existed at the
  time; they have since rewritten it.
  - My server copies are verified to be mine (they reference contrastive_marks paths and ran as expected).
  - Generic names I used there (cle.py, train.py, embed.py, checks.py, lib.sh, fit.sh, build_rs45.py) may collide with
    other agents' files. Nothing should be copied from the scratchpad root into any agent's folder without checking.
  - My later files are in `scratchpad/contrastive_marks/`.
- **A waiting script was edited.** I ran `sed -i` on `scripts/job_checks_all.sh` while it sat in its wait loop.
  `sed -i` replaces the file, so the running bash kept the old copy and only the added line did not run. I ran that
  line by hand.
- **GPU.** I held GPU 9 (one lock) from 05:20 to 07:26 PST, and it is released. The smoke test claimed and released
  GPU 9 for 62 s. Every process ran on cores 44–47 at nice 19 / ionice idle.

## What next (inference)

If `meas` also fails, the model-free numbers point to one cause. Unit-discriminative contrastive training compresses
the real spike spread relative to measured noise. The probe mixture, which works in noise-whitened coordinates, then
resolves less. Two options stay inside the user's principles:
- train the encoder to preserve noise-whitened distances (an isometry term to whitened PCA plus the contrastive term);
- use contrastive learning only to choose a linear projection of the whitened clip, so the mark noise stays exactly
  V′ cov_st V.

Both are untested.

## How this differs from CEED

Reference: github.com/ankitvishnu23/CEED at 6fe6f63, cloned to `ceed_ref/`.

**CEED as published.** Code read: `data_aug/contrastive_learning_dataset.py`, `data_aug/wf_data_augs.py`,
`ceed/main.py`, `ceed/models/model_simclr.py`. Paper: Vishnubhotla et al., NeurIPS 2023.
- Loss: SimCLR NT-Xent on a 2-layer projector after the encoder.
- Encoder: MLP [768, 512, 256] with ReLU, or the SCAM transformer. Default output dimension 5; batch 128; 800 epochs.
- Input: max-channel-centred waveforms of 121 samples, on a channel subset around the max channel.
- Training spikes: normally curated from Kilosort units, about 400 units with 200 or 1200 spikes per unit, balanced. A
  `detected_spikes` mode exists.
- Default augmentations, with probabilities from `get_wf_pipeline_transform`:
  - Collide, p = 0.4: another training spike, scale U(0.2, 1), shift ±5–60 samples.
  - Crop, p = 0.4: max-channel shift.
  - AmpJitter, p = 0.5: U(0.9, 1.1).
  - Temporal Jitter, p = 0.7: 8× upsampling, shift up to ±2 samples.
  - SmartNoise, p = 0.6, scale 1: Kronecker (spatial × temporal) noise covariance.
  - `ElectrodeDropout` exists but is not in the default pipeline.

**This work, all arms.**
- Loss: SimCLR NT-Xent at temperature 0.1 on a 2-layer projector (15 → 128 → 64); oursE excepted.
- Encoder: MLP 1148 → 512 → 256 → 15 with GELU. The spike's continuous centre depth (µm) is the 16th mark column.
- Batch: 1024 spikes from one shank; negatives are other spikes on that shank.
- Optimiser: Adam 1e-3, cosine decay, 40,000 steps.
- Input: the whole-shank 28-sample clip, linearly interpolated across contacts onto a ±260 µm grid (13 µm steps)
  around a continuous energy-weighted centre, in µV / 50.

**Each difference is one arm.** All are d = 16 with the same encoder and input, trained on RS58 fold-0 training
spikes.

| arm | training spikes | noise | gain | time jitter | collisions | dropout | depth shift |
|---|---|---|---|---|---|---|---|
| ceed | all detected, uncurated | Kronecker of measured cov_st, p 0.6 | U(0.9, 1.1), p 0.5 | U(−2, 2) samples, p 0.7 | p 0.4, scale U(0.2, 1), lag ±5–14 | none | ±1 contact, p 0.4 |
| ceedfull | as ceed | full measured space-time cov_st, p 0.6 | as ceed | as ceed | as ceed | none | as ceed |
| meas | as ceed | full cov_st, always | log-normal CV 0.21, always | N(0, 15 µs = 0.45 samples), always | as ceed | none | as ceed |
| measemp | as ceed | as meas | as meas | as meas | measured per shank (note 1) | none | as ceed |
| ours | as ceed | as meas | as meas | as meas | as measemp | 5% per contact | continuous U(±pitch/2) |
| oursE | as ours | as ours | as ours | as ours | as ours | as ours | as ours |
| v1 (first encoder) | as ceed | full cov_st, always | none | U(−1, 1) samples | p 0.3, scale U(0.2, 1), lag ±0–14 | 5% | U(±pitch/2) |

1. measemp collisions use each shank's measured share of detections with a neighbour within ±14 samples (0.16–0.24 on
   RS58) and the measured lag histogram; the partner spike is added unscaled.
2. oursE differs from ours only in the loss. InfoNCE is applied to the marks themselves with similarity
   −‖zᵢ − zⱼ‖²/2, with no projector and no normalisation.

**Not reproduced.**
- CEED's unit-curated training sets: they need a sorter in the loop, which the user excluded. Every arm trains on all
  detected spikes.
- CEED's 121-sample window and 5-dimensional output: our clips are 28 samples, and the marks replace pca16, so d = 16.
