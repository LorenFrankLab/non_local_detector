# Raw waveform clip as the input to the retrained weighting

Subagent report section, copied 2026-12-05 from `mdn/AGENT_REPORT.md` on the server. Text is the agent's own.

---

## 2026-12-05: Raw waveform clip as the input to the retrained weighting (A1g form), RS58 thr60, fold 0

### Answer

1. **Stop rule not passed.** Neither clip network beats the pca16 retrained weighting on the fixed target (FT); both come out slightly worse. Paired against the pca16 A1g ensemble, FT full is:
   - layout-aware space-time network ensemble: −1.2 [−2.5, −0.0];
   - flat MLP on the whitened clip ensemble: −1.4 [−2.8, −0.1];
   - every single seed of both: −1.6 to −2.7, with intervals excluding zero.

   Against K=128 every clip arm is −2.3 to −3.7. I did not go to other thresholds or datasets.
2. **The clip does add information, but only on the model's own flat and at the tracked position.**
   - Own-flat info: the space-time ensemble reaches 843.4 against 760.1 for pca16 and 769.8 for K=128, with the gain in both running and immobile time. Running Local is 901 against 803.
   - Held-out per-spike conditional log r: 0.257 against 0.247 for pca16.
   - But it keeps fewer of the baseline's non-local events (520–531 of 564, against 536–541 for pca16) and has slightly lower coverage (0.585 against 0.589).
   - So this is the over-confidence pattern: the gain does not carry over to the other shanks' events.
3. **Most of the extra information is linear.** 64 noise-whitened principal components of the clip in a plain MLP give about the same own-flat gain (ensemble 835.8, seeds about 819) as the space-time network (843.4, seeds about 816). The space-time network matches or slightly beats it with an eighth of the parameters (12.4k against 99k per shank). The flat MLP on the full whitened clip does worse than 64 PCs (820.3 ensemble, about 797 per seed) and over-fits: inner-val gains do not reach held-out.

All numbers are nats per observed second unless stated.

### What was run

**Baseline: refit of the K=64 probe mixture without my inner-validation blocks.**
- Same snapshot (pr275), same pilot options (64 components, 100 EM iterations, l=10). The inner-validation blocks (every 5th 30 s block of the training span, 89,994 rows) were excluded from training.
- Script: `scripts/evaluate2_refit.py`, a copy of `pilot/evaluate2.py` plus `--exclude-inner-val`, run through the runner. 3,512 s on one A100.
- It is the starting point for every arm below, including the re-run pca16 A1g. **The baseline for this comparison is the refit.**

| fit | info vs frozen flat (pilot scoring) | Local | cov95 | running err (cm) | info vs ρ-flat (my path) | running Local | FT full |
|---|---|---|---|---|---|---|---|
| refit (clean) | 729.8 | 254.3 | 0.589 | 5.97 | 731.1 | 740.5 | 133.6 |
| pilot fit | 727.7 | 259.3 | 0.594 | 5.94 | 729.0 | 757.0 | 133.9 |

- The two fits score the same on FT: refit minus pilot is −0.3 [−2.1, 1.4]. The pilot fit still keeps only 509 of the refit's 564 events.
- **What clean early stopping changed:**
  - A0's inner-validation score drops from 0.2657 (in-sample) to 0.2275, which equals held-out (0.2281). The bias is gone.
  - For pca16 A1g, the chosen step moves from about 1600–2400 to about 2600–2800, and held-out conditional log r is about the same (0.2495 old, 0.2476 clean).
  - The decode-level gains are about the same:
    - Info gain over its own baseline: old ensemble +24.4 (753.4 vs 729.0); clean ensemble +29.0 (760.1 vs 731.1).
    - FT over its own baseline: old ensemble +2.9 [1.1, 4.7] vs the refit (+2.6 [1.4, 4.1] vs the pilot fit, as reported before); clean ensemble +2.7 [1.6, 3.9].
  - **So the earlier bias did not hide an A1g gain.**

**Arms.** All are the A1g form:
- logits = log ρ + log N(pca16 mark) + net(input), with the net's last layer zero at init, so every arm equals the refit probe mixture at the start (checked: every arm starts at the same inner-validation log r, 0.2275, as A0);
- rate maps fixed;
- 3 seeds plus the average-of-predictions ensemble;
- configuration chosen by inner validation;
- held-out data never used for training or selection.

| arm | network input | network | params per shank |
|---|---|---|---|
| pca16 | whitened pca16 mark (16) | MLP 256-256 | 86.6k |
| peak | pca16 + one-hot peak contact (31) + peak amplitude (µV) | MLP 256-256 | 94.8k |
| pc64 | 64 PCs of the noise-whitened clip (fit on the inner-fit spikes) | MLP 256-256 | 98.9k |
| clip-MLP | full clip (28 samples × 30–31 contacts, float16 as stored), noise-whitened with the space-time noise covariance `cov_st` (whitener of `extract/features.py`: eigenpairs with e > max(1e-3·max, 1), about 340 dims kept) | MLP 256-256 | 176k |
| clip-ST | raw clip divided by one global noise SD (11.5 µV); no per-spike or per-contact scaling | layout-aware net (below) | 12.4k |

**The layout-aware network (clip-ST):**
- Two 1-D convolutions over time (kernel 5, 8 channels, the second with stride 2), with weights shared across contacts, then a dense layer giving 16 features per contact.
- One geometry convolution along the shank. Its kernels are Gaussian bumps (SD 13 µm) at real depth offsets 0, ±26 and ±52 µm, computed from the cache's contact positions with true 2-D distances.
- Concatenation of each contact's absolute position (keeps depth information while sharing weights across depth).
- A 32-unit dense layer, then mean and max pooling over contacts, then 64 units, then K logits.
- No augmentation (no shifts, no amplitude scaling, no injected noise).

**Selection by inner validation** (seed 0, mean conditional log r on inner-validation spikes; A0 = 0.2275):
- MLP inputs, wd 1e-4 vs wd 1e-2 (both lr 3e-4): pca16 0.2438 vs **0.2439**; peak 0.2462 vs **0.2463**; pc64 0.2631 vs **0.2632**; clip-MLP 0.2567 vs **0.2568**. Weight decay 1e-2 was chosen everywhere, but the differences are ≤ 1e-4.
- clip-ST, lr 1e-3 vs 3e-4: **0.2649** vs 0.2608.

**Count term.** I used the empirical estimator for every arm: w_k = ρ_k + Σ_j ρ_j × (responsibility-weighted mean over inner-fit spikes of g_k − g_k^init), with position-free responsibilities. Mixture draws cannot supply clip inputs.

Validation on the pca16 arm, empirical vs the mixture-draw control variate:

| run | info | Local | running Local | FT full | per-component w (L1) |
|---|---|---|---|---|---|
| pilot-fit A1g seed 0 | 749.4 vs 748.7 | 284.8 vs 281.5 | +12 | 135.8 vs 136.2 | differs 2–4% |
| clean pca16 arms | — | Local-count part differs by 4.8–5.2 | — | — | — |

The count-term SE (split-half) is 0.0–0.4 nats/s for every run. All of these are small against the 1–3 nats/s FT and 60–110 nats/s info differences below, and every arm in this comparison uses the same estimator.

### Results

**Held-out fold.** Info is against the shared ρ-flat; dmLL is marginal LL minus the refit A0, per second.

| model | params | info | info run | info still | dmLL | Local | Local run | cov50 | cov95 | err (cm) | P(NL) run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 refit (baseline) | – | 731.1 | 1076.3 | 524.2 | 0 | 255.8 | 740.5 | 0.202 | 0.589 | 5.97 | 0.781 |
| A0 pilot fit | – | 729.0 | 1084.7 | 516.0 | +13.2 | 260.8 | 757.0 | 0.201 | 0.594 | 5.94 | 0.785 |
| K=128 (pilot fit) | – | 769.8 | 1154.8 | 539.2 | (own flat) | 284.1 | 817.1 | 0.201 | 0.586 | 5.79 | 0.789 |
| old pca16 A1g ensemble (pilot fit) | – | 753.4 | 1123.0 | 532.0 | – | 286.2 | 801.9 | 0.202 | 0.593 | 5.82 | 0.771 |
| pca16 seeds 0 / 1 / 2 | 86.6k | 753.9 / 754.2 / 754.8 | ≈1122 | ≈534 | +23 | 280–282 | 791–793 | 0.203 | 0.590 | 5.86–5.89 | 0.772 |
| pca16 ensemble | | 760.1 | 1132.9 | 536.8 | +29.0 | 287.1 | 803.1 | 0.204 | 0.589 | 5.84 | 0.773 |
| peak seeds | 94.8k | 757.5–758.7 | ≈1128 | ≈536 | +27 | 282–284 | 798–799 | 0.204 | 0.589 | 5.83–5.90 | 0.772 |
| peak ensemble | | 763.4 | 1138.3 | 538.9 | +32.4 | 288.8 | 808.8 | 0.204 | 0.589 | 5.80 | 0.773 |
| pc64 seeds | 98.9k | 818.9–819.2 | ≈1212 | ≈584 | +88 | 300–305 | 852–857 | 0.195–0.199 | 0.573–0.577 | 5.94–5.96 | 0.785 |
| pc64 ensemble | | 835.8 | 1241.0 | 593.1 | +104.7 | 321.3 | 886.4 | 0.198 | 0.575 | 5.87 | 0.783 |
| clip-MLP seeds | 176k | 797.3–798.0 | ≈1174 | ≈572 | +67 | 293–296 | 829–830 | 0.200 | 0.583–0.586 | 5.91–5.98 | 0.775 |
| clip-MLP ensemble | | 820.3 | 1212.4 | 585.5 | +89.3 | 321.7 | 873.0 | 0.203 | 0.584 | 5.87 | 0.770 |
| clip-ST seeds | 12.4k | 815.3–816.9 | ≈1198 | ≈588 | +85 | 308–314 | 846–854 | 0.200 | 0.579–0.587 | 5.99–6.02 | 0.779 |
| clip-ST ensemble | | **843.4** | 1243.0 | 604.0 | +112.3 | 343.3 | 900.9 | 0.201 | 0.585 | 5.93 | 0.777 |

**Non-local events and ripple proxy.** Method of infoflat.py; 581 ripple rows; events are P(NL) > 0.8 for at least 40 ms; "kept" counts the refit A0's 564 events overlapping an event of the model.

| model | P(NL) on ripple rows | events | baseline events kept |
|---|---|---|---|
| A0 refit | 0.836 | 564 | 564 |
| A0 pilot fit | 0.839 | 541 | 509 |
| K=128 | 0.837 | 526 | 500 |
| pca16 seeds / ensemble | 0.840–0.842 / 0.841 | 554–571 | 536–541 / 539 |
| peak | 0.835–0.842 / 0.838 | 557–571 | 533–536 |
| pc64 | 0.834–0.842 / 0.830 | 563–585 | 532–543 / 539 |
| clip-MLP | 0.823–0.834 / 0.828 | 545–564 | 522–532 / 528 |
| clip-ST | 0.827–0.842 / 0.834 | 559–582 | 520–529 / 531 |

**Fixed-target score.** Judge thr100 probe_l10; acausal; both directions summed; paired per-row differences with 95% 10 s block-bootstrap intervals.

| model | FT full | id. running | vs refit A0: full | vs K=128: full / id. running | vs pca16 A1g ensemble: full / id. running |
|---|---|---|---|---|---|
| A0 refit | 133.6 | 31.5 | 0 | −3.8 [−5.7, −1.8] / −5.9 [−8.6, −2.7] | −2.7 [−3.9, −1.6] / −4.2 [−5.8, −2.4] |
| K=128 | 137.3 | 37.5 | +3.8 [1.8, 5.7] | 0 | +1.1 [−0.6, 2.8] / +1.7 [−1.3, 4.8] |
| old pca16 A1g ensemble | 136.5 | 37.6 | +2.9 [1.1, 4.7] | −0.8 [−2.7, 1.1] / +0.1 | +0.2 [−1.3, 1.9] / +1.8 |
| pca16 seeds | 135.7–136.3 | 34.7–35.6 | +2.1 to +2.7 | −1.1 to −1.6 | −0.6 to −0.0 |
| **pca16 ensemble** | **136.3** | 35.8 | +2.7 [1.6, 3.9] | −1.1 [−2.8, 0.6] / −1.7 [−4.8, 1.3] | 0 |
| peak seeds | 136.4–136.7 | 36.9–37.3 | +2.8 to +3.1 | −0.7 to −1.0 | +0.1 to +0.4 / id. +1.2 to +1.5 (intervals exclude 0) |
| peak ensemble | 136.8 | 37.6 | +3.3 [2.1, 4.3] | −0.5 [−2.4, 1.2] / +0.2 | +0.5 [−0.2, 1.2] / **+1.9 [0.9, 2.8]** |
| pc64 seeds | 134.5–134.9 | 32.8–34.0 | +0.9 to +1.3 | −2.4 to −2.8 | −1.4 to −1.8 (intervals exclude 0) |
| pc64 ensemble | 135.3 | 34.3 | +1.7 [0.5, 3.0] | −2.0 [−3.8, −0.4] / −3.2 | −1.0 [−2.1, 0.2] / −1.5 [−3.8, 0.3] |
| clip-MLP seeds | 133.6–134.7 | 32.4–33.9 | +0.0 to +1.1 | −2.7 to −3.7 | −1.6 to −2.7 (intervals exclude 0) |
| clip-MLP ensemble | 134.9 | 34.8 | +1.3 [−0.3, 2.8] | −2.4 [−4.6, −0.5] / −2.6 | **−1.4 [−2.8, −0.1]** / −0.9 [−4.2, 1.5] |
| clip-ST seeds | 133.7–134.0 | 31.6–32.8 | +0.1 to +0.4 | −3.3 to −3.6 | −2.3 to −2.6 (intervals exclude 0); id. running −2.9 to −4.1 |
| clip-ST ensemble | 135.0 | 34.2 | +1.5 [0.1, 2.7] | −2.3 [−4.3, −0.5] / −3.3 [−5.9, −0.6] | **−1.2 [−2.5, −0.0]** / −1.6 [−4.0, 0.8] |

With the markglm judge the order is the same (full: pca16 ensemble 126.7, clip-ST ensemble 125.2, clip-MLP ensemble 125.3).

**Where on the amplitude axis.** Per-spike Local evidence change vs the refit A0, nats per held-out second; each cell is all spikes / running spikes.

| model | 60–80 µV | 80–100 | 100–150 | 150–250 | >250 | total |
|---|---|---|---|---|---|---|
| refit A0 level | 263.2 / 293.7 | 123.9 / 124.2 | 146.6 / 137.0 | 60.4 / 60.4 | 42.9 / 37.8 | 637.0 / 653.2 |
| K=128 | +2.3 / +2.2 | +2.4 / +3.5 | +1.6 / +3.6 | +1.5 / +1.8 | −0.4 / +0.7 | +7.5 / +11.8 |
| pca16 ensemble | +34.2 / +28.7 | +10.2 / +9.2 | +9.8 / +9.2 | +4.3 / +4.4 | +1.3 / +1.7 | +59.8 / +53.2 |
| peak ensemble | +36.7 / +29.8 | +10.8 / +10.1 | +10.0 / +9.8 | +5.0 / +4.8 | +0.9 / +1.6 | +63.5 / +56.2 |
| pc64 ensemble | +56.4 / +48.8 | +19.0 / +16.6 | +12.6 / +14.8 | +3.2 / +5.4 | +0.9 / +2.2 | +92.3 / +87.7 |
| clip-MLP ensemble | +51.3 / +44.0 | +17.6 / +15.4 | +12.1 / +13.6 | +4.3 / +5.5 | +1.3 / +1.9 | +86.6 / +80.4 |
| clip-ST ensemble | +63.2 / +49.5 | +20.8 / +15.9 | +17.8 / +14.6 | +6.9 / +6.3 | +3.1 / +2.6 | +111.9 / +89.0 |

**Measured**
- The clip arms' extra per-spike evidence over pca16 sits mostly on near-threshold spikes. For clip-ST ensemble minus pca16 ensemble: +29 at 60–80 µV, +11 at 80–100, +8 at 100–150, +3 at 150–250, +2 above 250.
- It is mostly running-time evidence: +36 of the +52 extra nats/s. Unlike the earlier free network (A2), the gain is not concentrated in immobile time.
- Even so, none of it raises the other shanks' predicted large-spike events.

### Training curves

Spike-weighted mean conditional log r; seed 0 shown; the other seeds are within 0.002.

| arm | inner-fit | inner-val | held-out at chosen step | best possible held-out | chosen step / stopped |
|---|---|---|---|---|---|
| pca16 | 0.282 → 0.315 | 0.2275 → 0.2439 | 0.2476 | 0.2489 | 2600 / 4200 |
| peak | 0.282 → 0.317 | 0.2275 → 0.2463 | 0.2485 | 0.2502 | 3400 / 5000 |
| pc64 | 0.282 → 0.354 | 0.2275 → 0.2632 | 0.2551 | 0.2580 | 2400 / 4000 |
| clip-MLP | 0.282 → 0.372 | 0.2275 → 0.2568 | 0.2482 | 0.2538 | 1200 / 2800 |
| clip-ST | 0.282 → 0.334 | 0.2275 → 0.2649 | 0.2577 | 0.2629 | 3200 / 4800 |

**Measured**
- clip-MLP shows the over-fitting failure: the largest train gain (+0.090), an inner-val gain (+0.029) that only partly reaches held-out (+0.020), and early stopping at step 1200.
- clip-ST has the smallest train-to-inner-val gap of the clip-derived arms, and the best held-out score.

### Inference
- Learned features of the full clip carry real information about position beyond the 16 PCs: held-out conditional log r rises from 0.247 to 0.257, and own-flat info by 80 nats/s.
- Most of it is linear (64 PCs get there too). The layout-aware network adds a little beyond 64 PCs with far fewer parameters.
- But on the user's criteria this is not an improvement. The extra information is what the shank's own spikes say about the tracked position. It sharpens decoding toward the tracked position (fewer non-local events kept, lower coverage) and makes the posterior worse at predicting the other shanks' large spikes. The pattern matches the over-confidence seen with K=128 and A2, in milder form.
- Peak contact plus amplitude (the peak arm) is the one control that ties or slightly beats pca16 on FT: identity while running +1.9 [0.9, 2.8], full +0.5 [−0.2, 1.2]. That is small and not tested on other folds.

### Cost
- GPU, this round: about 6.5 job-hours through the runner, at most 2 GPUs at once. Over the 5-hour budget because of slow clip input preparation (about 6 GB of float16 clips per pass) and clip-ST training (13–15 min per job).
  - Refit: 1.0 h.
  - Tuning: 10 jobs, about 1.1 h.
  - Finals: 20 jobs, about 3.6 h.
  - Validation decodes: about 0.4 h.
- CPU: under 1.5 core-hours at nice 19 (smoke tests).
- Network access to breeze dropped for about 30 minutes mid-run. The queue was not affected.

### Files (under `/cumulus/edeno/lowocc/benchmark/mdn/`)
- Scripts:
  - `scripts/evaluate2_refit.py` (refit);
  - `scripts/clipinputs.py` (clip, pc64, peak and clipst inputs);
  - `scripts/mdnlib.py` (adds the layout-aware net `st_apply`, arbitrary network input, and the empirical count `set_count_empirical`);
  - `scripts/mdn_job.py` (`--input`, `--count`);
  - `scripts/mdn_table2.py`.
- Refit: `out/refit/rs58_06_r3/thr60_pca16_probe_l10_f0.{pkl,json}`.
- Runs: `out/runs/rs58_06_r3/thr60_pca16_probe_l10_refit__*` (JSON, `_spikes.npz`, `_rows.npz`), FT decodes in `out/ft/`, parameters in `out/params/rs58_06_r3/thr60_pca16_probe_l10_refit/`, tuning in `out/tune2/`.
- Full table: `out/table_rs58_thr60_clip.md`.
- Queue: `queue/q2.txt` (finished; runner exited).
