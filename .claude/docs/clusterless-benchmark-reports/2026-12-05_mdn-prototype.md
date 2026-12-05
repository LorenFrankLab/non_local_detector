# Discriminatively trained clusterless likelihood: prototype vs the probe mixture (RS58 thr60, fold 0)

## Answer

1. **The conditional objective helps, but only a little.** Training the probe mixture's mark-to-component gating to predict position (A1g) raises held-out information against its own flat by +20.0 ± 0.3 nats/s (729.0 → 749.0, 3 seeds). On the fixed target (FT) it adds +2.4 [1.0, 3.9] nats/s over K=64. That still falls short of the K=128 probe mixture: ensemble minus K=128 is −0.9 [−2.7, +1.1] nats/s, with K=128 at 137.3.
2. **The freer function does not help.** A2, a free network from mark to position trained from flat, gets the highest own-flat information (779.4 ± 6.6; ensemble 812.1). But the gain is in immobile time. A2 loses on everything the user cares about:
   - FT −36.6 vs K=64 and −37.8 [−49.8, −27.2] vs K=128;
   - Local while running 583 against A0's 757;
   - coverage95 0.536 against A0's 0.594;
   - non-local events: only 484–499 of A0's 541 are kept.
3. **Stop rule applies.** Neither arm beats K=128's FT on RS58, so RS58 thr100 and j16 were not run. A2's own-flat gain does not transfer to common events. The best evidence points to its count term, which the conditional objective never trains (see the diagnostic below).

Measured results and inference are kept apart below. All numbers are RS58 `rs58_06_r3`, thr60, pca16, fold 0, nats per observed second unless stated.

## Models and likelihoods (per electrode group; one model per shank, so restricting to a shank subset is exact)

Every arm is written in conditional form, λ(x, m) = c(m) · r(x, m), with r = p(x | m) / occ(x).

**Shared definitions**
- occ(x) is the training occupancy over the 548 interior bins: every observed training row, normalized.
- c(m) = Σ_k ρ_k N_k(m), where N_k are the fitted probe-mixture components.
- ρ_k = Σ_x occ(x) λ_k(x), with λ_k the fit's floored GLM rate map at bin centres.
- φ is the fit's eigenmode basis (238 modes), linearly interpolated at continuous positions, exactly as the package does it.
- P is the fit's own l=10 smoothness-prior penalty, from `rate_map_penalty_matrix(basis, env, Φ, 10, 2.0)`, diagonal.

**A0 (and A1 at initialization)**
- g_k(m) = softmax_k(log ρ_k + log N_k(m)), and r = Σ_k g_k(m) λ_k(x) / ρ_k.
- This gives λ = Σ_k λ_k(x) N_k(m): the probe mixture exactly, for any ρ > 0.

**A1g**
- The logits become log ρ_k + log N_k(m) + MLP(m).
- MLP: 16 → 256 → 256 → K, GELU, last layer initialized to zero. Input is the whitened pca16 mark, standardized.
- The λ_k are fixed.

**A1gq**
- As A1g, and the rate coefficients β_k are also trained (initialized at the fit), with λ_k = max(exp(φ'β_k), eps) and normalizer Z_k = Σ_x occ λ_k.
- Prior: ½ Σ_k β_k'Pβ_k.

**A2**
- r = exp f(x, m) / Σ_x' occ(x') exp f(x', m), with f = φ(x)[1:]' Wᵀ h(m) and h = tanh(MLP(m)) ∈ [−1, 1]^R.
- MLP: 16 → 256 → 256 → R. W has shape R × 237 and starts at zero, so A2 starts flat.
- Prior: ½ α Σ_r W_r'PW_r.
- Chosen by inner-validation: R = 128, α = 100.

**Training objective**
- −mean_i log r(x_i, m_i) + prior / N over the electrode's inner-fit spikes, where x_i is the animal's interpolated, snapped position at the spike.
- Adam, lr 1e-3 (A1: 3e-4), batch 2048, decoupled weight decay 1e-4 on network weights.
- Evaluation every 200 steps. Early stopping on inner-validation spikes with patience 8, keeping the best parameters.
- Inner validation is every 5th 30 s block of the training span, about 18% of training rows.
- The held-out fold is evaluated only for the curves; it never enters training or selection.
- Three seeds per arm. The ensemble averages predictions: r_ens = mean_s r_s and Λ_ens = mean_s Λ_s.

**Count (no-spike) term**
- Λ(x) = ∫ c(m) r(x, m) dm, by stratified Monte Carlo from the mixture's own components, with ρ_j/M weight per draw.
- A1 uses M = 1024 with a control variate: w_k = ρ_k + MC[g_k − g_k^init], and Λ(x) = Σ_k w_k λ_k(x)/ρ_k. This is exact at initialization.
- A2 uses M = 2048 plain draws.
- For every arm Σ_x occ(x) Λ(x) = Σ_k ρ_k exactly.
- Non-local states use Λ at bins; the Local state uses Λ at the continuous position.

**Background**
- Every spike term is logaddexp(log λ, log β q(m)), and the count adds the package's background rate.

**Flat**
- λ_flat(m) = c(m) and Λ_flat = Σ ρ_k.
- This is the position-independent version of every arm, because the occupancy average of r is 1. So all arms share one flat, and their information differences equal marginal-likelihood differences (the dmLL column).
- K=128 has its own flat, built the same way from its own components.

**Decoding**
- Each arm is plugged into the package's own HMM by replacing the detector's likelihood-predict function. Transitions, the No-Spike state, missing-row masking and posteriors are all the package's own.

**ρ-flat vs the benchmark's frozen flat**
- The benchmark's frozen flat uses each component's mean rate over the training trajectory (interpolated rates); mine uses bin occupancy times bin-centre rates.
- Per component the two differ by up to 50% for sharp fields; per electrode the totals differ by under 2%.
- For A0 the effect on scores:
  - Information: 727.68 under the frozen flat against 729.03 under the ρ-flat.
  - Running / still split: 1067.5 / 524.1 against 1084.7 / 516.0.
  - Local: 259.3 against 260.8.
- A frozen-flat version of A2 is not uniquely defined, because A2 has no components. A2's flat under trajectory averaging would differ from c(m) by the trajectory-vs-bin occupancy difference, on the order of the A0 shift above (about 1–2 nats/s overall, up to about 17 in the running/still split).

## Validation (before any training)

1. **The package decode of the A0 pkl reproduces the pilot:** information **727.6712** against the pilot's 727.6712; Local 259.3059; coverage95 0.5943.
2. **The A0 fit in conditional form at initialization, through our likelihood callback, matches the package:**
   - Per-bin log likelihood over 5000 rows: max |Δ| = 0.014 on a typical magnitude of 46 (relative ≤ 4e-4, float32 on GPU). The No-Spike column is identical.
   - Information **727.6763** against 727.6712 (+0.005); Local 259.3072 against 259.3059.
   - Coverage and MAP error identical; marginal LL differs by 1.2 nats over 242 s.
3. **Fixed target through our path reproduces checks2:**
   - Per-row max |Δ| = 0.003–0.013.
   - Totals: thr60 K=64 133.85 against 133.9; thr100 K=64 102.2 against 102.2.
4. **Mixture sampling:**
   - ⟨log N_k⟩ on a component's own draws matches the analytic value within MC error.
   - Plain MC of ∫ c g_k^init is within 1% of ρ_k (spike-weighted).
5. **Count-term MC error, measured directly:** A2 seed 0 re-decoded with an independent draw set gives 771.8 against 772.1. The per-row MC SE proxy is 0.0–0.6 nats/s for every arm (column "count MC SE"). Both are far below every difference claimed here, the smallest being about 10 nats/s.

## Results: RS58 thr60, fold 0

### Held-out fold (info vs own flat; dmLL = marginal LL − A0's; err = median MAP error on running rows, cm)

| model | info | info run | info still | dmLL vs A0 | Local | Local run | Local still | cov50 | cov95 | err | P(NL) run | P(NL) still | count MC SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A0 (K=64 probe mixture) | 729.0 | 1084.7 | 516.0 | +0.0 | 260.8 | 757.0 | -36.5 | 0.201 | 0.594 | 5.94 | 0.785 | 0.539 | 0.00 |
| K=128 probe mixture | 769.8 | 1154.8 | 539.2 | (own flat) | 284.1 | 817.1 | -35.1 | 0.201 | 0.586 | 5.79 | 0.789 | 0.530 | 0.00 |
| A1g seed 0 | 748.7 | 1114.4 | 529.6 | +19.6 | 281.5 | 792.9 | -24.9 | 0.201 | 0.594 | 5.81 | 0.771 | 0.541 | 0.04 |
| A1g seed 1 | 749.3 | 1116.9 | 529.1 | +20.2 | 282.9 | 795.3 | -24.1 | 0.201 | 0.593 | 5.85 | 0.771 | 0.542 | 0.04 |
| A1g seed 2 | 749.2 | 1114.4 | 530.4 | +20.2 | 280.1 | 792.5 | -26.8 | 0.202 | 0.594 | 5.84 | 0.770 | 0.543 | 0.20 |
| A1g ensemble | 753.4 | 1123.0 | 532.0 | +24.4 | 286.2 | 801.9 | -22.6 | 0.202 | 0.593 | 5.82 | 0.771 | 0.542 | 0.04 |
| A1gq seed 0 | 739.0 | 1103.7 | 520.6 | +10.0 | 280.3 | 790.1 | -25.0 | 0.204 | 0.595 | 5.93 | 0.770 | 0.547 | 0.00 |
| A1gq seed 1 | 738.0 | 1102.0 | 519.9 | +8.9 | 278.6 | 788.0 | -26.6 | 0.204 | 0.592 | 5.94 | 0.769 | 0.550 | 0.08 |
| A1gq seed 2 | 738.0 | 1102.6 | 519.6 | +8.9 | 278.7 | 789.1 | -26.9 | 0.204 | 0.595 | 5.92 | 0.768 | 0.549 | 0.02 |
| A1gq ensemble | 740.4 | 1106.6 | 521.1 | +11.4 | 281.6 | 793.2 | -24.8 | 0.203 | 0.593 | 5.93 | 0.769 | 0.549 | 0.00 |
| A2 seed 0 | 772.1 | 1080.6 | 587.3 | +43.1 | 227.4 | 595.4 | 7.0 | 0.167 | 0.536 | 6.29 | 0.831 | 0.576 | 0.32 |
| A2 seed 1 | 785.0 | 1098.6 | 597.2 | +56.0 | 210.9 | 563.6 | -0.4 | 0.168 | 0.534 | 6.33 | 0.827 | 0.571 | 0.34 |
| A2 seed 2 | 781.1 | 1082.8 | 600.3 | +52.1 | 220.0 | 590.6 | -2.0 | 0.168 | 0.537 | 6.30 | 0.825 | 0.571 | 0.56 |
| A2 ensemble | 812.1 | 1136.6 | 617.8 | +83.1 | 264.2 | 651.1 | 32.5 | 0.173 | 0.541 | 6.17 | 0.818 | 0.566 | 0.32 |
| A2 R=64 α=10, seed 0 (fewer params) | 773.4 | 1063.2 | 599.8 | +44.3 | 194.6 | 530.2 | -6.5 | 0.164 | 0.536 | 6.52 | 0.826 | 0.570 | 0.30 |
| A2 R=256 α=100, seed 0 (more params) | 775.8 | 1090.6 | 587.3 | +46.8 | 222.1 | 597.1 | -2.6 | 0.168 | 0.537 | 6.31 | 0.830 | 0.573 | 0.46 |
| A2 seed 0, second MC draw | 771.8 | 1080.6 | 586.8 | +42.7 | 226.7 | 595.3 | 5.9 | 0.168 | 0.536 | 6.29 | 0.831 | 0.577 | 0.13 |
| A2 seed 0, ground rate pinned to A0 (diagnostic; info not comparable) | 897.1 | 1212.9 | 707.9 | +168.0 | 428.6 | 826.3 | 190.4 | 0.185 | 0.582 | 7.11 | 0.660 | 0.389 | 0.00 |

Seed mean ± SD:

| arm | info | dmLL vs A0 | Local | Local run | cov95 | err |
|---|---|---|---|---|---|---|
| A1g | 749.0 ± 0.3 | 20.0 ± 0.3 | 281.5 ± 1.4 | 793.6 ± 1.5 | 0.594 ± 0.001 | 5.83 ± 0.02 |
| A1gq | 738.3 ± 0.6 | 9.3 ± 0.6 | 279.2 ± 0.9 | 789.1 ± 1.0 | 0.594 ± 0.002 | 5.93 ± 0.01 |
| A2 | 779.4 ± 6.6 | 50.4 ± 6.6 | 219.4 ± 8.3 | 583.2 ± 17.1 | 0.536 ± 0.002 | 6.31 ± 0.02 |

### Ripple proxy and non-local events

Method of `priors/dependence/scripts/infoflat.py`:
- Ripple rows are observed rows at ≤ 4 cm/s where the ripple-band amplitude z-score (over still rows) is above 3.
- An event is a stretch where acausal P(non-local) > 0.8 for at least 40 ms.
- "A0 events kept" counts A0's events that overlap an event of the model.

| model | ripple rows | P(NL) on ripple rows | events | A0 events kept |
|---|---|---|---|---|
| A0 (K=64) | 581 | 0.839 | 541 | 541 / 541 |
| K=128 | 581 | 0.837 | 526 | 503 / 541 |
| A1g seeds 0 / 1 / 2 / ensemble | 581 | 0.836 / 0.838 / 0.838 / 0.837 | 528 / 529 / 530 / 526 | 523 / 519 / 522 / 522 |
| A1gq seeds 0 / 1 / 2 / ensemble | 581 | 0.838 / 0.837 / 0.837 / 0.837 | 534 / 529 / 532 / 526 | 525 / 525 / 522 / 525 |
| A2 seeds 0 / 1 / 2 / ensemble | 581 | 0.829 / 0.822 / 0.818 / 0.821 | 554 / 550 / 579 / 526 | 499 / 484 / 488 / 486 |
| A2 R=64 / R=256 (seed 0) | 581 | 0.821 / 0.816 | 558 / 552 | 496 / 488 |
| A2 seed 0, ground rate pinned to A0 | 581 | 0.788 | 467 | 376 |

### Fixed-target score

Judge: thr100 pca16 probe_l10 restricted to group B, plus the markglm_l10 judge in the last columns. Acausal; both directions summed; nats/s; 95% 10 s block-bootstrap intervals. "vs A0" is the paired per-row difference.

| model | full | full vs A0 | identity running | identity running vs A0 | count | full still | full (markglm judge) | markglm vs A0 |
|---|---|---|---|---|---|---|---|---|
| A0 (K=64) | 133.9 [92.9, 183.5] | 0 | 34.7 [22.2, 46.4] | 0 | 66.3 | 170.7 | 124.2 | 0 |
| K=128 | **137.3** [95.5, 188.7] | 3.5 [1.4, 5.6] | 37.5 [24.0, 49.9] | 2.7 [−0.1, 5.6] | 66.3 | 174.4 | 126.7 | 2.5 [0.7, 4.2] |
| A1g seed 0 / 1 / 2 | 136.2 / 136.4 / 136.1 | 2.4 / 2.5 / 2.3 (each CI ≈ [1.0, 3.9]) | 37.3 / 37.3 / 37.0 | 2.6 / 2.6 / 2.3 | 66.4 | 173.2–173.4 | 126.0–126.1 | 1.8–1.9 |
| A1g ensemble | 136.5 [94.4, 187.4] | 2.6 [1.4, 4.1] | 37.6 [24.8, 49.3] | 2.9 [1.3, 4.3] | 66.4 | 173.4 | 126.3 | 2.1 [1.1, 3.2] |
| A1gq seed 0 / 1 / 2 | 135.7 / 135.8 / 135.8 | 1.9 / 1.9 / 1.9 | 36.6 / 36.3 / 36.3 | 1.9 / 1.6 / 1.6 | 66.6 | 172.9–173.2 | 125.8–125.9 | 1.6–1.7 |
| A1gq ensemble | 135.9 [94.1, 186.7] | 2.1 [1.2, 3.1] | 36.7 | 2.0 [0.7, 3.1] | 66.6 | 173.1 | 126.0 | 1.8 [1.0, 2.6] |
| A2 seed 0 / 1 / 2 | 97.3 / 98.4 / 96.4 | −36.6 / −35.4 / −37.5 (CIs ≈ [−48, −26]) | 15.4 / 15.0 / 17.5 | −19.3 / −19.7 / −17.2 | 47.6–49.4 | 125.2–129.5 | 92.4–94.5 | −29.7 to −31.8 |
| A2 ensemble | 99.5 [66.5, 138.8] | −34.4 [−45.2, −24.7] | 21.1 | −13.6 [−19.5, −7.8] | 48.1 | 128.1 | 95.3 | −28.9 [−37.7, −21.1] |
| A2 R=64 / R=256 (seed 0) | 96.2 / 96.8 | −37.7 / −37.0 | 13.1 / 16.2 | −21.6 / −18.6 | 48.9 / 47.5 | 127.1 / 126.8 | 92.4 / 93.0 | −31.8 / −31.2 |
| A2 seed 0, ground rate pinned to A0 | 119.2 [75.1, 171.7] | −14.7 [−22.5, −7.8] | 19.2 | −15.5 [−20.4, −9.9] | 60.3 | 159.4 | 110.6 | −13.6 [−20.1, −8.2] |

Paired against K=128 (full / identity while running):
- A1g ensemble: −0.85 [−2.71, 1.07] / +0.12 [−3.1, 3.5].
- A1gq ensemble: −1.38 [−3.36, 0.60] / −0.73 [−3.8, 2.4].
- A2 ensemble: −37.8 [−49.8, −27.2] / −16.3 [−22.4, −10.4].

**Stop rule: not passed.** No arm beats K=128's 137.3. The A1g ensemble is statistically tied with K=128, and A2 is far below it.

### Amplitude breakdown of per-spike Local evidence

Per-spike evidence is log λ − log c at the tracked position, background included. Values are nats per held-out second, change vs A0. "all" covers every held-out spike; "run" covers running spikes only.

| model | 60–80 µV | 80–100 | 100–150 | 150–250 | >250 | total |
|---|---|---|---|---|---|---|
| spikes / s | 1437 | 515 | 526 | 221 | 94 | 2793 |
| A0 evidence (all / run) | 264.3 / 295.1 | 124.1 / 125.4 | 145.3 / 136.6 | 59.5 / 60.3 | 43.3 / 37.7 | 636.5 / 655.1 |
| K=128 − A0 (all / run) | +1.2 / +0.7 | +2.1 / +2.4 | +2.9 / +3.9 | +2.5 / +1.9 | −0.8 / +0.8 | +7.9 / +9.9 |
| A1g ensemble − A0 | +37.3 / +28.3 | +11.2 / +9.2 | +10.2 / +10.0 | +5.1 / +4.4 | +0.6 / +2.0 | +64.4 / +53.8 |
| A1gq ensemble − A0 | +42.7 / +24.7 | +14.1 / +8.4 | +13.9 / +8.9 | +5.3 / +3.5 | +0.4 / +1.7 | +76.5 / +47.2 |
| A2 seeds − A0 (all) | +87 to +108 | +32 to +39 | +35 to +41 | +20 to +22 | +3 to +6 | +180 to +210 |
| A2 seeds − A0 (run) | +28 to +35 | +10 to +13 | +10 to +17 | +7 to +9 | +2 to +4 | +57 to +74 |
| A2 ensemble − A0 | +119.7 / +44.6 | +43.9 / +16.7 | +46.8 / +18.4 | +25.0 / +10.2 | +6.0 / +3.6 | +241.4 / +93.5 |

**Measured**
- K=128's small per-spike gain is spread over 80–250 µV.
- A1's gain is concentrated on near-threshold spikes: 58% of A1g's total is at 60–80 µV.
- A2's per-spike gain is large, but about 70% of it falls on immobile-time spikes.

### Where A2's gain goes, and why it does not transfer

Split of Local into its spike and count parts (measured):

| model | spike terms | count part | Local |
|---|---|---|---|
| A0 | 636.5 | −375.8 | 260.8 |
| A1g seed 1 | 695.1 | −412.3 | 282.9 |
| A2 seed 0 | 816.5 (running spikes 712.0) | −589.0 | 227.4 |

A2's count term at the animal's position costs 213 nats/s more than A0's. That more than cancels its +180 nats/s in spike terms, and the loss is concentrated while running (Local run 595 vs 757).

Count-term diagnostic (CPU, electrodes 0, 5, 9; measured):
- A2's Λ from the mixture draws agrees with Λ over the empirical training marks, (1/T) Σ_i r(x, m_i), within 4–8% at every visited bin. **Extrapolating to Gaussian draws is therefore not the cause.**
- Even in-sample, A2's implied rate map departs from the observed training rate map by an occupancy-weighted |log ratio| of 0.15–0.17, against 0.05–0.09 for A0 and 0.08–0.11 for A1g.

Ground-rate pin (diagnostic, measured):
- Variant: keep A2's mark distribution given position but use A0's ground rate, λ = c · r · Λ0/Λθ (per-spike tilt at the spike's nearest bin).
- FT improves from 97.3 to 119.2. Still −14.7 vs A0.
- The cost: P(NL) while running falls to 0.66 and only 376 of 541 A0 events are kept.
- Its info and Local columns are not comparable with the other arms, because c(m) is no longer this variant's own flat.

**Inference.** The conditional objective trains p(x | m) but never constrains the implied ground rate ∫ c r dm. A2, trained from flat, ends with a rate map that is wrong in-sample. Part of its FT loss comes from that count term. The rest comes from immobile-time over-fitting: the "which mark at which position" structure it learns does not predict the other shanks' events.

### Training curves

Spike-weighted mean conditional log r over electrodes. Values are init → step chosen by inner validation; the held-out fold was never used for selection.

| run | inner-fit | inner-val | held-out | held-out at its own best step | chosen step (median) | stopped at (median) |
|---|---|---|---|---|---|---|
| A1g seeds 0–2 | 0.280 → 0.306 | 0.266 → 0.277 | 0.228 → 0.249–0.250 | 0.251 | 1600–2400 | 3200–4000 |
| A1gq seeds 0–2 | 0.280 → 0.297–0.298 | 0.266 → 0.271 | 0.228 → 0.254–0.256 | 0.281–0.282 | 200 | 1800 |
| A2 R128 α100, seeds 0–2 | 0 → 0.394–0.399 | 0 → 0.224–0.228 | 0 → 0.292–0.303 | 0.310–0.314 | 1000 | 2600 |
| A2 R64 α10 / R256 α100 | 0 → 0.390 / 0.394 | 0 → 0.217 / 0.225 | 0 → 0.295 / 0.294 | 0.309 / 0.304 | 1200 / 600 | 2800 / 2200 |

**Measured**
- Tuning, seed 0, inner-val after training:
  - A1g: h64 / h256 / h256 with lr 3e-4 all reached 0.276–0.277; chosen h256 with lr 3e-4.
  - A1gq: 0.268 / 0.269 / 0.272; chosen h256 with lr 3e-4.
  - A2 (R, α): 0.2015 (32, 1), 0.2018 (32, 0.1), 0.2164 (64, 1), 0.2171 (64, 10), 0.2210 (128, 10), 0.2241 (128, 100), 0.2245 (256, 100, seed 0 decode run only). Chosen R=128, α=100.
- A2's capacity trend on held-out log r is flat beyond R=64.
- At decode level, from R=64 to 128 to 256: info 773.4 / 772.1 / 775.8 and FT 96.2 / 97.3 / 96.8. Capacity does not help.
- Inner-fit log r (0.39) is far above inner-val (0.22) for A2: a large generalization gap, even with early stopping.

**Caveat on A1 early stopping.** The inner-validation blocks were part of A0's training data. A0 is therefore in-sample there: 0.266 on inner-val against 0.228 held-out. Early stopping is biased toward A0, strongly so for A1gq, which stops at the first evaluation (step 200) while its held-out curve keeps rising (0.254 at the stop against 0.281 at its best). A clean answer needs an A0 refit without those blocks. That refit is not proposed: A1 is far above A2 on FT (+39 nats/s), not within A2's seed spread, which was your condition for it. A2 does not use A0's fit, so its inner validation is honest.

### Behavioural-state leakage check (no covariates added)

**Measured**
- A1g's gains are about equal in running and immobile time:
  - info running +32, info still +14;
  - per-spike evidence +54 nats/s running against +11 still.
- A2's gains are concentrated in immobile time:
  - info still +71 to +84, info running −4 to +14 (seeds);
  - per-spike evidence +180–210 overall against +57–74 while running.
- A2's running-only scores are worse than A0's: Local running −160 to −195, coverage95 0.536 against 0.594, error 6.3 cm against 5.9 cm.

## Cost

- **GPU:** 38 queue jobs, 4.8 job-hours in total, at most 2 GPUs at once through `eval/run_queue.sh`.
  - Per job: about 90 s of CPU-side data and log N_k preparation, 12–90 s of training for all 11 shanks (3–8 s per shank on an A100), about 3.5 min for the held-out decode (model plus flat), and about 2.5 min for the two FT decodes.
- **CPU:** under 1 core-hour at nice 19 (smoke runs, validation slices, count diagnostic).
- **Decode cost vs the probe mixture:** the same order. A1 is the probe-mixture computation plus a 16→256→256→64 MLP per spike; A2 is an MLP plus a 128×237 by 237×548 matmul per spike, and the count term needs about 131k MC draws per shank, computed once.

## What would have to be true for this to be worth putting in the package

- **A1-style gating.** It would need to beat K=128 on the FT score with a clean CI, and to keep that across folds and datasets. On RS58 f0 it ties K=128 (−0.9 [−2.7, 1.1]) while costing a training step and a second network per shank; K=128 is the simpler way to get the same gain. A1 might become worthwhile if the early-stopping bias is what holds it back: A1gq's held-out curve peaked well above where it stopped. Testing that needs the A0 refit without the inner-validation blocks. I estimate about 50 GPU-min per thr60 cell, based on the pilot's fit_seconds of 2873 at thr60.
- **A2-style free networks.** These would need a training objective that also constrains the implied ground rate, for example the full marked-Poisson likelihood or a count penalty, and they would need to stop over-fitting immobile-time spikes. As trained here, conditionally, A2 raises own-flat information by gaining in immobile time while losing everything measured on running time and on common events.

## Unknown / not done

- RS58 thr100 and j16 thr60 were not run, per the stop rule. The j16 K=128 fit now exists if this is revisited.
- Only fold 0 was run.
- Whether A1's early-stopping bias hides a real gain (needs the A0 refit above).
- Whether a count-constrained A2 (full Poisson objective) would transfer.
- The ground-rate pin's per-spike tilt uses the nearest bin; it is a diagnostic only.
- The ρ-flat differs from the benchmark's frozen flat by about +1.4 nats/s on A0's information (larger in the running/still split); a frozen-flat analogue for A2 is not uniquely defined.
- `identity` columns use the judge's exact identity/count split from checks2. The markglm judge was not split into identity and count here; only its full score is reported.

## Files (breeze / zephyr, under `/cumulus/edeno/lowocc/benchmark/mdn/`)

- **Scripts** (`scripts/`): `mdnlib.py` (models, training, count term, likelihood callback, decode), `mdn_job.py` (one arm: train or load, held-out decode, FT decode), `validate.py`, `diag_count.py`, `mdn_table.py`, `mdn_dispatch.py` (EVAL_SCRIPT), `smi_cap.sh` (NVIDIA_SMI stand-in limiting this queue to 2 jobs).
- **Results:**
  - `out/table_rs58_thr60.md` (full tables)
  - `out/runs/rs58_06_r3/*.json`, plus `_spikes.npz` and `_rows.npz` per run
  - `out/tune/…`, `out/val/rs58_thr60_val.json`, `out/diag/count_rs58_thr60*.{json,npy}`
  - `out/ft/rs58_06_r3/f0/{alt_AB,alt_BA}/dec_*.npz`
  - `out/params/…` (trained parameters per shank and seed)
  - `out/flat/…` (shared ρ-flat decode)
- **Superseded:** `out/runs_superseded/` holds the earlier thr60 A0, K=128 and A1g seed-0 outputs, re-run only to add `_rows.npz`; their numbers are unchanged.
- **Excluded from the tables:** the A1gq a1_h256 seed-0 run (`out/runs/.../A1gq_a1_h256_s0.*`) does not follow the selection rule. Its seeds 1–2 were blocked by hand-made `.claim` directories and never ran.
- **Queue:** `queue/q1.txt` and `queue/progress.log`, run in tmux session `mdn` on breeze. The queue ends with an #END line, so the runner exits once every line is claimed.
- **Nothing outside `mdn/` was modified.**
