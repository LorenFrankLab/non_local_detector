# Does the probe mixture's mark information hold up out of sample? (heldout_mark_information, 2026-12-13)

These are CPU diagnostics of the stored `thr60_pca16_probe_l10` fits (K=64, 60 µV, 16 PCA channels). They cover RS58
(`rs58_06_r3`) and SFA03 CA1 (`sfa03_0904_08_r4_ca1`), folds 0, 2 and 4. Training and held-out rows are scored with
the stored fits; there is no fit of the decoding model, no state-space decode and no GPU.

- Rule: `priors/heldout_mark_information/RULE.md` (hash verified with `RULE.sha256`: OK, `893e000e…c89`).
- Addendum: `RULE_ADDENDUM.md`, items 1-9 written before any real-data number, items 10-14 written after the RS58
  fold-0 smoke run and before the other folds.
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/heldout_mark_information/`.

These folds were used for model selection in earlier work, so every number here is a diagnostic, not a confirmation.
Rates are in nats/s. Folds are pooled per session by summing nats and seconds, and shanks are summed.

**Quantities.** S is the observed mark-and-position information of the Local-state rates against the frozen-mark
flat reference, computed along a set of rows. E is the model's own expectation of S along the same rows. ρ = S / E;
ρ > 1 means the data carry more than the model expects (misfit), ρ < 1 means less (overfit, model too optimistic).

## Verdicts on the pre-stated readings

| reading | RS58 ρ [95% reading] | label | SFA03 CA1 ρ [95% reading] | label | general? |
|---|---|---|---|---|---|
| Part 1 primary: held-out, all rows | 0.467 [0.319, 0.597] | **overfit, model too optimistic** | 0.422 [0.341, 0.498] | **overfit, model too optimistic** | general |
| Part 1 secondary: held-out, running (≥ 4 cm/s) | 0.596 [0.502, 0.689] | **overfit, model too optimistic** | 0.792 [0.723, 0.860] | **overfit, model too optimistic** | general |
| Part 1 secondary: held-out, still | 0.305 [0.055, 0.531] | **overfit, model too optimistic** | 0.149 [0.036, 0.246] | **overfit, model too optimistic** | general |
| Part 2 amplitude: share of lost information in < 100 µV components | 0.796 | **the loss is mainly low-amplitude** | 0.858 | **the loss is mainly low-amplitude** | general |
| Part 2 splitting: same-map share of ambiguity mass (a_k ≥ 0.25) | 0.442 | **neither** (between 1/3 and 2/3) | 0.109 | **mostly between different maps** | session-dependent |

- **The joint interval gives the same labels.** It resamples S and E per block together. Its intervals are RS58
  [0.289, 0.653] / [0.490, 0.701] / [0.046, 0.658] and SFA03 [0.315, 0.543] / [0.708, 0.873] / [0.030, 0.283].
- **The training check passes.** ρ(training) is 1.1124 on RS58 against mixing_information's I_mark(ii)/I_mark(i) of
  1.1091 (+0.0033). On SFA03 it is 1.1276 against 1.1282 (−0.0005). Both are within the rule's 0.02.
- **Every fold and every shank is below 1 on held-out rows.** Held-out ρ per fold: RS58 0.36 / 0.62 / 0.42, SFA03
  0.72 / 0.14 / 0.54. Per shank: RS58 0.31-0.78, SFA03 0.07-0.83. Training ρ per shank is 1.07-1.28.
- **The misfit supporting pattern is absent.** Held-out mean d2 is 15.87 (RS58) and 15.64 (SFA03), against model
  values of 16.10 and 15.98. Neither is below 0.9× the model value.

**What the verdict says (measured).** On training rows the marks carry 11-13% more information than the model
expects; on held-out rows they carry 42-47% of it. The held-out shortfall appears in every ambiguity bin, every fold
and every shank. It is larger on still rows than on running rows in both sessions.

**What it does not say (inferred, not tested).** The marks themselves look calibrated out of sample. Held-out d2 and
mark entropy sit where training values sit. The shortfall therefore points at the rate maps (in-sample optimism,
non-stationarity, low-occupancy places) rather than the mark components, but this study does not separate those.

**How this relates to earlier results.** The findings doc already records out-of-sample over-confidence of the
decoded posterior that concentrates in the lowest training-occupancy quintile ("In-sample vs held-out
over-confidence, final", 2026-12-04), rates 11-39% higher while running than the place maps predict, and rest
over-predicted in the time-rescaling check (2026-12-09). This study measures the same failure in a different
currency, the information the Local-state likelihood delivers against what it expects. What it adds is the size
(under half) and that the mark components are calibrated out of sample.

**Unknown.** How much of the still-row shortfall is non-local content, which the rule's caveat names, is not
determined here. Still rows include replay, where the Local-state rate at the tracked position is the wrong model.

## Part 1: S, E and ρ per session (measured)

| session | rows | state | seconds | S [95%] | E ± MC SE | ρ [95% reading] | ρ [95% joint] | label |
|---|---|---|---|---|---|---|---|---|
| RS58 | train | running | 1,338.8 | 985.74 [953.61, 1015.29] | 938.49 ± 0.80 | 1.0503 [1.0160, 1.0816] | [1.0272, 1.0724] | - |
| RS58 | train | still | 1,568.0 | 557.47 [538.07, 576.15] | 456.44 ± 0.43 | 1.2213 [1.1787, 1.2618] | [1.1866, 1.2527] | - |
| RS58 | train | all | 2,906.9 | 754.72 [734.20, 775.18] | 678.46 ± 0.44 | 1.1124 [1.0819, 1.1424] | [1.0896, 1.1365] | - |
| RS58 | held | running | 328.6 | 609.43 [513.00, 704.49] | 1022.34 ± 1.04 | 0.5961 [0.5016, 0.6890] | [0.4899, 0.7011] | overfit |
| RS58 | held | still | 398.1 | 205.37 [36.90, 357.74] | 673.01 ± 1.04 | 0.3052 [0.0549, 0.5314] | [0.0459, 0.6576] | overfit |
| RS58 | held | all | 726.7 | 388.08 [265.34, 495.97] | 830.97 ± 0.74 | 0.4670 [0.3194, 0.5969] | [0.2885, 0.6532] | overfit |
| SFA03 | train | running | 2,551.8 | 441.06 [424.82, 459.17] | 361.25 ± 0.38 | 1.2209 [1.1765, 1.2712] | [1.1870, 1.2578] | - |
| SFA03 | train | still | 5,694.1 | 184.31 [179.13, 189.99] | 176.84 ± 0.26 | 1.0423 [1.0122, 1.0745] | [1.0151, 1.0707] | - |
| SFA03 | train | all | 8,245.9 | 263.76 [255.21, 273.21] | 233.90 ± 0.22 | 1.1276 [1.0910, 1.1682] | [1.1040, 1.1517] | - |
| SFA03 | held | running | 650.1 | 313.95 [286.97, 341.02] | 396.58 ± 0.41 | 0.7916 [0.7232, 0.8602] | [0.7076, 0.8725] | overfit |
| SFA03 | held | still | 1,411.3 | 36.94 [8.90, 61.12] | 247.99 ± 0.33 | 0.1490 [0.0358, 0.2460] | [0.0298, 0.2832] | overfit |
| SFA03 | held | all | 2,061.5 | 124.30 [100.48, 146.89] | 294.85 ± 0.26 | 0.4216 [0.3408, 0.4982] | [0.3148, 0.5427] | overfit |

"Overfit" abbreviates "overfit, model too optimistic". Intervals are 95%, 10 s block bootstrap, 2,000 resamples,
stratified by fold. The reading interval combines S's bootstrap with E's Monte Carlo error (addendum 4).

- **Monte Carlo error is negligible.** E's MC SE against S's bootstrap half-width: RS58 training 0.44 vs 20.5, held
  0.74 vs 115.3; SFA03 training 0.22 vs 9.0, held 0.26 vs 23.2 nats/s.
- **Count terms.** The count term, Σ dt(Λ − Lbar) / T, which is subtracted from the spike term to give S and E, is
  +1.68 / +0.67 nats/s on training rows and +275.9 / +80.1 nats/s on held-out rows (RS58 / SFA03). The spike terms on held-out rows are S 663.95 vs E 1106.85 (RS58) and S
  204.43 vs E 374.98 (SFA03).

- **The model expects more from held-out rows than from training rows.** E is 831 against 678 nats/s on RS58 and 295
  against 234 on SFA03. Per expected spike, E's spike term is 0.363 nats on held-out rows against 0.245 on training
  rows (RS58), and 0.247 against 0.163 (SFA03), from the table above and the expected counts in `out/crosscheck.txt`.
  Inferred, not tested: the flat reference is weighted by training exposure, so places with little training
  occupancy have the largest log-ratios, and a contiguous held-out chunk over-represents exactly the places whose
  occupancy it removed from training. The comparison of S with E is therefore weighted towards low-occupancy places.
- **Running and still rows sit at different places.** On RS58 training rows the count term is +877 nats/s while
  running and −746 while still, so the model's summed rate along the track is about 1,600 Hz higher where the animal
  runs than where it sits. A map over position alone carries that difference; when the animal sits at a place it
  mostly ran through in training (the RS58 fold-0 opening stretch below), the model expects running-level rates. How
  much of the held-out shortfall this explains is not measured here.

### Per fold (all states)

| session | fold | training S | training E | training ρ | held-out s | held-out S [95%] | held-out E | held-out ρ [95% reading] |
|---|---|---|---|---|---|---|---|---|
| RS58 | 0 | 772.48 | 695.34 | 1.1109 | 242.2 | 259.30 [−24.33, 511.21] | 721.10 | 0.3596 [−0.0338, 0.7083] |
| RS58 | 2 | 730.93 | 654.88 | 1.1161 | 242.2 | 499.72 [357.02, 631.94] | 809.91 | 0.6170 [0.4398, 0.7802] |
| RS58 | 4 | 760.76 | 685.17 | 1.1103 | 242.2 | 405.19 [207.73, 547.55] | 961.91 | 0.4212 [0.2160, 0.5686] |
| SFA03 | 0 | 235.92 | 208.29 | 1.1327 | 687.2 | 206.07 [180.22, 231.23] | 286.64 | 0.7189 [0.6287, 0.8065] |
| SFA03 | 2 | 277.31 | 246.45 | 1.1252 | 687.2 | 55.01 [−10.42, 112.97] | 389.28 | 0.1413 [−0.0268, 0.2901] |
| SFA03 | 4 | 278.06 | 246.97 | 1.1259 | 687.2 | 111.83 [80.13, 143.49] | 208.62 | 0.5361 [0.3846, 0.6884] |

Folds disagree more on held-out rows than on training rows, but none reaches 1.

**RS58 fold 0 (inspected, measured).** The session's first 30-40 s are still at (55, 51) cm, a place with 1.6 s of
training occupancy. There the model expects about 4,000 Hz summed over shanks and about 2,000 spikes/s are observed.
That stretch contributes a count term of about +1,279 nats/s and block S of about −1,500 against block E of +1,500.

### Per shank (folds pooled, all states)

| session | shank (sg) | training ρ | held-out S [95%] | held-out E | held-out ρ [95% reading] |
|---|---|---|---|---|---|
| RS58 | 0 (0) | 1.146 | 39.76 [34.56, 44.60] | 51.12 | 0.778 [0.677, 0.872] |
| RS58 | 1 (1) | 1.142 | 45.09 [33.48, 56.02] | 82.19 | 0.549 [0.407, 0.682] |
| RS58 | 2 (2) | 1.111 | 43.69 [33.13, 53.48] | 70.56 | 0.619 [0.469, 0.756] |
| RS58 | 3 (3) | 1.149 | 20.94 [11.15, 29.47] | 60.28 | 0.347 [0.184, 0.488] |
| RS58 | 4 (4) | 1.123 | 25.53 [12.32, 37.22] | 65.51 | 0.390 [0.189, 0.568] |
| RS58 | 5 (5) | 1.066 | 55.36 [26.31, 80.71] | 163.93 | 0.338 [0.160, 0.492] |
| RS58 | 6 (6) | 1.110 | 30.68 [15.34, 44.93] | 84.59 | 0.363 [0.181, 0.531] |
| RS58 | 7 (8) | 1.094 | 40.27 [29.71, 49.86] | 77.30 | 0.521 [0.383, 0.646] |
| RS58 | 8 (9) | 1.152 | 26.81 [20.36, 32.25] | 46.25 | 0.580 [0.440, 0.697] |
| RS58 | 9 (10) | 1.112 | 41.30 [32.29, 49.41] | 68.13 | 0.606 [0.474, 0.727] |
| RS58 | 10 (11) | 1.102 | 18.65 [8.59, 28.17] | 61.10 | 0.305 [0.141, 0.460] |
| SFA03 | 0 (0) | 1.131 | 5.60 [2.25, 8.59] | 30.50 | 0.184 [0.074, 0.283] |
| SFA03 | 1 (1) | 1.093 | 16.68 [14.51, 18.80] | 25.01 | 0.667 [0.580, 0.752] |
| SFA03 | 2 (2) | 1.106 | 13.90 [10.14, 17.25] | 36.87 | 0.377 [0.275, 0.468] |
| SFA03 | 3 (3) | 1.114 | 8.90 [3.14, 14.33] | 41.99 | 0.212 [0.075, 0.341] |
| SFA03 | 4 (4) | 1.084 | 14.15 [11.53, 16.76] | 27.02 | 0.524 [0.427, 0.622] |
| SFA03 | 5 (5) | 1.149 | 7.40 [5.91, 8.98] | 14.33 | 0.516 [0.412, 0.627] |
| SFA03 | 6 (6) | 1.127 | 10.11 [7.70, 12.48] | 21.04 | 0.481 [0.366, 0.593] |
| SFA03 | 7 (7) | 1.113 | 10.02 [7.75, 12.13] | 20.25 | 0.495 [0.382, 0.599] |
| SFA03 | 8 (8) | 1.200 | 5.63 [4.86, 6.44] | 6.79 | 0.829 [0.716, 0.948] |
| SFA03 | 9 (9) | 1.264 | 4.23 [3.56, 4.87] | 5.64 | 0.749 [0.631, 0.864] |
| SFA03 | 10 (11) | 1.212 | 5.48 [4.78, 6.21] | 8.83 | 0.621 [0.543, 0.702] |
| SFA03 | 11 (12) | 1.133 | 12.68 [10.70, 14.70] | 23.38 | 0.542 [0.457, 0.629] |
| SFA03 | 12 (14) | 1.276 | 0.46 [−0.39, 1.35] | 6.43 | 0.072 [−0.060, 0.209] |
| SFA03 | 13 (15) | 1.106 | 9.06 [5.91, 12.69] | 26.77 | 0.338 [0.220, 0.474] |

### Spike term by ambiguity bin (all states)

The bin is that of the spike's largest joint-responsibility source at its tracked position; model samples use their
source's bin (addendum 6).

| session | bin | training spikes | training S / E | held-out spikes | held-out S / E |
|---|---|---|---|---|---|
| RS58 | [0, 0.10) | 802,181 | 1.145 | 197,997 | 0.683 |
| RS58 | [0.10, 0.25) | 2,468,893 | 1.147 | 617,680 | 0.536 |
| RS58 | [0.25, 0.50) | 4,108,043 | 1.089 | 1,039,185 | 0.595 |
| RS58 | [0.50, 1] | 694,011 | 1.050 | 174,570 | 0.590 |
| SFA03 | [0, 0.10) | 932,360 | 1.102 | 227,490 | 0.811 |
| SFA03 | [0.10, 0.25) | 3,183,688 | 1.137 | 809,396 | 0.477 |
| SFA03 | [0.25, 0.50) | 4,926,882 | 1.145 | 1,214,715 | 0.428 |
| SFA03 | [0.50, 1] | 2,810,691 | 1.122 | 704,464 | 0.589 |

Spikes whose largest source is the background (132 / 36 on RS58, 114 / 48 on SFA03) contribute 0 to both S and E.
The held-out shortfall is not confined to ambiguous spikes: well-separated spikes ([0, 0.10)) also fall to 0.68-0.81.

### Mark-only calibration (descriptive)

| session | rows | state | mean d2 data / model | median d2 data / model | mean H data / model |
|---|---|---|---|---|---|
| RS58 | train | all | 15.80 / 16.05 | 15.09 / 15.56 | 0.648 / 0.595 |
| RS58 | held | running | 16.53 / 16.22 | 15.81 / 15.71 | 0.702 / 0.613 |
| RS58 | held | still | 14.79 / 15.94 | 13.99 / 15.44 | 0.588 / 0.588 |
| RS58 | held | all | 15.87 / 16.10 | 15.13 / 15.59 | 0.659 / 0.602 |
| SFA03 | train | all | 15.47 / 15.96 | 14.77 / 15.46 | 0.795 / 0.762 |
| SFA03 | held | running | 16.34 / 16.06 | 15.69 / 15.56 | 0.834 / 0.762 |
| SFA03 | held | still | 15.15 / 15.94 | 14.38 / 15.44 | 0.784 / 0.762 |
| SFA03 | held | all | 15.64 / 15.98 | 14.92 / 15.49 | 0.805 / 0.762 |

d2 is the squared Mahalanobis distance to the mark-only argmax component in 16 whitened dimensions; H is the
mark-only responsibility entropy in nats. Held-out values match training values to within 0.17 in mean d2 and 0.011 nats in mean
H. Per-shank held-out mean d2 ranges 14.5-16.2 against model 15.4-16.2 (table in `out/RESULTS_DRAFT.md`).

### Sensitivities (descriptive)

| session | rows | ρ all | ρ without top 0.1% abs log-ratio (threshold) | ρ inside training support | rows outside support, folds 0/2/4 |
|---|---|---|---|---|---|
| RS58 | train | 1.1124 | 1.0947 (3.99) | 1.1124 | - |
| RS58 | held | 0.4670 | 0.4537 (3.84) | 0.5869 | 795 / 15,093 / 4,789 (1.6 / 30.2 / 9.6 s) |
| SFA03 | train | 1.1276 | 1.1020 (3.81) | 1.1276 | - |
| SFA03 | held | 0.4216 | 0.4054 (3.69) | 0.4217 | 696 / 2,180 / 4,013 (1.4 / 4.4 / 8.0 s) |

- **Extremes do not drive the result.** Every per-spike log-ratio is finite. Held-out ranges are −4.90 to 5.70 (RS58)
  and −5.30 to 5.31 (SFA03); the training maximum is 8.66 (SFA03).
- **The RS58 held-out minimum** is fold 0, shank 6, component 49, at (49, 51) cm while still, inside support.
- **The RS58 held-out maximum** is fold 4, shank 5, component 10, at (43, 43) cm, outside the training support.

## Integrity checks (measured)

| session | fold | train rows (s) | held rows (s) | masked rows (s) | train spikes (EM spikes) | held spikes | Local check max (spike nats / rate rel.) | d2 identity | sampler max z | non-finite | runtime s | RSS GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RS58 | 0 | 484,463 (969.0) | 121,104 (242.2) | 39 (0.078) | 2,691,137 (2,691,145) | 676,439 | 1.0e-5 / 2.0e-7 | 3.2e-4 | 2.98 | 0 | 407 | 4.9 |
| RS58 | 2 | 484,448 (968.9) | 121,119 (242.2) | 39 (0.078) | 2,687,137 (2,687,151) | 680,439 | 1.1e-5 / 2.1e-7 | 1.5e-4 | 3.18 | 0 | 372 | 4.9 |
| RS58 | 4 | 484,463 (969.0) | 121,104 (242.2) | 39 (0.078) | 2,694,986 (2,695,004) | 672,590 | 1.9e-4 / 2.0e-7 | 2.8e-4 | 3.28 | 0 | 374 | 4.9 |
| SFA03 | 0 | 1,374,249 (2748.6) | 343,563 (687.2) | 0 | 3,933,630 (3,933,634) | 1,002,986 | 9.9e-6 / 2.2e-7 | 4.0e-4 | 3.02 | 0 | 543 | 8.4 |
| SFA03 | 2 | 1,374,249 (2748.6) | 343,563 (687.2) | 0 | 3,960,569 (3,960,572) | 976,047 | 9.1e-6 / 2.2e-7 | 2.4e-4 | 3.48 | 0 | 544 | 8.3 |
| SFA03 | 4 | 1,374,250 (2748.6) | 343,562 (687.2) | 0 | 3,959,536 (3,959,539) | 977,080 | 1.3e-5 / 2.2e-7 | 1.9e-4 | 3.91 | 0 | 544 | 8.2 |

- **Partition.** Training, held-out and masked rows are disjoint and cover every row (asserted per fold). Training
  rows equal the rows with positive EM exposure (asserted).
- **Exposure.** Exposure equals dt to rtol 1e-3, with sums equal within 1e-6 (addendum 2). Float64 edges at
  t ≈ 1.7e9 s alternate by ±1.2e-4 relative, so the planned exact equality was not usable.
- **Spike counts.** Training spikes match the EM spikes within 3-18 per fold. The 19 spikes per RS58 fold that fall
  in masked rows (39 rows, 0.078 s) are dropped.
- **Reference.** w and N_s equal mixing_information's (asserted).
- **Local-state route.** Rates and spike log-rates agree with the package's own Local predict (`pilotlib.local_predict`
  on the pr275 snapshot) to ≤ 1.9e-4 nats per spike and ≤ 2.2e-7 relative per row.
- **Independent cross-check (`out/crosscheck.txt`).** Held-out S per fold matches the pilot's package-computed
  `local_info_vs_flat_per_s` to ≤ 0.03 nats/s: RS58 259.30 / 259.31, 499.72 / 499.74, 405.19 / 405.19; SFA03
  206.07 / 206.05, 55.01 / 55.01, 111.83 / 111.86. Running and still subsets agree within about 1.3 nats/s.
- **Count and per-spike split (descriptive).** Held-out observed / model-expected spikes is 0.915 (RS58) and 0.945
  (SFA03); training is 0.9994 / 0.9995. Held-out spike term per observed spike is 0.238 vs E's 0.363 nats per
  expected spike (RS58) and 0.143 vs 0.247 (SFA03).

## Part 2: what the ambiguous components are (measured)

**Index alignment.** mixing_information's per-component arrays hold the background at index 0 and component k at
index k+1. Alignment was confirmed on an independent quantity: component_pruning's per-component expected count n_k
(w @ λ_k) against this study's N_k gives max relative difference ≤ 9.3e-15 in every fold. Shifted by one component, the
median relative difference is 0.76-0.88. Joint soft count / N_k lies in [0.96, 1.04]. A spot check (RS58 f0, shank 0,
component 61) gives soft count 5,863, a_k 0.489 and A_kk 0.460 here and at mixing_information's index 62, with
component_pruning n = 5,844.2 = N_k. The background is excluded from the partner search.

Definitions (addenda 11-12):
- **Amplitude class.** Taken from component_pruning's stored `med_amp_uV`, in rescaling_gof's classes (< 100,
  100-200, ≥ 200 µV). Unclassified components (no held-out top spike) are kept in denominators.
- **Lost information.** mixing_information's I_lab part minus its I_mark(i) part.
- **Partner.** The other component with the largest A_kj. A pair is "same map" when the exposure-weighted
  correlation of the two log rate maps over the fit cells is ≥ 0.8.

| group | RS58 components | RS58 share of lost info | RS58 share of ambiguity mass (a_k ≥ 0.25) | SFA03 components | SFA03 share of lost info | SFA03 share of ambiguity mass (a_k ≥ 0.25) |
|---|---|---|---|---|---|---|
| amplitude < 100 µV | 1,413 | 0.796 | 0.826 | 1,921 | 0.858 | 0.865 |
| amplitude 100-200 µV | 506 | 0.175 | 0.150 | 554 | 0.128 | 0.127 |
| amplitude ≥ 200 µV | 183 | 0.029 | 0.023 | 143 | 0.014 | 0.008 |
| unclassified | 9 | 0.000 | 0.000 | 33 | 0.001 | 0.000 |
| coverage low tertile | 704 | 0.287 | 0.134 | 884 | 0.331 | 0.074 |
| coverage middle tertile | 703 | 0.363 | 0.467 | 883 | 0.405 | 0.277 |
| coverage high tertile | 704 | 0.350 | 0.398 | 884 | 0.264 | 0.650 |
| partner same map | 727 | 0.275 | **0.442** | 505 | 0.104 | **0.109** |
| partner different map | 1,384 | 0.725 | 0.558 | 2,146 | 0.896 | 0.891 |

RS58 has 2,111 components over 3 folds, 981 of them with a_k ≥ 0.25, and loses 95.22 nats/s. SFA03 has 2,651, 1,364
with a_k ≥ 0.25, and loses 62.97 nats/s. Coverage tertile edges are [0.50, 0.74] (RS58) and [0.59, 0.86] (SFA03).

### SFA03: the four shanks with the highest shank-level headroom

| shank (sg) | headroom h | training spikes/s | components < 100 / 100-200 / ≥ 200 µV (f0, f2, f4) | noise SD still, median [range] µV | in SPLIT_EXCLUDE | largest far-field copy ratios |
|---|---|---|---|---|---|---|
| 12 (14) | 0.535 | 39.6 | 46,47,51 / 11,11,9 / 0,0,0 | 10.7 [9.1, 16.7] | yes | c4 0.84, c6 0.39, c7 0.33 |
| 10 (11) | 0.500 | 46.9 | 57,57,57 / 6,7,5 / 0,0,0 | 10.4 [8.0, 12.7] | no | c25 0.22, c29 0.21 |
| 13 (15) | 0.405 | 126.3 | 33,38,37 / 17,18,18 / 0,3,0 | 11.3 [8.8, 20.1] | yes | c19 0.69, c12 0.48, c28 0.43 |
| 9 (9) | 0.352 | 23.9 | 51,48,54 / 6,9,7 / 3,5,3 | 10.8 [8.4, 12.8] | no | every 4th contact 0.14-0.19 |

Noise SD is from farfield_structure `out/noise_raw_sfa03.npz` and copy ratios from its crosstalk output. contact_flags
stores no SFA03 output, so no contact-failure flags are shown. The two highest-headroom shanks have no ≥ 200 µV
component in any fold; shank 12 also has the lowest held-out ρ of any shank (0.072).

## Simulation validation (before any real-data number)

Simulated shank: maps are RS58 f0 shank-0 components [51, 0, 41, 61, 31], spikes drawn at the real training rows
(969.0 s) and held-out rows (242.2 s), background β = 2.0 Hz. Overall: **PASS** (`out/SIM_RESULTS.md`, 31 s).

| scoring model | rows | spikes | S [95%] | E ± MC SE | ρ [95% joint] | ρ [95% reading] | mean d2 data / model |
|---|---|---|---|---|---|---|---|
| true | train | 21,359 | 6.285 [5.939, 6.639] | 6.140 ± 0.113 | 1.024 [0.972, 1.081] | [0.958, 1.091] | 15.80 / 15.79 |
| true | held | 5,805 | 4.394 [3.479, 5.299] | 4.450 ± 0.098 | 0.987 [0.917, 1.056] | [0.777, 1.196] | 15.73 / 15.77 |
| maps refit to training draw | train | 21,359 | 6.693 [6.333, 7.064] | 6.308 ± 0.109 | 1.061 [1.019, 1.105] | [0.996, 1.128] | 15.80 / 15.82 |
| maps refit to training draw | held | 5,805 | 4.179 [3.274, 5.068] | 4.187 ± 0.097 | 0.998 [0.908, 1.088] | [0.778, 1.222] | 15.73 / 15.82 |
| covariances × 1.5 | train | 21,359 | 6.274 [5.935, 6.628] | 6.088 ± 0.113 | 1.031 [0.978, 1.086] | [0.965, 1.098] | 10.55 / 15.77 |
| covariances × 1.5 | held | 5,805 | 4.384 [3.456, 5.307] | 4.207 ± 0.096 | 1.042 [0.958, 1.130] | [0.824, 1.265] | 10.50 / 15.77 |

- **True model.** Held-out ρ is 0.987, within 3 SE of 1.
- **Unbiasedness.** Over 100 held-out spike seeds, the spike term averages 5.7016 (seed SD 0.175) against a
  200,000-draw E of 5.7093 ± 0.0139 (z = −0.34).
- **Refit maps.** Training ρ is 1.061, which is +0.037 above the true model on the same draw; this is the size of
  pure in-sample optimism at 21,359 spikes. Held-out ρ is 0.998.
- **Covariances × 1.5.** Held-out ρ is 1.042, and held-out d2 is 10.50 against the model's 15.77, the misfit
  signature.
- **Other checks.** The d2 identity matches explicit Mahalanobis to 8.6e-16, and sampler |z| < 4 for every source.
- **Extra held-out seeds 102-105.** ρ is 1.054, 1.117, 1.058 and 1.093 (z +1.0 to +2.5).

The simulation's held-out reading interval is wide (about ±0.21). The real held-out intervals are narrower relative
to their distance from 1, and the real shortfall (ρ 0.42-0.47) is far outside the simulated true-model spread.

## Deviations and addenda (`RULE_ADDENDUM.md`, items 1-14)

Items 1-9 were written before any real-data number:
1. **Position route.** "As the Local state evaluates it" means the pr275 snapshot's route: `get_position_at_time`,
   `snap_off_track_positions`, the eigenmode spline design and float32 floored `glm_rates`, at the decode-bin
   centre. A package Local-predict check is added per shank.
2. **Rows.** Training rows are `train_mask`; running means ≥ 4 cm/s. The exposure-equals-dt assertion was relaxed to
   rtol 1e-3 plus sums within 1e-6, because of float64 edge jitter.
3. **E's Monte Carlo design.** Draws are stratified by source, with rows ∝ dt λ_s and marks ~ g_s. The count term is
   exact, and seeds are fixed per fold, shank and row set.
4. **Reading interval.** The interval used for labels combines S's block bootstrap with E's Monte Carlo error. The
   joint S-and-E block bootstrap is reported as secondary. The bootstrap seeds are listed.
5. **Unsupported rows.** Held-out rows outside the training support are kept, and an inside-support sensitivity is
   reported.
6. **Ambiguity bins.** Bins come from the joint argmax source at the tracked position; model samples use their
   source's bin.
7. **Calibration.** d2 and H are computed from mark-only responsibilities including the background.
8. **Trimming.** The top 0.1% is taken within each session's row set.
9. **Pooling.** Nats and seconds are summed over folds and shanks.

Items 10-14 were written at 18:20, after the RS58 fold-0 smoke run and before the other folds:
10. **Monte Carlo size.** 4,000 draws per source were kept: MC SE was 0.78 / 0.92 against S half-widths of 30 / 272
    on fold 0. Fold-0 ρ(training) was 1.1109 against 1.1075.
11. **Amplitude class.** No mean-waveform peak is stored for pca16 components and no new extraction was allowed, so
    the class comes from component_pruning's `med_amp_uV`.
12. **Part 2 definitions.** Partner, map correlation, coverage, mass and lost information are defined as above, with
    the background excluded.
13. **SFA03 shank table sources.** h comes from mixing_information, noise from farfield_structure and crosstalk
    from farfield_structure. contact_flags has no SFA03 outputs.
14. **Seeds** of the per-fold and per-shank intervals are given.

No threshold was changed and no addendum relaxes a reading.

## What was not done

- No fit of the decoding model, no state-space decode and no GPU job.
- No session other than `rs58_06_r3` and `sfa03_0904_08_r4_ca1` was loaded or listed, and no reserve session was
  touched.
- No mean-waveform extraction; the amplitude class rests on component_pruning's stored median peak amplitude.
- No separation of the held-out shortfall into map optimism, non-stationarity and non-local content.
- No package change, commit or edit to `priors/mixing_information/`.

## What the result leaves open

- How much of the still-row shortfall (ρ 0.15-0.31) is replay or other non-local content rather than model error.
- Whether the held-out count excess (5-9% more expected than observed spikes) reflects drift in firing rate or
  overfit rate maps at low-occupancy places, as in the RS58 fold-0 opening stretch.
- Why SFA03 fold 2 (ρ 0.14) and shank 12 (ρ 0.07) are so much lower than their neighbours.
- Whether the in-sample excess of 11-13% on training rows is mostly ordinary optimism. The simulation's +4% at 21,359
  spikes per shank is only a lower reference.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/priors/heldout_mark_information/`)

- `RULE.md`, `RULE.sha256`, `RULE_ADDENDUM.md`, `STATUS.md`, `run_all.sh`
- `scripts/hmlib.py`, `hmsim.py`, `hmfold.py`, `hmtable.py`, `crosscheck.py`
- `out/verdict.json`, `out/RESULTS_DRAFT.md`, `out/SIM_RESULTS.md`, `out/sim_verdict.json`, `out/sim/sim_results.json`
- `out/real/<session>_f<fold>.{npz,json}`, `out/crosscheck.txt`
- `logs/`, `markers/`
