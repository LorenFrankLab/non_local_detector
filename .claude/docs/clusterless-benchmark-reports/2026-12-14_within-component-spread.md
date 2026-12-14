# What is the spread of a probe-mixture component outside pca16: collisions, position-dependent sources or noise? (within_component, 2026-12-14)

This is a CPU diagnostic of the stored `thr60_pca16_probe_l10` fits (K=64, 60 µV, 16 PCA channels) on RS58
(`rs58_06_r3`), folds 0, 2 and 4, training rows only. There is no fit of the decoding model, no decode, no held-out
scoring and no GPU.

- Rule: `priors/within_component/RULE.md` (hash checked from `priors/`: OK, `02e01541…2cf317`).
- Addendum: `RULE_ADDENDUM.md`. Items 1-18 were written 2026-12-14 06:15:52 PST, after the simulation development
  runs and before any real-data quantity of this study. Item 19 was written 06:27:27 PST, after the fold-0 run and
  before folds 2 and 4 and the recorded table step (sha256 now `9e12e0a0…61f974c`).
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/within_component/`. Scripted tables: `out/RESULTS_DRAFT.md`,
  `out/verdict.json`; simulation: `out/SIM_RESULTS.md`, `out/sim_verdict.json`; per fold: `out/real/rs58_06_r3_f{0,2,4}.{npz,json}`.
- Inputs (clips, whitening, alignment, responsibilities, blocks) are those of `priors/clip_separation/`, reused
  read-only (addendum 1).

These folds were used for model selection in earlier work, so every number here is a diagnostic, not a confirmation.

**Quantities.** z is the noise-whitened clip (128 PCs, measured noise ≈ I). The in-space is the 16 pca16 coordinates
and the out-space q the other 112. X_out is the unmixed within-component out-space variance minus the bank noise
(trace; per noise dimension = /112), and C = X_out(isolated spikes) / X_out(all spikes). T is the cross-fitted
between-region variance of a component's unmixed out-space mean over 12 track regions, split into the part along
the gain direction (T_gain) and the rest (T_orth). **The information rate is an index: a Gaussian lower bound in three
directions (one for gain) that carries the unmixing's scale doubt, not a decoding gain.**

## Verdicts on the pre-stated readings

Target components: < 100 µV, a_k ≥ 0.25, ≥ 400 soft spikes per half. "Material" means a rate of at least 1% of
I_mark(ii) = 753.16 nats/s, i.e. 7.532 nats/s.

| scope | targets | reading 1: weighted median C | label | reading 2 sources: T_orth pooled / null 97.5% (p) | rate, nats/s (% of 753.2) | label | reading 2 gain: T_gain pooled / null 97.5% (p) | rate (%) | label |
|---|---|---|---|---|---|---|---|---|---|
| fold 0 (first reading) | 260 | 0.821 | **detected collisions do not explain it** | 271,298 / 14,557 (0.005) | 9.908 (1.315%) | **material** | 65,200 / 4,017 (0.005) | 4.239 (0.563%) | **amplitude change present but small** |
| fold 2 | 255 | 0.842 | **detected collisions do not explain it** | 228,075 / 16,662 (0.005) | 10.183 (1.352%) | **material** | 43,387 / 7,179 (0.005) | 4.022 (0.534%) | **amplitude change present but small** |
| fold 4 | 257 | 0.840 | **detected collisions do not explain it** | 332,040 / 15,022 (0.005) | 10.458 (1.389%) | **material** | 51,196 / 3,229 (0.005) | 4.650 (0.617%) | **amplitude change present but small** |
| folds 0, 2, 4 pooled | 772 | 0.838 | **detected collisions do not explain it** | 831,413 / 30,810 (0.005) | 10.183 (1.352%) | **material** | 159,783 / 8,052 (0.005) | 4.304 (0.571%) | **amplitude change present but small** |

- **The folds agree on every reading.** C is defined for 770 of 772 pooled targets; p = 0.005 is the floor (1/201):
  every observed statistic is above all 200 shifts.
- **Reading 3 (descriptive).** The share of target soft count with T_orth above its own null's 97.5th percentile is
  0.405 / 0.423 / 0.411 (folds 0 / 2 / 4); for T_gain it is 0.263 / 0.267 / 0.252. Nominal is 0.025; simulated
  single-source components gave 0.042 (orth) and 0.092 (gain).
- **Not tested.** 157 of 772 pooled targets are outside the null tests (117 with T undefined, fewer than 2 regions
  with ≥ 20 isolated spikes in both halves; 40 more undefined under some shift, addendum 19). They count as not above
  their null in reading 3; the rate keeps every target with T defined.

**What the verdict says (measured).** Most of a target component's out-space spread survives removing every spike
with another detection within 1 ms: isolated spikes keep a median 84% of the excess. The isolated spikes' unmixed
mean moves with position, outside the gain direction, well beyond the circular-shift null in every fold. By the
rule's index this movement is worth about 10 nats/s, 1.3-1.4% of the pooled mark information, just above the 1%
"material" line; the amplitude-change part is about 4.3 nats/s (0.57%).

**What it does not say (inferred, not tested).**

- The rate is an index on the unmixed scale. It is not a decoding gain and it does not say a decoder could recover it.
- The "material" label is near its threshold. Two post hoc checks (below) bring it to 1.08-1.15% (simulated index
  bias) or below 1% (without the top 10 components of a fold).
- Position-dependence of the unmixed mean need not be a second neuron. Drift that coincides with where the animal is
  in a 60 s block, or position-dependent firing-rate changes that alter waveform shape (bursts, adaptation), would
  read the same; neither was tested.

**Unknown.** Whether the real unmixing is as unbiased as the simulated one is not determined. Real M matrices are
far worse conditioned (cond 340 to 1.1e4 on isolated spikes, against 6-10 in the simulation).

### Post hoc checks of the rate (not pre-stated readings; computed after the tables)

| check | fold 0 | fold 2 | fold 4 | pooled |
|---|---|---|---|---|
| rate (rule) | 9.908 | 10.183 | 10.458 | 10.183 |
| minus simulated index bias (0.0030 nats per isolated target spike) | 8.15 (1.08%) | 8.31 (1.10%) | 8.68 (1.15%) | 8.38 (1.11%) |
| share of the rate from the top 10% of components | 0.48 | 0.52 | 0.49 | |
| share from the top 10 components | 0.30 | 0.36 | 0.30 | |
| rate without the top 10 components | 6.91 (0.92%) | 6.53 (0.87%) | 7.32 (0.97%) | |
| largest single shank's rate (shank) | 1.56 (e5) | 1.59 (e5) | 2.33 (e5) | |

- **The simulated bias does not change the label.** The correction uses every isolated target spike, including
  components with T undefined, so it slightly overstates the bias.
- **The rate is spread over shanks but concentrated in components.** No shank gives more than a quarter of it. Half
  comes from a tenth of the components, and the fold-0 top contributors have T_orth 12-16 against a null 97.5th
  percentile of about 1.

## Components that are one sorted unit show the same position dependence (added by the coordinating session)

This is a post hoc check on the stored per-fold outputs (`posthoc/single_unit_check.py`, `posthoc/single_unit_purity.py`
and their `.txt` outputs in the server folder). It is not a pre-stated reading. "Single-unit" components are the
like-for-like set below: at least 80% of the component's soft count carries one passing sorted unit's label. The
script reproduces the recorded target figures (share above own null 0.413, rates 9.908 / 10.183 / 10.458).

| set (folds pooled) | components (tested) | share of tested above own null, T_orth | soft-count-weighted share | median T_orth | median index, nats per spike |
|---|---|---|---|---|---|
| target: < 100 µV, a_k ≥ 0.25 | 772 (615) | 0.454 | 0.413 | 0.227 | 0.0096 |
| single-unit ≥ 0.80 | 422 (347) | 0.519 | 0.583 | 0.161 | 0.0084 |
| single-unit ≥ 0.95 | 291 (252) | 0.583 | 0.650 | 0.154 | 0.0095 |
| single-unit ≥ 0.995 | 93 (93) | 0.667 | | 0.161 | 0.0114 |
| single-unit 0.80 to 0.90 | 36 (36) | 0.306 | | 0.165 | 0.0087 |

- **Measured.** Components that are almost entirely one sorted unit move with position as often as the targets, and
  by a similar amount per spike. The size of the movement does not fall as purity rises: the rank correlation of
  T_orth with the impurity (1 − dominant share) is 0.07 (p 0.21, 347 components). The share above the null rises
  with purity because purer components have more isolated spikes (median 6,026 at ≥ 0.995 against 1,354 at 0.80 to
  0.90; rank correlation of the count with the null z-score 0.44).
- **Inferred.** A second sorted unit with a different rate map is not what reading 2 detects in most components. The
  rule named that reading "sources"; the test is of position dependence, and the label should be read that way.
  What remains is a change of one unit's waveform with position (bursts and rate-dependent shape inside the place
  field, or drift that tracks position), position-dependent undetected collisions, or sorter merges that the labels
  cannot show. None of these was separated.
- **Limit.** Sorted labels are not ground truth, and the single-unit set is larger in amplitude than the targets
  (51 of 422 are targets).

## Part 1: excess spread (measured)

Quantiles 10 / 25 / 50 / 75 / 90 over target components, with the soft-count-weighted median in brackets.

| quantity | fold 0 | fold 2 | fold 4 | pooled |
|---|---|---|---|---|
| X_in per noise dimension | 1.35 / 2.03 / 3.46 / 7.74 / 11 (2.72) | 1.33 / 1.96 / 3.21 / 7.74 / 11.4 (2.44) | 1.16 / 1.98 / 3.53 / 7.2 / 11 (2.55) | 1.23 / 2.0 / 3.44 / 7.66 / 11.2 (2.56) |
| X_out(all) per noise dimension | 0.527 / 0.824 / 1.23 / 1.94 / 2.77 (1.08) | 0.492 / 0.786 / 1.19 / 1.9 / 2.95 (0.985) | 0.5 / 0.803 / 1.17 / 1.88 / 2.77 (1.08) | 0.507 / 0.799 / 1.19 / 1.91 / 2.84 (1.06) |
| X_out(isolated) per noise dimension | 0.439 / 0.679 / 1.01 / 1.55 / 2.16 (0.91) | 0.402 / 0.646 / 0.981 / 1.48 / 2.15 (0.847) | 0.432 / 0.684 / 0.998 / 1.42 / 2.12 (0.912) | 0.427 / 0.673 / 0.996 / 1.47 / 2.16 (0.893) |
| C | 0.651 / 0.733 / 0.819 / 0.893 / 0.96 (0.821) | 0.656 / 0.754 / 0.841 / 0.892 / 0.962 (0.842) | 0.667 / 0.758 / 0.841 / 0.897 / 0.943 (0.840) | 0.657 / 0.749 / 0.836 / 0.894 / 0.955 (0.838) |
| participation ratio (rule, of 112) | 7.29 / 13.5 / 28.4 / 40.1 / 51.4 (33.6) | 6.05 / 12.8 / 26.9 / 42.4 / 52.9 (33.9) | 6.66 / 14.5 / 27.9 / 43.4 / 53.6 (32.7) | 6.36 / 13.7 / 27.8 / 42 / 52.9 (33.3) |
| participation ratio (cross-fitted) | 15.9 / 31.3 / 46 / 59.2 / 70.8 (48.7) | 12.9 / 25.9 / 44.9 / 58.8 / 68.1 (48.9) | 17.9 / 29.9 / 45.6 / 59.9 / 68.8 (48.3) | 15.2 / 28.8 / 45.6 / 59.5 / 69.1 (48.6) |
| share of isolated excess along the gain direction | 0.0017 / 0.0076 / 0.0123 / 0.0239 / 0.0592 (0.0112) | 0.0007 / 0.0062 / 0.0124 / 0.0228 / 0.0598 (0.0115) | 0.0000 / 0.0073 / 0.0119 / 0.0218 / 0.0475 (0.0112) | 0.0010 / 0.0070 / 0.0123 / 0.0231 / 0.0544 (0.0114) |
| collided share of soft count | 0.297 / 0.418 / 0.611 / 0.78 / 0.882 (0.559) | 0.267 / 0.398 / 0.588 / 0.792 / 0.888 (0.538) | 0.291 / 0.418 / 0.593 / 0.778 / 0.888 (0.564) | 0.286 / 0.41 / 0.594 / 0.781 / 0.887 (0.555) |
| double-detection share | 0.005 / 0.009 / 0.022 / 0.048 / 0.14 (0.021) | 0.005 / 0.009 / 0.022 / 0.053 / 0.139 (0.020) | 0.005 / 0.009 / 0.023 / 0.047 / 0.156 (0.022) | 0.005 / 0.009 / 0.022 / 0.051 / 0.145 (0.021) |
| |gain vector| from the zero clip (noise SD) | 2.01 / 2.5 / 3.22 / 4.15 / 4.99 | 2.01 / 2.47 / 3.14 / 4.11 / 5.2 | 1.99 / 2.44 / 3.1 / 4.13 / 5.17 | 2 / 2.48 / 3.15 / 4.14 / 5.13 |

- **The out-space excess is about one noise variance per dimension.** It is spread over many directions:
  cross-fitted PR near 49 of 112. The gain direction holds 1.1% of it, close to the 0.9% (1/112) of a random
  direction.
- **The in-space excess (2.6 per dimension) exceeds the out-space one.** It is the stored covariance, so it is on
  the fit's scale, not the unmixing's.
- **The unmixed isolated covariance is often not positive definite.** This holds for 516 of 772 pooled targets
  (median 30 of 112 negative eigenvalues of the excess). Traces use eigenvalues as they come (addendum 6), so these
  are sampling noise in a near-noise-level excess, not clipped.
- **The plug-in PR is biased low at these counts.** It gives 0.2-0.3 for a one-direction excess in the simulation;
  the cross-fitted PR gives 0.5-1.3 there. A one- or two-direction excess would not read 45.

### Contrast sets (no reading), pooled folds

| set | components | weighted median C | weighted median X_out(isolated)/112 | collided share | T_orth pooled / null 97.5% | rate, nats/s (%) | T_gain pooled / null 97.5% | gain rate | share above own null (orth / gain) |
|---|---|---|---|---|---|---|---|---|---|
| target: < 100 µV, a_k ≥ 0.25 | 772 | 0.838 | 0.893 | 0.555 | 831,413 / 30,810 | 10.183 (1.352%) | 159,783 / 8,052 | 4.304 | 0.413 / 0.261 |
| ≥ 100 µV, a_k ≥ 0.25 | 189 | 0.806 | 0.988 | 0.530 | 134,416 / 11,278 | 1.952 (0.259%) | 7,071 / 2,325 | 0.590 | 0.472 / 0.252 |
| < 100 µV, a_k < 0.25 | 422 | 0.856 | 0.431 | 0.287 | 873,915 / 27,152 | 11.365 (1.509%) | 184,719 / 6,586 | 4.076 | 0.639 / 0.462 |
| ≥ 100 µV, a_k < 0.25 | 263 | 0.807 | 0.503 | 0.346 | 487,760 / 17,293 | 6.190 (0.822%) | 117,104 / 6,267 | 2.934 | 0.635 / 0.494 |

- **Every set reads the same way.** C is 0.80-0.86 and T_orth and T_gain exceed their nulls (p 0.005), in each fold
  as well (`out/RESULTS_DRAFT.md`).
- **Low-a_k components have position-dependent means more often.** Their share above their own null is 0.64 against
  0.41-0.47, though their excess is half the size. Their rate is as large as the targets' (a rate sums over spikes,
  and they have many).

## Part 2: position dependence (measured)

| quantity (target, pooled) | 10% | 25% | 50% | 75% | 90% | weighted median | n |
|---|---|---|---|---|---|---|---|
| T_orth | -0.070 | 0.055 | 0.248 | 0.866 | 2.38 | 0.142 | 655 |
| T_gain | -0.023 | -0.0005 | 0.015 | 0.067 | 0.292 | 0.008 | 655 |
| T_orth / bootstrap SE | -0.24 | 0.28 | 0.92 | 2.13 | 3.86 | 0.95 | 655 |
| bootstrap SE / shift-null SD of T_orth | 1.37 | 1.52 | 1.72 | 2.00 | 2.34 | 1.73 | 617 |
| information index, orthogonal (nats per spike) | 0 | 0.0028 | 0.0096 | 0.024 | 0.055 | 0.0076 | 655 |
| information index, gain (nats per spike) | 0 | 0 | 0.0038 | 0.012 | 0.035 | 0.0026 | 655 |
| regions used | 0 | 6 | 12 | 12 | 12 | 12 | 772 |

| fold | targets | T undefined | not tested (item 19) | null mean (orth) | null mean (gain) |
|---|---|---|---|---|---|
| 0 | 260 | 37 | 53 | 1,757 | 287 |
| 2 | 255 | 45 | 56 | 2,711 | 520 |
| 4 | 257 | 35 | 48 | 2,318 | 474 |
| pooled | 772 | 117 | 157 | 6,786 | 1,280 |

- **The bootstrap SE to null SD ratio matches the simulation.** It is 1.73 here and 1.81 there, where the null was
  15-20% too narrow (addendum 15). A null too narrow by that much would not change any reading: the observed pooled
  statistics are 14-27 times the null's 97.5th percentile (T_orth) and 6-20 times (T_gain).
- **The median target is near its null.** Its T_orth is about 0.2; the rate and the pooled statistic are driven by a
  minority of components (post hoc table above).

## Part 3: sorted labels (measured, descriptive)

Target components holding ≥ 2 passing sorted units with ≥ 100 isolated soft spikes each. Quantiles 10 / 25 / 50 / 75 / 90.

| scope | pairs (components) | label-based D_out² (cross-fitted) | unmixed excess along the unit difference | two-unit prediction p1 p2 / (p1 + p2) D² | median excess / prediction | map correlation < 0.8 | median p1 + p2 |
|---|---|---|---|---|---|---|---|
| fold 0 | 62 (26) | 2.87 / 9.53 / 105 / 282 / 423 | 1.49 / 4.07 / 9.55 / 15.6 / 25.4 | 0.242 / 0.607 / 3.8 / 8.09 / 13.4 | 2.34 (n 57) | 0.661 | 0.162 |
| fold 2 | 80 (27) | 2.9 / 32.1 / 145 / 240 / 312 | 1.64 / 3.61 / 7.76 / 15.7 / 29.8 | 0.23 / 1.84 / 3.05 / 5.53 / 8.88 | 3.19 (n 77) | 0.725 | 0.149 |
| fold 4 | 53 (22) | 1.9 / 5.83 / 184 / 303 / 480 | 2 / 3.72 / 9.38 / 21.5 / 38.7 | 0.191 / 0.591 / 5.8 / 9.17 / 14.5 | 2.58 (n 50) | 0.698 | 0.199 |
| pooled | 195 (75) | 2.67 / 18.7 / 142 / 269 / 428 | 1.7 / 3.71 / 9.15 / 18.5 / 33.8 | 0.21 / 0.646 / 3.92 / 7.6 / 11.4 | 2.80 (n 184) | 0.697 | 0.164 |

- **Measured.** 75 of the 772 targets hold two or more well-populated sorted units. The units are often far apart in
  the out-space (median label D² 142) and usually have different maps (70% of pairs below 0.8). The two units are
  only 16% of the component's isolated soft count at the median.
- **Inferred.** The unmixed excess along the unit difference is 2.8 times what the two units' mean difference alone
  would add. The rest of the component, mostly unsorted spikes, also spreads along that direction.

## Like-for-like scale check (measured, descriptive)

Components ≥ 80% one passing unit with ≥ 400 soft spikes per half (addendum 17).

| scope | components (target, < 100 µV) | X_out(isolated)/112 unmixed | same from labelled spikes | median ratio | along the gain direction: unmixed / labels / median ratio | Spearman (X) |
|---|---|---|---|---|---|---|
| fold 0 | 138 (21, 50) | 0.812 | 0.632 | 1.27 | 1.062 / 1.167 / 0.90 | 0.59 |
| fold 2 | 149 (14, 47) | 0.734 | 0.652 | 1.14 | 0.949 / 1.291 / 0.85 | 0.56 |
| fold 4 | 135 (16, 46) | 0.736 | 0.632 | 1.23 | 1.009 / 1.133 / 0.90 | 0.54 |
| pooled | 422 (51, 143) | 0.751 | 0.633 | 1.20 | 1.011 / 1.179 / 0.89 | 0.56 |

- **On spreads the two scales differ by 20%, not by 2.3×.** clip_separation's Part B found unmixed separations 2.3-2.4×
  the label-based ones; for within-component variance the unmixed value is 1.20× the labels' in every fold, and
  0.89× along the gain direction.
- **Inferred.** Sorter errors widen label spreads and the unit's spikes outside the component are included, so the
  labels are not a ground truth. The check is on mostly well-sorted, partly high-amplitude components (51 of 422 are
  targets), so applying the ratio to the target set is an extrapolation.

## Collisions per shank (measured)

Share of the fold's training events with another detection on the same shank within 1.0 ms (all detections of the
shank, training and held-out, kept or not). In brackets: within 83 µs (double detections).

| fold | e0 | e1 | e2 | e3 | e4 | e5 | e6 | e7 | e8 | e9 | e10 | all |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.259 (0.011) | 0.287 (0.015) | 0.445 (0.020) | 0.383 (0.062) | 0.462 (0.020) | 0.664 (0.037) | 0.568 (0.101) | 0.574 (0.018) | 0.353 (0.016) | 0.376 (0.007) | 0.517 (0.020) | 0.493 |
| 2 | 0.265 (0.011) | 0.287 (0.014) | 0.445 (0.020) | 0.383 (0.064) | 0.456 (0.020) | 0.660 (0.037) | 0.566 (0.100) | 0.575 (0.017) | 0.354 (0.016) | 0.378 (0.007) | 0.515 (0.020) | 0.492 |
| 4 | 0.264 (0.011) | 0.286 (0.014) | 0.446 (0.021) | 0.385 (0.066) | 0.456 (0.019) | 0.661 (0.036) | 0.567 (0.098) | 0.576 (0.017) | 0.356 (0.016) | 0.379 (0.007) | 0.516 (0.020) | 0.493 |

- About half of all training events have a neighbour within 1 ms; double detections are 1-10% (highest on e6, e3).
- Target components are more collided than the shank average (weighted median 0.555), low-a_k components less (0.29-0.35).

## Checks (measured; all 33 fold × shank runs)

| check | result |
|---|---|
| alignment, z spike to EM event | 0 unmatched on every shank; every spike in its support bracket |
| pca16 recomputed from z vs stored marks | max error 8.7e-6 to 5.2e-5 |
| fit whitened marks vs z16 | max error ≤ 1.2e-4 |
| B row space inside W | 1.000000 on every shank and fold |
| responsibilities vs mixing_information | max relative 4.4e-8 |
| in-space consistency (stop rule 0.05) | worst 0.0167 (fold 0) |
| this study's all-training unmixed means vs `cslib.unmix` | asserted equal on every shank |
| bank out-space trace (112 = I) | 105-111 |
| cond M, isolated, all training | 340 to 1.1e4 (simulation 6-10) |
| region M cond | median 27-130, max 82-435 (simulation max 55-171) |
| inactive (component, half, region) cells | 409-993 of about 1,540 per shank |
| norm of the zero clip in the out-space | 1.2-3.1 noise SD |

## Simulation (measured; `out/SIM_RESULTS.md`)

One simulated shank goes through `wclib.analyse_shank`, the function the real folds call. It uses 128 whitened
dimensions with identity noise, the real fold-0 exposure, blocks, position series, shifts and regions, and stored
shank-5 rate maps; 10 replicates, 200 bootstrap resamples, 200 shifts. **Overall: PASS, 87 of 87 checks.**

| case | design | C (median over replicates) | reading 1 (pooled) | T_orth above own null | T_orth pooled / null 97.5%: label | T_gain above own null | T_gain pooled / null 97.5%: label |
|---|---|---|---|---|---|---|---|
| (a) | one source | undefined in 7 of 10 (X_out ≈ 0) | not meaningful (C defined 3 of 10) | 1/10 | 439 / 738: absent | 1/10 | 40 / 72: absent |
| (b) | two sources, different maps, out-space 2 SD apart | 1.03 | do not explain it | 10/10 | 18,534 / 712: present | 4/10 | 280 / 56: present |
| (c) | as (b), one map | 1.02 | do not explain it | 0/10 | -555 / 553: absent | 0/10 | -69 / 58: absent |
| (d) | 30% detected collisions | 0.008 | **make most of the spread** | 2/10 | 63 / 784: absent | 0/10 | -28 / 67: absent |
| (e) | as (d), collider not detected | 0.96 | do not explain it | 10/10 | 14,269 / 725: present | 7/10 | 500 / 69: present |
| (f) | gain falls 30% with rate | 1.33 (X_out ≈ 0) | not meaningful | 1/10 | 102 / 433: absent | 10/10 | 2,174 / 80: present |

Labels "present" are "present but small" on the rate: one simulated component is a small share of 753.2 nats/s, so
the simulation checks detection, not the size label.

- **Per-replicate checks.** (a) X_out(all) and X_out(isolated) are within 3 SE of 0 and C undefined or within 3 SE of 1.
  (b) T_orth is above its null and within 3 SE of the truth (residuals -1.2 to +1.8 SE). (d) C ≤ 1/3 (−0.09 to 0.14).
  (f) T_gain is above its null in every replicate.
- **Index accuracy (b).** Index / truth is 0.78-1.11 over the ten replicates, after the quarter cross-fit
  (addendum 13).
- **Gain direction.** The cosine with the truth is 0.993-0.998 (case f).
- **Leakage between the parts.** A position-dependent source also raises T_gain (b: 4/10, e: 7/10 above their null),
  so a real T_gain above its null is not by itself an amplitude change.
- **An undetected collider reads as a source (e).** This is the rule's anticipated limit: reading 1 sees only
  detected collisions.
- **Null calibration.** Single-source components exceed their own null in 5 of 120 (orth, 4.2%) and 11 of 120 (gain,
  9.2%), against a nominal 2.5%. The addendum's development figure was 6.2% (orth). The index bias where nothing
  depends on position is 0.0030 (orth) and 0.0012 (gain) nats per spike.
- **Runtime.** 100 s.

## Addenda (summary; full text in `RULE_ADDENDUM.md`)

- **1-2, inputs and sets.** clip_separation's inputs and code are reused read-only, and the target and contrast sets
  are defined with the 400-per-half count over all training spikes.
- **3, collisions.** The nearest other detection among all cache rows of the shank decides; double detections
  (≤ 83 µs) count as collided and are reported separately.
- **4-7, Part 1.** These fix the unmixing (exact inverse, active rule ≥ 1), the X and C estimators and their
  bootstrap, and the PR. The PR uses eigenvalues as they come, with the cross-fitted PR beside it. The gain direction
  is taken from the zero clip, not the training mean.
- **8-12, Part 2.** These define the 12 regions per track edge [1, 1, 6, 2, 2], the region-wise unmixing and the
  T split. The shift null uses 200 shifts, d_min 20 s and one set per fold shared by all shanks; pooling and readings
  follow.
  - MIN_CELL = 20 was chosen on the simulation. 50 and 100 lost power on (f), and 100 read (a) and (d) as present.
- **13, the information index.** b is cross-fitted between block quarters of the other half.
  - An earlier development version reused the H1 data that chose the directions and put the index 2-26% above the
    truth.
- **14-15, the simulation's design and checks.** They include the null-calibration finding (shift null about 15-20%
  too narrow), which is reported and not corrected.
- **16-17, Part 3 and the scale check.**
- **18, run order and cores.**
- **19 (after the fold-0 run, before folds 2 and 4 and the recorded tables), "tested" components.**
  - The cause: 16 fold-0 targets had T defined in the data but undefined in some shifts, which made the pooled null NaN.
  - The fix: null tests and reading-3 exceedance use only components with T defined in the data and in all 200
    shifts; the rate keeps every component with T defined.
  - Disclosure: a development table (`dev/table0/`, not the record) had printed the fold-0 labels with NaN nulls
    before this item was written.

## Run notes

- **Runtime and memory.** The simulation took 100 s and the fold-0 checks-only run 110 s (4.3 GB). Fold 0 took
  392 s wall clock; folds 2 and 4 took 404 s and 431 s, run in parallel. The tables took 4 s. Max RSS was 4.3 GB per
  fold.
  - One shank took 23-52 s, of which the 200-shift null was 13-28 s (one shift 0.10-0.19 s), so no reduction of the
    null was needed.
- **Cores.** Cores 20-31 were idle at 05:38 PST and used (fold 0 and fold 2 on 20-23, fold 4 on 24-27, tables on
  28-31). About 2-14% load from other users appeared on them around 06:28.
- **Environment.** Runs used CPU only (`JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=`), taskset, nice 19, ionice idle
  and 4 BLAS/OMP threads. The runs went in tmux `within_component` through the idempotent `run_all.sh` (launches
  recorded in `STATUS.md`).

## What was not done

- No fit of the decoding model, no decode, no held-out scoring, no GPU.
- No session other than `rs58_06_r3` was loaded, listed or computed on, including the final-check reserve.
- No correction for the simulated null miscalibration, the index bias or the unmixed scale was applied to the
  readings. The rate checks above are post hoc.
- Drift, burst-related shape change and other position-correlated non-source causes of T_orth were not separated.
- No package change, no commit.

## Open questions

- Is the position-dependent out-space mean drift that tracks position within blocks, rate-dependent shape change or
  position-dependent undetected collisions? The single-unit check argues against a second sorted unit.
- Does a rate near 1.3% of the mark information survive a correction for the unmixing's scale and conditioning
  (cond M up to 1e4 on real data, 10 in the simulation)?
- How much of the spread do undetected collisions make, which reading 1 cannot see (simulation case e)?
- Does the reading hold in a second session?
