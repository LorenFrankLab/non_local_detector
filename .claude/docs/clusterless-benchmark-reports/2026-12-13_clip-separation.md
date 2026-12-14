# Does the part of the clip that pca16 discards separate the components the probe mixture confuses? (clip_separation, 2026-12-13)

This is a CPU diagnostic of the stored `thr60_pca16_probe_l10` fits (K=64, 60 µV, 16 PCA channels) on RS58
(`rs58_06_r3`), folds 0, 2 and 4, training rows only. There is no fit of the decoding model, no decode, no held-out
scoring and no GPU.

- Rule: `priors/clip_separation/RULE.md` (hash checked from `priors/`: OK, `f8e6caf9…9476`).
- Addendum: `RULE_ADDENDUM.md`. Items 1-24 were written 2026-12-13 19:29 PST, after the simulation and the fold-0
  checks-only run and before any rule quantity. Item 25 was written 2026-12-14, after the failed fold-0 run and
  before its rerun (sha256 now `26d6d81f…f090bf7`).
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/clip_separation/`. Scripted tables: `out/RESULTS_DRAFT.md`,
  `out/verdict.json`; simulation: `out/SIM_RESULTS.md`, `out/sim_verdict.json`.

These folds were used for model selection in earlier work, so every number here is a diagnostic, not a confirmation.

**Quantities.** z is the noise-whitened clip (128 PCs, measured noise = I). The in-space is the 16 pca16 coordinates
and the out-space the other 112. E_in² and E_out² are squared separations of a pair of components in units of their
real within-component spread; E_out² is cross-fitted over interleaved 60 s block halves and unmixed with the fit's
responsibilities. **R = 1 − Φ(−E_full/2)/Φ(−E_in/2) is an index of how much a pair's confusion could fall (two
equal-weight Gaussian classes, position ignored), not a decoding gain.**

## Verdicts on the pre-stated readings

Share = share of target ambiguity mass in pairs with R ≥ 0.25 and the bootstrap 2.5th percentile of E_out² above 0.
Labels: share ≥ 1/3 "the projection limits a substantial part"; ≤ 0.10 "noise-limited"; otherwise mixed.

| scope | class | target pairs | share | label | mass-weighted median f | median E_full/E_in | pairs with a floor hit |
|---|---|---|---|---|---|---|---|
| fold 0 (first reading) | all | 161 | 0.465 | **The projection limits a substantial part** | 0.632 | 1.374 | 18 |
| fold 0 | < 100 µV | 141 | 0.474 | **The projection limits a substantial part** | 0.626 | 1.373 | 16 |
| fold 0 | ≥ 100 µV | 20 | 0.405 | **The projection limits a substantial part** | 0.651 | 1.374 | 2 |
| folds 0, 2, 4 pooled | all | 496 | 0.503 | **The projection limits a substantial part** | 0.637 | 1.361 | 73 |
| pooled | < 100 µV | 415 | 0.505 | **The projection limits a substantial part** | 0.650 | 1.334 | 64 |
| pooled | ≥ 100 µV | 81 | 0.494 | **The projection limits a substantial part** | 0.622 | 1.455 | 9 |

- **Every fold gives the same label in every class.** Shares are 0.465 / 0.551 / 0.492 (all), 0.474 / 0.544 /
  0.498 (< 100 µV) and 0.405 / 0.585 / 0.459 (≥ 100 µV) for folds 0 / 2 / 4.
- **The bank-measured noise floor changes nothing.** Every share and label is identical with u'C_bank u in place
  of the floor of 1 (addendum 12).
- **No target pair is unstable or undefined.** No target pair involves an unstable unmixed count (VIF > 10 or
  n_eff < 100), none has an undefined resample, and none lacks an amplitude class.
- **B's row space lies in W.** Its share is 1.000000 on every shank and fold, above the rule's 0.99.

**What the verdict says (measured).** By the rule's estimator, half of the target ambiguity mass sits in
different-map pairs whose out-space separation would cut the two-class confusion index by a quarter or more. The
median target pair has E_in² 2.42 and E_out² 1.37, and every one of the 496 target pairs has an E_out² interval
above 0. Low- and high-amplitude components read the same.

**What it does not say (inferred, not tested).** Part B points the other way on the size of E_out². For components
that are ≥ 80% one sorted unit, unmixed E_out² is a median 2.3-2.4× the label-based value in every fold. That is the
opposite sign to the simulation's bias (the estimator is biased low there). If the label-based scale were the
truth, the verdict would not survive (post hoc sensitivity below).

**Unknown.** Which of the two scales is right on real data is not determined here. Sorter errors pull label means
together and widen label spreads, which shrinks the label-based E_out². A violation of the unmixing's
independence assumption beyond the simulated gain inflates the unmixed one.

### Post hoc sensitivity (not a pre-stated reading; computed after the tables)

Pooled target pairs, with E_out² divided by c and R recomputed (the E_out² interval condition holds for all pairs).

| c | 1 (rule) | 1.5 | 2 | 2.3 | 2.4 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| share with R ≥ 0.25 | 0.503 | 0.316 | 0.176 | 0.141 | 0.104 | 0.051 | 0.032 |

- **The label threshold falls near c = 1.5.** The share drops below 1/3 there. At Part B's median ratio (2.3-2.4)
  it is 0.10-0.14, at the edge of "noise-limited".
- **Part B's ratio comes from pairs of well-sorted, mostly high-amplitude components.** These are not the target
  pairs, so applying it to them is an extrapolation.

### Neither space is limited by measured noise (added by the coordinating session from `out/real/*.npz`)

Computed after the tables, not a pre-stated reading. Pair selection here is a_k ≥ 0.25, map correlation < 0.8 and at
least 400 soft spikes of k in each half, which gives 533 pairs against the table's 496; medians agree with the
table to within 6%.

| quantity (target pairs, folds pooled) | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| in-space: squared separation against noise / against real spread (D_in² / E_in²) | 2.7 | 4.0 | 6.6 | 13.9 | 23.8 |
| out-space: D_out² / E_out² | 2.1 | 2.8 | 4.7 | 9.8 | 17.5 |
| unmixed out-space variance of k along the separating direction (noise = 1) | 1.3 | 2.1 | 3.8 | 7.9 | 14.6 |
| share of k's spikes from its most common passing sorted unit | 0.00 | 0.01 | 0.08 | 0.27 | 0.94 |

- Along the direction that separates a confused pair, the components are a median 6.6 times wider than the measured
  noise inside pca16 and 4.7 times wider outside it. So the confusion is set by the spread of the components, not by
  noise, in both spaces; "noise-limited" in the rule's labels names the wrong limit.
- The confused components are not units: the median target component takes 8% of its spikes from any one passing
  sorted unit (5% below 100 µV).
- Inferred, not tested: an inflated unmixed variance is the one trace that simulation case (5) leaves when a
  component holds several sources. The excess could equally be collisions with other spikes, which the findings doc
  reports as 78-84% of a sorted unit's variation beyond noise. This study cannot tell the two apart.

### How this relates to earlier results

- **The out-space signal is not specific to confused pairs (measured).** Contrast rows have similar shares:
  same-map pairs 0.509 pooled, low-ambiguity pairs (a_k < 0.25) 0.385. The discarded part of the clip separates
  component pairs in general, at about the same rate whether or not the fit confuses them.
- **The separation is waveform shape, not the reference (measured).** For the 252 pooled pairs with R ≥ 0.25, the
  shank-uniform direction holds 0.163 of D_out², and only 2 of 252 pairs exceed 0.5. The findings doc ties the far
  mean on RS58 to the software reference seen through the threshold (rule, Part C).
- **The earlier pca16 result is a different quantity.** The findings doc records that pca16 keeps 0.61 of the
  clip's position-related signal at 60 µV. The mass-weighted median f here (0.64) is the in-space share of a pair's
  noise-referenced squared separation, so the two numbers are not directly comparable.

## Part A: per fold and pooled (measured)

| scope | class | target pairs | mass (soft spikes) | share | label | median f | median E_full/E_in | floor hits | share, bank floor |
|---|---|---|---|---|---|---|---|---|---|
| fold 0 | all | 161 | 344,081 | 0.465 | projection limits | 0.632 | 1.374 | 18 | 0.465 |
| fold 0 | < 100 µV | 141 | 300,381 | 0.474 | projection limits | 0.626 | 1.373 | 16 | 0.474 |
| fold 0 | ≥ 100 µV | 20 | 43,700 | 0.405 | projection limits | 0.651 | 1.374 | 2 | 0.405 |
| fold 2 | all | 167 | 353,515 | 0.551 | projection limits | 0.591 | 1.388 | 27 | 0.551 |
| fold 2 | < 100 µV | 134 | 290,151 | 0.544 | projection limits | 0.668 | 1.339 | 24 | 0.544 |
| fold 2 | ≥ 100 µV | 33 | 63,364 | 0.585 | projection limits | 0.548 | 1.461 | 3 | 0.585 |
| fold 4 | all | 168 | 365,497 | 0.492 | projection limits | 0.655 | 1.328 | 28 | 0.492 |
| fold 4 | < 100 µV | 140 | 310,883 | 0.498 | projection limits | 0.655 | 1.328 | 24 | 0.498 |
| fold 4 | ≥ 100 µV | 28 | 54,614 | 0.459 | projection limits | 0.791 | 1.389 | 4 | 0.459 |
| pooled | all | 496 | 1,063,092 | 0.503 | projection limits | 0.637 | 1.361 | 73 | 0.503 |
| pooled | < 100 µV | 415 | 901,414 | 0.505 | projection limits | 0.650 | 1.334 | 64 | 0.505 |
| pooled | ≥ 100 µV | 81 | 161,678 | 0.494 | projection limits | 0.622 | 1.455 | 9 | 0.494 |

"Projection limits" abbreviates "The projection limits a substantial part". Medians of f and E_full/E_in are
mass-weighted. A floor hit is any of the pair's four unmixed variances below 1 before flooring.

**Contrast rows, pooled (no reading).**

| class | set | pairs | mass | share | median f | median E_full/E_in | floor hits |
|---|---|---|---|---|---|---|---|
| all | same map, a_k ≥ 0.25 | 422 | 866,990 | 0.509 | 0.661 | 1.331 | 27 |
| all | a_k < 0.25 | 601 | 438,075 | 0.385 | 0.623 | 1.307 | 65 |
| < 100 µV | same map, a_k ≥ 0.25 | 320 | 690,376 | 0.546 | 0.646 | 1.355 | 24 |
| < 100 µV | a_k < 0.25 | 382 | 280,217 | 0.426 | 0.605 | 1.315 | 54 |
| ≥ 100 µV | same map, a_k ≥ 0.25 | 102 | 176,614 | 0.367 | 0.741 | 1.260 | 3 |
| ≥ 100 µV | a_k < 0.25 | 219 | 157,858 | 0.312 | 0.709 | 1.277 | 11 |

Per-fold contrast rows are in `out/RESULTS_DRAFT.md`; fold shares range 0.445-0.557 (same map) and 0.360-0.428
(a_k < 0.25).

**Target pairs, pooled distribution.**

| quantity | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| E_in² | 0.577 | 1.31 | 2.42 | 4.05 | 5.73 |
| D_out² (cross-fitted, noise units) | 1.45 | 3.58 | 6.83 | 13.9 | 28.6 |
| E_out² | 0.394 | 0.786 | 1.37 | 2.40 | 3.78 |
| E_out² bootstrap 2.5% | 0.247 | 0.573 | 1.11 | 1.94 | 3.18 |
| R | 0.110 | 0.161 | 0.255 | 0.366 | 0.485 |
| f | 0.380 | 0.538 | 0.680 | 0.814 | 0.884 |
| E_full/E_in | 1.11 | 1.19 | 1.28 | 1.46 | 1.60 |
| soft count of k (smaller half) | 788 | 1,230 | 2,000 | 3,290 | 5,420 |
| a_k | 0.280 | 0.315 | 0.379 | 0.464 | 0.526 |

- **R ≥ 0.25 decides the label.** 252 of 496 target pairs have R ≥ 0.25 and all 496 have an E_out² interval above
  0, so R alone decides every pair. The median R (0.255) sits on the threshold.
- **Real spread is wider than noise.** On fold 0, the median unmixed variance along u is 3.6 (noise = 1) for both
  members, so E_out² is a fifth of D_out².
- **Spot checks (fold 0) agree with the median picture.** Lowest-R pairs have E_in² 0.08-0.45, E_out² ≈ 0.1 and
  R 0.03-0.06. Median pairs have R ≈ 0.22-0.23. The highest-R pair (R 0.98) has E_in² 10 and E_out² 27. One
  mutual pair (shank 0, components 11/28, R 0.66) has both variances on the floor.

## Part B: check against sorted-unit labels (measured, descriptive)

Components that are ≥ 80% one passing unit and have ≥ 400 soft spikes per half.

| fold | components | cosine m_k vs unit mean, median (10%, min) | relative norm error, median (90%, max) | pairs | Spearman E_out², unmixing vs labels | median E_out², unmixing / labels | median ratio E_out² (labels > 0.1) | median ratio D_out² (labels > 0.1) |
|---|---|---|---|---|---|---|---|---|
| 0 | 139 | 0.714 (0.178, −0.319) | 0.938 (4.44, 10.8) | 1,428 | 0.788 | 4.26 / 1.82 | 2.40 | 1.63 |
| 2 | 150 | 0.763 (0.154, −0.349) | 0.866 (4.37, 10.5) | 1,734 | 0.834 | 6.98 / 2.63 | 2.30 | 1.50 |
| 4 | 135 | 0.728 (0.154, −0.166) | 0.970 (3.90, 9.99) | 1,356 | 0.823 | 4.47 / 1.93 | 2.34 | 1.58 |

- **Rankings agree, scales do not.** Unmixing and labels order pairs similarly (Spearman 0.79-0.83). Unmixing gives
  E_out² 2.3-2.4× and D_out² 1.5-1.6× the label values. On a log scale, about half of the E_out² excess is in the
  means and half in the variances (label spreads are larger).
- **Single-component means are noisy.** A cosine median of 0.71-0.76 and relative norm error near 0.9 say that
  individual unmixed means are imprecise. Part B covers few low-amplitude components (rule).

## Part C: where the out-space separation lies (measured, descriptive)

Cross-fitted shares of D_out² (ratio of sums over the selected pairs: target pairs with R ≥ 0.25).

| scope | pairs | within 52 µm | 52-260 µm | beyond 260 µm | central 12 samples | flanks | shank-uniform | median pair share uniform | pairs uniform > 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| fold 0 | 72 | 0.493 | 0.324 | 0.183 | 0.659 | 0.341 | 0.178 | 0.170 | 0 of 72 |
| fold 0, < 100 µV | 65 | 0.478 | 0.327 | 0.196 | 0.670 | 0.330 | 0.167 | – | – |
| fold 0, ≥ 100 µV | 7 | 0.685 | 0.287 | 0.028 | 0.535 | 0.465 | 0.304 | – | – |
| pooled | 252 | 0.523 | 0.358 | 0.119 | 0.664 | 0.336 | 0.163 | 0.162 | 2 of 252 |
| pooled, < 100 µV | 215 | 0.508 | 0.365 | 0.127 | 0.676 | 0.324 | 0.162 | – | – |
| pooled, ≥ 100 µV | 37 | 0.644 | 0.299 | 0.057 | 0.565 | 0.435 | 0.171 | – | – |

The out-space separation sits mostly within 52 µm of the pair's peak contact and in the central 12 samples. The
shank-uniform direction carries about a sixth of it.

## Checks (measured; all 33 fold × shank runs)

| check | result |
|---|---|
| alignment, z spike to EM event | 0 unmatched on every shank; every spike time within its support bracket |
| pca16 recomputed from z vs stored marks | max error 8.7e-6 to 5.2e-5 (float32 storage) |
| fit whitened marks vs z16 | max error ≤ 1.2e-4 |
| B row space inside W | 1.000000 on every shank and fold |
| responsibilities vs mixing_information (addendum 25) | sources ≥ 1 soft spike: max relative 4.4e-8; others: max absolute 2.3e-7 spikes |
| in-space consistency (stop rule 0.05) | worst 0.0167 (fold 0 shank 6, 6 components); all others ≤ 0.0089 |
| bank covariance vs I | relative Frobenius 0.090-0.118; out-space diagonal 0.852-1.036 |
| cond M, components ≥ 400 per half | 10.6-43.9 |
| inactive components per half | at most 1 (4 fold × shank halves) |
| unstable components (eligible) | 0 on every shank and fold; max VIF 3.78 |

## Simulation (measured; `out/SIM_RESULTS.md`)

The simulated shank uses a 128-dimensional whitened space with identity noise, a 16-dimensional in-space, the real
fold-0 exposure and blocks, and stored shank-5 rate maps. It ran 6 replicates per gain CV (0, 0.1, 0.2) with 500
bootstrap resamples, through the same estimator code as the real folds. **Overall: PASS, 87 of 87 checks** (at
gain CV 0).

- **Case 1 (separated in-space only).** E_out² and D_out² are within 3 SE of 0 in every replicate. The 6 case-1
  target pairs read "Noise-limited" (share 0).
- **Case 2 (out-space only, |Δ|² = 1 and 4).** D_out² is within 3 SE of the truth in every replicate, e.g.
  0.91-1.07 for a truth of 1 and 3.64-4.18 for 4.
- **Case 3 (overlap in, separated out).** |R − R_true| ≤ 0.05 in every replicate (truth 0.374; R 0.329-0.371 in
  the first three).

**Case 4: bias of R.** This bias is reported, not checked.

| gain CV | pair | smallest half soft count | bias of D_out² | bias of E_out² | bias of R |
|---|---|---|---|---|---|
| 0 | p3 | 1,844 | −0.4% | −0.18 | −0.024 |
| 0 | p3low | 751 | +0.6% | −0.43 | −0.059 |
| 0.1 | p3 | 2,105 | −0.7% | −0.16 | −0.021 |
| 0.1 | p3low | 719 | +0.2% | −0.41 | −0.058 |
| 0.2 | p3 | 2,788 | +2.7% | −0.06 | −0.009 |
| 0.2 | p3low | 502 | +7.2% | −0.29 | −0.041 |

- **The simulated gain biases D_out² only slightly.** D_out² stays within −3.7% to +8.6% of the truth across all
  case-2 and case-3 pairs.
- **E_out² and R are biased low.** The cause is the direction u, estimated from H1 in 112 noisy dimensions. Along
  the true direction, the E_out² bias is mostly within ±0.1.
- **The bias leans toward "Noise-limited".** On real data, a simulation-sized correction would raise the share.
  Part B suggests a correction in the other direction.

**Case 5 (two units inside one component, out-space |Δ|² = 4).** The pair measure to the partner gives E_out²
0.000-0.26 and R ≤ 0.06. The separation shows only as an inflated unmixed variance along the unit difference (1.57-2.08,
matching the truth of 1.58-2.04). The rule's caveat holds: a low pair reading does not rule out units mixed inside
a component.

The scripted header of `SIM_RESULTS.md` says the pair members' maps "correlate below 0.5". Addendum 23 is the
correct description: case-1 pairs at 0.6-0.78, the others at 0.2-0.7.

## Addenda (summary; full text in `RULE_ADDENDUM.md`)

- **1-6, inputs.** Fits via `ftlib.load` (`pr271/pkg275`); 60 µV clips and `noise60.npz`.
  - The 128 whitened PCs are recomputed exactly as clip_information did.
  - pca16 = z[:, :16]/sd, so the fit's whitened marks are z16 and the in-space is coordinates 0-15.
  - Partners come from the heldout_mark_information `comp_*` table, amplitude classes from component_pruning
    `med_amp_uV`, and the sorted labels per detection exist.
- **7-8, alignment and responsibilities.** Alignment uses bitwise mark matching through `D.cache_index`.
  Responsibilities are computed as mixing_information computes them, and the background column is dropped.
- **9, unmixing.** M_kj = Σ r_ik r_ij / s_i and m = M⁻¹ s. This corrects the rule's "/ n_k", which is inconsistent
  with its own expectation statement.
- **10, solve.** Exact inverse over the active set (soft count ≥ 1), with no ridge and no pseudo-inverse; pairs
  with an inactive member are NaN.
- **11-13, estimator details.** Variances come from unmixed second moments, floored at 1; the bank-measured floor
  is a sensitivity only; in-space quantities use z16.
- **14-18, sampling and reporting.** These fix the blocks and halves, the bootstrap seeds, one pair per component,
  the amplitude class of k, pooling by mass, and the reporting of unstable counts.
- **19-20, checks.** The in-space consistency stop rule and the whitening report.
- **21-22, Parts B and C.** Their exact definitions.
- **23-24, simulation.** Its design, and the known low bias of R (one development replicate failed check (3);
  documented, no correction).
- **25 (2026-12-14), the r_sum check, restated.** The recorded fold-0 run stopped on shank 10.
  - The only failing source was the background, with 3.0e-8 soft spikes, an absolute difference of 3.4e-14 and a
    relative difference of 1.1e-6.
  - Cause: mixing_information stores log q in float32, while this study uses float64. Rounding to float32 gives
    agreement to 2.1e-13.
  - The check is now relative < 1e-6 for sources ≥ 1 soft spike and absolute < 1e-6 spikes otherwise, on every
    shank and fold.
  - The development checks-only run had stopped at shank 6 (singular M), so shanks 7-10 had not been checked.

## Run notes

- **Runtime and memory.** Fold 0 took 830 s wall clock (cores 64-67); folds 2 and 4 took 1,227 s and 1,364 s
  wall clock, run in parallel on 64-67 and 68-71. The tables took about 1 s (72-75). Max RSS was 4.5-4.6 GB per
  fold, and the simulation (cores 64-67) finished 2026-12-13 19:34.
- **Contention.** Other users' unpinned jobs (`cfdec.py`, `time_kernels.py`) were running on cores 64-75 when
  folds 2 and 4 started. My runs stayed pinned to 64-71, which explains the slower fold 2 and 4 times.
- **Environment.** Runs used CPU only (`JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=`), nice 19, ionice -c3, and
  BLAS/OMP threads capped at 4. The JAX CUDA plugin logged `CUDA_ERROR_NO_DEVICE` at start, as expected with no
  device visible.
- **Outage.** A VPN outage from about 19:35 PST 2026-12-13 to about 04:30 PST 2026-12-14 interrupted the work
  between the failed fold-0 run and its diagnosis.

## What was not done

- No fit of the decoding model, no decode, no held-out scoring, no GPU.
- No session other than `rs58_06_r3` was loaded, listed or computed on, including the final-check reserve.
- No correction for the simulated low bias of R or for the Part B scale difference was applied to the readings.
  The c-sensitivity above is post hoc.
- No package change, no commit.

## Open questions

- Which E_out² scale is right on real data: unmixing (2.3-2.4× larger) or sorted labels?
- Is the out-space separation of confused pairs any different from that of pairs the fit does not confuse (contrast
  shares 0.385-0.509 against 0.503)?
- How much separation sits within components (simulation case 5), which pair measures cannot see?
- Does the reading hold in a second session?
