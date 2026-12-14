# How much do overlapping marks cost the probe mixture? (mixing_information, 2026-12-13)

These are CPU diagnostics of the stored `thr60_pca16_probe_l10` fits (K=64, 60 µV). They cover RS58 (`rs58_06_r3`) and
SFA03 CA1 (`sfa03_0904_08_r4_ca1`), folds 0, 2 and 4, on training data only. There is no fit, decode, held-out score
or GPU in this study.

- Rule: `priors/mixing_information/RULE.md` (hash verified, `589d345c…`).
- Addendum: `RULE_ADDENDUM.md`, written before any real-data number was computed.
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/mixing_information/`.

Everything below is internal to the fitted model and in-sample. It says what the model believes, not what is true.
Rates are in nats/s. Folds are pooled per session by summing nats and seconds, and shanks are summed.

## Verdicts on the pre-stated readings

| reading | RS58 | SFA03 CA1 | general? |
|---|---|---|---|
| 1. Two-stage bias, L / I_mark(ii) | 4.83%: **moderate** (1-5%) | 7.55%: **position-free responsibilities are a main cost of the two-stage fit** (>5%) | session-dependent |
| 2. Static E-step in the time-varying run (spike-weighted joint ambiguity) | 0.302 | 0.356 | **stays open** (above 0.25 on both sessions) |
| 3. Headroom h = (I_lab - I_mark) / (I_lab - I_drop) | 0.171: **moderate** | 0.248: **moderate** | general (both moderate) |
| 3b. h_hard - h (what soft assignment buys over hard) | 0.069 | 0.065 | |
| 4. Separability (D4) | **violated, not material** (excess 4.88 nats/s = 0.65% of I_mark(ii)) | **violated and material** (excess 2.77 nats/s = 1.05% of I_mark(ii)) | session-dependent |

- **Ordering check.** The required ordering I_drop <= I_hard <= I_mark(i) <= I_lab holds in both sessions. It also
  holds in every shank-fold (33/33 on RS58, 42/42 on SFA03).
- **RS58 reading 1 sits near its upper edge.** The three folds give 4.77%, 4.83% and 4.90%, all below the 5% line.
- **SFA03 reading 4 sits near its line.** The excess is 1.05% against the 1% materiality line.

**How to read reading 1 against the +38 anchor (inferred, not measured).** On RS58, L = 36.4 nats/s. This is how far
the fitted model's own training log-likelihood would fall if every rate map were replaced by the map a position-free
assignment would credit to it, with the mark components held fixed. It is not the +38 nats/s held-out own-flat gain
of joint EM, and the two are not on the same scale. D1 isolates only the position-free-responsibility part of the
two-stage fit. The package's two-stage model also fits its own mark mixture, which D1 does not touch. So D1 neither
confirms nor refutes the findings doc's statement that about 87% of late EM gain is the mark step.

## Session summary (measured)

| quantity (nats/s unless stated) | RS58 | SFA03 CA1 |
|---|---|---|
| training seconds T, 3 folds | 2,906.9 | 8,245.9 |
| components, 3 folds | 2,111 (704 + 703 + 704) | 2,651 |
| training spikes (sum of shares) | 8,073,256 | 11,853,737 |
| L, spike-evaluated mixing cost | 36.41 | 19.88 |
| KL, labels-known bound | 42.74 | 38.34 |
| L / I_mark(ii) | 4.83% | 7.55% |
| I_lab, labels known | 774.28 | 296.47 |
| I_mark(i), Monte Carlo (headline) | 679.06 ± 0.09 | 233.49 ± 0.06 |
| I_mark(ii), training spikes | 753.16 ± 0.75 | 263.42 ± 0.26 |
| I_mark(ii) / I_mark(i), misfit indicator | 1.109 | 1.128 |
| I_hard, C from spikes | 640.35 | 216.91 |
| I_hard, C from Monte Carlo (diagnostic) | 655.60 | 222.01 |
| I_drop, marks dropped | 215.66 | 42.10 |
| h | 0.1705 ± 0.0002 | 0.2476 ± 0.0002 |
| h with I_mark(ii) instead of (i) | 0.038 | 0.130 |
| h_hard | 0.240 | 0.313 |
| spike-weighted ambiguity, joint / mark-only | 0.302 / 0.316 | 0.356 / 0.374 |
| D4 tested components (soft count >= 200, joint a_k <= 0.10) | 503 | 442 |
| D4 observed size / shift-null mean / null 97.5% | 5.164 / 0.285 / 0.333 | 2.932 / 0.165 / 0.204 |
| D4 shift p-value (200 shifts) | 0.005 (the minimum) | 0.005 (the minimum) |
| D4 rho quantiles 5 / 50 / 95% | -0.46 / -0.11 / 0.22 | -0.49 / -0.08 / 0.21 |
| D4 share of tested components with rho < 0 | 0.75 | 0.68 |

The ± values are Monte Carlo standard errors for I_mark(i) and h. For I_mark(ii) they are Poisson (Campbell)
standard errors. Everything else is exact given the stored fit.

**What the table measures.**

- **Overlap discards information.** Observing the marks gives 88% (RS58) and 79% (SFA03) of the information
  available with labels known.
- **Soft assignment beats hard labels.** Hard mark-only labels lose a further 6.5-7 points of the
  (I_lab - I_drop) span.
- **The two estimates of I_mark disagree.** The training-spike estimate exceeds the model integral by 11-13%. The rule
  reports this ratio as a misfit indicator and does not interpret it further.

## Per fold

| session | fold | T s | L | L / I_mark(ii) | I_lab | I_mark(i) | I_mark(ii) | I_hard | I_drop | h | joint ambiguity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RS58 | 0 | 969.0 | 36.80 | 4.77% | 793.83 | 696.11 ± 0.16 | 770.93 | 656.12 | 222.46 | 0.171 | 0.302 |
| RS58 | 2 | 968.9 | 35.25 | 4.83% | 749.02 | 657.00 ± 0.16 | 729.24 | 619.95 | 208.49 | 0.170 | 0.301 |
| RS58 | 4 | 969.0 | 37.20 | 4.90% | 780.00 | 684.07 ± 0.16 | 759.31 | 645.00 | 216.02 | 0.170 | 0.303 |
| SFA03 | 0 | 2,748.6 | 18.54 | 7.87% | 267.22 | 207.43 ± 0.10 | 235.55 | 192.31 | 34.03 | 0.256 | 0.350 |
| SFA03 | 2 | 2,748.6 | 20.63 | 7.45% | 311.38 | 246.18 ± 0.10 | 277.00 | 229.04 | 47.67 | 0.247 | 0.360 |
| SFA03 | 4 | 2,748.6 | 20.45 | 7.37% | 310.80 | 246.87 ± 0.09 | 277.70 | 229.39 | 44.61 | 0.240 | 0.357 |

Folds agree closely, so the pooled verdicts are not driven by one fold.

## Per shank (folds pooled)

| session | shank | L | L / I_mark(ii) | I_lab | I_mark(i) | I_drop | h | joint ambiguity |
|---|---|---|---|---|---|---|---|---|
| RS58 | 0 | 2.08 | 3.7% | 54.7 | 49.6 | 6.4 | 0.107 | 0.224 |
| RS58 | 1 | 3.32 | 4.4% | 74.7 | 66.4 | 17.6 | 0.145 | 0.255 |
| RS58 | 2 | 3.15 | 4.2% | 76.4 | 68.1 | 20.6 | 0.148 | 0.304 |
| RS58 | 3 | 2.39 | 4.7% | 50.5 | 44.6 | 9.1 | 0.143 | 0.267 |
| RS58 | 4 | 3.08 | 5.2% | 61.1 | 53.5 | 26.8 | 0.221 | 0.325 |
| RS58 | 5 | 5.98 | 4.9% | 133.0 | 115.6 | 40.8 | 0.189 | 0.300 |
| RS58 | 6 | 6.56 | 8.8% | 86.1 | 67.2 | 12.6 | 0.257 | 0.433 |
| RS58 | 7 | 2.95 | 4.2% | 72.7 | 64.8 | 21.2 | 0.153 | 0.295 |
| RS58 | 8 | 2.25 | 4.7% | 46.9 | 42.1 | 15.9 | 0.154 | 0.290 |
| RS58 | 9 | 2.53 | 3.7% | 67.7 | 61.6 | 26.7 | 0.150 | 0.303 |
| RS58 | 10 | 2.13 | 4.3% | 50.7 | 45.6 | 18.0 | 0.154 | 0.222 |
| SFA03 | 0 | 1.21 | 6.1% | 20.5 | 17.5 | 2.9 | 0.171 | 0.319 |
| SFA03 | 1 | 1.59 | 6.3% | 27.5 | 23.2 | 1.3 | 0.161 | 0.228 |
| SFA03 | 2 | 0.71 | 2.8% | 25.3 | 23.5 | 4.6 | 0.087 | 0.232 |
| SFA03 | 3 | 0.98 | 3.8% | 25.7 | 23.1 | 3.5 | 0.118 | 0.222 |
| SFA03 | 4 | 1.71 | 7.0% | 27.5 | 22.5 | 5.1 | 0.223 | 0.473 |
| SFA03 | 5 | 1.22 | 7.7% | 17.0 | 13.8 | 2.9 | 0.228 | 0.392 |
| SFA03 | 6 | 1.19 | 5.6% | 22.1 | 18.9 | 5.9 | 0.195 | 0.341 |
| SFA03 | 7 | 1.24 | 6.3% | 21.0 | 17.7 | 4.7 | 0.202 | 0.424 |
| SFA03 | 8 | 0.37 | 4.5% | 7.7 | 6.8 | 1.3 | 0.136 | 0.263 |
| SFA03 | 9 | 0.70 | 9.2% | 8.6 | 6.0 | 1.1 | 0.352 | 0.321 |
| SFA03 | 10 | 1.86 | 17.8% | 16.5 | 8.7 | 0.8 | 0.500 | 0.522 |
| SFA03 | 11 | 1.93 | 8.4% | 25.8 | 20.4 | 2.2 | 0.229 | 0.252 |
| SFA03 | 12 | 1.68 | 20.8% | 12.2 | 6.3 | 1.1 | 0.535 | 0.435 |
| SFA03 | 13 | 3.48 | 12.4% | 39.3 | 25.2 | 4.7 | 0.405 | 0.413 |

SFA03's higher L / I_mark and h come mostly from shanks 9, 10, 12 and 13. On those shanks h is 0.35-0.54 and
L / I_mark(ii) is 9-21%. These are shank indices in the fit's stream order. I did not check whether they are the
line-noise or bridged-contact shanks flagged in earlier SFA03 reports; that is unknown.

## Per position and per component

Cells are split by exposure tertile (equal cell counts), folds pooled. Each entry is that tertile's contribution in
nats/s.

| session | tertile | exposure share | I_lab | I_mark(i) | I_drop | I_lab - I_mark | I_lab - I_drop |
|---|---|---|---|---|---|---|---|
| RS58 | low | 0.038 | 89.3 | 82.6 | 51.2 | 6.8 | 38.1 |
| RS58 | middle | 0.110 | 263.6 | 244.4 | 154.7 | 19.2 | 108.9 |
| RS58 | high | 0.852 | 421.3 | 352.1 | 9.7 | 69.3 | 411.6 |
| SFA03 | low | 0.013 | 15.2 | 13.6 | 7.9 | 1.7 | 7.4 |
| SFA03 | middle | 0.055 | 59.2 | 53.1 | 30.6 | 6.1 | 28.6 |
| SFA03 | high | 0.932 | 222.0 | 166.9 | 3.6 | 55.2 | 218.4 |

Most of the information lost to overlap is in the well-visited cells: 73% on RS58 and 87% on SFA03. These cells hold
85-93% of the exposure. Relative to its own span the loss is about the same in every tertile (h of the high tertile
0.17 / 0.25, low tertile 0.18 / 0.23), so the concentration follows exposure and is not a higher loss rate there.

| session | joint a_k bin | components | share of I_lab | share of soft spikes | share of (I_lab - I_mark(i)) |
|---|---|---|---|---|---|
| RS58 | [0, 0.10) | 559 | 0.242 | 0.098 | 0.033 |
| RS58 | [0.10, 0.25) | 571 | 0.202 | 0.293 | 0.200 |
| RS58 | [0.25, 0.50) | 840 | 0.456 | 0.514 | 0.602 |
| RS58 | [0.50, 1] | 141 | 0.099 | 0.095 | 0.165 |
| SFA03 | [0, 0.10) | 577 | 0.235 | 0.077 | 0.021 |
| SFA03 | [0.10, 0.25) | 710 | 0.247 | 0.252 | 0.118 |
| SFA03 | [0.25, 0.50) | 970 | 0.328 | 0.413 | 0.436 |
| SFA03 | [0.50, 1] | 394 | 0.190 | 0.257 | 0.425 |

- **Ambiguity and information go together.** A component's share of I_lab correlates positively with its joint
  ambiguity (Spearman 0.23 on RS58, 0.16 on SFA03; p < 1e-16).
- **The ambiguous components carry the loss.** Components with a_k >= 0.25 hold 77% (RS58) and 86% (SFA03) of the
  overlap loss.

**Spot check (RS58 fold 0, shank 0, measured).** These were read off the per-shank arrays by hand.

- Component 61, the shank's most informative, has a joint soft count of 5,863 and a_k = 0.49. In a two-stage fit it
  would keep 46% of its own spikes; components 28, 51 and 11 would take 13%, 11% and 10%.
- Component 37, a typical one with soft count 353 and a_k = 0.12, keeps 87% of its spikes.

## D4: marks and position within well-isolated components

The observed size exceeds every one of the 200 shifted values in both sessions. The deviation has a consistent sign:
68-75% of tested components have a negative rho. Within a component, spikes fired where its rate map is high tend to
have a smaller amplitude along the component's own mean direction.

| session | observed | null mean | null 97.5% | excess | excess / I_mark(ii) | verdict |
|---|---|---|---|---|---|---|
| RS58 | 5.164 | 0.285 | 0.333 | 4.879 | 0.65% | violated, not material |
| SFA03 | 2.932 | 0.165 | 0.204 | 2.767 | 1.05% | violated, material |

**Inferred, not tested.** The negative sign fits amplitude attenuation within bursts at field centres. It could
equally come from slow amplitude drift that co-varies with where the animal spent time beyond 20 s scales. This study
cannot separate the two.

**Measured in simulation.** Responsibility weighting itself induced no detectable dependence, even without the
ambiguity cut: excess -0.0015 and -0.0010 nats/s.

## Simulation validation (before any real-data number)

The simulated shank used RS58 fold-0 exposure (969 s, 12,517 fit cells, the real support samples). Its rate maps were
five shank-0 maps, chosen by mean rate and peak/mean ratio only. The sources were:

- 1 and 2: separated, with different maps;
- 3 and 4: overlapping in marks (A off-diagonal 0.17-0.32), with different maps;
- 5 and 6: overlapping in marks (0.25), with the same map;
- background at 2 Hz, with Student-t q.

Seeds are listed in `out/SIM_RESULTS.md`. Every check passed:

| check | result |
|---|---|
| sampler: each source's mean log density vs its exact negative entropy (20,000 draws) | max abs z 2.0 |
| (a) A from mark-only soft memberships vs A from true labels | max abs diff 0.005 (≤ 0.93 SE) |
| (b) A^-1 x mark-only soft counts recover the true expected counts (7 sources x 10 map-deciles) | max abs z 3.24, mean z² 1.07 |
| (b) joint soft counts recover them | max abs z 2.59, mean z² 1.00 |
| (c) ordering | I_drop 3.91 <= I_hard 6.30 <= I_mark(i) 6.352 ± 0.006 <= I_lab 6.67 |
| (c) I_mark(ii) vs I_mark(i) when the model is true | 6.38 ± 0.12 vs 6.352 (agree) |
| (c) L <= KL | 0.072 <= 0.163 |
| (d) null, 5 seeds | 0 of 5 violated; excess -0.0008 to +0.0001 nats/s |
| (d) planted rho = 0.25 on source 1, 2 seeds | both violated; excess 0.109 and 0.136 nats/s (1.7%, 2.1% of I_mark(ii)) |
| (d) tested set | sources 1 and 2 only (the overlapping 3-6 excluded by the a_k cut) |

Three checks ran on every real shank before its numbers were computed:

- each source's 4,000-draw sampler check (worst abs z 3.28 on RS58 and 3.91 on SFA03; the gate is 5);
- columns of A and C summing to 1;
- joint soft counts summing to the spike shares.

Other real-data checks:

- `sum_i r^m_ik / N_k`: median 1.000, 5-95% range 0.975-1.022.
- Joint `sum_i r_ik / N_k`: 0.996-1.005.
- Spikes credited to the background: about 130 of 8.1 M (RS58) and 114 of 11.9 M (SFA03).
- Smoke fold (RS58 fold 0): 706 s, 2.9 GB, no NaN or inf.

## Deviations and addenda (`RULE_ADDENDUM.md`, items 1-14)

- **β is exact, not estimated.** In the fits' package, β is `RATE_EPS_HZ` = 5e-13 Hz per shank, and q is the
  normalized product-Student-t reference. So the background is negligible as a source except for a few outlier spikes.
- **Sampler built for the study.** The package has no sampler. I built an exact one from the stored means, noise
  variances and eigenbases, plus the ZCA whitener. It was validated per shank, so the Monte Carlo I_mark(i) is the
  headline and estimate (ii) is reported alongside.
- **Monte Carlo design.** 4,000 draws per source, stratified by source, with seeds per dataset, fold and shank.
- **Weighting.** Joint quantities are weighted by each side's share. Mark-only quantities are weighted by the spike's
  total share.
- **C and A.** C is weighted by r^m, like A. A Monte Carlo C is reported for the ordering check only.
- **Background as a source.** It is included in A, KL, C and I_hard.
- **mu_k.** The full-channel mean in whitened coordinates.
- **D4 shifts.** Sides are sorted by time. 200 index shifts are drawn per shank, each guaranteeing at least 20 s, and
  shifts are summed across a session's shanks and folds.
- **Per-position and per-component summaries.** Their formats are fixed in the addendum.
- **Correction (item 14).** RS58 has 704 components in folds 0 and 4 and 703 in fold 2.
- **Inputs.** The EM inputs were captured fresh for each fold. On RS58 fold 0 the sides matched the stored
  `timevarying_rates` statistics exactly on all 11 shanks. No threshold was changed.

## What was not done

- **No decode or held-out score.** D1 is not converted into a predicted change in the own-flat or deciding scores.
- **No two-stage refit.** The package's two-stage model fits its own mark mixture; D1 uses the joint fit's mark
  components only.
- **D4's cause is not separated.** Burst attenuation and slow drift were not told apart, and no burst or ISI
  covariate was examined.
- **SFA03 shanks not attributed.** The high-h SFA03 shanks (9, 10, 12, 13) were not matched to earlier contact or
  noise flags.

Possible next checks (one line each):

- D4 split by inter-spike interval (spikes < 10 ms after the previous spike of the same component vs the rest).
- Map SFA03 stream indices 9, 10, 12 and 13 to sort groups and to the contact or line-noise flags.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/priors/mixing_information/`)

- `RULE.md`, `RULE.sha256`, `RULE_ADDENDUM.md`, `STATUS.md` (launch commands) and `run_all.sh` (markers in
  `markers/`, logs in `logs/`).
- `scripts/milib.py` (sampler and per-shank computation), `scripts/misim.py`, `scripts/mifold.py` and
  `scripts/mitable.py`.
- `out/SIM_RESULTS.md`, `out/sim/sim_results.json` and `out/sim_verdict.json`.
- `out/real/<dataset>_f<fold>.{npz,json}`, `out/RESULTS_DRAFT.md` (scripted tables and verdicts) and
  `out/verdict.json`.
