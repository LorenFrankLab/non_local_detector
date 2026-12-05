# Rate-map uncertainty (Laplace predictive) on saved clusterless fits

Folder: `/cumulus/edeno/lowocc/benchmark/priors/rate_uncertainty/` on breeze. CPU only (cores 64-67, nice 19, ionice idle, JAX on CPU). Long jobs ran in tmux session `rate_uncertainty`; it has finished and been closed. No refits, no GPU, and nothing was written outside this folder.

## Answer

1. **Integrating over the rate-map uncertainty does not reliably raise held-out information against the model's own flat.** I took the Laplace posterior of each component's coefficients from the fit's own penalized-GLM curvature and integrated it independently in every 2 ms bin. Fold-paired Δinfo (f0 / f2, nats/s):
   - RS58 100 µV: −4.8 / −8.7
   - RS58 60 µV: −4.3 / −13.5
   - SFA03 100 µV: +3.0 / −0.4
   - j16 60 µV mark GLM: +7.7 / −8.8

   Averaged over its two folds, the Local score drops in all 4 cells (SFA03 by only 0.2 nats/s).
2. **The change does sit where it was meant to, but it acts in the wrong way.** It is concentrated in unvisited and lowest-occupancy rows. There it raises the rates by about exp(v/2) instead of discounting the evidence:
   - The mode-centred lognormal overstates each component's mean rate. It inflates the expected training count by a median of 2–9%, and by up to 2.3×.
   - So the low-occupancy over-confidence gets worse in every fold where held-out firing there is at or below the training estimate. In the lowest occupancy quintile of RS58 span f2, the held-out gap goes from 3.84 to 5.33 nats at 100 µV and from 7.13 to 9.37 at 60 µV.
   - It improves only in the folds where held-out firing exceeds the training estimate: j16 f0 and SFA03 f0.
3. **The moment-matched version behaves almost exactly like the plug-in.** It is the same integral, centred so that the posterior mean rate equals the plug-in rate, as the exact posterior of a Poisson rate does. Δinfo is −0.2 to −5.6 nats/s. The overall gaps change by at most 0.03 nats, and by at most 0.06 in any single quintile. Integrating per bin cannot by itself produce a position-specific discount of evidence.

## What was run, and what was cut

- **Cells, folds 0 and 2:** RS58 100 µV pca16 probe_l10, RS58 60 µV probe_l10, SFA03 100 µV probe_l10, j16 60 µV pca16 markglm_l10.
- **Held-out decodes:** variants plug-in, Laplace predictive, moment-matched predictive and shrink 0.7. The Laplace first-order (mean-rate) variant ran on RS58 100 µV only.
- **In-sample decodes** (the fold-0 span decoded by the fold-2 fit, and the reverse): RS58 100, RS58 60 and SFA03 100, with plug-in, Laplace and moment-matched.
- **Cut for budget:**
  - j16 in-sample decodes.
  - Fold 4 everywhere.
  - SFA03 60 µV and j16 100 µV.
- **Compute:** about 4.6 h wall-clock on ≤ 4 cores (about 18 core-hours), 01:24–06:00.

## Validation

- **Pilot scores reproduced on CPU.** The plug-in decodes match the pilot JSON on all 8 held-out decodes:
  - info within 0.01 nats/s (RS58 100 µV f0: 249.9957 vs 249.9964);
  - Local within 0.012 nats/s;
  - coverage and MAP error identical.
- **Published in-sample/held-out gap reproduced.** RS58 100 µV probe_l10 gives held-out 1.29 / 1.29 and in-sample 0.40 / −0.04 (mean 0.18), as published. Per-row log p(x_true) equals the checks2 insample npz exactly (max |diff| 0) for all four RS58 fit/span pairs at both thresholds.
- **SFA03 used a longer span than checks2.** checks2 decoded the first 300 s; I decoded the full 687 s. On the rows they share, log p(x_true) agrees to within 6e-5. Means: held-out 0.55, in-sample 0.00 (published: 0.55 / 0.01).
- **Rebuilt fit quantities match on every fit:**
  - bin-centre maps from the stored coefficients equal the stored maps (max |log diff| ≤ 1.1e-5);
  - the basis is identical (0 difference);
  - cell exposure equals the stored exposure exactly;
  - the Hessian equals the package's `poisson_log_likelihood_and_hessian` to ≤ 2e-7 relative.
- **My Local-state reconstruction matches the package** to ≤ 2.1e-4 nats per row.
- **Per-row evidence increments add up.** The increments log p(y_t | y_<t), from the one-step predictive posterior and the per-row log likelihood, sum to the marginal LL to within 0.27 nats out of about 8e6.

## Formulas and approximations

**Rate-map posterior.**
- Each component's map λ_k(x) = exp(b(x)'β_k) is the mode of
  Σ_c [y_kc log λ_k(x_c) − w_c λ_k(x_c)] − β_k' P β_k.
  - The soft counts y_kc sit on the fit's position cells c, with exposure w_c.
  - P is the Whittle-Matérn (ell = 10 cm) penalty plus the ridge; the intercept is unpenalized.
  - `_fit_poisson_regressions` subtracts β'Pβ, so the prior precision is 2P.
- Laplace posterior: β_k ~ N(β̂_k, Σ_k), with Σ_k = (H_k + 2P)⁻¹ and H_k = Σ_c w_c λ_k(x_c) b_c b_c' over the rows above the rate floor. This is the same penalized objective the fit used, smoothness prior included.
- **The soft counts are not needed.** For a Poisson log-link GLM, H does not depend on them. So I rebuilt H from the fit's own position cells, exposure, basis and penalty: `prepare_rate_map_basis` re-run on the fit's inputs through a stub of the algorithm's fit (as in ratecap), together with the stored coefficients.
- Log rate: η_k(x) ~ N(μ_k(x), v_k(x)), with μ = b(x)'β̂ and v = b(x)'Σ_k b(x).
- For the eigenmode basis, b(x) = a(x)'B_bins, where a(x) are the basis' own interpolation weights (at most 4 bins). They come out exactly by evaluating the basis with identity modes, so v_k(x) = a'C_k a with C_k = B_bins Σ_k B_bins'.

**Approximations used:**
1. **Components are independent.** Each has its own objective, so given the soft assignments the joint Hessian is block-diagonal. Uncertainty in the soft assignments themselves is ignored (first pass).
2. **β is integrated independently in every 2 ms bin.** This is the only form that keeps the HMM's per-bin factorization. For a bin of width D at x with spikes m_j:
   E[Π_j λ(x, m_j) exp(−D Σ_k λ_k(x))] = Π_k M0_k · Π_j (Σ_k g_k(m_j) R_k + bg(m_j))
   - M0 = E[e^{−D e^η}], M1 = E[e^η e^{−D e^η}];
   - R = M1/M0 is the spike-term rate;
   - Leff = −log(M0)/D is the expected-count rate.

   This is exact for at most one spike per electrode per bin, and the no-spike term is exact. With two same-electrode spikes in one bin, the cross-spike covariance is not modelled.
3. **Implementation:**
   - Non-local states: a plug-in model with maps log R and expected-count intensity Σ Leff, run through the package's own predict.
   - Local state: an exact correction of the package's term at the tracked position.
4. **Quadrature.** M0 and M1 by adaptive Gauss–Hermite (32 nodes) around the mode of the log-concave integrand:
   - mode η* = c − W(vDe^c) with c = μ + a·v (a = 0 for M0, 1 for M1); scale (De^η* + 1/v)^(−1/2);
   - computed in log space, in float64 under a JAX x64 scope (the package's float32 code is untouched).
5. **Flat reference, two versions.**
   - The frozen-mark flat (plug-in), as in the pilot.
   - "flatunc": each flat component gets its own position-independent variance 1/(r_k T), the intercept-only Poisson variance (unpenalized).

   Info against the two differs by ≤ 0.06 nats/s in every decode (column Δinfo_u in `out/tables.md`).

**Three predictive versions:**
- **Laplace (asked for):** η ~ N(μ, v), centred at the posterior mode.
- **Laplace first-order:** R = Leff = exp(μ + v/2), the mean-rate limit as Dλ → 0.
- **Moment-matched:** η ~ N(μ − v/2, v), which keeps E[λ] = exp(μ).
  - Reason: for an intercept-only Poisson rate under a flat prior on its log, the exact posterior is Gamma(N, T). Its mean rate equals its mode rate N/T.
  - The Gaussian moment-matched to the log-gamma posterior has mean log(N/T) − 1/(2N) and variance 1/N = v.
  - The mode-centred lognormal inflates the mean rate by exp(v/2).

**Numerical checks** (`out/numcheck.txt`, `out/mccheck_rs58_thr100_f0.txt`):
- **Quadrature vs brute-force grid integration** (trapezoid, 400,001 points over ±60 curvature scales; rates 1e-6 to 1e6 Hz, v = 0 to 25):

  | v range | max abs error in log M0, log M1 (nats) |
  |---|---|
  | ≤ 1 | 2.4e-8 |
  | ≤ 4 | 3.9e-6 |
  | ≤ 9 | 1.4e-4 |
  | 25 | 3.0e-3 |

  The largest bin variance in any fit here is 5.9. The JAX implementation equals the numpy one to 5e-13.
- **First-order approximation vs the exact integral.** At v = 0.5 the log R error is 0.016 nats at 10 Hz, 0.14 at 100 Hz and 0.72 at 1 kHz. Its expected-count term misses the saturation of E[e^{−Dλ}] at high rates.
- **Exact Gamma case** (closed form M0 = (T/(T+D))^N, R = N/(T+D); N = 1..100, T = 0.05..5 s):
  - the Laplace log R is too high by 0.44–0.50 nats at N = 1, 0.09–0.10 at N = 5 and 0.025 at N = 20;
  - the moment-matched one is within 0.023 nats everywhere;
  - the exact predictive differs from the plug-in only by log(T/(T+D)).
- **Monte Carlo over coefficient draws.** Setup: RS58 100 µV f0, electrode 7 (64 components, p = 238), 40,000 joint draws of every component's coefficients, 13 bins (2 per occupancy quintile plus 3 unvisited), 6 real held-out spikes. Formula minus MC:
  - no-spike bins: ≤ 0.0009 nats (MC SE 0.0001–0.0009);
  - one spike: median 0.0012, max 0.011 (≤ 2.7 SE);
  - two same-electrode spikes in one bin: median 0.0012, max 0.018 (≤ 2.4 SE).

  For comparison, plug-in minus MC is +0.012 to +0.32 with no spike and −0.16 to +0.03 with one spike. The variance computed through the bin covariance equals the direct quadratic form to 6e-8.

## Measured results

### Held-out scores, fold-paired (variant − plug-in), folds 0 and 2

Columns:
- info: gain over the plug-in frozen-mark flat.
- Local: the Local-state score.
- cov95 / cov50: share of running rows with the animal inside the 95% / 50% HPD.
- err: median MAP error while running.
- gap: acausal over-confidence (mean Σ p log p − mean log p(x_true)) on running rows.

The rate cap rows come from `ratecap/out` (capped − orig, the same fits).

Plug-in baselines (f0 / f2):

| cell | info (nats/s) | Local (nats/s) | cov95 | err (cm) | gap |
|---|---|---|---|---|---|
| RS58 100 | 250.0 / 288.0 | 126.4 / 230.0 | 0.758 / 0.780 | 6.65 / 6.76 | 1.29 / 1.29 |
| RS58 60 | 727.7 / 834.9 | 259.3 / 499.7 | 0.594 / 0.590 | 5.94 / 6.13 | 3.06 / 3.28 |
| SFA03 100 | 134.2 / 107.0 | 96.0 / 39.6 | 0.889 / 0.864 | 8.14 / 11.18 | 0.45 / 0.65 |
| j16 60 markglm | 281.1 / 233.8 | 224.1 / 194.7 | 0.796 / 0.861 | 8.51 / 8.95 | 1.23 / 0.64 |

Differences (variant − plug-in; the Δinfo column gives each fold, the others are means over the two folds):

| cell | variant | Δinfo f0 / f2 (mean) | ΔLocal | ΔLocal running | Δcov95 | Δcov50 | Δerr (cm) | Δgap |
|---|---|---|---|---|---|---|---|---|
| RS58 100 | Laplace | −4.78 / −8.69 (−6.74) | −21.8 | −28.1 | −0.014 | +0.011 | +0.17 | +0.14 |
| RS58 100 | Laplace first-order | −4.14 / −7.70 (−5.92) | −25.4 | −35.4 | −0.014 | +0.008 | +0.21 | +0.17 |
| RS58 100 | moment-matched | −0.68 / −1.09 (−0.89) | −0.4 | −0.9 | −0.000 | +0.004 | −0.02 | −0.01 |
| RS58 100 | shrink 0.7 | −32.7 / −39.6 (−36.2) | +7.4 | −3.1 | +0.054 | +0.083 | −0.02 | −0.54 |
| RS58 100 | rate cap | +1.08 / +0.61 (+0.84) | +0.8 | +0.7 | +0.001 | +0.001 | −0.05 | – |
| RS58 60 | Laplace | −4.26 / −13.45 (−8.85) | −63.5 | −82.9 | −0.010 | +0.003 | +0.07 | +0.32 |
| RS58 60 | moment-matched | −2.48 / −5.62 (−4.05) | −0.8 | −2.9 | −0.000 | +0.002 | −0.04 | −0.00 |
| RS58 60 | shrink 0.7 | −119.2 / −128.9 (−124.0) | +34.8 | +17.5 | +0.070 | +0.035 | −0.24 | −0.75 |
| RS58 60 | rate cap | +0.97 / +0.47 (+0.72) | +5.5 | +4.6 | −0.000 | +0.000 | −0.03 | – |
| SFA03 100 | Laplace | +3.00 / −0.38 (+1.31) | −0.2 | −0.2 | +0.007 | +0.056 | −0.92 | −0.16 |
| SFA03 100 | moment-matched | −0.23 / −0.36 (−0.30) | −0.0 | −0.1 | +0.001 | +0.003 | −0.05 | −0.02 |
| SFA03 100 | shrink 0.7 | −20.5 / −16.7 (−18.6) | +5.9 | −9.2 | +0.043 | +0.107 | −0.14 | −0.43 |
| SFA03 100 | rate cap | −0.14 / −0.41 (−0.27) | +0.0 | +0.1 | +0.003 | +0.003 | −0.12 | – |
| j16 60 markglm | Laplace | +7.67 / −8.76 (−0.55) | −5.2 | −5.2 | −0.033 | −0.028 | +2.36 | +0.31 |
| j16 60 markglm | moment-matched | −4.33 / −2.37 (−3.35) | −0.9 | −1.4 | +0.001 | +0.004 | +0.02 | −0.01 |
| j16 60 markglm | shrink 0.7 | −49.8 / −34.8 (−42.3) | −15.8 | −22.1 | +0.049 | +0.110 | +0.17 | −0.56 |
| j16 60 markglm | rate cap | −2.49 / −1.32 (−1.91) | +0.2 | +0.3 | +0.003 | +0.002 | −0.20 | – |

The worst single fold is j16 f2 under Laplace: MAP error 8.95 → 14.32 cm, cov95 0.861 → 0.784, gap 0.64 → 1.37. Its best fold is j16 f0: info +7.7, MAP error 8.51 → 7.85 cm, gap 1.23 → 1.13.

### Where the change acts: by training occupancy of the animal's bin

Per observed held-out row, Δ evidence is the change in log p(y_t | y_<t) between variant and plug-in (both scored against the same flat). These rows sum to Δinfo × seconds.
- Classes: unvisited bins, then quintiles of training occupancy over running rows.
- Units: nats per second of rows in the class. The 10 s block-bootstrap CIs are in `out/tables.md`, section 3.

| fit | variant | unvisited | q1 | q2 | q3 | q4 | q5 |
|---|---|---|---|---|---|---|---|
| RS58 100 f0 | Laplace | −64 | −4.7 | −4.4 | −12.0 | −4.9 | −1.1 |
| RS58 100 f2 | Laplace | −40 (30 s of rows) | −21.2 | −12.8 | −6.2 | −3.3 | +1.4 |
| RS58 60 f2 | Laplace | −37 | −29.9 | −22.2 | −14.7 | −9.2 | −2.6 |
| SFA03 f0 | Laplace | +0.6 | −0.2 | +1.5 | +3.0 | +3.6 | +3.9 |
| SFA03 f2 | Laplace | −7.5 | −10.9 | −11.5 | −5.8 | −2.0 | +6.3 |
| j16 f0 | Laplace | +8.8 | +19.5 | +15.6 | +14.7 | +9.3 | +0.3 |
| j16 f2 | Laplace | −22.0 | −21.3 | −20.0 | −16.3 | −6.5 | +1.8 |
| RS58 100 f2 | moment-matched | −3.0 | −1.9 | −1.1 | −0.9 | −0.9 | −0.5 |
| RS58 60 f2 | moment-matched | −12.2 | −8.9 | −7.6 | −5.6 | −6.0 | −2.8 |

- **The Laplace effect is position-specific.** It is largest in unvisited and q1–q3 rows and small or slightly positive at q5. But its sign changes between folds of the same cell (j16: +19.5 vs −21.3 nats/s in q1).
- **Its Local-state change is also concentrated in unvisited rows:**
  - RS58 100: −1440 nats/s during 1.6 s (f0) and −232 during 30.2 s (f2);
  - j16 f2: −110.

### In-sample vs held-out over-confidence gap, by occupancy quintile (acausal, running rows)

The gap is mean Σ p log p − mean log p(x_true); the out-of-sample part is held − in. q1 is the lowest-occupancy quintile. Δ = variant − plug-in, with 10 s block-bootstrap 95% CIs.

| span | plug-in held / in / held−in, all rows | plug-in held − in, q1 | Laplace Δgap held, all | Laplace Δgap held, q1 | Laplace Δgap in, q1 | moment-matched Δgap held, q1 |
|---|---|---|---|---|---|---|
| RS58 100 span f0 | 1.29 / 0.40 / 0.89 | 1.41 | +0.01 [−0.11, +0.26] | +0.45 [−0.08, +1.33] | +0.07 | −0.01 |
| RS58 100 span f2 | 1.29 / −0.04 / 1.33 | 4.52 | +0.26 [+0.10, +0.43] | +1.49 [+0.79, +2.22] | +0.13 | +0.06 |
| RS58 60 span f0 | 3.06 / 2.07 / 0.99 | 1.70 | +0.18 [+0.01, +0.53] | +0.79 [−0.03, +2.09] | +0.13 | – |
| RS58 60 span f2 | 3.28 / 1.61 / 1.67 | 5.91 | +0.47 [+0.24, +0.68] | +2.25 [+1.43, +2.97] | +0.47 | – |
| SFA03 100 span f0 | 0.45 / 0.02 / 0.43 | 0.97 | −0.09 [−0.12, −0.06] | −0.03 [−0.08, +0.02] | −0.06 | −0.01 |
| SFA03 100 span f2 | 0.65 / −0.02 / 0.67 | 1.38 | −0.22 [−0.28, −0.17] | −0.13 [−0.31, +0.01] | −0.07 | −0.03 |

- **RS58 (both thresholds):** the Laplace version enlarges the out-of-sample gap in q1 (RS58 100 span f2: 4.52 → 5.88) and shrinks it slightly in q3–q5 (about −0.1).
- **SFA03:** the gap falls in every quintile, but it falls most at q4–q5 (−0.31, −0.34 on span f2), not in q1. The in-sample gap falls by a similar amount (−0.13 / −0.15 overall), so this is general broadening, not a correction of the out-of-sample part. Held − in changes by only +0.04 / −0.07.
- **Moment-matched:** every gap changes by at most 0.06.

### Held-out rate level vs the Laplace effect (`out/ratecal_*.json`)

Observed / expected spike count on the tracked trajectory, summed over components; "q1–q3 ratio" is the plug-in ratio over q1–q3 rows only.

| fit | held plug-in: unvisited, q1..q5 (total) | held Laplace total | train plug-in / Laplace total | Laplace Δinfo | Laplace Δ evidence in q1–q3 rows |
|---|---|---|---|---|---|
| RS58 100 f0 | 0.88, 1.04, 1.01, 0.65, 1.03, 0.93 (0.870) | 0.833 | 0.997 / 0.967 | −4.8 | −8.9 |
| RS58 100 f2 | 0.84, 0.95, 0.95, 1.00, 1.07, 1.04 (0.986) | 0.880 | 1.000 / 0.973 | −8.7 | −14.0 |
| RS58 60 f0 | 0.90, 1.06, 1.03, 0.66, 1.02, 0.94 (0.884) | 0.855 | 0.998 / 0.983 | −4.3 | −6.2 |
| RS58 60 f2 | 0.75, 0.93, 0.97, 1.01, 1.09, 1.06 (0.979) | 0.889 | 0.999 / 0.985 | −13.5 | −22.9 |
| SFA03 f0 | 1.51, 1.08, 1.13, 1.10, 1.08, 0.93 (1.030) | 0.996 | 1.001 / 0.979 | +3.0 | +1.6 |
| SFA03 f2 | 1.22, 0.71, 0.65, 0.89, 0.95, 1.06 (0.901) | 0.874 | 1.002 / 0.980 | −0.4 | −9.7 |
| j16 f0 | 1.16, 1.23, 1.21, 1.22, 1.22, 1.13 (1.183) | 1.100 | 0.999 / 0.973 | +7.7 | +16.6 |
| j16 f2 | 0.97, 0.90, 0.89, 0.89, 0.90, 0.94 (0.912) | 0.848 | 0.998 / 0.972 | −8.8 | −19.2 |

- **On training data the plug-in is calibrated and the Laplace mean rate is not.** The plug-in total is 0.997–1.002, as the GLM's intercept score equation requires. The Laplace mean rate over-predicts training counts by 1.5–3.3% overall and by 4–8% in q1.
- **Within SFA03 and within j16, the fold whose held-out firing exceeds the plug-in gains from the Laplace inflation; the other loses.** RS58 does not follow this pattern: both folds lose.
- **Across all 8 fits the relation is weak.** Spearman correlation between the q1–q3 ratio and Δinfo is +0.21; with Δ evidence in q1–q3 rows it is +0.29.

### Rate flags at unvisited bins (bin centres, summed over components, Hz)

Posterior variance of the log rate (rate-weighted mean over components) by training-occupancy quintile of the bin:

| cell | v, q1 → q5 | v, unvisited |
|---|---|---|
| RS58 100 µV | 0.39 → 0.07 | 0.78–0.93 |
| RS58 60 µV | 0.28 → 0.04 | 0.67–0.84 |
| SFA03 100 µV | 0.71–0.86 → 0.08–0.09 | 0.78–0.95 |
| j16 60 µV | 0.56–0.59 → 0.08 | 1.22–1.27 |

Maximum summed rate over all unvisited bins (R = spike-term rate, Leff = expected-count rate):

| fit | plug-in | Laplace R / Leff | moment-matched R / Leff |
|---|---|---|---|
| RS58 100 f0 | 2,906 | 3,787 / 4,548 | 2,254 / 2,513 |
| RS58 100 f2 | 7,037 | 7,244 / 8,127 | 5,452 / 6,082 |
| RS58 60 f0 | 5,788 | 10,430 / 13,284 | 5,700 / 5,743 |
| RS58 60 f2 | 23,586 | 23,809 / 26,551 | 18,860 / 20,828 |
| SFA03 f0 | 6,032 | 2,298 / 3,404 | 1,856 / 2,750 |
| SFA03 f2 | 874 | 1,216 / 1,328 | 790 / 825 |
| j16 f0 | 1,841 | 3,075 / 3,732 | 1,729 / 1,780 |
| j16 f2 | 1,399 | 3,268 / 4,005 | 1,348 / 1,372 |

- The Laplace version usually raises the extreme unvisited rates. The exception is SFA03 f0, where the plug-in's 6 kHz bin saturates (E[e^{−Dλ}] is bounded below).
- The moment-matched version lowers them modestly (by up to 70% at the SFA03 6 kHz bin, 20% at RS58).
- Neither removes the kHz-level summed rates, so the training-range cap is still needed.

## Inference (not directly measured)

- **Per-bin integration of a Poisson rate cannot produce an evidence discount.**
  - With the exact posterior (the Gamma case), the per-bin predictive is the plug-in up to log(T/(T+D)).
  - The Laplace version differs only through the exp(v/2) inflation of its mean rate, which the exact posterior does not have. What the Laplace predictive measured here is therefore a position-dependent upward shift of rates at thin positions.
  - Its held-out value depends on fold-specific rate drift at those positions, which is why its sign flips between folds of one cell. It does not represent uncertainty.
- **The out-of-sample over-confidence at low occupancy most likely needs joint integration.** The rate error at a thin position is shared by every bin of a visit, so β would have to be integrated jointly across those bins: overdispersion over a visit (variance m + v·m² over the visit's expected count m), not per bin. The per-bin HMM factorization cannot express this. The obvious approximations are a window- or visit-level Poisson-lognormal term, or equivalently a position-specific tempering of the spike evidence by about 1/(1 + v(x)·m(x, W)) over an error-persistence window W. Neither is tested here.

## What it would take in the package, and decode cost

- **Non-local states:** v_k at bin centres (NB × K; 548 × 703 for RS58, about 1.5 MB in float32) plus the transform at predict. The maps log R and Leff are computed once per model, so decoding cost is unchanged.
- **Local state:** v_k(x) at the tracked position. Interpolating the bin-centre diagonal is not good enough for the Laplace version: log R error is 0.09 nats at the 99th percentile and 0.15 at the maximum (`out/vinterp_*.json`). It is good enough for the moment-matched version at the 99th percentile (0.0006) but not at the maximum (0.11). Options:
  - Store the stencil blocks of C_k: about 10 entries per bin per component; RS58 548 × 10 × 703 ≈ 3.9M floats.
  - Store the fit's cell design matrix, cell exposure and penalty (RS58 12.5k × 238; j16 19.5k × 766) and rebuild the Hessians at load: 22–26 s CPU for the probe fits, 83 s for the j16 mark GLM (p = 766).
  - Store per-component Cholesky factors: 160 MB (RS58) to 1.1 GB (j16) in float32, too large.
- **Decode cost on 4 CPU cores, per held-out fold:**

  | fit | plug-in decode (s) | predictive decode (s) |
  |---|---|---|
  | RS58 | 65 | 150 |
  | SFA03 (687 s fold) | 150 | 410 |
  | j16 | 230 | 375 |

  That is 1.6–2.7× the plug-in time, all of it in the Local-state transform: about 85M (row, component) pairs per RS58 fold, through the quadrature. A closed form would remove most of that.
- **I would not put this in the package as it stands.** The Laplace version is not a reliable gain, and the moment-matched version is about neutral.

## What remains unknown

- **Joint (visit-level) integration.** Whether integrating β jointly over the bins of a visit gives the intended low-occupancy discount without lowering held-out information. Not built.
- **Exact GLM posterior at thin positions.** For the penalized GLM, the exact posterior at thin positions was not checked by MCMC. The Gamma case shows the direction of the Laplace bias; the size of the bias for the GLM at thin positions is not measured.
- **Soft-assignment uncertainty** is ignored. It would add variance mostly to overlapping components.
- **Only two folds per cell.** Because the sign of the Laplace effect flips between folds, two folds cannot pin down its mean. Fold 4, the j16 in-sample decodes, SFA03 60 µV and j16 100 µV were cut.
- **Why RS58 loses in both folds** when its held-out low-occupancy firing ratio is near 1 in f2. The RS58 q3 class with ratio 0.65 in f0 at both thresholds (one region where the held-out animal fires far below training) is unexplained.

## Files (all under the folder above)

- **Scripts** (`scripts/`):
  - `predlib.py`: Laplace covariance rebuild, quadrature, predictive and shrink models, Local-state correction.
  - `run_fit.py`: decodes and per-row arrays.
  - `summarize.py`: the tables.
  - `numcheck.py`, `mccheck.py`, `vinterp.py`, `ratecal.py`: the checks.
  - `queue1.sh`, `queue4.sh`: the queues that ran. `queue2.sh` and `queue3.sh` were stopped while still waiting and ran nothing.
- **Outputs:**
  - `out/tables.md`: all tables with CIs.
  - `out/runs/<dataset>__<cell>__fit<F>_span<S>{.json, __<variant>.npz, __bins.npz}`.
  - `out/numcheck.txt`, `out/mccheck_rs58_thr100_f0.txt`, `out/ratecal_*.json`, `out/vinterp_*.json`.
- **Logs:** `logs/` (per job), `logs/done.txt` (what completed).
