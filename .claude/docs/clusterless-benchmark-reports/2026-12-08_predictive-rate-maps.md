# Predictive rates: decoding with the rate maps' posterior uncertainty (RS58 and SFA03 CA1, 60 µV pca16 probe_l10 K=64, folds 0/2/4)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/predictive_rates/` on breeze. Run conditions:
- CPU only, on cores 72–75, at `nice 19` / `ionice` idle, with JAX on CPU.
- No refits, no GPU, nothing written outside this folder.
- The pre-stated rule is in `RULE.md`, written at 05:04 PST, before any scoring.
- The runner (`scripts/run_all.sh`, launch command in `STATUS.md`) produced every table below.

## Short answer

- **Only the per-bin predictive (`pb_mm`) meets the rule, and its gain is tiny.** Paired against the point estimate, pooled over folds:
  - RS58: identity while running +0.6 [0.3, 0.9], rate-adjusted full +0.4 [0.2, 0.6] nats/s.
  - SFA03: +0.8 [0.6, 1.1] and +0.3 [0.2, 0.5].
  - Every fold has the same sign.
  - Supported non-local events lost: 19 and 19, against churn's 97 and 148.
  - Mechanism: it lowers a few uncertain, high-rate components (a soft rate cap). It does not discount count evidence in general.
- **The expected-log-likelihood forms improve SFA03 but cost too much non-local content.** These are the persistent forms that keep the HMM factorization (`elbo_mm`, `elbo`).
  - SFA03: +2.6 / +2.4 (`elbo_mm`). RS58: +0.2 / +0.7, with intervals that include 0.
  - They lose 227–497 supported events, 2–3× churn.
  - Reason: they penalize every spike at an uncertain position, which moves the posterior toward well-sampled positions and toward Local.
- **The visit-level persistent form loses badly on both sessions.** This is the Gamma-conjugate history update (`hist0.25`, `hist1`).
  - RS58 rate-adjusted full: −13 to −19 nats/s.
  - It raises own-shank information, because the map adapts to recent spikes. But under the visit assumption the decoded spikes also reshape the maps at every candidate position, which blurs the position evidence.
- **The posterior-mean rate exp(μ + v/2) (`mean_lap`) is worse.** Identity while running −3.0 (RS58) and −1.6 (SFA03).
- **None of these comes close to the shared negative-binomial gain** (+4 to +9 nats/s on the same scores). The rate-map posterior from the training fit does not explain most of the excess count evidence.

## Derivation (plain language, exact formulas)

**Model and posterior.** For a candidate position x the spikes of a shank are a marked Poisson process with
intensity λ(x, m) = Σ_k λ_k(x) g_k(m) + β q(m). Each component's map is log λ_k(x) = b(x)ᵀβ_k, fitted as the mode
of its penalized Poisson objective. Its Laplace posterior (the fit's own curvature plus the Whittle–Matérn 10 cm
prior, rebuilt exactly from the fit's position cells, exposure, basis and penalty with `rate_uncertainty/predlib.py`)
is β_k ~ N(β̂_k, (H_k + 2P)⁻¹), H_k = Σ_c w_c λ_k(x_c) b_c b_cᵀ. So η_k(x) = log λ_k(x) ~ N(μ_k(x), v_k(x)),
μ = b(x)ᵀβ̂, v = b(x)ᵀΣ_k b(x). Components are treated as independent (separate objectives; soft assignments fixed).
Everything comes from the training fold.

**Centring.** For a single rate with N₀ training spikes in T₀ s the exact posterior is Gamma(N₀, T₀): its mean rate
N₀/T₀ equals the fit's mode rate, and E[log λ] = ψ(N₀) − log T₀ ≈ log(N₀/T₀) − 1/(2N₀), Var[log λ] ≈ 1/N₀ = v.
A lognormal centred at the mode, N(μ, v), inflates the mean rate by e^{v/2}; the moment-matched lognormal
N(μ − v/2, v) gets both moments right. The "_mm" variants use the moment-matched form; "mean_lap" and "elbo" use the
mode-centred form (the literal Laplace approximation), for comparison.

**What the right answer is.** The map is drawn once and then fixed for the whole held-out session. For a path
x₁:T the correct likelihood is the marginal p(y₁:T | x₁:T) = E_β[Π_t p(y_t | x_t, β)], which does not factor
over 2 ms bins. For one rate visited for n bins (total exposure W, expected count m = Wλ̂, observed N), with
v = 1/N₀ small, expanding the exact Gamma marginal gives

  log p_persistent − log p_plug-in ≈ (v/2)·[(N − m)² − N].

Two pieces: −vN/2 is a per-spike "Occam" penalty for using an uncertain map (it factors over bins); +(v/2)(N − m)²
is over-dispersion relief: when the visit's count departs from the map's prediction, an uncertain map is
forgiven. The second piece couples all bins of the visit and is the part that discounts count evidence at thin
positions.

**The three tractable forms (all keep the HMM's per-bin factorization):**

1. *Plug-in posterior-mean rate* (`mean_lap`): λ_k → exp(μ_k + v_k/2) in both the spike term and the count term
   (under the moment-matched posterior the mean rate is the plug-in itself, and its median exp(μ − v/2) is a pure
   downward shift; so the only non-trivial version is the mode-centred mean).
2. *Per-bin predictive integration* (`pb_mm`): β integrated independently in every 2 ms bin:
   E[Π_j λ(x, m_j) e^{−dΣ_kλ_k}] = Π_k M0_k · Π_j(Σ_k g_k(m_j) R_k + bg_j), M0 = E[e^{−d e^η}],
   R = E[e^η e^{−d e^η}]/M0, by adaptive Gauss–Hermite (predlib.transform 'exact_mm'). This treats the map as
   redrawn every bin, i.e. as an independent per-bin gain; but within 2 ms the over-dispersion term is v·m_t² ≈ 0,
   so it reduces to the plug-in (exact Gamma case: the plug-in up to (T₀/(T₀ + d))^{N₀}). It does not over-discount;
   it hardly discounts at all.
3. *Persistent forms.*
   - `elbo_mm` / `elbo`: the expected log likelihood Σ_t E_q[log p(y_t | x_t, β)] = Σ_j E_q[log λ(x, m_j)] − d Σ_k E_q[λ_k(x)]
     — the standard variational (VB-HMM) emission for a parameter that is fixed across time; by Jensen it is a lower
     bound on the log persistent marginal. Spike term by lognormal moment matching of the mixture
     (Fenton–Wilkinson): E log(Σ_k g_k λ_k + bg) ≈ log M − ½ log(1 + V/M²), M = Σ_k g_k E[λ_k] + bg,
     V = Σ_k g_k² Var[λ_k], Var[λ_k] = E[λ_k]²(e^{v_k} − 1) (exact when one component carries the spike).
     `elbo_mm`: E[λ_k] = λ̂_k, so the count term is the plug-in and only the spike term changes (≈ −v/2 per spike at
     the component that carries it). `elbo`: E[λ_k] = e^{μ+v/2} (count term inflated too). This form captures
     the −vN/2 piece only, not the over-dispersion relief.
   - `hist0.25`, `hist1`: the chain rule p(y₁:T | x) = Π_t p(y_t | y_<t, x). For a Cox process whose rate map is
     random but persistent, the conditional intensity given the past spikes is the posterior-mean rate given those
     spikes. With a Gamma prior moment-matched to the Laplace posterior (mean λ̂_k, CV² = v_k) the update is
     closed-form: λ_k(x | H_t) = λ̂_k(x)·(1 + v_k(x) n_k(x, t)) / (1 + v_k(x) λ̂_k(x) T_W(t)), where n_k is the
     component's soft spike count (responsibilities g_k λ̂_k / λ at x) over the previous W s and T_W the observed
     window duration; it enters both the count term and the spike term, so identity (λ_k/Λ) and count change
     together. For one Gamma rate this chain rule reproduces the exact persistent marginal, both pieces included.
     The approximation is the *visit assumption*: the window's spikes are treated as emitted at the candidate
     position (Local: the tracked bin; non-local: each bin). It is causal (20 ms blocks; the current block does not
     update itself). W = 0.25 s and 1 s were fixed before scoring.

Worked check of these statements (exact Gamma posterior, `out/gamma_example.md`): over a 1 s visit with N₀ = 5
(v = 0.2), m = 10: per-bin − plug-in = −0.000 / −0.020 / −0.060 nats for N = 5 / 10 / 20; expected-log-lik − plug-in
= −0.52 / −1.03 / −2.07; exact persistent − plug-in = +0.59 / −0.56 / +1.95.

**Implementation.** For every variant, the correction (variant − plug-in) is computed from the same components
(each spike's component log densities, its background term, and the rates at the bin centres for the non-local
columns or at the interpolated tracked position for Local; v at the tracked position from the bin covariances
through the basis' interpolation weights) and added to the fit's own face-value log likelihood; No-Spike is
unchanged; the result goes to the fit's own predict(). The plug-in part of my reconstruction matches the package's
likelihood (non-local columns: x-dependence of the residual ≤ 3.3e-4 nats per bin, 99th percentile 6e-5; Local
≤ 1e-4 nats per bin).

## σ² sanity checks (measured; `out/sigcheck_*.json`)

**Training data** (fold-0 fits; v of every component at every interior bin, by training occupancy of the bin).

| bin occupancy | RS58 bins | RS58 v median (component) | RS58 v rate-weighted | SFA03 bins | SFA03 v median | SFA03 v rate-weighted |
|---|---|---|---|---|---|---|
| unvisited | 35 | 0.84 | 0.53 | 45 | 0.85 | 0.72 |
| (0, 1] s | 329 | 0.30 | 0.14 | 237 | 0.69 | 0.34 |
| (1, 5] s | 174 | 0.097 | 0.044 | 141 | 0.26 | 0.080 |
| (5, 20] s | 7 | 0.033 | 0.016 | 37 | 0.15 | 0.043 |
| > 20 s | 3 | 0.009 | 0.004 | 25 | 0.048 | 0.015 |

- Spearman(log occupancy, log v), rate-weighted: −0.85 on RS58, −0.94 on SFA03.
- v is large where exposure and spikes are thin, and shrinks with exposure.

**Simulation on the fit's own basis, exposure and penalty.**
- Setup: the 8 highest-count components of the busiest electrode as true maps; Poisson cell counts; refit with the package's `fit_prepared_rate_maps`, 30 replicates; exposure ×1 and ×4.
- Laplace v vs the replicate variance of the fitted log rate:
  - RS58: ratio of replicate variance to v is 0.96 in bins above 5 s, 0.83 at (1, 5] s and 0.50 in unvisited bins.
  - Coverage of ±1.96√v: 0.91–0.97.
- With 4× exposure, v falls to 0.26–0.31× in visited bins (≈ 1/4) and 0.39× in unvisited bins, where the prior dominates.
- SFA03 is the same, with more prior dominance at thin bins: ratio 0.11–0.39 there, coverage 0.97–0.99.
- So v is a posterior variance: it includes the prior's uncertainty, which the replicate spread of the shrunk estimate does not contain. It is conservative where the prior dominates.

## Reproduction check (measured)

- **v scaled by 1e-8** (RS58 fold 0, A-AB). Every variant reproduces the stored point-estimate decode:
  - per-bin s_full / s_id / s_cnt / full_g within 6e-7 nats;
  - state probabilities within 4e-7;
  - marginal likelihood identical (−6165816.8).
- **Plug-in reconstruction vs the package.** My plug-in terms, which every correction is built from, match the package's likelihood:
  - non-local columns: x-dependence of the residual ≤ 3.3e-4 nats per bin, 99th percentile 6e-5;
  - Local: ≤ 1e-4 nats per bin.
- **The face rows are the stored count_evidence decodes**, which match checks2 to ≤ 1.5e-6. Pooled face levels equal the count_evidence report (RS58 count part 63.3, raw full 115.5, rate-adjusted 89.9).
- **Rebuilt fit quantities match** (as in rate_uncertainty):
  - bin-centre maps from the stored coefficients ≤ 9e-6;
  - basis identical;
  - exposure exact;
  - Hessian vs the package ≤ 2e-7 relative.

## Common-events scores, paired variant − point estimate (measured; `out/tables.md`)

Method:
- Units: nats/s, acausal, both split directions summed, probe_l10 judge.
- Pooled over folds 0/2/4 (mean of fold estimates; 95% interval from the mean of the folds' 10 s block-bootstrap draws).
- Reference levels and score definitions are identical to count_evidence (its scoring functions are imported unchanged).

**RS58 60 µV.** Face levels: identity running 31.9, identity still 115.9, rate-adjusted full 89.9, raw full 115.5, count part 63.3.

| variant | identity running | identity still | rate-adjusted full | rate-adj. full running | raw full | count part |
|---|---|---|---|---|---|---|
| mean_lap (a) | −3.0 [−3.8, −2.2] | −0.1 [−1.0, +0.7] | −0.5 [−1.2, +0.1] | −1.4 | −0.3 | +0.6 |
| **pb_mm (b)** | **+0.6 [+0.3, +0.9]** | +0.3 [+0.1, +0.4] | **+0.4 [+0.2, +0.6]** | +0.5 | +0.4 | +0.0 |
| elbo_mm (c) | +0.2 [−1.9, +2.3] | +1.5 [+0.4, +2.5] | +0.7 [−0.4, +1.9] | +0.5 | +1.0 | +0.1 |
| elbo (c, mode-centred) | −2.7 [−5.1, +0.2] | +1.2 [−0.3, +2.7] | −0.3 [−1.9, +1.3] | −1.6 | +0.6 | +0.8 |
| hist0.25 (c, visit-level) | −7.6 [−8.9, −6.3] | −8.8 [−12.2, −5.5] | −13.3 [−16.2, −10.7] | −11.2 | −18.3 | −8.3 |
| hist1 (c, visit-level) | −6.1 [−8.1, −3.8] | −17.3 [−20.8, −13.7] | −19.2 [−22.8, −15.7] | −7.9 | −31.5 | −17.1 |

**SFA03 CA1 60 µV.** Face levels: identity running 15.5, identity still 23.9, rate-adjusted full 16.4, raw full 32.3, count part 19.1.

| variant | identity running | identity still | rate-adjusted full | rate-adj. full running | raw full | count part |
|---|---|---|---|---|---|---|
| mean_lap | −1.6 [−2.4, −0.7] | −1.3 [−2.3, −0.3] | −0.1 [−0.9, +0.6] | +0.3 | −2.0 | −1.7 |
| **pb_mm** | **+0.8 [+0.6, +1.1]** | +0.1 [+0.0, +0.3] | **+0.3 [+0.2, +0.5]** | +0.8 | +0.3 | −0.1 |
| elbo_mm | +2.6 [+0.6, +4.4] | +2.0 [+1.1, +2.8] | +2.4 [+1.4, +3.3] | +3.0 | +1.6 | −0.5 |
| elbo | +2.1 [+0.1, +4.0] | +0.4 [−0.5, +1.2] | +1.7 [+0.5, +2.8] | +2.9 | +0.5 | −0.8 |
| hist0.25 | −2.4 [−4.0, −0.7] | −2.3 [−3.5, −1.1] | −4.1 [−5.4, −3.0] | −2.9 | −5.4 | −1.1 |
| hist1 | −1.0 [−2.5, +0.7] | −7.1 [−9.0, −5.3] | −7.4 [−9.1, −5.8] | −1.0 | −11.4 | −2.8 |

**Per fold** (full table in `out/tables.md`):
- **pb_mm**: identity running is positive in all 6 session-folds (+0.5 to +1.1). Rate-adjusted full is +0.1 to +0.7 in all 6; SFA03 fold 0 is +0.1 [−0.4, +0.5].
- **elbo_mm**: varies by fold. RS58 identity running is +2.0 / −0.4 / −1.1 by fold; SFA03 is +4.2 / +0.4 / +3.2.

**RS58 100 µV contrast** (not judged; same pattern, smaller):

| variant | identity running | rate-adjusted full | lost supported (churn 86) |
|---|---|---|---|
| pb_mm | +0.2 [−0.1, +0.4] | +0.1 [−0.0, +0.2] | 11 |
| elbo_mm | +0.6 [−1.2, +2.4] | +0.9 [−0.4, +2.0] | 183 |
| mean_lap | −2.6 | −0.6 | 111 |
| hist0.25 / hist1 | −3.6 / −5.7 | −4.6 / −7.8 | 64 / 164 |

## Where each variant acts (measured)

Paired change on running rows, by the training occupancy of the animal's bin. Units: nats per second of rows in the class, identity / rate-adjusted full; folds and both splits summed.

| variant | RS58 unvisited (26 s) | RS58 (0,1] s (82 s) | RS58 (1,5] s (164 s) | RS58 > 5 s (56 s) | SFA03 unvisited (8 s) | SFA03 (0,1] s (27 s) | SFA03 (1,5] s (104 s) | SFA03 > 5 s (170 s) |
|---|---|---|---|---|---|---|---|---|
| mean_lap | −6.3 / −3.2 | −5.0 / −3.1 | −3.0 / −1.4 | +1.0 / +1.7 | +3.2 / +8.4 | −0.8 / +2.0 | −2.6 / −0.8 | −0.9 / +0.9 |
| pb_mm | −1.0 / −1.0 | +0.4 / +0.3 | +0.7 / +0.6 | +1.4 / +1.5 | +0.5 / −0.5 | +0.6 / +0.6 | +0.9 / +0.9 | +1.0 / +1.0 |
| elbo_mm | −17.6 / −17.8 | −4.3 / −3.8 | +0.8 / +1.4 | +12.0 / +11.3 | −19.7 / −27.1 | +0.1 / +1.1 | +1.8 / +3.0 | +5.1 / +5.3 |
| hist0.25 | −6.8 / −16.0 | −4.6 / −8.4 | −5.5 / −7.9 | −19.9 / −25.3 | +10.1 / +13.5 | −0.1 / −1.6 | −1.6 / −1.6 | −4.4 / −4.6 |
| hist1 | −20.1 / −28.9 | −5.9 / −9.0 | −3.7 / −4.2 | −8.2 / −10.0 | +6.7 / +7.9 | +0.2 / −1.2 | +0.1 / +1.4 | −2.2 / −2.1 |

- **elbo_mm** does what its formula says. It penalizes spikes at uncertain positions, so the decoder loses where the animal really is at a thin position (−18 to −27) and gains at well-sampled positions (+5 to +12). It treats thin positions as less plausible rather than less certain.
- **pb_mm** is small everywhere and slightly positive outside unvisited bins.

**How far pb_mm moves the rates** (bin-centre maps, fold-0 fits; `out/pbcheck_*.json`):
- Median change in the log spike-term rate: −0.0001 in bins above 5 s, −0.0014 / −0.0010 at (0,1] s (RS58 / SFA03), −0.004 / −0.002 in unvisited bins.
- Components above 100 Hz: median −0.034 / −0.060, 1% tail −0.42 / −2.24.
- Largest drop in one bin's summed expected-count rate: 16% (RS58) and 85% (SFA03, the unvisited multi-kHz bin the rate-cap study flagged).
- So pb_mm is in effect a soft cap on high, poorly supported rates: the per-bin saturation E[e^{−dλ}] with λ uncertain.
- For comparison, mean_lap raises rates by exp(v/2): rate-weighted +0.33 (RS58) and +0.24 (SFA03) in unvisited bins.

## Non-local content vs churn (measured)

- **Method:** A-restricted decodes, both directions, folds pooled. Events: P(NL) > 0.8 for ≥ 40 ms. Support: the held-out shanks' identity under the face posterior minus under Local at the tracked position, as count_evidence defined it.
- **Churn reference:** the stored K=128 fit vs K=64.

| variant | RS58 kept | RS58 lost supported / unsupported | RS58 support lost | SFA03 kept | SFA03 lost supported / unsupported | SFA03 support lost | NL MAP shift ≤ 10 cm (RS58 / SFA03) |
|---|---|---|---|---|---|---|---|
| churn K128 | 92.5% | 97 / 115 | 1.2% | 90.8% | 148 / 158 | 2.2% | 77.3% / 73.5% |
| mean_lap | 93.2% | 83 / 108 | 1.0% | 85.9% | 247 / 224 | 3.5% | 86.9% / 82.0% |
| **pb_mm** | 97.9% | **19 / 39** | 0.2% | 98.4% | **19 / 33** | 0.2% | 97.5% / 97.5% |
| elbo_mm | 82.5% | 227 / 267 | 3.0% | 77.3% | 395 / 363 | 6.7% | 80.5% / 74.3% |
| elbo | 79.8% | 273 / 298 | 3.7% | 72.0% | 497 / 438 | 8.6% | 75.5% / 70.4% |
| hist0.25 | 96.9% | 43 / 44 | 0.5% | 98.1% | 39 / 26 | 0.7% | 77.4% / 74.6% |
| hist1 | 88.8% | 163 / 153 | 2.3% | 93.2% | 132 / 96 | 2.3% | 67.5% / 64.9% |

- Face had 2,820 events on RS58 and 3,343 on SFA03.
- P(NL) while running: face 0.62 / 0.57; elbo_mm 0.50 / 0.43; pb_mm 0.61 / 0.56.

## All-shank decodes (not deciding; measured)

- Info: per-row log p(y_t | y_<t) minus that of the stored plug-in frozen-mark flat.
- Exp/obs: held-out count predicted by the Local-state intensity at the tracked position over the observed count, all shanks. Low occupancy: < 5 s of training occupancy (RS58 114–122 s and SFA03 60–68 s of rows per fold).
- Coverage and MAP error: p(x | NL), running rows.

| variant | RS58 info | RS58 exp/obs all / running / still / low occ. | RS58 cov95 / err cm | SFA03 info | SFA03 exp/obs all / running / still / low occ. | SFA03 cov95 / err cm |
|---|---|---|---|---|---|---|
| face | 775.1 [737.4, 814.3] | 1.093 / 0.989 / 1.263 / 1.138 | 0.587 / 6.33 | 364.5 [335.8, 395.2] | 1.064 / 0.884 / 1.214 / 1.069 | 0.681 / 8.37 |
| mean_lap | 768.3 | 1.167 / 1.059 / 1.344 / 1.256 | 0.577 / 6.54 | 366.9 | 1.093 / 0.920 / 1.238 / 1.162 | 0.683 / 8.14 |
| pb_mm | 771.0 | 1.089 / 0.986 / 1.256 / 1.131 | 0.587 / 6.30 | 362.0 | 1.063 / 0.884 / 1.214 / 1.068 | 0.683 / 8.24 |
| elbo_mm | 714.0 | 1.093 / 0.989 / 1.263 / 1.138 (count unchanged by construction) | 0.568 / 6.68 | 314.4 | as face | 0.690 / 7.47 |
| elbo | 709.9 | as mean_lap | 0.558 / 6.93 | 313.8 | as mean_lap | 0.679 / 7.31 |
| hist0.25 | 815.1 | 1.058 / 0.964 / 1.210 / 1.082 | 0.602 / 6.81 | 410.1 | 1.056 / 0.882 / 1.202 / 1.046 | 0.659 / 9.09 |
| hist1 | 793.8 | 1.033 / 0.943 / 1.180 / 1.043 | 0.638 / 6.90 | 411.5 | 1.045 / 0.876 / 1.186 / 1.014 | 0.692 / 8.94 |

- **No static variant fixes the low-occupancy over-prediction** (1.14 RS58, 1.07 SFA03).
  - pb_mm barely moves it (1.131).
  - The exp(v/2) mean rate makes it worse (1.256).
- **Only the history forms bring expected counts toward observed (1.04–1.08).** They do it by adapting to the held-out spikes themselves, and on the deciding scores that adaptation costs more than it gains.
- **Own-flat information follows the same split.** It rises with the history forms (+19 to +47 nats/s) and falls 50–65 with the expected-log-likelihood forms (the per-spike penalty). Neither matches the held-out-shank scores, which is why own-flat information is not deciding.

## Verdict against the pre-stated rule (`RULE.md`; computed by `prtable.py`)

| variant | 1: id running and rate-adj. no worse, both sessions | 2: one of them better on both | 3: lost supported ≤ churn (RS58 97, SFA03 148) | candidate |
|---|---|---|---|---|
| mean_lap | no (id running −3.0, −1.6) | no | no (SFA03 247) | **no** |
| **pb_mm** | yes | yes (both scores better on both) | yes (19, 19) | **yes** |
| elbo_mm | yes | no (RS58 intervals include 0) | no (227, 395) | **no** |
| elbo | yes | no | no (273, 497) | **no** |
| hist0.25 | no | no | yes (43, 39) | **no** |
| hist1 | no | no | no (RS58 163) | **no** |

**pb_mm is the only candidate.**
- Its effect is +0.3 to +0.8 nats/s, about 2–5% of the face identity-while-running level.
- It is about a tenth of the shared NB gain's improvement on the same scores (count_evidence: +4 to +9).
- At 100 µV its intervals include 0.

## Caveats

- **Laplace posterior, components independent, soft assignments fixed.** Uncertainty about which component a training spike belonged to is ignored; it would add variance mostly where components overlap. The simulation checks v's calibration for the GLM step only.
- **Visit assumption in hist.** It attributes the past W seconds' spikes to every candidate position, including positions the animal (or a replay) never occupied in that window. That lets the decoded spikes reshape the maps everywhere, which is the likely cause of the losses. The correct persistent update weights each past spike by the decoder's own posterior over where it was emitted (an assumed-density filter over maps and position jointly). That needs a custom filter loop and was not built; it is untested.
- **Only two persistent windows were tried** (0.25 s, 1 s), fixed before scoring. The expected-log-likelihood form is a lower bound on the persistent marginal. It contains the Occam penalty but not the overdispersion relief, so it cannot discount count evidence by construction.
- **pb_mm's gain is tiny, and its mechanism is a soft rate cap.** It is not uncertainty-aware discounting in any broad sense. The earlier rate-cap study gained +0.7 to +0.8 info on RS58 with a hard cap.
- **Own-flat information uses the stored plug-in flat for every variant** (decoded at face value); the flat was not given its own uncertainty. The earlier study found the difference ≤ 0.06 nats/s.
- **The decision rule was applied as written.** The 100 µV cell is a contrast only.

## Measured vs inferred

- **Measured:**
  - every table above;
  - the σ² checks;
  - the reproduction checks;
  - the Gamma worked example (`out/gamma_example.md`);
  - the pb_mm rate shifts.
- **Inferred:**
  - That per-bin integration cannot discount count evidence in general. This is shown analytically for the Gamma case and is consistent with pb_mm's tiny rate changes.
  - That elbo's content loss comes from its per-spike penalty moving mass toward well-sampled positions and Local. This rests on the occupancy breakdown and the fall in P(NL).
  - That the history forms fail because of the visit assumption. Not tested against the joint-filter alternative.
  - That no form built from the training rate-map posterior alone reproduces the NB gain. This rests on the tried variants only.

## Files (all under the folder above)

- `RULE.md`: the pre-stated rule.
- `STATUS.md`: launch / resume command and runner description.
- `scripts/run_all.sh`: self-driving runner (markers, locks, PAUSE, cores 72–75).
- `scripts/steps_main.txt`: the steps; `steps_test.txt` was the tested slice.
- `scripts/prdecode.py`: the variants and decodes.
- `scripts/prtable.py`: the tables and the verdict.
- `scripts/make_draft.py`: the results draft.
- `scripts/sigcheck.py`, `scripts/pbcheck.py`, `scripts/gamma_example.py`: the checks.
- `out/tables.md`, `tables.json`: final tables.
- `out/RESULTS_DRAFT.md`: script-generated draft.
- `out/<dataset>/f<fold>/<alt_AB|alt_BA|full>/<tag>.npz`: per-row outputs.
- `out/sigcheck_*.json`, `out/pbcheck_*.json`, `out/gamma_example.md`, `out/derivation.md`.
- Logs: `logs/main/`, plus `logs/queue.log` and `logs/job_*.log` for steps s01–s08, which ran under the earlier queue runner.

The runner finished at 08:39 PST Dec 8 with all 32 steps done. Nothing remains to run after the reboot: rerunning the launch command only re-checks the markers.

