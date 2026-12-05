# Spike dependence in clusterless decoding fits (existing fits, no refits)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/dependence/` (`scripts/`, `out/`, `logs/`).
- Ran on breeze, CPU only: cores 92-95 (`taskset`), `nice 19` / `ionice -c3`, JAX on CPU, no GPU.
- tmux session `dependence`; all its jobs have finished.
- About 5 CPU-hours.

## Answer

1. **Variance excess.** At a 60 µV threshold, while the animal runs, summed position evidence has more variance than the position-matched Poisson null predicts:
   - **within one clip length (< 0.93 ms):** 1.7-1.8 times;
   - **within 2 ms:** 2.0-2.4 times;
   - **within 20 ms:** 4.5-6.5 times.

   These figures are for RS58 (2 folds) and SFA03, using contrasts between the tracked position and fixed far positions, in-sample and held out. At 100 µV the same quantities are 1.1, 1.2 and 1.9-2.1. When the animal is still, they are 1.1-5.5 times larger again.
2. **What carries it, and how it matches the over-confidence.**
   - The short-lag excess that separates 60 from 100 µV comes mostly from two kinds of spike pair:
     - pairs on different shanks within ±2 ms. This is population-wide synchrony: 10-18% more coincidences than a ±25 ms jitter null, across all shank pairs, and not amplitude copies.
     - pairs on the same shank but in different components, 0.1-0.5 ms apart.
   - Pairs in the same component contribute little, and about the same amount at both thresholds.
   - Dividing the log likelihood by w ≈ 1.9 removes the in-sample over-confidence on both datasets (RS58 1.61 → -0.13 nats, SFA03 1.21 → -0.07). That factor is the size of the ≤ 2 ms excess and of the 60/100 µV ratio.
   - The 20 ms-1 s excess would over-correct several-fold.
3. **The self-excitation term.**
   - **What it does:** a post-hoc additive self-excitation per component (τ = 1 and 10 ms, fitted on the training span) attributes 16% of 60 µV spikes to offspring. It improves held-out log likelihood: +0.14 nats/spike at the tracked position and +190 nats/s in the HMM marginal. It also improves coverage.
   - **Limit:** it removes only 40% of the in-sample gap (1.61 → 0.97). Most of that reduction (0.44 of 0.64 nats) is matched by a position-free term of the same size with no history in it.
   - **What it cannot reach:** a per-component term has no access to the cross-shank and cross-component synchrony that carries most of the short-lag excess.

## What was computed (method in one paragraph per part)

- **Per-spike evidence.** l_i(x) = log λ(x, m_i) for every interior bin was recomputed from each fit's own mark mixture, rate maps and background (`evidence.py`). Two kinds of contrast:
  - **ref:** f = l_i(x_animal) - l_i(b), for 8 fixed, well-visited bins spread over the arena. A bin is used only when it is ≥ 20 cm from the animal; the 8 are pooled.
  - **post:** f = l_i(x_animal) - Σ_x w(x) l_i(x), where w is the fit's own acausal p(x | non-local) at the spike's 2 ms row.
- **Null and estimator.** Campbell-Mecke: Var(Σ_W f) = Σ f² (the Poisson term) + Σ_{i≠j} cov.
  - The conditional mean of the summed evidence per 2 ms row is estimated from rows that match the animal's 3 cm bin and run/immobile class, taken 5-120 s away. This keeps each spike's position and the rate inhomogeneity, and stays local enough in time to cancel drift.
  - **Pairs ≤ 20 ms:** counted spike by spike, by sample lag and pair type (same shank and same mark-only top component; same shank, other component; other shank). The null comes from the matched evidence rate at the partner's row.
  - **20 ms-1 s:** row cross-products R^A_t R^B_{t+k}, where the past and future matched means come from disjoint rows ≥ 10 s apart, so the estimate is unbiased.
  - **VIF(L)** = 1 + excess(|dt| ≤ L) / Σ f². The "window" VIF weights each pair by 1 - |dt|/L, which equals the variance of sums over windows of length L. CIs are 10 s block bootstraps over anchor spikes.
  - **Run/immobile:** the anchor spike's row is classed by speed above or below 4 cm/s.
- **Tempered and self-exciting re-decodes** (`redecode.py`). The package's own log likelihood is injected into the fit's own predict (the checks2 override hook), either divided by w or with the self-excitation delta added. Gap, cov95 and the other measures are computed exactly as in checks2 `insample.py`.
- **Self-excitation** (`selfexc.py`):
  - Per shank: λ(x, m | H) = Σ_k [c_k λ_k(x) + Σ_τ α_kτ h_kτ(t)] g_k(m) + β q(m).
  - h_kτ(t) = Σ_{j<t, same shank} exp(-(t - t_j)/τ)/τ · ρ_jk, where ρ_jk are mark-only responsibilities, so the history does not depend on position.
  - c and α are fitted by EM, by maximum likelihood at the tracked position on the training rows. This is concave for fixed τ.
  - The flat model is rebuilt consistently: c_k λ_k(x) is replaced by c_k times the training mean of λ_k, with the same history term.
  - In the decode, No-Spike is unchanged, and the x-independent offspring compensator is booked in the parent spike's row.

## Validation (measured)

| check | published | here |
|---|---|---|
| RS58 60 µV fit f0, span f2 (in-sample) gap | 1.61 | 1.614 |
| RS58 60 µV fit f0, span f0 (held out) gap / log p(x_true) | 3.06 / -5.50 | 3.064 / -5.499 |
| RS58 100 µV fit f0, span f0 / span f2 gap | 1.29 / -0.04 | 1.286 / -0.041 |
| SFA03 60 µV fit f0, span f0 / span f2 gap (first 300 s) | 2.41 / 1.21 | 2.409 / 1.210 |
| RS58 60 µV fit f2, span f2 (held out) / span f0 (in-sample) gap | 3.28 / 2.07 | 3.281 / 2.075 |
| recomputed per-spike terms vs package spatial log likelihood | - | max rel 5e-7 to 3.6e-6 (all cells) |
| simulated independent marked Poisson process (real path, real per-bin marks), VIF at L = 0.93 ms to 1 s | 1 | 0.89-1.02 for ref, 0.67-1.00 for post; every 95% CI covers 1 |

The simulation caught a bias in my first estimator, and that bias is fixed in the version reported here:
- The ≤ 20 ms null had used the anchor's own bin for its partners. While the animal runs this gave VIF(20 ms) = 0.12 on independent data.
- The first long-lag estimator, F × (F - μ̂), had very large variance.

## Tables (measured)

### 1. VIF(L): variance of summed evidence / Poisson prediction (cumulative over |dt| ≤ L; 95% CI)

**ref contrast, running**

| cell | < 0.93 ms | ≤ 2 ms | ≤ 5 ms | ≤ 20 ms | ≤ 100 ms | ≤ 1 s | window VIF, 5 ms |
|---|---|---|---|---|---|---|---|
| RS58 60 µV in-sample (fit0, span f2) | 1.74 [1.68, 1.80] | 2.36 [2.23, 2.49] | 2.88 [2.57, 3.18] | 4.54 [3.25, 5.75] | 7.78 [5.94, 9.79] | 24.5 [14.8, 35.9] | 2.27 [2.12, 2.43] |
| RS58 60 µV held out (fit0, span f0) | 1.73 [1.62, 1.83] | 2.39 [2.16, 2.61] | 3.09 [2.56, 3.58] | 5.06 [2.94, 6.93] | 6.53 [3.53, 9.47] | 6.3 [-5.0, 15.7] | 2.35 [2.08, 2.60] |
| RS58 60 µV in-sample, fold replication (fit2, span f0) | 1.76 [1.65, 1.87] | 2.46 [2.23, 2.68] | 3.15 [2.60, 3.63] | 5.03 [2.91, 7.02] | 6.61 [3.77, 9.44] | 7.9 [-0.7, 16.4] | 2.40 [2.13, 2.66] |
| RS58 60 µV held out, fold replication (fit2, span f2) | 1.77 [1.71, 1.84] | 2.42 [2.27, 2.56] | 2.94 [2.60, 3.26] | 4.53 [3.20, 5.75] | 7.88 [5.95, 10.15] | 25.5 [15.0, 38.9] | 2.32 [2.15, 2.49] |
| RS58 100 µV in-sample | 1.12 [1.10, 1.13] | 1.21 [1.17, 1.24] | 1.27 [1.19, 1.36] | 1.91 [1.56, 2.25] | 2.91 [2.18, 3.68] | 8.2 [4.8, 12.5] | 1.19 [1.15, 1.23] |
| RS58 100 µV held out | 1.11 [1.08, 1.14] | 1.23 [1.16, 1.28] | 1.33 [1.19, 1.47] | 2.11 [1.45, 2.68] | 2.70 [1.60, 3.72] | 1.7 [-2.7, 5.3] | 1.22 [1.15, 1.29] |
| SFA03 60 µV in-sample (fit0, span f2, 300 s) | 1.83 [1.68, 1.94] | 1.98 [1.77, 2.17] | 2.54 [1.98, 3.05] | 5.08 [3.00, 6.97] | 10.3 [4.9, 16.2] | 2.4 [-9.7, 12.5] | 2.07 [1.79, 2.32] |
| SFA03 60 µV held out (fit0, span f0, 300 s) | 1.71 [1.53, 1.90] | 1.97 [1.65, 2.35] | 2.87 [1.95, 3.86] | 6.49 [3.37, 9.99] | 8.6 [2.9, 15.3] | 14.3 [6.6, 22.5] | 2.13 [1.67, 2.65] |

Poisson variance Σ f² while running (ref):
- RS58: 49,500-52,700 nats²/s at 60 µV; 23,800-26,400 at 100 µV.
- SFA03 60 µV: 18,400.

**ref contrast, immobile**

| cell | < 0.93 ms | ≤ 2 ms | ≤ 5 ms | ≤ 20 ms | ≤ 100 ms | ≤ 1 s |
|---|---|---|---|---|---|---|
| RS58 60 µV in-sample | 2.61 [2.33, 2.91] | 4.26 [3.64, 4.96] | 8.29 [6.74, 9.92] | 24.9 [18.8, 31.0] | 52.3 [38.2, 69.2] | 110 [75, 147] |
| RS58 60 µV held out | 1.97 [1.80, 2.16] | 2.93 [2.57, 3.34] | 5.09 [4.16, 6.16] | 13.5 [10.4, 16.9] | 22.4 [15.8, 29.9] | 39.9 [26.8, 54.4] |
| RS58 100 µV in-sample | 1.27 [1.22, 1.32] | 1.50 [1.39, 1.61] | 2.12 [1.82, 2.45] | 5.06 [4.04, 6.26] | 10.4 [7.7, 13.7] | 27.2 [20.4, 34.2] |
| RS58 100 µV held out | 1.17 [1.14, 1.21] | 1.33 [1.27, 1.40] | 1.68 [1.55, 1.85] | 3.47 [3.00, 4.04] | 5.04 [3.84, 6.54] | 8.2 [0.9, 15.3] |
| SFA03 60 µV in-sample | 2.30 [2.09, 2.52] | 2.72 [2.32, 3.21] | 4.20 [3.13, 5.51] | 9.90 [6.59, 13.84] | 14.4 [9.0, 21.0] | 30.0 [11.5, 54.2] |

**post contrast** (posterior-weighted alternative), running: the same pattern, larger by a factor that grows with L, from 1.5 below 0.93 ms to 3.4 at 20 ms.

| cell | < 0.93 ms | ≤ 2 ms | ≤ 5 ms | ≤ 20 ms | ≤ 100 ms |
|---|---|---|---|---|---|
| RS58 60 µV in-sample | 2.69 [2.44, 2.90] | 4.20 [3.69, 4.63] | 6.79 [5.53, 7.93] | 15.3 [11.1, 19.3] | 32.8 [22.1, 43.5] |
| RS58 100 µV in-sample | 1.37 [1.29, 1.45] | 1.71 [1.54, 1.86] | 2.42 [2.06, 2.78] | 5.33 [3.96, 6.88] | 12.0 [8.1, 16.6] |
| SFA03 60 µV in-sample | 2.86 [2.67, 3.04] | 3.68 [3.34, 4.04] | 5.86 [4.86, 6.96] | 12.6 [9.1, 16.2] | 25.4 [11.5, 41.9] |

### 2. Where the excess sits: excess / Poisson variance by pair type (ref, running, in-sample)

| cell | < 0.93 ms: same comp | same shank, other comp | other shank | 0.93-20 ms: same comp | same shank, other comp | other shank | 20 ms-1 s: same comp | same shank, other comp | other shank |
|---|---|---|---|---|---|---|---|---|---|
| RS58 60 µV | 0.02 [0.02, 0.02] | 0.19 [0.17, 0.20] | 0.54 [0.48, 0.60] | 0.22 [0.20, 0.24] | 0.66 [0.49, 0.83] | 1.92 [0.85, 2.97] | 0.91 [0.54, 1.31] | 2.9 [0.9, 5.6] | 16 [8, 26] |
| RS58 100 µV | -0.02 [-0.02, -0.02] | 0.04 [0.03, 0.05] | 0.10 [0.09, 0.11] | 0.27 [0.24, 0.30] | 0.29 [0.22, 0.37] | 0.23 [-0.05, 0.51] | 1.26 [0.88, 1.64] | 1.7 [0.1, 4.2] | 3.4 [1.1, 5.7] |
| SFA03 60 µV | 0.17 [0.12, 0.23] | 0.35 [0.25, 0.44] | 0.30 [0.26, 0.34] | 0.46 [0.23, 0.74] | 0.87 [0.38, 1.38] | 1.92 [0.66, 3.28] | 3.0 [1.3, 4.7] | 3.5 [-2.2, 8.4] | -9 [-21, 2] |

Excess density per ms of lag (excess / Poisson variance / ms, both directions; ref, running, RS58 in-sample):

| lag | 60 µV same comp | 60 µV same shank, other comp | 60 µV other shank | 100 µV same comp | 100 µV same shank, other comp | 100 µV other shank |
|---|---|---|---|---|---|---|
| 0 (same sample) | -0.016 | -0.168 | +0.380 | -0.013 | -0.056 | +0.036 |
| 1-2 samples (0.03-0.1 ms) | +0.115 | -0.087 | +0.247 | -0.005 | -0.051 | +0.050 |
| 3-6 samples (0.1-0.23 ms) | +0.036 | +0.207 | +0.309 | -0.006 | +0.077 | +0.057 |
| 7-27 samples (0.23-0.93 ms) | ≈ 0 | +0.09 to +0.15 | +0.29 to +0.30 | -0.012 | +0.007 to +0.041 | +0.053 |
| 0.93-2 ms | -0.007 | +0.083 | +0.215 | -0.012 | +0.020 | +0.035 |
| 2-5 ms | +0.000 | +0.009 | +0.076 | -0.001 | +0.002 | +0.010 |
| 5-20 ms | +0.007 to +0.010 | +0.014 | +0.02 to +0.04 | +0.008 to +0.013 | +0.007 to +0.009 | ≈ 0 |
| 20-200 ms | - | +0.002 to +0.008 (all same-shank pairs) | +0.014 to +0.019 | - | +0.002 to +0.006 | +0.002 to +0.003 |

- **Same component:**
  - positive only at 1-2 samples (double detections), and at 5-20 ms (bursts, about +0.01/ms at both thresholds);
  - a refractory dip from 0.5 to 2 ms.
- **Same shank, other component:** a peak at 3-14 samples, that is, overlapping waveforms, the same lag range as the checks2 same-shank over-count.
- **Other shank:**
  - a plateau from 0 to 1 ms that decays by about 5 ms;
  - **6 times higher at 60 µV than at 100 µV.**
- Beyond 20 ms, the other-shank density is small but long: theta-scale co-modulation.

### 3. Cross-shank coincidences (running; |dt| ≤ 1 ms vs ±25 ms interval jitter, `coinc.py`)

| cell | coincidences / jittered | lag 0 / jittered | excess coincident pairs per running spike | ratio, shank-index distance 1 / ≥ 5 | evidence correlation within pair | pairs with amplitude ratio < 1/3 |
|---|---|---|---|---|---|---|
| RS58 60 µV (held out) | 1.10 | 1.18 | 0.39 | 1.15 / 1.07-1.09 | 0.23 | 8% (median amplitude ratio 0.74) |
| RS58 100 µV (held out) | 1.11 | 1.09 | 0.12 | 1.18 / 1.06-1.10 | 0.17 | 10% |
| SFA03 60 µV (in-sample) | 1.18 | 1.82 | 0.32 | 1.45 / 1.10-1.13 | 0.25 | 2% |

- The relative synchrony is the same at both RS58 thresholds. The number of excess pairs per spike is 3 times higher at 60 µV.
- RS58's lag-0 excess is small and concentrated in shanks 2-3: 1,045 observed vs 300 jittered.
- SFA03 has more lag-0 and neighbour-shank coincidences, consistent with its copied contacts.

### 4. Does the size match the in-sample over-confidence? (re-decodes of the in-sample span, running rows, acausal p(x | non-local))

| cell | likelihood | gap (nats) | cov95 | cov50 | log p(x_true) | P(non-local) running | MAP error (cm) |
|---|---|---|---|---|---|---|---|
| RS58 60 µV | base | 1.61 | 0.749 | - | -4.316 | 0.44 | 4.5 |
| | ÷ 1.5 | 0.51 [0.40, 0.65] | 0.855 | 0.495 | -4.175 | 0.22 | 4.9 |
| | ÷ 2 | -0.13 [-0.23, -0.01] | 0.908 | 0.617 | -4.229 | 0.14 | 4.9 |
| | ÷ 3 | -0.70 [-0.78, -0.61] | 0.958 | 0.761 | -4.405 | 0.09 | 4.7 |
| SFA03 60 µV | base | 1.21 | 0.800 | - | -4.694 | 0.43 | 6.7 |
| | ÷ 1.5 | 0.38 [0.18, 0.60] | 0.882 | 0.522 | -4.630 | 0.24 | 7.2 |
| | ÷ 2 | -0.07 [-0.24, 0.11] | 0.924 | 0.628 | -4.708 | 0.15 | 7.5 |
| RS58 100 µV | base | -0.04 | 0.915 | - | -4.208 | 0.17 | 5.6 |

- The likelihood power that calibrates the in-sample span is about 1.9 on both datasets.
- Measured VIFs at that scale (ref, running, in-sample):
  - ≤ 2 ms cumulative: 2.36 (RS58) and 1.98 (SFA03);
  - 5 ms window: 2.27 and 2.07.
- At 100 µV, where the gap is about 0, VIF(≤ 2 ms) = 1.21. The 60/100 µV ratio at 1-2 ms is 1.6-1.95.
- The VIFs at ≤ 20 ms (4.5-5) and ≤ 100 ms (8-10) would over-correct: w = 3 already gives -0.70.

### 5. Post-hoc self-excitation (RS58, fit f0; τ in ms)

Fit and tracked-position scores:

| threshold | τ | offspring share (1 ms / 10 ms) | spike-weighted c | Δ log L / spike, training | Δ log L / spike, held out | held-out info vs own flat (nats/spike; base) |
|---|---|---|---|---|---|---|
| 60 µV | 1 | 0.058 | 0.94 | +0.060 | +0.080 | 0.062 (0.064) |
| 60 µV | 10 | 0.165 | 0.84 | +0.068 | +0.122 | 0.046 (0.064) |
| 60 µV | 1 + 10 | 0.039 / 0.119 | 0.84 | +0.088 | +0.141 | 0.047 (0.064) |
| 100 µV | 1 | 0.008 | 0.99 | +0.012 | +0.024 | 0.112 (0.106) |
| 100 µV | 10 | 0.090 | 0.91 | +0.051 | +0.117 | 0.080 (0.106) |
| 100 µV | 1 + 10 | 0.004 / 0.085 | 0.91 | +0.054 | +0.119 | 0.080 (0.106) |

Decodes with τ = 1 + 10 ms:

| cell | span | gap: base → self-excitation | cov95 | log p(x_true) | P(non-local) running | HMM marginal log L change |
|---|---|---|---|---|---|---|
| 60 µV | in-sample f2 | 1.61 → 0.97 [0.87, 1.10] | 0.749 → 0.818 | -4.316 → -4.263 | 0.44 → 0.32 | +35,200 nats (+145 nats/s) |
| 60 µV | in-sample f2, **control**: time-constant term of the same mean size | 1.61 → 1.17 [1.06, 1.31] | 0.749 → 0.793 | -4.316 → -4.189 | 0.44 → 0.36 | **-26,800 nats** |
| 60 µV | held out f0 | 3.06 → 2.23 [1.72, 2.81] | 0.594 → 0.678 | -5.499 → -5.076 | 0.79 → 0.66 | +45,900 nats (+190 nats/s) |
| 100 µV | in-sample f2 | -0.04 → -0.32 [-0.40, -0.22] | 0.915 → 0.948 | -4.208 → -4.364 | 0.17 → 0.14 | +6,700 nats |
| 100 µV | held out f0 | 1.29 → 0.79 [0.41, 1.21] | 0.758 → 0.825 | -4.707 → -4.632 | 0.49 → 0.42 | +12,500 nats |

- Fitted α while running is mostly on the 10 ms kernel. α summed over τ, per component: median 0.13, 90th percentile 0.39 at 60 µV.
- 19 of the 66 per-shank EM runs with history terms stopped at the 300-iteration cap. EM is monotone, so the fitted gains are lower bounds.

## Measured vs inferred

**Measured** (tables above):
- The VIF curves, the pair-type and lag decomposition, the coincidence statistics.
- The tempered and self-exciting decodes and the constant control.
- Fold f2 replication: the fit-f2 cells reproduce every fold-0 VIF and pair-type number within the CIs. Reference contrast, running, < 0.93 / ≤ 2 / ≤ 5 / ≤ 20 ms: 1.76-1.77 / 2.42-2.46 / 2.94-3.15 / 4.5-5.0. Other-shank excess under 0.93 ms: 0.56. Same component, 0.93-20 ms: 0.20-0.24.

**Inferred** (not tested directly):
- **Which lags drive the gap.** The in-sample over-confidence is set by dependence over the first few ms, the range over which the decoder's posterior effectively integrates evidence.
  - Evidence: tempering by the ≤ 2-5 ms VIF calibrates both datasets. Tempering by the 20-100 ms VIF would over-correct several-fold.
  - Interpretation: the longer-lag excess (theta-scale co-modulation, immobile population events) is largely absorbed by the HMM's latent dynamics and non-local states, or lies beyond the posterior's integration window.
- **What a self-excitation term can do.** A per-component additive term can at most target the same-component part of the excess. At 60 µV that part is about 0.03 of the 1.9 excess within 5 ms, and 0.24 of the 3.5 excess within 20 ms (1-7%). It is no larger at 60 µV than at 100 µV.
  - Most of its gap reduction comes from adding position-free intensity, which flattens every spike's likelihood. The constant control gets 0.44 of the 0.64 nats without improving the likelihood.
  - The history-dependent part adds about 0.2 nats of gap reduction and all of the likelihood gain.
- **Who the synchronous pairs are.** At 60 µV the cross-shank synchrony is most plausibly near-threshold spikes from co-active neurons on different shanks: population-wide, and amplitude ratios near 1.
  - By the user's rule, close pairs on one shank can also be two neurons. Nothing was merged or dropped.
- **Why in-sample and held-out VIFs agree.** They are similar, so the held-out excess over the in-sample gap (the out-of-sample half) is not dependence. This agrees with checks2, which places it in rate-map error in low-occupancy bins.

## What remains unknown, and the cheapest next tests

1. **Whether a cross-shank / cross-component additive term removes the rest.** The term would be e_k(t) driven by recent spikes on any shank, with a 0.5-2 ms kernel and mark-only responsibilities, so still position-free and O(K) per bin.
   - Cost: about 20 CPU-min with the existing code (`selfexc.py` with the history source widened from "own component" to "all spikes", then one in-sample and one held-out re-decode).
   - Limit: it is causal, so it can capture only the later spike of each synchronous pair.
   - The symmetric alternative is to temper only spikes that have a near-coincident partner.
2. **Whether part of the in-sample gap is theta-sweep latent offset rather than dependence.** Tempering cannot tell these apart.
   - Test: simulate spikes from the fitted model along the real trajectory, (a) independent and (b) with the measured cross-shank synchrony injected, then decode. (a) should give a gap of about 0; (b) shows how much synchrony alone produces.
3. **Not done (cut for budget):**
   - j16 60 µV;
   - SFA03 at 100 µV and its self-excitation fit;
   - folds 2 and 4 of the self-excitation;
   - the whitened mark-variogram ratio R(τ). The coincidence and amplitude analysis covers part of what it would show: synchronous pairs are not mark copies.
   - The SFA03 cells are 300 s spans, as in checks2.

## Files

Scripts, in `/cumulus/edeno/lowocc/benchmark/priors/dependence/scripts/`:
- `evidence_v3.py`: per-spike evidence, base decode, package ll. The `evidence.py` copy lacks the K-padding fix.
- `vif_v2.py`: the VIF estimator. `vif.py` is the first, biased version and is kept only for the record.
- `viftable.py`, `summary.py`, `density.py`: tables.
- `coinc.py`: coincidences.
- `selfexc.py` and `selfexc_lib.py`: the self-excitation fit.
- `offspring.py`: offspring shares.
- `redecode_v4.py`: tempered, self-exciting and constant-control decodes.
- Queues `q*.sh` (q1-q10). Done-lists are in `logs/q*_done.txt`; q5's entries record rc=127 because those steps did not run.

Outputs, in `out/`:
- Per cell and span: `<dataset>__<cell>__fit<F>__span<S>.npz` (per-spike contrasts and decode terms), `__ll.npy` (package log likelihood), `__Lbg.npy`, and `__all.npz` / `__all__Lbg.npy` (every spike, RS58 fit0).
- `vif2__*.npz` and `viftab2_*.json`: VIF results.
- `coinc__*.json`, `selfexc__*_A.npy`, `redecode__*.json`.

**Disk.** `out/` holds 7.3 GB, almost all of it the saved package log likelihoods (`*__ll.npy`) and log mark densities (`*Lbg.npy`). Only the re-decodes and self-excitation fits need them; the tables do not. They can be deleted when no further re-decodes are planned.


---

## Follow-up 2026-12-05: referencing vs neural synchrony, and a population-driven additive term

- Same rules as above: breeze cores 92-95, `nice 19` / `ionice -c3`, CPU only.
- tmux session `dependence`; it has exited.
- About 1 CPU-hour.
- New scripts: `sync2_v2.py`, `selfexc_pop.py`, `redecode_pop.py`, and queues q11-q13. In q11, two steps failed: the 100 µV cell (rc=1) and the sg0-3-only SFA03 split (rc=1). Both were divide-by-zero on empty classes, and both are rerun in q13.
- Outputs: `out/sync2__*.json`, `out/selfexc_pop__rs58_thr60_fit0.npy`, `out/redecode__*selfexc_pop*`.

### Answer

1. **The referencing artefact is real but carries almost none of the evidence excess.**
   - The artefact is confirmed: on RS58, near-threshold, same-probe cross-shank pairs at lag 0-1 samples are 1.61× the jitter null, and they ride a reference excursion about twice the size of other spikes of the same amplitude.
   - Those pairs hold **0.8% of the 60 µV ≤ 2 ms excess** (1.3% of its cross-shank part).
   - The rest of the cross-shank excess sits at lags of 2 samples to 2 ms, and 67% of it is between shanks on *different* probes, which share no reference.
   - A generous upper bound on everything attributable to the shared reference is 5% of the ≤ 2 ms excess.
   - SFA03 has no software reference. Its cross-shank excess has the same lag profile and falls off with shank distance, including after the copied-contact shanks are removed. So the bulk of the synchrony looks neural, or at least is not a referencing artefact.
2. **The population-driven additive term helps a lot, but mostly by flattening.**
   - An additive term driven by recent spikes on any shank (τ = 0.5 and 2 ms) removes 81% of the in-sample gap (1.61 → 0.31 nats). It also improves held-out likelihood (+0.16 nats/spike at the tracked position, +124 nats/s HMM marginal).
   - But the matched time-constant control already reaches 0.49. **The history removes only 0.18 nats (11% of the gap) beyond the control.**
   - Most of the gain comes from moving about half of the intensity into a position-free term. That flattens every spike's likelihood.

### 1. Cross-shank coincidences split by probe, lag and amplitude

Method (`sync2_v2.py`):
- Running anchors.
- Cross-shank spike pairs with |lag| ≤ 2 ms, against a null that jitters every shank's spike times by ±25 ms. Each spike keeps its evidence and amplitude.
- **Probe** for RS58: streams 0-3 (sg0-3, reference electrode 65), 4-6 (sg4-6, electrode 160), 7-10 (sg8-11, electrode 321).
- **Amplitude** is the cache peak amplitude.
- **Evidence excess** = Σ f_i f_j (observed − jittered, counted in both orders) ÷ the Poisson variance Σ f². Contrast is ref (8 far bins pooled); post is in the JSON files.
- This jitter-null total for cross-shank pairs within 2 ms (0.85-0.88) is consistent with the matched-position estimate in Table 2 above, which gives about 1.0 for other-shank pairs within 2 ms.

**RS58 60 µV, in-sample span f2.** Ratio to jitter null (pairs with evidence excess in brackets):

| relation | amplitude class | lag 0-1 samples | 2 samples-1 ms | 1-2 ms |
|---|---|---|---|---|
| same probe | both < 100 µV | **1.61** (+0.011) | 1.13 (+0.078) | 1.08 (+0.045) |
| same probe | mixed | 1.24 (+0.005) | 1.14 (+0.071) | 1.08 (+0.042) |
| same probe | both ≥ 100 µV | 1.12 (+0.001) | 1.15 (+0.016) | 1.07 (+0.011) |
| different probe | both < 100 µV | 1.01 (+0.003) | 1.09 (+0.133) | 1.08 (+0.123) |
| different probe | mixed | 1.02 (+0.003) | 1.10 (+0.128) | 1.08 (+0.118) |
| different probe | both ≥ 100 µV | 1.02 (+0.001) | 1.12 (+0.033) | 1.09 (+0.026) |

**Shares of the cross-shank ≤ 2 ms evidence excess** (total 0.848 ref; held-out span f0 total 0.882, with shares within 1 point):

| split | shares |
|---|---|
| probe | same probe 33%, different probe 67% |
| lag | 0-1 samples 3%, 2 samples-1 ms 54%, 1-2 ms 43% |
| amplitude | both < 100 µV 46%, mixed 43%, both ≥ 100 µV 10% |

- **Share asked for:** same-probe, both < 100 µV, lag 0-1 samples is +0.011.
  - That is 1.3% of the cross-shank ≤ 2 ms excess, and 0.8% of the whole ≤ 2 ms excess (VIF(≤ 2 ms) − 1 = 1.36).
  - On the post contrast: 0.020, which is 1.1% and 0.6%.
- **Same pattern at 100 µV** (span f2; all spikes are ≥ 100 µV):
  - same probe: 1.12 / 1.15 / 1.08;
  - different probe: 1.03 / 1.11 / 1.09;
  - total cross-shank excess 0.155.
- **Upper bound on the reference share.**
  - Method: take the same-probe excess that exceeds the different-probe ratio at the same lag and amplitude. It is an upper bound because same-probe shanks are also physically closer, and SFA03 shows synchrony rising with proximity without any software reference.
  - Result: 0.067 = 8% of the cross-shank part and 5% of all ≤ 2 ms excess.
  - Where it sits: a quarter (0.017) is the lag-0-1 pairs; three quarters (0.050) are same-probe pairs at 2 samples to 1 ms (ratio 1.13-1.14 vs 1.09-1.10).

**Reference value at spike time** (the spike's own probe reference, 600-6000 Hz, µV; span f2):

| spike amplitude | same-probe partner at lag ≤ 1 sample | different-probe partner at lag ≤ 1 | no same-probe partner at lag ≤ 1 | SD |
|---|---|---|---|---|
| 60-70 µV | 12.4 (n 27,988) | 5.9 | 5.3 (n 201,910) | 12.5 |
| 70-80 µV | 11.9 | 5.0 | 4.3 | 12.6 |
| 80-100 µV | 10.4 | 3.5 | 2.8 | 12.9 |
| 100-150 µV | 7.5 | 2.0 | 1.4 | 11.7 |
| 150-300 µV | 5.4 | 1.9 | 1.3 | 11.0 |
| > 300 µV | 2.3 | 0.4 | −0.2 | 10.3 |

- Spikes with a same-probe zero-lag partner ride an extra 6-7 µV of reference (about 0.5 SD) at 60-100 µV.
- Different-probe zero-lag partners show no extra excursion.
- Span f0 agrees to within 0.7 µV.

**SFA03 60 µV (in-sample span f2, 300 s; no software reference): ratio to jitter by shank-index distance, both < 100 µV**

| shanks kept | lag 0-1 samples (distance 1 / 2-3 / ≥ 4) | 2 samples-1 ms | 1-2 ms | cross-shank ≤ 2 ms excess (ref) | share at lag 0-1 |
|---|---|---|---|---|---|
| all 14 | 3.61 / 1.61 / 1.29 | 1.40 / 1.18 / 1.11 | 1.05 / 1.06 / 1.05 | 0.381 | 23% |
| without the heavily copied sg11, 12, 14, 15 | 2.44 / 1.50 / 1.51 | 1.39 / 1.19 / 1.16 | 1.06 / 1.06 / 1.05 | 0.362 | 22% |
| only sg0-3 (no flagged copies) | 2.37 / 1.88 / - | 1.33 / 1.23 / - | 1.07 / 1.10 / - | 0.110 | 13% |

- The copied contacts in `copy_pairs.json` are all within-shank pairs (sg14 29, sg15 23, sg12 13, sg11 9, sg7 5, the rest ≤ 4, sg0-3 none). So "excluding copied-contact shanks" means dropping whole shanks.
- Removing them changes the cross-shank excess little.
- Without any software reference, SFA03 still has a zero-lag near-threshold excess, strongest between neighbouring shanks (2.4× on the clean shanks). Its share of the evidence excess is larger than on RS58 (13-23% vs 3%).
- The bulk is still at 2 samples to 2 ms. There the ratio falls with distance (1.33-1.40 for neighbours, 1.11-1.16 at ≥ 4), and the values at distance ≥ 4 match RS58's different-probe ratios (1.09-1.12).

**Inferred.**
- RS58's reference produces a real but small zero-lag same-probe coincidence excess: 3% of the cross-shank evidence excess, against 13-23% for SFA03's zero-lag pairs, which have no software reference.
- The cross-shank synchrony that carries the evidence excess is spread over 0.07-2 ms and falls with distance on a probe without software referencing. That is what synchrony between nearby neurons would look like.
- Removing the reference (re-referencing to a common average, or the common-mode term) would remove at most 5% of the short-lag excess.

### 2. Population-driven additive term (RS58 60 µV, fit f0)

The model is the same as section 5 above, with one change: the drive is h_τ(t) = Σ_{j: t_j < t, any shank} exp(−(t − t_j)/τ)/τ. That is one scalar, shared by all components, with e_k(t) = Σ_τ α_kτ h_τ(t). The drive is still position-free.
- **Compensator:** α_kτ per driving spike.
- **Flat model:** rebuilt with c_k × the training-mean λ_k and the same drive.
- **Fit:** on the training span by EM.
- **Constant control:** e_k = α_k times the mean all-shank spike rate, with no time structure.
- **Convergence:** 31 of the 33 per-shank EM runs stopped at the 300-iteration cap, so the fitted gains are lower bounds.

| τ (ms) | offspring share (0.5 / 2) | spike-weighted c | Δ log L / spike, training | Δ log L / spike, held-out | held-out info vs own flat (base 0.064) |
|---|---|---|---|---|---|
| 0.5 | 0.37 | 0.62 | +0.080 | +0.136 | 0.065 |
| 2 | 0.50 | 0.50 | +0.086 | +0.156 | 0.061 |
| 0.5 + 2 | 0.15 / 0.35 | 0.50 | +0.093 | +0.164 | 0.062 |
| per-component self-excitation, 1 + 10 (for comparison) | 0.04 / 0.12 | 0.84 | +0.088 | +0.141 | 0.047 |

Decodes with τ = 0.5 + 2 ms, running rows, acausal p(x | non-local):

| span | model | gap | cov95 | cov50 | log p(x_true) | P(non-local) running | HMM marginal log L vs base |
|---|---|---|---|---|---|---|---|
| in-sample f2 | base | 1.61 | 0.749 | - | −4.316 | 0.44 | 0 |
| in-sample f2 | population drive | **0.31 [0.19, 0.43]** | 0.881 | 0.512 | −4.171 | 0.17 | +20,400 nats (+84 nats/s) |
| in-sample f2 | constant control | **0.49 [0.38, 0.63]** | 0.861 | 0.480 | −4.147 | 0.21 | **−72,000 nats** |
| in-sample f2 | per-component self-excitation (above) | 0.97 | 0.818 | 0.412 | −4.263 | 0.32 | +35,200 nats |
| in-sample f2 | ÷ 2 tempering (above) | −0.13 | 0.908 | 0.617 | −4.229 | 0.14 | - |
| held-out f0 | base | 3.06 | 0.594 | - | −5.499 | 0.79 | 0 |
| held-out f0 | population drive | 1.67 [1.21, 2.18] | 0.728 | 0.298 | −4.899 | 0.46 | +30,100 nats (+124 nats/s) |

**Beyond the constant control.**
- The gap goes 0.49 → 0.31: **0.18 nats**, 11% of the 1.61 in-sample gap. The difference between the two runs was not tested paired; their CIs touch.
- The constant control does 1.12 of the 1.30 nats removed.
- The control lowers the HMM likelihood by 72,000 nats; the history version raises it by 20,000.
- For the per-component version the same split was 0.20 nats from history and 0.44 from flattening.

**Inferred.**
- An additive term driven by recent population spikes is a better tracked-position model than the per-component self-term: held-out +0.164 vs +0.141 nats/spike, and it keeps more information per spike vs its own flat (0.062 vs 0.047).
- It improves the HMM marginal less (+20,000 vs +35,000 nats in-sample).
- Its large gap reduction comes mainly from assigning about half of all intensity to a position-free source. That works like tempering, without the spike-by-spike timing.
- The timing-specific part removes about 0.2 nats in both versions, so a history term alone is unlikely to remove the remaining over-confidence.

**Unknown, and the cheapest next test.**
- Not tested: a term that is symmetric in time (or acausal within ±1 ms) for synchronous pairs, the population and per-component terms combined, the 100 µV and SFA03 versions, and a refit of the rate maps jointly with the term (here λ_k is fixed up to c_k).
- The cheapest next test: the combined per-component + population fit, with its constant control, on the in-sample span (about 15 CPU-min). Paired per-row gap differences against the constant control would turn the 0.18 nats into an interval.

---

## Follow-up 2026-12-05 (2): the history terms on the deciding score

Run details:
- Same rules as before: breeze cores 92-95, nice 19, CPU only. tmux session `dependence`, now exited.
- About 1 CPU-hour, double the 30 CPU-minutes asked. Cut nothing; the overrun is the 14 HMM decodes plus the combined fit.
- Scripts:
  - `scripts/selfexc_comb.py`: the combined per-component + population fit.
  - `scripts/infoflat.py`: model and own-flat marginals, calibration, events, and paired gaps.
  - `scripts/infotab.py`: tables.
- Outputs: `out/selfexc_comb__rs58_thr60_fit0.npy`, `out/infoflat__rs58_thr60_fit0_span{0,2}.{json,npz}`.
- Queues: q14, q15.

### Method

- **Score.** Held-out information = (HMM marginal log likelihood of the model − that of its own flat) / observed seconds.
- **Model marginal.** The fit's own predict, with the modified log likelihood injected.
- **Running/immobile split.** Uses per-row one-step normalizers. Their sum matches the package marginal to within 0.002 nats.
- **Each flat.** c_k × the frozen-flat rate of component k, with the **same** history or constant term and the same compensator.
- **Flat marginal.** A flat's per-row likelihood is identical in every spatial bin and in Local, so its marginal is a forward pass over the 4 discrete states, using the fitted transition matrix and initial state masses.
- **Validation on the base model** (held-out span):
  - info 727.64 nats/s against the pilot's 727.67;
  - Local 259.29 against 259.31;
  - flat marginal within 0.17 nats of the pilot's.
- **Ripple proxy and events.** As in the common-mode report:
  - ripple rows are still rows with ripple-band amplitude z > 3;
  - events are runs of P(non-local) > 0.8 lasting at least 40 ms;
  - "kept" counts base events overlapped by an event of the variant.
- **Variants.**
  - **perc:** per-component self-excitation, τ = 1 + 10 ms.
  - **pop:** population drive, τ = 0.5 + 2 ms.
  - **comb:** both, fitted jointly. Training +0.157 and held-out +0.258 nats/spike at the tracked position. All 11 shank fits stopped at the 300-iteration cap.
  - **_c:** each variant's time-constant control.

### Held-out span (fit f0, span f0)

Information is in nats/s. "Events kept" is out of 540 base events, with the variant's own event count in brackets.

| variant | info vs own flat | running | immobile | Local | Local running | Local immobile | gap | cov50 | cov95 | MAP error running (cm) | P(non-local) running | ripple-proxy P(non-local) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | **727.6** | 1067.5 | 524.1 | 259.3 | 739.9 | −28.6 | 3.06 | 0.201 | 0.594 | 5.94 | 0.78 | 0.839 | 540 (540) |
| per-component | 486.3 (−33%) | 682.5 | 368.8 | 212.4 | 511.9 | 33.0 | 2.23 | 0.242 | 0.678 | 6.19 | 0.66 | 0.793 | 420 (456) |
| per-component, constant | 634.1 (−13%) | 962.8 | 437.2 | 328.7 | 749.6 | 76.6 | 2.54 | 0.224 | 0.639 | 5.93 | 0.69 | 0.806 | 428 (488) |
| population | **415.7 (−43%)** | 663.1 | 267.5 | 257.7 | 556.4 | 78.7 | 1.67 | 0.298 | 0.728 | 6.70 | 0.46 | 0.689 | **308 (356)** |
| population, constant | 476.3 (−35%) | 803.0 | 280.6 | 307.6 | 677.8 | 85.9 | 1.84 | 0.278 | 0.705 | 6.54 | 0.51 | 0.724 | 322 (461) |
| combined | 298.5 (−59%) | 459.6 | 202.1 | 206.4 | 400.8 | 89.9 | 1.05 | 0.367 | 0.802 | 7.20 | 0.36 | 0.590 | 244 (259) |
| combined, constant | 438.5 (−40%) | 754.8 | 249.0 | 323.7 | 661.1 | 121.6 | 1.51 | 0.308 | 0.740 | 6.69 | 0.46 | 0.704 | 294 (407) |

### In-sample span (fit f0, span f2)

"Events kept" is out of 392 base events.

| variant | info vs own flat | running | immobile | Local | Local running | Local immobile | gap | cov50 | cov95 | MAP error (cm) | P(non-local) running | ripple-proxy P(non-local) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | 932.3 | 1110.4 | 754.6 | 770.9 | 941.5 | 600.6 | 1.61 | 0.352 | 0.749 | 4.52 | 0.44 | 0.505 | 392 (392) |
| per-component | 660.1 | 751.4 | 568.9 | 582.8 | 665.1 | 500.7 | 0.97 | 0.412 | 0.818 | 5.06 | 0.32 | 0.435 | 280 (295) |
| per-component, constant | 822.7 | 1011.6 | 634.2 | 727.8 | 904.6 | 551.3 | 1.17 | 0.392 | 0.793 | 4.66 | 0.36 | 0.416 | 292 (308) |
| population | 575.4 | 748.6 | 402.5 | 552.6 | 718.8 | 386.7 | 0.31 | 0.512 | 0.881 | 5.61 | 0.17 | 0.333 | 139 (144) |
| population, constant | 637.7 | 862.5 | 413.4 | 606.6 | 822.2 | 391.4 | 0.49 | 0.480 | 0.861 | 5.38 | 0.21 | 0.359 | 161 (174) |
| combined | 425.7 | 535.6 | 316.0 | 415.2 | 517.2 | 313.4 | −0.12 | 0.592 | 0.927 | 6.34 | 0.13 | 0.253 | 97 (103) |
| combined, constant | 582.8 | 806.9 | 359.1 | 560.5 | 772.3 | 349.2 | 0.30 | 0.515 | 0.882 | 5.48 | 0.20 | 0.360 | 156 (168) |

### Paired per-row gap difference, history minus its constant control

Running rows; 10 s block bootstrap, 95% interval.

| pair | held-out | in-sample |
|---|---|---|
| per-component − constant | −0.30 [−0.37, −0.23] | −0.20 [−0.24, −0.16] |
| population − constant | −0.17 [−0.22, −0.11] | −0.19 [−0.22, −0.16] |
| combined − constant | −0.46 [−0.55, −0.35] | −0.42 [−0.46, −0.37] |
| population − per-component | −0.56 [−0.74, −0.40] | −0.67 [−0.78, −0.56] |

**Measured.**
- **Every history term, and every constant control, lowers held-out information against its own flat:**
  - per-component: −13% (constant) to −33% (history);
  - population: −35% to −43%;
  - combined: −40% to −59%.
- **All of them absorb non-local content.**
  - Events kept: 78% (per-component), 57% (population), 45% (combined).
  - Ripple-proxy P(non-local) falls from 0.84 to 0.79, 0.69 and 0.59.
- **The history versions are worse than their constant controls** on both information and events, although their own marginal likelihood is higher.
  - Reason: each one's own flat gains even more from the same history term. Population example: flat marginal +105,600 nats, model +30,100.
- **The only part that holds up is the Local information in the population variant** (257.7 vs 259.3 held out). Even there, its running part falls 740 → 556 nats/s. The immobile part rises (−29 → +79) because the flattening repairs the still-period miscalibration.

### Verdict (two sentences)

The population term fails the user's test. It improves calibration (held-out gap 3.06 → 1.67, cov95 0.59 → 0.73), but it loses 43% of held-out information against its own flat (728 → 416 nats/s) and keeps only 57% of the non-local events (ripple-proxy P(non-local) 0.84 → 0.69); the per-component and combined terms fail the same way.

The constant control explains why. It already buys most of the calibration by moving intensity into a position-free term, which costs information much as tempering does. The timing-specific part (paired −0.17 [−0.22, −0.11] nats held out) costs further information and events, because recent-spike history explains the fast co-firing that the HMM otherwise attributes to non-local spatial content.

**Inferred.** An additive history term in this form cannot meet the user's criterion. Position-free intensity mass, whether constant or history-driven, trades information and non-local content for calibration. A term that is to keep the information would have to discount only spikes redundant *given the latent position*, not the animal's position. That would need the history inside the latent-state likelihood, for example evidence discounted by coincidence with spikes whose marks predict the same position. This is untested.
