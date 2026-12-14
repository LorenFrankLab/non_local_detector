# Detection truncation: how much fitted mark density lies below threshold, and does dividing it out change decoding? (2026-12-14)

Study folder on breeze: `/cumulus/edeno/lowocc/benchmark/priors/truncation_pk/` (`STATUS.md`; part 1 `out/*.json`,
`scripts/pk_check.py`, `scripts/pk_summary.py`; part 2 `RULE.md` with `RULE.sha256` verified at launch,
`RESULTS_DRAFT.md`, `dec/screen_f0.json`). CPU only, no refits, no GPU.

## Why

The spikes reach the model only if they cross the detection threshold: Spyglass's clusterless thresholder runs
SpikeInterface `detect_peaks(locally_exclusive, peak_sign="neg")`, so on amplitude marks the detected region is
D = {m : min_c m_c < -theta}. The probe-mixture components g_k(m) are untruncated Gaussians. If a component puts mass
p_k < 1 inside D, its fitted rate lambda_k(x) is the detected rate, while its spike term keeps the factor p_k
(lambda_k(x) g_k(m), where the detected intensity is lambda_k(x) g_k(m) / p_k). Near-threshold components are then
weighted down in the spike term relative to large units, by the ratio of their p_k values.

## Part 1: p_k on the stored fits

p_k = P(min_c m_c < -theta) under each component's fitted Gaussian, mapped back to raw uV through the fit's noise
whitener, 20,000 draws per component (Monte Carlo SE <= 0.0035). The reconstructed log-density matches the package's
`log_component_density` to <= 2.8e-4 on every fit (float32 rounding). Fits: `pilot/runs/<session>/thr{60,100}_amp_probe_l10_f{0,2,4}`
(amplitude marks, K = 64, 10 cm prior, seed 0), 18 fits, all completed. All cached spikes satisfy min(marks) < -theta.

| session | threshold | spike-weighted mean p_k (folds 0/2/4) | spike share in components with p_k < 0.8 | lowest p_k | share of detected spikes within 10 uV of threshold, model / data |
|---|---|---|---|---|---|
| j16 (tetrodes) | 100 uV | 0.95 / 0.95 / 0.95 | 0.02 | 0.63 | 0.114 / 0.178 |
| j16 (tetrodes) | 60 uV | 0.91 / 0.91 / 0.91 | 0.19 | 0.70 | 0.169 / 0.281 |
| RS58 | 100 uV | 0.94 / 0.94 / 0.94 | 0.08 | 0.26 | 0.103 / 0.177 |
| RS58 | 60 uV | 0.87 / 0.87 / 0.87 | 0.29 | 0.34 | 0.182 / 0.333 |
| SFA03 CA1 | 100 uV | 0.90 / 0.90 / 0.90 | 0.14 | 0.40 | 0.143 / 0.256 |
| SFA03 CA1 | 60 uV | 0.85 / 0.85 / 0.86 | 0.36 | 0.35 | 0.199 / 0.369 |

Spike weights are component weight x the electrode's mean rate. Fold-to-fold spread is at most 0.03.

- **5-15% of the fitted mark density lies where no spike can be detected**, more at 60 uV and on the probes.
- **The fits under-predict the pile-up just above threshold.** The data have 1.6-1.9x more detected spikes within
  10 uV of threshold than the fitted model, in every cell. Dividing g_k by p_k rescales each component inside D
  without changing its shape there, so it cannot change this share; the mismatch is in the fitted Gaussians
  themselves.

## Part 2: predict-time renormalisation, fold 0 decode screen

**Verdict under the pre-stated rule: NO MEASURABLE EFFECT.**

Arm `pk`: every component's spike-term density divided by its p_k (log rate + (-log p_k) in the spike term of the
Local and non-local states); expected counts, the background beta q(m) and the No-Spike state unchanged. Arm `def`:
the package default on the same fit. Decoder = the stored 60 uV amplitude fit restricted to group A shanks; judges =
group B (probe mixture and 6 cm KDE counted; curated-unit judges reported). Fold 0, both split directions, one fit
seed. Rule (frozen before any `pk` decode): a cell is "up" or "down" only if its 95% block-bootstrap interval
excludes 0 and |difference| >= 1.0 nats/s, because differences of 1-3 nats/s between single EM fits are not
established and one seed leaves fit variance out of the interval.

| session | score | judge | default level (vs oracle) | pk - default (nats/s) | 95% interval | label |
|---|---|---|---|---|---|---|
| RS58 | identity while running | probe | 47.50 | -0.10 | [-0.24, +0.05] | flat |
| RS58 | identity while running | 6 cm KDE | 37.80 | +0.12 | [-0.04, +0.24] | flat |
| RS58 | rate-adjusted, all time | probe | 111.00 | +0.01 | [-0.08, +0.14] | flat |
| RS58 | rate-adjusted, all time | 6 cm KDE | 21.62 | +0.11 | [+0.00, +0.20] | flat |
| SFA03 CA1 | identity while running | probe | -4.70 | +0.97 | [+0.57, +1.43] | flat |
| SFA03 CA1 | identity while running | 6 cm KDE | -41.17 | +0.91 | [+0.50, +1.39] | flat |
| SFA03 CA1 | rate-adjusted, all time | probe | 0.64 | +0.52 | [+0.35, +0.71] | flat |
| SFA03 CA1 | rate-adjusted, all time | 6 cm KDE | -23.75 | +0.50 | [+0.30, +0.72] | flat |

- **RS58: nothing.** Every counted cell is within ±0.12 nats/s; across all six judges and four scores the largest
  change is -0.26 (curated GLM judge, identity while running).
- **SFA03: small, consistent gain below the floor.** +0.9 to +1.0 while running and +0.5 over all time under both
  counted judges, with intervals above 0; every other judge agrees in sign (identity while running +0.88 to +1.17,
  immobile +0.16 to +0.39). Below the 1.0 floor, from one seed and one fold, so it is not established. SFA03's
  amplitude decoder is weak to begin with (default identity while running -4.7 and -41.2 against the oracle under
  the two counted judges).
- **Content is unchanged.** Default supported non-local events lost by `pk`: 0 / 1 on RS58 and 8 / 7 on SFA03
  (probe / KDE judge), against supported totals of 581 / 460 and 471 / 318. The only seed churn available is for a
  different feature set (pca16 fold-0 seed refit: 15 RS58, 21 SFA03 events), so it is quoted as a scale only.
  P(non-local) and P(No-Spike) move by <= 0.003.

### Checks (run on real inputs before the freeze)

- Injection, first fully observed 3,000 rows of RS58 fold 0 (alt_AB) and SFA03 fold 0 (alt_BA): zero shift is
  bit-identical to the default; a per-electrode constant shift on components and background reproduces the spike
  count times the shift in the Local and non-local columns to <= 4.9e-4 at |log likelihood| up to 2,544; No-Spike
  unchanged exactly; the p_k shift lies within its bounds. With the shift on the components only, 1 of 3,000 RS58
  rows differs (0.30 nats), from a spike whose background term dominates; this is expected, not an error.
- Recomputed clean amplitude marks equal the fit's own marks (max error 0.0 uV).
- The verdict script returns the intended outcome on synthetic null, planted-gain, planted-cost, one-session and
  judge-dependent inputs.
- Cost: 122-132 s and 8.1 GB per decode on 4 cores; the 8 decodes took 11 min on two lanes.

## Caveats

- Amplitude fits only. The pca16 feature files do not keep the PCA basis, so the pca16 detection region could not be
  rebuilt; the deciding pca16 fits are untested.
- D ignores the detector's local exclusivity (a crossing can be suppressed by a larger one nearby), so each p_k is an
  upper bound and the true correction is somewhat larger than the one tested.
- The stored fits have no fitted background term.
- The near-threshold data share uses all cached spikes, not only training rows.
- One fit seed and fold 0 only.

## Reading

Dividing out the detection probability at predict time is close to a no-op on RS58 and at most a small gain on
SFA03. The larger mismatch from Part 1, too few fitted spikes just above threshold, is a property of the fitted
Gaussians, and predict-time renormalisation cannot touch it by construction. Testing that needs a truncated M-step,
i.e. refits; not run, and this screen says nothing about its value.
