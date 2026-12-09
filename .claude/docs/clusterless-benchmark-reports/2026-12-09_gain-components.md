# gain_components: does "gain × template + measured noise" beat Gaussian-blob components? (AGENT_REPORT)

Folder `/cumulus/edeno/lowocc/benchmark/priors/gain_components/` (breeze). Rule `RULE.md` (written before any fit or
score, unchanged). Tables `out/tables.md`, `out/verdict.json`; scripted draft `out/RESULTS_DRAFT.md`; fitted
parameters `out/params_*.json`; stage-2 measurement `out/gain_shape_*.json`; resume/status `STATUS.md`.

## Verdict

- **Stage 1 (linearised biophysical covariance, branch 853fd884): FAILS on both sessions.** Against the
  full-covariance pca16 probe_l10 K=64 baseline, fold 0:
  - RS58: bio_r0 is clearly worse on identity while running and the rate-adjusted score; bio_r2 is lower on both
    (−3.4, −2.3 nats/s) with 95% CIs just including 0. Neither is better on anything, and both lose more supported
    non-local events than refit churn (70 and 92 vs 29).
  - SFA03 CA1: bio_r2 is worse on identity while running (−6.4 [−14.7, −0.7]), not better on the rate-adjusted score, and again loses more supported events than churn (62 vs 41). bio_r0 was not fitted here (deviation 1).
  - Folds 2/4 were not run: the gate needs a fold-0 pass on both sessions. Under the rule the result is parked (null),
    but the losses are large and consistent, not noise around zero.
- **Stage 2 (exact log-normal gain): moot, not built.** Along each component's (and each sorted unit's) own template
  direction, a log-normal gain fits held-out spikes WORSE than a Gaussian on both sessions (−0.055 to −0.75
  nats/spike). Real units do spread non-Gaussianly along the template, but with a long tail toward SMALL amplitudes
  (skew −1.8 to −2.9 for units ≥150 µV), the opposite of a log-normal gain.
- **Branch: not worth rebasing into a PR as a decoding feature.** It costs 2–7 nats per held-out spike of mark density
  (SFA03 r2 −1.9, RS58 r2 −4.3, r0 −7.2), 1.4–2× fit time (host M-step), fails both deciding scores and loses non-local content. Its fitted gain and
  jitter could be a diagnostic, but nothing in the data asks for the structure.

## What was run

- **Package.** The branch lacks the 10 cm smoothness prior (#275), so it cannot run probe_l10 itself.
  `pkgs/bio275/src` = the stored baseline's package (pr275 snapshot dad04f30) + the branch's src diff
  (`git diff 008bcffa 853fd884 -- src`, `pkgs/bio_src.diff`; touches `clusterless_probe_mixture.py` and
  `model_format/_builtins.py`). Branch archive in `pkgs/branch_853fd884/`.
  Checks: the branch's 27 biophysical tests pass on it; an unstructured fit on it is bitwise identical to pr275
  (`smoke/s1_unstr_*`: marginal LL −1113163.233, flat, Local and EM traces equal).
- **Inputs** (`scripts/make_bio_inputs.py`): V and μ of the pca16 features recomputed from the clips (match the cached
  features to ~1e-5); m0 = marks of an all-zero clip; D = operator mapping marks to the marks of the clip's time
  derivative. Two versions: minimum-norm (pinv) and least-squares clip reconstruction (using the clip second moment).
  LS was chosen on sorted-unit templates for every stream before any fit. pca16 does not span the derivative
  exactly: LS reconstruction error 0.23–0.70 (relative), so the jitter direction d_k is approximate.
- **Arms:** `covariance_structure="biophysical"`, `covariance_rank` 2 (bio_r2) and 0 (bio_r0); package priors (gain CV
  0.2, jitter 15 µs, log-SD 1.0). Everything else = the stored baseline's queue line (pca16, 60 µV, K=64, 100 EM
  iterations, `--no-offset`).
- **Scoring:** count_evidence `cedecode.py` (face variant, both splits) and `cetable.py` functions via
  `scripts/gctable.py`, paired against the stored K64 rows; churn = stored K128 vs K64. Reproduction check: K128 run
  through gctable as if it were an arm reproduces count_evidence (RS58 pooled identity running +2.1 [0.7, 3.6]; churn
  lost-supported 97 RS58 / 148 SFA03 pooled) (`out/repro_k128_as_arm.md`).

## Stage 1 results (fold 0; arm − K64, nats/s, 95% 10 s block-bootstrap CI)

| session | arm | identity running | rate-adjusted full | raw full | count | lost-supported events (churn) | support share lost (churn) | rule |
|---|---|---|---|---|---|---|---|---|
| RS58 | bio_r2 | −3.4 [−7.4, +0.3] | −2.3 [−5.1, +0.6] | −5.1 [−8.2, −2.1] | −4.4 | 70 (29) | 1.7% (1.0%) | FAIL (3, 4) |
| RS58 | bio_r0 | −10.3 [−13.2, −7.3] | −9.4 [−12.1, −6.9] | −15.3 | −13.6 | 92 (29) | 2.4% (1.0%) | FAIL (1–4) |
| SFA03 CA1 | bio_r2 | −6.4 [−14.7, −0.7] | −1.4 [−4.9, +1.0] | −2.9 [−6.3, −0.6] | −1.0 | 62 (41) | 3.3% (2.2%) | FAIL (1, 3, 4) |
| SFA03 CA1 | bio_r0 | not fitted (deviation 1) | | | | | | – |

Identity while still is unchanged (RS58 r2 +0.1 [−3.4, +3.4]; SFA03 r2 +0.9 [−0.3, +2.0]); the losses are while running. Against K=128 every arm is worse on every score.

Reported only (not deciding), RS58 fold 0, K64 / r2 / r0:
- K64 events kept: 82.6% (r2), 77.4% (r0) vs churn 91.8%; NL MAP within 10 cm: 75.6% / 72.5% vs churn 81.3%.
- own-flat info 727.7 / 526.5 / 478.9; Local running 740 / 542 / 522; MAP error running 5.94 / 6.17 / 6.09 cm;
  95% coverage running 0.594 / 0.651 / 0.676.
- Held-out marginal log likelihood per held spike vs K64 (676,439 held spikes): r2 −4.33 (its flat −4.26); r0 −7.22
  (flat −7.13). The structured covariance is a much worse mark density; the loss is position-independent (it shows
  up equally in the flat model), so it mostly cancels in the decode — which is why decode losses are only a few
  nats/s — but the info that remains is still lower.
- SFA03 CA1 fold 0, K64 / r2: events kept 86.2% vs churn 90.4%; NL MAP within 10 cm 71.5% vs churn 78.6%;
  own-flat info 412.1 / 338.2; Local running 396 / 332; MAP error running 7.25 / 7.72 cm; 95% coverage running
  0.716 / 0.736; held-out marginal LL per held spike (1,002,986 spikes) r2 −1.92 (flat −1.87).

**Fitted parameters (physical units; spike-weighted over components, hard assignment):**

| session | arm | gain CV, all | gain CV, ≥150 µV comps | gain SD µV p10/50/90 | jitter µs, all | jitter µs, ≥150 µV |
|---|---|---|---|---|---|---|
| RS58 | bio_r2 | 0.28 | 0.11 | 10/30/66 | 22.4 | 11.0 |
| RS58 | bio_r0 | 0.28 | 0.13 | 12/23/62 | 25.8 | 11.7 |
| SFA03 CA1 | bio_r2 | 0.19 | 0.09 | 5/24/53 | 25.7 | 10.4 |

Fitted gain CVs for large components (0.09–0.13) agree with the direct stage-2 measurement inside components (≈0.10);
the larger all-component value comes from small components near threshold, where "gain" also absorbs noise and
template error. Jitter ≈ 11 µs for large components is about a third of a sample at 30 kHz.

**Fit cost.** RS58: bio_r2 5739 s, bio_r0 5032 s vs 2873 s baseline (host L-BFGS-B M-step ≈ 1.5 s per
run-iteration on the largest shank; GPU idle during it). SFA03 CA1: bio_r2 6651 s vs 4790 s. GPU time used (lock held): RS58 r2 1.7 h, RS58 r0 1.5 h, SFA03 r2 2.0 h; total
≈ 5.1 GPU-hours, one GPU at a time; peak GPU 2.7 GB (RS58) / 6.7 GB (SFA03), RSS ≤ 32 GB.

## Stage 2 (measured; the exact model was not built)

**What was measured.** For the stored pca16 probe_l10 K=64 fits, fold 0, training span (at most 200k spikes per
shank): every spike in the mixture's noise-whitened coordinates (measured noise = identity). Two kinds of groups:
mixture components (hard mark-only assignment) and sorted units (default-pass, >= 200 matched spikes; labels used only
as a reference). For each group, a = group mean minus the marks of an all-zero clip, and the gain coordinate
g = (y - m0)'a / |a|^2. The noise along a has variance 1/|a|^2. Three 1-D models of g, each fit on one random half and
scored on the other (both ways; at most 3000 spikes per group for the fits):
- Gaussian (what the linearised model implies along a);
- exact log-normal gain plus measured noise (dense grid in log g; checked: integrates to 1, recovers s = 0.299 from
  simulated s = 0.30);
- two-Gaussian mixture (reference: any departure from Gaussian).
Script `scripts/gain_shape.py`; outputs `out/gain_shape_<session>.json` (per group rows and summaries).

**Result (nats per spike, spike-weighted; positive = better than the Gaussian).**

| session | groups | n | spikes | log-normal − Gaussian | 2-Gaussian − Gaussian | groups where log-normal wins | gain CV, noise-corrected (weighted; p10/50/90) | gain SD µV p10/50/90 | skew of g (weighted; p10/50/90) | mean peak µV p10/50/90 |
|---|---|---|---|---|---|---|---|---|---|---|
| RS58 | components | 678 | 1.97M | **−0.075** | +0.009 | 23% | 0.23 (0.07/0.21/0.62) | 7/21/59 | +0.05 (−0.49/0.03/0.29) | 70/85/181 |
| RS58 | components ≥150 µV | 97 | 195k | **−0.076** | +0.016 | 26% | 0.10 (0.05/0.11/0.35) | 13/26/104 | 0.00 (−0.97/−0.12/0.26) | 157/218/409 |
| RS58 | sorted units | 202 | 845k | **−0.37** | +0.27 | 12% | 0.25 (0.13/0.26/0.76) | 11/29/91 | −1.33 (−2.64/−1.00/0.49) | 68/89/215 |
| RS58 | sorted units ≥150 µV | 45 | 218k | **−0.75** | +0.56 | 0% | 0.21 (0.15/0.26/0.33) | 27/53/109 | −2.91 (−3.28/−2.10/−1.34) | 156/203/419 |
| SFA03 CA1 | components | 789 | 2.34M | **−0.055** | +0.009 | 23% | 0.18 (0.05/0.19/0.57) | 5/18/53 | +0.05 (−0.40/0.05/0.38) | 69/82/161 |
| SFA03 CA1 | components ≥150 µV | 101 | 159k | **−0.23** | +0.020 | 20% | 0.10 (0.04/0.09/0.35) | 10/20/75 | −0.01 (−0.65/−0.14/0.35) | 156/188/328 |
| SFA03 CA1 | sorted units | 136 | 805k | **−0.14** | +0.16 | 11% | 0.15 (0.10/0.23/0.37) | 9/28/53 | −0.96 (−3.07/−1.09/0.30) | 68/108/208 |
| SFA03 CA1 | sorted units ≥150 µV | 40 | 146k | **−0.33** | +0.27 | 0% | 0.16 (0.14/0.21/0.31) | 30/41/64 | −1.77 (−3.52/−2.17/−0.55) | 160/192/286 |

**Reading (measured).**
- Inside one mixture component the spread along its own template is close to Gaussian: a free two-Gaussian shape
  gains only 0.009 nats/spike on both sessions (0.016–0.020 for large components). The components already divide a
  unit's amplitude range, so little non-Gaussian shape is left inside each.
- Per sorted unit the spread is clearly non-Gaussian (two-Gaussian +0.16 to +0.56 nats/spike), but it is skewed the
  wrong way for a log-normal gain: a long tail toward SMALL amplitudes (skew −1.8 to −2.9 for units ≥150 µV;
  log-normal gain implies positive skew). The log-normal model is worse than the Gaussian for every unit ≥150 µV on
  both sessions.
- Real gain spread is moderate: noise-corrected CV about 0.2 per unit (about 30–50 µV SD for units ≥150 µV), about
  0.1 inside a large component.

**Against the pre-stated rule:** build the exact model only if log-normal minus Gaussian >= +0.01 nats/spike on BOTH
sessions (all components, or components ≥150 µV). It is −0.055 to −0.23 everywhere. **Stage 2 is moot; not built.**

**Inferred, not tested.** The left tail is consistent with the known burst attenuation (burst spikes 0.87–0.92 of the
amplitude, B1 report) and overlapping spikes; neither is a multiplicative log-normal gain. If a gain-shaped component
is wanted later, its gain distribution would need a left tail (for example a mixture over burst state, or a
skew-normal / reversed log-normal in g), not a log-normal.

## Deviations from the brief / rule (all stated before results unless noted)

1. **SFA03 bio_r0 not fitted.** After RS58 fold 0, bio_r0 had failed all four conditions there, so it could not pass
   the gate whatever SFA03 showed (the gate needs both sessions); r0 is also the r2 model with L_k = 0, and r2 beat
   r0 on every RS58 measure. Skipping saved ~3 GPU-hours. Marked in `logs/steps/fit_bio_r0_sfa03_*.done` and
   `logs/run_all.log`. This was decided after seeing RS58 scores but does not change any verdict.
2. **Stage-2 method change after RULE.md, before any stage-2 result:** the rule says Gauss–Hermite; the first
   implementation (Nelder–Mead, fixed 801-node grid, all spikes) was too slow and was killed. Replaced by L-BFGS-B on an
   adaptive trapezoid grid in log G (m ± 7s), at most 3000 spikes per group for the fit. Checked: density integrates
   to 1; recovers s = 0.299 from simulated s = 0.30. The threshold and groups are as written.
3. **Package = pr275 + branch diff**, not the branch itself (it lacks #275); verified bitwise for unstructured fits.

## Caveats

- Fold 0 only (by the rule's gate). Folds 2/4 might narrow the RS58 r2 intervals, but r2 is below K64 on
  every deciding score on both sessions and loses 1.5–2.4× churn's supported events, so a pass is unlikely (not tested).
- The jitter direction comes from an approximate derivative operator (pca16 does not contain the derivative; LS error
  0.23–0.70). A worse d_k would hurt r0 most; r2 has rank-2 freedom on top. The gain direction a_k (mean − m0) is exact.
- Parameters and stage-2 groups use hard mark-only assignment; mixture components split units by amplitude, so
  "inside-component" spread is narrower than per-unit spread.
- The biophysical covariance replaces the full covariance (16×16 per component) with a rank-(2+r) + identity
  structure. Part of the loss may be "too few covariance degrees of freedom", not "gain shape is wrong"; stage 2 says
  the gain shape is also wrong (left-skewed), so a larger rank would at best recover the baseline.

## Next step

None recommended for this model family. If gain structure is revisited, the data say the gain distribution needs a
LEFT tail (burst attenuation 0.87–0.92 of amplitude and overlaps are the likely sources — inferred, not tested), e.g.
a burst-state mixture along a_k on top of the full covariance, judged on held-out mark density per unit first. Keep
the full covariance as the base.
