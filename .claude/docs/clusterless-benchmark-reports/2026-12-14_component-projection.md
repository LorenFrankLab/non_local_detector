# component_projection (2026-12-14): does replacing the weakest pca16 directions help the K=64 probe mixture?

## Verdict

**Both arms: no-go.** Replacing the weakest pca16 directions with out-of-pca16 directions that separate the
mixture's components (csp16) or its confused pairs (cwp16) does not improve the probe mixture at 60 µV on these two
sessions. The components and their responsibilities come from the stored seed-0 pca16 fit, which was made jointly
with position. No outcome of this study closes the mark-space question (RULE_AMENDMENT_1.md A4).

| arm | session | R0 session share (n_out per shank) | deciding condition that failed | ID_run label (pattern over probe-mixture / 6 cm KDE / curated GLM / curated KDE judges) |
|---|---|---|---|---|
| csp16, K=64 probe mixture on the component-separating projection | RS58 | 0.247 (5, 7, 3, 4, 4, 4, 2, 4, 4, 4, 5) | ID_run not "better" | judge-dependent (+ 0 + +) |
| csp16 | SFA03 CA1 | 0.162 (3, 3, 3, 2, 2, 4, 2, 2, 6, 5, 2, 2, 3, 3) | ID_run not "better" | not distinguishable (0 0 0 0) |
| cwp16, K=64 probe mixture on the confusion-weighted projection | RS58 | 0.250 (4 on every shank) | ID_run not "better" | judge-dependent (+ 0 + 0) |
| cwp16 | SFA03 CA1 | 0.244 (4 on 13 shanks, 1 on one) | ID_run not "better" | judge-dependent (− 0 − 0) |

- RA_all is not worse in any of the four arm-sessions.
- No content class and no content total is labelled "worse".
- Every result uses 3 seeds per arm against the 3 stored pca16 seeds, fold 0 only.

Server folder: `/cumulus/edeno/lowocc/benchmark/priors/component_projection/` (breeze). Scripted outputs:
- `out/RESULTS_DRAFT.md`
- `out/verdict.json`
- `out/results.json`
- `out/R0.md`
- `out/SIM_RESULTS.md`
- `out/RESULTS_DRAFT_seed0.md` (provisional one-seed tables)

## Deciding scores (fold 0; arm seed mean minus baseline seed mean, nats/s, [95% block + seed interval], sign)

The baseline is the stored K=64 probe mixture on pca16, seeds 0, 1 and 2. The sign is "+" or "−" only when the
interval excludes 0 and the estimate exceeds the baseline seed spread SS. Labels count the four judges.

**ID_run (identity while running)**

| session, arm | probe-mixture judge | 6 cm KDE judge | curated GLM judge | curated KDE judge |
|---|---|---|---|---|
| RS58, baseline vs oracle | +38.9 | +36.1 | +29.8 | +66.5 |
| RS58, csp16 | +3.6 [+1.8, +5.4] + | +1.6 [−1.6, +4.8] 0 | +8.0 [+4.4, +12.1] + | +7.1 [+3.5, +10.9] + |
| RS58, cwp16 | +2.2 [+0.0, +4.3] + | +1.0 [−1.6, +3.5] 0 | +4.5 [+0.9, +8.6] + | +3.2 [−0.2, +6.8] 0 |
| SFA03, baseline vs oracle | +17.2 | −8.1 | −5.6 | +2.4 |
| SFA03, csp16 | +1.5 [−1.1, +4.1] 0 | −3.3 [−9.9, +3.1] 0 | −0.6 [−2.0, +0.8] 0 | −0.3 [−2.1, +1.6] 0 |
| SFA03, cwp16 | −3.6 [−7.9, −0.2] − | −0.7 [−4.0, +2.7] 0 | −2.0 [−3.3, −0.7] − | −1.3 [−2.9, +0.4] 0 |

**RA_all (rate-adjusted, all times)**

| session, arm | probe-mixture judge | 6 cm KDE judge | curated GLM judge | curated KDE judge | label |
|---|---|---|---|---|---|
| RS58, csp16 | +0.8 [−0.1, +1.7] 0 | −0.5 [−2.8, +1.6] 0 | +1.9 [−1.1, +4.9] 0 | +0.8 [−2.8, +4.2] 0 | not distinguishable |
| RS58, cwp16 | +0.2 [−1.0, +1.4] 0 | −1.3 [−3.7, +0.8] 0 | +0.3 [−2.6, +3.3] 0 | −0.9 [−4.5, +2.6] 0 | not distinguishable |
| SFA03, csp16 | +1.7 [+0.4, +3.1] + | −2.1 [−5.4, +0.7] 0 | +0.2 [−1.1, +1.5] 0 | −0.6 [−1.8, +0.6] 0 | judge-dependent |
| SFA03, cwp16 | −0.8 [−3.1, +1.2] 0 | −1.5 [−3.1, −0.0] 0 | −0.6 [−1.9, +0.8] 0 | −1.2 [−1.8, −0.6] − | judge-dependent |

**Early-stop test (seed 0 minus the baseline seed mean, ID_run, clusterless judges).** Neither arm stopped.

| arm | RS58 probe-mixture | RS58 6 cm KDE | SFA03 probe-mixture | SFA03 6 cm KDE |
|---|---|---|---|---|
| csp16 | +3.08 | +0.56 | +2.28 | −7.42 |
| cwp16 | +3.24 | +0.96 | −2.40 | +1.46 |

**Descriptive, cwp16 minus csp16 (ID_run).**
- RS58: −1.4 / −0.6 / −3.5 (−) / −3.9 (−) for the probe-mixture, 6 cm KDE, curated GLM and curated KDE judges.
- SFA03: −5.1 (−) / +2.5 / −1.3 (−) / −1.0.
- The confusion-weighted arm is not better than the component-separating arm anywhere, and is worse on some judges.

**Context (judging_v2's stored fold-0 values, not recomputed).** The supervised 12-direction projection scored, on
ID_run:
- RS58: +11.3 / +3.3 / +19.5 / +16.3.
- SFA03: +7.0 / +0.5 / +2.5 / +1.3.

## Other scores and descriptives (all arms, 3 seeds; `out/RESULTS_DRAFT.md`)

- **Other windows.** RS58 csp16 gains while running on the rate-adjusted score too: RA_run (+ 0 + +). It shows no
  change while still: ID_still and RA_still (0 0 0 0). cwp16 on SFA03 is "−" on RA_run for three judges (− 0 − −).
- **Content.**
  - Every class is "not distinguishable", except cwp16 SFA03 near-still (0 0 0 −) and csp16 RS58 total (0 − 0 0).
  - Supported-seconds changes are small: −6.7 to +2.2 s against the baseline seed mean.
- **Split-half reproducibility of remote content.** No sign: csp16 −0.014 / +0.004 and cwp16 −0.004 / −0.009
  excess over chance (RS58 / SFA03).
- **Wrong-trajectory test, seed 0.**
  - RS58: m10_true csp16 +0.011 [−0.000, +0.022], cwp16 +0.002.
  - SFA03: csp16 −0.010 [−0.020, +0.000], cwp16 −0.009.
  - SFA03 log_m10: csp16 −0.077 [−0.138, −0.017].
- **Own-flat held-out information (nats/s).**

  | session | baseline seeds 0 / 1 / 2 | csp16 seeds 0 / 1 / 2 | cwp16 seeds 0 / 1 / 2 |
  |---|---|---|---|
  | RS58 | 727.7 / 735.8 / 727.7 | 734.6 / 729.7 / 730.3 | 723.1 / 723.7 / 719.2 |
  | SFA03 | 412.1 / 413.6 / 412.9 | 420.1 / 412.5 / 417.8 | 410.5 / 411.4 / 416.4 |

- **Mixing quantities, seed-0 fits vs stored pca16.**

  | session | model | I_lab | I_mark(i) | h | ambiguity mass (a_k >= 0.25) |
  |---|---|---|---|---|---|
  | RS58 | pca16 | 793.8 | 696.1 | 0.171 | 24.2% |
  | RS58 | csp16 | 832.9 | 713.9 | 0.195 | 24.5% |
  | RS58 | cwp16 | 821.2 | 706.2 | 0.192 | 23.4% |
  | SFA03 | pca16 | 267.2 | 207.4 | 0.256 | 30.0% |
  | SFA03 | csp16 | 291.1 | 214.3 | 0.299 | 33.0% |
  | SFA03 | cwp16 | 298.2 | 215.1 | 0.315 | 33.3% |

**Inferred.**
- The projections raise the label information I_lab more than the mark information I_mark, so h rises and
  ambiguity does not fall.
- The extra separable structure between components does not turn into better decoding on the clusterless judges.
- RS58 csp16 is the closest to a pass: "+" under 3 of 4 judges. The 6 cm KDE judge is the one that is not "+", at
  +1.6 [−1.6, +4.8].

**Unknown.** Whether a projection built from components fitted without position, or from a refit on the projected
features, would behave differently. Neither was tested.

## R0 and the projection

The projection (RULE_AMENDMENT_1.md A1; `scripts/cplib.py`), per shank:
- Y = 128 noise-whitened clip PCs; in-space = pca16 coordinates 0-15.
- In-space generalized eigenproblem gives 16 directions with eigenvalues lambda_in.
- Two out-space problems on coordinates 16-127 use cross-fitted (H1 × H2) unmixed component means: plain
  between-component scatter, and confusion-weighted pair scatter with weights M_kj.
- A direction is significant if its eigenvalue exceeds tau, the maximum of the top eigenvalue over 200 within-half
  permutations of the responsibility rows.
- csp16 keeps the 16 largest eigenvalues pooled from the in-space and significant plain directions.
- cwp16 replaces the weakest in-space directions with up to 4 significant confusion-weighted directions.

**Measured (`out/R0.md`).**
- Every shank of both sessions kept at least one out-of-pca16 direction in both arms.
- The top plain out-space eigenvalues (0.12-0.53) far exceed tau (0.0012-0.035). The replaced in-space directions
  had lambda_in from −0.003 to 0.36 (ranks 9-15 of 16).
- The S_t cross block is zero to 1e-14, so no residualisation was applied.
- The duplicate rule did not apply: span disagreement between the arms is 0.132 (RS58) and 0.135 (SFA03).

**Limit (Amendment 2).** The unmixed in-space means are biased, because the responsibilities are computed from the
in-space mark. So lambda_in was also recomputed from responsibility-weighted half means. The replaced directions are
also the weakest under that criterion in nearly every case:

| session | csp16 | cwp16 |
|---|---|---|
| RS58 | 45 of 46 | 40 of 44 |
| SFA03 CA1 | 42 of 42 | 49 of 53 |

**Checks (all passed).**
- Y noise = I to 8e-15.
- pca16 recomputed from Y = stored marks to 2.4e-5.
- Soft counts = mixing_information to relative 3e-13.
- Exact noise propagation to 2.5e-15.
- Stored pca16 noise = propagated to 5.6e-9 absolute (gate 1e-6).
- Noise-bank relative Frobenius error: projections 0.037-0.084 (RS58), against pca16's own 0.054-0.117 and a
  sampling expectation of 0.029. This statistic is reported, not gated (addendum item P3).

## In-space consistency: the stop rule and its history (Amendments 2 and 3 were written after seeing these values)

The rule's sentence (RULE.md section 1) named both the unmixed means and clip_separation's statistic. Addendum item
P2 (written by the implementing agent) used the unmixed reading, and the features stopped on shank 0 of both sessions: RS58 0.083 / 0.071 / 0.072 and
SFA03 0.102 / 0.096 / 0.094 (H1 / H2 / all training). The coordinator then issued:
- **Amendment 2.** Gate = responsibility-weighted statistic in H1, H2 and all training; the unmixed comparison is
  reported only.
- **Amendment 3.** Written after Amendment 2 also stopped the features on half-level values (RS58 shank 0 H1 0.079;
  SFA03 shank 1 H1 0.150). The gate is the all-training statistic only, as clip_separation's code computes it.

Both amendments state the values seen. Amendment 3 also states that SFA03 shank 0's directions (n_out 3 and 4) had
been computed and logged before it was written.

**Final values, per shank (reported in `out/R0.md`).**

| statistic | RS58 (11 shanks) | SFA03 CA1 (14 shanks) |
|---|---|---|
| responsibility-weighted, all training (gate, 0.05) | 0.0001-0.0167 | 0.0001-0.0044 |
| responsibility-weighted, H1 / H2 (reported) | 0.019-0.72 / 0.020-0.50 | 0.017-0.15 / 0.016-0.12 |
| median sampling SE of a half mean, relative (per shank) | 0.011-0.033 | 0.010-0.032 |
| unmixed vs stored, all training (reported) | 0.040-0.104 | 0.020-0.094 |
| Spearman correlation of a_k with the unmixed shift | 0.68 | 0.72 |

**Inferred.** The all-training values match clip_separation's run on the same fit (worst 0.0167). The large half
values come from components with few soft spikes in a half (worst: 87 soft spikes). They do not show misalignment.

## Simulation (RULE_AMENDMENT_1.md A2): passes

Design (addendum item P6):
- RS58 fold-0 exposure, cells and 60 s blocks; the components of shank 1.
- A twin of component 58 with a different rate map; out-space N(0, I) plus a planted offset ±o u.
- An equivalent joint EM in the 16 in-space coordinates.
- 10 replicates of about 132,000 spikes each, seeds fixed. Results are exact given the seeds and Monte Carlo over
  replicates.

| arm | (a) 3 SD: n_out >= 1 and angle <= 15 deg | (b) no offset: n_out = 0 | (c) labels permuted: n_out = 0 | (d) 1.5 SD (reported) |
|---|---|---|---|---|
| csp16 | 10 / 10 (6.6-7.7 deg) | 10 / 10 | 10 / 10 | 10 / 10 (10.4-12.2 deg) |
| cwp16 | 10 / 10 (6.6-7.7 deg) | 10 / 10 | 10 / 10 | 10 / 10 (10.5-12.2 deg) |

- csp16 null margin: (b) top eigenvalue 0.0036-0.0049 against tau 0.0053-0.0063; (c) 0.0039-0.0052 against
  0.0054-0.0064.
- The run under RULE.md section 2 as written failed check (b) with out-space share 0.127-0.168 (bar 0.05). It is
  kept in `out/sim_rule_as_written/` and under its own heading in `out/SIM_RESULTS.md`.

## Harness gate (RULE.md section 5): passes exactly

This study re-decoded the stored seeds 0 and 1 on CPU in judging_v2's environment. Seed 1 minus seed 0 equals
judging_v2's stored values with zero difference in every row. That covers ID_run and RA_all, four judges and both
sessions (16 cells; for example RS58 ID_run probe-mixture judge −0.823066 in both). It also matches the rounded
results files within 0.005.

## Answers to the brief's three questions

1. **Snapshot and entry point.**
   - Every stored pca16 seed (0, 1, 2; both sessions) used `pilot/evaluate2.py` with snapshot pr275
     (`pkg275/src`, commit dad04f30, tree_sha1 ee35d296), JAX 0.7.2 on GPU.
   - Seed 0 had no `--set`. Seeds 1 and 2 added `--set mark_random_state=<s>` and `--package pr275 --no-offset
     --no-diag --full-posterior no`.
   - feature_space used pr275_emcost instead. This study used pr275 for every fit; cpfitcheck found no
     configuration difference other than features, feature file and seed.
2. **Supervised arm.** judging_v2 decoded it with v2dec, tag `sup`, stem `feature_space/runs/<ds>/probe_sup12_k64_f0`;
   features are reloaded from the fit's `feature_file` directory.
3. **Exact gate on CPU.** Yes. judging_v2 made every probe-mixture decode on CPU, and the gate above reproduces
   them exactly. Its results files round to 0.01, so the 1e-6 comparison uses the stored per-row decodes.

## Rule documents, addenda and deviations

Rule documents, all hashes verified by the runner:

| document | sha256 |
|---|---|
| RULE.md | cdc878f1...ed956 |
| RULE_AMENDMENT_1.md | c543688f...bd4e |
| RULE_AMENDMENT_2.md | f3772b18...45e1 |
| RULE_AMENDMENT_3.md | 7acc3c61...d68a |

RULE_ADDENDUM.md (timestamped entries, re-hashed after each):
- C1-C4 (coordinator).
- Amendment 1 received.
- P1-P10 (before any real number).
- Amendment 2 received.
- Amendment 3 received, with P11, the gate audit.

Implementation choices:
- **P8.** Shanks without a significant direction keep the stored pca16 columns. This never applied: every shank had
  one.
- **P9.** An arm fitted on no session gets the verdict "not informative". This never applied either.
- **P11.** The stored-noise check is now on feature_space's quantity (maximum absolute difference, 1e-6), not on a
  relative maximum.

Deviations:
- P3 replaces the 2% noise-bank gate, which sampling error alone (about 0.029) makes unattainable, with exact
  propagation checks. The bank statistic is reported.
- First launch (07:45:27 PST) stopped at its own hash check (path form). Nothing ran.
- The scripted final draft first printed three-seed means under the "seed 0" early-stop heading. cpscore.py was
  fixed to read `out/early_stop.json`, and final scoring was re-run by hand (17:29 PST). The verdicts are unchanged
  and the first output is kept in `out/score_final_v1/`.
- `out/RESULTS_DRAFT.md`'s per-session lines list each failed condition. The table above gives the deciding one.

## Resources used

GPU (lock held, from `logs/gpu_time.tsv`). All 12 fits exited 0, ran all 100 EM iterations, and had a training log
likelihood that increased with no decreases.

| fit | GPU | held (s) | peak GPU, fit record (GB) | peak GPU, nvidia-smi whole device (MiB) | peak host RSS (GB) |
|---|---|---|---|---|---|
| csp16 RS58 seeds 0 / 1 / 2 | 5 / 3 / 6 | 3408 / 2987 / 3071 | 2.69 | 4596 | 18.0-18.2 |
| cwp16 RS58 seeds 0 / 1 / 2 | 9 / 4 / 4 | 3222 / 3475 / 3310 | 2.69 | 4596 / 11196 / 9216 | 17.5-18.6 |
| csp16 SFA03 seeds 0 / 1 / 2 | 8 / 5 / 8 | 5156 / 5224 / 5515 | 6.73 | 16892 | 31.0-31.5 |
| cwp16 SFA03 seeds 0 / 1 / 2 | 7 / 5 / 6 | 5182 / 5551 / 5008 | 6.73 | 16892 | 31.1-31.8 |

- **Total: 51,109 GPU-s = 14.2 GPU-h** (stop 15 GPU-h; the seed-0 stage used 4.7 GPU-h against its 8 GPU-h check).
- At most 3 GPUs were held at once, and each lock was released.
- The nvidia-smi column is whole-device memory and may include other processes. The fit records match the stored
  fits' 2.69 GB and 6.73 GB.

CPU (cores 8-15, nice 19, idle I/O class):

| step | wall time |
|---|---|
| amended simulation | 41.9 min (4 cores, 3.7 GB) |
| features + R0 | RS58 1013 s, SFA03 1539 s (4 cores each, up to 6.9 GB) |
| 32 decodes | about 2 min each |
| 4 wrong-trajectory decodes | about 85 s each |
| 4 mixing runs | 12-14 min each |
| scoring | 5-6 min per stage |
| consistency diagnostics (dev/) | about 4 min per session |

## Not done

- No arm stopped early, so nothing was skipped by that rule. No fit failed.
- Folds other than 0, and sessions other than RS58 and SFA03 CA1, were not used. The final-check reserve was not
  touched.
- No projection built from position-free components and no refit on the projected features was tried; both are
  outside the rule.
- tmux session `component_projection` has exited after `markers/run_all.done`. No process or lock of this study
  remains.
