# Probe-mixture EM convergence (2026-12-09)

## Probe-mixture EM convergence study (breeze): final report

All 95 jobs finished and none failed. GPU use was about 13–14 GPU-hours, under the 15-hour limit. I used at most 3 GPUs, stayed within the 8-GPU total, and never touched zephyr. I changed no package code. The package snapshot is perf/mixture-speed commit cc496feaa14aef5c5d16516363684101a5db4c4b.

**Root cause: EM is slow, not broken.**
- **Gain shrinks slowly.** The gain per map falls roughly as 1/t². The ratio between successive gains rises from 0.93 (maps 20–40) to 0.97 (60–100), 0.993 (200–300) and 0.998 (500–700). Successive parameter steps are about the same size from map 200 onward (ratio ≈ 1.00), so EM is crawling along nearly flat directions.
- **Plain EM needs hundreds of maps to converge.** On RS58 the gain first drops below 1e-4 / 1e-5 / 1e-6 nats per spike at maps 116 / 380 / 791. IM-1994 reaches the same marks at 118 / 359 / 467. SC104 reaches 1e-4 and 1e-5 at 140 and 256, and is still above 1e-6 at 500. A cap of 100 with em_tol 1e-4 can almost never fire.
- **The mark step carries most of the late gain.** In every late window it gives about 87% of the gain (RS58 maps 301–950: 5.98e-3 of 6.86e-3; SFA03 the same). The rate-map step gives about 12%. The penalty change is small.
- **The partial GLM step is not the cause.** Solving each rate-map step fully (50 Newton steps instead of 2) gives the same gains and the same held-out trace: −11.1333 at map 300 both ways.
- **Components do not degenerate.** After about 50 maps no component has mass below 1. The number of components with an eigenvalue at the noise floor stays constant. Nearest-neighbour distances are stable.
- **What moves late.** The top 5% of components carry about half of all late mean movement. On RS58 these are broad, low-rate (3–15 Hz), high-amplitude components that overlap heavily (nearest neighbour about 0.8 of their own largest SD) and trade spikes with each other.
- **Rate maps are stable with the smoothness prior.** In well-visited bins the maximum rate stays around 130–360 Hz. Rates in unvisited bins are fixed from initialization and do not grow.
- **No overfitting on held-out likelihood.** The inner-validation held-out log likelihood rises together with the training objective out to about 1000 maps: RS58 −11.1437 at map 100 to −11.1314 at 1000; SFA03 −11.9123 to −11.8975.

**Deciding scores.** These are paired differences against the default arm, in nats/s, with 95% 10 s block-bootstrap intervals. Folds are pooled where more than one was run. Arms:
- default: plain EM, 4 validation blocks, cap 100.
- converged: SQUAREM, no early stopping, tolerance 1e-6 per cycle.
- interim: SQUAREM + 1 validation run + 45-map cap.

| session / cell | comparison | ID | RA | fit s (arm vs default) |
|---|---|---|---|---|
| RS58 pca16 smoothness 10 cm, 3 folds | converged − default | +0.1 [−0.9, +1.0] | +0.5 [+0.0, +1.0] | 345–362 vs 546–611 |
| same | interim − default | −0.0 [−0.4, +0.3] | +0.0 [−0.1, +0.2] | 118–129 |
| same | converged seed 1 − converged | −0.6 [−1.8, +0.6] | −0.5 [−1.2, +0.3] | – |
| same | stored seed-refit churn (default EM) | −1.1 [−2.5, +0.3] | −0.4 [−1.2, +0.5] | – |
| SFA03 pca16 smoothness 10 cm, 3 folds | converged − default | −0.1 [−1.1, +0.6] | +0.6 [+0.3, +0.9] | 447–702 vs 810–818 |
| same | interim − default | −0.5 [−0.7, −0.2] | −0.2 [−0.4, −0.1] | 211–251 |
| same | converged seed 1 − converged | −0.0 [−1.1, +1.2] | −0.1 [−0.7, +0.5] | – |
| same | stored seed-refit churn | −1.0 [−2.1, +0.1] | −0.2 [−0.7, +0.3] | – |
| SFA03 amp smoothness 10 cm, folds 2 and 4 | converged − default | −1.6 [−3.0, −0.4] (fold 4 −3.1, fold 2 −0.2) | −0.2 [−0.9, +0.5] | 1066–1226 vs 1083–1120 |
| same, fold 4 | converged seed 1 − converged | +0.1 [−1.6, +2.1] | −0.7 [−1.8, +0.4] | – |
| same, fold 4 | converged with 20 cm smoothness − default | −4.3 [−7.3, −1.4] | −1.8 [−4.0, +0.2] | 1093 |
| same, fold 4 | interim − default | +0.5 [+0.1, +0.8] | −0.0 [−0.2, +0.2] | 261 |
| j16 amp smoothness 10 cm, fold 2 (no RA available) | converged / interim − default | +0.1 / +0.1 | – | 575 / 334 vs 1062 |
| j16 amp no smoothness prior, fold 2 | converged / interim − default | −3.2 [−5.3, −1.2] / −2.6 [−4.5, −0.8] | – | 514 / 243 vs 333 |
| SFA03 amp no smoothness prior, fold 4 | converged / interim − default | −6.6 [−11.4, −2.2] / −4.0 [−8.0, −0.5] | −2.5 [−4.9, −0.3] / −0.8 [−3.0, +1.1] | 1141 / 252 vs 295 |
| SFA03 pca16 no smoothness prior, fold 4 | converged / interim − default | +0.1 / +1.3 [+0.2, +2.4] | +0.8 [+0.2, +1.5] / +0.5 | 608 / 202 vs 425 |

Pipeline check: the default arm here reproduces the stored K=64 runs (differences of 0.00–0.04 nats/s on both scores).

On RS58, tightening the converged tolerance to 1e-7 changed nothing (+0.0). On SFA03 fold 0 it gave ID +0.4 [+0.0, +0.7] and RA +0.0.

**Do converged fits overfit?**
- **Without the smoothness prior: yes.** Continued EM inflates rates in poorly visited bins. j16 amp converged reaches 41,873 Hz in well-visited bins. SFA03 amp reaches about 300,000 Hz in bins with under 0.5 s of occupancy. The ID loss is 3–7 nats/s, beyond churn. Validation early stopping is what protects these fits today: j16 stops after 1 map, SFA03 amp after 9.
- **With the 10 cm smoothness prior and 16 PCA features: no.** Converged equals default on ID and is slightly better on RA in all 6 folds (pooled +0.5 and +0.6). Both are within seed churn.
- **SFA03 with raw 32-channel amplitudes and the 10 cm prior: an unresolved loss.** Fold 4 loses 3.1 ID with converged EM, and a seed-1 refit reproduces it, so it is not seed noise. Fold 2 does not (−0.2). Held-out likelihood keeps rising, so inner validation cannot see this loss.
- **Penalty tuning: partly.** The rate-map smoothness prior fixes the no-prior blow-up (j16 amp goes from −3.2 to +0.1). Doubling the smoothness length to 20 cm does not fix the SFA03 amp loss; it is worse (−4.3). So that loss probably sits on the mark side: 837 components have at least 8 of 32 eigenvalues at the noise floor.
- **I could not tune the mark penalty.** With measured noise covariances, the eigenvalue floor is fixed at 1 noise variance (`_variance_floor`), and `mark_reg_covar` is ignored. Tuning it would need a package change. I did not tune `log_rate_prior_std` either.

**Recommendation.**
- **Don't add a convergence fix.** The early stop at 100 maps or by validation costs nothing measurable on the deciding scores whenever the smoothness prior is on.
- **Keep the smoothness prior whenever early stopping is removed or loosened.** Without it, running EM longer hurts.
- **Interim is the cheapest safe change.** SQUAREM with 1 validation run and a 45-map cap is within churn of default at about a quarter to a fifth of the fit time. It is slightly under-fit on SFA03 pca16 (ID −0.5, RA −0.2): its 45 maps reach a lower training objective than default's 100. On RS58, SQUAREM needed 57 maps to match default's 100-map objective, so a cap of about 60 maps would probably close this gap; that is untested.
- **Converged SQUAREM is a cleaner rule where it is safe.** No validation, stopping at 1e-6 per cycle, is principled and actually converges in 110–270 cycles. It is also faster than default on pca16 (about 6–12 min vs 9–14 min). I would not make it the default while the raw-amplitude fold-4 loss is unexplained.
- **Changing EM defaults or tolerances needs your approval.** This is your call; I changed nothing in the package.

**Unknowns.**
- Why converged EM loses ID on SFA03 raw amplitudes on one fold but not the other, and whether mark regularization above the noise floor would fix it.
- Whether an interim cap of about 60 maps removes the small SFA03 pca16 deficit.
- Whether the smoothness length should be chosen by REML (the package accepts `log_rate_smoothness_length="reml"`); this was not tested.
- The early-stop comparisons cover only one or two folds, and j16 has no RA score because there is no count-split prep for it.

**Incident.** At 15:33 on breeze, every process under your user was killed, including all tmux sessions, so other studies' sessions died too. I restarted only em_convergence; the stopped jobs were retried and the stale GPU locks released. I did not restart the other studies.

**Paths on breeze, all under /cumulus/edeno/lowocc/benchmark/priors/em_convergence/:**
- Results: out/RESULTS_DRAFT.md, out/scores.json, out/diagnosis.md, out/diagnosis.json
- Decodes: out/dec/; fits and per-fit traces: runs/<dataset>/*_emtrace.npz
- Status and plan, now with an outcome section: STATUS.md
- Launcher: run_all.sh
- Scripts: scripts/runner.py, jobs.py, emtrace.py, pdecode.py, ftlib.py, tables.py, diagnose.py, late_movers.py, stage3_edit.py
- Stage-2 backups: scripts/jobs_stage2.py.bak, scripts/tables_stage2.py.bak
- Package snapshot: pkgs/cc496fea/src


# Follow-up: interim60 (2026-12-09)

## interim60 follow-up: PASSES the pre-stated rule

interim60 (SQUAREM, `em_validation_runs=1`, `n_em_iterations=60`) matches the current default on both deciding scores in RS58 and SFA03. By the rule you set, the proposed default change can go ahead.

- **Pass rule:** I appended it to STATUS.md at 18:53 PST, before any interim60 fit. It is your suggested rule, with the stored seed-refit churn as the floor: RS58 ID −1.1, RA −0.4; SFA03 ID −1.0, RA −0.2.
- **Package:** snapshot `pkgs/cc496fea`, commit cc496feaa14aef5c5d16516363684101a5db4c4b, the same as every other arm. I did not use origin/main.
- **Compute:** about 0.6 GPU-h, on one GPU at a time (other studies held 7 of the 8 locks). 7 fits and 7 decodes, none failed. No package code changed.

Paired differences in nats/s, with 95% 10 s block-bootstrap intervals; pooled is the mean of folds 0, 2 and 4.

| cell | comparison | ID per fold (f0 / f2 / f4) | ID pooled | RA pooled |
|---|---|---|---|---|
| RS58 pca16, 10 cm | interim60 − default | −0.0 / −0.2 / +0.3 | +0.0 [−0.2, +0.3] | +0.1 [−0.0, +0.3] |
| RS58 pca16, 10 cm | interim60 − interim45 | −0.5 / +0.4 / +0.2 | +0.0 [−0.4, +0.5] | +0.1 [−0.1, +0.3] |
| SFA03 pca16, 10 cm | interim60 − default | −0.2 / −0.0 / +0.3 | +0.0 [−0.2, +0.3] | +0.2 [+0.0, +0.3] |
| SFA03 pca16, 10 cm | interim60 − interim45 | +0.5 / +0.4 / +0.6 | +0.5 [+0.2, +0.8] | +0.4 [+0.2, +0.5] |
| SFA03 amp, 10 cm, f4 (not deciding) | interim60 − default | −0.0 [−0.5, +0.4] | – | −0.1 [−0.3, +0.1] |
| SFA03 amp, 10 cm, f4 (not deciding) | interim60 − interim45 | −0.5 [−0.9, −0.0] | – | −0.1 [−0.3, +0.2] |

**Rule check:**
- Pooled point estimates are all at or above 0, so all are above churn.
- Every pooled interval includes 0 or lies above it.
- The worst single fold on ID is −0.2 (SFA03 f0), well above the −1.5 limit.
- The 60-map cap removes interim45's small SFA03 deficit (ID −0.5 and RA −0.2 against default).
- The unresolved SFA03 amp fold 4 sits at default: −0.0. It does not show the converged-EM loss there (−3.1).

**Fit time, maps used and objective reached:**

| cell | interim60 fit s | default fit s | training objective vs default at map 100 (nats/spike) |
|---|---|---|---|
| RS58 f0 / f2 / f4 | 140 / 164 / 142 | 611 / 546 / 550 | +0.0026 / +0.0014 / +0.0031 |
| SFA03 pca16 f0 / f2 / f4 | 236 / 247 / 240 | 816 / 810 / 818 | +0.0027 / +0.0017 / +0.0025 |
| SFA03 amp f4 | 315 | 1083 | +0.0026 |

- Fit time is about 26–30% of default's.
- Every fit used 21 SQUAREM cycles: 63 maps in the full run and 61–62 maps in the validation run.
- In every fit the cap stopped the run, not validation. Held-out likelihood was still rising at the last map, by 5e-4 to 2.3e-3 nats/spike per step.
- Every fit's final training objective is higher than default's at map 100.

**Caveats:**
- Every tested cell had the 10 cm smoothness prior, K=64 full covariance and measured noise, at threshold 60. That matches the proposed default, which includes `log_rate_smoothness_length=10`.
- Configurations other than this probe mixture setup were not tested.
- Because the cap always stops the fit, the validation run serves only as a guard against early overfitting. Earlier no-prior cells stopped at 1–31 iterations; that guard path was not re-exercised with the 60-map cap.

**Paths (breeze), under /cumulus/edeno/lowocc/benchmark/priors/em_convergence/:**
- Pass rule and outcome: STATUS.md (sections "Stage 4 pass rule" and "Stage 4 outcome")
- Results: out/RESULTS_DRAFT.md, out/scores.json; fits: runs/<dataset>/*_interim60_f*
- Scripts: scripts/jobs.py, scripts/tables.py, scripts/runner.py. `MAX_MINE` is now 2. scripts/stage4_edit.py made the edit; stage-3 backups are in scripts/*_stage3.py.bak.
