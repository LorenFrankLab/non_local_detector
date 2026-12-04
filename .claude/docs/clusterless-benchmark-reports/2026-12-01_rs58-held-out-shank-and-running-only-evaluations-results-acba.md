# rs58-held-out-shank-and-running-only-evaluations-results-acba

Agent report recovered from the session transcript (agent `aacba2618ee9d51b9`). 1 message(s), 2026-12-01 16:21 to 2026-12-01 16:21 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 16:21 UTC)**

## RS58 held-out-shank and running-only evaluations: results

**Short answer:** neither score turned out to be judge-free or bias-free. Under the baseline judge, sharper maps win in every case and the loss grows with smoothing (ℓ). When the judge is swapped for a smooth model, each judge prefers decoders as smooth as itself. So most of the baseline's win in Evaluation 1 comes from the decoder matching the judge, not from proven extra spatial information. Two results hold under every judge:
- The baseline decoder is never more than 2.7 nats/s behind the best decoder.
- ℓ=20 loses 9–16 nats/s under the baseline judge and gains at most 2.6 under its own judge.

Separately, the Local score's preference for flatter maps comes from **fast running, not immobility**. During immobility the Local score prefers the sharper maps, which contradicts the immobility/replay explanation for the Local bias.

No library code was changed and nothing was pushed or posted. Other people's scripts and results were copied, not modified. Everything is under `/cumulus/edeno/lowocc/pr271/heldshank/`. The tmux session `heldshank` on breeze has exited and all GPU jobs are finished.

### Formulation used
- **Per shank e:** log p(y_e | y_−e) = MLL(V's detector with shank e replaced by the judge's shank-e model) − MLL(V's detector with shank e removed).
  - The judge's shank-e model includes its mark mixture, rate coefficients, log rate maps, mean rate and `mark_reference_[e]`.
  - Both detectors use V's HMM (transitions, initial conditions, environment), the held-out time edges and the detsel data loading. MLL is `res.attrs["marginal_log_likelihoods"]`.
- **Removing a shank** subsets every per-electrode item: the encoding lists, `mean_rates`, `det.mark_reference_` and `noise_covariances`. The summed ground intensity is recomputed as Σ exp(log maps). The background rate (n·RATE_EPS) and the No-Spike counts follow automatically from the shorter spike list.
- **Per-bin split:** c_t = logsumexp_z[log pred_t(z) + LL_t(z)], computed from `return_outputs=("log_likelihood","predictive_posterior")`.
  - Σ_t c_t matches MLL to within 0.009 nats in every job.
  - The per-bin term is d_t = c_t(with) − c_t(without). It telescopes exactly to the total, but a single bin's d_t is that bin's share, not the probability of y_e,t alone.
  - I also report the causal version Σ_t log p(y_e,t | y_<t, y_−e,t). It ranks the variants the same way.
- **Software:** everything ran under `pkgwm3`. Every pickle (pkg271 baseline, wm2, wm3) loaded and reproduced its archived full and Local frozen-flat scores to +0.0000 nats/s. That covers 24 checks: 9 variants on folds 0–1, plus baseline and shrink0.9 on folds 2–4.
- **Shrinkage:** built with the code from `rs58-rate-rescore-hZXybZG3/verified/rescore.py`. `rescore_checked.py` fails its own grid check on fold 0, so I used the verified version. It reproduces the archived 0.9 scores exactly.

### Verification
- **Rebuilding a fit from itself, electrode by electrode,** gives that fit's MLL exactly when the stored summed ground is kept. Recomputing the summed ground changes the MLL by at most 0.008 nats (about 1 float32 ulp), which is ≤3e-5 nats/s.
- **Independent check of the combined/subset detectors** (fold 0, shank 0): Local(with) − Local(without) agrees per bin with the judge's shank-e Local likelihood computed directly by `predict_clusterless_probe_mixture_log_likelihood`. Largest per-bin difference 2.3e-4; summed difference −0.006 out of −774,543.
- **Invariants on every combined detector:**
  - summed ground equals Σ exp(maps) to within 1e-5 relative;
  - coefficients reproduce the stored maps to within 1e-3;
  - component counts and mark dimensions are consistent;
  - judge and V share bins, emission basis, transitions, initial conditions, continuous transition types and No-Spike rate.
- **Cross-fit mark references** differ only at about 1e-14. Mean rates are identical.

### Evaluation 1, baseline judge (Σ_e, nats/s; paired difference vs baseline ± 10 s block SE)
| variant | f0 | f1 | f2 | f3 | f4 | shanks better (f0 / f1) |
|---|---|---|---|---|---|---|
| shrink0.9 | +0.18±0.24 | −0.87±0.13 | −0.60±0.23 | −1.08±0.16 | −0.29±0.17 | 6/11, 3/11 (f2–f4: 5, 4, 4) |
| wm2 ℓ5 / 10 / 20 | −0.9 / −3.6 / −9.5 | −4.0 / −9.5 / −15.9 | | | | |
| wm3 ℓ5 | −0.62±0.52 | −4.53±0.54 | | | | 3/11, 1/11 |
| wm3 ℓ10 | −3.72±0.85 | −9.89±0.76 | | | | 1/11, 0/11 |
| wm3 ℓ20 | −9.20±1.36 | −15.86±1.15 | | | | 0/11, 0/11 |
| wm3 reml | −2.43±0.71 | −7.80±0.66 | | | | 2/11, 0/11 |

- **Where the loss sits:** almost entirely in fast running (>10 cm/s). Within running it is in bins where the baseline decoder's non-local probability is above 0.5:
  - wm3 ℓ10: f0 −3.41 (of −3.72 total), f1 −8.57 (of −9.89).
  - Running bins where the baseline decoder is Local: slightly positive for ℓ ≤ 10 (+0.06 to +0.14).
- **Immobile bins:** within ±0.4 for ℓ ≤ 10.
- **Candidate high-population-rate events** (from the other 10 shanks' multiunit rate, z > 3, speed < 4 cm/s; about 0.5–0.9% of time): within ±0.25 nats/s of total time.

### Judge swap (Σ_e difference vs the baseline decoder under the same judge, f0 / f1)
| decoder | base judge | wm3_10 judge | wm3_20 judge |
|---|---|---|---|
| shrink0.9 | +0.18 / −0.87 | +0.33 / −0.36 | – |
| wm3_5 | −0.62 / −4.53 | +1.51 / +0.10 | – |
| wm3_10 | −3.72 / −9.89 | +1.07 / −1.63 | +2.72 / +0.49 |
| wm3_20 | −9.20 / −15.86 | −1.87 / −4.42 | +2.59 / +0.08 |

- **Comparing judges with the decoder held fixed** (the "without" term is identical, so only the judge's shank model differs), using the baseline decoder: the wm3_10 judge is −0.01 / −10.2 vs the baseline judge, and wm3_20 is −8.1 / −23.3. In fold 1 most of that is in immobile bins (−6.1 and −11.5).
- **Matched pairs** (judge and decoder from the same fit), for base / wm3_10 / wm3_20:
  - f0: −94446.41 / −94445.36 / −94451.94
  - f1: −94423.56 / −94435.38 / −94446.80
  - This ranking tracks the archived full-detector ranking.

### Evaluation 2 (V's full detector, speed > 10 cm/s; difference vs baseline)
| variant | Local vs own flat | log p(true bin \| non-local) per bin | log p(true bin \| NL-continuous) | marginal log p(true bin) | 50% / 95% coverage | median error | running non-local fraction |
|---|---|---|---|---|---|---|---|
| base (f0 / f1) | 309 / 334 | −3.35 / −3.03 | −3.41 / −3.10 | −2.40 / −2.04 | .35/.79, .39/.86 | 3.9 cm | 0.79 / 0.74 |
| shrink0.9 (f0–f4) | +8 to +14 | +0.06 to +0.09 (all 5 folds) | +0.07 to +0.11 | +0.20 to +0.23 | +0.02 / +0.02 | 3.9 cm | −0.05 |
| wm3 ℓ5 | +31 | −0.03 / −0.06 | −0.03 / −0.05 | +0.49 / +0.68 | +0.03 / +0.01 | 3.9 cm | 0.65 / 0.51 |
| wm3 ℓ10 | +39 / +40 | −0.11 / −0.15 | −0.10 / −0.12 | +0.73 / +0.96 | +0.04–0.08 / ~0 | 3.9 cm | 0.56 / 0.39 |
| wm3 ℓ20 | +39 / +37 | −0.17 / −0.27 | −0.17 / −0.25 | +0.87 / +1.02 | +0.05–0.09 / ~0 | 5.8 / 3.9 cm | 0.50 / 0.34 |
| wm3 reml | +37 / +38 | −0.08 / −0.12 | −0.07 / −0.09 | +0.68 / +0.89 | | | 0.58 / 0.42 |

- At 5–10 cm/s the pattern is similar.
- The marginal log p(true bin) puts the Local mass at the true bin and spreads No-Spike mass uniformly. It therefore mostly rewards being in the Local state.
- Median error is limited by the 2 cm bins, so it barely moves.
- **Local score during immobility (≤ 2 cm/s): flattening hurts.**
  - shrink0.9: −2.3 (f0), −10.2 (f1), −2.6 / −6.5 / −2.0 (f2–f4); the f0 value is the only positive one, +2.3.
  - wm3 ℓ10: −3.9 / −14.6.

### My reading
**Confirmed:**
- The formulation is exact and the combined detectors are internally consistent.
- Under the baseline judge, smoothing reduces the held-out-shank score in proportion to ℓ, and the loss sits in running time while the baseline decoder is non-local.
- The held-out-shank score depends on the judge: each judge favours decoders as smooth as itself, so it cannot on its own decide between sharp and smooth maps.
- The Local score's gain from flattening comes from running. In immobility the Local score favours sharp maps, which rules out the immobility/replay story as the source of the Local bias.
- Mild shrinkage (0.9) improves the non-local posterior's probability at the true position in all 5 folds, while being roughly neutral on the held-out-shank score (mean −0.53 under the baseline judge, −0.02 under the wm3_10 judge).
- Strong smoothing (ℓ ≥ 10) lowers that posterior probability, and lowers it more as ℓ grows.

**Suspected, not shown:**
- During running, spikes may represent positions slightly off the tracked position (theta sweeps or tracking lag). Smoothing would absorb that offset in the Local score, while sharp maps would follow it through the non-local continuous state. That would explain the 0.7–0.8 non-local fraction while running and why both scores disagree there. A position-lag sweep of the Local score would test it.

**Net:** the evidence does not show that flat or smooth maps carry more genuine spatial information.
- Light shrinkage is roughly a wash: it is slightly better on decoding at the true position and slightly worse or neutral on the held-out-shank score.
- ℓ ≥ 10 Whittle–Matérn smoothing loses on non-local decoding at the true position and loses under every judge except a smooth one.
- The baseline is the robust choice; the Local score's preference for smoothing looks like an artefact of running time.

### Files (in `/cumulus/edeno/lowocc/pr271/heldshank/`)
- **Scoring scripts:**
  - `heldshank.py` (baseline judge).
  - `heldshank_j.py` (same, with a `JUDGE` environment variable).
  - `job.sh`, `job_j.sh`, `queue.sh`, `queue_j.sh`, `wait_wm3f1.sh`.
- **Per-job outputs (`.npz` + `.log`):**
  - `out/` (baseline judge).
  - `out_judge_wm3_10/` and `out_judge_wm3_20/`.
- **Tables:**
  - `analyze.py` and `judge_matrix.py` (CPU only) produce them.
  - `tables_judge_base.txt` (all tables in full, including per shank and per behavioural split).
  - `tables_judge_wm3_10.txt`, `tables_judge_wm3_20.txt`, `tables_judge_matrix.txt`.
  - `out*/summary.json`.
- **Caveat:** `progress.log` shows "rc=0" even for the first attempt, which actually failed an assertion (since fixed), so its exit codes are unreliable. Every final log was checked and ends in "done".
