# Post-fit pruning of weak probe-mixture components (stored fits, no refit) — FINAL

Folder `/cumulus/edeno/lowocc/benchmark/priors/component_pruning/` (breeze): AGENT_REPORT.md, RULE.md (pre-stated,
read-only), out/RESULTS_DRAFT.md (fold 0), out/RESULTS_POOLED.md, out/verdict*.json. CPU only.

## Answer
No meaningful improvement. The Arai-like rule passes the pre-stated rule pooled over folds 0/2/4 on both sessions,
but the gain is ~0.1–0.2 nats/s (~0.5% of identity-while-running) and coverage does not move. The premise is mostly
wrong: low-weight components are well identified and among the most informative.

## Built
pca16 probe_l10 K=64, 60 µV; GLM basis, cells, exposure, 10 cm penalty rebuilt (maps to 7e-6). Training-only
per-component quantities: n_k (= Σγ), SI_k, peak_k, Laplace precision, edf, in-sample gain and AIC/TIC estimate,
Laplace log BF vs flat, snr, mark volume (gsd, noise SDs), max Bhattacharyya overlap.
Variants (fixed before any pruned decode): arai (n_k < shank lower quartile, peak < 3, gsd > shank median);
bayes (log BF ≤ 0); weak_snr (weight < 0.005 and snr < 2). Action: flatten λ_k(x) → λ̄_k, keep g_k(m).

## Checks
Unpruned re-decode bit-identical to count_evidence face outputs (all folds, sessions, splits). Simulation (2 seeds,
K=24): weak_snr flattened 6/8 spurious, 0/29 real, +0.15/+0.02 nats/s ≈ oracle; bayes flattened 57/59 hash
(real modulation), −0.5 to −1.25; arai flagged nothing; random count-matched control −18 to −19.

## Stored-fit findings
- Weight < 0.005 maps: SI 0.9 nats/spike, peak 8–10× mean (hash > 0.01 weight: SI 0.2).
- Laplace BF flags 3/704 (RS58), 8/879 (SFA03); AIC 3 and 3, all near-empty.
- The accepted 0.049-nat speed drift is numerical: weak maps move ≤ 0.0045 nats under a 32-ulp perturbation (~1% of
  Laplace posterior SD ~0.4); Spearman |ρ| ≤ 0.21 with Laplace measures.
- Held-out per-component information 0.4–0.7 nats/spike for weight < 0.005 vs 0.06 for > 0.01; AIC ranks the same
  (ρ +0.65/+0.66) but ~2× optimistic.

## Fold 0 (variant − K64, nats/s)
| | ID running | RA full | supported lost (seed churn) | outcome |
|---|---|---|---|---|
| RS58 arai | +0.21 [0.07, 0.36] | +0.08 [−0.04, 0.19] | 3 (15) | pass |
| RS58 weak_snr | −0.21 [−0.45, −0.03] | −0.11 [−0.21, −0.03] | 2 | fail |
| RS58 bayes | ~0 | ~0 | 0 | degenerate |
| SFA03 arai | +0.17 [−0.07, 0.38] | +0.21 [0.02, 0.38] | 8 (21) | pass |
| SFA03 weak_snr | +0.54 [−0.01, 1.39] | +0.29 [0.08, 0.63] | 4 | pass |
| SFA03 bayes | +0.03 [−0.03, 0.09] | +0.00 [−0.06, 0.06] | 0 | fail |

## Pooled folds 0/2/4, arai
| | ID running | RA full | supported lost (churn) | share lost (churn) |
|---|---|---|---|---|
| RS58 | +0.18 [0.05, 0.29] | +0.16 [0.09, 0.24] | 11 (69) | 0.08% (0.87%) |
| SFA03 | +0.12 [0.01, 0.23] | +0.09 [0.00, 0.17] | 15 (101) | 0.19% (1.58%) |
arai flattens 10–12 components/fold RS58, 35–55 SFA03 (0.3–0.9% of training spikes, ~60% hash). Coverage change
≤ +0.0013, MAP error ≤ 0.05 cm; own-flat information −0.7 to −3 nats/s.

## Verdict
arai passes all four conditions pooled on both sessions ("pruning helps" per RULE.md) but the effect is negligible;
simulation could not test arai and the only simulation-supported rule (weak_snr) hurts RS58. Parked. Overconfidence
does not come from weak maps (they are informative) — more likely correlated evidence / shared gain.
