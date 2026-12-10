# Mixture vs KDE, stage 3: what each model gets right and wrong (2026-12-10)

Server: `priors/mixture_vs_kde/`.
- Results: `out/RESULTS3_DRAFT.md` and `out/results3.json`.
- Figures: `out/figs/s3_fig*.png`.
- Rule: RULE.md with the stage-3 addendum (05:15) and amendments 1 (05:37) and 2 (05:53), sha256 5df99cf9…

RS58 and SFA03 CA1, folds 0/2/4. Judges: J1 probe mixture, J2 2 cm KDE, J2b 6 cm KDE, J3 mark GLM, J4 curated units. The SFA03 fold-0 position-dependent-means arm (P3) was still finishing when this was written.

Shrinkage weight: α = n_eff/(n_eff+τ). τ = 0 is the pure KDE; τ = ∞ is the pure mixture.

## Gates
- g1 ≤ 8.2e-4, g2 = 0, g3 ≤ 1.2e-5.
- Gate 5: τ = ∞ reproduces the stage-1 mixture to ≤ 4.5e-5.
- Content gate: 0/0.
- g4 (Monte Carlo replicates within 1%) failed: RS58 1.2–1.7%, SFA03 5.7–12.8%, in unvisited bins. Under amendment 2 it is no longer binding. The binding decision-level check passed: the two replicates' decoded scores differ by 0.0 nats/s.

## Selection (each fold chosen on the other folds)
- **E1** (mixture marks with KDE-style position fields built from responsibility-weighted spikes): h* = 2 cm, the grid minimum, everywhere.
- **E2** (shrinkage): τ* = ∞ on every RS58 fold, so E2 is the mixture. On SFA03, τ* = 1 on fold 0 and 10⁴ on folds 2 and 4.

Information vs the KDE (nats/spike, folds 0/2/4):

| | K64 | E1-mark |
|---|---|---|
| RS58 | +0.138 / +0.082 / +0.145 | +0.080 / +0.096 / +0.112 |
| SFA03 | +0.052 / +0.004 / −0.005 | +0.020 / +0.030 / −0.003 |

## Deciding scores (pooled, nats/s, ID / RA)
- **RS58:**
  - Gap G = K64 − KDE = +117.3 [107.9, 126.8] / +62.6 [56.6, 68.0]; churn −1.1 / −0.4.
  - E1-mark − K64 = −16.2 / −16.0; E1-joint −18.8 / −17.5.
  - Share of the gap explained, ρ: E1-mark 0.86 [0.83, 0.89] / 0.74 [0.70, 0.79]; E1-joint 0.84 / 0.72. Label "mixed": pooling explains most on ID and falls just short on RA.
- **SFA03:**
  - G = +1.0 / −0.2, within churn.
  - E1-mark − K64 = −7.4 / −6.2.
  - E2(τ*) − K64 = −6.0 [−9.3, −3.0] / −9.8 [−12.4, −7.3].
- **E2 is not a better likelihood:** it is identical to the mixture on RS58 and worse on SFA03.

## Content (vs the mixture; churn = seed refit)
- RS58 E1-mark and E1-joint: FEWER under every judge, including J4. E1-mark J1 lost/gained 249/65; J4 177/37.
- SFA03 E1: FEWER under J1 and J3, ND elsewhere.
- SFA03 E2: MORE under every judge (J1 176/416) despite worse scores. Not investigated.
- RS58 P3: ND.

## Per-spike decomposition (RS58 running, nats/s)
- K64 − KDE = +926.5. Sharpness is −1693 (the KDE is sharper in every class); correctness is +2619.
- By effective number of training neighbours (n_eff):
  - n_eff 1–3: +127 from 3.6k spikes, about 20× more gain per spike.
  - n_eff > 3k: +501 from 292k spikes, which carries most of the total.
- By owner and density:
  - selective owners +851 vs broad +75;
  - diffuse spread +623 vs tight +2;
  - sparsest density quintile +467 vs densest −32;
  - high-occupancy bins about 0.
- E1-mark − K64 = −223: E1 is too sharp (+307) and less correct (−530), mostly at n_eff > 3k on selective owners.
- Broad owners (E5): on SFA03 most of the mixture's lead is there (+98 vs +36 for selective). Joint responsibilities hurt broad owners (E1-joint −39 vs E1-mark −3.5 on RS58).

## E3: position-dependent component means (RS58 fold 0)
- Held-out gain at the truth: +0.021 nats/spike (+58.6 nats/s). Selective owners +0.027, broad +0.006. Median shift 0.26 noise SD.
- Deciding test P3 − K64 = +2.6 [+0.7, +4.7] / +2.4 [+0.8, +4.0]. That is just above max(|churn|, 2), but the lower bounds are below 2.
- No rule verdict. Read: small, real, not decisive.
- Folds 2/4 not run (CPU budget).

## E4: variance and bias of log λ̂ at the truth
- **KDE bootstrap variance:** scales as n_eff^−0.75 to −0.84. RS58 f0: 13.1 nats² at n_eff 1–3, 0.006 at > 3k. Bias at n_eff 1–3 is −1.3.
- **Mixture seed-refit spread:** scales as n_eff^−0.42, 3.4 at n_eff ~6 and 0.12 at > 3k. This is a different quantity; don't rank it against the KDE variance.
- **Calibration:**
  - The KDE is badly overconfident at n_eff 1–3 (−6.0 to −6.4), and still overconfident at > 3k on RS58 (−0.54 to −0.87), where its variance is negligible. That points to bias, plausibly an over-sharp 2 cm field (untested).
  - The mixture sits at −0.03 to −0.45 on RS58.
  - On SFA03 fold 0 both are overconfident (mixture about −1.3 at low n_eff).
- E4(ii), the mixture bootstrap refit, was deferred: 2.1–3.0 GPU-h, over the 2.5 limit.

## Implications for a better likelihood
1. Keep latent-class pooling. It is the main mechanism: ρ 0.86 ID / 0.74 RA.
2. Estimate component fields with a smoothness prior like the mixture's, not a position kernel. The 2 cm kernel is too sharp, and widening it hurts. That the wall-respecting basis is the reason is untested.
3. Don't shrink toward the KDE.
4. Position-dependent means are a small, real gain on selective owners. Confirm on SFA03 and more folds before building.
5. What is left to fix is the mixture's own seed variance and its overconfidence on SFA03.

Caveat (independent review, 2026-12-10): single seed per arm. J1/J3 are mixture-family judges, but E1's content loss holds under J4 and the KDE judges too.

GPU use: about 5.2 of 8 GPU-h.
