# mark_position_interaction (2026-12-14): the learned mark-by-position term reads as a tie on both sessions

**Verdict: tie on RS58 fold 0 (0 of 3 fits better, 0 worse) and tie on SFA03 CA1 fold 0 (1 of 3 better, 0 worse).
Nothing is adopted and no further run is earned.** The two ties are not alike. On SFA03 every counted judge, fit
and score moves up by 1 to 7 nats/s and the fits miss "better" only on interval width. On RS58 the term helps
while the animal is still and reads 3 to 11 nats/s lower on identity while running under three of four judges
(labelled "−" on one or two of them). On both
sessions it moves mass toward a wrongly supplied position.

Server folder: `/cumulus/edeno/lowocc/benchmark/priors/mark_position_interaction/` (breeze). Rule frozen
2026-12-14 11:03:28 PST (sha256 `67255f39…cb32`), no addendum; two dated notes in `STATUS.md` (training-step cap,
written before any decode score; the two reads). Runner 11:03-17:39 PST, no failed step. GPU time 9.88 GPU-hours
(development and simulation 0.93, RS58 3.29, SFA03 5.66; limit 8 per session).

## What was tested

A learned term on top of the stored K=64 probe-mixture fits ("tilted mixture"):
`lambda(x, m) = L0(x) p0(m | x) exp(t(bin(x), m)) / Z(x) + beta q(m)`, with `t = (W phi_j)' tanh(MLP(m))`,
the ground rate `L0(x)` pinned and `Z(x)` the exact normalizer over marks at every position. One network per
shank, trained on the fold's training spikes with inner validation, at most 12,000 steps. The change enters the
decoder as a per-spike log-likelihood difference; transitions are refitted by EM for each arm; judging_v2's
scoring is applied without change (identity while running, rate-adjusted score, four counted judges, three K=64
seeds, content classes, wrong-trajectory test). The user chose to run RS58 after the development simulations
showed the model recovers none of a moving-means effect of the measured size: a tie is reported as a tie, SFA03
still runs after a tie, only "worse" stops.

## Measured

**Simulation gate: pass** (one simulated RS58 shank, 5 replicates each; `sim/formal/SIM_RESULTS.md`).

| scenario | result |
|---|---|
| T1 no effect (gate) | no term selected in 4 of 5; the fifth -0.017 [-0.034, 0.000] nats/s |
| T3 truth is K=128 (gate) | interval above 0 in 5 of 5; 2.30 of the oracle's 56.6 nats/s (4%) |
| T5 shift planted on one side of the arm gap (gate) | planted side above 0 in 5 of 5 (12.3 of 17.1); no leak to the facing side in 5 of 5 |
| T2 moving means at the measured size (power figure) | no term selected in 5 of 5; 0 of the oracle's 1.18 |
| T4 component-free arm (reported) | 19.7 nats/s short of the truth; that arm was not decoded |

**Held-out mark log likelihood at the tracked position (context, no judge).** Summed over shanks: RS58 +203.5 /
+194.9 / +202.4 nats/s (seeds 0 / 1 / 2; all 11 shanks positive, 3-50 per shank); SFA03 +81.5 / +79.2 / +78.5
(12 of 14 shanks; two under 0.05).

**Deciding scores, tilted mixture minus the K=64 seed mean, nats/s, seeds 0 / 1 / 2**
(`out/RESULTS_DRAFT_rs58_refit.md`, `out/RESULTS_DRAFT_sfa03_refit.md`, `out/verdict_*.json`).

| session | score | probe mixture | 6 cm KDE | curated-unit GLM | curated-unit KDE | patterns |
|---|---|---|---|---|---|---|
| RS58 | identity, running | -3.3 / -3.8 / -4.9 | +3.8 / +2.6 / +2.1 | -3.6 / -3.2 / -4.5 | -9.9 / -9.4 / -11.3 | 0 0 0 −, − 0 0 −, − 0 0 − |
| RS58 | rate-adjusted, all rows | +0.9 / +1.5 / +1.0 | +5.0 / +5.3 / +4.5 | +8.2 / +8.8 / +7.9 | +2.6 / +3.5 / +2.3 | 0 + + 0 (all three) |
| SFA03 | identity, running | +4.1 / +1.9 / +4.5 | +1.1 / +4.7 / +4.7 | +4.6 / +4.7 / +5.8 | +1.7 / +2.7 / +3.6 | + 0 + 0, 0 0 + +, + + + + |
| SFA03 | rate-adjusted, all rows | +3.2 / +1.9 / +4.0 | +3.0 / +4.1 / +3.8 | +6.3 / +5.5 / +6.9 | +5.1 / +5.4 / +5.6 | + 0 + +, 0 + + +, + + + + |

A counted judge "−" on a deciding score blocks "better" (RS58, identity while running). On SFA03 no counted judge
reads "−"; seed 2 is "better" and seeds 0 and 1 are judge-dependent.

**Other parts of the reading.**

| | RS58 | SFA03 |
|---|---|---|
| while still, rate-adjusted | + + + + on all three (+3.2 to +15.4) | + + + +, 0 + + +, + + + + (+2.0 to +6.2) |
| while running, rate-adjusted | 0 0 0 − or − 0 0 − | + 0 + +, 0 0 + +, + 0 + + (+1.2 to +8.1) |
| near-running supported seconds | -2 to -7 s per judge | -1 to +5 s ("+" on the probe-mixture judge) |
| remote supported seconds | not distinguishable | remote-still -0 to -4 s ("−" on one to three judges) |
| wrong trajectory: mass near the true position (deciding) | 0 on all three | + on all three (0.672 to 0.715-0.718) |
| wrong trajectory: mass near the supplied wrong position | 0.028 to 0.046-0.051 (+, unfavourable) | 0.019 to 0.023-0.026 (+ on two fits, unfavourable) |
| wrong trajectory: log mass near the true position | -0.23 to -0.27 (−) | 0 on all three |
| non-local probability, tilt minus K=64 | running -0.004 to -0.027, still -0.017 to -0.020 (seed 0) | running -0.009 to -0.021, still -0.029 to -0.041 |
| split-half remote excess | -0.011 to -0.016 (0) | -0.002 to -0.007 (0) |

- Same-seed differences on SFA03 are positive on every counted judge, fit and score (+1.9 to +7.5), with intervals
  above zero except the 6 cm KDE judge while running on seed 1.
- RS58 per decode direction: the running deficit on the curated-unit KDE judge is -0.2 to -1.5 nats/s in one
  direction and -8.9 to -10.0 in the other; the still gain is positive in both. On SFA03 every difference is
  positive in both directions.
- SFA03 remote events at 50 cm or more fall from 170 / 168 / 177 to 140 / 121 / 123.
- RS58 context: the three-network ensemble differs from one network by at most 1.5 nats/s. With stored
  transitions K=128 reads +3.7 / +1.9 / +8.5 / +9.0 on identity while running (+ 0 + +) where the tilted mixture
  reads -2.1 / +3.5 / -2.7 / -9.2.

**Training-step cap (noted before any decode score).** The selected step is within 500 of the 12,000-step cap on
8-10 of 11 RS58 shanks and 7-8 of 14 SFA03 shanks. Pooled validation gain per spike reaches 59% / 79% / 91% of its
12,000-step value by 3,000 / 6,000 / 9,000 steps on RS58 and 54% / 76% / 90% on SFA03. Longer training would add
at least a fifth to the mark log-likelihood gain on RS58.

**Checks.**

- Asserted on every likelihood matrix (decodes, wrong-trajectory decodes, refit rows): reproduction of the
  package's values at most 0.21 of tolerance on RS58 and 0.38 on SFA03.
- Scoring gates 21/21 on each session. "Missing inputs: 1" is a pre-freeze check artifact decoded in one direction,
  not a study arm.
- Spot checks after each read: same-seed differences recomputed from the per-row decode files equal the scored
  tables (the tables sum the two decode directions).
- Listed as the rule requires: the held-out mark gain changes by more than max(0.05 nats/s, 2%) under a second set
  of normalizer draws on 1-4 SFA03 shanks and 2-5 RS58 shanks per seed (largest 0.72 and 1.19 nats/s on one
  shank; session sums change by at most 1.2 and 1.9). This touches only the context figure above.

## Inferred (hypotheses about these two sessions, fold 0)

- A gain of 80 to 200 nats/s in mark log likelihood at the tracked position becomes a few nats/s on the adopted
  scores at best. The larger gain (RS58) goes with the worse decode reading.
- The term consistently lowers non-local probability and raises mass near a wrongly supplied position. It
  sharpens the model around wherever it is told the animal is, which is the behaviour the wrong-trajectory test
  exists to catch. The moving-means shift model (`2026-12-14_position-means-decode.md`) lowered that mass on RS58.
- The SFA03 gain is the size the rule expected "where the K=64 mixture is short of components"; T3 shows the
  model does detect that case. Whether K=128 gives the same on SFA03 was not run here.
- Undertraining is unlikely to explain the RS58 running deficit: the deficit is a sign difference between running
  and still rows, and more of the same term would be expected to enlarge both. Not tested.

## What this does not show

- A tie does not show that marks carry no position dependence beyond the mixture. The model recovered none of a
  planted moving-means effect at the measured size (T2).
- One fold per session, sessions used for model selection before.
- Longer training, K=128 with the term, and the component-free arm were not decoded.
- Why the RS58 running deficit sits almost entirely in one decode direction was not diagnosed.
