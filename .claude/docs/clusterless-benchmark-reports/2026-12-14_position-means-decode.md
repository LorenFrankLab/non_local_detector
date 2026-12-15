# position_means_decode (2026-12-14): the shift model reads as a tie on RS58 under the adopted scores

**Verdict: tie on RS58 fold 0 (0 of 3 fits better, 0 of 3 worse). By the rule the test stops here: SFA03 is not
run and stage 3 (position-dependent means inside the probe mixture's EM, as package code) stays closed.** The tie
leans positive: both curated-unit judges read "+" for identity while running on all three seeds, no counted judge
reads "-", and the wrong-trajectory test improves. The fits miss "better" because the probe-mixture and 6 cm KDE
judges cannot tell the shift model from K=64.

Server folder: `/cumulus/edeno/lowocc/benchmark/priors/position_means_decode/` (breeze). Rule frozen 2026-12-14
14:44:58 PST (sha256 `1509fc96…3279`), no addendum. Runner 14:45-17:07 PST, no failed step. GPU time 4.74
GPU-hours of the 8 allowed (pre-freeze checks 1.73, RS58 run 3.00).

## What was tested

The screen's shift model (`2026-12-14_position-means-screen.md`), decoded. Each K=64 component's mean becomes
`mu_k(x) = mu_k + A_k (f_k(x) - fbar_k)`; arm B (deciding) uses the component's own log rate plus four smooth
position modes, arm A (context, seed 0 only) the own log rate alone. `A_k` is the screen's ridge estimate on the
fold's training spikes with responsibilities, covariances, rate maps and weights frozen; the estimator code is
the screen's, unchanged. The change enters the decoder as a per-spike log-likelihood difference added to the
Local and non-local columns of the package's matrix. Transitions are refitted by EM for each arm, the held-out
fold is decoded in both directions, and judging_v2's scoring is applied without change: identity while running
and the rate-adjusted score, four counted judges, three K=64 seeds, content classes and the wrong-trajectory test.

## Measured

**Deciding scores, arm B minus the K=64 seed mean, nats/s [95% block + seed interval]**
(`out/RESULTS_DRAFT_rs58_refit.md`, `out/verdict_rs58.json`).

| score | fit | probe mixture | 6 cm KDE | curated-unit GLM | curated-unit KDE | pattern |
|---|---|---|---|---|---|---|
| identity, running | seed 0 | +2.9 [-0.2, +5.8] | -1.4 [-4.1, +0.9] | +6.7 [+1.4, +12.3] | +6.1 [+1.1, +11.2] | 0 0 + + |
| | seed 1 | +2.0 [-0.5, +4.4] | -1.5 [-4.1, +1.1] | +6.4 [+1.9, +10.8] | +6.5 [+1.8, +11.4] | 0 0 + + |
| | seed 2 | +1.6 [-1.5, +4.9] | -2.3 [-5.0, +0.5] | +5.7 [+0.5, +11.4] | +5.6 [+0.6, +10.7] | 0 0 + + |
| rate-adjusted, all rows | seed 0 | +1.4 [-0.1, +2.8] | +1.3 [-1.4, +3.8] | +3.6 [+0.2, +7.1] | +3.2 [-0.5, +6.9] | 0 0 + 0 |
| | seed 1 | +1.7 [+0.1, +3.2] | +2.7 [-0.1, +5.8] | +4.0 [+0.8, +7.4] | +4.3 [+0.6, +8.1] | + 0 + + |
| | seed 2 | +1.5 [+0.2, +2.9] | +2.3 [-0.4, +5.1] | +3.8 [+0.9, +7.3] | +4.0 [+0.5, +7.9] | + 0 + + |

For scale, K=64 against the oracle is +31.8 to +66.8 nats/s on identity while running, and one K=64 seed differs
from the seed mean by +0.4 to +2.5.

**Other parts of the reading.**

- Content: no class labelled worse. Near-running supported seconds +1 to +6 s per judge (labelled "+" on two
  judges for seed 1 only); remote-running supported seconds 0 to -3 s ("-" on one judge for seed 0, three for seed 1).
- Wrong-trajectory test (deciding metric: mass within 10 cm of the true position): 0.728 to 0.754 / 0.760 / 0.756,
  "+" on all three. Log mass also "+"; mass near the wrongly supplied position falls 0.028 to 0.019-0.021 ("-",
  the favourable direction).
- Split-half reproducibility of remote content: -0.005 to -0.010, not distinguishable.

**Not deciding.**

- Same-seed differences (arm B minus its own K=64 fit) have intervals above zero on the probe-mixture judge
  (2 of 3 fits) and both curated-unit judges (3 of 3) for identity while running: +1.3 to +2.6 and +4.7 to +7.2.
  On the 6 cm KDE judge they are -1.1 to -2.4.
- KDE-family judges read the running rows the other way: the 2 cm KDE context judge is "-" on identity while
  running (-3.3, -6.1, -6.0), and rate-adjusted while running on the 6 cm KDE judge is -2.4, -2.4, -3.2.
- While still: identity +0.8 to +5.7 and rate-adjusted +0.6 to +5.8 on the counted judges, labelled "+" mostly on
  the 6 cm KDE judge.
- Arm A (own rate only): 0 0 0 0 on both deciding scores (+1.9 / -0.5 / +3.0 / +2.6 identity while running).
  Arm B minus arm A is +3.5 to +3.7 on the curated-unit judges, so the position modes carry about half of arm B's
  difference there.
- Remote events at 50 cm or more fall from 131 / 132 / 115 (K=64 seeds) to 82 / 78 / 76; the supported share is
  about unchanged (44% / 41% / 44% to 43% / 45% / 43%, probe-mixture judge).
- The learned mark-by-position term of stage 2, same session, fold and seeds, read -3.3 / +3.8 / -3.6 / -9.9 on
  identity while running (seed 0) and moved mass toward the wrongly supplied position. The shift model shows
  neither.

**Checks.**

- Asserted on every call (12 decode and wrong-trajectory files, 4 refit routes): reproduction of the package
  matrix at most 0.21 of tolerance; shortcut against direct evaluation of the quadratic form at most 4.4e-11
  (Local) and 1.1e-13 (bins), limit 1e-8; clipped features at most 4.1e-5 of Local spikes (any arm) and 0.15% of
  (bin, component, feature) entries for arm B (0.70% for arm A).
- Estimation: ridge 100 for all four models; seeds 0 and 1 and arm A reproduce the screen's ridge, shift norms
  and inner gains exactly.
- Spot check after the read (`dev/spot_dirs.py`): same-seed differences recomputed from the per-row decode files
  equal the scored table to the printed digit, and arm B has the same sign in both decode directions on every
  counted judge for both deciding scores.
- Scoring gates 20/20; no missing input.

## Inferred (hypotheses about this session and fold)

- A +66 nats/s gain at the tracked position became +2 to +7 nats/s on identity while running, and only on the
  judges built from curated units. This is the third tracked-position gain in a row that mostly does not carry
  over to the adopted scores.
- A small, structured, in-component change did avoid the running deficit and the wrong-position mass that the
  learned term showed. That was the question section 6 of the rule set for this run.
- The sign split follows the judge family (curated units for, KDE against, probe mixture between), so the size of
  any real gain is not established.

## What this does not show

- One session, one fold. SFA03 was not run, by the rule.
- Responsibilities and covariances were frozen, so this is not the model a full EM fit would give.
- No comparison with more components under refitted transitions. K=128 read +1.9 to +9.0 on identity while
  running with stored transitions in stage 2's context table, a similar size.
- Whether fewer remote events at 50 cm or more is a loss of real content or of spurious events is not tested.
- RS58 has been used for model selection before; the reading is a go/no-go.
