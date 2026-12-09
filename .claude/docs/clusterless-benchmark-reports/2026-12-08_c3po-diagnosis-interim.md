# Why C3PO's encoder lost position information as clusterless marks (RS58 60 uV fold 0): diagnosis

Folder: `/cumulus/edeno/lowocc/benchmark/priors/c3po_diagnosis/` (breeze, CPU only, cores 68-71, no GPU used).
Rule: `RULE.md` (19:02 PST, before any full-session number). Runner: `run_all.sh` in tmux `c3po_diagnosis`
(command in `STATUS.md`). Scripted tables: `out/RESULTS_DRAFT.md`, `out/summary.json`.
Intervals: 10 s block bootstrap over held-out time (2000 draws, one shared draw matrix).

**State at hand-back (19:4x PST):** the Q1, Q3 and Q4 steps (posinfo, invert, evidence) are finished and their numbers
below come from `out/RESULTS_DRAFT.md`. Still running unattended: `geometry`
(folding, unit mixing, noise, Q5), `density` (change-of-variables density), `checks_units`, `checks_pillai`. The runner
rewrites `out/RESULTS_DRAFT.md` with those sections when it finishes (~1 h). Numbers marked "shank 5 smoke" are from a
one-shank pre-run and are only indicative.

## Answer

The map eps itself removes most of the information, before any mixture is fitted. A fixed MLP classifier finds
22% as much held-out position information in Z as in pca16. The decoder lost 54% of its per-spike mark-position
information. So the map's relative loss is larger than the decoder's (share_map 1.45), which meets the rule's MAP
verdict. A learned inverse cannot recover pca16 from Z: the median error is 2.4x the noise variance, and 65% of spikes
fall outside the 95% noise ellipsoid. Training made this worse than the encoder's own random initial weights. The
loss is spread across amplitudes and shanks. It is not concentrated in the near-origin spikes.

## Q1. Map or model: MAP (measured)

| running held-out spikes, nats/spike | pca16 | Z trained | Z init weights |
|---|---|---|---|
| classifier position info (same MLP, prior-corrected, 2 seeds) | 0.0577 [0.039, 0.077] | 0.0130 [0.003, 0.022] | 0.0252 [0.014, 0.036] |
| decoder mark-position info, ev_mark (fitted probe models) | 0.1098 [0.076, 0.141] | 0.0509 [0.032, 0.068] | not fitted |
| inverse Z -> pca16: median e^2/16 (pca16 noise units) | 0.0008 (floor) | 2.42 | 1.49 |
| inverse: share outside the 95% noise ellipsoid | 0.000 | 0.649 | 0.462 |

- Map loss M = 1 - I_cls(Z)/I_cls(pca16) = 0.775 [0.696, 0.927]. Decoder loss P = 0.536 [0.513, 0.575].
  share_map = M/P = 1.45 [1.29, 1.69]. Rule: MAP.
- The two classifier seeds agree to within 0.0006 nats/spike. On shank 5, changing lr, width or weight decay moved
  pca16 by at most 0.005 and kept the gap.
- Check: per-spike evidence l(x_t) - l_flat correlates with each fit's own per-spike diff at r = 0.957 (pca16) and
  0.951 (Z).
- Decoder per-spike Local term, Z - pca16: -0.062 [-0.075, -0.047] nats per running spike, -93 [-122, -64] nats per
  held-out second.
- Shank 5 smoke, supporting:
  - Noise-relative capacity is 9.3 vs 20.1 nats/spike (pca16).
  - Noise share of total variance is 0.26 vs 0.09.
  - Among 10-NN pairs, 15.7% come from different sorted units in Z vs 4.2% in pca16.
  - Of the pairs the probe's noise model cannot tell apart in Z, 74% are separable in pca16, and 30% by more than
    2 x R95.
  - Per spike, about 6 of 16 directions are compressed below 0.1 SD of the assumed Z noise (about 2 below 0.01).
  - The K=64 mixture's held-out density on the pca16 scale is 9.4 nats/spike lower for Z.
  - Full-session versions of these are in the pending `geometry` and `density` steps.
- Inferred: much of what eps removes is contraction. The Jacobian is near-singular in several directions (consistent
  with leaky-ReLU slopes of 0.01), and finite noise crosses the kinks. Differences between units shrink below the
  noise, which no mixture can undo.

## Q2. Training

- Measured: the trained encoder carries less position information than its initial weights:
  Z - Zinit = -0.0122 [-0.0156, -0.0090] nats/spike. Rule: training removed position information.
- The random init already loses about half (0.0252 vs 0.0577), and its inverse error is 1.49.
- Encoder kernels moved a median 19% from init.
- Noise share of total variance (all shanks, median): pca16 about 0.09 (shank 5 smoke), init 0.20, trained 0.32.
- Median raw ||Z|| is about 3.7 at init and about 0.45 trained: the whole cloud shrank toward the origin.
- Loss curve (epochs.tsv, measured):
  - The loss sat above chance for the first 35 epochs (e.g. 2.26 vs log 9 = 2.20 at n_neg 8).
  - It went below chance only after the batch fell to 32: gaps of -0.07, -0.09, -0.11 and -0.14 nats at n_neg 16, 32,
    64 and 128.
  - The final stage was 4.753 -> 4.741 (best 4.721).
  - It stopped by the package's own stall rule ("no further adjustments"), not the wall cap.
- Held-out NCE (`nce` step, finished 19:40; n_neg 128, chance log 129 = 4.860; measured):
  - Gain with negatives from any shank: 0.104 nats held-out vs 0.077 on 700 training windows, so no overfit.
  - Same-shank negatives give 0.090 (87% of the gain), i.e. the context mostly predicts which mark fires within a
    shank.
  - Dropping the H' term (z.c only) gives 0.099. The ||z||^2 term alone is worse than chance (-0.081).
  - The package's own loss function gives 4.830 held-out, a gain of only 0.03. Its sampler has the key-reuse quirk,
    so its negatives are drawn differently from mine.
  - The init weights have loss 385, far above chance.
  - Final-stage slope +0.0016/epoch. Rule: converged under the package's schedule, not stopped while improving.
- Inferred: the objective, not undertraining, is the problem. Logit = z.c + ||z||^2, so any mark variation the
  context cannot predict adds variance and is penalised. Shrinking and collapsing marks is rewarded. Training further
  along the same objective moved away from position information relative to init.

## Q3. H' origin pull: spread, not concentrated (measured)

- Near-origin spikes (||Z||_noise < 5.13) are 8.4% of held-out spikes and carry 4.5% of the per-spike loss
  (-4.8 of -105.9 nats/s).
- Under pca16 they carry less evidence than other spikes: Local term 0.154 vs 0.236, running ev_mark 0.071 vs 0.113,
  classifier 0.022 vs 0.061. In Z they keep about half (ev_mark 0.042) and lose classifier info almost entirely
  (0.002).
- 79% of near-origin spikes are below 80 uV. The few large near-origin spikes lose heavily per spike (> 250 uV:
  -1.7 nats each, n tiny).

## Q4. Where the loss sits (per-spike Local term, Z - pca16; measured)

| group | spike share | loss share [95%] | loss/spike | ev_mark running pca16 / Z | classifier pca16 / Z | inverse e^2/16 (Z) |
|---|---|---|---|---|---|---|
| 60-80 uV | 0.514 | 0.367 [0.317, 0.400] | -0.027 | 0.064 / 0.020 | 0.021 / -0.010 | 2.08 |
| 80-100 uV | 0.185 | 0.231 [0.211, 0.300] | -0.048 | 0.116 / 0.047 | 0.052 / 0.002 | 2.50 |
| 100-150 uV | 0.188 | 0.278 [0.243, 0.334] | -0.056 | 0.145 / 0.065 | 0.087 / 0.027 | 3.09 |
| 150-250 uV | 0.079 | 0.077 [-0.042, 0.113] | -0.037 | 0.200 / 0.116 | 0.146 / 0.072 | 3.75 |
| > 250 uV | 0.034 | 0.048 [0.037, 0.081] | -0.054 | 0.370 / 0.306 | 0.268 / 0.211 | 4.38 |
| running | 0.540 | 0.880 [0.688, 1.554] | -0.062 | 0.110 / 0.051 | | |
| still, P(NL) > 0.8 | 0.267 | -0.274 [-1.26, -0.02] | +0.039 | | | |
| still, P(NL) < 0.2 | 0.155 | 0.348 [0.246, 0.638] | -0.085 | | | |

- No amplitude band is disproportionate by the rule: the loss is spread over all bands. In absolute inverse error,
  the larger spikes lose more mark detail.
- By state, running and still-local carry the loss disproportionately.
- In still non-local bins, Z raises the Local term (+29 nats/s), i.e. it weakens the evidence against Local there.
- By shank, only shank 0 is disproportionate: 5.4% of spikes, 18.7% [14.6, 32.4] of the loss; ev_mark drops from
  0.286 to 0.091. Shank 10 loses almost nothing.
- Per-shank tables are in `out/RESULTS_DRAFT.md`.

## Q5. Noise model (shank 5 smoke only; full run pending)

- The probe's global propagated Sigma_Z is a poor local noise model. KL(local Jacobian noise || Sigma_Z) has a median
  of 33 nats.
- log det(local) - log det(global) has a median of -59. Of that, -67 is spread across spikes and +10 is
  Jacobian-mean vs finite-noise propagation.
- A better noise model can at most recover the decoder's share not already lost in the map. The rule's MAP verdict
  means no GPU fit, so none was run.

## Not tested

- Only C3PO's encoder was tested as marks. Its context model, which the C3PO paper decodes from, was not, and no C3PO
  decoder was built.
- One session, one fold (RS58 60 uV fold 0). There are no SFA03 features: the c3po_marks feature step failed on a
  noise-bank shape mismatch, (20000,16) vs (19954,16).
- No retraining: whether a different objective or schedule would preserve information is untested.
- No decode with an alternative Z noise model.
- The classifier information is a lower bound on 8 cm cells. The decoder's ev_mark is on the 3 cm grid. Only their
  ratios are compared.
