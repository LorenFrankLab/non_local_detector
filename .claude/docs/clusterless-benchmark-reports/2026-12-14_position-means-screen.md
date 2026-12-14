# position_means (2026-12-14): the no-refit screen passes for both arms on both sessions

**Verdict: screen passes (arm A and arm B, RS58 and SFA03 CA1). This is not a pass of the idea.** By the rule
(section 6) a pass earns one thing: a decode-based confirmation on the adopted scores, under its own pre-stated
rule, before any package code. The score here is a proxy (held-out position information at the tracked position
against the model's own position-free reference). No decode was run.

| session | arm | dPI running, nats/s [95%] | share of static position information | seed spread D_seed | seed-1 fits | passes |
|---|---|---|---|---|---|---|
| RS58 (`rs58_06_r3`) | A: own rate | 25.8 [20.8, 30.8] | 1.6% of 1,628 | 0.70 | 26.0 [20.9, 30.8] | yes |
| RS58 | B: own rate + 4 position modes | 65.7 [56.5, 75.7] | 4.0% | 0.70 | 66.7 [56.3, 76.8] | yes |
| SFA03 CA1 (`sfa03_0904_08_r4_ca1`) | A | 18.1 [16.2, 19.9] | 3.5% of 512 | 1.59 | 15.5 [13.6, 17.4] | yes |
| SFA03 CA1 | B | 41.3 [38.2, 44.3] | 8.1% | 1.59 | 40.8 [37.7, 43.7] | yes |

dPI = shift model minus static model, held-out running spikes, folds 0, 2, 4 pooled, 10 s block bootstrap. An arm
passes a session when its interval lies above 0 and dPI is at least D_seed.

Server folder: `/cumulus/edeno/lowocc/benchmark/priors/position_means/` (breeze). CPU only, cores 42-53, no GPU and
no lock. Rule frozen 2026-12-14 09:03:59 PST (sha256 `7f868915…c9b1`); one addendum item (below); runner finished
12:11:32 PST. Twelve fits took 1,470-2,494 s each, 10.8-15.5 GB resident.

## What was tested

Stored K=64 probe-mixture fits (seed 0 and seed 1, folds 0, 2, 4 of each session); nothing refitted. Each
component's mean becomes `mu_k(x) = mu_k + A_k (f_k(x) - fbar_k)` with responsibilities, covariances, rate maps
and weights frozen. Arm A uses one feature, the component's own log rate. Arm B adds the four smoothest
non-constant eigenmodes of the environment's interior-bin graph. `A_k` is a ridge M-step on the fold's training
spikes; the ridge strength is chosen on inner validation (every fifth 30 s block of training time). The held-out
fold enters only the score.

## Measured

**Simulation (must pass before real data; one simulated shank, 5 replicates each).**

| scenario | requirement | result |
|---|---|---|
| S0, static truth | interval above 0 in at most 1 of 5; mean dPI at most 0.1% of static PI (0.104) | A 0 of 5, B 0 of 5; mean dPI A -0.002, B 0.000 |
| S1, own-rate shift at correlation -0.11 | arm A above 0 in 4 of 5; at least 50% of the oracle | 5 of 5; 0.96 of the oracle's 1.36 nats/s. Arm B 5 of 5, 0.56 |
| S2, shift along eigenmode 1, 0.25 noise SD | arm B above 0 in 4 of 5 | 5 of 5; 0.74 of the oracle's 1.35. Arm A 1 of 5, -0.03 |

**Real data, other columns of the table** (`out/RESULTS_DRAFT.md`, `out/verdict.json`).

| quantity | RS58 A | RS58 B | SFA03 A | SFA03 B |
|---|---|---|---|---|
| per fold (0 / 2 / 4), nats/s | 33.6 / 26.7 / 18.9 | 72.0 / 67.3 / 59.1 | 20.9 / 20.3 / 11.0 | 51.5 / 35.0 / 29.6 |
| still rows [95%] | 16.5 [6.7, 25.0] | 31.7 [20.5, 41.8] | 8.9 [7.7, 10.2] | 10.7 [7.6, 13.9] |
| tracked-position term only (dLT), running | 23.7 | 65.3 | 19.0 | 42.1 |
| same on training rows | 44.3 | 104.6 | 20.3 | 46.2 |
| ridge chosen per fold | 100, 100, 100 | 100, 300, 300 | 100, 100, 100 | 300, 300, 300 |

**Spot checks of the aggregate** (per-shank and per-block sums in `out/real/*.npz`, seed 0).

- By shank: the gain is positive on all 11 RS58 shanks (A 0.9-3.3, B 1.3-9.8 nats/s) and on 13 of 14 SFA03 shanks
  for each arm (the exception, -0.1 and -0.0 nats/s, is one of the two shanks whose static position information is
  about zero).
  No single shank carries it.
- By time: dPI is negative in 10 of 72 ten-second running blocks on RS58 (both arms) and in 14 (A) and 13 (B) of
  174 on SFA03.
- Own-rate slope sign: the share of components (at least 200 soft spikes) whose unshrunk own-rate slope along the
  component's mean direction is negative is 0.63 on RS58 and 0.49 on SFA03, median correlation -0.02 and 0.00.
  mixing_information D4 reported 0.75 and 0.68 negative, median -0.11 and -0.08, on well-isolated components.

**Asserted checks, largest value over all 12 fits.** Precision matrices against the package's squared distance:
relative 3.9e-15 (limit 1e-6). Shift formula against the package density with a moved mean: 1.4e-12 (limit 1e-8).
Zero shift returns the static terms: 0 and 5.2e-14 (limit 1e-9). Static tracked-position term against
heldout_mark_information's stored value: equal for every spike after rounding to float32 (largest raw difference
6.3e-6).

## Two stops before any score, and the one rule change

1. **Check 1 failed on the first real fit** (relative 3.2e-5 against 1e-6). Cause: my precision matrix assumed
   exactly orthonormal component bases; the stored ones are orthonormal to about 1e-6 and the package uses
   `|r - QQ'r|^2 + sum (Q'r)^2 / lambda`. Code fixed to that quadratic form; no rule change. The simulation, which
   had already passed, was rerun with the corrected code (same verdicts) so every number comes from one code version.
2. **Check 4 failed** (3.2e-6 against 1e-6): the stored reference array is float32. Addendum item 1
   (`RULE_ADDENDUM.md`, sha256 `7ba6c892…8cb8`) replaces the absolute tolerance by exact equality at float32. This
   changed a pre-stated check after it was seen to fail; it was written before any real-data score and it tightens
   the comparison to what the stored type can support.

## Inferred (hypotheses about these two sessions)

- Within K=64 components, mark means move with position by an amount that raises held-out tracked-position
  information by 1.6-3.5% (own rate alone) and 4-8% (own rate plus four smooth position modes). The estimate is
  stable across the two seeds and all three folds.
- Most of arm B's gain does not come through the own-rate feature (B is 2.3-2.5 times A), and the own-rate slopes
  do not share D4's sign on this component set. The gain is therefore not well described as "amplitude falls where
  the component's rate is high"; it looks like component-specific drift of the mean across the track.
- Because responsibilities and covariances were frozen, the rule treats these as lower bounds for a full EM fit of
  the same model. That reading was not tested.

## What this does not show

- **No decode.** The same kind of score (tracked position against the model's own reference) has rewarded changes
  that did not carry over to held-out shanks or to the adopted scores.
- **K too small is not ruled out as the source.** A component that covers two units with different fields would
  also show a mean that moves with position. More components and moving means were not compared here.
- These sessions and folds were used for model selection before; the result is a go/no-go.
- The held-out running gain in the tracked-position term is 54-62% of the training-row gain on RS58 and 91-94% on
  SFA03 (training rows include immobility, so this is a rough comparison). The ridge sits at the low end of its
  grid (100 or 300; 0 was never chosen).

## Bearing from stage 2 (mark_position_interaction, same day, still running)

Stage 2 adds a learned mark-by-position term to the same K=64 fits with the ground rate pinned and decodes it under
the adopted scores. Its first model raises held-out mark log likelihood on all 11 RS58 fold-0 shanks (4.7-50 nats/s
per shank). Its decode result is the first direct evidence on whether tracked-position gains of this kind reach
the adopted scores, and it should be read before the confirmation below is designed.

## Next step under the rule

A decode-based confirmation of the shift model (arm B, with arm A as the nested comparison) on the adopted scores:
identity while running and rate-adjusted, the four counted judges, three K=64 seeds, own-refit transitions, content
and the wrong-trajectory test. The ground rate is unchanged by the shift, so the stage 2 decode route (judging_v2's
decode, refit and scoring code with one added per-spike term) applies as it stands. It needs its own pre-stated
rule and approval before any run. Stage 3 (position-dependent means inside the probe mixture's EM, as package code)
stays closed until that confirmation is read.
