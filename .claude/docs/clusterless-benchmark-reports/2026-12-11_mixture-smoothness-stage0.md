# Density-adaptive rate-map smoothness for the probe mixture: stage 0 screen (2026-12-11)

Interim report, stage 0 only. Plan: `.claude/docs/plans/mixture-smoothness-and-drift-covariance/PLAN.md` (study A).
The development pair, RS58 `rs58_06_r3` and SFA03 CA1 `sfa03_0904_08_r4_ca1`, was the only data touched. Fold 0,
mixture seed 0. Server folder: `/cumulus/edeno/lowocc/benchmark/priors/mixture_smoothness/` (`RULE.md` with two
addenda, `pkgA.diff`, `scripts/`, `runs/`, `out/`, `score_out/`). All numbers below are one fold and one seed.
Treat them as a screen, not a result.

## Answer

1. **Neither arm survives the frozen screen (RULE §7), so both are parked, not rejected.**
   - A1 (per-component REML ℓ) fails all three screen criteria.
   - A2 (position-varying ℓ(x), chosen on training data) fails (a) and (c).
   - No stage-1 arm is proposed for study A.
2. **The training data do not ask for shorter length scales.** In the frozen-mark inner CV, with mixtures fixed and
   only rate maps refitted:
   - every shorter constant ℓ and every A2 setting is worse than ℓ = 10 cm on both sessions;
   - ℓ = 15 cm is slightly better than 10 cm on both.
3. **Adapting smoothness does not touch the immobility deficit against the KDE.** Tracked-position identity while
   immobile, arm − A0 (nats/s):
   - A1 RS58 is +11.4 [−4.1, 28.7], against a reporting target of ≥ +156.5;
   - A1 SFA03 is −4.0 [−9.9, 2.0], against a target of ≥ +17.5;
   - A2 is worse on both sessions: RS58 −45.5, SFA03 −15.4.
4. **Hypothesis, from this screen only:** the mixture's immobility deficit is not a rate-map smoothing problem.
   - Fields narrowed under A2 and widened under A1, and identity did not follow either change in the hoped-for
     direction.
   - The near-duplicate "complementary" component pairs did not change.
   - Whatever the KDE captures at the wells while immobile lives in mark space, or in how marks and position combine,
     not in how smoothly each component's rate map is drawn.

## Checks (RULE §4–§5): all pass

| check | result |
|---|---|
| Parity gate: SFA03 seed-0 refit on the frozen snapshot vs stored fit, all 5 scores × 4 judges × 2 sessions | max \|diff\| 0.002 nats/s (gate 0.01). SFA03 info_vs_flat 412.140 vs stored 412.133 |
| pkgA with the new options unset vs snapshot (RS58, 3 EM iterations) | bitwise identical marginal LL, local LL, rate maps, coefficients, means |
| A2 penalty with ℓ(x) constant vs stationary penalty | max rel. err ≤ 4.2e-15 |
| A2 penalty PSD | min eigenvalue / max 0.020–0.054 |
| A2 REML finite | all 4 settings, both sessions |
| A1 per-map REML sum vs pooled at shared ℓ | rel. err ≤ 2.2e-16, coefficient diff 0 |
| A1 maps with no finite REML term | RS58 1 of 704 (map 401, soft counts 0) under the frozen-CV responsibilities; SFA03 0 of 879. In the A1 fits: 0 fallbacks (Addendum 1 rule never used) |

## Inner selection (frozen-mark CV, 4 contiguous training blocks)

Held-out block log likelihood minus ℓ = 10 cm, summed over the 4 blocks (nats/s). The selected A2 setting is the
best A2 row.

| candidate | RS58 | SFA03 |
|---|---|---|
| const ℓ 4 cm | −29.5 | −9.2 |
| const ℓ 6 cm | −14.2 | −5.2 |
| const ℓ 15 cm | +1.4 | +3.1 |
| A2 ℓ 2→10 cm | −32.8 | −8.4 |
| A2 ℓ 2→15 cm | −36.3 | −6.5 |
| A2 ℓ 4→10 cm | −31.6 (**selected**) | −5.3 |
| A2 ℓ 4→15 cm | −35.7 | −3.5 (**selected**) |
| A1 per-component REML | **+14.6** | −2.2 |

- Most of RS58's short-ℓ loss sits in one block: block 3 alone is −25k to −35k nats.
- A1's selected ℓ:
  - RS58: median 3.9 cm, 40% of components at the 2.52 cm grid minimum;
  - SFA03: median 4.2 cm, 21% at the minimum.

## Fits

| session | arm | fit s | EM iterations | info_vs_flat (nats/s) | catastrophic flag |
|---|---|---|---|---|---|
| RS58 | A0 (stored snapshot fit) | ~720 | 100 | 727.7 | no |
| RS58 | A1 | 2064 | 100 | 701.7 | no |
| RS58 | A2 ℓ 4→10 | 536 | 69 | 723.2 | no |
| SFA03 | A0 (parity refit) | 1009 | 100 | 412.1 | no |
| SFA03 | A1 | 2013 | 100 | 375.6 | **yes**: stream 3 max rate 49,489 Hz (A0 5,183 Hz) |
| SFA03 | A2 ℓ 4→15 | 872 | 100 | 411.4 | **yes**: stream 3 max rate 13,905 Hz |

The flag is the existing evaluate2 maximum-rate check. Both flagged maps were left as fitted and decoded; nothing
was clipped. Short ℓ on a low-count map lets the rate spike at a few bins. This is the likely route by which
A1/A2 lose information on SFA03.

A1 gained in the frozen-mark CV on RS58 (+14.6 nats/s) but lost information in the full fit (701.7 against 727.7).
This hypothesis is untested: once mark components re-adapt over 100 EM iterations, the mixture uses the extra
spatial freedom to move or split components instead of to sharpen fields.

## Screen scores (arm − K=64 seed mean, fold 0, RULE §7)

Judges, in order: probe_l10, kde6, cur_glm, cur_kde. Families as in judging v2: probe_l10 and cur_glm are M;
kde6 and cur_kde are K.

- Bold marks a value that breaks a screen criterion.
- Where a row shows + / 0 / −, that is the interval label.
- SS is the K=64 seed spread.
- One-seed arms borrow the base variance.

| session | score | A1 per judge (SS) | A2 per judge (SS) |
|---|---|---|---|
| RS58 | ID_still | −0.88, +0.54, −0.23, +0.91 (1.38, 2.90, 2.68, 3.08) | −0.32, −2.36, −3.32, −4.74 |
| RS58 | ID_run | +0.76, **−2.32**, +2.45, +2.40 (1.99, 1.53, 3.12, 3.06) | −0.69, −0.00, −0.81, −2.97 |
| RS58 | RA_all | 0 0 0 0 | 0 0 − − (cur_glm −4.41, cur_kde −6.73) |
| RS58 | supported s total | **−10.35**, −5.67, **−5.67**, **−8.42** (2.02, 5.65, 0.37, 3.63) | −0.86, −0.37, **−3.87**, **−5.50** |
| SFA03 | ID_still | **−1.55**, +1.04, +0.90, +1.09 (0.90, 1.50, 0.70, 0.44) | −1.98, −1.51, −0.13, −1.25 |
| SFA03 | ID_run | +2.40, +5.58, +4.06, +2.92 (0 0 + 0) | −1.33, +3.02, −1.25, −1.51 |
| SFA03 | RA_all | 0 + + + | 0 0 0 0 |
| SFA03 | supported s total | **−14.99, −9.53, −9.38, −12.48** (2.32, 1.99, 3.89, 1.97): "worse" | **−4.54**, −2.11, −0.78, **−3.86** |

| screen criterion | A1 | A2 |
|---|---|---|
| (a) ID_still > 0 under every judge on ≥ 1 session, ≥ −SS on the other | fail (RS58 probe −0.88, cur_glm −0.23; SFA03 probe −1.55) | fail (negative under every judge on both) |
| (b) ID_run ≥ −SS under every judge, both sessions | fail (RS58 kde6 −2.32 vs SS 1.53) | pass |
| (c) total supported s ≥ −seed spread, every judge, both sessions | fail (RS58 3 judges, SFA03 all 4) | fail (RS58 cur_glm, cur_kde; SFA03 probe, cur_kde) |

**Caveat on (c), shared with study B.** RS58 cur_glm's seed spread is 0.37 s on about 146 s, so any refit that moves
content by more than 0.3% fails there. For A1 this does not matter: SFA03 is −9 to −15 s under every judge. A1
loses supported non-local content beyond any reasonable reference, mostly near content (SFA03 near-running −4 to −8 s,
remote −2 to −7 s).

Under A1, the seed-0-vs-seed-0 comparisons (arm − A0 alone) tell the same story. RS58 ID_still is not distinguishable
under any judge; SFA03 total supported seconds is −7.6 to −16.5 s.

## Mark-structure diagnostics (CPU; plan "before any GPU decode")

**Field width.** Median half-maximum equivalent diameter per component, in cm. Occupancy tertiles are taken over the
component's peak bin. "Wells" means peaks within the reward-well neighbourhood (scorebreak `wells()`).

| fit | all | low-occupancy tertile (n) | high-occupancy tertile (n) | wells (n) |
|---|---|---|---|---|
| RS58 A0 | 5.81 | 4.75 (461) | 6.71 (110) | 5.81 (31) |
| RS58 A1 | 7.50 | 6.71 (351) | 8.88 (175) | 4.75 (34) |
| RS58 A2 | 4.75 | 3.36 (472) | 5.81 (113) | 4.75 (31) |
| SFA03 A0 | 4.73 | 4.73 (468) | 6.69 (186) | 5.79 (81) |
| SFA03 A1 | 7.48 | 6.69 (336) | 8.85 (255) | 5.79 (115) |
| SFA03 A2 | 4.73 | 4.73 (435) | 5.79 (189) | 4.73 (77) |

- Under A0, most component peaks already sit in the lowest-occupancy tertile (RS58 461 of 704, SFA03 468 of 879).
  The fields there are not wider than at dense positions; they are narrower.
- A1 widens most fields (interquartile range up to 14–19 cm) while narrowing some at wells.
- A2 narrows fields everywhere by about one bin.
- Neither arm produces the intended pattern of sharp fields at wells and smooth fields in sparse areas, at the
  component level.

**Near-duplicate complementary pairs.** These are pairs with Bhattacharyya mark overlap above a threshold and
negative rate-map correlation (findings doc, "The 273 net-negative components").

| fit | BC > 0.5 | BC > 0.3 |
|---|---|---|
| RS58 A0 / A1 / A2 | 4 / 4 / 4 | 51 / 50 / 45 |
| SFA03 A0 / A1 / A2 | 48 / 55 / 47 | 191 / 210 / 190 |

Unchanged. These pairs are a mark-space split, not a smoothing artifact.

**Per-spike identity at the tracked position, arm − A0.** First 120 s of fold 0, nats/s, block-bootstrap 95%
interval.

| session | arm | running | immobile | immobile target (½ KDE advantage) |
|---|---|---|---|---|
| RS58 | A1 | +2.6 [−8.0, 6.8] | +11.4 [−4.1, 28.7] | ≥ 156.5 |
| RS58 | A2 | −31.9 [−41.1, −22.8] | −45.5 [−60.2, −29.3] | ≥ 156.5 |
| SFA03 | A1 | −7.3 [−26.0, 10.7] | −4.0 [−9.9, 2.0] | ≥ 17.5 |
| SFA03 | A2 | −24.3 [−34.3, −15.0] | −15.4 [−19.2, −11.8] | ≥ 17.5 |

- Split by occupancy tertile of the tracked position, nearly all immobile seconds are in the top tertile: RS58 83.9
  of 84.7 s, SFA03 69.8 of 70.9 s.
- Nearly all the change also sits there. For example, A2 SFA03 immobile is −14.9 of its −15.4 in the top tertile.
- The window has almost no low-occupancy seconds, so the low-occupancy part of the hypothesis cannot be judged from
  it.

## Deviations from the plan and the frozen rule

- **Addendum 1** (before any fit): a map with no finite REML term keeps ℓ = 10 cm. Never triggered in the fits.
- **Addendum 2** (13:31 PST, before the A2 selection or any decode was read): the pooled-REML reference candidate
  was dropped from the frozen-mark CV.
  - It ran > 20 min per block on the host CPU with the GPU idle, which would have used about 4 of the 6 stage-0
    GPU-h.
  - It was a reported reference, not used to choose; the selection is unchanged.
  - It finished only for RS58 block 0, where the package refused it (no finite candidate).
  - The aborted runs are logged in `out/aborted/`.
  - They cost 0.75 GPU-h of the ledger (2,713 s held while CPU-bound).
- **Mark diagnostics were run on the A1 and A2 fits, not on cheaper refits before decoding.** The fits and decodes
  ran in parallel to keep stage 0 inside one afternoon. The diagnostics need no GPU, and none of their numbers
  feeds the screen.

## Stage-1 proposal

**None.** Both arms are parked under the frozen rule. The optional A3 (length driven by each component's own soft
counts) is gated on A1 and A2 disagreeing, and they agree: both fail.

If the user wants to override, re-estimated costs from measured stage-0 times are below. Per arm, the full protocol
is folds 0/2/4 × 3 seeds × 2 sessions = 18 fits, 17 of them new. Baseline K=64 fits at folds 0/2/4, seeds 0/1/2
are stored for both sessions and reused.

| arm | measured GPU-claimed s per fit (RS58 / SFA03) | stage-1 GPU-h |
|---|---|---|
| A1 | 2,122 / 2,160 | ≈ 10.1 |
| A2 | 600 / 1,027 | ≈ 3.8, plus frozen-mark CV at folds 2/4 (709 / 1,030 s each) ≈ 1.0 |

- The plan's estimate of 320–550 s per K=64 fit was low: the measured A0 refit took 720–1,225 s on this loaded host.
- Folds 2/4 have different training lengths, so expect ±30% on these numbers.

## GPU and compute

- Study A used 3.38 GPU-h of the shared 6 GPU-h stage-0 budget; study B used none. This is the sum of
  `learned/GPU_LEDGER.tsv` rows with track "A" and covers:
  - CV smoke tests: 0.06 h;
  - parity refit: 0.34 h;
  - pkgA reproduction: 0.11 h;
  - aborted pooled-REML CVs: 0.75 h;
  - final CVs: 0.48 h;
  - A1/A2 fits: 1.64 h.
- All locks released; no tmux runner of this study is left.
- CPU decodes and diagnostics ran at `nice -n 19 ionice -c3` on idle breeze cores.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/priors/mixture_smoothness/`)

- `RULE.md`, `RULE.sha256`:
  - frozen 12:46:57 PST, sha 33d7ebe4…;
  - Addendum 1, c408bc1a…;
  - Addendum 2, af47fe01b206ad4c228862e19ed84c20f5a1a5ae2392929652c9c7a85ef33f96.
- `pkgA/`, `pkgA.diff`: study-only A1/A2 penalties.
- `out/cv_rs58.json`, `out/cv_sfa03.json`: frozen-mark CV. `out/aborted/` holds the logs with the pooled-REML candidate.
- `runs/<session>/thr60_pca16_{a1,a2}_s0_f0.*`: arm fits. `runs/sfa03_0904_08_r4_ca1/thr60_pca16_snap_s0_f0.*`: parity refit.
- `score_out/parity.json`, `score_out/stage0.{json,md}`: judged scores.
- `out/diag/fields_*.json`, `out/diag/id_*.json`: mark-structure diagnostics.
- `scripts/`: `cv_rate_prior.py`, `diag_fields.py`, `idcomp.py`, `after_fit.sh`, `run1.sh`, `make_score.py`
  (builds `score/ascore.py` and the patched v2lib).
