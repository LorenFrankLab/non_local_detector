# i-ran-both-checks-on-breeze-gpus-0-1-8-9-at-most-4-jobs-44a7

Agent report recovered from the session transcript (agent `a44a7fe3a5c70a6dd`). 1 message(s), 2026-12-01 15:21 to 2026-12-01 15:21 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 15:21 UTC)**

## Summary

I ran both checks on breeze (GPUs 0, 1, 8, 9, at most 4 jobs at once, all in tmux sessions named `rescore2_*`, all finished). No library code was changed, nothing was pushed or posted, and other people's files were only read or copied. Every unmodified baseline reproduces its archived score to +0.0000 nats/s in both columns.

- **Check 1:** narrowing the shrinkage to duplicate groups does not help the full detector. It falls at every setting.
- **Check 2:** j16 does not show the RS58 pattern of Local up and full-detector down. It shows full-detector down and, on 4 of 5 folds, Local down too.
- **Extra controls:** I also rescored saved RS58 fits that had no joint EM. The full-detector drop is the same there. The Local gain shows up on the same folds as with EM, but smaller.

## Check 1: narrow duplicate counterfactual (RS58, 5 folds)

**How groups were defined.** I used the Bhattacharyya coefficient (BC) between the saved mixture's components, in whitened mark space. Those mixtures were fit on training spikes only, so the groups use training data only. My BC values match diag2's `f0_pairs.json` to 2e-15. I built two kinds of group at two thresholds (0.5 and 0.3):
- "cc": connected components of the graph of pairs with BC above the threshold. These chain into large groups.
- "pair": greedy disjoint pairs, highest BC first. This is the narrow version.

Counts per fold (multi-member groups / components in them, out of 704 / their share of mixture weight / largest group):

| Grouping | f0 | f1 | f2 | f3 | f4 |
|---|---|---|---|---|---|
| cc BC>0.5 | 30/136/0.54/12 | 28/130/0.53/14 | 28/125/0.55/12 | 33/134/0.56/15 | 32/142/0.58/15 |
| cc BC>0.3 | 53/295/0.77/32 | 44/286/0.74/21 | 55/308/0.79/37 | 52/308/0.76/38 | 52/295/0.77/33 |
| pair BC>0.5 | 53/106/0.46 | 53/106/0.45 | 48/96/0.50 | 59/118/0.52 | 57/114/0.51 |
| pair BC>0.3 | 117/234/0.72 | 105/210/0.67 | 122/244/0.74 | 110/220/0.69 | 118/236/0.72 |

So the groups are not a small slice: even BC>0.5 pairs carry about half of the mixture weight.

**The transform.** Within each group, each component's new rate is `λ'_k = s·λ_k + (1−s)·π̄_k·Λ_G`. Here `π̄_k` is the component's training-trajectory mean rate divided by the group's. That is the same as shrinking the within-group shares `π_k` linearly toward `π̄_k`. It is a fixed linear mix of rates whose weights sum to 1 for each component. As a result, Λ_G, the shank's summed rate (the silence term) and every component's training mean rate are unchanged at every position. I evaluated rates directly and did not refit coefficients:
- the non-local grid gets `log(exp(saved maps) @ Mᵀ)`;
- the Local path's `glm_rates` (which evaluates rates at the animal's actual position and at each spike's position) is wrapped to apply the same mix, keyed by a hash of each shank's coefficients and active only while the modified model is scored.

**Verification**, worst case over all folds and variants:

| Check | Max relative error |
|---|---|
| Λ_G on the grid | 1.1e-15 |
| Λ_G at held-out positions | 8.9e-16 |
| Shank summed rate | 6.7e-16 |
| Silence term vs saved value | 1.9e-7 |
| Component training mean rates | 1.8e-13 |
| Local-path rates vs new grid maps (log difference) | 4.4e-7 |

The wrapper was confirmed to fire in every modified run, and s=1 reproduces the baseline exactly.

**Paired change vs the unmodified fit** (nats/s, mean ± SE over 5 folds, then the number of folds that improved):

| Variant | Full detector | Folds up | Local | Folds up |
|---|---|---|---|---|
| cc 0.5, s=0.75 | −2.08 ± 0.51 | 0 | +4.20 ± 1.25 | 5 |
| cc 0.5, s=0.5 | −6.64 ± 0.90 | 0 | +3.92 ± 2.11 | 4 |
| cc 0.5, s=0.25 | −13.48 ± 1.21 | 0 | +0.18 ± 2.77 | 2 |
| cc 0.5, s=0 | −22.73 ± 1.47 | 0 | −7.02 ± 3.29 | 1 |
| cc 0.3, s=0.75 | −2.59 ± 0.72 | 1 | +7.27 ± 1.78 | 5 |
| cc 0.3, s=0.5 | −9.54 ± 1.35 | 0 | +6.75 ± 3.06 | 5 |
| cc 0.3, s=0.25 | −20.58 ± 1.96 | 0 | +0.21 ± 4.12 | 2 |
| cc 0.3, s=0 | −36.52 ± 2.65 | 0 | −12.93 ± 5.11 | 1 |
| pair 0.5, s=0.75 | −0.74 ± 0.31 | 1 | +2.40 ± 0.60 | 5 |
| pair 0.5, s=0.5 | −2.77 ± 0.56 | 0 | +2.38 ± 0.93 | 5 |
| pair 0.5, s=0.25 | −5.92 ± 0.82 | 0 | +0.61 ± 1.15 | 2 |
| pair 0.5, s=0 | −10.19 ± 1.09 | 0 | −2.80 ± 1.29 | 1 |
| pair 0.3, s=0.75 | −0.52 ± 0.35 | 1 | +3.98 ± 0.86 | 5 |
| pair 0.3, s=0.5 | −3.04 ± 0.64 | 0 | +4.15 ± 1.35 | 5 |
| pair 0.3, s=0.25 | −7.27 ± 0.92 | 0 | +1.65 ± 1.69 | 3 |
| pair 0.3, s=0 | −13.27 ± 1.21 | 0 | −3.41 ± 1.91 | 1 |

Per-fold values are in `summary.txt`. The only full-detector gains are on fold 4 at s=0.75 (+0.21, +0.35, +0.79). Fold 4 is also the fold where diag2 put most of the negative identity information in multi-member groups.

**Per-component identity information** (diag2's census definition, summed over the 5 folds). My baseline per-component values match diag2's `f*_comps.json` to 4e-14. At s=0.5:

| Grouping | Negative mass in treated components | Treated components' sum | Total census identity |
|---|---|---|---|
| cc 0.5 | −32.6 → −13.2 | 89 → 116 | 550 → 577 |
| cc 0.3 | −48.4 → −15.0 | 217 → 262 | 550 → 596 |
| pair 0.5 | −27.8 → −17.8 | 84 → 99 | 550 → 566 |

The cc 0.3 total of 596 is about what diag2 got from uniform shrinkage at a=0.8. At s=0 the totals fall below the baseline.

## Check 2: j16 zero-EM control

I used the saved fits in `/cumulus/edeno/lowocc/j16probe/runs/j16_f*_probe_64_nogeom_full_none_100_model.pkl` (all 5 logs say "EM: 0 full-data iterations"), loaded with `pr271/pkg/src`, which has not changed since before those fits. No refit was needed.

| Factor | Full detector | Folds up | Local | Folds up |
|---|---|---|---|---|
| 0.9 | −2.42 ± 0.59 | 0 | +0.28 ± 1.02 | 1 |
| 0.8 | −6.05 ± 1.09 | 0 | −1.06 ± 1.77 | 1 |
| 0.7 | −11.08 ± 1.57 | 0 | −4.15 ± 2.25 | 1 |

Only fold 2 gains Local (+4.3, +5.9, +4.6).

## Extra RS58 controls (not requested; cheap, existing saved models)

Running uniform shrinkage on the same saved-model types:

| Model | Factor 0.9: full | Factor 0.9: Local | Factor 0.7: full | Factor 0.7: Local |
|---|---|---|---|---|
| K=32 two-stage fit, no EM, 5 folds | −6.95 ± 0.56 (0/5 up) | +1.19 ± 1.54 (3/5 up) | −28.0 | −6.0 |
| K=64 EM mark mixtures frozen, maps refit once without EM, folds 0–1 | −7.6 / −10.8 | +3.5 / −4.6 | — | — |

For comparison, the earlier EM rescore gave Local per fold at 0.9 of +7.0, −0.4, +7.6, +1.9, +8.2. The Local gains fall on folds 0, 2 and 4 whether or not EM was used. Those are also the folds with the lowest baseline Local scores.

## My reading

**Confirmed:**
- Narrow duplicate shrinkage does not help the full detector. It drops monotonically as s falls, at every threshold and grouping, on at least 4 of 5 folds.
- It does reproduce the Local-up / full-down reversal even though Λ_G and the silence term are exactly unchanged. So the reversal comes from how a group's rate is split among siblings across position, not from summed rates.
- It costs less full-detector score per nat of Local gained than uniform shrinkage did: pair 0.3 at s=0.75 gives +4.0 Local for −0.5 full, against +4.9 / −6.7 for uniform 0.9. It is still negative.
- The full detector always prefers the unshrunk maps: on j16 (no EM), on RS58 K=32 without EM, and on RS58 maps refit without EM. That part looks like a property of the detector and metric.
- The Local gain is not generic. j16 loses Local on 4 of 5 folds.

**Suspicions, not verified:**
- On RS58 the Local gain depends on the fold and exists without EM. EM appears to add roughly 3.5–4 nats/s of Local gain at factor 0.9: frozen mixtures with refit maps vs EM maps on folds 0–1 gave +3.5 vs +7.0 and −4.6 vs −0.4. That is only two folds.
- j16 differs from RS58 in many ways besides EM: 4-channel tetrodes, no noise whitening, default knot spacing, and a non-local fraction while running of 0.17–0.44 against 0.71–0.79 on RS58. On its own it can't separate EM from dataset.
- I suspect the full-detector preference for sharp maps comes through the non-local states, which dominate RS58. I did not test that. Scoring each state's contribution separately would.

## Files (all under `/cumulus/edeno/lowocc/pr271/rescore2/`)
- `summary.txt`: all tables, including per-fold values; `aggregate.py` regenerates it
- `group_rescore.py`, `run_check1.sh` → `check1/`: per-fold JSON and logs, group lists (`f*_groups.json`), BC matrices (`f*_bc.npz`) and mixing matrices (`f*_M_*.npz`)
- `census_groups.py`, `run_census.sh` → `check1/f*_census.{json,log}`
- `j16_uniform_rescore.py`, `run_check2.sh` → `check2/`
- `uniform_rescore_rs58.py` (the verified tool, with the model path taken from a `STEM` variable and an added Local-vs-archive check), `run_check2b.sh` → `check2b_rs58_k32_em0/` and `check2c_rs58_k64_twostage_maps/`

The scripts reuse the setup code from `rs58-rate-rescore-hZXybZG3/verified/rescore.py` (RS58) and `detsel_j16probe.py` (j16) verbatim.
