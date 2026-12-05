# Sorted-spikes GLM extrapolation: rate cap versus regularization

Subagent report section, copied 2026-12-05 from `priors/sorted_reference/PHASE_B2.md` on the server. Text is the agent's own.

---

## 2026-12-05 follow-up: the sorted-spikes GLM rate blow-up, training-range cap vs regularization

**Answer: the cap (PR #310 rule) is right and sufficient for the sorted GLM, and regularization is not a substitute.**
- **The cap:** it clears every fold-4 flag (6 of 6 fits pass) at no cost anywhere else:
  - Local in well-visited bins is identical to the default fit;
  - own-flat information rises 1–2 nats/s;
  - the fixed-target score changes by +0.16 [−0.11, +0.43] and −0.31 [−0.91, +0.17] nats/s.
- **Prior SD 0.5** (a quarter of the default) is the only regularization setting that removes the overshoot. It costs own-flat information (−7 to −14%), identity while running (−3 to −4 nats/s) and the fixed-target score (−0.9 and −1.7).
- **Prior SD 1.0 and smoothness 20 cm** clear the flag on this recording but leave overshoots of 2.8–3.9 nats above the cap. They reduce the failure rather than remove it.
- **REML** makes it worse: it selects a looser prior, flags fold 4 more deeply, and fails outright on one fit.

The sorted GLM behaves like the mixtures: the cap clears flagged fits at no cost, and blanket shrinkage lowers information. Nothing here argues against the stacked cap PR.

The test case is the RS58 sorted fits only (both sorted variants, folds 0/2/4), with no hybrid work.
- **Compute:** 30 refits through my own queue (at most 2 GPUs), with CPU scoring at nice 19 on 4 cores.
- **Interruption:** a VPN outage of about 1 h interrupted my access but not the jobs.

### 1. Mechanism (default fits: eigenmode basis, ℓ = 10 cm, prior SD 2 nats; `b2/mechanism.json`, `b2/fold4_diag.json`)

**The prior in effect** (recorded per fit in `sr_fit_info`):
- log_rate_prior_std 2.0 (the ridge, toward each map's baseline);
- log_rate_smoothness_length 10 cm;
- log_rate_smoothness_std = 2.0 (the default ties it to the ridge SD);
- emission knot spacing 7.07 cm, which sets 238 eigenmode columns on 548 interior bins.
- On the eigenmode basis the penalty is diagonal: 0 for the constant mode, at most 1.20 for the roughest. Every mode therefore keeps a prior SD of at least 0.91 nats.
- The fit's 12,517 position cells include 11,513 with exposure. Of the 548 interior bins, 57 have zero training exposure on fold 4; 31 of these are visited in fold 4, for 9.6 s in total.

**What happens.** Every worst unit fails at the same corner of the arena. Unit 241 (`sorted_matched` thr60, mean 53 Hz) along the path from the nearest well-visited bin:

| distance | training exposure | training spikes | fitted log rate (over the unit's mean) |
|---|---|---|---|
| 0 cm | 3.96 s | 225 | 3.70 (−0.2) |
| 3.0 cm | 0.128 s | 7 | 5.49 (+1.6) |
| 4.2 cm | 0 | 0 | 9.66 (+5.8) |
| 6.7 cm | 0 | 0 | 12.29 (+8.4; 2.2×10⁵ Hz), where the animal sits 0.72 s in fold 4 |

- Units 232, 156, 112 and 154 have the same profile at the same two bins (+7.6 to +8.4 nats); unit 87 reaches +6.5.
- No bin above 1 kHz holds a single training spike or any training exposure.
- On bins with ≥ 1 s exposure the same units never exceed 119–155 Hz, and on bins with any exposure 264–840 Hz.

**Diagnosis: a steep field edge extrapolated across unvisited bins, which the basis covers but no data constrain.**
- It is not a few spikes in a cell with milliseconds of exposure: the blow-up bins have no spikes and no exposure.
- The eigenmodes span the whole interior, unvisited bins included, so the fit assigns rates there with nothing but the prior to hold them.

**Why the 10 cm prior did not stop it.**
- The smoothness term penalizes roughness, not a rising slope. Continuing a steep edge outward is cheap under it.
- The ridge, SD 2 nats per map, is the only pull back toward baseline, and with no data on those bins +8 nats is still affordable. That extra slope over 2 bins (about 6 cm) costs little when the data next to it ask for +1.8 nats over 3 cm.
- The REML selection confirms the direction. Fitted to these data it chooses a looser prior: ℓ = 11.5–12.2 cm with smoothness SD 3.0–3.8 nats. The overshoot then grows to 8.8–9.7 nats and the fold-4 Local collapses further (−1,223 and −2,398 nats/s).

### 2. Fixes compared

**Implementation** (`b2/evaluate_sr.py` via `make_evaluate_sr.py`; `b2/sr_cap.py`).
- **The cap is PR #310's rule.** Per unit, it is the largest fitted log rate over the fit's own position cells with positive training exposure (`training_log_rate_caps`), computed from the fit's `PreparedRateMapBasis` (rebuilt from the exact `fit_rate_maps` inputs).
- **Where it is applied:**
  - the bin-centre place fields and their sum are clamped;
  - the Local rates are clamped through an exact correction of the package's Local column.
- **Checked** on fold 4 (`b2/check_cap_f4.log`): where the cap binds, the capped Local equals the direct Poisson evaluation with min(λ, cap) to 2e-5. No place field exceeds its cap.
- **Post hoc:** the capped runs refit the default prior, and their coefficients are identical to the original fits (max |difference| 0.0). The cap is therefore applied post hoc to the existing fits, and fix (c), "current fits plus the cap", is the same runs as (a).
- **Regularization:** refits with log_rate_prior_std 1.0 and 0.5 (half and a quarter of the default 2.0; the smoothness SD follows it by default), log_rate_smoothness_length 20 cm, and `"reml"`. REML selection was run on the same eigenmode basis by passing `rate_map_basis="eigenmodes"` to `_select_log_rate_prior`.

**Results** (folds 0 / 2 / 4).
- Local in bins with ≥ 1 s of training occupancy is the part where nothing was wrong.
- The fixed-target score uses the probe judge; the mean over folds is in brackets.
- REML `sorted_matched` fold 0 failed: "REML found no smoothness prior with a finite restricted likelihood".

`sorted_matched` (thr60):

| fix | flagged | own-flat info | Local | Local, bins ≥ 1 s occupancy | Local, bins < 1 s, fold 4 | 95% coverage running | running error (cm) | fixed-target full | overshoot over cap, fold 4 (nats) |
|---|---|---|---|---|---|---|---|---|---|
| default prior (ℓ 10, SD 2) | 1 | 243 / 306 / 294 | 134 / 212 / **−193** | 101 / 201 / 193 | −387 | 0.769 | 6.96 | 94.7 / 89.2 / 84.7 (89.5) | 7.1 |
| **cap on default (= a = c)** | **0** | 244 / 308 / 295 | 134 / 223 / 223 | **101 / 201 / 193** | +29 | 0.774 | 6.87 | 95.3 / 89.0 / 84.7 (89.7) | 0 (clamped) |
| prior SD 1.0 | 0 | 236 / 298 / 284 | 143 / 243 / 221 | 111 / 197 / 190 | +31 | 0.786 | 6.60 | 97.2 / 89.3 / 85.1 (90.5) | 3.0 |
| prior SD 0.5 | 0 | 213 / 266 / 252 | 139 / 230 / 216 | 111 / 182 / 176 | +40 | 0.802 | 6.67 | 97.7 / 86.3 / 81.8 (88.6) | 0.6 |
| smoothness 20 cm | 0 | 241 / 304 / 291 | 141 / 231 / 202 | 108 / 199 / 193 | +9 | 0.774 | 6.68 | 96.5 / 89.2 / 84.9 (90.2) | 3.9 |
| REML (ℓ 12.2 cm, smoothness SD 3.8 on fold 4) | 1 + 1 failed | – / 305 / 293 | – / 168 / **−2398** | – / 201 / 193 | −2590 | 0.753 | 7.49 | – / 89.0 / 84.6 | 9.7 |

`sorted_all`:

| fix | flagged | own-flat info | Local | Local, bins ≥ 1 s occupancy | Local, bins < 1 s, fold 4 | 95% coverage running | running error (cm) | fixed-target full | overshoot over cap, fold 4 (nats) |
|---|---|---|---|---|---|---|---|---|---|
| default prior | 1 | 372 / 482 / 442 | 198 / 310 / **−142** | 148 / 307 / 285 | −427 | 0.718 | 6.15 | 113.0 / 97.8 / 87.5 (99.4) | 6.8 |
| **cap on default** | **0** | 374 / 484 / 444 | 199 / 327 / 318 | **148 / 307 / 285** | +34 | 0.722 | 6.10 | 112.2 / 97.5 / 87.6 (99.1) | 0 (clamped) |
| prior SD 1.0 | 0 | 370 / 475 / 436 | 215 / 367 / 327 | 164 / 301 / 282 | +45 | 0.733 | 5.96 | 113.9 / 98.3 / 89.3 (100.5) | 2.8 |
| prior SD 0.5 | 0 | 346 / 436 / 400 | 214 / 354 / 325 | 168 / 283 / 266 | +59 | 0.748 | 6.05 | 111.0 / 94.0 / 88.1 (97.7) | 0.5 |
| smoothness 20 cm | 0 | 374 / 481 / 441 | 210 / 339 / 299 | 159 / 304 / 284 | +15 | 0.726 | 6.00 | 114.0 / 98.0 / 88.8 (100.3) | 3.7 |
| REML (ℓ 11.5 cm, smoothness SD 3.0 on fold 4) | 1 | 371 / 480 / 441 | 194 / 270 / **−1223** | 144 / 307 / 284 | −1506 | 0.715 | 6.25 | 112.4 / 97.1 / 87.0 (98.8) | 8.8 |

**Paired fixed-target differences, fix minus default** (same folds, rows matched, 10 s block bootstrap pooled over folds; `b2/ft_paired_reg.json`), `sorted_matched` / `sorted_all`:

| fix | full | identity while running | count |
|---|---|---|---|
| cap | +0.16 [−0.11, +0.43] / −0.31 [−0.91, +0.17] | +0.21 / +0.30 (n.s.) | −0.11 / −0.37 |
| prior SD 1.0 | +1.00 [+0.04, +1.96] / +1.10 [+0.30, +1.83] | −0.54 / +0.68 (n.s.) | +1.13 / +0.89 |
| prior SD 0.5 | −0.92 [−3.15, +1.50] / −1.74 [−3.29, −0.29] | **−3.76 [−5.80, −1.83] / −2.99 [−4.99, −0.88]** | +1.24 / +0.90 |
| smoothness 20 cm | +0.66 [−0.08, +1.52] / +0.86 [+0.29, +1.46] | −0.84 [−1.43, −0.28] / +0.39 | +0.92 / +0.69 |
| REML | −0.15 / −0.56 [−0.92, −0.27] | +0.22 / −0.39 | −0.46 / −0.28 |

### 3. Reading and recommendation

- **The cap acts exactly where the failure is and nowhere else.**
  - Local in well-visited bins is unchanged to the nat.
  - In the bins under 1 s of training occupancy, fold-4 Local goes from −387 / −427 to +29 / +34 nats/s.
  - Own-flat information rises by 1–2 nats/s on every fold, and coverage and running error are unchanged.
  - The fixed-target score does not move (paired, both intervals include 0).
- **Regularization can remove the failure only by shrinking every map.** Only prior SD 0.5 brings the overshoot under 1 nat (0.5–0.6), and it costs:
  - own-flat information: −26 to −46 nats/s, i.e. −7 to −14%;
  - Local in well-visited bins on folds 2 and 4: −17 to −24 nats/s;
  - identity while running: −3 to −4 nats/s;
  - fixed-target score: −0.9 and −1.7 nats/s.
- **The milder settings reduce the failure without removing it.** Prior SD 1.0 and 20 cm clear the flag here but leave 2.8–3.9 nats of overshoot. A recording with more time in unvisited corners could still be flagged.
  - Their small side effects are mixed: fixed-target +0.7 to +1.1 nats/s, mostly the count part; identity running −0.8 to +0.7. Own-flat information is −7 to −10 nats/s for SD 1.0 and about −1 to −3 for 20 cm.
  - These do not justify changing the default prior. Combining one of them with the cap was not tested.
- **REML is unsuitable here.** On these data it selects a looser prior than the default (smoothness SD 3.0–3.8 nats, ℓ 11.5–12.2 cm), which makes the extrapolation worse. It also failed on 1 of 6 fits.
- **Recommendation:**
  - Keep the default prior and add the cap to the sorted-spikes GLM, as #310 does for the mixtures (the stacked PR in progress).
  - The test worth carrying into that PR is the one above: where the cap binds, Local equals the direct capped Poisson evaluation, and Local in exposed bins is unchanged.
  - If a prior change is ever wanted for other reasons, 20 cm is the cheapest, but it does not replace the cap.

**Files (`b2/`):**
- `runs_reg/rs58_06_r3/` (30 runs; per-run `sr_fit_info` records the prior in effect, the caps and the overshoot)
- `sr_cap.py`, `check_cap.py` + `check_cap_f4.log`
- `mechanism.py` → `mechanism.json`
- `occ_local.py` → `occ_local.json`
- `ft_paired_reg.py` → `ft_paired_reg.json`
- `reg_summarize.py`, `lines_reg.txt`, `queue_reg.txt`, `run_ft_reg.sh`, `ft_reg.log`, `ft_reg.logs/`
