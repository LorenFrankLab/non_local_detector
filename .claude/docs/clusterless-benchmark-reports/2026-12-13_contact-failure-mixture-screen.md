# Contact-failure mixture screen (RS58 + SFA03, fold 0)

2026-12-13. CPU only on breeze. Working folder `/cumulus/edeno/lowocc/benchmark/priors/contact_failure_mixture/`.

## Answer

**The primary arm `ci_e01_k4` (eps 0.01, kappa 4) passes the frozen rule on fold 0, on both sessions and both counted judges.**

- Dead contact k = 1 (ID_run):
  - The arm removes 81–82% of the default's loss on RS58 and 68% on SFA03.
  - That is 77–88% of what the known-contact oracle recovers.
- Clean cost is at most +0.6 nats/s on the counted judges. Every point estimate is >= 0, so the arm is no worse on clean data.
- Harm conditions:
  - drift 10 µm improves under the arm.
  - line 70 µV does not change.
  - transient 2 on SFA03 costs 0.3–0.4 nats/s, far inside the 2 nats/s margin.
- Content: 8–11 lost events per session, against 60–62 from seed churn. Their judged evidence is >= 0 in every cell.
- The secondary component-dependent arm `cd_e01_k4` also meets every criterion, and recovers more (79–93% of the loss). It is descriptive only. Under the rule it is a candidate that needs its own frozen confirmation.

**Folds 2/4 were not started.**
- The rule allows folds 2/4 only if the measured cost fits the 60 core-hour budget.
- Fold 0 used 44.7 reserved core-hours.
- The cheapest rule-complete folds 2/4 run would cost about 17.7 core-hours. That gives about 62.4 in total, over 60.
- The full-condition version would cost about 39.5 core-hours, about 84 in total.
- Folds 2/4 are pending. They need a budget increase from the user, and breeze is rebooting at 15:00 PST.

GPU-h used: 0.

**Update 2026-12-14 (follow-ups, sections at the end).**
- Folds 2/4 under the unchanged RULE.md: **PASS**.
- Confirmation on RS64, Jacob, BraveLu and RN2 under the new frozen CONFIRM_RULE.md: **FAIL**. Only 2 of 4 sessions pass (Jacob and BraveLu).

## Design (frozen in RULE.md before any score)

Per electrode e, component k, mark m (raw pca16):

    f_k(m) = (1 - eps) N(m; mu_k, Sigma_k) + (eps / C_e) sum_{c in cand_e} p_c(m | k)
    q_eps(m) = (1 - eps) q(m) + (eps / C_e) sum_c q_c(m)

**Kept and removed subspaces.**
- Contact c's own noise in the whitened marks splits the space in two.
- The kept subspace has eigenvalue <= 0.01. This is exactly the oracle's tau projection.
- The rest is the removed subspace.

**Primary arm "ci".**
- Within the kept subspace: component k's exact marginal.
- Within the removed subspace: one component-independent "no signal on c" Gaussian.
  - Its mean is the training marks with contact c's part removed.
  - Its covariance is their spread plus kappa × c's noise block.
- Inside branch c, the position evidence therefore equals the oracle's for contact c.

**Secondary arm "cd".**
- A full-space Gaussian per component: "unit k with c replaced by noise".
- Its moments are weighted by responsibilities and shrunk with 20 pseudo-spikes.

**Mark reference.**
- q_eps replaces the mark reference everywhere the package reads it.
- That covers the Local and non-local per-spike background β·q(m), and No-Spike's no_spike_rate·q(m).
- Rates are untouched, so expected counts are unchanged.

**Candidate contacts.**
- A contact is a candidate if a component with weight >= 0.25/K has a mean amplitude footprint >= 3 noise SDs on it.
- The rule is position-free and uses training data only.
- It gives 7–19 candidates per shank.
- The dead contact was a candidate in 33/33 (RS58) and 36/36 (SFA03) dead_noise_1 electrode-runs.
- For k = 2, both dead contacts were candidates in 45/66 and 50/72 of electrode-runs.

**Pre-stated values.**
- eps = 0.01: a one-contact branch wins once the default is worse by log((1−eps)·C/eps) ≈ 6.9 nats at C ≈ 10. That is about a 3.7 SD contradiction. The component-switch study measured about 4 SD.
- kappa = 4: the geometric middle of flat (0), dead-with-noise (1) and 4× noise (16).
- Grid: eps 0.001 and 0.05; kappa 1 and 16.

**Harness.**
- Track S: stored K=64 pca16 `probe_l10` fits, seeds 0/1/2, fold 0, alt_AB and alt_BA.
- Stress seed 0. Track S removal-only re-detection.
- The default decodes are Track S's stored decodes, linked. New default and oracle decodes were run only for noisy4_1 and dead_flat_1.

## Gates (all pass, all run before the freeze)

| gate | result |
|---|---|
| G-norm: branch densities vs scipy MVN | max 2.3e-11 nats; Jacobian and logsumexp checks pass |
| G-eps0: patched = unpatched, 10 s, all states | 0.0 (bit for bit) |
| eps = 0 full clean decode vs Track S stored (seed 0, both sessions/splits) | max 9.4e-7 (state ≤ 7.2e-7); tolerance 1e-3 / 1e-4 |
| G-decomp eps 0.01: numpy per-spike terms vs package, 10 s clean | 1.6e-4 (RS58), 5.2e-5 (SFA03) nats/row; No-Spike 1.0e-4, 5.8e-5 |
| mech.py: numpy l0 reproduces the package term per spike | ≤ 2.5e-5 nats |

## Results: rule criteria (nats/s, mean over 3 seeds [95%])

Gain = (arm stressed − arm clean) − (default stressed − default clean). Default loss = −(default stressed − clean).

### (a) Dead contact k = 1, ID_run

| session | judge | default loss | ci gain [95%] | cut | ci RA_all gain [95%] | oracle gain | ci / oracle | cd gain [95%] | cd cut |
|---|---|---|---|---|---|---|---|---|---|
| RS58 | probe_l10 | 242.2 | +197.1 [+145.2, +249.6] | 81.4% | +119.4 [+102.9, +138.0] | +225.3 | 87.5% | +219.1 [+160.4, +277.1] | 90.5% |
| RS58 | kde6 | 351.0 | +288.0 [+213.5, +364.7] | 82.0% | +182.3 [+154.9, +211.9] | +345.3 | 83.4% | +327.8 [+243.2, +415.6] | 93.4% |
| SFA03 | probe_l10 | 60.8 | +41.4 [+29.1, +54.6] | 68.1% | +23.2 [+14.5, +32.2] | +48.2 | 85.9% | +49.0 [+34.8, +63.3] | 80.5% |
| SFA03 | kde6 | 71.1 | +48.0 [+31.1, +66.3] | 67.5% | +26.3 [+15.9, +36.6] | +62.1 | 77.3% | +56.2 [+36.6, +78.6] | 79.1% |

The rule needs a cut of at least 50% with the interval above 0, and an RA_all gain of at least 0. Every cell passes.

### (b) Clean cost (arm clean − default clean)

| session | judge | ID_run ci | RA_all ci | ID_run cd | RA_all cd | seed spread ID_run / RA_all |
|---|---|---|---|---|---|---|
| RS58 | probe_l10 | +0.5 [+0.3, +0.8] | +0.3 [+0.2, +0.4] | +0.4 [+0.1, +0.6] | +0.3 [+0.2, +0.4] | 1.99 / 0.53 |
| RS58 | kde6 | +0.6 [+0.3, +0.9] | +0.4 [+0.2, +0.5] | +0.5 [+0.2, +0.8] | +0.4 [+0.2, +0.5] | 1.53 / 2.07 |
| SFA03 | probe_l10 | +0.0 [−0.5, +0.4] | +0.2 [−0.1, +0.3] | −0.0 [−0.4, +0.2] | +0.0 [−0.1, +0.1] | 2.14 / 1.55 |
| SFA03 | kde6 | +0.5 [+0.1, +1.0] | +0.3 [+0.1, +0.4] | +0.4 [+0.1, +0.8] | +0.2 [+0.0, +0.4] | 4.34 / 1.90 |

- The clean cost is slightly positive almost everywhere. On clean data the arm scores the same or a little better.
- The curated judges agree. For ci, ID_run is +0.3 to +0.9 and ID_imm is +0.1 to +0.4 on both sessions.

### (d) Harm conditions (gain; margin = −max(2, 0.10 × default loss))

| session | judge | drift_10 ID_run | drift_10 RA_all | line_70 ID_run | line_70 RA_all | transient_2 ID_run | transient_2 RA_all |
|---|---|---|---|---|---|---|---|
| RS58 | probe_l10 | +7.4 [+4.3, +10.4] | +4.6 [+3.5, +5.8] | +0.1 [−0.2, +0.3] | +0.1 [−0.1, +0.2] | +0.2 [−0.1, +0.5] | +0.2 [+0.0, +0.4] |
| RS58 | kde6 | +10.3 [+6.3, +14.5] | +6.9 [+5.4, +8.4] | +0.2 [+0.0, +0.4] | +0.1 [−0.1, +0.2] | +0.4 [−0.0, +0.8] | +0.4 [+0.2, +0.7] |
| SFA03 | probe_l10 | +4.8 [+3.2, +6.6] | +3.1 [+2.3, +3.9] | +1.1 [+0.2, +2.1] | +0.6 [−0.1, +1.3] | −0.3 [−0.7, +0.1] | −0.2 [−0.4, +0.1] |
| SFA03 | kde6 | +6.4 [+4.6, +8.5] | +4.0 [+3.1, +5.0] | +1.3 [+0.3, +2.5] | +0.7 [+0.1, +1.3] | −0.4 [−0.8, −0.0] | −0.2 [−0.3, +0.0] |

- drift_10: the arm recovers 6–15% of the default's drift loss. Drift partly looks like a contact failure to the model. On SFA03 shank 0, 23% of spikes have failure share > 0.5 under drift.
- cd harm: SFA03 line_70 is −0.5 to −0.9, inside the −2 margin. Everything else is within ±0.2 or positive.

### (c) Content (clean; lost events and their judged evidence E)

| session | judge | ci lost (≥2-judge) | ci E all [95%] | ci remote lost | ci E remote | cd lost | cd E all | churn lost / E |
|---|---|---|---|---|---|---|---|---|
| RS58 | probe_l10 | 11.0 (4.7) | +0.8 [−0.5, +2.2] | 2.3 | +0.6 [−0.2, +2.0] | 5.7 | +0.9 [+0.2, +1.7] | 60.3 / +55.1 |
| RS58 | kde6 | | +1.9 [−0.1, +4.8] | | +1.7 [+0.1, +4.2] | | +1.0 [+0.2, +2.2] | / +34.1 |
| RS58 | cur_glm | | +3.1 [+0.9, +5.7] | | +1.6 [+0.3, +3.4] | | +2.3 [+1.0, +3.8] | / +119.1 |
| SFA03 | probe_l10 | 8.0 (3.0) | +0.1 [−0.8, +0.9] | 2.7 | +0.1 [−0.2, +0.7] | 5.3 | +0.3 [−0.1, +1.0] | 62.3 / +38.2 |
| SFA03 | kde6 | | +0.0 [−0.7, +0.8] | | +0.3 [−0.1, +0.9] | | +0.6 [−0.0, +1.5] | / +29.4 |
| SFA03 | cur_glm | | +0.5 [−0.3, +1.3] | | +0.4 [−0.0, +0.9] | | +0.3 [−0.7, +1.3] | / +55.6 |

- Near lost events for ci: 8.7 (RS58) and 5.3 (SFA03).
- The lost events carry little evidence, and the remote ones none against. No cell is below 0.

## Reported, not in the rule: other failure kinds (ID_run gain, mean [95%])

| session | judge | default loss | dead_noise_2 ci / cd / oracle | noisy4_1 ci / cd / oracle | dead_flat_1 ci / cd / oracle |
|---|---|---|---|---|---|
| RS58 | probe_l10 | 246 / 301 / 240 | +192.8 / +217.9 / +216.6 | +43.1 / +39.2 / +300.3 | +182.3 / +206.2 / +222.6 |
| RS58 | kde6 | 336 / 465 / 343 | +263.8 / +307.2 / +325.2 | +79.4 / +70.0 / +466.2 | +272.5 / +317.8 / +337.4 |
| SFA03 | probe_l10 | 61 / 127 / 60 | +41.2 / +48.7 / +48.0 | +26.6 / +23.4 / +124.7 | +37.4 / +44.8 / +47.3 |
| SFA03 | kde6 | 69 / 131 / 60 | +45.4 / +53.5 / +59.7 | +22.8 / +20.6 / +130.3 | +41.8 / +49.5 / +51.9 |

**dead_noise_2 and dead_flat_1.**
- Both are protected about as well as k = 1.
- This holds for k = 2 although the branch models one failed contact. In about 30% of electrode-runs the second dead contact is not a candidate.

**noisy4_1.** Only 14–21% of the loss is recovered, against a near-complete oracle.
- A contact that keeps its signal under 4× noise is not a "no signal" contradiction. Kappa 4 inflates its noise variance 4×, but the true inflation is 16×.
- The default loses more here than under a dead contact (301 vs 242 on RS58 probe).
- This is the main open gap.

**Interval columns.**
- Default loss intervals: dead_noise_2 RS58 probe −246.1 [−311.8, −180.7]. The full tables are in `out/verdict_f0.md`.
- ID_imm gains follow the same pattern. ci gives +69 (RS58 probe, k = 1; oracle +78) and +10.5 (SFA03 probe; oracle +11.0).

## Grid (seed 0 only, clean + dead_noise_1; descriptive)

| arm | RS58 probe cut / clean ID_run | RS58 kde6 cut / clean | SFA03 probe cut / clean | SFA03 kde6 cut / clean |
|---|---|---|---|---|
| eps 0.001, k 4 | 66% / +0.2 | 65% / +0.1 | 57% / −0.0 | 54% / +0.4 |
| **eps 0.01, k 4** | 79% / +0.6 | 80% / +0.6 | 67% / +0.0 | 64% / +0.7 |
| eps 0.05, k 4 | 85% / +1.1 | 88% / +1.5 | 72% / +0.6 | 70% / +1.7 |
| eps 0.01, k 1 | 83% / +0.5 | 85% / +0.4 | 67% / +0.1 | 65% / +0.6 |
| eps 0.01, k 16 | 65% / +0.8 | 64% / +0.8 | 60% / −0.3 [−1.4, +0.3] | 57% / +0.9 |

- Larger eps gives more protection, and the clean scores rise too, up to +1.7. So on these sessions the clean data also benefits from a heavier tail.
- Kappa 1 is a little better than kappa 4 on dead-with-noise, as expected, because it matches the stress. Kappa 16 is worse.
- `verdict_grid_f0_s0.md` prints FAIL for every grid arm. This is mechanical:
  - harm and content were not run for the grid;
  - with one seed the seed spread is 0, so (b) needs a point estimate >= 0.
- Not a finding.

## Mechanism check (primary arm, seed 0, fold 0; pre-stated, descriptive)

The spikes are the component-switch study's class III spikes (far-switched, kept) whose clean peak contact is the dead contact. All values are on their stressed dead_noise_1 marks.

| session | split | n | failure share median | share > 0.5 | failure top = clean component | margin M default → arm (nats per running s) | M cut |
|---|---|---|---|---|---|---|---|
| RS58 | alt_AB | 41 806 | 0.50 | 50% | 39% | −162 → −83 | 49% |
| RS58 | alt_BA | 59 547 | 0.85 | 64% | 40% | −232 → −82 | 64% |
| SFA03 | alt_AB | 41 160 | 0.91 | 64% | 27% | −135 → −65 | 52% |
| SFA03 | alt_BA | 17 653 | 0.16 | 39% | 29% | −36 → −14 | 60% |

**Clean spikes.**
- The failure share exceeds 0.5 on 0.2–0.4% of clean spikes.
- In the decode info, the per-electrode mean share on clean data is 0.8–1.4%.
- Under dead_noise_1 (one dead contact on every A electrode) the per-electrode mean share ranges from 0.01 to 0.72. It is highest on shank 0 of both sessions (0.72).

**Class IV** (switch at the clean peak): failure share ≈ 1.0, with > 0.5 on 79–89% of spikes.

**Against the pre-stated expectation:**
- Share > 0.5 for most class III spikes: yes in 3 of 4 splits (50–64%). No in SFA03 alt_BA (39%).
- The failure-branch top component returns to the clean component in most of them: **no**, only 27–40%.
  - Inside the branch, the kept subspace often cannot tell components apart.
  - The protection therefore comes from flattening the dead contact's spatial evidence to the oracle's marginal, not from recovering the unit's identity.
- |M| falls by about the decode-level gain share: partly. It falls 49–64%, while the decode-level cut is 68–82%.

## Deviations

1. **Arm naming vs approval.**
   - The approval reads "per-component raw-amplitude footprint likelihood".
   - The brief made the component-independent "ci" arm primary. The per-component form is the secondary "cd" arm.
   - Both were run under one frozen rule.
2. **mech.py, after the freeze.**
   - The reproduction check was corrected for the constant per-spike log(dt) in the spk.py reference terms. The analysis is unchanged.
   - Recorded in FREEZE.txt at 09:12:28 with the new sha.
3. **Runners added after the freeze (orchestration only, no scoring logic).**
   - `run_mech.sh` (sha in FREEZE.txt), `run_score.sh` (09:15), `run_mech_ba.sh`, `run_score_primary.sh`, `run_after_main.sh`, `account.py`.
   - They only call the frozen bgscore / tcontent / cfverdict / mech.
4. **Primary scored first.**
   - The primary arm was scored while the secondaries were still running (`run_score_primary.sh`).
   - The later full scoring gives byte-identical primary verdict lines (diff checked).
5. **Before the freeze.**
   - Two gate steps failed on a broadcast bug and were fixed.
   - The G-decomp count term was added.
   - The failure terms were vectorised; equality with the slow path holds to 3e-13.
6. **Budget.** Accounting is in reserved core-hours (threads × wall). The CPU time actually used is about half of that.

## Resources

| item | reserved core-h | CPU core-h |
|---|---|---|
| primary ci (12 jobs × 8 conditions) | 14.15 | 7.21 |
| secondary cd (24 jobs) | 16.24 | 8.27 |
| grid (16 jobs) | 5.35 | 2.77 |
| new default + oracle decodes (12) | 5.60 | 2.22 |
| gates, e0, smoke, mechanism, scoring | 3.31 | 1.21 |
| **total** | **44.67** | **21.69** |

- Breeze only: `nice -n 19 ionice -c3`, pinned idle cores, 5 lanes × 4 threads.
- GPU-h: 0. No refits, no package changes, no commits. No other session was touched.
- All tmux sessions have exited.

**Folds 2/4 cost estimate (measured on fold 0).**
- The minimum rule-complete run is primary ci on clean, dead_noise_1, drift, line and transient, × 3 seeds × 2 splits × 2 folds, with Track S defaults reused.
  - About 17.7 reserved core-h. That gives about 62.4 in total, over the 60 budget.
- With all 8 conditions and the new defaults: about 39.5 reserved core-h.
- Either fits in wall time (about 1 h on 5 lanes), but not in the budget. Not started; it needs approval.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/priors/contact_failure_mixture/`)

- Frozen rule and hashes: `RULE.md`, `FREEZE.txt`.
- Verdicts: `out/verdict_f0.md` (primary + cd, all tables), `out/verdictP_f0.md` (primary only), `out/verdict_grid_f0_s0.md`.
- Scores: `out/screen_f0.json`, `out/content_f0.json`, `out/grid_f0_s0.json`.
- Mechanism: `out/mech/*_ci_e01_k4.json`. Gates: `out/gates/`.
- Decodes: `out/dec/{session}/f0/{split}/{tag}__{label}.npz`. The info JSON holds the failure share and the dead-in-candidate flags.
- Failure-model cache: `out/fm/`.
- Code:
  - `scripts/cfm.py` (model), `scripts/cfdec.py` (decoder patch), `scripts/gatelib.py`, `scripts/cfverdict.py`, `scripts/mech.py`;
  - runners `scripts/run_*.sh`, `scripts/lib.sh`, `scripts/account.py`.
- Logs: `logs/runner.log`, per-step `logs/*.log`.


## Follow-up 1 (2026-12-14): folds 2/4 of RS58 and SFA03 under the unchanged RULE.md

User approval 2026-12-14 07:38 EST (last line of `learned/STUDY.md`). The budget was raised by up to 40 core-hours.

**How the rule was applied.** RULE.md does not say how folds 2/4 are judged. So before any fold 2/4 decode I froze `F24_APPLY.md` (sha in FREEZE.txt, 04:42 PST). It fixes:
- the primary arm only, seeds 0/1/2, both splits;
- the rule-complete conditions: clean, dead_noise:1, drift:10, line:70, transient:2;
- the verdict: the unchanged `cfverdict.py` on bgscore and tcontent pooled over folds 2 and 4.

Folds 2 and 4 alone, and folds 0/2/4 pooled, are reported but are not part of the verdict.

**Known fault, not fixed.** On RS58 folds 2/4 the stored fits carry uncapped runaway rates in unvisited bins (2026-12-12_unvisited-bin-runaway-rate.md; capping moved scores by at most about 2 nats/s). The default and the arm use the same fits, so they share the fault.

**Verdict: PASS.** Every criterion holds on both sessions and both judges, pooled over folds 2/4.

### (a) Dead contact k = 1, ID_run, folds 2/4 pooled

| session | judge | default loss | gain [95%] | cut | RA_all gain [95%] | oracle gain | ci / oracle |
|---|---|---|---|---|---|---|---|
| RS58 | probe_l10 | 173.0 | +131.5 [+114.0, +149.9] | 76.0% | +85.5 [+75.8, +95.9] | +151.0 | 87.1% |
| RS58 | kde6 | 246.7 | +191.1 [+168.8, +215.5] | 77.5% | +129.7 [+116.8, +142.8] | +240.2 | 79.6% |
| SFA03 | probe_l10 | 41.1 | +25.7 [+15.6, +35.7] | 62.4% | +15.8 [+11.0, +20.9] | +27.4 | 93.8% |
| SFA03 | kde6 | 39.5 | +28.0 [+18.2, +37.5] | 70.8% | +16.0 [+11.6, +20.3] | +28.4 | 98.6% |

### (b) Clean cost, folds 2/4 pooled (seed spread in brackets after the cost)

| session | judge | ID_run | RA_all |
|---|---|---|---|
| RS58 | probe_l10 | +0.2 [+0.1, +0.4] (SS 1.26) | +0.3 [+0.1, +0.4] (SS 0.81) |
| RS58 | kde6 | +0.6 [+0.4, +0.8] (SS 0.37) | +0.5 [+0.4, +0.7] (SS 0.69) |
| SFA03 | probe_l10 | −0.3 [−1.4, +0.5] (SS 0.85) | +0.1 [−0.0, +0.2] (SS 0.33) |
| SFA03 | kde6 | −0.0 [−0.4, +0.2] (SS 1.53) | +0.1 [−0.0, +0.2] (SS 0.73) |

### (d) Harm and (c) content, folds 2/4 pooled

**(d) Harm.** Every cell is inside its margin.
- drift_10: +0.8 to +8.1 ID_run (SFA03 kde6 RA_all −0.1).
- line_70: −0.6 [−1.2, −0.1] (RS58 probe ID_run) to +1.5.
- transient_2: −0.2 to +0.2.

**(c) Content.** No cell is below 0.
- RS58: 17.0 lost events (8.0 supported by ≥ 2 judges; 5.0 remote), against a churn of 124.3. E is +4.0 / +3.7 / +4.0 (probe / kde6 / cur_glm). Remote E is +2.4 to +3.0.
- SFA03: 17.7 lost (9.3; 8.3 remote), against a churn of 162.2. E is +0.5 / +0.6 / +0.9.

### Folds 2 and 4 alone, and folds 0/2/4 pooled (reported, not the verdict)

- **Fold 2 alone: PASS.** Cuts are 66–79%.
- **Fold 4 alone: FAIL**, on one cell: SFA03 probe_l10 (b) ID_run clean cost −0.7 [−3.1, +0.9] against a fold-4 seed spread of 0.49.
  - The interval is wide and its upper end is above 0.
  - Every other fold-4 cell passes. Fold-4 cuts are 60–75%.
- **Folds 0/2/4 pooled: PASS.**
  - Cuts: RS58 78.2% / 79.4% and SFA03 64.8% / 69.2% (probe / kde6). Oracle fractions are 81–90%.
  - Clean ID_run costs: +0.3, +0.6, −0.2 [−1.0, +0.3] and +0.1.

Resources: 24 jobs, 20.52 reserved core-hours (10.68 CPU core-hours), inside the 40 core-hour raise.

## Follow-up 2 (2026-12-14): confirmation on RS64, Jacob, BraveLu, RN2

Same approval. The new rule `CONFIRM_RULE.md` was frozen at 04:53:14 PST, before any confirmation decode of the primary arm. Its sha and those of `cfconfirm.py`, `tcontent2.py` (copied unchanged; same sha as the defensive_background copy) and the runners are in FREEZE.txt. `cfdec.py`, `cfm.py` and `bgscore.py` are unchanged; their sha matches the 2026-12-13 freeze.

**Data and setup.**
- The stored K=64 Track S fits (`learned/stress/runs/<ds>/k64_f<f>`), fold 0 and 2, fit seed 0. These are the fits of the ν=5 confirmation.
- Arm `ci_e01_k4` only, no retuning.
- Judges: probe_l10 and kde6. These sessions have no curated judge.

**How the RULE.md criteria were carried over.**
- (a)–(d) per session. The confirmation passes iff at least 3 of 4 sessions pass every criterion and no clean-cost interval lies entirely below −1.
- (b) needs a seed spread SS, and one fit seed gives none. SS was therefore fixed to the smaller of the RS58 / SFA03 fold-0 default spreads: ID_run probe 1.99, RA_all probe 0.53, ID_run kde6 1.53, RA_all kde6 1.90.
- (c) threshold: 0, because no session has seed churn on folds 0/2.
- (d) drift applies on the probes only, because Track S defines no drift on tetrodes.

**Gates before the freeze** (fold 0 alt_AB, all four sessions):
- G-norm ≤ 7.4e-9.
- The eps=0 clean decode equals Track S's stored decode exactly (state and every judge 0.0).
- G-decomp: eps-0 centred ≤ 7.1e-5, eps 0.01 paired ≤ 1.04e-4, No-Spike paired ≤ 1.06e-4 nats/row.

**Smoke and extrapolation.**
- The smoke was RS64 fold 0 alt_AB: 443 s on 4 threads.
- Extrapolation: about 15 core-hours for the primary and about 31 in all.

### Verdict: FAIL (2 of 4 sessions pass every criterion; no clean-floor hit)

| session | type | (a) probe: cut / gain [95%] / ci÷oracle | (a) kde6: cut / gain / ci÷oracle | (b) clean ID_run probe / kde6 | (c) | (d) | session |
|---|---|---|---|---|---|---|---|
| RS64 | probe | 50.3% / +56.2 [+49.0, +63.4] / 79.5% | **48.3%** / +42.9 [+37.1, +48.7] / 68.8% | −0.0 [−0.2, +0.1] / −0.0 [−0.2, +0.1] | pass | **line_70 fails** | **FAIL** |
| Jacob | probe | 70.0% / +9.7 [+7.5, +11.9] / 89.3% | 65.5% / +9.6 [+7.6, +11.8] / 83.5% | +0.0 / +0.0 | pass | pass | pass |
| BraveLu | tetrode | 69.0% / +277.9 [+222.8, +332.7] / 78.1% | 71.7% / +278.2 [+223.1, +332.7] / 78.4% | +0.2 [+0.1, +0.3] / +0.2 [+0.1, +0.4] | pass | pass | pass |
| RN2 | tetrode | **49.9%** / +67.3 [+57.4, +78.3] / 83.7% | **49.4%** / +53.7 [+44.7, +62.4] / 75.6% | −0.2 [−0.7, +0.0] / +0.2 [+0.1, +0.2] | pass | pass | **FAIL** |

Default losses (ID_run, probe / kde6):

| session | probe_l10 | kde6 |
|---|---|---|
| RS64 | 111.8 | 88.9 |
| Jacob | 13.9 | 14.7 |
| BraveLu | 402.9 | 388.1 |
| RN2 | 135.0 | 108.8 |

RA_all gains are positive everywhere (+6.5 to +140.8).

**Why the two sessions fail.**
- **RS64, line_70: the arm makes things worse.** Gains are −6.4 [−8.0, −4.8] (probe ID_run), −7.5 [−8.7, −6.2] (probe RA_all), −8.0 [−10.3, −5.9] (kde6 ID_run) and −9.0 [−10.7, −7.3] (kde6 RA_all). The margin is −2.0 to −2.5.
  - This is a real harm, not a marginal miss. It is the only harm cell outside its margin in all six sessions.
  - RS64 kde6 (a) also misses the 50% cut, at 48.3%.
- **RN2: (a) misses the 50% cut narrowly**, at 49.9% and 49.4%.
  - The arm recovers 76–84% of what the known-contact oracle recovers.
  - The oracle itself recovers only about 60–65% of the RN2 loss, so a 50% cut is close to the ceiling there.
  - The verdict stands as frozen.
- **The two passing sessions:**
  - Jacob has a small dead-contact loss (14 nats/s), with a 66–70% cut.
  - BraveLu has the largest loss (about 400 nats/s), with a 69–72% cut.

**Content (c).** Every cell passes.
- Lost events per session: 8–17, of which 3–9 are remote.
- E ranges from +0.2 to +2.3 nats.
- For reference, Jacob fold 0 seed churn is 60.5 lost events.

**Per fold (reported).**
- Fold 0 alone: 2 of 4 pass (Jacob and BraveLu).
- Fold 2 alone: 1 of 4 passes (Jacob).

### Descriptive (not in the verdict)

**Secondary cd_e01_k4, clean and dead_noise_1 only.**
- It meets (a), (b) and (c) on all four sessions:

  | session | cut (probe / kde6) | share of oracle |
  |---|---|---|
  | RS64 | 59.7% / 63.0% | 90–94% |
  | Jacob | 73.4% / 69.3% | 88–94% |
  | BraveLu | 85.8% / 88.3% | 97% |
  | RN2 | 55.4% / 58.1% | 89–93% |

- Clean costs are −0.2 to +0.3.
- Its harm conditions were not run, so the printed "FAIL" for cd is mechanical. The open question is whether cd also loses on RS64 line_70.
- cd remains a candidate for its own frozen confirmation, one that must include the harm conditions.

**noisy4_1 (ID_run gain of ci, against the default loss, with the oracle gain):**

| session | probe_l10 | kde6 |
|---|---|---|
| RS64 | +58.2 of 126.6 (oracle +128.2) | +24.3 of 110.8 (+113.2) |
| Jacob | +13.4 of 23.4 (+23.1) | +9.4 of 19.6 (+19.5) |
| BraveLu | +192.4 of 550.7 (+530.0) | +219.9 of 566.1 (+555.3) |
| RN2 | +18.1 of 191.7 (+179.8) | +10.4 of 128.0 (+123.3) |

- The arm recovers 8–57% of the noisy-contact loss, against a near-complete oracle. This gap is the same as on RS58 / SFA03.

**Jacob fold 0, fit seeds 0 and 1 (second-fit replication).**
- Cut 74.2% (probe) and 70.6% (kde6).
- Clean ID_run −0.02 [−0.18, +0.12] and −0.01 [−0.09, +0.07].

**Post hoc (exploratory, after scoring): failure share under line_70.**
- Mean failure share per spike rises from 0.4–1.4% (clean) to 0.7–4.2% (line_70). Under dead_noise_1 it is 29–54%.
- On RS64 the rise is 0.9% → 4.2%, with 256 528 injected spikes.
- The mechanism of the RS64 line-noise harm is not diagnosed. A next step would be to check whether the failure branch gives injected line-noise detections positional evidence that the default's background absorbs.

### Resources (follow-ups)

| item | steps | reserved core-h | CPU core-h |
|---|---|---|---|
| folds 2/4 (primary) | 24 | 20.52 | 10.68 |
| confirmation primary | 16 | 10.29 | 5.05 |
| confirmation descriptive (default noisy4 + nmarg, ci noisy4, cd, Jacob seed 1) | 50 | 10.71 | 5.00 |
| confirmation gates + smoke | 13 | 1.36 | 0.57 |
| scoring | 15 | 0.05 | 0.04 |

- The confirmation total is 22.4 reserved core-hours, inside the approved 30–45.
- Across the whole study: 87.6 reserved core-hours (43.0 CPU). GPU-h = 0.
- Breeze only, `nice -n 19 ionice -c3`, 12 lanes × 4 threads (48 of 96 cores). All tmux sessions have exited.

### Deviations and notes (follow-ups)

1. **F24_APPLY.md** fixes how RULE.md is applied to folds 2/4 (pooled 2+4 is the verdict). It was written and frozen before any fold 2/4 decode. No criterion or constant changed.
2. **CONFIRM_RULE.md (b)** uses a fixed SS taken from the RS58 / SFA03 default seed spreads, because these sessions have one fit seed. Those spreads are default-only quantities that had been seen in fold-0 scoring.
3. **Cache race.**
   - Concurrent lanes that build the same failure-model cache can race on its `.tmp` rename. This made two confirmation gate/e0 steps fail during the smoke.
   - They reran cleanly, and the waiter script re-passes every runner once.
   - All 574 cache files load. The builder is deterministic (seeded training subsample).
   - The fix (a unique tmp name in `cfm.py`) was not applied, so that frozen code stays unchanged.
4. **cd descriptive scope.** The confirmation ran cd only on clean and dead_noise_1, to save budget.

### Files (follow-ups, same breeze folder)

- Rules: `F24_APPLY.md`, `CONFIRM_RULE.md`, `FREEZE.txt` (addenda 04:42:41 and 04:53:14 PST).
- Verdicts:
  - folds 2/4: `out/verdict_f24.md` (verdict), `out/verdict_f2x.md`, `out/verdict_f4x.md`, `out/verdict_f024x.md`;
  - confirmation: `out/confirm_verdict_f02.md` (verdict), `out/confirm_verdict_f0.md`, `out/confirm_verdict_f2.md`.
- Scores: `out/screen_f24.json`, `out/content_f24.json`, `out/confirm_f02.json`, `out/confirm_content_f02.json`, `out/confirm_jacob_f0_s01.json`.
- Code:
  - `scripts/cfconfirm.py`, `scripts/tcontent2.py`;
  - runners `scripts/run_f24.sh`, `scripts/run_score_f24.sh`, `scripts/run_confirm_smoke.sh`, `scripts/run_confirm.sh`, `scripts/run_score_confirm.sh`, `scripts/run_after_followups.sh`, `scripts/link_f24_new4.sh`.

## RS64 line-noise diagnosis (post hoc)

2026-12-14. Approved 09:02 EST (last line of `learned/STUDY.md`). CPU only, from existing decodes, fits and the decoder's failure-model cache. There is no new verdict and no retuning.

**Data scope.** RS64 per-spike terms were recomputed in numpy, the same way as `mech.py`. The other five sessions were read only through their stored line_70 decodes and decode info.

**Code.** `diag/` in the breeze folder:
- `rowdiag.py`: row level;
- `spkdiag.py` + `aggdiag.py`: spike level;
- `drill.py`: components;
- `attract.py`: decode MAP;
- `contrast.py`: per-electrode failure share in the other sessions.

Cost: about 0.9 reserved core-hours. GPU-h = 0.

**Answer.**
- The RS64 line-noise loss comes from one decode: fold 2, alt_AB. It is driven by the injected line-noise spikes on one sparse shank (stream 4).
- On that shank the failure branch takes almost all injected spikes. Its winning component is a low-weight, sharply place-tuned one.
- So a position-independent 60 Hz artifact (~60 detections/s) becomes a steady stream of spatial evidence toward two place-field peaks. The decode is pulled there.
- The same capture happens in fold 0 on another sparse shank. There the winning components are spatially broad, and nothing is lost.
- This is a hypothesis built from these measurements, not a tested result.

### Where the loss sits (rows)

The running-ID gain under line_70, as nats/s of one direction's running time:

| fold | split | probe_l10 | kde6 |
|---|---|---|---|
| 0 | alt_AB | +0.0 | −1.8 |
| 0 | alt_BA | +0.2 | +0.2 |
| **2** | **alt_AB** | **−13.1** | **−14.2** |
| 2 | alt_BA | +0.1 | −0.1 |

The mean over folds reproduces the scored −6.4 (probe ID_run).

**The other sessions show no loss.**
- Their per-fold running gains range from −0.9 to +8.8 nats/s.
- RN2 gains +3.8 to +8.8, so the arm helps there.
- Jacob fold 2 (−0.5) and RS58 fold 2 (−0.9) are the only small negatives.

**Decode state in RS64 fold 2 (both splits averaged; split alt_AB is in the next paragraph).**
- The arm moves rows from Local to non-local. Running P(Local) falls from 0.48 (clean) to 0.35, against 0.40 for the default under line noise.
- Of the fold-2 loss, 66% sits in rows where both decodes are non-local (−8.5 probe). The rest is split between both-Local rows (−2.5) and the 6% of rows where only the arm is non-local (−2.0).
- The loss is concentrated: the 1% most negative running rows carry 73% of the net fold-2 loss.

**The decode is pulled toward two place fields.** In fold 2 alt_AB, among running rows that the arm decodes as non-local, the arm's non-local MAP lies within 10 cm of the field peaks of components 22 and 46 (148, 128) and (199, 157):

| decode | rows near the peaks | far (> 20 cm) and near the peaks |
|---|---|---|
| arm under line noise | 19% | 15% |
| default under line noise | 6% | 3% |
| arm on clean data | 5% | 2% |

**Count and background terms.** The arm leaves rates and expected counts unchanged. The loss is therefore in the per-spike terms only.

### Which spikes carry it

The per-spike change in evidence for the true bin is I = L(m, x_true) − logmeanexp_x L(m, x), arm minus default, referenced to clean. Injected spikes have no clean copy, so their change is taken directly.

| fold | spikes (running) | n | ΔLocal Lt | Δnon-local N | ΔI | per-spike ΔI median [1%, 99%] |
|---|---|---|---|---|---|---|
| 0 | injected | 66 616 | +454.8 | +444.4 | **+10.5** | 0.00 [−0.54, +1.00] |
| 0 | original, line shanks | 246 929 | +10.7 | +8.5 | +2.2 | 0.00 [−0.00, +0.01] |
| 2 | injected | 68 080 | +291.7 | +321.5 | **−29.9** | 0.00 [−1.83, +0.87] |
| 2 | original, line shanks | 152 693 | +6.5 | +6.1 | +0.4 | 0.00 |

Sums are in nats per running second, both splits. Original spikes on shanks without line noise are unchanged (0.0).

**Original spikes.** Line noise added to real spikes barely matters (|ΔI| ≤ 2 nats/s). The effect is in the injected artifact spikes.

**By shank, fold 2 alt_AB.** Stream 4 alone gives ΔI = −32.8 nats/s. Its spikes:

| | value |
|---|---|
| real running spikes | 1 794 |
| injected spikes | 11 297 |
| failure share | median 0.999; > 0.5 on 88% |
| Local-term increase | median +3.9 nats per spike |
| per-spike evidence for the truth, default | median 0.00 |
| per-spike evidence for the truth, arm | median −0.56 |
| total | −6 250 nats over 191 s |

Every other line shank in fold 2 gives +0.3 to +1.2.

**The shift is diffuse, not a few spikes.** The worst 1% of injected spikes carry 25% of the fold-2 injected ΔI. The median is 0, and 46% of injected spikes have ΔI < 0. The loss comes from a moderate shift (about −0.5 nats) across thousands of spikes on one shank, at about 60 per second.

### What the line noise does on RS64's contacts

**The stress.**
- Line noise is applied to half of each split's A streams.
- It is a Mexican-hat pulse at 60 Hz (amplitude 70 µV ±10%) on every contact of the shank, with per-contact gain 0.7–1.3.
- It is re-detected at the 60 µV threshold.

**Stream 4 (19 contacts).**
- Contact noise SD is 13.7–17.7 µV, so the pulse is 3.1–6.3 noise SDs on every contact.
- All 19 contacts are failure candidates.

**Stream 6 (fold 0, 32 contacts).** Noise SD is 13.6–17.1 µV. The pulse is 3.3–6.4 noise SDs, and all 32 contacts are candidates.

**Dense shanks.** Streams 5 and 7 have similar pulse-to-noise ratios (2.7–9.5). Their failure share on injected spikes stays near 1% (median 0.008–0.010), because a real component already absorbs the pulses:
- default and failure-branch top component are the same, k 40 or 13;
- the arm leaves the evidence unchanged (ΔI +90 and +674 nats in total).

**Who explains the injected spikes on the two sparse shanks:**

| shank (fold) | default top component (share, weight, field peak/mean) | failure-branch top components (share, weight, peak/mean) | per-spike ΔI median |
|---|---|---|---|
| stream 4 (fold 2) | k29 (86%, 0.025, **3.4**) | k22 (61%, 0.004, **25.7**), k46 (25%, 0.011, **19.4**) | −0.56 |
| stream 6 (fold 0) | k26 (44%, 0.0015, 3.2), k11 (28%, 4.3) | k21 (56%, 0.0018, **3.6**), k40 (20%, 0.002, **4.4**) | −0.07 |

**Stream 4.** Under the default, the artifact goes to a broad catch-all component (k29). Its evidence is spatially flat (median 0.00). Under the arm, the κ=4 no-signal branch on one contact fits the artifact by +4 nats more. Inside that branch, the kept-subspace marginal picks the least-bad component. On stream 4 those are low-weight components with sharp fields (peak/mean 19–26).

**Stream 6.** Capture is just as complete (failure share 0.99997). But the winners are broad (peak/mean 3.6–4.4), so the total ΔI is only −51 nats over 187 s.

**No-Spike background.**
- q_ε raises the injected spikes' No-Spike term by +15 nats/s on stream 4. That is small next to the Local / non-local changes (+258 / +291).
- No-Spike probability stays at about 0.004 (0.0039 arm, 0.0041 default).
- No interaction is visible.

**Contrast with the five passing sessions** (stored per-electrode failure shares under line_70):
- Sparse line shanks exist there too: RN2 stream 12 has 129–250 real spikes against 21 000 injected, and BraveLu stream 0 has injected/real 5–9.
- But the failure branch does not take over: mean shares are 0.13–0.19 (RN2) and 0.01 (BraveLu).
- Partial capture appears on SFA03 fold 0 alt_AB stream 8 (0.55) and RS58 fold 2 alt_AB stream 0 (0.22), with no loss.
- Only RS64 reaches near-total capture (0.77–0.90) on a sparse shank.
- So the failure branch winning is necessary but not sufficient. The loss needs a sharply tuned winner as well.

### Candidate causes (hypotheses for a future frozen test)

1. **Identity reassignment inside the failure branch turns a common-mode artifact into place evidence.**
   - The branch keeps component k's rate map λ_k(x). When off-model marks fall into it, the winner is set by the kept-subspace marginal, not by any spatial plausibility.
   - Measurements:
     - stream 4, failure share 0.999;
     - winners have field peak/mean 19–26, against 3.4 for the default's catch-all;
     - evidence for the truth falls by 0.56 nats per spike, −6 250 nats in total;
     - the MAP is attracted to the winners' peaks: 19% vs 6% of non-local rows.
   - Fold 0 has the same capture with broad winners and shows no loss. This is the control.
2. **The κ=4 no-signal branch fits a pulse spread over all contacts better than any component, on shanks with few real units.**
   - The branch was designed for one failed contact. With every contact a candidate, a common-mode pulse at 3–6 noise SDs is better explained by "contact c carries no signal, with 4× noise" than by the sparse shank's components. The gain is +3.9 nats median per spike.
   - The dense shanks have a real component that absorbs the same pulses, and do not show this.

**Changes the evidence points to (untested):**
- **(a)** Inside the failure branch, flatten or shrink the spatial term, for example λ_k(x) tempered toward its spatial mean. The fold-0 mechanism check showed that dead-contact protection works mainly by flattening the dead contact's evidence, not by recovering identity, so this may cost little protection.
- **(b)** Tighten when the branch applies. Either require the contradiction to be confined to contact c (a residual check on the other contacts), or add a position-free common-mode artifact branch that takes pulses spread across the shank.
- The cd arm uses per-component no-signal Gaussians. It may or may not share cause 1; its harm conditions were never run.
- Any of these would need its own frozen rule. RS64 fold 2 alt_AB line_70 is the known failure case, and the existing dead-contact gains are the protection to keep.

### Files

Breeze `diag/`:
- outputs: `out/rowdiag.json`, `out/aggdiag.json`, `out/drill.json`, `out/spk_rs64_f{0,2}_alt_{AB,BA}.npz`;
- scripts: `rowdiag.py`, `spkdiag.py`, `aggdiag.py`, `drill.py`, `attract.py`, `contrast.py`;
- runner `run_spk.sh`.

## Revised failure term, six-session test

User approval 2026-12-14 09:26 EST (the last line of `learned/STUDY.md`). CPU only, stored fits, no refits, no package change. **This is a development test.** All six sessions had been seen before, and the RS64 diagnosis motivated the change. A pass would have shown that the fix works on the sessions it was built against. It would not have shown that it generalises.

### Verdict: FAIL

- **cif_e01_k4 (PRIMARY): FAIL.**
  - 1 of 6 sessions passes every criterion (Jacob). The rule needed 5.
  - There is a harm failure on RS64. No clean-floor hit.
- **cih_e01_k4 (secondary, descriptive): FAIL.**
  - 4 of 6 sessions pass (RS58, SFA03, Jacob, BraveLu).
  - RS64 fails (a) and (d). RN2 fails (a).

Flattening the failure branch fixes most of the RS64 line-noise harm. It also removes so much dead-contact protection that cif falls below the 50% cut on five sessions. Tempering it halfway keeps the protection, but it keeps most of the RS64 harm too. Neither arm meets the rule.

### Arms (frozen in `REVISED_RULE.md` before any revised decode)

- Notation:
  - F_k(m) = (1/C) Σ_c p_c(m|k), the ci failure density of RULE.md;
  - G(m) = Σ_k w_k F_k(m), with the stored mixture weights normalised.
- **cif:** f_k = (1−ε) N_k + ε G.
  - A failed spike keeps only the shank's ground rate Λ(x), like an unmarked spike. It no longer keeps a component's field.
  - The density is proper, so the count term is unchanged, and ε=0 gives the default exactly.
- **cih:** f_k = (1−ε) N_k + ε (F_k + G)/2. This puts equal prior on "the failed spike keeps its identity" and "it keeps none".
- Fixed values: ε=0.01, κ=4, τ=0.01, the q_ε and No-Spike treatment and the candidate rule are all those of ci_e01_k4.
  - Flattening changes only the identity weights inside the branch. It does not change the per-contact likelihood ratio that decides when the branch wins, so there was no first-principles reason to move ε or κ.
  - No value was chosen from scores.
- **(b) was not run.** A contact-confined gate needs a new residual statistic and threshold. A common-mode artifact branch needs an artifact shape. Neither has a first-principles value, so neither is simple.
- **Gates (RS58 f0 AB and RS64 f2 AB, both arms), all passed:**
  - ε=0 paired and Local decodes match bit for bit;
  - ε=0.01 per-spike decomposition within 1.3e-4;
  - No-Spike within 1.1e-4 (tolerance 1e-3 to 2e-3);
  - all values finite.
- **Freeze.** The sha256 of the rule, `cfdec2.py`, `gatelib2.py`, `revverdict.py`, the runners and the unchanged scorers is in FREEZE.txt, "REVISED FREEZE", 2026-12-14 06:34:46 PST. All hashes still matched after scoring.

### Per-session result, primary cif (ID_run, nats/s; cut = gain / default loss, needs ≥ 50%)

| session | judge | default loss | cif gain [95%] | cut | ci_e01_k4 gain | other failures |
|---|---|---|---|---|---|---|
| RS58 | probe | 242.2 | +116.6 [+85.7, +147.5] | 48.1% | +197.1 | |
| RS58 | kde6 | 351.0 | +165.7 [+120.4, +211.3] | 47.2% | +288.0 | |
| SFA03 | probe | 60.8 | +28.0 [+19.3, +36.6] | 46.0% | +41.4 | |
| SFA03 | kde6 | 71.1 | +35.7 [+21.3, +51.6] | 50.3% (pass) | +48.0 | |
| RS64 | probe | 111.8 | +29.0 [+24.6, +33.1] | 25.9% | +56.2 | |
| RS64 | kde6 | 88.9 | +41.9 [+36.6, +47.3] | 47.1% | +42.9 | line_70 ID_run −2.4 [−3.5, −1.3], margin −2.0 |
| Jacob | probe | 13.9 | +8.2 [+6.4, +10.1] | 58.9% | +9.7 | none (passes) |
| Jacob | kde6 | 14.7 | +8.2 [+6.5, +10.1] | 56.1% | +9.6 | none (passes) |
| BraveLu | probe | 402.9 | +94.1 [+75.2, +113.0] | 23.4% | +277.9 | |
| BraveLu | kde6 | 388.1 | +94.4 [+75.5, +113.9] | 24.3% | +278.2 | |
| RN2 | probe | 135.0 | +50.0 [+43.1, +57.4] | 37.1% | +67.3 | |
| RN2 | kde6 | 108.8 | +37.7 [+30.8, +44.4] | 34.7% | +53.7 | |

- **Clean cost (b):** within ±0.5 nats/s on every session and judge. No interval lies below −1. The lowest is SFA03 kde6 ID_run −0.5 [−1.7, +0.2].
- **Content (c):** passes on every session for both arms.
- **cih, the cells that fail:**
  - RS64 (a): cut 43.3% (probe) and 49.0% (kde6).
  - RS64 line_70 (d): probe ID_run −3.1 [−4.4, −2.1] and RA_all −3.8 [−4.7, −2.8]; kde6 ID_run −5.2 [−7.0, −3.6] and RA_all −5.1 [−6.5, −3.8].
  - RN2 (a): cut 45.5% and 43.5%.
  - All other cih cuts are 59–72%.

### Descriptive (not in the verdict)

**What flattening costs in dead-contact protection.** This is the dead_noise_1 ID_run gain as a share of ci_e01_k4's gain, on the same rows and fits.

| session | cif probe / kde6 | cih probe / kde6 |
|---|---|---|
| RS58 | 59% / 58% | 88% / 85% |
| SFA03 | 68% / 74% | 92% / 94% |
| RS64 | 52% / 98% | 86% / 101% |
| Jacob | 85% / 85% | 99% / 97% |
| BraveLu | 34% / 34% | 86% / 86% |
| RN2 | 74% / 70% | 91% / 88% |

- So cif keeps about one-third to all of ci's protection, with a median near 70% across the 12 cells. The loss is largest where the protection was largest (BraveLu +278 → +94).
- The diagnosis had read the fold-0 mechanism check as "protection is mostly flattening, so flattening may cost little". That reading was wrong. A good part of ci's protection comes from keeping the failed spike's unit identity.

**RS64 line-noise harm across arms (line_70 gain, ID_run):**

| arm | probe | kde6 |
|---|---|---|
| ci | −6.4 [−8.0, −4.8] | −8.0 [−10.3, −5.9] |
| cih | −3.1 | −5.2 |
| cif | −0.5 [−1.3, +0.3] | −2.4 [−3.5, −1.3] |

- RA_all under cif: −1.5 (probe) and −2.2 (kde6).
- Under cif, line_70 is better than or equal to ci on every session except RN2 (+5.5 / +4.7 against +6.3 / +5.5). On SFA03 it is +4.0 / +4.4 against +1.1 / +1.3.

**Drift.** Flattening also gives up most of ci's drift_10 gain.
- SFA03: cif −1.2 [−2.6, +0.1] and −4.1 [−6.8, −1.6], against ci +4.8 and +6.4. This is within the harm margin.
- RS58: +3.1 / +3.2 against +7.4 / +10.3.
- RS64 and Jacob: about equal.

**noisy4_1 (share of the nmarg_1 oracle's gain):**

| session | cif probe / kde6 | ci probe / kde6 |
|---|---|---|
| RS58 | 10% / 13% | 14% / 17% |
| SFA03 | 8% / 7% | 21% / 17% |
| RS64 | 32% / 22% | 45% / 21% |
| Jacob | 43% / 33% | 58% / 48% |
| BraveLu | 15% / 15% | 36% / 40% |
| RN2 | 1% / 2% | 10% / 8% |

- No arm recovers much of the four-contact noise loss. cif recovers less than ci everywhere except RS64 kde6.

**RS64 drill** (`diag/drill2.py`; per-spike evidence I = log term at the true bin minus the log mean over bins, for injected spikes while running).

*Fold 2 alt_AB stream 4* (11 297 spikes):
- Median I: default 0.00, ci −0.56, cif +0.18.
- Total change against default: ci −32.8 nats/s, cif +2.6 nats/s.
- Share of non-local running rows whose MAP lies within 10 cm of the k22 / k46 field peaks: default 6.4%, ci 19.2%, cif 7.9%.
- Share that are also more than 20 cm from the animal: 3.3%, 14.8%, 4.0%.
- Non-local mass while running: 0.48, 0.58, 0.50 (cif clean 0.40).
- **So under cif the injected spikes no longer pull the MAP toward the sharply tuned fields.** Cause 1 of the diagnosis is removed here.

*Fold 0 alt_AB stream 6* (11 018 spikes, the control):
- Median I: default 0.00, ci −0.07, cif −0.01.
- Total: ci −0.3 nats/s, cif −7.2 nats/s.
- MAP near the k21 / k40 peaks: default 19.1%, ci 23.3%, cif 20.2%.
- cif loses a little here where ci did not.
- Hypothesis, not tested: the remaining cif kde6 harm (−2.4) may sit partly in fold 0. The scorer stores pooled folds only, so the split by fold is unmeasured.

### Resources (this section)

Reserved core-hours, at 4 threads × wall:
- 56 revised decodes: 42.8
- smoke: 0.33
- 8 gates: 0.23
- 2 drill spike dumps plus the drill: 0.25
- scoring: 0.13
- **Total: about 43.7 core-h, under the 80 cap. GPU-h: 0.**

Wall time was 06:29–08:06 PST. The jobs ran on idle cores under `nice -n 19 ionice -c3`. Every job finished, with no failures.

### Deviations and notes

- (b) was not run (reason above). Only two arms were run, not three.
- The smoke (cif, RS58 f0 s0 alt_AB, clean + dead_noise_1, `out_smoke2/`) was timed before the freeze but never scored.
- The references (default, ci_e01_k4, oracle) are the existing decodes. They were not re-scored; their gains are shown next to the arms for comparison only.

### Files (same breeze folder)

- Rule: `REVISED_RULE.md`, with FREEZE.txt "REVISED FREEZE".
- Scripts: `scripts/cfdec2.py`, `gatelib2.py`, `revverdict.py`, `run_rev_smoke.sh`, `run_rev.sh`, `run_score_rev.sh`, `run_after_rev.sh`.
- Outputs: `out/rev_verdict.md`, `out/rev_dev.json`, `rev_dev_content.json`, `rev_conf.json`, `rev_conf_content.json`.
- Drill: `diag/spkdiag2.py`, `drill2.py`, `run_drill2.sh`; outputs `diag/out/spk2_rs64_f{0,2}_alt_AB.npz` and `drill2.json`.

## Gated failure term, six-session test

User approval 2026-12-14 11:13 EST (the last line of `learned/STUDY.md`). CPU only, stored fits, no refits, no package change. This was the last per-spike attempt. **This is a development test:** all six sessions had been seen before.

### Verdict: FAIL, so the per-spike route is parked

- **cig99_e01_k4 (PRIMARY, α = 0.99): FAIL.**
  - 4 of 6 sessions pass every criterion (RS58, SFA03, Jacob, BraveLu). The rule needed 5.
  - No harm failure anywhere and no clean-floor hit.
  - RS64 and RN2 fail only the 50% cut of (a):
    - RS64: probe 49.9%, kde6 47.6%.
    - RN2: probe 49.9%, kde6 49.5%.
- **cig999_e01_k4 (secondary, α = 0.999): FAIL.** Also 4 of 6 with no harm failure. RS64 fails on kde6 (48.2%; probe passes at 50.3%) and RN2 fails on both judges (49.9%, 49.5%).

The gate does what it was built to do:
- It removes the RS64 line-noise harm. RS64 line_70 is now +0.1 / +0.1 ID_run and +0.9 / +0.9 RA_all, against ci's −6.4 / −8.0 and −7.5 / −9.0.
- It keeps all of ci's dead-contact protection (99–100% of ci's dead_noise_1 gain in every cell).

What fails is that protection itself. On RS64 and RN2, ci_e01_k4 already sat just below the 50% cut in the confirmation (RS64 kde6 48.3%; RN2 49.9% / 49.4%). The gated arm reproduces those values. (a) was not relaxed.

### Arm (frozen in `GATED_RULE.md`, FREEZE.txt "GATED FREEZE", 2026-12-14 08:24:03 PST, before any gated decode)

- **Gated branch:** p_c^gate(m|k) = p_c(m|k) · 1[D²_{c,k}(m) ≤ q_c] / α, where:
  - D² is the Mahalanobis distance in the kept subspace under component k's projected Gaussian;
  - q_c = chi2.ppf(α, r_c), with r_c from 2 to 16 over all cached candidates.
- **Exactly proper.** Under the branch, the kept dims are exactly Gaussian, so D² is χ²(r_c) and the truncated branch has mass α. The removed-dims factor g_c integrates to 1 on its own.
- **Unchanged from ci_e01_k4:** ε = 0.01, κ = 4, τ = 0.01, the candidates, ε/C_e, and the reference branch q_ε.
  - The reference branch is position-free, and its kept factor is a Student-t product, for which the χ² constant would not be exact.
- **Hard indicator, effects named in the rule:**
  - The density is discontinuous in m. Nothing here differentiates with respect to marks, and log f_k stays finite.
  - Heavy-tailed real spikes are turned away more often than 1 − α; this is measured below.
  - The gate acts per component.
  - No soft gate was substituted.
- **Gates** (RS58 f0 AB and RS64 f2 AB; α 0.99 at ε 0 and 0.01; α 0.999 at ε 0.01):
  - ε = 0: paired and Local decodes match bit for bit.
  - G-trunc, 8 branch/component cases per gate: coverage within 6.1e-4 of α (MC SE 2.2e-4). The importance-sampled integral is within 0.47% of 1 (MC SE 0.2%, max z 2.3).
  - The gated function with the gate off equals cfm.py exactly (0.0).
  - ε = 0.01 per-spike decomposition within 1.3e-4; No-Spike within 1.1e-4; all values finite.

### Per-session result, primary cig99 (ID_run dead_noise_1, nats/s; cut = gain / default loss)

| session | judge | default loss | cig99 gain [95%] | cut | ci | cif | cih |
|---|---|---|---|---|---|---|---|
| RS58 | probe | 242.2 | +196.1 [+144.4, +248.7] | 81% | +197.1 | +116.6 | +173.9 |
| RS58 | kde6 | 351.0 | +286.5 [+212.4, +364.1] | 82% | +288.0 | +165.7 | +244.6 |
| SFA03 | probe | 60.8 | +41.4 [+29.1, +53.8] | 68% | +41.4 | +28.0 | +38.2 |
| SFA03 | kde6 | 71.1 | +47.7 [+30.3, +66.7] | 67% | +48.0 | +35.7 | +44.9 |
| RS64 | probe | 111.8 | +55.8 [+48.7, +63.0] | **49.9%** | +56.2 | +29.0 | +48.4 |
| RS64 | kde6 | 88.9 | +42.3 [+36.5, +48.2] | **47.6%** | +42.9 | +41.9 | +43.5 |
| Jacob | probe | 13.9 | +9.7 [+7.5, +11.8] | 70% | +9.7 | +8.2 | +9.6 |
| Jacob | kde6 | 14.7 | +9.6 [+7.5, +11.8] | 65% | +9.6 | +8.2 | +9.3 |
| BraveLu | probe | 402.9 | +277.2 [+222.2, +331.8] | 69% | +277.9 | +94.1 | +238.3 |
| BraveLu | kde6 | 388.1 | +277.5 [+222.5, +331.9] | 72% | +278.2 | +94.4 | +238.7 |
| RN2 | probe | 135.0 | +67.4 [+57.4, +78.4] | **49.9%** | +67.3 | +50.0 | +61.4 |
| RN2 | kde6 | 108.8 | +53.9 [+44.8, +62.6] | **49.5%** | +53.7 | +37.7 | +47.3 |

- **Harm (d):** passes on all six sessions.
  - Drift and line gains equal ci's to within about 1 nats/s everywhere except RS64 line_70, where cig99 has no harm.
  - For example, SFA03 drift_10 is +4.7 / +6.0 against ci's +4.8 / +6.4. Flattening (cif) had given that up (−1.2 / −4.1).
- **Clean cost (b):** within ±0.6 nats/s everywhere; no interval lies below −1. The lowest is RN2 probe ID_run −0.2 [−0.6, +0.0].
- **Content (c):** passes on every session.

### Descriptive (not in the verdict)

**RS64 by fold** (bgscore on one fold at a time; line_70 ID_run / RA_all):

| fold | judge | cig99 | ci | cif |
|---|---|---|---|---|
| 0 | probe | +0.2 / +0.9 | +0.2 / −0.4 | −1.6 / −2.9 |
| 0 | kde6 | +0.3 / +0.7 | −1.6 / −2.5 | −6.6 / −7.5 |
| 2 | probe | +0.1 / +0.9 | −13.0 / −14.5 | +0.5 / −0.0 |
| 2 | kde6 | −0.0 / +1.0 | −14.3 / −15.4 | +1.9 / +3.1 |

- Under cig99, no harm is left in either fold.
- These measurements also settle the earlier open question: **cif's leftover RS64 harm sat in fold 0** (kde6 −6.6 / −7.5). That fits the drill, which found cif losing 7.2 nats/s on fold 0 stream 6.

**Turn-away fractions** (`diag/gatefrac.py`; fold 0 alt_AB, fit seed 0; RS64 also fold 2). "Turned away" means the gate keeps less than half of a spike's ci failure mass. Columns marked "ci wins" are restricted to spikes where ci's failure branch takes over half the spike.

| session | injected line spikes on line shanks | of those, ci wins | dead-contact spikes (dead_noise_1) | of those, ci wins | clean, ci wins |
|---|---|---|---|---|---|
| RS58 | 0.0% | 0.0% (n = 95) | 0.4% | 0.2% | 1.8% |
| SFA03 | 2.7% | 3.7% (36% of injected) | 0.2% | 0.2% | 1.1% |
| RS64 f0 | 33.1% | **98.3%** (33% of injected) | 0.7% | 0.8% | 10.4% |
| RS64 f2 | 33.3% | **98.0%** (30% of injected) | 0.7% | 0.5% | 7.7% |
| Jacob | 0.2% | 1.5% | 0.7% | 1.1% | 5.8% |
| BraveLu | 0.4% | 0.2% | 0.2% | 0.1% | 2.6% |
| RN2 | 0.05% | 0.3% | 0.3% | 0.5% | 9.6% |

- At α = 0.999, the "ci wins" line fractions on RS64 are 94.7% (f0) and 97.1% (f2); the dead-contact "ci wins" fractions are 0.0–0.3% everywhere.
- Only 0.2–10% of clean spikes are ones the ci branch wins (a few hundred to 1 253 per session), and that branch carries ε = 0.01.
- Real spikes on line shanks are turned away 0.1–0.5% of the time.
- So the gate separates the two cases almost completely:
  - On RS64 it removes the artifacts the ci branch was taking.
  - It almost never touches dead-contact spikes.
- SFA03's injected spikes enter the ci branch just as often (36%), but their kept dims still fit, and they did no harm under ci.

**RS64 drill** (`diag/drill3.py`; model 2 = cig99).
- **Fold 2 alt_AB stream 4** (11 297 injected running spikes):
  - Median per-spike evidence for the true bin: 0.00, against ci −0.56 and default 0.00.
  - Total against default: −0.06 nats/s (ci −32.8).
  - Non-local MAP within 10 cm of the k22 / k46 peaks: 6.6% (default 6.4%, ci 19.2%). Also more than 20 cm from the animal: 3.4% (3.3%, 14.8%).
  - Non-local mass while running: 0.475 (default 0.477).
  - **The injected spikes no longer pull the MAP toward the sharply tuned fields; the decode matches the default.**
- **Fold 0 stream 6 control:**
  - Total −0.04 nats/s (ci −0.3, cif −7.2).
  - MAP near the k21 / k40 peaks: 18.6% (default 19.1%).

**noisy4_1.** cig99 equals ci within 1.1 nats/s on every cell. As a share of the oracle gain that is 9–58%, the same as ci (for example RS58 14% / 17%, RN2 10% / 9%). The gate does not help with four-contact noise.

### What this leaves

- The gate fixes the one harm the per-spike term had.
- It does not lift ci's dead-contact protection above the frozen 50% cut on RS64 and RN2: both sit within 2.4 points below it.
- Per the approval, the per-spike route is parked here and the work turns to detection plus marginalisation. On these two sessions the oracle itself recovers 60–70% of the loss, and cig99 reaches 68–84% of the oracle's gain.

### Resources (this section)

Reserved core-hours, at 4 threads × wall:
- 56 gated decodes: 42.9
- gates and smoke: 0.67
- scoring, including the RS64 per-fold runs: 0.13
- drill and turn-away diagnostics: 1.93
- **Total: about 45.6 core-h, under the 60 cap. GPU-h: 0.**

Wall time was 08:18–10:42 PST. The jobs ran on six lanes of 4 idle cores each under `nice -n 19 ionice -c3`. Every job finished, with no failures. Two turn-away runs (Jacob f0 and RS64 f2) ran before the decodes finished; both are descriptive and read no gated decode.

### Files (same breeze folder)

- Rule: `GATED_RULE.md`, with FREEZE.txt "GATED FREEZE".
- Scripts: `scripts/cfg.py` (the gated branch), `cfdec3.py` and `gatelib3.py` (generated by `mk_cfdec3.py`), `gatedverdict.py` (generated by `mk_gverdict.py`), `run_gated_smoke.sh`, `run_gated.sh`, `run_score_gated.sh`, `run_after_gated.sh`.
- Outputs: `out/gated_verdict.md`, `out/gated_{dev,conf}{,_content}.json`, `out/gated_rs64_f{0,2}.json`, `out/gates/*cig*.json`.
- Diagnostics: `diag/gatefrac.py`, `spkdiag3.py`, `drill3.py` (generated by `mk_diag3.py`), `run_gdiag.sh`, `gextract.py`; outputs `diag/out/gatefrac_*_alt_AB.json`, `spk3_rs64_f{0,2}_alt_AB.npz`, `drill3.json`.
