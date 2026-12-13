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
