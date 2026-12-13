# Drift-direction covariance term on real early→late splits (2026-12-12)

Question: the predict-time drift-direction term (rank-1 t_k = σ_d·∂μ_k/∂z added to each probe-mixture component's
mark covariance) removed 71–86% of the loss under 10 µm of simulated drift in stage 0
(`2026-12-11_drift-covariance-stage0.md`). That test was circular: the tangent and the stress used the same spline
operator. Does the term help under real drift, on Track S's early→late refits?

- **Session:** SFA03 CA1 `sfa03_0904_08_r4_ca1` only. Track S fitted early→late splits for no other session
  (RS58 has none), so RS58 could not be tested.
- **Compute:** CPU only, breeze, nice 19 / idle IO, idle cores. 0 GPU-h. 172 decodes, median 130 s each on 2 cores,
  about 1 h 20 min wall clock (15:40–17:00 PST). No refits; the package was not changed.
- **Server folder:** `/cumulus/edeno/lowocc/benchmark/priors/drift_term_el/`.
- **Rule:** `RULE.md`, frozen 2026-12-12 15:40:04 PST before any computation, sha256 `1c8ace9c…44ab`. It still
  matches its hash.

## Answer

**Verdict: FAIL.** The term does not recover the early→late loss.

- At every σ_d it recovers at most 4% of the 40%-gap loss; the rule needs 30%.
- The inner-validated σ_d (1 µm) recovers 1–2%.
- Its clean cost is nil (≤ 0.3 nats/s at σ_d ≤ 5 µm) and content is unchanged, so it is harmless here, but it does
  nothing.

**The reason is plain: on these splits, real drift is too small to matter.**

- The 12-03 motion traces put the depth displacement between each fit's training block and its test span at a median
  of 0.3 µm (max 1.6 µm) across shanks. The contact pitch is 26 µm.
- The tangent moves a component mean about 0.19 noise SD per µm (median over streams). A 0.3 µm shift is therefore
  about 0.06 noise SD, far too small to produce a 10 nats/s loss.
- The early→late loss is real (ID_run −10.2 / −4.3 nats/s at the 40% gap, beyond seed spread under both judges),
  but it is not depth drift. The term models depth drift only.

| arm | ρ₂ ID_run, probe judge | ρ₂ ID_run, 6 cm KDE judge | clean cost ID_run, probe / KDE (nats/s) | passes |
|---|---|---|---|---|
| σ_d = 1 µm (= inner σ_I) | +0.01 [+0.00, +0.01] | +0.02 [+0.01, +0.12] | +0.09 / +0.12 | no (criterion 1) |
| σ_d = 2 µm | +0.02 [+0.01, +0.03] | +0.04 [+0.01, +0.24] | +0.15 / +0.24 | no (criterion 1) |
| σ_d = 5 µm | +0.01 [−0.02, +0.03] | +0.03 [−0.04, +0.26] | +0.01 / +0.26 | no (criterion 1) |
| σ_d = 10 µm | −0.04 [−0.08, −0.00] | −0.07 [−0.42, +0.02] | −0.68 / +0.01 | no (criterion 1) |

ρ₂ is the share of the 40%-gap ID_run loss recovered. Criteria 2–4 (no harm at other gaps, clean cost, content) pass
for every arm; only criterion 1 (recovery ≥ 30%) fails.

## Design (as frozen)

**Fits.** All are stored fits; nothing was refitted.

- **E**: Track S early→late K=64 fits.
  - Test fold 4, trained on folds {2,3} / {1,2} / {0,1}; and test fold 0, trained on {1,2} / {2,3} / {3,4}.
  - These are gaps 0 / 20% / 40% of the session.
  - Seeds 0/1/2 at the 40% gap, seed 0 at the others: 10 fits.
- **C**: the standard 4-fold K=64 fits, seeds 0/1/2, at folds 0 and 4: 6 fits.

**Term.** Stage 0's construction, applied to each fit's own training spikes.

- The training mask was checked against each fit's recorded training spike counts, and matched exactly on all 22 fits.
- The term is built in each fit's own package snapshot.
- σ_d ∈ {0, 1, 2, 5, 10} µm, chosen from the 12-03 measurements:
  - 1 µm is the size of the measured fold offsets;
  - 2 µm is just above the largest measured offset;
  - 5 and 10 µm are well beyond the measured drift.
- The σ_d = 0 reference goes through the same code path, re-eigendecomposed.

**Inner σ_I** (no data from the late test fold).

- Inner fits: Track S's little-data fits, each trained inside the early block of its direction.
  - `k64_little0.1_f0`: trained inside fold 1, validated on fold 0.
  - `k64_little0.1_f4`: trained inside fold 3, validated on fold 4.
- Criterion: the judge-free held-out marked point-process log likelihood at the tracked position, over all streams.
- σ_I = argmax.

**Scores.**

- Track S's harness (`sdec.py`, unmodified, clean, both split directions).
- Judges: probe-mixture (family M) and 6 cm KDE (family K); curated-unit judges are supplementary.
- Intervals: 10 s block bootstrap within fold, pooled over folds 4 and 0, plus a seed term.
- SS is the larger of the C and E₂ clean-level seed spreads: ID_run 1.31 / 2.13, RA_all 0.77 / 0.88 nats/s
  (probe / KDE).

## Results

### Real drift on these splits (RULE §7)

Depth displacement from the 12-03 motion traces: training-block mean vs test-span mean, per shank, in µm. Stream 8 has
no trace.

| split | median \|disp\| | max \|disp\| | max \|log-gain change\| |
|---|---|---|---|
| test 4, gap 0 | 0.15 | 0.28 | 0.043 |
| test 4, gap 20% | 0.11 | 0.48 | 0.019 |
| test 4, gap 40% | 0.30 | 1.59 (stream 0) | 0.043 |
| test 0, gap 0 | 0.25 | 0.86 | 0.106 |
| test 0, gap 20% | 0.35 | 1.52 (stream 0) | 0.130 |
| test 0, gap 40% | 0.31 | 0.83 | 0.081 |

- Displacement does not grow with the gap.
- The largest mark change in these traces is not depth but amplitude gain on shank 0: up to 13% at the 20% gap and 8%
  at the 40% gap, test fold 0. The term does not model gain.

### Early→late loss (E_g at σ_d 0 − C at σ_d 0)

nats/s, seed-paired, with labels.

| gap | ID_run probe | ID_run KDE | RA_all probe | RA_all KDE |
|---|---|---|---|---|
| 0 | −2.56 [−6.29, +0.43] 0 | +0.25 [−2.80, +3.54] 0 | −3.40 [−5.21, −1.73] − | +1.40 [−0.04, +2.84] 0 |
| 20% | −9.14 [−14.96, −4.66] − | −2.39 [−5.33, +0.75] 0 | −12.25 [−15.45, −9.54] − | −1.75 [−3.61, +0.10] 0 |
| 40% | −10.21 [−14.10, −6.73] − | −4.26 [−8.74, −0.37] − | −4.90 [−7.84, −2.26] − | −3.42 [−6.03, −1.00] − |

- These reproduce Track S's `el_f04.md` values (−2.6/+0.2, −9.1/−2.4, −10.2/−4.3) through the σ_d = 0 path.
- At the 40% gap the loss is beyond SS under both judges, so the session can test the term.
- The curated judges agree: cur_glm −10.8, cur_kde −7.3.
- Per seed, ID_run probe: −10.3, −9.5, −10.9.
- The gap-attributable part (gap 40% − gap 0, seed 0) is −7.7 [−11.5, −4.0] probe and −3.5 [−8.8, +1.4] KDE.

### Recovery by the term, R_g(σ_d) = E_g(σ_d) − E_g(0)

nats/s; ID_run probe / KDE. Labels are 0 unless noted.

| σ_d | gap 0 | gap 20% | gap 40% |
|---|---|---|---|
| 1 µm | +0.09 / +0.08 | +0.20 / +0.17 | +0.08 [+0.03, +0.13] / +0.08 [+0.04, +0.13] |
| 2 µm | +0.18 / +0.15 | +0.40 / +0.32 | +0.16 [+0.05, +0.27] / +0.16 [+0.05, +0.27] |
| 5 µm | +0.11 / +0.06 | +0.30 / +0.13 | +0.07 [−0.15, +0.29] / +0.13 [−0.15, +0.42] |
| 10 µm | −0.17 / −0.31 | −0.01 / −0.22 | −0.45 [−0.84, −0.04] / −0.32 [−0.73, +0.08] |

- Against the gap-attributable part, the share recovered is still ≤ 5% (seed 0).
- Recovery is no larger at gap 40% than at gap 0. That is the opposite of what a drift correction should show.
- RA_all behaves the same way: ≤ +0.09 at gap 40%, and slightly negative at 10 µm.
- At 10 µm, ID_imm worsens by −0.5, labelled "−" under the probe judge. ID_imm is not in the rule.

### Clean cost and content

**Clean cost** K(σ_d) = C(σ_d) − C(0), 3 seeds × 2 folds, nats/s:

- ID_run is +0.09 to +0.26 for σ_d ≤ 5 µm.
- At 10 µm, ID_run is −0.68 [−1.45, −0.03] (probe) and +0.01 (KDE). The probe value is within SS, so it is labelled 0.
- RA_all is within ±0.25 everywhere.
- Criterion 3 passes for every arm.

**Content.** Term − σ_d 0 total supported seconds, seed mean, probe / KDE, over about 240 / 180 s:

- E at the 40% gap: σ_d 1 −0.7 / +0.0; 2 −0.5 / −0.7; 5 −1.1 / −0.7; 10 −3.3 / −1.9. The seed spread is 3.5 / 12.0.
- C: σ_d 1 −0.6 / +0.9; 2 −0.7 / +2.0; 5 −2.3 / +1.2; 10 −4.6 / −1.4. The seed spread is 6.7 / 4.2.
- Event rows shared with the σ_d 0 decode: ≥ 0.96 both ways, against seed churn of 0.91–0.94.
- Content is not fewer for any arm.

### Inner validation

Held-out marked point-process log likelihood vs σ_d 0, nats/s over a 300 s span, all 14 streams.

| direction (inner fit → validation) | 1 µm | 2 µm | 5 µm | 10 µm | σ_I |
|---|---|---|---|---|---|
| test fold 4 (little0.1_f0 → fold 0) | +12.4 | +5.8 | −127 | −435 | 1 µm |
| test fold 0 (little0.1_f4 → fold 4) | +5.6 | −14.6 | −200 | −577 | 1 µm |

- The best gain, +12.4 nats/s, is about 0.009 nats per spike.
- The marks' own held-out likelihood prefers about 1 µm, consistent with the measured motion.
- Large σ_d costs hundreds of nats/s on the marks themselves, yet only ≤ 0.7 nats/s on the judged identity scores. The
  judged scores are insensitive to that kind of mark-density blur.

### Mechanism control (diagnostic only)

At σ_d = 2 µm (the arm with the largest mean ρ₂), I replaced each t_k by a random direction of the same length.

- ID_run R₂ is +0.06 [−0.13, +0.26] / +0.21 [+0.04, +0.46], against +0.16 / +0.16 for the drift direction.
- RA_all R₂ is +0.16 / +0.21, against +0.09 / +0.05.
- The drift direction is not better than a random direction. The tiny gains are generic covariance inflation, not drift
  correction.

## Checks

- Finite difference vs analytic M′: max relative error 2.3e-4.
- Whitener vs zca: ≤ 2e-12.
- Recomputed vs stored marks: ≤ 1.6e-5.
- Every modified covariance is positive definite (min eigenvalue 1.0 in noise-standardized coordinates).
- Training spike counts match each fit's JSON on all 22 fits.
- **σ_d = 0 (same code path) vs stock Track S decodes, all 16 fits × 2 directions:** state max 3.3e-5; judge
  scores ≤ 3.7e-5 nats/s.
  - The eigenbasis round trip moves component log densities by up to 0.036 nats per spike, as in stage 0 (float32
    eigenbases). That is why all differences are taken against σ_d = 0 through the same path.
- No job ran twice. Decodes are finite and normalized (the harness asserts both).

## Deviations and limits

- **Inner jobs failed on the first launch** because of an import path: `LOG_RATE_EPS_HZ` lives in
  `likelihoods.common` in pkg_main. I fixed the import and reran before any inner number existed.
- **Mid-run, I added per-job claim locks to `run1.sh`** (atomic mkdir) and 6 extra slots on cores 4–15, which had
  gone idle. The control decodes then ran on cores 9–23. The runner log shows no duplicate run.
- **Intervals come from `out/escore_final.json`.** That file includes the control arm. Its bootstrap seed-term draws
  are ordered differently from `escore.json`, which has no control arm, so some intervals differ in the last digit.
  The verdict is identical in both.
- **Limits of the inner choice** (stated in advance in the rule):
  - the inner pairs are adjacent, with no gap;
  - the inner fits have 10% of the training time;
  - the fold pca16 transforms were fitted on all non-held folds, which is Track S's design.
- **Only one session can be tested.** Only SFA03 has early→late fits, and its 57 min session has at most a 40% gap
  (about 23 min). Chronic or multi-day recordings, where real drift reaches several µm, are untested. On those the
  term may still matter, which would need early→late refits (GPU) on a session with measured multi-µm motion.

## What the early→late loss is, if not drift (not tested here)

- The E fits put more mass on non-local states than C: P(NL) 0.62 vs 0.59 while running, 0.34 vs 0.29 while immobile.
  Their marks barely move (median 0.3 µm; amplitude gain changes up to 8–13% on one shank).
- That fits the RS45 cross-epoch finding (`2026-12-08_drift-tracking-marks.md`): there, the loss sat in the place
  fields and rates, not in mark positions.
- A shank-0 gain term or a rate-map refresh would be the targets, but neither is proposed here.

## Files (breeze, `priors/drift_term_el/`)

- `RULE.md`, `RULE.sha256`, `RULE.frozen_at`.
- `scripts/`:
  - `etan.py`: tangent, checks, σ_d stems, inner criterion, random-direction control;
  - `escore.py`: scores, verdict;
  - `emotion.py`: measured displacement per split;
  - `parity.py`;
  - `gen_jobs.py`, `run_slot.sh`, `run1.sh`, `run_all.sh`.
- `out/`:
  - `escore_final.{json,md}`: the reported scores;
  - `escore.{json,md}`: without the control;
  - `motion_splits.json`, `sd0_vs_stock.json`;
  - `tan/*.json`: per-fit tangent checks and the inner criterion;
  - `dec/`: 172 decodes.
- `runs/`: the modified stems, 3.8 GB on disk, rebuildable with `etan.py`.
