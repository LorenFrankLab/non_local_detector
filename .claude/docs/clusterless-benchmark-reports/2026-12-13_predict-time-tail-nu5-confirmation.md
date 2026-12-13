# Predict-time ν = 5 on four more Track S sessions (RS64, Jacob, BraveLu, RN2), 2026-12-13

Status: finished.
- **Verdict: FAIL against the frozen rule.**
  - Only 1 of 4 sessions (BraveLu) improves on all four clean cells; the rule needs 3.
  - RS64 has a MINUS cell: RA_all under the probe judge, −1.2 [−2.3, −0.2] nats/s.
  - The content criterion passes on all 16 cells.
- **The clean gain seen on RS58 and SFA03 does not generalise.**
  - Clear on one tetrode session (BraveLu, +1.9 to +2.5 nats/s on every cell).
  - About zero on Jacob.
  - Mixed on RS64 and RN2: up under the KDE-family judge, flat or down under the probe-mixture judge.
- The stress gains do generalise: t5 removes 20–54% of the dead-contact loss on every session, though less often than
  on RS58/SFA03.
- CPU only: 18 decode jobs, 1.96 lane-hours. 3 lanes of 6 threads on breeze, cores 9–14, 15–20 and 72–77, 05:00:42–05:41:03 PST,
  plus scoring on one core. All runs were niced (`nice -n 19 ionice -c3`).
- **GPU-h: 0.** No refits, no package changes, no commits.
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/defensive_background/` (`NU5_RULE.md`, `NU5_FREEZE.txt`,
  `out/nu5_*`).
- Follows `2026-12-13_predict-time-tail-sweep.md`. There, t5 improved every clean score on RS58 and SFA03 but missed
  the 30% dead-contact bar on one cell.

## Setup

- **Model.** Track S's stored Gaussian K=64 probe mixtures (pca16, fit seed 0), evaluated at predict time with
  `tail_df = 5`. The fitted parameters are used as scales; background stays at the default.
- **Arms.** t5 against the default, which is Track S's stored decodes (linked, not re-run). Earlier, my default
  decode reproduced the stored decodes to ≤ 1e-6.
- **Sessions.**
  - Probes: `rs64_0703_01_r1_ca1`, `jacob_0618_02_r1`.
  - Tetrodes: `bravelu_0505_01_r1_hf`, `rn2_1108_01_r1`.
  - Folds 0 and 2, both split directions. Jacob fold 0 seed 1 was also decoded, for churn and a descriptive replication.
- **Judges:** the session's probe_l10 and kde6 judges. None of these sessions has a curated-unit judge.
- **Stresses** (description only): dead_noise k=1, drift 10 µm (probes only), line 70 µV, transient 2/s.
- **Freeze.** The rule was frozen at 2026-12-13 05:00:32 PST, before any decode for these sessions.
  - `NU5_FREEZE.txt` holds the sha256 of the rule and of every scoring, decoding and runner script.
  - Re-checked OK before scoring.
  - 18/18 decode markers, no FAIL lines.
  - Every t5 clean decode differs from the stored default, as expected for the arm.

### Rule (verbatim essentials, `NU5_RULE.md`)

Paired arm − default per 10 s block, mean over folds 0/2, 2000-draw block bootstrap.

1. A session **IMPROVES** iff all 4 clean cells have 95% intervals above 0. The cells are ID_run and RA_all, each under
   probe_l10 and kde6.
2. A session is **MINUS** iff any of those cells has its interval below 0.
3. **Content (clean).** The lost-event evidence E_j is defined as in `TAIL_RULE.md` C.
   - Same-fold seed churn does not exist, so the threshold is 0 (at least as strict as min(0, churn)).
   - A cell (session × judge × {all, remote}) fails iff E < 0 and its event-resampling interval lies entirely below 0.
4. **PASS** iff ≥ 3 sessions IMPROVE, none is MINUS, and no content cell fails.

- **Stated limitation, from the rule.** There is one fit seed, so there is no seed term. Whether a gain holds across
  fits is tested only descriptively, on Jacob fold 0.

## Verdict

t5 − default on clean data, nats/s [95%]:

| group | session | ID_run probe | ID_run kde6 | RA_all probe | RA_all kde6 | session result |
|---|---|---|---|---|---|---|
| probe | RS64 | −0.8 [−2.6, +0.5] | **+4.4 [+2.3, +6.3]** | **−1.2 [−2.3, −0.2]** | +1.8 [−0.1, +3.5] | MINUS |
| probe | Jacob | +0.0 [−0.2, +0.3] | +0.2 [−0.0, +0.5] | +0.1 [−0.0, +0.3] | +0.2 [−0.0, +0.4] | no change |
| tetrode | BraveLu | **+2.5 [+1.8, +3.3]** | **+2.4 [+1.6, +3.5]** | **+1.9 [+1.5, +2.3]** | **+2.1 [+1.6, +2.7]** | IMPROVES |
| tetrode | RN2 | −1.2 [−3.4, +0.7] | +0.4 [−1.4, +1.9] | −0.3 [−1.0, +0.5] | **+2.3 [+1.7, +3.1]** | no change |

- **Result:** 1 of 4 sessions improves (≥ 3 needed); there is a MINUS cell (RS64); content passes. **FAIL.**
- **Immobile identity** (ID_imm, reported, not in the rule), probe / kde6:
  - RS64: −3.1 [−5.3, −1.3] / −3.7 [−7.3, −0.7], both below 0.
  - Jacob: +0.2 / +0.2.
  - BraveLu: +1.9 / +2.8.
  - RN2: −2.6 [−4.5, −0.8] / +1.1.
- **Per fold** (fold 0 / fold 2; descriptive):
  - BraveLu: all four cells above 0 on both folds (+1.4 to +3.5).
  - RS64:
    - kde6 ID_run gains on both folds: +5.0 [+1.3, +8.0] / +3.8 [+2.1, +5.8].
    - The probe-judge RA_all loss comes from fold 2 (−2.0 [−3.5, −0.6]); fold 0 is −0.4 [−2.0, +0.9].
  - RN2: kde6 RA_all gains on both folds (+1.0 / +3.7). The probe-judge ID_run is −2.4 [−6.1, +0.3] / +0.1.
  - Jacob: within ±0.3 on both folds.

## Results

### 1. Clean data: the RS58/SFA03 gain appears on one of four sessions

- **Probes.**
  - RS64: the judge families disagree. kde6 gains on running identity (+4.4); the probe-mixture judge loses on RA_all
    (−1.2) and both lose on immobile identity.
  - Jacob: no change (|Δ| ≤ 0.2 nats/s). The fold 0 two-seed replication (seeds 0 and 1 pooled, seed term
    included) agrees:
    - ID_run −0.1 [−0.4, +0.2] / +0.3 [−0.1, +0.7];
    - RA_all +0.1 [−0.1, +0.4] / +0.2 [−0.1, +0.5];
    - for scale, the default's seed spread there is 0.1–0.7 nats/s.
- **Tetrodes.**
  - BraveLu: improves on all six cells (+1.9 to +2.8).
  - RN2: improves only RA_all under kde6 (+2.3). The probe-mixture judge is flat or negative (ID_imm −2.6).
- **Judge-family pattern.** Where the result is mixed, the KDE-family judge favours t5 and the probe-mixture judge does
  not. The probe judge is closer to the decoder's own model class. The disagreement means the heavier tails help
  explain the held-out shanks under a broad KDE but not under a sharp mixture. On RS58 and SFA03 both families
  agreed.
- **Comparison with RS58/SFA03** (3 folds × 3 seeds there):
  - RS58 t5: ID_run +1.1 / +5.8, RA_all +1.6 / +4.8.
  - SFA03 t5: +1.0 / +3.1 and +0.7 / +1.3.
  - BraveLu's gain is of similar size. RS64's kde6 gain also is, but its probe-judge result has the opposite sign.

### 2. Content: the events t5 drops are contradicted by the held-out shanks on every session

Clean, sums over folds 0/2 × both splits, seed 0. E in nats, [95% event-resampling interval]:

| group | session | default events → t5 | lost n (≥ 2-judge supported) | median dur | E probe | E kde6 | remote lost n | remote E probe / kde6 |
|---|---|---|---|---|---|---|---|---|
| probe | RS64 | 3376 → 3185 (−5.7%) | 265 (87) | 50 ms | +215 [+129, +308] | +371 [+254, +512] | 170 | +192 [+113, +280] / +355 [+234, +491] |
| probe | Jacob | 1190 → 1151 (−3.3%) | 71 (22) | 58 ms | +13.8 [+4.3, +23.4] | +7.9 [−2.4, +19.1] | 57 | +11.5 [+2.4, +20.6] / +8.7 [−0.9, +19.6] |
| tetrode | BraveLu | 2590 → 2510 (−3.1%) | 157 (52) | 50 ms | +155 [+78, +255] | +148 [+59, +264] | 42 | +111 [+48, +196] / +134 [+55, +242] |
| tetrode | RN2 | 3287 → 3184 (−3.1%) | 139 (36) | 50 ms | +50.5 [+20.0, +83.4] | +51.8 [+26.7, +81.4] | 93 | +47.3 [+20.8, +76.8] / +51.7 [+28.1, +78.7] |

- **All 16 cells have E > 0,** so the content criterion passes. Where t5 drops a default event, the independent
  shanks are better explained by t5's decode. The same held on RS58 and SFA03.
- **Jacob churn** (fold 0, seed 0 vs seed 1, reference only):
  - 60.5 lost events, E +7.4 / +12.8 (remote +7.3 / +10.5).
  - On the same fold, t5 loses 41 events with E +4.4 / +3.3.
  - So on Jacob, t5 changes fewer events than a refit with another seed.
- **Gained events (not in the rule, sign as for lost: arm − default on the gained events' rows).** These are mixed, and
  on RN2 they reverse the net picture.

  | session | gained n | E probe | E kde6 | net lost + gained, probe / kde6 |
  |---|---|---|---|---|
  | RS64 | 110 | −88.4 | −52.5 | +127 / +318 |
  | Jacob | 43 | −6.4 | −4.3 | +7.4 / +3.6 |
  | BraveLu | 99 | +14.9 | +44.8 | +169 / +193 |
  | RN2 | 111 (76 remote) | −96.7 | −107.4 | **−46 / −56** |

  - On RN2, the events t5 adds (mostly remote: remote gained E −89.8 / −105.2) are contradicted by both judges more
    strongly than the dropped events are. So the net change in non-local events on RN2 goes against t5.
  - This is outside the frozen rule, which tests only lost events. I report it because it changes the reading.
- **Mean P(NL) while running:** RS64 0.598 → 0.580, Jacob 0.537 → 0.528, BraveLu 0.524 → 0.509, RN2 0.684 → 0.684.
  P(No-Spike) is unchanged (≤ 0.001).

### 3. Stresses (description only): t5 cuts part of every dead-contact loss; drift and line results are mixed

t5 gain, ID_run probe / kde6, nats/s, with the share of the default's loss removed:

| stress | RS64 (probe) | Jacob (probe) | BraveLu (tetrode) | RN2 (tetrode) |
|---|---|---|---|---|
| dead k=1 | +25.1 / +38.8 (22% / 44%) | +7.5 / +6.5 (54% / 44%) | +107.0 / +111.8 (27% / 29%) | +28.8 / +22.1 (21% / 20%) |
| drift 10 µm | −0.2 / +21.3 (0% / 35%); RA_all probe −12.3 [−17.9, −7.2] | +1.6 / +2.6 (30% / 36%) | n/a | n/a |
| line 70 µV | +6.8 / +14.7 (70% / 76%) | −0.2 / +2.6 (−2% / 31%) | +5.8 / +5.1 (65% / 105%) | +8.0 / +4.1 (29% / 18%) |
| transient 2/s | +2.9 / +1.9 (26% / 22%) | +1.1 / +0.7 (50% / 48%) | −0.7 / −0.7 (interval spans 0) | −0.4 / −0.7 (kde6 [−1.2, −0.2]) |

- **Default dead k=1 losses** (ID_run probe / kde6):
  - RS64 −112 / −89;
  - Jacob −13.9 / −14.7;
  - BraveLu −403 / −388;
  - RN2 −135 / −109.
- Every dead-contact gain interval is above 0.
- **Against the earlier frozen 30% bar** (RS58/SFA03 rule, not applied here), only Jacob clears it under both judges.
  RS64's probe-judge cut, 22%, is below SFA03's 26.9%.
- **Drift on RS64:** t5 removes none of the probe-judge running loss and costs RA_all 12.3 nats/s under the probe
  judge. On RS58 it removed 73–76% of the drift loss. Jacob's drift cut (30–36%) is closer to SFA03's (18–19%).
- **Line noise:** t5 helps on three sessions (RS64, BraveLu, RN2). On SFA03 and RS58 it was about zero or slightly
  negative.
- The Jacob fold 0 two-seed replication gives the same stress pattern: dead k=1 49–60%, drift 33–57%, line about 0
  (intervals span 0).

## Reading

- **ν = 5 at predict time is not a general clean improvement.**
  - It improves BraveLu about as much as RS58 and SFA03.
  - It does nothing measurable on Jacob, where t5 alters fewer events than a refit with a new seed does.
  - On RS64 and RN2 the two judge families disagree, and on RS64 the probe-mixture judge records a loss (RA_all −1.2,
    ID_imm −3.1).
  - So the RS58/SFA03 result was not representative of Track S's sessions.
- **The robustness side is more consistent:** every session loses less under a dead contact.
  - Line noise and transients help on some sessions and not others.
  - Drift on RS64 under the probe judge goes the wrong way.
- **Content.** The frozen lost-event criterion passes everywhere. On RN2, however, the events t5 *adds* are
  contradicted more strongly than the dropped ones, so "t5 trims judge-contradicted events" does not hold for RN2's
  net change.
- Probes and tetrodes do not separate cleanly: one tetrode session improves and one is mixed. One probe session is
  mixed with a minus cell, and one shows no change.

## Decisions for you

1. Under the frozen rule, t5 is not recommended as a clean-data change. Together with the tail sweep, nothing in this
   line passes.
2. If the dead-contact benefit alone is of interest, it would need its own pre-stated rule, weighed against the RS64
   probe-judge clean and drift costs. I would not reuse this result to argue for t5 after the fact.
3. **Not run, possible next steps:**
   - Seeds 1/2 for RS64 and RN2: tests whether the mixed sign is fit-specific. CPU, about 1.5 lane-hours.
   - A look at the RN2 gained remote events: where they fall, and which electrodes drive them. CPU, minutes.

## Caveats

- **One fit seed.** Arm and default share the fit, so the paired difference has no seed variance. But whether the
  gain or loss holds for another fit is tested only on Jacob fold 0, where both are about zero. RS58/SFA03 had 3 seeds
  and a seed term.
- **Folds 0 and 2 only.** RS58/SFA03 used 0/2/4.
- **No curated-unit judge** on these sessions. On RS58/SFA03 it agreed with the two model judges; here the two model
  judges disagree on two sessions, and nothing breaks the tie.
- **"Contradicted by the held-out shanks"** means a lower judged identity under these two judges. Both are fitted
  mostly on running-dominated data, and there is no ground truth for short events.
- **The descriptive table script was copied.** `bgtable.py` hard-codes the curated judge and failed on these sessions.
  The descriptive tables come from a copy, `scripts/nu5table.py`, with the judge list set to probe_l10 and kde6. The
  frozen verdict path (`bgscore.py`, `tcontent2.py`, `nu5verdict.py`) is unchanged.
- **Empty-mean warning.** `bgscore.py` emitted a NumPy "mean of empty slice" warning. This is consistent with the
  drift label being absent on the two tetrode sessions, which the tables show as "default missing". No other scored
  value is NaN.

## Files (breeze, `priors/defensive_background/`)

- **Rule and freeze:** `NU5_RULE.md`, `NU5_FREEZE.txt`.
- **Verdict and scores:** `out/nu5_verdict_f02.md`, `out/nu5_f02.json`, `out/nu5_tables_f02.md`.
- **Content:** `out/nu5_content_f02.json` (lost, gained, remote/near, intervals, Jacob churn).
- **Jacob fold 0 two-seed:** `out/nu5_jacob_f0_s01.json`, `out/nu5_tables_jacob_f0_s01.md`,
  `out/nu5_content_jacob_f0_s01.json`.
- **Per fold:** `out/nu5_perfold_f0.json`, `out/nu5_perfold_f2.json`.
- **Scripts:**
  - `scripts/run_nu5.sh` (decodes);
  - `scripts/score_nu5.sh`, `scripts/score_nu5_perfold.sh` (scoring);
  - `scripts/nu5table.py` (descriptive tables).
- **Decodes:** `out/dec/<session>/f<fold>/<split>/t5_s{0,1}__*.npz`.
- **Logs:** `logs/runner.log`, `logs/score_nu5*.log`.
