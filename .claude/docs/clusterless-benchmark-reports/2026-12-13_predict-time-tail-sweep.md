# Predict-time heavy tails for the probe mixture: ν = 5, 10, 20 on folds 0/2/4 (2026-12-12/13)

Status: finished.
- **Verdict: no arm passes the frozen rule.** All three pass the clean-cost and content criteria and fail the
  dead-contact criterion.
- ν = 5 misses in one cell: SFA03 under the probe judge removes 26.9% of the loss against the 30% needed.
- CPU only: 120 decode jobs, 17.1 core-lane hours. 4 lanes of 6 threads on breeze cores 56–79, 18:44–23:04 PST.
  **GPU-h: 0.** No refits; the package was not changed.
- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/defensive_background/` (`TAIL_RULE.md`, `TAIL_FREEZE.txt`,
  `out/tail_*`).
- Follows `2026-12-12_defensive-background-screen.md`. There, t5 on fold 0 cut 30–52% of the dead-contact loss and
  improved clean scores, but failed a count-based content check.

## Setup

- **Model.** Every A-group electrode's stored Gaussian probe mixture (K=64 pca16 probe_l10, fit seeds 0/1/2) is
  evaluated at predict time with the package's heavy-tailed factored density, tail_df = ν. The fitted parameters
  are used as the scales. Arms t5, t10, t20 against the default (Gaussian).
- **Data.** RS58 `rs58_06_r3` and SFA03 `sfa03_0904_08_r4_ca1`, folds 0/2/4, both split directions.
- **Stresses.** clean, dead_noise:1, drift:10, driftc:10, line:70, transient:2.
- **Reuse.** t5 fold 0 is the earlier screen's decodes. The default is Track S's stored decodes, plus driftc reruns,
  which reproduce stored decodes to 1e-6.
- **Freeze.** The rule was frozen at 18:44:03 PST, before any new decode. sha256 of the rule and all scoring,
  decoding and runner scripts are in `TAIL_FREEZE.txt`; they were re-checked OK before scoring.
- **Seen before the freeze:** the t5 fold 0 results. **Not seen:** anything for t10, t20, or t5 on folds 2/4.

### Rule (folds 0/2/4 pooled; both sessions)

- **(a) Dead contact** (as before). Remove ≥ 30% of the default's dead k = 1 ID_run loss, with the gain's 95%
  interval above 0 and the RA_all gain ≥ 0. Judges: probe_l10 and kde6.
- **(b) Clean cost** (as before). arm − default ≥ −seed spread, for ID_run and RA_all, probe_l10 and kde6.
- **(C) Are the events lost under heavier tails real replay?**
  - A default event (Track S definition) is *lost* if no row of it falls inside any arm event of the same seed.
  - Per lost event and judge j: dE_j = Σ over its rows of (id_j[arm] − id_j[default]). This is the judged change
    when the arm's decode replaces the default's on those rows. The judges use group-B spikes the decoder never
    sees: the probe-mixture judge, the 6 cm KDE judge and the curated-unit judge (cur_glm).
  - If the lost events were real content, the judges would prefer the default there (dE < 0). If they were noise,
    the judges would be indifferent or prefer the arm.
  - E = Σ dE over lost events, mean over seeds. Seed churn is the same quantity between fit seeds of the default
    (6 ordered pairs).
  - **(C1)** all lost events and **(C2)** remote lost events (default MAP ≥ 20 cm from the animal). For each of the
    3 judges, E_arm ≥ min(0, E_churn). A cell fails only if, in addition, E_arm's 95% event-resampling interval lies
    entirely below 0.
  - The number of lost events is not a criterion.
- **Change before the freeze.** I first wrote C as E_arm ≥ E_churn. A test on the already-scored bg01 arm showed
  churn's lost events have *positive* E: the judges prefer the decode that drops them. That form would therefore
  fail an arm that drops judge-neutral noise, so I changed it to min(0, E_churn). This is recorded in `TAIL_RULE.md`.

## Verdict (folds 0/2/4)

| arm | (a) dead k=1 loss removed: RS58 probe / kde6, SFA03 probe / kde6 | (b) clean | (C1)/(C2) content | result |
|---|---|---|---|---|
| t5 | **35.0% / 41.9%, 26.9% / 41.9%** | pass (clean improves) | pass, all 12 cells | FAIL: SFA03 probe < 30% |
| t10 | 26.3% / 28.5%, 28.4% / 38.5% | pass | pass | FAIL (3 cells) |
| t20 | 17.6% / 18.7%, 25.3% / 30.8% | pass | pass | FAIL (3 cells) |

- **Default loss** (ID_run, 3 folds × 3 seeds), nats/s:
  - RS58: −196 [−224, −170] / −282 [−320, −244];
  - SFA03: −47.7 [−56.6, −39.2] / −50.0 [−61.7, −39.9].
- **t5 gain on the failing cell:** +12.8 [+7.7, +18.2]. It is clearly positive but short of 30%.
- **t5 cut per fold**, probe / kde6:
  - RS58: 39 / 43, 41 / 48, 22 / 32%;
  - SFA03: 30 / 52, 23 / 40, 26 / 27%.
  - The SFA03 probe-judge shortfall holds on every fold, so it is not one bad fold.
- Seeds are pooled with a seed term in the intervals.

## Results

### 1. Clean data: heavier tails improve every clean score, more at lower ν

Arm − default, clean, nats/s [95%]:

| | ID_run probe / kde6 / cur_glm | RA_all probe / kde6 / cur_glm | ID_imm probe / kde6 / cur_glm |
|---|---|---|---|
| RS58 t5 | +1.1 / +5.8 / +1.8 | +1.6 / +4.8 / +2.6 | +2.1 / +6.1 / +4.0 |
| RS58 t10 | +1.2 / +5.0 / +1.6 | +1.5 / +4.1 / +2.3 | +1.7 / +4.8 / +3.1 |
| RS58 t20 | +1.2 / +3.9 / +1.7 | +1.3 / +3.0 / +2.0 | +1.2 / +3.3 / +2.1 |
| SFA03 t5 | +1.0 / +3.1 / +3.2 | +0.7 / +1.3 / +2.3 | −0.2 / +0.4 / +0.7 |
| SFA03 t10 | +0.9 / +2.6 / +2.7 | +0.6 / +1.1 / +2.0 | −0.1 / +0.3 / +0.5 |
| SFA03 t20 | +0.7 / +1.9 / +2.0 | +0.5 / +0.8 / +1.5 | −0.1 / +0.2 / +0.4 |

- For comparison, the default's seed spreads are 0.4–1.2 nats/s.
- Most intervals exclude 0. Exceptions: SFA03 under the probe judge (e.g. t5 ID_run +1.0 [−0.6, +2.3]), and SFA03
  immobile identity, which is about 0 throughout.
- **KDE-vs-mixture gap on clean data** (ID_run, KDE − mixture):
  - RS58, probe judge: −116.6 → −117.7 with t5 (mixture lead slightly larger).
  - SFA03, kde6 judge: +9.8 → +6.7 (gap narrows).

### 2. Stresses: t5 removes most of the drift loss on RS58 and a quarter to two fifths of the dead-contact loss

t5 gain, ID_run probe / kde6, nats/s, with the share of the default's loss removed:

| stress | RS58 | SFA03 |
|---|---|---|
| dead k=1 | +68.7 / +117.8 (35% / 42%) | +12.8 / +20.9 (27% / 42%) |
| drift 10 | +26.9 / +44.5 (73% / 74%) | +9.9 / +13.0 (19% / 19%) |
| driftc 10 | +27.0 / +43.0 (76% / 75%) | +7.7 / +10.7 (18% / 18%) |
| line 70 µV | −0.9 / +1.0 | −1.4 / +1.0 (RA_all probe −4.5 [−6.8, −2.4]) |
| transient 2/s | +1.4 / +1.6 (56% / 54%) | −0.2 / +0.2 |

- All gains fall monotonically with ν: t20 keeps about half of t5's gain.
- The curated-unit judge agrees: dead k=1 t5 +92.5 (RS58) and +14.7 (SFA03).
- **Against the KDE under dead k=1** (Track S 3-fold numbers, RS58): the mixture's ID_run under the stress goes from
  −196 to about −127 with t5. The KDE's is about −111 under the probe judge (−85 under kde6, against about −164
  for t5).
- So t5 closes most of the dead-contact difference to the KDE under the probe judge, but not under the KDE-family
  judge. This compares across studies with the same folds and seeds and is approximate.

### 3. Content: the events lost under heavier tails are not real replay by the independent judges

Sums over 3 folds × 2 splits, mean over seeds. E in nats, [95% event-resampling interval]:

| | lost n (≥ 2-of-3-judge supported) | median dur | E probe | E kde6 | E cur_glm | remote lost n | remote E probe / kde6 / cur_glm |
|---|---|---|---|---|---|---|---|
| RS58 churn | 184.7 (76.2) | 52 ms | +132.6 | +71.9 | +298.2 | 60.3 | +82.8 / +80.7 / +155.7 |
| RS58 t5 | 227.7 (89.3) | 52 ms | +187.1 [+150, +224] | +227.5 [+183, +275] | +447.2 [+386, +511] | 59.7 | +84.5 / +120.3 / +169.6 |
| RS58 t10 | 174.3 (67.7) | 50 ms | +124.3 | +147.0 | +273.5 | 48.7 | +58.9 / +80.3 / +101.5 |
| RS58 t20 | 121.3 (48.0) | 48 ms | +72.4 | +79.4 | +140.6 | 33.3 | +29.4 / +41.5 / +43.5 |
| SFA03 churn | 224.5 (103.8) | 51 ms | +79.0 | +76.1 | +128.0 | 118.7 | +62.5 / +75.4 / +98.0 |
| SFA03 t5 | 258.0 (115.0) | 50 ms | +176.8 [+140, +219] | +129.5 [+100, +162] | +205.6 [+166, +250] | 109.0 | +110.3 / +104.1 / +133.2 |
| SFA03 t10 | 204.7 (89.0) | 48 ms | +110.6 | +81.7 | +136.7 | 87.7 | +72.3 / +67.6 / +93.1 |
| SFA03 t20 | 149.7 (67.0) | 46 ms | +52.9 | +39.2 | +66.0 | 63.0 | +32.6 / +30.8 / +39.2 |

- **Every interval is far above 0, for all three judges, all events and remote events.** Where the tails drop a
  default event, the independent shanks are better explained by the arm's decode. This includes the curated units,
  which share no modelling with the decoder. The dropped events are therefore not supported content by these judges.
- **The same holds for events that differ between fit seeds** (churn E > 0). Short non-local events that are not
  reproducible across seeds are, on average, contradicted by the held-out shanks.
- **Remote content:**
  - t5 drops about as many remote events as churn (RS58 59.7 vs 60.3, SFA03 109 vs 119); t10 and t20 drop fewer.
  - The extra losses are mostly near events: t5 RS58 168 near lost vs churn 124.
- **Gained events.** t5 adds 82 (RS58) and 87 (SFA03) events of its own.
  - On their rows the judges mildly prefer the default: probe −60.6, cur_glm −96.4 on RS58; kde6 +31.2.
  - The net lost + gained evidence is positive under every judge: RS58 +127 / +259 / +351, SFA03 +169 / +134 / +191.
- **Event counts and P(NL).** t5 has 5–8% fewer clean events (RS58 2799–2820 → 2563–2636 per seed, SFA03
  3297–3347 → 3154–3184). Mean P(NL) while running falls 0.623 → 0.603 (RS58) and 0.567 → 0.541 (SFA03). Under this criterion
  the lower count is a removal of judge-contradicted events, not lost replay.
- The earlier count-based check (`RULE.md` (c)), which t5 failed on fold 0, measured the number of supported
  events lost. It did not measure whether the independent judges preferred keeping them.

## Reading

- **Heavier evaluation tails on the stored Gaussian fits are a free clean improvement.**
  - It holds on two sessions, both judge families and the curated judge.
  - It removes 73–76% of the 10 µm drift loss on RS58 (18–19% on SFA03) and 27–42% of the unrecognised dead-contact
    loss.
- **The cost is short (about 50 ms) non-local events,** which the held-out shanks contradict.
- **Under the frozen 30% bar it fails, by one cell** (SFA03, probe judge, 26.9% [+7.7, +18.2 nats/s gain]).
- **This contradicts the earlier fit-time result** (Student-t components fitted by EM cost 7.2, or 15–38 nats/s).
  Keeping the Gaussian EM solution and only widening the evaluation tails behaves differently. Why is inferred, not
  tested: the EM fit with tails changes the component layout.
- **How it acts (inference):** the tails bound each spike's evidence against components it is far from. This flattens
  evidence between components (the H7 result in the screen: t5 cut dead-contact far-dominated windows by 0.08–0.13,
  backgrounds by ≤ 0.08). It does not need the spike to be atypical everywhere.

## Decisions for you

1. No arm passes. Under the frozen rule nothing is recommended.
2. **The only thing between t5 and a pass is the 30% bar on SFA03 under the probe judge.** On that cell, t5 removes
   23–30% per fold. Whether 27% is enough is your call. I would not relax the rule after seeing the result.
3. **Possible follow-ups (not run):**
   - ν between 3 and 5 (the package needs ν > 3): ν = 4 is the natural next point, and the trend says it would cut
     more of the stress loss. It needs a new frozen rule; CPU about 5 h on 4 lanes.
   - A package option to override tail_df at predict time. A code change, not a default change; your decision.
   - A check of whether the clean gain survives on the other Track S sessions (rs64, jacob, rn2, bravelu): CPU,
     about 2–3 h for t5.

## Caveats

- **"Real replay" here means supported by held-out shanks** under these three judges. All three judges are fitted
  mostly on running-dominated training data. There is no ground truth for short events, so a judge could miss real
  but brief replay. The curated-unit judge gives the same answer as the two model judges.
- The t5 fold 0 results were seen before this rule was frozen (stated in the rule). t10, t20 and t5 folds 2/4 were not.
- t5/t10/t20 are not fitted models. They are Gaussian EM parameters evaluated as Student-t scales. The density stays
  normalized.
- Intervals are 10 s block bootstrap plus a seed term for (a) and (b), and event resampling for (C). Point estimates
  decide, as frozen.
- The KDE comparison in result 2 combines Track S's KDE deltas with this study's mixture deltas (same folds and
  seeds, KDE borrows the seed term). It is approximate.

## Files (breeze, `priors/defensive_background/`)

- **Rule and freeze:** `TAIL_RULE.md`, `TAIL_FREEZE.txt` (sha256: rule, `scripts/tcontent.py`, `tverdict.py`,
  `bgscore.py`, `bgdec.py`, `run_tail.sh`, `lib.sh`).
- **Results:** `out/tail_f024.json` and `out/tail_tables_f024.md` ((a), (b), every stress and judge),
  `out/tail_content_f024.json` ((C), gained events, per-comparison values), `out/tail_verdict_f024.md`.
- **Per fold:** `bgscore.py --folds <f> --arms t5 --labels dead_noise_1`.
- **Decodes** in `out/dec/`; runner log `logs/runner.log`.
