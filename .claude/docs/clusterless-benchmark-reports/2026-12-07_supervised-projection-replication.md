# supervised-projection-replication

Agent report copied from `/cumulus/edeno/lowocc/benchmark/priors/projection_replication/AGENT_REPORT.md` (2026-12-07/08). Text is the agent's own.

---

# Replication of the 16-D supervised mark projection (SIR16, replaced) against pca16, K=64

Folder: `/cumulus/edeno/lowocc/benchmark/priors/projection_replication/` (breeze, 2026-12-07 20:25 to 23:15 PST).
Full tables: `tables.md` (and `tables.json`); reproduction checks: `repro.md`; rule: `RULE_prestated.txt`.

## Verdict

**The projection does not replicate under the rule I wrote down before scoring.** Its scores replicate, but it moves
non-local content more than a refit does.

- **Scores: both criteria pass on both sessions.** Identity while running is positive pooled on each session
  (RS58 clearly, SFA03 only just). The rate-adjusted full score is positive on both.
- **Non-local content: fails on both sessions, and on RS58 fold 0 alone.** SIR16 keeps 4–4.5 points fewer of
  pca16's non-local events than the churn reference does. Its non-local MAPs agree with pca16's 7–12 points less
  often than churn's do.

The rule (`RULE_prestated.txt`, written 20:36, before any replication fit finished): SIR16 replicates if, pooled
over folds 0/2/4 on each session separately:
1. identity while running has its 95% interval above 0;
2. the rate-adjusted (gain-adjusted) full score has its interval above 0;
3. content loss is no worse than refit churn. Churn is pca16 K=128 against pca16 K=64, the reference fold 0
   used. "No worse" means both of these intervals reach 0:
   - share of pca16's non-local events kept, SIR16 minus churn;
   - share of jointly non-local bins whose MAPs are within 10 cm, SIR16 minus churn.

## What was run

**Fits.** Five new fits: RS58 60 µV folds 2 and 4, and SFA03 CA1 60 µV folds 0, 2 and 4. RS58 fold 0 is the
existing fit in `clip_information/decoder_test/`; it was not refitted.
- **Settings.** Same as the fold-0 run: `probe_l10` (10 cm prior), K=64, 100 EM iterations,
  `--no-offset --package pr275`, `pilot/evaluate2.py` through `eval/run_queue.sh`.
- **Queue lines.** Identical to the fold-0 SIR16 line except `--feature-dir`, which now points to one folder per
  session.
- **Baselines.** The matched pca16 K=64 fits (`pilot/runs/<ds>/thr60_pca16_probe_l10_f<f>`) used the same
  package, prior and K.

**Features.** `scripts/make_sir_features.py` is a copy of `clip_information/scripts/make_sir_features.py` with only
the output folder changed. Per shank:
- noise-whitened PCA of the clip on the training fold;
- SIR on whitened PCs 1–128 of the training-fold running spikes (speed > 4 cm/s), 8 cm cells with at least 50
  spikes, d=16;
- noise covariance V′ cov_st V.

Held-out spikes are not used to fit the projection; it is only applied to them.

**SFA03 inputs.** SFA03 CA1 already had everything the projection needs: 60 µV clips for all 14 streams,
`noise60.npz` with `cov_st_*`, noise banks, and stored pca16 features. Nothing was built.
- File checks: the cache's sort group 11 maps to `clips_thr60_s10_sg11.npy`, and its size equals 160985 × 28 × 32
  float16. The `s10_sg10`, `s13_sg13` and similar files are older extractions that the indexing does not pick.
- Same shanks and data as the standard tables. All 14 sort groups were fitted (sg 10 and 13 were never in the
  cache). The FT score keeps sg14 and sg15 out of both groups, as in checks2.

**Scoring.**
- **Copies.** Copies of the checks2 / clip_information scripts, with only the output paths changed:
  `ft_decode_ci.py`, `ftscore_ci.py`, `ft_run_ci.py`, `cs_decode_pr.py`, `map_decode_pr.py`.
- **Per-row info.** `rowinfo.py` was used unchanged (it writes to the path it is given).
- **Tables.** `scripts/compare_repl.py` builds them; definitions as `cs_table.py`, `rescore.py` and
  `compare_sir16.py`.
- **Conventions.**
  - Common events: probe_l10 judge, both split directions summed, acausal, nats/s.
  - SFA03 is decoded over the first 300 s of each fold, as standard.
  - Intervals: 10 s block bootstrap, 2000 draws.
  - Pooled values: mean of the three fold estimates, with the interval from the mean of the folds' draws (as
    `rescore.py`).

**Run times and memory (measured).**
- RS58: fits 3083 / 3154 s vs 2776 / 2646 s for pca16. Peak GPU 2.7 GB and RSS 17 GB, the same as pca16.
- SFA03: fits 4608 / 4795 / 7408 s vs 4790 / 4571 / 6390 s. Peak GPU 6.7 GB and RSS 31–44 GB, the same as pca16.
- All exited rc=0. At most 5 GPUs were in use (cap 8; there was never a PAUSE file).
- All locks are released, the tmux session `proj_repl` has ended, and nothing of mine is running.

### Deviations from the brief and the fold-0 run
1. **Smoke test.** I did not wait for the smoke fit (SFA03 fold 0, the largest) to finish before launching the
   other four. I launched them 7 min in, once it was in EM with memory at the pca16 baseline level (4.6 GB GPU,
   22 GB RSS). Runtime was extrapolated from the baselines. The smoke fit then finished normally (87 min).
2. **CPU threads.** `THREADS=4` instead of the runner default 6. The first fit used about 14 cores during its first
   ~90 s of data loading (XLA ignores the thread settings). I then pinned it with `taskset` to 4 cores. Later fits
   were pinned at launch through `scripts/py_pinned.sh` (GPU g → cores 8+4g to 11+4g), and every CPU job was
   pinned to 4 cores at nice 19 / ionice idle. This changes scheduling only.
3. **Writes outside my folder.** `run_queue.sh` creates its lock directories in `eval/gpulock_breeze/`. That is the
   shared cap mechanism, and all of them are removed. Nothing else outside the folder was written.
4. **Placeholder markers.** Two job lists were split to run in parallel. The `.done` files that say "placeholder"
   in `logs/cpu/` mark jobs moved to another list.

## Reproduction checks (measured; `repro.md`)

- **RS58 fold-0 features.** Rebuilt with my copy, they are bit-identical to the stored fold-0 SIR16 file (max abs
  diff 0, all 23 arrays).
- **Stored pca16 recomputed by the feature script.** It matches the stored features to ≤3.2e-5 and the stored noise
  to ≤2.4e-8 on every session and fold. So SFA03's whitening inputs are the same construction as RS58's.
- **pca16 K=64 baselines reproduce their stored scores.** I re-decoded them through my copies (RS58 folds 2/4,
  SFA03 folds 0/2/4).
  - Per-row FT arrays: ≤7.6e-6.
  - Stored `ft_std` summary values: identical to 2 decimals, e.g. RS58 f2 full / identity running / count
    111.32 / 33.65 / 63.50.
  - Count-split `full_g` and `c`: ≤1.3e-6 against checks2's stored files.
  - Per-row own-flat information: within 0.02 nats/s of each fit's JSON.
- **SIR16 re-decodes are self-consistent.** Count-split against the fit's own FT decode: ≤1.5e-5. Per-row info
  against JSON: ≤0.02.
- **The analysis script reproduces the published fold-0 numbers exactly.**
  - Identity while running +9.2 [5.9, 12.0]; gain-adjusted full +3.6 [0.6, 6.3]; raw full +1.0 [−2.2, 3.8].
  - Count −3.7, of which −3.2 is carried by count and −0.5 by location.
  - Own-flat +27.0; events kept 89% vs 93% for churn; MAPs within 10 cm 76.3% vs 81.3%.

## Results: SIR16 − pca16 K=64, paired on the same fold (nats/s, 95% intervals)

### Deciding scores and count split

| measure | RS58 f0 | RS58 f2 | RS58 f4 | **RS58 pooled** | SFA03 f0 | SFA03 f2 | SFA03 f4 | **SFA03 pooled** |
|---|---|---|---|---|---|---|---|---|
| identity while running | +9.2 [5.9, 12.0] | +7.1 [3.9, 10.2] | +9.0 [5.9, 11.9] | **+8.4 [6.6, 10.1]** | +1.1 [−2.1, 4.4] | +0.6 [−2.2, 2.8] | +3.2 [1.7, 4.9] | **+1.7 [0.1, 3.1]** |
| identity while still | +1.5 [−2.1, 5.0] | +4.3 [3.0, 5.5] | +3.1 [1.4, 5.1] | +3.0 [1.6, 4.4] | +0.5 [−2.9, 3.6] | +5.4 [1.3, 9.5] | +2.0 [0.8, 3.0] | +2.6 [0.8, 4.4] |
| rate-adjusted full, all | +3.6 [0.6, 6.3] | +4.4 [2.8, 6.0] | +5.2 [3.5, 7.0] | **+4.4 [3.1, 5.6]** | +3.5 [0.8, 6.2] | +4.0 [1.3, 7.0] | +3.7 [2.6, 5.1] | **+3.8 [2.4, 5.2]** |
| rate-adjusted full, running / still (pooled) | | | | +7.4 [5.6, 9.0] / +2.1 [0.8, 3.4] | | | | +3.2 [1.6, 4.7] / +3.9 [2.1, 5.6] |
| raw full, all | +1.0 [−2.2, 3.8] | +1.6 [−0.1, 3.2] | +2.8 [0.8, 4.7] | +1.8 [0.4, 3.1] | +0.2 [−2.4, 2.6] | +2.4 [0.3, 4.5] | +2.4 [1.4, 3.4] | +1.6 [0.4, 2.8] |
| count part, all | −3.7 | −4.0 | −3.5 | −3.7 [−4.3, −3.2] | −2.3 | −2.4 | −0.5 | −1.7 [−2.6, −1.0] |
| of which carried by count | −3.2 | −2.8 | −2.6 | −2.8 [−3.0, −2.6] | −1.4 | −1.5 | −0.6 | −1.2 [−1.6, −0.8] |
| of which carried by location | −0.5 | −1.3 | −0.9 | −0.9 [−1.4, −0.4] | −0.9 | −0.9 | +0.1 | −0.6 [−1.1, −0.1] |
| location part, running (pooled) | | | | −1.5 [−2.1, −1.0] | | | | −0.1 [−0.6, +0.5] |
| context: pca16 K128 − K64, identity while running | +2.7 | +0.9 | +2.8 | +2.1 [0.7, 3.6] | +3.4 | +2.5 | +3.4 | +3.1 [1.9, 4.2] |
| context: pca16 K128 − K64, rate-adjusted full | +3.3 | +0.3 | +2.4 | +2.0 [1.0, 3.0] | +3.2 | +4.5 | +2.6 | +3.4 [2.5, 4.3] |

Absolute values, SIR16 / pca16, identity while running:
- RS58: 43.9 / 34.7, 40.8 / 33.7, 36.5 / 27.5;
- SFA03: 21.7 / 20.6, 8.9 / 8.3, 20.9 / 17.7.

Rate-adjusted full:
- RS58: 104.6 / 101.1, 91.5 / 87.1, 86.6 / 81.4;
- SFA03: 19.6 / 16.1, 23.7 / 19.7, 17.3 / 13.5.

### Reported, not deciding

| measure | RS58 (f0 / f2 / f4; pooled) | SFA03 (f0 / f2 / f4; pooled) |
|---|---|---|
| own-flat information, all | +27.0 / +22.7 / +24.2; +24.6 [17.2, 31.8] | +35.4 / +29.6 / +16.3; +27.1 [23.2, 31.2] |
| own-flat, running / still (pooled) | +60.1 [50.6, 69.7] / −3.4 [−10.0, 3.3] | +43.7 [37.0, 51.7] / +20.3 [16.3, 24.1] |
| 95% coverage while running, SIR16 − pca16 | +0.003 / +0.011 / +0.006 | −0.028 / −0.012 / −0.013 |
| median MAP error while running (cm), SIR16 vs pca16 | 5.53 vs 5.94, 5.82 vs 6.13, 6.56 vs 6.93 | 7.37 vs 7.25, 7.81 vs 7.71, 9.97 vs 9.86 |

## Non-local content against refit churn (percentage points; churn = pca16 K=128 vs pca16 K=64)

| measure | RS58 pooled: SIR16 | RS58 pooled: churn | SFA03 pooled: SIR16 | SFA03 pooled: churn |
|---|---|---|---|---|
| pca16 non-local events kept (full model, P > 0.8 for ≥ 40 ms) | 89.4% [87.4, 91.1] | 93.8% [92.3, 95.1] | 88.6% [87.5, 89.7] | 92.4% [91.6, 93.2] |
| **SIR16 minus churn, events kept (rule 3a)** | **−4.4 [−6.2, −2.8]** | | **−3.8 [−4.8, −2.8]** | |
| **SIR16 minus churn, non-local MAPs within 10 cm (rule 3b)** | **−7.1 [−8.0, −6.2]** | | **−11.5 [−12.5, −10.5]** | |
| non-local MAPs within 10 cm of pca16's (per fold) | 76.3 / 67.6 / 66.2% | 81.3 / 76.0 / 74.0% | 66.6 / 59.9 / 59.9% | 78.6 / 70.8 / 71.6% |
| median MAP distance (per fold) | 3.0 / 4.2 / 4.2 cm | 3.0 cm each | 4.2 / 6.0 / 6.6 cm | 3.0 cm each |
| ΔP(non-local) while running, full model | −3.6 [−4.4, −2.7] | +0.7 [0.2, 1.3] | −2.3 [−3.0, −1.6] | −1.1 [−1.6, −0.6] |
| ΔP(non-local) at ripple-proxy bins, full model | −1.7 [−3.7, −0.1] | −0.5 [−1.4, 0.5] | −0.9 [−1.7, −0.2] | −0.7 [−1.4, −0.2] |
| ΔP(non-local) in non-local-dominated bins, decoding half only, still / running | −3.5 / −6.6 | −1.0 / −1.0 | −4.4 / −4.6 | −1.4 / −1.9 |

**Common-events score inside pca16's non-local-dominated bins (SIR16 − pca16, pooled).**

| | identity, still bins | identity, running bins | rate-adjusted full, still bins | rate-adjusted full, running bins |
|---|---|---|---|---|
| RS58 | +7.4 [3.6, 12.9] | +10.4 [7.5, 13.3] | +4.7 [1.3, 10.0] | +9.1 [6.4, 11.9] |
| SFA03 | +12.1 [6.4, 18.2] | +3.8 [1.4, 6.0] | +17.2 [11.3, 23.4] | +6.2 [3.7, 8.5] |

**Distance distribution, measured on fold 2, A→B direction.** The map grid is ~3 cm, so churn's median MAP
distance is about one bin.

| | 75th percentile | 90th percentile |
|---|---|---|
| SIR16 | 21 cm | 66 cm (RS58), 98 cm (SFA03) |
| churn | 9 cm | 45 cm (RS58), 65 cm (SFA03) |

The extra disagreement is in the tail: SIR16 more often puts the non-local MAP somewhere else entirely.

## Reading

**Measured.**
- **RS58: the score gain replicates on every fold.** Identity while running is +7.1 to +9.2 per fold. The
  rate-adjusted full score is +3.6 to +5.2 per fold, with every interval above 0.
- **RS58: the count loss is mostly lost rate-tracking.** Of −3.7, −2.8 is carried by count and −0.9 by location.
  The location part (−1.5 while running) is small but nonzero on folds 2 and 4, which fold 0 had not shown.
- **SFA03: the rate-adjusted full gain is the same size (+3.8), but the identity-while-running gain is much smaller
  (+1.7, lower bound 0.1).**
  - Two of three folds include 0.
  - It is below what doubling K with pca16 gives on SFA03 (+3.1).
  - On SFA03 more of the gain is while still: identity +2.6, rate-adjusted full +3.9.
- **Non-local content: SIR16 changes more than churn on every fold and both sessions.**
  - Fewer of pca16's events are kept.
  - Larger non-local MAP jumps.
  - Lower P(non-local), by 2–4 points while running against 0–1 for churn.
- **But in the bins pca16 calls non-local, SIR16 predicts the other shanks better.** This holds on both sessions,
  still and running, all intervals above 0.

**Inferred (not tested).**
- The events-kept and MAP-agreement criteria measure change from pca16, not correctness. The common-events score
  inside the same non-local bins is the correctness check, and it favours SIR16. So "content loss" is more likely
  "content changed, and on the evidence available not for the worse". Under the rule as written, though, the
  change is larger than churn, so it fails.
- On SFA03 the supervised directions add little gain-robust identity information while running. A plausible cause
  is the many near-noise SIR directions on that session (next section). Not tested.

## Caveats

- **The content criterion is strict, and fold 0 alone already fails it.** Fold 0's earlier report had the point
  estimates (89% vs 93% events kept, 76% vs 81% MAPs within 10 cm) but no paired interval against churn.
  The criterion was fixed before the new folds were scored.
- **SFA03 SIR directions are noisier than RS58's.**
  - On sg9 and sg11 the weakest SIR direction is only 11–15% above noise on held-out spikes, in every fold.
    pca16 is weak there too (28–37%).
  - In SFA03 fold 0, sg14 and sg15 (the mains-pickup shanks) have SIR directions whose held-out variance is below
    the noise model (share −0.42 and −0.40), as is sg12 slightly (−0.05).
  - Those two shanks are outside both FT groups. They do enter own-flat information and the full-model
    P(non-local) and events.
- **SFA03 identity while running passes rule 1 only marginally** (lower bound +0.1).
- **Single judge.** Only the probe_l10 judge was tabulated. The mark-GLM judge values are in the per-row FT files
  but were not summarised.
- **Pooled intervals treat folds as independent**, as `rescore.py` does.
- **The churn reference changes package as well as K** (K=128 used `pr275_emcost`), as at fold 0.
- **Different time spans.** SFA03 common-events scores cover the first 300 s of each fold. Own-flat information,
  P(non-local) and events cover the whole held fold (687 s).

## Files

- `features/<session>/thr60_sir_f<fold>.npz|json`: SIR16 features with per-shank checks.
- `runs/<session>/thr60_sir16_probe_l10_f<fold>.*`: the fits.
- `ft/`, `ft_std/`, `count_split/`, `rowinfo/`: per-row scores, count-split, MAP and own-flat files. This includes
  pca16 K=64 / K=128 MAP and rowinfo files for the folds that lacked them.
- `tables.md` / `tables.json`, `repro.md`, `RULE_prestated.txt`.
- `scripts/`: the feature copy, the scoring copies, runners, job lists, `compare_repl.py`, `repro_check.py`.
- `logs/`: logs for every job.
