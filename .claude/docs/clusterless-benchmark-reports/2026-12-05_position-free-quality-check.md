# Position-free fit-time quality check for clusterless mark mixtures: calibration on known cases

Agent `artifact_audit`, 2026-12-05. Dir `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/quality_check/`,
tmux `quality_check` on breeze (cores 88-91, nice 19, CPU only; zephyr was loaded by the user's jobs). Inputs: the 30
pilot fits pca16 probe_l10 (thr60 and thr100, folds 0/2/4) of SFA03 PFC, James PFC, RS58, SFA03 CA1 and j16, their
training spikes and fitted mark mixtures only. No position, speed or other covariate enters any statistic. About 1.2 h of
wall time on 4 cores (about 4 core-hours), most of it the chunk-out refits.

## Recommended rule

Per electrode group, using only the fit's training spikes and its fitted mark mixture:
- **Transient rule.** Warn for a 60 s block when too many of its spikes lie beyond the group's in-sample 99.9th
  percentile of Mahalanobis distance to their best component (binomial upper-tail p < 1e-8 against the 0.001 base rate).
- **Sustained rule.** Warn for the whole group when, across 5-min blocks, the interquartile range of the block-median
  mark log density reaches 1.75 nats/spike or more, or the busiest and quietest blocks differ in spike rate by e^1.3
  (3.7x) or more.

Both together cost 2-36 s per fit (median 7 s; the fits take 560-18,500 s), with zero false alarms on the clean
recordings. I recommend shipping it as one fit-time warning. The transient part has a wide margin. The sustained part
should be worded as "check this group": its margin over clean data is thin and it is calibrated on 5 sessions.

## Statistics computed (`scripts/qc_stats.py`, `qc_stats2.py`)

Time is cut into 30 s units; each unit keeps up to 600 random training spikes per group. Blocks of 60, 120 and 300 s
are unions of units, and need at least half their time in the training mask. Per spike: in-sample mark log density;
squared Mahalanobis distance d2 to the best component; log density under leave-block-out weights (component weights
re-estimated from the other blocks' responsibilities, no refit); log density under a mark-only Gaussian mixture refitted
without the spike's fifth of the session (sklearn, 32 components; the "chunk-out refit"). Per block and group:
- `d_logdens`, `d_lbw`, `d_cv`: block median minus the group reference, for the three log densities;
- `out999`: share of spikes with d2 above the in-sample 99.9th percentile, and `out_p` (-log10 binomial tail p);
- `ext999` / `ext_p`: the same for |peak amplitude| above the training 99.9th percentile;
- spike-rate ratio, mean shift, and noise-corrected mean shift.

Labels: James PFC blocks in the first 120 s = bad; SFA03 PFC sg16-19 = bad (a group-level change); SFA03 PFC sg21-23,
James after 120 s = clean. The false-alarm (FA) set is RS58, SFA03 CA1 and j16, every group, both thresholds, all three
folds. SFA03 CA1 sg12/14/15 (missing or dropped contacts, line pickup) are reported separately as "special".

## Hit / miss / false-alarm tables

### Transient rule: out_p >= 8 on 60 s blocks

| set | flagged shank-blocks | flagged shank-fits |
|---|---|---|
| FA set: RS58 | 0 / 1,056 | 0 / 66 |
| FA set: SFA03 CA1 | 0 / 3,032 | 0 / 66 |
| FA set: j16 | 0 / 1,579 | 0 / 85 |
| SFA03 CA1 special (sg12/14/15) | 0 / 828 | 0 / 18 |
| James PFC after the first 2 min | 0 / 704 | 0 / 48 |
| SFA03 PFC sg21-23 | 0 / 828 | 0 / 18 |
| James PFC first 2 min (fits that train on it: f2, f4) | 19 / 64 | 19 / 32 |
| SFA03 PFC sg16-19 | 1 / 1,104 | 1 / 24 |

- The largest out_p in the FA set is 4.5 (FA 99.9th percentile 4.4). The threshold of 8 leaves a margin of about
  3.5 decades.
- Lowering it to 5 still gives 0 FA blocks and 21/32 James hits.
- **James.** Every James fit that trains on the session start flags it, always in the 0-60 s block:
  - thr60 f2: 6 of 8 groups (out_p 8-22);
  - thr60 f4: 7 of 8;
  - thr100 f2 and f4: 3 of 8 each (sg6, sg7, sg11; out_p 15-25).
  The 60-120 s block is at base rate: the bad span is mainly the first minute. Misses are groups with few outliers
  (thr100 sg4, sg8: out_p 0-1.5) and sg11 at thr60 (3.6). The fold-0 fits do not contain the session start, so they
  cannot flag it.
- **Extreme amplitudes** (ext_p) catch more James groups (26/32 at 60 s, a = 6) but bring 20 FA blocks and flag
  sg21-23. Not recommended.

### Sustained rule: 300 s blocks, IQR(d_logdens) or log-rate range

| set | 1.5 / 1.2 | 1.75 / 1.3 (recommended) | 2.0 / 1.5 |
|---|---|---|---|
| FA shank-fits (217) | 0 | 0 | 0 |
| James PFC (80) | 0 | 0 | 0 |
| SFA03 PFC sg21-23 (18) | 0 | 0 | 0 |
| SFA03 CA1 special (18) | 4 (sg12, sg14 at thr100, f2 and f4) | 2 (sg12 thr100 f2, f4) | 0 |
| SFA03 PFC sg16-19 (24) | 16 | 12 | 9 |

FA maxima over the 217 shank-fits: IQR 1.48, log-rate range 1.10.

At the recommended 1.75 / 1.3, the 12 hits are:
- sg16: thr60 and thr100, f2 and f4;
- sg17: all six fits;
- sg19: thr100 f2 and f4.

sg18 is never flagged, and the fold-0 fits flag only sg17. Per fit at 1.5 / 1.2 (IQR, range):

| fit | sg16 | sg17 | sg18 | sg19 |
|---|---|---|---|---|
| thr100 f0 | miss (1.16, 0.30) | FLAG (2.04) | miss (0.67) | FLAG (1.53) |
| thr100 f2 | FLAG (3.44) | FLAG (3.94) | FLAG (1.57) | FLAG (1.84) |
| thr100 f4 | FLAG (3.09) | FLAG (2.25) | miss (0.97) | FLAG (1.96) |
| thr60 f0 | miss (1.00, 0.52) | FLAG (range 1.67) | miss (0.34, 0.85) | FLAG (1.70) |
| thr60 f2 | FLAG (3.58) | FLAG (range 1.68) | miss (0.17, 0.91) | miss (0.75, 0.76) |
| thr60 f4 | FLAG (3.06) | FLAG (range 1.43) | miss (0.45, 0.69) | FLAG (1.63) |

- **Fit holding out fold 0 against fits training on it.** The f0 fit trains only on the post-change span (10-57 min).
  It still flags sg17 and sg19: their marks and rates keep moving through folds 1-4 (sg17's rate rises 0.36 → 1.90 of
  its median). It misses sg16 and sg18.
- The f2 and f4 fits contain the clean first 10 min, so the before / after contrast is in their training data. They
  catch sg16 at large margins (IQR 3.1-3.6): its block medians run +3.6 nats at 0-5 min down to -2.5 at 50 min.
- sg18 is the weakest case in every view (held-out shift 0.1-1.5 nats in the previous audit), flagged only at
  thr100 f2.
- The rule names the group and the time range of the change. It cannot say which side is bad.
- RS58's reference-selected near-threshold spikes: no RS58 group or block is flagged by either rule, as expected. They
  are a stationary property of the recording, not a change over time.

## Drift against "this block does not fit", and block lengths

- **Transient rule.** It compares each block with the group's own in-sample tail. Slow drift moves the bulk of the
  marks, and the mixture's components follow it, so the outlier count stays at its 0.1% base rate. The clean 20-60 min
  sessions (which drift) give out_p at most 4.5.
- **Sustained rule.** It does not separate drift from failure by shape. In SFA03 sg16-19 the failure is itself a
  monotonic trend: noise +15-25%, crossing rates up. It separates them by size: on the clean sessions, drift moves block
  medians by an IQR of at most 1.48 nats and rates by at most e^1.1 = 3x. A clean session drifting more than that would
  be flagged, which is the intended prompt to look.
- **Block length.** 60 s for the transient rule; the 30-120 s range is usable, and 300 s dilutes a 1-minute event to
  0/32 hits. 300 s for the sustained rule; it needs at least about 6 blocks, i.e. 30 min or more of training data. In a
  20-min session with folds held out, it rests on 4 blocks and should be read with care.

## In-sample against leave-block-out, and costs

| statistic | James first block, median (nats/spike) | SFA03 sg16-19 IQR across 300 s blocks, median | FA max (thr60 fold-2 fits, n = 37) | extra cost per fit |
|---|---|---|---|---|
| in-sample log density | 0.47 | 0.66 | 0.99 | 2-11 s (all scoring) |
| leave-block-out weights | 0.49 | 0.71 | 0.98 | 0.5-3 s |
| chunk-out mark-mixture refit | 0.42 | 0.89 | 0.91 | 233-544 s |

The first column is the James first 60 s block, -d. The other two columns are restricted to the thr60 fits where the
refit ran.

- **In-sample is not much weaker than held-out here.** For James, the first block's in-sample outlier ratio (median
  13.7x, so about 1.4%) and log-density deficit (0.43-0.47) match the held-out values from the PFC audit (outlier share
  0.4-5.0%; median shift -0.04 to -0.66).
- For SFA03, the in-sample IQR across blocks (up to 3.6 nats) matches or exceeds the held-out fold shifts (up to 1.9
  nats in fold 4, 4.2 in fold 0).
- Reason: the bad span is a minority of the training data (James: 1 of about 16 minutes), or the change is spread
  across the whole session, so a single mixture cannot absorb it.
- Leave-block-out weights change nothing: removing one block barely moves the component weights.
- The chunk-out refit raises the contrast a little but also the clean spread, so separation does not improve, at
  50-100x the cost. Not worth shipping.
- **Cost of the recommended rule:** in-sample scoring of up to 600 spikes per 30 s per group, one pass, 2-36 s per fit
  on 4 CPU threads (median 7 s), with the data already loaded. That is under 1% of a
  fit (fits: 563-18,566 s GPU, median 2,176 s).

## Warning text I would show

The examples are the real values for James PFC thr60 fold 2 (sg6) and SFA03 PFC thr60 fold 2 (sg16).

> Mark-stationarity check (position-free, on the training spikes):
> - electrode group 'sg6': 24 of 1,200 scored spikes between 0:00 and 1:00 lie beyond the fitted mixture's
>   99.9th-percentile distance (1.2 expected, p = 3e-23);
> - electrode group 'sg16': its marks change over the recording (block-median mark log density spread 3.6
>   nats/spike across 5-min blocks; spike rate varies 1.7-fold).
>
> Spans whose marks do not fit the rest of the recording (noise or reference changes, settling, artifacts) can raise
> held-out information while degrading decoding. Consider inspecting these groups and times before interpreting the
> results. This is a check of the marks only; it does not use position and does not change the fit.

## What the rule cannot detect

- **Contamination present all session.** It is stationary, so nothing changes: RS58's reference-selected spikes,
  SFA03 CA1's head-motion artifact components (0 flags on SFA03 CA1), copied or missing contacts (sg12 flags only at
  thr100), line pickup (sg14 only at thr100 and only at the looser threshold).
- **A change that fills the whole training span**, e.g. the SFA03 PFC fold-0 fit misses sg16 and sg18.
- **Which side of a change is bad.**
- **Short events on low-rate groups or at 100 uV.** James thr100: 3 of 8 groups.
- **Anything place-related**, by design: contamination tied to where the animal is, and genuine non-local activity,
  both look stationary in the marks.
- **Cross-group events as such.** Each group is judged alone.
- **Calibration limits.** Thresholds come from 5 sessions × 2 detection thresholds × 3 folds (217 clean shank-fits,
  about 6,000 clean 60 s blocks) and pca16 probe_l10 marks only. Other feature sets or very long sessions would need a
  recheck.

Files:
- `out/qc_*.json` (with the chunk-out refits), `out/qc2_*.json` (all statistics), `out/rows_{60,120,300}.json`;
- `out/rules_final.txt`, `out/rules_default.txt`, `out/examples.txt`;
- scripts `qc_stats.py`, `qc_stats2.py`, `qc_analyze.py`, `qc_rules.py`, `qc_examples.py`, `run_all.sh`, `run_v2.sh`;
- logs `logs/done.txt`, `logs/done_v2.txt`.
