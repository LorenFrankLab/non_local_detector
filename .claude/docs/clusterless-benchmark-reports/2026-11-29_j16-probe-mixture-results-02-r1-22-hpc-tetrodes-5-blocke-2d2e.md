# j16-probe-mixture-results-02-r1-22-hpc-tetrodes-5-blocke-2d2e

Agent report recovered from the session transcript (agent `a2d2ef95d4094e171`). 1 message(s), 2026-11-29 15:46 to 2026-11-29 15:46 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-29 15:46 UTC)**

## j16 probe-mixture results (02_r1, 22 HPC tetrodes, 5 blocked folds, held-out full-detector information in nats/s vs the frozen-mark flat)

**The probe mixture's RS58 gains do not carry over to the tetrodes.** On every fold and every K, inner validation picked **0 joint-EM iterations**: pooled validation nats/spike fell from the first iteration on. So each probe run is just the two-stage mark GLM at that K. K=32 reproduces `markglm:32` to 0.01 nats of marginal LL (3e-6 nats/s in score). The whole grid ran in about 45 min, so this report covers finished runs.

| candidate | mean ± SD | per fold f0–f4 | d vs markglm:32 mean ± SD (folds better) | EM iters chosen | fit s | peak GPU |
|---|---|---|---|---|---|---|
| markglm:32 (baseline) | 87.4 ± 23.0 (refit flat 87.3) | 117.7, 65.2, 105.5, 77.0, 71.3 | — | — | 69 | 1.2 GB |
| probe K=32 full, nogeom, default knots | 87.4 ± 23.0 | identical to baseline | +0.00 ± 0.00 (identical) | 0,0,0,0,0 | 379 | 1.2 GB |
| probe K=64 | 88.1 ± 23.8 | 118.8, 65.2, 108.0, 77.6, 71.1 | +0.76 ± 1.07 (3/5; f1 a tie) | 0,0,0,0,0 | 984 | 1.2 GB |
| probe K=16 | 83.9 ± 21.3 | 112.8, 62.9, 99.6, 75.5, 68.8 | −3.41 ± 1.90 (0/5) | 0,0,0,0,0 | 167 | 1.2 GB |
| probe K=32, 3.5 cm knots | 86.6 ± 22.2 | 116.4, 65.3, 103.6, 76.9, 70.7 | −0.77 ± 0.85 (1/5) | 0,0,0,0,0 | 449 | 1.2 GB |
| markglm:32:3.5 (pair for the row above) | 86.6 ± 22.2 (refit 86.6) | same as the row above | −0.77 ± 0.85 (1/5) | — | 83 | 1.2 GB |
| extra: probe K=32, joint EM forced (`em_validation_blocks=0`) | 87.5 ± 23.0 | 124.0, 60.6, 85.9, 86.7, 80.5 | +0.17 ± 12.5 (3/5) | 85, 72, 62, 72, 73 | 151 | 1.2 GB |

- **Probe K=64** comes out ahead by +0.8, but it is effectively a 64-component mark GLM, since no EM ran.
- **3.5 cm knots** cost 0.8 nats/s, as in October.
- **Peak GPU memory** was about 1.2 GB for every job (process peak, which includes predict). Peak host RSS ranged from 3.0 GB (mark GLM) to 4.5 GB (K=64).
- **Fit time:** most of the probe fit time goes to the 4 inner-validation EM runs, not the final fit. The GPU sat idle for most of each probe fit.

## What else looks odd
- **Why validation stops at 0 (hypothesis, not tested):** this is not because noise covariances are missing. The existing RS58 runs without noise (`ff/rs58_f*_probe_32_nogeom_4_none_100.json`) kept improving validation for all 100 iterations.
- **Forced joint EM is unstable across folds:** paired differences are +6.3, −4.6, −19.6, +9.7, +9.2. On fold 2 the median MAP error while running rose from about 5.9 to 9.95 cm and 95% coverage fell from 0.90 to 0.83. Inner validation was negative on every fold, even though held-out information improved on 3. Both point to nonstationarity in the marks (tetrode drift). Contiguous inner blocks penalise sharpened clusters, which is right for fold 2 and too conservative for folds 0, 3 and 4.
- **Agreement with October** (`compress/sweep/j16_f*_markglm_32.json`, also a refit flat: 117.63, 64.62, 106.37, 76.93, 70.80; mean 87.3 ± 20.9): today's mark GLM matches each fold within 0.9 nats/s, at 87.4 vs 87.3. The leftover differences come from the fold boundaries below plus code changes since October. For the mark GLM, the frozen and refit flats agree to 0.1 nats/s.
- **Warnings:** the harness calls `warnings.filterwarnings("ignore")`, so I reran fold-0 probe K=32 on CPU with warnings forced on (`j16probe/warn_wrapper.py`, with `DIAG_ONLY`). The fit raised no warnings. This pkg build also has no missing-noise warning at all; the only fit warning in its source is for empty electrodes. Predict-time warnings were not checked.
- **A launch mistake, cleaned up:** my first queue file was malformed (zsh did not split a variable). Those jobs died in argparse within about 3 s, with rc=2. I killed the workers, deleted their claim and log files, and relaunched. Their rc=2 lines remain in `progress.log`; no results were affected.

## Harness and how I checked the j16 loading
- **New loader:** `/cumulus/edeno/lowocc/j16probe/cache_j16.py` runs in the state-space-playground venv. It loads j16 exactly as `mdn_j16.py` does: `load_session(..., "02_r1", use_sorted_hpc=False)`, head position and speed, in-epoch spikes, the session's track graph, edge order and spacing 15. It writes `/cumulus/edeno/lowocc/j16probe/j16_02_r1.npz`.
- **Harness copy:** `/cumulus/edeno/lowocc/pr271/detsel_j16probe.py`. I used a new name because `pr271/detsel_j16.py` already exists and is an older, unrelated script. It is `detsel_rs58.py` plus three things:
  - a `--dataset j16` branch that loads the npz;
  - `j16` added to the skip list of the dataset branches;
  - an assert that measured `noise_covariances` exist only for RS58.

  The fold definition, model building, frozen-flat scoring and JSON output are unchanged; `detsel_rs58.py` itself was not touched.
- **Run setup:** it runs in the clusterless_high_d venv (JAX 0.7.2, the same as the RS58 runs) with the pr271 pkg on `PYTHONPATH`, using `FROZEN_FLAT=1 SKIP_OWN_FLAT=1`. Probes also get `SKIP_REFIT_FLAT=1`, so no refit flat is ever used for them.
- **Loading checks:**
  - 22 tetrode streams, all with 4-D marks.
  - Per-tetrode spike counts: 32342, 2628, 44452, 1185, 18506, 7402, 2065, 5855, 20263, 7764, 80319, 8357, 44432, 32918, 5328, 2611, 48792, 37493, 3082, 126, 1342, 10537. The total of 417,799 equals the sum of October's per-fold held-out counts, and the harness kept all of them.
  - 709,321 position samples at 500 Hz, spanning 1418.64 s. There are no NaNs, and graph edge distances equal Euclidean node distances to 7e-15.
  - 709,320 bins, 141,864 per fold, 283.73 s held out per fold, the same as October.
- **Fold boundaries:** they differ from `mdn_j16`'s by up to 65 ms. `np.arange` on 1.6e9-scale timestamps rounds the step to 0.0020000934 s, so the bin grid ends 65 ms after the last position sample. The RS58 harness does the same. As a result, held-out spike counts differ from October's by at most 28 per fold; fold 0 matches exactly at 104,385.

## Files (on breeze)
- Results: `/cumulus/edeno/lowocc/j16probe/runs/*.json|.log|_model.pkl`
- Aggregator: `python3 /cumulus/edeno/lowocc/j16probe/aggregate.py`
- Launch and progress: `job.sh`, `run_queue.sh`, `queue2.txt`, `progress.log`; smoke runs in `smoke/`; the warnings check in `warncheck/`
- tmux session: `j16probe` (its windows close on their own about 10 min after finishing)
- Nothing in the non_local_detector repo was modified and nothing was pushed. No other users' jobs or pr271 tmux sessions were touched. At most 6 GPUs were used (breeze 1–6).
