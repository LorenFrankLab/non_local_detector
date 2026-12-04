# recommendation-carry-forward-60-v-with-pca16-the-60-vs-1-6a71

Agent report recovered from the session transcript (agent `a6a71f37fc9f4bb18`). 1 message(s), 2026-12-02 09:28 to 2026-12-02 09:28 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 09:28 UTC)**

## Recommendation: carry forward 60 µV with `pca16`. The 60 vs 100 µV gap is far outside noise; the choice of feature set is close.

All 34 fits finished with rc=0. Everything was on breeze except 2 fits on zephyr, launched only when a GPU had nothing on it but idle 420 MiB notebook contexts. The constant-flat check passed on every run (EigenmodeBasis, held-out max deviation ≤ 9.9e-5). No commits, and I edited no original files.

**Harness check.** `wf_probe4.py` already has the exact-constant flat for eigenmode bases and `FLAT_DIAG`, plus a hard assert that the flat stays constant at held-out positions. So no `wf_probe5.py` was needed.

## Parity
- **Confirmed exact:** old Spyglass cache + old noise through `wf_probe4.py` and the main snapshot (`wfprobe/pkg/src`) gives **225.5494682860236**. That matches geo275 fold 0 bit for bit, marginal log-likelihood included.
- **The requested parity run (`thr100_indep`) is off by −4.3:** same old noise gives **221.21**. The only data difference is the 1,654 removed duplicate rows. They change the starting point of the fit, and the probe mixture's inner-validation early stopping then picked **9 EM iterations instead of 100**. The validation trace peaked at iteration 9 and fell for 5 iterations, which triggers the patience-5 stop.
- With the new noise, the indep set gives 225.12 (64 iterations).

**This early stopping is a noise source on its own.** Chosen iteration counts ranged from 0 (`loc` fold 0) to 100. The thr60 `amp` fold 2 fit stopped at 4 iterations. Fit times swing 570–5,600 s for the same reason.

## Results (2-D, K=64 full, no prior, folds 0 / 2 / 4)
Scores are nats/s against the frozen-mark flat. "Full" is the full-detector score; "Local" is the Local-state score.

| threshold, feature set | full f0 / f2 / f4 | Local f0 / f2 / f4 | fit s | peak GPU / RSS |
|---|---|---|---|---|
| 100 amp | 215.47 / 255.19 / 246.42 | 96.5 / 177.6 / 95.2 | 1,960–2,120 | 2.69 GB / 13 GB |
| 100 snr8 | 228.96 / 273.55 / 260.93 | 107.7 / 179.4 / 135.4 | 570–2,460 | 2.69 / 14.5 |
| 100 pca16 | 241.22 / 281.74 / 268.86 | 105.7 / 181.2 / 127.2 | 1,820–4,040 | 2.69 / 13.5 |
| 100 width | 211.56 / 262.70 / 253.80 | 104.1 / 157.4 / 9.7 | 680–3,760 | 2.69 / 13.5 |
| 100 amploc | 208.26 / 229.59 / 239.57 | 95.2 / 86.7 / 79.5 | 800–4,000 | 2.69 / 13.5 |
| 100 loc | 109.65 / 149.59 / 149.84 | 49.8 / −40.7 / **−2,655** | 200–520 | 2.68 / 11 |
| 60 amp | 628.55 / 644.68 / 662.03 | 219.5 / 109.0 / **−776.7** | 630–3,280 | 2.75 / 23 |
| 60 snr8 | 711.42 / 804.51 / 744.47 | 228.5 / 258.4 / **−1,896.5** | 1,930–3,380 | 3.18 / 30 |
| 60 pca16 (added: pca16 beat snr8 at 100 µV) | 716.60 / 820.76 / 750.36 | 227.4 / 281.6 / **−1,709.4** | 3,190–5,480 | 2.69 / 18 |

The 60 µV smoke fit (amp, fold 0) took 57 min wall time, 2.75 GB GPU and 22.5 GB RSS, so I launched the rest. Up to 8 fits shared breeze at once, so times are not clean benchmarks.

**Seed spread at fold 0 (seeds 0/1/2):**
- amp: 215.47 / 215.44 / 213.17, SD 1.3.
- snr8: 228.96 / 230.64 / 235.81, SD **3.6**. snr8 is noisier than the ~1.2 assumed.

**Full-detector score, fold-paired (mean ± SE, folds positive):**
- vs 100 amp: snr8 +15.5 ± 1.5 (3/3); pca16 +24.9 ± 1.3 (3/3); width +3.7 ± 3.8 (2/3); amploc −13.2 ± 6.2 (0/3); loc −102.7 ± 3.1 (0/3); 60 amp +406.1 ± 8.3 (3/3); 60 snr8 +514.4 ± 17.5 (3/3); 60 pca16 +523.6 ± 21.0 (3/3).
- vs 100 snr8: pca16 +9.5 ± 1.4 (3/3); width −11.8 ± 3.0 (0/3); amploc −28.7 ± 7.7 (0/3); loc −118.1 ± 3.8 (0/3); 60 amp +390.6 ± 9.8 (3/3); 60 snr8 +499.0 ± 16.0 (3/3); 60 pca16 +508.1 ± 19.6 (3/3).
- Same features, 60 vs 100: amp +406.1 ± 8.3, snr8 +499.0 ± 16.0, pca16 +498.6 ± 20.3 (all 3/3).
- Within 60 µV: snr8 − amp +108.4 ± 25.7 (3/3); pca16 − snr8 +9.1 ± 3.6 (3/3; per fold +5.2 / +16.2 / +5.9).

**Local score:** paired Local means are dominated by fold-4 collapses (table above), so I split Local by speed.
- While running ("fast"), 60 µV beats 100 µV amp by +311 ± 84 (amp), +390 ± 99 (snr8) and +400 ± 96 (pca16), all 3/3.
- The collapses are all in "still" periods. Per-electrode rate information goes strongly negative on several shanks, the pattern of rate maps blowing up in sparse 2-D bins (geo275 fold 4 already had Local −31). More spikes at 60 µV make it larger.
- I could not inspect the rate maps directly: `job5.sh` did not set `SAVE_MODEL`, so no model pickles were written.

## Why 60 µV, and why `pca16`
- **Threshold.** 60 µV is roughly +400 to +500 nats/s on the full-detector score and about +300 to +400 on running Local, on every fold and every feature set. That is over 100× the seed spread, nowhere near within noise.
- **Feature set.** pca16 beats snr8 at both thresholds (+9.5 ± 1.4 and +9.1 ± 3.6, 3/3 each). That clears the amp seed SD (1.3) but is only about 2.5× the snr8 seed SD (3.6), so call it a modest win. It is also lighter at 60 µV (16 dims; 18 GB RSS vs 30 GB). snr8 is an acceptable fallback.
- **Drop** width, amploc and loc: all three are at or below amplitudes.

**Caveats before the panel runs:**
1. **Calibration:** at 60 µV the 95% coverage at the tracked position falls to 0.57–0.66 (vs 0.76–0.79 at 100 µV). Non-local fraction while running rises to 0.57–0.77 (vs 0.36–0.49).
2. **Local collapses:** the fold-4 still-period collapses mean 60 µV in 2-D likely needs the #275 prior arm (ℓ = 5–10) before Local or catastrophic-fold counts mean anything.
3. **Possible double-counting (suspected, unverified):** spikes on the same shank 0.2–1 ms apart are mildly over-represented at 60 µV: 24.5% of spikes vs about 20% for a Poisson model at the pooled rate. This could be secondary detections of the same spike counted as independent evidence. It is too small to explain the gain.

## Noise change
- **Amplitudes:** the fold-0 noise effect is not resolvable. Indep set with old noise gives 221.21 (9 iterations); with new noise 225.12 (64 iterations). The early-stopping difference confounds it.
- **snr8 direction reproduced:** in 2-D with the new noise, 100 µV snr8 beats amplitudes by +15.5 ± 1.5 (3/3). That is the same sign as the earlier 1-D +20.8 with the old noise and somewhat smaller (different decoding dimension and noise, so not directly comparable).

## Also observed (one fold, unexplained)
The paired thr100 set scores 215.47 vs 225.12 for the indep set at fold 0 (both new noise; seeds on the paired set agree to within 2.3). The paired set drops the 23k spikes (2.3%) that the 60 µV-universe coincidence filter removes at 100 µV. Those spikes may carry about 10 nats/s, so the coincidence filter may be removing real spikes. Worth checking before it goes into the shared extraction pipeline.

## Paths
Everything is in `/cumulus/edeno/lowocc/extract2/rs58/probe2d/`:
- Per-run results: `<arm>_f<fold>.json` / `.log`. Logs include `/usr/bin/time -v` and the `[flatdiag]` line.
- Scripts: `job5.sh` (runner), `sched5.sh` (claim-based two-host queue with free-GPU rules), `queueA/B/C/D.txt`, `progress.log`, `sched.log`.
- Analysis: `aggregate.py` (table and paired differences), `speed_split.py` (Local by speed), `diag.py` (EM iterations, coverage, rate/mark split).

The 4 seed-repeat fits and the 2 extra parity fits (old cache, and indep with new noise) were not in the requested grid. I added them to explain the parity miss and to measure the noise floor in 2-D.
