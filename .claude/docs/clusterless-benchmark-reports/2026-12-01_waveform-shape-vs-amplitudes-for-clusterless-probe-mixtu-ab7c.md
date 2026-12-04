# waveform-shape-vs-amplitudes-for-clusterless-probe-mixtu-ab7c

Agent report recovered from the session transcript (agent `aab7c14098274e437`). 2 message(s), 2026-12-01 16:36 to 2026-12-01 21:16 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 2 (2026-12-01 16:36 UTC)**

## Waveform shape vs amplitudes for `clusterless_probe_mixture` (RS58 + j16): results

**Short answer.** On RS58, waveform shape does carry position information beyond amplitudes, but only when the shape features are chosen by signal-to-noise and given a noise model. With 8 SNR-ranked residual directions, info vs frozen flat rises by **+20.8 ± 0.8 nats/s over the whitened-amplitude reference (5/5 folds)**, and nearly all of the gain is mark (identity) information. Plain residual PCs, as you specified them, give only +5 to +7. Without a noise model they hurt. On j16 the shape gain is small but consistent (+4 to +5, 5/5 folds) in the no-noise arms. The noise-modelled j16 arms are confounded by a fold-2 problem with how many EM iterations get chosen.

All 85 fits finished with rc=0 and no tracebacks: 75 specified, plus 10 for an SNR-ranked arm I added. Package: a fresh `git archive` of origin/main @ cbbca2c7. Nothing was changed in your library code or local checkout, and nothing was pushed or posted.

### Setup
- **Arm 1 reproduces the old numbers.** It gives 240.76 vs the old 240.48, and folds 0–1 match gpum3 exactly (217.84 / 274.66). j16 arm 2 matches the earlier runs exactly on folds 0–1 (118.80 / 65.16).
- **Flat check.** The frozen flat is constant at held-out positions (max |design @ c − 1| = 6e-14 RS58, 3e-13 j16). This is now asserted in every run.
- **Decomposition check.** total = rate + mark matches the predict-based Local info vs frozen flat within 0.04 nats/s.
- **Noise model for arms 3–4.** I used no shortcut floor. I measured a 28-sample spatio-temporal noise covariance from the recordings, using the same exclusion rules as your existing channel-noise files. Its lag-0 block matches the measured channel covariance within 1–9% (RS58) and 0.2–6% (j16). Each feature's noise is then the snippet noise pushed through the feature transform. The amplitude block is replaced by the exact measured covariance, so the amplitude noise is identical to arm 1.
- **Arm 4u (extra control).** Amplitudes plus residual PCs in µV, with no noise model. Standardizing PCs would make the default 1.0 floor equal their whole variance, so I kept µV scale. This makes it a fair counterpart to arm 2.
- **Arm 4s (extra arm).** Plain residual PCs turned out to be 35–93% noise. So I added 8 residual directions ranked by signal-to-noise (noise-whitened PCA), which are 6–33% noise. They were built only from training spikes, with no position input, so nothing leaks from held-out data.
- **Settings.** Every arm uses K=64, full covariance, 100 EM iterations. RS58 uses 3.5 cm knots; j16 uses its default knots. Folds are the harness blocked folds.

### RS58 (info vs frozen flat, nats/s, folds 0–4)

| Arm | f0 | f1 | f2 | f3 | f4 | mean ± SE |
|---|---|---|---|---|---|---|
| 1 amplitudes, measured noise | 217.84 | 274.66 | 235.36 | 259.76 | 216.17 | 240.76 ± 11.55 |
| 2 amplitudes, no noise model | 206.39 | 251.73 | 219.34 | 240.57 | 204.90 | 224.59 ± 9.32 |
| 3 pca12, no noise model | 203.49 | 255.85 | 221.16 | 244.95 | 203.51 | 225.79 ± 10.69 |
| 4n amp + 4 residual PCs, noise | 225.11 | 279.77 | 240.22 | 265.36 | 220.50 | 246.19 ± 11.48 |
| 4n amp + 8 residual PCs, noise | 226.77 | 281.52 | 242.06 | 267.43 | 220.47 | 247.65 ± 11.71 |
| 4u amp + 4 residual PCs, no noise | 194.98 | 244.94 | 211.61 | 226.27 | 189.95 | 213.55 ± 10.13 |
| 4u amp + 8 residual PCs, no noise | 195.70 | 242.61 | 212.57 | 229.45 | 192.79 | 214.62 ± 9.60 |
| 4s amp + 8 SNR-ranked, noise | 241.29 | 296.27 | 254.15 | 280.75 | 235.41 | 261.58 ± 11.67 |

Local-state split, mean over folds (total / rate / mark):

| Arm | total | rate | mark |
|---|---|---|---|
| 1 | 183.9 | 65.4 | 118.6 |
| 2 | 171.1 | 61.3 | 109.8 |
| 3 | 168.1 | 64.2 | 104.0 |
| 4n k=4 | 186.7 | 64.9 | 121.8 |
| 4n k=8 | 185.8 | 64.4 | 121.4 |
| 4u k=4 | 160.9 | 60.8 | 100.1 |
| 4u k=8 | 159.9 | 60.9 | 99.0 |
| 4s | 196.7 | 62.9 | 133.8 |

Per-fold splits are in `RESULTS.txt`.

Paired differences (info / mark / rate, mean ± SE, folds > 0):

| Comparison | info | mark | rate | folds > 0 (info) |
|---|---|---|---|---|
| 4n k=4 − 1 | +5.43 ± 0.50 | +3.3 | −0.5 | 5/5 |
| 4n k=8 − 1 | +6.89 ± 0.76 | +2.8 | −1.0 | 5/5 |
| 4s − 1 | +20.82 ± 0.84 | +15.2 ± 2.0 | −2.5 | 5/5 |
| 4u k=4 − 1 | −27.2 | — | — | 0/5 |
| 4u k=8 − 1 | −26.1 | — | — | 0/5 |
| 2 − 1 | −16.17 ± 2.25 | −8.7 | −4.1 | 0/5 |
| 3 − 2 | +1.20 ± 1.46 | −5.9 | +2.9 | 3/5 |
| 4u k=4 − 2 | −11.0 ± 1.7 | — | — | 0/5 |
| 4u k=8 − 2 | −10.0 ± 0.9 | — | — | 0/5 |
| 4n k=8 − 2 | +23.1 | — | — | 5/5 |
| 4s − 2 | +37.0 ± 2.4 | — | — | 5/5 |

Inner validation chose 100 EM iterations in every RS58 run.

### j16 (info vs frozen flat, nats/s, folds 0–4)

| Arm | f0 | f1 | f2 | f3 | f4 | mean ± SE |
|---|---|---|---|---|---|---|
| 1 amplitudes, measured noise | 115.9 | 65.6 | 86.4 | 77.5 | 70.3 | 83.14 ± 8.91 |
| 2 amplitudes, no noise model | 118.8 | 65.2 | 108.0 | 77.6 | 71.1 | 88.12 ± 10.64 |
| 3 pca12 | 124.3 | 72.4 | 108.6 | 82.6 | 74.4 | 92.46 ± 10.25 |
| 4n k=4 | 129.3 | 64.8 | 82.7 | 83.0 | 75.5 | 87.04 |
| 4n k=8 | 130.5 | 67.1 | 80.5 | 87.0 | 78.7 | 88.76 |
| 4u k=4 | 125.3 | 70.4 | 114.6 | 81.8 | 74.7 | 93.35 |
| 4u k=8 | 123.4 | 72.3 | 108.0 | 81.6 | 75.3 | 92.11 |
| 4s | 147.0 | 78.1 | 69.4 | 87.9 | 81.6 | 92.80 ± 13.87 |

- **Rate info is identical across arms** (~30.2 nats/s), so every difference here is mark information.
- **No-noise arms (all chose 0 EM iterations), vs arm 2:**
  - 4u k=4: +5.23 ± 0.61 (5/5)
  - 3 pca12: +4.34 ± 1.11 (5/5)
  - 4u k=8: +3.99 ± 1.14 (5/5)
- **Noise-modelled arms (they run 9–100 EM iterations):** fold 2 is an outlier for all of them.
  - Arm 1 is 86 vs arm 2's 108.
  - Arm 4s at fold 2 is 69, with Local mark info of −27.
  - At fold 2, inner validation chose 61–100 iterations and its log-likelihood kept improving, while outer held-out info fell.
  - Without fold 2, 4s − 1 is +31 / +12.5 / +10.4 / +11.3. With it, the mean is +9.7 ± 7.7 (4/5).

### Fit times
These ran 8 at a time on zephyr, sharing CPU, so treat them as rough.
- **RS58:** 16–18 min per fit in every arm (arm 1 17.1 ± 0.4; arm 4n k=8 18.4 ± 1.0; arm 4s 17.8 ± 0.5). Extra dimensions cost little.
- **j16:** about 5–6 min for the no-noise arms. Noise arms took 6–9 min because they run EM iterations.
- **GPU sharing:** the 6 late arm-4s fits shared GPUs 2–7 with another agent's `ladder` and `assess_rate_series` jobs, so those times are inflated. I let them finish and placed no new jobs. Scores are unaffected.

### Confirmed vs suspected
- **Confirmed:**
  - On RS58, SNR-ranked shape features with a noise model add +21 nats/s (~9%) over the amplitude reference. The gain is mark information, in every fold.
  - Plain residual PCs add +5 to +7. Without a noise model, adding shape dimensions costs −10 vs arm 2.
  - The measured-noise model is worth +16 on RS58.
  - pca12 does not beat amplitudes on RS58 with this model (+1.2 ± 1.5). The October mark-GLM gain did not carry over.
  - On j16, shape and pca12 add +4 to +5 in matched no-noise comparisons.
- **Suspicions, not tested:**
  1. The no-noise penalty probably comes from unregularized full covariances overfitting dimensions that are mostly noise.
  2. j16 fold 2 looks like inner validation preferring EM iterations that hurt outer held-out info, rather than anything to do with the features. The same issue makes j16 measured noise look worse than no noise (−5.0 ± 4.2).
  3. Part of the 4s gain may be spike alignment or timing structure that correlates with unit identity. That still counts as waveform information, but it isn't purely "shape".
- **Caveats:**
  - Only one recording per probe type.
  - SNR directions use the measured spatio-temporal noise. The dimension cutoff (noise eigenvalue > max(1e-3·max, 1 µV²)) was chosen once and never tuned.
  - pca12 folds come from the October feature files. For j16 they use a slightly different fold-boundary rule (linspace on raw time vs the 2 ms grid), so a few boundary spikes may differ.

### Files (all under `/cumulus/edeno/lowocc/pr271/wfprobe/`)
- **Harness:**
  - `wf_probe.py` is a copy of `detsel_rs58.py` with: the j16 dataset added, `WF_ARM=pca12|res:<k>:<std|uv>`, `noise_covariances=measured|features`, a stream-id fix for `STREAMS` with noise, an asserted flat check, and the decomposition stored in each JSON.
  - `wf_probe2.py` is identical except it takes `WF_RES_PREFIX` (used for the SNR arm).
  - Job wrappers are `job.sh` / `job2.sh`; queue runners are `run_slot.sh` / `run_slot2.sh`, with `queue.txt` / `queue_snr.txt`.
  - The original `detsel_rs58.py` was not touched.
- **Features and noise:**
  - `noise_st_rs58.py`, `noise_st_j16.py` → `noise/{rs58,j16}_noise_st.npz`
  - `build_wf_arms.py` and `build_wf_snr.py` → `feats/{ds}_{res,snr}_f{f}.npz`, with build logs and report JSONs alongside
- **Results:** `runs/{rs58,j16}_f{f}_{arm}.{json,log}` plus `_model.pkl`. `aggregate.py` regenerates `RESULTS.txt`, which has the full tables, per-electrode splits and EM iterations. `progress.log` has start/end times and load. A smoke test on 2 streams is in `smoke/`.
- **Package:** `pkg/src` (origin/main cbbca2c7).
- All my tmux sessions are closed (`wfprobe` on zephyr; `wfprobe_noise` and `wfprobe_smoke` on breeze) and no jobs are left running.

---

**Message 2 of 2 (2026-12-01 21:16 UTC)**

## Follow-ups A and B: the waveform-shape gain on RS58 is robust, and the flow mixture beats the probe on the same features

**Bottom line.** Adding SNR-ranked waveform directions to amplitudes keeps helping across every variation tried (number of directions, noise cutoff, timing removed). On the same features and noise model, the flow mixture beats the probe mixture by +8.65 ± 0.75 nats/s, 5/5 folds. The gain is almost entirely mark (identity) information, and it shows up during running.

**What ran.** 23 new probe and flow fits finished with rc=0; 4 lower-priority fits were dropped (listed under Incomplete), all folds RS58.
- **Scoring:** frozen-flat scoring, with the full / multiunit / flat split as before.
- **Package:** the same origin/main package (cbbca2c7) as the earlier arms. The flow arm uses `pkgflowfast` (+ `pr272/extra`).
- **GPUs:** every job I launched went through a scheduler that re-checks `nvidia-smi` before each launch. It only uses a breeze GPU with no compute process, under 50 MiB used, at most 1% utilization, and nothing of mine already starting there. Usually only 1–3 GPUs qualified. No zephyr GPU qualified at any point (each holds another user's idle 420 MiB notebook context).
- **Checks:**
  - The flat is constant at held-out positions (max deviation 6.5e-14).
  - The decomposition total matches the predict-based Local information within 0.04 nats/s.
  - k ≤ 8 directions taken from the k=16 build match the original build to float32 rounding.
  - The flow's internal whitener equals the ZCA of my feature-space noise covariance to 1e-16, so the flow sees exactly the same noise model as the probe.

**One thing I didn't launch.** Flow folds 1–4 were started on zephyr GPUs 2/3/5/6 at 12:11 by a session other than me, using my `job3.sh`; they claimed the queue lines before my scheduler reached them. Their per-electrode EM pattern and fit times match flow fold 0 (which I ran on breeze), so they look like the same package. I couldn't verify which GPUs were free at the moment they launched.

### Info vs frozen flat (nats/s)

| Arm | f0 | f1 | f2 | f3 | f4 | mean ± SE |
|---|---|---|---|---|---|---|
| 1 amplitudes, measured noise (reference) | 217.84 | 274.66 | 235.36 | 259.76 | 216.17 | 240.76 ± 11.55 |
| 4s k=4 | 232.20 | 291.82 | 247.17 | 275.92 | – | n=4 |
| 4s k=8 (earlier run) | 241.29 | 296.27 | 254.15 | 280.75 | 235.41 | 261.58 ± 11.67 |
| 4s k=12 | 240.45 | 300.29 | 254.40 | 283.84 | – | n=4 |
| 4s k=16 | 242.40 | 297.70 | 256.41 | – | – | n=3 |
| k=8, noise cutoff ×10 (≈110 dims kept, not ≈330) | 235.94 | 292.45 | 250.93 | | | n=3 |
| k=8, noise cutoff ÷10 (≈400 dims kept) | 239.15 | 296.53 | 251.52 | | | n=3 |
| k=8, timing directions removed | 241.49 | 296.38 | 254.29 | | | n=3 |
| Flow K=64 full, same features and noise | 248.46 | 306.33 | 263.35 | 290.96 | 242.01 | 270.22 ± 12.35 |

**Paired differences in info** (mean ± SE, folds above zero):

| Arm | vs arm 1 | vs k=8 |
|---|---|---|
| k=4 | +14.87 ± 1.17 (4/4) | −6.34 ± 1.07 (0/4) |
| k=12 | +22.84 ± 1.41 (4/4) | +1.63 ± 1.15 (3/4) |
| k=16 | +22.89 ± 1.02 (3/3) | +1.60 ± 0.34 (3/3) |
| Cutoff ×10 | +17.16 ± 0.80 | −4.13 ± 0.63 (0/3) |
| Cutoff ÷10 | +19.78 ± 1.82 | −1.50 ± 0.89 (1/3) |
| Timing removed | +21.43 ± 1.37 | +0.15 ± 0.03 (3/3) |
| Flow | +29.46 ± 1.11 (5/5) | +8.65 ± 0.75 (5/5) |

### Rate and mark split
- In every SNR arm, rate information drops slightly (about −1.5 to −2.7 vs arm 1) and mark information rises (+11 to +16).
- Flow, 5 folds, Local / rate / mark: 202.41 / 62.68 / 139.73. For comparison, probe k=8 is 196.65 / 62.89 / 133.76 and arm 1 is 183.94 / 65.38 / 118.56.
- Flow minus probe k=8: Local +5.76 ± 1.60, rate −0.21, mark +5.97 ± 1.49 (5/5).
- Per-fold splits for every arm are in `fu/RESULTS_fu.txt`.

### Local information by speed (A4)
I rescored the saved fold models with JAX on CPU, so no refits and no GPU were needed; it reproduced arm 1 fold 0 exactly (217.84). Values are nats per second spent in that state:

| State | Arm 1 total / rate / mark | k=8 total / rate / mark | k=8 − arm 1, total / mark |
|---|---|---|---|
| Fast (>10 cm/s, 67–98 s per fold) | 296.6 / 83.9 / 212.8 | 327.8 / 81.3 / 246.5 | +31.1 ± 4.9 / +33.7 ± 4.8 (5/5) |
| Still (<2 cm/s, 99–130 s per fold) | 158.9 / 88.2 / 70.7 | 162.7 / 86.7 / 76.0 | +3.8 ± 1.0 / +5.3 ± 1.3 (5/5) |

I picked k=8 as the "best k" because k=12 and k=16 are within error of it. I didn't do a speed split for the flow.

### Fit times
Wall-clock with the GPU to myself; CPU was shared with other agents' jobs.

| Arm | Fit time (min) |
|---|---|
| Probe k=4 | 17.1 |
| Probe k=12 | 18–19 |
| Probe k=16 | 18–19 |
| Cutoff and timing variants | 19.5–20.5 |
| Flow (39-D) | 20.9 ± 0.5 |

On the flow, validation chose very different numbers of EM iterations per electrode: about 3 on some electrodes and 78–100 on streams 5, 7 and 10.

### Confirmed vs suspected
- **Confirmed:**
  1. The SNR-direction gain is robust. It levels off at about k ≥ 8 (k=4 loses about 6), varies by only about 1.5–4 nats/s across a 100× range of noise cutoff, and is almost entirely mark information.
  2. It is not first- or second-order timing jitter. Removing each spike's own template derivative directions leaves the gain unchanged (+0.15 vs k=8, 3/3).
  3. The gain is concentrated in running: +31 nats per running second vs +4 nats per immobile second.
  4. On the same features and noise, the flow beats the probe by +8.65 ± 0.75 (5/5).
- **Suspected, not tested:**
  1. The timing control removes only small sub-sample jitter. Integer-sample misalignment (a peak on a different channel or sample) is not removed. I chose the derivative projection because it is linear-ish and could reuse the noise model; integer re-centring would need new snippets.
  2. In that control, the noise model ignores the per-spike projection, so the noise of the PCs is slightly overestimated (the conservative direction).
  3. Some of the flow's edge may come from its per-electrode early stopping rather than the flow layers themselves. The probe always used 100 iterations. I didn't separate the two.
- **Incomplete:** I dropped 4 fits to finish in reasonable time, because GPUs were too scarce: k=4 fold 4, k=12 fold 4, and k=16 folds 3–4. The k-sweep conclusion rests on 3–4 folds. The cutoff and timing arms ran on folds 0–2 as asked.

### Files (all under `/cumulus/edeno/lowocc/pr271/wfprobe/`)
- **Harness:**
  - `wf_probe3.py` adds two things to `wf_probe2.py`: flow candidates with noise use the feature-space noise, and the decomposition is split by speed.
  - `job3.sh` is the job wrapper; `GPU=cpu` runs on CPU.
  - `sched.sh` is the free-GPU scheduler.
- **Features:**
  - `build_wf_snr2.py` takes K_MAX, CUT_REL, CUT_ABS, SHIFT_ORTH and PREFIX settings.
  - Its outputs are `feats/rs58_{snr16,snrc10,snrc01,snrsh}_f*.npz`, with build logs and reports alongside.
- **Results:**
  - Fits are in `fu/runs/` (json, log, model pkl); speed rescores are `fu/runs/*_speed.json`.
  - `aggregate_fu.py` regenerates `fu/RESULTS_fu.txt`.
  - `fu/progress.log` and `fu/sched.log` record launches and timings. The rc=1 lines at 08:41 are the first CPU rescoring attempt, which used a relative model path; those outputs are in `fu/failed/` and were rerun.
  - `fu/queue_full.txt` is the original queue, including the 4 dropped lines.
  - The flow smoke test (streams 0–2) is in `fu/smoke/`.
- **tmux:** `wfprobe2_build` and `wfprobe2_sched` on breeze (the `cpu`/`cpu2` rescoring windows were inside `wfprobe2_sched`). Both are closed and no jobs of mine are running. Nothing was changed in library code, and nothing was pushed or posted.
