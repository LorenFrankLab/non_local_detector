# locality-ladder-for-clusterless-probe-mixture-on-rs58-fi-9777

Agent report recovered from the session transcript (agent `a97778c088e50635d`). 1 message(s), 2026-12-01 21:14 to 2026-12-01 21:14 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 21:14 UTC)**

## Locality ladder for `clusterless_probe_mixture` on RS58: final report

### Answer
At 260 µm, all of the locality loss shows up the moment supports are restricted. Cropping a fitted dense model with no refit (B) loses −4.04 ± 0.10 nats/s against dense (A). Refitting after the crop (C) and fitting locally from scratch (D) end up at the same place: C−B is +0.09 ± 1.02 and D−C is −0.04 ± 1.01. So at 260 µm, initialization and covariance re-estimation under hard supports explain none of the loss.

The loss sits entirely in the part of the held-out HMM marginal beyond the Local-state likelihood, which I call "nonloc" (total − Local-state info). At 260 µm, B−A nonloc is −4.83 ± 0.13, while Local-state info goes up (+0.79 ± 0.07, all of it in the identity term). That explains the earlier contradiction. The earlier "+1.7/+1.9 crop gain" was identity-only information (geom_far_info), and I reproduce it in direction here (+0.8 Local-state). The headline metric (HMM marginal vs frozen-mark flat) loses about 4 nats/s from the same crop.

At 130 µm the picture is different, and initialization does matter. The crop costs −11.5 (mostly nonloc, −9.8). Local refit recovers +2.2 ± 1.6. Fitting from scratch at that support then costs another −4.2 ± 1.1 versus the refit (D−C), mostly in Local-state identity information.

### What I built (all under `/cumulus/edeno/lowocc/pr271/ladder/`)
- **`detsel_ladder.py`**: a copy of `detsel_rs58.py` with three guarded hooks. `detsel_rs58.py` itself was not touched.
  - `LADDER_SNAPSHOT` / `LADDER_WARM` import `ladder_patch.py`.
  - `dump_snapshot` runs after the fit.
  - `LADDER_DECOMPOSE` runs `decompose_information` in the same process. As a check, its full − flat matches the harness's Local-state info to within 0.01 nats/s, and its absolute offset is exactly the log Δt per-spike term.
- **`ladder_crop.py`**: the same crop as `geom_far_info.py`. The peak is the most negative raw-unit mean channel, each component keeps its own Gaussian marginal on contacts within r, and off-support channels use the background. The output is a library-format local-support `ProbeMarkMixture` (supports ordered by distance, peak first).
  - It reproduces the census numbers on the prior seed-0 models exactly: fold 0 gives 92.78 / 94.89 / 93.18, fold 1 gives 143.59 / 147.13 / 145.20.
  - Per-spike densities match the direct formula to within 5e-11.
  - Eigenvalues stay ≥ 1 apart from float32 rounding (minimum 0.999999 before clamping), so the crop is a valid member of the local model family.
- **`ladder_patch.py`**: two patches.
  - **Snapshot (A):** it wraps `_EMRun.__init__` / `evaluate` and repeats the fit's pooled-validation bookkeeping. It saves each inner-validation run's mixtures and rate-map coefficients at the best iteration, which is the count the full-data run then uses.
  - **Warm start (C):** it replaces `_start_runs`.
    - Each inner-validation run starts from crops of its own matching dense run at that best iteration, plus that run's coefficients.
    - The full-data run starts from B's cropped mixture plus A's final coefficients.
    - Iteration-0 responsibilities and the background are computed exactly as `fit_initial_mixture` does.
    - Asserts confirm that the run holds exactly the given mixture objects and coefficients.
    - I did not use crops of the full-data dense fit for the inner runs, because the full fit has seen the validation blocks.
- **`make_crops.py`** builds the B model and the C bundle. `ladder_job.sh` is the job wrapper, `ladder_summary.py` produces the table, and `ladder_queue.sh` + `free_gpu.sh` place jobs only on free GPUs.

### How I verified that C starts from exactly the cropped mixture (3-stream smoke test)
1. Running C with `n_em_iterations=0` reproduces B's score: 52.8464 vs 52.8465 nats/s (relative difference in marginal LL is 5e-7).
2. Warm-starting from the uncropped snapshot gives an iteration-0 pooled validation of −105.38322. That equals A's best-iteration value exactly, which confirms the inner-run mapping and the coefficient install.
3. The r=∞ crop gives −105.38317; the small gap comes from re-eigendecomposing the crop. After one EM step both runs give identical traces.

### Results
Columns are information vs the frozen-mark flat, in nats/s. **Total** is the HMM marginal. **Rate** and **identity** split the Local-state information via `decompose_information` (full/mua/flat).

Fold means, 3 seeds each:

| arm | total f0 | total f1 | rate f0 / f1 | identity f0 / f1 | fit min |
|---|---|---|---|---|---|
| A dense | 217.86 | 274.56 | 38.50 / 89.02 | 101.68 / 156.53 | 18 |
| B130 crop | 206.84 | 262.62 | 38.24 / 88.81 | 101.50 / 153.77 | – |
| B260 crop | 213.84 | 270.51 | 38.45 / 89.05 | 102.60 / 157.19 | – |
| C130 crop + refit | 205.42 | 268.35 | 39.83 / 91.07 | 97.12 / 153.68 | 54–57 |
| C260 crop + refit | 211.73 | 272.80 | 39.48 / 90.45 | 99.39 / 155.71 | 49–70 |
| D130 from scratch, cap 32 | 203.60 | 261.87 | 39.15 / 89.85 | 95.57 / 150.00 | 34–46 |
| D260 from scratch, cap 32 | 213.70 | 270.76 | 39.16 / 89.35 | 101.67 / 154.95 | 72–76 |
| D260 from scratch, default cap 16 | 213.30 | 271.27 | 39.13 / 89.50 | 101.56 / 155.55 | 61–69 |

Per-fold/seed rows (including Local-state info, iteration counts and absolute LL) are in `ladder/summary.txt`. Seed-0 A on fold 0 gives 217.84, against the earlier 217.1.

Paired differences, n = 6 (same fold and seed), mean ± SE:

| diff | total | Local-state | nonloc | rate | identity |
|---|---|---|---|---|---|
| B130−A | −11.48±0.36 | −1.70±0.61 | −9.78±0.42 | −0.24±0.01 | −1.47±0.62 |
| C130−B130 | +2.15±1.62 | −0.32±1.21 | +2.47±0.59 | +1.92±0.18 | −2.24±1.04 |
| C130−A | −9.33±1.46 | −2.02±0.86 | −7.31±0.97 | +1.69±0.19 | −3.71±0.68 |
| D130−C130 | −4.15±1.14 | −3.56±0.71 | −0.59±0.57 | −0.94±0.14 | −2.62±0.63 |
| D130−A | −13.48±0.61 | −5.58±0.66 | −7.90±0.52 | +0.74±0.09 | −6.33±0.63 |
| B260−A | −4.04±0.10 | +0.79±0.07 | −4.83±0.13 | −0.01±0.02 | +0.79±0.08 |
| C260−B260 | +0.09±1.02 | −1.12±0.76 | +1.21±0.65 | +1.21±0.13 | −2.34±0.66 |
| C260−A | −3.95±1.02 | −0.33±0.73 | −3.61±0.67 | +1.21±0.15 | −1.55±0.62 |
| D260−C260 | −0.04±1.01 | +0.03±1.06 | −0.07±0.43 | −0.71±0.18 | +0.75±0.93 |
| D260−A | −3.98±0.30 | −0.30±0.93 | −3.68±0.84 | +0.50±0.15 | −0.80±0.83 |
| D260 cap16 − cap32 | +0.06±0.28 | +0.31±0.25 | −0.25±0.19 | +0.06±0.09 | +0.25±0.21 |

### Confirmed
- **At 260 µm the crop alone produces the full loss.** C and D both match B to within ±1 SE, and D260−A here (−3.98) matches the earlier geometry fits (−4.8 / −2.9).
- **The loss lives in the non-local component, not the Local-state likelihood.** Cropping lowers Non-Local Continuous occupancy: 0.422 for A, 0.405 for B260, 0.392 for B130.
- **Refitting moves information from identity to rate.** After a crop, C gains +1.2 to +1.9 in rate and loses about 2.3 in identity.
- **At 130 µm, initialization costs about 4 nats/s at fixed support** (D130−C130).
- **The default cap of 16 does not matter at 260 µm** (D260 cap16 − cap32 is +0.06 ± 0.28).
- **Every local variant has a much worse absolute held-out LL than dense**: −338 to −2138 nats/s. Information vs the frozen flat cancels almost all of it. For example B260 is −1077 in absolute LL but −4 in information.

### Suspicions and caveats
- **Why the crop costs non-local gain is not established.** It could be a flatter likelihood away from the true position, or a change in how state competition plays out. It is also not shown whether the lost non-local gain is real replay/sequence content or spurious non-local evidence; non-local occupancy while running is not a quality score on its own. A per-electrode or per-event breakdown of the nonloc term is the natural next diagnostic.
- **EM is cap-limited.** Inner validation chose all 100 iterations in every run except C260 fold 0 seed 0 (61). A higher cap could move C and D relative to each other.
- **C130 refit gains differ by fold** (−1.4 on fold 0 vs +5.7 on fold 1), so C−B at 130 µm is noisy. Only two folds were run.
- **Fit times are not comparable across arms.** A, B and C ran on zephyr under CPU load of about 70–88, sharing GPUs with other processes (launched before the GPU rule). D ran on breeze.

### Compute and GPU rule
- After the coordinator's GPU rule arrived, I stopped the slot runners without touching their running C260 jobs (no kill).
- All 18 D jobs then went through `ladder_queue.sh`, which places a job only on a breeze GPU with no compute process, under 100 MiB used and 0% utilization, with at most 6 of my fits at once. No zephyr GPU qualified, because another user's idle kernels hold 420 MiB on every one.
- One race happened: D130_f0_s2 landed on breeze GPU 9 in the same minute as another agent's lagsweep job, and I let it finish.
- Everything has finished. No ladder jobs or tmux sessions are left on either host.
- Nothing was pushed or posted, and no library code was changed (package is `pkgladder/src` = origin/main cbbca2c7).

### Files
- Results: `/cumulus/edeno/lowocc/pr271/ladder/summary.txt`
- Per-run outputs: `/cumulus/edeno/lowocc/pr271/ladder/runs/<arm>_f<fold>_s<seed>.{json,log,_decomp.npz,_model.pkl}`, plus A's `_snap.pkl` and the `bundle*.pkl` files
- Checks and smoke tests: `/cumulus/edeno/lowocc/pr271/ladder/check/crop_f{0,1}.json` and `/cumulus/edeno/lowocc/pr271/ladder/smoke/`
- Progress log: `/cumulus/edeno/lowocc/pr271/ladder/progress.log`
