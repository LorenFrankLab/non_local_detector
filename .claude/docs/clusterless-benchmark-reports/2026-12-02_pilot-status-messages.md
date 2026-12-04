# pilot-status-messages

Agent report recovered from the session transcript (agent `af524faae2dbe3af2`). Working folder: `/cumulus/edeno/lowocc/benchmark/pilot/`. 32 message(s), 2026-12-02 16:37 to 2026-12-04 13:12 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 32 (2026-12-02 16:37 UTC)**

Pilot status: diagnostics are verified on CPU. Next I make the runner changes, then launch.
(a) Done and verified:
- SFA03 thr60 pca16 probe f0 smoke finished rc 0 in 5729 s. Peak RSS was about 31 GB and GPU memory about 23 GB. Zephyr had 3.6 TB free RAM.
- pilot/evaluate2.py + pilotlib.py (new files; eval/ untouched) save the model pickle, the per-spike npz, the per-row per-shank expected counts, the components json, the posterior summary (+ full posterior on fold 0), non-local content and 0.5·logdet. The wandering-offset score is in pilotlib but still needs its GPU test.
- Per-spike sum check on a CPU markglm run (rs58, 1 stream): 4208.529 + (−811.276) = 3397.254 vs Local 3397.254, diff 2e-4 nats.
- GOF offline script is done (gof/gof_pilot.py, #303 snapshot 21c6b3ad, CPU only). Adapter intensities match the fits to ≤3e-5 nats. About 13 h CPU for the fold-0 fits.
(b) Blocking: the runner changes (8-GPU global cap, MAX_GPUS file, PAUSE, tests) and one 3-stream GPU smoke per model family to measure diagnostic overhead. Any diagnostic over the overhead limit moves to an offline pass.
(c) ETA: runner and tests about 45 min. GPU smokes about 30–45 min after that, then the queue starts. So roughly 1.5 h, if GPUs are free.

---

**Message 2 of 32 (2026-12-02 16:40 UTC)**

The runner changes are in and all tests pass; no runner was running while I edited.
- eval/run_queue.sh now uses a global cap: it counts every gpulock_* directory under eval/.
- The cap comes from eval/MAX_GPUS, which now exists and contains 8. Missing or empty means 8. It is re-read before every launch.
- eval/PAUSE blocks new launches: "paused" is logged once and it re-checks every ~2 min. Running fits are never killed.
- The undo-if-over-cap step now uses the global count and also undoes a launch when PAUSE appears.
- New EVAL_SCRIPT variable: the pilot runs pilot/evaluate2.py through this same runner, so there is no second runner copy.
- The old versions are kept as run_queue.v1.sh and tests/test_run_queue.v1.sh. Both controls are documented in the script header and in eval/README.md.
- tests/test_run_queue.sh: ALL PASS on breeze and on macOS. That covers the old cases plus: the default cap of 8 counted over two hosts, the global cap across two fake hosts sharing a lock root (including the undo when the other host takes slots mid-check), PAUSE blocking and then resuming when removed, and MAX_GPUS raised mid-run taking effect at the next launch.
- GOF runs on CPU only and takes no GPU. The SFA03 smoke fit finished at 06:34, so nothing of ours is on a GPU now.
Next: GPU 3-stream smokes of evaluate2 per model family to measure diagnostic overhead, then the queue starts.

---

**Message 3 of 32 (2026-12-02 16:55 UTC)**

The pilot queue is running: 219 lines on breeze and zephyr, global cap 8, in tmux bench_pilot_main.
- Order: kde/markglm/markglm_l10, then probe thr100 (+ rs58 indep f0/2/4), probe thr60, probe_l10, flow, then #END.
- Each line runs pilot/evaluate2.py through eval/run_queue.sh with EVAL_SCRIPT.

GPU 3-stream smokes (rs58 thr100 amp f0; kde, markglm, markglm_l10, probe, probe_l10, flow):
- Scores are bit-identical to the phase-3 smoke values (e.g. probe 61.59/36.63, flow 59.20/34.86, markglm_l10 55.04/34.01), so evaluate2 changes no number.
- Per-spike sum check (spike terms + per-shank expected = json Local × held s): |diff| ≤ 0.063 nats out of 7,600–9,700 nats (≤ 8e-6 relative, float32) for all six.
- Component checks for the mixtures: the per-spike term rebuilt from log g_k + log λ_k matches the package to ≤ 3e-5 nats for markglm/probe/l10, and to 3e-3 for flow (its float64 flow vs the package's float32). The per-component information sums to the total within 1e-3 nats.
- Overhead: the wandering-offset score costs 80–220 s even on 3 streams (113 offset evaluations), over 15%, so it is now an OFFLINE pass: `evaluate2.py --load-model <pkl> --offset-only`, queued later through the same runner/cap. Inline overhead without it: probe 5%, flow 15%, markglm 30%, kde 62% (the KDE per-spike evaluation). The last two are minutes in absolute terms on cheap fits, and the per-spike file is what the sum check needs.
- 3-stream offset result: σ = 2 cm, 20 ms windows raises Local from 31.4 to 47.5 nats/s for markglm, 34.3 to 47.1 for kde. Same direction as RS58's earlier +90.

Other numbers:
- Pickle sizes on 3 streams: 67–104 MB. Disk estimate for the whole pilot is about 150 GB (fold-0 full posteriors ~0.6–2 GB each × 72, KDE pickles the largest), so full posteriors are kept for all models.
- Budget projection from the SFA03 smoke (5729 s, RSS 31 GB, GPU 23 GB): about 130 GPU-h + 15% ≈ 150 GPU-h, under 250. So probe_l10 and flow are queued too.
- GOF agent (CPU only) is measuring real-data cost for gof/TIMING.md and then processing fold-0 pickles as they appear.

---

**Message 4 of 32 (2026-12-02 17:10 UTC)**

Artifact intervals and NaN speed on the pilot datasets: nothing to re-run, and the queue kept going.

1. Artifact-removed intervals:
- **j16:** on all 15 shanks, the removed time is the complement of `artifact_valid_times` inside the epoch, which is [1625935713.8607147, 1625935757.6995425]. That is bit-identical to its single recording gap (same float on both ends; the valid interval starts exactly at the gap end). It is already masked as unobserved, so the j16 fits stand.
- **rs58:** per-shank removed time is 0.36–1.10 s over 1211 s: dozens of ~1–2 ms snippets plus a few 0.05–0.43 s pieces, NOT masked. That is ≤0.09% of time per shank. Accepted as negligible and to be noted in PILOT.md.
- **sfa03 CA1:** 0 s.
- For the full stage, per-shank masking is needed wherever per-shank artifact time is non-trivial. It is not implemented; flagging it.

2. NaN speed on j16:
- The 28 NaN cache samples form one run at the epoch start, inside the masked gap. That is 466 bins of fold 0, all masked: 0 observed bins affected on any fold. rs58 and sfa03 have no NaN speed.
- I added an explicit guard to pilot/evaluate2.py: it records `nan_speed_bins` {total, observed} and asserts observed == 0 ("recompute speed from xy"). Jacob would trip it, not silently lose bins.
- The edit was made under PAUSE (seconds), with an atomic mv; the runners never logged a pause. Fits launched before it lack the field; that's verified 0 by the check above.

---

**Message 5 of 32 (2026-12-02 17:21 UTC)**

I fixed a spike-to-bin bug in the pilot diagnostics; the scores were never affected. The GOF agent found it. The queue was paused only for the ~3 min fix.
- **Cause:** t = arange(t0, t1, 0.002) with t0 ~1.7e9 s is really spaced 2.0000935 ms. So `round((s − t0)/0.002)` drifts from the true bin, by up to 28 bins at the end of rs58, 80 bins (160 ms) on sfa03 and 34 on j16.
- **Where it mattered:** only the spike-to-row bookkeeping. That is the held/train spike counts in the json, which spikes are dropped as falling in masked gap bins in the per-spike file, and the per-spike row/speed/running flag.
- **Scores:** predict uses real times with time_edges_from_centers, so information, Local, calibration and the sum check's Local target are unaffected. The same counting quirk exists in eval/evaluate.py's n_spikes. I left eval/ untouched.
- **Fix:** in evaluate2.py and pilotlib.py, spikes are now assigned by searchsorted on the decode grid's own edges, and the json records `spike_bin_rule`. On CPU, rs58 markglm fold 2 (which has a 2 ms gap at 622 s) gives a sum-check diff of −1.4e-3 nats out of 3112.6.
- **Re-runs:** the 20 fits finished before the fix were moved to pilot/runs_oldbin/ and re-queued; they are cheap kde/markglm. A tmux sweep (bench_pilot_sweep, 2 h) does the same for the 6 old-rule fits still running when they finish.
- **Bonus:** the old copies double as reproducibility evidence, since the re-fit scores should be identical.

---

**Message 6 of 32 (2026-12-02 18:05 UTC)**

PAUSE was mine; the fix is in and PAUSE was removed at 10:05 server time.
- **What failed:** pilotlib.per_spike_terms gives every spike its own bin. Same-shank spikes can be one sample apart (33 µs on rs58/sfa03, 66 µs bins), and the package rejects bins that narrow at t ≈ 1.7e9 s. All 11 failures were rs58 KDE fits; the same path would also have hit markglm/probe.
- **Fix:** those per-spike calls now use times relative to the run start (position_time, spike times and edges shifted together).
- **Check:** on rs58 markglm fold 2 (CPU), per-spike terms match the unshifted version to 1.5e-5 nats, and the sum check gives −1.6e-3 nats out of 3112.6.
- **Re-queue:** all 11 failed .claim dirs are deleted (release_failed.py: claim present + no json + log "Exit status" ≠ 0). A tmux loop (bench_pilot_sweep, every 5 min) keeps doing that, at most 2 retries per line, and also re-queues fits finished under the old spike-bin rule.
- **Disconnect:** none of my commands were cut. I verified that pilotlib.py has the fix, PAUSE is gone, both bench_pilot_main runners are alive, and the claims were released.

---

**Message 7 of 32 (2026-12-02 18:27 UTC)**

The GOF cost numbers are in /cumulus/edeno/lowocc/benchmark/pilot/gof/TIMING.md, from the GOF agent: KDE dominates, so GOF runs on fold 0 only with a 5,000-spike cap.
**Measured on one real shank (#303 model checking, called as is, CPU):**
- **KDE** dominates. Cost grows with held-out × training spikes × mark dimensions.
  - rs58 thr100 amp shank 0, uncapped (6.6k held-out, 19.8k training, 31 dims): IRCM 333 s, MDCI 203 s.
  - j16 thr60 amp (41.8k held-out, 173k training, 4 dims), measured at 1k/5k/20k spikes: IRCM 77/306/1724 s. Extrapolated uncapped: about 63 min IRCM and 30 min MDCI, with +10.7 GB RSS for MDCI.
- **Mark GLM and probe:** IRCM 4–40 s, MDCI 1–6 s. **Flow** (ground intensity only): about 2 s.
- **multivariate_ks_test:** 40–65 s per call, for every model.
- **pearson_chi_squared_test** can't run at ~31 dims (it would allocate 34 GB).

**Where the time goes:**
- KDE: about 70% is the sequential Rosenblatt CDF (`GaussianMixtureConditionalCDF.transform`). It is single-threaded float64 NumPy, about half of it logsumexp. About 26% is the JAX ground intensity along the trajectory.
- Mixtures: about 83% is the ground intensity, specifically `EigenmodeBasis.design_matrix` through scipy `RegularGridInterpolator` at every 2 ms sample, rebuilt for every shank and every call.
- Python loops over spikes are not the cost.

**Projection for the 216 pilot fits, all shanks, one 8-core process:**
- Package as is, uncapped: about 1,000 h for fold 0 and 3,000 h for all folds; 98% of it is KDE.
- Package as is, capped at 5k: about 89 h for fold 0 and 267 h for all folds.
- The agent's pass (5k cap, IRCM only, KDE CDF on 8 workers, cached null): about 13 h for fold 0 and 39 h for all folds.

**What runs:** fold 0 only, 5,000 cap per shank for every model.
- Done so far: 6 smoke fits and 4 j16 fold-0 fits.
- Two CPU watchers are processing new fold-0 pickles.
- TIMING.md ends with ranked optimization targets for the package branch.

**Still unmeasured:** KDE at ~31 dims with 140k–275k training spikes (rs58/sfa03 thr60). It is the main extrapolation risk and gets added when those pickles land.

---

**Message 8 of 32 (2026-12-02 19:58 UTC)**

The three joint-uniformity tests are calibrated (gof/CALIBRATION.md, gof/calibration.csv) and are now scoring the fold-0 fits.

**Setup:** n = 5,000; d ∈ {4, 16, 26, 27, 28, 30, 31, 32}, each as marks and as marks + ISI. 400 null and 200 alternative simulations per case. "contam" = 5% of rows get z × 3.

**Type-I at α = 0.05:**
- Norm test: 0.035–0.065.
- Correlation, χ² approximation: 0.045–0.070. It holds at n = 5k up to d = 33, so real data uses it; the simulated null is cached as a backup.
- Projection (64 directions, Bonferroni): 0.028–0.062.
- Per-dimension KS (Bonferroni): 0.030–0.060.
- #303 multivariate KS: 0.035–0.058 at d = 4, but 0.000–0.010 at d ≥ 28 (degenerate).

**Power** (wide/narrow = z scaled 1.3/0.8):

| test | wide / narrow | copula ρ = 0.3 | contam |
|---|---|---|---|
| norm | 1.00 / 1.00 at every d | 0.98–1.00 | 1.00 |
| projection | 1.00 / 1.00 | 1.00 | 0.22–0.53 |
| per-dim KS | 1.00 / 1.00 | ~0.05 | 0.37–0.53 |
| correlation | ≤ 0.10 (blind by design) | 1.00 | 1.00 at d ≥ 16; ~0.5 at d = 4 |
| #303 multivariate KS | 1.0 at d = 4, ~0.2 at d = 16, ≤ 0.04 at d ≥ 26 | 1.00 | 0.00–0.48 |

**Effect sizes:**
- The spread ratio recovers scale²: 1.69 for wide, 0.64 for narrow.
- Under contamination, the spread ratio rises to ~1.38 while the median ratio stays at ~1.02, and the tail fraction is 0.03–0.05 against 0.001 nominal.
- Copula gives max |r| ≈ 0.33, against 0.02–0.05 under the null.
- Heavy tails alone also make the correlation test reject, at max |r| ≈ 0.06–0.07. So a failure is called "missing dependence" only when max |r| > 0.1.

**MDCI is not computed:** gof_pilot runs IRCM only, and adding MDCI costs about 60% more KDE time plus up to 11 GB. The joint tests use the IRCM uniforms only.

**Running now:** rescore_joint.py on CPU every 10 min adds `joint_tests` to each fold-0 _gof.json and regenerates gof/JOINT_TESTS.md.

---

**Message 9 of 32 (2026-12-02 20:12 UTC)**

The GOF agent is adding MDCI for the markglm, markglm_l10, probe and probe_l10 fold-0 fits.
1. MDCI:
- The joint tests run on the MDCI mark coordinates only. The rescaled-time coordinate gets its own uniformity test, and the reason is noted in CALIBRATION.md and JOINT_TESTS.md.
- It uses the same 5k cap and tests, CPU only and non-blocking.
- KDE MDCI stays "not computed" until the package branch is optimized; flow has no mark adapter.
- It covers the existing fits and the new ones as they land; the agent will report an MDCI vs IRCM table.
2. extract_next: none of my scripts reference it (grep over pilot/*.py, pilot/*.txt, pilot/gof/*.py, eval/*.py, eval/*.sh, eval/README.md finds nothing). The pilot reads only data/ caches.

---

**Message 10 of 32 (2026-12-02 20:29 UTC)**

MDCI now covers every non-KDE fold-0 fit that exists, with 0 failures.
- That is 18 pilot markglm/markglm_l10 fits (j16, rs58, and sfa03 at thr100) plus the 4 diagsmoke mixtures.
- Cost is ~1.3 s per shank; it uses the same 5k-capped spikes as IRCM.
- The joint tests ran on the mark coordinates only; the restriction is noted in CALIBRATION.md and JOINT_TESTS.md.

**Mark coordinates:** MDCI tells the same story as IRCM. Rejections are identical, median ratios and tail fractions agree within ~0.02, and max |r| is equal or slightly higher. Examples (IRCM/MDCI):

| fit | median ratio | tail fraction | max \|r\| |
|---|---|---|---|
| rs58 thr100 amp markglm | 1.021/1.015 | 0.036/0.035 | 0.075/0.075 |
| j16 thr100 pca16 markglm | 1.106/1.087 | 0.041/0.039 | 0.18/0.22 |
| smoke probe | 0.963/0.962 | 0.0096/0.0096 | 0.071/0.081 |

markglm_l10 matches markglm within ~0.02 everywhere.

**New information:** the MDCI time coordinate is rejected on 87–100% of shanks, with KS D 0.02–0.15. That is consistent with the rescaled-ISI rejections: spikes of a given mark fire at times along the held-out trajectory that the model doesn't predict.

**sfa03 thr100:** same pattern as rs58, with more residual dependence (max |r| 0.14–0.19).

Loops continue every 10 min. The hand-written read gets refreshed when the probe/flow pilot fits land.

---

**Message 11 of 32 (2026-12-02 20:33 UTC)**

Both prototypes, A (per-component time-rescaling KS) and B (per-spike PIT, σ = 0/2/4 cm offsets), are now with the GOF agent, with your full spec. The β q(m) tail caveat check is included.
- Rules: CPU only, non-blocking, fold 0 first, 5k cap, simulated-data validation before trusting either.
- It reports a short summary on the existing markglm fits before the probe/flow fits land; I'll forward it.
- Heads-up on the caveat: earlier it measured β = 5e-13 Hz, with the background's median share of a spike's intensity at 1e-17–1e-25. So I expect the tail excess not to be background; it is checking the tail spikes specifically.

---

**Message 12 of 32 (2026-12-02 21:11 UTC)**

GOF prototypes A (per-component rescaling) and B (per-spike PIT) have first results, in gof/COMPONENTS_PIT.md (+ _notes.md).
- **Coverage:** 8 pilot markglm fits (j16 thr100/60, sfa03 thr60) plus the 6 rs58 smoke fits. The rest are filling in. Watcher `gof_comppit` (CPU 40-47) covers new fold-0 fits, flow included.

**Validation on spikes simulated from a fitted markglm/probe:**
- A: 4–9% of components reject on ≥3 of 5 draws.
- B (σ = 0): coverage at 10/50/90% is within 0.02 of nominal; KS D floor 0.01–0.05 (rates evaluated at 3 cm bin centres).

**A (per-component time rescaling):**
- Rejection rates: 77–94% of markglm components reject, against 61–64% for probe/probe_l10/flow on the smoke shanks.
- Where the misfit is: it grows with component information (Spearman 0.44–0.70) and burstiness (share of < 5 ms intervals, ρ 0.46–0.63). So it sits in strong, informative, bursty unit-like components.
- Where it is not: weak components reject less, partly from low power. Net-negative-info and near-duplicate components reject at about the same rate as the rest.
- Background label: about 1–2 spikes per draw on j16 amp, but about 120 (j16 pca16) to about 860 (sfa03 thr60 amp). These are outlier marks no component explains.

**B (per-spike PIT):**
- Pooled: mildly overconfident, mean u 0.52–0.55, 50% coverage 0.42–0.47.
- Running (> 4 cm/s): strongly overconfident, mean u 0.62–0.69. A σ = 4 cm offset makes it about calibrated (0.52–0.53), consistent with the wandering-offset Local score.
- Still: under-confident, 0.23–0.37, and worse with the offset.
- Extra 60 µV spikes: about as calibrated as 100 µV spikes, slightly worse. Mean u 0.523–0.554 vs 0.513–0.545; KS D 0.04–0.09 vs 0.03–0.07.
- Near-duplicates (same-shank neighbour < 0.2 ms): the most overconfident class, mean u 0.55–0.63 against 0.50–0.53 for neighbours > 5 ms, falling steadily with the interval.

**Tail caveat:** the IRCM tail spikes are not background-driven. Only 0.4–5.9% of them have background share > 0.5, and their median share is about 1e-12.

---

**Message 13 of 32 (2026-12-02 21:11 UTC)**

The B correction is with the GOF agent, who will re-run the existing fits and message me with the speed-conditional numbers. Meanwhile the cheap block of the pilot is done and reproduces exactly.
- **B correction:** the speed-conditional PIT uses the running-bin and still-bin occupancy priors, next to the pooled one, for σ = 0/2/4 cm. It is validated on simulated spikes within each speed class. The caveat on time-dependent neighbour-interval and burst splits will be noted. The write-up leads with effect sizes compared against the simulated floor, not raw p-values; the same goes for A.
- **Cheap block:** done, with no persistent failures. That is 108/108 fits: kde, markglm and markglm_l10 × 3 datasets × 2 thresholds × 2 features × folds 0/2/4.
- **Completeness:** check_results.py passes 110 of 110 jsons, including the first 2 probe fits.
- **Reproducibility:** the 26 fits re-run after the spike-bin fix have identical info, Local and coverage to their pre-fix runs: |Δ| = 0.0 exactly.
- **Probe:** the thr100 block is running.

---

**Message 14 of 32 (2026-12-02 21:32 UTC)**

The GOF agent now has the optimized-branch switch, spec unchanged.
- Snapshot: detached snapshot of 8ffc83921 at /cumulus/edeno/nld-gofopt-pilot with its own venv. It does not touch /cumulus/edeno/nld-gofopt.
- GPU: exactly one, taken through eval/run_queue.sh (PY= the new venv, EVAL_SCRIPT= a GOF driver, one queue line), so it inherits the lock, the MAX_GPUS cap and PAUSE, and releases the lock when done.
- Scope: fold 0, uncapped, everything including KDE MDCI. It falls back to the 5k cap for sfa03 thr60 KDE if that doesn't fit, and compares capped vs uncapped.
- New-measure code stays self-contained in gof/ for a later package PR.

Pilot status:
- The cheap block (108 kde/markglm/markglm_l10 fits) is done. Probe thr100 is running.
- Early finding to check: rs58 markglm without the prior has catastrophic Local on fold 4. Local is −8,834 nats/s at thr100 amp and −34,740 at thr60 amp, with max visited rate only 2–7 kHz. I suspect held-out positions unvisited in training; the per-spike split by occupancy/wall distance will test that. The l10 prior removes most of it: one l10 fold, thr60 amp f4, is still at −341.

---

**Message 15 of 32 (2026-12-02 21:36 UTC)**

The extreme-spike diagnostic is with the GOF agent, with the full spec.
- What it does: classes (a) positional vs (b) marginal atypicality, the running/still / non-local probability / cross-shank / common-mode / clips breakdown, and figures, written to gof/EXTREME_SPIKES.md.
- Runs: on CPU, non-blocking, behind the optimized-branch GOF switch.

One constraint conflict, item 4 (licks/DIO): my original brief forbids Spyglass access. I told the agent to check the NWB files directly, read-only with pynwb/h5py, and NOT to connect to the Spyglass database; if that isn't possible, it reports so. If the user wants Spyglass DIOEvents queried read-only, please say so explicitly.

Also, the rs58 markglm fold-4 collapse is confirmed. It comes entirely from the expected-count term at rows in interior bins unvisited in training: one bin's summed rate is 3.8e7 Hz, against a max of 8,150 Hz over visited bins. Fold 4 spends 9.6 s of held-out time in unvisited interior bins. Spikes there are fine (+27 nats/s). The l10 prior fixes it: expected term −203 vs −9,129 nats/s.

The "rate > 1e4 Hz in visited bins" criterion misses this. I'll add an unvisited-bin rate column in PILOT.md.

---

**Message 16 of 32 (2026-12-02 21:37 UTC)**

The PIT speed-conditional result is in: you were right, the running/still split came almost entirely from the pooled prior.
**Validation (simulated from the true model):**
- Pooled prior: running/still mean u 0.686/0.367 for markglm and 0.672/0.390 for probe. That is the same pattern the real data showed.
- Speed-class prior: both classes calibrated within the floor, mean u 0.508–0.554.

**Real data, 9 markglm fits:**

| prior, σ | running mean u | still mean u |
|---|---|---|
| pooled, σ 0 | 0.627–0.689 | 0.234–0.367 |
| speed-class, σ 0 | 0.507–0.558 (cov50 0.41–0.48) | 0.499–0.527 (cov50 0.46–0.50) |
| speed-class, σ 2 | 0.42–0.46 | 0.34–0.37 |
| speed-class, σ 4 | 0.39–0.43 | 0.29–0.32 |

- Per-spike PIT is calibrated about at the floor. The position offsets make both classes under-confident, so the per-spike PIT gives no evidence for a wandering represented position.
- The agent retracted its earlier "σ = 4 fixes running" reading. The write-up now leads with effect sizes against the simulated floor. Component A misfit is called when √n·D exceeds the simulated 95% point of 1.36.

**Unchanged:**
- 77–94% of markglm components are misfit. The misfit sits in the informative, bursty components, not in net-negative-info or near-duplicate ones.
- Extra 60 µV spikes are only slightly worse than 100 µV ones: mean u 0.547–0.554 vs 0.535–0.546.
- Near-duplicates are the most overconfident class (0.55–0.63). Neighbour-interval splits carry the time caveat.

**Other items:**
- Lick/DIO: the agent will try NWB first, then read-only Spyglass via extract/spyglass_io.py. It records the source and never prints credentials.
- The optimized-branch GPU pass is being set up: worktree 8ffc83921 at /cumulus/edeno/nld-gofopt-pilot, one-line runner queue.
- PILOT.md will count catastrophic by either criterion, with an unvisited-bin rate column. The script (pilot/unvisited_rates.py) is written.

---

**Message 17 of 32 (2026-12-02 21:41 UTC)**

I passed your correction to the GOF agent.
- **DIO:** a weak, optional proxy. The agent lists DIO channels by name and description, reports enrichment only as suggestive, and does not treat a lack of alignment as evidence against lick or head-bump artifacts.
- **Main artifact evidence:** from the data itself, namely common-mode / same-sign, waveform shape, temporal clustering, cross-shank coincidence, amplitude, plus an IMU/accelerometer if the NWB has one.
- **New section in EXTREME_SPIKES.md, "artifact leakage through the current extraction":** what fraction of class-(b) spikes still carry artifact signatures after the coincident filter. On rs58 it also compares the filtered and unfiltered (thr100_indep) caches.

---

**Message 18 of 32 (2026-12-02 23:45 UTC)**

The extreme-spike clip galleries are ready for all three sessions (20 clips each of class a / class b / reference; titles give |peak| µV, half-width and flags):
- /cumulus/edeno/lowocc/benchmark/pilot/gof/extreme/j16_0710_02_r1_clips.png
- /cumulus/edeno/lowocc/benchmark/pilot/gof/extreme/rs58_06_r3_clips.png
- /cumulus/edeno/lowocc/benchmark/pilot/gof/extreme/sfa03_0904_08_r4_ca1_clips.png

Report: gof/EXTREME_SPIKES.md (+ _notes.md). It covers 29 fold-0 markglm/l10/kde fits; probe/flow get added as they land.

**Classes:**
- Class (b), marginally atypical, is 68–97% of extreme spikes for markglm and 41–93% for KDE.
- KDE class (a) sits at P(non-local) 0.96–1.0 vs 0.36–0.53 for reference spikes. This is partly circular: the decoder saw those spikes.

**Cross-shank signal** (raw e-series, h5py read-only, 300–6000 Hz, ±1 ms):
- At 4 MAD, 83–86% of rs58 reference spikes already qualify (the noise ceiling on 30-channel shanks), so the criterion is ≥ half the other shanks above 8 MAD.

| | rs58 | sfa03 | j16 |
|---|---|---|---|
| class (b) | 15–21% | 9–25% | ~0–1% |
| reference | 5–7% | 0.3–1.4% | ~0.5% |

**Amplitude:**
- Above the shank's reference 99.9th percentile: class (b) 4–36%, reference 0–0.5%.
- Above 500 µV: up to 13% (j16) and 47% (sfa03 KDE).

**Shape:**
- Half-width or trough-to-peak above the reference 99th percentile: only 0–5% of class (b), except 13% for sfa03 KDE.
- Template correlation is lower for class (b) on rs58 and sfa03.

**Class (b) split.** The reference's own "artifact" rate under the same rules is 1–9%.
- Likely artifact: 14–31% on j16/rs58, 20–34% on sfa03, and 67% for sfa03 thr100 amp KDE.
- Likely overlap/burst (same-shank neighbour < 1 ms): 8–71%.
- Likely rare large unit: 2–59%.
- On j16 the "artifact" group is mostly just "large", and those look physiological in the gallery.

**Head motion** (strongest direct artifact evidence):
- Only sfa03 has a headstage accelerometer/gyro recorded. rs58's channels are zero in this epoch; j16 has none.
- On sfa03, class (b) is 3–10× enriched near top-0.1% jerk samples (±20 ms): 13–59% of class (b) vs 4–6% of reference. Class (a): 6–57%.

**DIO:**
- Every session has DIO: j16 Poke/Pump/Light 1–6; sfa03 arm/back/center pokes, pump, light; rs58 unnamed din/dout, with din15/16 at ~30 Hz excluded as the camera clock.
- No enrichment: ~1–3% of spikes in every class are within ±20 ms of a DIO edge. Suggestive only, and not evidence against lick artifacts.
- Source: the raw NWB files, read-only. Spyglass was not needed.

"Not common-mode, so not artifacts" is dropped from the write-up.

**Coincident filter:** phase 1 saved only session totals: rs58 94,055 (60 µV universe) / 4,002 (indep), sfa03 295,265 / 22,174, j16 878 / 94. The rs58 thr100 vs thr100_indep comparison waits for the indep probe fits.

**Uncapped GPU GOF pass** (8ffc83921, one A100 via run_queue):
- 13/45 fits done.
- Capped vs uncapped agree on the first 6: effect sizes within ~0.005, decisions on 93–100% of shanks.
- Device memory ~0.5 GB for the mixtures.
- Most of its wall time is CPU-side (prototypes A/B in NumPy), so its GPU lock is often idle. This is within the approved one-GPU budget. The KDE thr60 cases, including the sfa03 memory question, come last.

---

**Message 19 of 32 (2026-12-02 23:46 UTC)**

The uncapped GPU GOF pass is 21 of 45 fold-0 fits done in about 2 h, and so far the 5k cap changes no conclusion.

**Capped vs uncapped:**
- Effect sizes agree within about 0.01. Examples: j16 thr100 amp markglm spread 1.099/1.099 (85k vs 45k spikes); rs58 thr100 amp probe spread 0.984/0.988, tail 0.0075/0.0084.
- Decisions agree on 80–100% of shanks. The disagreements are the norm test on a few j16 thr60 shanks with p near 0.05.
- Ground test and A shares are identical, since both passes use all spikes. Mean u in B is 0.005–0.015 lower uncapped.

**Cost:** device memory about 0.5 GB per mixture. Most wall time is CPU-side A/B in NumPy, which idles the GPU. Running A/B on CPU outside the runner next time would free it.

**Still pending:** sfa03 mixtures and all KDE fits, including the sfa03 thr60 KDE memory question. A second GPU pass at the end will cover the probe/flow fits that land later.

**Correction:** class (b) above 500 µV reaches 22% on j16 (markglm thr100 amp), not 13%.

Live table: gof/UNCAPPED.md, refreshed every 30 min.

---

**Message 20 of 32 (2026-12-02 23:50 UTC)**

The GOF pass is now split between GPU and CPU.
- **GPU:** the GPU 7 lock was released at 15:48. The runner removed it after a clean SIGTERM of the agent's own driver, and nvidia-smi confirmed it gone. The GPU-only job (IRCM + joint tests/MDCI, KDE last) is re-queued as one runner line and holds 1 lock (GPU 0); 29 fits remain.
- **CPU:** prototypes A/B run outside the runner on CPU cores 76-79 (tmux gof_gofu_ab).
- **Correction:** the j16 > 500 µV figure is fixed in EXTREME_SPIKES notes: 7–22% across fits, 22% for markglm thr100 amp.

First GOF read on the probe pilot fits (thr100, j16, rs58 both caches, sfa03), compared with the mark GLM:
- **Tails:** much lighter, 8–11× nominal vs 13–41×.
- **Core:** slightly too wide on 30-channel probes (median ratio 0.90–0.97).
- **Misfit components (A):** fewer, 60–79% vs 77–94%.
- **Per-spike confidence (B):** more overconfident per spike than markglm and beyond the simulated floor. Speed-conditional mean u is 0.57–0.58 running and 0.52–0.60 still.

---

**Message 21 of 32 (2026-12-02 23:53 UTC)**

I've taken over the GOF loops and the pass watch.
- **pass2:** running in gof_gpupass on GPU 0 via run_queue (pass2.json shows 1 of 29 fits done so far). I'm watching for "finished" in its json.
- **Late fold-0 fits:** gof_gpu_pass.py picks up any fold-0 fit with a .pkl and no complete _gofu.json, so a pass3 line covers them. I'll queue it through the runner (one lock) once the pilot's last fold-0 fits have landed: probe thr60, probe_l10, flow.
- **PILOT.md:** GOF results, pass2's sfa03 thr60 KDE memory/timing and anything newer in gof/ (JOINT_TESTS, COMPONENTS_PIT, EXTREME_SPIKES, UNCAPPED) will go in.
- **Pilot progress:** probe thr100 is 20 of 21 fits done; probe thr60 is running.

---

**Message 22 of 32 (2026-12-03 11:57 UTC)**

Pilot status at 04:00 server time: flow starts within the hour, and the total projects to about 200–240 GPU-h, under 250 but tight. Nothing has failed persistently (KEEP FAILED count 0).

**Progress:**
- kde, markglm and markglm_l10 are 108/108 done. probe is 39/39 (including the rs58 indep fits). probe_l10 is 30/36, with the last sfa03 thr60 fits running. flow is 0/36 and is next in the queue.

**Budget:**
- Used so far: 113 GPU-h in finished fits; 131 GPU-h of runner wall time including offset passes and failures.
- Surprise: j16 probe is the most expensive dataset, not sfa03. j16 thr60 probe fits take 3.6 h each, with 2 h of EM on 4-dim tetrode marks over 1.1M spikes. rs58/sfa03 probe fits take 0.6–1.2 h, faster than the RS58 estimate thanks to #302.
- Projection: flow at 1.1–1.9× probe means 57–98 GPU-h for 36 fits, plus about 7 for the remaining probe_l10, plus offline passes. That gives about 200–240 GPU-h in total, and about 8–12 h more wall time at 8 GPUs.
- Your plan's 115 GPU-h estimate is exceeded, mostly by j16 probe, the l10 arm and the inline diagnostics.
- If you want flow cut, for example dropping j16 thr60 flow or flow pca16 on some datasets, say so in the next hour. Otherwise it runs as queued.

**GOF uncapped GPU pass2 finished** (29 fold-0 fits, 4.4 h on one A100, 0 failures, no cap fallback):
- sfa03 thr60 KDE uncapped fits in device memory, with a peak of 34.5 GB. IRCM took 1543 s and MDCI 1587 s (amp); pca16 took 904/943 s.
- rs58 thr60 KDE peaks at 17 GB and takes 754/808 s. Mixtures need about 0.5 GB and 50–430 s per step.
- The late fold-0 fits (probe thr60, probe_l10, flow) get a pass3 line through the runner, with one lock, once flow fold-0 fits exist.

---

**Message 23 of 32 (2026-12-03 11:59 UTC)**

The j16 thr100 pca16 probe_l10 blow-up is fold 2. Running median MAP error is 73.9 cm there, against 14.0 (f0) and 10.3 (f4); probe on the same fold is 20.0 cm.
- **Not a fit failure:** information is 59.7 vs probe 65.0. Local is 34.8 vs 37.6 (running 62.2 vs 60.3). Max rate is 144 Hz, with 85 EM iterations.
- **Why:** on this fold the error of the p(x | non-local) MAP is bimodal for every model.
  - The 25th/75th percentiles are 7/115 cm for probe, 8/141 for probe_l10 and 6/101 for markglm_l10.
  - The far MAPs pile up at one place, around (x, y) ≈ (36, 135) cm, which gets 10–15% of the far bins.
  - The p(x | NL) posterior is diffuse while running: median 95% HPD area is 7,200–9,500 cm².
  - So its MAP falls on a high-mass spot rather than near the animal.
- **The median flips modes:** the share of running bins with error > 50 cm is 0.42 for probe, 0.53 for probe_l10 and 0.40 for markglm_l10. probe_l10 crossing 0.5 moves the median from the near mode to the far one.
- **When:** the far-mode stretches are contiguous 10 s blocks in the second half of the fold, 50–160 cm off.
- **In PILOT.md:** I'll report it as a fragile summary statistic, giving the far-error share and the HPD area alongside the median. I'll also flag the (36, 135) attractor; it is suspected to be a well or high-occupancy spot (unconfirmed).

---

**Message 24 of 32 (2026-12-03 13:03 UTC)**

The pilot now follows the roster rules. No running fit was touched.

**Runner:**
- eval/run_queue.sh launches fits with `nice -n 19 ionice -c3`.
- The new file was swapped in by atomic mv, so running runners keep the old inode. The previous version is kept as run_queue.v2.sh, and tests/test_run_queue.sh still passes on breeze and macOS (ALL PASS).
- Runners started earlier still launch at nice 10, so tmux `bench_pilot_renice` on breeze and zephyr renices pilot evaluate2 / GOF pass processes to 19 + idle IO every 60 s. All 16 current evaluate2 processes show nice 19 and idle IO.

**CPU:** I stopped the GOF loops I inherited: capped watchers A/B, capped comp_pit, timing watchers, rescore_joint and the extreme-spike watcher.
- Remaining CPU work is gof_gofu_ab (uncapped A/B, 4 cores, nice 19) plus two tiny table refreshers.
- Fold-0 GOF for the late fits will come from the uncapped pass3 through the runner, plus gofu_ab. I'll re-run the extreme-spike report once at the end, within 4 cores.
- Deferred to keep within 4 cores: the unvisited-bin rate rerun (2 cores). The criterion is now "summed rate > 1e4 Hz in an unvisited bin the held-out trajectory actually entered"; the old max over all unvisited bins flagged an sfa03 l10 fit at 13 kHz whose expected term was only −0.1 nats/s.

**Load:** breeze is at about 38. The other agents' check jobs are running on pilot pickles; I'm leaving them alone.

---

**Message 25 of 32 (2026-12-03 13:29 UTC)**

Flow is reordered; no fit was touched and no line was cut, still 36.

**Before:** 7 j16 flow lines were already claimed (all 6 of j16 thr100 + j16 thr60 amp f0) and are running or queued in their GPU slots. The other 29 were reordered.

**How:** run_queue.sh reads the queue through an open file descriptor for a whole pass, so an atomic replace alone would only take effect at the next pass. So I:
1. Held all 29 unclaimed flow lines with marker claim dirs, so no runner could take them out of order.
2. Atomically replaced queue.txt with the new flow order. #END was removed temporarily so a runner doesn't exit while lines are held.
3. Started a release loop, pilot/reorder_flow.py (tmux bench_pilot_reorder, nice 19). It releases held lines in order, keeping 2 open at a time, and re-adds #END when everything is released.
4. rs58 thr100 pca16 f0/f2 are released now.

**New order:**
1. rs58 thr100 pca16
2. sfa03 thr100 pca16
3. rs58 / sfa03 thr60 pca16
4. rs58 / sfa03 amp: thr100 first, then thr60
5. j16 thr60 amp f2/f4 and thr60 pca16 last

**ETA (server PST):**
- All 8 GPUs are busy: sfa03 thr60 probe_l10 and j16 flow. Slots free over the next 0–1 h.
- At flow ≈ 1.1–1.9× probe (rs58 thr100 pca16 probe was ~0.6–1 h), the first rs58 thr100 pca16 flow cell (3 folds) should land about 07:30–08:30.
- sfa03 thr100 pca16 should land about 08:30–10:00.
- rs58 / sfa03 thr60 pca16 should land about 10:00–12:00.
- Rough, depends on slot turnover.

---

**Message 26 of 32 (2026-12-03 14:21 UTC)**

Sharpness is added to pilot_tables.py, so the full stage gets it too. The saved files cover HPD area on every fold but entropy on fold 0 only.

**What the saved files hold:**
- `_postsum.npz` has the 95% HPD area of p(x | NL) per row for every fold, but no entropy.
- Entropy needs the full posterior, which only fold 0 saves (`_post.npz`). Fold-2/4 entropy would need a re-predict from the pickle, which costs GPU time, so it is not done.

**What's in the tables:**
- Every run now gets the median running 95% HPD area (cm²) next to cov95. It is fold-paired against probe in the ranking tables, and in the threshold and prior comparisons.
- A fold-0 section shows median p(x | NL) entropy (nats) and its equivalent area exp(H)·bin area, from new posterior_entropy.py, run at nice 19 on 2 cores at the end. Test: rs58 thr100 amp probe f0 gives H = 3.02 nats, equivalent area 182 cm².

**First flow result, one fold only (rs58 thr100 pca16 f0):**
- flow is +7.2 nats/s over probe on that fold, with the same 95% HPD area (230 vs 230 cm²).
- On all three folds, probe_l10 gains +7.2 ± 1.1 nats/s (3/3) over probe while being broader (HPD +47 ± 13 cm²) and better covered (0.765 vs 0.738).
- markglm is −26 nats/s with HPD +171 cm².

---

**Message 27 of 32 (2026-12-03 14:51 UTC)**

flow_l10 needs a real (small) code change in the flow fit, not just a merge, so I've stopped here. Nothing is built or queued yet.

**What exists:**
- No branch has flow plus the smoothness prior. origin/feat/clusterless-flow-mixture (b2ad8c2c8) has no `log_rate_smoothness_length`.
- #275 (dad04f307) merges into #272 cleanly for all source. I dry-ran it in a temporary detached worktree, now removed. The only conflicts are CHANGELOG.md and tests/likelihoods/test_eigenmode_rate_basis.py.
- #275 puts the prior into `sorted_spikes_glm.prepare_rate_map_basis(..., log_rate_smoothness_length, log_rate_smoothness_std)`, which builds a `penalty_matrix` on `PreparedRateMapBasis`. Flow uses those same functions but never passes the prior.

**Change needed, about 30–50 lines, all in clusterless_flow_mixture.py:**
1. The flow fit signature gets `log_rate_smoothness_length` / `log_rate_smoothness_std` (fixed ℓ only, no REML), with docstrings and validation via `rate_map_prior.validate_penalty_options`.
2. The defaults that the registry/params validation sees get those keys, so evaluate's `--set`/params path accepts them.
3. Pass both to the one `prepare_rate_map_basis` call (`full_prepared`, line ~3983).
4. Carry `penalty_matrix=full_prepared.penalty_matrix` into the per-fold `PreparedRateMapBasis` built for inner validation (line ~4015). Otherwise the inner-validation fits run without the prior.
5. Change the EM train objective's `l2_term` (line ~3426) to the quadratic form coef·P·coefᵀ when a penalty matrix is set. Today it uses only `l2_penalty`, which #275 sets to 0 under the prior, so the objective would silently omit the prior.

**Plan, if you approve:**
- Local branch `bench/flow-l10` from b2ad8c2c8, merge dad04f307, fix the two trivial conflicts, then make the edits above in one commit. Local only, no push.
- Snapshot at /cumulus/edeno/lowocc/pr271/pkgflow275/src. Add a `pr272_275` package entry and a `flow_l10` model to pilot/evaluate2.py, and record the commit in the json like the others.
- Verify: (a) flow with ℓ = None on the new snapshot reproduces b2ad8c2c's 3-stream smoke score bit-for-bit; (b) flow_l10 on 3 streams runs and its rate maps are smoother than flow's.
- Then queue the 12 fits (rs58/sfa03 × thr100/thr60 pca16 × f0/2/4) after the current flow lines and before j16 thr60, via the held-line releaser.
- Cost: about 1–2 h of my time plus 2 smoke fits. Budget: 12 flow-sized fits at ~1–2 GPU-h each is ~12–25 GPU-h on top of the ~200–240 projection.

Approve, or tell me to skip?

---

**Message 28 of 32 (2026-12-03 16:00 UTC)**

PAUSE is acknowledged and in effect: both runners logged "paused" at 08:00, so nothing new launches. Running fits finish (8 locks). I won't remove or work around it.

flow_l10 smokes, both done before the pause (rs58 thr100 amp f0, 3 streams):
- **Plain flow on the new snapshot vs the original:** not bit-for-bit, but differs by ~1e-6 relative. Info 59.20258 vs 59.20251 nats/s, Local 34.86165 vs 34.86178. EM iterations were identical (4/8/16).
- **Where the difference comes from: unknown yet.** It is either #275's merged GLM code or my objective edit. A merge-only fit (34d1753b7, no flow edit) is queued in the runner to tell them apart. It waits on the pause, since it needs a GPU.
- **flow_l10 works:** info 59.56 (+0.35), Local 36.92 (+2.06), Local still +1.13 (vs −0.81), max visited rate 262 vs 484 Hz.
- **Commit:** 229e9e90ecee8e9980883a8cdc7832803631905a on local branch bench/flow-l10 (merge commit 34d1753b7), worktree /cumulus/edeno/lowocc/pr271/pkgflow275. Not pushed.

The 12 flow_l10 fits are queued but held. The reorder loop releases them after the remaining rs58/sfa03 amp flow lines and before j16 thr60; nothing launches until PAUSE is lifted.

---

**Message 29 of 32 (2026-12-04 02:03 UTC)**

The KDE kernel-width sweep is queued as 36 lines, all held, to run after every remaining flow and flow_l10 line.
- **Arms:** named models in pilot/evaluate2.py, refit flat as for kde:
  - kde_w15 (whitened, waveform_std 1.5)
  - kde_w20 (whitened, waveform_std 2.0)
  - kde_uv24 (unwhitened, 24 µV)
- **Cells:** rs58 and sfa03, thr100 and thr60, pca16, folds 0/2/4.
- **Release order:** the reorder releaser lets them out after the 22 flow/flow_l10 lines still held. That includes j16 thr60 flow, which is "remaining flow". Order within the sweep is w15, then w20, then uv24.
- **Tables:** pilot_tables.py / diag_pilot.py include the new arms next to kde (3.0) and probe, with info, Local, coverage, HPD area, MAP error, far > 50 cm and catastrophic flags.
- **GOF:** the sweep fits are excluded from the GOF pass.
- **Expansion:** if 1.5/2.0 clearly close the gap to probe, I'll tell you before expanding to 1.0σ, amp or j16.

Runners resumed after the pause (it was lifted at ~18:00 server time). The merge-only flow diagnostic is in the runner queue too: one 4-minute fit. Turnaround depends on how many GPUs the user's jobs leave free.

---

**Message 30 of 32 (2026-12-04 02:17 UTC)**

The 1e-6 flow difference is located, and it is not my edit.
- **My flow edit is bit-for-bit neutral without the prior.** Flow on the merge-only commit 34d1753b7 (no flow edit) and on 229e9e90 (merge + edit) gives identical info (59.20257811190524), Local (34.86165146523424) and marginal LL.
- **The cause is the #275 merge.** Its rate-map / GLM code shifts plain flow by about 1e-6 relative against b2ad8c2c: info +6.4e-5 nats/s, Local −1.3e-4.
- **Comparisons:** flow_l10 vs flow differs in snapshot as well as prior. That float-level offset is ~1000× smaller than the 3-stream smoke's +0.35/+2.06 prior effect, and the 2× seed-noise tie threshold is ~2.4–3.6 nats/s, so it doesn't matter. PILOT.md will note it.
- **Cleanup:** the temporary merge-only worktree is removed.

---

**Message 31 of 32 (2026-12-04 13:12 UTC)**

The unwhitened 24 µV KDE on amplitudes (kde_uv24) is done: 18/18 fits, rc 0, 4–16 min each, no GOF pass.

**Headline:** it is below the whitened 3σ kde on information in 5 of 6 cells, and far below probe, probe_l10 and flow everywhere except j16 thr100, where everything ties. The one exception is sfa03 thr60, where it beats kde on information (+16.7 ± 8.1, 3/3) but still has lower Local.

**kde_uv24 − kde, fold-paired** (info, nats/s; Local):

| dataset | thr | Δ info | folds better | Δ Local |
|---|---|---|---|---|
| j16 | 100 | −3.6 ± 0.8 | 0/3 | −4.7 |
| j16 | 60 | −8.1 ± 1.5 | 0/3 | −13.1 |
| rs58 | 100 | −21.2 ± 0.1 | 0/3 | −27.5 |
| rs58 | 60 | −27.8 ± 1.0 | 0/3 | −42.5 |
| sfa03 | 100 | −7.7 ± 0.8 | 0/3 | −15.0 |
| sfa03 | 60 | +16.7 ± 8.1 | 3/3 | −12.7 |

**pilot_tables rows, amp, means over folds 0/2/4.** Δ is fold-paired vs probe. Run = Local while running, still = Local while still, err = median running MAP error, far = share of running bins with MAP > 50 cm, HPD = median running 95% HPD area.

| cell | model | info | Δ vs probe | Local | run | still | cov95 | HPD cm² | err cm | far |
|---|---|---|---|---|---|---|---|---|---|---|
| j16 100 | flow | 80.9 | +2.6 ± 2.3 tie | 63.6 | 89.6 | 25.7 | 0.897 | 8028 | 15.4 | 0.33 |
| | probe_l10 | 78.8 | +0.4 tie | 67.5 | 96.4 | 25.5 | 0.897 | 8952 | 17.3 | 0.34 |
| | probe | 78.3 | ref | 59.0 | 85.8 | 20.1 | 0.885 | 7993 | 15.9 | 0.34 |
| | kde | 77.5 | −0.8 tie | 55.1 | 76.7 | 23.8 | 0.901 | 8151 | 15.7 | 0.33 |
| | kde_uv24 | 73.9 | −4.4 ± 4.4 | 50.4 | 68.5 | 24.2 | 0.904 | 8175 | 16.5 | 0.35 |
| j16 60 | probe_l10 | 213.5 | +2.6 tie | 164.0 | 218.0 | 86.4 | 0.841 | 4211 | 9.2 | 0.24 |
| | probe | 210.9 | ref | 145.9 | 191.3 | 81.0 | 0.829 | 4351 | 10.9 | 0.27 |
| | flow | 205.2 | −5.8 | 142.0 | 190.6 | 72.0 | 0.829 | 4325 | 10.9 | 0.28 |
| | kde | 177.4 | −33.6 | 135.8 | 175.6 | 78.2 | 0.822 | 3820 | 10.9 | 0.25 |
| | kde_uv24 | 169.3 | −41.7 | 122.7 | 155.8 | 74.9 | 0.821 | 4093 | 11.9 | 0.28 |
| rs58 100 | probe_l10 | 250.5 | +11.7 (3/3) | 177.1 | 286.3 | 94.7 | 0.778 | 389 | 7.3 | 0.10 |
| | probe | 238.8 | ref | 108.2 | 226.3 | 17.0 | 0.746 | 336 | 8.0 | 0.11 |
| | flow | 234.5 | −4.3 | 133.8 | 245.2 | 49.7 | 0.773 | 466 | 8.1 | 0.12 |
| | kde | 201.4 | −37.4 | 125.5 | 127.8 | 128.4 | 0.719 | 315 | 8.5 | 0.15 |
| | kde_uv24 | 180.2 | −58.6 | 98.0 | 85.9 | 112.7 | 0.738 | 333 | 8.2 | 0.14 |
| rs58 60 | probe_l10 | 691.8 | +20.9 (3/3) | 365.7 | 567.9 | 222.5 | 0.630 | 136 | 6.3 | 0.09 |
| | probe | 670.9 | ref | −134.4 | 267.9 | −465.5 | 0.582 | 118 | 6.7 | 0.11 |
| | flow | 662.4 | −8.5 | −5012.5 | −1399.3 | −8335.4 | 0.583 | 124 | 7.0 | 0.12 |
| | kde | 508.3 | −162.6 | 264.3 | 140.6 | 380.9 | 0.551 | 180 | 9.2 | 0.22 |
| | kde_uv24 | 480.5 | −190.4 | 221.8 | 90.5 | 345.6 | 0.587 | 189 | 8.7 | 0.20 |
| sfa03 100 | probe_l10 | 107.6 | +2.6 tie | 53.7 | 130.3 | 16.7 | 0.847 | 1940 | 11.2 | 0.17 |
| | flow | 107.6 | +2.6 tie | 55.1 | 119.6 | 21.9 | 0.825 | 1644 | 12.6 | 0.19 |
| | probe | 105.0 | ref | 43.2 | 115.9 | 8.6 | 0.829 | 1588 | 12.4 | 0.20 |
| | kde | 89.7 | −15.3 | 40.1 | 101.5 | 10.8 | 0.867 | 2107 | 11.1 | 0.13 |
| | kde_uv24 | 82.1 | −23.0 | 25.1 | 79.4 | −0.7 | 0.870 | 1869 | 11.0 | 0.13 |
| sfa03 60 | flow | 398.5 | +41.9 ± 15.4 (3/3) | 103.0 | 205.0 | 41.9 | 0.512 | 202 | 13.1 | 0.24 |
| | probe_l10 | 371.7 | +15.1 (3/3) | 127.4 | 276.9 | 49.0 | 0.619 | 240 | 9.5 | 0.16 |
| | probe | 356.6 | ref | 98.9 | 246.1 | 22.6 | 0.608 | 258 | 10.2 | 0.20 |
| | kde_uv24 | 253.4 | −103.2 | 61.7 | 167.1 | 14.8 | 0.619 | 352 | 12.7 | 0.17 |
| | kde | 236.8 | −119.8 | 74.4 | 192.1 | 20.4 | 0.611 | 343 | 13.6 | 0.17 |

**Catastrophic folds:** kde_uv24 has 2, sfa03 thr100 f2 (Local −12.8) and thr60 f2 (Local −43.9), both from negative still-period Local (still −46 / −110). sfa03 fold 2 is also the fold where whitened kde goes negative while still; the rates are 163/610 Hz, so it is not a rate blow-up.

**Also visible above:**
- rs58 thr60 probe and flow mean Local are negative because of fold-4 unvisited-bin rates. probe_l10 fixes this.
- sfa03 thr60 flow wins on information but has the lowest coverage (0.512). sfa03 thr60 carries the line-noise caveat.

**Status:** every queued pilot line is now finished. That covers all flow, flow_l10 and the KDE width sweep (pca16), plus this run. PILOT.md stays on hold.
- Feature-panel interface sent to aa27d42ba4f25923b; waiting for its arms.
- The GOF pass3 on late fold-0 fits waits on your go-ahead.

---

**Message 32 of 32 (2026-12-04 13:12 UTC)**

GOF pass3 is ready to launch but not started. It queues behind the feature-panel arms, which haven't arrived from aa27d42ba4f25923b yet.
- **Coverage:** 34 late fold-0 fits (probe thr60 ×6, probe_l10 ×12, flow ×12, flow_l10 ×4). The driver now includes flow_l10 and skips the KDE width/unwhitened arms (kde_w15/w20/uv24/uv16), as requested. The previous driver versions are kept as .bak files.
- **How it will run:** gof/gpu_pass/run_pass3.sh, one runner line on one GPU, nice 19 through run_queue.sh, with A/B on CPU in the existing gof_gofu_ab loop.
- **When:** I'll start it right after the feature-panel lines are in the queue, so their lines are ahead of it.
