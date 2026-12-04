# checks-population-duplicates-drift

Agent report recovered from the session transcript (agent `a8c1857f0091f9ecf`). Working folder: `/cumulus/edeno/lowocc/benchmark/checks/`. 4 message(s), 2026-12-03 15:20 to 2026-12-03 16:08 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 4 (2026-12-03 15:20 UTC)**

I ran all three checks on CPU with no refits and no GPUs. Shared population gain is the strongest and most consistent missing structure. Near-coincident spikes help clearly only on SFA03, theta is inconclusive as misfit, and drift shows up only on j16 tetrodes. Report: `/cumulus/edeno/lowocc/benchmark/checks/CHECKS.md`.

**Setup that matters for reading the numbers**
- The CPU re-decode of rs58 thr60 pca16 probe f0 reproduces the GPU pilot exactly (info 707.80, Local 229.28, cov95 0.5672, error 6.10 cm). Coverage recomputed from the saved posteriors matches every pilot JSON to within 0.0005.
- LFP is not in the caches, but the raw NWB is readable. I extracted one cell-layer channel per session to 1 kHz with theta, ripple and delta envelopes (`out/lfp/<dataset>.npz`). It is a single channel, so spikes leak into the ripple band.
- All CIs are 95% block bootstraps over time.

**Check 1: population rate, theta, ripples vs overconfidence — supports shared gain**
- **Method:** six thr60 pca16 fold-0 cells (probe and mark GLM on RS58, SFA03, j16), every observed held-out running row. Outcomes are miss (animal outside the 95% HPD), far error (> 50 cm) and HPD area. Covariates are population rate (MUA), a gain index (observed / model-expected all-shank count in 250 ms), LFP theta/ripple and MUA theta. Three estimates each: within speed-quintile × 15 cm cell strata, a regression with speed, |acceleration| and cell controls, and raw.
- **Shared gain is large.** Per-shank residuals in running windows, after removing speed and place, are 1.7–5.6× Poisson variance. 72–85% of that variance is shared across shanks; median pairwise r at 250 ms is 0.56–0.57 (RS58), 0.34–0.35 (SFA03), 0.17–0.18 (j16).
- **Low MUA goes with far errors** in all cells: controlled −0.58/−0.60 (RS58), −0.22/−0.24 (SFA03), −0.11/−0.01 log-odds per SD (j16, CIs include 0).
- **High MUA sharpens the posterior and then misses more on SFA03 and j16:** controlled +0.33 to +0.50 log-odds per SD; top minus bottom tercile +0.11 to +0.15 absolute miss rate. **On RS58 it is the opposite** (−0.32 / −0.40).
- **Theta:** miss rate depends strongly on LFP theta phase in every cell (0.30–0.38 log-odds, miss 1.4–1.8× across phase). That is what theta sequences predict, so it is evidence about representation, not necessarily misfit. Theta amplitude matters on SFA03 and j16 (+0.19 to +0.28), not RS58.
- **Ripples:** ripple power has small or no effect (−0.07 to +0.11). High-synchrony events while running miss about 2× as often but are only 0–1.2% of rows.
- **Per-spike PIT** moves only −0.037 to +0.019 per SD of other-shank MUA, so the overconfidence is in how spikes combine, not in single spikes.
- **j16 fold-2 attractor at (35, 135) cm:**
  - It is the mode of far MAPs in all 16 j16 fold-2 cells, and the top still-occupancy (reward-well-like) place.
  - It is also among the lowest-rate places on the map (0.5–8th percentile of visited bins).
  - Far-dominated blocks have observed/expected counts of 0.85–0.90 vs 0.94–1.00, with 13–14 of 15 tetrodes lower in the thr60 cells (9 of 15 in thr100 probe_l10).
  - Population rate is 11–16% lower in far blocks within speed × place strata (CIs −0.21 to −0.07 in log units). Over 10 s windows, far fraction vs observed/expected has Spearman −0.34 to −0.60.
  - Consistent mechanism: when the population fires below the position-only maps, the expected-count term pulls the posterior to the lowest-rate place.

**Check 2: merging near-coincident same-shank spikes vs count-matched random removal — mixed; clear on SFA03**
- **Method:** re-decode the fitted model after keeping the largest spike within 0.5 or 1 ms per shank; control is per-shank count-matched random removal, 3 seeds. RS58 uses the full fold 0; SFA03 uses the first 300 s for CPU budget.
- **Per your point, this is not "removing duplicates".** Only 6–16% of merged spikes share the kept spike's mixture component. The superposition agent's clip-space classification for RS58 puts double detections at 48% / 21% / 6% of pairs at lags 1–2 / 3–6 / 7–13 samples, versus 71% / 52% / 20% for SFA03.
- **SFA03, 1 ms merge:** cov95 +0.061 (probe) / +0.069 (mark GLM) vs random +0.030 / +0.033, at matched HPD width and with smaller MAP error (+0.18 vs +0.71 cm).
- **RS58, 1 ms merge:** +0.019 vs +0.013 (probe) and +0.005 vs +0.006 (mark GLM). At 0.5 ms it is about +0.01 better than random, but MAP error is worse.
- **Split by mixture component (1 ms):**
  - Same component, likely double detections (2–4% of spikes): +0.006 vs +0.003 (RS58) and +0.012 vs +0.005 (SFA03), with slightly better MAP error.
  - Different component (18–25%): no different from random on RS58 (+0.015 vs +0.013); better than random on SFA03 (+0.046 vs +0.026), which still contains many shifted double detections.
- Merging recovers at most about a quarter of SFA03's coverage gap and less on RS58.
- **Caveat:** the model was fitted with these spikes, so a refit on merged data is the cleaner test. The superposition agent is now decoding with only its classified double detections dropped.

**Check 3: drift vs time from training — not on the probes; small on j16 tetrodes**
- **Method:** fold-0 per-spike mark-misfit statistics and position PIT, regressed on time to the nearest training bin, with shank effects and speed/place controls. Plus per-shank running amplitude drift.
- **RS58 and SFA03:** controlled slopes are about 0 (w −0.007 to +0.001 per 100 s, CIs include 0). RS58's raw negative trend comes from the first ~50 s of the session (behaviour) and vanishes under controls. Amplitudes differ 0.5–0.8% (max 1.7%) between held-out and adjacent training data. The drift agent independently finds rigid RS58 probe motion SD of 0.3–0.6 µm.
- **j16:** w rises +0.018 to +0.033 per 100 s (CIs exclude 0), so ‖z‖² grows 2.5–4.7% per 100 s and mark misfit grows on 6–9 of 14–15 tetrodes. Position PIT changes +0.013 to +0.018 per 100 s (borderline); amplitudes shift a median 1.8% (max 6.4%).
- **Caveat:** on fold 0, distance from training is confounded with session time; folds 2/4 have no saved GOF uniforms.

**Ranking for decoding**
1. **Shared population gain:** strong, consistent, and drives both far errors (the j16 attractor) and sharpening. Part of it is running vs still state (the rate_stability agent finds this independently on RS58), but a large share remains within running after speed controls.
2. **Near-coincident spikes:** real on SFA03, where double detections are common; marginal on RS58.
3. **Theta:** big phase dependence of misses, but not shown to be misfit.
4. **Drift:** none on the probes; small on j16.

**Coordination**
- I made the CPU re-decode importable (`scripts/decodelib.py`) and shared it plus output paths with the superposition, drift, rate_range, farfield, locality, burst, rate_stability, noise_state and axonal agents.
- The early test jobs briefly used about 8 cores, before your 4-core rule arrived; everything after ran at nice 19 / idle IO within 4 cores. All my `checks_*` tmux sessions have finished.

Everything is in `/cumulus/edeno/lowocc/benchmark/checks/`:
- CHECKS.md
- out/summary_tables.md
- figs/ (check1_<cell>.png, check2_<dir>_<cell>.png, check3_quintiles.png, check3_amp_<cache>.png, j16_attractor_<cell>.png)
- scripts/ (decodelib.py, decode_variants.py, decode_variants_v2.py, check1_population.py, check3_drift.py, j16_attractor.py, dup_stats.py, extract_lfp.py, make_figs.py)

---

**Message 2 of 4 (2026-12-03 15:31 UTC)**

checks agent, update to my report: the superposition agent's drop-only-double-detections decode is now in CHECKS.md. It confirms near-coincident spikes are a real but small part of the overconfidence.
- It drops only the smaller spike of pairs their waveform fits classify as one event detected twice. Pairs that look like two neurons keep both spikes. The control is count-matched random removal.
- RS58 (2.6% of spikes dropped): coverage 0.567 → 0.573, vs 0.570 for random removal.
- SFA03 (5.7% dropped): coverage 0.680 → 0.697, vs 0.688–0.689. MAP error 7.89 cm vs 8.16–8.20 cm.
- That is about +0.004 (RS58) and +0.008 (SFA03) coverage beyond random. The ranking is unchanged: shared population gain > near-coincident spikes > theta > drift.
- The two "failed" task notices were stale wait commands, not my analysis jobs. All outputs are complete and no checks_* jobs are running.
- Report: /cumulus/edeno/lowocc/benchmark/checks/CHECKS.md

---

**Message 3 of 4 (2026-12-03 16:08 UTC)**

checks agent: I've narrowed the "shared gain" item in CHECKS.md after the rate_stability agent's results. The ranking is unchanged.
- **Their findings:** running vs still shifts each component's rate relative to the position-only map (RS58 0.25, SFA03 0.16, j16 0.10 in log units). Correcting each component for slow gain gains nothing beyond permuted gains; an oracle gives only about +3 nats/s.
- **Why the ranking still holds:** my residual and coverage analyses use running rows only, with a speed control, so that running/still offset is mostly removed.
- **What the shared structure is:** mainly fast, on 25–250 ms windows, and common to all shanks within running. Slow per-component rescaling won't capture it.
- **Model test to run next:** a latent population gain on about a 100 ms or theta-cycle scale, shared by all components and inferred in the HMM.
Report: /cumulus/edeno/lowocc/benchmark/checks/CHECKS.md

---

**Message 4 of 4 (2026-12-03 16:08 UTC)**

Corrections since my first report: the double-detection effect is smaller than "clear on SFA03" suggested, and the shared-gain finding is narrowed to fast fluctuations. The ranking is unchanged. Report: /cumulus/edeno/lowocc/benchmark/checks/CHECKS.md.

**1. Near-coincident spikes: real but small.**
- The superposition agent re-decoded dropping only the smaller spike of pairs that its waveform fits classify as one event detected twice. Pairs that look like two neurons keep both spikes. The control was count-matched random removal.

| | spikes dropped | coverage (orig → drop) | random removal | MAP error (drop vs random) |
|---|---|---|---|---|
| RS58 | 2.6% | 0.567 → 0.573 | 0.570 | 6.13 vs 6.15–6.16 cm |
| SFA03 | 5.7% | 0.680 → 0.697 | 0.688–0.689 | 7.89 vs 8.16–8.20 cm |

- So genuine double detections add +0.004 (RS58) and +0.008 (SFA03) coverage beyond random removal.
- My 1 ms merge gains more on SFA03 (+0.06 vs +0.03), but most merged spikes are not double detections; many are spikes of other units.

**2. Shared population gain: still first, but what it is has narrowed.**
- The rate_stability agent finds that running vs still shifts each component's log rate relative to its position-only rate map: 0.25 (RS58), 0.16 (SFA03), 0.10 (j16).
- Correcting each component for slow gain does no better than permuted gains. An oracle gain gives only about +3 nats/s.
- My residual and coverage analyses use running rows only, with a speed control, so that offset is mostly removed.
- What remains is fast: residuals in 25–250 ms windows correlate across shanks with median pairwise r 0.56 (RS58), 0.34 (SFA03), 0.17 (j16), and counts are 1.7–5.6× Poisson variance. A slow per-component rescaling can't capture that.
- The next model test is a latent population gain on a ~100 ms or theta-cycle scale, shared by all components and inferred in the HMM.

**Everything else stands:**
- j16 attractor: it forms when 13–14 of 15 tetrodes fire 10–20% below expectation, pulling the posterior to a low-rate place with high still-time occupancy.
- Theta: strong phase dependence of misses, inconclusive as misfit.
- Drift: none on the probes; small on j16.

No checks_* jobs are running. The importable CPU re-decode, scripts/decodelib.py, is being reused by nine other agents.
