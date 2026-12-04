# noise-state

Agent report recovered from the session transcript (agent `ac69d24d3434eff6b`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/noise_state/`. 1 message(s), 2026-12-03 18:04 to 2026-12-03 18:04 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 18:04 UTC)**

## noise_state (Prior: state-dependent background noise): not promising as a decoding prior

Background noise does change with behavioural state. But correcting the probe mixture's noise model for it post hoc does not improve calibration, Local evidence or coverage. It does improve the position-free mark density, yet it costs Local evidence and leaves calibration flat or slightly worse.

The harness refused a REPORT.md file, so the report is here. Everything else is in /cumulus/edeno/lowocc/benchmark/priors/noise_state/ (scripts/, out/, figs/). tmux session `prior_noise_state`: all jobs finished, nothing is running.

### Test 1: measure the noise by state
**Method.** `scripts/noise_bins.py` re-reads each shank's preprocessed recording read-only, through the extraction's write-guarded `spyglass_io.open_recording`. It keeps samples by the extraction's own spike-free rule (artifact-valid, inside the position window, ≥2 ms from any 60 µV detection) and accumulates the channel covariance per 0.1 s bin. `state_noise.py` labels the bins:
- **running:** > 4 cm/s.
- **still_quiet:** ≤ 4 cm/s, no ripple and no MUA burst.
- **ripple:** from checks LFP, z > 3 for ≥ 15 ms.
- **mua_burst:** the checks MUA z rule.
- **time quintiles.**

**Validation.** The all-bin pooled covariance reproduces the extraction's noise60 on every shank: SD ratio 0.991–1.000, KL ≤ 0.003 nats/sample.

Variance relative to the session, median over shanks (range):

| | RS58 (11 shanks) | j16 (15 tetrodes) | SFA03 (6 of 14 shanks) |
|---|---|---|---|
| running | +14% (11–28) | +12% (tetrode sg22 reversed) | +3% |
| still_quiet | −7% | −15% | −1% |
| speed curve, < 1 → > 32 cm/s | 0.91 → 1.16, monotone | 0.79 → 1.19, monotone | about flat, 1.08 above 32 cm/s |
| Spearman with all-shank 60 µV MUA rate | 0.79 (0.51 within still) | 0.75 | 0.20 |
| running vs session, top generalized eigenvalue / KL | 1.50 / 0.27 nats/sample | – | – |
| ripple bins | 21 bins, no change | – | **+15%** (174 bins, top eigenvalue 2.0) |
| MUA-burst bins | – | **+25%** | +7% |

- **Shape.** Lag-1–5 autocorrelation is the same across states, so this is a level change, not a change in spectral shape.
- **Common-mode.** About 40% of the RS58 running excess is common-mode across the shank (independent channels would give about 3%). That fits sub-threshold far-field hash more than white noise, and the farfield agent agrees.
- **Over time.** RS58 is flat (±1%) and j16 is within 5%.
- **SFA03 channel drift.** On sg 0, 4 and 12, a few channels per shank carry variance that rises 2.2–2.7× over the session, with a step about a quarter of the way in, shared across shanks. Fold 0 is the quiet stretch. I sent this to the drift agent; it may confound their stream-0 gain change.
- **Caveat.** The spike-free selection probably underestimates the running excess: free fraction is 0.28–0.49 running against 0.59–0.78 still.

### Test 2a: does misfit track the noise level?
**Method.** Fold-0 GOF per-spike speed-conditional PIT (`u0c`) and IRCM mark misfit, each spike given the noise level at its time.

**Raw split.** Within running and within still, the top noise quartile is more overconfident than the bottom: Δmean u +0.10 to +0.29 in every model and dataset. The 60 s time-shift control gives about 0.

**Controls remove most of it.**
- **Stratified by position (10 cm cells):**
  - running: −0.01 to +0.03;
  - still: RS58 +0.08 to +0.11, j16 +0.03 to +0.04, SFA03 about 0.
- **Noise residual after MUA rate and speed:**
  - running: about 0;
  - still: RS58 +0.04 to +0.06, the others about 0.
- **MUA rate on its own** (position-stratified): +0.02 to +0.05.

The association runs through position and population activity, where non-local content is expected. Mark misfit barely tracks noise: ρ 0.01–0.10.

### Test 2b: re-scoring with state-specific noise (probe mixture, amplitude features, fold 0)
**Method.** `rescore_state_noise.py` changes each component covariance to C_k + W(Σ_state − Σ_spike-weighted)W. It matches the package's own `log_component_density` to within 0.01 nats. Per spike it computes the PIT, the Local-vs-flat term (the spike's exact contribution to Local minus flat) and the mark log-likelihood. A control arm gives the same adjustments to randomly permuted spikes. Results are on 5,000 spikes per shank.

| | ΔLocal still (nats/spike) | permuted control | as nats/s | other |
|---|---|---|---|---|
| RS58 thr60 | −0.066 [−0.083, −0.053] | −0.026 | −125 | mark log-likelihood +0.058/spike; PIT u still 0.576 → 0.586 |
| RS58 thr100 | −0.059 | – | −42 | |
| j16 thr60 | −0.010 | – | −7 | |
| SFA03 (6 shanks) | −0.020 | – | −14 | |

- **Running.** ΔLocal is −0.004 to 0, and the PIT and coverage do not move (|Δu| ≤ 0.001).
- **Time arm** (held-out noise against training noise). RS58 and j16 show about 0, which serves as a control. On SFA03 the mark log-likelihood improves by +0.57/+0.64 nats/spike, but Local falls by −0.06 per spike (−80 nats/s running) and running coverage95 drops from 0.923 to 0.917.
- **SFA03 ripple spikes** are the only positive case: n = 240, ΔLocal +0.08 [0.04, 0.11].

### Test 2c: full re-decode on CPU with decodelib
The base decode reproduces the pilot JSON exactly. "Matched" means the still-noise arm read on still rows and the running-noise arm on running rows.

| | Local still, base → matched | P(non-local) still | Local running, base → matched | coverage95 running |
|---|---|---|---|---|
| RS58 | −19.1 → −112.4 | 0.466 → 0.486 | 637 → 617 | 0.598 → 0.596 |
| j16 | 85.3 → 80.2 | 0.295 → 0.305 | 223.3 → 222.9 | unchanged |
| SFA03 (300 s) | 34.5 → 18.4 | 0.378 → 0.399 | 397 → 395 | unchanged |

So state-matched noise makes the already poor still-period Local scores worse, and it leaves overconfidence untouched.

A side observation, outside this question: applying the lower still noise to every spike raises RS58 info from 630 to 646 nats/s and Local running from 637 to 779, but worsens coverage95 (0.598 → 0.591) and MAP error (6.03 → 6.35 cm). In these fits, covariance width trades information against calibration. The measured-noise floor works as a regulariser that absorbs model misspecification.

### What a full version would look like, and its cost
- **Model.** Split each component covariance into a signal part and a time-varying noise part: C_k(t) = S_k + Σ_noise(t), with Σ_noise(t) = Σ_0 + a(t)·uuᵀ. a(t) would come from per-window noise estimates (`noise_bins.py` takes about 5 min per shank on one core) or from speed and MUA rate.
- **Package changes.**
  - `ProbeMarkMixture` stores S_k separately.
  - `_log_component_density_whitened` takes a per-spike noise index: one Cholesky per state, or an O(C) Sherman–Morrison update for a rank-1 time term.
  - Prediction needs a per-spike covariate path for mark densities, which the package does not have.
  - The EM M-step subtracts the average noise of the assigned spikes when estimating S_k.
- **Expected value.** I don't expect a decoding gain, because the matched noise already lowers Local evidence. It could help mark goodness of fit (the SFA03 drift) and artifact scoring; the locality agent plans to whiten its common-mode score with my per-bin covariances.

### Next decisive test, if wanted
One GPU refit of the probe mixture on SFA03 fold 0, with noise estimated on the training folds and the held-out fold's own noise applied at predict time. It would show whether re-estimating S_k recovers Local while keeping the +0.6 nats/spike mark gain. Cost: about 20 min of GPU plus a small harness change for per-fold noise covariances.

### Not covered
- The mark GLM: its mixture has no whitener, so the rescore does not apply.
- pca16/snr features: these need state-specific space-time covariances, and only diagonal lag terms were stored.
- 8 of the 14 SFA03 shanks, left out for time.

### Files
All paths are under /cumulus/edeno/lowocc/benchmark/priors/noise_state/.
- **Per-bin noise:** `out/bins_<ds>_sg<sg>.npz` (N, S1, S2 as C×C, LAG per 0.1 s bin starting at t0).
- **State summaries:** `out/state_<ds>.json`, `out/summary.json`.
- **Bin labels:** `out/binlabels_<ds>.npz`.
- **Test 2a:** `out/gof_vs_noise_<ds>.json`.
- **Test 2b:** `out/rescore_<ds>_<cell>.json` and `_perspike.npz`; `out/rescore_summary.json`.
- **Test 2c:** `out/redecode_<ds>_thr60_amp_probe.json` and `_rows.npz`.
- **Figures:** `figs/noise_vs_speed.png`, `figs/example_rs58_06_r3_sg8.png`, `figs/example_j16_0710_02_r1_sg0.png`.
- **Scripts:** `scripts/noise_bins.py`, `state_noise.py`, `summarize.py`, `gof_vs_noise.py`, `rescore_state_noise.py`, `rescore_summary.py`, `redecode_state_noise.py`, `plot_example.py`, `run_*.sh`.

I shared per-state SDs with the farfield agent (it will cite the RS58 table), the running/ripple inflation of the common-mode score with the locality agent (now noted in its REPORT.md caveats), and the SFA03 channel drift with the drift agent.
