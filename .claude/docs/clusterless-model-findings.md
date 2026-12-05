# What we know about building a better clusterless model

**Status: 2026-12-03.** The section "Cross-dataset pilot and diagnostics (2026-12-03)" below adds a three-dataset 2-D pilot and 17 diagnostic investigations; where it conflicts with older sections, it wins. The older sections are findings from real-data evaluations through PRs #271, #272, #275, #300, #302 and #303 and follow-up experiments. Read this before starting new clusterless-likelihood work. It complements [the research roadmap](plans/clusterless-research-roadmap/PLAN.md), which plans the work as of 2026-10, and [the mark-model options](clusterless-mark-model-options.md), the design space for high-channel-count marks.

**How to read the numbers.** Unless noted, each score is held-out information in nats/s against the **frozen-mark flat** (the same fitted mixture with every component's rate map replaced by its training-trajectory mean rate). The data are RS58: a 31-contact polymer probe with 11 shanks, CA1, a W-track, 2 ms bins and 5 blocked folds, decoded in 1-D on the track graph unless marked 2-D. "j16" means 22 tetrodes.

**Noise.** Fits are deterministic at a fixed seed: a repeat 2-D probe fit reproduced 225.55 exactly. The relevant noise is the seed spread, about 1.1–1.3 nats/s on RS58, so compare models paired by fold and seed.

## Where we stand

- **The best model on main** is `clusterless_probe_mixture`, with defaults K=64 and `covariance_rank=None` (full covariance) set in 55737bc5. It needs measured-noise whitening (`noise_covariances`). On amplitude marks, RS58 mean: **240.5** (folds 217.1 / 274.5 / 235.1 / 259.4 / 216.4), against 191.1 for the mark GLM at the same settings.
- **The best result so far** is the flow mixture (#272) on SNR-ranked waveform features: **270.2** (5 folds), against 261.6 for the probe mixture on the same features and 240.8 for the probe mixture on amplitudes.
- **Where the probe mixture's gain comes from.** On all 5 folds, the probe mixture with EM and measured noise switched off scores exactly the same as the mark GLM, so the components below can be separated:
  - **Joint generalized EM: +38**, by far the largest component. EM is position-aware: responsibilities are proportional to λ_k(x)·g_k(m).
  - **Measured-noise ZCA whitening: +12** (9–15 by fold).
  - **Full covariance:** beats rank 12 by 3.4–4.6 and rank 8 by 4.4–7.6, on every fold.
  - **64 components:** beat 32 by about +30 together with full covariance. 128 adds only +2.2, so capacity saturates near 64.
- **Tetrodes (j16):** inner validation picks 0 EM iterations, so the probe mixture equals the two-stage mark GLM (about 87). At 64 components it gains +0.8. RS58's big levers (joint EM, more components, finer knots) do not transfer.

## The whole picture (2026-12-04): what structure the marks have and what information they carry

The goal behind the benchmark is to understand the mark structure and the information in it, not only to rank models. Reading all results together (three sessions, 2-D, 2 ms bins; mostly fold 0 for diagnostics; full agent reports in `clusterless-benchmark-reports/`):

**1. Two kinds of evidence, with different robustness.** The Local-state score splits exactly into identity evidence (which component a spike belongs to, i.e. its mark) and multi-unit evidence (how many spikes; the expected-count term). With the prior (probe + ℓ=10, pca16, folds 0/2/4):

| | Local | identity | multi-unit | identity share | identity nats/spike (100 → 60 µV) |
|---|---|---|---|---|---|
| RS58 100 / 60 µV | 189 / 388 | 139 / 276 | 50 / 113 | 73% / 71% | 0.165 → 0.099 |
| SFA03 100 / 60 µV | 62 / 124 | 53 / 112 | 9 / 12 | 86% / 90% | 0.175 → 0.078 |
| j16 100 / 60 µV | 66 / 202 | 39 / 141 | 28 / 61 | 58% / 70% | 0.136 → 0.170 (best cell; amplitudes fall 4–21%) |

Marks carry most of the position evidence on probes; tetrodes lean more on rate. The identity channel is the robust one. The count channel is fragile: without the prior it is the term that goes catastrophic (RS58 multi-unit −335 to −11,670 nats/s from rate-map extrapolation), and it is what the shared population gain corrupts.

**2. Lowering the threshold dilutes probe spikes much more than tetrode spikes.** From 100 to 60 µV, per-spike identity information falls 38–67% on the probes (RS58, SFA03; every model and feature), while there are 3.3–4.7× more spikes, so the total still doubles. On j16 it changes only −21% to +25%: on pca16 the probe and flow mixtures gain (probe + ℓ=10 0.136 → 0.170), the mark GLM is flat, and on amplitudes every model falls 4–21%. So tetrode near-threshold spikes keep most of their per-spike information; the earlier "does not fall on tetrodes" was the most favourable cell (corrected after the PILOT.md review). Why tetrodes differ is unexplained; a hypothesis is that their near-threshold spikes come from fewer, nearer cells.

**3. Who carries the information.** 60 µV-only spikes (68–82% of spikes) are distant-neuron "hash": place-modulated as a population, modelled as 43–46 of 64 small components per shank, carrying 55–74% of Local evidence at ~60% of a large spike's information each. Wide (pyramidal-like) components are 19% of RS58 spikes but carry most per-component identity information (0.56 nats/spike; wide components with a back-propagation-like lag along the shank 0.7–0.8). Very narrow spikes (27–39%) look worthless per component (0.01 nats/spike) yet removing them costs 92 of 215 nats/s on RS58: their information is population-level (rate and non-local), not identity.

**4. Which mark dimensions carry it.** The amplitude vector across contacts lies near a low-dimensional family (source position along the shank plus a scale; decay to ~10% at 50 µm; 88–98% of component means explained), which is why location or width alone do not beat amplitudes: they discard scale and shape, which carry identity. Waveform shape adds most where amplitudes are near noise: pca16 over amplitudes is +5 to +34 at 100 µV but +30 to +146 at 60 µV. Within a unit, the dominant variation beyond noise is amplitude scaling along its own template (|cos| 0.86; burst attenuation of ~9% within 5 ms; slow gain drift on tetrodes), then ~11% depth jitter. Feature combinations and local-neighbourhood representations are being tested (`features2/`).

**5. Noise structure matters more than kernel shape.** Channel noise is 10–12 µV and strongly correlated (0.53–0.69), 40% of its running excess is common-mode, and it varies with state (+14% running). Whitening by measured noise is worth +12–16 in the mixtures, and whitened KDE beats an unwhitened 24 µV kernel in 5 of 6 cells (including both tetrode cells: −3.6 and −8.1 nats/s). Kernel or covariance width beyond that trades information against calibration.

**6. Marks are not Gaussian clusters, and that now matters.** Gaussian components leave 8–41× too many tail spikes; half of RS58 spikes have a same-shank neighbour within 1 ms, and subtracting the neighbour's template halves the tail (7.7% → 4.2%). Flow's learned warp, once rate maps are regularized, beats the Gaussian mixture by +8 to +34 on the probes. What the warp captures (amplitude-scaling curvature, collisions, skew) has not been examined.

**7. The bottleneck is how evidence combines, not what one spike says.** Per-spike position evidence is calibrated; the posterior is calibrated before a bin's spikes and 2.7–3.4 nats over-confident after them at 60 µV. Spikes are not conditionally independent given position: same-shank spikes within ~2 ms give correlated evidence (0.73–0.81), all shanks share a fast gain (pairwise r up to 0.56 over 25–250 ms), rates depend on running (+11–39%) and theta phase. The count part (~0.8 nats) can be removed only at a cost in held-out information; the identity part (~2.6 nats) is untouched by anything tried.

**8. What is general and what is one recording.** General across the three sessions: 60 µV > 100 µV, shape > amplitudes, the prior helps, mixtures > KDE on probes; on tetrodes the mixtures tie with each other and KDE trails at 60 µV. Session-specific: SFA03's head-motion components (5–7% of every model's score), line pickup and double detections; j16's drift and low-rate attractor; RS58's unvisited bins.

**Open questions about mark information:** what the flow warp learns; why tetrode near-threshold spikes keep most of their per-spike information; a model-free estimate of I(position; mark) by amplitude and feature to check the model-based numbers; whether 40–50 µV adds more; how to model correlated identity evidence; whether theta/speed-dependent rates change which marks are informative.

### Corrections and cautions from two independent evaluations (2026-12-04)

Two outside readings of the reports were checked against the tables. Accepted:

- **The primary score is a likelihood ratio, not an information bound.** Full-detector held-out gain over the model's own flat measures spatially structured predictability. The HMM's latent position can absorb shared non-spatial structure (population-rate swings moved the posterior to low-rate places on j16), and the score sums correlated per-spike evidence. It is not a lower bound on I(position; marks), and it is not directly comparable across thresholds or when the flat changes. Known failures: SFA03 60 µV amp flow beat probe + ℓ=10 by +26.8 while worse on MAP error (13.1 vs 9.5 cm), far errors (0.24 vs 0.16), Local running (205 vs 277) and coverage (0.512 vs 0.619); RS58 100 → 60 µV raises the score 2.8× while log p(x_true | non-local) falls by ~0.9 nats per bin and 21 cm cells do not rescue it; SFA03 artifacts add 5–7%. Keep it as the primary score (user decision) but pair it with a fixed-target check: decode from one group of shanks and score prediction of the same ≥100 µV events on held-out shanks with a fixed judge, and a sweep-tolerant log score (position kernel σ ≈ 4 cm).
- **flow + ℓ=10 did not regress on physical metrics** where it leads on pca16: RS58 60 µV error 6.3 vs 6.3 cm, far 0.09 vs 0.09, coverage 0.582 vs 0.587, Local 399 vs 388; RS58 100 µV 7.0 / 0.09 / 0.761 vs 7.0 / 0.09 / 0.765; SFA03 60 µV 8.3 / 0.12 / 0.680 vs 8.3 / 0.12 / 0.692. Its lead over probe + ℓ=10 is +7.8 / +34.0 / +15.3 (the +15 to +49 figures are against the plain probe mixture and include the prior). The EM-stopping confound (flow stops per electrode, the probe mixture pooled) is still open.
- **Tetrodes: the mixtures tie, KDE does not at 60 µV** (j16 amp: KDE −33.6 vs probe).
- **Over-confidence has two sources with different fixes** (from the NB-gain tables): at 100 µV the in-sample gap is 0.17 nats against 1.56 held-out, so ~90% is out-of-sample (rate-map estimation error, non-stationarity); at 60 µV in-sample is 1.75 of 3.41, so about half is structural correlation between spikes.
- **Hypothesis for the same-shank short-lag over-counting: overlapping clips.** The effect spans lags 1–27 samples and is gone beyond 2 ms; a pca16 clip is 28 samples (0.93 ms), so two spikes within that lag share raw voltage and their marks are correlated observations, not extra firing (the autocorrelogram shows no excess at 1–2 samples; cross-shank pairs are unaffected). Consistent, not proven: lags 28–60 samples were not tabulated, and template peeling did not change per-spike position evidence. Tests: the lag profile on amplitude-mark fits and on peeled marks; shorter or tapered clips.
- **Everything so far is CA1.** No PFC fit has run; high-rate cortical shanks stress noise estimation and component allocation. Run a PFC session before fixing architecture choices.
- Untested and worth it: K = 128 at 60 µV (hash uses 43–46 of 64 components; K saturation was only shown at 100 µV); a noise-whitened neural conditional intensity (earlier discriminative tests predate whitening, pca16 and the prior; the MDN was never compared with K = 64); a theta-phase-dependent displacement of the represented position (fixed lag gained ≤4.5, a 20–50 ms wandering offset ~+90 per running second in the Local score).

## Cross-dataset pilot and diagnostics (2026-12-03)

**Data and protocol.** Benchmark pilot (plan: `plans/clusterless-cross-dataset-benchmark/`) on three sessions: RS58 and SFA03 CA1 (31-contact probes, 11 and 14 shanks) and j16 (15 kept tetrodes). Own detection at 60 and 100 µV; features `amp` (per-contact peak amplitude) and `pca16` (16 space-time waveform PCs, no amplitudes); 2-D decoding on a 3 cm grid, 2 ms bins, blocked folds 0/2/4; information against each model's own flat (frozen-mark flat for mixtures). Diagnostics are mostly fold 0. Tables: `python3 pilot_tables.py runs` in `/cumulus/edeno/lowocc/benchmark/pilot/`; PILOT.md there once written.

### Model ranking

- **Probe mixture is best or tied everywhere**, and its lead grows with channel count and lower threshold: +24 to +161 over the mark GLM and +37 to +218 over KDE on the 31-channel probes. On j16 every model is within a few nats/s; the mark GLM (about 1 min) is as good as any and best-calibrated.
- **ℓ = 10 cm prior:** probe +7 to +21 on RS58, ties elsewhere; better Local and coverage, wider posterior (RS58 100 µV pca16: HPD +47 ± 13 cm², coverage 0.738 → 0.765). The prior earns information by being less overconfident.
- **Flow ties the probe mixture** at the same fit time: RS58 100 µV pca16 +3.7 ± 2.7 (2/3), j16 100 µV amp +2.6 ± 2.3. Flow's Local at rest is weak (−15 vs +50). Flow + ℓ=10 needed a ~40-line change (local branch `bench/flow-l10`, 229e9e90); its 12 fits and the remaining 60 µV flow fits wait on a GPU pause.
- **pca16 beats amplitudes** almost everywhere (+5 to +34 at 100 µV, +30 to +146 at 60 µV). On RS58 it beat snr8 (+9), and width / loc / amploc were at or below amplitudes.
- **60 vs 100 µV:** 2–3× the information, lower error on j16, but 95% coverage falls by 0.05–0.26 (0.51–0.70 on the probes). The extra spikes are not noise (≈170 Hz/shank vs <1 Hz expected false crossings): they are distant-neuron "hash", population-place-modulated, modelled as many small components, and carry 55–74% of the Local evidence at 60 µV.
- **KDE is probably mis-bandwidthed.** The pilot KDE used a 3σ kernel on noise-whitened marks; its joint tests say the density is ~3× too wide (median ratio 0.27–0.32 ≈ 1/√10). Channel noise SD is 10–12 µV, so the user's historical 24 µV raw kernel is ~2.1–2.3σ per channel; with channel noise correlation 0.53–0.69 it is ~1.3σ along common mode and ~3σ along between-channel differences. Untested: a 1–2σ sweep.

### The main problem: over-counting when spikes are combined

- Per-spike position evidence is nearly calibrated (speed-conditional PIT mean u 0.51–0.60); the combined posterior is not.
- **Sequential within-bin filter** (`priors/incremental_info/`): the one-step predictive posterior is calibrated (gap −0.16 to 0.32 nats); after the bin's spikes the gap is 2.7 (RS58 60 µV), 2.25 (SFA03 60 µV), 1.0 (RS58 100 µV), 0.23 (j16), growing with spikes per bin. Every spike class is over-counted; no class beyond controls holds more than 15% of the excess.
- **Same-shank short lag** is the strongest specific effect: a spike 1–2 samples after another on the same shank is −1.6 to −2.1 below matched controls (fading by ~2 ms); consecutive same-shank updates correlate 0.73–0.81. Close spikes on *different* shanks are not over-counted. Second spikes of true two-unit overlaps are over-counted as much as any spike at the same lag (lag matters, not duplicate status).
- **Shared population gain** (`checks/CHECKS.md`): within running, after speed and place, shank counts are 1.7–5.6× Poisson variance and 72–85% of the excess is shared (pairwise r 0.56 RS58, 0.34 SFA03, 0.17 j16, 25–250 ms windows). Low population rate drives far errors; high rate sharpens and then misses (SFA03, j16). **j16 fold-2 attractor at (35, 135) cm:** a high-still-occupancy, lowest-rate place; far blocks have the population 10–20% below the maps on 13–14 of 15 tetrodes, and the expected-count term pulls the posterior there.
- **Slow gain doesn't matter** (`priors/rate_stability/`): rates are non-stationary unit by unit (24–72% of components), but even an oracle per-component gain adds only +2.9 nats/s (constant gains cancel in the posterior). Running vs still: every component fires 11–39% more while running than its place map predicts.
- **What-if re-decodes** (log score at the animal's bin): global likelihood power α = 0.5 gives +0.66 (RS58 60 µV) / +0.49 (SFA03) but hurts j16 and cuts P(non-local) at likely replay from 0.88 to 0.64; a soft same-shank lag kernel gives +0.13 / +0.34 with less non-local cost. No fix moves the MAP. Tempering, prior, shrinkage and noise-floor width all trade information for calibration the same way.
- **Theta:** misses vary 1.4–1.8× with LFP theta phase in every cell; consistent with theta sequences, not shown to be misfit. Ripple power: little effect.
- **60 µV-only spikes** carry ~60% of a large spike's isolated *and* incremental information (unlike Ghahari & Eden 2025, arXiv 2512.06280: "less isolated, similar incremental") and are more over-counted, on a smooth amplitude gradient. Narrow spikes are over-counted; wide (pyramidal-like) spikes are about calibrated.

### Fixes that work

- **Rate cap at each component's training maximum** (`priors/rate_range/`): no component exceeds 4.5 kHz at any training position; every rate >10⁴ Hz is extrapolation at bin centres the fit never saw (347 of 366 in unvisited bins, the rest in edge bins; j16's 694 kHz is 275 Hz at training positions in the same bin). Capping log rate at the component's max over training positions: +4.1 ± 1.0 nats/s, 11/11 cells, every catastrophic Local fold repaired (e.g. RS58 mark GLM 60 µV f4: −34,740 → +246), coverage 0 to +0.018, non-local events 98–100% kept. Free at predict time, no refit. Physiological caps are not separable from real fields (peak/mean up to ~9,800). The pilot's `catastrophic` flag reads bin centres, so it measures extrapolation.
- **Line-noise flag** in the extraction gate (`extract/line_noise.py`, `panel/gate.py`; flag only). Only SFA03 flags: sg14/sg15 strong mains pickup (60–780 Hz, depth 0.62–0.78), sg12 mild, sg0–9 and PFC sg16–23 300 Hz only. Removing sg14+15 *as whole electrodes* lowers MAP error by 0.26–0.64 cm with Local unchanged, while removing comparable shanks raises it (3/4 cells). Removing only their spikes is wrong: the model reads their silence as evidence.
- **Double detections** (`priors/superposition/`): SFA03's detector double-detects (lag-1 excess 4.9× chance at 60 µV, 10.9× at 100 µV; 71% of lag 1–2 pairs are one event twice). Dropping only those beats random removal (SFA03 3-shank refit: coverage 0.892 → 0.920, error 25.2 → 22.0 cm, vs 0.903 / 23.2), but lowers ripple P(non-local) more than random (0.72 vs 0.76): check decoded content before putting a merge into extraction. Close spikes can be two neurons; never merge those.
- **Probe EM speed** (local branches, not pushed): `perf/probe-mixture-em-cost` (d1d1bf971) 2.8× faster fits with identical decoding (RS58 2,733 → 984 s; j16 54 → 8.2 s per EM step; peak GPU memory ~2×); the GPU was idle 88% before. SQUAREM (`perf/probe-mixture-squarem*`, matches R `SQUAREM` exactly) reaches plain EM's likelihood in ~40% fewer updates, but the extra iterations don't move decoding; 4-block inner validation is 78% of EM time, and dropping it is unsafe (17/39 pilot fits stopped early for real), so one validation block (`em_validation_runs`) is being tested. On a 3-shank RS58 subset, information rises steeply to ~40 maps then saturates (163.8 / 171.9 / 177.8 / 182.2 / 184.2 nats/s at 5 / 10 / 20 / 40 / 150 plain maps); SQUAREM reaches plain-40 quality at ~20–30 maps; validation LL never peaks on RS58 (but dropped for real in 3 pilot fits: j16 thr60 amp f2, SFA03 thr60 amp f4, SFA03 thr60 pca16 f4). A training-LL tolerance never stops within 100 maps. Proposed default, pending queued GPU runs (`squarem/runs/`, `table.py`): SQUAREM + `em_validation_runs=1` + a 40–50 map cap (~5× less EM time; multiplies with the per-map speed-up).

### Artifacts

- **SFA03 probe mixture learned head-motion artifacts as place-tuned components** (`priors/locality/`): 12 of 893 components have 75–100% of spikes within ±20 ms of accelerometer jerks and look highly informative (2.8–5.9 bits/spike). Making them position-free costs −14.9 nats/s (11% of SFA03's score). At their spikes the decoder is non-local 99% of the time. SFA03 scores carry this caveat.
- Common-mode signal is artifact-specific on SFA03 (79% of its top 0.1% near jerks vs 3.7% base, not ripple-enriched); breadth alone also flags ripple spikes (3.6–11×) and must not drive robustness. Injected broad cross-shank artifacts make 26–56% of events spuriously non-local; dropping cross-shank-coincident spikes removes that cheaply. Compute artifact scores against state-dependent noise.

### Real in the data but no decoding gain (don't pursue for decoding)

| Idea | What's real | Decoding result | Dir (`/cumulus/edeno/lowocc/benchmark/priors/`) |
|---|---|---|---|
| Burst amplitude decline | gain 0.913 at 1.5–5 ms, recovers by 100 ms | full-fold re-decodes −2.0 to +0.2, 0/5 folds ≥ +1 | `burst_attenuation/` |
| Footprint physics | generalized decay (not monopole) explains 88–98% of means; a(50 µm)/a(0) ≈ 0.1 | soft footprint covariance prior +0.08 nats/spike mark density, ±0.5 nats/s decoding | `footprint/` |
| Axonal signals | ~1 classic axon component; 27–39% very narrow spikes | they carry real information (RS58 −92 nats/s if removed) | `axonal/` |
| Slow rate drift / recruitment | 24–72% of components non-stationary | oracle gain +2.9 nats/s | `rate_stability/` |
| Far-field background | near-threshold hash is place-modulated | a broad background gets ≤0.3% weight; β was fixed at `RATE_EPS_HZ`, never fitted | `farfield_background/` |
| State-dependent noise | RS58 +14% running, −7% quiet; tracks MUA (ρ ≈ 0.79) | matched noise worsens Local at rest, coverage unchanged | `noise_state/` |
| Collision-aware likelihood | peeling fixes collided marks (pca16 tail ~halves) | no decoding gain, fixed model or refit | `superposition/` |
| Probe drift | RS58/SFA03 motion SD 0.3–0.5 µm (pitch 26 µm) | none on probes; j16 amplitude drift up to 7.6%, correcting on the fixed model −4 to −8 | `drift/` |
| 60 Hz / LFP leakage | SFA03 only (see line-noise flag) | data hygiene, not a model term | `line_lfp_leak/` |

Lesson: per-component information scores undervalue weak components (narrow spikes look worthless per component but carry 92 nats/s on RS58); use removal tests with count-matched random controls.

### Overnight results (2026-12-04)

- **Flow + ℓ=10 is the best model on the probes** (pilot tables, folds 0/2/4, Δ vs probe): RS58 100 µV pca16 +15.0 ± 1.3 (probe_l10 +7.2), RS58 60 µV pca16 +49.1 ± 3.5 (probe_l10 +15.1), SFA03 60 µV pca16 +14.3 ± 4.2 (probe_l10 −1.0), SFA03 100 µV pca16 −0.3 (tie). Plain flow without the prior has catastrophic Local at RS58 60 µV (−2,056 / −5,012). On j16 flow is slightly worse at 60 µV (−4.5 to −5.8).
- **KDE kernel sweep falsified the bandwidth hypothesis:** narrower whitened kernels are much worse (RS58 100 µV pca16: 3σ 194.2, 2σ 47.4, 1.5σ −212.1; same pattern on SFA03 and at 60 µV) and catastrophic in Local. The "3× too wide" mark density is not what limits KDE decoding; 3σ is near-best. `kde_uv24` (unwhitened 24 µV) is far worse with huge errors (38–98 cm), but it was run on pca16 features, whose units are not µV — not a fair test of the historical amplitude setting. **Rerun on amplitude marks** (18 fits, all three datasets, 100/60 µV): unwhitened 24 µV is below whitened 3σ KDE in 5 of 6 cells (j16 −3.6/−8.1, RS58 −21.2/−27.8, SFA03 100 µV −7.7 nats/s; Local −5 to −43), the exception being SFA03 60 µV (+16.7 ± 8.1, 3/3, Local still −12.7; that session carries line-noise and artifact caveats). Both KDEs trail the mixtures on probes (RS58 60 µV: 481 vs probe_l10 692). Conclusion: whitened 3σ KDE is about as good as KDE gets here; KDE question closed.
- **Rate cap, all 147 pilot mixture fits** (branch `feat/mixture-rate-cap`): +1.27 ± 0.21 nats/s overall (100/147 > 0); catastrophic folds 22 → 0; negative Local folds 8 → 0; probe +3.61 ± 0.49 (37/39), mark GLM +1.51 ± 0.25 (30/36), probe_l10 +0.28 ± 0.27 (20/36), mark GLM l10 −0.51 ± 0.26 (13/36; j16 −0.68, SFA03 −1.46, min −6.7); coverage −0.008 to +0.018; MAP error median −0.16 cm; ripple |ΔP(non-local)| ≤ 0.05; 98.9% of non-local events kept. With the prior the cap is neutral to slightly negative.
- **EM speed, full-size:** RS58 60 µV f2 plain 20 maps −3.6% info (792.9 vs 822.6), 10 maps −7.5%; SQUAREM 21 maps −2.3% with higher Local (319 vs 295); SFA03 100 µV plain 20 maps −1.3% in 163 s vs 1,219 s; j16 60 µV pca16 plain 20 maps 304.3 vs 312.1 (−2.5%) in 1,322 s vs the pilot's 18,781 s. One validation run reproduces the 4-run model on RS58 (2.75× faster: 1,140 vs 3,134 s); on the j16 drop cell it runs 28 iterations and matches the pilot (188.2 vs 188.7). EM-cost end-to-end: identical scores on RS58, SFA03, j16; j16 fit 18,781 → 4,642 s (peak GPU 6.1 → 11.0 GB); SFA03 2,482 → 2,752 s (unpaired hosts, no speed-up shown).
- **j16 component/feature scaling** (60 µV f0, EM-cost code): pca16 K16 272.1, K32 302.9, K64 312.1; pca8 K16 276.1, K32 302.8, K64 315.5 in 2,307 s vs 4,642 s for pca16 K64. pca8 is as good as pca16 on tetrodes at half the time; fewer components lose 9–40 nats/s.
- **Negative-binomial shared gain, all cells:** reduces the posterior over-confidence gap everywhere (e.g. RS58 60 µV f4 7.09 → 2.81 — the count-term catastrophe; j16 0.95 → 0.58 where the training-chosen α is 1.0) with ripple P(non-local) −0.01 to −0.08 and 80–90% of events kept. A **per-shank** gain destroys non-local evidence (ripple P(NL) → 0, 0 events kept, error 39–50 cm): do not use. Caveat: the global gain *lowers* info vs flat by 19–36% while raising log score at the animal's position — the two scores disagree about whether discounting count evidence is better. **User decision (2026-12-04): trust held-out information over calibration at the tracked position, because replay and theta sweeps make "the animal's position" the wrong target for part of the time. So the NB gain is not adopted as-is.**
- **SFA03 artifacts, all-shank refit:** refitting without flagged training spikes costs −2.7 vs a random-removal refit; dropping ±10 ms windows around flagged spikes at decode removes artifact-driven non-local calls (artifact-row P(NL) 0.97 → 0.03–0.04, remote 0.48 → 0.002) at −18 to −19 nats/s, with ripple P(NL) unchanged (0.87–0.88). The decode-time drop does most of the work; the training-time drop adds little. Artifact excess is 3.5–7% of every SFA03 model's score, including flow; the thr100 ranking reshuffles within ~1 nat/s.

### Results of 2026-12-04, afternoon

Scores are held-out information over the model's own flat (nats/s), fold-paired mean ± SEM over folds 0/2/4 unless stated. "Interim" marks results whose agent write-up is still pending.

- **64 components per shank is too few at 60 µV** (pca16, ℓ=10 prior, K=128 − K=64, 12 fits, `pilot/runs_k128/`): RS58 probe +41.4 ± 1.5 (3/3), Local +54.5 ± 18.6, coverage −0.002, running MAP error −0.18 cm; RS58 flow +33.0 ± 2.7 (3/3), Local +59.5 ± 26.4; SFA03 probe +10.4 ± 3.1 (3/3), Local +18.2 ± 2.3, error −0.68 cm; SFA03 flow +8.0 ± 4.0 (3/3), Local +17.0 ± 3.3, error −0.58 cm. No catastrophic flags. The gain is about the size of flow's lead over the probe mixture at K=64 on RS58 (+34), so model rankings at fixed K=64 partly measure capacity. Flow fit time roughly doubles (RS58 66 → 126 min, SFA03 89 → 153 min); probe fit times are not comparable (the K=128 probe fits used the faster EM code). Not tested: K at 100 µV, K above 128, mark GLM at other than K=32, whether the gain survives the fixed-target score. **Per shank** (Local score only, the part that splits by shank; `pilot/devtest/k128_pershank.py`): the gain is broad, not one shank (top 3 shanks give 44–55%; informative shanks are up on 3/3 folds, typically 10–25% of their Local score). Training event count predicts it weakly (Spearman +0.38 to +0.62 over 11–14 shanks); the shank's Local score at K=64 predicts it better (+0.49 to +0.93). RS58's two smallest shanks (120–141k events) gain +5 each, as much as shanks with twice the events; SFA03 shanks with Local below 6 nats/s gain under 0.2. The worst shank change is −0.10 (SFA03 sg15 with flow, 0/3 folds; a noisy shank). At K=128 a shank has 4–34 components with weight below 1e-3, more on low-count shanks (Spearman −0.44 to −0.64), and the busiest RS58 shanks (sg5, sg8, sg11, sg4) leave only 5–7 unused in the probe fits, so they may not be at their plateau. Reading: a K rule based on event count alone is poorly supported; over-providing K costs fit time, not score.
- **Fixed-target held-out-shank score** (interim; RS58 fold 0; decode from half the shanks, one fixed judge scores the other shanks' spikes, so every decoder is scored on the same events; `checks2/out/ft_tables.md`): 60 µV − 100 µV probe +31.7 [18.1, 47.3] on a base of ~102, i.e. about 1.3×, not the 2–4× of the own-flat score; flow − probe +3.7 [1.2, 6.4] at 60 µV and +1.7 [−0.2, 3.9] at 100 µV; mark GLM − probe −5.3 [−8.0, −3.0] at 60 µV; pca16 − amplitudes −1.4 [−4.4, 1.9] at 60 µV; 60 µV thinned to the 100 µV count − 100 µV = −5.6 [−9.8, −1.3]. Reading: the threshold and model rankings keep their sign but shrink a lot when scored on common events; much of the own-flat gain is evidence about each model's own extra spikes.
- **In-sample vs held-out over-confidence** (RS58, 2 folds; `checks2/out/insample_tables.md`): at 100 µV 86–88% of the over-confidence gap is out-of-sample, concentrated at the lowest-occupancy positions; at 60 µV only 41–42% is out-of-sample, so about 58% is structural (present on the training data itself).
- **What the flow warp does** (fold 0; HMM checks on RS58 only; `priors/flow_warp/AGENT_REPORT.md`): flow's lead over probe + ℓ=10 (+8.6 at 100 µV, +36.1 at 60 µV) is about half the warp (4.8 / 17.3) and half the components and rate maps the flow fit finds (3.8 / 18.8, showing in non-local states). The warp is a small nonlinear reshaping that couples dimensions (~1–2 noise SDs, ~10–15 µV on the peak and neighbour contacts); it is not affine, not per-dimension monotone and not a noise floor. It reduces skew and kurtosis and sharpens which-unit evidence while running, across spike classes. Student-t components recover Local but lose 15–38 nats/s at 60 µV (the same trade as tempering and the NB gain): do not pursue. Unapproved follow-ups: repeat on folds 2 and 4; start probe EM from flow responsibilities; a low-capacity explicit warp.
- **Rate cap on the flow mixture** (local branch `bench/flow-l10-ratecap`; `ratecap/summary_flow.txt`): flow +3.60 ± 0.54 (35/36 fits), flags 23 → 4; flow + ℓ=10 +1.06 ± 0.41 (9/12), flags 2 → 0; capped flow + ℓ=10 − probe + ℓ=10 +14.3 ± 4.1 over 12 fits (RS58 +21.4, 6/6; SFA03 +7.1, 3/6). The 4 remaining flags are RS58 60 µV fits whose summed rate at visited bins is already 11–16 kHz. The cap for the mark GLM and probe mixture is PR #310 ("exposure > 0"); the flow cap goes into #272.
- **50 µV detection** (`thr50/DATA_QUALITY.md`, `pilot/runs_thr50/`; K=64; interim, the nested fixed-target test is the deciding score and is still running): the 50 µV events nest the 60 µV cache exactly on all 40 shanks; counts are 1.64× (RS58), 1.56× (j16), 1.79× (SFA03) of 60 µV. The 50–60 µV band is largely Gaussian-noise crossings on some shanks (RS58 sg6, sg3; j16 sg22, sg0; SFA03 sg15) and 300 Hz-locked on SFA03 (no SFA03 fits). Own-flat scores, 50 − 60 µV: RS58 probe +424.6 ± 7.4 (775 → 1,200; 3/3), Local +71.9 ± 48.8 (2/3), coverage −0.084 (0.587 → 0.504), running MAP error 6.3 → 6.7 cm; RS58 flow +456.5 ± 9.7 (3/3); RS58 mark GLM + ℓ=10 +355.4 ± 8.3 with Local −345 ± 431 (fold 4 Local −966.7). On RS58 folds 2 and 4 the summed rate at unvisited bins the held-out path entered is 45–2,741 kHz at 50 µV, 2–19× the 60 µV values (already above 10 kHz there); these fits have no rate cap. j16 and the band-only fits stay at or below 7.6 kHz; j16 mark GLM +101.8 ± 4.6, Local +50.9 ± 3.4, error 9.0 → 8.6 cm, coverage −0.061; j16 probe +124.7 (1 fold). A probe mixture fitted to the RS58 band alone (50–60 µV spikes only) scores 311.9, Local 135.9, identity 84.5, error 13.9 cm, coverage 0.714. Caution: the own-flat score across thresholds compares different event sets and rose 2–4× for 60 vs 100 µV where the fixed-target score rose 1.3×; here position error does not improve on RS58 and coverage falls, so do not read +425 as usable information until the fixed-target result is in.
- **A prefrontal session** (SFA03 PFC, 60 µV pca16 probe + ℓ=10, fold 0; `priors/artifact_audit/pfc/`, `pilot/tables_pfc.md`): information 220 with Local 76.4 (identity 74.9), P(non-local) while running 0.81, coverage 0.44–0.50. About 75% of the score comes from non-local states; artifacts explain 2–14%. The Local part is real: 14 of 15 top components keep their rate maps without jerk-flagged spikes (r 0.92–0.99). Rule: PFC tables lead with Local, coverage, HPD area and P(non-local); do not rank PFC against CA1 on information.
- **Feature panel, interim** (j16 mark GLM + ℓ=10 vs pca16; `features2/`, `pilot/tables_panel.md`): at 60 µV by-channel PCA (bychan12) +7.1 ± 2.7 (3/3); pcawidth19 −13.1; pcawide32 −11.4; ampwidth3 −29.7; ptplag8 −48.1. At 100 µV mostly ties (ptplag8 −11.1). RS58 100 µV pcawidth19 flow + ℓ=10 +0.2 ± 1.2 (2 folds). Width columns in µs made the probe mixture's noise covariance ill-conditioned (condition number > 1e6, refused); re-expressed in ms and re-queued. All panel probe and flow fits are at 100 µV and K=64, where K has not been tested; arms with more mark dimensions than pca16 are the ones a capacity limit would penalize.

- **Feature panel, tier 1 complete** (100 µV, folds 0/2/4, K=64, fold-paired Δ vs the same model on pca16; `features2/summaries/feat_table.md`, `pilot/tables_panel.md`): no feature set beats pca16 on any model or session.

  | added to pca16 | RS58 probe + ℓ=10 | RS58 flow + ℓ=10 | SFA03 probe + ℓ=10 | SFA03 flow + ℓ=10 |
  |---|---|---|---|---|
  | width | −4.7 ± 1.7 | −0.2 ± 0.8 | −3.4 ± 0.2 | −0.6 ± 1.5 |
  | monopole location | −2.9 ± 1.4 | −16.4 ± 1.2 | −2.9 ± 0.3 | −3.6 |
  | centre of mass | −4.9 | −5.2 | −4.7 | −4.6 |
  | width + monopole | −7.3 | −17.5 | −4.3 | −6.2 |

  Mark GLM + ℓ=10 is −4 to −22 on every arm. Against amplitudes alone (probe + ℓ=10): amp + width +7.3 ± 0.9 on RS58 (3/3) and +2.0 ± 1.0 on SFA03; amp + centre of mass −1.8 / −3.6; amp + monopole −7.6 / −2.1. Reading: width adds shape information to amplitudes, but pca16 already holds it; every location feature costs information, and where it costs the posterior widens (RS58 flow with monopole: HPD +24 cm², Local while running −16) with coverage unchanged — a less informative posterior, not over-confidence. SFA03 differences are inside its ~5 nats/s artifact caveat. j16 (mark GLM + ℓ=10 only): everything ties at 100 µV; at 60 µV per-contact temporal PCs +7.1 ± 2.7 (3/3) is the only gain in the panel, amp + pca16 −1.1, pca32 −11.4, ptp −15.8, width arms −13 to −30, ptp + lags −48.
- **Physical plausibility of the feature noise** (joint noise-bank injection, 4,000 training spikes × 8 draws; agrees with exact propagation to 2–4% for amplitudes, 6–10% for PCA): every mixture floors each component covariance at the measured noise covariance, so mark-space smoothing in each feature is that feature's measured noise. The flaw is heteroscedasticity: nonlinear features get one noise covariance per shank, but their noise depends strongly on spike size. Median noise SD at 100 µV (60 µV): monopole depth 5.7 µm (32) on RS58 and 15 µm (53) on SFA03, but 2.2 / 3.6 µm for spikes above 200 µV and 39 / 63 µm for spikes below 100 µV; centre of mass 1.9 µm; trough-to-peak width 252 µs (338) on RS58, 306 µs on SFA03, 148 µs on j16; half-width 15–28 µs (6–9 µs at high SNR, below the 33 µs sample interval thanks to 8× upsampling). Trough-to-peak is noise-dominated (fitted component SDs 1.05–1.08× its noise). The single floor over-smooths location for large spikes (standardized residual RMS of monopole depth 0.69 → 0.44 from 100–150 µV to >250 µV spikes; control PCA columns 0.97–1.2). The monopole fit is non-physical: distance sits at its 2 µm grid floor for 53% (RS58) / 43% (SFA03) of spikes, depth is quantized to a 4 µm grid, and some components sit up to 56 µm above the top contact; the footprint decays faster than a monopole. ptp lags hit the window edge on 32% / 52% / 9–17% of contacts: dropped. Mixed units (width in µs next to PCA columns) gave noise-covariance condition numbers of 1e7–3e8 and the probe mixture refused them; dividing each extra column by its own noise SD fixes it without changing the likelihood (max 5.4e4).
- **Local supports in raw µV lose more than in whitened coordinates** (CPU crops of the dense amplitude probe + ℓ=10 fits, folds 0/2/4; Δ vs dense, raw / whitened): RS58 100 µV −16.3 / −13.1 at 130 µm, −7.0 / −3.7 at 260 µm, −6.7 / −1.9 at 390 µm; SFA03 100 µV −37 / −28, −30 / −9.3, −21 / −5.1; RS58 60 µV −110 / −69, −48 / −30, −39 / −18. So the earlier loss was not an artifact of imposing supports after whitening. The dense fit carries real signal beyond 260 µm: far-contact mean amplitude 2.7–5.6 µV (2–8% of the peak), excess covariance beyond noise 27–31% of the noise variance there, and its leading eigenvector has 17–39% of its energy beyond 260 µm (broad shared variability, more than one unit's own field). Cropping means and covariances each cost about half on RS58. Caveat: a crop of a dense fit, not a refit with raw-space supports; on RS58 the earlier ladder showed crop ≈ refit ≈ from-scratch at 260 µm.
- **Feature tier 2 approved 2026-12-04** (~11 GPU-h, after the PFC folds): per-contact temporal PCs, amp + pca16, pca32 and ptp on RS58 and SFA03 at 100 µV (probe and mark GLM); amp + width on RS58 at 60 µV; peak-window shape arms without a location column; flow only on arms that tie or beat pca16. Control added: RS58 100 µV pca16 probe at K=128 (3 fits), because arms with 40+ mark dimensions may be capacity-limited at K=64.

- **Closest published relative: Zhang et al., NeurIPS 2023, "Bypassing spike sorting: Density-based decoding using spike localization from dense multielectrode probes"** (paper, supplement and code `github.com/yzhang511/density_decoding` at commit 3770a07 read 2026-12-04). Same core idea (a Gaussian mixture over spike features whose component rates depend on behaviour), but: (1) only the normalized mixing proportions enter the likelihood — the which-component term, no Poisson count term; (2) rates are log-linear in a scalar behaviour, one slope per component per within-trial time bin, rank 2 across components in the code, so place fields are not representable; (3) one mixture over the whole probe on 3 features (localized x, z and peak-to-peak amplitude), initialized by isosplit per channel, which also sets the number of components; the released code keeps the means and covariances from that initialization (frozen in the ADVI path; the CAVI path's updated values are not used for the output); (4) the paper reports that decoding from the model's own posterior "was not robust", so the reported results come from ridge / logistic regression on the soft per-component spike counts; no state-space model, no posterior over behaviour; (5) detection is subtraction-based with collision correction, denoising and drift registration, none of which we do. Agreements with our findings: more components decode better (their Fig. 3b), low-amplitude spikes have high assignment entropy (Fig. 7a), extra waveform PCs added nothing to their 3 features (Table 4), and they name dependence between components as the missing piece. Their comparison with the marked-point-process KDE decoder (Table 1) used a mark bandwidth of 1.0 and a behaviour bandwidth and bin size equal to one SD of the behaviour, on simulated tetrodes and on wheel speed / motion energy: not evidence about a tuned decoder on position. Worth borrowing: collision-subtracted detection and drift registration (relevant to the far-field/overlap question, lower thresholds and long recordings), isosplit-style initialization as a data-driven component count, and low-rank sharing of rate parameters across components.

- **Earlier relative: Chen, Kloosterman, Layton & Wilson, EMBC 2012, "Transductive neural decoding for unsorted neuronal spikes of rat hippocampus"** (read 2026-12-04). Same marked-Poisson likelihood we use (per-spike intensity times the count term), on one 30 min linear-track session (18 tetrodes, 4 peak amplitudes, 75 µV threshold, spikes wider than 150 µs only, running only, 250 ms bins, 10 cm position bins, first half trains). It compares a KDE with a Gaussian mixture fitted to the joint (amplitude, position) vector with diagonal covariances, 4–16 components per tetrode: KDE wins, and the mixture improves with every increase in components. Their mixture component is one Gaussian bump in position times an axis-aligned Gaussian in amplitude; ours is a full-covariance, noise-floored mark Gaussian with a free rate map, which is why the ranking differs. Other results: all spikes beat sorted spikes (median error 11.1 vs 11.7 cm; sorting discards 73% of spikes); doubling the amplitude bandwidth over the data-driven choice is best (mean error 19.2 → 13.5 cm), matching our kernel sweep; subsampling the KDE samples always hurts; raising the threshold from 75 to 100 µV slightly lowers median error (11.1 → 10.1 cm) and 125–150 µV is worse, scored by MAP error only. It also estimates mark–position mutual information per tetrode from KDE entropies (1.5–3.3 of 3.36 bits, a resubstitution estimate, so biased upward) and proposes amplitude-dependent bandwidths and merged, unequally weighted kernel samples.

- **Kloosterman, Layton, Chen & Wilson, J Neurophysiol 2014, "Bayesian decoding using unsorted spikes in the rat hippocampus"** (read 2026-12-04): the method behind our KDE baseline. KDE on the joint (4 amplitudes, position) with a truncated Gaussian kernel, 12 sessions from 8 rats, 9–18 tetrodes, 75 µV threshold, putative pyramidal spikes only (peak–trough > 0.35 ms), running only, 250 ms bins, no temporal prior. Bandwidths were chosen per session by twofold cross-validation of decoding error and clustered around 6 cm and 24 µV (range 17.5–30 µV); fixing 6 cm / 24 µV cost 5% on average (17% at most). This is where the 24 µV default comes from; with our probes' 11–13 µV noise SD it is about 2 noise SDs per contact. Median error 3.2–6.2 cm (mean 4.9). Other results: a decoder without marks is far worse (9–63 cm); going from 1 to 2 to 4 amplitudes lowers error by 26% and 14%; only 6–21% of spikes were sorted into isolated clusters; decoding from the hash spikes alone is nearly as good as from all spikes on most sessions (4.1–7.1 cm on 10 of 12); the feature decoder beats isolated clusters + one hash cluster by 14%, but is tied with a sorted decoder that keeps every automatic cluster regardless of quality (P = 0.90). The discussion proposes spike history as an added feature, Neyman–Scott / Poisson-cluster processes for dependence between spikes, and a finite encoding window for drift.
- **Shibue & Iwata, PLOS Comput Biol 2024, "Marked point process variational autoencoder with applications to unsorted spiking activities"** (main text read 2026-12-04; supplement and code `github.com/nttcslab/mppvae` not read). The joint mark intensity is a scale times a variational autoencoder over (state, mark): a continuous latent z with Gaussian decoders for state and mark that are independent given z, i.e. a continuous version of the joint Gaussian mixture. The count term is handled with a χ upper bound on the evidence. Marks are raw waveforms concatenated across sites (320-D on 10-site probes, 1,792-D on 56 Neuropixels sites). It sits in a state-space model with a 10-D hidden state, linear Gaussian dynamics and a network mapping the hidden state to position; decoding is a Laplace approximation of the whole path, so the posterior is unimodal Gaussian with no position grid. Data: four hc-11 sessions, about 200k spikes in 400 s each, 25 ms bins. It beats a conditional VAE and a joint Gaussian mixture on held-out likelihood, and on decoding error in 3 of 4 sessions; the joint Gaussian mixture does worse on the 1,792-D marks than on 2 features (amplitude, depth). KDE was not run (memory). The baseline mixture is the joint form (Gaussian in state times Gaussian in mark), not a noise-floored mark mixture with free rate maps. Stated limits: the intensity has no deterministic value (Monte Carlo), it is not interpretable, and it cannot tell covariate-dependent measurement noise (e.g. brain movement relative to the probe) from real tuning. Not usable for non-local detection as built (unimodal posterior, hidden state is not position).

- **What the far-field structure is** (CPU checks on RS58 100 µV folds 0/2 and SFA03; `priors/farfield_structure/AGENT_REPORT.md`; every published number it checked reproduces). **RS58 far mean = the software reference seen through the detection threshold.** Each RS58 probe is referenced to one electrode on a recorded shank (65, 160 or 321) before a 600–6000 Hz zero-phase filter; the reference signal r has spike-free rms 9.9–11.5 µV and correlates −0.43 to −0.62 with each contact. A positive excursion of r pushes every contact down and helps a peak cross threshold, so E[r | spike] is 3.2 µV for components peaking at 100–130 µV, 0.57 µV at 130–200 µV and about 0 above 200 µV (per spike 5.8 µV at 60–80 µV). The far mean (−1.64 µV, same sign as the peak in 87% of components, uniform across far contacts, zero lag) equals −E[r | spike] (slope about 1, R² 0.65–0.99 on 10 of 11 shanks); adding r back leaves 0.73 µV in absolute value. A unit's own field is visible only within about 260 µm (0.30–0.42 of peak at 26–52 µm, 0.03–0.10 at 78–130 µm, about 0.01 at 156–260 µm, no sign reversal on average, lag growing to 43–45 µs over 130 µm for units above 200 µV). **RS58 far covariance = speed-dependent background noise.** Against the session-average noise the far excess is 0.23 of noise variance while running and 0.00 while still; against each state's own spike-free noise it is 0.07–0.08 in both. Most of the model's far "excess" (0.23–0.27) is created by flooring at the session-average noise (empirical residuals give 0.16). Cropping the far covariance costs almost only while running and grows with speed (still −1.2 / −0.5, slow −1.3 / −1.0, mid −16.6 / −16.3, fast −20.5 / −24.1 nats/s on folds 0 / 2); cropping the far mean costs about the same running and still. Spike-free variance is 1.25× higher running than still, broadband (multi-unit hash). Far residuals predict running vs immobile only weakly (AUC 0.59–0.61; component identity alone 0.62–0.67), so this is not mainly behavioural-state leakage; whether the far covariance adds place information that comes with speed or only protects unit identity when noise is high is unresolved. Overlap-like residuals are in 3.4–7.2% of spikes (1% expected from noise). **SFA03 is different:** no software reference, 300–6000 Hz band (so 300 Hz passes at half amplitude; the earlier line-noise report's "below the high-pass" is wrong for SFA03), and specific contacts copy 30–94% of the peak of spikes more than 260 µm away (bridged channels, crosstalk or a channel-map error), which is why its far-mean crop costs −25 to −34. **Corrections to earlier text:** the "co-active population and far-field components" reading of the far mean, and probably the "near-threshold footprints are broader (106 vs 56 µm), so far-field sources" result, which the uniform reference term inflates near threshold (not recomputed). Open: decode with each far mean replaced by the reference term predicted from peak amplitude; replace the far covariance with a speed-binned shared noise covariance; check the SFA03 channel map; RS58 raw channel 449 duplicates reference 321.

### Where improvement could be large (as of 2026-12-04)

Measured levers so far, in held-out nats/s: threshold 60 vs 100 µV +100 to +500 (2–3×); flow + ℓ=10 vs probe mixture +15 to +49 on probes; pca16 vs amplitudes +5 to +146; ℓ=10 prior +7 to +21 on RS58; seed ensembles of 5 +8–9 (RS58, earlier); rate cap +1.3 overall (robustness: catastrophic folds 22 → 0). Ranked candidates for further large gains:

1. **Lower threshold or threshold-free marks** (50 µV, or a continuous multi-unit representation): the largest lever observed, and near-threshold spikes are real distant-neuron activity (~60% of a large spike's information each). Caveats: over-counting grows with spike count; check with coverage and removal controls that information is not rewarding redundant detections.
2. **Theta-phase and running-speed covariates in the mixture rate maps:** components fire 11–39% more while running than their place maps predict, misses vary 1.4–1.8× with theta phase, and the earlier Local-GLM prototype gained ~+180 nats/s held-out while running. Not yet in any clusterless mixture; unlike slow gain it varies within a position, so it should not cancel in the posterior.
3. **Richer marks for flow** (feature panel running: width/location combinations, pca32, full clip, local neighbourhoods): flow's lead suggests non-Gaussian mark structure.
4. **An identity-side fix for over-counting** (per-component evidence discounts learned on inner folds, rate-map predictive uncertainty, short-lag same-shank dependence): only an identity-side fix can raise held-out information; the count-side NB gain trades it away.
5. **Seed ensembles of flow + ℓ=10:** known moderate gain, now affordable after the EM speed-ups.
6. **Artifact-aware fitting/decoding:** 5–7% on artifact-heavy sessions; matters more for trustworthy non-local detection than for the score.

**Parked, not rejected (user, 2026-12-04):** burst attenuation, footprint structure, collisions, drift and state-dependent noise are real structure in the marks. They gave no decoding gain here, but the tests were post-hoc corrections on models already fitted to 20–60 min sessions, which had absorbed the structure. Keep them in mind for longer and chronic recordings, where drift and changing units are expected (already visible within one session: j16 amplitude drift up to 7.6%, SFA03 channel-noise steps of 2.2–2.7×, units silent for ~10 min). Closed: KDE bandwidth tuning, per-shank gain, a position-free far-field background, shrinkage beyond the prior and cap.

### Next steps as of 2026-12-03 (superseded by the ranking above; kept for the record)

1. **Negative-binomial shared gain per bin** (gamma gain integrated out: expected-count term −(a+N_t)·log(1+Δt·Λ(x)/b)) plus a position-free **same-shank short-lag** background term; re-decode against a global α chosen on training data, scoring log score, coverage and ripple-time P(non-local).
2. **Rate cap at training max** into the package (probe mixture, mark GLM); check on all pilot fits.
3. **KDE kernel sweep** (1, 1.5, 2, 3σ whitened; 24 µV raw).
4. **Artifact term** driven by common-mode / cross-shank coincidence / motion, fitted in EM, so artifacts stay out of place-tuned components.
5. **Running/still (then speed) rate covariate**; **rate-map uncertainty** (Laplace-predictive) in the likelihood.
6. Extraction: exclude strong line-noise shanks; merge proven double detections after a ripple-content check.

## What helps (measured)

| Change | Gain | Notes |
|---|---|---|
| **Waveform shape:** amplitudes + 8 SNR-ranked residual waveform directions, with a measured space-time noise model | **+20.8 ± 0.8 (5/5 folds)**, 261.6 vs 240.8 | Robust (see below). Almost all identity information; concentrated in running. |
| **Flow mixture on those features** (K=64 full, same noise model) | **+8.7 ± 0.75 over the probe mixture (5/5)**, 270.2 | All identity information (+6.0 ± 1.5; rate −0.2). Fit about 21 min, close to the probe mixture's 19–20. |
| **#275 smoothness prior, 2-D** (probe mixture) | **ℓ=5: +7.9 (5/5); ℓ=10: +7.7 (5/5)**; REML +7.0 (4/5) | Fixes rate-map blow-ups in sparse 2-D bins. No gain in 1-D (see below). |
| Seed ensembles (concatenate components, rate maps scaled 1/B) | B=3: +6–7; B=5: **+8–9** over the mean single fit | Costs B fits. Bagged members (70% of data each) are worse: only +1 to +3 over a single full-data fit. |
| Measured noise covariance | +12–16 | Essential once marks gain dimensions. Without it, added shape features *hurt* (about −26). |
| Device E-step and M-step, pooled initial fits | Flow fit 2.4× faster side by side (about 4.5× on full RS58); probe-mixture fit −18% (#302) | Scores unchanged within float32 rounding. |

**Waveform-feature details** (`/cumulus/edeno/lowocc/pr271/wfprobe/`, follow-ups in `wfprobe/fu/`, table in `fu/RESULTS_fu.txt`):

- **The features.** The residual is the snippet minus its least-squares prediction from that spike's amplitudes. The directions are the residual's noise-whitened PCA, so they are ranked by SNR. Both the predictor and the PCA are fitted on training spikes only, with no position input.
- **Robustness** (paired vs k=8 directions):
  - k=4: −6.3 (0/4 folds); k=12: +1.6 ± 1.2 (3/4); k=16: +1.6 ± 0.3 (3/3). The gain saturates around k=8–12.
  - Noise cutoff ×10 (fewer noise dimensions kept): −4.1 (0/3); ÷10: −1.5 (1/3).
  - Removing each spike's own template-derivative (sub-sample timing) directions: +0.15 ± 0.03 (3/3). The gain is shape, not small timing jitter. Integer-sample misalignment is not tested.
- **Where it shows up:** +31 nats per running second (>10 cm/s, mark +33.7) against +3.8 per still second (<2 cm/s). Rate information drops slightly (−1.5 to −2.7) in every waveform arm.
- **What failed:**
  - plain residual PCs are 35–93% noise and give only +5–7;
  - `pca12` without a noise model gives +1.2 ± 1.5 over no-noise amplitudes, and does not carry over from the mark GLM's earlier +5.8;
  - any shape features without a noise model cost about −26.
- **j16:** shape adds +4–5 (5/5 folds) in no-noise arms. The noise-modelled j16 arms are confounded by fold 2 (see "Evaluation" below).
- **Space-time noise:** a 28-sample covariance was estimated from spike-free samples with the same exclusion rules as the channel noise. Its lag-0 block matches the channel covariance within 1–9%. Files: `wfprobe/noise/{rs58,j16}_noise_st.npz`.
- **Clips:** see the RS58 clip files in `/cumulus/edeno/lowocc/waveforms/` (README there).

**Flow caveat.** The flow stops EM per electrode by inner validation (about 3 iterations on some electrodes, 78–100 on others); the probe mixture always ran 100. Part of the +8.7 may come from that difference rather than the warp. Not separated.

**#275 in 2-D** (`pr271/geo275/`, eigenmode rate maps, 5 folds):

| | Probe mixture K=64 | Mark GLM |
|---|---|---|
| ℓ=5 | +7.9 (5/5) | — |
| ℓ=10 | +7.7 (5/5) | +1.3 (3/5) |
| REML | +7.0 (4/5) | +1.4 (3/5) |
| Local score | better on every fold and setting | better on every fold |
| Catastrophic Local folds | fold 4: −31 → +164 to +202 | fold 4: −10,893 → +81 (ℓ=10) / −0.4 (REML); fold 2: 47 → about 170 |

- **Mechanism:** without the prior, 2–4 rarely visited interior bins get summed rates of 10⁴ to 5×10⁷ Hz (median about 1,200 Hz). The prior brings those peaks to about 10⁴–2×10⁵ Hz.
- **Fixed ℓ vs REML:** REML picks ℓ ≈ 10–14 cm, adds nothing over a fixed ℓ of 5–10, and makes fits 3–5× (probe) to 8–10× (mark GLM) slower.
- **REML search:** 750–778 objective evaluations per selection, against the "about 60" in #275's changelog; it appears to stop at Nelder–Mead's iteration cap, not its tolerance. Check before merging #275.
- **Not fully fixed:** mark GLM fold 4 Local (−0.4 / 81) stays well below its other folds.
- **2-D baselines** (probe K=64, no prior, folds 0–4): 225.6 / 315.5 / 265.7 / 306.2 / 255.0.

## What does not help (null or negative)

- **Normalizing-flow marks on amplitudes** (`clusterless_flow_mixture`, #272): at matched capacity the flow scores 238.6 against 240.5 in 1-D, lower on 4 of 5 folds. In 2-D, without the smoothness prior: 215.9 vs 225.5 (fold 0) and 262.7 vs 265.7 (fold 2) for the probe mixture without the prior. The warp only pays on the waveform features.
- **Other mark estimators:**
  - random-forest p(x|m): −50 to −65;
  - density ratio: +7 on RS58, −7 on j16;
  - whitened KDE: about the random forest's level;
  - MDN: +26 over the *mark GLM* at 6–10× cost, never compared with the K=64 probe mixture.
- **Rate-map priors and shrinkage in 1-D:**
  - coupling maps by mark overlap, pooled shrinkage toward the shank's summed map, a soft distance prior on covariances, per-electrode K: all null;
  - **blanket log-rate shrinkage toward each map's own mean:** lowers the full-detector score on every fold (0.9: −6.7; 0.8: −16.4);
  - **shrinking only within duplicate groups,** with summed maps held fixed: also lowers it;
  - **#275's smoothness prior in 1-D:** ℓ = 5 gives +2.4 / −2.2 (folds 0 / 1), ℓ = 10 gives 0 / −7.2, ℓ = 20 gives −5 / −17, REML gives +0.7 / −5.4. It helps only in sparse 2-D (above).
- **Heavy-tailed marks** (`tail_df=5`): −7.2 on RS58, −2.6 on j16.
- **More capacity:** K=128 adds only +2.2.
- **Local contact supports** (`pr271/ladder/`, 2 folds × 3 seeds; change vs dense):

| Radius | Crop a dense fit | Crop, then refit | Fit local from scratch |
|---|---|---|---|
| 260 µm | −4.0 ± 0.1 | −4.0 ± 1.0 | −4.0 ± 0.3 |
| 130 µm | −11.5 ± 0.4 | −9.3 ± 1.5 | −13.5 ± 0.6 |
| 78 µm (3× pitch) | −19 / −22 | — | −17 to −22 |

What the locality ladder shows:

- At 260 µm the crop alone produces the whole loss; refitting and fitting from scratch recover none of it, so initialization and covariance re-estimation are not the cause.
- The loss is in the non-local part of the score (−4.8), while the Local-state score *rises* (+0.8, all identity). That reconciles the earlier "+1.7 at 260 µm", which measured identity information only. Non-Local Continuous occupancy falls from 0.422 (dense) to 0.405 (260 µm) and 0.392 (130 µm).
- At 130 µm initialization matters: fitting from scratch is 4.2 ± 1.1 worse than cropping and refitting.
- The default cap of 16 contacts per component makes no difference at 260 µm (+0.06 ± 0.28).
- Why cropping costs non-local information is not established, and whether the lost evidence was real replay content is not shown.
- **Conclusion:** keep dense components on RS58.

## Diagnostics: why the obvious fixes fail

- **Sharp vs smooth rate maps** (the key methodological finding):
  - Flattening or smoothing maps raises the Local-state score but lowers the full-detector score in 1-D. That holds for blanket shrinkage, duplicate-only shrinkage and #275's prior alike.
  - The full detector prefers sharp maps even without EM (j16 at 0 EM iterations; RS58 two-stage fits).
  - **The Local score's preference comes from fast running, not immobility.** During immobility the Local score prefers sharp maps.
  - **The cause:** during running, the represented position wanders a few cm (σ ≈ 2–4 cm) around the tracked one, holding an offset for about 20–50 ms. That is consistent with theta sweeps, which other analyses put at 1–5 cm, but it has not been tied to theta phase (LFP needed).
    - Allowing that offset in the Local score (a fixed Gaussian prior over offsets, shared within windows) raises the baseline by about +90 nats/s and removes most of the smoother maps' advantage (#275 ℓ = 10: from +38.7 to +1.7 / +7.8).
    - A fixed time or distance lag does not: the best fixed lag is +10 to +30 ms (spikes lead), and it gains at most 4.5.
  - **Conclusion:** keep the sharp maps in 1-D. Local-at-the-tracked-position is a biased score during running. In sparse 2-D the smoothness prior is worth it, because there it removes blow-ups rather than sharpness.
- **The held-out-shank score** log p(y_e | y_−e) depends on the judge: each judge model favours decoders as smooth as itself. Under every judge the baseline is never more than 2.7 behind the best decoder. On its own it cannot settle sharp vs smooth.
- **The 273 net-negative components** (fold 0: −15 of 93 nats/s of identity information; −71 over 5 folds):
  - They are weakly tuned (53% of the negative mass) or near-duplicates split by position, with jagged complementary maps (49%; the two classes overlap).
  - Spike count, small-sample covariance, drift, episodic firing and bursts do **not** separate them.
  - No tested no-refit counterfactual on them improves the full detector.
  - Results: `/cumulus/edeno/lowocc/pr271/diag2/` and `rescore2/`.
- **Burst attenuation is real.** Same-unit gain is 0.92 within 5 ms and recovers over about 100 ms. It replicates on every fold and shank, is from the same source (gain 1.00 after a *different* nearby unit's spike), and changes shape too, with distal contacts attenuating more.
  - It explains why isotropic heavy tails hurt.
  - The scoring upside is probably small, because mark-density gains cancel against the frozen flat. Only attenuated spikes migrating between components can move the score.
- **Whitening spreads locality.** Symmetric ZCA (neighbouring contacts' noise correlates at about 0.73) moves about 7.8% of a local spike's squared SNR beyond 65 µm, 2.8% beyond 130 µm and 1.2% beyond 260 µm. Supports are imposed in *whitened* coordinates. That likely hurt tight supports and the soft distance prior, but it does not explain the 260 µm loss.
- **EM converges slowly.** On RS58 the 100-iteration cap binds. Gains decay only about 0.98–0.998 per iteration, all from the mark mixtures (overlapping components trading spikes); the rate maps have settled.
- **What the models decode, seen in 2-D movies** (RS58 folds 0 and 2, `pr271/movie2d/`):
  - While running, every model's non-local position sits a median 7–8 cm from the animal, more like short sweeps than remote replay. KDE and diffusion send about twice as much of it more than 25 cm away (9–10%, against 4–6% for the mixture models).
  - P(non-local) shows no clear 8 Hz peak in any model (coarse 2 Hz resolution; flipping between Local and non-local is expected with theta sequences). Theta-phase locking needs the LFP.
  - On remote events the models often agree on *when* but not *where*: on fold 0 they split between opposite arm ends; on fold 2 they mostly agree.
  - The longest periods every model calls non-local while the animal is still were a steady few-cm offset beside the animal, not remote content.

## Evaluation lessons

- **Score against the frozen-mark flat.** A separately refitted flat inflated one comparison by about 57.
- **Don't compare models by absolute held-out marginal likelihood.** It is dominated by mark-density quality, which cancels in the position posterior. In 2-D the mark GLM beats the KDE by about 15,300 nats/s in absolute likelihood, almost all in the mark density (their flats differ by the same amount); by absolute likelihood the amplitude flow would also "beat" the probe mixture while carrying 24 nats/s less position information. Compare position information (each model against its own no-position version).
  - On position information in 2-D, the mark GLM (ℓ=10) beats the KDE by +14.5 on average (4/5 folds), consistent with 1-D (+8.7). Fold 0 is the exception (−13.7).
  - To put raw-mark and whitened-mark models on one likelihood scale, add ½·log det Σₑ per held-out spike (`pr271/movie2d/common_scale.py`).
- **Check the flat is constant at every held-out position.** For an `EigenmodeBasis`, a least-squares "ones" fitted on training positions drifted to about 5.8 at held-out positions. The harness now uses the basis's constant column.
- **Read both the full-detector and the Local score.** For a better local measure during running, marginalize a small wandering position offset.
- **Use log `info_vs_frozen_flat_per_s`.** With current packages, the harness log's "vs-flat" field is wrong.
- **Drifting tetrodes:** inner validation can choose EM iterations that improve its own score but hurt held-out data (j16 fold 2). Treat EM iteration choice on drifting data with suspicion.
- **Timing:** time runs side by side under the same load. The GPU hosts' load swings timings 3–4×.
- **Non-local time while running is not a score.** Theta sequences make some of it legitimate; judge what is decoded (distance from the animal, phase structure), not how much.

## Most promising directions

As of 2026-12-01; superseded by "Most promising next steps (as of 2026-12-03)" above. Since then: flow ties the probe mixture on pca16 in the 2-D pilot, the flow + ℓ=10 branch exists, theta-phase LFP is extracted (`checks/out/lfp/`), and SQUAREM speeds EM without changing decoding.

1. **Waveform features + flow, made real.**
   - Separate the flow's warp from its per-electrode EM stopping (run the probe mixture with the same per-electrode stopping, or the flow with a fixed 100).
   - Check whether the flow's lead survives seed ensembles on both models.
   - Replicate on another high-density recording.
   - Then move feature construction (clips plus a space-time noise covariance) into the extraction pipeline, probably Spyglass, rather than this package.
2. **#275 for 2-D:** fix or document the REML iteration count, then recommend a fixed ℓ ≈ 5–10 cm for 2-D open fields. Bring the prior to the flow mixture (it lives on a separate branch).
3. **Theta phase:** lock the Local / non-local alternation and the wandering offset to LFP theta (needs RS58 LFP).
4. **EM convergence:** mark-only inner sweeps per iteration, now cheap on the GPU, or acceleration.
5. **History-dependent marks:** a gain shift by time since the same unit's last spike. Real but probably a small lever; parked.

**Not worth more effort:** blanket shrinkage or temperature, rate-map coupling across components, discriminative p(x|m) estimators, flows on amplitude marks, isotropic heavy tails, local contact supports (in whitened coordinates).

## Where things live (GPU hosts `breeze` and `zephyr`, shared `/cumulus`)

- **Harness:** `/cumulus/edeno/lowocc/pr271/detsel_rs58.py`
  - Frozen-flat scoring env: `SKIP_OWN_FLAT=1 SKIP_REFIT_FLAT=1 FROZEN_FLAT=1`.
  - `show_frozen.py` prints the "frozen" column, which is `info_vs_frozen_flat_per_s`.
  - `decompose_information` splits identity, multiunit and flat.
  - j16 harness: `detsel_j16probe.py`; waveform-feature harness (RS58 and j16, 1-D or 2-D): `wfprobe/wf_probe3.py`.
- **Saved RS58 fits:** `pr271/exp/rs58_f*_probe_64_nogeom_full_none_100_..._model.pkl`; #275 1-D variants in `pr271/wm2/` and `wm3/`; 2-D in `geo275/`, `geo/`, `geofix/`; waveform fits in `wfprobe/fu/runs/`.
- **Analyses:**

| Topic | Directory (under `pr271/`) |
|---|---|
| Component and burst diagnostics | `diag2/` |
| Shrinkage counterfactuals | `rescore2/`, `rs58-rate-rescore-hZXybZG3/verified/` |
| Held-out-shank test | `heldshank/` |
| Lag sweep | `lagsweep/` |
| Waveform features and flow on them | `wfprobe/`, `wfprobe/fu/` |
| Locality ladder | `ladder/` (`summary.txt`) |
| #275 on 2-D | `geo275/` (`aggregate275.py`) |
| 2-D eigenmode rescoring | `geofix/` |
| 2-D decoding movies, posterior saving, common likelihood scale | `movie2d/` (`render_movie2d.py`, `detsel_movie.py`, `wf_movie.py`, `common_scale.py`); j16 in `movie2d/j16/` |

- **Clips:** `/cumulus/edeno/lowocc/waveforms/`, with all-channel and peak-centred 9-channel snippets, `pca12`, and channel noise.
- **Cross-dataset benchmark (2026-12-03):** `/cumulus/edeno/lowocc/benchmark/`
  - `extract/` (read-only extraction; `line_noise.py` gate flag), `data/<session>/` (caches, features, noise, clips, `gate.json`), `eval/` (runner `run_queue.sh`, `MAX_GPUS`, `PAUSE`).
  - `pilot/` (`evaluate2.py`, `pilot_tables.py`, `runs/<dataset>/`, `gof/` goodness-of-fit reports).
  - `checks/` (`CHECKS.md`; `scripts/decodelib.py` = CPU re-decode of saved fits, reproduces the GPU pilot exactly; LFP in `out/lfp/`).
  - `priors/<idea>/` for the 15 diagnostic investigations (most reports are in the agents' handbacks, summarized above; `REPORT.md` where written).
  - `emcost/`, `squarem/` (EM speed work; branches in `/cumulus/edeno/nld-emcost`, `/cumulus/edeno/nld-squarem`), `speed_locks/` (separate GPU cap for speed work).

## Open questions

- Does the flow's +8.7 on waveform features come from the warp or from per-electrode EM stopping?
- Does it survive seed ensembles, and does it replicate on a second high-density recording?
- Theta-phase locking of the wandering offset and of Local / non-local alternation (needs RS58 LFP).
- Why cropping supports costs non-local information, and whether that information was real.
- j16 in 2-D: whether the model ranking (and #275) carries over to tetrodes (fits running in `movie2d/j16/`). Pilot answer (2026-12-03): all models tie on j16; the mark GLM is as good as any.
- Does a negative-binomial shared gain fix the within-bin over-counting without discounting replay?
- Does a 1–2σ KDE kernel close KDE's gap on probes?
- Does flow + ℓ=10 beat probe + ℓ=10, and does flow help more at 60 µV?
- Do the pilot findings hold on the other 8 panel sessions (incl. PFC and the Berke lab)?
