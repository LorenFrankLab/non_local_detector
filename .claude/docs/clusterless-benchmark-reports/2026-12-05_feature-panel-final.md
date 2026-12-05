# Clusterless feature panel: tier 1 report (2026-12-04)

Work dir: `/cumulus/edeno/lowocc/benchmark/features2/` (scripts in `scripts/`, logs in `logs/`, summaries in `summaries/`).
Fits were run by the pilot agent (`pilot/runs_panel/`, `pilot/runs_panel_std/`, `pilot/tables_panel.md`).

## Summary

- No feature set beats pca16 under any model (probe_l10, flow_l10, markglm_l10) on RS58 or SFA03 at 100 µV. The best extras tie.
- **Width adds shape information to amplitudes**: probe_l10 amp + width vs amp is +7.3 ± 0.9 on RS58 (3/3) and +2.0 ± 1.0 on SFA03 (3/3, tie). pca16 already contains that information: pca16 + width vs pca16 is −4.7 (probe) and −0.2 (flow) on RS58.
- **Location features cost information**, and posteriors get wider rather than over-confident: monopole, centre of mass, or both with width. Probe: −3 to −7 on RS58, −3 to −5 on SFA03. Flow on monopole arms: −16 to −18 on RS58.
- **j16 (mark GLM only)** ties everywhere at 100 µV. At 60 µV, per-contact temporal PCs (3 per contact) are the only gain in the panel: +7.1 ± 2.7 (3/3) vs pca16. ptp + lags is −48.
- **Local supports.**
  - Imposing supports in raw (unwhitened) contact space loses more than imposing them in whitened space, at every radius (130 / 260 / 390 µm), on RS58 and SFA03, at both thresholds.
  - The dense fit carries real far-contact signal in µV, both a mean and a shared covariance. Dense supports stay.
- **Units.** Mixed units made the probe mixture's 1e6 condition-number check fail. `panel_std` fixes it by rescaling each non-amplitude column by its own noise SD, which leaves the likelihood unchanged. The noise correlation matrices are well conditioned (≤ 5.5e3), so no feature combination is degenerate.

## Features and noise (method)

- **Features.** Per stream and fold (0/2/4) and threshold, from the saved clips (read-only), in `work/<session>/s{i}_thr{T}_f{f}.npz`. Script: `scripts/build_stream_v3.py`.
  - Everything fitted to spikes uses only that fold's training spikes: PCA, per-contact PCA, peak-window PCA, and the temporal-PCA denoisers.
  - The denoisers are fitted on 60 µV training spikes (a superset of the 100 µV training rows; no held-out rows).
- **Linear blocks**: amp, pca (k = 32), per-contact PCs, peak-window PCs.
  - Noise is propagated exactly from cov_st. Cross-blocks among amp, pca and per-contact PCs are exact too.
  - The amp block is the measured channel covariance.
  - Recomputed pca16 matches the extraction to 2e-5 in values and 1e-8 in noise.
- **Nonlinear blocks**: width, monopole, centre of mass, grid convolution, ptp, lags, denoised width and monopole.
  - These blocks, and all their cross-blocks, are estimated jointly by injecting noise-bank windows into 4,000 training spikes × 8 draws and recomputing every feature.
  - Check: injected vs exact covariance on the linear blocks agrees to 2–4% for amplitudes and 6–10% for PCA.
- **Centre of mass** follows SpikeInterface 0.99.1 `LocalizeCenterOfMass` (ptp feature, 75 µm radius). I reimplemented it in numpy because SI 0.99.1 calls `ndarray.ptp`, which NumPy 2 removed.
- **Grid convolution** uses SI 0.99.1's own `LocalizeGridConvolution.compute` with defaults. Where SI returns NaN (1–2.4% of spikes), the peak contact's y is used.
- **ptp and lags** use SI `PeakToPeakFeature` / `PeakToPeakLagsFeature` with all_channels semantics on the 28-sample clip.
- **j16**: Spyglass stores the tetrode contacts as x = ±6.2 µm, y = 0. That geometry is degenerate, so no location features were computed there.
- **Arm files**: `panel/<session>/thr{T}_<name>_f{f}.npz` in physical units, and `panel_std/<session>/` with each extra column in units of its own noise SD (`extra_scale_i` gives the physical value). Assembled by `scripts/assemble_arms.py`.

**Mark-space floor.** The probe mixture floors every component covariance at Σ_k ≥ N, which is the identity in whitened coordinates (`_eigendecompose_local_covariance`, `effective_reg = 1.0` when whitened). The mark GLM (harness-whitened, reg_covar 1) and the flow (latent floor 1/scale² after ZCA) do the same. So the smoothing in each feature dimension is exactly that feature's measured noise, in its physical unit. The physical sensibility of the smoothing therefore rests entirely on N.

## Tier-1 results (thr100, folds 0/2/4; fold-paired Δ info vs same model on pca16; mean ± SE, folds better)

| arm | RS58 probe_l10 | RS58 flow_l10 | RS58 markglm_l10 | SFA03 probe_l10 | SFA03 flow_l10 | SFA03 markglm_l10 |
|---|---|---|---|---|---|---|
| pca16 + width (pcawidth19) | −4.7 ± 1.7 (0/3) | −0.2 ± 0.8 (1/3) | −4.5 ± 0.8 | −3.4 ± 0.2 | −0.6 ± 1.5 (2/3) | −3.8 ± 0.8 |
| pca16 + monopole (pcamono19) | −2.9 ± 1.4 | −16.4 ± 1.2 | −14.4 ± 1.6 | −2.9 ± 0.3 | −3.6 ± 1.2 | −7.1 ± 0.6 |
| pca16 + centre of mass (pcacom17) | −4.9 ± 0.7 | −5.2 ± 0.8 | −6.0 ± 0.4 | −4.7 ± 1.1 | −4.6 ± 1.0 | −5.1 ± 1.2 |
| pca16 + width + monopole (pcawidthmono22) | −7.3 ± 1.3 | −17.5 ± 0.7 | −15.2 ± 0.5 | −4.3 ± 0.5 | −6.2 ± 1.0 | −8.1 ± 0.6 |

Amplitude arms vs the same model on amp (B arms):

| arm | RS58 probe_l10 | RS58 markglm_l10 | SFA03 probe_l10 | SFA03 markglm_l10 |
|---|---|---|---|---|
| amp + width (ampwidth3) | +7.3 ± 0.9 (3/3) | −0.3 ± 0.9 | +2.0 ± 1.0 (3/3) | −2.0 ± 0.5 |
| amp + monopole (ampmono3) | −7.6 ± 1.0 | −18.9 ± 0.9 | −2.1 ± 0.3 | −9.9 ± 1.0 |
| amp + centre of mass (ampcom1) | −1.8 ± 0.8 | −2.9 ± 0.2 | −3.6 ± 0.9 | −8.3 ± 2.4 |
| amp + width + monopole (ampwidthmono6) | −2.7 ± 1.9 | −10.6 ± 0.7 | −0.9 ± 0.8 | −9.3 ± 1.4 |

**Diagnostics** (full table below):
- Where location costs, Local running drops and the 95% HPD widens: RS58 flow pcamono +24 cm², markglm pcawidthmono +65 cm².
- Coverage is unchanged or slightly higher. The posterior becomes less informative, not over-confident.
- No catastrophic folds.
- SFA03 differences are within the ~5 nats/s artifact / sg14–15 mains-pickup caveat (`priors/artifact_audit/`, `priors/line_lfp_leak/`).

**j16, mark GLM l10, Δ vs markglm pca16:**

| arm | thr100 | thr60 |
|---|---|---|
| per-contact temporal PCs (bychan12) | +0.2 ± 0.5 | **+7.1 ± 2.7 (3/3)** |
| amp + pca16 | +0.4 ± 0.9 | −1.1 ± 2.6 |
| pca32 | −2.3 ± 3.1 | −11.4 ± 4.7 |
| ptp | −1.1 ± 2.5 | −15.8 ± 2.1 |
| pca16 + width | −3.7 ± 1.0 | −13.1 ± 4.2 |
| pca16 + denoised width | −0.9 ± 4.2 | −14.0 ± 3.3 |
| amp + width | −3.5 ± 0.6 | −29.7 ± 2.8 |
| ptp + lags | −11.1 ± 2.2 | −48.1 ± 5.0 |

## Physical plausibility

Median noise SD per stream, fold 0, with the SD by spike amplitude in brackets (60–100 / 100–200 / >200 µV):

| feature | RS58 thr100 | RS58 thr60 | SFA03 thr100 | SFA03 thr60 | j16 thr100 | j16 thr60 |
|---|---|---|---|---|---|---|
| monopole z (µm) | 5.7 (– / 6.6 / 2.2) | 32 (39 / 5.6 / 2.2) | 15 (– / 15 / 3.6) | 53 (63 / 15 / 2.6) | – | – |
| monopole distance (µm) | 4.7 | 12.5 | 5.9 | 18.9 | – | – |
| centre of mass y (µm) | 1.9 | 2.5 | 1.9 | 2.5 | – | – |
| grid-convolution y (µm) | 6.1 | 10.3 | 6.5 | 9.4 | – | – |
| trough-to-peak (µs) | 252 (– / 272 / 129) | 338 (368 / 270 / 132) | 306 (– / 309 / 191) | 366 | 148 | 235 |
| half-width (µs) | 15 (– / 16 / 8.6) | 23 (25 / 15 / 5.6) | 28 | 54 | 19 | 25 |
| repolarization slope (µV/ms) | 225 | 227 | 140 | 143 | 156 | 156 |
| denoised trough-to-peak (µs) | 186 | 285 | 285 | 359 | 81 | 153 |
| denoised half-width (µs) | 10 | 21 | 32 | 64 | 13 | 22 |
| denoised monopole z (µm) | 5.6 | 38 | 16 | 57 | – | – |

Checks against physical expectations:
- **Location.** Monopole z noise is a few µm at high SNR (2.2–3.6 µm above 200 µV) and tens of µm near threshold (39–63 µm at 60–100 µV), as expected.
  - Centre of mass is low-noise (1.9–2.5 µm) but biased: it is confined to ±15 µm of the peak contact at thr100 because of its 75 µm radius.
- **Monopole problems.**
  - Distance sits at the fit grid's 2 µm floor for 53% (RS58) / 43% (SFA03) of thr100 spikes. The footprint decays faster than a monopole (`priors/footprint/`: a(50 µm)/a(0) ≈ 0.1).
  - z is quantized to the fit's 4 µm grid.
  - Some fitted components have mean z up to +56 µm above the top contact, i.e. off the probe.
  - That point mass and grid are non-physical structure that a flexible density can exploit. This is a hypothesis for why flow loses most on monopole arms; it is not tested.
- **Width.**
  - Half-width noise at high SNR (5.6–8.6 µs) is below the 33 µs sample interval, thanks to ×8 FFT upsampling. That is plausible.
  - Trough-to-peak is noise-dominated: 129–191 µs even above 200 µV, against medians of 290 (RS58), 670 (SFA03) and 263 (j16) µs. 3.5% / 13% / 0.7% of thr100 spikes have t2p > 1.2 ms, consistent with repolarization peaks lost in noise.
  - Half-width medians are 120–150 µs (spike band).
  - Temporal-PCA denoising (5 PCs for the clip, 6 for the 90-sample trace) cuts width noise by 25–45%, but not monopole noise.
- **Lags.** ptp lags hit the 28-sample clip edge on 32% (RS58) / 52% (SFA03) / 9–17% (j16) of contacts. The feature mostly measures the window, not the waveform; drop it.
- **Fitted component spreads** (probe_l10, fold 0, spike-weighted p10 / median / p90; `summaries/comp_spread_tier1.jsonl`):

| fit | column | p10 / median / p90 component SD | median ÷ noise SD | weight with 2 SD > 100 µm |
|---|---|---|---|---|
| RS58 pcamono | z | 3.8 / 7.1 / 29 µm | 1.24 | 0.6% |
| RS58 pcamono | distance | 3.4 / 5.4 / 13 µm | – | – |
| SFA03 pcamono | z | 4.5 / 17 / 70 µm | – | **22% (suspicious)** |
| RS58 pcacom | centre of mass | 2.5 µm (median) | 1.3 | – |
| SFA03 pcacom | centre of mass | 2.2 µm (median) | 1.17 | – |
| RS58 pcawidthmono | t2p | 169 / 273 / 317 µs | 1.08 | – |
| SFA03 pcawidthmono | t2p | 253 / 322 / 441 µs | 1.05 | – |

- RS58 monopole components are physically tight.
- On SFA03, 22% of component weight spans more than 100 µm in z. Likely near-threshold or artifact-contaminated spikes.
- t2p component SDs are about the noise SD, so t2p barely discriminates.

**Standardized residuals** (RS58 pcamono probe_l10 f0, held-out spikes, MAP component):
- Monopole z RMS falls from 0.69 (100–150 µV) to 0.59 (150–250 µV) to 0.44 (>250 µV).
- Control pca columns stay at 0.97–1.2; centre of mass at 0.87–0.99.
- So the single per-shank noise floor over-smooths location for large spikes (`summaries/hetero_*.json`).

### SNR-dependent noise floor: what it would take, and could it flip tier 1?

One N per shank is wrong for the nonlinear features: monopole z noise is 2.2 µm above 200 µV but 39 µm below 100 µV, and the residuals above confirm it.

**What the model would need.** A per-spike noise covariance, i.e. a deconvolution mixture ("extreme deconvolution", Bovy et al. 2011): p(m_i | k) = N(m_i; μ_k, S_k + N_i), with S_k the component's intrinsic spread and N_i the spike's measured noise.
- N_i could be a function of the spike's amplitude, tabulated by injection in amplitude bins (`build_stream_v3.py` already measures it per bin), or computed per spike by linearizing the feature map.
- It would only be needed on the few nonlinear columns (3–6 dims), with the shared N kept on the linear block. Each spike then needs a low-rank update per component instead of one shared whitening.
- Cost: E-step O(N K d³) on the nonlinear block only (d ≤ 6), plus a per-spike log-determinant. The M-step for S_k becomes the XD update. The frozen flat and predict use the same N_i.
- The code change touches the probe mixture's density and M-step and the predict path. That is not small.
- The monopole would also need a continuous optimizer, not the 4 µm × 4 µm grid with its 2 µm distance floor, to remove the point mass.

**Could it flip the result?**
- For location: plausibly to a tie, not to a gain.
  - Near-threshold spikes would get 40–60 µm noise, so their location would effectively be ignored. That should remove the cost that noisy location imposes on small spikes.
  - Large spikes would gain 2 µm location precision. But those are the spikes pca16 already separates well, because their shape is precise at high SNR.
  - Location is a nonlinear function of the same amplitudes pca16 sees, so little new identity information is available.
- For trough-to-peak: no. It stays noise-dominated even above 200 µV (129–191 µs noise against a spread of 1.05–1.08× noise).
- Half-width: a small chance. Its high-SNR noise is 6–9 µs vs 15–28 µs averaged.

The cheap test would be the XD density on pcamono at RS58 thr100 (CPU mark-density held-out likelihood first, then a fit). I'd expect at most to recover the −3 to −16 losses.

## Local supports (CPU crops of the pilot's dense amp probe_l10 fits)

Script `scripts/support_crop.py`, results in `crops/`, table `scripts/crop_table.py`.
- **Method.**
  - Every component's support S_k is the set of contacts within R µm of its peak contact.
  - "white" keeps the mean and the excess covariance (Σ_y − I) on S_k in ZCA-whitened coordinates: the package's form.
  - "raw" keeps the mean and the excess covariance (Σ − N) on S_k in raw µV, under the full measured-noise likelihood: a local signal under correlated noise.
  - The result is stored back as an exact dense component, the frozen flat is rebuilt from it, and the held-out fold is re-decoded on CPU (checks' decodelib).
- **Validation.** The dense ("orig") re-decodes reproduce the pilot's info exactly on all 12 fits.

| Δ info vs dense (folds 0/2/4) | 130 µm raw / white | 260 µm raw / white | 390 µm raw / white |
|---|---|---|---|
| RS58 thr100 | −16.3 ± 0.3 / −13.1 ± 0.2 | −7.0 ± 1.0 / −3.7 ± 0.2 | −6.7 ± 1.3 / −1.9 ± 0.3 |
| SFA03 thr100 | −37.1 ± 5.4 / −28.5 ± 0.5 | −29.6 ± 2.2 / −9.3 ± 1.9 | −21.4 ± 0.1 / −5.1 ± 1.1 |
| RS58 thr60 | −109.7 ± 5.1 / −68.9 ± 2.1 | −48.4 ± 0.7 / −30.5 ± 1.7 | −38.7 ± 0.6 / −18.3 ± 0.5 |
| SFA03 thr60 | −37 ± 50 / −110 ± 14 | −59 ± 25 / −57 ± 7 | −59 ± 30 / −42 ± 8 |

- The whitened 260 µm RS58 loss (−3.7) matches the old 1-D locality ladder (−4.0), so the emulation is credible.
- Raw crops also hurt Local and add far errors on SFA03 (raw260: MAP error +2.0 cm, far>50 cm +0.048).
- Median support: 8 / 15–17 / 20–23 contacts at 130 / 260 / 390 µm.
- **What the dense fits hold beyond 260 µm** (raw µV, `summaries/offsupport_f0.jsonl`):
  - Far-contact mean |µ| is 2.7 (RS58 thr100) to 5.9 µV (SFA03 thr60), i.e. 2–8% of the component's peak.
  - Excess variance over noise is 27–31% of noise variance.
  - The excess covariance's leading eigenvector carries 17–39% of its energy beyond 260 µm.
  - That is far more than one unit's own field at 260 µm, which the footprint decay (a(50 µm)/a(0) ≈ 0.1) puts well under 1% of the peak. It is shared, spike-coincident broad signal, plausibly co-active population and far-field components.
- **Mean-only vs covariance-only crops at 260 µm** (RS58 thr100 f0 / f2):
  - raw mean only: −6.0 / −4.6
  - raw covariance only: −5.5 / −7.1
  - whitened mean only: −1.9 / +1.1
  - whitened covariance only: −4.9 / −4.2
  - SFA03 raw mean only: −34 / −25
  - Both far-field parts carry position information. Whitened supports keep part of it implicitly, because ZCA mixes far raw channels into near whitened coordinates.
- **Caveat.** Cropping a dense fit is a first pass, with the off-support background fixed at 0. A fit from scratch with raw-space supports would let near-contact parameters and spike assignments re-adapt, and would give fewer parameters (speed, regularization). It cannot represent the far-field mean or shared covariance that the support excludes. On RS58 the ladder showed crop ≈ refit ≈ from-scratch at 260 µm. I don't expect a refit to close a 7–30 nats/s gap and did not build the raw-support branch.

## Tier 2 (approved 2026-12-04, queued with the pilot agent)

- (a) RS58 + SFA03 thr100, probe_l10 + markglm_l10:
  - per-contact temporal PCs (`bychan`, 62–64 dims)
  - amp + pca16 (`amppca16`, 47 dims)
  - pca32 (`pcawide32`)
  - ptp (`ptp`)
- (c) RS58 thr60 probe_l10, amp + width.
- (d) RS58 thr100 probe_l10, peak-window shape with no location (`peaknine12`, `bcfive15`, optional `peakfive12`).
- Control: RS58 thr100 pca16 probe_l10 at K = 128.
- (b) flow_l10 on (a) arms only if probe is ≥ pca16 − 1 SE. Ask main before more than 6 GPU-h.
- Dropped:
  - ptp + lags (window saturation).
  - Denoised width/location and amp + pca16 + width + monopole: width and location add nothing beyond pca16.
  - j16 probe/flow.

## Paired table (all panel arms; generated by `scripts/feat_table.py`)

Columns:
- Δ same-model pca16 / amp, Δ probe_l10 pca16, Δ flow_l10 pca16: mean ± SE (folds > 0).
- Local, Δ Local running / still: vs same-model pca16.
- cov95, err cm, far>50, HPD cm²: absolute value (Δ vs same-model pca16).
- fit s; dir = feature dir.

| data | thr | arm | model | folds | info | Δ same-model pca16 | Δ same-model amp | Δ probe_l10 pca16 | Δ flow_l10 pca16 | Local | Δ Local run | Δ Local still | cov95 (Δ) | err cm (Δ) | far>50 (Δ) | HPD cm² (Δ) | cat | fit s | dir |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RS58 | thr100 | ampcom1 | markglm_l10 | 0,2,4 | 203.8 | -35.8 ± 1.5 (0/3) | -2.9 ± 0.2 (0/3) | -66.9 ± 2.1 (0/3) | -74.7 ± 1.5 (0/3) | 118.7 | -55.8 ± 8.6 (0/3) | -45.7 ± 32.7 (0/3) | 0.802 (+0.015 (3)) | 7.9 (+0.618 (3)) | 0.123 (+0.022 (3)) | 755 (+297.7 ± 84.3 (3/3)) | 0 | 85 | runs_panel |
| RS58 | thr100 | ampcom1 | probe_l10 | 0,2,4 | 248.7 | -22.0 ± 0.8 (0/3) | -1.8 ± 0.8 (0/3) | -22.0 ± 0.8 (0/3) | -29.8 ± 0.6 (0/3) | 175.2 | -25.0 ± 3.5 (0/3) | -6.6 ± 7.7 (1/3) | 0.784 (+0.019 (3)) | 7.3 (+0.264 (3)) | 0.096 (+0.003 (3)) | 410 (+88.4 ± 18.4 (3/3)) | 0 | 571 | runs_panel |
| RS58 | thr100 | ampmono3 | markglm_l10 | 0,2,4 | 187.7 | -51.9 ± 2.2 (0/3) | -18.9 ± 0.9 (0/3) | -83.0 ± 2.8 (0/3) | -90.8 ± 2.0 (0/3) | 121.0 | -69.6 ± 0.4 (0/3) | -29.6 ± 14.0 (0/3) | 0.809 (+0.022 (3)) | 8.1 (+0.810 (3)) | 0.121 (+0.021 (3)) | 914 (+456.9 ± 118.2 (3/3)) | 0 | 85 | runs_panel |
| RS58 | thr100 | ampmono3 | probe_l10 | 0,2,4 | 242.9 | -27.9 ± 1.0 (0/3) | -7.6 ± 1.0 (0/3) | -27.9 ± 1.0 (0/3) | -35.6 ± 0.5 (0/3) | 172.0 | -29.7 ± 3.7 (0/3) | -8.7 ± 8.1 (1/3) | 0.788 (+0.023 (3)) | 7.2 (+0.236 (3)) | 0.095 (+0.002 (3)) | 424 (+103.2 ± 17.9 (3/3)) | 0 | 574 | runs_panel |
| RS58 | thr100 | ampwidth3 | markglm_l10 | 0,2,4 | 206.4 | -33.2 ± 0.7 (0/3) | -0.3 ± 0.9 (2/3) | -64.4 ± 1.3 (0/3) | -72.1 ± 0.6 (0/3) | 127.2 | -52.7 ± 6.5 (0/3) | -32.4 ± 25.7 (1/3) | 0.805 (+0.018 (3)) | 7.9 (+0.579 (3)) | 0.124 (+0.023 (3)) | 766 (+309.5 ± 54.0 (3/3)) | 0 | 97 | runs_panel |
| RS58 | thr100 | ampwidth3 | probe_l10 | 0,2,4 | 257.8 | -13.0 ± 0.8 (0/3) | +7.3 ± 0.9 (3/3) | -13.0 ± 0.8 (0/3) | -20.7 ± 0.5 (0/3) | 183.1 | -13.1 ± 1.8 (0/3) | -0.9 ± 3.3 (2/3) | 0.779 (+0.014 (3)) | 7.2 (+0.188 (3)) | 0.091 (-0.002 (3)) | 386 (+64.9 ± 7.8 (3/3)) | 0 | 561 | runs_panel |
| RS58 | thr100 | ampwidthmono6 | markglm_l10 | 0,2,4 | 196.1 | -43.5 ± 1.5 (0/3) | -10.6 ± 0.7 (0/3) | -74.7 ± 2.1 (0/3) | -82.4 ± 1.3 (0/3) | 130.8 | -57.8 ± 0.9 (0/3) | -21.2 ± 10.1 (0/3) | 0.810 (+0.023 (3)) | 7.9 (+0.600 (3)) | 0.119 (+0.019 (3)) | 834 (+377.3 ± 92.7 (3/3)) | 0 | 94 | runs_panel |
| RS58 | thr100 | ampwidthmono6 | probe_l10 | 0,2,4 | 247.8 | -23.0 ± 1.3 (0/3) | -2.7 ± 1.9 (1/3) | -23.0 ± 1.3 (0/3) | -30.7 ± 0.6 (0/3) | 174.9 | -22.7 ± 2.3 (0/3) | -8.3 ± 5.8 (1/3) | 0.788 (+0.023 (3)) | 7.2 (+0.208 (3)) | 0.096 (+0.003 (3)) | 416 (+94.3 ± 24.1 (3/3)) | 0 | 666 | runs_panel_std |
| RS58 | thr100 | pcacom17 | flow_l10 | 0,2,4 | 273.2 | -5.2 ± 0.8 (0/3) | – | +2.5 ± 1.5 (2/3) | -5.2 ± 0.8 (0/3) | 189.4 | -6.3 ± 1.0 (0/3) | -2.8 ± 2.0 (1/3) | 0.762 (+0.000 (3)) | 7.0 (+0.008 (3)) | 0.094 (+0.001 (3)) | 318 (-2.9 ± 12.8 (1/3)) | 0 | 1737 | runs_panel |
| RS58 | thr100 | pcacom17 | markglm_l10 | 0,2,4 | 233.6 | -6.0 ± 0.4 (0/3) | +26.9 ± 1.0 (3/3) | -37.1 ± 1.1 (0/3) | -44.9 ± 0.5 (0/3) | 159.9 | -9.5 ± 1.2 (0/3) | -6.9 ± 2.4 (0/3) | 0.788 (+0.001 (3)) | 7.3 (+0.010 (3)) | 0.102 (+0.001 (3)) | 475 (+17.7 ± 10.2 (2/3)) | 0 | 57 | runs_panel |
| RS58 | thr100 | pcacom17 | probe_l10 | 0,2,4 | 265.8 | -4.9 ± 0.7 (0/3) | +15.3 ± 0.8 (3/3) | -4.9 ± 0.7 (0/3) | -12.7 ± 0.7 (0/3) | 184.7 | -5.7 ± 1.9 (0/3) | -3.9 ± 1.1 (0/3) | 0.762 (-0.003 (3)) | 7.1 (+0.044 (3)) | 0.093 (+0.000 (3)) | 312 (-8.8 ± 5.1 (0/3)) | 0 | 483 | runs_panel |
| RS58 | thr100 | pcamono19 | flow_l10 | 0,2,4 | 262.1 | -16.4 ± 1.2 (0/3) | – | -8.6 ± 1.2 (0/3) | -16.4 ± 1.2 (0/3) | 184.0 | -16.1 ± 5.8 (0/3) | -5.8 ± 4.5 (1/3) | 0.768 (+0.007 (3)) | 7.1 (+0.070 (3)) | 0.093 (-0.000 (3)) | 345 (+23.6 ± 10.6 (3/3)) | 0 | 1229 | runs_panel |
| RS58 | thr100 | pcamono19 | markglm_l10 | 0,2,4 | 225.2 | -14.4 ± 1.6 (0/3) | +18.6 ± 1.3 (3/3) | -45.5 ± 2.0 (0/3) | -53.2 ± 1.3 (0/3) | 154.7 | -18.8 ± 0.1 (0/3) | -9.1 ± 4.6 (1/3) | 0.789 (+0.002 (3)) | 7.4 (+0.149 (3)) | 0.112 (+0.011 (3)) | 486 (+29.5 ± 7.8 (3/3)) | 0 | 46 | runs_panel |
| RS58 | thr100 | pcamono19 | probe_l10 | 0,2,4 | 267.8 | -2.9 ± 1.4 (0/3) | +17.4 ± 0.4 (3/3) | -2.9 ± 1.4 (0/3) | -10.6 ± 1.2 (0/3) | 187.6 | -2.8 ± 2.2 (1/3) | -1.1 ± 0.8 (0/3) | 0.765 (+0.000 (3)) | 7.0 (+0.036 (3)) | 0.095 (+0.002 (3)) | 324 (+2.9 ± 2.9 (1/3)) | 0 | 489 | runs_panel |
| RS58 | thr100 | pcawidth19 | flow_l10 | 0,2,4 | 278.3 | -0.2 ± 0.8 (1/3) | – | +7.6 ± 0.0 (3/3) | -0.2 ± 0.8 (1/3) | 192.9 | -1.5 ± 1.7 (1/3) | -0.2 ± 1.8 (2/3) | 0.764 (+0.003 (3)) | 7.1 (+0.084 (3)) | 0.095 (+0.002 (3)) | 330 (+8.8 ± 5.1 (2/3)) | 0 | 1668 | runs_panel |
| RS58 | thr100 | pcawidth19 | markglm_l10 | 0,2,4 | 235.1 | -4.5 ± 0.8 (0/3) | +28.4 ± 0.9 (3/3) | -35.7 ± 1.4 (0/3) | -43.4 ± 1.1 (0/3) | 165.2 | -8.4 ± 1.4 (0/3) | +1.9 ± 1.3 (2/3) | 0.790 (+0.003 (3)) | 7.4 (+0.122 (3)) | 0.103 (+0.003 (3)) | 475 (+17.7 ± 10.2 (2/3)) | 0 | 48 | runs_panel |
| RS58 | thr100 | pcawidth19 | probe_l10 | 0,2,4 | 266.1 | -4.7 ± 1.7 (0/3) | +15.6 ± 1.6 (3/3) | -4.7 ± 1.7 (0/3) | -12.4 ± 0.9 (0/3) | 186.6 | -5.5 ± 2.6 (0/3) | -0.3 ± 1.1 (1/3) | 0.765 (+0.000 (3)) | 7.1 (+0.084 (3)) | 0.099 (+0.006 (3)) | 330 (+8.8 ± 0.0 (3/3)) | 0 | 487 | runs_panel_std |
| RS58 | thr100 | pcawidthmono22 | flow_l10 | 0,2,4 | 261.0 | -17.5 ± 0.7 (0/3) | – | -9.7 ± 0.9 (0/3) | -17.5 ± 0.7 (0/3) | 181.6 | -19.4 ± 4.8 (0/3) | -7.2 ± 3.8 (1/3) | 0.769 (+0.007 (3)) | 7.2 (+0.129 (3)) | 0.099 (+0.006 (3)) | 354 (+32.4 ± 7.8 (3/3)) | 0 | 1465 | runs_panel |
| RS58 | thr100 | pcawidthmono22 | markglm_l10 | 0,2,4 | 224.4 | -15.2 ± 0.5 (0/3) | +17.7 ± 0.9 (3/3) | -46.4 ± 1.2 (0/3) | -54.1 ± 0.6 (0/3) | 154.0 | -22.2 ± 2.1 (0/3) | -7.7 ± 2.6 (0/3) | 0.792 (+0.005 (3)) | 7.5 (+0.212 (3)) | 0.116 (+0.015 (3)) | 522 (+64.9 ± 20.6 (3/3)) | 0 | 56 | runs_panel |
| RS58 | thr100 | pcawidthmono22 | probe_l10 | 0,2,4 | 263.4 | -7.3 ± 1.3 (0/3) | +12.9 ± 1.9 (3/3) | -7.3 ± 1.3 (0/3) | -15.1 ± 0.6 (0/3) | 181.6 | -9.7 ± 2.2 (0/3) | -6.3 ± 3.4 (0/3) | 0.769 (+0.004 (3)) | 7.1 (+0.083 (3)) | 0.096 (+0.003 (3)) | 338 (+16.2 ± 3.9 (3/3)) | 0 | 483 | runs_panel_std |
| SFA03 | thr100 | ampcom1 | markglm_l10 | 0,2,4 | 88.4 | -16.6 ± 1.0 (0/3) | -8.3 ± 2.4 (0/3) | -26.2 ± 1.5 (0/3) | -24.7 ± 1.3 (0/3) | 47.4 | -23.7 ± 1.4 (0/3) | -5.7 ± 2.3 (0/3) | 0.881 (+0.002 (3)) | 12.3 (+1.401 (3)) | 0.171 (+0.029 (3)) | 2567 (+29.3 ± 64.3 (2/3)) | 0 | 96 | runs_panel |
| SFA03 | thr100 | ampcom1 | probe_l10 | 0,2,4 | 104.0 | -10.6 ± 1.7 (0/3) | -3.6 ± 0.9 (0/3) | -10.6 ± 1.7 (0/3) | -9.1 ± 2.1 (0/3) | 52.7 | -20.5 ± 5.3 (0/3) | -4.1 ± 3.1 (1/3) | 0.843 (-0.024 (3)) | 11.3 (+0.768 (3)) | 0.164 (+0.011 (3)) | 1954 (-275.4 ± 46.0 (0/3)) | 0 | 847 | runs_panel_std |
| SFA03 | thr100 | ampmono3 | markglm_l10 | 0,2,4 | 86.9 | -18.1 ± 0.4 (0/3) | -9.9 ± 1.0 (0/3) | -27.7 ± 2.3 (0/3) | -26.3 ± 2.4 (0/3) | 46.7 | -24.5 ± 1.0 (0/3) | -6.1 ± 0.5 (0/3) | 0.888 (+0.010 (3)) | 12.5 (+1.551 (3)) | 0.186 (+0.044 (3)) | 2690 (+152.4 ± 21.1 (3/3)) | 0 | 101 | runs_panel |
| SFA03 | thr100 | ampmono3 | probe_l10 | 0,2,4 | 105.6 | -9.0 ± 2.4 (0/3) | -2.1 ± 0.3 (0/3) | -9.0 ± 2.4 (0/3) | -7.6 ± 2.8 (0/3) | 54.3 | -16.4 ± 5.2 (0/3) | -3.6 ± 3.2 (1/3) | 0.851 (-0.016 (3)) | 11.2 (+0.688 (3)) | 0.171 (+0.018 (3)) | 2033 (-196.3 ± 37.4 (0/3)) | 0 | 752 | runs_panel_std |
| SFA03 | thr100 | ampwidth3 | markglm_l10 | 0,2,4 | 94.8 | -10.3 ± 1.7 (0/3) | -2.0 ± 0.5 (0/3) | -19.9 ± 3.6 (0/3) | -18.4 ± 3.8 (0/3) | 52.8 | -14.1 ± 3.4 (0/3) | -2.9 ± 1.9 (0/3) | 0.888 (+0.009 (3)) | 11.5 (+0.618 (3)) | 0.162 (+0.020 (3)) | 2619 (+82.0 ± 45.5 (2/3)) | 0 | 121 | runs_panel |
| SFA03 | thr100 | ampwidth3 | probe_l10 | 0,2,4 | 109.6 | -5.0 ± 2.4 (0/3) | +2.0 ± 1.0 (3/3) | -5.0 ± 2.4 (0/3) | -3.5 ± 2.9 (0/3) | 57.5 | -9.1 ± 5.7 (0/3) | -2.7 ± 3.3 (2/3) | 0.852 (-0.015 (3)) | 11.0 (+0.429 (3)) | 0.171 (+0.018 (3)) | 2004 (-225.6 ± 77.5 (0/3)) | 0 | 817 | runs_panel |
| SFA03 | thr100 | ampwidthmono6 | markglm_l10 | 0,2,4 | 87.4 | -17.6 ± 0.5 (0/3) | -9.3 ± 1.4 (0/3) | -27.2 ± 2.6 (0/3) | -25.7 ± 2.6 (0/3) | 48.8 | -22.2 ± 0.3 (0/3) | -4.1 ± 0.5 (0/3) | 0.888 (+0.010 (3)) | 12.2 (+1.252 (3)) | 0.179 (+0.037 (3)) | 2716 (+178.7 ± 20.5 (3/3)) | 0 | 122 | runs_panel |
| SFA03 | thr100 | ampwidthmono6 | probe_l10 | 0,2,4 | 106.7 | -7.9 ± 1.8 (0/3) | -0.9 ± 0.8 (1/3) | -7.9 ± 1.8 (0/3) | -6.5 ± 2.2 (0/3) | 56.7 | -10.6 ± 4.4 (0/3) | -3.0 ± 3.1 (1/3) | 0.856 (-0.011 (3)) | 11.1 (+0.526 (3)) | 0.167 (+0.014 (3)) | 2098 (-131.9 ± 39.6 (0/3)) | 0 | 842 | runs_panel_std |
| SFA03 | thr100 | pcacom17 | flow_l10 | 0,2,4 | 108.5 | -4.6 ± 1.0 (0/3) | – | -6.1 ± 0.4 (0/3) | -4.6 ± 1.0 (0/3) | 58.9 | -4.8 ± 2.3 (0/3) | -5.9 ± 4.6 (0/3) | 0.870 (-0.001 (3)) | 10.3 (-0.042 (3)) | 0.140 (-0.006 (3)) | 2344 (+102.6 ± 106.6 (2/3)) | 0 | 1857 | runs_panel |
| SFA03 | thr100 | pcacom17 | markglm_l10 | 0,2,4 | 99.9 | -5.1 ± 1.2 (0/3) | +3.2 ± 2.6 (2/3) | -14.7 ± 1.5 (0/3) | -13.2 ± 1.3 (0/3) | 54.0 | -6.2 ± 2.2 (0/3) | -3.4 ± 1.3 (0/3) | 0.881 (+0.002 (3)) | 11.0 (+0.102 (3)) | 0.144 (+0.002 (3)) | 2581 (+44.0 ± 13.4 (3/3)) | 0 | 62 | runs_panel |
| SFA03 | thr100 | pcacom17 | probe_l10 | 0,2,4 | 109.9 | -4.7 ± 1.1 (0/3) | +2.2 ± 3.0 (1/3) | -4.7 ± 1.1 (0/3) | -3.3 ± 0.7 (0/3) | 58.7 | -6.8 ± 0.8 (0/3) | -1.7 ± 0.7 (0/3) | 0.868 (+0.001 (3)) | 10.4 (-0.131 (3)) | 0.147 (-0.006 (3)) | 2215 (-14.7 ± 35.6 (1/3)) | 0 | 653 | runs_panel |
| SFA03 | thr100 | pcamono19 | flow_l10 | 0,2,4 | 109.5 | -3.6 ± 1.2 (0/3) | – | -5.1 ± 0.6 (0/3) | -3.6 ± 1.2 (0/3) | 59.7 | -4.2 ± 2.3 (1/3) | -5.1 ± 3.2 (0/3) | 0.868 (-0.003 (3)) | 10.5 (+0.095 (3)) | 0.146 (-0.000 (3)) | 2230 (-11.7 ± 71.1 (1/3)) | 0 | 1911 | runs_panel |
| SFA03 | thr100 | pcamono19 | markglm_l10 | 0,2,4 | 98.0 | -7.1 ± 0.6 (0/3) | +1.2 ± 0.8 (2/3) | -16.6 ± 2.5 (0/3) | -15.2 ± 2.6 (0/3) | 54.6 | -9.7 ± 1.8 (0/3) | -1.7 ± 0.8 (0/3) | 0.884 (+0.006 (3)) | 11.3 (+0.395 (3)) | 0.158 (+0.016 (3)) | 2561 (+23.4 ± 42.6 (2/3)) | 0 | 65 | runs_panel |
| SFA03 | thr100 | pcamono19 | probe_l10 | 0,2,4 | 111.7 | -2.9 ± 0.3 (0/3) | +4.1 ± 2.3 (3/3) | -2.9 ± 0.3 (0/3) | -1.4 ± 0.8 (0/3) | 61.8 | -3.3 ± 0.9 (0/3) | +1.0 ± 1.2 (2/3) | 0.868 (+0.001 (3)) | 10.6 (+0.026 (3)) | 0.149 (-0.004 (3)) | 2244 (+14.7 ± 33.0 (2/3)) | 0 | 722 | runs_panel_std |
| SFA03 | thr100 | pcawidth19 | flow_l10 | 0,2,4 | 112.5 | -0.6 ± 1.5 (2/3) | – | -2.1 ± 1.0 (0/3) | -0.6 ± 1.5 (2/3) | 60.5 | +0.6 ± 1.8 (2/3) | -5.8 ± 4.5 (0/3) | 0.866 (-0.004 (3)) | 10.5 (+0.187 (3)) | 0.155 (+0.009 (3)) | 2203 (-38.1 ± 68.9 (1/3)) | 0 | 2399 | runs_panel |
| SFA03 | thr100 | pcawidth19 | markglm_l10 | 0,2,4 | 101.2 | -3.8 ± 0.8 (0/3) | +4.5 ± 2.2 (3/3) | -13.4 ± 1.7 (0/3) | -11.9 ± 1.5 (0/3) | 57.1 | -4.4 ± 0.6 (0/3) | -0.2 ± 1.5 (1/3) | 0.886 (+0.007 (3)) | 10.9 (+0.009 (3)) | 0.149 (+0.007 (3)) | 2608 (+70.3 ± 40.3 (2/3)) | 0 | 92 | runs_panel |
| SFA03 | thr100 | pcawidth19 | probe_l10 | 0,2,4 | 111.2 | -3.4 ± 0.2 (0/3) | +3.6 ± 2.4 (2/3) | -3.4 ± 0.2 (0/3) | -1.9 ± 0.7 (0/3) | 61.3 | -3.5 ± 0.6 (0/3) | +0.5 ± 1.0 (2/3) | 0.866 (-0.000 (3)) | 10.7 (+0.201 (3)) | 0.160 (+0.007 (3)) | 2240 (+10.3 ± 26.4 (1/3)) | 0 | 674 | runs_panel_std |
| SFA03 | thr100 | pcawidthmono22 | flow_l10 | 0,2,4 | 106.9 | -6.2 ± 1.0 (0/3) | – | -7.7 ± 0.4 (0/3) | -6.2 ± 1.0 (0/3) | 58.2 | -5.3 ± 1.4 (0/3) | -6.7 ± 3.4 (0/3) | 0.872 (+0.002 (3)) | 10.6 (+0.256 (3)) | 0.159 (+0.013 (3)) | 2303 (+61.5 ± 41.5 (2/3)) | 0 | 1909 | runs_panel |
| SFA03 | thr100 | pcawidthmono22 | markglm_l10 | 0,2,4 | 97.0 | -8.1 ± 0.6 (0/3) | +0.2 ± 2.0 (2/3) | -17.6 ± 1.8 (0/3) | -16.2 ± 1.7 (0/3) | 54.2 | -10.7 ± 1.3 (0/3) | -1.7 ± 1.2 (1/3) | 0.884 (+0.005 (3)) | 11.4 (+0.474 (3)) | 0.161 (+0.019 (3)) | 2622 (+85.0 ± 20.5 (3/3)) | 0 | 67 | runs_panel |
| SFA03 | thr100 | pcawidthmono22 | probe_l10 | 0,2,4 | 110.3 | -4.3 ± 0.5 (0/3) | +2.7 ± 2.5 (2/3) | -4.3 ± 0.5 (0/3) | -2.9 ± 1.1 (0/3) | 60.1 | -5.5 ± 0.3 (0/3) | -0.4 ± 0.3 (1/3) | 0.868 (+0.002 (3)) | 10.6 (+0.063 (3)) | 0.156 (+0.003 (3)) | 2288 (+58.6 ± 2.9 (3/3)) | 0 | 822 | runs_panel_std |
| j16 | thr100 | amppca16 | markglm_l10 | 0,2,4 | 84.0 | +0.4 ± 0.9 (1/3) | +6.7 ± 1.4 (3/3) | +0.4 ± 10.8 (1/3) | – | 75.5 | -0.5 ± 1.1 (1/3) | +0.7 ± 1.6 (1/3) | 0.929 (+0.003 (3)) | 13.2 (-0.169 (3)) | 0.313 (-0.002 (3)) | 9255 (-11.7 ± 33.1 (1/3)) | 0 | 104 | runs_panel |
| j16 | thr100 | ampwidth3 | markglm_l10 | 0,2,4 | 80.2 | -3.5 ± 0.6 (0/3) | +2.8 ± 1.1 (3/3) | -3.4 ± 10.6 (1/3) | – | 73.9 | -4.1 ± 0.5 (0/3) | +2.1 ± 3.1 (2/3) | 0.929 (+0.002 (3)) | 14.5 (+1.061 (3)) | 0.326 (+0.011 (3)) | 9346 (+79.2 ± 30.9 (3/3)) | 0 | 73 | runs_panel |
| j16 | thr100 | bychan12 | markglm_l10 | 0,2,4 | 83.8 | +0.2 ± 0.5 (2/3) | +6.5 ± 1.7 (3/3) | +0.3 ± 9.5 (1/3) | – | 76.3 | +1.5 ± 0.9 (3/3) | -0.2 ± 0.3 (1/3) | 0.931 (+0.005 (3)) | 13.4 (+0.031 (3)) | 0.312 (-0.003 (3)) | 9357 (+91.0 ± 41.1 (3/3)) | 0 | 98 | runs_panel |
| j16 | thr100 | pcadnwidth19 | markglm_l10 | 0,2,4 | 82.7 | -0.9 ± 4.2 (1/3) | +5.3 ± 3.5 (3/3) | -0.9 ± 14.2 (1/3) | – | 75.3 | -3.0 ± 4.1 (1/3) | +4.0 ± 7.0 (1/3) | 0.940 (+0.013 (3)) | 13.2 (-0.179 (3)) | 0.314 (-0.001 (3)) | 9310 (+44.0 ± 57.3 (1/3)) | 0 | 86 | runs_panel |
| j16 | thr100 | pcawide32 | markglm_l10 | 0,2,4 | 81.3 | -2.3 ± 3.1 (1/3) | +3.9 ± 2.4 (3/3) | -2.3 ± 13.1 (1/3) | – | 72.9 | -6.4 ± 3.0 (0/3) | +3.2 ± 6.2 (1/3) | 0.935 (+0.009 (3)) | 14.5 (+1.036 (3)) | 0.332 (+0.017 (3)) | 9284 (+17.6 ± 85.5 (1/3)) | 0 | 120 | runs_panel |
| j16 | thr100 | pcawidth19 | markglm_l10 | 0,2,4 | 80.0 | -3.7 ± 1.0 (0/3) | +2.6 ± 0.5 (3/3) | -3.6 ± 10.9 (1/3) | – | 72.4 | -5.4 ± 1.6 (0/3) | +0.1 ± 1.8 (1/3) | 0.929 (+0.002 (3)) | 13.7 (+0.289 (3)) | 0.318 (+0.003 (3)) | 9275 (+8.8 ± 15.2 (2/3)) | 0 | 85 | runs_panel |
| j16 | thr100 | ptp4 | markglm_l10 | 0,2,4 | 82.6 | -1.1 ± 2.5 (1/3) | +5.2 ± 1.7 (3/3) | -1.0 ± 12.5 (1/3) | – | 77.0 | +1.3 ± 2.4 (1/3) | +1.8 ± 4.2 (2/3) | 0.941 (+0.015 (3)) | 13.2 (-0.211 (3)) | 0.298 (-0.016 (3)) | 9633 (+366.8 ± 119.4 (3/3)) | 0 | 65 | runs_panel |
| j16 | thr100 | ptplag8 | markglm_l10 | 0,2,4 | 72.5 | -11.1 ± 2.2 (0/3) | -4.8 ± 1.2 (0/3) | -11.1 ± 12.1 (1/3) | – | 66.2 | -15.1 ± 2.1 (0/3) | -1.1 ± 5.1 (1/3) | 0.942 (+0.015 (3)) | 15.9 (+2.453 (3)) | 0.338 (+0.023 (3)) | 9437 (+170.2 ± 98.7 (2/3)) | 0 | 71 | runs_panel |
| j16 | thr60 | amppca16 | markglm_l10 | 0,2,4 | 238.5 | -1.1 ± 2.6 (1/3) | +41.0 ± 4.8 (3/3) | -16.8 ± 13.2 (1/3) | – | 189.9 | -2.0 ± 3.0 (1/3) | -1.5 ± 1.1 (1/3) | 0.846 (+0.001 (3)) | 8.3 (+0.065 (3)) | 0.216 (+0.004 (3)) | 3691 (+23.5 ± 15.5 (2/3)) | 0 | 126 | runs_panel |
| j16 | thr60 | ampwidth3 | markglm_l10 | 0,2,4 | 209.9 | -29.7 ± 2.8 (0/3) | +12.4 ± 2.4 (3/3) | -45.4 ± 12.4 (0/3) | – | 173.0 | -26.8 ± 1.4 (0/3) | -6.9 ± 1.5 (0/3) | 0.870 (+0.025 (3)) | 8.6 (+0.425 (3)) | 0.230 (+0.019 (3)) | 5276 (+1608.0 ± 59.3 (3/3)) | 0 | 92 | runs_panel |
| j16 | thr60 | bychan12 | markglm_l10 | 0,2,4 | 246.7 | +7.1 ± 2.7 (3/3) | +49.2 ± 5.7 (3/3) | -8.6 ± 13.2 (1/3) | – | 200.6 | +12.2 ± 4.0 (3/3) | +4.3 ± 1.8 (3/3) | 0.848 (+0.002 (3)) | 7.9 (-0.320 (3)) | 0.191 (-0.021 (3)) | 3636 (-32.3 ± 61.3 (1/3)) | 0 | 122 | runs_panel |
| j16 | thr60 | pcadnwidth19 | markglm_l10 | 0,2,4 | 225.6 | -14.0 ± 3.3 (0/3) | +28.1 ± 4.8 (3/3) | -29.7 ± 13.9 (0/3) | – | 180.7 | -16.9 ± 2.1 (0/3) | -2.0 ± 4.9 (1/3) | 0.858 (+0.013 (3)) | 8.6 (+0.337 (3)) | 0.222 (+0.010 (3)) | 4263 (+595.7 ± 105.7 (3/3)) | 0 | 157 | runs_panel |
| j16 | thr60 | pcawide32 | markglm_l10 | 0,2,4 | 228.2 | -11.4 ± 4.7 (0/3) | +30.7 ± 3.0 (3/3) | -27.1 ± 14.5 (0/3) | – | 175.9 | -22.4 ± 5.7 (0/3) | -5.9 ± 4.7 (1/3) | 0.849 (+0.004 (3)) | 8.8 (+0.599 (3)) | 0.237 (+0.025 (3)) | 4137 (+469.5 ± 189.2 (3/3)) | 0 | 179 | runs_panel |
| j16 | thr60 | pcawidth19 | markglm_l10 | 0,2,4 | 226.6 | -13.1 ± 4.2 (0/3) | +29.1 ± 5.6 (3/3) | -28.7 ± 14.8 (1/3) | – | 182.4 | -14.3 ± 3.2 (0/3) | -1.8 ± 5.0 (1/3) | 0.859 (+0.014 (3)) | 8.4 (+0.161 (3)) | 0.221 (+0.010 (3)) | 4340 (+671.9 ± 190.3 (3/3)) | 0 | 116 | runs_panel |
| j16 | thr60 | ptp4 | markglm_l10 | 0,2,4 | 223.9 | -15.8 ± 2.1 (0/3) | +26.3 ± 3.6 (3/3) | -31.4 ± 12.4 (0/3) | – | 183.8 | -11.4 ± 1.3 (0/3) | -2.7 ± 3.0 (1/3) | 0.854 (+0.009 (3)) | 8.7 (+0.476 (3)) | 0.222 (+0.010 (3)) | 4601 (+933.1 ± 172.1 (3/3)) | 0 | 87 | runs_panel |
| j16 | thr60 | ptplag8 | markglm_l10 | 0,2,4 | 191.6 | -48.1 ± 5.0 (0/3) | -6.0 ± 1.6 (0/3) | -63.8 ± 13.9 (0/3) | – | 150.1 | -58.1 ± 5.0 (0/3) | -17.8 ± 5.5 (0/3) | 0.861 (+0.016 (3)) | 10.0 (+1.762 (3)) | 0.259 (+0.047 (3)) | 5346 (+1678.4 ± 260.0 (3/3)) | 0 | 90 | runs_panel |

# Tier 2 results (2026-12-05)

thr100 unless noted, folds 0/2/4. Fold-paired Δ info vs the same model on pca16, mean ± SE (folds better). Runs: `pilot/runs_panel_std/`, `pilot/runs_k128/`.

## probe_l10

| arm (dims) | RS58 Δ vs pca16 | RS58 Δ vs amp | SFA03 Δ vs pca16 | SFA03 Δ vs amp | note |
|---|---|---|---|---|---|
| per-contact temporal PCs, `bychan` (62 / 64) | **+8.9 ± 1.4 (3/3)** | +29.2 ± 2.4 | **+7.7 ± 2.3 (3/3)** | +14.7 ± 0.8 | RS58: Local running +9.1, HPD −18 cm², MAP error −0.17 cm. SFA03: HPD −703 cm², coverage −0.037 |
| amp + pca16, `amppca16` (47 / 48) | +5.8 ± 1.2 (3/3) | +26.1 ± 2.1 | −0.6 ± 0.5 (1/3) | +6.4 ± 2.1 | SFA03: possibly capacity-limited, unresolved |
| pca32, `pcawide32` | +1.3 ± 1.1 (2/3) | +21.6 ± 1.1 | −1.4 ± 0.7 (1/3) | +5.6 ± 2.8 | |
| peak-to-peak, `ptp` (31 / 32) | −18.4 ± 1.6 | +1.9 ± 0.6 (3/3) | −3.7 ± 2.6 | +3.2 ± 2.1 (2/3) | |
| 9-contact peak-window shape, no location, `peakninemono12` | −7.7 ± 1.1 | +12.6 ± 1.2 | – | – | |
| thr60 amp + width, `ampwidth3` | −74.1 ± 7.3 | **+9.1 ± 3.8 (3/3)** | – | – | coverage +0.041 |

## markglm_l10 (Δ vs markglm pca16)

| arm | RS58 | SFA03 |
|---|---|---|
| bychan | −26.1 | −4.9 |
| amppca16 | −4.6 | −3.2 |
| pcawide32 | +2.0 ± 1.8 | +1.1 ± 1.0 |
| ptp | −28.5 | −7.6 |

The mark GLM loses with every added dimension, unlike the probe mixture.

## Capacity control

RS58 thr100 pca16 probe_l10 at K = 128 vs K = 64: +8.7 / +9.7 / +11.5 = **+9.9 ± 0.8 (3/3)**. Fit times: ~890 s per fold at K = 128, vs ~760 s for bychan at K = 64 on the EM-cost snapshot.

bychan at K = 64 vs pca16 at K = 128: +3.0 / −2.6 / −3.5 (mean −1.0).

So bychan's RS58 gain is the same size as the gain from doubling components on pca16. Whether it is a feature effect or a capacity effect is unresolved. Resolving it needs bychan at K = 128, and the SFA03 pair at K = 128.

## Physical plausibility, tier 2

All tier-2 arms are linear in the clip, so their noise is propagated exactly from cov_st (`summaries/tier2_noise.txt`, median per column):

| column | RS58 | SFA03 | j16 |
|---|---|---|---|
| bychan noise SD (µV per PC) | 22 | 33 | 20 |
| bychan data SD (µV per PC) | 27 | 40 | 45 |
| ptp noise SD (µV per contact) | 13.2 | 12.8 | 13.8 |
| amp noise SD (µV), for reference | 10.6 | 11.1 | 9.7 |
| ptp–amp noise correlation | −0.06 | −0.11 | −0.68 |

- The per-contact PCs are plain PCA, not noise-whitened. Their top directions align with smooth (low-frequency) noise, so their noise exceeds the channel noise.
- On the probes most contacts' PCs are mostly noise: data SD is 1.2× noise.
- The model's floor Σ_k ≥ N is the measured µV noise in each column, so the smoothing is physically sensible for every tier-2 arm.

## Conclusions so far

- **Probes, 100 µV.**
  - Plain per-contact temporal PCs over all contacts (dense, no locality) are the only features that beat pca16: +8 to +9 nats/s on both probes. RS58 has better Local running and sharper posteriors; SFA03 has slightly lower coverage.
  - The gain equals the K = 64 → 128 gain on pca16, so it is not yet attributable to the features.
  - amp + pca16 helps on RS58 only.
  - Location and width add nothing beyond pca16.
  - Width adds to amplitudes at both thresholds: RS58 +7.3 at 100 µV, +9.1 at 60 µV.
- **Tetrodes (j16, mark GLM).** Per-contact temporal PCs are the only gain at 60 µV (+7.1); everything else ties or loses.
- **Biophysical sense.** Per-contact temporal PCs keep each contact's own waveform time course, i.e. propagation and shape differences across the probe. The model sees them under exact µV noise. Location summaries (monopole, centre of mass) compress the same amplitudes through non-physical fits (grid floor, quantization) with SNR-dependent noise, and lose information. The consistent pattern is that richer linear waveform descriptions with exact noise help, and nonlinear summaries with averaged noise hurt.
