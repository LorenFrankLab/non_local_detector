# SpikeInterface source review for clusterless decoding

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## SpikeInterface source review for clusterless decoding

**1. Version.** I cloned the default branch shallowly to `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_spikeinterface/repo`. It is at commit `716eaccc8c6b77eb7a6eb59898edd0c7899f072a`, dated 2026-12-05. `pyproject.toml` says 0.107.0, which is unreleased; the last release notes are for 0.106.0 (13 Nov 2026). I compared against the 0.99.1 code by fetching that tag shallowly. Nothing from the clone was executed.

The most relevant changes since 0.99.1, all checked against the 0.99.1 code:
- **Detection.**
  - `matched_filtering` detection is new.
  - `locally_exclusive` now compares neighbouring peaks by amplitude divided by threshold, i.e. in noise units (#4341, 0.104). In 0.99.1 it compared raw voltage.
- **Noise levels (0.102, #3359).** `get_noise_levels` now takes the MAD of each 500 ms chunk and averages over chunks. 0.99.1 took one MAD over 20×10,000 pooled samples. The default seed also changed from `seed=0` to `None`, so noise levels are not reproducible unless you pass a seed.
- **New preprocessing.** Artifact and saturation detection with silencing (0.104–0.106). A fallback in local referencing that uses the nearest channels when the ring of reference channels has too few (0.104). Optional regularisation of the whitening covariance (0.101).
- **Unchanged.** Localization formulas and defaults are the same as in 0.99.1.

**2. Problems 1–9 mapped to code.** Paths are relative to `src/spikeinterface/`.

| # | Function (file:line) | What the code computes | Key defaults | Needs |
|---|---|---|---|---|
| 1 | `CommonReferenceRecording` (preprocessing/common_reference.py:16) | Subtracts, at each sample, the median or mean of: all channels in a group (`global`), named channels (`single`), or a ring of channels at 30–55 µm (`local`, falling back to the 5 nearest beyond the inner radius) | `operator="median"`, `local_radius=(30,55)`, `min_local_neighbors=5`, `groups` | raw traces |
| 2 | `detect_bad_channels` (preprocessing/detect_bad_channels.py:193): `neighborhood_r2` (:370), IBL `coherence+psd` (:428) | r2: correlation of each channel with the median of its neighbours within 30 µm, median over chunks, bad if R²<0.9. IBL: dot product with the all-channel median divided by its energy, minus an 11-channel median-filtered trend; dead if < −0.5, noisy if > 1 or if power above 0.8×Nyquist exceeds 0.02 µV²/Hz | 100 chunks × 0.3 s; `std`/`mad`: flags any channel above 5× the median deviation | raw traces |
| 2 | `InterpolateBadChannelsRecording` (preprocessing/interpolate_bad_channels.py:13) | Replaces bad channels with a weighted sum of good ones, weights exp(−(d/σ)^p), normalised, weights below 0.005 dropped | σ = most common vertical pitch, p=1.3 | channel ids |
| 3 | `get_noise_levels` (core/recording_tools.py:506) | Per-chunk MAD/0.6745, averaged over chunks; one value per channel for the whole recording, cached on it | 20 random chunks × 500 ms per segment, `seed=None` | raw traces |
| 3 | `detect_artifact_periods_by_envelope` (preprocessing/detect_artifacts.py:468), `detect_saturation_periods` (:268), `DetectAndRemoveArtifactsRecording` (:691) | Envelope: rectify, Gaussian low-pass at 20 Hz, then flag samples where the median over channels of (env−median)/(5·MAD) exceeds 1. Saturation: more than 20% of channels above a µV level or a derivative level. Flagged periods are filled with zeros, noise or a cosine taper | `detect_threshold=5`, `mode="zeros"` | raw traces |
| 4 | `ByChannelPeakDetector` (sortingcomponents/peak_detection/by_channel.py:19), `LocallyExclusivePeakDetector` (locally_exclusive.py:33) | Threshold = `detect_threshold`×MAD noise. By-channel keeps a sample only if it is the strict extremum within ±1 ms on that channel. Locally exclusive also suppresses smaller noise-unit peaks within 50 µm and ±1 ms. This drops 1–2-sample double detections and also true collisions inside 1 ms | 5 MAD, 1 ms, 50 µm | raw traces |
| 4 | `MatchedFilteringPeakDetector` (matched_filtering.py:20) | Convolves each channel with a unit-norm prototype waveform, then projects through spatial kernels exp(−√(d²+z²)/2.5) for z in 0–120 µm (5 values). Threshold = 5×MAD of the filtered output (5 random chunks); same exclusion rule | prototype from `get_prototype_and_waveforms_from_recording` (sortingcomponents/tools.py:163) | raw traces |
| 4 | `IterativePeakDetector` (iterative.py:18) | Detect, extract, denoise, subtract the waveforms from the traces, detect again | 2 iterations; you supply the denoiser node | raw traces |
| 4 | `NotchFilterRecording` (preprocessing/filter.py:379) | scipy `iirnotch` at a single frequency (no harmonic comb) | `freq=3000`, `q=30` | raw traces |
| 5 | `LocalizeMonopolarTriangulation` (peak_localization/monopolar.py:16), `solve_monopolar_triangulation` (postprocessing/localization_tools.py:365) | Fits ptp/max to α/r with α solved in closed form; objective is MSE − log1p(10z)/1e4, minimised by L-BFGS-B with bounds z∈[1, 1500] µm. Optional radial monotonicity of ptp | radius 75 µm, `max_distance_um=150` | peaks + waveforms |
| 5 | `LocalizeGridConvolution` (grid.py:12), `LocalizeCenterOfMass` (center_of_mass.py:8) | Grid: average of 5 µm grid positions weighted by the top 5% positive dot products with exponential spatial templates; z is a weighted mean of the z-grid values. Centre of mass: ptp-weighted mean of contact positions | grid radius 40 µm, margin 50 µm | peaks + waveforms |
| 6 | `extract_peaks_svd` (waveforms/peak_svd.py:16) | Fits a TruncatedSVD (no centring) on 5000 sign-flipped peak-channel waveforms, then applies that one temporal basis to every channel within 120 µm | 5 components, −0.5/+1.5 ms | peaks |
| 6 | `compute_whitening_matrix` (preprocessing/whiten.py:154) | Spatial-only ZCA whitening, U·diag(1/√(S+ε))·Uᵀ, from random chunks that include spikes. `local` mode inverts each channel's 100 µm block. Optional sklearn covariance estimator | 20×500 ms | raw traces |
| 7 | `isosplit` (clustering/isosplit_isocut.py:239), merge test (:548) | k-means with 200 starts, then merges a pair if the projection on Σ̄⁻¹(μ₂−μ₁) is unimodal (isotonic dip score < 2) | `min_cluster_size=10` | features |
| 7 | `merge_peak_labels_from_templates` (clustering/merging_tools.py:520) | Merges templates when 1 − ‖T₁−T₂‖₁/(‖T₁‖₁+‖T₂‖₁) > 0.8, with lags | 3 shifts | templates |
| 7 | `compute_amplitude_cutoffs` / `amplitude_cutoff` (metrics/quality/misc_metrics.py:921/1624), `_noise_cutoff` (:1828) | See section 6 below | 100 bins, smoothing σ=3 bins | sorted units |
| 8 | `estimate_motion` (motion/motion_estimation.py:14), `correct_motion_on_peaks` (motion_interpolation.py:52), `MotionAwareTemporalPCAProjection` (waveforms/temporal_pca.py:258) | `dredge_ap` (default) works from a time × depth histogram of peaks weighted by log(1+amplitude). Can run on unsorted peaks; every method except `dredge_lfp` needs peaks + locations. Correction can be applied to peaks or to SVD features without interpolating traces | windows 400/300 µm, which suits Neuropixels; a single 26–32-contact shank probably needs `rigid=True` | peaks + locations |
| 8 | `compute_drift_metrics` (:1161), `compute_sd_ratio` (:1331) | Drift: median location per 60 s minus the overall median (ptp/std/MAD). SD ratio: std(diff(amplitudes))/√2 (robust to slow drift), after removing spikes within 4 ms of the previous one (bursts), divided by channel noise SD corrected for the template's own variance | ≥100 spikes per interval | units |
| 9 | `generate_hybrid_recording` (generation/hybrid_tools.py:315), `InjectTemplatesRecording` (core/generate.py:1797), `InjectDriftingTemplatesRecording` (generation/drift_tools.py:333), `relocate_templates` (:223), `estimate_templates_from_recording` (:26) | See section 7 below | `amplitude_std=0.05` | recording + templates (+ spike train) |

**3. Problem 2 (copied contacts).** There is no detector for bridged or duplicated channels. A search for "bridg", "short" and "duplicat" near "channel" finds nothing. Both detectors compare a channel with a median of other channels, never one channel with another:
- `neighborhood_r2` is the closest. It would flag a contact whose signal does not match its claimed neighbours, but it cannot identify the pair. Its R² threshold of 0.9 is tuned for LFP; I expect it to give false positives in the spike band (inference).
- The IBL method compares each channel with the median of all channels, so a copied pair looks normal to it.

Our pairwise residual-correlation check is ahead of anything upstream. If you want to keep mark dimensionality fixed, `InterpolateBadChannelsRecording` can replace one contact of each pair instead of dropping it.

**4. Problem 3 (thresholds in noise units).**
- `abs_threshold = detect_threshold × noise_level[channel]` (default 5).
- The noise level is a MAD: the median of |x − median| divided by 0.6745, computed in each of 20 random 500 ms chunks per segment and then averaged. It comes out as one global value per channel; across segments everything is pooled.
- It is cached on the recording, and `detect_peaks` computes it once unless you pass `noise_levels`.
- Matched filtering uses the MAD of its filtered output over 5 chunks.
- Nothing adapts the estimate over time. The closest thing is the per-channel envelope from `detect_artifact_periods_by_envelope(return_envelope=True)`: rectified, low-passed at 20 Hz, spikes included.
- In practice you would get time-varying thresholds by frame-slicing the recording and passing `noise_levels` per slice (inference).

**5. Problem 5 (localization).**
- **Formulas.** Monopolar fits a point source by minimising the MSE of normalised ptp minus a tiny log(z) reward. The z floor is a 1 µm bound, so it would show the same pile-up at the floor that we saw. It is continuous, so there is no grid quantization. It is unweighted least squares, with no noise model scaled to spike size and no uncertainty output.
- Grid convolution is a weighted average over a fixed grid of positions and z values. Small, flat spikes should be pulled toward the grid centre (inference).
- **No newer option.** No method, and no option added since 0.99.1, avoids our failure modes. Nothing gives a localization uncertainty. What we found is consistent with these designs; I would not adopt any of them.

**6. Problem 7 (amplitude variation and cluster count).**
- **Amplitude cutoff.** It is non-parametric. It smooths the amplitude histogram and takes the last bin whose density is at least the lowest-amplitude bin's density. It counts all mass above that bin as the mirror image of the missing left tail, capped at 0.5. It therefore assumes a symmetric, unimodal distribution truncated only on the left. A right-skewed (bursty) unit would inflate the estimate (inference). It is not a truncation model we can borrow.
- **Noise cutoff.** `_noise_cutoff` avoids the symmetry assumption by comparing low-quantile bin counts with high-quantile ones.
- **Clustering.** The SVD features are not amplitude-normalised. Isosplit merges any pair whose discriminant projection is unimodal, so a skewed but unimodal unit stays one cluster: the number of clusters comes from the unimodality test, not from a likelihood.
- **Template merging.** The L1 similarity is amplitude-sensitive. A copy at half amplitude scores 1 − 0.5/1.5 = 0.67, below the 0.8 threshold, so it is not merged (my arithmetic from the formula).
- **Matching.** Template matching handles bursts with a per-spike scalar: a N(1, `amplitude_variance`) prior in `wobble` (matching/wobble.py), amplitude bounds [0.6, ∞) in `circus-omp`.

**7. Problem 9 (injecting known spikes).**
- **What exists.** `generate_hybrid_recording` adds `Templates` to a real recording at the spike times of a `sorting` you supply. It takes a per-spike `amplitude_factor` (default noise sd 0.05), optional sub-sample jitter, and drift via `Motion`. The template channel count must equal the recording's channel count. It stores the true unit locations.
- **What we would need (inference).**
  1. Templates: our GMM component mean clips (or SpyKING CIRCUS 2 run without template matching, via `estimate_templates_from_recording`).
  2. Spike trains from known place fields along the real trajectory, plus scripted replay sequences.
  3. Burst-like attenuation through `amplitude_factor`.
  4. Rerun our extraction on the result and score decoding against the injected content.
- **Limits.** Waveform shapes are fixed. Injected spikes add to the real firing rate and can create collisions.

**8. Ranked shortlist.** Effort categories are extraction change, analysis only, or model change.

1. **Hybrid ground truth** (`generate_hybrid_recording` with our own spike trains). Benefit: the first ground truth for decoding, near-threshold behaviour and overlaps. Effort: analysis only. Risk: fixed templates understate waveform variability.
2. **Per-shank median reference** (`common_reference(reference="global", operator="median", groups=shanks)`) on the single-electrode-referenced recording. Benefit: removes the shared reference term behind problem 1. Effort: extraction change, trivial. Risk: large units spanning many contacts lose some amplitude, and copied contacts get double weight in the median. This is standard practice rather than anything new upstream.
3. **Matched filtering on locally whitened data, threshold in noise units.** This is the recipe used by SpikeInterface's LUPIN sorter (sorters/internal/lupin.py:215–279). Benefit: fewer pure noise crossings at equal spike yield (problem 4) and robustness to noise changes (problem 3). Effort: extraction change. Risk: the prototype is biased toward the dominant waveform shape, the spatial kernels assume Neuropixels-like decay, and the threshold is no longer a simple µV cut, which complicates treating detection as truncation.
4. **Envelope/saturation artifact periods plus silencing**, for the first two minutes and transients. Effort: extraction change. Risk: it only catches events spread across the shank, and silenced periods must be marked as missing bins in decoding.
5. **Time-resolved noise levels and drift-robust spread.** Per-slice MAD passed as `noise_levels`, and `sd_ratio`'s std(diff)/√2 estimator. Effort: extraction change. Risk: MAD is contaminated by spikes at high firing rates.
6. **Isosplit's unimodality test as a criterion for grouping our 2–3 Gaussians per unit or choosing K.** Effort: model change, test in analysis first. Risk: the dip score depends on sample size, and merging components that share a rate map could lose information.

**Already better handled by us:** spike-free noise covariance (SpikeInterface whitens with covariance from chunks that include spikes), whole-clip PCs (SpikeInterface uses per-channel temporal SVD, which is what we found only matches), copied-contact detection, and localization (no better option upstream).

Read in code versus inferred: every formula and default above was read from the code. Expected behaviours on skewed units, small spikes and our probes are marked as inference.

One unchecked oddity: `generate_hybrid_recording` still passes `peak_sign` and `peak_mode` to `compute_monopolar_triangulation` (hybrid_tools.py, templates branch). The function still accepts these arguments, but I did not check what it does with them.
