# rs58-06-r3-re-extraction-phase-1-is-done-5ae7

Agent report recovered from the session transcript (agent `a5ae720d01d169975`). 1 message(s), 2026-12-02 05:15 to 2026-12-02 05:15 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 05:15 UTC)**

## RS58 06_r3 re-extraction (phase 1) is done

Everything is in `/cumulus/edeno/lowocc/extract2/rs58/` on breeze (18 GB). Nothing was written to Spyglass, nothing in `rs58/`, `waveforms/` or `pr271/` was modified (checked by mtime afterwards), and nothing was committed. The tmux sessions `extract2` (extraction) and `extract2_feat` (features and smoke tests) have finished and are closed. `README.md` covers provenance, the detection rule, files and shapes, fold handling, per-shank and per-feature tables, harness usage and caveats.

**Detection matches Spyglass exactly.**
- **Raw 100 µV detections:** on all 11 shanks they equal Spyglass's unique spike samples, 100% exact (±0 samples) in both directions.
  - Our count of (sample, channel) peaks equals Spyglass's row count on every shank.
  - So the 1,654 duplicate rows come entirely from Spyglass keeping one row per channel peak.
- **Filtered 100 µV set:** with the position window and the coincident filter run on 100 µV only (`rs58_ep6_thr100_indep.npz`), times and marks are bit-equal to `rs58_ep6.npz` once its duplicate rows are dropped.
- **How detection was done:** numba is not in the venv, so I re-implemented SpikeInterface 0.99.1's local-minimum peak rule in NumPy. Settings match the DB: radius 100 µm, ±2 samples, artifact gaps zeroed the same way.

**The paired 100 µV set is 2.3% smaller than Spyglass's.**
- The coincident filter runs on the 60 µV set, and the 100 µV set is the survivors above 100 µV, so it is an exact subset of the 60 µV set.
- At 60 µV, crossings on other shanks complete more coincidence clusters. That removes 23,473 spikes (1.8–5.2% per shank) that Spyglass's 100-µV-only filter keeps.
- Every one of those is in our raw 100 µV detections, and every spike in our 100 µV set is in Spyglass's cache.
- The filter removes 2.72% of 60 µV spikes. Shifting each shank's spike train by a random 1–100 s gives 0.24%, so about 90% of removals are genuine multi-shank events, not chance.

**Per shank** (n100 = paired set; Spyglass matched = share of the cache's spikes found in our 100 µV set; median = peak amplitude):

| i | sg | n100 | n60 | Hz 100/60 | Spyglass matched | median µV 100/60 |
|---|---|---|---|---|---|---|
| 0 | 0 | 26,442 | 176,410 | 22/146 | 0.972 | 123/76 |
| 1 | 1 | 61,989 | 150,793 | 51/125 | 0.978 | 151/81 |
| 2 | 2 | 70,916 | 286,800 | 59/237 | 0.976 | 115/77 |
| 3 | 3 | 25,096 | 225,933 | 21/187 | 0.957 | 124/71 |
| 4 | 4 | 96,610 | 281,607 | 80/233 | 0.975 | 136/81 |
| 5 | 5 | 182,555 | 541,111 | 151/447 | 0.981 | 126/82 |
| 6 | 6 | 36,076 | 449,679 | 30/371 | 0.948 | 112/71 |
| 7 | 8 | 214,460 | 455,748 | 177/376 | 0.982 | 129/96 |
| 8 | 9 | 21,656 | 191,360 | 18/158 | 0.962 | 113/72 |
| 9 | 10 | 72,182 | 224,310 | 60/185 | 0.976 | 383/81 |
| 10 | 11 | 201,568 | 383,844 | 166/317 | 0.981 | 198/105 |

- Totals: 3.37 M spikes at 60 µV and 1.01 M at 100 µV. The share of 100 µV spikes found in our 100 µV set is 1.0000 on every shank.
- sg10's 100 µV amplitudes are bimodal (about 43k spikes at 300–500 µV). The old cache shows the same, so it comes from the data.

**What was built**
- **Caches:** `rs58_ep6_thr60.npz` (534 MB) and `rs58_ep6_thr100.npz` (169 MB).
  - Same keys and position/time grid as the old cache.
  - Extra keys per stream: `peak_amp`, `peak_channel`, `n_rows`, `raw_index`, plus `is100` (60 µV cache) or `idx_in_thr60` (100 µV cache).
  - `rs58_ep6_thr100_indep.npz` is the Spyglass-identical 100 µV set.
- **Clips:** `clips_thr{60,100}_s{i}_sg{sg}.npy`, shape (n, 28, C), float16 µV, memory-mappable; 5.0 GB and 1.7 GB.
  - `raw/` (7.4 GB) has every detection, clips, a 3 ms peak-contact trace and a bank of 20,000 noise windows per shank.
- **Noise:** `rs58_ep6_noise60.npz` has the channel covariance and the 28-sample space-time covariance, from samples ≥2 ms from any 60 µV detection.
  - `rs58_ep6_noise100mask.npz` is the same estimate masked by our 100 µV detections, kept as a diagnostic.
- **Feature sets:** `feats/thr{T}_{snr,pca,width,loc,amploc}_f{0-4}.npz`. Anything fitted uses only that fold's training spikes.

| set | dims per shank (C = 26–32) | what it is |
|---|---|---|
| amp | C | the cache marks; no file |
| snr8 | C+8 | existing SNR-direction builder re-run on the new clips and noise (16 stored, use 8) |
| pca8 / pca16 | 8 / 16 | noise-whitened PCA of the full clips |
| width | C+3 | trough-to-peak, half-width, repolarization slope on the peak contact |
| loc | 3 | monopole depth, distance, log amplitude |
| amploc | C+3 | amplitudes plus the 3 localization values |
| clip | 28C = 728–896 | documented only |

- Width and localization noise comes from adding real noise windows to training spikes.
- Localization reproduces the old `rs58_ep6_loc.npz` exactly on matched spikes.
- Sanity numbers at 100 µV: median amplitude SNR 11–36; snr8 direction SNRs 5–22; pca16 holds 53–82% of the whitened signal variance (34–67% at 60 µV).
- Trough-to-peak is very noisy (SD 160–390 µs). Half-width (SD 8–50 µs) and slope are well determined.
- At 60 µV, depth noise is 20–117 µm, against 3–34 µm at 100 µV.

**Run times:** extraction 10.5 min (10 single-core processes, under 2.2 GB each), assembly 4 min, per-spike width/localization 10 min, features 19 min at 100 µV and 44 min at 60 µV (8 cores each).

**Decisions I made**
- **Paired 100 µV set as the primary one:** this follows your spec. The Spyglass-identical set is provided alongside it.
- **Noise injection for width and loc:** these features are nonlinear, so a linear noise propagation doesn't apply.
- **Width from a separate 3 ms trace:** the 28-sample clips (±0.47 ms) are too short to reach the post-trough peak.
- **No lateral x in loc:** the shanks are single-column, so x cannot be estimated.
- **16 SNR and PCA directions stored, truncated by the loader:** one file serves both 8 and 16.

**Other issues**
- **Noise estimate changed:** with the 60 µV mask, channel SD is 2–6% lower than the old estimate. Channel covariance differs by 6–20% and space-time by 8–27%, with some directions at about half the old variance.
  - Our own 100 µV-masked estimate is within 1–6% of the old one, so the change is the mask, not the method.
  - The existing snr results used the old noise. Keep the new caches with the new noise.
- **Two harness hazards** (not fixed, flagged in the README):
  - Don't reuse `pr271/wfprobe/refcache`; its keys don't include the cache path.
  - `WHITEN_MARKS` still reads the old noise file.

**For phase 2**
- **Harness:** `wf_probe4.py` is a copy of `wf_probe3.py` (original untouched) with loader-only additions:
  - `RS58_CACHE=<cache npz>`
  - `RS58_NOISE=…/rs58_ep6_noise60.npz`
  - `WF_FEAT_DIR=…/feats` with `WF_ARM=file:thr{T}_{name}[:k]`, e.g. `file:thr60_snr:8`, `file:thr100_pca:16`, `file:thr60_loc`
  - Set a new `REFERENCE_CACHE_DIR`.
  - Amplitude-only runs need no `WF_ARM`; use `noise_covariances=measured`.
  - Full clips would need one more loader branch, and at 728–896 dims they are likely impractical for a full-covariance probe:64.
- **Smoke tests** (CPU, streams 0+1+2, fold 0, probe K=8 with 3 EM iterations): all exited cleanly, logs in `smoke/`.
  - 100 µV: snr8, amplitude-only, loc and pca16 arms.
  - 60 µV: snr8, 614k spikes, fit 139 s, predict 13 s, 8 GB RAM.
- **Estimated GPU cost:** the reference was probe:64 with amplitudes + snr8 on 1.03 M spikes: about 1,040–1,230 s per fold on an A100, 1.2 GB GPU peak.
  - 100 µV should cost about the same.
  - 60 µV, if time scales with spikes: about 3,400–4,000 s (probe) or about 4,400 s (flow) per fold, roughly 4 GB GPU.
  - The full grid (2 thresholds × 6 sets × 5 folds) is about 80 A100-hours.
