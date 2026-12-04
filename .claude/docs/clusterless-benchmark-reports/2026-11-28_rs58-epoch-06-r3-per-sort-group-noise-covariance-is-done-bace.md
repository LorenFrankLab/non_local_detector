# rs58-epoch-06-r3-per-sort-group-noise-covariance-is-done-bace

Agent report recovered from the session transcript (agent `abacef81e0ff1aef4`). 1 message(s), 2026-11-28 04:01 to 2026-11-28 04:01 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-28 04:01 UTC)**

## RS58 epoch 06_r3: per-sort-group noise covariance is done, and all 11 streams pass the alignment check

The file is at **`/cumulus/edeno/lowocc/rs58/noise/rs58_ep6_noise.npz`** on breeze. It holds `noise_cov_{i}` with shape (n_ch, n_ch) and `n_samples_{i}` for i=0..10, plus `sort_groups`. Order is the cache's stream order i and mark-column order. Next to it are `rs58_ep6_noise_report.json` (all per-stream numbers, including the offset scans), `rs58_noise_cov.py` (the script; seed 0+sg) and `rs58_noise_cov.log`. Nothing was written anywhere else. I removed my small probe scripts from the same directory.

### 1. What the marks are
- **Parameter set:** `features_param_name = "amplitude_probe"`, with params `{'amplitude': {'peak_sign': 'neg', 'estimate_peak_time': False}}` and extraction `{ms_before: 0.5, ms_after: 0.5, max_spikes_per_unit: None, sparse: False}`.
- **Function:** Spyglass `_get_peak_amplitude` in `spyglass/utils/waveforms.py` returns `waveforms[:, n_time // 2]`. With fs ≈ 29959 Hz, that index is exactly the detected spike sample, taken on all channels (not sparse).
- **Recording:** the v1 `SpikeSortingRecording` with preproc `franklab_tetrode_hippocampus`: 600–6000 Hz bandpass, float64 µV with gain 1 and offset 0.
- **Reference:** a single reference electrode, not a common average (65 for sg0–3, 160 for sg4–7, 321 for sg8–11).
- **Detection:** sorter `clusterless_thresholder` / `default_clusterless`: negative peaks, threshold 100 µV, `locally_exclusive`, 100 µm radius.

So a single-sample channel covariance is the right noise model.

### 2. Method
- **Environment:** `/cumulus/edeno/clusterless_high_d/.venv`, the only venv on breeze with both spyglass and clusterless_high_d.
- **Reading traces:** I opened each analysis NWB read-only and read `ProcessedElectricalSeries` with h5py. I checked those values against `se.read_nwb_recording(...).get_traces` and they match.
- **Avoided `get_recording`:** I did not call `SpikeSortingRecording.get_recording`, because it would rebuild the file if it were missing. All 11 files exist.
- **Checks that passed:** the sort-group chain matched `rs58_geometry.json` recording_ids. Recording channel ids equal the geometry channel_ids, and the channel count equals `marks_i.shape[1]`.
- **Sampling:** 400 random 1500-sample (50 ms) windows per stream, within the npz `time` span and the sorting's artifact-free intervals. The artifact gaps total only about 0.33 s.
  - I dropped samples within ±3 ms of any detected spike on that stream. I used the full detected list before the coincident-spike filter, a slight superset of `times_i`.
  - From what remained I drew 50,000 samples at random and used `np.cov`. Sample means are ≤ 0.07 µV.
  - This uses short windows rather than 50k isolated samples because random reads on /stelmo cost about 0.13 s each.

### 3. Alignment check (500 random kept spikes per stream)
Every spike time matched a recording timestamp exactly (mismatch 0.0 s). At offset 0 the traces equal the marks in every stream: there is no sign flip and no sample offset. Neighbouring offsets are clearly worse.

| i | sg | corr @0 | median ratio @0 | max \|diff\| @0 (µV) | corr @−1 | corr @+1 |
|---|---|---|---|---|---|---|
| 0 | 0 | 1.0000000000 | 1.00000000 | 1.5e-05 | 0.947 | 0.953 |
| 1 | 1 | 1.0000000000 | 1.00000000 | 1.5e-05 | 0.953 | 0.968 |
| 2 | 2 | 1.0000000000 | 1.00000000 | 2.9e-05 | 0.950 | 0.958 |
| 3 | 3 | 1.0000000000 | 1.00000000 | 1.1e-05 | 0.944 | 0.955 |
| 4 | 4 | 1.0000000000 | 1.00000000 | 7.6e-06 | 0.961 | 0.961 |
| 5 | 5 | 1.0000000000 | 1.00000000 | 3.0e-05 | 0.947 | 0.951 |
| 6 | 6 | 1.0000000000 | 1.00000000 | 1.5e-05 | 0.956 | 0.962 |
| 7 | 8 | 1.0000000000 | 1.00000000 | 2.5e-05 | 0.946 | 0.947 |
| 8 | 9 | 1.0000000000 | 1.00000000 | 1.4e-05 | 0.943 | 0.949 |
| 9 | 10 | 1.0000000000 | 1.00000000 | 2.0e-05 | 0.984 | 0.986 |
| 10 | 11 | 1.0000000000 | 1.00000000 | 1.5e-05 | 0.978 | 0.975 |

The remaining differences of about 1e-5 µV come from the marks being stored as float32.

### 4. Per-stream noise covariance
Units are µV and µV².

| i | sg | n_ch (=marks cols) | n_samples | median noise std | min / max std | eig min | eig max | cond | mean off-diag r | median \|mark\| (all entries) | median peak \|mark\| | fraction of window samples kept |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 31 | 50000 | 11.79 | 10.48 / 15.43 | 15.15 | 2676 | 177 | 0.581 | 12.91 | 122.6 | 0.87 |
| 1 | 1 | 31 | 50000 | 11.48 | 10.45 / 15.26 | 14.15 | 2616 | 185 | 0.598 | 10.20 | 151.1 | 0.76 |
| 2 | 2 | 30 | 50000 | 11.63 | 8.95 / 16.82 | 16.05 | 2277 | 142 | 0.495 | 11.20 | 115.0 | 0.69 |
| 3 | 3 | 32 | 50000 | 11.63 | 10.58 / 17.35 | 14.62 | 2707 | 185 | 0.543 | 10.88 | 123.8 | 0.88 |
| 4 | 4 | 26 | 50000 | 11.23 | 9.84 / 15.80 | 15.23 | 2039 | 134 | 0.576 | 10.14 | 136.0 | 0.63 |
| 5 | 5 | 30 | 50000 | 11.08 | 9.10 / 16.50 | 4.03 | 2144 | 532 | 0.487 | 10.74 | 126.0 | 0.45 |
| 6 | 6 | 28 | 50000 | 11.63 | 9.94 / 23.98 | 14.04 | 2527 | 180 | 0.524 | 12.16 | 112.7 | 0.85 |
| 7 | 8 | 32 | 50000 | 9.89 | 8.27 / 16.24 | 1.93 | 1690 | 874 | 0.512 | 8.19 | 129.2 | 0.37 |
| 8 | 9 | 32 | 50000 | 10.88 | 8.63 / 16.54 | 14.03 | 1782 | 127 | 0.470 | 9.31 | 113.3 | 0.91 |
| 9 | 10 | 31 | 50000 | 8.84 | 6.47 / 16.85 | 1.90 | 1512 | 795 | 0.532 | 7.75 | 382.2 | 0.69 |
| 10 | 11 | 32 | 50000 | 9.72 | 8.00 / 14.62 | 12.96 | 1661 | 128 | 0.536 | 8.06 | 197.7 | 0.38 |

### Things to know before using it
- **Strong shared noise:** the mean off-diagonal noise correlation is about 0.5–0.6, and the top eigenvalue is about 1500–2700 against a diagonal of about 130. Whitening will mostly remove this shared component.
- **No covariance is singular**, which fits the single-electrode reference. Condition numbers are 127–874, and I did not regularize anything.
- **Three streams have one small eigenvalue (1.9–4):**
  - The cause is one channel pair with noise correlation 0.96–0.98 and equal stds: sg5 channels 171/175 (104 µm apart), sg8 channels 280/281 (40 µm), sg10 channels 342/346 (160 µm).
  - Their difference direction gets amplified by up to about 1/sqrt(1.9) ≈ 0.7 per µV under ZCA, versus about 0.09 for typical directions.
  - For the two pairs 104–160 µm apart, correlation that high suggests electrically bridged or shorted contacts. That is a guess; I have not verified it.
  - If whitened marks look odd on those streams, try a small ridge or dropping one channel of each pair.
- **High-rate streams are sampled from quieter time:** on sg8, sg11 and sg5, the ±3 ms exclusion removes 55–63% of samples (kept fractions 0.37–0.45), so their noise estimate leans toward quieter periods.
- **sg10:** the median peak |mark| is 382 µV, about 3× the other streams. I did not look into why.
