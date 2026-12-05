# Sorted-unit reference for the clusterless benchmark: Phase A (read-only inventory and quality)

2026-12-05. All Spyglass access was read-only. Each script imports `extract/spyglass_io.py` first; that module makes insert, delete, drop and update1 raise and blocks analysis-file regeneration. Tables were read through `dj.VirtualModule`, which never creates tables. Merge-table counts came from part-table restrictions; no plain merge-master restriction was used. No configuration file was opened. CPU work ran on zephyr at `nice 19 ionice -c3 taskset 0-3` (breeze load was 16, zephyr 4–18). The only writes are in this directory. No GPU was used.

## Bottom line

- **Sorted units exist for all three sessions and cover our epochs.** None of the hippocampal/CA1 sort groups is manually curated: every label comes from automatic metric thresholds. The only manual curations in the DB are on PFC groups (j16 groups 28–31, `accept` labels; SFA03 groups 16–23, "Manual FigURL curation"). RS58 also has a `ca1` label set whose provenance I could not establish (see below).
- **Best-supported session: RS58 06_r3.** It has an epoch-specific v1 MountainSort4 sort on all 11 of our shanks, and 327 units pass the default rule (nn_noise_overlap ≤ 0.1) with ≥ 100 spikes in the epoch (203 of them also pass the strict rule). Spike times sit exactly on our detection sample. K=64 and K=128 fits exist at both thresholds (folds 0, 2, 4).
- **SFA03** is usable for replication, but its passing units cluster on sg0–7 (sg8–15 have 2–7 each). **j16** is usable but thin: 69 units with ≥ 100 spikes on 13 tetrodes, none on sg21/22, and the fixed-target score has little power on tetrodes.
- **Your four prior observations against the sorted reference.**
  - Hash (60–100 µV): only about a quarter of these detections belong to a default-pass sorted unit on the same or an adjacent channel. That is 26% on RS58, 24% on SFA03 and 28% on j16, against chance of 4%, 1.3% and 1.5%. On the probes, another 45–51% fall on high-rate, low-SNR MountainSort "noise" clusters.
  - Large detections: above 150 µV, 92% (RS58), 79% (SFA03) and 94% (j16) belong to a default-pass unit.
  - The K=128 component spread and the skewed mark clusters are Phase B questions; Phase A only built the labels for them.

## 1. What exists, per session

| | RS58 06_r3 | SFA03 08_r4 CA1 | j16 02_r1 |
|---|---|---|---|
| pipeline | v1 | v1 | v0 (one v1 MS4 sort exists for sg0 only, uncurated) |
| sorter / params | mountainsort4 / `franklab_probe_ctx_30KHz_115rad` | mountainsort4 / `franklab_probe_ctx_30KHz` | mountainsort4 / `franklab_tetrode_hippocampus_30KHz` |
| recording / preproc / team | interval `06_r3` (one sort per run epoch: 02_r1 … 12_r6, 72 sortings) / `franklab_tetrode_hippocampus` / mcoulter section | `run epoch concat` (4 runs concatenated) / `default` / ManyFlexProbes | sort interval `runs_noPrePostTrialTimes raw data valid times` (all 7 runs) / `franklab_tetrode_hippocampus` / ac_em_xs; per-epoch re-sorts `…_02_r1_ac` etc. with `…_min_seg` preproc also exist |
| sort groups | all 12 shanks sorted for 06_r3; our 11 covered | all 24 shanks; our 14 covered | 23 groups; our 15 covered, of which sg21 and sg22 have **no units** after curation |
| sorted time vs our epoch | 1210 of 1211 s | 3436 of 3436 s | 1419 of 1462 s (sort interval starts 44 s after our window; our cache has no detections there either) |
| curation chain | c0 initial ("testing sort"); c1 strict auto rule; c4 default auto rule; c2/c5 add a `ca1` label; c3 a second initial curation. No merges anywhere. | c0 initial; c1 default auto rule. CA1 shanks have populated FigURL selections but no resulting manual curation row. | c0 initial; c1 "auto curated" (101 `noise,reject` units removed, the rest unlabelled). No `mua`/`accept` labels on this interval. |
| label rules (checked against stored metrics) | c4: nn_noise_overlap > 0.1 → noise,reject (100% agreement, all shanks). c1: nno > 0.03 or isi_violation > 0.0025 (or peak_offset > 2) → noise,reject (100% agreement) | c1: nno > 0.1 (100% agreement). In 13 of 14 shanks exactly 32 units are labelled; this checks out against the metric and is not a corruption. | rule not recorded in `AutomaticCuration` for this interval |
| units (all / default-pass) in our groups | 688 / 347 | 696 / 252 | 128 / 128 (rejects absent) |
| pass units with ≥ 100 spikes in our epoch | 327 (strict-pass 203; `ca1` and pass 192), on every shank (14–45 per shank) | 199 (sg0–7: 11–37 per shank; sg8–15: 2–7) | 69 (1–10 per tetrode) |
| where stored | `CurationV1` analysis NWB `units` table: spike_times, curation_label, merge_groups, snr, isi_violation, nn_isolation, nn_noise_overlap, num_spikes, peak_channel. MetricCuration analysis files exist but I did not open them. | same | `CuratedSpikeSorting` analysis NWB `units` (spike_times, label, metrics, obs_intervals) and `CuratedSpikeSorting.Unit` (label, snr, isi_violation, nn_isolation, nn_noise_overlap, firing_rate, num_spikes, peak_channel) |
| waveforms | Not checked in the DB. Our own caches already hold clips for every detected spike, so matched spikes have waveforms. | same | same |

**Provenance of RS58's `ca1` labels.** They appear only in curations c2 and c5, which have empty descriptions. There is no `FigURLCurationSelection` row for these sortings, and c2 lists itself as its own parent (`parent_curation_id = 2`), so it was probably inserted outside `insert_curation`'s normal path. `ca1` is not among Spyglass's standard labels. 344 units carry it, 135 of which fail the default rule. Treat it as an unknown annotation, perhaps a manual region tag, and ask the person who made it.

**Sort-group mapping.** Our stream i corresponds to sort group `sort_groups[i]` in each cache, and the unit peak channels are recording channel ids, which are all present in `resolved.json` (asserted).

**Local j16 cache.** `/cumulus/edeno/state-space-playground/cache/sessions/j1620210710_02_r1_sortedHPC1.pkl` (and a copy at `/cumulus/edeno/nld-review-2026-11-20/inputs/j16_02_r1_sortedHPC1.pkl`) holds 182 units flattened across the CA1 tetrodes, without sort-group labels.
- **No duplication:** no unit contains a pair of identical spike times, and 134 ISIs fall below 0.5 ms out of 870k spikes.
- **Matches the DB:** it is the v0 curation-1 sort of the session-wide interval. Of the 116 DB units in our 15 groups with ≥ 1 spike in the window, 114 have identical spike counts in the cache and 2 differ by one spike at the window edge. The cache drops the 12 units with no spikes in the window.
- **Limitation:** for per-shank work, use the DB loader (as `match.py` does), not this pickle.

## 2. Quality

Rates and ISIs are computed inside our epoch window from the reference curation's spike times. "Pass" means nn_noise_overlap ≤ 0.1 (the default rule); for j16 it means every curated unit.

| | RS58 all | RS58 pass | RS58 strict | SFA03 all | SFA03 pass | j16 (all = pass) |
|---|---|---|---|---|---|---|
| units | 688 | 347 | 222 | 696 | 252 | 128 |
| rate, median [q10, q90] Hz | 21.0 [0.4, 53] | 1.6 [0.2, 20] | 0.8 [0.1, 5.2] | 24.6 [0.05, 51] | 0.26 [0.01, 9.0] | 0.10 [0.00, 14.5] |
| ISI < 1.5 ms, median (q90) | 1.03% (8.4%) | 0.02% (0.60%) | 0.00% (0.11%) | 1.68% (4.6%) | 0.00% (0.21%) | 0.00% (0.24%) |
| units with ISI < 1.5 ms > 1% | 50% | 5% | 0% | 59% | 1% | 2% |
| nn_isolation / nn_noise_overlap / SNR, medians | 0.975 / 0.091 / 4.7 | 0.976 / 0.006 / 8.4 | 0.982 / 0.003 / 9.9 | 0.979 / 0.396 / 3.9 | 0.972 / 0.001 / 13.1 | 0.978 / 0.002 / 16.0 |

- On the probes, MountainSort assigns nearly every threshold crossing to some cluster: 19.4M sorted spikes on RS58, about 1,460 Hz per shank. The noise-labelled units are low-SNR (median 3.9 RS58, 3.6 SFA03), high-rate (median 36 / 30 Hz) multi-unit/hash clusters summing to about 14–15 kHz per session. Almost every unit with SNR ≥ 8 passes the default rule (183 of 187 on RS58, 201 of 202 on SFA03).
- Among RS58 pass units with ≥ 100 spikes, 41 of 327 have ISI < 1.5 ms above 0.5% (max 13.6%). Use the strict tier, or an ISI cut, where purity matters.
- Many SFA03 pass units barely fire in 08_r4 (median 0.26 Hz). The sort spans four concatenated runs, and 08_r4 is the last, so drift or units active in other runs are plausible; I did not test which.

## 3. Labelling our detections

**Matching rule (labelling only; nothing merged or dropped).** A detected spike on stream g is labelled with the nearest sorted spike, within ±w, from any unit of the same sort group whose peak channel passes a channel rule:
- *any*: any channel of the group;
- *adj*: the same channel, or a contact within 1.5 × the shank's median nearest-neighbour spacing. That radius is 39 µm, i.e. the same or the next contact, given the 26 µm pitch. Probes only.
- *same*: the same channel.

Only detections inside the sorting's artifact-removed valid times count; for the groups with units this is 100% of our cache rows. Chance is the same rule with the sorted times shifted by ±20 and ±30 ms (mean of four), computed for all units and for pass units separately.

**Timing.** Matched offsets have median 0 samples and 5–95% within ±1 sample (±33 µs) in every session. MountainSort spike times are therefore on our detection sample, and the window choice matters little.

Fraction of our detections labelled with **any unit / a pass unit** (chance in brackets: all units / pass units). Rule *adj* for probes, *same* for j16, w = ±0.3 ms.

| | RS58 thr100 | RS58 thr60 | SFA03 thr100 | SFA03 thr60 | j16 thr100 | j16 thr60 |
|---|---|---|---|---|---|---|
| detections | 1,009,550 | 3,367,595 | 1,042,253 | 4,936,616 | 370,197 | 1,049,660 |
| labelled, any unit / pass unit | 94.5 / 77.5% (14.0 / 7.0) | 78.5 / 41.7% (13.2 / 4.8) | 93.8 / 54.1% (10.2 / 1.9) | 79.6 / 30.7% (10.2 / 1.4) | 79.1% (2.2) | 45.9% (1.7) |
| by peak amplitude, pass unit: 60–100 µV | – | 26.4% (3.9) | – | 24.4% (1.3) | – | 27.8% (1.5) |
| 100–150 µV | 68.9% (6.7) | 68.9% | 43.1% (1.7) | 43.1% | 62.1% (1.9) | 62.1% |
| > 150 µV | 91.9% (7.4) | 91.9% | 78.6% (2.5) | 78.6% | 93.9% (2.5) | 93.9% |
| same-channel rule (any / pass) | 74.0 / 60.2% (5.8 / 3.4) | 63.1 / 32.8% | 85.4 / 47.7% | 70.5 / 27.2% | = above | = above |
| time only (any / pass) | 99.6 / 75.9% (66.7 / 10.8) | 95.5 / 43.1% (64.7 / 9.6) | 99.8 / 55.0% (54.6 / 3.3) | 96.1 / 32.4% (54.5 / 2.9) | 83.7% (4.1) | 51.2% (4.1) |

**Window sensitivity.** Pass-unit fractions under *adj* on RS58 thr60, for w = 0.1 / 0.2 / 0.3 / 0.5 / 1.0 ms:
- labelled with a pass unit: 39.4 / 40.8 / 41.7 / 42.6 / 44.2%;
- same-channel rule: flat (32.2 → 34.4%);
- thr100: 75.6 → 78.7%.

The growth past 0.3 ms is roughly what the chance rate adds. The probes' time-only rule is uninformative because chance is 55–67%; use *adj*.

**Reverse direction.** Share of pass-unit sorted spikes with one of our detections within ±0.3 ms (any channel of the group):

| session | thr60 | thr100 |
|---|---|---|
| RS58 | 60% | 32% |
| SFA03 | 70% | 29% |
| j16 | 78% | 46% |

Whatever the cause, a sorted decoder sees spikes our clusterless decoder never gets. The likely cause is that MountainSort detects below 60 µV; our coincident-spike filter and locally-exclusive peak rule may also contribute. Not verified.

**Per-group anomalies** (in `summary.txt`):
- RS58 sg6: 96% of its 100 µV detections are labelled, but only 13% with a pass unit. Its large events fall in noise-labelled clusters.
- SFA03 sg4, sg5, sg8 and sg15: 4–21% of 100 µV detections labelled with a pass unit. sg15 is the mains-pickup shank.
- j16 sg4 and sg20: 23% and 15% at thr100, on few detections. j16 sg18: 29% at thr100 against 41% at thr60.
- j16 sg7 and sg3: only 15% and 45% of their pass-unit spikes have a 60 µV detection.

I have not explained these; they should be checked before trusting per-shank results there.

**Labels written (labelling only; every row kept).** `labels_<session>_thr{60,100}.npz`, per stream i:
- `unit_i` (int32, cache row order): index into that group's units, −1 = no match, −2 = outside sorted valid time;
- `offset_s_i`;
- `unit_id_i`, `unit_peak_channel_i`, `unit_default_pass_i`.

The rule is *adj* for probes and *same* for tetrodes, w = ±0.3 ms.

## 4. Proposal for Phase B (not started)

**Scope.** Run RS58 06_r3 in full. Repeat B1 (structure) on SFA03 sg0–7 only (CPU, no new fits) to check the conclusions replicate. Leave j16 out of B2: the FT score has little power on tetrodes, and only one j16 K=128 fit exists (thr60 f0).

Labels: tier the units as *strict-pass* (single units), *default-pass*, *noise-labelled MountainSort cluster*, and *unmatched*. Keep the `ca1` annotation as a side column until its meaning is known.

### B1. Mark structure with units as labels (CPU only, existing fits)

**Inputs.** The existing K=64 and K=128 `probe_l10` pca16 fits on RS58 (thr60 and thr100, folds 0/2/4: 12 pkls), with `_spikes.npz`.

**Per unit:**
- soft responsibilities of its held-out spikes, recomputed from the pkl rather than taken from the hard `top_component`;
- effective number of components exp(H) at K=64 and K=128;
- per-component purity: the largest single-unit share of the component's soft count, plus the noise-cluster and unmatched shares;
- in the whitened 16-PC space: skewness along the unit's own amplitude axis, and whether one Gaussian fits it, via Mahalanobis² against χ²₁₆ quantiles and a 1 vs 2–3 component BIC on the unit's own spikes.

**Near threshold (60–100 µV):**
- the share belonging to pass units (the small-amplitude tail), to noise clusters, and unmatched;
- whether each part is position-tuned: held-out spatial information of a smoothed rate map against a shuffled-position null, per shank.

**Cost.** About 1–2 h of 4-core CPU per session including development (on the order of 10⁶ spikes × 128 components × 16 dimensions per fit). No GPU.

### B2. What clusterless adds (RS58, identical folds and scores)

- (i) **Sorted-units decoder.** The package's sorted-spikes GLM likelihood with the same position basis, smoothness (`log_rate_smoothness_length` 10) and HMM prior as `probe_l10`, scored against its own flat (frozen position-free rates). Two variants:
  - (i-a) all spikes of pass units, i.e. what a sorted pipeline gets, including spikes below our 60 µV threshold;
  - (i-b) only pass-unit spikes matched to our detections, the same spike universe as the clusterless decoder at each threshold.
- (ii) **Clusterless.** The existing K=64 `probe_l10` fits, reused.
- (iii) **Hybrid.** Exact per-unit GLM rates for detections matched to pass units, plus a probe mixture fitted only to the unmatched detections (noise-cluster spikes stay in the mixture). The two log-likelihoods are summed per bin through the detector's replaceable `compute_log_likelihood` hook. The package is not edited.

**Scores.** Held-out information against each model's own flat, Local, 95% coverage and running error, all already produced by `evaluate2.py`. Also the `checks2` fixed-target score (half the shanks decode, the fixed thr100 probe judge scores the other half): `ft_run.py` refuses unknown feature families, so the sorted and hybrid runs need a small adapter that restricts by shank.

**Code.** All new code lives under this directory:
- a copy of `pilot/evaluate2.py` with `sorted_glm` and `hybrid` model entries, run with `EVAL_SCRIPT` pointing at it;
- an FT adapter.

Before any queue: a smoke test on fold 0 of RS58 thr100, plus a parity check that the sorted decoder's flat scores 0 and its Local matches a direct GLM evaluation.

**Fits.**

| run | fits | GPU time each |
|---|---|---|
| (i-a) | 3 (one per fold) | ~10–20 min (estimate; the smoke test measures it) |
| (i-b) | 6 (2 thresholds × 3 folds) | ~10–20 min |
| (iii) | 6 | ~30–50 min (`probe_l10` took 51 min at thr60 and 28 min at thr100 on all spikes; the hybrid mixture sees fewer) |

That is about 5–8 GPU-hours, roughly 3–4 h of wall time on 2 GPUs through `eval/run_queue.sh`, with my own queue file and at most 2 GPUs (MAX_GPUS is currently 8 in total, and nothing of mine is running). FT scoring adds about 4 min per run per direction on 4 CPU cores, since the judges are cached. Agent time for code and validation: several hours.

**Open choices for you:**
1. Whether the `ca1` label should define a tier. Who made curations c2/c5?
2. Strict versus default pass as the "sorted units" set for B2. I would use default and report strict as a sensitivity check.
3. Whether to include SFA03 in B2, which would double the GPU cost.

## Files (`/cumulus/edeno/lowocc/benchmark/priors/sorted_reference/`)

- `inventory.py` → `inventory.json`: every v0, v1 and imported sorting per session, with merge-part counts.
- `details.py` → `details.json`: per-sorting interval overlap, curation chain, metric-curation parameters, unit label histograms.
- `provenance.py` (`logs/provenance.log`): label-versus-metric consistency and FigURL rows.
- `match.py` → `match_<session>.json`, `units_<session>.csv` (per-unit quality), `labels_<session>_thr{60,100}.npz`.
- `summarize.py` → `summary.txt` (all tables above, including per-group rows).
- `logs/`: the last run of each script. The first j16 `match.py` run failed because sg21/22 have no `units` table; it was rerun after the fix, and all three sessions were rerun once more to add pass-unit chance.

## Notes

- `SpikeSortingOutput.merge_restrict({"nwb_file_name": …})` raised `AttributeError: 'NoneType' object has no attribute 'fetch'` for the two v1 sessions in this Spyglass install (0.5.5a2.dev68). It worked for j16. Merge membership was counted on the `CurationV1` part instead. Not investigated further.
- Recheck `uptime` on both hosts before any Phase B launch: zephyr went from load 4 to 18 during this work, from other users.
