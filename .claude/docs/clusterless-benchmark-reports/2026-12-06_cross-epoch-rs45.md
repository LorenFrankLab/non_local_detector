# Cross-epoch stability on RS45 (run epochs 6 and 8, same day)

Subagent report, copied 2026-12-06 from `priors/cross_epoch/AGENT_REPORT.md` on the server. Text is the agent's own.

---

# RS45: how the clusterless likelihood holds up across two run epochs of one day

Folder: `/cumulus/edeno/lowocc/benchmark/priors/cross_epoch/` (`scripts/`, `data/`, `runs/`, `out/`, `logs/`).
- **Inputs:** existing files only (`/cumulus/edeno/lowocc/rs45/`). No database access and no new extraction.
- **CPU:** cores 60–63 at nice 19 / ionice idle.
- **GPU:** 28 fits through `eval/run_queue.sh` (MAX_GPUS / PAUSE honoured), with at most 2 running at once (`scripts/feeder.py`). 4.0 GPU-h in total. No processes are left running.

## Answer in brief

**Marks and noise barely changed; detection on one noisy contact did.** Run epochs 6 (06_r3) and 8 (08_r4) are 57 min apart (end of 6 to start of 8).
- The marks did not move more between epochs than within one:
  - amplitudes of large-amplitude clusters change by a median 2.4% between epochs against 2.3% between the halves of one epoch;
  - spike depth shifts ≤ 1 µm;
  - a two-sample energy distance between epochs is 1.06× the within-epoch value.
- Channel noise is unchanged on 9 of 11 shanks; sg5 and sg6 are 5% quieter.
- One clear recording-quality change: three noisy contacts on sg7 (228–230, already 2–3× the usual noise SD) are 19–23% noisier in epoch 8. Near-threshold detections on contact 228 rise from 11 to 58 Hz.

**Rate maps changed a little.** Multi-unit and per-cluster rate maps agree across epochs almost as well as within one: cluster map r 0.77 between vs 0.80 within. Exceptions are sg6 (0.81 → 0.65), sg3 and sg10. 4 of 37 clusters lose more than 0.2 in r.

**Decoding cost** (probe mixture + 10 cm prior, K = 64, 100 µV whole-shank amplitudes):
- Training on the other epoch loses 8–11% of held-out information: 270.0 vs 303.6 nats/s decoding epoch 8; 256.3 vs 280.2 decoding epoch 6.
- **The loss is in the identity part.** Local identity while running drops:

  | decode | cross | within | change | block-paired Δ | blocks where cross is better |
  |---|---|---|---|---|---|
  | epoch 8 | 224.4 | 273.5 | −18% | −36.7 ± 29.8 | 1/5 |
  | epoch 6 | 216.0 | 233.6 | −8% | −19.8 ± 13.2 | 1/5 |

- **The count part does not degrade in a consistent direction.** Its change flips sign with direction: +12.1 ± 6.0 decoding epoch 8, −20.5 ± 1.9 decoding epoch 6. Both are dominated by sg7 (±14 nats/s), i.e. by the noisy-contact detection-rate change.
- Calibration barely moves: coverage −0.01, MAP error not worse (block-paired), P(non-local) while running +0.06 decoding epoch 8 and +0.02 decoding epoch 6.
- Giving the model the decode epoch's own noise covariance changes nothing (≤ 1 nats/s on every measure).
- The mark GLM loses less information (−2.6% and −7.4%) but the same kind of identity part while running (−21.9 ± 12.5 and −16.9 ± 5.6, block-paired).

**Which of the three is responsible:**
- Marks did not drift measurably.
- Noise did not change, except on sg7, and that change shows up in the count part.
- So the identity loss most plausibly comes from the representation, i.e. which mark clusters fire where. This is **inferred, not shown**: phase 3 (§4) would test it.

## 1. Data and how both epochs were built

- **Source:** `/cumulus/edeno/lowocc/rs45/rs45_ep{6,8}_fullshank.npz`. These are whole-shank detection-sample amplitudes (µV) on 28–32 usable contacts per shank, for 11 shanks (sort groups 1 2 3 5 6 7 8 9 10 11 0). Detection is the 100 µV thresholder run on one recording (all_run_times), so preprocessing and referencing are common to both epochs.
  - **Whole-shank marks are used everywhere, so nothing depends on the open CA1 contact list.**
  - **Spike rules:** only the extraction's own rules apply. These are README rule 2 (duplicate rows of the same sample with identical marks, one kept) and rule 3 (the cross-shank coincident-artifact filter). Nothing else is merged or dropped.
- **Relation to the benchmark's epoch-6 cache:**
  - `benchmark/data/rs45_06_r3/cache_thr100_indep.npz` is identical to `rs45_ep6_fullshank.npz`: every spike, mark, position sample and channel matches (`parity_rs45.json`).
  - The benchmark's `cache_thr100` additionally drops 9,498 within-threshold coincident spikes. That filter is not applied here because epoch 8 has no equivalent.
  - Both epochs were built the same way by `scripts/build_caches.py`.
- **Unobserved time:**
  - Neither extraction saved epoch 8's sample gaps. Both epochs therefore mark as unobserved every global silence longer than 0.1 s (no detection on any shank; at ~550 Hz total this cannot happen by chance).
  - On epoch 6 this rule covers 86.5 of the benchmark's 87.3 s of measured recording gaps.
  - Result: epoch 6 has 31 gaps, 90.2 s; epoch 8 has 13 gaps, 63.0 s.
- **Elapsed time:**
  - Epoch 6 window: 1,189 s. Epoch 8 window: 1,132 s.
  - End of 6 to start of 8: 3,415 s (56.9 min). Start to start: 76.7 min.
  - What happened in between is not recorded in the existing files: the README and interval names list only the run epochs. By the naming pattern (even = run 1–4), epoch 7 is presumably a rest or sleep session. This is unverified.

## 2. Phase 1: what changed, without a decoder

- **Script:** `scripts/phase1.py` → `out/phase1.json`.
- **Tables:** `scripts/phase1_table.py` → `out/phase1_tables.md`.
- **Reference:** every between-epoch number has a within-epoch reference, the first half against the second half of the same epoch. "Between" uses the four half pairs across epochs.

**Behaviour** (running = speed > 4 cm/s; observed time only):

| half | observed s | running s | fraction running | speed while running, median cm/s | 6 cm bins ≥ 1 s |
|---|---|---|---|---|---|
| 6, first | 505 | 189 | 0.37 | 11.8 | 44 |
| 6, second | 593 | 299 | 0.50 | 24.2 | 65 |
| 8, first | 518 | 162 | 0.31 | 25.7 | 51 |
| 8, second | 551 | 282 | 0.51 | 31.2 | 69 |

- Running occupancy-map r is 0.85 / 0.97 within and 0.79–0.98 between.
- Behaviour differs as much between the halves of one epoch as between epochs. The first half of epoch 6 is slow and also holds 89 s of its unobserved time.

**Recording quality:**
- **Noise SD:**
  - Median per-shank noise SD is 8.9–11.5 µV in both epochs.
  - Epoch 8 / epoch 6 ratio, median over contacts: 0.95–1.01. sg5 and sg6 are 4.6% and 5.4% lower.
  - Exception: sg7 contacts 230, 229 and 228 are 23%, 21% and 19% higher. Their SDs are 15 → 19, 23 → 28 and 27 → 32 µV, against about 10 µV on typical contacts.
- **Noise correlation structure:** 1–2% relative change on 8 shanks, 7–10% on sg5, sg6 and sg7.
- **Common mode:** the top eigenvector of the noise covariance holds 40–57% of the variance, unchanged.
- **Within-epoch noise reference:** none, because the extraction computed one noise covariance per epoch.
- **Detection rate while running** (epoch 8 / epoch 6, half means):
  - 0.76–1.16 on 8 shanks.
  - sg1 1.31, but its own halves already differ by 1.33.
  - sg3 1.24, with halves equal.
  - sg7 1.30: 219 / 219 Hz in epoch 6 halves → 296 / 272 Hz in epoch 8 halves.
  - Contact 228 (−104 µm on sg7), the near-threshold peak contact (median 112–114 µV), goes from 11.2 to 57.6 Hz, at a steady rate throughout epoch 8. A 19% noise rise at a fixed 100 µV threshold (3.7 → 3.1 noise SD) is enough for that. **These are most likely noise or hash detections, not a new unit.**
- **Artifact time** (the extraction's invalid-sample count per epoch; no per-half split exists):
  - sg0–3: 28–32 s in epoch 6, 13–15 s in epoch 8.
  - Other shanks: 0.4–2.6 s.

**Marks in physical units:**
- **Depth:** amplitude-weighted centroid over the peak contact ± 2, in µm.
  - Medians move ≤ 7 µm on 10 shanks. The largest, sg6 at 7 µm, is the same within an epoch.
  - sg7's median moves 8–21 µm up, because the contact-228 detections add mass at the top of the shank.
  - Depth-histogram alignment shifts are −4 to +7 µm between epochs and 0 to +7 µm within.
- **Large-amplitude clusters:** GMM with 10 components on PCA-6 of noise-whitened marks of spikes with peak ≥ 200 µV, fitted on a balanced pool of the four halves.
  - 43 clusters have ≥ 200 spikes in every half. 39 of them are consistent sources (depth spread ≤ 10 µm, ≥ 150 µV in every half).
  - Amplitude change on the peak contact: median |Δ| 2.3% within vs 2.4% between; median signed change +0.5% between.
  - Depth change: median |Δ| 0.6 µm within vs 0.4 µm between.
- **Two-sample measure:** energy distance between epoch-6-noise-whitened mark samples (2,000 spikes per side, 5 draws; 0 = same distribution).
  - Median over shanks: 0.192 within, 0.205 between (ratio 1.06).
  - sg8 (0.26 → 0.89) and sg7 (0.39 → 0.66) are higher between epochs.
  - This measure also responds to changes in which clusters fire (behaviour and representation), not only to mark drift. sg8's clusters do not move or change amplitude (≤ 6%), so its higher distance is a change in mixture proportions.

**Representation** (occupancy-normalised running rate maps, 2-D, 6 cm bins, σ 6 cm; Pearson r over bins with ≥ 1 s in both halves):
- Multi-unit r per shank, within → between:
  - sg6 0.81 → 0.65;
  - sg3 0.82 → 0.73;
  - sg10 0.85 → 0.79;
  - sg0 0.87 → 0.81;
  - others within 0.05.
- By amplitude band: the 150–250 µV band of sg10 drops from 0.73 to 0.46.
- Large-amplitude clusters: map r median 0.80 within and 0.77 between. 4 of 37 lose more than 0.2.
- Overall rate ratio between epochs:
  - sg7: 1.27, the noisy contact;
  - sg1: 1.37, low rate;
  - sg3: 1.26;
  - others: 0.80–1.13.

**Comparability:** the epochs are comparable. Same track, similar behaviour, stable marks and noise, and a clean, localised exception on sg7. So phase 2 was run.

## 3. Phase 2: cross-epoch decoding

**Setup** (`scripts/build_caches.py`, `scripts/run_runner.sh`, harness `pilot/evaluate2.py`, unchanged):
- **Model:** `probe_l10`, the probe mixture with the 10 cm smoothness prior: K = 64, full covariance, measured noise, 100 EM iterations, package pr275_emcost 9494f08f. Also `markglm_l10` (mark GLM + prior, pr275).
- **Marks:** 100 µV whole-shank amplitudes, raw µV, so there is no feature basis to fit.
- **pca16 was not run.** The benchmark's pca16 recipe needs each epoch's 28-sample space-time noise covariance or noise-clip bank (`build_features.py`: `cov_st_i`, `noise/bank_*`). Epoch 8 has only a single-sample channel covariance (`rs45_ep8_noise_cov_fullshank.npz`).
  - What is missing: a space-time noise bank for epoch 8. That needs extraction.
  - Building pca16 with epoch 6's space-time noise for both epochs is possible, but it would confound exactly the noise question asked here.
- **Within-epoch reference:** blocked folds 0–4 of each epoch (train 4/5, decode 1/5), pooled over the five folds, so that all of each epoch is decoded.
- **Cross-epoch decode:**
  - Each cross run uses one padded cache: epoch A at the start, epoch B shifted in time so that it is exactly the harness's fold 4, and the time between marked unobserved. Fold 4 of that cache therefore trains on all of A and decodes all of B.
  - The frozen-mark flat is built on A's trajectory, as for any fit.
  - Checks: 0 spikes are assigned to the wrong side, and B's decoded rows match the within folds' rows to ≤ 0.26 s per block.
- **Matched training amount** (`_m`): A's last fifth is also masked, so training uses 4/5 of A, like the within folds. That is 511k–522k training spikes, against 659k–676k with all of A.
- **Noise covariance:** each model uses its training epoch's whole-shank channel covariance (README rule 6).
  - Test (`_nB`): train on A with B's noise covariance.
  - In the probe mixture the noise covariance sets the whitening and the Σ_k ≥ noise floor, and is fixed at fit, so this is how a decode-epoch noise measurement could enter.

**Scores:**
- Held-out information against the model's own flat, in nats/s of observed held-out time. The harness records this for all time only: it stores one HMM marginal per decode, so a running / still split needs per-bin marginal increments it does not save.
- Local at the tracked position, split into identity (which component a spike's mark points to) and multi-unit / count, running (> 4 cm/s) and still.
- Coverage of the 95% HPD region and median MAP error while running.
- Mean P(non-local) while running.
- **Block-paired differences:** the cross decode's per-spike and per-row terms (`_spikes.npz`) are cut into B's own five fold blocks and compared with the within fold that decoded the same rows. Reported as mean ± SE over 5 blocks.

**Probe mixture + prior** (`out/phase2_probe_l10.md`):

| decode | cell | info | Local | identity run | identity still | count run | count still | cov95 run | P(non-local) run |
|---|---|---|---|---|---|---|---|---|---|
| 8 | within 8 (5 folds) | 303.6 | 210.5 | 273.5 | 61.1 | 107.2 | 28.5 | 0.751 | 0.49 |
| 8 | 6 → 8 | 270.0 | 197.4 | 224.4 | 65.2 | 114.8 | 31.6 | 0.739 | 0.55 |
| 8 | 6 (4/5) → 8 | 255.9 | 184.3 | 205.5 | 59.7 | 113.7 | 28.9 | 0.734 | 0.57 |
| 8 | 6 → 8, epoch-8 noise | 270.8 | 198.4 | 224.0 | 67.4 | 114.6 | 31.5 | 0.733 | 0.55 |
| 6 | within 6 (5 folds) | 280.2 | 186.1 | 233.6 | 44.4 | 91.5 | 30.5 | 0.724 | 0.49 |
| 6 | 8 → 6 | 256.3 | 164.1 | 216.0 | 37.5 | 71.2 | 28.1 | 0.714 | 0.51 |
| 6 | 8 (4/5) → 6 | 256.7 | 163.2 | 220.3 | 34.8 | 75.9 | 22.0 | 0.719 | 0.52 |
| 6 | 8 → 6, epoch-6 noise | 257.2 | 165.0 | 216.1 | 40.4 | 71.4 | 26.6 | 0.717 | 0.51 |

Block-paired, cross minus within (mean ± SE over 5 blocks; blocks where cross is better / 5):

| decode | cell | Local | identity run | identity still | count run | count still | MAP err run cm |
|---|---|---|---|---|---|---|---|
| 8 | 6 → 8 | −10.1 ± 33.8 (2/5) | −36.7 ± 29.8 (1/5) | −5.3 ± 24.4 (1/5) | +12.1 ± 6.0 (5/5) | +0.4 ± 6.9 | −2.1 ± 2.9 |
| 8 | 6 (4/5) → 8 | −23.0 ± 36.6 (2/5) | −52.1 ± 34.4 (1/5) | −10.6 ± 24.1 | +11.8 ± 7.3 | −2.5 ± 7.4 | −2.2 ± 3.2 |
| 6 | 8 → 6 | −19.1 ± 13.2 (1/5) | −19.8 ± 13.2 (1/5) | −8.4 ± 21.3 (2/5) | −20.5 ± 1.9 (0/5) | −0.5 ± 5.2 | −1.0 ± 2.2 |
| 6 | 8 (4/5) → 6 | −19.3 ± 13.4 (1/5) | −15.1 ± 13.1 (2/5) | −9.8 ± 20.9 | −15.5 ± 1.7 (0/5) | −6.2 ± 6.2 | −1.1 ± 2.1 |

- **Median MAP error:** each epoch has one within-epoch block with a 25 cm median error (epoch 8 fold 0, epoch 6 fold 1); the other blocks are 5.6–9.4 cm. Pooled medians are therefore not informative, and the block-paired column is the comparison.
- **Per shank, identity while running** (`out/phase2_probe_l10.md`):
  - Decoding epoch 8 with an epoch-6 model loses on every shank: sg7 −9.2, sg1 −8.3, sg10 −7.2, sg5 −6.7, sg3 −6.1, sg6 −4.3; the rest −0.8 to −2.3 nats/s.
  - Decoding epoch 6 with an epoch-8 model: sg8 −6.0, sg0 −4.2, sg5 −3.2; sg7 +3.3 and sg10 +2.4.
  - The loss is spread over shanks and asymmetric between directions. That fits representation changes better than a probe-wide mark shift, which would hit every shank in both directions.
- **Per shank, count while running:** sg7 carries the count changes, +14.5 (6 → 8) and −13.5 (8 → 6). Every other shank changes by ≤ 2.9 nats/s.
- **Training amount:**
  - Matching it (4/5 of A) costs a further 14 nats/s decoding epoch 8, and nothing decoding epoch 6.
  - The cross-epoch loss is not a training-amount effect: with 25% more training data than the within folds, the cross models still lose 24–34 nats/s.
- **Decode-epoch noise covariance:** no effect. Information +0.8 / +0.9; identity while running −0.4 / +0.1; coverage −0.006 / +0.003. This fits phase 1: noise did not change outside sg7.

**Mark GLM + prior** (`out/phase2_markglm_l10.md`):

| decode | cell | info | identity run | count run | cov95 run |
|---|---|---|---|---|---|
| 8 | within 8 | 229.5 | 206.6 | 103.5 | 0.819 |
| 8 | 6 → 8 | 223.6 | 179.2 | 115.9 | 0.788 |
| 6 | within 6 | 210.0 | 178.2 | 90.8 | 0.809 |
| 6 | 8 → 6 | 194.5 | 161.8 | 69.9 | 0.788 |

- Block-paired identity while running: −21.9 ± 12.5 (1/5) and −16.9 ± 5.6 (0/5).
- Block-paired count while running: +15.6 ± 5.5 and −20.8 ± 2.0. These are the same sg7 effects.

**Fixed-target (common-events) score:** it cannot be pointed at these decodes without changes. `checks2/scripts/ft_run.py` takes its judges from `pilot/runs/<dataset>/thr100_pca16_{probe_l10,markglm_l10}_f<fold>` (`ftlib.judge_stem`); RS45 has no such fits, and pca16 cannot be built for epoch 8. It would need three things:
1. A judge cell that can be set to amplitudes.
2. A dataset path for these caches.
3. For a cross decode, a judge for B that has not seen the B spans being scored. For example, B's within-epoch fold-f fits as judges for block f, with the cross decode scored block by block.

## 4. Phase 3: separating marks from fields (described, not run)

**The decomposition:**
- On the decode epoch B, refit (a) only the rate maps, with the training epoch's mark components frozen, and (b) only the mark components, with A's rate maps frozen.
- Score both on B's held-out blocks against within-B and the unrefit cross model.
- If (a) recovers the identity loss, fields changed. If (b) recovers it, marks changed.

**Existing code:**
- **Package** (`clusterless_probe_mixture.py`): neither refit is exposed. Fitting is one generalised-EM run, `_EMRun`:
  - `fit_initial_mixture` fits each shank's mark mixture from scratch;
  - `step` applies a mark M-step (`_mark_m_step`) and then warm-started rate GLM steps (`_fit_rate_maps`);
  - the public `fit_clusterless_probe_mixture_encoding_model` has no argument for initial components or for freezing either part.
- **Harness:** `pilot/evaluate2.py` can load a fitted model (`--load-model`) but cannot refit part of one.

**What it would take:**
- **(a) Rate maps only:** start `_EMRun` from given `ProbeMarkMixture` objects, keeping A's noise whitener and components, and skip the mark M-step in `step`. The E-step (joint position–mark responsibilities) and the GLM M-step are unchanged, so the result is an EM for the rate maps under fixed marks.
- **(b) Marks only:** start from A's mixtures and rate coefficients and skip `_fit_rate_maps`. The rate GLM's prepared design is B's trajectory, with A's coefficients held fixed.
- Both are small flags on a local package branch, plus tests (the refit must equal a full fit when nothing is frozen, and the frozen part must not change), plus an `evaluate2.py` option (`--init-model <pkl> --freeze marks|rates`).
- The frozen-mark flat needs no change.
- A harness-only approximation of (a) exists: soft responsibilities from A's frozen mixture, then the package's `fit_prepared_rate_maps` on B. It uses internal functions, though, and is not the same EM.

**Cost:**
- Code and validation: about a day.
- GPU per refit: about one fit, i.e. about 7–11 min fitting plus 13 min diagnostics on an A100 (these cross fits took 1,228–1,460 s in total).
- On B's five blocked folds, both refit types in both directions: 20 refits, about 7 GPU-h. One fold per direction: 4 refits, about 1.5 GPU-h.

## 5. Files

| what | where |
|---|---|
| phase 1 | `scripts/phase1.py`, `out/phase1.json`, `scripts/phase1_table.py` → `out/phase1_tables.md`, `logs/phase1.log` |
| caches | `scripts/build_caches.py` → `data/{ep6,ep8,x6to8,x8to6,x6to8_m,x8to6_m,x6to8_nB,x8to6_nB}/` (`cache_thr100.npz`, `noise/noise100.npz`, `meta.json`) |
| fits | `queue_xe.txt`, `scripts/run_runner.sh`, `scripts/feeder.py`, `progress.log`, `runs/<cell>/thr100_amp_<model>_f<k>.{json,pkl,log}` + `_spikes.npz`, `_components.json`, `_postsum.npz` (fold 0 also `_post.npz`) |
| phase 2 tables | `scripts/xe_table.py` → `out/phase2_probe_l10.md`, `out/phase2_markglm_l10.md` |
