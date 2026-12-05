# Sorted-unit reference, Phase B2: what clusterless decoding adds beyond sorted units (RS58 06_r3)

2026-12-05. RS58 06_r3 only, folds 0, 2 and 4, identical protocol and scores. Units are the 347 passing units of the 06_r3 MountainSort4 sort (default rule nn_noise_overlap ≤ 0.1).

**Compute.**
- GPU: 15 fits through `eval/run_queue.sh` with my own queue on zephyr (tmux `sr_b2`). A feeder kept at most 2 of my fits pending; all have finished and no locks are held.
- CPU: scoring and diagnostics at nice 19 on ≤ 4 cores.
- Writes: only under `/cumulus/edeno/lowocc/benchmark/priors/sorted_reference/b2/`. checks2 and pilot files were read only.

## Models

All share the 2 ms bins, 3 cm grid, blocked folds, gap masking, 4-state HMM and `probe_l10` rate-map prior (eigenmode basis, log_rate_smoothness_length 10).

| model | what it sees | likelihood |
|---|---|---|
| clusterless (existing `probe_l10` fits) | all detections ≥ T, 16-D pca16 marks | K=64 probe mark mixture, one rate map per component |
| `sorted_all` | every spike of every passing unit, including spikes below our threshold | package sorted-spikes GLM, one rate map per unit |
| `sorted_matched` (T) | only passing-unit spikes matched to one of our detections ≥ T (the clusterless spike universe), at the detection time | same |
| hybrid (T) | the same detections as clusterless: those matched to a passing unit go to their unit with exact identity; all others (noise clusters, unmatched) go to a K=64 probe mixture fitted to them alone | sum of the two log-likelihoods inside one HMM |

**Implementation.** `b2/evaluate_sr.py` is `pilot/evaluate2.py` plus these models; `make_evaluate_sr.py` documents every edit.
- Sorted rate maps: the package's sorted-spikes GLM with `fit_rate_maps` given `rate_map_basis="eigenmodes"`, patched for that call only. That is the probe's basis on the same Environment, with the same knot spacing and prior.
- Own flat: each unit's map replaced by its mean training rate. For the hybrid: the mixture's frozen-mark flat plus that sorted flat.
- Hybrid: the probe detector's `compute_log_likelihood` returns clusterless + sorted log-likelihood.

**Checks** (`b2/check_sorted_matched_f0.log`, run logs).
- **Flat:** the sorted flat's likelihood is identical across position bins in every row (spread 0.0). Local equals non-local to 2e-5. So the flat carries no position information and scores 0 against itself.
- **Local:** the sorted Local log-likelihood equals a direct Poisson evaluation of the fitted eigenmode GLM rates to 2e-5 nats. The package leaves out the count-only −log n! term, which cancels against the flat.
- **Hybrid:** its mixture and sorted detectors have identical environments, initial conditions, discrete and continuous transitions and state names (asserted).
- **Hybrid totals:** the Local score splits exactly into the mixture and sorted parts (`local_decomp.json`, matches the JSON to 0.1 nats).
- **Fixed-target score:** recomputed by `b2/ft_sr.py` from checks2's cached judges, rows and reference flat, with the same splits and bootstrap. Applied to checks2's own thr100 `probe_l10` fold-0 decode files, my scoring reproduces its standard JSON exactly: full 102.202 [71.418, 138.359], identity running 30.668, count 43.486.
- **Probe snapshot:** the clusterless rows are the pilot's `probe_l10` fits (package pr275). The new fits use pr275_emcost, which the pilot records as matching pr275 to ≤ 2e-4 nats/s.

## Bottom line

**1. At 60 µV the hybrid is the best decoder.**
- It adds +2.5 nats/s [+1.5, +3.6] to clusterless `probe_l10` on the fixed-target score, by about the same amount on every fold, and the markglm judge agrees (+2.1).
- It gains +8.3 nats/s [+6.6, +10.1] in identity while running, the gain-robust part (+26% over clusterless's 31.9). It loses −3.1 in the count part.
- Exact unit identities therefore improve which-unit-fires predictions beyond what the mark mixture recovers, but the gain in total is small.
- At 100 µV the hybrid is slightly below clusterless: −2.8 [−5.3, −0.7].

**2. Sorted units alone lose to clusterless at 60 µV, and the loss is in the count part.**
- The full score falls −25.9 nats/s (`sorted_matched`) and −16.0 (`sorted_all`, with every sorted spike including sub-threshold ones).
- The count part alone drops −22 nats/s in both. The 58% of 60 µV detections that are not passing-unit spikes predict the target shanks' spike counts: noise clusters, hash and unmatched spikes, which carry population gain and timing.
- In identity while running, `sorted_all` beats clusterless by +12.0 [+8.7, +15.4] and `sorted_matched` ties (+2.0).
- Against clusterless at 100 µV, `sorted_all` wins: +6.2 [+3.0, +9.5]. Clusterless at 100 µV discards the same multi-unit counts that sorted units lack.

**3. What clusterless adds beyond sorted units is mostly the non-unit spikes.** Hash and noise clusters predict counts, roughly +20 nats/s on the fixed-target score. What sorting adds is unit identity, worth +8 to +16 nats/s of identity while running (more with the sub-threshold spikes MountainSort finds). The hybrid gets most of both.

**4. Against each model's own flat, the ordering is clusterless > hybrid > `sorted_all` > `sorted_matched`.**
- thr60: 775 / 726 / 432 / 281 nats/s; thr100: 271 / 232 / – / 169.
- These targets differ per model, so the fixed-target score is the comparable one.
- Calibration while running: the sorted decoders have wider, better-covering posteriors (95% coverage 0.72–0.83 vs 0.59 clusterless at thr60). Running error is similar: 6.1 (hybrid) / 6.2 (`sorted_all`) / 6.3 (clusterless) / 7.0 cm (`sorted_matched`), thr60 means.

**5. Fold 4 flags every sorted decoder as `catastrophic`, from rate-map extrapolation.**
- Local is negative on fold 4 for every sorted decoder (−193, −142, −97) and for the hybrid at thr100 (−49).
- In fold 4 the animal spends 54 s, mostly still, at positions with < 1 s of training occupancy. 57 interior bins have none. There a few high-rate (~50 Hz) units' eigenmode GLM rates reach 10⁴–2×10⁵ Hz.
- The mixture's rates also rise there (shank sums up to about 1.9×10⁴ Hz) but much less. Probably its EM, with 2 GLM steps per iteration and early stopping, keeps unsupported directions near the prior; not tested.
- The fixed-target score is barely affected: `sorted_*` fold-4 values follow folds 0/2, and the paired differences are consistent across folds.
- A rate cap, or an environment built from training positions only, would remove it. Not done.

**6. 40% of passing-unit sorted spikes never reach the clusterless decoder at 60 µV, and 95% of those are sub-threshold.**
- 60.1% of RS58's 2.68M passing-unit sorted spikes have one of our 60 µV detections within ±0.3 ms. Of the other 39.9%:
  - 94.6% are below 60 µV on every contact (median peak-contact amplitude 38–46 µV);
  - 2.9% were removed by our coincident-event filter;
  - 2.5% exceed threshold but were not detected (locally-exclusive veto).
- At 100 µV: 32.3% matched, and of the unmatched 98.2% are below threshold.
- So `sorted_all` sees about 1.9× the passing-unit spikes `sorted_matched` (thr60) sees, and that roughly doubles its identity score (+12 vs +2 over clusterless).

## Results (RS58, folds 0/2/4, means)

| model | own-flat info (nats/s) | Local | Local running | running error (cm) | 95% coverage running | held spikes / s | fixed-target full (probe judge) | identity running | count | full (markglm judge) |
|---|---|---|---|---|---|---|---|---|---|---|
| clusterless `probe_l10` thr60 | 775.1 | 388.1 | 618.2 | 6.3 | 0.587 | 2793 | 115.5 | 31.9 | 63.3 | 109.4 |
| hybrid thr60 | 726.2 | 256.4 | 558.4 | 6.1 | 0.610 | 2793 | **118.0** | **40.3** | 60.2 | **111.5** |
| `sorted_matched` thr60 | 281.1 | 50.7 | 245.4 | 7.0 | 0.769 | 1169 | 89.5 | 34.0 | 40.9 | 85.6 |
| clusterless `probe_l10` thr100 | 270.8 | 189.4 | 309.2 | 7.0 | 0.765 | 841 | 93.2 | 28.2 | 46.1 | 86.9 |
| hybrid thr100 | 232.4 | 85.3 | 239.2 | 7.2 | 0.788 | 841 | 90.4 | 30.1 | 42.4 | 85.5 |
| `sorted_matched` thr100 | 168.5 | 40.3 | 165.0 | 8.2 | 0.828 | 653 | 76.1 | 23.1 | 36.8 | 73.1 |
| `sorted_all` | 432.1 | 122.1 | 368.2 | 6.2 | 0.718 | 2224 | 99.4 | **44.0** | 41.7 | 94.1 |

Folds 0 and 2 only, leaving out the extrapolation fold:
- Local: clusterless 380 vs hybrid 371 (thr60); clusterless 178 vs hybrid 152 (thr100); `sorted_all` 254.
- Fixed-target full: clusterless 122.6 vs hybrid 125.0 (thr60); 96.9 vs 93.1 (thr100); `sorted_all` 105.4.

Per fold, own-flat / fixed-target full:

| model | fold 0 | fold 2 | fold 4 |
|---|---|---|---|
| clusterless thr60 | 728 / 133.9 | 835 / 111.3 | 763 / 101.2 |
| hybrid thr60 | 681 / 136.2 | 779 / 113.8 | 719 / 103.8 |
| `sorted_matched` thr60 | 243 / 94.7 | 306 / 89.2 | 294 / 84.7 |
| clusterless thr100 | 250 / 102.2 | 288 / 91.6 | 274 / 85.8 |
| hybrid thr100 | 209 / 97.9 | 247 / 88.4 | 241 / 84.8 |
| `sorted_matched` thr100 | 147 / 80.3 | 180 / 76.0 | 179 / 71.9 |
| `sorted_all` | 372 / 113.0 | 482 / 97.8 | 442 / 87.5 |

**Paired fixed-target differences** (model − clusterless at the same threshold; nats/s, both directions summed, 10 s block bootstrap pooled over folds; `b2/ft_paired.json`):

| | full (probe judge) | per fold 0 / 2 / 4 | identity running | count | full (markglm judge) |
|---|---|---|---|---|---|
| hybrid thr60 | **+2.5 [+1.5, +3.6]** | +2.3 / +2.5 / +2.6 | **+8.3 [+6.6, +10.1]** | −3.1 [−3.6, −2.7] | +2.1 [+1.1, +3.1] |
| `sorted_matched` thr60 | −25.9 [−34.1, −18.9] | −39.2 / −22.1 / −16.5 | +2.0 [−1.4, +5.4] | −22.5 [−27.1, −18.7] | −23.9 |
| `sorted_all` vs clusterless thr60 | −16.0 [−19.6, −12.7] | −20.9 / −13.5 / −13.7 | **+12.0 [+8.7, +15.4]** | −21.6 [−23.9, −19.7] | −15.3 |
| hybrid thr100 | −2.8 [−5.3, −0.7] | −4.3 / −3.2 / −1.0 | +1.7 [−0.2, +3.8] | −3.7 [−4.6, −2.9] | −1.4 [−3.3, +0.4] |
| `sorted_matched` thr100 | −17.1 [−21.4, −13.4] | −21.9 / −15.6 / −13.9 | −5.3 [−7.8, −2.9] | −9.3 [−10.8, −7.9] | −13.8 |
| `sorted_all` vs clusterless thr100 | **+6.2 [+3.0, +9.5]** | +10.8 / +6.2 / +1.7 | **+15.7 [+13.2, +18.4]** | −4.4 [−6.4, −2.4] | +7.3 [+4.3, +10.5] |

## Why the hybrid scores below clusterless against its own flat, yet above it on the fixed target

**Fold 0 decomposition of the Local score** (`b2/local_decomp.json`, exact to 0.1 nats):

| fold 0 | thr60 clusterless | thr60 hybrid | thr100 clusterless | thr100 hybrid |
|---|---|---|---|---|
| passing-unit spike terms | 69,943 | 69,391 (sorted) | 46,864 | 44,056 (sorted) |
| noise-cluster spike terms | 51,750 | 53,499 (mixture) | 11,609 | 11,627 |
| unmatched spike terms | 33,308 | 33,801 | 4,672 | 4,549 |
| expected-count terms | −92,196 | −92,666 (−55,721 mixture, −36,945 sorted) | −32,520 | −32,776 |
| Local total (nats, 242 s) | 62,806 | 64,024 | 30,625 | 27,457 |

- **thr60:** on fold 0 the hybrid's Local is slightly higher. Each class of spikes contributes about equally under the two models; the noise-cluster and unmatched spikes do a little better under a mixture fitted to them alone.
- **thr100:** the hybrid loses about 10% of Local, almost all in the passing-unit spike terms. The mixture extracts about 6% more from those spikes than the units' own GLMs.
- **Per spike, same spikes, all folds** (`b2/spike_evidence.json`). The mixture's per-spike position evidence for passing-unit spikes equals the unit GLM's at thr60 (0.257 vs 0.257 nats per spike). At thr100 it is slightly higher (0.302 vs 0.290), most for large (≥ 250 µV: 0.51 vs 0.48) and small (< 120 µV: 0.20 vs 0.17) units.
- **So within-unit mark structure adds a little position information at thr100 and none at thr60.** Candidates are amplitude tied to position (burst attenuation in fields) and units that MountainSort merged; not separated.
- **The remaining own-flat gap is in the non-local (HMM) evidence and on fold 4.** Own-flat scores also measure against different flats. On the fixed target, where the target is the same, the hybrid is ahead at thr60.

## Unmatched sorted spikes (RS58, `unmatched_<session>.json`)

**Method.** Passing-unit sorted spikes inside our window and the sorting's valid time (2,680,528) are compared with our detections on the same shank (any channel, ±0.3 ms). Those with no detection are classified as:
- *filtered*: a pre-assembly detection exists, so our coincident-event filter removed it;
- otherwise, from the preprocessed recording, read-only, ±9 samples, a random 1,500 per shank:
  - *below*: every kept contact stays above −T;
  - *above but not detected*: otherwise.

Reading the recording reproduces our cached marks exactly at matched detections.

| | matched | unmatched: filtered | unmatched: below threshold | unmatched: above, not detected | below-threshold amplitude on the unit's peak contact (q10 / 50 / 90) |
|---|---|---|---|---|---|
| 60 µV | 60.1% | 2.9% | **94.6%** | 2.5% | about 23–31 / 38–46 / 52–57 µV |
| 100 µV | 32.3% | 1.0% | **98.2%** | 0.7% | about 24–38 / 40–63 / 64–92 µV |

The below-threshold share of the unmatched is 95.5–99.1% on every shank at 60 µV.

## Caveats

- **Scope:** one session (RS58), three folds, one sorter with automatic curation only. Units follow the default rule; the strict-rule sensitivity was not run for B2.
- **Matching rule:** the hybrid and `sorted_matched` use Phase A's ±0.3 ms same-or-next-contact rule. Spikes of noise-labelled MountainSort clusters stay in the mixture.
- **Fixed-target judges:** both are thr100 `probe_l10` and markglm fits of group B. A clusterless judge may favour clusterless decoders; the markglm judge gives the same signs.
- **`sorted_all` uses sub-threshold spikes** our pipeline never detects, so it is a different spike universe, not a different model of the same spikes.
- **Fold-4 extrapolation** (above) affects every own-flat score involving sorted units on that fold.

## Files (`b2/`)

- `evaluate_sr.py` (+ `make_evaluate_sr.py`, the exact edits to `pilot/evaluate2.py`).
- `runs/rs58_06_r3/*.{json,pkl,log,_postsum.npz}`: 15 fits.
- `queue_b2.txt`, `queue_smoke.txt`, `lines_*.txt`, `feeder.sh`, `progress.log`: queue.
- `check_sorted.py` + `check_sorted_matched_f0.log`: flat and Local checks.
- `ft_sr.py`, `run_ft.sh`, `out_ft/` (+ `ft_logs/`, `ft.log`), `ft_paired.py` → `ft_paired.json`: fixed-target scoring.
- `local_decomp.py` → `local_decomp.json`, `spike_evidence.py` → `spike_evidence.json`, `fold4_diag.py` → `fold4_diag.json`, `b2_summarize.py`: diagnostics and tables.
- `../b2_unmatched.py` → `../unmatched_rs58_06_r3.json`: unmatched sorted spikes.
