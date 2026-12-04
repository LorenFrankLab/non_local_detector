# superposition

Agent report recovered from the session transcript (agent `a90591cc510f71f6b`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/superposition/`. 1 message(s), 2026-12-03 19:00 to 2026-12-03 19:00 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 19:00 UTC)**

## Prior 2 (superposition / collisions): final report

**Report file not written.** The harness blocked writing a REPORT.md ("subagents return findings as text"), so the full report is this message. Everything is in `/cumulus/edeno/lowocc/benchmark/priors/superposition/` on zephyr. The work ran in tmux `prior_superposition`, which has now ended. Each job used 4 cores at nice 19 / ionice idle, CPU only.

### Idea and tests built
1. **Collisions in the raw detections** (`neighbours.py`, `pairclass.py`, `dd_vs_ccg.py`).
   - Same-shank neighbour statistics and lag histograms (the same-shank cross-correlogram).
   - Every pair with lag 1–13 samples is classified by fitting spike i's whitened clip. One hypothesis is a single component template. The other is two templates at the observed lag. Templates are the mean clip of isolated training spikes per thr60-amp probe component.
   - **Double detection** (one event detected twice) = one template is not rejected and it reproduces both detection amplitudes within 4 noise SD. **Overlap** (two units) = two templates beat one by more than the 99th percentile of a null made from isolated spikes given a fake partner. Otherwise the pair is **unresolved**.
2. **Mark-only pair explanation** (`peel.py`). Subtract the neighbours' scaled, shifted templates from each clip ("peeling"), recompute the amp or pca16 marks, and score them with each fitted fold-0 probe mixture. Scores: log g(m), share of spikes in the extreme tail, MAP component, and per-spike position evidence at the tracked bin.
   - Controls: a fake neighbour on isolated spikes, synthetic collisions made from real clips, and a noise-only addition.
3. **Decoding consequence.**
   - Fixed-model re-decodes with the checks agent's decodelib: peeled marks, and dropping double detections only. Controls: mirrored-lag templates, and count-matched random removal with 3 seeds.
   - Paired CPU refits of the probe mixture, thr100 pca16: 3 shanks, 20 EM iterations, same settings in every arm. Arms: orig / drop double detections / drop + peel overlaps / random removal.

### Key numbers

**How common close pairs are.** Share of spikes with a same-shank 60 µV neighbour within 1 ms: RS58 50%, SFA03 39%, j16 17%.

**The lag histogram separates the two kinds of pair.** It is normalized to its 3–5 ms flank, so 1.0 = chance.
- SFA03: 4.9× chance at lag 1 sample (10.9× at thr100) and 2–4.8× at lags 4–7 (0.13–0.23 ms).
- RS58: roughly flat, with a small bump of 1.15–1.26× at lags 5–7.
- j16: no excess.

**Pair classification** (double detection / overlap / unresolved; share of pairs with the same raw component label):

| Dataset | Lag (samples) | Double detection | Overlap | Unresolved | Same label |
|---|---|---|---|---|---|
| SFA03 | 1–2 | 0.71 | 0.24 | 0.05 | 0.60 |
| SFA03 | 3–6 | 0.52 | 0.37 | 0.11 | 0.19 |
| SFA03 | 7–13 | 0.20 | 0.63 | 0.18 | 0.11 |
| RS58 | 1–2 | 0.48 | 0.35 | 0.17 | 0.51 |
| RS58 | 3–6 | 0.21 | 0.58 | 0.21 | 0.05 |
| RS58 | 7–13 | 0.06 | 0.79 | 0.15 | 0.03 |
| j16 | 3–6 | 0.32 | 0.45 | 0.22 | — |
| j16 | 7–13 | 0.03 | 0.86 | 0.11 | — |

The shares vary a lot by shank: double detections are 6–76% of lag 1–2 pairs on RS58.

**Checking the classifier against the lag histogram** (counts per lag as multiples of the chance level):
- SFA03: the double-detection count follows the excess over chance. Lag 1: excess 3.85, double detections 3.83. Lag 6: excess 3.36, double detections 2.40. Overlap pairs stay near chance (0.6–1.5).
- RS58 lag 1: about 60% of pairs are double detections. Chance pairs at lags 1–2 are possible only more than 100 µm apart, about a third of chance pairs, and that is about what the overlap + unresolved count is.
- "Same component" is a poor proxy for double detection at lags 3–13: 3–19% of pairs share a label, while 6–52% are double detections.

**Peeling, mark density only** (spike-weighted over shanks; the reference tail holds 1% of isolated spikes):
- RS58 thr60 pca16:
  - Spikes with a 0.2–0.5 ms neighbour (15%): log g +3.4 mean (+2.5 median). Tail 20% → 8%. MAP component changes for 54%.
  - Spikes with a neighbour under 0.2 ms: +2.8, tail 22% → 10%.
  - Fake-neighbour control: −4.5, tail 1% → 11%.
  - Over all held-out spikes, the tail share falls from 7.7% to 4.2%.
- j16 pca16 (0.2–0.5 ms): +4.3, tail 22% → 10%.
- SFA03 pca16 (0.2–0.5 ms): +1.4, tail 14% → 10%. Under 0.2 ms it is about +0.4 (thr100 amp is −0.9, tail 7.6% → 10.7%): subtracting a "neighbour" that is the same event removes the spike's own waveform.
- Amp marks benefit little (RS58 +0.5, tail 4.1% → 3.5%).
- Synthetic collisions on pca16 cost log g −4.7 / −7.6 / −12 (RS58 / SFA03 / j16), against −1.1 to −2.2 for adding noise alone. Peeling recovers about half of the log g and about two thirds of the tail share.
- **Per-spike position evidence at the tracked bin barely moves on real neighbour spikes:** −0.03 to +0.07 nats.

**Fixed-model re-decodes** (RS58 thr60 pca16, full fold 0; SFA03 first 300 s):
- Peeling does not help:
  - RS58: info vs flat 707.8 → 685.1 (all lags) / 698.1 (lags ≥ 7). cov95 0.567 → 0.568 / 0.566.
  - SFA03: info 427 → 396 / 418. cov95 0.680 → 0.695 / 0.684.
  - The mirrored-lag control is worse on every score, so the templates are not arbitrary; the fitted model simply prefers the marks it was trained on.
- Dropping only the smaller member of each double-detection pair (overlaps keep both spikes):
  - SFA03 (5.7% of spikes dropped): cov95 0.697 vs random 0.688 / 0.689 / 0.689; MAP error 7.89 vs 8.13–8.20 cm; HPD area equal.
  - RS58 (2.6% dropped): cov95 0.573 vs random 0.570 / 0.570 / 0.571.
  - Info vs flat falls more than under random removal (SFA03 336 vs 373), which is expected if those spikes double-counted evidence.

**Paired CPU refits** (thr100 pca16, 3 shanks, 20 EM iterations, fold 0):

| Run | Change | Info vs flat | cov95 | MAP error (cm) | P(non-local) at still ripples |
|---|---|---|---|---|---|
| RS58 | orig | 70.7 | 0.917 | 10.8 | — |
| RS58 | drop double detections (0.55% of spikes; gives the refit noise level) | 68.2 | 0.915 | 11.1 | — |
| RS58 | drop + peel overlaps | 66.7 | 0.921 | 11.0 | — |
| SFA03 | orig | 36.7 | 0.892 | 25.2 | 0.779 |
| SFA03 | random removal (6.6%, 1 seed) | 34.0 | 0.903 | 23.2 | 0.762 |
| SFA03 | drop double detections (6.6%) | 31.2 | **0.920** | **22.0** | 0.719 |
| SFA03 | drop + peel overlaps | 32.1 | 0.899 | 23.2 | 0.704 |

The SFA03 shanks are 1, 11 and 13, the ones with the most double detections.

**Non-local check.** Peeling only overlaps at lags ≥ 7 leaves ripple-time P(non-local) unchanged on both datasets (fixed model). Dropping double detections lowers P(non-local) more than random removal does:
- fixed model, still periods without ripples: 0.212 vs 0.24;
- fixed model, ripples: 0.837 vs 0.853–0.859;
- refit, ripples: 0.719 vs 0.762.

One copy of each event is kept, so the removed evidence was a duplicate. Whether any of it was genuine replay content was not checked against decoded content.

### Verdict
- **Not promising as a likelihood prior.** A superposition-aware mark density (pair explanation of overlaps) clearly explains collided marks: the pca16 tail roughly halves and about half of those spikes change component. But it does not improve decoding, with the fitted model or after refitting (RS58 −4 nats/s, within about 2× the refit noise; SFA03 coverage 0.899 vs 0.920 without peeling). The mixture already absorbs collisions, and position evidence per spike barely changes.
- **Promising as an extraction fix.** Removing classified double detections, and only those, beats count-matched random removal in both the fixed-model decodes and the SFA03 refit. On SFA03 (refit) that is cov95 +0.017 and MAP error −1.2 cm against random removal. The effect is small on RS58 and absent on tetrodes.
- Double detections explain only a small part of the overall overconfidence (RS58 cov95 is 0.57).

### The full version
- **Extraction (recommended):** in `extract/detection.py` (Spyglass thresholder equivalent), after locally exclusive detection, merge same-shank detections within about 8 samples when one template or local waveform explains both. Use the pairclass criterion, or a cheap proxy: the later detection's amplitude is predicted by the earlier event's spatio-temporal footprint. Do not merge true overlaps.
- **Likelihood (only if wanted later):** in `clusterless_probe_mixture` per-spike scoring, replace g_k(m_i) for spikes with neighbours within 27 samples by
  Σ_{k'} p(k'|m_j) N(m_i − α_j Δ_{k'}(d_ij); μ_k, Σ_k),
  where Δ_{k'}(d) is a K × 55-lag × D template table. For amp marks it is the template's sample at −d; for linear waveform features it is the projected shifted template. It could be learned from mark residuals, without clips.
  - Restrict to the top 8 × 8 candidates. Predict cost rises by about 30–60% at RS58 rates.
  - The proper version couples the pair through λ_k(x) λ_k'(x) within a bin.

### Next decisive test and its cost
GPU refits of the full SFA03 (and RS58) panel with double-detection-removed caches against count-matched random removal: 3 seeds, 100 EM iterations, folds 0/2/4, pca16 and amp. That is about 30 fits × 25 min ≈ 12 GPU-hours. Add a check of whether ripple-time decoded content (not just P(non-local)) changes. The cheaper interim option is 3 seeds of the 3-shank CPU refit here: about 15 min per arm.

### Coordination
- The checks agent got the per-pair verdict files, the drop-only-double-detection decode numbers and the caution about the same-component proxy. Its merge (any pair < 0.5 / 1 ms) also removes true overlaps.
- The incremental-info agent uses the verdicts per held-out spike.

### Gaps
- `pairclass` covers lags 1–13 only; lags 14–27 are labelled overlap-range, untested.
- The noise-only synthetic control exists for RS58 and j16 only (the SFA03 rerun was stopped to save time).
- The refits have one seed and 3 shanks.
- Whitening ignores temporal noise correlation.

### Files (all under `/cumulus/edeno/lowocc/benchmark/priors/superposition/`)
- **Scripts:** `neighbours.py`, `peel.py`, `pairtest.py`, `pairclass.py`, `dd_vs_ccg.py`, `decode_peel.py`, `decode_dd.py`, `ripple_pnl.py`, `make_peeled_features.py`, `make_arm_files.py`, `make_rand_arm.py`, `refit_table.py`, `aggregate.py`, `figs.py`
- **Per-pair verdicts:** `peel/pairclass_{rs58_06_r3,sfa03_0904_08_r4_ca1,j16_0710_02_r1}.npz` / `.json`
- **Mark tables:** `peel/aggregate.md` and `aggregate.json`; per-shank `peel/<ds>_s<e>.npz` / `.json`
- **Neighbour tables:** `neighbours_summary.json`, `neighbours_<ds>_thr<T>.npz`
- **Re-decodes:** `decode/*.json` / `.npz`, `decode/ripple_pnl.txt`
- **Refits:** `refit/*.json`, `refit/*_postsum.npz`. The full-posterior `_post.npz` files were deleted to save disk.
- **Figures:**
  - `figs/lag_hist.png`
  - `figs/examples_rs58_06_r3.png`
  - `figs/examples_sfa03_0904_08_r4_ca1.png`
  - `figs/dlogg_pca16.png`
  - `figs/dlogg_amp.png`
