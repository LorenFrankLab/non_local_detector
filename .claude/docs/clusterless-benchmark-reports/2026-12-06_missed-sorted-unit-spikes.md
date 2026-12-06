# Where the sorted-unit spikes our detection misses come from

Subagent report, saved 2026-12-06. Text is the agent's own; reading only, nothing was run.

---

The sorted-unit spikes our 60 µV detection misses come mostly from a few low-amplitude, high-rate, weakly tuned units. Bursts or drift explain very little. The one sorting-free change worth testing is a per-contact threshold scaled to each contact's measured noise; a spatial sum is not worth it. The report is at `/cumulus/edeno/lowocc/benchmark/priors/sorted_reference/MISSED_SPIKES.md`, with the data under `sorted_reference/missed/`.

**What was run:** no fits, no GPU, read-only database. CPU only, on breeze (zephyr was at load 286 from the user's jobs), at nice 19 / ionice idle on 4 cores. One streaming pass per shank over the preprocessed recordings: RS58 all 11 shanks, j16 13 tetrodes, SFA03 only sg0/1/2/6 and the first 1,200 s, because the full concatenated SFA03 recording would have taken over 3 h. "Missed" means no 60 µV detection on the shank within ±0.3 ms.

**1. Which units.** On RS58, 39.9% of passing-unit spikes are missed:
- **By detection class:** 39% come from units we mostly miss (mean peak 32 µV, 3.0 SD of measured noise), 57% from units we detect only in part (52 µV, 4.8 SD), and only 4% from the low tail of well-detected units.
- **By amplitude:** 98% come from units whose mean peak is under 80 µV.
- **Typical missed spike** (weighted by missed spikes): 39 µV (3.8 SD), firing 15 Hz, narrow waveform (trough-to-peak 300 µs), 0.03 bits per spike of position information.
- **Concentration:** 67% come from units firing ≥ 10 Hz, 69% from units below 0.05 bits per spike, and 22 units hold half.
- **Other sessions:** j16 is more concentrated (92% from narrow units at ≥ 10 Hz; 2 units hold half). SFA03 agrees (49 µV, 14 Hz, 4 units hold half).

**2. Which spikes within a unit, and is the sample biased.**
- **Bursts and drift:** within partly detected RS58 units, detection barely depends on inter-spike interval or burst position (0.49–0.56) or session time (no amplitude drift). SFA03 is the exception: burst spikes are under-detected (0.49 at intervals under 5 ms vs 0.67 above 100 ms; later burst spikes about 3% smaller).
- **Behaviour and overlap:** detection is a bit higher while running (0.55 vs 0.48) and in ripple-proxy rows (0.67). It is also higher when another unit fires within 0.5 ms (0.53 vs 0.48): overlapping spikes add amplitude rather than mask.
- **Position:** for tuned units the missed spikes trace the same field (map correlation median 0.94). Field-centre spikes are detected slightly less (0.49 vs 0.54).
- **Overall:** the bias is across units, not within a unit's firing over position. What we miss is mostly high-rate, weakly tuned firing (interneuron-like or multi-unit), which is why including those spikes adds little position information.

**3. What our detector saw.** Missed spikes peak at a median of 46 µV (4.1 SD) on their best contact.
- 37% reach 50 µV and 5% reach 60 µV.
- 87% reach 3 SD, 52% reach 4 SD and 18% reach 5 SD.
- Contact noise ranges from 6.4 to 21.6 µV, so a fixed 60 µV threshold sits anywhere from 2.8 to 9.4 SD depending on the contact.

I compared three detector families in one framework, which reproduces 100% of our existing detections.

| at the 60 µV rule's non-unit crossing rate | RS58 unit recall | SFA03 | j16 |
|---|---|---|---|
| fixed 60 µV (current) | 58.1% | 68.3% | 78.2% |
| per-contact noise-SD threshold | 64.4% (about +13 unit spikes per s per shank) | 71.6% | 81.0% |
| spatial sum over contacts within 60 µm, in noise-SD units | 57.6% | 55.3% | 75.3% |

RS58 operating points for the per-contact threshold, per shank:
- **5 SD:** 12 missed unit spikes per second recovered, 20% fewer non-unit crossings in total (105 vs 130 per second), and 17 added per second relative to our current detections.
- **4.5 SD:** 23 missed unit spikes per second recovered, at 51 added non-unit crossings per second. A fixed 55 µV at the same added cost recovers only 14.

About 91% of non-unit crossings land on spikes the sorter put into its noise-labelled clusters (hash), not on empty noise. Expect a limited decoding gain: the extra spikes are mostly from untuned units, and the earlier 50 µV test did not help. The main benefit would be treating contacts with different noise fairly.

**4. What the sorter did** (stored parameters, plus SpikeInterface's wrapper source).
- MountainSort4 ran on the same preprocessed recording we use; for RS58 that is 600–6000 Hz, referenced to one electrode per group of shanks.
- SpikeInterface first whitened it (global whitening across channels); then MountainSort4 detected at threshold 3 on unit-variance whitened channels. Other settings: negative sign, 10-sample interval, 115 µm adjacency, 40-sample clips, its own filter off. SFA03 and j16 are the same apart from 100 µm adjacency and their band and reference.
- RS58 is sorted per shank on the 06_r3 epoch; SFA03 per shank on its 4 run epochs concatenated; j16 per tetrode on all 7 run epochs.
- So it detects at about 3 SD of decorrelated noise and then assigns events to clusters by template. Whitening also removes the shared reference noise.
- MountainSort4 itself is not installed, so I could not confirm from its source exactly how the threshold is applied.

**5. Are they real.**
- **Waveform:** after scaling, a unit's missed-spike mean waveform correlates 0.98 with its detected spikes (10th percentile 0.94), at 0.83 of the amplitude.
- **Noise-like:** waveform mismatch is negligible — on RS58, 2 units holding 0.01% of missed spikes.
- **Multi-unit:** 32% of missed spikes come from units with more than 1% of inter-spike intervals under 1.5 ms, and 76% from units failing the strict rule. These are real spikes, but partly from multi-unit clusters.
- **Doubtful j16 cluster:** j16's top unit (38% of its missed spikes; 40 Hz, 30 µV, 133 µs, no position information) does not match its own detected spikes (correlation 0.51). I list it separately as doubtful.

**What I could not determine:**
- MountainSort4's exact detection rule.
- Whether the high-rate narrow units are interneurons, axonal or far-field activity, or hash.
- The rest of SFA03 (10 shanks, remaining 37 minutes of the epoch).
- Real ripples: the ripple proxy is population-rate based, not LFP.

Files in `sorted_reference/missed/` (nothing of mine is still running):
- `sorter_params.json` (stored sorter and preprocessing parameters)
- `missed_shank.py` (streaming pass), `missed_agg.py` (aggregation)
- `<session>/sg*.npz`, `<session>/agg.json`, `<session>/units.csv`
- `logs/`
