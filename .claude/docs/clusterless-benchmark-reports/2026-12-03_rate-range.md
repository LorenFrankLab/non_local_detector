# rate-range

Agent report recovered from the session transcript (agent `ae5fb261d5648f312`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/rate_range/`. 1 message(s), 2026-12-03 19:06 to 2026-12-03 19:06 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 19:06 UTC)**

## Prior 1 (rate_range): a plausible rate range per component is the wrong tool; capping each component at its own training-data maximum is a cheap fix that works

**Verdict:** a physiologically motivated per-component rate bound is **not promising**. A **data-support clamp is promising** as a cheap post-fit guard alongside the l10 smoothness prior, and is essentially the finished form. A clamp means capping each component's log rate at its own maximum over the training positions; I call this variant "trajmax" below.

The reason: the extreme rates are almost never rates the model fitted to data. They are values the rate basis produces at points the fit never saw.

### What I built (all on zephyr, CPU only, 2–4 cores at nice 19)
1. **Characterization (`char2.py`)**, no decoding.
   - Over every saved non-l10 mixture fit (75 fits, 43,370 components), each component's mean rate over the training trajectory and its peak rate at three kinds of point: training positions (what the GLM is fitted on), held-out positions, and bin centres (what non-local decoding reads).
   - Also where the peak sits: occupancy, distance to an unvisited bin, and the pilot's per-component held-out information.
   - The mean rate matches the pilot's to a relative 3e-6.
2. **Post-hoc bounds plus CPU re-decode (`capdecode.py`, `capdecode2.py`)**, using the checks agent's `decodelib` (same scoring and frozen flat as the pilot).
   - The bound is applied the same way to the bin-centre maps and to the Local state's continuous positions (`glm_rates` replaced in my process only).
   - The CPU re-decode of the unmodified model reproduces the pilot's GPU numbers exactly.
   - Spans: the full held-out fold, except sfa03, which uses the first 300 s of its 687 s fold.

### Characterization findings
- **No component ever exceeds 4.5 kHz at a training position.** Over the 43,370 components the 99.9th percentile is 541 Hz.
- **Every rate above 1e4 Hz is off the data.**
  - 366 components have such a rate somewhere. 347 of them peak in bins the animal never visited in training.
  - The 25 that peak in visited bins all sit in 1–2 edge bins of the visited region: about 3 cm from an unvisited bin, with 0.45–0.87 s of occupancy.
  - Those 25 components fire at only 230–1,570 Hz at training positions in the same bins.
  - The 694 kHz j16 case: 694 kHz at the bin centre, 275 Hz at training positions in that bin, 5 Hz at held-out positions.
- **Mechanism.** Rate maps are fitted on fine position cells, with the eigenmode basis interpolated between bin centres. A bin centre that no training sample sits close to is barely constrained, so the fit can push it up without the data seeing it.
- **These components are the Local catastrophe.** Together they carry −13.2 M nats of the pilot's per-component held-out information; components peaking below 1 kHz carry +3.0 M.
- **A smaller second class is genuinely fitted:** 1–4.5 kHz at training positions in sparsely visited bins (0.02–0.17 s), all in sfa03 at 60 µV. These look like overfits to a few spikes during a brief visit.
- **Physiology cannot separate the two.**
  - Peak-to-mean ratios of fitted maps (at training positions) are median 24, 99.9th percentile 1,890, max 9,840. Any ratio bound safe for 2-D place fields (300–1,000) leaves most of the excursions alone.
  - The number of units a component represents can only be bounded from below by its mean rate, not from above, so an "n units × ~100 Hz" bound cannot be set.

### Re-decode results (change in held-out information vs the unmodified fit, paired by cell)
11 cells: 8 catastrophic, plus healthy j16 thr100 amp probe f0, rs58 thr100 pca16 probe f0 and sfa03 thr100 amp probe f2. "Bound" for the physiological caps is max(A, R × mean rate), with A = 100 Hz.

| variant | cells | Δ info, mean ± SE (nats/s) | range | cells improved |
|---|---|---|---|---|
| trajmax (cap at training-position max) | 11 | **+4.07 ± 1.02** | +0.8 to +12.1 | 11/11 |
| physiological, R = 1000, hard | 11 | +1.65 ± 0.95 | 0 to +8.2 | 11/11 |
| physiological, R = 300, hard | 11 | +2.24 ± 1.14 | 0 to +10.1 | 11/11 |
| physiological, R = 300, soft | 8 | +4.34 ± 1.66 | −0.04 to +12.6 | 7/8 |
| occupancy-aware shrinkage, b = 0.1 s | 6 | −1.7 ± 3.8 | −13.0 to +12.8 | 2/6 |
| occupancy-aware shrinkage, b = 0.5 s | 10 | −16.5 ± 3.6 | −36.0 to −0.7 | 0/10 |
| occupancy-aware shrinkage, b = 2 s | 6 | −39.2 ± 10.2 | −72.0 to −5.2 | 0/6 |
| l10 fit, re-decoded on the same span | 8 | +8.2 | −0.03 to +20.4 | 7/8 |
| l10 fit + trajmax, vs l10 alone | 7 | −0.18 | −1.9 to +0.9 | 4/7 |

The occupancy-aware shrinkage pulls each bin's rate toward the component mean, with b seconds of pseudo-exposure.

**Local score on the negative-Local folds (nats/s):**

| cell | original | trajmax | soft R = 300 | l10 | l10 + trajmax |
|---|---|---|---|---|---|
| rs58 thr100 amp markglm f4 | −8,834 | +147 | −233 | +72 | +167 |
| rs58 thr60 amp markglm f4 | −34,740 | +246 | −1,468 | −341 | +294 |
| rs58 thr60 amp probe f4 | −887 | +347 | −48 | +364 | +426 |

- **Where the Local change comes from:** all of it is in the 9.6 s of held-out time spent in bins never visited in training, plus the 30.8 s in bins with less than 0.5 s of occupancy. In well-occupied bins the Local score is unchanged to within 0.1 nats/s.
- **Where the biggest info gains come from:** sfa03 at 60 µV, fold 0 (+8 to +12.6, from both trajmax and the physiological caps). They come through the non-local states, by clipping edge-bin rates of 1e5–2e6 Hz; Local is unchanged there.
- **trajmax and calibration:** running 95% coverage changes by 0 to +0.018, and MAP error by −1.0 to +0.1 cm.
- **The occupancy-aware shrinkage** improves Local, coverage and MAP error a lot (at b = 0.5 s on rs58: coverage 0.775 → 0.885, MAP error 9.6 → 7.5 cm) but costs information almost everywhere. That is the known trade-off where smoother maps raise the Local score but lower the full-detector score.

**Control: non-local evidence is not absorbed.**
- Ripple rows: still periods with ripple-band amplitude above mean + 3 SD (checks agent's LFP), 0.9–1.9 s per span.
- For trajmax and the physiological caps, P(non-local) changes by at most 0.009 at ripples and 0.01 in still periods.
- 98–100% of the original non-local events (P > 0.8 for at least 40 ms) are kept, and the per-row correlation with the original is at least 0.988.
- trajmax raises running P(non-local) by 0.01–0.03, with MAP error equal or better.
- The occupancy-aware shrinkage at b ≥ 0.5 s loses 8–23% of non-local events (correlation 0.80–0.93).

### The full version
- **What:** at the end of the fit, store per component `log_rate_cap_k` = its largest fitted log rate over fit cells with positive exposure (optionally plus a small margin such as log 2).
- **Where it is applied:** `min(log rate, cap)` on `log_rate_maps` before `summed_ground_process_intensity` is formed, and at the Local `glm_rates` call sites.
- **Where in the code:**
  - Compute and store the caps in `fit_clusterless_probe_mixture_encoding_model` (`clusterless_probe_mixture.py`, around lines 3335–3395) and `fit_clusterless_mark_glm_encoding_model` (`clusterless_mark_glm.py`, around 851–877).
  - Apply them through an optional log-cap argument to the Local `glm_rates` calls in both predict functions (around 3940/4000 and 1339/1374 on main).
- **Cost:** no refit, and essentially free at predict time. Because it is post-fit, these post-hoc decodes already are the full version.
- **Relation to l10:** l10 remains the larger information gain in 2-D (+8 vs +4). The clamp removes the unvisited-bin Local failures that l10 leaves; l10 still shows 1e4–1e5 Hz in unvisited bins on rs58.
- **In-fit alternative:** a hinge penalty on bin-centre log rates above the cap in the damped-Newton rate-map step. That needs GPU refits, and is only worth trying if clamp + l10 still leaves catastrophic folds.
- **Physiological bound:** not recommended. The soft R = 300 version is the only one that reaches the fitted 1–4.5 kHz sparse-occupancy overfits, but it is not consistently better than trajmax and its parameter has no defensible physiological value.

### Next decisive test and cost
- Run trajmax on every pilot mixture fit (75 non-l10 + 72 l10) and confirm zero catastrophic flags and the paired information change. The pilot's GPU numbers serve as the unmodified baseline, so each fit needs one decode.
- Cost: about 2.5 h on one GPU, or about 25 h on 2 CPU cores (j16 decodes take about 30 min each on CPU).
- Separately, the pilot's catastrophic flag (`max_rate_visited_hz` in `evaluate2.py`) reads bin centres, so it measures extrapolation rather than fitted rates. I told the pilot agent; it will note this in PILOT.md.

### Caveats
- sfa03 cells were decoded on 300 s spans; comparisons within a cell are paired on the same span.
- j16 thr60 amp probe f4 has no capped decode. A same-basename output collision with rs58's cell made it skip; I fixed it with per-dataset subdirectories and then dropped the cell for time.
- j16 thr60 pca16 f2 has only the R = 1000 hard cap, which leaves info unchanged (222.6); there was no orig re-decode, so it is not in the table.
- The l10 characterization was not run (stopped to free cores); the l10 re-decodes cover its question.
- Ripple-time evidence is only 1–2 s per span.

### Files
`REPORT.md` was not written: the tool policy blocks report files from subagents, so this message is the report. Everything is under `/cumulus/edeno/lowocc/benchmark/priors/rate_range/`:
- **Tables:**
  - `out/char_main_summary.txt`
  - `out/decode_summary.txt`
  - `out/rowsplit.txt`
  - `out/pnlcheck.txt`
- **Data:**
  - `out/char_main.npz`
  - `out/decode/<dataset>/<cell>__<variant>.{json,npz}`
  - reproduction check in `out/decode_check/`
- **Figures:**
  - `figs/char_main.png`
  - `figs/decode_summary.png`
- **Scripts:**
  - `char2.py`
  - `summarize_char.py`
  - `capdecode.py`
  - `capdecode2.py`
  - `summarize_decode.py`
  - `rowsplit.py`
  - `pnlcheck.py`
  - `plot_decode.py`
  - queue scripts `qA.sh`–`qF.sh`
  - logs in `logs/`

The tmux session `prior_rate_range` is closed and no jobs are running. No package edits, commits, GPU use or writes outside my directory.
