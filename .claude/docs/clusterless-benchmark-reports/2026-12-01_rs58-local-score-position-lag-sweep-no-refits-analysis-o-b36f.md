# rs58-local-score-position-lag-sweep-no-refits-analysis-o-b36f

Agent report recovered from the session transcript (agent `ab36f82739c98d09a`). 1 message(s), 2026-12-01 17:42 to 2026-12-01 17:42 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 17:42 UTC)**

## RS58 Local-score position-lag sweep (no refits, analysis only)

**Short answer:** a fixed position offset does not explain why the Local score prefers smoother maps during running. Shifting the position by the best fixed time or distance helps very little, and it leaves the smoother maps' advantage exactly where it was. A follow-up I added beyond the brief points elsewhere: the represented position seems to wander a few cm around the tracked position, holding a given offset for about 20–50 ms. Once the baseline is allowed that kind of offset, most of the smoother maps' running advantage goes away.

All work was on breeze only, on GPUs 7–9, which were idle when I checked right before launch. Three tmux queues ran (`lagsweep_A/B/C`) and have all finished. No library code was changed and nothing was pushed or posted. Other people's scripts were copied, not modified.

### Method and τ=0 reproduction
- **Script:** `lagsweep.py` copies `heldshank.py` lines 21–171 word for word: data loading, `run_args`, `frozen_flat`, shrinkage from `verified/rescore.py`, and variant loading.
- **Scoring:** the Local log likelihood of each variant and of its own frozen flat, computed by calling the detector's likelihood function directly. It uses the same encoding kwargs, execution settings and `mark_reference` the detector passes, with `is_local=True`, one shank at a time.
- **Time lag τ:** bin and spike at time s are scored at x(s+τ). The position array on the harness's 2 ms grid is rebuilt by the same linear interpolation from tracking times, so the likelihood interpolates at bin centres and spike times exactly as at τ=0.
- **Direction-aware shift d:** score at x(t′), where path length S(t′) = S(t) + d, with S the integral of the harness speed. This moves along the animal's own path, so corners and turnarounds are handled.
- **Grids:** τ ∈ {−200, −150, −100, −75, −50, −25, −10, 0, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 100, 150, 200} ms and d ∈ {−10, −8, −6, −4, −2, −1, −0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10} cm. The extra fine points are additions to your grid.
- **Speed classes:** run > 10, 2–10, ≤ 2 cm/s. Scores are nats per second spent in the class.
- **Reproduction (confirmed, all 18 variant-folds):**
  - `predict()` at τ=0 matches the archived Local score to ≤ 3e-5 nats/s (exactly 0 for all but the shrinkage fits).
  - Per-bin values are bit-identical to the held-shank outputs.
  - The direct call matches `predict` exactly (max diff 0).
  - Summing shank by shank gives the archived score to within 0.001 nats/s (float32 summation).
  - Running τ=0 values match the held-shank speed table, e.g. f0 base 309.05.
  - The frozen flat's Local score does not depend on position: its sum is identical across every shift.

### (1) Best fixed shift, running (> 10 cm/s)
Running Local vs own flat, nats/s, τ in ms:

| fold variant | τ=−50 | τ=−25 | τ=0 | τ=+25 | τ=+50 | τ=+100 | best τ | gain ± SE |
|---|---|---|---|---|---|---|---|---|
| f0 base | 286.7 | 300.2 | 309.0 | 313.1 | 310.1 | 285.4 | +30 | +4.1 ± 1.9 |
| f0 shrink0.9 | 300.3 | 312.6 | 320.7 | 324.4 | 321.7 | 299.5 | +30 | +3.8 ± 1.7 |
| f0 wm3_10 | 328.3 | 340.3 | 347.7 | 350.6 | 348.8 | 331.2 | +25 | +2.9 ± 0.9 |
| f1 base | 315.6 | 328.5 | 334.1 | 333.6 | 327.6 | 300.1 | +10 | +0.4 ± 0.6 |
| f1 wm3_10 | 357.3 | 368.6 | 374.2 | 374.7 | 369.9 | 345.3 | +15 | +0.7 ± 0.5 |
| f2 base | 245.1 | 256.9 | 264.2 | 265.5 | 262.0 | 239.7 | +20 | +1.6 ± 0.9 |
| f3 base | 298.8 | 309.0 | 314.0 | 315.0 | 310.2 | 286.2 | +20 | +1.2 ± 1.5 |
| f4 base | 250.6 | 257.5 | 260.8 | 260.4 | 257.0 | 238.3 | +10 | +0.2 ± 0.5 |

SE is a 10 s block standard error. The full 21-point curves for every variant and class are in `tables.txt`.

- **Best τ:** +10 to +30 ms in every fold and variant (refined peak 8–29 ms).
- **Best d:** +0.5 to +1 cm (refined 0.3–1.2 cm).
- **Gain over zero:** at most +4.5 nats/s, about 1% of a running score near 260–375 nats/s. Only fold 0 is about 2 SE; the other folds are within noise.

### (2) Smoother vs baseline at matched best lags (confirmed): the advantage does not shrink

| fold | variant − base at τ=0 | at the baseline's best τ | own best vs base's best |
|---|---|---|---|
| f0 | shrink +11.6, wm3_10 +38.7, wm3_20 +39.4 | +11.3, +37.4, +37.6 | +11.3, +37.4, +37.6 |
| f1 | shrink +8.2, wm3_10 +40.1, wm3_20 +37.0 | +8.2, +40.4, +37.4 | +8.2, +40.4, +37.7 |
| f2–f4 | shrink +11.9 / +9.5 / +13.5 | essentially unchanged | essentially unchanged |

- All changes are under 1.8 nats/s; the distance shift gives the same picture.
- The smoother maps have the same best lag as the baseline. Their curves are just flatter (f0 at τ=−200 ms: base 131.5, wm3_20 210.7).

### (3) Consistency
- **Sign:** positive in all 5 folds (best τ +10 to +30 ms). Spikes slightly lead the tracked position; no evidence of tracking lag.
- **Size:** fold 0 shows the largest gain; folds 1 and 4 are near zero.
- **Per shank** (baseline, best τ): positive in 10/11, 7/11, 9/11, 9/11 and 7/11 shanks for folds 0–4. Every per-shank gain is ≤ 1.5 nats/s, so this is mostly noise.
- **By speed within running:** the best τ falls with speed (roughly 15–110 ms at 10–25 cm/s, 23–41 ms at 25–50, about 0 above 50). The best d is about 1–1.5 cm at 25–50 cm/s and about 0 above 50. It looks more like a small fixed distance than a fixed time, but either way it is tiny.
- **Other classes:**
  - Immobile: flat in τ, gain under 1 nat/s.
  - Distance shifts during immobility are meaningless, because path-length shifts there reach seconds.
  - 2–10 cm/s: best d is +1.5 cm with a gain of about 6–12 nats/s in folds 0–1.

### Follow-up I added: a position that wanders around zero rather than a fixed offset
Because a fixed shift explains nothing, I tested an offset that varies over time, using the per-bin outputs already saved (no extra GPU work). The score is `log Σ_i w_i exp(Σ_{t∈window}[LL_V,t(d_i) − LL_F,t])`. Weights w ∝ N(d; 0, σ) over the d grid, with one d shared by every bin in a window of length W. The prior is fixed with no fitted parameters, so it is a proper likelihood. Windows contain running bins only.

Results for fold 0 (folds 1–4 look the same; `tables_jitter*.txt`):
- **Baseline gain over σ=0 with σ=4 cm:**

  | W | 2 ms | 20 ms | 50 ms | 126 ms | 250 ms | 500 ms |
  |---|---|---|---|---|---|---|
  | gain (nats/s) | +74 | +91 | +88 | +63 | +46 | +28 |

  Pure per-spike blurring of the maps would lose gain as windows lengthen. Here the gain *peaks* at 20–50 ms windows, so it comes from an offset that holds for tens of ms and changes within about 100–250 ms.
- **Smoother − base at W = 20/50 ms, σ=4:**
  - shrink: −1.5 / +0.5 (was +11.6)
  - wm3_10: +1.7 / +7.8 (was +38.7)
  - wm3_20: −7.9 / −0.6 (was +39.4)

  Fold 1 is similar (wm3_10 +1.6 / +10.2 from +40.1), and shrinkage in folds 2–4 drops to −3.3 to +4.0.
- **Long windows:** at 126–500 ms the smoother advantage comes back (+17 to +44), consistent with one constant offset being unable to follow it over that long.
- **Optimal spread:** σ ≈ 2–4 cm, which matches the earlier finding that real sweeps are only 1–5 cm.

### My reading
- **Confirmed:** the running preference for smoother maps is **not** a fixed position-offset artefact. That covers both tracking lag and a constant lead along the direction of travel.
- **Suspicion, well supported but not proven:** it is mostly an offset artefact of a time-varying kind. During running, the represented position departs from the tracked one by a few cm, consistently for about 20–50 ms at a time. Flatter maps absorb that in the Local score; the sharp baseline wins once it is given that offset. This matches the hypothesis that sharp maps follow it through the non-local continuous state.
  - The time scale fits theta sweeps.
  - But I had no LFP, so I cannot tie it to theta phase. Tracking error that lasts tens of ms is not ruled out.
  - The shift is along the trajectory only (1-D); sideways (2-D) offsets were not tested.
  - The window test does not distinguish shared from per-shank displacement, since most 2 ms bins have at most one spike.
- **Next test that would settle it:** score the same mixture with the window locked to theta phase, using hippocampal LFP theta, on these same per-bin outputs.

### Side note (not fixed)
`heldshank/job.sh`, and my copy `lagsweep/job.sh`, log `rc=$?` after a `$(date)` substitution, so `progress.log` always shows rc=0, even for crashed runs. I checked completion by the "done" line in each log instead.

### Files
Everything is in `/cumulus/edeno/lowocc/pr271/lagsweep/` on breeze:
- `lagsweep.py`, `job.sh`, `queue.sh`, `qA.txt`, `qB.txt`, `qC.txt`
- `out/f{fold}_{variant}.npz` and `.log`: per-bin V and flat Local for every shift, per-shank sums by speed class, and the reproduction lines (835 MB total). `out/smoke_f0_base.*` is the first test run on the coarser grid.
- `analyze.py` → `tables.txt` (all curves, matched-lag comparisons, gains with SE, speed sub-bins, per-shank results)
- `jitter.py` / `jitter_tau.py` / `jitter_block.py` → `tables_jitter.txt` / `tables_jitter_tau.txt` / `tables_jitter_block.txt`
- `heldshank_copy.py`: an unmodified copy of the source script
