# Does lambda_dup absorb genuine close pairs from different neurons? Agent report (2026-12-08)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/history_terms_dup_check/` (breeze). CPU only (cores 60-63, nice 19,
ionice idle, JAX_PLATFORMS=cpu). No GPU, no zephyr, no Spyglass, no git, nothing in `history_terms/` changed.
Rule: `RULE.md` (written 18:50 PST, before the deciding simulations). Full tables: `out/RESULTS_DRAFT.md`,
`out/verdict.json`. Runner/relaunch: `STATUS.md`.

## Verdict
**Unsafe as fitted.** In the faithful (clip-level) simulation the duplicate term explains away 14-53% of genuine
second-neuron spikes (rule threshold 25%, or half the true-duplicate rate), on every simulated shank with at least one
parameter set. On real RS58 data, chance-dominated shanks absorb far more close pairs than there are true duplicates.
None of the restrictions I tested (per-shank pi, per-component pi, a template-residual gate) fixes it under the rule.
The restriction that would separate the two cases is a different model of the second detection, not a narrower mark
kernel (see "What would separate them").

## Two facts that change the question (measured from the pipeline and the data)
1. **The detector only lets the kernel see far pairs.** Detection is SpikeInterface locally exclusive, sweep
   int(0.1 ms x 29959 Hz) = 2 samples, radius 100 um (`extract/detection.py`, `resolved.json`). Two detections on a
   shank 1-2 samples apart must therefore have peak channels >= 100 um apart, and same-sample detections are collapsed
   into one row. Measured: no near (< 100 um) pairs at lags 0-2 on any shank of either session.
   So units with similar templates (same peak region) that co-fire within 2 samples give **one** detection: the
   detector merges them before the model sees them. Injection confirms it: B = A + delta noise SD (delta 0-4,
   0.3-3 uV RMS) co-firing at lag 0-2 gave a separate second detection in 0-5% of 450-600 injections per cell (RS58,
   SFA03 sg2); where SFA03 sg5 gave ~40%, it was the summed waveform's own distant footprint trough, not B's.
2. **The two detections of a close pair share one clip.** pca16 is a linear map of the whole-shank clip
   (s-14..s+13, every channel). Measured on every real close pair of both sessions: the second clip equals the first
   shifted by the lag, max difference 0.000 uV. So the two marks differ only by a 1-2 sample shift of the same trace,
   **whether one neuron or two produced them**. Template distance between the two units does not enter. The mark
   distance is set by lag and amplitude: real lag-1 pairs median 4.3 (RS58) / 4.7 (SFA03) whitened units, lag-2
   13.0 / 10.1; absorbed pairs have smaller parents (median 69-70 uV vs 76-79 uV not absorbed).
   Consequence: the kernel N(m; m_parent, s_dup^2 W^-2) separates **lag 1 near-threshold pairs from the rest**, not
   copies from independent spikes.

## Real data (measured; fold-0 dup fits of history_terms; held-out span; all spikes for lag histograms)
Absorbed = occupancy-averaged weight on lambda_dup > 0.5.

| session (main shanks) | held-out close pairs absorbed, lag 1 | lag 2 |
|---|---|---|
| RS58 (pi_dup 0.0085, s_dup 1.01) | 76% (6063 / 7968) | 7% (246 / 3376) |
| SFA03 CA1, excl. sg14/15 (pi_dup 0.0188, s_dup 0.71) | 58% (11110 / 19273) | 17% (1102 / 6432) |
| SFA03 sg14/15 (mains, reported separately) | 79% (6485 / 8195) | 53% (270 / 514) |

- **Lags.** True duplicates appear only as an excess of far pairs at lag 1 (some at lag 2) over the chance rate.
  RS58 shows clean flat far-pair counts from lag 3 to 30 on most shanks, so chance is well defined.
  Simulation check of the chance baseline (truth known): different-event far pairs at lag 2 run at 84-139% of the
  lags 3-8 rate (lag 1: 129-236%), so the lags 3-8 baseline tends to under-state the genuine pairs at lags 1-2 and the
  lower bounds below are conservative.
- **Chance-dominated RS58 shanks absorb genuine pairs.** Examples (lag 1, held-out): sg2 57% absorbed while the lag-1
  excess is 11-23% of pairs, so 60-81% of the absorbed lag-1 pairs must be genuine coincidences (under the three
  chance estimates: lags 3-8, lags 10-30, lag-2 count); sg5 47% absorbed, excess 23-33%, 31-52% must be genuine;
  sg9 54-77%, sg10 35-64%. Dup-rich shanks (sg3, sg6: excess 73-90%) are mostly true duplicates (6-25% genuine).
- **Pre-stated real-data rule (pooled, assumes every true duplicate is absorbed, needs >10% under both baselines):
  not triggered.** RS58: at least 16% (lags 3-8 baseline) / 7% (lags 10-30) of absorbed pairs are genuine; SFA03
  main: 13% / 1%. The SFA03 bound is weak because its far-pair counts fall steeply from lag 3 to 30 (and sg1 has a
  huge lag 6-7 peak, 32,804 pairs), so neither baseline is clean there.
- **What the pairs look like.** Second/parent amplitude ratio median 1.00 on every shank (5-95%: about 0.5-1.8) with
  peak channels 104-640 um apart: like independent spikes on chance-dominated shanks; on dup-rich shanks (RS58 sg3,
  sg6; SFA03 sg8, sg12, sg14, sg15) the ratio is tight (0.9-1.1), the distance is one fixed value (e.g. sg6 104 um,
  sg12 160 um) and the second trough is explained by the parent's own template (share of pairs with a residual
  trough < -30 uV: 3-26% vs 45-64% on chance-dominated shanks). The excluded SFA03 sg14/15 look like copies
  (sg14 1080 um apart, ratio 0.9-1.1, residual < -30 uV in 3-7%).

## Simulation (deciding): clip-level resimulation of real shanks (measured)
Real component templates (mean clips), real noise bank, the extraction code's own detector, exact pca16 map
(rel. residual 1e-5), stored mixture and rate maps, real trajectory, 600 s, rates scaled to match the real detection
count (ratio 0.98-1.02). lambda_dup fitted on the simulated first half as the study fits it ("sim fit"), and also
scored with the real fold-0 parameters ("real fit"). Held-out second half. 95% Wilson intervals.

| shank | params | genuine 2nd-neuron spikes absorbed | true duplicates absorbed | window log score dup - base, windows with a genuine pair |
|---|---|---|---|---|
| RS58 sg5 | sim fit (pi 0.0073, s 1.91) | 47% (43-50%) n 617 | 88% n 200 | -0.016 (-0.058, +0.028) |
| RS58 sg5 | real fit | 14% (12-17%) | 12% | -0.016 (-0.029, -0.003) |
| RS58 sg6 | sim fit (0.047, 0.82) | 47% (44-50%) n 1072 | 91% n 3387 | +0.055 (+0.019, +0.092) |
| RS58 sg6 | real fit | 53% (50-56%) | 94% | +0.055 (+0.012, +0.100) |
| SFA03 sg2 | sim fit (0.0081, 0.97) | 34% (26-42%) n 127 | 94% n 34 | +0.065 (-0.020, +0.151) |
| SFA03 sg2 | real fit | 20% (14-27%) | 74% | +0.059 (-0.018, +0.134) |
| SFA03 sg5 | sim fit (0.021, 0.80) | 28% (22-36%) n 172 | 47% n 780 | -0.017 (-0.073, +0.034) |
| SFA03 sg5 | real fit | 27% (21-34%) | 45% | -0.015 (-0.071, +0.036) |

- Under RULE.md every shank triggers "unsafe" with at least one parameter set (>= 25% absorbed, or >= half the true
  duplicates' rate, or a worse window score; RS58 sg5 real fit triggers the last). Nowhere is it "safe".
- Lag: genuine absorption is a lag-1 effect (26-82% at lag 1, 0-9% at lag 2), as on real data.
- 94-99% of the absorbed genuine events are strict (the parent's own template is shallower than -30 uV at the second
  trough), so this is not label noise.
- Information: per-spike position-evidence range of genuine second spikes drops 4.6 -> 2.5 nats (RS58 sg5, sim fit),
  3.9 -> 1.8 (sg6, real fit). The base model does carry some second-unit identity in those marks (responsibility of the
  true second unit 0.14-0.22 vs 0.04-0.09 for the first). Window decoding is pulled away from the second unit's field
  relative to the first's on RS58 (d log posterior, fields > 20 cm apart: -0.07 to -0.15 nats per affected window),
  ~0 on SFA03. Window log score effects are small and mixed in sign (above): measured information loss is real but
  small per window; the rule trips on absorption, not on decoding.
- Realism (inferred limits): simulated close-pair share 1.3% / 6% / 1% / 4% vs real 1.8% / 5.1% / 1.1% / 3.4%; true
  duplicates on RS58 sg5 have larger mark distances in simulation (median 8.2) than real lag-1 pairs (7.3 all, 3.4
  absorbed), which is why the real narrow kernel absorbs few of them there.

## Mark-space simulation (the study's simulator extended as briefed; reported, not deciding)
Independent mark noise per spike (not how the real pipeline works, see fact 2). Unit B co-fires with A (5% of A spikes,
lag 0/1/2), true duplicates 5%. Fitted pi_dup 0.011 (true 0.011), s_dup 0.71-0.72.

| template distance (noise SD) | 0 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| genuine absorbed, lag 0 / 1 / 2 | 36/38/28% | 34/41/30% | 31/38/31% | 25/29/24% | 4/6/9% |
| true duplicates absorbed | 100% | 100% | 100% | 100% | 100% |

Even with independent noise, pairs within 2 noise SD are absorbed at 25-41%. In the real pipeline the marks are shared,
so this axis does not protect anything.

## What would separate them (described, not implemented)
- **Tested and insufficient** (`out/RESULTS_DRAFT.md`, restriction tables): a per-shank pi, a per-parent-component pi
  (excess over chance, shrunk) and a residual-trough gate (no copy if the second trough is > 30 uV deeper than the
  parent's own template predicts). Changing pi barely matters: at lag 1 the kernel density at a near-identical mark
  dwarfs the mixture density, so w saturates near 1 for any plausible pi. The gate helps most (RS58 sg5 real fit
  14% -> 6%; sg6 53% -> 30%; real RS58 absorbed 6309 -> 4907, under the 5320 expected copies) but does not meet the
  rule on every shank.
- **Recommended model change (inferred from the two facts above).** Because a detection 1-2 samples after another
  shares its clip, its mark carries no new identity in either case. Score it the same way under both explanations:
  - drop the separate mark density for that detection and use the same shared-window kernel in both terms;
  - copy: intensity pi_k(c, lag), a learned propensity of parent component k to produce a second trough at channel
    offset c and lag;
  - genuine: sum_j lambda_j(x) p_j(c), the chance that some unit fires with its peak at channel c in that sample,
    with p_j(c) the units' peak-channel distributions.
  Then w_dup = pi_k(c, lag) / (pi_k(c, lag) + sum_j lambda_j(x) p_j(c) dt). It is decided by the excess over chance,
  the only signal that identifies copies here. Genuine pairs keep position evidence through lambda_j(x), and nothing
  is merged or dropped. Fit pi_k(c, lag) by ML with shrinkage. The data support it: copies concentrate at one channel
  offset and lag per shank (sg6 104 um, sg12 160 um, sg14 1080 um), while chance pairs spread.
  Not tested: it needs per-unit channel distributions and a likelihood change.

## Measured vs inferred
- Measured: detector constraints (code + zero near pairs at lags 0-2); shared clips (0.000 uV); lag histograms,
  absorption by lag, descriptors, lower bounds; all simulation and injection numbers.
- Inferred: that real chance-level far pairs at lag 1 are different neurons (independent detections; refractoriness
  excludes the same neuron, but a neuron + noise/hash is possible); that the shared-window model above would fix it;
  simulation realism beyond the listed checks.

## Caveats
- The simulated units are mixture components (about 2.4 per unit) firing at integer samples with mean-clip waveforms
  (no sub-sample jitter, no amplitude variability). The noise is concatenated 90-sample bank windows.
- Detection in the simulation uses only the clip channels (real RS58 detection also used dropped channels).
- "Genuine" in the simulation includes events whose second trough is B's plus a share of A's footprint (strict label
  covers 94-99%).
- SFA03 real-data baselines are unreliable (steeply falling far-pair counts at lags 3-30; sg1 lag 6-7 peak).
- 4 simulated shanks, one seed, 600 s each; SFA03 genuine n is small (127-172).

## Files
- `RULE.md`, `STATUS.md`, `AGENT_REPORT.md`
- `scripts/`: real_pairs.py, sim_clips.py, sim_markspace.py, tables.py, run_all.sh, env.sh (plus exploration helpers
  explore_lags.py, peek_*.py and one-off patch_*.py edits)
- `out/RESULTS_DRAFT.md`, `out/verdict.json`, `out/real/{rs58,sfa03}_f0_{summary.json,pairs.npz}`,
  `out/sim_clips/<shank>{.json,_pairs.npz,_close_held.npz}`, `out/sim_markspace/delta_*.json`
- Logs: `logs/run_all.log`, `logs/<step>.log`
