# Gain or shape: what kind of within-session change do the probe-mixture rate maps show? (2026-12-13)

Study folder on breeze: `/cumulus/edeno/lowocc/benchmark/priors/gain_or_shape/` (`RULE.md`, hash verified;
`RULE_ADDENDUM.md` items 1-17; scripted tables in `out/RESULTS_DRAFT.md`, `out/verdict.json`, `out/SIM_RESULTS.md`).
Stored fits: pca16 probe_l10 K=64, 60 uV, RS58 (`rs58_06_r3`) and SFA03 CA1 (`sfa03_0904_08_r4_ca1`), folds 0, 2 and 4,
training data only. No decode, no held-out score, no GPU.

All costs below are **labels-known, in-sample** costs in nats/s, summed over the kept components of all shanks. They
are upper bounds on what any decoder could gain. The soft counts come from responsibilities computed under the static
maps, so change in the relative rate of components whose marks overlap is understated. The companion study
`priors/mixing_information/` (its `out/RESULTS_DRAFT.md`) puts the spike-weighted joint ambiguity at 0.302 for RS58 and
0.356 for SFA03 CA1, so the overlap is substantial.

## Verdicts (pre-stated readings, folds 0/2/4 pooled)

| reading | RS58 | SFA03 CA1 | general (both must agree) |
|---|---|---|---|
| 1. Shape change present (contiguous shape > static-null p97.5; with reading 5 flagged, also > interleaved by more than the null spread) | **present** (vs null: yes; vs interleaved: yes) | **present** (vs null: yes; vs interleaved: yes) | **present** |
| 2. Excess shape cost (contiguous - null mean); worth modelling if >= 5 on both | **+8.86 nats/s** | **+22.45 nats/s** | **"worth modelling" by the rule** (see the caveat below) |
| 3. Share shape / (shape + gain), null subtracted | **0.61, mostly shape** | **0.68, mostly shape** | **mostly shape** |
| 4. Early or steady (first consecutive-group shape cost >= 2 x last) | **not early**: 258.8 vs 182.5 (folds 0, 2, 4 eligible) | **not early**: 137.5 vs 144.5 (folds 2, 4 eligible) | **steady** |
| 5. Pipeline check: interleaved inside the static null's range | **no, above** (53.2 vs p97.5 48.0) | **no, above** (29.4 vs p97.5 13.6) | **above on both sessions** |

The caveat on reading 2 is that reading 5 failed on both sessions, and by a wide margin. With time order destroyed,
the interleaved grouping already sits 5.4 nats/s (RS58) and 15.9 nats/s (SFA03) above the Poisson null. So the real
soft counts are over-dispersed relative to Poisson, or the maps change on time scales shorter than a group, or both.
The rule makes only reading 1 against the interleaved version, and reading 1 still passes. Most of reading 2's excess,
however, is the same excess the interleaved version shows:

| session | contiguous - interleaved, shape (nats/s) | contiguous - interleaved, gain (nats/s) | share shape against the interleaved reference |
|---|---|---|---|
| RS58 | +3.51 | +3.93 | 0.47 |
| SFA03 CA1 | +6.54 | +7.14 | 0.48 |

Measured against the interleaved reference rather than the Poisson null, RS58 falls in the rule's "undecided" band
(2 to 5 nats/s) and SFA03 stays above 5. Gain and shape then contribute about equally on both sessions (a share of
about 0.47, "mixed" by reading 3's thresholds). This interleaved-referenced reading was not pre-stated; it is reported
as a qualification, not as a verdict.

## Supporting tables

### Costs, pooled and per fold (nats/s; null: 20 draws, mean (SD) [p2.5, p97.5])

| set | version | total | gain | shape |
|---|---|---|---|---|
| RS58 pooled | contiguous | 63.26 | 6.53 | 56.73 |
| RS58 pooled | interleaved | 55.83 | 2.60 | 53.23 |
| RS58 pooled | static null | 48.80 (0.09) | 0.92 (0.02) [0.89, 0.96] | 47.87 (0.09) [47.74, 48.04] |
| RS58 fold 0 | contiguous / interleaved / null mean | 60.51 / 52.41 / 49.94 | 6.59 / 1.80 / 0.93 | 53.92 / 50.61 / 49.00 |
| RS58 fold 2 | contiguous / interleaved / null mean | 67.47 / 59.00 / 47.82 | 7.98 / 2.99 / 0.90 | 59.49 / 56.02 / 46.92 |
| RS58 fold 4 | contiguous / interleaved / null mean | 61.81 / 56.07 / 48.63 | 5.02 / 3.02 / 0.93 | 56.79 / 53.05 / 47.70 |
| SFA03 pooled | contiguous | 46.64 | 10.66 | 35.98 |
| SFA03 pooled | interleaved | 32.96 | 3.52 | 29.45 |
| SFA03 pooled | static null | 13.85 (0.03) | 0.32 (0.01) [0.31, 0.33] | 13.53 (0.03) [13.50, 13.58] |
| SFA03 fold 0 | contiguous / interleaved / null mean | 40.81 / 33.23 / 13.09 | 8.00 / 3.11 / 0.33 | 32.81 / 30.11 / 12.76 |
| SFA03 fold 2 | contiguous / interleaved / null mean | 51.20 / 35.28 / 14.10 | 12.06 / 5.18 / 0.32 | 39.14 / 30.10 / 13.78 |
| SFA03 fold 4 | contiguous / interleaved / null mean | 47.93 / 30.39 / 14.38 | 11.92 / 2.27 / 0.31 | 36.01 / 28.12 / 14.06 |

- Contiguous exceeds interleaved for shape and for gain in every fold of both sessions (6 of 6).
- Monte Carlo error of the pooled null shape cost: SE of the mean 0.021 (RS58) and 0.006 (SFA03); bootstrap SE of
  the 97.5th percentile 0.046 and 0.005 nats/s. These are negligible against every threshold. The contiguous and
  interleaved values are exact functions of the stored statistics.
- Components kept (at least 50 soft spikes in every contiguous and interleaved group): RS58 666, 668 and 672 of
  703-704, holding 99.8% of soft spikes; SFA03 736, 729 and 730 of 879-887, holding 98.7-99.0%.

### Is the excess carried by a few components? (spot check)

- The top 10 components carry 5% of the summed contiguous shape cost in each RS58 fold and 9-11% in SFA03.
- SFA03 fold 2: 93% of kept components have an interleaved shape cost above their own null mean, and 80% of
  the interleaved-minus-null excess comes from 271 of 729 components. RS58 fold 2: 66% of components are above
  their null mean, and 80% of the excess comes from 104 of 668.
- The contiguous-minus-interleaved excess is concentrated more in high-rate components in SFA03 (4.8 of 9.0 nats/s
  in the top rate quartile). In RS58 it sits in the lower-rate half (2.9 of 3.5 nats/s).
- Typical largest components: weighted SD of the log-map change of 0.3-1.4 nats over the group, with group-mean
  log gains from 0 to -0.8. A median component has an SD of 0.24-0.69 nats and a shape cost of 0.03-0.08
  nats/s, 0.9-3.4 times its own null mean.

### The static refit reproduces the stored coefficients

The rule defines the static map as the refit on all training blocks (the package's `_fit_poisson_regressions`, the
objective of `fit_prepared_rate_maps`, warm start at the stored coefficients). It reproduces the stored maps closely:

| session | fold | median / 90% / max per component of the nu-weighted mean abs change in log map (nats) | cost of the refit against the stored map (nats/s) |
|---|---|---|---|
| RS58 | 0 / 2 / 4 | 0.0011 / 0.0049 / 0.025; 0.0012 / 0.0054 / 0.032; 0.0010 / 0.0044 / 0.039 | 0.019; 0.026; 0.021 |
| SFA03 | 0 / 2 / 4 | 0.0012 / 0.0053 / 0.031; 0.0014 / 0.0059 / 0.037; 0.0010 / 0.0049 / 0.043 | 0.012; 0.018; 0.012 |

The maximum absolute coefficient change is 0.21-1.05, on poorly constrained coefficients. In log-map terms it is at
most 0.65 nats at any cell. The earlier study's own static refit (`timevarying_rates/.../fits/static.npy`, GPU) agrees
with this CPU refit to 6e-5 in coefficients (RS58 fold 2).

### Time course (reading 4 and the descriptive version)

The rule compares raw consecutive-group costs, and those are dominated by the expected cost of comparing two
quarter-data maps under no change (null means of 145-200 nats/s on RS58 and 50-80 on SFA03). That term is an offset,
not scatter: over the 20 null draws each consecutive-group cost has an SD of 0.7-1.9 nats/s on RS58 and 0.3-1.3 on
SFA03. With the null mean subtracted (descriptive, not a reading):

| session | fold (first group start) | excess of consecutive-group shape cost over its null mean, in time order (nats/s) |
|---|---|---|
| RS58 | 0 (242 s) | 0->1 +27, 1->2 +18, 2->3 +12 |
| RS58 | 2 (0 s; gap between groups 1 and 2) | 0->1 +140, 2->3 +10 |
| RS58 | 4 (0 s) | 0->1 +138, 1->2 +21, 2->3 +7 |
| SFA03 | 0 (687 s, not eligible) | 0->1 +116, 1->2 +95, 2->3 +103 |
| SFA03 | 2 (0 s) | 0->1 +84, 2->3 +95 |
| SFA03 | 4 (0 s) | 0->1 +86, 1->2 +113, 2->3 +75 |

On RS58, the change between the first two 4-minute groups is, in excess terms, 7-21 times every later transition in
both folds that start at the session start. On SFA03 the change is steady across the session. The rule's raw
comparison reads "not early" for RS58 because the no-change offset (~150-200 nats/s) is in both the first and the
last cost and hides the difference. Two limits on the RS58 observation: folds 2 and 4 share the same first eight
minutes of training data, so this is one observation and not two; and the Poisson null is too low for these data
(reading 5), so the later transitions (+7 to +27) are the fairer reference for the first one. The raw cost against
group separation shows no consistent growth on either session (`out/RESULTS_DRAFT.md`, time-course table).

### Centroid shift and change of RMS radius (cell positions recovered exactly)

| session | contiguous shift, median (cm) | interleaved | null mean | contiguous abs change of RMS radius, median (cm) | interleaved | null mean |
|---|---|---|---|---|---|---|
| RS58, folds 0/2/4 | 1.59 / 1.87 / 1.66 | 1.45 / 1.57 / 1.65 | 1.27-1.29 | 0.49 / 0.70 / 0.70 | 0.47 / 0.61 / 0.65 | 0.42-0.48 |
| SFA03, folds 0/2/4 | 3.64 / 4.24 / 3.61 | 2.72 / 3.24 / 2.72 | 1.90-2.09 | 2.12 / 2.45 / 2.61 | 1.30 / 1.49 / 1.56 | 1.09-1.15 |

The movements are small: excess centroid shifts of about 0.3-0.6 cm on RS58 and 1.5-2.2 cm on SFA03 against a 10 cm
prior. They have the same ordering (contiguous > interleaved > null) as the costs.

## Simulation validation (passed before any real-data number)

These are the earlier study's stored scenarios (RS58 trajectory, electrodes 0 and 1, 128 components, folds 0 and 2),
run through the same code with 20 null draws. Pass criteria are in addendum item 15.

| scenario | contiguous shape | interleaved shape | null shape mean [p97.5] | contiguous gain | null gain p97.5 | oracle (planted) gain / shape | result |
|---|---|---|---|---|---|---|---|
| null | 5.16 | 5.16 | 5.88 [5.93] | 0.14 | 0.17 | 0.00 / 0.02 | PASS |
| gain drift | 5.37 | 5.29 | 5.89 [5.95] | 1.91 | 0.17 | 1.31 / 0.98 | PASS |
| shape drift | 6.56 | 5.32 | 5.85 [5.91] | 0.18 | 0.18 | 0.01 / 1.97 | PASS |

- In simulation the null is conservative: it sits about 0.7 nats/s above both data versions. A likely cause, not
  tested here, is that soft counts are sums of fractional memberships and so vary less than Poisson counts with the
  same mean. The real data are the opposite (over-dispersed), which the simulation could not show: its spikes are
  Poisson by construction.
- Recovery: excess gain 1.76 against the planted 1.31 (1.3x). Excess shape against the null was 0.71 against the
  planted 1.97 (0.36x); against the interleaved version it was 1.24 (0.63x). Planted shape change is understated, in
  line with the static-responsibility caveat and the prior's shrinkage.
- The oracle "shape" of the gain scenario (0.98) is cell-scale structure from within-group gain variation meeting
  uneven occupancy. The 10 cm prior cannot represent it, and the fitted maps show almost none of it (+0.08 over
  interleaved).

## Deviations and addenda

- `RULE.md` is unchanged. `RULE_ADDENDUM.md` items 1-16 fix the implementation choices before any computation:
  group allotment, the kept-component set, the null drawn per group (same law as per block), each null draw refit
  through the whole procedure including its own static map, pooling and percentiles, reading 4's eligibility and
  occupancy, reading 5's "range" as [p2.5, p97.5] (tighter than min-max), and the simulation criteria.
- Item 17: **20 null draws instead of 50**, for runtime (measured 21-50 s per all-component refit on 4 cores,
  extrapolated to 28 h of null work at 50 draws). It was written before any real-data null draw.
- Parallel lanes: midway through the simulation the coordinator granted cores 40-63. The sequential runner was
  paused (SIGSTOP), its in-flight step ran to completion, and the paused runner was then removed. Everything else ran
  through `run_lanes.sh`: 7 lanes of 4 cores with atomic claims, the same scripts, 4 BLAS/XLA threads per process,
  and the same seeds per (dataset, fold, draw). `gos.py` gained `--draw-lo` (index range only).
- Reproducibility under parallelism: one null draw (RS58 fold 2, draw 0) recomputed alone on cores 76-79 was
  compared with the lane-computed one: bitwise identical (max abs difference 0.0 in every per-component cost;
  summed costs, pair costs and centroid summaries equal). For about 11 minutes one lane shared cores 76-79 with the
  paused runner's last step; that slowed both but cannot change the values.
- One post-run spot-check script (single thread, a few seconds, read-only on outputs) ran on core 75, which belongs
  to the companion study's allocation; nothing else left cores 76-79 and 40-63.
- RS58 fold 0 counts as eligible for reading 4: its first group starts 242 s after the session start, inside the
  rule's 5 minutes.

## Measured, inferred, unknown

- **Measured:** every cost, share, centroid and runtime above, as computed from the stored block statistics. Real
  soft counts vary over 60 s blocks far more than Poisson counts from the static maps do (reading 5). Contiguous
  grouping adds gain and shape cost on top of that in every fold.
- **Inferred:** the interleaved excess is extra-Poisson variation at the 1-4 minute block scale: change faster than a
  group, over-dispersion from non-positional covariates, or both. The data here cannot separate these. The RS58
  excess concentrated in its first 4 minutes is suggestive of early settling. Under the rule that reading is "not
  early".
- **Unknown:** how much of the change is mark drift. Waveforms that drift move soft counts between components with
  overlapping marks and would look like rate-map change. Also unknown is how much of either cost a decoder could
  recover: the costs are labels-known in-sample bounds, and the earlier time-varying decodes gained nothing beyond
  seed churn on RS58.

## Not done

- No decoding, held-out score, mark refit or E-step under time-varying maps (out of scope by the rule).
- 50 null draws (addendum 17).
- No separate null for the interleaved version (the rule has none), and no decomposition of the interleaved excess
  into over-dispersion and fast change.

## Closing list (possible next checks)

- A block-bootstrap null (resampling whole 60 s blocks) instead of the Poisson null, so over-dispersion is in the
  reference.
- The same decomposition with responsibilities recomputed under the group maps (one E-step per group), to measure
  how much the static-responsibility caveat hides.
- The per-component mark centroid over time, to separate mark drift from rate-map change.

## Server paths

- Results: `out/RESULTS_DRAFT.md`, `out/verdict.json`; simulation: `out/SIM_RESULTS.md`, `out/sim_verdict.json`.
- Per session-fold: `out/real/<dataset>/f<fold>/{real.npz, real.json, null/draw_000..019.npz}`; simulated:
  `out/sim/<scenario>_s0/f<fold>/` (plus `oracle.json`).
- Scripts: `scripts/{goslib.py, gos.py, gos_table.py, sim_oracle.py, cell_positions.py, sim_pass.py, time_refit.py}`;
  runners `run_all.sh` (sequential) and `run_lanes.sh` (used); `STATUS.md` has both launch commands.
- Runtime: 15:45-18:20 PST (2 h 35 min wall), 7 lanes. Per null draw: 280 s RS58, 480-540 s SFA03; real part
  7-9 min RS58, 15-18 min SFA03; resident memory observed at 2-4 GB per process (no peak measured).
