# Unvisited-bin runaway rates in the GLM-rate mixtures: where, why, and whether they matter

Investigation, 2026-12-12. CPU only (breeze, nice 19 / ionice idle, ≤ 12 threads), 0 GPU-h, about 1.5 core-hours.
Read-only on all stored fits; no package changes. Sessions: RS58 `rs58_06_r3` and SFA03 `sfa03_0904_08_r4_ca1`
(folds 0/2/4), plus the Track S k64 fits of RS64, BraveLu, RN2 and Jacob (folds 0/2) for generality only.
No confirmation or reserve session was touched. This is a diagnostic, so no decision rule was pre-stated or frozen.
The verdicts below are on the hypotheses.

Working folder: breeze `/cumulus/edeno/lowocc/benchmark/priors/unvisited_bin_runaway_rate/` (scripts, `out/`,
`logs/`). Figures: `figs_unvisited_bin_runaway_rate/` next to this report.

## Summary

- **What it is.** In the 24 stored ℓ = 10 cm fits (probe mixture seeds 0/1/2 and mark GLM), every (electrode, bin)
  pair above 10⁴ Hz sits in a *corner bin*: an interior bin with only two interior faces, at the arena or track wall.
  Every one of those bins is unvisited in training. That covers 9 distinct (fit, bin) cases.
  - SFA03: bin 135, on fold 0 (all three probe seeds and the mark GLM) and fold 2 (mark GLM only).
  - RS58: bin 28, on fold 4.
  - One mark component carries 30–97% of the electrode's rate there (median 60%). That component sits 3.9–6.4 nats
    above the largest rate it reaches at any training position.
- **Mechanism (confirmed by refitting one component on CPU).** A bin-centre log rate that no data of its own
  constrain gets set by the data of *other* positions, through two couplings in the rate-map basis.
  1. **Multilinear interpolation of log rate between bin centres (SFA03 bin 135).** Training positions in the
     neighbouring 326 s bin interpolate toward bin 135's centre with weights up to 0.19. In that bin, the component's
     rate varies from visit to visit, from 0.1 to 35 Hz at nearly the same spot. The position-only GLM reads this as a
     steep sub-bin gradient. The only way to fit that gradient is to push the corner centre's log rate up to
     +10 to +13 nats.
     - Switching the fit to a nearest-bin design removes it: bin 135 falls from 1.3e5 Hz to 2–7 Hz.
     - Using all eigenmodes removes only 2–3 nats.
  2. **Truncation of the eigenmode basis (RS58 bin 28).** With 238 of 548 modes, the corner bin's value is a fixed
     combination of global modes whose coefficients the data elsewhere set. It receives no data weight at all.
     - Using all 548 modes removes it: 1.8e4 Hz falls to 42 Hz, the map's baseline.
     - A nearest-bin design removes only about 2 nats.
- **Rejected hypotheses.**
  - The bin is not disconnected: it has two faces in the graph.
  - Float32 Newton steps are not the cause: the result is a float64 stationary point of the penalized objective.
  - It is not one unconstrained mode: the top 5 modes carry a third to a half of the value.
  - The 10 cm smoothness prior is not the cause. It *reduces* the blow-up: with the ridge only, the same refit gives
    9.5e5 Hz at bin 135 and 1.8e6 Hz at bin 28.
  - The prior's marginal SD at these corners is 1.8–2.0 nats against a median of 1.3. The deviations are 5–13 nats,
    and the data gain outweighs the prior cost.
- **Impact.**
  - SFA03 bin 135: **harmless for decoding.** The animal never enters it in the whole session (0 s in training,
    0 s in the held fold), so it only removes one never-visited bin from the non-local posterior.
  - RS58: **harmful.** Bins 28 and 29 are unvisited in training on fold 4 but visited in that test fold
    (0.72 s and 0.57 s). On fold 2, 68 training-unvisited bins hold 30 s of test time.
    - In the stored ℓ = 10 cm probe fits, the expected-count term of the **Local** state at the animal's own position
      is inflated by 38–51 nats/s on fold 4. 82–84% of that sits in the 9.6 s at training-unvisited bins.
    - It is inflated by 12.7–14.0 nats/s on fold 2 (about 95% in unvisited bins), and by ≤ 0.11 nats/s on fold 0.
    - The mark GLM with ℓ = 10 is worse: 150 nats/s on fold 4.
    - The merged training-range cap (#310) removes all of this. The earlier rate-cap study measured the net effect
      on this exact fit (RS58 l10 f4 s0): Local +405 → +450 nats/s, own-flat information +0.98 nats/s.
- **Mark GLM:** yes, the same thing happens. It uses the same prepared basis and M-step, and the same bins blow up
  (SFA03 bin 135 at 1.0e5 Hz, RS58 bin 28 at 7.5e4 Hz in its ℓ = 10 fits).
- **What to do now.** The cap on `origin/main` is in effect the fix for decoding. In this sample, the sample-level
  version of it brings every extreme pair to ≤ 1.75 kHz in the ℓ = 10 fits (≤ 2.6 kHz without the prior). But every stored pr275 fit and every Track S k64 fit predates
  it (pr275 and Track S's `pkg_main` 3a5bf42f have no `rate_caps`). So RS58 folds 2 and 4 decodes made from those
  fits carry the Local penalty above. A structural fix (below) would remove the cause rather than clamp it.

## 1. Characterization

Script `char.py` runs per fit, with no decoding:
- training, held-out and decode-span occupancy per interior bin (nearest-bin rule, 2 ms rows);
- the data weight each bin-centre value gets through the basis's interpolation stencil at the training positions;
- grid geometry (number of interior faces n4, distance to a wall and to the nearest visited bin);
- per electrode, Λ_e(x) = Σ_k exp(log_rate_maps);
- per component, its largest fitted rate over the training positions. This is the sample-level analogue of the
  merged cap; the package takes the cap over position cells.

Checks: reconstructing the log rate from the coefficients matches the stored maps to ≤ 2.1e-5 nats, and the
per-electrode sums match the stored summed intensity to ≤ 1e-7 relative. Totals are in `out/agg.json`, from
`agg.py`.

**Counts of (electrode, bin) pairs by rate** (RS58: 11 electrodes × 548 interior bins; SFA03: 14 × 485):

| fits | pairs > 1 kHz | of which unvisited | pairs > 10 kHz | > 100 kHz |
|---|---|---|---|---|
| ℓ=10 probe, 18 fits (3 seeds × 3 folds × 2 sessions) | 338 | 42% | 6 (all unvisited, all corner bins) | 1 |
| ℓ=10 mark GLM, 6 fits | 117 | 52% | 6 (all unvisited, all corner bins) | 1 |
| ridge-only probe (no smoothness prior), 6 fits | 560 | 50% | 43 (81% unvisited, 84% corner bins) | 10 |
| ridge-only mark GLM, 6 fits | 418 | 59% | 38 (95% unvisited) | 17 |
| Track S k64 (ℓ=10, uncapped), 8 fits on 4 other sessions | 100 | 21% | 0 (max 5.8 kHz, RS64) | 0 |

- **The cases above 10 kHz in the ℓ = 10 fits:**
  - SFA03 bin 135 at (160.0, 149.0) cm, electrode s3:
    - probe seeds 0/1/2 on fold 0: 1.5e5, 1.0e5 and 5.8e4 Hz;
    - mark GLM: 1.0e5 Hz on fold 0 and 1.0e4 Hz on fold 2.
  - RS58 bin 28 at (42.7, 42.5) cm, fold 4:
    - probe seeds 0/1/2, electrode s5: 2.7e4, 1.9e4 and 1.1e4 Hz;
    - mark GLM, electrodes s5/s6/s7/s2: 7.5e4 down to 1.0e4 Hz.
- **Bin 135 is interior** (`is_track_interior`, grid index (33, 27)), not isolated.
  - It has two interior faces (graph degree 2, conductance 2.0) and sits one bin from the wall and one bin from
    visited bins.
  - It is never visited in the session.
  - It still gets 0.15 s of interpolation weight from training positions in its two neighbours.
  - RS58 bin 28 is also a two-face corner bin. It gets 0 s of interpolation weight on fold 4.
- **Which components carry the rate.**
  - SFA03 f0 s0: component 12 carries 87% of electrode s3's 1.5e5 Hz at bin 135, and component 47 carries 13%.
    - Component 12's median rate at visited bins is 0.2 Hz, its largest rate at a training position is 223 Hz, and its
      mark weight is 0.03.
    - It reaches 4.6 kHz at the centre of the visited neighbour bin 140 (0.47 s occupancy) and 1.3e5 Hz at bin 135.
  - Across the 12 pairs above 10 kHz in the ℓ = 10 fits:
    - the dominant component's share has a median of 0.6 (range 0.30–0.97);
    - its log rate is 3.9–6.4 nats above its own training-position maximum;
    - its mark weight is 0.03–0.14, an ordinary component.
- **How extreme relative to the electrode.**
  - SFA03 s3: median 104 Hz and largest 5.2 kHz over visited bins, against 1.5e5 Hz at bin 135. The count term at
    bin 135 is dt·Λ ≈ 301 nats per 2 ms row.
  - RS58 s5 on fold 4: 2.7e4 Hz, 13.8 times its maximum over visited bins.
- **The low side is mild.** Summed over electrodes, the rate at unvisited bins has a median 0.85–0.9 times that of
  visited bins, with a minimum at 0.8–0.9 times the visited 5th percentile. Unvisited bins therefore carry a slightly
  smaller count penalty in quiet rows.
  - This may be why 5–25% of the remote competitors in the component-switch study sat in unvisited bins.
  - Not tested.
- Figures:
  - `sfa03_f0_bin135.png` and `rs58_f4_bin28.png`: occupancy (training and held), the electrode's Λ_e map, and a zoom
    on the component under three refits;
  - `extreme_pairs.png`: all pairs above 1 kHz against training occupancy, with corner bins marked.

## 2. Mechanism

**Minimal reproduction (`repro.py`).** For one electrode:
- one E-step with the stored model: responsibilities ∝ λ_k(x) f_k(m), using the stored rate maps at each training
  spike's position cell and the stored mark components;
- then the snapshot's own `prepare_rate_map_basis` + `fit_prepared_rate_maps` on the training samples, with 2 ms
  exposure.

Two approximations against the package's E-step: there is no background share, and spikes take the nearest sample
instead of the split-position rule.

Despite them, the refit reproduces the stored maps:
- SFA03 s3: bin 135's largest log rate is 11.76 against 11.78 stored (all bins within 0.71 nats). Seeds 1 and 2:
  11.29 / 11.29 and 10.33 / 10.34.
- RS58 s5, fold 4: bin 28 is 9.79 against 9.80 stored (all bins within 0.15 nats).

Each variant then changes one thing in the M-step for the dominant component:

| variant (log rate at the bin, nats; Hz in brackets) | SFA03 bin 135, seeds 0 / 1 / 2 | RS58 bin 28, f4 seeds 0 / 1 |
|---|---|---|
| as stored (ℓ = 10, σ = 2, truncated eigenmodes, interpolated design) | 11.76 / 11.29 / 10.33 (1.3e5 Hz) | 9.79 / 8.65 (1.8e4 Hz) |
| ridge only (no smoothness term) | 13.76 / 13.63 / 13.43 | 14.39 / 13.37 |
| prior SD 1 | 8.56 (s0) | 6.00 |
| smoothness length 20 cm | 9.77 (s0) | 6.90 |
| all eigenmodes (485 / 548 instead of 290 / 238) | 9.39 / 9.31 / 7.57 | **3.73 / 3.66** (42 Hz) |
| nearest-bin design (no interpolation) | **0.90 / 0.70 / 1.91** (2–7 Hz) | 7.69 / 6.94 |
| all eigenmodes + nearest-bin design | 1.08 / 1.06 / 2.31 | 3.86 / 3.84 |
| map baseline (intercept γ0) | −1.20 / −1.09 / 0.20 | 3.29 / 3.37 |

Cost of the two structural variants where the data are (occupancy-weighted mean |Δ log rate| at visited bins; largest
|Δ| at bins with ≥ 1 s):
- all eigenmodes: 0.16–0.21 nats; 0.8–2.7 nats;
- nearest-bin design: 0.16–0.38 nats; 0.5–5.5 nats.

The large values are on SFA03, where the within-bin structure is visit-to-visit variation (below).

**Which data set the corner value (`kernel.py`).**
- At the penalized optimum with a diagonal penalty, f(B) − γ0 = Σ_c K(B, c) r_c, where:
  - r_c = n_c − E_c λ_c is a cell's count residual;
  - K(B, c) is the truncated basis's prior covariance between the bin centre and the cell's fit position.
- The identity checks to 0.01 nats.
- The refit is a stationary point of the float64 objective: max |gradient| is 1.5e-2 against a score scale of 6.7e3.
  This rules out a float32 or non-convergence artifact.
  - The Newton directions are solved in float64 on the host in the pr275 snapshot as well.

**SFA03 bin 135.**
- The 9 cells within 3 cm of bin 135 (0.4 s) pull its value *down* (−13.5 nats).
  - Dropping the 6 cells that touch it raises it to 13.4 nats.
- The push comes from the 162 cells 3–6 cm away in the 326 s bin 139: a net +21 nats, as the sum of +517 and −496.
  - One cell there holds 1300 of the component's spikes in 48 s (27 Hz).
  - The cells beside it, 0.4–1 cm away, run at 0.25–7 Hz.
- `hotspot.py` splits bin 139 into visits:
  - visits at nearly the same position (means within 0.5 cm) fire component 12 at 35 Hz (39 s visit, t = 3080 s),
    17.6 Hz (38 s, t = 3122 s) and 0.1 Hz (29 s, t = 3170 s);
  - the longest visit (99 s) runs at 2.8 Hz (`sfa03_hotspot_visits.png`).
- So the sub-bin "gradient" is temporal variation (one component active during some long stops) aliased onto
  sub-centimetre position differences between visits.
- With log rate interpolated linearly between centres 3 cm apart, a rise of several nats within 1 cm forces the
  neighbouring centres to extreme values. Bin 135 has no data of its own to object.
- Under a nearest-bin design the cells of one bin share one value, so no such leverage exists.

**RS58 bin 28.**
- No cell is within 3 cm of bin 28, and no training position puts any stencil weight on it.
- Its value comes entirely from the coefficients of modes that the data 6–12 cm away set: 373 cells, 338 s, net
  +6.3 nats.
- With all 548 modes, the bin decouples and returns to the baseline.

**Hypotheses as posed.**

| hypothesis | verdict | evidence |
|---|---|---|
| eigenmode basis extrapolation with a weak prior in unoccupied regions | **confirmed, in its truncation form** (RS58 type) | the full-rank basis returns bin 28 to baseline (3.7 vs 9.8 nats); the prior is not weak overall, but its marginal SD at corner bins is 1.8–2.0 nats against a median of 1.3, and the deviations reached are 5–13 nats (3–7 SD) |
| a single mode nearly unconstrained by data | rejected as stated | the top 5 of 237–289 modes carry 2.9–6.9 of Σ\|contribution\| 6.6–21.5 nats (32–44%); the coupling is distributed |
| exponential of a softly penalized log rate | true but not specific | the Poisson link turns a 13-nat log-rate excursion into 1.3e5 Hz; nothing in the objective bounds a log rate the data do not see |
| float32 Newton steps | rejected | float64 Newton solve; float64 stationarity check passes; the CPU refit reproduces the stored value to 0.02 nats |
| the inner bin is disconnected or isolated in the graph | rejected | degree 2, conductance 2.0, connected; it is a wall corner |
| (found) multilinear interpolation of log rate plus visit-varying firing in the adjacent occupied bin | **confirmed** (SFA03 type) | the nearest-bin design returns bin 135 to 2–7 Hz on all 3 seeds |

## 3. Impact

**Local state at the animal's held-out positions (`local_impact.py`).**
- What it measures: the expected-count term dt·Σ_e Σ_k λ_ek(x_t) at the animal's own position, evaluated with the
  basis's own stencil over the whole held fold, for the stored maps and for the training-range cap.
- It counts only the count-term part of what the cap changes. The spike terms fall too where caps bind, which partly
  offsets it; the earlier rate-cap study measured the net.
- Results:

| fits | count term removed by the cap, nats/s (range over seeds) | share in training-unvisited bins | test time in those bins |
|---|---|---|---|
| RS58 ℓ=10 probe f0 | 0.09–0.11 | 32–36% | 1.6 s |
| RS58 ℓ=10 probe f2 | 12.7–14.0 | 93–95% | 30.2 s |
| RS58 ℓ=10 probe f4 | 37.9–51.4 | 82–84% | 9.6 s |
| RS58 ℓ=10 mark GLM f2 / f4 | 16.9 / 149.9 | 96% / 83% | 30.2 / 9.6 s |
| SFA03 ℓ=10 probe f0 / f2 / f4 | 0.06–0.09 / 0.33–0.62 / 0.07–0.08 | ≤ 9% | 1.4 / 4.4 / 8.0 s |
| RS58 ridge-only probe f4 (for scale) | 1846 | 93% | 9.6 s |

- RS58 bin 28 is visited only during fold 4 (0.72 s in the whole session).
  - When fold 4 is in training (fits on folds 0 and 2), bin 28's largest electrode rate is 690–830 Hz.
  - When fold 4 is held out, the bin is unvisited in training and the test animal walks into it.
- That is the harmful case: a position the animal really occupies at test time gets a 10³–10⁴ Hz expected count.
  - The Local likelihood there is penalized by up to 58–82 nats per 2 ms row (seeds 0–2).
  - The decoder cannot place the animal at its true position for those rows.
- For SFA03 the Local effect is small, and bin 135 contributes nothing to it, because the animal is never there.

**Non-local states.**
- A bin with dt·Λ ≈ 301 nats per row has posterior ≈ 0 in both non-local states in every row, so it is removed from
  the decodable positions.
- SFA03 bin 135: never visited in the session, so losing it as replay content is not a measurable loss.
- RS58 bins 28/29 on fold 4: a few real positions near the wall are lost as content (0.7 + 0.6 s of test occupancy).
  Not quantified.
- Normalization is unaffected beyond the removal itself. The term is per bin and the same in every row, so it shifts
  mass among the remaining bins and does not distort them.
- The transition mass into the bin is wasted. It is ≤ 1/485 of the uniform Fragmented entry, and the random-walk
  spill from two neighbours.

**Held-out scores.**
- I did not re-decode.
- The earlier rate-cap study (2026-12-04 report, appendix) applied the cap to these exact fits (seed 0) and measured
  own-flat information and Local in nats/s:

  | fit | own-flat information | Local |
  |---|---|---|
  | RS58 l10 f0 | +0.97 | 259.3 → 259.4 |
  | RS58 l10 f2 | +0.47 | 499.7 → 510.6 |
  | RS58 l10 f4 | +0.98 | 405.2 → 449.6 |
  | SFA03 l10 f0 | +4.75 | unchanged |
  | SFA03 l10 f4 | +2.99 | unchanged |

- The cap binds on hundreds of components and bins, so these are not attributable to the corner bins alone.
- Not measured: the identity-while-running and rate-adjusted (fixed-target) scores with and without the cap on
  RS58 folds 2/4.
- **Consequence for current studies:**
  - Track S and the other studies that decode RS58 or SFA03 from the stored pr275 fits, or from Track S's own k64
    fits, use uncapped predict.
  - On RS58 folds 2/4, their Local evidence carries the penalty above. Fold 0 results, including the dead-contact
    study, are essentially unaffected (≤ 0.11 nats/s).
  - The dead-contact G3 deviation at SFA03 bin 135 is confined to an unreachable bin, as that study concluded.
- **Unknown:** that study attributed the 2–5e-2 nats deviation to float32 rounding of the count term. That is about
  1.7e-4 relative, roughly 3000 times float32 epsilon. It is more likely float32 error in the log rate
  (≥ 1e-4 nats), amplified by the 1.5e5 Hz rate, than rounding of the sum. Not checked; it does not change that
  study's conclusion.

**Mark GLM.**
- `fit_clusterless_mark_glm_encoding_model` builds its rate maps with the same `prepare_rate_map_basis` and
  `fit_prepared_rate_maps` (`origin/main` `clusterless_mark_glm.py` lines 1081–1110), and the merged cap is applied
  there too.
- Empirically, the same bins blow up in its ℓ = 10 fits (see section 1), and its fold-4 Local penalty is the largest
  of all the ℓ = 10 fits (150 nats/s).

## 4. What a fix would look like (not implemented)

1. **Already merged: the training-range cap (#310 mixtures, #314 sorted GLM).**
   - It acts on the symptom, at no fit cost.
   - In this sample, the sample-level analogue brings every extreme pair below 1.75 kHz (largest capped value at an
     extreme pair 1,750 Hz in the ℓ = 10 probe fits).
   - It leaves corner bins moderately high, e.g. SFA03 s3 at bin 135 capped at 623 Hz, 6 times the electrode's median.
   - It does not fix the map. Rates at visited edge bins (such as bin 140 at 4.6 kHz with 0.47 s occupancy) stay
     wherever the cap allows.
   - Practical step: decode RS58 folds 2/4 from stored fits with the capped predict, or refit on `origin/main`.
2. **Structural fix: give unconstrained bin centres nothing to be leveraged by.**
   - The two measured couplings suggest two changes, each fixing one case type:
     - **Interpolation stencil.** Do not interpolate toward a bin centre that has no training exposure. Treat it like a
       non-interior corner, so positions next to it fall back to their nearest exposed bin. Alternatively, fit with
       the nearest-bin design. This removes the SFA03 type: the nearest-bin design takes bin 135 from 1.3e5 Hz to
       2–7 Hz. The cost is that within-bin gradients are no longer representable (0.16–0.38 nats mean change at
       visited bins).
     - **Basis rank.** Use all eigenmodes, or enough that no corner bin is a fixed combination of modes set elsewhere.
       This removes the RS58 type: 1.8e4 Hz to 42 Hz. The cost is 0.16–0.21 nats mean change at visited bins, and a
       larger Newton system (548 instead of 238 coefficients per map, about 12 times the dense solve). Not timed.
     - Both together returned all 5 tested cases to within 0.5–2.3 nats of the map's baseline (3–47 Hz).
   - Changing the prior alone does not do it. Prior SD 1 and ℓ = 20 cm leave 5.2e3 / 1.75e4 Hz on SFA03 and
     405 / 992 Hz on RS58, consistent with the sorted-GLM study.
   - Before adopting either, measure fit time and held-out scores on the panel. Within-bin structure may carry real
     information at well-sampled positions, and the earlier occupancy-shrinkage results warn that smoother maps can
     cost information.
3. **The SFA03 component itself.** Visit-specific firing (0.1–35 Hz at the same spot) is temporal non-stationarity.
   No spatial basis fixes it; it belongs with the artifact and non-stationarity work.

**A test that catches the root cause rather than the symptom.**
- Simulated 2-D box at 3 cm bins with one wall-corner interior bin (two interior faces) that the trajectory never
  enters, beside a heavily occupied bin.
- Two scenarios:
  - (a) A component whose rate differs between visits to the occupied bin, at positions within 1 cm of each other
    (true rate flat in space). This is the interpolation case.
  - (b) A field rising toward the corner from 6–12 cm away, with no exposure within 3 cm of the corner bin. This is
    the truncation case.
- Assert on the *uncapped* fitted map, read through `interior_rates()` / `log_rate_maps` before `capped_rates`, that
  the corner bin's log rate stays within the range of the fitted log rates over training positions plus a margin
  (e.g. log 2).
  - Today's code fails (a) through interpolation and (b) through truncation.
- Pair it with a guard that the map at well-sampled bins moves by less than a stated tolerance.
- The existing `tests/likelihoods/test_mixture_rate_cap.py` covers a central 24 cm hole, and only through the cap. No
  case here was a central hole: all extreme cases were single wall-corner bins.

## Confirmed facts, hypotheses, unknowns

- **Confirmed:**
  - The locations and counts in section 1.
  - The refit reproduction (to 0.02 nats at the bin).
  - The two couplings and their removal by the nearest-bin design (SFA03) and the full-rank basis (RS58), on 3 + 2
    refits.
  - Float64 stationarity.
  - Visit-specific firing of SFA03 s3 component 12 in bin 139.
  - The Local count-term inflation on RS58 folds 2/4.
  - The mark GLM sharing the code and the symptom.
  - The pr275 and Track S snapshots lack caps.
- **Hypotheses:**
  - The slightly low summed rate at unvisited bins explains part of the unvisited remote competitors.
  - The smoothness-screen A1 runaway (49,489 Hz, SFA03 stream 3, at a *visited* bin) is the same corner (bins 135/140)
    driven harder by a per-component length. Same electrode and same visited-bin maximum as A0 (5,183 Hz = bin 140),
    not checked.
- **Unknown:**
  - The effect on identity and fixed-target scores on RS58 folds 2/4.
  - The fit-time and score cost of the structural variants on the panel.
  - The exact source of the dead-contact G3 deviation.
  - Whether the other unvisited-bin pairs between 1 and 10 kHz follow the same two mechanisms. Only the extreme
    cases were refitted.

## Files

- breeze `/cumulus/edeno/lowocc/benchmark/priors/unvisited_bin_runaway_rate/`:
  - `scripts/char.py` with runner `run_char.sh`, output `out/char/*.npz` (44 fits);
  - `scripts/agg.py` → `out/agg.json`;
  - `scripts/repro.py` and `scripts/kernel.py` with runner `run_repro.sh` and list `repro_list.txt`, output
    `out/repro/`;
  - `scripts/hotspot.py` → `out/repro/hotspot_sfa03_s0_f0_e3_k12_b139.json`;
  - `scripts/local_impact.py` with runner `run_local.sh`, output `out/local/*.json`;
  - `scripts/figs.py`;
  - logs in `logs/`.
- Figures: `.claude/docs/clusterless-benchmark-reports/figs_unvisited_bin_runaway_rate/`
  - `sfa03_f0_bin135.png`
  - `rs58_f4_bin28.png`
  - `sfa03_hotspot_visits.png`
  - `extreme_pairs.png`
