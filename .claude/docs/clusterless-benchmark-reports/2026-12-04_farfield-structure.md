# Far-field structure in clusterless spike marks (RS58, SFA03): what it is

Folder: `/cumulus/edeno/lowocc/benchmark/priors/farfield_structure/` (`scripts/`, `out/`, `logs/`).
- Ran on breeze CPU only: cores 88–91, `nice 19` / `ionice -c3`, JAX on CPU, no GPU.
- tmux sessions: `farfield_structure` and `farfield_structure_q3` (a budget-trimmed decode queue). Both end when done.
- No database access. The raw and Spyglass-preprocessed NWB files on `/stelmo` were read read-only with h5py.
- About 4–5 CPU-hours in total.

## Answer: what is the far-field structure?

**On RS58 it is mostly the recording's software reference, seen through the detection threshold.**
- **The reference.** Spyglass referenced every contact of a probe to a single electrode (65, 160, 321; each sits on a
  recorded shank) before detection. So that electrode's band-passed signal r(t) is subtracted from every contact.
  - I identified this from the files alone, to machine precision.
  - r accounts for about a third of each contact's spike-band noise variance.
- **Mean (measured).** A spike is detected when its peak contact crosses −threshold. That favours moments when r is
  positive, which pushes every contact down.
  - So the far-contact (> 260 µm) mean is uniform, zero-lag and the **same** sign as the peak, and it equals
    −E[r | spike]. Per shank, regressing the far mean on −E[r | spike] gives slope ≈ 1 and R² 0.65–0.99 on 10 of 11 shanks
    (median 0.87; sg6 0.18, explained in A).
  - It is largest near threshold: E[r] = 3.2 µV for 100–130 µV components and 5.8 µV for 60–80 µV spikes, against
    ~0 above 200 µV.
- **Opposite-sign copy.** Only components next to a reference contact carry the textbook opposite-sign copy of their
  own spike (the reference contact sees ~30% of it).
- **Residual after adding r back** (hardware-referenced signal): beyond 260 µm the mean is ≤ 0.2% of the peak in
  every amplitude class, 0.7 µV absolute against 1.9 µV.
- **The unit's own field** (hypothesis 3) is real but confined within ~260 µm: 30–42% of the peak at 26–52 µm,
  3–10% at 78–130 µm, ~1% at 156–260 µm. The lag grows to 30–45 µs for > 200 µV units, and there is no sign reversal.
- **The excess far covariance is mostly state-dependent background (hash) level (hypothesis 1).**
  - Against the session-average noise it is 23% of noise variance running and 0% still.
  - Against each state's own spike-free noise it is 7% and 8% (11% and 12% at 60 µV).
  - Burst and ripple-proxy spikes carry 2–5× more, but they are < 1% of spikes.
  - Overlaps add 2–6% of spikes. Ripple-band leakage is physically excluded on RS58 by the 600 Hz zero-phase
    high-pass.
- **Place or state?**
  - The raw far *mean* costs the same held-out information per second running and still (fold 0 −5.7 / −6.1,
    fold 2 −5.0 / −4.2 nats/s; per spike 2× more while still). It is a component-identity signature, not
    running-vs-immobile.
  - The raw far *covariance* costs almost only within running (−12.8 / −1.2 and −13.8 / −0.5), and within running
    it grows with speed (−1 slow, −16 mid, −20 to −24 nats/s fast). It models the speed-dependent background. It does
    not distinguish running from immobile, but part of its value may be speed-correlated place (unresolved).
  - Far residuals predict running vs immobile only weakly (held-out AUC 0.59–0.61), against 0.67 for component
    identity.

**SFA03 has no software reference** (recorded at 300–6000 Hz), and its far structure is electrical.
- 58–62% of each contact's noise is common mode, and detection selects it the same way.
- Specific contacts carry 30–94% copies of spikes > 260 µm away (bridging, crosstalk or a wrong channel map), and
  blocks of contacts carry ~10%.
- There are slow non-spike events, and the 300 Hz pickup passes the filter at half amplitude.
- Cropping its raw far mean costs 32 nats/s (first 300 s of fold 0), about equal per spike running and still (−113 vs
  −92 mnats). So it is not state either.

**Inferred, not measured:** that the RS58 far mean's value for decoding is the threshold-selection signature (see the
cheapest next test).

## Validation (before trusting the pipeline)

| quantity | published | reproduced |
|---|---|---|
| RS58 100 µV f0 dense info vs flat (pilot / features crop "orig") | 227.9438 | 227.9434. Per-bin increments sum to the marginal LL within 0.002 nats. |
| RS58 100 µV f2 dense info vs flat | 266.7757 | 266.7757 |
| RS58 100 µV f0 Local | 118.519 | 118.519 |
| raw mean-only 260 µm crop, f0 / f2 | −6.0 / −4.6 | −5.97 / −4.58 |
| raw covariance-only 260 µm crop, f0 / f2 | −5.5 / −7.1 | −5.54 / −7.12 |
| whitened mean / covariance-only, f0 | −1.9 / −4.9 | −1.89 / −4.89 |
| far-contact model mean (weighted median \|µ\|) / excess variance, R260 | 2.74 µV / 0.2745 | 2.7417 / 0.2745 (features script rerun). The same estimator on the data gives 2.63 µV / 0.16. |
| reference identity | – | processed = BP(raw_c − raw_ref) with 3–5×10⁻²⁹ relative residual. Marks rebuilt from raw match the cache to 0 µV (9 shanks) or ≤ 0.11 µV. |

## A. Referencing and filtering (settles hypothesis 5)

**What was applied, read from the files and not the database** (`scripts/ref_identify.py`, `out/ref_*.json`).
- **Method.** For a 0.25–0.5 s stretch of each shank I read the Spyglass preprocessed recording (the analysis NWB
  that extraction opened through `SpikeSortingRecording.get_recording`) and the raw `e-series`. I band-passed the raw
  channels myself and fitted processed_c = BP(raw_c − ref), with ref one of: none, any of the 512 raw channels, or the
  median of the shank's channels.
- **Filter.** SpikeInterface 0.99.1 `bandpass_filter` (as called by Spyglass v1 `SpikeSortingRecording`): Butterworth
  order 5, second-order sections, applied forward-backward (`sosfiltfilt`). That is zero phase, so the effective
  magnitude response is |H|² (order-10 roll-off). fs = 29,959.31 Hz from the timestamps.
- **RS58** (preproc `franklab_tetrode_hippocampus`):
  - band 600–6000 Hz;
  - single-electrode reference, one per probe:

    | shanks (sort groups) | reference electrode | where it is |
    |---|---|---|
    | sg0–3 | 65 | sg2, second contact, y = −26 µm (on a recorded shank) |
    | sg4–6 | 160 | sg5, y = 0 µm (on a recorded shank) |
    | sg8–11 | 321 | sg10, second contact, y = −26 µm (on a recorded shank) |

  - Fit quality: the reference model leaves 3–5×10⁻²⁹ of the processed variance unexplained on all 11 shanks. Next best
    is 0.48–0.62 (another channel), the shank median 0.38–0.90, no reference 0.52–0.90, and 300–6000 Hz with the right
    reference 0.15–0.28.
  - The three reference electrodes are excluded from their own shank's channels. That explains the 'missing' 65, 160
    and 321 that are not DB bad channels.
  - A full-epoch r = BP(raw_ref) (`scripts/ref_signal.py`, `out/refsig/`) reproduces BP(raw_c) − processed_c to
    ≤ 3.3×10⁻⁶ µV at three checkpoints.
  - r's spike-free rms is 9.9–11.5 µV, against 10–13 µV for a processed channel. The correlation of a processed
    channel with r is −0.43 to −0.62.
  - So about a third of each contact's spike-band noise variance is the reference electrode's own signal, shared by
    every contact of the probe. Within the probe, far contacts regress on the peak contact's noise with slope
    k = 0.36 (median; 10–90%: 0.25–0.47).
- **SFA03** (preproc `default`): band 300–6000 Hz, **no software reference**. 'None' fits exactly on all 14 shanks; the
  raw electrodes table has `ref_elect_id = −1`. The acquisition (hardware) reference is unknown.
- **Consequences for the other hypotheses.** Zero-phase gain |H|² at 200 / 250 / 300 / 420 Hz:
  - RS58 (600 Hz): 7×10⁻⁶ / 7×10⁻⁵ / 5×10⁻⁴ / 0.017.
  - SFA03 (300 Hz): 0.013 / 0.12 / 0.50 / 0.98.
  - So ripple-band leakage is physically excluded on RS58. On SFA03 the 300 Hz pickup passes at half amplitude and
    420 Hz at full.
  - The line agent's statement that 300 Hz lies "below the 600 Hz high-pass" holds for RS58 but not for SFA03.

**The prediction in the brief (average reference, −peak/N) does not apply.** The reference is one electrode, so the
reference model predicts:
- every contact gets −r(t), which is uniform and zero lag;
- E[r | spike of k] = (k's own field at the reference contact) + (whatever detection selects in r).

The own-field term is non-zero only for units within ~100 µm of the reference contact. The selection term appears for
near-threshold spikes, because a positive r lowers every contact and helps the peak contact cross the threshold.

**Test** (`scripts/comp_stats.py`, `summarize_comp.py`; hard argmax of the fitted mark responsibilities w_k g_k(m), all
cache spikes in the decode window, components with ≥ 300 spikes and ≥ 2 contacts beyond 260 µm; bootstrap 95% CI over
components).

| RS58, far contacts > 260 µm | 100 µV f0 | 100 µV f2 | 60 µV f0 |
|---|---|---|---|
| components | 421 | 425 | 687 |
| far mean at the detection sample, signed (µV) | −1.64 [−1.96, −1.34] | −1.65 [−1.98, −1.35] | −3.86 [−4.37, −3.38] |
| same sign as the peak | 0.87 [0.83, 0.92] | 0.90 | 0.93 |
| spread across far contacts, SD (µV) | 1.00 | 0.99 | 1.20 |
| E[r \| spike] (µV) | +1.62 [1.21, 2.15] | +1.62 | +4.14 [3.51, 4.78] |
| far mean regressed on −E[r \| spike]: slope / R², pooled | 0.65 / 0.69 | 0.62 / 0.68 | 0.75 / 0.79 |
| same, per shank: slope / R² (median; range) | 0.99 (0.17–1.19) / 0.87 (0.18–0.99) | 0.98 / 0.86 | 0.97 (0.56–1.11) / 0.86 (0.49–0.99) |
| far mean after adding r back (f = m + r), \|µ\| (µV) | 0.73 [0.54, 1.05] | 0.73 | 1.11 [0.82, 1.44] |
| f far mean, signed (µV) | −0.02 [−0.23, 0.31] | −0.02 | +0.29 [−0.03, 0.67] |
| slope of far mean vs peak amplitude (avg-reference prediction −1/31 = −0.032) | −0.010 [−0.013, −0.008] | −0.010 | −0.027 [−0.037, −0.021] |

**The reference term follows amplitude like threshold selection.**

E[r | spike] by the component's peak amplitude, 100 µV f0 (60 µV f0 in brackets):

| peak amplitude | E[r \| spike] |
|---|---|
| 100–130 µV | +3.2 [2.4, 4.3] µV (60–80 µV: +6.5) |
| 130–200 µV | +0.57 [0.40, 0.78] |
| 200–300 µV | +0.09 |
| > 300 µV | −0.06 |

Per spike, by its own peak amplitude:

| spike peak amplitude | E[r] (± 95%) |
|---|---|
| 60–80 µV | 5.8 ± 0.02 µV |
| 80–100 µV | 3.7 ± 0.03 µV |
| 100–110 µV | 2.4 ± 0.06 µV |
| 110–300 µV | 1.2–2.2 µV |
| > 300 µV | 0.07 ± 0.09 µV |

Two more signatures of selection:
- The mean r clip of near-threshold components peaks exactly at the detection sample. Its width matches r's spike-free
  autocorrelation (1, 0.90, 0.62, 0.32 at 0–3 samples).
- A spike's far mean in m is the mirror image of that r clip.

**Control without selection.** Each probe's reference evaluated at the spikes of the *other* probes, whose detection
cannot select it:

| reference | mean at other-probe spikes (µV) | running | still |
|---|---|---|---|
| e65 | +0.13 ± 0.03 | +0.04 | +0.29 |
| e160 | −0.02 ± 0.03 | – | – |
| e321 | +0.41 ± 0.04 | +0.24 | +0.73 |

At 60 µV the values are +0.40 (e65), +0.17 (e160) and +0.85 (e321), larger while still (+0.38 to +1.38). This is a
genuine population co-activation term (hypothesis 1/2) entering every contact through the reference. It is about
10–20% of the selected term and larger during immobility.

**Own spike through the reference.**
- Components whose peak is within 30 µm of the reference contact (2 at 100 µV, 6 at 60 µV) have E[r | spike]/|peak| =
  −0.27 (100 µV) and −0.31 (60 µV). The reference contact sees ~30% of the spike, as the footprint decay predicts, so every other contact shows
  a +30% inverted copy (opposite sign, zero lag, uniform).
  - Example: sg2 k5, peak −106 µV at y = −52 µm. Its far mean is +37.5 µV (SD across far contacts 0.4 µV), r at the
    spike is −38.4 µV, and the mean r clip is a full spike waveform.
- Beyond 260 µm from the reference, components ≥ 150 µV have E[r]/|peak| = 0.000.
- A few components at 60–260 µm from the reference (1–9 per bin) have *positive* E[r]: median +43 to +61% of the peak
  at 60–130 µm and +8 to +18% at 130–260 µm, with broad r clips (≥ 0.8 ms). These are events created by broad positive reference excursions, not spikes of a local unit.
  - On sg6, 7.4% of 100 µV detections coincide with r > 3 SD of spike-free r (sg3 2.9%, other shanks 0.3–0.9%;
    Gaussian 0.13%). sg6's components have the worst slope / R² (0.17 / 0.18), because their far mean is a mixture of
    selected and broad-event r.

**SFA03 (no reference).**
- Far mean −4.08 [−4.66, −3.54] µV (f2: −4.07), same sign as the peak in 86%. The spread across far contacts is 3.1 µV,
  three times RS58's.
- Far contacts regress on the peak contact's noise with k = 0.43, more shared noise than RS58 even without a software
  reference: a hardware-reference common mode plus line pickup.
- The far mean is larger for near-threshold components (implied selected peak noise b = −11 µV for 100–130 µV
  components, against −2 to −4 µV above).
- But 200–300 µV components still carry −5.4 µV, which selection does not explain. The contact-level structure below
  is why.

**Contacts that copy distant spikes on SFA03** (`scripts/crosstalk.py`, `*_crosstalk.json`). These are contacts whose
median ratio (mean at the detection sample / peak), over all components whose peak is more than 260 µm away, exceeds 5%:

| shank | contacts and median ratio |
|---|---|
| sg0 | c8: **0.94** |
| sg3 | c20: **0.59** |
| sg8 | c4: 0.38; c0–12 at 0.06–0.12 |
| sg12 | c13: 0.30; c17: 0.20 |
| sg14 | c4: **0.84**; c6: 0.39; c7: 0.33 |
| sg15 | c19: 0.69; c12: 0.48; c28: 0.43; c8: 0.38; c1: 0.31; c4: 0.29 |
| sg2 | c1–12 at 0.06–0.13 (a block) |
| sg9 | every 4th contact (c13, 17, 21, 25, 29) at 0.14–0.19 |
| sg11 | c25: 0.22; c29: 0.21; c1: 0.16 |

- A neural field cannot put 30–94% of a spike 260 µm away, so these are electrical: bridged channels, crosstalk, or a
  wrong channel map. Distance in hardware channel number (`hwChan`) does not explain the general level: the ratio is
  0.047 for adjacent hardware channels and 0.03 otherwise.
- On RS58 no contact exceeds 0.12, and the per-shank median far ratio is 0.002–0.039 (in m, before removing r).
- Some large SFA03 'components' are not spikes:
  - sg3 k17 / k58 have troughs of −116 / −180 µV lasting the whole 0.93 ms window, with one far contact at −60 / −107 µV.
  - sg15's main components have broad troughs.
- These match the line pickup on sg15 (strong) and sg12 (mild).
- But sg14, the other strong line shank, has a small far mean (−1.7 µV) apart from its bridged c4/c6/c7. Line pickup
  alone does not set the far mean.
- The artifact audit's head-motion flag (common-mode z > 4.51) covers ≤ 0.1% of these spikes and changes no shank's
  far mean by more than 0.02 µV (`*_artifacts.json`).

**Verdict.**
- RS58: hypothesis 5 holds as the main mechanism, in the single-electrode form. The far mean is a uniform, zero-lag
  copy of −r. For most components it is not the unit's own spike: it is reference noise selected by detection, with
  the **same** sign as the peak. It is the opposite-sign copy only for units next to the reference.
- SFA03: the far mean is electrical as well: shared noise selection, plus channel-specific copies and non-spike events.

## B. Sign and delay of far-contact mean waveforms

Method:
- Hard argmax assignment as above.
- Mean 28-sample clip per contact, cubic spline ×20.
- For each contact: the signed extremum relative to the peak contact's trough (ratio < 0 = same sign as the peak), and
  the lag of the cross-correlation maximum with the peak waveform. Lags are reported only where |extremum| > 4 SE.
- Weighted by spike count; 95% CI by bootstrap over contacts × components.
- m = as fitted (referenced); f = m + r (hardware-referenced; RS58 only).
- Near-threshold = peak 100–130 µV at 100 µV.

RS58 100 µV f0, amplitude ratio (fraction same sign as peak) [xcorr lag, µs]. Fold 2 agrees to ±0.002 in ratio.

| distance from peak contact | near-thr m | near-thr f | > 100 µV m | > 100 µV f | > 200 µV m | > 200 µV f |
|---|---|---|---|---|---|---|
| 26–52 µm | −0.44 (0.99) [2] | −0.42 (0.95) [3] | −0.40 (0.98) [6] | −0.39 (0.97) [6] | −0.30 (0.99) [25] | −0.30 (0.99) [25] |
| 78–130 µm | −0.12 (0.90) [12] | −0.10 (0.87) [14] | −0.084 (0.84) [18] | −0.075 (0.84) [19] | −0.032 (0.86) [45] | −0.032 (0.86) [43] |
| 156–260 µm | −0.036 (0.85) [1] | −0.013 (0.71) [3] | −0.021 (0.75) [14] | −0.011 (0.69) [13] | −0.013 (0.80) [32] | −0.013 (0.79) [33] |
| 286–520 µm | **−0.026 (0.89)** [5] | **0.000 (0.59)** | −0.012 (0.73) [18] | −0.001 (0.58) | −0.001 (0.56) | −0.001 (0.59) |
| > 520 µm | −0.023 (0.90) [−2] | +0.009 (0.58) | −0.010 (0.70) | +0.002 (0.51) | −0.001 (0.47) | −0.000 (0.38) |

- **Beyond 260 µm, the far mean is the reference term:**
  - Uniform: ratio −0.023 to −0.026 at both 286–520 µm and > 520 µm.
  - Zero lag: [−2, 5] µs.
  - Same sign: ~0.9.
  - Near-threshold dominated, and gone in f.
- **Within 260 µm there is a genuine own field (hypothesis 3, partly):**
  - The decay matches the footprint agent's a(d)/a(0).
  - No sign reversal on average (same-sign fraction 0.7–0.99).
  - For large units the lag grows from 25 µs (26–52 µm) to 43–45 µs (78–130 µm), then reads ~33 µs (noisier) at
    156–260 µm.
  - That is an apparent ~2 m/s over the first 100 µm, consistent in kind with the somato-dendritic propagation the
    axonal agent described (it measured 0.8–1.1 m/s by fitting trough times; my cross-correlation lag is a different
    estimator).
- **60 µV f0:**
  - Near-threshold (< 100 µV) far ratio in m: −0.075 at 286–520 µm and −0.066 beyond, against +0.007 / +0.021 in f.
  - > 200 µV: −0.001 in m and in f, with the same lags (26 → 43 µs).
- **SFA03 100 µV (m only):**
  - Far ratio at 286–520 µm: near-threshold −0.053, > 100 µV −0.038, > 200 µV −0.020; > 520 µm: −0.037 / −0.030 /
    −0.023 (f2 identical to ±0.002).
  - The far mean does not decay with distance beyond 260 µm and is still 2% for large units. That fits the electrical
    copies and shared noise in A, not an own field.
- **Hypotheses.** Hypothesis 3 explains the structure within ~260 µm and nothing beyond. Hypothesis 5 explains RS58's
  far mean. No component class shows the dendritic sign reversal at > 260 µm (f ratios ≤ 0.009, opposite sign at
  most 1% of the peak, near-threshold > 520 µm only).

## C. Excess covariance by state

**How the measured noise covariance N was estimated** (extraction README, `extract_shank.py`).
- Samples: from the un-zeroed preprocessed traces, inside the artifact-removed intervals and the position window, and
  ≥ 2 ms (60 samples) from every 60 µV detection on the shank.
- Channel covariance from 600k samples, drawn per chunk in proportion to the chunk's share of the window (seed
  1000 + sort group).
- The whole session window, all states pooled, held-out time included.
- The pilot amplitude fits use this `noise60.npz`.
- Spike-free fraction is lower while running (noise_state: 0.28–0.49 vs 0.59–0.78). So N under-weights running and,
  if anything, underestimates running noise.

**State noise.**
- Source: noise_state's 0.1 s spike-free bins, pooled per state (same rule; the pooled all-bin covariance reproduces
  N, SD ratio 0.991–1.000).
- RS58 far-contact noise variance: running 119.8 µV² and still 98.2 µV², against N's 104.9 (100 µV cells).
- The reference electrode alone (spike-free, my sampling, `out/ref_spikefree_rs58.json`): var(r) 116–147 µV² running
  vs 89–124 µV² still, depending on the probe.

**Method.**
- Hard assignment; residual = mark − component's overall mean (as the model uses one mean).
- Covariance per component and state on the full shank. Excess E = C_res − N, and E_s = C_res − N_state.
- Reported: trace over far contacts / trace(N) over far contacts. Leading eigenvector of E_far: extent = participation
  ratio × 26 µm, and |cos| with the uniform vector.
- Weighted by spike count; 95% CI by bootstrap over components. 'still' = speed ≤ 4 cm/s.
- mua_burst and ripple are noise_state's labels (both still only): all-shank 60 µV MUA z > 3, and single-channel LFP
  150–250 Hz envelope z > 3 for ≥ 15 ms, the **ripple proxy**.

| | RS58 100 µV f0: running | still | RS58 60 µV f0: running | still | mua_burst | ripple proxy | SFA03 100 µV f0: running | still | mua_burst | ripple proxy |
|---|---|---|---|---|---|---|---|---|---|---|
| spikes (components) | 630k (420) | 340k (329) | 2.0M (684) | 1.1M (634) | 2.6k (18) | 632 (5) | 393k (395) | 600k (465) | 11k (64) | 5.0k (35) |
| excess / N, far | **0.23** [0.19, 0.28] | **0.00** [−0.03, 0.04] | 0.28 [0.24, 0.32] | 0.04 [0.01, 0.08] | 0.16 | 0.13 | 0.10 [0.06, 0.15] | 0.07 [0.03, 0.12] | 0.44 [0.29, 0.63] | 0.65 [0.44, 0.87] |
| excess / N_state, far | **0.067** [0.034, 0.10] | **0.077** [0.047, 0.115] | 0.12 [0.09, 0.16] | 0.11 [0.08, 0.16] | 0.26 [0.11, 0.47] | 0.19 [−0.01, 0.34] | 0.08* | 0.09* | 0.35* | 0.48* |
| excess per far contact (µV², vs N) | 23.0 | 0.4 | 30.5 | 4.2 | 17.0 | 16.1 | 13.7 | 10.1 | 57.4 | 88.2 |
| leading eigvec extent (µm) | 218 | 126 | 209 | 139 | 117 | 133 | 183 | 159 | 205 | 206 |
| \|cos\| with uniform | 0.69 | 0.24 | 0.66 | 0.32 | 0.44 | 0.54 | 0.43 | 0.41 | 0.68 | 0.74 |
| common-mode excess (µV², far average; noise 60) | 9.4 | −2.4 | 12.5 | −0.9 | −0.4 | 2.5 | 2.8 | 2.7 | 28.2 | 51.9 |

\* SFA03 state noise exists only for the 6 shanks noise_state measured (0, 1, 4, 6, 7, 12). The burst and ripple labels
also cover only those shanks.

- **Per shank, RS58 100 µV f0, excess / N_state:**
  - running −0.01 to 0.11 (sg8 highest);
  - still −0.01 to 0.13;
  - vs N: running 0.07–0.34, still −0.09 to 0.08.
  - Fold 2: running 0.072, still 0.083.
- **Pooled per-spike far whitened residual power − 1** (relative to N; includes component-mean misfit):
  - RS58 100 µV: running 0.24, still 0.06, still_quiet 0.04, mua_burst 0.34, ripple proxy 0.50.
  - RS58 60 µV: 0.28 / 0.07 / 0.06 / 0.37 / 0.70 [0.49, 0.93].
  - SFA03: 0.16 / 0.11 / 0.07 / 0.46 / 0.63.
- **Reference part (RS58).**
  - Within component and state, var(r) at spikes is 122 µV² running and 96 still, against spike-free 116–147 and
    89–124. So the reference does not add variance at spike times beyond its state level.
  - Removing r (f = m + r) does not reduce the far common-mode variance at spikes (running 69 → 71 µV², still 58 → 54).
    The hardware-referenced channels share a common signal of similar size.
- **Reconciling the features agent's 27%** (`scripts/floor_check.py`, same 421 components, mixture-weight weighted):
  - fitted model 0.23;
  - empirical residual covariance of the assigned spikes 0.16;
  - empirical with whitened eigenvalues floored at 1 (the package's noise floor) **0.26**;
  - soft-responsibility weighted 0.14.
  - So about 60% of the model's far 'excess' is made by the floor raising sub-noise directions. Still-period residuals
    sit below N (state noise 98 vs 105 µV²), and selection truncates variance. The data's own far excess is 15–16% of
    N, and most of it is the running-noise level.

**Verdict.**
- The state difference vs N (23% running vs 0% still) is the background noise level changing with state (hypothesis 1,
  hash). It mostly vanishes against state-matched noise: 7% and 8%, the same in both states.
- That remaining spike-locked excess is broad (130–220 µm, more uniform while running) and only 5–12% of noise.
- Burst and ripple-proxy spikes carry 2–5× more excess, broad and common-mode, consistent with population events
  (hypothesis 2 / 4 at the population level), but they are < 1% of RS58 spikes.
- On SFA03 the ripple-proxy excess (48% vs state noise, cos 0.74, 52 µV² common mode) could include ripple-band
  leakage, since the 300 Hz high-pass passes 1–12% of 200–250 Hz. Burst and ripple-proxy spikes are 1.6–3% of
  spikes, with labels on only 6 of 14 shanks.

## D(i). Is far-field information place or state? Crop costs split by running and still time

**Method** (`scripts/decode_split.py`).
- Decoding uses checks' `decodelib` context (data, span and frozen-mark flat exactly as the pilot) and the features
  agent's `crop_mixture` (imported read-only). The flat is rebuilt from each cropped model.
- For the model and the flat, I took per-bin evidence increments c_t = log Σ_b p(b_t | y_<t) p(y_t | b_t) from
  `predict(return_outputs=[log_likelihood, predictive_posterior])`. Σ c_t equals the marginal log likelihood to
  ≤ 0.002 nats.
- HMM information while running (speed > 4 cm/s) or still = Σ (c_model − c_flat) over that state's observed bins,
  divided by the seconds in that state. This is the HMM split the brief asked for, so it was possible.
- Local information is split the same way.
- Spread: 10 contiguous blocks of the fold. Fold 2 and SFA03 ran with 3 variants only, for budget.

RS58 100 µV fold 0 (242 s: 90.7 s running, 151.5 s still). Values are Δ vs dense, in nats per second of that state.

| variant | info total | info running | info still | Local running | Local still | blocks Δ running (min…max) | blocks Δ still |
|---|---|---|---|---|---|---|---|
| dense (absolute) | 227.94 | 378.39 | 137.83 | 306.10 | 6.16 | | |
| raw mean-only 260 µm | **−5.97** | **−5.72** | **−6.11** | −8.05 | −9.08 | −8.8 … −0.5 (9/9 < 0) | −9.7 … −3.4 (10/10) |
| raw covariance-only | −5.54 | **−12.79** | **−1.20** | −11.31 | +0.43 | −18.8 … +7.3 (8/9 < 0) | −2.2 … +1.5 (9/10 < 0) |
| whitened mean-only | −1.89 | **+9.73** | **−8.85** | +7.11 | −5.20 | −1.8 … +18.1 (8/9 > 0) | −14.5 … −2.2 (10/10) |
| whitened covariance-only | −4.89 | −3.82 | −5.53 | −2.13 | −1.48 | −8.0 … +3.0 (8/9 < 0) | −8.0 … −1.4 (10/10) |

(The first block has no running time.)

RS58 100 µV fold 2 (242 s: 121.0 s running, 121.2 s still). Dense: 266.78 total (pilot 266.776), running 353.36,
still 180.36.

| variant | info total | info running | info still | Local running | Local still | blocks Δ running | blocks Δ still |
|---|---|---|---|---|---|---|---|
| raw mean-only 260 µm | −4.58 | **−4.98** | **−4.18** | −6.11 | −5.35 | −10.9 … −1.1 (10/10 < 0) | −7.1 … −2.4 (10/10) |
| raw covariance-only | −7.12 | **−13.78** | **−0.48** | −10.68 | +0.31 | −19.4 … −7.2 (10/10) | −1.9 … +0.9 (7/10 < 0) |

Both folds agree:
- The raw mean costs the same per second running and still: fold 0 −5.7 / −6.1, fold 2 −5.0 / −4.2.
- The raw covariance costs almost only in running: −12.8 / −1.2 and −13.8 / −0.5 nats/s.

**Per held-out spike.** Spike rate is about 2× higher while running (RS58 f0 1211 vs 618 Hz, f2 1140 vs 522 Hz).

| millinats per spike (running / still) | raw mean | raw covariance |
|---|---|---|
| fold 0 | −4.7 / −9.9 | −10.6 / −1.9 |
| fold 2 | −4.4 / −8.0 | −12.1 / −0.9 |

So per spike the far mean matters *more* during immobility (2×), and the far covariance almost only while running.

**Running bins split by speed tercile** (`scripts/speed_split.py` on the saved per-bin increments, no new decode;
nats/s within each class; terciles 4–13 / 13–43 / > 43 cm/s on f0, 4–14 / 14–46 / > 46 cm/s on f2):

| | still | run slow | run mid | run fast |
|---|---|---|---|---|
| raw mean-only, f0 / f2 | −6.1 / −4.2 | −5.3 / −4.5 | −2.9 / −5.6 | −9.0 / −4.8 |
| raw covariance-only, f0 / f2 | −1.2 / −0.5 | −1.3 / −1.0 | −16.6 / −16.3 | −20.5 / −24.1 |
| whitened mean-only, f0 | −8.9 | +0.1 | +15.6 | +13.5 |
| whitened covariance-only, f0 | −5.5 | −0.9 | −5.1 | −5.5 |

- The far covariance's value grows with speed: slow running behaves like immobility, and fast running costs most.
  That is the shape of the speed-dependent background (noise_state: noise rises monotonically with speed).
- The far mean's value is flat across speed and immobility.

**SFA03 100 µV fold 0, first 300 s of the held-out fold** (116.5 s running, 183.5 s still; 3 variants). Dense: 133.70
total, running 242.28, still 64.77. The features agent's full-fold crop numbers cover a different span.

| variant | info total | info running | info still | per spike, running / still (mnats) | Local running | Local still | blocks Δ running | blocks Δ still |
|---|---|---|---|---|---|---|---|---|
| raw mean-only 260 µm | −32.34 | **−50.89** | **−20.56** | −113 / −92 | −49.00 | −23.35 | −76.6 … −41.0 (10/10) | −25.9 … −17.4 (10/10) |
| raw covariance-only | −9.23 | −17.91 | −3.73 | −40 / −17 | −14.09 | −3.29 | −46.3 … −10.3 (10/10) | −7.0 … +0.1 (9/10 < 0) |

- On SFA03 the raw far mean costs ~10× more than on RS58, in both states.
- Per spike it is similar running and still (−113 vs −92 mnats). Per second it is 2.5× larger running only because
  spikes are twice as frequent.
- Given A, this is the electrical copies (contacts that carry 30–94% of a distant spike are, to the model, a second
  look at the same spike) plus shared-noise selection. It is not state.

**Reading.**
- **Raw mean.** The cost of cropping the raw far mean is the same per second running and still (−5.7 vs −6.1), and
  2× larger per spike while still. It does not disappear within running, so it is not running-vs-immobile state.
  - From A, that mean is the reference term −E[r | spike]. It depends on how close each component sits to the
    detection threshold, so it is a component-identity signature that helps tell near-threshold components apart in
    every state.
  - It is a detection artefact. It is still legitimate mark information: it is reproducible and goes with the unit.
- **Raw covariance.** The far covariance's value is concentrated in running time (−12.8 vs −1.2). This matches C: the
  far excess covariance is mostly the running-state background level.
  - Without it, running spikes' extra far-contact noise is misread as identity evidence. The cost is position
    information *within* running, where running-vs-immobile is constant. So it is not carrying the running / immobile
    distinction.
  - It does track within-running state. Its cost rises with speed (−1 at 4–13 cm/s, −16 at 13–45 cm/s, −20 to −24
    above), as the background noise does (noise_state: 0.91 → 1.16 from < 1 to > 32 cm/s).
  - So the far covariance models a speed-dependent noise level. Its decoding value appears where that noise is high.
    Because speed is place-correlated on a track, part of what it buys may be speed-as-place. These splits cannot
    separate that from better identity under high noise.
- **Whitened mean.** Cropping the whitened mean trades states: running gains +9.7, still loses −8.9, consistent
  across blocks. So the whitened far mean helps still-period decoding and hurts running decoding. A state-dependent
  piece is present, but in opposite directions, and it nets to −1.9.
- **SFA03.** The far mean's large value is the same per spike in both states. The covariance is again
  running-heavier (2.4× per spike).
- **Answer for D (RS58).** Neither far part is mainly behavioural-state information:
  - The far mean is a detection / reference signature that pays off equally in both states.
  - The far covariance is needed to absorb running background noise and pays off as place information within
    running.
  - The concern that the far field decodes 'immobile at wells vs running' is not supported by these splits.
  - The far covariance does follow running speed, through the speed-dependent hash. Whether that adds speed-correlated
    place information or only protects component identity at high noise is not resolved.

## D(ii). Do far-contact residuals predict running vs immobile?

**Method.**
- Held-out fold spikes only, using the fold's own fit (components fitted on the other folds).
- Scalar AUCs, and a logistic regression trained on training-fold spikes and scored on held-out spikes.
- Features: far whitened residual power, far common-mode residual (signed and absolute), |r(t_spike)|.
- Baseline: the component's training-fold running fraction (component identity, which carries place and therefore
  state).

| AUC, held-out | far whitened power | \|far common mode\| | \|r\| at spike | logistic, far features | component identity | identity + far features | peak amplitude |
|---|---|---|---|---|---|---|---|
| RS58 100 µV f0 | 0.612 | 0.531 | 0.542 | 0.615 | 0.672 | 0.688 | 0.486 |
| RS58 100 µV f2 | 0.592 | 0.527 | 0.521 | 0.590 | 0.670 | 0.679 | 0.501 |
| RS58 60 µV f0 | 0.611 | 0.529 | 0.529 | 0.611 | 0.658 | 0.673 | 0.503 |
| SFA03 100 µV f0 | 0.569 | 0.496 | – | 0.573 | 0.616 | 0.623 | 0.513 |
| SFA03 100 µV f2 | 0.513 | 0.500 | – | 0.514 | 0.621 | 0.622 | 0.489 |

- Per shank, RS58 100 µV f0 far-power AUC: 0.54–0.67.
- Far residuals carry some state (AUC ~0.6), as expected from the 14% higher running noise. They add 0.01–0.02 AUC to
  component identity.
- The far residual *mean* (common mode, reference) carries almost none (0.50–0.54).
- The state signal sits in residual power, which the dense model represents as the excess covariance, not in the far
  mean.

## E. Shape of the far-contact residual within the clip

**Method.**
- For each spike, the far-contact residual clip is (clip − its component's mean clip) on contacts > 260 µm from the
  peak, 28 samples, −0.47 to +0.43 ms.
- Least squares onto a constant plus a linear trend (the 'slow' part); the remainder is the fast part.
- Control: the same decomposition of the central 28 samples of 5,000 spike-free noise-bank windows per shank.
- 'Overlap-like': the far residual's most negative sample, in units of noise SD, below the noise bank's 1st percentile
  (so 1% expected from noise).
- Bootstrap CIs over spikes are ±0.001 for the slow fraction, except the ripple proxy (±0.03).

| | slow fraction: running | still | still_quiet | mua_burst | ripple proxy | spike-free bank | overlap-like: running | still | mua_burst | ripple proxy |
|---|---|---|---|---|---|---|---|---|---|---|
| RS58 100 µV f0 | 0.164 | 0.158 | 0.155 | 0.175 | 0.211 [0.18, 0.25] | 0.149 | 5.7% | 3.4% | 5.8% | 5.9% |
| RS58 100 µV f2 | 0.163 | 0.157 | 0.155 | 0.175 | 0.204 | 0.149 | 5.8% | 3.4% | 5.6% | 5.5% |
| RS58 60 µV f0 | 0.159 | 0.153 | 0.151 | 0.168 | 0.244 [0.22, 0.27] | 0.149 | 6.9% | 4.2% | 6.7% | 7.2% |
| SFA03 100 µV f0 | 0.598 | 0.623 | 0.620 | 0.656 | 0.660 | 0.614 | 4.8% | 3.8% | 8.2% | 9.7% |

- **RS58.** The residual is spike-band noise in shape. Its slow share is 1–1.5 percentage points above spike-free noise
  in ordinary running and still spikes, and 5–10 points above in the rare ripple-proxy spikes.
  - A slowly varying hash envelope or band-limited leakage would add slow share. Here it is small, and the 600 Hz
    zero-phase high-pass makes true ripple-band (150–250 Hz) leakage impossible: gain ≤ 7×10⁻⁵.
  - The slow excess in ripple-proxy spikes is 600–1100 Hz content (the lowest frequencies a 0.93 ms window holds).
    That fits overlapping slow spikes or the MUA envelope during population events, not LFP.
- **Overlapping spikes (hypothesis 4).** They are present but minor: 2.4–6.2 percentage points above the 1% expected
  from noise. More while running (5.7–6.9%) than still (3.4–4.2%), and most in burst and ripple-proxy spikes. They are
  spike-shaped and local, and do not account for the broad uniform excess.
- **SFA03.** 61% of even spike-free noise variance is slow within the window. The 300 Hz high-pass passes the 300 Hz
  pickup at half amplitude (and 420 Hz fully), and lets more low-frequency spike-band power through. The spike
  residuals match the noise in this respect (0.60–0.62), rising to 0.66 in burst and ripple-proxy spikes.
- **Spectrum.** A proper spectrum was taken from short stretches of the raw recording (next block). Clips alone cannot
  resolve the ripple band. They can only say the residual is not more slow than spike-free noise.

**Raw-recording check (RS58)** (`scripts/noise_raw.py`, `out/noise_raw_rs58.{json,npz}`).
- **Data and validation.** Eight 15 s stretches spread over the session (120 s). All 512 raw channels read read-only;
  each shank and its reference band-passed as Spyglass did.
  - m = f − r reproduces the cache marks at 16,000–60,000 detection samples per shank: max error 0 µV on 9 shanks and
    ≤ 0.11 µV on 2 (filter chunk edges).
- **Spike-free noise by state** (≥ 2 ms from 60 µV detections, outside artifact intervals; mean over 11 shanks):

  | µV² | running | still | running / still |
  |---|---|---|---|
  | referenced contact m, per-channel variance | 136.5 | 108.9 | 1.25 |
  | hardware-referenced f = m + r | 128.0 | 102.0 | 1.25 |
  | reference electrode r | 122.0 | 107.1 | 1.14 |
  | shank-average m (common mode) | 72.4 | 61.0 | 1.19 |
  | shank-average f | 63.8 | 54.1 | 1.18 |

  - The running increase is present at every contact, in both referencing schemes, and at the reference electrode.
  - It is broadband: random-window far-contact power running / still is 1.17, 1.19, 1.13 and 1.04 at 0.6–1, 1–2, 2–4
    and 4–6 kHz. It falls off toward 6 kHz, as multi-unit hash does.
  - Correlation of a referenced channel with r is −0.43 to −0.60 in both states.
  - So the background (hypothesis 1) is a broad hash whose level follows state. Through the single-electrode
    reference, the reference site's own hash is added to every contact as common mode.
  - (These 120 s give a larger running / still ratio, 1.25, than noise_state's whole-session +14% / −7%. That is a
    sampling difference, not a contradiction.)
- **Power around spikes** (256-sample Hann windows, ±4.3 ms around 100 µV detections, on contacts > 260 µm from the
  spike's peak, against random windows in the same state; 1,357 running and 1,090 still windows; *mean* power, so
  heavy-tailed):

  | | 0.6–1 kHz | 1–2 kHz | 2–4 kHz | 4–6 kHz |
  |---|---|---|---|---|
  | running: far m | 1.03 | 1.04 | 1.03 | 1.02 |
  | running: r | 1.07 | 1.06 | 1.03 | 1.02 |
  | still: far m (shank range 0.95–3.5) | 1.63 | 1.45 | 1.48 | 1.54 |
  | still: r | 3.1 | 5.0 | 6.1 | 4.9 |

  - **While running,** the signal around a spike is ordinary running background (+2–4%).
  - **While still,** spikes come in population bursts. The ±4 ms around a still spike carries 1.5× the background
    power on far contacts, and several-fold at the reference site. It is broadband (flat from 0.6 to 6 kHz), so it is
    multi-unit activity (other spikes), not LFP.
  - It sits mostly outside the ±0.47 ms clip. At the detection sample the still-period residual excess is only 8% of
    state noise (check C).
  - Clip-level ripple-band content cannot be resolved; this spectrum covers 0.6–6 kHz only, because the stored signal
    has nothing below 600 Hz.
- **Common mode in both datasets.** The shank-average signal carries 53–56% (RS58) and 58–62% (SFA03) of a single
  contact's spike-free variance.
  - On RS58 the reference electrode is the largest part: r explains ~30% of each contact's variance, corr −0.43 to
    −0.62.
  - On SFA03, which has no software reference, it is the hardware reference or pickup. The SFA03 marks reproduce
    from raw to ≤ 2.2 µV (filter-edge differences at 300 Hz).
  - SFA03 random-window power running / still is 0.89 / 0.95 / 1.13 / 1.15 / 1.05 at 0.3–0.6 / 0.6–1 / 1–2 / 2–4 /
    4–6 kHz. Still periods have *more* power below 1 kHz, which fits the 300 Hz pickup rather than hash.
  - SFA03 spike / random window power on far contacts is 1.12–1.17 (running) and 1.16–1.23 (still) below 4 kHz.



## Hypotheses: scorecard

| hypothesis | RS58 | SFA03 |
|---|---|---|
| 1. State-dependent background (hash) | **Yes, as the noise level.** Spike-free noise is +14–25% running at every contact and at the reference. It accounts for the running far excess vs average noise (23% → 7% vs state noise). Spike-locked excess beyond state noise: 7–12%. | Partly. The state excess is small (vs N: running 10%, still 7%); still periods have more < 1 kHz power (pickup). |
| 2. Spike-locked population events (theta, gamma, ripple; ripple-band leak) | Ripple-band leak **excluded** by the 600 Hz zero-phase filter (gain ≤ 7×10⁻⁵ at 250 Hz). Population events show as broadband multi-unit power around still spikes (±4 ms: 1.5×) and in burst / ripple-proxy spikes (2–5× excess), together < 1% of spikes. A sub-µV co-activation term reaches every contact through the reference (+0.1 to +1.4 µV, larger still). | Burst / ripple-proxy spikes carry 35–48% excess vs state noise, broad and common-mode. Ripple-band leak possible (gain 0.013–0.12 at 200–250 Hz); ~3% of spikes. |
| 3. Unit's own extended field | **Within ~260 µm only:** decay 0.4 → 0.1 → 0.01 of the peak, lag growing to 30–45 µs for large units, no sign reversal. Nothing measurable beyond 260 µm once r is removed (≤ 0.2%). | Not separable from the electrical copies; the far mean does not decay with distance. |
| 4. Overlapping spikes | Present, minor: 2.4–6.2 percentage points of spikes above the 1% noise level; local and spike-shaped; more in running and bursts. | Similar: 1.8–8.7 percentage points above noise. |
| 5. Referencing / pickup | **Main mechanism.** Single-electrode reference per probe. The far mean is −E[r \| spike] (slope ≈ 1, R² up to 0.99), mostly detection-selected noise (same sign as peak, near-threshold); an opposite-sign copy for units next to the reference; 7% reference-driven detections on sg6. | No software reference, but 58–62% common-mode noise and contacts copying 30–94% of distant spikes (bridging, crosstalk or channel map); line pickup on sg12 / sg15; slow non-spike events. |

## Conflicts with earlier reports

- **features2 (local supports).** "Shared, spike-coincident broad signal, plausibly co-active population and far-field
  components." On RS58 the mean part is mostly not neural: it is the reference electrode's noise selected by detection,
  plus a reference copy for units next to the reference. Its 27% far excess is partly an artifact of the noise floor:
  the data give 15–16%, and flooring the empirical covariance reproduces 26%. Most of the real excess is the running
  noise level. Its decode numbers reproduce exactly (orig 227.94, raw mean-only −5.97).
- **line_lfp_leak.** "300 Hz is below the 600 Hz high-pass" is true for RS58 but not for SFA03, whose recording was
  filtered at 300–6000 Hz. The 300 Hz pickup passes at half amplitude and 420 Hz at full. Its "no LFP / ripple leakage
  through a 600 Hz high-pass" also holds only for RS58.
- **farfield_background.** "Near-threshold spikes have broader footprints than scaled copies of large units (106 vs
  56 µm)." Part of that breadth is likely the reference term, which is uniform across contacts and largest near
  threshold (E[r] = 5.8 µV for 60–80 µV spikes). Its rescaled-copy control used noise-bank windows, which contain r's
  *unselected* noise but not the threshold-selected r. I did not recompute that footprint statistic after removing r.
  That is the cheapest follow-up for that claim.
- **noise_state.** "About 40% of the running excess is common-mode." With the single-electrode reference, a
  common-mode term is expected: the reference site's own hash enters every contact. The reference variance rises
  10–20% running. This explains rather than contradicts it.
- **footprint.** "a(50 µm)/a(0) ≈ 0.1." Consistent with my 26–52 µm ratio of 0.30–0.42 and 78–130 µm ratio of 0.03–0.10.

## What remains unknown, and the cheapest next tests

- **Does removing the reference term change decoding?**
  - Re-reference the marks to the hardware signal (f = m + r: r is now on disk for every RS58 spike) and refit, or
    re-whiten with N_f. The selected-noise far mean then disappears by construction.
  - Cheaper, CPU-only, no refit: decode with every component's far mean replaced by −E[r | k] predicted from its
    peak amplitude (a threshold-selection model). If it recovers the raw mean-only crop loss (−6 nats/s), the far-mean
    information is the selection signature. About 30 min on 4 cores, reusing `decode_split.py`.
- **Speed vs identity for the far covariance.** Its value grows with speed (done above). The cheapest separating
  test, CPU-only: re-decode with each component's far covariance replaced by a speed-binned noise term shared by all
  components (N_state(speed) on far contacts), with no component-specific far excess.
  - If that recovers the −13 nats/s running loss, the far covariance is only a noise-level model, and a speed- or
    state-dependent noise covariance in the package would replace it.
  - Cost: about 30 min on 4 cores, plus extending `decode_split.py` to per-bin noise (the noise_state agent's per-bin
    covariances exist).
- **SFA03 electrical copies.** Check the probe channel map and bridging for the listed contacts (sg0 c8, sg3 c20,
  sg14 c4 / 6 / 7, sg15 c1 / 4 / 8 / 12 / 19 / 28, sg12 c13), for example by spike-free correlation of those pairs in
  the raw data (minutes with `noise_raw.py`'s covariances, already saved in `out/noise_raw_sfa03.npz`). I did not do
  this.
- **Raw channel 449 is a bit-exact duplicate of reference electrode 321** in the RS58 raw file. It is on a probe not in
  the RS58 spec, so it is harmless here, but it points to a channel-map quirk in the acquisition.
- **Not done:**
  - RS58 60 µV and SFA03 fold 2 decodes (budget).
  - A per-window median spectrum. The still-spike power ratio is a mean, so heavy-tailed; the shank range is
    0.95–3.5.

## Files (all under `/cumulus/edeno/lowocc/benchmark/priors/farfield_structure/`)

- **Reference identification:** `scripts/ref_identify.py`, `out/ref_rs58_sg*.json`, `out/ref_sfa03_sg*.json`.
- **Reference signal:** `scripts/ref_signal.py`, `out/refsig/rs58_e{65,160,321}_{r,t}.npy` (+ `.json` checks).
- **Spike-free reference by state:** `scripts/ref_acf.py`, `out/ref_spikefree_rs58.json`.
- **Per-component and per-spike statistics:** `scripts/comp_stats.py`, `out/comp/<ds>_<thr>_f<f>_{comps.json,spikes.npz,summary.json}`.
- **Tables:** `scripts/summarize_comp.py`, `brief.py`, `out/comp/*_tables.json`.
- **Selection model, crosstalk, reference tail, SFA03 artifacts:** `scripts/selection_coef.py`, `crosstalk.py`,
  `ref_tail.py`, `sfa03_artifacts.py`, `out/comp/*_{selection,crosstalk,reftail,artifacts}.json`.
- **Floor reconciliation:** `scripts/floor_check.py`, `out/floor_check_rs58_thr100_f0.json`.
- **Raw noise and spectra:** `scripts/noise_raw.py`, `out/noise_raw_{rs58,sfa03}.{json,npz}`.
- **Decodes:** `scripts/decode_split.py`, `speed_split.py`, `out/decode/rs58_thr100_f0.json` (+ `_rows.npz`, `_speed_split.json`),
  `out/decode/q3_rs58_thr100_f2.json`, `out/decode/q3_sfa03_thr100_f0_300s.json`.
- **Validation:** `out/validate_offsupport_rs58_thr100_f0.jsonl`, `out/decode/smoke.json`.
- **Logs:** `logs/` (`steps.log` lists every step and its exit code).
- **Run scripts:** `run_ref_*.sh`, `run_refsig_rs58.sh`, `run_comp.sh`, `run_queue2.sh`, `run_queue3.sh`.
- **tmux sessions:** `farfield_structure` and `farfield_structure_q3`; both end when their queue finishes.
