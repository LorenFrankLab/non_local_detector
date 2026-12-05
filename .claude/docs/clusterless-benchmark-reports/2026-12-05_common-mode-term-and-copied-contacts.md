# Common-mode term in the likelihood, and copied contacts (follow-up)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/farfield_structure/common_mode/` (`out/`, `logs/`, run scripts); code in
`../scripts/` (`decode_cm.py`, `summarize_cm.py`, `cm_brief.py`, `cm_checks.py`, `copy_pairs.py`).
- CPU only on breeze cores 88–91, `nice 19` / `ionice -c3`, no GPU, no database.
- tmux sessions: `farfield_common_mode` and `farfield_common_mode3`.
- About 2.5 CPU-hours.
- The 60 µV fold-0 run was dropped for the crop-plus-term composites, which answer the main question more directly.
- The network to UCSF dropped during the composites, so those results are not in this report.
- This file could not be copied to the server either. It is at
  `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/ff/CM_REPORT.md`,
  for `common_mode/AGENT_REPORT.md`.

## Answer

**Measured.**
- Handling the shank-uniform direction with one shared, position-free term changes the RS58 dense fits by
  ≤ 0.2 nats/s in total, on both folds. This was done either by marginalizing it out (V1) or by giving it the measured
  reference variance ×1 or ×4 (V3).
- Running, still, speed classes, identity / multi-unit parts, coverage, MAP error, ripple-proxy P(non-local) and the
  non-local events kept are all unchanged (non-local events kept: 334 / 335 and 309 / 312).
- V1 is invariant to adding the reference back: max |Δ log density| 0.03–0.6 nats, against up to 8,000 for the dense
  model.
- It does not reduce the position evidence of reference-driven detections: sg6 spikes on r > 3 SD give 0.54 → 0.55
  nats per spike. V1 cannot undo which events were detected.
- **SFA03:** V1 changes nothing (−0.2 nats/s).
- **Not measured yet:** whether one shared term can *replace* the per-component far structure, i.e. the
  crop-plus-term composites. They were running on breeze when the network to UCSF dropped (about 20:25 PST) and could
  not be read. Only the reproduced `rawcov260` baseline (222.4026) came back.

**Inferred.**
- The dense fits already discount the uniform direction, because every component is floored at the measured noise,
  which contains the reference's variance.
- V1 removes *all* information in the shank-uniform direction, and costs ≤ 0.2 nats/s, even within running at high
  speed. So the crop losses cannot sit in that direction:
  - the far covariance's 13–24 nats/s while running;
  - the far mean's −5 to −6 nats/s.
- The far covariance's value is therefore in non-uniform far structure.
  - **Prediction:** rawcov260 + V1 still loses about 13 nats/s running, so one shared term does not replace it.
  - Untested, since those runs could not be retrieved.
- The far-mean crop loss would come from the step that zeroing creates: near contacts keep the reference offset and
  far contacts go to 0.
  - **Prediction:** setting far means to each component's own uniform offset (rawmeanc260) recovers most of it.
  - Untested.
- So a common term is the right tool for making the likelihood blind to a referencing choice. On RS58 it is not a
  substitute for the per-component far covariance.

**Copied contacts (measured).** The proposed warning rule: spike-free correlation > 0.5 after removing the shank
average, between contacts > 100 µm apart.

| dataset | flagged pairs | of |
|---|---|---|
| RS58 | 6 | 4,160 |
| SFA03 | 94 | 5,592 |
| j16 | 0 (within-tetrode test) | – |

- The strongest pairs are near-identical copies: raw correlation 0.95–0.98, spike amplitude ratio ≈ 1 in both
  directions. Most are 4 or 8 contacts apart in contact order and are not neighbours in hardware channel number.
- The single-contact copies I listed in the first report (sg0 c8, sg14 c4, …) were mostly single components and are
  *not* spike-free copies. That list is corrected here.

## Part 1, method: a common-mode term in the likelihood (post hoc on the dense fits)

**Formulas** (`scripts/decode_cm.py`).
- **Model.** Component k is N(m; µ_k, Σ_k) in raw µV. The fit stores it in whitened coordinates y = m W, with
  W = N^{-1/2} symmetric (N the measured spike-free noise covariance):
  - mean µ_y = µ_k W;
  - covariance S_y = W Σ_k W, eigenvalue-floored at 1, i.e. Σ_k ≥ N.
- **Common signal.** A common additive signal c on every contact, m → m + c·1, moves y by c·v with v = W 1 (W
  symmetric).
- **V3** (finite shared variance):
  - Σ_k' = Σ_k + s² 11ᵀ, i.e. S_y' = S_y + s² v vᵀ.
  - s² = A × the spike-free variance of the stream's reference signal r (98–133 µV², from `out/ref_spikefree_rs58.json`),
    with A = 1 or 4.
  - Means are unchanged. The new covariance is eigendecomposed and stored back in the fit's own (basis, variances)
    form.
- **V1** (common mode marginalized out):
  - lim_{s²→∞} √(2π s² C) · N(m; µ, Σ + s² 11ᵀ) = N(Bᵀm; Bᵀµ, BᵀΣB), with B any orthonormal basis of 1^⊥.
  - Equivalently, precision Σ⁻¹ − Σ⁻¹11ᵀΣ⁻¹ / (1ᵀΣ⁻¹1) and log-determinant log|Σ| + log(1ᵀΣ⁻¹1) − log C.
  - The normalization depends on the component and is kept.
  - Implemented as V3 with s² = 10⁴ × var(r). The omitted constant ½ log(2π s² C) is shared by every component, the
    model and its flat, so it cancels in information vs flat and in Local.
  - It only shifts the mark densities against the package's position-free background term (β q(m), β = 5×10⁻¹³ Hz).
  - **Convergence (measured, 60 s span):** s² = 10³ / 10⁴ / 10⁵ × var(r) give info 61.381 / 61.377 / 61.378 nats/s.
- **Scoring.**
  - Rate maps are unchanged. Each variant's frozen-mark flat is rebuilt from the variant, so every number is
    information vs that variant's own flat.
  - Per-spike Local terms and the identity / multi-unit split follow pilotlib.mixture_diagnostics, computed in numpy
    at the animal's position.
  - **Check (measured):** the variant − dense difference in Σ per-spike terms equals the package's Local difference to
    < 10⁻³ nats/s, since the expected-count part does not depend on the marks.
- **Composites.** A features2 crop (raw µV, 260 µm) applied first, then the term. 'rawmeanc260' sets each component's
  far-contact raw mean to the median of its own far-contact means (a uniform offset) instead of to 0.

**Invariance (measured; `cm_checks.json`).**
- Marks are the band-passed trace at the detection sample on every kept contact, and the reference was subtracted
  sample by sample. Adding r back is therefore exactly m → m + r(t_spike)·1.
- B'm is unchanged by that, so V1 is invariant in exact arithmetic.
- Numerically, on 5,000 spikes per shank, with s² = 10⁴ var(r):

  | | sg0 | sg2 | sg6 |
  |---|---|---|---|
  | V1: max \|Δ log g_k\| (nats) | 0.035 | 0.027 | 0.57 |
  | V1: median \|Δ log g_k\| (nats) | 3–10×10⁻⁵ | 3–10×10⁻⁵ | 3–10×10⁻⁵ |
  | V1: argmax agreement | 100% | 100% | 100% |
  | dense: max \|Δ\| (nats) | 503 | 568 | 8,360 |
  | dense: median \|Δ\| (nats) | 0.68 | 0.73 | 1.28 |
  | dense: argmax agreement | 98.1% | 96.3% | 91.9% |

  The V1 residual is the finite-s² remainder, largest for the huge reference excursions on sg6.
- **What V1 cannot undo:** which events were detected.
  - Detection ran on the referenced signal. A positive r excursion lowers every contact and lets a near-threshold
    spike cross, and broad positive reference excursions create extra 'spikes' (7% of sg6 detections).
  - The detection sample (the local-minimum time on the peak contact) is chosen on the referenced trace.
  - So the spike set, its timing and the threshold-selection bias in each component's amplitude distribution stay.
  - V1 only stops the uniform part of each mark from counting as evidence.

**pca16 equivalent (described, not run).**
- For waveform features z = Φᵀ vec(clip) (clip 28 × C, Φ the fold's noise-whitened PCA basis), a common signal is any
  waveform uniform across contacts: vec(clip) → vec(clip) + (g ⊗ 1) for an arbitrary 28-sample time course g.
- In PCA space this is a 28-dimensional subspace U = Φᵀ (I₂₈ ⊗ 1), truncated to the kept 16 PCs.
- V1 replaces each component's Gaussian by its marginal on the orthogonal complement of span(U) in the (whitened) PCA
  coordinates: precision Σ⁻¹ − Σ⁻¹U(UᵀΣ⁻¹U)⁻¹UᵀΣ⁻¹, with log-determinant correction log|UᵀΣ⁻¹U|.
- V3 adds U S_g Uᵀ, where S_g is the reference's spike-free 28-sample space-time covariance; that is a block of cov_st
  available from r.
- **Caveat.** U is 16 × 28, so it generically has rank 16 in the 16-PC space.
  - Taken literally, V1 on pca16 could remove nearly everything. What matters is U's singular values: how much of
    each PC is a contact-uniform waveform.
  - The post-hoc version therefore needs that spectrum first. It is a few lines from Φ in `features/thr*_pca_f*.npz`;
    I did not compute it.
- **Clean version (needs a refit, not done).**
  - Remove the common mode in clip space before PCA: subtract the across-contact mean waveform at each of the 28
    samples, which removes 28 of 28·C dimensions.
  - Propagate the same projection to cov_st, and recompute PCA and features from the projected clips.
  - For amplitude marks this is exactly V1. For waveforms it also removes a reference r(t) of any shape within the
    clip.

## Part 1, results: RS58 100 µV (measured)

**Dense reproduced first:** fold 0 227.9434 (pilot 227.9438), fold 2 266.776 (pilot 266.776). Per-bin evidence
increments sum to the marginal LL within 0.003 nats.

**Common-mode term on the dense fits.** Δ vs dense; nats/s, except coverage (fraction) and MAP error (cm).

| | fold 0: dense | V1 | V3 ×1 | V3 ×4 | fold 2: dense | V1 | V3 ×1 | V3 ×4 |
|---|---|---|---|---|---|---|---|---|
| info vs flat, total | 227.94 | +0.05 | +0.03 | +0.04 | 266.78 | +0.00 | −0.17 | −0.06 |
| info running | 378.39 | +0.10 | −0.58 | −0.24 | 353.36 | +0.03 | −0.66 | −0.27 |
| info still | 137.83 | +0.02 | +0.39 | +0.21 | 180.36 | −0.02 | +0.33 | +0.15 |
| Local total | 118.52 | +0.23 | −0.09 | +0.07 | 216.51 | +0.14 | −0.04 | +0.07 |
| Local identity, running / still | 223.4 / 25.7 | +0.28 / +0.21 | −0.51 / +0.16 | −0.12 / +0.18 | 227.7 / 68.0 | +0.30 / −0.01 | −0.42 / +0.33 | −0.02 / +0.15 |
| Local multi-unit (spike part), running / still | 389.3 / 14.5 | −0.01 / −0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 297.6 / −148.4 | −0.02 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| 95% coverage (running) | 0.776 | 0.000 | 0.000 | 0.000 | 0.779 | 0.000 | 0.000 | 0.000 |
| median MAP error, running | 6.96 | +0.01 | +0.01 | +0.01 | 7.22 | +0.01 | +0.00 | +0.01 |
| info, run slow / mid / fast | 189.8 / 389.1 / 556.3 | +0.05 / +0.07 / +0.18 | +0.02 / −0.80 / −0.95 | +0.02 / −0.38 / −0.36 | 159.6 / 359.1 / 541.4 | −0.02 / −0.04 / +0.14 | −0.02 / −0.96 / −1.00 | −0.01 / −0.43 / −0.38 |
| ripple-proxy P(non-local) | 0.701 | +0.001 | +0.001 | +0.001 | 0.729 | +0.002 | +0.001 | +0.001 |
| non-local events kept (P > 0.8, ≥ 40 ms) | 335 | 334 | 335 | 335 | 312 | 309 | 310 | 309 |

- Speed terciles: 4–13 / 13–43 / > 43 cm/s (fold 0); 4–14 / 14–46 / > 46 (fold 2).
- Ripple rows: still rows with ripple-band amplitude > mean + 3 SD of still periods (ratecap method); 581 rows on
  fold 0.

**For comparison, the per-component far crops** (earlier, same pipeline; Δ vs dense, nats/s):

| | total | running | still | run mid / fast |
|---|---|---|---|---|
| raw mean-only 260 µm, f0 | −5.97 | −5.72 | −6.11 | −2.9 / −9.0 |
| raw mean-only 260 µm, f2 | −4.58 | −4.98 | −4.18 | −5.6 / −4.8 |
| raw covariance-only 260 µm, f0 | −5.54 | −12.79 | −1.20 | −16.6 / −20.5 |
| raw covariance-only 260 µm, f2 | −7.12 | −13.78 | −0.48 | −16.3 / −24.1 |

**What this says (measured).**
- Marginalizing the shank-uniform direction out of every component, or adding the measured reference variance (×1,
  ×4) along it, changes nothing that matters:
  - |Δinfo| ≤ 0.2 nats/s total and ≤ 0.7 within any state or speed class;
  - coverage, MAP error, ripple-proxy P(non-local) and non-local events unchanged (334/335 and 309/312 kept).
- The shank-uniform direction of the marks carries essentially no information in these fits, and the term does not
  absorb non-local spikes.

**Why (inferred, consistent with Part A of the first report).** The measured noise covariance N already contains the
reference electrode's variance along 11ᵀ (about a third of each contact's noise, ~60 µV² on the shank average). Every
component is floored at N, so the dense model already discounts the uniform direction by roughly the reference's own
variance. Making that variance 4× larger or infinite removes little more.

**Artifact behaviour (measured).** Mean |per-spike Local term| at the animal's position, dense → V1:

| spikes | fold 0 | fold 2 |
|---|---|---|
| top 1% common-mode excursion (\|ū_m − ū_µ_assigned\| ≥ 22.4 µV; n = 2,036 / 2,013) | 0.762 → 0.749 (V1 smaller in 51%) | 0.773 → 0.761 |
| all other spikes | 0.585 → 0.585 | 0.623 → 0.623 |
| sg6 spikes riding r > 3 SD of spike-free r (n = 620 / 548) | 0.538 → 0.545 | 0.601 → 0.615 |
| sg6 other spikes | 0.663 → 0.658 | 0.737 → 0.736 |
| all spikes with r > 3 SD (n = 1,965 / 1,669) | 0.584 → 0.584 | 0.691 → 0.700 |

- Large common-mode excursions lose about 2% of their position evidence under V1. The reference-driven sg6 detections
  do not lose any.
- **Interpretation.** Those events were *detected because of* the reference. After the uniform part is removed, what
  remains of them is a weak local negative deflection at the detection contact, which still matches near-threshold
  components. V1 cannot undo detection (see invariance), so these spikes keep contributing.

## Part 1, results: crop plus common term (does one shared term replace per-component far structure?)

**Status: results not retrieved.** breeze and zephyr were unreachable from this machine for more than an hour after
about 20:25 PST.

Queued in tmux `farfield_common_mode3` (`common_mode/run_cm3.sh`):
- RS58 100 µV fold 0: orig, rawcov260, rawcov260+v1, rawmean260+v1, rawmeanc260, rawmeanc260+v1,
  rawmeanc260+rawcov260+v1 → `common_mode/out/rs58_thr100_f0_crops.{json,_rows.npz,_spikes.npz}`.
- Fold 2: orig, rawcov260, rawcov260+v1, rawmeanc260+v1 → `rs58_thr100_f2_crops.*`.
- Before the drop, orig (227.9434) and rawcov260 (222.4026) had reproduced exactly.

What each composite tests:
- **rawcov260+v1 vs rawcov260 (−5.5 total, −12.8 running).** If the term recovers the running loss, the far
  covariance's value was the uniform direction. If not, it is non-uniform far structure.
- **rawmeanc260 / rawmeanc260+v1** set each component's far mean to its own far-median offset (for example component
  62 on sg2: far contacts −7.3 µV, which is the reference term) instead of 0.
  - If this recovers the −6 nats/s raw-mean crop loss, the far mean is only the uniform offset. A shared term (or the
    offset) can then replace per-component far means.
- **rawmean260+v1** shows whether zeroing the far mean creates a misfit that V1 cannot fix.

The predictions from the measured V1 ≈ 0 result are under 'Inferred' at the top; they are not tested.

How to read them when the network is back:
```
cd /cumulus/edeno/lowocc/benchmark/priors/farfield_structure; source scripts/env.sh
$PY scripts/summarize_cm.py common_mode/out/rs58_thr100_f0_crops /cumulus/edeno/lowocc/benchmark/pilot/runs/rs58_06_r3/thr100_amp_probe_l10_f0
python3 scripts/cm_brief.py common_mode/out/rs58_thr100_f0_crops_tables.json     # deltas vs dense; same for _f2_crops
```

## Part 2. Copied contacts (for a fit-time warning)

**Measured** (`scripts/copy_pairs.py`, `scripts/cm_checks.py`; `common_mode/out/copy_pairs.json`, `cm_checks.json`).
- Data: the extraction's spike-free channel covariance (`noise/noise60.npz`, samples ≥ 2 ms from any 60 µV detection),
  for every shank of RS58, SFA03 and j16.
- Two correlations per pair:
  - raw;
  - 'residual', after removing the shank-uniform common mode (P N P, P = I − 11ᵀ/C), so that a shared reference or
    common pickup is not counted as copying.

**Spike-free residual correlation vs distance** (median / 99th percentile / number of pairs):

| distance | RS58 | SFA03 |
|---|---|---|
| 0–30 µm | 0.41 / 0.67 / 191 | 0.41 / 0.74 / 341 |
| 30–60 µm | 0.25 / 0.58 / 306 | 0.15 / 0.51 / 409 |
| 60–100 µm | 0.13 / 0.31 / 295 | 0.08 / 0.44 / 395 |
| 100–260 µm | −0.02 / 0.32 / 1347 | −0.02 / **0.76** / 1964 |
| > 260 µm | −0.12 / 0.05 / 2813 | −0.12 / **0.52** / 3628 |

- Raw correlations are high everywhere: the median beyond 260 µm is 0.52 on RS58 and 0.59 on SFA03, which is the
  common mode.
- **j16** (tetrodes; contacts ≤ 12 µm apart, so the distance rule does not apply): within-tetrode residual correlation
  has median −0.35 and maximum 0.24 over 90 pairs. Nothing stands out.

**Proposed rule.** Flag a pair as 'copied' when, beyond 100 µm, the spike-free residual correlation exceeds 0.5.
- RS58 sets the scale. Its bulk beyond 100 µm has median −0.10 and 99th percentile 0.22. The few RS58 pairs above
  0.5 (0.66–0.93) are themselves copies by the amplitude test below.
- 0.5 sits well above the RS58 bulk, and below the 0.66 of the weakest RS58 copy.

**Flagged pairs:**

| dataset | flagged | of (pairs > 100 µm) |
|---|---|---|
| RS58 | 6 | 4,160 |
| SFA03 | 94 | 5,592 |
| j16 | 0 | n/a (within-tetrode test: none > 0.5) |

- An alternative 'raw correlation > 0.9 beyond 100 µm' rule flags 6 on RS58 and 117 on SFA03 (it is inflated by
  SFA03's common mode).

**RS58 flagged pairs** (stream = sort group for sg0–6; sg10 is stream 9):

| sg | contacts | distance | residual corr | raw corr | hwChan |
|---|---|---|---|---|---|
| sg6 | c23–c27 | 104 µm | 0.93 | 0.95 | 237 / 252 |
| sg3 | c12–c20 | 208 µm | 0.86 | 0.92 | 118 / 65 |
| sg5 | c10–c14 | 104 µm | 0.85 | 0.96 | 177 / 159 |
| sg10 | c21–c25 | 160 µm | 0.81 | 0.97 | 331 / 361 |
| sg10 | c21–c29 | 320 µm | 0.68 | 0.95 | 331 / 382 |
| sg10 | c25–c29 | 160 µm | 0.66 | 0.94 | 361 / 382 |

These revise my earlier statement that RS58 has no copied contacts. That statement used median far ratios over many
components; these pairs show up spike-free and in single components (sg6 c23 → c27 amplitude ratio 0.999).

**SFA03 flagged pairs per shank:**

| shank | flagged pairs |
|---|---|
| sg14 | 29 |
| sg15 | 23 |
| sg12 | 13 |
| sg11 | 9 |
| sg7 | 5 |
| sg5 | 4 |
| sg6 | 4 |
| sg8 | 4 |
| sg4 | 2 |
| sg9 | 1 |
| sg0, sg1, sg2, sg3 | 0 |

Strongest (residual corr):
- sg15 c17–c21: 0.94
- sg12 c17–c24: 0.93
- sg12 c20–c24: 0.92
- sg15 c9–c13: 0.91
- sg5 c2–c10: 0.90
- sg8 c23–c31: 0.90
- sg15 c25–c29: 0.89
- sg7 c18–c22: 0.88
- sg14 c13–c17: 0.88
- sg11 c22–c26: 0.87

On sg14 and sg15 (the strong line-pickup shanks) the flags form chains along every 4th contact (c1–c5–c9–…–c28),
residual corr 0.5–0.8.

**Channel map.**
- **Geometry.** Most flagged pairs are 4 or 8 contacts apart in the shank's contact order: SFA03 41 + 16 of 94; RS58 4
  + 2 of 6.
- **Not neighbours in hardware.** Hardware channel numbers are not adjacent: |ΔhwChan| = 1 for only 4 of 94 SFA03
  pairs, typically 12–53, and 15–53 on RS58. So this is not crosstalk between neighbouring amplifier channels.
- **Symmetry**, measured where both directions have components: component means at the copied contact relative to
  the peak (median over components peaking within 26 µm of one contact):

  | pair | a → b (n components) | b → a (n components) |
  |---|---|---|
  | sg15 c17 / c21 | 1.00 (6) | 1.00 (2) |
  | sg12 c20 / c24 | 0.96 (14) | 0.99 (1) |
  | sg7 c1 / c5 | 0.60 (3) | 0.92 (1) |
  | sg15 c6 / c19 | 0.69 (7) | 0.22 (1) |

  - For the 23 pairs measurable in one direction only, the median ratio is 0.43 (minimum 0.09).
  - The strongest pairs are symmetric, near-identical copies (spike-free raw corr 0.95–0.98, spike amplitude ratio
    ≈ 1 both ways). Physically that is two listed contacts carrying one signal.
  - The chains on sg14 / sg15 are partial copies.
- **Contacts I listed in the first report** (sg0 c8 0.94, sg14 c4 0.84, sg3 c20, sg8 c4, sg12 c13): on recheck most of
  those high ratios came from a **single component**. sg0 c8 and sg14 c4 rest on one component each, peaking at c24 /
  c30. They do **not** appear as spike-free copies: sg0 and sg3 have no flagged pairs.
  - So those were not channel copies. Each is one atypical component: an artifact or non-spike event, or a component
    whose 'peak' is itself the copied channel.
  - sg12 c13 is part of a genuine chain (c1–c4–c7–c10–c13, residual corr 0.54–0.80, at 40 µm pitch).
  - Correction: copies should be identified spike-free, with the amplitude test only requiring ≥ 3 components.

**Inferred.**
- The near-identical pairs are most likely a channel-map error or bridged contacts (two listed contacts carrying one
  signal). The 4-apart pattern points to the probe or connector mapping rather than to tissue.
- The every-4th chains on the line-pickup shanks look like a hardware channel group sharing pickup.
- I cannot tell bridging from a mapping error without the probe documentation.

**Warning text proposed for fit time.** "Contacts {sg: (a, b), …} more than 100 µm apart have spike-free correlation
> 0.5 after removing the shank-average signal. They likely carry the same signal (channel map or bridging). Spikes will
appear on both; the mixture will treat the copy as real far-field structure."

**Does V1 change anything on SFA03?** (100 µV fold 0, first 300 s; measured)

| | dense | Δ V1 − dense |
|---|---|---|
| info vs flat, total (nats/s) | 133.70 | −0.20 |
| info, running / still | 242.3 / 64.8 | −0.26 / −0.16 |
| Local | 89.96 | −0.09 |
| 95% coverage | 0.867 | 0.000 |
| median MAP error (cm) | 7.65 | +0.01 |
| ripple-proxy P(non-local) | 0.880 | +0.001 |
| non-local events kept | – | 346 / 355 |

- As expected: the copying is not uniform across the shank, so the uniform-mode term cannot absorb it.
- Per-spike evidence of the top 1% common-mode excursions (> 27.6 µV): mean |term| 0.871 dense vs 0.872 V1, no change.

## Caveats, and what a refit could change

- **This is a projection, not a refit.** The fits were trained with per-component far means and covariances, and
  component assignments, means and rate maps all adapted to them.
- A refit with the shared term inside EM could change three things:
  - **Means.** Components could stop spending far-contact mean parameters on the uniform offset (the
    threshold-selected −E[r | spike]). Under V1 that offset no longer counts anyway.
  - **Clusters.** Near-threshold components that differ mainly in their offset might merge, or split differently.
  - **Covariances.** Far covariances would be re-estimated with the uniform direction marginalized. Today they sit on
    top of a noise floor that already includes it, so I expect little change here.
- The post-hoc result that V1 is neutral is evidence that a refit would be close to neutral on RS58 amplitudes. It
  does not show that the refit would recover the crop losses.
- **What V1 cannot do, at any stage:** undo the detection, timing and threshold selection made on the referenced
  signal.
  - Reference-driven events stay in the spike set: 7% of sg6 detections.
  - Handling those needs detection on a re-referenced signal, or a per-spike reference covariate in the detector.
- **Single dataset for the RS58 conclusions** (two folds). On tetrodes (j16) the uniform direction is also part of
  every real spike (all four wires see it). There V3 with measured shared variance is the safe form, and V1 would
  remove real signal.
