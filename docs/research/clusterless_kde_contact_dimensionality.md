# Clusterless KDE Contact Dimensionality Notes

**Started:** 2026-05-31  
**Status:** comprehensive sweep + adversarial ablation complete (one simulator,
one seed, best-over-bandwidth — see limitations)  
**Principle:** keep claims tied to measurements or mark them as hypotheses.

## Current Conclusion (read this first)

This is the reconciled, current view. The sections below it are a **dated
chronological log**: they record what was believed at each step and are kept for
provenance, so an individual older paragraph may state a view later refined here.
When in doubt, this section wins.

1. **The raw high-dimensional mark curse is real.** Raw per-contact amplitude
   KDE marks collapse to the spatial prior once one electrode's mark
   dimensionality reaches D≥16 — on the synthetic point-source simulator AND on
   real MEArec biophysical templates (Neuropixels and polymer). No bandwidth
   rescues it; it is a manifold/geometry mismatch, not a tuning artifact.
2. **Conditionally-independent low-dimensional per-shank marks are the fix.**
   Both dimensionality reduction (PCA-k) and a geometry-aware summary (physics,
   ~4-D) avoid the collapse in our simulations.
3. **PCA's status is regime-dependent — this is the point most easily
   misread:**
   - *In our simulations* (synthetic and MEArec-template), PCA on a per-shank
     mark recovers (~3.2 cm). So PCA is **not** intrinsically broken.
   - *On real recordings*, the empirical prior is that PCA on a single **lumped
     high-dimensional** mark underperforms. We attribute this to nuisances that
     are **now modeled** by the sweep's realism knobs — common-mode/correlated
     noise (`--common-mode-noise-std`), amplitude-scale variance
     (`--amplitude-nuisance-log-std`), overlapping/non-separable units
     (`--unit-overlap`), a near-threshold hash population (`--hash-rate`), and
     sparse footprints (`--max-visible-contacts`). The hypothesis (these defeat
     low-k PCA at high D) is now **tested and confirmed in its strong form** — see
     "Realism hypothesis test" below: under the full realistic regime at D=32,
     whitening/geometry/high-k PCA beat low-k PCA, and the gain ridge **alone** is
     not sufficient. **Now also validated on MEArec recording-derived (simulated)
     `gen_recordings` detected marks** ("Recording-derived comprehensive sweep"
     below): raw collapses at ~10
     contacts/shank and zscore/whiten/pca/physics rescue it, with pca-8 and physics
     the most robust. Still not seed-CI'd on the recording-derived-marks table, and
     within-unit **drift** remains unmodeled.
   - Therefore the recommended fix is **regroup into independent low-dim marks
     first**; global PCA on a lumped mark is demoted because it is dominated by
     that regrouping, not because PCA cannot reduce dimensions.
   - *Naming note:* "gen_recordings marks" throughout this note are **MEArec
     recording-derived (simulated) marks** (full recording pipeline + spyglass
     detection), **not real experimental recordings**. Where this note says "real
     data" / "real recordings" it means genuine experiment, used as the contrast.
4. **Physics/geometry features are preferred for interpretability/transfer, not
   because they decode better.** On real MEArec templates physics ≈ PCA (an
   earlier "physics is most robust" claim held only in the synthetic noise arm
   and is corrected below).

**Refresh (2026-06-01, hardened harness).** Re-ran the synthetic full grid and
the polymer MEArec arm (clean + realistic) through the hardened harness
(degenerate-bin accounting + config-aware best selection). The three-regime
picture is unchanged, and **`degenerate_bin_frac = 0.000` on every row including
the collapse rows** — confirming the raw/zscore collapse is a near-uniform
*posterior over the prior*, not an all-zero degenerate decode, so the
degenerate-bin fix does not move the headline. The polymer MEArec numbers
(clean ~3.6 cm, realistic ~3.8 cm; raw collapses at per-shank D≥16; zscore/whiten
also collapse at D=32; PCA/physics flat) reproduce within noise.

**Realism hypothesis test (2026-06-01) — does the realistic regime make low-k PCA
underperform whitening/geometry at high D?** Three polymer MEArec arms, per-shank
D ∈ {8,16,32}, 3 seeds, best-over-bandwidth MAP RMSE (cm), `degenerate_bin_frac`
mean ≈ 0.02 so the decodes are real:

| arm | D | raw | zscore | whiten | pca2 | pca4 | pca8 | physics |
|---|---|---|---|---|---|---|---|---|
| gain-ridge only (`amp0.6`) | 32 | 72 | 59 | 72 | 3.7 | 3.7 | 3.6 | 3.6 |
| all-realistic (gain+overlap+hash+sparse) | 16 | 73 | 20.8 | 20.2 | 37.1 | 24.0 | 25.7 | **12.7** |
| all-realistic | 32 | 63 | 14.6 | **10.6** | 25.4 | 19.0 | 13.8 | 12.7 |

Findings (nuanced):

1. **The shared-gain ridge ALONE does not defeat PCA.** The `amp0.6` arm is
   essentially identical to clean — PCA recovers (~3.6) at every D. So the simple
   "PC1 locks onto the gain axis" story is **not** sufficient on its own (with
   k≥2 there is room for both the gain axis and signal).
2. **The full realistic regime DOES make low-k PCA underperform whitening and
   geometry at high D.** At D=32, whiten (10.6) ≈ physics (12.7) ≈ pca8 (13.8) <
   pca4 (19.0) < pca2 (25.4). The **monotonic improvement with more PCA
   components** (pca2→pca8) is the signature of low-k starvation: PCA's top
   components are spent on the dominant *uninformative* variance (hash blob +
   shared gain + unit overlap), so a small k discards the discriminative
   directions. Whitening decorrelates that nuisance away; geometry sidesteps it.
   → **hypothesis confirmed in its strong form**, with the refinement that it
   takes the *combination* (hash + overlap), not the gain ridge alone.
3. **The hash degrades every method** (best ~10–13 cm vs ~3.6 clean): ~83% of
   spikes are position-untuned, swamping the KDE. This is a separate, dominant
   effect, not specific to PCA.

Caveats: harsh single realism point (overlap 0.5, hash 30/s ≈ 83% hash, sparse
top-3), 3 seeds, best-over-bandwidth (optimistic); not yet validated against real
recordings, and within-unit drift is still not modeled.

**Still open:** ~~(a) the Neuropixels MEArec arm~~ **DONE** —
`mearec_gen_neuropixels.py` generates geometry-consistent templates and the
CLEAN arm reproduces the three-regime curse (see "MEArec-validated sweep"); only
caveat is partial soma coverage (bottom ~half) that elevates the small-D numbers,
fixable with a wider soma region. (b) a realism *gradient* (sweep hash/overlap
strength) + seed-CIs, ~~and validation against real recordings~~ **recording-derived
(simulated) validation DONE — see below**; (c) within-unit **drift** is still unmodeled.

**Recording-derived comprehensive sweep (2026-06-01) — the curse + the transform
rescue reproduce on MEArec recording-derived (simulated) `gen_recordings` marks.**
Everything above used TEMPLATE-derived marks with the reduced mark model. We now run
MEArec's full recording pipeline (`mearec_gen_recording.py <probe> <run>`:
distance-correlated colored noise + bursting → spyglass 100 µV detection →
recording-derived (simulated) per-contact marks) and feed the **detected marks**
through the *same* `shank_mark_sweep.py`
machinery (new `--recording-npz` path: contacts × bandwidth × {raw, zscore,
whiten, pca-k, physics}, no reimplementation). Each probe is decoded at its
ACTUAL geometry as conditionally-independent per-shank groups (polymer = 4 shanks
× 32 c; per-shank marks restricted to a contiguous block of k contacts).

Sessions are **15 min (900 s)** — realistic length; ~5–14 k detected marks per
tetrode/polymer recording (Neuropixels kept at 120 s — a 128 c × 900 s recording
is ~15–30 GB). `_figs/` (recording-derived): `recording_marks_{tetrode,polymer_shank}.png`
(per-contact mark amplitude vs position, from `plot_recording_marks.py` — on the
polymer shank only a handful of the 32 contacts carry place-tuned signal, the rest
are near-noise, which is *why* the full 32-c mark collapses),
`recording_decode_tetrode.png`, `recording_pergroup_decode.png`,
`real_marks_sweep_polymer_shank.png`.

Per-group decode at the **full** actual geometry (`plot_recording_pergroup_decode.py`,
mean ± std over replicate populations): tetrode (1×4 c) **2.88 ± 0.36 cm**, while
polymer (4×32 c, **102 cm**) and Neuropixels (1×128 c, ~91 cm) **collapse** to the
prior — the full-contact per-group mark is past the curse.

Polymer contacts × transform sweep on recording-derived (simulated) marks (best-over-bandwidth MAP RMSE,
cm; one 4-shank probe, 15-min session):

| contacts/shank | raw | zscore | whiten | pca-8 | physics |
|---|---|---|---|---|---|
| 6 | 2.17 | 2.22 | 2.19 | — | 2.24 |
| 8 | 1.91 | 1.92 | 1.88 | 1.92 | 1.95 |
| 10 | **98.2** | 1.83 | 1.83 | 1.83 | 1.86 |
| 16 | **102.2** | 1.74 | 1.74 | 1.75 | 1.79 |
| 32 | **102.2** | 2.12 | 4.19 | 1.81 | 1.80 |

Findings (reproduce the established picture, now on recording-derived simulated marks):

1. **Raw collapses at ~10 contacts/shank** — a sharp cliff (8 c → 1.9 cm decodes;
   10 c → 98 cm). The full 32-c shank mark is deep in the collapsed regime, which
   is why the all-contacts per-group decode above hits the prior floor. **The cliff
   sits at 10 c regardless of session length** (120 s vs 900 s identical) — the
   curse is structural (noise dimensions), not a sample-size artifact.
2. **zscore / whiten / pca-k / physics defeat the curse**, holding ~1.7–1.9 cm
   through ~24 contacts (beating raw's best).
3. **pca-8 and physics are the most robust** — flat ~1.8 cm out to 32 c. zscore
   and whiten **wobble up at 32 c**, but this part IS sample-size-limited: at
   120 s whiten fully collapses at 32 c (81 cm) while at 900 s it recovers to
   4.2 cm — a 15-min session gives enough spikes to condition the 32-D covariance.

Caveats: one polymer probe / seed for the transform table. The contiguous-block
contact subsample places a shorter k-contact shank over each shank's active
region (window chosen from **training spikes only**, no held-out leakage); the
full spyglass pipeline restricts a spike's mark to the local detection
neighborhood (~100 µm radius), which the small-k regime approximates.
**"Best-over-bandwidth" is an optimistic oracle, not held-out test performance**
— the bandwidth is chosen by minimum *test* RMSE, so the absolute numbers
overstate a deployed decoder (especially for zscore/whiten/pca/physics, which
have a bandwidth grid to exploit). Read the table as a **relative diagnostic**
(which transform tolerates more contacts), not as final accuracy; an honest
deployed number needs a validation split or a bandwidth pre-registered from
encoding data. The qualitative story — raw cliffs at ~10 c, the transforms
defeat it, pca/physics most robust — holds either way.

**Phase-0 oracle (2026-06-02) — the curse is REPRESENTATIONAL, not informational.**
The mechanism plan's oracle baseline (`research/curse_of_dim/oracle_decode.py`)
decodes the **same detected events** two ways on the same chronological split: a
sorted-spikes decode using each event's **true unit label** (perfect sorting,
persisted by `mearec_gen_recording.py` as `true_unit`) vs the clusterless KDE decode
using each event's **mark**. On the polymer probe (4 shanks, 193 cells) the oracle
holds **flat at 1.71 cm at every contact count**, while clusterless collapses at the
cliff (k=4 → 2.37, k=8 → 1.88, **k=10 → 73.5, k=16/32 → 102.2 = prior**). The exact
same spikes decode position to ~1.7 cm with true labels, so **the information is
fully present in the events**; the curse lives entirely in the high-dimensional mark
representation / clusterless density estimator, not in the information or geometry.
A collision-free pass (drop ≥2-true-spike events from both) is identical (oracle
1.75 flat), ruling out a collision artifact. On the tetrode (below the cliff)
clusterless ≈ oracle (gap +0.33 cm, −0.09 collision-free) — no information loss at
low dimension. This is the Q2/Q7a discriminator: the *next* question (Phase 1) is
*what* about KDE-on-raw-marks collapses at ~10 D (bandwidth / sample / underflow /
true high-D sparsity), now that the oracle has proven the information is there.

(Honest model selection now exists: `phase0_harness.py` + `run_phase0_selection.py`
do chronological train/validation/test selection by a bin-width-invariant
true-position log-density, replacing the best-over-test selection the caveat above
flags. On the tetrode it independently selects `waveform_std=6`; on the polymer the
transform rescue survives validation selection, whiten at k≥10 ≈ 1.8 cm.)

**Phase-1 decomposition (2026-06-02) — the raw-KDE cliff is a high-dimensional
statistical sparsity threshold.** Sweeping raw marks over contacts × a wide
bandwidth grid (`research/curse_of_dim/run_phase1_cliff.py`) attributes the cliff
across four axes. (1) **Bandwidth — ruled out:** every bandwidth column collapses at
k≥10 and the *viable* bandwidth window shrinks with dimension (k=6 decodes to bw≤48,
k=8 only bw 6/12, k=10 none). (2) **Underflow — ruled out:** `degenerate_bin_frac=0`
even at full collapse — no all-zero posteriors, the math does not break. (3)
**Statistical flattening — confirmed:** at each k's operating bandwidth the posterior
goes flat at the cliff — entropy jumps (k=8 good 1.78 → k=10 collapse 2.90) and the
true-position log-density craters (−2.16 → −8.18 → −24.8) as the likelihood becomes
position-uninformative → posterior reverts to the spatial prior. (4) **Sparsity is
the driver, via a threshold:** mark-space nearest-neighbor distance grows *smoothly*
(1.15 → 1.51 → 3.96 bandwidth units) and KDE ESS falls *smoothly* (62 → 36 → 6), yet
RMSE jumps ~40× at k=10 — a phase transition once test marks sit ~1.5 bandwidths from
their nearest training neighbor. So the curse is the KDE density estimate going
position-uninformative in high-D mark space, not tuning and not numerics. Combined
with the Phase-0 oracle (information is present), the chain is: **the spikes carry
the position; the high-dimensional raw mark representation makes the clusterless KDE
unable to read it past ~10 contacts.** (Sample-size is separately structural: the
cliff sits at ~10 c at 120 s and 900 s alike.)

**Phase-1 GMM (2026-06-02, Q7a) — a correctly-specified parametric smoother cliffs
too, and not by failing to fit.** `run_phase1_gmm_cliff.py` decodes the same polymer
marks with `clusterless_gmm` (well-specified here — the marks are ~Gaussian by
construction). GMM cliffs at the **same ~10 contacts** (k=8 → 2.00, k=10 → 39.4,
k≥12 → 64.3), the **EM fits succeed at every k** (`n_fail=0` with `reg_covar≥1e-3`,
`degen=0`), and the collapse signature matches KDE (entropy 1.48 → 2.89, log-density
−2.05 → −23.8). So the cliff is **intrinsic to density estimation in high-D sparse
mark space**, not a KDE-specific quirk and not a GMM fit failure — parametric vs
nonparametric does not change it. (Secondary: GMM collapses to ~64 cm vs KDE's
~102 cm prior floor; its parametric occupancy/ground-process terms keep coarse
position structure that KDE's full collapse discards.)

**Phase-2.1 (2026-06-02, Q7b) — MEArec bursting cannot make single-unit DETECTED
marks non-Gaussian; the detection threshold dominates.** To test whether GMM
underperforms KDE on non-Gaussian marks, the marks must first *be* non-Gaussian per
unit. Using the ground-truth `true_unit` labels (not GMM-assigned clusters — that
was circular), each true unit's collision-free marks in the baseline sim are
~Gaussian (tetrode 60% / polymer 66% pass a normaltest, |skew|≈0.2, |exkurt|≈0.2)
*despite* `bursting=True` — the burst params were too mild. Driving MEArec's native
bursting hard (`MEAREC_BURST=strong`: every unit bursts, `exp_decay=0.5`,
`n_burst_spikes=15`) did **not** help — collision-free marks went *more* Gaussian
(60→70%). Mechanism (measured): the 100 µV detection threshold shapes the
single-unit mark distribution, not the emission. Marks are hard-floored at threshold;
per-unit skew is set by the unit's amplitude relative to threshold (near-threshold
units right-skewed by the truncated left tail, high-amplitude units left-skewed),
and these ± skews average out. Bursting's amplitude *decrement* pushes spikes *below*
threshold (undetected) rather than adding a detected low-amplitude tail — the
threshold truncates exactly the skew bursting would create. So **MEArec bursting is
not the lever** for non-Gaussian single-unit marks in a threshold-detected pipeline.
Note the threshold-induced per-unit skew is real (±0.6–1.2) yet still did not break
GMM (tetrode GMM≈KDE), and collisions (which *do* make the matched-set marks
heavy-tailed, |exkurt|≈8) also did not (oracle collision-free pass unchanged). Q7b
therefore moves to a different MEArec lever (**drift**, Phase 2.2 — it moves the whole
amplitude footprint, not truncated the same way) or, failing that, a real-data check.

**Algorithm coverage (2026-06-01) — the curse is algorithm-agnostic, and a GMM
decode bug was found + fixed.** The package ships two clusterless likelihoods:
`clusterless_kde` and `clusterless_gmm`. Testing GMM under the curse first
revealed it was **broken for decoding**: `predict_clusterless_gmm_log_likelihood`
dereferenced `position.ndim` at the top, but `position` is `None` when decoding
non-locally over the place-bin grid (the standard path), so *every* non-local
clusterless-GMM decode raised `AttributeError` (the package's own GMM tests pass
a real `position` even for non-local, so they never caught it). Fixed by moving
the normalization into the `is_local` branch + a regression test (commit
`8d23eb4`). The first contacts sweep on the polymer 4-shank probe — with GMM at
its hardcoded `reg_covar=1e-6` and ≤16 components — gave (**superseded; see the
correction below — this GMM is under-parameterized, not a real KDE advantage**):

| contacts/shank | clusterless_kde_log | clusterless_gmm (under-parameterized) |
|---|---|---|
| 8 | 2.08 | 2.70 |
| **10** | **102** (collapse) | **63** (collapse) |
| 32 | 102 | 63 |

Both likelihoods **cliff at the same ~10 contacts/shank** — so the curse is a
property of the high-dimensional clusterless mark, not of the KDE density
estimator (verified below to be independent of GMM tuning).

**Correction (don't trust "GMM is worse").** The 2.70-vs-2.08 gap above is NOT a
real KDE advantage — it is an artifact of a *hidden hardcoded parameter*, found
by (a) independently verifying the GMM likelihood and (b) actually exploring the
GMM parameters rather than trusting the green agreement tests:

- **The GMM clusterless likelihood is correct.** A from-scratch numpy
  reconstruction of the non-local log-likelihood from its definition
  (`−Σ ground intensity + Σ_spikes [log rate + log joint(mark,bin) − log occ(bin)]`)
  matches the shipped `predict_clusterless_gmm_log_likelihood` to **5e-6** — an
  independent check, not a KDE-agreement test (the package's equivalence/agreement
  tests only show GMM≈KDE, and a shared assembly bug would pass them).
- **`reg_covar` was hardcoded at 1e-6** (swallowed by an ignored `**kwargs` in
  `fit_clusterless_gmm_encoding_model`), which makes the full-covariance EM fit
  fail (`RuntimeError: Fitting failed`) at exactly the ≥32 components GMM needs to
  reach KDE's resolution. KDE *is* a GMM with one component per spike, so GMM
  converges to KDE as components grow — it just couldn't be fit there.
- **Exposing `gmm_reg_covar` closes the gap.** At 8 contacts (KDE 2.08): with
  `reg_covar ≥ 1e-3`, GMM fits 48 components → **2.08 cm** and 64 → **2.00 cm**,
  i.e. **on par with KDE**. The earlier 2.70 was just an under-parameterized
  GMM stuck at the fit-failure ceiling.

So GMM is neither badly implemented nor fundamentally worse — its apparent deficit
was a hidden, un-exposed regularization knob (now added, commit `3f83c32`). With a
fair grid (16–64 components × `reg_covar` 1e-3/1e-2) GMM is **comparable to KDE
below the cliff** at every contact count — the differences are sub-centimeter
(e.g. 8 c: 2.00 vs 2.08 → 0.08 cm; 4 c: 2.31 vs 2.44 → 0.13 cm) on a ~100 cm
track. **Treat these below-cliff numbers as provisional, not a verdict**, for two
selection reasons (on top of the Gaussian-by-construction caveat below): the
config is chosen **best-over-test** (the RMSE is minimized on the held-out decode
period itself — optimistic/leaky), and that selection **favors GMM**, which
searched 8 configs vs KDE's 3 — and KDE's grid omitted `waveform_std=6`, the
bandwidth this note finds rescues low-contact KDE (now added to the script, numbers
not yet re-run under the corrected grid). The mechanism plan's Phase-0
**validation-selected** rule supersedes this. The defensible claim is **parity, not
GMM superiority** — and even that is provisional.

**Scope caveat — this parity is on simulated marks and likely overstates GMM.**
Every number here is on MEArec `gen_recordings` marks (including the "tetrode"
npz — it is gen_recordings output, *not* a real experimental recording).
gen_recordings marks are close to a mixture of Gaussians by construction
(templates + roughly-Gaussian noise), which is the GMM's exact generative
assumption — i.e. a best case for GMM. On **real experimental data the GMM does
not work well at any dimensionality** (operator experience): real marks are
heavy-tailed, multimodal per unit, attenuate within bursts, and drift over a
session, so a finite full-covariance mixture is a parametric bottleneck (and EM
stalls / needs heavy `reg_covar` even at 4 channels), whereas KDE's one-kernel-
per-spike estimator adapts to whatever the empirical mark shape is. So read the
GMM≈KDE parity as a property of Gaussian-friendly *simulated* marks; these
experiments cannot validate GMM on real data, and on real data KDE is preferred
across dimensionalities. The curse itself is robust to all of this: above the cliff a well-tuned GMM
collapses to ~64 cm, and **adding Gaussians does not help** — 64→96→128 components
is flat at ~63 cm, and the collapse value is insensitive to *both* component count
and contact count (16 c and 32 c give identical numbers). Once the mark is mostly
noise dimensions the GMM posterior is governed by its occupancy/ground-process
terms, not the mark components, so no resolution recovers position — the cliff is
upstream of the density estimator. (The separately-fixed `position=None` crash,
commit `8d23eb4`, remains a real "how the code fails" result — `clusterless_gmm`
could not decode at all before it.)

## Comprehensive Sweep — Three-Regime Picture (current-simulator evidence)

> **HISTORICAL (2026-06-01): generated by the now-removed synthetic point-source
> simulator.** The synthetic amplitude model was deleted (the simulator is now
> MEArec-templates-only), so this table is no longer reproducible from the
> current code. It is retained because the **polymer MEArec arm reproduces the
> same three-regime picture on real biophysical templates** (see "MEArec-validated
> sweep" and "Polymer 4-shank MEArec run"); treat those as the live evidence.
>
> **Original scope/limitations.** All numbers below are from ONE controlled
> point-source simulator, ONE seed, and the BEST bandwidth per transform
> (optimistic). They establish a real failure mode for raw high-dimensional
> ambient KDE marks and the right modeling direction; they do **not** prove that
> PCA works on real polymer data — see "What this does and does not establish."

Full grid (`shank_mark_sweep.py --bandwidth-sweep --pca-components 2,3,4,5,6,8,12,16`,
seed 7, n-runs 4): every condition × bandwidth × {raw, zscore, whiten, PCA-k,
physics}. Best-over-bandwidth MAP RMSE (cm; ~64–67 = collapse to the spatial
prior), by per-shank dimensionality **D = contacts per shank**:

| condition (shanks×D) | raw | zscore | whiten | pca2 | pca4 | pca8 | physics |
|---|---|---|---|---|---|---|---|
| polymer 4×4   | 3.50 | 3.45 | 3.51 | 3.46 | 3.45 | – | 3.44 |
| polymer 4×8   | 3.48 | 3.52 | 3.53 | 3.52 | 3.53 | 3.52 | 3.48 |
| polymer 4×16  | **66.9** | 3.52 | 3.47 | 3.49 | 3.49 | 3.52 | 3.47 |
| polymer 4×32  | **66.9** | 7.77 | **66.9** | 3.50 | 3.51 | 3.53 | 3.52 |
| neuropixels 1×8   | 3.21 | 3.24 | 3.24 | 3.25 | 3.20 | 3.24 | 3.26 |
| neuropixels 1×16  | **63.2** | 3.24 | 3.22 | 3.21 | 3.20 | 3.24 | 3.26 |
| neuropixels 1×32  | **63.2** | **63.2** | **63.2** | 3.24 | 3.27 | 3.27 | 3.23 |
| neuropixels 1×64  | **63.2** | **63.2** | **63.2** | 3.27 | 3.27 | 3.26 | 3.24 |
| neuropixels 1×128 | **63.2** | **63.2** | **63.2** | 3.25 | 3.26 | 3.26 | 3.25 |

**Raw collapse is NOT a bandwidth artifact.** Extending the raw σ grid to
`0.25,0.5,1,2,3,4,6,12,24,48,96` leaves raw MAP RMSE **flat at 66.9 / 63.2** for
all D≥16 (`_results_raw_bandwidth_lowfloor.json`): no σ rescues raw. Bandwidth is
not the lever.

**Three regimes by per-shank dimensionality D:**

1. **D ≤ 8 — everything works (~3.2–3.5).** Raw amplitude marks are fine.
2. **D = 16 — raw collapses at every σ; per-dimension standardization rescues.**
   `zscore`/`whiten` (same 16 dims, just unit-scaled) fully recover, as do PCA
   and physics. The failure here is **per-dimension scale heterogeneity**, not
   dimensionality: sparse footprints (a spike lights up only a few of the 16
   contacts) give wildly different per-dim scales that one isotropic σ cannot
   fit; standardizing equalizes them. → see H1a.
3. **D ≥ 32 — the genuine high-D KDE curse.** Raw collapses; standardization
   also collapses on a single shank (Neuropixels 1×32/64/128) and only degrades
   on 4 shanks (polymer 4×32 zscore 7.77). Now even after unit-scaling, the many
   noise dimensions swamp the few signal dimensions. Only **dimensionality
   reduction** (PCA at any k≥2) or a **geometry-aware low-D summary** (physics,
   ~4 dims) decodes robustly (~3.3), independent of total contacts (works
   through 128). → see H1/H3/H4.

**Mechanism of the transforms (corrected — matches the implementation).** The
`pca`/`zscore`/`whiten` transforms first **z-score the input contact dimensions**
(`fit_mark_transform`), then PCA applies an **orthonormal projection to k**
components — it does NOT rescale PC scores by singular values. So PCA = *per-input
standardization* (fixes the D=16 scale heterogeneity, exactly like zscore) **plus
truncation** (fixes the D≥32 curse). At k=D, PCA is standardize-then-rotate (and
an isotropic KDE kernel is rotation-invariant), i.e. effectively zscore — *not*
reduction; only k<D is genuine reduction, which is what matters at D≥32. We tested
**k ∈ {2,…,16}, not k=D for D=32/64/128**, so "works at every k" should be read as
"works at every tested k≤16."

**Bandwidth reconciliation (resolves the apparent H1a conflict).** Bandwidth is a
real lever **only for D≤8** (there a small enough σ rescues raw). For D≥16 raw is
flat-collapsed across the entire σ grid → bandwidth is not the lever there. So
"bandwidth miscalibration matters" (H1a) and "bandwidth is not the lever" are both
true, in different D regimes.

**Conditional independence across shanks raises tolerance.** Polymer's 4
factorized shanks keep zscore usable at D=32 (7.77) where Neuropixels' single
shank collapses (63.2).

## Adversarial Ablation — does the simulator flatter PCA/physics?

A review flagged that the simulator (a) couples place-field order to soma/probe
depth (both ordered linspaces) and (b) gives smooth point-source amplitudes
across all contacts, which could artificially help PCA/physics. We added two
knobs (`--place-soma-coupling shuffled`, `--max-visible-contacts N`) and ran a
2×2 (coupling × sparsity) plus a crowding arm (best-over-bandwidth MAP RMSE):

| condition | ordered+dense | shuffled+sparse3 | shuffled+sparse3, 16 units/shank |
|---|---|---|---|
| polymer 4×32 raw    | 66.9 | 63.2 | 101 |
| polymer 4×32 zscore | 7.77 | **66.9** | 2.23 |
| polymer 4×32 pca4   | 3.51 | **3.60** | 2.23 |
| polymer 4×32 physics| 3.52 | **3.63** | 2.30 |
| np 1×32 raw         | 63.2 | 77.8 | 108 |
| np 1×32 pca4        | 3.27 | **3.58** | 2.39 |
| np 1×32 physics     | 3.23 | **3.59** | 2.54 |

**Findings:**

- **Decoupling place↔soma does NOT explain the PCA/physics recovery** — they stay
  ~3.6 cm when shuffled. The coupling confound is real in the code but is not the
  reason these features win.
- **Sparsity (top-3 contacts) kills the zscore stopgap** at D=32 (7.77 → 66.9)
  while PCA/physics are unaffected → standardization is *not* a robust fix for
  realistic sparse marks; reduction/geometry are.
- **Crowding (16 units/shank) helps everything except raw** (more spikes/coverage
  → ~2.3 cm; zscore even recovers). Unit count is not the breaker here.

## What this DOES and does NOT establish

**Does establish (high confidence):**

- Raw high-dimensional ambient-amplitude KDE marks collapse to the prior at
  per-shank D≥16, at every bandwidth — a real failure mode.
- Conditionally-independent, low-dimensional per-shank marks are the right
  modeling direction; both dimensionality reduction (PCA, k≤16) and a
  geometry-aware summary (physics, ~4-D) avoid the collapse here.
- The specific confounds raised in review — place↔soma coupling, sparse
  visibility, unit crowding — do **not** explain the PCA/physics recovery.

**Does NOT establish (open):**

- That PCA works on real polymer data. *When this was written* the simulator's
  marks were **cleanly separable** (one stable template per unit + small jitter)
  with **i.i.d. Gaussian contact noise**. Real recordings add the things most
  likely to defeat PCA, matching the empirical prior that PCA usually has not
  worked (H3a): **correlated/common-mode + amplitude-scale nuisance variance**
  (PCA ranks these on top), **overlapping / non-separable units**, a
  near-threshold **hash** population, and **within-unit drift**.
  **UPDATE (2026-06-01):** all of these except drift are **now modeled and
  tested** — see "Realism hypothesis test" in the Current Conclusion. Under the
  full realistic regime, low-k PCA **does** underperform whitening/geometry at
  high D, confirming this concern; the gain ridge alone is not sufficient.
- That physics/geometry survives those either — though it should be more robust
  than PCA because it is position-informative *by construction* (electrode
  geometry), not variance-ranked.

**Next test (to actually probe the real-data prior):** add nuisance/correlated
noise + amplitude-scale variation + within-unit mark variability (and optionally
drift), find the regime where PCA fails, and check whether the geometry/physics
summary survives it. Until then, the practical recommendation is unchanged in
*direction* (small, well-scaled, conditionally-independent per-shank marks;
geometry-aware features preferred) but the strength of the PCA claim is downgraded
to "holds in a clean simulator; unverified on real data."

## Realistic-noise stress test — PCA vs geometry

Ran the "next test" above. Added simulator knobs `common_mode_noise_std`
(correlated noise shared across contacts), `amplitude_nuisance_log_std`
(per-spike multiplicative gain), and `template_jitter_std` (within-unit
per-contact pattern variability), layered on the shuffled-coupling + sparse
(top-3) base. Factorial (8 units/shank, n-runs 4), best-over-bandwidth MAP RMSE:

| condition / arm | raw | zscore | pca2 | pca4 | pca8 | physics |
|---|---|---|---|---|---|---|
| np 1×8  base       | 3.2 | 3.2 | 3.2 | 3.2 | 3.2 | 3.2 |
| np 1×8  +all noise | **75** | 3.3 | **11.2** | **8.6** | 3.3 | 3.3 |
| np 1×32 base       | 75 | 3.9 | 7.7 | 3.2 | 3.2 | 3.2 |
| np 1×32 +all noise | 75 | 3.5 | **16.4** | **7.4** | 3.2 | 3.3 |
| polymer 4×32 +all  | 80 | 4.0 | 3.8 | 3.8 | 3.8 | 3.7 |

**Findings (honest, partial):**

- **Geometry/physics is the most noise-robust feature *in this synthetic arm*** —
  ~3.2–3.7 cm in every arm. Its center-of-mass / spread coordinates are
  amplitude-scale-invariant, so the gain nuisance barely touches them; only the
  one total-amplitude dimension it also includes (z-scored downstream) is
  affected. **Caveat:** this advantage does NOT clearly survive on real MEArec
  templates — see the MEArec section, where physics ≈ PCA. So the robustness
  margin is simulator-specific, not a general property.
- **Low-k PCA IS vulnerable to nuisance variance** (pca2 → 11–16 under noise;
  pca4 degrades too), exactly the H3a mechanism: the top PCs capture the
  amplitude/common-mode nuisance instead of position. Higher-k PCA recovers
  because it keeps the signal directions the nuisance pushed down the ranking.
- **Common-mode noise makes raw collapse even at D=8** (3.2 → 75): unstandardized
  ambient marks have no defense against a shared offset.
- **But this still does NOT make PCA categorically fail at adequate k.** pca8 and
  zscore largely survive. So these noise mechanisms, at these magnitudes,
  reproduce the *direction* of the real-data PCA weakness (low-k PCA degrades)
  without fully reproducing categorical failure.

**Remaining gap to the real-data prior.** The one ingredient still missing is
genuine **unit non-separability**: here every unit has a distinct template by
construction, so adequate-k PCA can always find a separating subspace. Real
recordings have units with near-identical waveforms (overlapping marks); when two
units share a mark but have different place fields, *no* mark-based feature (PCA
or geometry) can separate them — irreducible clusterless ambiguity. Modeling that
(shared/overlapping templates) is the next step to fully reproduce the prior; it
would hurt PCA and geometry alike, but geometry retains its scale/noise robustness
advantage.

**Practical takeaway (updated):** prefer geometry-aware/localization features for
interpretability/probe-transfer; standardize and don't use too few PCA
components. (But see the MEArec section below: on *real* templates physics does
not clearly out-decode PCA.)

## MEArec-validated sweep (real biophysical templates)

> **✅ Geometry caveat RESOLVED (2026-06-01).** The earlier Neuropixels MEArec
> npz was a **single-column linear** MEArec NP-128 probe, mismatched with the
> harness's **2-column staggered** `neuropixels_probe_layout()`, so the guard
> skipped it. `mearec_gen_neuropixels.py` now registers the harness geometry as a
> custom MEAutility probe and generates templates on it (verified: npz contact
> positions match the layout exactly). The geometry-consistent run below
> reproduces the three-regime curse, so the NP arm is now a trustworthy
> real-template anchor alongside polymer.
>
> **Geometry-consistent NP-MEArec, CLEAN** (130 biophysical units, 8 units/shank,
> 3 seeds, best-over-bandwidth MAP RMSE cm; `degenerate_bin_frac` ≈ 0):
>
> | per-shank D | raw | zscore | whiten | pca2 | pca4 | pca8 | physics |
> |---|---|---|---|---|---|---|---|
> | 16 | **72** | 7.2 | 7.3 | 7.4 | 6.7 | 7.1 | 17.3 |
> | 32 | **72** | **72** | **72** | 11.7 | 7.0 | 6.7 | 11.4 |
> | 64 | **72** | **72** | **72** | 5.9 | 5.7 | 6.8 | 5.7 |
> | 128 | **72** | **72** | **72** | 3.4 | 3.2 | 3.4 | 3.3 |
>
> Same three regimes as polymer/synthetic: raw collapses at D≥16; per-dimension
> standardization (zscore/whiten) collapses at D≥32 on this single dense shank;
> only **dimensionality reduction (PCA-k) or geometry (physics)** decode through
> 128 contacts (~3.2–3.4 cm). Caveats: the soma box covered only the **bottom
> ~half** of the probe (35/128 distinct peak contacts), which elevates the
> small-D numbers (1×8 decodes poorly, D=16–64 floor ~6–7 vs ~3.3 at 128); a
> wider soma region would sharpen them. The **realistic** single-128-shank arm is
> the hardest regime (heavy hash on one undecomposed stream) and is mostly
> degraded, with per-contact `zscore` the surprising survivor at 1×128 (~4 cm).

> **⛔ DEPRECATED / HISTORICAL (geometry-mismatched).** The table below is the
> EARLIER Neuropixels MEArec arm: it used `mearec_gen_dense.py` on the built-in
> **linear** `Neuropixels-128` probe, whose geometry does NOT match the harness
> 2-column layout (see the geometry caveat above). The amplitude-only transforms
> (raw / zscore / pca) still demonstrate the curse, but the **physics rows are
> position-inconsistent and should not be trusted**. It is **superseded by the
> geometry-consistent NP table in the "Geometry caveat RESOLVED" box above**, and
> retained only for the audit trail.

These numbers loaded a unit×contact amplitude matrix (`mearec_gen_dense.py`:
NEURON+LFPy, 104 BBP units on the built-in `Neuropixels-128` probe),
column-subsampled across the contacts sweep, routing units to shanks by peak
contact. Best-over-bandwidth MAP RMSE (n-runs 4, 8 units/shank):

| condition (linear-probe, mismatched) | raw | zscore | pca4 | pca8 | physics |
|---|---|---|---|---|---|
| clean 1×8    | 67.5 | 63.1 | 75.1 | 63.1 | 87.6 |
| clean 1×16   | 67.5 | 3.3 | 3.4 | 3.5 | 3.9 |
| clean 1×32   | 67.5 | 67.5 | 3.2 | 3.2 | 3.7 |
| clean 1×128  | 67.5 | 67.5 | 3.2 | 3.1 | 3.2 |
| realistic 1×16  | 75 | 3.2 | 3.1 | 3.2 | 6.0 |
| realistic 1×32  | 75 | 75 | 3.3 | 3.2 | 4.5 |
| realistic 1×128 | 75 | 75 | 3.2 | 3.2 | 3.3 |

(realistic = shuffled coupling + sparse top-3 contacts.)

**Historical findings (amplitude-only rows still valid; physics rows not):**

- **The raw-mark curse is real on actual biophysical templates** — raw collapses
  to the prior at every contact count ≥16, just as on the synthetic sim. This is
  the first MEArec-*template* (not just MEArec-geometry) confirmation.
- **PCA and physics both recover at adequate contact counts** (~3.2 cm, 16→128).
- **CORRECTION to the synthetic claim:** on real templates **physics does NOT
  clearly out-decode PCA** (physics ~3.2–6 vs PCA ~3.2). The "physics is the most
  robust feature" result holds in the synthetic noise arm but does not generalize
  here — prefer geometry features for interpretability/transfer, not because they
  decode better.
- **Too few contacts (1×8) decode poorly even with PCA/physics** on real
  templates: subsampling 128→8 can miss a unit's footprint, leaving uninformative
  marks. Adequate spatial sampling matters.

### Polymer 4-shank MEArec run

Generated real biophysical templates on a 32-contact polymer shank
(`mearec_gen_polymer.py`, NEURON+LFPy) and assembled four physically-independent
shanks into the 128c/4-shank polymer layout (shanks are ≥350 µm apart, so
cross-shank amplitude is negligible). `--template-npz` routes units to shanks by
peak contact and column-subsamples per shank; the geometry guard correctly
**skips** mismatched conditions (a Neuropixels npz is refused on the polymer
layout and vice-versa). Best-over-bandwidth MAP RMSE (n-runs 4, 4 units/shank):

Refreshed 2026-06-01 on the hardened harness (degenerate-bin accounting +
config-aware best selection); "collapse" = the spatial-prior floor (~63–78 cm,
exact value is an arbitrary near-uniform argmax and not meaningful).
`degenerate_bin_frac = 0.000` on every row, so the collapse is a prior-posterior,
not an all-zero degenerate decode.

| condition (4 shanks × D) | raw | zscore | pca4 | physics |
|---|---|---|---|---|
| polymer 4×8 clean      | 3.6 | 3.6 | 3.6 | 3.6 |
| polymer 4×16 clean     | collapse | 3.6 | 3.6 | 3.6 |
| polymer 4×32 clean     | collapse | collapse | 3.6 | 3.6 |
| polymer 4×16 realistic | collapse | 3.9 | 3.8 | 3.8 |
| polymer 4×32 realistic | collapse | collapse | 3.8 | 3.8 |

**The three-regime picture holds on real polymer-geometry biophysical templates:**
raw collapses at per-shank D≥16; standardization rescues at 16 but fails at 32;
PCA and physics recover everywhere (~3.5, comparable). The four
conditionally-independent shanks combine to ~3.5 cm — confirming the
factorization on real multi-shank data.

**Caveats:** single seed; modest unit counts; the 4-shank polymer set is
assembled from per-shank biophysical templates (faithful given shank separation,
but not a single joint 4-shank biophysical simulation); still missing genuinely
overlapping/non-separable units (the last gap to the real-world "PCA fails" prior).

## Current Evidence

- Confirmed in the likelihood implementation that mark KDE cost and density
  normalization scale with feature dimension. This supports testing a
  curse-of-dimensionality mechanism, but it does not by itself prove decoding
  degradation.
- A prior `uv` probe reported median effective KDE sample size at 1,000 marks
  falling from about 593 in 2D to 15 in 16D and 4 in 32D. Treat this as
  preliminary evidence until reproduced by a checked-in experiment.
- The first checked-in simulator step is now deterministic and ground-truth
  based: shank IDs, unit IDs, place-field centers, soma positions, template
  amplitudes, clean marks, noisy marks, and true spike positions are retained.
- Comparison with `research/curse_of_dim/_results_physics_sweep.json` supports
  H1/H3 in the idealized single-probe control: raw marks decode well at 4
  contacts, then collapse by 8 contacts and remain poor through 64 contacts;
  PCA-3 remains accurate and improves slightly as contacts increase. The naive
  whitening arm collapses too, so whitening should be treated as bandwidth-
  sensitive rather than automatically curative.
- Full shank-independent bandwidth sweep artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json`,
  summarized in
  `research/curse_of_dim/_summary_shank_mark_sweep_full_bandwidth.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --bandwidth-sweep --n-runs 6 --n-units-per-shank 4 --decode-stride 8 --output research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json`.
  In this run, raw marks can be rescued at 8 contacts per shank with smaller
  bandwidths, but collapse remains after bandwidth tuning at 16+ contacts for
  both polymer and Neuropixels-style layouts.
- Best-over-bandwidth raw results from the full shank-independent sweep:
  polymer 4x8 has MAP RMSE 3.93 cm at `waveform_std=6`, but polymer 4x16 and
  4x32 both have MAP RMSE 60.84 cm even at their best tested raw bandwidth.
  Neuropixels 1x8 has MAP RMSE 5.11 cm at `waveform_std=6`, while 1x16,
  1x32, 1x64, and 1x128 all remain at 60.84 cm best raw MAP RMSE.
- Low-dimensional transforms remain strong in the same full sweep. Neuropixels
  PCA/physics summaries are near 4 cm MAP RMSE through 128 contacts. Polymer
  PCA-8 is near 4.1 cm at 16 contacts and 4.5 cm at 32 contacts. This supports
  a low-dimensional contact-geometry manifold interpretation.
- Z-scoring and whitening alone are not reliable cures at high contact counts:
  they help at moderate dimensions, but the best zscore/whiten rows still
  collapse for Neuropixels 32+ and for polymer 32 in this seed.
- Seed-replicated stress sweep artifact:
  `research/curse_of_dim/_results_shank_mark_seed_replicates.json`, summarized
  in `research/curse_of_dim/_summary_shank_mark_seed_replicates.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --bandwidth-sweep --condition polymer_4x8 --condition polymer_4x16 --condition neuropixels_1x8 --condition neuropixels_1x64 --seeds 7,17,29 --n-runs 4 --n-units-per-shank 4 --decode-stride 12 --output research/curse_of_dim/_results_shank_mark_seed_replicates.json`.
  This replicated the main pattern: raw polymer 4x8 remains accurate after
  bandwidth tuning (3.60 +/- 0.08 cm MAP RMSE), but raw polymer 4x16 collapses
  (64.42 +/- 2.04 cm). Raw Neuropixels 1x8 is accurate after bandwidth tuning
  (3.19 +/- 0.07 cm), while raw Neuropixels 1x64 collapses
  (70.31 +/- 12.10 cm).
- In the seed-replicated stress sweep, PCA and physics features stayed at the
  low-error floor in the high-dimensional conditions. Polymer 4x16 PCA/physics
  were about 3.6 cm MAP RMSE; Neuropixels 1x64 PCA/physics were about
  3.2-3.3 cm MAP RMSE.
- Domain constraint from polymer recordings: spikes usually appear on only
  about 1-3 contacts, with exact spread likely depending on probe type and
  contact spacing. This makes the current point-source simulator optimistic for
  PCA, because it can create smooth low-dimensional amplitude structure across
  many contacts. Real high-contact marks may instead be sparse: a few
  informative contacts plus many near-noise dimensions.
- Quick clean-template visibility diagnostic for current polymer simulator
  (`seed=7`, `n_units_per_shank=4`, `contact_noise_std=5`): at 8 contacts per
  shank, median contacts above 15 amplitude units is 1; at 16 contacts per
  shank, median is 2; at 32 contacts per shank, median is 4. So the simulator
  already produces locality at 8/16 contacts, but it does not enforce a hard
  1-3 visible-contact limit and 32-contact marks have a longer smooth tail.

## Hypothesis Tree

- H1: KDE degradation is mainly a high-dimensional mark-space sampling problem.
  Confidence 0.88. Evidence: effective-sample-size probes, KDE scaling facts,
  default-bandwidth decode collapse, the full shank-independent bandwidth
  sweep, and the three-seed stress sweep where raw 16/64-contact marks still
  collapse after bandwidth tuning. Calibration update: the 8-contact cases
  recover with smaller bandwidths, so the problem is not dimension alone.
- H1a: Bandwidth miscalibration is a major driver of apparent raw-mark failure.
  Confidence 0.78. Evidence: in `polymer_4x8`, raw `waveform_std=24` gives MAP
  RMSE about 81 cm in the quick sweep, while raw `waveform_std=6` gives about
  4.8 cm in the targeted bandwidth sweep, 3.93 cm in the full sweep, and
  3.60 +/- 0.08 cm in the seed-replicated stress sweep. The confidence is not
  higher because bandwidth tuning does not rescue raw 16+ contact marks.
- H2: Treating shanks as conditionally independent streams should scale better
  than pooling all contacts into a single probe-wide mark. Confidence 0.70.
  Evidence is structural/model-based; needs a pooled-contact control.
- H3: PCA should recover performance when added contacts are correlated or
  low-information dimensions. Confidence 0.72. Evidence: the cached idealized
  sweep keeps PCA-3 near 3-4 cm MAP error while raw 8+ contact marks collapse;
  the full shank-independent sweep keeps Neuropixels PCA variants near 4 cm
  through 128 contacts and polymer PCA-8 near 4.5 cm at 32 contacts. The
  seed-replicated stress sweep keeps PCA near 3.2-3.6 cm in the same conditions
  where raw marks are 64-70 cm. Calibration update: empirical polymer spikes
  are usually visible on only 1-3 contacts, and prior experience has not shown
  PCA reliably working. The current simulator may be giving PCA an easier
  correlated-signal regime than real polymer data.
- H3a: PCA fails in practice when the dominant covariance reflects sparse
  active-contact identity, noise floor, amplitude scale, or probe geometry
  rather than position-informative mark structure. Confidence 0.6 (was 0.68).
  Evidence: sparse-contact (`max_visible_contacts`) + amplitude/common-mode
  nuisance now tested — they degrade *low-k* PCA (pca2 → 11–16) exactly as H3a
  predicts, but high-k PCA still recovers, and on real MEArec templates PCA ≈
  physics. So H3a is partially confirmed for low k; full "PCA categorically
  fails" is NOT reproduced and likely needs overlapping/non-separable units.
- H3b: Whitening can recover performance if bandwidth is chosen after
  transformation. Confidence 0.45. Evidence: targeted shank-mark
  `polymer_4x8` whitening performs well near `waveform_std=0.5` and moderate
  dimensions can work, but the full bandwidth sweep still collapses for
  Neuropixels 32+ and polymer 32. The seed-replicated sweep shows whitening can
  rescue polymer 4x16 but not Neuropixels 1x64.
- H4: Contact-position-aware summaries should help because extracellular
  amplitude patterns are geometry constrained. Confidence 0.82. Evidence:
  physics features stay near 4 cm MAP RMSE for Neuropixels 64/128 where raw,
  zscore, and whiten collapse. In the seed-replicated stress sweep, physics
  features stay near 3.2 cm for Neuropixels 1x64 and 3.6 cm for polymer 4x16.

## Implementation Notes

- `probe_layouts.py` defines tetrode, polymer, and Neuropixels-style layouts
  with shank grouping, per-shank subsampling, lazy `probeinterface` export, and
  dependency-light MEAutility dictionary export.
- `mearec_placefield_simulation.py` reuses the existing 1D trajectory and
  Gaussian place-field Poisson spike generation, while generating per-shank
  amplitude marks from a point-source extracellular approximation.
- The simulator returns one `spike_times` and one `spike_waveform_features`
  array per shank. Each mark vector contains all selected contacts on that
  shank, which matches the first dimensionality-sweep design.
- Current amplitude generation uses a smooth point-source decay. Next simulator
  revision should support a locality/noise-floor model where each spike has
  measurable signal on only the nearest 1-3 contacts for polymer-like spacing.
  This should be treated as a required realism check before trusting PCA. The
  current simulator is already near this regime for 8/16 polymer contacts by a
  3-sigma noise threshold, but not for 32 contacts and not after considering
  that all contact amplitudes are still passed to the decoder as continuous
  noisy features.
- MEArec remains optional. Template amplitude loading uses lazy imports so
  ordinary tests can run without MEArec/probeinterface installed. Opt-in runs
  should use `uv run --with MEArec --with probeinterface ...`.
- MEArec template amplitudes can be supplied directly as per-shank arrays, or
  loaded from a MEArec `.h5` recording and split into shank blocks with the
  checked-in helper. Full NEURON/LFPy template generation is intentionally not
  part of normal tests.
- Compared with `research/curse_of_dim`, the production simulator is more
  decoder-contract complete (`edges`, `bin_widths`, fitted `Environment`) and
  implements the planned per-shank independence. The research simulator remains
  useful as a pooled-contact adversarial control.
- Feature transforms are now train-mask-aware so PCA/whitening can be fit on
  encoding spikes only, matching the research harness and avoiding leakage into
  held-out decode intervals.
- RNG streams are split across setup, Poisson spike generation, spike-size
  jitter, and contact noise. This is required for contact-dimensionality sweeps:
  otherwise changing contact count changes how many random noise samples are
  consumed and can accidentally change later spike trains.
- `research/curse_of_dim/shank_mark_sweep.py` now runs the production simulator
  through `ClusterlessDecoder`, writes JSON records, and reports decode error,
  posterior entropy/coverage, true-position log posterior, mark nearest-neighbor
  distance, and effective KDE sample size. Smoke run command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --n-runs 1 --n-units-per-shank 2 --decode-stride 40 --output /private/tmp/shank_mark_sweep_smoke.json`.
- `shank_mark_sweep.py` supports `--seeds 7,17,29` for explicit random-seed
  replicates. `summarize_shank_mark_sweep.py` aggregates seed replicates before
  selecting the best bandwidth per transform family and reports MAP RMSE
  standard deviations.
- First quick production-simulator artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_quick.json`. Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --n-runs 2 --n-units-per-shank 3 --decode-stride 20 --output research/curse_of_dim/_results_shank_mark_sweep_quick.json`.
  Preliminary pattern: raw 8-contact marks collapse in this setup
  (polymer 4x8 and Neuropixels 1x8 MAP RMSE about 81 cm), while zscore,
  whitening, PCA, and physics-summary variants remain near 5-7 cm MAP RMSE.
  Treat this as a smoke-plus-signal result, not a final estimate, because
  `n_runs=2` is still small.
- Targeted bandwidth artifact:
  `research/curse_of_dim/_results_shank_mark_bandwidth_polymer_4x8.json` and
  summary `research/curse_of_dim/_summary_shank_mark_bandwidth_polymer_4x8.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --condition polymer_4x8 --bandwidth-sweep --n-runs 2 --n-units-per-shank 3 --decode-stride 20 --output research/curse_of_dim/_results_shank_mark_bandwidth_polymer_4x8.json`.
  Best quick results: raw `waveform_std=6` MAP RMSE about 4.8 cm; whiten
  `waveform_std=0.5` about 4.4 cm; physics `waveform_std=0.25` about 4.7 cm.
  This strongly supports doing bandwidth selection before judging feature
  methods.
- Full shank-independent bandwidth artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json` and
  summary `research/curse_of_dim/_summary_shank_mark_sweep_full_bandwidth.json`.
  This is the first complete planned contact grid with conditionally independent
  shanks. It uses a single simulator seed and six back-and-forth track
  traversals, so it is stronger than the smoke runs but still not a replicated
  uncertainty estimate.
- Seed-replicated stress artifact:
  `research/curse_of_dim/_results_shank_mark_seed_replicates.json` and summary
  `research/curse_of_dim/_summary_shank_mark_seed_replicates.json`. This is not
  the full contact grid, but it directly probes the 8-contact rescue and the
  high-dimensional 16/64-contact failures across seeds.

## History: the earlier pre-shank harness (removed)

The findings here were first established with an earlier, pre-shank
investigation harness that pooled all contacts into a single decoder stream
(`physics_sim.py`, `run_sweep.py`, `run_mearec_sweep.py`, `_grouped_experiment.py`,
`_pcak_probe.py`, `_control.py`, `experiment.py`, plus `_smoke_*`/`_diag_*`
diagnostics). That harness has been **removed** so the repo carries one
canonical, shank-aware path (`shank_mark_sweep.py` on the package simulator).
Retrieve it from git history (commit `8cea41b`) if needed.

Its results and the full reasoning trail are preserved in the
**Appendix: Research log** below — including the decisive pooled-vs-grouped
contrast: a single 128-D pooled mark collapses to the prior floor, while 32
conditionally independent 4-D shank/group marks decode at ~3 cm RMSE (noisy
peak-group routing 3.16 vs oracle 3.09). MEArec template generation lives in
`mearec_gen_dense.py` (run in a Python 3.11 env; see the appendix for the NEURON
version constraint).

## Planned Experiments

- Baselines: existing analytic tetrode simulator, MEArec-style tetrode layout,
  and an oracle sorted-unit decoder based on planted unit IDs.
- Contact sweeps: polymer 4 shanks x 4/8/16/32 contacts and Neuropixels-style
  1 shank x 8/16/32/64/128 contacts, holding unit count and place fields fixed
  where possible.
- Feature methods: raw amplitudes, z-scored amplitudes, PCA to 2/4/8
  dimensions per shank, physics summaries, sparse/top-k contact features, and
  active-contact masks.
- Metrics: median and 90th percentile decode error, posterior entropy, HPD
  coverage, true-position log likelihood, KDE effective sample size, nearest
  neighbor distances in mark space, runtime, and memory.
- Immediate next implementation step: add an encoding-only bandwidth-selection
  rule, then rerun the seed-replicated stress sweep using selected rather than
  oracle best-over-bandwidth values. Candidate criteria: held-out mark
  likelihood on encoding spikes, held-out one-step decode likelihood inside the
  training interval, or nested train/validation splits.
- Immediate realism step: add a sparse polymer-contact simulator mode. Compare
  smooth amplitudes against marks where only the nearest 1, 2, or 3 contacts
  carry signal and the remaining contacts are noise floor. Rerun raw, PCA,
  whitening, physics, and top-k features under the same seed/bandwidth grid.
- Next control experiment: add a pooled-contact foil only as a negative control
  that intentionally violates shank conditional independence. The scientific
  model should remain shank independent.

## Self-Critique

- The simulator uses a lightweight point-source approximation by default, but is
  now **validated against real MEArec biophysical templates** via
  `--template-npz` (see the MEArec section): the raw-mark curse reproduces, and
  PCA/physics both recover at adequate contact counts.
- **Sparse-contact visibility is now explicitly tested** (`max_visible_contacts`)
  and on real templates. PCA and physics survive sparsity + decoupling; only
  *low-k* PCA degrades under amplitude nuisance. The remaining untested
  ingredient is genuinely **overlapping / non-separable units** (here every unit
  has a distinct template), which is the most likely cause of real-world PCA
  failure and would hurt PCA and geometry alike.
- PCA/physics features are implemented as mark transforms only; a full
  experiment harness still needs train/test splitting, decoder fitting, and
  metric aggregation.
- Bandwidth selection can dominate conclusions. The `polymer_4x8` targeted
  bandwidth run already changed the interpretation of raw-mark failure, so all
  dimensionality claims must report best-over-bandwidth and default-bandwidth
  results separately.
- The cached research whitening result is negative, not neutral: after
  whitening, the same `waveform_std` is probably mis-scaled. Whitening should be
  rerun with a bandwidth sweep before lowering H3 much.
- The full sweep is still one simulator seed. It is valid as controlled evidence
  because contact sweeps share the same seed and fixed place fields, but it is
  not by itself a confidence interval. The seed-replicated stress sweep reduces
  this concern for the key 8-contact and high-dimensional stress cases, but not
  for every contact count in the full grid.
- Best-over-bandwidth summaries are diagnostic and optimistic. For a realistic
  decoder, bandwidth should be chosen from encoding data only, for example by
  held-out mark likelihood or nested validation on the encoding interval.

## Sources

- MEArec template generation: https://mearec.readthedocs.io/en/latest/generate_templates.html
- MEArec recording generation: https://mearec.readthedocs.io/en/latest/generate_recordings.html
- MEArec paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC7782412/
- Clusterless decoding: https://pmc.ncbi.nlm.nih.gov/articles/PMC3921373/
- Clusterless decoding: https://pmc.ncbi.nlm.nih.gov/articles/PMC4805376/

---

## Appendix: Research log & hypothesis trail (2026-05-31)

> **HISTORICAL (predates the 2026-06-01 MEArec-only change).** This log was
> written while the simulator still had the synthetic point-source amplitude
> model and before the hash / shared-gain / unit-overlap realism knobs and their
> sweep flags existed. References below to a "default" point-source path, planned
> baselines, or synthetic-only results describe the code as it was then. See
> "Current Conclusion" (top) for the reconciled view; the README documents the
> current MEArec-only harness and the realism flags now exposed on the sweep.

> Dated reasoning trail behind the findings above, kept for transparency.
> It uses the earlier **pooled-electrode** framing and references scripts
> that have since been removed (see git history, commit `8cea41b`). Where
> its framing differs from the canonical findings above, the text above is
> authoritative.

### Clusterless KDE & the Curse of Dimensionality — Research Notes

**Branch:** `clusterless-curse-of-dimensionality`
**Started:** 2026-05-31
**Owner:** Eric Denovellis (+ Claude)
**Status:** ACTIVE — investigation phase (no solution implemented yet)

> Living document. Everything here must be **data-driven**. Claims without
> evidence are marked `[SPECULATION]` and must be either tested or removed.
> Confidence is tracked explicitly (0–100%) to improve calibration; revisit
> and update confidences as evidence arrives.

---

#### 1. Problem statement

The clusterless KDE likelihood
([`clusterless_kde_log.py`](../../src/non_local_detector/likelihoods/clusterless_kde_log.py))
estimates a joint mark intensity by placing a Gaussian KDE over per-spike
**waveform features ("marks")** and over **position**. The mark feature vector
is, in practice, something like the peak spike-waveform **amplitude on each
recording contact**, so the **mark dimensionality grows with the number of
contacts**.

**Concern (to be tested):** as the number of recording contacts grows
(tetrode → 128-channel polymer/Neuropixels probes), the KDE over the mark
space suffers the **curse of dimensionality**, degrading decoding accuracy
and/or compute.

**Goal of this pass:** (1) reproduce the phenomenon with a ground-truth
simulation, (2) quantify it (decoder accuracy & cost vs. n_contacts),
(3) test simple baselines (PCA / whitening), (4) deliver an implementation
plan + evidence-backed hypothesis. **Do not** implement the full fix yet.

---

#### 2. What the code actually does (verified facts)

> Fill/confirm with line refs as reading completes.

- Mark kernel: isotropic Gaussian per mark dimension, bandwidth `waveform_std`
  (default `24.0`). GEMM "compensated-linear" fast path is only numerically
  safe for **≤ 8 feature dims** (`_COMPENSATED_LINEAR_MAX_FEATURES = 8`,
  `clusterless_kde_log.py:20`); above that it falls back to a slower
  logsumexp path. **[CONFIRMED via earlier read]**
- Existing simulator `simulate_multiunit_with_place_fields`
  (`simulate/simulate.py:184`) fabricates marks as **isotropic Gaussian blobs
  linearly separated** in mark space (`mark_center[i] = i * mark_spacing`),
  with **no physics** — amplitude does not depend on contact geometry.
  **[CONFIRMED]**
- Decoder under test: `ClusterlessDecoder` (`models/decoder.py:126`).
  **[CONFIRMED]**

---

#### 3. Hypothesis tree

Legend: ⬜ untested · 🔬 testing · ✅ supported · ❌ refuted · confidence in (…)

##### H0 — There IS a measurable degradation as n_contacts grows (the premise)
- ⬜ (prior 70%) Decoding error increases and/or runtime blows up as contacts
  increase, holding information content fixed.
- **Decisive test:** sweep n_contacts on ground-truth sim; plot decode error
  (RMSE / posterior log-lik / coverage) and runtime vs. n_contacts.
- *If H0 fails, the premise is wrong and we stop.*

##### H1 — Statistical curse of dimensionality in the mark KDE (primary)
- ⬜ (prior 55%) With fixed bandwidth, high-D Gaussian KDE makes nearly all
  encoding spikes "far" from a decoding spike → mark kernel ≈ uniform/tiny →
  likelihood uninformative; needs exponentially more encoding spikes.
- **Sub-hypotheses:**
  - H1a ⬜ (50%) Fixed `waveform_std` is the culprit: per-dim bandwidth that
    doesn't scale with dimension → joint kernel mass collapses.
  - H1b ⬜ (45%) Marks live on a **low-dimensional manifold** (soma position +
    spike size ⇒ ~3–4 effective DOF) embedded in n_contacts-D space; KDE in
    ambient space wastes resolution on empty directions.
  - H1c ⬜ (40%) Added contacts are **highly correlated** (same spike seen on
    neighbors); isotropic kernel ignores covariance → double-counts evidence,
    miscalibrating the likelihood.

##### H2 — It's mostly a compute/numerical problem, not statistical
- ⬜ (prior 30%) Accuracy is fine but runtime/memory explode (GEMM path
  disabled >8 dims → logsumexp), so it only *looks* broken at scale.

##### H3 — Added contacts are net-informative (curse is mild / absent here)
- ⬜ (prior 25%) More contacts add SNR; with adequate bandwidth, accuracy
  improves or plateaus rather than degrading. (Adversarial null to H1.)

##### H4 — The fix is structural: use contact geometry + amplitude physics
- ⬜ (prior 60%, solution-side) Modeling amplitude decay vs. soma→contact
  distance reduces marks to a few physical latents → decode in latent space,
  sidestepping the curse. PCA/whitening is a model-free proxy for this.

---

#### 4. Experimental design

1. **Ground-truth sim** (realistic, MEArec on Frank-lab probe geometries —
   polymer 128c-4s / Neuropixels-128 / tetrode) + a lightweight physics
   fallback (point-source amplitude decay) for fast, fully-controlled sweeps.
2. **Mark = peak amplitude per contact** (dim = n_contacts).
3. **Sweep** n_contacts {4, 8, 16, 32, 64, 128}, holding the underlying
   neuron population + trajectory fixed.
4. **Metrics:** decode RMSE vs. true position, posterior calibration/coverage,
   mean posterior log-likelihood, wall-clock + peak memory.
5. **Baselines:** raw marks; PCA-k on marks; ZCA/whitening; (placeholder for
   physics-aware latent).
6. **Controls:** fix total spikes & SNR so we isolate dimensionality from
   information content.

---

#### 5. Running log

- 2026-05-31 — Branch created. Mapped sim stack, KDE likelihood, decoder.
  Confirmed existing marks are non-physical. MEArec not installed → install
  kicked off (optional `sim` extra). Drafted hypotheses H0–H4 with priors.
- 2026-05-31 — **MEArec install finished** (`mearec 1.9.2`, `meautility`,
  `probeinterface`, `neo`, `elephant`, `quantities`, `zarr`). **Evidence:**
  MEArec ships **0 bundled templates/cell models**, and **LFPy + NEURON are
  MISSING**. MEArec `gen_recordings` needs templates; `gen_templates` needs
  cell models + NEURON/LFPy (heavy, macOS build risk). **Decision:** do NOT
  block on MEArec realism; build a lightweight, fully-controlled **physics
  simulator** (point-source amplitude decay) as the primary instrument.
  Rationale: (a) perfect ground truth, (b) directly encodes the soma→contact
  amplitude-decay physics central to H1b/H4, (c) lets us hold information fixed
  while sweeping `n_contacts` — the only clean way to test H1 vs H3. MEArec
  realism validation deferred (needs NEURON+LFPy+cell-model download).
- 2026-05-31 — **CORRECTION (reversed the defer-MEArec decision).** Follow-up
  probe shows MEArec **bundles the full BBP biophysical cell models** (507
  files under `cell_models/bbp/L5_*`: morphology, `.hoc`, `.mod` mechanisms).
  The only missing pieces — NEURON & LFPy — are pip-installable. So MEArec is
  *not* blocked; my earlier "rabbit hole" judgement was premature. **New plan:**
  install NEURON+LFPy, generate biophysical **templates** on the real Frank-lab
  probe geometries (tetrode / 128c-4s polymer / Neuropixels), and use each
  unit's **template per-contact peak amplitude** as the basis for the marks.
  Behavioral structure (linear-track place fields tied to the back-and-forth
  trajectory) is supplied by the repo simulator, since MEArec spiketrains are
  position-agnostic. Physics sim is demoted to a fast *idealized control*.
  **Idealized-control finding (already in hand):** with a 32-contact linear
  probe, clean amplitude marks are 91%/97% variance-explained by 3/4 PCs and
  noisy marks 89%/96% — i.e. marks live on a ~3-D manifold in 32-D ambient
  space. Supports H1b; magnitude TBD on biophysical marks.
  **Verified KDE facts:** mark kernel is an isotropic per-dim Gaussian; the
  `log_norm_const` (`clusterless_kde_log.py:218`) scales as `-0.5*(D*log2π +
  2·Σlogσ)` — i.e. the normalizer shrinks the kernel by `(2π)^(-D/2)·Πσ^-1`
  per added dimension, the textbook curse mechanism to test in H1a.

---

##### 2026-05-31 (cont.) — harness validation + MEArec debugging

- **Decode harness VERIFIED working** (`_validate_decode.py`, status OK).
  `ClusterlessDecoder.fit/predict` returns `acausal_posterior` over
  `state_bins`; decode position via the aligned **`position` coord**
  (NOT `state_bins`, whose values are tuples). Baseline number: 8 contacts,
  15 neurons, 3 runs, default `waveform_std=24, position_std=6` →
  RMSE_mean≈65, RMSE_map≈95 on a 0–175 track. Poor — either under-tuned or
  the curse is already biting at 8 dims; the sweep will disambiguate.
- **MEArec build progression (3 failures, each deeper = real progress):**
  1. custom-probe `add_mea` → `KeyError('electrode_name')` (MEAutility user-probe
     registration quirk). Fix: use built-in probes (`tetrode`,
     `Neuropixels-128`, `Neuronexus-32`) — bundled yamls are well-formed.
  2. built-in `return_mea(name)` also `KeyError('electrode_name')` — suspected
     poison user-yaml from step 1 contaminating `return_mea_list`.
  3. `gen_templates(recompile=False)` reached NEURON and failed at
     `hoc_Load_file biophysics.hoc` → **uncompiled `.mod` mechanisms**. Fix in
     progress: copy cell-model dir + compile mechanisms (`nrnivmodl` /
     `compile_all_mechanisms`) then `gen_templates(recompile=True)`.
- **Parallel track:** run the physics-sim `n_contacts` sweep now (fully working)
  for immediate curse-of-dimensionality evidence as the idealized control,
  while the MEArec biophysical path is debugged for the realism arm.

##### 2026-05-31 (cont.) — DECISIVE RESULT: curse reproduced + PCA rescue

Physics-sim DENSE arm (`run_sweep.py`, `_results_physics_sweep.json`). Neuron
population (20 cells), trajectory, and spike times (2334 spikes) held FIXED;
only mark dimensionality (= n_contacts) changes. Probe span fixed at 200 um;
`waveform_std=24` fixed. Decode RMSE vs true position (track length 175):

| contacts | raw (identity) | PCA-3 | ZCA-whiten |
|---:|---:|---:|---:|
| 4  | **6.83**  | 6.96 | 61.98 |
| 8  | **93.21** | 6.61 | 93.21 |
| 16 | **93.21** | 6.07 | 93.21 |
| 32 | **93.21** | 5.82 | 93.21 |
| 64 | **93.21** | 5.75 | 93.21 |

**Interpretation (high confidence):**

- **H0 ✅ (95%)** — degradation is real and severe.
- **H1 ✅ (90%)** — statistical curse confirmed. Raw marks decode well at 4 dims
  (RMSE 6.83) then collapse to the *exact* prior-level RMSE 93.214… for all
  n≥8. The bit-identical RMSE across 8/16/32/64 is the signature of **complete
  likelihood collapse**: the joint mark kernel becomes uniform across position,
  so the posterior == prior regardless of how many contacts are added.
- **H1a ✅ (85%)** — mechanism is fixed-bandwidth Gaussian-kernel mass collapse:
  adding (largely noise-dominated) contacts inflates ‖Δmark‖² ~linearly, so
  `exp(-0.5‖Δ‖²/σ²)` underflows uniformly → no position discrimination.
- **H1b ✅ (90%)** — low-D manifold + DR rescue: **PCA-3 fully rescues decoding**
  (RMSE ~6) AND *improves* as contacts grow (6.96 → 5.75), because more contacts
  = more measurements of the same 3-D latent. This is the core evidence that the
  fix is to decode in the intrinsic (geometry/physics) latent space.
- **H3 ❌ (down to 10%)** — "more contacts help raw KDE" refuted for raw marks.
- **Whitening ❌ as a fix** — ZCA *worsens* decoding (equalizes signal and noise
  directions, amplifying noise-only dims). Informative: the rescue must be
  variance-/signal-aware (PCA), not plain decorrelation. Note PCA-3 already
  helps even at 4 dims vs raw whiten's failure.

**Self-critique / caveats to close before final claims:**

- Confirm the raw collapse is kernel underflow specifically (log the per-spike
  joint-intensity spread across position at n=4 vs n=8), not a code path quirk.
  The GEMM fast path covers ≤8 dims, yet 8 already fails and >8 (logsumexp) fails
  identically — so it is NOT the path switch; still, verify directly.
- Confirm 93.214… equals a prior-only decode (run with zero spikes / shuffled
  marks → same RMSE) to nail "likelihood == uninformative".
- The DENSE arm adds noise-dominated contacts; also run a WIDE arm (coverage
  grows) and an SNR-controlled arm to show the curse isn't only from noise dims.
- Tune `waveform_std` per dimension count: does scaling σ∝√D delay the collapse?
  (Tests whether bandwidth alone explains it vs. genuine manifold mismatch.)

##### 2026-05-31 (cont.) — MEArec biophysics: BLOCKED (NEURON), 3 iterations

`gen_templates` reaches NEURON but fails at `hoc_Load_file biophysics.hoc` even
after `compile_all_mechanisms` reports success (`_results`: smoke3 status FAIL,
compiled=true). Diagnosis: the BBP `biophysics.hoc` inserts mechanisms that
NEURON cannot find at load time — the compiled mechanism library is not on
NEURON's load path for the per-cell working dir MEArec chdir's into. This is a
NEURON-on-macOS packaging issue, not a conceptual blocker. Candidate fixes (next
session): (a) `neuron.load_mechanisms(<compiled dir>)` before gen; (b) run
`nrnivmodl` inside each cell-model dir so the arch-specific lib sits beside the
hoc; (c) pin a MEArec/NEURON/LFPy combo known to work on arm64; (d) generate
templates once via the MEArec CLI (`mearec gen-templates`) which manages the
mechanism build. **Decision:** the physics-sim result is already decisive, so
MEArec realism is a validation nicety, not a gate — pursue (a)/(b) next but do
not block the findings on it.

##### 2026-05-31 (cont.) — MEArec ROOT CAUSE: NEURON 9.0 too new

`_diag_neuron.py` isolated it: `nrnivmodl` **fails to compile** the BBP mod files
under `neuron==9.0.1` — `scop_random()` signature changed in NEURON's 9.0 C++
migration (`error: ... requires 0 arguments, but 1 was provided`, fails on
`ProbGABAAB_EMS.mod` / `ProbAMPANMDA_EMS.mod`). NEURON's own build note confirms
("errors only with version 9.0 or later"). `load_mechanisms` reported OK only
because there was nothing compiled to load; `morphology.hoc` then failed
downstream. **Fix: pin `neuron<9` (8.2.x), the version MEArec 1.10.0 targets.**
Downgrade in progress; will re-run the diagnostic, then the dense-template
generation. (The stochastic-synapse mods aren't needed for extracellular AP
templates, but `nrnivmodl` builds all mods together, so one failure blocks all.)

##### 2026-05-31 (cont.) — controls + MEArec unblocked (key mechanism refinement)

**MEArec UNBLOCKED** via py3.11 ephemeral env (`uv run --no-project --python
3.11 --with "NEURON<9" ...`, `mearec_gen_dense.py`). Tetrode validation: 4 units
x 4 contacts, biophysical amplitudes 9.6–84.7 uV. **Biophysical amplitude
profiles are low-rank too:** PCA var explained 1/2/3 PCs = 94/99/**100%**.
=> H1b (low-D manifold) holds on *realistic* marks, not just the physics toy.
Next: scale to a dense probe (Neuropixels-128) + more cells, run the sweep on
biophysical marks.

**Controls (`_control.py`, `_results_control.json`):**

- Prior/shuffle: n=4 raw 6.83 vs shuffled 61.76 (marks informative); **n=32 raw
  93.214 == shuffled 93.214** — at 32 dims real marks add *nothing* over random.
  93.214 is the effective no-mark-information floor (= prior/rate-only decode).
- **Bandwidth: scaling `waveform_std` 24→33.9→68→136→200→400 leaves RMSE at
  93.214 (zero change).** Widening the kernel does NOT rescue high-D decoding.

**Hypothesis refinement (this is the crux):**

- **H1a REVISED ❌→ reframed (80%).** The naive "fixed scalar bandwidth is the
  culprit; σ∝√D fixes it" is **refuted** — no σ recovers position info in high D.
  Reason: an **isotropic** kernel (single σ across all dims) cannot be tight on
  the few signal dims while loose on the many noise dims. As σ→∞ the mark kernel
  →uniform (marks ignored → floor); as σ→0 only self-matches (→floor). The
  failure is **isotropy + noise-dominated dims**, independent of σ.
- **H1c ✅ promoted (80%).** The fix must be anisotropic / covariance- or
  manifold-aware: discard noise dims (PCA/localization) OR replace the isotropic
  mark kernel with a structured (per-dim / Mahalanobis / low-rank) kernel.
- This *strengthens* the chosen fix direction (source-localization latent) and
  adds "structured mark kernel" as the in-place alternative; it *demotes* simple
  per-dim bandwidth tuning as a standalone fix.

##### 2026-05-31 (cont.) — REALISM ARM: curse confirmed on MEArec biophysics

Dense biophysical templates generated (`Neuropixels-128`, 13 BBP cells x n=8 =
104 units, amplitudes 0.03–773 uV). Sweep on biophysical marks
(`run_mearec_sweep.py`, `_results_mearec_sweep.json`), RMSE vs true position:

| contacts | raw | PCA-3 | localization-3 |
|---:|---:|---:|---:|
| 4   | 65.3 | 64.0 | 75.4 |
| 8   | **98.25** | 65.5 | 62.1 |
| 16  | **98.25** | 54.0 | 76.9 |
| 32  | **98.25** | 65.0 | 63.3 |
| 64  | **98.25** | 48.5 | 68.1 |
| 128 | **98.25** | **28.3** | 68.2 |

- **Curse reproduced on realistic marks**: raw collapses to the exact prior
  floor 98.25 for all n>=8. ✅ (cross-validated against the physics toy).
- **DR prevents collapse**; PCA improves with more contacts (best at 128).
- **Honest nuances:** (a) absolute RMSE mediocre — 104 densely-tiled units with
  overlapping biophysical profiles create genuine clusterless position
  ambiguity (a property of the data, not the method); (b) **naive COM
  localization underperforms PCA on Neuropixels** because the probe is nearly
  1-D, so center-of-mass loses the soma-depth dimension. => the physics-aware
  fix must be a proper geometry-based **source localization (3-D monopole/least-
  squares fit)**, not a centroid. Population PCA spectrum is richer here
  (k=3:55%, k=5:72%) than the tetrode, so the right latent dim is >3; a PCA-k
  knee probe (`_pcak_probe.py`) is running to pin it down.

##### Final hypothesis (evidence-backed, both sims)

The clusterless KDE applies an **isotropic, fixed-bandwidth Gaussian kernel over
the full n_contacts-D amplitude mark**. Real marks lie on a low-D manifold set
by source geometry (soma position + spike size). Adding contacts mostly adds
redundant/noise-dominated dimensions; the isotropic kernel cannot be tight on
signal dims and loose on noise dims simultaneously, so the per-spike joint mark
intensity becomes ~uniform over position and the likelihood collapses to the
prior. **It is a geometry/manifold mismatch, not a bandwidth-tuning issue**
(σ-sweep flat; raw==shuffled at high D). The fix is to decode in the low-D
geometry-aware latent (source localization) or to replace the isotropic mark
kernel with a covariance-/low-rank-structured kernel.

##### 2026-05-31 (cont.) — THE CEILING: PCA-k cliff (`_results_pcak.json`)

PCA-k decode at full 128 MEArec contacts (104 units), RMSE vs true position:

| k | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 | 24 | 32 | loc3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RMSE | 49.7 | 28.3 | 28.7 | 16.8 | **11.8** | 98.25 | 98.25 | 98.25 | 98.25 | 98.25 | 98.25 | 68.2 |

**Headline finding:** the clusterless KDE has an **intrinsic mark-dimensionality
ceiling (~6–7 here)**. Below it, more components help (PCA-6 → RMSE 11.8, near-
ideal). At **k≥8 the decode collapses to the exact prior floor 98.25** — the
curse reappears *within* PCA-space. So the failure is a property of the
**isotropic Gaussian KDE in dimension D**, independent of whether the D axes are
raw contacts or decorrelated PCs. (The repo's GEMM cap `≤8` is a downstream
symptom of the same wall.) This is the single most decisive piece of evidence:
the fix is to operate **below the ceiling** with position-informative features.
Target latent dim ≈ 5–6. Naive COM localization (RMSE 68) is too lossy on a near-
1-D probe → needs a real geometry fit. **Confidence in the mechanism: 92%.**

##### 2026-05-31 (cont.) — REFRAME: conditional independence was the missing piece

Prompted by the question "shanks should be conditionally independent — are we
doing that?" **Code check:** `predict_clusterless_kde_log_likelihood` SUMS
per-electrode log-likelihoods over the electrode list (clusterless_kde_log.py
~1426: `log_likelihood += ...` inside `for ... in zip(encoding lists)`), i.e. the
framework already models electrodes/shanks as **conditionally independent given
position**. **Our sweep did NOT use this** — `simulate_*` returned a SINGLE
electrode holding all contacts as one high-dim mark. So the "curse" we measured
conflated "more contacts" with "one giant joint mark space."

**Grouped/factorized experiment** (`_grouped_experiment.py`,
`_results_grouped.json`): partition the 128 contacts into G contiguous groups,
assign each spike to its PEAK group (no double-counting), give each group its own
mark, factorize. Decode RMSE (track 175, 104 units, same spikes):

| G | contacts/group | RMSE |
|---:|---:|---:|
| 1 | 128 | 98.25 |
| 2 | 64 | 98.25 |
| 4 | 32 | 98.25 |
| 8 | 16 | 98.25 |
| 16 | 8 | 98.25 |
| 32 | 4 | **3.09** |

**Routing control (added after code review):** the table above assigns each
spike to its peak group using the noise-free amplitude (an *oracle*). Re-running
with **noisy** peak-group routing (the achievable real-data path) gives RMSE
**3.16** at G=32 vs the oracle's 3.09 — essentially identical. With sparse 1–3
contact footprints the additive noise rarely flips which group holds the peak,
so the grouping result is robust under realistic routing (still far below the
98.25 collapse). Both numbers are in `_results_grouped.json`.

**Decisive reframe (confidence 90%):** the curse is governed by the
**per-electrode (per conditionally-independent group) mark dimensionality**, not
total contacts. Keep each independent group's mark BELOW the ~7-dim ceiling and
factorize, and decoding is excellent (RMSE 3.09 at 4/group) — *better than any
global PCA* (PCA-6 = 11.8). The collapse is purely an artifact of lumping
contacts into one over-the-ceiling mark. Cliff at the ceiling: 4/group works,
8/group collapses.

**This rewrites the fix priority:**
1. For **groupable** probes (multi-shank, or dense probes partitionable into
   small contact groups): the real fix is *model the groups independently with
   low-dim marks* — already supported by the framework; it's a
   data-preparation/grouping choice, near-free. Likely explains why **PCA
   underperformed on real data**: PCA on a lumped high-dim mark is the wrong
   move; regrouping is the right one.
2. **Source localization / footprint compression** is the fix for the
   *irreducible* case: a single dense detection whose footprint spans many
   contacts that you don't want to truncate to a peak group. Compress that
   detection to ~3-4 physical latents so each independent observation stays
   under the ceiling.
3. PCA / global linear reduction is **dominated** by (1) and demoted. (See
   "Current Conclusion" at the top: this demotes PCA *on a lumped high-dim mark*,
   not PCA per se — PCA on an already-regrouped per-shank mark recovers.)

**Caveats to verify (real-data realism):** the 3.09 relies on (a) static
per-unit profiles (no drift) so peak-group assignment is stable, and (b)
truncating each spike to its peak group's 4 contacts (loses spread info but
amplitude concentrates near peak). With drift, peak-group hopping and footprint
truncation will cost accuracy — the localization route is more drift-robust.
Next: add drift + a single-dense-shank (non-partitionable) arm to find where
grouping stops sufficing and localization is required.

#### 6. Self-critique / open risks

- MEArec recording generation may require heavy biophysical **template
  generation (NEURON/LFPy)** — risk of a setup rabbit hole. Mitigation:
  lightweight physics simulator gives immediate ground-truth evidence; treat
  MEArec as realism validation, not a blocker. **[to confirm empirically]**
- Must avoid confounding "more contacts" with "more information": hold
  information fixed in at least one experimental arm.
- KDE bandwidth choice is a hidden free parameter — sweep it, don't assume
  the default is optimal, or H1a/H3 become untestable.
