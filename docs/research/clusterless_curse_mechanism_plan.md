# Clusterless Curse — Mechanism-Discovery & Realism Plan

**Started:** 2026-06-01
**Status:** plan / agenda (no experiments run under this plan yet)
**Principle:** the simulator is a *mechanism-discovery and stress-test rig only*.
Every claim is tied to a measurement or marked as a hypothesis, and **no proposed
fix is blessed without a real-data check.**

Companion to [`clusterless_kde_contact_dimensionality.md`](clusterless_kde_contact_dimensionality.md)
(the dated findings log) and `research/curse_of_dim/` (scripts). This file is the
forward-looking plan: what we will measure, in what order, and — critically —
**which questions the current simulator can and cannot validly answer.**

## The load-bearing constraint (read this first)

The MEArec `gen_recordings` marks are **approximately Gaussian-mixture-friendly by
construction**: each unit's mark ≈ a fixed biophysical template (the mean) +
additive colored-Gaussian noise (the covariance). It is only *approximate* — the
pipeline applies several distortions on top (detection thresholding truncates the
low-amplitude side, bursting/shape modulation skews amplitude, collisions create
hybrid marks, band-pass filtering colors the noise, and peak-window min-extraction
adds an extreme-value bias). The empirical question is whether those distortions are
strong enough to make GMM misspecified; so far they are not.

Evidence (so far, **tetrode r0 only — must be repeated**): hard-assigning spikes to
a 16-component GMM, per-cluster marks have mean |skew| ≈ 0.2, mean |excess-kurtosis|
≈ 0.4, and **73% of channels pass a Gaussian normaltest**. *Phase-0 task:* repeat
this on polymer and Neuropixels marks (and a label-free variant — see Phase 2.1),
and **persist the diagnostic as a committed artifact** (per-probe skew/kurtosis/
normaltest table), not just a one-off print.

Two consequences govern this whole plan:

1. **GMM ≈ KDE on the sim is nearly uninformative about real data** — the marks are
   close to GMM's own model, so a well-specified GMM tying a nonparametric KDE is
   expected and is not evidence that GMM works on real (non-Gaussian) marks.
2. **Linear transforms (zscore/whiten/PCA) are favored/flattered by Gaussian marks**
   — PCA is optimal for *linear reconstruction / covariance structure*, which is not
   automatically optimal for *decoding*; but Gaussian, second-order-sufficient marks
   are the regime where these transforms look best, so a transform-rescue result
   here is an optimistic estimate, not a real-data one.

So we classify every question by sim-validity before spending effort on it.

## Question inventory × sim-validity

| # | Question | Known so far | Current sim can answer? |
|---|---|---|---|
| 1 | Per-shank mark dim where **raw KDE** collapses | **path-dependent**: recording-marks per-group decode cliffs **~10 c/shank** (≤8c ≈2 cm; 10c ≈102 cm); the companion note's synthetic/template path reports **D≥16**. Reconciling these (mark-generation path, not a single universal D) is itself a Phase-1 deliverable | ✅ geometric — valid (recheck under realistic marks) |
| 2 | Failure = bandwidth / sample-size / underflow / true high-D sparsity? | open | ✅ valid — decomposable now |
| 3 | Does conditional-independence-by-shank help enough? | partial | ✅ valid — but only buys down to the per-shank dim, so the cliff governs |
| 4 | When do zscore/whiten/PCA stop helping? | partial: rescue ~24c; whiten dies 32c; pca+physics flat to 32c | ⚠️ **biased** — Gaussian marks flatter linear transforms → overstated |
| 5 | Does sparse contact visibility make PCA fail? | open | ❌ needs local-window marks first |
| 6 | Do hash / unit-overlap / common-gain / drift break low-D transforms? | open | ❌ needs continuous sweeps + drift |
| 7a | Does a **correctly-specified parametric smoother (GMM)** still cliff under high-D marks, like KDE? | open | ✅ valid — this is a dimensionality question, not a misspecification one |
| 7b | Does GMM **underperform KDE on real (non-Gaussian) marks** (parametric misspecification)? | open | ❌ sim cannot — marks ≈ Gaussian-friendly here; needs Phase 2.1 or real data |
| 8 | Diagnostics that predict failure before decode error explodes (ESS, NN-dist, posterior entropy, true-position log-lik) | open | ✅ valid — and a prerequisite |

**Bankable now:** 1, 2, 3, 7a, 8. **Biased (provisional):** 4. **Blocked on realism /
real data:** 5, 6, 7b.

## Cross-cutting discipline (applies to every experiment)

- **Report leading indicators, not just RMSE.** Every decode logs effective sample
  size, mean nearest-neighbor mark distance (train→test), posterior entropy,
  per-bin degeneracy rate, and **true-position log-likelihood** (a proper score
  that degrades *before* MAP RMSE does). **Define it precisely** (it must be
  comparable across bin widths and across KDE/GMM): the per-time-bin score is
  `log( posterior_density_at_true_position )`, where the posterior probability mass
  in each spatial bin is divided by that bin's width to give a **density**, then
  evaluated at the true position by **linear interpolation** between bin centers,
  and summed over decode bins. Using a *density* (mass / bin-width, interpolated)
  rather than the raw mass at the nearest bin removes the bin-width dependence and
  keeps it comparable across discretizations. Report the mean per-bin value. State
  explicitly that it is computed on the **normalized acausal posterior** (not the
  pre-normalization likelihood), so it is the same quantity for both estimators.
- **Validation-selected bandwidth, not best-over-test.** Select `h` (and GMM
  components/`reg_covar`) on a held-out *validation* slice of the training half;
  report on the test half. Retire best-over-test RMSE — it grades on an optimistic
  curve and inflates both estimators (GMM more, since it searches a larger grid).
- **Hypotheses are labeled** until a measurement supports them, per the companion
  note's convention.

## Phased sequence

### Phase 0 — Diagnostics harness + honest model selection  *(sim-valid; unlocks Q8)*

Build the shared decode-and-diagnose harness (the five indicators above) and the
validation-bandwidth selector. Nothing else is interpretable without it; do this
first. Deliverable: one reusable function the later phases call.

**Exact split rules (chronological, never random):** because non-stationarity/drift
is a later target (Phase 2.2), splits must be **time-contiguous** so a train/test
gap is a genuine generalization-across-time test, not leakage. Partition the session
chronologically into **train (first 50%) → validation (next 10%) → test (final
40%)**. Select `h` / GMM components / `reg_covar` on the *validation* block only;
fit the reported encoding model on train (optionally train+val once selected); score
on test. A random shuffle split would hide drift by mixing early and late spikes
into both sides — explicitly disallowed.

**Persist the selection, not just the score.** Each run writes a committed artifact
(JSON, like `shank_mark_sweep.py`) recording: probe, split boundaries, the full
selection grid with per-config validation score, the **winning** `h`/components/
`reg_covar`/`random_state`, any fit **failures** (with error type), and the test-set
diagnostics. No best-over-test numbers, no unrecorded winners.

**Oracle reference baseline (true spikes + true place fields).** MEArec gives us the
ground-truth unit identity of each spike, and we *generated* the place fields — so we
can run a **sorted-spikes decode with true labels and true (or empirically-refit)
fields** and use it as an upper bound. The informative comparison labels the **same
detected events** the clusterless decoder sees with their true units (not all
ground-truth spikes — that would over-credit info the threshold discarded), so the
two decoders consume identical information and differ only in representation. This
splits the failure cleanly:

- oracle decodes well **and** clusterless cliffs → the loss is in the **mark
  representation / density estimation**, not the information (this is the Q2/Q7a
  discriminator).
- oracle **also** cliffs → the failure is **fundamental** (information/geometry),
  upstream of any density estimator.

Requires the generator to persist the detected-spike→true-unit assignment (a
MEArec-native quantity — it already computes nearest-true-spike for
`false_positive_fraction`; here we keep the unit index too). No synthetic data.

**Explicit match policy (or the oracle gets privileged information).** The oracle
must consume *exactly* the events the clusterless decoder does — no cleaner, no
richer. Define a match window (the same ±window used for `false_positive_fraction`)
and assign each detected event a label by **nearest true spike within the window
only**:

- **Unmatched detection** (no true spike in window — a noise/false-positive event):
  do **not** snap it to a nearest unit (that hands the oracle a denoised input the
  clusterless decoder never had). Give it an explicit `unmatched` label and feed it
  to **neither** decoder (drop from both), or to **both** as an uninformative event —
  pick one and apply identically. Report the unmatched fraction.
- **Collision detection** (≥2 true spikes in window): label by the **largest-
  amplitude contributor**, and **flag it as a collision** so its mark is known-
  corrupted for both decoders; do not silently clean it. Report the collision
  fraction.
- The invariant to assert: the oracle and clusterless decoders see the **same event
  set** with the **same time bins**; they differ *only* in whether each event is a
  true-unit label (oracle) or a mark (clusterless). If the matched/unmatched/
  collision fractions are non-trivial, report them alongside the oracle RMSE so the
  "differs only in representation" claim is auditable, not assumed.

### Phase 1 — Decompose the raw-KDE collapse  *(sim-valid; settles Q1/Q2/Q3)*

On the current Gaussian marks (a geometry question they *can* answer), attribute the
8→10c cliff:

- **Bandwidth:** sweep `h`; does any `h` cross the cliff? (prior: no — manifold
  mismatch, not tuning).
- **Sample size — vary *support*, not just count.** Duplicating/oversampling marks
  adds no new support in mark space, so it cannot cure a sparsity collapse and would
  mislead. Instead move real support: sweep **recording duration**, **firing rate**
  (`MAX_RATE`), and **unit count** (`N_UNITS`), and **thin** the training spikes to
  reduce support. Use **bootstrap only as a variance diagnostic** (error bars on the
  estimate), never as a way to "add" data. Question: does the cliff move with genuine
  support, or is it fixed by mark dimension regardless of N?
- **Underflow:** instrument the log-likelihood for `-inf`/denormal density; is the
  collapse numerical or statistical?
- **True sparsity:** mean NN mark-distance vs dimension — does test-mark isolation
  grow at the cliff? (the high-D sparsity signature).
- **CI-by-shank (Q3):** confirm factorizing into shanks only recovers down to the
  per-shank dimension, so the cliff is the governing quantity.

### Phase 2 — Realism upgrades, one knob at a time, each gated by a real-data target

Each upgrade is added in isolation, re-running Phases 0–1 diagnostics, and is
calibrated against **real polymer mark summaries** (active-contact count, amplitude
distributions, covariance spectra, autocorrelation/drift) so we push each knob only
as far as real data warrants — not to a harsh strawman.

1. **Non-Gaussian / heavy-tailed marks — from MEArec's physics, not injection**
   *(unlocks Q7; re-tests Q4)*. The non-Gaussianity must *emerge from the
   simulator* (bursting amplitude decrement, shape modulation, collisions), per the
   generator's design rule — **not** a hand-tuned per-spike gain. The catch we have
   already measured: the full sim with `bursting=True`/`shape_mod=True` *already*
   yields Gaussian-adequate clusters (GMM ties KDE), so merely enabling these is not
   enough. Steps, in order:
   - **Diagnose why the current config stays Gaussian** — is the burst-induced skew
     swamped by the noise-dominated (78% near-threshold) regime, or are the default
     burst params too mild (few `bursting_units`, weak `exp_decay`/`shape_stretch`)?
   - **Turn up MEArec's native burst/shape/collision knobs and re-measure**,
     calibrating their strength to **real polymer per-unit amplitude-distribution
     summaries** (skew, CV, tail index) — the realism target, so we match real
     non-Gaussianity rather than overshoot it.
   - **Use a label-free non-Gaussianity diagnostic** (do not test normality on
     GMM-assigned clusters — that splits heavy tails into Gaussian sub-pieces and
     understates the effect). E.g. local-neighborhood tail/curvature statistics, or
     KDE-vs-best-GMM density divergence on held-out marks.
   - **If calibrated MEArec provably cannot reach real-data non-Gaussianity, that
     is the finding** — a documented limit of what the rig can support. We do **not**
     substitute a synthetic/hand-built emission model; Q7 then escalates to a
     real-data check (Phase 3) and is marked sim-unanswerable. MEArec physics only.
   - Predict, once the marks are genuinely non-Gaussian: GMM falls behind KDE on
     otherwise-clean data (parametric misspecification), and the zscore/whiten/PCA
     rescue shrinks. This is the proposed real GMM-vs-KDE discriminator.
   - **RESULT (2026-06-02) — DONE, NEGATIVE; Q7b escalated to real data.** Label-free
     per-true-unit measurement (`measure_mark_gaussianity.py`, using the persisted
     `true_unit`) shows the baseline single-unit (collision-free) marks are already
     ~Gaussian (tetrode 60% / polymer 66% normaltest pass). Driving MEArec bursting
     hard (`MEAREC_BURST=strong`) did **not** help — it went *more* Gaussian (→70%).
     Mechanism: the 100 µV **detection threshold dominates** the mark-distribution
     shape; bursting's amplitude decrement pushes spikes *below* threshold rather
     than adding a detected skew tail, so the threshold truncates the very
     non-Gaussianity bursting creates. The threshold-induced per-unit skew and the
     collision heavy tails that *are* present did not break GMM (GMM≈KDE). Per the
     rule above, MEArec bursting cannot reach the regime → **Q7b is sim-unanswerable
     via bursting and moves to a real-data check** (or drift, item 2, as a distinct
     non-stationary lever). See the dimensionality note's Phase-2.1 entry.
2. **Drift — use MEArec's native drifting recordings** *(Q6)*. **Verified in MEArec
   1.10.0** (not assumed): the recording switch is `recordings["drifting"]=True`,
   with `slow_drift_velocity` / `slow_drift_amplitude` / `slow_drift_waveform`
   (triangular), fast-drift params (`fast_drift_period/max_jump/min_jump`),
   `drift_mode_probe` ∈ {rigid, non-rigid}, `t_start_drift`/`t_end_drift`, and a
   `drift_dicts` arg on `gen_recordings`. Use that, **not** the hand-applied
   multiplicative amplitude ramp from the earlier exploratory probe — that ramp was a
   stand-in and is retired under the MEArec-only rule. Native drift is more faithful:
   it moves the template *footprint* (changing *which* contacts see the unit and the
   cross-channel shape), not just a global gain, so it elongates/curves clusters in
   mark space rather than rescaling them.
   - **Cost gotcha (verified):** drifting recordings require **drifting templates** —
     the *templates* params carry their own `drifting=True` / `drift_steps=31` /
     `max_drift` / `drift_xlim,ylim,zlim`, i.e. each cell is simulated at many soma
     positions along a drift vector. Our generator caches **static** templates, so
     this needs a **separate, costlier drifting-template generation pass** (py3.11
     env); the existing template cache cannot be reused.
   - Sweep drift speed/extent continuously; calibrate to the real-data drift summary
     (autocorrelation / slow amplitude trend). If MEArec's drift cannot reach
     realistic levels, that is a documented rig limit (escalate to real data) — no
     hand-injected drift.
3. **Sparse local-window marks** *(Q5)* — marks from only the contacts near the
   detected peak, matching the spyglass pipeline, so PCA sees realistic
   missing/zeroed contacts.
4. **Continuous hash / overlap / common-gain sweeps** *(Q6)* — vary each smoothly
   rather than at one harsh setting, to find where low-D transforms degrade.

### Phase 3 — Real-data check before any fix

Any fix that looks good in the sim is **provisional** until it is checked against a
real clusterless dataset (characterize its marks on the Phase-2 summary axes;
decode KDE vs the candidate fix). No sim result is shipped as a recommendation on
its own.

## Explicit non-goals / sim limits (do not over-claim)

- **MEArec physics only — no synthetic or hand-injected marks, ever.** Every realism
  knob is a MEArec mechanism (bursting, shape modulation, drift, collisions, noise,
  geometry). If MEArec cannot reach a regime, that is a *finding about the rig*, and
  the question escalates to real data — we do not fabricate the regime.
- Do **not** report a **real-data** GMM-vs-KDE verdict (Q7b) from the current sim —
  its marks are ~Gaussian-friendly (see top), so it cannot show parametric
  misspecification. Q7b needs Phase 2.1 non-Gaussian marks, and if MEArec can't be
  driven there it is sim-unanswerable and goes to real data. *Do* answer Q7a (does a
  correctly-specified GMM still cliff under high-D marks?) — that is a dimensionality
  question the sim supports.
- Do **not** present the transform rescue (Q4) as a real-data estimate until
  re-run on non-Gaussian marks.
- Keep best-over-test RMSE out of any headline number.

## Status / provenance of prior numbers folded in here

The "known so far" column reuses this session's measurements on the gen_recordings
polymer/tetrode marks (best-over-config, single split — hence superseded by the
Phase-0 validation-bandwidth rule). They are directional, not final.
