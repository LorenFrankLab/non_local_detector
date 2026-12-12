# Cross-session covariance prior for the probe mixture

**Status:** Not started. Written 2026-12-12 at the user's request (documents only). Launching any stage needs the user's go-ahead, because every stage spends GPU-h. Stage budgets beyond stage 0 are proposals, not approvals.

**Goal:** find out whether a prior over each mark component's covariance, learned from other animals' recordings, makes the probe mixture better where a session's own data are thin, without costing anything where data are plentiful. The result is a report that says what the prior changes in the mark structure, which components and spikes it helps, and whether the effect holds on animals it never saw.

**Shape:** one study, three stages, each gated. A single file, because nothing here ships in the package until the study passes.

## How to work with this plan

- The goal, the fixed decisions and the pass rules are binding. The suggested approach is a starting point: deviate when the data say so, and record what you changed and why in the decision log at the end.
- Thresholds are marked **hard** (gating; a miss is a fail, never loosened after the freeze) or **target** (reported; a miss is reported, not a fail).
- Line numbers drift. Every `file:line` below was read on 2026-12-12; re-locate by symbol name if a line has moved.
- Stop and ask at each stage boundary, when a stop rule fires, when a budget would be exceeded, and before any package default or tolerance change.
- Code that appears in this plan is an **interface sketch**, not a verified reference implementation.

## Why this study, and why this prior first

What the evidence says (cite these; don't restate them in the report):

1. **The mixture beats the KDE by pooling, most where marks are sparse.** The identity term carries 84–105% of the gap. The per-spike gain is largest at few effective neighbours and low-occupancy positions, on all seven sessions checked. Shrinkage toward the KDE never helps. (`.claude/docs/clusterless-benchmark-reports/2026-12-10_mixture-vs-kde.md`, `2026-12-10_mixture-vs-kde-stage3.md`, `2026-12-11_rs58-gap-decomposition.md` sections b2 and c, predictions P4 and P6.)
2. **The per-spike gap shrinks with training data per position.** Spearman ρ = −0.79 over 7 sessions, found post hoc (gap decomposition, "Generalization"). Little training data hurts the mixture: training on 10% costs RS58 −44 / −9 nats/s and SFA03 −17 / −8 (probe judge / 6 cm KDE judge, ID_run), and the KDE degrades more (`2026-12-11_stress-tests-baselines.md`, "Refit stresses"). So sparse data is where borrowing strength should pay. It is also the case that matters for short or new recordings.
3. **A within-session covariance prior was tried and was null on full data** (`2026-12-03_footprint.md`). Shrinking each full covariance toward a footprint-structured target (directions from the component's own mean, magnitudes from its own sample covariance; τ = 30–100 pseudo-spikes) gave +0.08 nats/spike of mark density on 8/8 shanks. The decoding change was ±0.5 nats/s, post hoc, on amplitude marks, scored against the model's own flat. The gain came almost entirely from small components (88–210 training spikes), and shanks with ≥ 80k training spikes gained only +0.002–0.01. Its "next decisive test" was data-starved settings with the prior inside the joint EM. That test is this study, with one change: the prior's magnitudes are learned across animals rather than taken from the component itself, which is exactly what a component with few spikes cannot supply.
4. **The physics of within-unit variation is known and is layout-independent in physical units.** A unit's mean clip is close to one footprint times one waveform (rank 1 carries 0.91 of the energy on probes, 0.98 on tetrodes). Beyond noise, a unit varies by gain along its template (CV 0.21–0.23), sub-sample alignment jitter (14–18 µs SD) and depth jitter, plus overlap with other spikes: 1.37–1.40× the noise energy for isolated spikes and 2.4–2.7× with another detection in the clip (`clusterless-model-findings.md`, the bullet "Mark structure with sorted units as labels"; `2026-12-03_footprint.md` step 1). The noise floor is right: for components with ≥ 3000 spikes the smallest unfloored eigenvalue is 0.94–0.95× the sampling edge.
5. **Learned marks lost; this study keeps the marks.** SimCLR, measured-noise SimCLR, C3PO and the pretrained geometry-aware encoder all lost to session-fitted pca16 (`2026-12-08_contrastive-marks-results-draft.md`, `2026-12-08_c3po-marks-results-draft.md`, `2026-12-09_c3po-pipeline.md`, `2026-12-11_pretrained-mark-encoder.md`). The encoder won on its own objective and lost on decoding, so objective-level gains are not evidence here. The marks stay whitened pca16 with measured noise, and only the per-component covariance estimate borrows across sessions.

**Why the covariance prior first, not the other candidates:**

- *Rate-map smoothness or sparsity priors.* The density-adaptive smoothness screen found that the training data do not ask for shorter length scales, and that ℓ = 15 cm is only slightly better than 10 cm in inner CV (`2026-12-11_mixture-smoothness-stage0.md`). The package already pools ℓ over components by REML within a session. A cross-session ℓ adds little that REML does not already estimate.
- *Footprint priors on component means.* Measured at noise level (+0.015 nats/spike, `2026-12-03_footprint.md` step 2). A mean has 16 parameters and a full covariance 136, so the covariance is the data-hungry part.
- *Component count or weight priors.* Joint-GMM K selection failed earlier (findings doc; memory note on the mark GLM). K = 128 beats K = 64 by +2 to +3 (findings doc), so more capacity helps. A covariance prior could make larger K safe later, but that is a follow-up, not the first question.

**Primary hypothesis (H1).** A cross-session empirical-Bayes prior on each component's covariance beyond noise, learned leave-animal-out from data-rich components of other recordings, raises held-out identity information when a session's own training data are thin, and costs nothing beyond seed spread on full-data fits. The test condition is the 10% little-data refit.

**Not the hypothesis, and why.** The mixture's immobility deficit against the KDE is not the target:
- It holds only on the ~32-channel shank sessions (RS58, SFA03, SC104, RS45). On IM-1994 the mixture is better during immobility (+545), and IM-1871 and j16 are undecided (gap decomposition, section c).
- It is measured at the tracked position, which is a poor guide to the judged gap. Tuning closed 60% of the tracked-position gap but only 15–20% of the judged gap (b3, d4).

Report immobile identity, but don't gate on it.

## Fixed decisions and constraints (with reasons)

**Marks and model.**
- **Marks stay whitened pca16 at 60 µV with measured noise (ZCA).** Every learned replacement lost (point 5 above). The prior acts only on Σ_k.
- **Baseline B is current main:** K = 64, full covariance (`covariance_rank=None`), ℓ = 10 cm, the evaluate2 / Track S `sfit.py` settings. Reuse stored fits only after a parity gate: refit one stored seed-0 fit on the study's package snapshot and match all judged scores within 0.01 nats/s, as Track E did. *Reason:* package speed-ups since the stored fits must not masquerade as prior effects.
- **The prior is built in clip space, in physical units.** pca16 is a fold-, stream- and session-specific linear map of the clips, so a prior stated in pca16 coordinates cannot transfer. State it on the 28-sample × C-contact clip (µV, contact positions in µm, time in µs) and push it through each stream's own linear map (fold PCA plus measured-noise whitener) into mark space. *Reason:* the physical parameters (gain CV, jitter in µs, depth jitter in µm) mean the same thing on a 26 µm polymer shank, a 40 µm shank, a Berke stream, a tetrode and a 19,973 Hz recording (SC137). Any isotropic inflation must be noise-shaped (proportional to the measured noise covariance), never an arbitrary isotropic width, per the physical-units rule.
- **The prior's hyperparameters come from other animals only, and are frozen per evaluated session.** The evaluated session gets no session-specific tuning of the prior strength. *Reason:* that is the hypothesis. A within-session-tuned strength was already the 12-03 test.
- **Leave-animal-out, not only leave-session-out.** Lily 03_r2 / 07_r4 and Toby 0316 / 0319 are the same animals, so a session's sibling epochs are excluded with it. *Reason:* future recordings are new animals, and sibling epochs share units.
- **Never merge or drop spikes. No hybrid with spike sorting** (sorted-unit numbers in the evidence are descriptive only; no sorted labels enter the prior or the fit). **Covariates are deferred.**

**Sessions** (cache folders under `/cumulus/edeno/lowocc/benchmark/data/`):

| role | sessions | use |
|---|---|---|
| development (evaluated) | RS58 `rs58_06_r3`, SFA03 `sfa03_0904_08_r4_ca1` | stage 0 and stage 1 |
| prior-learning pool at development time | the other development session, CH105 `ch105_0702_01_r1` (tetrodes, dropped from the cross-animal grid by the user, so free), Lily `lily_1219_03_r2_hpc` + `lily_1219_07_r4_hpc` (one animal) | marks only, no decoding |
| working confirmation (evaluated in stage 2 only) | probes: IM-1947 `im1947_0404_00_r1` (Berke 252-ch streams), SC137 `sc137_0218_02_r1_hpc` sort groups 8–14, Caius `caius_0623_02_r1_ca1` sort groups 0–3, RS64 `rs64_0703_01_r1_ca1`, Jacob `jacob_0618_02_r1`; tetrodes: BraveLu `bravelu_0505_01_r1_hf`, RN2 `rn2_1108_01_r1` | never read during stages 0–1 |
| cortex (separate, never pooled with hippocampus in scoring) | James `james_0914_02_r1_pfc` (evaluated, stage 2); SFA03 PFC, Lily ctx (2 epochs) as a cortex-only pool | generalization check |
| **off-limits** for any fit, decode, diagnostic or pool | learned-study confirmation: `sc104_0628_02_r1_ca1`, `im1871_0804_00_r1`, `rs45_06_r3`, `im1994_1103_00_r1`, `j16_0710_02_r1`, `toby_0319_07_r4_*`; final-check reserve: Toby 0319, IM-1478 `im1478_0725_00_r1`, SC101 `sc101_0707_08_r4_ca1` (all sort groups here), CH89 `ch89_0722_01_r1` | refuse in code |

- Confirmation sessions stay out of the development pool. *Reason:* the prior's form and strength are designed in stages 0–1, and a confirmation animal that shaped that design is not a clean confirmation. At stage 2, each confirmation session's prior is relearned from every allowed session except its own animal; by then the design is frozen.
- Toby 0316 (`toby_0316_03_r2_hpc`) is excluded from every pool by default. *Reason:* it is the same animal as the reserve Toby 0319, so using it would make the final check not leave-animal-out. This is open decision 1.
- Build a hard refusal into the study code for the off-limits list. `stresslib.check_session` refuses only the six learned-study confirmation sessions, not the reserve.

**Scores** (the adopted protocol; `/cumulus/edeno/lowocc/benchmark/priors/judging_v2/RULE.md`, `2026-12-10_judging-v2.md`, memory note "clusterless deciding scores"):
- Four judges in two families: probe mixture `probe_l10` and curated GLM (M); 6 cm KDE `kde6` and curated KDE (K). Curated judges exist only on RS58 and SFA03. A difference counts only if both families agree.
- Scores: identity while running (ID_run) and immobile (ID_still); rate-adjusted all / running / immobile (RA_*).
- Splits: shank split alt_AB / alt_BA. Folds 0/2/4, ≥ 3 mixture seeds, 10 s block bootstrap plus seed term, sign-agreement labels.
- Content: supported non-local seconds split near/remote and running/still, against seed-refit churn. Fewer non-local seconds is not a score, but losing *supported* content beyond churn is a fail.
- Held-out information ranks above calibration at the tracked position.
- Stress scoring uses the Track S harness unchanged (`/cumulus/edeno/lowocc/benchmark/learned/stress/INTERFACE.md`): `sdec.py --model stem:` for decodes, `sscore.py` for paired scores, `sfit.py --train little:0.1` for the little-data refit (it calls `stresslib.contiguous_training`, a contiguous block of training rows next to the held fold; INTERFACE.md's `training_mask` name is not in the code), and `sfit.py` for every refit recipe. Judges are fitted on clean data (judge independence).

**Compute** (`/cumulus/edeno/lowocc/benchmark/learned/STUDY.md`, section "Compute"; it binds this study):
- Claim GPUs through `eval/gpulock_breeze` and `eval/gpulock_zephyr`. Respect `eval/MAX_GPUS` (10, both hosts together) and `eval/PAUSE`. A GPU is claimable only if other users' processes on it are idle (0% in two samples, under 2 GB total).
- Zephyr is allowed after a timed smoke step, unless it runs more than 2× slower than breeze.
- Log every GPU step in `learned/GPU_LEDGER.tsv` with track **P**.
- CPU work runs at `nice -n 19 ionice -c3`, pinned to cores checked idle.
- Long runs are self-driving, idempotent tmux runners with `.done` markers (`tmux -t =NAME`). Write a new script file rather than editing a running one. No `pkill -f`, and no `|` in pgrep patterns.
- Write only under `/cumulus/edeno/lowocc/benchmark/learned/xs_priors/`; data folders are read-only.
- Record each approved stage budget as a dated, append-only amendment to `learned/STUDY.md` before the first GPU step of that stage.

**Package.**
- Prototype against a frozen snapshot of origin/main (67d0cf44 on 2026-12-12; its source is identical to 3a5bf42f). Keep the change as a study-only patch (`pkgP.diff`), as the smoothness study did with `pkgA.diff`.
- Don't change the package until a pass. A package PR then goes on a feature branch, with the prior **off by default**. Turning it on by default, or changing any tolerance, needs the user's approval.
- Anything that ships (src, tests, CHANGELOG) names no animal, session or server.

## Context to read (line numbers drift)

Package, origin/main 67d0cf44, `src/non_local_detector/likelihoods/clusterless_probe_mixture.py`:
- Module docstring (lines 1–42): λ_e(x, m) = Σ_k λ_ek(x) N(m; μ_ek, Σ_ek) + β q_e(m), with Σ_ek = Ψ_e + U_ek U_ekᵀ on support S_k. With pca16 and no `contact_positions`, every component spans all 16 dimensions and Ψ is the identity after ZCA.
- `ProbeMarkMixture` (line 298): covariance stored as `(I − Q Qᵀ) + Q diag(λ) Qᵀ` in noise-standardized coordinates.
- `_full_moments_device` (line 1919): computes each component's weighted covariance and returns its `eigh` (line 1995). A prior must act on the covariance before this eigendecomposition, or the moments must return the covariance.
- `_mark_m_step_from_moments` (line 2052): floors eigenvalues at `variance_floor` (line 2077). `_mark_m_step_full_device` (line 1999) is the device path. `_mark_m_step` (line 2099) is the host float64 path. Both paths need the prior.
- `_EMRun._variance_floor` (line 3357): the floor is 1 in whitened units. The device/host M-step dispatch is at lines ~3395–3420.
- `fit_clusterless_probe_mixture_encoding_model` (line 3733); `mark_weight_concentration` (line 3748) is the only existing prior hook on mixture weights. Inner validation picks one EM iteration count pooled over electrodes (lines 4127–4200).
- `src/non_local_detector/likelihoods/rate_map_prior.py`: not changed by this plan. `select_log_rate_prior` (line 945) is the pooled REML this plan leaves alone.

Server (breeze, read-only for reference):
- `/cumulus/edeno/lowocc/benchmark/priors/footprint/src/fplib.py` and `2026-12-03_footprint.md`: the generalized-decay footprint fit and the within-session shrinkage rule Σ_k = clamp≥1((τT_k + n_k S_k)/(τ + n_k)). Reuse the fit code.
- `/cumulus/edeno/lowocc/benchmark/priors/drift_covariance/scripts/btan.py`: builds the responsibility-weighted mean clip c̄_k and the depth derivative through `stresslib.drift_matrix` (stresslib.py:274) and the fold's PCA + whitener. This is the clip-to-mark push-forward this plan needs.
- `/cumulus/edeno/lowocc/benchmark/learned/stress/lib/stresslib.py`: `pca_transform` (line 143), `contiguous_training` (line 493), `Span` (line 528). Also `sfit.py`, `sdec.py`, `sscore.py`.
- `/cumulus/edeno/lowocc/benchmark/priors/mixture_smoothness/`: pattern for RULE.md with addenda, parity refit, `pkgA.diff`, screen tables.
- `learned/encoder/out/inventory.json`: per-stream contact counts, pitch and spike counts for every cached session.

## Suggested approach

### The prior (interface sketch)

For component k of stream e, with responsibility-weighted mean clip c̄_k (28 × C, µV) and the stream's linear clip-to-whitened-mark map J_e (fold PCA then ZCA, without centring):

```text
d_gain  = J_e vec(c̄_k)                       # unit gain change
d_time  = J_e vec(∂c̄_k/∂t) · 1 µs            # sub-sample shift, from the clip's time derivative at the stream's sample rate
d_depth = J_e vec(c̄_k M′ᵀ) · 1 µm            # source shift along the shank (probes only; M′ from stresslib.drift_matrix at δ=0)

Σ0_k = (1 + κ) I + σ_g² d_gain d_gainᵀ + σ_t(a_k)² d_time d_timeᵀ + σ_z² d_depth d_depthᵀ
Σ_k  = floor_at_I( (n_k S_k + ν Σ0_k) / (n_k + ν) )   # MAP-style update inside every M-step
```

- θ = (σ_g unitless, σ_t in µs, possibly dependent on the peak amplitude a_k through at most one extra parameter, σ_z in µm, κ in noise units, ν in pseudo-spikes) is shared across sessions. n_k is the component's soft count.
- Tetrodes drop the depth term. Two-column probes would add a lateral term. The drift study found every RS58 and SFA03 stream single-column. Check Lily's and each confirmation session's geometry (`resolved.json`) before freezing, and add the lateral term only if a pool layout needs it.
- The executor may choose a different conjugate form, such as an inverse-Wishart with type-II ML, if it keeps the same contract: magnitudes learned across animals, directions from each component's own mean clip, and full-rank posterior covariance floored at the measured noise.

### Learning θ

- In the pool, fit a position-free K = 64 full-covariance Gaussian mixture per stream on the fold's training spikes, floored at measured noise, as `gmm64` was in the contact-flag study. Fit on the GPU or the CPU.
- Take its data-rich components (soft count ≥ 2000, say).
- Choose θ to maximize the held-out per-spike log density of those components' spikes when each component's covariance is re-estimated from a random subsample of n ∈ {20, 50, 100, 300} of its training spikes. Always fit on one set of animals and score on another.
- This is empirical Bayes by cross-animal predictive validation. It tests directly what the prior is for: estimating a unit's covariance from few spikes.
- On the development pair, check that the stored probe-mixture components follow the same Σ | c̄ relation as the gmm64 components (excess-covariance fraction explained within ±0.05). If not, learn θ from probe-mixture fits instead and record why.

### In the EM

- Recompute c̄_k (and the directions) from the E-step responsibilities, every M-step or every few M-steps. It is one extra weighted moment of the clips per component. Measure its cost on the smoke fit.
- An approximation from μ_k alone (pseudo-inverse of the PCA) is allowed only if it reproduces the clip-based directions to cosine ≥ 0.98 on the development pair.

### Reported control (no verdict): Pn

The same ν with Σ0_k = (1 + κ) I, which keeps the noise shape but drops the physical directions. Pn answers whether any gain comes from the physics or from plain regularization (the 12-03 study used the same kind of control).

## Stages, budgets and gates

Measured costs to plan with (Track S ledger rows and reports, 2026-12-11):
- One K = 64 full-data pca16 fit takes 720–1,225 s GPU on a loaded host (smoothness parity refit).
- A 10% little-data refit takes 353–902 s and a 25% refit 429–629 s. Fixed costs dominate, so little data is not proportionally cheaper.
- A new session's thr100 judge fits take about 0.4 GPU-h.
- Re-measure all of these in the smoke step and re-estimate the stage budget before asking for it.

| stage | content | GPU-h (proposed) |
|---|---|---|
| 0 | parity gate; pool gmm64 fits; CPU subsample test (mechanism); in-EM screen: P at 10% and at full data, fold 0, seed 0, both dev sessions | ≤ 5 (the only stage this plan treats as fundable without a new approval, and only after the user says go) |
| 1 | development, full protocol: P vs B at 10% and full data, folds 0/2/4 × 3 seeds; 25% (fold 0, 3 seeds) and Pn (10%, fold 0, 3 seeds) reported | ≤ 15 |
| 2 | confirmation addendum frozen, then: judges for IM-1947, SC137, Caius, James PFC; P vs B at 10% (folds 0/2 × 3 seeds) and full data (fold 0 × 3 seeds) on the 7 hippocampal confirmation sessions; James PFC at 10% with the hippocampal prior and with a cortex-pool prior | ≤ 27 |

**Stage 0 gates (hard; frozen in RULE.md before the first P fit).**
1. **Parity.** The snapshot refit reproduces the stored seed-0 fit within 0.01 nats/s under every judge. The P patch with ν = 0 is bitwise identical to the snapshot on a 3-iteration RS58 fit.
2. **Mechanism (CPU subsample test, scored on animals not used to fit θ).** At n = 50 the prior must improve the held-out per-spike log density over both of these:
   - the floored sample covariance (no prior): median ≥ +0.05 nats/spike, and better on ≥ 70% of components;
   - the 12-03 within-component footprint target, with its τ chosen on the pool the same way as θ: median > 0.
   If either fails, **stop**: the cross-animal part adds nothing a component cannot estimate for itself.
3. **Screen (in-EM, fold 0, seed 0).**
   - (a) At 10%, P − B ID_run > 0 under both judge families on at least one dev session, and not below −(seed spread) under any judge on the other.
   - (b) At full data, P − B ID_run ≥ −(seed spread) under every judge on both sessions.
   - (c) Total supported seconds at both 10% and full data ≥ −(seed spread) under every judge.
   - Seed spreads are the stored K = 64 spreads (full data) and the Track S fold-0 3-seed spreads (10%).
   - A fail parks the study (not rejected) and stage 1 is not proposed.

Also report the decomposition of the 10% loss into rate-map and mark parts. Use the frozen-mark refit: the full-data fit's mark components with rate maps refitted on the 10% mask; the smoothness study's `cv_rate_prior.py` does this. It is not a gate, but if the mark part is under a quarter of the loss on both sessions, say so prominently: it bounds what any mark-side prior can recover.

**Stage 1 pass rule (hard; same RULE.md).** All of the following, on both development sessions:
- **D1.** At 10%, P − B ID_run is labelled "+" under both judge families (probe_l10 and kde6), and not "−" under the curated judges. This rule is strict on purpose: the 6 cm judge sees only −8 to −9 nats/s of little-data loss, so a gain must be large to show there. STUDY.md counts a difference only when both families agree.
- **D2.** At 10%, P − B RA_all is not "−" under any judge.
- **D3.** At full data, P − B ID_run and RA_all are not worse than −(seed spread) under any judge.
- **D4.** Supported non-local content is not FEWER beyond seed-refit churn under any judge, near/remote × running/still, at 10% and at full data.

**Targets (reported).**
- P recovers ≥ 25% of B's 10%-to-full ID_run loss under the probe judge on both sessions.
- The 25% arm moves in the same direction.
- The gain concentrates in components with low soft counts and in spikes with few effective KDE neighbours (reuse `priors/gap_decomp/scripts/encbreak.py` cuts).

**Stop rule:** if stage 1 fails, stop. Report, park the study, and propose nothing for stage 2.

**Stage 2 (confirmation).** Write a confirmation addendum to RULE.md (sha256, timestamp) before reading any confirmation-session data. It names the frozen θ-learning procedure, the one arm, and the rule. Rule (hard):
- **C1.** At 10%, P − B ID_run is "+" under both families on ≥ 4 of the 7 hippocampal confirmation sessions, and "−" under both families on none.
- **C2.** At full data, D3 holds on every session.
- **C3.** D4 holds on every session.
- Report by array class: 26 µm shanks, 40 µm shanks, Berke streams, tetrodes.
- Cortex (James PFC) gets its own verdict under C1–C3 and is never counted with hippocampus.
- Also report θ refitted on the cortex-only pool next to the hippocampal θ, with intervals: does the physics agree across regions?

**Stress (reported).** If stage 1 passes, run the Track S test-time stresses on P's full-data fits as well (`drift`/`driftc` at 10 µm, `dead_noise:1`, `dead_marg:1`). These are CPU decodes. *Reason:* the 12-11 baselines show the mixture's sharper evidence makes it fragile under an unrecognised dead contact and drift. A prior that widens small components may change that in either direction, and the user judges models under stress.

## Validation inside the study

| check | asserts |
|---|---|
| parity | snapshot refit = stored seed-0 fit within 0.01 nats/s under all judges; P patch with ν = 0 bitwise equal to the snapshot |
| directions | d_gain from clips equals the feature-space gain direction (μ_k plus the PCA centring offset) to 1e-6 relative; d_depth matches a ±1 µm finite difference through `stresslib.drift_matrix` (relative error ≤ 1e-2, as the drift study checked); d_time matches a ±1 sample shift by spline interpolation to 1e-2 |
| MAP update | n_k → ∞ returns the floored sample covariance; n_k = 0 returns Σ0_k; Σ_k positive definite with every eigenvalue ≥ 1; density integrates to 1 on a 2-D/3-D simulated case (as the drift study checked) |
| simulated | units with known gain/jitter/depth variation (the drift study's planted-monopole simulator, `btan.py simcheck`): θ is recovered within 20%; at n = 30 spikes per unit the prior improves true-unit recovery; at n = 3000 it changes nothing measurable |
| leakage | an assertion in the θ-learning code that no stream of the evaluated animal (or any off-limits session) is in the pool, logged per run |
| decodes | finite, posteriors normalized; event counts and supported content reported next to every score |

## Deliberately not in this plan

- **An amortized network predicting Σ0_k from the template and geometry.** Revisit only if P passes and the stage-0 subsample test shows a large, predictable part of the excess covariance that the four physical directions leave unexplained on held-out animals (on amplitude marks, the 12-03 study found the physical directions capture 0.48–0.64 of the excess covariance, against 0.73–0.75 for the top three eigenvectors).
- **K = 128 with the prior.** It is the natural follow-up if P passes, because a covariance prior makes thin components safe.
- **Rate-map priors across sessions.** See "Why the covariance prior first".
- **Seed ensembles, theta/speed covariates** (deferred by the user), **the KDE** (this plan changes only the mixture).
- **Changing package defaults.** That is a separate approval after a pass.

## Open decisions for the user

1. **Toby 0316 in the pool?** Default: excluded, so the reserve Toby 0319 stays a leave-animal-out final check. Including it adds a 26 µm probe animal to a small development pool.
2. **The stage 1 and stage 2 budgets** (≤ 15 and ≤ 27 GPU-h) are proposals. Stage 2 can shrink to the 4 sessions whose judges and seed-0 fits already exist (Jacob, RS64, BraveLu, RN2). That saves about 6 GPU-h but drops the Berke and SC137 layouts.

## Decision log

- 2026-12-12: the plan was written. Primary prior: cross-animal covariance prior. Primary condition: 10% little data. Leave-animal-out. Toby 0316 excluded by default. Confirmation sessions are kept out of the development pool. The immobility deficit is reported, not gated. Track letter P.
