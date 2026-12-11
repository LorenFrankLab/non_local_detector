# Drift-direction covariance for the probe mixture: stage 0 screen (2026-12-11)

Interim report, stage 0 only. Plan: `.claude/docs/plans/mixture-smoothness-and-drift-covariance/PLAN.md` (study B).

- **Data.** Development pair RS58 `rs58_06_r3` and SFA03 CA1 `sfa03_0904_08_r4_ca1`, fold 0, mixture seed 0. No
  other session was touched.
- **What was run.** Predict-time screen B3 only: a rank-1 term t_k tᵀ_k added to each component covariance of the
  stored B0 fit, with t_k = σ_d·∂μ_k/∂z.
- **Compute.** CPU only, 0 GPU-h.
- **Server folder:** `/cumulus/edeno/lowocc/benchmark/priors/drift_covariance/`.

## Answer

1. **The drift tangent works as intended on harness drift.** Predict time only, at σ_d = 10 µm and a 10 µm `drift`
   stress, it removes 71–86% of the running-identity loss under every judge on both sessions:
   - RS58: 84–86%;
   - SFA03: 71–78%.

   That is well above the stage-1 pass threshold (30%) and target (50%). At 20 µm it removes 49–53% (RS58) and
   33–39% (SFA03). `driftc` gives the same picture. Clean identity is unchanged: every judge's |difference| is
   ≤ 1.0 nats/s, within the seed spread.
2. **It fails the frozen screen on one criterion only, (c) supported content.** By the rule, B is **parked**.
   - RS58, cur_glm judge: B3 − B0 total supported seconds is −1.3 / −1.1 / −2.3 s at σ_d = 2 / 5 / 10 µm. The
     reference seed spread is 0.24 s on about 146 s.
   - SFA03, probe judge, σ_d = 10 µm: −3.3 s against a spread of 2.3 s.
   - All other judge × session cells pass.

   The RS58 reference is degenerate: three refits agree to 0.16%, far tighter than any other judge (2.0–5.6 s).
   Even so, the losses are 1–2% of content.
3. **Recommendation for the user to decide (outside the frozen screen):** run stage 1 with B1 at σ_d = 10 µm
   (fit-time and predict-time term) plus B2 (σ_d chosen on the training data's early-versus-late split).

   If approved, it must be labelled as proceeding past a failed screen, and the §6 content rule still applies
   unchanged. The stage-1 content criterion uses the judging-v2 interval comparison over folds 0/2/4 and 3 seeds,
   not a 3-seed max spread at one fold, so it is the right place to settle whether the 1–2 s is real.
4. **Big caveat, a circularity.** On real data the tangent is built from the stress harness's own drift operator,
   and the screen's drift is that same operator. So the real-data reductions say the term does what it was built
   for; they do not show that it covers real drift.
   - The one independent check is the planted simulation. There the spline tangent matches a physical monopole
     source shift (cosine median 0.9986, min 0.949), and it improves true-unit recovery under physical drift of
     ≥ 10 µm.
   - Real probe drift is not a rigid monopole shift. Track S's real early→late split is the honest test. It is not
     yet available and should be a stage-1 deliverable.

## Construction (RULE §2)

- **Mean clip per component.** c̄_k is the responsibility-weighted mean training clip: 28 samples × C contacts, in
  µV, over the fit's training rows, read from the stored clip cache.
- **Tangent.** ∂μ_k/∂z = vec(c̄_k M′ᵀ)·A·W, where:
  - M′ is the derivative at δ = 0 of the harness's not-a-knot cubic-spline drift operator (`stresslib.drift_matrix`)
    along the shank;
  - A is the fold's pca16 projection;
  - W is the measured-noise ZCA whitener.
- **Covariance update.** The term is added in the noise-standardized eigen coordinates the covariance is stored in,
  and the result re-eigendecomposed.
- **Geometry correction to the RULE.** The RULE describes two-column shanks. Every RS58 and SFA03 stream is
  actually **single-column**: 26 µm pitch, 26–32 contacts. The operator handles both, so nothing changes except the
  description. No tetrodes, so the not-applicable case did not arise.

## Checks (RULE §3)

| check | result |
|---|---|
| Finite difference (±1 µm through the harness) vs analytic M′, interior contacts | max rel. err 2.3e-4 (≤ 1e-2) pass |
| δ = 0 operator = identity | exact everywhere except RS58 stream 4: 1.1e-16 off-diagonal, top-up 1.5e-8 (harness rounding) |
| t scales linearly in σ_d | exact |
| covariance stays positive definite | min eigenvalue ≈ 0.99999999999 (noise-standardized; λ ≥ 1 before) |
| recomputed training marks vs fit marks | max err 1.3e-5 |
| whitener vs zca(Np) | ≤ 5e-14 |
| eigen-storage round trip at σ_d = 0 / > 0 | ≤ 5.6e-10 / ≤ 2.2e-9 pass |
| density normalization on 2-D and 3-D grids | 1 ± 2e-14 pass |
| **σ_d = 0 decode vs stored B0 decode, state probabilities** | **max 3.6e-5. Fails the RULE's 1e-6; passes the harness gate 1e-4.** See deviations |
| planted-drift simulation | B3 recovers the true unit better at δ ≥ 10 µm with a small cost at δ = 0 (table below) |
| decodes finite, posteriors normalized | yes |

**Planted-drift simulation.** This check is independent of the harness drift operator.

- Synthetic two-column shank: 26 µm pitch, 32 contacts.
- 10 monopole sources at 15–45 µm from the shank, 80–250 µV.
- Space-time correlated noise, 12 µV SD.
- 12 whitened PCA features, and a Gaussian model per unit.
- Drift is a **physical source shift** recomputed from the monopole footprint, not the spline operator.
- The tangent is built as on real data, from the spline operator.
- Score: mean log responsibility of the true unit on held-out spikes.

| σ_d | δ = 0 | δ = 10 µm | δ = 20 µm |
|---|---|---|---|
| 0 (B0) | −0.043 | −0.133 | −0.835 |
| 10 µm (B3) | −0.064 | −0.095 | −0.442 |

- Accuracy at δ = 20 µm goes from 0.809 to 0.851.
- The analytic tangent against a true 1 µm physical shift has cosine median 0.9986 (min 0.949) and norm ratio 0.989.

## Physics and separation

- **Tangent length.** Median of per-stream medians, in noise-Mahalanobis units per µm of source movement:
  - RS58 0.145 (per stream 0.078–0.26);
  - SFA03 0.196 (0.05–0.33).

  So 10 µm moves a typical component mean about 1.5–2 noise SD along its tangent.
- **Separation.** Share of B0 training spikes whose most responsible component / best competitor changes under B3:

  | σ_d | RS58 | SFA03 |
  |---|---|---|
  | 2 µm | 1.2% / 2.9% | – |
  | 10 µm | 6.0% / 15.5% | 7.8% / 20.0% |

  At 10 µm the term blurs a fifth of competitor relations. This is the cost side, and it shows up as the small
  content changes below, not as a clean identity cost.

## Screen scores (fold 0, both split directions, B3 vs B0 on the same fit and rows)

**Drift loss** is stressed − clean of the same fit, in nats/s. Judges in order: probe_l10, kde6, cur_glm, cur_kde.

| session | stress | score | B0 loss | B3 σ_d = 10 loss | reduction |
|---|---|---|---|---|---|
| RS58 | drift 10 µm | ID_run | −46.0, −69.4, −79.8, −66.6 | −6.8, −10.8, −11.9, −9.1 | 0.85, 0.84, 0.85, 0.86 |
| RS58 | drift 10 µm | RA_all | −33.5, −47.1, −72.8, −55.7 | −5.3, −8.9, −11.7, −9.4 | 0.84, 0.81, 0.84, 0.83 |
| RS58 | drift 10 µm | ID_still | −21.1, −36.5, −44.3, −37.8 | −3.3, −8.5, −9.4, −9.0 | 0.84, 0.77, 0.79, 0.76 |
| RS58 | drift 20 µm | ID_run | −317, −440, −481, −482 | −153, −208, −244, −228 | 0.52, 0.53, 0.49, 0.53 |
| RS58 | driftc 10 µm | ID_run | −44.7, −66.5, −76.1, −62.8 | −5.7, −9.7, −9.4, −6.8 | 0.87, 0.85, 0.88, 0.89 |
| SFA03 | drift 10 µm | ID_run | −75.3, −103.1, −106.3, −109.7 | −21.5, −23.1, −28.2, −27.9 | 0.71, 0.78, 0.73, 0.75 |
| SFA03 | drift 10 µm | RA_all | −50.8, −71.5, −74.5, −88.3 | −11.1, −14.7, −17.5, −20.1 | 0.78, 0.79, 0.77, 0.77 |
| SFA03 | drift 10 µm | ID_still | −37.6, −52.8, −49.0, −66.1 | −7.4, −10.3, −11.4, −14.0 | 0.80, 0.80, 0.77, 0.79 |
| SFA03 | drift 20 µm | ID_run | −108, −127, −152, −128 | −72, −85, −92, −79 | 0.33, 0.33, 0.39, 0.39 |
| SFA03 | driftc 10 µm | ID_run | −62.9, −96.3, −93.7, −99.0 | −15.1, −24.8, −23.8, −25.1 | 0.76, 0.74, 0.75, 0.75 |

ID_run reduction at drift 10 µm, by σ_d:

| σ_d | RS58 | SFA03 |
|---|---|---|
| 2 µm | 0.48, 0.42, 0.49, 0.51 | 0.27, 0.31, 0.28, 0.27 |
| 5 µm | 0.78, 0.75, 0.79, 0.80 | 0.57, 0.61, 0.58, 0.56 |
| 10 µm | 0.85, 0.84, 0.85, 0.86 | 0.71, 0.78, 0.73, 0.75 |

**Clean cost** (B3 clean − B0 clean): |estimate| ≤ 1.0 nats/s for every score, judge, session and σ_d, and within
SS everywhere.

**Content.** B3 − B0 total supported seconds, with the K=64 seed spread in parentheses. Fails are in bold.

| session | σ_d | probe_l10 | kde6 | cur_glm | cur_kde |
|---|---|---|---|---|---|
| RS58 | 2 | −0.01 (2.01) | +1.37 (5.64) | **−1.34 (0.24)** | −1.20 (3.51) |
| RS58 | 5 | −0.23 | +0.91 | **−1.06** | −2.00 |
| RS58 | 10 | +0.38 | +0.32 | **−2.29** | −2.49 |
| SFA03 | 2 | +1.22 (2.32) | +1.53 (1.99) | +0.48 (3.89) | +1.06 (1.97) |
| SFA03 | 5 | +0.80 | −0.95 | +0.73 | −0.42 |
| SFA03 | 10 | **−3.28** | −1.86 | −0.67 | −1.35 |

- **RS58, cur_glm.** B0 has 145.83 s; seeds 1/2 have 145.67 / 145.91 s; B3 σ_d = 10 has 143.54 s. The loss is in
  near content: near-running −0.85 s, near-immobile −1.27 s.
- **SFA03, probe, σ_d = 10.** B3 has 107.25 s against seeds 108.21–110.53 s.
- **Events.** RS58 B3 has 937–947 events, against 953 for B0 and 939 / 940 for seeds 1/2. SFA03 B3 has 890–908,
  against 892 for B0 and 870–912 for the seeds.

| screen criterion (RULE §5) | σ_d = 2 | σ_d = 5 | σ_d = 10 |
|---|---|---|---|
| (a) drift 10 µm ID_run reduction ≥ 15% every judge on ≥ 1 session, > 0 on the other | pass | pass | pass |
| (b) clean ID_run ≥ −SS every judge, both sessions | pass | pass | pass |
| (c) total supported s ≥ −seed spread every judge, both sessions | fail (RS58 cur_glm) | fail (RS58 cur_glm) | fail (RS58 cur_glm, SFA03 probe) |

## Deviations from the plan and the frozen rule

- **σ_d = 0 decode check, 3.6e-5 against the RULE's 1e-6.**
  - Cause: the stored B0 eigenbasis is orthonormal only to about 3.5e-6, because it was computed in float32 on GPU.
    Re-eigendecomposing it, as every B3 arm does, moves the density by up to 0.03 nats per spike (SFA03 0.021).
  - The check was therefore split into two parts:
    - eigen storage at σ_d = 0 matches to 5.6e-10, a pass;
    - the decode-level σ_d = 0 vs B0 state difference is 3.6e-5, within the harness gate of 1e-4. The score
      differences are ≤ 2e-4 nats/s, against effects of 7–100 nats/s.
  - B0 (the stored fit, unmodified) stays the reference for all reported differences.
  - This is reported here as a failed RULE check, not silently relaxed.
- **Missing seed decodes.** Track S's seed 1/2 `driftc` decodes for alt_AB are missing. Seed spreads for `driftc`
  are therefore not reported; `driftc` is reported beside `drift` only, as the RULE says.
- **Geometry.** Described as two-column in the RULE; all streams are single-column (see Construction).

## Stage-1 proposal (needs the user's decision; the frozen screen parks B)

Arms, if approved:

- **B1:** σ_d = 10 µm, the term in both fit and predict. This is the largest mean reduction, and the RULE's choice
  rule would pick it among survivors.
- **B2:** σ_d chosen within training data by the early-versus-late inner split.
- In both, the B3 predict-only number at each fold is reported beside B1, to separate the fit-time effect.

Re-estimated cost:

- **Fits.** The rank-1 term adds a re-eigendecomposition per M-step, so each fit is assumed to cost about the
  measured K=64 refit: RS58 about 720 s, SFA03 1,225 s GPU-claimed (stage-0 parity refit).
  - Folds 0/2/4 × 3 seeds × 2 sessions = 18 fits, all new (fit-time term).
  - **B1:** 9 × 720 + 9 × 1,225 s ≈ **4.9 GPU-h**.
  - **B2:** one inner fit per fold × seed on the early part of training, about 0.7 of the length, ≈ 3.4 GPU-h. The
    σ_d grid {2, 5, 10} is scored at predict time on the late part, on CPU. Then up to 18 final fits, ≈ 4.9 GPU-h,
    of which 0 if B2 picks 10 µm everywhere, since those reuse B1.
  - **Total ≈ 8.3–13.2 GPU-h**, inside the stage-1 budget of ≤ 20 GPU-h.
- **CPU decodes.** About 200 s (RS58) and 230–250 s (SFA03) per condition on 2 cores. Per fit that is 14 conditions:
  clean + 6 stresses × 2 split directions.
  - Arms: 18 fits ≈ 250 decodes.
  - Baseline stress decodes at folds 2/4, which Track S has only at fold 0: 12 fits ≈ 170 decodes.
  - About 420 decodes ≈ 25–30 h of 2-core time, spread over idle breeze cores.
- **Real drift.** Add Track S's real early→late split once it exists. It is the only evaluation not built from the
  same operator as the tangent.

If the user declines, B stays parked with the numbers above. The tangent code (`scripts/btan.py`) and the stored
tangents are kept for a later run.

## Files (breeze, `/cumulus/edeno/lowocc/benchmark/priors/drift_covariance/`)

- `RULE.md`, `RULE.sha256`: frozen 12:46:57 PST, sha cf1aa5ca….
- `scripts/btan.py`:
  - tangent construction, checks, separation;
  - writes `runs/<session>/b3_sd{0,2,5,10}_f0.{json,pkl}` and `out/<session>_tangent.{json,npz}`;
  - `simcheck` mode writes `out/simcheck.json`.
- `scripts/bcheck_eig.py` → `out/<session>_eigcheck.json`.
- `scripts/sd0cmp.py` → `out/sd0_vs_b0.json`.
- `scripts/bscore.py` → `out/bscore_stage0.json`: losses, reductions, clean cost, content, screen.
- `scripts/run_slot.sh`, `scripts/run1.sh`: CPU decode runners (`learned/stress/sdec.py --model stem:`).
- `out/dec/`: B3 decodes. B0 and seed decodes are read from `learned/stress/out`.
