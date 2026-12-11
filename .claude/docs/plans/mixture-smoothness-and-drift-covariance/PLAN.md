# Probe mixture: density-adaptive rate-map smoothness and a drift-direction covariance term

Status: Not started. Written 2026-12-11; the user approved writing it ("ok", 15:14 EST). Launching needs a separate go-ahead, because it spends GPU-h.

This plan covers two independent studies, A and B. They share one protocol, and each has its own frozen rule. Either can run without the other.

## Why

On 2026-12-11 we learned the following about the probe mixture (λ(x,m) = Σ_k λ_k(x) N(m; μ_k, Σ_k) + β·q(m)):

- **It wins through pooling.** Stage 3 (`clusterless-benchmark-reports/2026-12-10_mixture-vs-kde-stage3.md`) and part 1 of the gap breakdown (`2026-12-11_rs58-gap-decomposition.md`) agree: the gain is in mark identity while running, and it is largest where mark neighbourhoods are sparse.
- **It loses during immobility.** On all four 32-channel shank sessions (RS58, SFA03, SC104, RS45), the KDE beats it during immobility.
  - Sharp rate maps are preferred during immobility (findings doc, "The Local score's preference comes from fast running, not immobility").
  - But KDE-style 2 cm fields everywhere lose replay content (stage 3, arm E1).
- **It is fragile to drift.** It breaks at 10–20 µm of simulated drift (`2026-12-11_stress-tests-baselines.md`, fold 0).
  - Isotropic heavy-tailed components (`tail_df=5`) cost RS58 −7.2 nats/s, because burst attenuation makes the tails wrong in most directions.
  - A unit's mean clip is approximately footprint × waveform (rank 1 carries 0.91 on probes).

**Hypothesis A:** one smoothness length for every position is the wrong prior. The rate map should be sharp where training data is dense (wells, dwell spots, often at walls) and smooth where it is sparse.

**Hypothesis B:** small drift moves a component's mean along one predictable direction, the change of its features when the source moves along the shank. Adding variance along that direction alone should absorb drift at little cost to discrimination, unlike isotropic tails.

## What the package does now (origin/main 3a5bf42f)

- **Rate-map prior.** `src/non_local_detector/likelihoods/rate_map_prior.py` (module docstring) uses a stationary Whittle–Matérn SPDE prior, (κ² − Δ)f = white noise with κ = 1/ℓ, plus a ridge.
  - On the 2-D default basis (`EigenmodeBasis`), `log_rate_prior_eigenmode_smoothness_penalty` (line 683) is diagonal in the Laplacian eigenvalues.
  - `select_log_rate_prior` (line 945) picks ℓ by REML, pooled over components.
  - A position-varying κ(x) makes the penalty dense on the bin graph: Φᵀ(K²MK² + 2·K L K + L M⁻¹ L)Φ-type terms with K = diag(κ(x)). Derive this; don't copy this sketch.
- **Fit parameter.** `fit_clusterless_probe_mixture_encoding_model` (`clusterless_probe_mixture.py:3733`) takes `log_rate_smoothness_length` (float or "reml").
- **Component covariance.** Σ_k = Ψ_e + U_k U_kᵀ, rank ≤ `covariance_rank` on the local support S_k. It is stored in eigenbasis form, and Ψ comes from the ZCA-whitened measured noise (`clusterless_probe_mixture.py` module docstring; `_eigendecompose_local_covariance` line 483).
  - A rank-1 term t_k t_kᵀ can be appended to U_k at fit and predict time without changing the evaluation machinery.
  - Check normalization and the outside-support handling (`_outside_support_mask`, line 1104).

## Goal and done-when

For each study, a report in `.claude/docs/clusterless-benchmark-reports/` (uncommitted until reviewed) gives:

- the verdict against its frozen rule;
- what the change does to the mark structure (which components and positions change, and why), which is the point, not only the score;
- whether the effect holds on confirmation sessions it never saw.

Package changes come only after a pass, as a separate PR the user approves.

## Fixed protocol (both studies)

These constraints are fixed, with their reasons:

- **Scores:** the adopted judging protocol (`clusterless-deciding-scores` memory; `2026-12-10_judging-v2.md`):
  - identity while running and while immobile, and rate-adjusted all / running / immobile;
  - four judges in two families (probe mixture and 6 cm KDE, curated GLM and curated KDE);
  - shank-split alt_AB/alt_BA, folds 0/2/4, ≥3 mixture seeds;
  - block + seed intervals and the sign-agreement labels;
  - supported non-local content split near/remote and running/still, with seed-refit churn as the reference.

  *Reason:* identity depends on the judge family, single-seed intervals omit fit variance, and fewer non-local events is not a score.
- **Baseline:** current defaults, K=64, pca16 at 60 µV, measured-noise ZCA, ℓ=10 cm. Reuse stored judging-v2 fits only after a parity gate: refit seed 0 on the package snapshot and match within 0.01 nats/s, as Track E did.
- **Sessions:**
  - **Development:** RS58 and SFA03 CA1. These are the only sessions with judging-v2 decodes, but they are over-used, so treat them as development only.
  - **Confirmation:** at least 3 sessions from the cross-animal extraction (`2026-12-10_cross-animal-plan.md`), never looked at during development. Include at least one non-32-channel probe and one tetrode session; for study A, include at least two sessions with substantial immobility.
  - Never pool cortex with hippocampus.
  - The learned-study confirmation sessions (`/cumulus/edeno/lowocc/benchmark/learned/STUDY.md`) stay off-limits. The gap breakdown has already used them once.
  - Confirmation baselines need new fits; they count in the budget.
- **Rule files:** write each study's RULE.md (arms, selection procedure, pass rules, sha256, timestamp) before any development fit. Write a confirmation addendum, naming the one selected arm, before any confirmation fit. Post-freeze analyses are labelled as such.
- **Compute:** follow `/cumulus/edeno/lowocc/benchmark/learned/STUDY.md` §compute:
  - lock dirs, `eval/MAX_GPUS` (10, shared), `eval/PAUSE`, and the idle-context claim rule;
  - ledger rows with track "A" or "B";
  - self-driving tmux runners with `.done` markers;
  - `nice -n 19 ionice -c3` for CPU work;
  - no `pkill -f`.

  If the permission system refuses a launch, stop and report.
- **Code:** prototype in study code under `/cumulus/edeno/lowocc/benchmark/priors/<study>/`, against a frozen package snapshot. Do not change the package until a pass. Never merge or drop spikes. Use physical units: ℓ in cm, drift in µm, noise in µV.

## Study A — density-adaptive smoothness

**Arms** (an approach to start from, not a script):

- **A0:** baseline, ℓ = 10 cm.
- **A1:** per-component REML ℓ instead of pooled. This is the cheap variant: components with dense data choose short ℓ.
- **A2:** position-varying κ(x) = 1/ℓ(x). Here ℓ(x) runs from ℓ_min where training occupancy is high to ℓ_max where it is sparse, through a fixed monotone map of the smoothed occupancy. Choose ℓ_min, ℓ_max and the map within training data only (inner validation), from a grid such as ℓ_min ∈ {2, 4} cm and ℓ_max ∈ {10, 15} cm.
- **Optional A3:** A2 with the length driven by each component's own soft counts instead of the occupancy. Add it only if A1 and A2 disagree.

**Before any GPU decode,** add a mark-structure diagnostic on CPU. On the A0 → A2 refits:

- how the field width changes at wells versus sparse areas;
- whether jagged near-duplicate components (findings doc, "The 273 net-negative components") become fewer;
- the per-spike identity change, split by occupancy and by running versus immobile.

**Pass rule (hard; frozen in RULE.md):**

1. Identity while immobile improves under both judge families on both development sessions.
2. Identity while running is not worse beyond the seed interval under any judge.
3. Supported non-local content is not FEWER under any judge beyond seed-refit churn.

**Target, reported but not gating:** immobile improvement of at least half the KDE's immobility advantage on that session (from the part-1 breakdown). Confirmation applies the same rule to the selected arm.

## Study B — drift-direction covariance

**Tangent.** For each component, t_k = σ_d · ∂μ_k/∂z, the change of its mean feature vector per µm of source movement along the shank.

- Estimate it from the physics, not from the scores: apply the stress harness's drift operator (`/cumulus/edeno/lowocc/benchmark/learned/stress/lib/`, exact at δ = 0 and two contact pitches) to the training clips assigned to the component (responsibility-weighted). Take the finite difference in feature space.
- Do it in the whitened coordinates the covariance lives in.
- Keep t_k on the component's support S_k.
- On tetrodes there is no shank axis. Report it as not applicable and don't force a tangent.

**Arms:**

- **B0:** baseline.
- **B1:** fixed σ_d ∈ {2, 5, 10} µm, the tangent term added at both fit and predict time.
- **B2:** σ_d chosen on training data by inner validation, using the held-out early-versus-late split within training time only.
- **Optional B3:** predict-time-only addition to the stored B0 fit. This one is cheap; run it first as a screen.

**Evaluation:**

- clean scores as in the protocol;
- the stress harness drift at 5/10/20 µm under both `drift` (end contact replaced by noise, a pessimistic bound) and `driftc` (end contact keeps its own signal, an optimistic bound), as stressed minus clean of the same fit, on folds 0/2/4;
- Track S's real early→late split once it is available.

Check what the term does to separation: how often a component's best competitor changes for training spikes.

**Pass rule (hard):**

1. At 10 µm drift, the loss falls by at least 30% under both judge families on both development sessions.
2. On clean data, identity while running is not worse beyond the seed interval, and supported content is not FEWER.

**Target:** a 50% reduction at 10 µm, and no clean cost. Confirmation uses the probe sessions only.

## Budget and stages (GPU-h; stop and ask at each boundary)

| stage | content | budget |
|---|---|---|
| 0 | parity gate; B3 predict-only screen; A1/A2 fold-0 seed-0 screens; CPU mark diagnostics | ≤ 6 |
| 1 | development, full protocol, the arms that survive the screen (≤2 per study) | ≤ 20 |
| 2 | confirmation, the one frozen arm per study plus baselines on ≥3 sessions | ≤ 20 |

One K=64 fit takes about 320–550 s on an A100, and the full protocol is about 18 fits per arm per session. Re-estimate after stage 0 and report it before stage 1.

## Validation inside the studies

| check | asserts |
|---|---|
| A0 / B0 parity | refit reproduces stored seed-0 fit within 0.01 nats/s under all judges |
| A2 penalty | with ℓ(x) constant it equals the stationary penalty to float tolerance; positive semi-definite; REML still finite |
| B tangent | δ = 0 gives t = 0; doubling σ_d scales t exactly; Σ_k stays positive definite; normalization unchanged (density integrates to 1 on a small simulated case) |
| B simulated | on simulated units with planted drift, B recovers drift-tolerant identity, and with no drift it costs ≈ 0 |
| both | no NaN/Inf in decodes; event counts and content reported next to scores |

## Deliberately not in this plan

- **Merging near-duplicate components (hypothesis 1).** It waits for the H7 competing-position output.
- **Burst attenuation inside EM (hypothesis 4).**
- **Seed ensembles.** They are a known gain; re-measure them separately.
- **Covariates** (speed, theta): deferred by the user.
- **Real-drift measurement across the panel** (next-steps item 3). It decides whether a full drift-tracking model is worth building, separately from B's cheap term.
