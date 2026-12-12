# Cross-session covariance prior, stage 0 (2026-12-12)

Plan: `.claude/docs/plans/cross-session-mixture-priors/PLAN.md`, stage 0 only (user approval 2026-12-12, ≤ 5 GPU-h, ledger track P).
Study folder: breeze `/cumulus/edeno/lowocc/benchmark/learned/xs_priors/`.
Frozen rule: `RULE.md`, sha256 `bf880c1c2aff685bba0c8808f207d028f2a1645816e2f603db3a4de89db61f86`, frozen 2026-12-12 12:51:07 PST. It was frozen before any pool, mechanism or screen result was read, and it was re-hashed unchanged at the end.

## Verdict

**Gate 2 (mechanism) FAILS. The study is parked under the stop rule.** I ran no P fits and no in-EM screen (gate 3). Stage 1 is not proposed. Its cost is estimated at the end only because the brief asked for it.

| gate | rule | result | verdict |
|---|---|---|---|
| 1a parity | snapshot refit = stored seed-0 fit within 0.01 nats/s, all judges | reused: ≤ 0.0023 nats/s (see deviations) | pass |
| 1b bitwise | pkgP with prior off and with ν = 0 bitwise equal to the snapshot, 3-iteration RS58 fit | 80/80 fields identical, identical EM traces (both, plus a rerun on the final pkgP) | pass |
| 2 mechanism | pooled LOAO, n = 50: P − floored median ≥ +0.05 **and** P better on ≥ 70 %; P − FP median > 0 | P − floored median **+0.350** [0.296, 0.390], better on **63.3 %**; P − FP median +0.277 [0.240, 0.336] | **fail** (70 % criterion) |
| 3 screen | in-EM P vs B, 10 % and full | not run (stop rule) | — |

## Gate 2 in detail

Setup:
- Pool: 78 streams over 5 sessions and 4 animals (RS58, SFA03, CH105 on tetrodes, Lily with two epochs).
- Components: 2,283 data-rich gmm64 components in noise-whitened pca16 marks.
- θ is learned leave-one-animal-out. Every component is scored with the θ that never saw its animal.
- Values are held-out log density per spike, nats/spike. Brackets are a 95 % bootstrap over components of the median.

Pooled, n = 50 (gated):

| contrast | median | 95 % CI | fraction of components better |
|---|---|---|---|
| P − floored | +0.350 | [0.296, 0.390] | 0.633 |
| P − FP (12-03 footprint target) | +0.277 | [0.240, 0.336] | 0.602 |
| P − Pn (isotropic only; invalid in 2 folds, see below) | +0.021 | [0.014, 0.026] | 0.559 |

Per held-out animal, P − floored (median nats/spike / fraction better). Reported, not gated:

| animal | comps | n = 20 | n = 50 | n = 100 | n = 300 |
|---|---|---|---|---|---|
| RS58 | 414 | +2.31 / 0.78 | +0.70 / 0.77 | +0.19 / 0.75 | +0.024 / 0.75 |
| SFA03 | 469 | +0.83 / 0.61 | +0.24 / 0.59 | +0.06 / 0.58 | +0.006 / 0.55 |
| CH105 (tetrodes) | 724 | −0.30 / 0.44 | −0.13 / 0.45 | −0.06 / 0.45 | −0.008 / 0.47 |
| Lily | 676 | +2.31 / 0.81 | +0.59 / 0.78 | +0.18 / 0.75 | +0.021 / 0.72 |

The learned θ is stable across the four folds. Both optimizer starts converged to the same point in every fold.

| fold (held out) | σ_gain | σ_time | σ_depth | κ | ν |
|---|---|---|---|---|---|
| RS58 | 0.145 | 13.2 µs | 2.09 µm | 2.83 | 13.8 |
| SFA03 | 0.138 | 14.4 µs | 2.03 µm | 3.30 | 12.9 |
| CH105 | 0.132 | 14.7 µs | 1.89 µm | 4.15 | 11.0 |
| Lily | 0.139 | 12.5 µs | 2.05 µm | 2.34 | 16.5 |

The FP τ came out at 10 in every fold.

**Why it fails (post-verdict diagnostic, `out/checks/gate2_diag.json`).** P loses on components whose covariance is close to the noise. Scale is the mean eigenvalue of the component's held-out covariance in whitened noise units, so 1 means pure noise. By tercile of that scale, at n = 50 (fraction better / median):

| animal | lowest tercile | middle | highest |
|---|---|---|---|
| RS58 (scale 0.94–2.6 in the lowest) | 0.36 / −0.19 | 0.97 / +0.78 | 0.96 / +0.95 |
| SFA03 (0.85–1.66) | 0.03 / −0.52 | 0.80 / +0.36 | 0.94 / +0.80 |
| CH105 (0.94–1.28) | 0.00 / −0.58 | 0.38 / −0.12 | 0.97 / +0.71 |
| Lily (0.83–2.79) | 0.49 / −0.01 | 0.92 / +0.80 | 0.92 / +0.76 |

The target's isotropic part, (1 + κ)I with κ ≈ 2.3–4.2, inflates small components. For those, the floored sample covariance (≈ I) is already close to the truth. A single shared κ cannot serve both near-noise and large components.

CH105 is the extreme case. Its median component has a mean eigenvalue of 1.6 and 11 of 16 eigenvalues below 1.5. It loses even in the middle tercile. On the larger two-thirds of components the prior helps on every animal: 80–97 % better, +0.36 to +0.95 nats/spike.

So the physical-direction part of the mechanism is not what fails. The scale of the isotropic floor does not transfer across component sizes. A component-scaled κ would be a different prior. It is not tested here and would need a new frozen rule.

**Pn control defect (reported control, not gated).** In the SFA03 and CH105 folds, the Pn Nelder-Mead stopped at ν ≈ 4e-15, which makes Pn the floored rule. That is an optimizer stall, not an optimum. On the SFA03-fold pool, the stall point scores −31.337 nats/spike (the same as floored), while the RS58 fold's (κ 3.52, ν 11.5) scores −30.838. In those two folds "P − Pn" is therefore really P − floored. In the two valid folds (RS58, Lily), P beats Pn by only +0.021 nats/spike (better on 61–64 %). So at n = 50 almost all of P's gain over the floored rule comes from isotropic shrinkage, not from the gain/time/depth directions. Gate 2 contrasts P only with floored and FP, so this does not change the verdict.

## Other stage-0 checks (all pass)

- **Directions**
  - Gain tangent vs feature-space gain: relative difference ≤ 1.3e-6.
  - Depth tangent vs a ±1 µm finite difference through `stresslib.drift_matrix`: ≤ 7.5e-4 (matrix rows ≤ 9.2e-4).
  - Time tangent at ±0.1 sample: 0.0010–0.0015 relative. At ±1 sample it is 0.12–0.15, which is O(h²) curvature; the 100× drop between the two steps is the h² scaling, so the derivative is correct. See deviations.
- **MAP update (`test_pkgP.json`)**
  - Host vs device covariance: 9.2e-7 relative.
  - n → ∞ vs the floored sample covariance: 1.6e-5.
  - n = 0 vs Σ0: 1.9e-8.
  - Minimum eigenvalue 2.06 (≥ 1).
  - ν = 1e-12 vs no prior: 2.3e-15.
  - Density integrates to 1 ± 3e-14 in 2-D and 3-D.
- **Simulation (`simcheck.json`)**
  - θ recovered within 20 %: gain +1.3 %, time +2.8 %, depth +7.4 %, κ +12.7 %.
  - At n = 30, P − floored is +1.12 nats/spike and true-unit recovery goes from 0.806 to 0.846.
  - At n = 3000, the changes are +0.011 nats/spike and +0.0016 accuracy.
- **Σ / mean-clip relation (`sigma_rel.json`).** This measures the median fraction of each component's excess covariance captured by the three physical directions. Probe-mixture minus gmm64: RS58 −0.006 (0.307 vs 0.314), SFA03 −0.013 (0.409 vs 0.422). Both are within ±0.05, so learning θ from gmm64 is justified.
- **GPU device effect.** I refit B at 10 % on RS58 seed 0 on the GPU with the snapshot (418 s fit, 100 iterations). Against the stored CPU-fitted seed 0 and the 3-seed baseline, ID_run est is −0.80 / −1.41 / −1.12 / −1.35 nats/s (probe_l10 / kde6 / cur_glm / cur_kde), all labelled "0".
- **Smoke, 5 iterations, RS58 10 %.** B: 158 s, 2.00 GB peak. P with a placeholder prior: 127 s, 2.19 GB, no measurable overhead. P's minimum eigenvalue is 1.0, all finite.

## Decomposition of the 10 % loss (frozen-mark refit; not a gate)

The frozen-mark (FM) refit keeps the full-data fit's mark components and refits the rate maps on the 10 % mask. Probe_l10 ID_run, fold 0, nats/s:

| session | B full − B 10 % (loss) | mark part, FM − B10 | rate part, B_full − FM | mark share |
|---|---|---|---|---|
| RS58 | 46.7 | +15.1 [+9.6, +20.5] | +31.6 [+20.2, +43.2] | 32 % |
| SFA03 | 11.8 | +2.8 [+0.7, +5.6] | +9.0 [+3.7, +14.8] | 24 % |

Mark share under the other judges:
- RS58: 31 % (kde6), 32 % (cur_glm), 32 % (cur_kde).
- SFA03: about 0 % (kde6, mark part −1.0), 31 % (cur_glm), 16 % (cur_kde).

The rate maps carry about 2/3 to 3/4 of the little-data loss on both sessions. The mark side, which a covariance prior could address, is bounded by about a third on RS58 and about a quarter or less on SFA03. The plan's "under a quarter on both sessions" flag does not trip, because RS58 is at 32 %.

Caveats:
- Inner validation chose 0 EM iterations for the RS58 FM fit and 1 for SFA03, against 100 for B. The FM rate maps therefore come from nearly position-free responsibilities, and the rate part may be slightly overstated.
- FM supports less non-local content than B10 (total supported seconds −4 to −10 s on RS58 and −7 to −10 s on SFA03), even though its ID_run is higher.
- Tables: `out/scores/FM_vs_B10.md`, `out/scores/FM_vs_Bfull.md`.

## Deviations from the plan

1. **Parity by reuse (gate 1a).** I ran no new GPU parity refit. pkg = `git archive` of origin/main 67d0cf44, whose src tree is identical to pkg_main (3a5bf42f, tree 5cbddfcb). Existing refits on that tree already give ≤ 0.002 (Track E RS58, smoothness SFA03) and 0.0023 nats/s (sfit k64main vs stored RS58). The Bgpu check above also covers the device path.
2. **Time-tangent check at ±0.1 sample, not ±1.** The ±1 shift fails 1e-2 by discretization (O(h²) curvature); the h² scaling shows the derivative is right.
3. **Gain tangent taken from the marks** (marks + μ@A), which equals the clip-based one to 1.3e-6.
4. **FP control** uses the same physical directions (Q = orth of the gain/time/depth directions), not the amplitude-mark generalized-decay fit of 12-03.
5. **gmm64 is new, on pca16.** The plan said "as in the contact-flag study", but that one is on amplitude marks. Fits use ≤ 300k spikes and ≤ 80 EM iterations at tol 1e-5. Training spikes are not gap-masked in the mechanism test.
6. **σ_time has no amplitude dependence** (one σ_t per component, in µs).
7. **The stored RS58 10 % seed 0 was CPU-fitted.** The GPU refit shows this does not matter (all "0").
8. **Tangent alignment fix in pkgP.** The detector passes the fit a subset of spike times, so tangents are matched by exact time with searchsorted. I asserted 0 duplicate times and exact matches. The first smoke run failed on this and was rerun after the fix.
9. **FM inner validation chose 0 / 1 EM iterations** (above).
10. **Pn optimizer stalled at ν ≈ 0** in 2 of 4 folds (above). I did not fix it because Pn is a control and the gate had already failed.
11. **Plan line references** (ProbeMarkMixture 298, `_full_moments_device` 1919, `_mark_m_step_full_device` 1999, `_mark_m_step_from_moments` 2052, `_mark_m_step` 2099, `_variance_floor` 3357, fit 3733, `mark_weight_concentration` 3748) were verified correct on origin/main 67d0cf44 after `git fetch`.

## Compute

- **GPU: 983 s = 0.27 GPU-h**, track P in `learned/GPU_LEDGER.tsv`: 2 smoke P, 1 smoke B, Bgpu, 2 FM. This is out of the 5 GPU-h approved. No lock was left held.
- **CPU:**
  - 78 gmm64 preps of 146–897 s each, in 6–8 lanes of 4 cores.
  - 4 LOAO learns of 1,020–1,307 s each.
  - Decodes about 140 s per split.
  - Bitwise fits of about 860–940 s each.
  - All under nice 19 / ionice idle on breeze.

## What stage 1 would have cost (not proposed: the stop rule applies)

Measured: a 10 % fit holds a GPU for about 430 s (Bgpu, 100 iterations); a full-data fit 720–1,225 s (Track S); a 25 % fit 430–630 s.

Stage 1 content:
- P at 10 % and full data, folds 0/2/4 × 3 seeds × 2 sessions = 36 fits, ≈ 7.2 GPU-h.
- New B fits for folds 2/4 seeds and full-data folds 2/4 that are not stored: up to about 20 fits, ≈ 4 GPU-h.
- 25 % P (fold 0, 3 seeds × 2 sessions): ≈ 0.8 GPU-h.
- Pn at 10 % (3 × 2): ≈ 0.7 GPU-h.

Total ≈ 12–13 GPU-h, inside the plan's ≤ 15. Decodes are CPU only, about 140 s × 2 splits per fit.

## Files (breeze, `learned/xs_priors/`)

- `RULE.md`, `RULE.sha256`, `RULE.frozen_at`
- `pkgP.diff` (sha256 `7d960ba5…4772`), `make_pkgP.py`
- `scripts/`: `mech.py`, `gate2.py`, `gate2_diag.py`, `pfit.py`, `pscore.py`, `tangents.py`, `sigma_rel.py`, `simcheck.py`, `test_pkgP.py`, `cmp_fits.py`, runners
- `out/checks/`: `gate2.json`, `gate2_diag.json`, `sigma_rel.json`, `simcheck.json`, `test_pkgP.json`, `bitwise_*.json`, `tangents_*.json`
- `out/mech/{RS58,SFA03,CH105,Lily}.json` (per-fold θ, per-component scores at n = 50)
- `work/prior_*.json`
- `out/scores/{FM_vs_B10,FM_vs_Bfull,Bgpu_little0.1}.md`
