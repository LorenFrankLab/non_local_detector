# pr-275-review-whittle-mat-rn-smoothness-prior-diff-origi-b5ff

Agent report recovered from the session transcript (agent `ab5ffee0444be97d8`). 1 message(s), 2026-12-01 03:42 to 2026-12-01 03:42 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 03:42 UTC)**

## PR #275 review: Whittle-Matérn smoothness prior (diff origin/main...origin/feat/glm-spatial-smoothness, a10185ff + 5a7b2f4c)

**Verdict: changes requested.** The SPDE constant, the eigenmode diagonal, the penalized Newton solver and the EM objective are all correct. Two scientific problems remain, both in the dense spline-basis penalty:
1. When knots are finer than the bins, the prior leaves part of the coefficient space almost unpenalized, and the fit blows up without any warning.
2. The penalty depends on bin size at walls and track ends. The docstring and CHANGELOG say it doesn't.

### Confirmed findings, most severe first

**1. Important bug: knots finer than bins leave coefficients unconstrained between bin centers.**
- **Where:** `sorted_spikes_glm.py:1480-1497` (`log_rate_prior_smoothness_penalty`).
- **What is wrong:**
  - The penalty sees the spline only at interior bin centers (`predict_matrix` rows).
  - When there are more spline columns than bins, some coefficient directions are zero at every bin center. Those directions get only the `1e-6 * ridge_scale` floor (line 1497).
  - The data still reach those directions, because the fit uses aggregated position cells that lie between centers.
  - This is a supported configuration: line ~2332 explicitly handles "knots closer than the bins". The ridge it replaces penalizes these directions at full strength.
- **Failure scenario:** 1-D, 100 cm, `place_bin_size=5`, `emission_knot_spacing=1.5` (67 coefficients, 20 bins), 92 spikes.

  | Setting | max \|coef\| | Rate between bin centers |
  |---|---|---|
  | Ridge | 3.3 | 0.25–36 Hz |
  | ℓ=20 | 1876 | min underflows to 0 |
  | ℓ=80 | 1987 | min underflows to 0 |

  In both smooth fits the rates at bin centers look smooth (0.7–23 Hz). The local likelihood evaluates the rate at the animal's actual position, so it uses the broken values.
- **Sweep at 3.5 cm knots:**
  - For h ≤ 3.5 cm the smallest penalty eigenvalue is about 0.1× the ridge.
  - At h = 4 cm it drops to the floor, 1e-6× the ridge. On that data the fit still behaved.
- **Eigenmodes:** not affected, because the modes are defined on bin centers.
- **Possible fixes:** keep the full ridge on null(B_centers), evaluate the penalty on a finer quadrature grid, or refuse/warn when the rank of B_centers is below n_coef − 1.
- **Verified by:** `scratchpad/check_fine_knots.py`, `check_fine_knots2.py`.

**2. Important (scientific): the spline penalty is not bin-size invariant. It imposes a zero-normal-slope condition at walls that tightens as bins shrink.**
- **Where:** `sorted_spikes_glm.py:1485-1488` (the `m2 = (L g)ᵀ(L g)` term). The false claims are at docstring line 1436 and CHANGELOG line 13.
- **What is wrong:**
  - The discrete ∫(Δf)² term contains one-sided boundary fluxes, worth about (∂f/∂n)²/h per boundary bin.
  - Any spline with a nonzero normal derivative at a wall, maze wall or track end is therefore penalized like 1/h. In the h→0 limit this is a hard Neumann constraint.
- **Penalty of a fixed function, 1-D, ℓ=20:**

  | Function | h=5 | h=0.25 |
  |---|---|---|
  | cos(πx/L), zero slope at the ends | 0.152 | 0.152 (constant) |
  | x/L | 0.074 | 0.265 |
  | Gaussian bump at the wall | 0.75 | 6.41 |

  - In 2-D (60×60 box), x/60 rises 0.075 → 0.18 from h=5 to h=1.
  - For a fixed 1-D spline basis, the largest penalty eigenvalue rises 14 → 98 from h=5 to h=0.25.
- **Effect on a fit:** a field peaked just past the track end (60 s of data, ℓ=20).

  | Bin size | Rate at 0.5 cm (true 16.2) | Rate at 5 cm (true 6.06) |
  |---|---|---|
  | h=1 | 13.3 | 6.9 |
  | h=0.25 | 11.8 | 8.3 |

  The ridge fit gives the same rates at h=1 and h=0.25. Fields at reward wells sit exactly where this bias acts.
- **Eigenmodes:** not affected, because the modes already satisfy the Neumann condition.
- **Possible fix:** a thin-plate (Hessian Frobenius) term, or drop the boundary flux.
- **Verified by:** `scratchpad/check_binsize.py`, `check_wall_field.py`.

**3. Minor (documentation): "marginal SD `log_rate_prior_std`" is true only in the bulk.**
- The bulk value is correct (see "Checked and correct").
- At walls the Neumann boundary inflates the variance:
  - 1-D ends: 7.99 against 4.
  - 2-D corners: about 15.5 against 4.
- In a narrow 2-D corridor the prior is effectively 1-D, with variance ≈ π·ℓ/w·σ². A 4 cm-wide corridor at ℓ=20 gives 62.7, against a nominal 4 (my prediction was 62.8).
- So on 2-D mazes, where eigenmodes are the clusterless default, the prior is much weaker than its label says.
- ℓ is 1/κ. The practical correlation range is √(8ν)·ℓ: about 2.8ℓ in 2-D and 3.5ℓ in 1-D. The docstrings call ℓ the "correlation length" without saying this.
- **Verified by:** `scratchpad/check_prior.py`.

**4. Minor (test gaps):**
- **The constant is untested.** The dense-vs-diagonal test (`test_eigenmode_rate_basis.py`) shares `_whittle_matern_scale` between both forms, so a wrong Γ, 4π or ½ factor would pass. No test checks the prior's variance.
- **The bin-size invariance claim is untested,** and it is false (finding 2).
- **Knots finer than bins are untested** (finding 1).
- **The probe-mixture EM test's `value == quadratic_form` check is tautological.** It recomputes what `coefficient_penalty` computes. It does confirm one penalty per E-step, and the "differs from ridge" assertion is weak. A dropped `penalty_matrix` would still be caught, by `TestSmoothnessPriorOnPreparedBasis` and the eigenmode prepared-vs-direct equality test.
- **`test_clusterless_mark_glm_smoothness_length_roundtrip` would pass with the feature broken.** It only compares predictions before and after reload.

**5. Nits:**
- `_validate_penalty_matrix` (line 1260) runs `eigvalsh` on every `fit_poisson_regressions` call, so every EM M-step repeats it. This is O(p³): about 0.3 s at p≈1200. Small next to the per-map Newton solves.
- Docstring line 1805, "posterior mode under Normal(0, (2P)⁻¹)", describes an improper prior: P is singular because the intercept row is zero.
- `_validate_smoothness_length` rejects 0-d numpy and JAX scalars.
- CHANGELOG line 13 carries verification numbers ("within 2e-13 … 5e-8"). That is evidence, not behaviour, against the house style.

### Suspicions not verified
- Whether finding 1 applies to the planned RS58 runs at 3.5 cm knots depends on their `place_bin_size`, which I did not check. It triggers only when bins are coarser than knots, or close to it.
- I did not measure decode-level impact for findings 1 and 2 (`predict` with `is_local` or non-local); I only measured rates and coefficients.

### Checked and correct
- **SPDE constant and form:** Γ(2−d/2)/(2(4π)^{d/2}σ²)·∫(ℓ⁻ᵈf² + 2ℓ²⁻ᵈ|∇f|² + ℓ⁴⁻ᵈ(Δf)²) equals ½·the precision of α=2 Whittle-Matérn with κ=1/ℓ. Numerically, using an identity basis:
  - 1-D bulk variance 4.005 (h=1) and 4.001 (h=0.5) against 4; correlation at ℓ 0.7347 against Matérn ν=1.5's 0.7358.
  - 2-D bulk variance 4.09 against 4; correlation 0.589 against 0.602.
- **Discretization identities:** with g=√m·f, gᵀg = fᵀMf, gᵀLg = fᵀ(D−C)f, and |Lg|² = fᵀ(D−C)M⁻¹(D−C)f. The node order matches the interior-bin row order on both the grid branch and the track-graph branch.
- **Unit invariance:** the ℓ powers cancel dx, ∇ and Δ; the PR's cm-vs-m test covers it.
- **Dimension and volumes:** the effective dimension d (varying axes, d=1 on track graphs) and the effective volume for non-varying axes are right. The width along a non-varying axis is constant, so m_eff/m is the same in every bin, which justifies V in the eigenmode form.
- **Eigenmode diagonal:** it equals the dense form evaluated through the modes. This needs only that the columns are orthonormal eigenvectors of the symmetric L, scaled by √(max m / m). It holds under truncation, degenerate eigenspaces and multiple components; `eigenvalues[1:n_columns]` lines up with `scaled[:, 1:n_columns]`.
- **Components and intercept:** the intercept is unpenalized in both forms; extra component null modes get scale·V·ℓ⁻ᵈ.
- **Penalized Newton solver:** loss, gradient 2Pβ, Hessian 2P and the exact `loss_change` are mutually consistent, in float64 on the host. The Armijo decrease plus the cold-reset (which evaluates the true penalized loss) keep each M-step non-increasing.
- **EM objective:** it subtracts the same Σβᵀ(P)β the M-step uses (`coefficient_penalty`, lines 2448-2453), so the generalized-EM ascent guarantee holds. Validation-run `_EMRun`s each build their own prepared basis with the prior.
- **Mutual exclusivity** with `l2_penalty` is enforced in `fit_rate_maps` and `prepare_rate_map_basis`. The mark GLM and probe mixture have no `l2_penalty`, and the detector parameters reach the fit unchanged (signature-validated keys).
- **Off path:** by code reading, it is the same as main: identical expressions, and the l2 computation's reordering changes nothing. No new state is persisted (`PreparedRateMapBasis` is not saved), so `.nld`, pickling and Spyglass compatibility are unaffected.
- **Tests:** the 39 targeted smoothness tests pass (sorted GLM, eigenmode, mark GLM, probe-mixture EM).

All scripts are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/` (`check_prior.py`, `check_binsize.py`, `check_wall_field.py`, `check_fine_knots.py`, `check_fine_knots2.py`). They use the worktree at `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/pr275`, which is still registered with the repo; remove it with `git worktree remove` when done. Nothing was committed, pushed or posted.
