# pr-275-is-now-on-top-of-current-origin-main-and-the-smoo-8fff

Agent report recovered from the session transcript (agent `a8fff53ed4236e089`). 2 message(s), 2026-12-01 02:45 to 2026-12-01 13:20 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 2 (2026-12-01 02:45 UTC)**

## Summary
PR #275 is now on top of current origin/main, and the smoothness penalty works for both rate-map bases and reaches every caller of the shared rate-map fit. With `log_rate_smoothness_length=None`, every model's output is bit-identical to origin/main. 976 targeted tests pass, and ruff check, ruff format --check and strict mypy are all clean. Nothing was pushed.

**Branch:** `feat/glm-spatial-smoothness-on-main` in worktree `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a8fff53ed4236e089`. It has two commits on top of origin/main `cbbca2c7`:
1. `a10185ff` Add Whittle-Matern spatial smoothness penalty for GLM rate maps. This is the cherry-picked 6da42d8f with conflicts resolved; Eric is still the author, and the message explains the resolution.
2. `5a7b2f4c` Smoothness prior on eigenmode rate maps and in the probe mixture's EM.

## How each conflict was resolved
Every conflict was two independent additions, so I kept both sides each time:
- **`sorted_spikes_glm.py`:** the diffusion import now brings in `cached_eigenbasis`, `cached_laplacian`, `environment_graph` and `n_connected_components`. `fit_rate_maps` checks the basis (main) and then the l2/smoothness exclusivity (#275). The sorted fit passes both `n_maps` (main) and `log_rate_smoothness_length` (#275).
- **`clusterless_mark_glm.py`:** the signature, docstring and `fit_rate_maps` call carry main's `rate_map_basis` / `n_rate_map_modes` alongside `log_rate_smoothness_length`.
- **`test_sorted_spikes_glm.py`:** main's `TestWarmStartAndPreparedRateMaps` and #275's `TestSpatialSmoothnessPenalty` both stay, each with its own `@pytest.mark.unit`.
- **`CHANGELOG.md`:** both entries kept; the #275 entry goes first under Unreleased.

All of #275's tests passed after the cherry-pick with no changes.

## Eigenmode penalty (new `log_rate_prior_eigenmode_smoothness_penalty(basis, ell, sigma)`, returns a vector of shape `(n_columns,)`)
- **Derivation:** mode j is `sqrt(max(m)/m) q_j`, where `q_j` is an orthonormal eigenvector of `L = M^-1/2 (D-C) M^-1/2` with eigenvalue `λ_j`. For `f = B[:,1:] γ`, #275's weighted vector `w = sqrt(m_eff) f` becomes `sqrt(V) Q γ`, so its three integrals are `V|γ|²`, `V γᵀΛγ` and `V γᵀΛ²γ`.
- **Formula:** `P_jj = Γ(2−d/2) / (2(4π)^{d/2} σ²) · V · ℓ^{−d} (1 + ℓ²λ_j)²`, with `P_00 = 0` for the intercept.
  - `V` is the effective volume (over the varying axes) of the largest bin; it equals `max(m)` when every axis varies.
  - The eigenvalues come from the same cached eigensolve `make_eigenmode_basis` uses, through a shared helper `_eigenmode_eigenbasis`.
  - There is no ridge floor: every mode's penalty is already positive.
- **Check against the dense form:** I compared #275's dense `log_rate_prior_smoothness_penalty(env, modes, ℓ)`, with its 1e-6 ridge floor subtracted, to `diag(P)`.
  - Through the float64 modes, the largest difference was 1.6e-13 of the largest diagonal entry (most cases about 3e-15).
  - Through the float32 design matrix that `make_spline_predict_matrix` returns, it was at most 4.6e-8.
  - Cases covered: a walled arena using 40 of its 342 modes (truncated eigensolve) and all 342; a grid of 2 cm then 1 cm columns (unequal areas, so the `sqrt(max(m)/m)` scaling is exercised); two disconnected rooms (two null modes); a one-bin-tall grid (d=1); length scales 3–20 cm.
  - Truncation costs nothing because L maps the span of the kept eigenvectors into itself.
  - The test enforces `atol = 1e-10 × max diagonal`.

## Wiring into the shared fit
- `fit_rate_maps` and `prepare_rate_map_basis` choose the diagonal or dense penalty by basis through `_rate_map_penalty_matrix`.
- `PreparedRateMapBasis` gains `penalty_matrix` (default None) and a `coefficient_penalty()` method. `fit_prepared_rate_maps` passes the matrix through.
- `_EMRun.evaluate` now subtracts `prepared.coefficient_penalty(coefficients)`. With no penalty matrix this is the same ridge expression as before.
- `fit_clusterless_probe_mixture_encoding_model` exposes `log_rate_smoothness_length`, default None.
- The mark GLM gets the diagonal penalty on its default 2-D eigenmodes through `fit_rate_maps`. Note: the mark GLM calls `fit_rate_maps`, not the prepared-basis path your brief mentioned.
- No defaults changed.

## Bit-identity with the option off
I wrote a script that fits the sorted GLM, mark GLM and probe mixture (4 EM iterations with validation blocks) on simulated 1-D, 2-D (eigenmode default) and track-graph recordings. It saves 24 arrays: coefficients, place fields / log-rate maps, and EM train/validation traces. I ran it against an origin/main checkout and against this branch after each commit: 24/24 arrays were exactly equal both times.

A unit test can't compare against main, so that check lives in the script, not the suite. The golden regression test also passes.

## Tests
- **New tests (written first and confirmed failing):**
  - eigenmode diagonal equals the dense form (4 grids × 2 length scales);
  - the intercept is unpenalized, all modes are penalized, and the penalty is non-decreasing in λ;
  - a bad length is rejected;
  - eigenmode `fit_rate_maps` and the prepared basis give identical results under the prior, and the prior changes the coefficients;
  - the mark GLM with the prior on its default eigenmodes;
  - prepared basis equals `fit_rate_maps` with the prior (1-D spline and track graph);
  - with the option off, the prepared basis keeps the ridge;
  - the prepared basis refuses both penalties at once;
  - `coefficient_penalty` equals the ridge or `Σ βᵀPβ`;
  - probe-mixture EM with the prior (spline and eigenmodes).
- **What the probe-mixture test checks:** the trace is monotone, and a spy confirms that every E-step's objective subtracts `βᵀPβ`.
- **Why the spy is needed:** the trace stays monotone on this data even when I remove the penalty from the objective (minimum step 1.7e-4 with it, 2.3e-4 without). The spy is what actually catches a missing penalty.
- **Targeted run:** test_sorted_spikes_glm, test_clusterless_mark_glm, test_clusterless_probe_mixture, test_eigenmode_rate_basis, test_algorithm_contract, test_glm_binned_fit, test_diffusion, tests/model_format and tests/test_golden_regression.py — 976 passed in 171 s.

## Other changes
- **CHANGELOG:** the entry now covers the whole integrated feature, with the dense-vs-diagonal numbers and the bit-identity note.
- **Small refactors:** `_whittle_matern_geometry`, `_whittle_matern_scale`, `_validate_penalty_options` and `_validate_log_rate_prior_std` are pulled out of #275's dense function and `log_rate_prior_l2_penalty`, and are shared.
- **Validation order:** in the dense function, an environment with more than three varying axes is now refused before the row-count check, instead of after it.

## Decisions for you
- **How the penalty is passed:** the eigenmode diagonal goes to `fit_poisson_regressions` as `np.diag(d)`. It's a small p×p matrix, but `_validate_penalty_matrix` runs `eigvalsh` on it every call, including every EM step (milliseconds at p≈225). A dedicated diagonal path would avoid that if you want it.
- **REML is not added:** the MRF already has a REML search, and the eigenmode diagonal would make choosing the strength or the length scale cheap. Your call whether to add it.
- **Length scales and SD to evaluate:**
  - #275's PR benchmarked 25–35 cm on a 100×100 cm simulated arena, and 15–25 cm on compact boxes and 1-D tracks.
  - For RS58 / j16 I'd sweep ℓ ∈ {5, 10, 20, 40} cm on both the probe mixture (eigenmodes) and the mark GLM, scored with held-out information.
  - `log_rate_prior_std` stays at 2.0 and now acts as the prior's marginal SD. It may need re-tuning together with ℓ.
- **No real-data runs**, as you asked.

---

**Message 2 of 2 (2026-12-01 13:20 UTC)**

## Summary
Both reviewer findings are fixed. The spline-basis penalty is now integrated with the spline's exact derivatives, so it penalizes the spline between bin centres and no longer depends on place-bin size. The reviewer's repros pass. With `log_rate_smoothness_length=None`, fits are still bit-identical to origin/main.

One new behaviour needs a decision before you choose length scales for RS58/j16. With `log_rate_prior_std` fixed, a longer ℓ produces large rates in unvisited bins (numbers under "Open").

The final targeted run passed 1012 tests (was 976), and ruff check, ruff format --check and strict mypy are all clean.

**Branch:** `feat/glm-spatial-smoothness-on-main` in worktree `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a8fff53ed4236e089`. These are local commits on top of origin/feat/glm-spatial-smoothness @ 5a7b2f4c; nothing was pushed.

## Commits
1. `b10bd26d` Move the rate-map smoothness prior into `rate_map_prior.py`.
   - Pure move, no behaviour change.
   - The basis classes stay in `sorted_spikes_glm`, since saved pickles and `.nld` files reference them by module path.
   - `rate_map_prior` imports the classes. `sorted_spikes_glm` imports the prior inside `fit_rate_maps` and `prepare_rate_map_basis` to avoid an import cycle.
2. `62bdcf44` Build the spline smoothness penalty from the spline's exact derivatives.
   - Adds the new test file `tests/likelihoods/test_rate_map_prior.py`.
   - Removes `cached_laplacian`; `diffusion.py` is now identical to origin/main.
3. `3015bdcc` Check the penalty matrix once per EM fit; accept 0-d scalar lengths.
4. `28635e1a` Test that the probe mixture's EM objective and the mark GLM take the prior (tests only).

## How the spline penalty is built
The general method is the same for every spline basis:
- Inside each knot cell, every column is a polynomial of degree at most 3 per axis.
- I recover each column's monomial coefficients from its float64 values at 4 Chebyshev nodes per axis.
- I differentiate those polynomials exactly.
- I integrate ℓ^{−d} f² + 2ℓ^{2−d} |∇f|² + ℓ^{4−d} (Δf)² against closed-form moments of the cell's integration region.
- Each cell's kernel is factored, so the summed matrix stays positive semidefinite in floating point.

Per basis:
- **1-D and 2-D tensor spline** (patsy's natural `cr` splines and their centred `te` products):
  - Cells are the knot cells, plus the linear-extrapolation cells beyond a boundary knot that lies inside the grid.
  - The integration region is the union of interior bins, over the axes the spline varies along.
  - Integration is exact, so place-bin size enters only through that region.
  - The fit's basis positions are float32, so a boundary knot can sit a sliver inside the grid edge. Such a sliver (under 1e-3 of the adjacent knot interval) is merged into that interval. Without this, a separate cell about 1e-8 m wide pushed the largest eigenvalue to 2.9e12 when working in metres. Merging is safe because a natural spline has f'' = 0 at its boundary knot.
- **Track graph:**
  - Each edge is integrated over its full length, split at the branch knots that fall inside it.
  - Branches share their value at a junction but not their derivatives. So a kink at a junction costs only through the gradient term, not through a (Δf)² delta at the junction.
- **Eigenmode diagonal:** unchanged.

The 1e-6 ridge floor moved into `rate_map_penalty_matrix`. It only matters for a spline column that is zero over the whole interior.

## Accuracy checks
| Check | Result |
|---|---|
| Penalty of x/L vs closed form, 1-D and 2-D | agrees to 1e-8 |
| 1-D tensor spline vs finite-difference quadrature (0.0005 cm grid) | 3e-8 |
| Track graph vs finite-difference quadrature | within 1e-5 |
| Bin size 5 → 0.25 cm, functions the spline represents (x/L, x/60, cos) | changes ≤ 1e-10 relative |
| Bin size 5 → 0.25 cm, a wall bump the spline can't represent | 4.7e-4 (1-D), 1e-7 (2-D) |
| cm vs m | identical penalty |
| Cost, 100 cm box with 2 cm bins | 0.05 s at 225 coefficients, 0.3 s at 841 |

The residual for the wall bump comes from the columns being centred on the bin centres.

## Reviewer repros, rerun
- **Fine knots** (`check_fine_knots.py`, unchanged): max|coef| is 2.49 at ℓ = 20 and 1.69 at ℓ = 80, against 3.31 for the ridge (was about 1900). Rates between centres stay finite, 0.20 to 18.6 Hz.
- **Field past a track end:** evaluated from the spline directly, it is 15.66 Hz at 0.5 cm with 4, 1 and 0.25 cm bins (true 16.2; previously 13.3 vs 11.8 Hz).
  - The unchanged `check_wall_field.py` gives 15.66 vs 15.67 at h = 1 and 0.25.
  - Its h = 4 rows read about 10.5 Hz for every setting, ridge included. The script interpolates bin-centre values and clamps at the first centre (2 cm), so those rows don't measure the fit.
- **`check_binsize.py`** uses the old matrix-input API, so I didn't run it. The bin-size checks above replace it.

## Prior-variance check
This pins the constant from first principles, independently of `_whittle_matern_scale`. I compare the variance of f(x) − f(y), for points 6ℓ apart and at least 3ℓ from any wall, against the Matérn value 2σ²(1 − ρ). I used an increment because the centred spline part has no prior on its own mean (the intercept carries it).

| Setting | Knot spacing | Relative error |
|---|---|---|
| 1-D, ℓ = 10, 400 cm track | 5 / 2.5 / 1.25 cm | −0.45% / −0.06% / −0.01% |
| 2-D, ℓ = 8, 100 cm box | 5 / 4 / 3 cm | −3.4% / −1.1% / −1.4% |

The tests use 1% (1-D, 2.5 cm knots) and 3% (2-D, 4 cm knots).

## Bit-identity
I reran the 24-array script after each source commit against origin/main: 24/24 arrays identical every time. It covers the sorted GLM, mark GLM and probe mixture in 1-D, 2-D with eigenmodes, and on a track graph — coefficients, rate maps, and EM train/validation traces.

## Tests
- New in `test_rate_map_prior.py`:
  - closed form, finite-difference brute force (tensor spline and track graph), and bin-size invariance (1-D, 2-D, track graph);
  - bulk prior variance in 1-D and 2-D;
  - the fine-knot repro at fit level, and the track-end field across bin sizes;
  - unit invariance and interior-region restriction;
  - accepted and rejected smoothness-length scalars.
- Elsewhere:
  - the penalty matrix is checked once, not per refit (a test counts the checks);
  - the probe-mixture EM test now doubles the penalty matrix at the fit's final coefficients and requires the objective to drop by exactly βᵀPβ per spike weight. With the penalty removed from `_EMRun.evaluate` it fails (drop 0 against 0.089 and 0.099);
  - the mark-GLM round-trip test now requires the prior to change the coefficients (> 1e-2).

## #275 tests I changed, and why
- **Properties, degenerate-axis, and prepared-basis tests:** the penalty now takes a basis object instead of a predict matrix. The degenerate-axis test builds a 2-D basis with the 1-D extent, because a 2-D grid's edges also include its boundary bins.
- **`test_larger_smoothness_length_reduces_dirichlet_roughness`:** its claim isn't a property of the correct prior. The fitted Dirichlet energy was 29.9 / 32.0 / 38.6 at ℓ = 5 / 20 / 60 (ridge 40.0); in 2-D the gradient term's weight doesn't depend on ℓ. I renamed it `test_smoothness_prior_reduces_curvature_roughness`; it now asserts that every ℓ gives under half the ridge's fitted curvature.
- **Invalid-penalty-matrix test:** unchanged. The public `fit_poisson_regressions` still checks positive semidefiniteness; it now calls a private `_fit_poisson_regressions`, which `fit_prepared_rate_maps` uses with the matrix checked once at build time.
- **Eigenmode diagonal test:** it now compares against a finite-volume reference written inside the test.

## Docs
- The module, function and parameter docstrings now state that `log_rate_prior_std` is the marginal SD only in the bulk, and is larger near walls, in corners and in corridors narrower than ℓ.
- They state that ℓ = 1/κ and that the correlation falls to about 0.13 at √(8ν)·ℓ (3.5ℓ in 1-D, 2.8ℓ in 2-D).
- The "posterior mode under Normal(0, (2P)^-1)" wording now describes an improper prior.
- The CHANGELOG has the evidence above. The comparison with the old finite-volume construction is in the commit message of `62bdcf44`, not the CHANGELOG, since that version was never released.

## Open — decisions for you
- **Overshoot in unvisited bins (affects which ℓ to evaluate):**
  - At fixed `log_rate_prior_std`, a longer ℓ weakens the amplitude term (ℓ^{−d}∫f²). Unvisited bins then take the smooth continuation of nearby fields instead of returning to baseline.
  - Simulated 50 cm box, one 9 cm field of 10 Hz, 60 s, 21 of 88 bins visited: the fitted peak was 14.7 / 23.6 / 32.1 Hz at ℓ = 5 / 20 / 60, in bins with zero occupancy where the true rate is about 6 Hz. The ridge peaks at 11.1 Hz in a visited bin.
  - In visited bins the prior helps: median |log error| falls from 0.25 (ridge) to 0.19 at ℓ = 60.
  - This matters for non-local decoding, which scores every bin. Options: smaller ℓ, a smaller `log_rate_prior_std` when ℓ is large, or a separate amplitude term. I didn't change anything; it's documented in the CHANGELOG.
- **REML:** not added. Choosing ℓ and σ jointly would address the trade-off above.
- **Track-graph junctions:** the penalty doesn't charge for a kink at a junction through the Laplacian term, only through the gradient term.
- **Ridge floor:** still scaled from the bin-centre ridge. At 1e-6 its effect on bin-size dependence is negligible.
