# Diagnosis: why "Test latest dependencies" fails on main's code under JAX 0.12.1

Status: NEEDS_DECISION. No source or test edits, no commits, no branch. The worktree `mrf-main` (detached at 23369aa3) is clean, and the runs left no new files in it.

Scripts, logs and outputs are in `.claude/docs/plans/module-review-fixes/scratch/diagnose-latest-dependencies-ci/work/`. Two scratch environments are next to it:
- `venv-latest`: CI's exact latest-deps set from the pr-234 log (jax/jaxlib 0.12.1, numpy 2.5.5, scipy 1.18.1, cloudpickle 3.1.3, narwhals 2.29.0, the other 40 pins unchanged), CPython 3.13 arm64.
- `venv-jax0120`: main's passing 2026-11-16 set (jax/jaxlib 0.12.0.1, cloudpickle 3.1.2, narwhals 2.28.0).

Main's code ran in both through `PYTHONPATH=<worktree>/src:<worktree>`, with `NLD_TEST_JAX_CACHE=0`, `-p no:cacheprovider` and `PYTHONDONTWRITEBYTECODE=1`, so nothing was written into the worktree. The worktree's own `.venv` (JAX 0.9.0, numpy 2.4.1, scipy 1.17.0) ran through `uv run --no-sync`. Every run printed a package path inside the worktree. Each run took under 2 minutes and well under 4 GB of memory.

From the logs: the latest-deps job ran on Python 3.13.17 on ubuntu-26.04 in all eight logs. The only package differences between main's passing run and the seven failing runs are jax/jaxlib, cloudpickle and narwhals (the diffs of the `+ pkg==ver` lists are in `work/pkgs-*.txt`). All seven runs printed identical KDE mismatch numbers.

## 1. Reproduction

| Test | arm64, JAX 0.9.0 (lock) | arm64, JAX 0.12.0.1 | arm64, JAX 0.12.1 | CI x86, JAX 0.12.1 |
|---|---|---|---|---|
| 4 blocked-KDE tests (`test_kde_common.py`) | pass | pass | **fail** (128, 2, 201, 68 mismatches) | fail, 7 of 7 runs |
| cross-model fixture (`test_likelihood_cross_model.py`, 24 tests) | pass | (not run as tests; see section 3) | pass | 24 setup errors, 3 of 7 runs |

- **Failure 1 reproduces on arm64 bit for bit.** The printed ACTUAL/DESIRED values at the first mismatch index of each case equal CI's exactly (`kde_bounds.py` checks this: `matches_ci_printed_values: true` for all four). So the cause is architecture-independent and comes from the jax/jaxlib 0.12.0.1 → 0.12.1 change.
- **Failure 2 does not reproduce on arm64** under 0.9, 0.12.0.1 or 0.12.1. The fit's final gradients are bitwise identical in all three. It does reproduce, to the printed digit (1.753e-03), when the same problem's rows are summed in another order (section 3).

## 2. Failure 1: blocked vs direct KDE

### Mechanism (confirmed)

`kde` ends in a `(1 x n_samples) @ (n_samples x n_rows)` dot. The compiled HLO (`kde_hlo.py`, outputs `kde-hlo-jax*.txt`):
- JAX 0.9.0 and 0.12.0.1: a native XLA `dot` at every row count from 1 to 300.
- JAX 0.12.1: a native `dot` for 1 to 100 rows, but a `__ynn_fusion` (YNNPACK) for 128 rows or more.

The tests compare a direct call (300 or 1,000 rows, so YNNPACK under 0.12.1) with blocks of 64 or 32 rows (native dot). In every version the kernel matrix entries agree bitwise between the full and block shapes (`kernel_bits_equal: true`), so the whole difference is the order of the n-term sum.

`XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-individual_dot` puts the 300-row dot back on the native emitter, and blocked and direct then agree bitwise (`ynn_flag_probe.py`). The flag's help text in jaxlib 0.12.1 still says "the default list is currently empty", but the probe shows that `individual_dot` is on by default in this build.

`log_kde` fails for the same reason. Its `precision=HIGHEST` does not change which kernel is used.

### Accuracy against float64 (`kde_accuracy.py`, `kde-accuracy-table.txt`)

The reference is the same float32 inputs evaluated in float64 NumPy. Errors are in units of u = 2^-24 = 5.96e-8, relative to the density for `kde` and absolute in log space for `log_kde`.

| JAX | case (n samples) | direct: max / p95 | blocked: max / p95 | \|blocked − direct\| max |
|---|---|---|---|---|
| 0.9.0 | rows_bounded kde (5000) | 74.3 / 42.9 | 74.3 / 42.9 | 0 (bitwise) |
| 0.9.0 | many_blocks kde (2000) | 3.4 / 2.3 | 3.4 / 2.3 | 0 |
| 0.12.0.1 | rows_bounded kde | 74.3 / 42.9 | 74.3 / 42.9 | 0 |
| 0.12.0.1 | many_blocks kde | 46.8 / 25.5 | 46.8 / 25.5 | 0 |
| 0.12.1 | rows_bounded kde | **7.8** / 4.9 | 74.3 / 42.9 | 72.1 (4.30e-6 rel) |
| 0.12.1 | rows_bounded log_kde | 11.4 / 6.9 | 70.1 / 40.5 | 72 (4.29e-6 abs) |
| 0.12.1 | many_blocks kde | **9.8** / 6.1 | 45.0 / 24.8 | 41.9 (2.50e-6 rel) |
| 0.12.1 | many_blocks log_kde | 15.1 / 8.6 | 42.7 / 28.2 | 40 (2.38e-6 abs) |

- Neither path got worse. Under 0.12.1 the direct path became about 10x more accurate (YNNPACK), while the blocked path kept the accuracy every earlier version had for both paths.
- Both paths are within float32 rounding of the n-term sums they compute. The blocked error peaks at 1.05·√n·u, with a standard deviation of about 0.31·√n·u in both cases (from the median and p95). Sequential accumulation of positive terms predicts √n·u/3 = 0.33·√n·u: the error is Σ_k δ_k S_k with S_k ≈ (k/n)·S and Var δ = u²/3. The worst-case bound γ_n ≈ n·u is 100x larger than either path's error.

### Error bound for the comparison (`kde_bounds.py`, `kde-bounds-jax0121.txt`)

Notation: entry j is d_j = S_j / W, with S_j = Σ_i t_ij, t_ij = w_i K_ij ≥ 0 and W = Σ_i w_i. T_j = Σ_i |t_ij| / W, which equals d_j because every term is positive. Both paths compute identical K_ij and W, so only the dot and the final division differ.
- **Deterministic, any summation order** (Higham, *Accuracy and Stability*, eq. 3.5): |fl(S_j) − S_j| ≤ γ_n·Σ|t_ij|. So |blocked_j − direct_j| ≤ 2γ_n·T_j + 2u·|d_j|, which is 5.96e-4 relative at n = 5000.
- **Probabilistic** (independent, mean-zero roundings; Higham & Mary 2019, SIAM J. Sci. Comput. 41(5)): each dot's error is ≲ λ·√n·u·Σ|t_ij|. For the comparison: |blocked_j − direct_j| ≤ rtol·|direct_j| + 2λ·√n·u·T_j. With λ = 2 the extra term is **2·eps·√n·T_j**, i.e. PR #228's `2·eps·Σ|terms|` times √n.
- **Log space**: value = offset + log(mass) − log(total), so Δvalue ≈ Δmass/mass. The terms of mass are positive, so T_j = 1 and the bound is rtol·|value_j| + 2λ·√n·u (absolute). The rtol covers the final additions.

On CI's numbers (usage = max |Δ| / bound; above 1 fails):

| case | current rtol 1e-6 | PR #228 form: 1e-6 + 2eps·T | 1e-6 + 4√n·u·T (λ=2) | 1e-6 + 6√n·u·T (λ=3) | worst case 2γ_n·T |
|---|---|---|---|---|---|
| rows_bounded[False] | 4.30 (128 fail) | 3.47 (93 fail) | **0.24** | 0.16 | 0.007 |
| rows_bounded[True] | 1.17 (2) | 1.09 (2) | **0.20** | 0.14 | 0.007 |
| many_blocks[False] | 2.50 (201) | 2.02 (97) | **0.21** | 0.15 | 0.010 |
| many_blocks[True] | 1.85 (68) | 1.51 (46) | **0.19** | 0.14 | 0.010 |

- PR #228's constant does not transfer: it has no growth with the number of summed terms, and it was set for short operator rows.
- With the √n factor (λ = 2), CI's differences use at most 24% of the bound. At n = 5000 the bound adds 1.7e-5 relative, and at n = 2000 it adds 1.1e-5.
- The test keeps its power. Moving one evaluation row onto its neighbour's slot changes that value by a median of 29–36% (minimum 2.5e-5).
- Comparing each path with the float64 reference instead, at λ = 3 for one path plus 4u per unit of summed log-kernel size plus the final rounding, the blocked path uses 0.30–0.33 of that bound and the direct path 0.03–0.11.

### Options

| Option | Changes a tolerance? | What changes for users |
|---|---|---|
| A. Entrywise rounding tolerance on the comparison: rtol 1e-6 + 2·eps·√n·T_j (log: + 2·eps·√n), T_j from the inputs in float64, using PR #228's `assert_within` helper style | **Yes** (test tolerance, loosened by the √n rounding term) | Nothing |
| B. Compare each path with a float64 NumPy reference at one path's √n bound | **Yes** (replaces the comparison tolerance) | Nothing |
| C. Set `XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-individual_dot` in tests/conftest.py | No | Nothing, but the tests would then run a kernel configuration users do not get. The flag is experimental, and whether older jaxlib (the lowest-deps job's 0.6.2) accepts it is unverified. |
| D. Change `kde`/`log_kde` so every block shape uses the same dot (e.g. pad blocks to 128 columns) | No | KDE values move by up to ~4e-6 relative. This couples the code to an XLA heuristic that can change in any release. |
| E. Smaller fixture (n small enough that √n·u fits in 1e-6, about 270 samples) | No | Nothing. This is tuning the data to the tolerance and would break again with the next kernel change. |

**Recommendation: A**, with λ = 2 (an extra 2·eps·√n·T_j, which leaves a margin of 4x or more on CI). The test's claim is that blocking does not change the KDE beyond rounding, which is a two-paths-agree claim, so the constraints allow it. A states that claim at the rounding scale the sums actually have. B is equally sound if the maintainer prefers an independent reference. Both change a test tolerance and need approval.

## 3. Failure 2: the cross-model GLM warning

### Convergence criterion (sorted_spikes_glm.py:972–980, 1184–1273)

- The optimizer works on the penalized negative log likelihood divided by the total exposure, so gradients are per second of exposure. It takes damped Newton steps, with the sums over rows in float32 on the device and the Newton solve in float64 on the host.
- A cell stops when one of these happens:
  - the inf-norm of its gradient falls below `GLM_GRADIENT_TOL = 1e-5` (absolute, scaled only by the exposure);
  - none of `_GLM_MAX_STEP_HALVINGS = 30` halvings satisfies the Armijo test (c = 1e-4) on the float32 loss;
  - it has taken `GLM_MAX_NEWTON_STEPS = 50` steps.
- The warning fires when the final gradient inf-norm exceeds `GLM_CONVERGENCE_GRAD_TOL = 1e-3`. That is again absolute per second of exposure, with no scaling by the curvature or by the loss's size. Its comment says it sits "well above GLM_GRADIENT_TOL ... so stopping at the precision limit does not warn".

### Why cell 1 stops at 1.75e-3 (`glm_diagnose.py`, `glm-diagnose-jax0121.json`)

The fixture's problem has 200 aggregated rows, 15 coefficients, 1.005 s of exposure, 20 spikes per cell and l2_penalty 0.0984. The clusterless mark GLM in the same fixture fits a bitwise-identical Poisson problem, so it would warn too.

- **The line search stalls at the float32 precision of the loss.** It is not the iteration limit, and it is not poor conditioning. Cell 1's Hessian has eigenvalues 0.27–21.5 (condition 79; cells 0 and 2 are 85 and 81).
- Newton log for cell 1 (local order): gradient 3.14, 14.0, 2.89, 0.26, 3.5e-3, then 2.6e-6, so it converges at step 5. At step 4 (gradient 3.5e-3), half the Newton decrement, i.e. the loss decrease the step can deliver, is **9.6e-7**. The float32 loss has a rounding error with standard deviation **3.8e-6** (max 1.0e-5) over 40 row orders, about eps × Σ|terms| = 1.1e-5. The float32 change across the step has a standard deviation of 4.7e-6, 5x the true decrease, and float32 sees a decrease in only 22 of 40 orders.
- When float32 misses the decrease, all 30 halvings fail. Halving shrinks the true decrease along with the step but leaves the rounding the same. The cell then stops with "no step lowers the loss" at step 4–7 of 50.
- **Row orders as a stand-in for other CPUs.** Permuting the fit rows changes only the float32 summation order. Over 40 permutations, cell 1 ends above 1e-3 in **17 of 40**, and some cell does in 19 of 40. Cell 1's final gradient quantiles are 10% 7.9e-7, 50% 6.9e-4, 90% 3.5e-3. Two orders end at exactly **1.753e-3**, CI's printed value. Cell 2 reaches up to 1.28e-2 in some orders.
- **Which CI factor flips it is unknown.** The GLM sums compile to the same YNNPACK fusions under 0.12.0.1 and 0.12.1 on arm64 (`glm-hlo-*.txt`), and YNNPACK's x86 micro-kernels can depend on the CPU's instruction set. The three failing runs were the faster ones (30–37 min), but main's passing 0.12.0.1 run was also fast (35 min). From the logs I cannot separate the runner hardware from the 0.12.0.1 → 0.12.1 change. Checking would need an x86 machine, which I did not use.

### Is the stalled solution accurate? (float64 Newton solve to a gradient of 1e-13)

- At CI's 1.753e-3 stop: max |Δ log-rate| over the fit rows is **6.0e-4 nats** (0.06% in rate). The remaining loss decrease is 2.4e-7 nats per second.
- The worst stall over all orders and cells is 1.6e-3 nats (3.5e-3 gradient: 1.2e-3 nats).
- For scale, the statistical standard error of a log-rate from 20 spikes is about 0.22 nats. The stalled fits are accurate, so the warning here is a false positive.
- The converged local fit (2.6e-6) is within 7.8e-7 nats of float64.

### Is the fixture realistic?

The cell is not degenerate. All three cells are alike, with rates 0.8–64 Hz and well-conditioned Hessians, and cell 1 is not special. The fixture is small (1 s of exposure) and fires fast (the loss is about 95 nats/s of summed |terms|), which puts its float32 precision floor near the 1e-3 threshold. The fixture's own comment records that float64 inputs already tipped it into warning; I confirmed this locally: 3.48e-3 for cell 1 with float64 inputs (`glm-float64-inputs-jax0121.txt`). Whether real recordings stall above 1e-3 was not measured here; it would need a real-size fit.

### x64

It does not help. `fit_poisson_regressions` casts the design, counts, exposure and coefficients to float32, so the device sums are float32 either way. With x64 on (JAX 0.12.1), 14 of 40 orders still end above 1e-3 (17 of 40 without), and the local default order passes in both.

### Prototype of a root fix (scratch only, `glm_difference_linesearch.py`)

The prototype runs the Armijo test on a float32 sum of per-row loss differences, y·Δlog-rate − w·Δrate. It computes Δη = X·step directly and Δrate as rate·expm1(Δη), so the rounding scales with the change rather than with the loss.
- Same 40 orders: **all cells in all 40 orders reach the 1e-5 gradient tolerance** (max 9.2e-6). None stops on the line search.
- Worst log-rate error against float64 drops from 1.6e-3 to **1.7e-6 nats**.

### Options

| Option | Changes a tolerance or convergence criterion? | What changes for users |
|---|---|---|
| 1. Targeted `pytest.mark.filterwarnings` on the cross-model module for this message, with the reason | No | Nothing. Users can still get the false warning. |
| 2. Different fixture (other seed, lower rates, float32 trick) | No | Nothing. This is tuning: 42% of summation orders warn on today's fixture, and a replacement would have to be shown to pass across many orders. |
| 3. More Newton steps or halvings | **Yes** (iteration limits) | Nothing useful. The stall happens at step 4–7 of 50, and more halvings cannot resolve a decrease below the loss's rounding. |
| 4. Scaled warning criterion, e.g. warn only when half the Newton decrement exceeds the loss's float32 rounding scale (eps·Σ\|terms\|/W), or when the fit hit max steps or went non-finite | **Yes** (warning criterion) | Fewer false "may not have converged" warnings; fitted values unchanged. |
| 5. Raise `GLM_CONVERGENCE_GRAD_TOL` (would need > 1.3e-2 here) | **Yes** | Weaker detection of genuinely unconverged fits. Not recommended. |
| 6. Root fix: line search on per-row differences (prototype above) | No tolerance value changes. The optimizer's acceptance test changes. | Fits that stalled now converge to `GLM_GRADIENT_TOL`, so results move toward the optimum: in this fixture by up to 1.6e-3 nats in log-rate, and fits become reproducible across CPUs. It applies to the sorted GLM, the clusterless mark GLM and every other `fit_poisson_regressions` caller. It needs numerical validation and the golden-regression check, which may move. |

**Recommendation: 6** as its own task, with maintainer approval because GLM results move. If CI must go green before that lands, add 1 as a stopgap, with a reason that cites the precision stall, and remove it in the same PR as 6.

## Commits, tests

None. This task makes no commits and adds no tests.

## Not done

- x86 reproduction of failure 2 and identification of the CI factor (hardware vs 0.12.1). This machine is arm64. Using breeze/zephyr's x86 CPUs would answer it, but that was outside this task.
- Real-recording check of how often GLM fits stall above 1e-3. That needs a realistic-size run, which the constraints rule out.

## Concerns

- The probabilistic √n bound is a rounding model, not a guarantee. It fits the measured errors (σ ≈ 0.31·√n·u against the predicted 0.33), and the deterministic bound (2γ_n) has 100x headroom but is too loose to test anything.
- I cite Higham & Mary (2019) for the λ·√n·u form from memory. The derivation above stands on its own, but check the paper before quoting it in a docstring.

## Unrelated observations

- `block_kde`'s default `block_size=100` is below 0.12.1's 128-column YNNPACK cutoff, so users' blocked KDEs use the native dot (typical error √n·u/3: about 1.7e-5 relative at 700k occupancy samples), while large unblocked calls use YNNPACK. This has no practical effect, but blocked and unblocked KDE results now differ by shape under 0.12.1.
- The 1-D many_blocks case was 3.4u under JAX 0.9 and 46.8u under 0.12.0.1, so XLA's dot accuracy for this shape already changed once before.
