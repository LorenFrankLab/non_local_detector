# Handoff: the GLM line search accepts a step on the summed per-row change of the loss

Status: DONE. Branch `fix/glm-line-search-row-differences` in worktree `mrf-main`, two commits on `test/latest-jax-tolerances` (2919cbb0). Head is `fc46c11f`. The worktree is clean.

Scratch (scripts, logs, JSON): `.claude/docs/plans/module-review-fixes/scratch/glm-line-search-row-differences/`. Every run printed a package path inside the worktree. `run_project.sh` uses JAX 0.9.0 (`uv run --no-sync`). `run_latest.sh` uses `venv-latest`: JAX 0.12.1, numpy 2.5.5, scipy 1.18.1, the CI latest set.

## Commits

1. `b0952e5a` **fix(glm): accept a Newton step on the summed per-row change of the loss**
   - `sorted_spikes_glm.py`:
     - New jitted `_poisson_data_change_sums` (line 1059). Per cell, it sums `y * log_change - w * rate_change` over row blocks, with the same block loop as `_poisson_regression_sums`.
       - Where the rate is above the floor before and after the step: `log_change = X @ step`, computed directly, and `rate_change = rate * expm1(X @ step)`.
       - Where a floor is involved: the plain difference of the floored values. Floor tests use `exp(eta) > rate_floor`, as the gradient does.
     - In `fit_poisson_regressions` (line 1143), the inner `loss_change` adds the penalty's change in float64: `l2 * sum(penalized * step * (2 beta + step))`. The Armijo test (line 1344) is now `isfinite(change) & (change <= 1e-4 * step * slope)`. It used to compare `candidate_loss <= loss + 1e-4 * step * slope` on two float32 totals.
     - `GLM_GRADIENT_TOL`, `GLM_MAX_NEWTON_STEPS`, `_GLM_MAX_STEP_HALVINGS`, the 1e-4 and `GLM_CONVERGENCE_GRAD_TOL` are unchanged.
     - The `derivatives=False` path of `_poisson_regression_sums` had no caller left. I removed it: the function always returns `(data, gradient, hessian)`, and `evaluate` takes no flag.
     - The docstrings of `fit_poisson_regressions`, `evaluate` and `loss_change`, and the new function's, say what is compared and why.
   - `tests/likelihoods/test_sorted_spikes_glm.py`:
     - New `_poisson_optimum64` (line 277): float64 Newton to a gradient of 1e-12, with no rate floor. The test asserts the optimum's log-rates are more than 20 nats above the floor.
     - New `test_fit_converges_whatever_order_float32_sums_the_rows` (line 331), described under "Test added".
   - `CHANGELOG.md`: one "**Fixed (changes results):**" entry under "Numerical fixes", with the numbers below.
2. `fc46c11f` **test: fit the cross-model fixture without ignoring the GLM convergence warning**
   - Removes the previous task's `warnings.catch_warnings` filter and its comment from the `cross_model_data` fixture, with the `warnings` and `NumericalWarning` imports only it used. The fixture's fit call is back to `main`'s form.
   - Removes the previous task's CHANGELOG bullet about that filter. Both are unreleased, so the stopgap never ships.
   - The fixture's comment "with float64 inputs one cell's GLM fit stops just short of its gradient tolerance and warns" was made false by commit 1, so it now reads "Float32 inputs, the working precision.". The data are unchanged. Measured with `float64_inputs_check.py`: the old code warns with cell 1 at 3.482e-3 (`float64-inputs-before.txt`); the new code does not warn (`float64-inputs-after.txt`).

## Callers of the changed line search (how I checked)

- `git grep` over `src`, `tests`, `scripts`, `docs`, `benchmarks` and `notebooks` for `fit_poisson_regressions`, `fit_poisson_regression`, `_poisson_regression_sums`, `fit_rate_maps` and `_GLM_MAX_STEP_HALVINGS`. Other imports of `sorted_spikes_glm` (`likelihoods/__init__.py`, `model_format/_builtins.py`) take only classes and encoding functions.
- The line search lives only in `fit_poisson_regressions`. It is reached through:
  - `fit_poisson_regression` (one cell);
  - `fit_rate_maps` (sorted_spikes_glm.py:1442), which `fit_sorted_spikes_glm_encoding_model` (sorted_spikes_glm.py:1761) and the clusterless mark GLM (clusterless_mark_glm.py:640) call.
- So the mark GLM shares it. I confirmed this at runtime: the recording plugin caught mark-GLM fits in `test_clusterless_mark_glm.py` and `test_clusterless_mark_background.py`. The cross-model fixture's mark-GLM call is bitwise identical to its sorted call.
- The MRF's Newton/IRLS (`sorted_spikes_mrf.py`) and the transition fits (`_transition_estimation.py`, SciPy) are separate code and were not touched.

## Evidence

### 40-row-order experiment (`sweep_fit_orders.py`; the package's own fit, not a copy of its loop)

The problem is the cross-model fixture's GLM problem: 3 cells, 200 rows, 15 coefficients, 1.005 s of exposure. Rows are permuted with `default_rng(seed).permutation`, seeds 0–39. The "final gradient" is the package's own float32 gradient at the returned coefficients: same sums, blocks and padding (`record_glm_calls.final_gradient_norm`). The reference is a float64 Newton solve, reaching gradients of 1e-15 to 4e-14.

| | before (`before-sweep-{project,latest}.json`) | after (`final-sweep-{project,latest}.json`) |
|---|---|---|
| orders with some cell above 1e-5 | 34 / 40 | **0 / 40** |
| orders with cell 1 above 1e-3 | 17 / 40 (23 of 40 below, the brief's number) | 0 / 40 |
| orders that warned | 19 / 40 | 0 / 40 |
| largest final gradient, per cell | 6.7e-5, 3.5e-3, 1.3e-2 | **5.7e-6, 5.1e-6, 9.2e-6** |
| median final gradient, per cell | 2.4e-5, 6.9e-4, 7.5e-6 | 1.3e-6, 1.1e-6, 6.7e-6 |
| worst log-rate error vs float64 | 1.63e-3 nats | **1.77e-6 nats** |
| device passes per fit | mean 64.4, max 354 | 9 derivative + 7 change, every order |

- JAX 0.9.0 and 0.12.1 give bitwise the same numbers on this machine (arm64), as the diagnosis found.
- Cell 2's ~7e-6 final gradient is real, not float32 noise in the sum (`gradient_noise.py`). The float64 gradient at the same coefficients is 6.9e-6 (median) and 9.8e-6 (max). It comes from rounding the coefficients to float32: the Hessian times one ulp of a coefficient is about 5e-6. The old code had the same floor.

### Accuracy and change against the old code, all 98 recorded test-fixture fits (`replay_glm_calls.py`, `after-replay-project.{txt,json}`)

`record_glm_calls.py` (a pytest plugin) recorded every `fit_poisson_regressions` call on the old code: inputs, module constants, coefficients and final gradients. It ran over the GLM, mark-GLM and cross-model test files and `test_glm_open_field_persistence.py` (224 passed; `before-calls.pkl`). The replay refits each recorded input with the new code. The log-rate compared is `max(X @ beta, log floor)` over the fit rows. Five calls run no Newton step (zero exposure, the NaN design, `GLM_MAX_NEWTON_STEPS = 0`) and are left out.

| group | calls | max log-rate change, new vs old | worst error vs float64, old → new | cells above 1e-5, old → new |
|---|---|---|---|---|
| converged on the old code without stalling | 46 | **1.6e-6 nats** (44 bit-identical) | 1.43e-3 → 1.43e-3 | 0 → 0 |
| stalled on the old code (some cell above 1e-5) | 47 | 9.3e-3 nats | **9.3e-3 → 3.1e-4** | 47 calls → 0 |
| cross-model fixture, default order | 2 | 1.8e-5 nats | 1.8e-5 → 1.2e-6 | 2 → 0 |

- **Unchanged where they should be.** 44 of the 46 fits that never stalled are bitwise identical. The other two move by 1.3e-6 nats (record 23, `test_unsupported_basis_function_stays_at_zero`) and 1.6e-6 nats (record 30, `test_explicit_l2_penalty_overrides_the_prior`), a few float32 ulps of log-rates near 4. In both, every cell was below 1e-5 before and after.
- **Changes are toward float64.** The largest change is 9.3e-3 nats, in `test_detector_em_refits_the_encoding_with_posterior` (mark GLM): its error goes from 9.3e-3 to 1.1e-4. This is more than the 1.6e-3 the brief expected, because that fit stalled at a gradient of 2.3e-4 on a weakly conditioned problem.
- The largest error left, 3.1e-4, is the `TestBatchedPoissonRegression` problem. Its single-cell fit that never stalled (record 14) has the same 3.05e-4.
- Record 72 (1.43e-3, converged and unchanged) is ill-conditioned: smallest Hessian eigenvalue 1.6e-3, and the first-order bound at a gradient of 1e-5 is 6.4e-3 nats. The float64 reference reached 3.6e-16 there, so the error is the gradient tolerance's resolution, not the reference.
- Warnings: four convergence warnings in the default orders (records 27, 28, 29: `TestLogRatePrior`; 52: `test_natural_spline_boundaries_are_the_physical_track_ends`) are gone. The only warnings left are the two tests that provoke one (zero Newton steps, NaN design) and the singular-system warning.
- Peak memory of the replay was 3.3 GB, almost all the float64 reference on the 75,000-row problem; one process.

### Speed (`time_fits.py`, best of 3 after compiling, `time-fits-project.txt`)

| problem | old | new |
|---|---|---|
| 75,000 × 148, 12 cells (binned fit test) | 1.263 s | 0.842 s |
| 10,079 × 148, 12 cells | 0.292 s | 0.100 s |
| 5,766 × 150, 4 cells (2-D open field) | 0.031 / 0.095 s | 0.019 / 0.018 s |
| 200 × 15, 3 cells (cross-model) | 0.003 s | 0.001 s |

The number of compiled functions per shape is the same: before, `_poisson_regression_sums` compiled with `derivatives` True and False; now it compiles once plus `_poisson_data_change_sums` once.

### The stopgap is gone

`sweep_glm_orders.sh` with `permute_glm_rows.py` runs the cross-model module once per row order, seeds 0–39, now without the filter. I confirmed the plugin loads: seed 35 prints "rows permuted with seed 35".
- Project environment: **40 of 40 orders give 24 passed** (`after-sweep-cross-model-project.txt`).
- `venv-latest`: **40 of 40 orders give 24 passed** (`after-sweep-cross-model-latest.txt`).
- The default order passes in both (`after-cross-model-default-*.log`).
- Before the fix, without the filter, 19 of 40 orders gave 24 setup errors under `venv-latest`: the previous task's `scratch/latest-jax-test-tolerances/before-sweep-latest.txt`, with seeds 35 and 28 also checked in the project environment.

## Test added and how it fails

`test_fit_converges_whatever_order_float32_sums_the_rows` (unit):
- It captures the encoding fit's Poisson problem with a spy on `fit_poisson_regressions`, using the existing fixtures `line_env_100cm` and `simple_spike_data` with `emission_knot_spacing=5.0`: 100 rows, 20 coefficients, 3 cells, 10 spikes each, about 1 s of exposure. This is exactly the problem of `TestLogRatePrior`'s first case (record 26; `test_problem_old_vs_new.py` checks the arrays are equal). That case already stalled and warned in other parametrizations, and its test filters the warning. I did not pick a seed.
- It refits the problem in row orders seeds 0–19, with warnings as errors, and asserts each order's log-rates are within 3e-4 nats of `_poisson_optimum64`.
  - The tolerance is about twice the first-order bound for a fit stopped exactly at `GLM_GRADIENT_TOL`: 1e-5 × max_i ‖H⁻¹x_i‖₁ = 1.7e-4 nats (`tolerance_bound.py`).
  - After the fix the worst error is 1.0e-6, so the margin is 300×.
- **Before the fix (RED), seen twice** (first draft, then the final test with the base module swapped in and restored byte-identical; `red-final-test-project.log`):
  `NumericalWarning: GLM Poisson regression may not have converged for 1 of 3 cells (indices [2]): largest final gradient inf-norm 2.114e-03 vs tolerance 1.0e-03`.
  Each assertion fails the old code on its own (`test-problem-old-vs-new.txt`): 13 of the 20 orders warn, and 15 of 20 are more than 3e-4 nats off (worst 1.1e-3). On any CPU, passing all 20 by chance is very unlikely.
- At that stall the next Newton step would lower the loss by 8.3e-7 per second. The loss total's rounding scale, eps × Σ|terms| / W, is 5.4e-6 per second, and its float32 ulp / W is 3.8e-6. The docstring quotes these numbers.
- **After (GREEN):** passes in both environments, 0 of 20 warn, worst error 1.0e-6.

## Validation (last runs, on `fc46c11f`)

- Targeted (the GLM files, mark-GLM files, `test_glm_open_field_persistence.py`, cross-model, golden regression, stored-artifact compatibility): **490 passed** in the project environment (`final-targeted-project.log`) and **490 passed** under `venv-latest` (`final-targeted-latest.log`).
- Whole suite once, in six pieces with a raised timeout (`suite-*.log`), no other Python of mine running:
  - likelihoods a–k: 1228 passed;
  - likelihoods l–z: 840 passed;
  - models: 2388 passed, 5 skipped;
  - core, transitions, environment: 1488 passed, 2 skipped;
  - model_checking, model_format, integration, visualization: 898 passed;
  - top-level: 481 passed, 20 skipped.
  - Total 7323 passed and 27 skipped, which equals the 7350 tests collected. No failures.
- Protected tests: `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass unchanged. Neither one exercises the GLM (no `glm` anywhere in either file), so they cannot detect this change. The GLM effect is measured above instead.
- Code quality: `ruff check src/ tests/`: all checks passed. `ruff format --check src/ tests/`: 343 files already formatted. `mypy`: no issues in 93 source files.
- `uvx numpydoc lint`: only the repo's house-style codes (RT02, SA01, EX01, ES01, GL08 on inner functions). The one real finding, RT03 on `evaluate`'s returns, is fixed.

## Not done

- Nothing in the brief is left undone.
- An x86 run was not done (this machine is arm64). Row permutations stand in for other CPUs' summation orders, as in the diagnosis.

## Concerns

- **Float32 coefficient floor.** `GLM_GRADIENT_TOL` = 1e-5 sits just above the gradient floor set by rounding the coefficients to float32 (Hessian × ulp of β). On the fixture that floor is about 5e-6, and cell 2 ends at 6.7e-6 (median).
  - On a problem with larger curvature per second of exposure (higher rates), the floor could exceed 1e-5. With an accurate step test, a fit there could keep taking accepted Newton steps that barely move the float32 coefficients, up to `GLM_MAX_NEWTON_STEPS`, where the old code would have stalled at once.
  - The gradient there would still be far below the warning's 1e-3. None of the 93 replayed fits showed this: all stop on the gradient criterion, at most 9.9e-6.
  - The floor is not new: the old code evaluated at the same float32 coefficients.
- The test's 3e-4 tolerance is loose compared with the fixed fit's 1e-6 error. It is set by the gradient tolerance's first-order bound, so a correct fit on another CPU cannot fail it. It still catches the old line search in 15 of 20 orders, on top of the 13 warnings.
- The brief's "23 of 40 before" matches the count of orders where cell 1 stays below the 1e-3 warning threshold. By `GLM_GRADIENT_TOL` itself, only 6 of 40 orders brought every cell to 1e-5 before.

## Unrelated observations (not changed)

- Three other tests filter the same convergence warning, with a reason about "loose solver settings" or platform-dependent convergence:
  - `TestLogRatePrior.test_prior_sets_the_log_rate_sd_at_the_bins` (test_sorted_spikes_glm.py:486);
  - `test_natural_spline_boundaries_are_the_physical_track_ends` (test_glm_environment_spline.py:75);
  - the module marks of `test_algorithm_contract.py:61`.
  Their default-order fits no longer warn, so the filters may now be removable. That is outside this brief.
- `GLM_GRADIENT_TOL` is absolute per second of exposure and does not scale with curvature. Ill-conditioned fits keep log-rate errors up to about 1.4e-3 nats at the tolerance (record 72, mark-GLM track-graph seam test; bound 6.4e-3).
- Review finding `likelihoods-sorted.md` E8 (every evaluation covers all cells, including stopped ones) still applies. The new change sums also run over all cells, with zero steps for the others.
- `docs/performance_artifacts/em/real-track/glm-track-full.json` records `"jit(_poisson_regression_sums)": 2` compiles. With this change that would be one compile of it plus one of `_poisson_data_change_sums`. It is a recorded artifact, not regenerated.
- `TestBatchedPoissonRegression`'s docstrings explain platform-dependent stopping points ("coefficients differed by up to 1.8e-4 on a Linux CI runner"). Part of that was probably this stall: its fits stalled above 1e-5 in 38 of 40 orders before. The tests' tolerances were not touched.

## Fix round

Base `fc46c11f`, head `b8b3c137`: one commit, **fix(glm): keep the coefficients float32 and judge each step after rounding**. The worktree is clean. Scripts, logs and JSON are in `scratch/glm-line-search-row-differences/fix-round/`. To run other code without touching the worktree, `git archive` copies of `src/` sit there: `base-checkout` (2919cbb0, `test/latest-jax-tolerances`) and `branch-checkout` (fc46c11f). Each was run with `PYTHONPATH=<copy>/src`, and every run printed the package path it used. All runs are on arm64 and JAX 0.9.0 unless they say `venv-latest`.

Where this round's numbers differ from the sections above (bit-identical fits, worst errors, pass counts, timings), this round's numbers are current.

### Blocking: the step test cannot see the float32 coefficient limit. Confirmed and fixed.

**Reproduced.**
- The reviewer's command on the branch (`high-rate-branch.txt`) never reached 51 passes at 20–200 Hz. The most was 18 `_poisson_regression_sums` passes (200 Hz, seed 2).
  - The base took 9 to 281 passes (`high-rate-base.txt`). The base evaluates the loss with the same function, so its counts include loss passes.
  - So the check as written showed no run to the limit.
- A trace of those fits (`trace_high_rate.py`, `trace-high-rate-branch.txt`) shows the mechanism at work.
  - At 100–200 Hz the gradient floor from rounding the float64 optimum, |H|·ulp(β*)/2, is 3.5e-5 to 9.3e-5, above 1e-5.
  - The branch accepts every step. The iterates wander around the optimum, and a fit stops only when some float32 point happens to fall below 1e-5.
- At higher rates (`count_passes.py`; `count-passes-branch.txt`, `count-passes-base.txt`), the branch ran to `GLM_MAX_NEWTON_STEPS`: 51 gradient passes and 50 change passes.
  - It did so in 2 of 10 fits at 500 Hz, 9 of 10 at 1000 Hz and 9 of 10 at 2000 Hz.
  - One fit at 2000 Hz ended at 1.17e-3 and warned, a false warning.
- An intercept-only cell shows it most simply (`intercept_only_steps.py`, `intercept-only-branch.txt`).
  - Set-up: 400 rows, the optimum placed a quarter of a float32 spacing above a float32 value, 3 seeds × 10 row orders per rate.
  - The branch ran 50 Newton steps in 110 of 120 fits, already at 100 Hz. The other 10 started below 1e-5.
  - At 400 Hz it often ended at the farther float32 value. At 3000 Hz, seed 2, it ended there with a gradient of 2.3e-3 and warned.

**Fix (the reviewer's suggestion).**
- The host coefficients stay float32 values. The starting intercept is rounded.
- Each trial is `float32(c + step·d) − c`, and an accepted cell takes that rounded candidate.
- A step that rounds to no change has a change of exactly 0, so it is rejected.
- `GLM_GRADIENT_TOL`, the iteration limits, the Armijo constant and the warning threshold are unchanged.

**Alternative tried and rejected** (`proto-b-checkout`, `count-passes-proto-b.txt`).
- It kept the float64 host and measured only the data change between the two float32 points `evaluate` sees, with the penalty change in float64.
- It is worse: up to 849 change passes, and 50 Newton steps at 1000 Hz.
- The reason: a step below the spacing changes only the float64 penalty, which can satisfy Armijo by itself. The host then drifts, as on the branch.

**Test, written first:** `test_fit_stops_where_no_float32_step_lowers_the_objective` (unit).
- The problem is an intercept-only cell at 1000 Hz. Its optimum lies 0.2518 spacings above `below = float32(log 1000)` by construction (exposure chosen in float64, then rounded).
- Preconditions, from the closed form: the gradient is 1.2e-4 at `below` and 3.6e-4 at the next float32 value, both above 5 × `GLM_GRADIENT_TOL`.
- It asserts that the fit takes fewer than `GLM_MAX_NEWTON_STEPS` Newton steps, counted with a spy on `_poisson_regression_sums`, and that it returns `below`, the float32 intercept nearest the optimum.
- It relies on pytest's global warning filter and has no `simplefilter("error")`.
- **RED** on the branch source (`red-final-test-branch.log`): `assert 50 < 50`.
- **GREEN** after the fix: 1 Newton step. Over all 120 intercept-only fits (100–3000 Hz) the fix takes at most 1 step and ends at `below` every time (`intercept-only-fixed.txt`, identical to the prototype).
- Margins against another CPU's float32 `exp`:
  - On this machine `jnp.exp` at `below` is off by 2.6e-8 relative, 0.44 float32 ulp. That moves the device's optimum to 0.20 spacings.
  - Ending at the other value would need an `exp` error of about 2 ulps in the wrong direction.

**After the fix:**

| check | branch (fc46c11f) | fixed (b8b3c137) | evidence |
|---|---|---|---|
| reviewer's command, 20–200 Hz | at most 18 gradient passes | at most 8 gradient passes (up to 36 change passes where a cell stops at the limit) | `high-rate-fixed.txt` |
| one cell, 20–2000 Hz, 10 seeds each: fits reaching 50 steps | 20 / 70 | **0 / 70** (at most 22 steps) | `high-rate-accuracy-{branch,fixed}.txt` |
| same: fits that warned | 1 / 70 | 0 / 70 (base: 24 / 70) | same |
| same: fits stopping above 1e-5 | 20 (all at the limit) | 26, at the float32 limit: 1, 3, 5, 7 and 10 of 10 at 100, 200, 500, 1000 and 2000 Hz; largest gradient 3.0e-4 | same |
| same: worst log-rate error vs float64 | 7.3e-7 nats | 5.4e-7 nats (base: 2.6e-3) | same |
| cross-model fixture, 40 orders (JAX 0.9.0 = 0.12.1 bitwise) | every cell below 1e-5, largest 9.2e-6; error 1.8e-6 | every cell below 1e-5, largest **9.8e-6**; error 1.7e-6; 7 + 7 passes | `sweep-fixed-{project,latest}.{txt,json}` |
| cross-model module, 40 orders, no filter | — | 40 of 40 give 24 passed, in both environments | `sweep-cross-model-{project,latest}.txt` |
| 98 recorded fits: calls with a cell above 1e-5 | 0 | 0; no convergence warning (only the three provoked ones) | `replay-fixed.{txt,json}` |
| 46 never-stalled fits vs the old code | 44 bit-identical, at most 1.6e-6 nats | **7 bit-identical**, at most 3.2e-6 nats (record 23) | same |
| 47 stalled fits: worst error vs float64 | 3.05e-4 | 3.05e-4 (old code: 9.3e-3) | same |

- **The never-stalled fits move only by float32 rounding.** Rounding the iterates changes their path from the first step, so 39 of 46 are no longer bit-identical. The yardstick is how far the same fit moves when only its row order changes (`row_order_spread.py`, 5 orders per call, `row-order-spread-{branch,fixed}.txt`).
  - 38 of the 39 move less than that spread. The spread reaches 1.1e-5 nats on the branch code and 2.1e-5 on the fixed code.
  - The exception is record 9: 1.4e-7 nats against a spread of 7.1e-8, about one float32 spacing of its log rate.
  - Accuracy against float64 is unchanged: the worst never-stalled error is 1.43e-3 before and after (record 72). The error grew in 22 of the 46 calls and shrank in 17.
- **Time**, best of 3 (`time_fits_three.py`, `time-fits-three.txt`), base → branch → fixed:
  - 75,000×148, 12 cells: 1.266 → 0.853 → 0.867 s;
  - 10,079×148: 0.291 → 0.101 → 0.101 s;
  - 5,766×150, 4 cells: 0.032 / 0.093 → 0.019 / 0.019 → 0.019 / 0.018 s;
  - 200×15: 0.003 → 0.002 → 0.001 s;
  - a synthetic 20,000×41 problem, 8 cells at 20–1000 Hz: 0.088 → **0.092** (16 steps) → 0.073 s (12 steps).
  - So the branch was slower than the base on that synthetic problem, and the CHANGELOG's unconditional "is no slower" was not true for it. The CHANGELOG now limits the claim to the problems measured, adds the high-rate case, and gives the fixed numbers.

### Cannot-verify list

1. **High-rate check**, reviewer's command. Branch: no run reached 51 passes at 20–200 Hz (most 18). Base: 9–281 passes, loss passes included. A run to the limit appears only at 500 Hz and above, which the reviewer's command did not cover; the details are under Blocking. Fixed: at most 8 gradient passes. Files: `high-rate-{branch,base,fixed}.txt`.
2. **The two test modules on x86-64 Linux.** Not possible here: `uname -m` prints arm64. On arm64 the command gives **63 passed** (`cannot-verify-2.txt`). Row-order permutations stand in for other CPUs, as before:
   - the cross-model module passes in all 40 orders in both environments;
   - the new test's outcome rests on closed-form preconditions with 5× margins, not on summation order.
3. **CI code-quality commands:** `ruff check src/ tests/` gives "All checks passed!", `ruff format --check src/ tests/` gives "343 files already formatted", and `mypy` gives "Success: no issues found in 93 source files" (ruff 0.17.2; `quality.txt`).
4. **The fit's own passes on the cross-model problem**, reviewer's command: `{'_poisson_regression_sums': 7, '_poisson_data_change_sums': 7}` on both the branch and the fixed code (`cross-model-own-passes.txt`). That confirms minor finding 1.

### Minor findings

- **Pass counts inflated by the measurement script. Confirmed and fixed.**
  - The 40-order sweep, with counts recorded before `final_gradient_norm` (fix-round copy of `sweep_fit_orders.py`), gives 14 passes per fit on the branch (7 + 7) and on the fixed code.
  - For the base it gives a mean of 63.4 (63.425) and a maximum of 353 (`sweep-base.json`, `sweep-branch.json`).
  - The handoff's "9 derivative + 7 change" and "mean 64.4, max 354" above are wrong; the correct figures are these.
  - The CHANGELOG now says 14, against 63 and 353. Line 64 now says "none of them gives a convergence warning" (record 25 still gives its singular-system warning).
  - `b0952e5a`'s message cannot be amended without a rebase, which the constraints forbid, so the new commit's body records the correction.
- **`warnings.simplefilter("error")` in `test_fit_converges_whatever_order_float32_sums_the_rows`. The reasoning is right; declined.**
  - `simplefilter` inserts at the front of the filter list, so inside the block it overrides pyproject's `default:` entry for persistent-cache warnings.
  - The fix takes three lines: two `simplefilter` calls and an added `NumericalWarning` import. That is in a test this round does not otherwise change, and the rule allows a minor fix only as a one-line change.
  - The risk is low, as the reviewer says, and the same pattern is at line 264. The new test does not use the pattern.
- **No test covers the floor-crossing branches of `_poisson_data_change_sums`. Checked by a run; declined.**
  - `floor_crossing_check.py` (`floor-crossing-check.txt`) compares the device sum with the float64 difference of the floored data term `y·log(max(e^η, floor)) − w·max(e^η, floor)`. It covers all four cases (above→above, above→below, below→above, below→below), with 0 and 2 spikes per row and 64 rows each.
  - The two agree to at most 5.1e-8 of the terms' scale, and below→below gives exactly 0.
  - So the branches are correct. Adding the unit test is more than a one-line change, so it is left for a follow-up if wanted.

### Validation (on `b8b3c137`'s code)

- **Targeted runs:** the GLM files, mark-GLM files, `test_glm_open_field_persistence.py`, cross-model, golden regression and stored-artifact compatibility. **491 passed** in the project environment (`targeted-project.log`) and 491 under `venv-latest` (`targeted-latest.log`); 490 before plus the new test.
- **Whole suite once,** in six pieces, with no other Python of mine running:
  - likelihoods a–k: 1228 passed;
  - likelihoods l–z: 841 passed;
  - models: 2388 passed, 5 skipped;
  - core, transitions, environment: 1488 passed, 2 skipped;
  - checking, format, integration, visualization: 898 passed;
  - top level: 481 passed, 20 skipped.
  - In all 7324 passed and 27 skipped (`suite-*.log`), with no failures. `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass unchanged.
- **The test file after its last docstring edit:** 39 passed in both environments (`green-final-glm-file*.log`).

### Concerns

- **Fits now stop above 1e-5 at the float32 limit.** Where the float32 limit is above `GLM_GRADIENT_TOL`, the fixed fit stops above 1e-5 on the "no float32 step lowers the objective" exit, which the docstring describes. In the one-cell problem that was 1 of 10 fits at 100 Hz and 3 of 10 at 200 Hz. The branch instead wandered until some point fell below 1e-5. Accuracy is the same or better (5.4e-7 against 7.3e-7 nats), and every such gradient is below the warning's 1e-3 up to 2000 Hz.
- **The exit is not guaranteed where only it can stop a fit.** With `GLM_GRADIENT_TOL` monkeypatched to 0 (`zero_tolerance_steps.py`, `zero-tolerance-*.txt`), the fixed fit also reaches 50 steps on low-rate problems (0.5–20 Hz).
  - There a one-spacing step changes the objective by about as much as the float32 rounding of the change sum, so steps are accepted at random.
  - At the real tolerance those cells' float32 limit is below 1e-5, so the gradient test stops them first. None of the fixtures, replays or sweeps shows a run to the limit.
  - A firmer guarantee would need a new stopping rule, which the brief excludes.
- **Wasted change passes at the stopping step.** A cell that stops at the limit spends the remaining halvings on change passes whose rounded step is already zero: up to 30 cheap passes, as the old code did with its loss passes. Once a rounded step is zero, every smaller halving is zero too, because rounding is monotone. So an early exit would be exact, but it was not added, to keep this round to the finding.
