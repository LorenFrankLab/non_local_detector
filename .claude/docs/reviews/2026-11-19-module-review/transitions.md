# State transitions: continuous, discrete, estimation, structured operators, formula grammar: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `continuous_state_transitions.py`, `discrete_state_transitions.py`, `_transition_estimation.py`, `transition_operators.py`, `_formula_grammar.py` under `src/non_local_detector/`.

How this was checked. The five behaviour findings were each reproduced with a script run from the repository root with `uv run python <script>` (package confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`), against a plain NumPy float64 or SciPy reference, and then through a detector's `fit`/`predict`. The eight engineering findings were checked by reading the code, its callers and the tests; nothing was timed, so every performance effect size below is unmeasured. None of the thirteen is recorded in `CHANGELOG.md` [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in the open issues (31, 81, 139, 180, 181, 231, 232, 233) and PRs (105, 106, 229, 230).

Result: 11 confirmed, 2 partly confirmed, 0 refuted, 0 unverified. One medium correctness defect (B1); the rest are low except one medium test gap (E2).

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/`.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| transitions.B1 | correctness | confirmed | medium | [discrete_state_transitions.py:1237](src/non_local_detector/discrete_state_transitions.py#L1237) | With a no-intercept formula the configured matrix's logits multiply the first covariate column; `predict` and frozen rows use transitions that differ from `discrete_state_transitions_` by up to 0.5 in probability. |
| transitions.E2 | tests | confirmed | medium | [test_continuous_transitions.py:176](tests/transitions/test_continuous_transitions.py#L176) | The only value test of `RandomWalk(direction=...)` takes the allowed steps from the output it checks; swapping inward and outward passes every test. |
| transitions.E1 | performance | confirmed (mechanism; effect unmeasured) | low | [transition_operators.py:1009](src/non_local_detector/transition_operators.py#L1009) | `fused()` stores every Gaussian block up to 16 MiB dense on every backend; the threshold comes from A100 timings only. Whether it is slower on CPU was not measured. |
| transitions.B2 | contracts | confirmed | low | [discrete_state_transitions.py:1329](src/non_local_detector/discrete_state_transitions.py#L1329) | `DiscreteNonStationaryDiagonal`/`Custom` accept lists at construction and raise a bare `TypeError` at `fit`; the stationary classes accept the same lists. |
| transitions.B3 | contracts | confirmed | low | [_formula_grammar.py:398](src/non_local_detector/_formula_grammar.py#L398) | The grammar accepts `out=<covariate>`; a loaded formula overwrites the caller's covariate array in place (twice at fit, once at predict). |
| transitions.B4 | contracts | confirmed | low | [continuous_state_transitions.py:395](src/non_local_detector/continuous_state_transitions.py#L395) | A nonzero `movement_mean` on a Euclidean grid steps by +mean on main and by -mean in v0.6.9; the change (a15aedf5) has no CHANGELOG entry. |
| transitions.B5 | contracts | confirmed | low | [continuous_state_transitions.py:1264](src/non_local_detector/continuous_state_transitions.py#L1264) | `RandomWalkDirection1/2` ("only valid for 1D") build a flat-index triangle on a 2-D grid and a 2-D detector fits and decodes with it, no error. |
| transitions.E3 | tests | confirmed | low | [continuous_state_transitions.py:1202](src/non_local_detector/continuous_state_transitions.py#L1202) | No test compares `EmpiricalMovement(speedup>1)` with an independent value; an elementwise power passes every test. |
| transitions.E4 | performance | confirmed (mechanism; effect unmeasured) | low | [_transition_estimation.py:938](src/non_local_detector/_transition_estimation.py#L938) | Each covariate row fit recomputes four loss passes it already holds; a converged start also recomputes its Hessian in REML. |
| transitions.E5 | maintainability | partly confirmed | low | [_transition_estimation.py:108](src/non_local_detector/_transition_estimation.py#L108) | The four functions have no caller in `src`; the claim about the unfused operator products is wrong (a benchmark calls them and they implement the core protocol). |
| transitions.E6 | docs | confirmed | low | [continuous_state_transitions.py:280](src/non_local_detector/continuous_state_transitions.py#L280) | `estimate_movement_var` documents shape `(n_position_dim,)` and returns `np.cov`: `()` for 1-D, `(2, 2)` for 2-D. |
| transitions.E7 | performance | partly confirmed | low | [continuous_state_transitions.py:862](src/non_local_detector/continuous_state_transitions.py#L862) | A directional walk runs networkx Dijkstra from every bin to find a center the dense distance matrix already determines; once per fit or load, on a rarely used option. |
| transitions.E8 | maintainability | confirmed | low | [continuous_state_transitions.py:829](src/non_local_detector/continuous_state_transitions.py#L829) | The Euclidean fallback, the guard after it and the two raises in `_handle_with_track_graph` cannot be reached from any grid the package fits or restores. |

## Confirmed and partly confirmed findings

### transitions.B1 (medium, confirmed): no-intercept transition formula puts the intercept logits on the first covariate column

**What is wrong.** `_initial_nonstationary_transition` writes `centered_softmax_inverse(matrix)` into `coefficients[0]` whatever design column 0 is ([discrete_state_transitions.py:1237](src/non_local_detector/discrete_state_transitions.py#L1237)) and returns the configured matrix repeated over time as `transition_matrix` (line 1239). With an intercept the two agree. Without one, row 0 multiplies the first covariate column, so `softmax(design @ coefficients)` is not the configured matrix, and for `"0 + speed"` or `"0 + quantile_bs(speed)"` no coefficients could reproduce it. `_check_smoothness_design` requires an intercept only when a smoothness penalty is set (line 573), and `test_no_intercept_is_allowed_without_smoothness` shows the no-intercept case is meant to be accepted. The L2 penalty also leaves column 0 unpenalized on the assumption that it is the intercept ([_transition_estimation.py:1319](src/non_local_detector/_transition_estimation.py#L1319)).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B1.py`. Diagonal entry [0, 0] per time bin, configured 0.9, compared with a NumPy float64 softmax of `design @ coefficients`:

| formula | covariate | `transition_matrix` | `predict_discrete_state_transitions` | NumPy reference |
| --- | --- | --- | --- | --- |
| `0 + speed` | speed 0, 1, 2 | 0.9, 0.9, 0.9 | 0.5, 0.9, 0.9878 | 0.5, 0.9, 0.9878 |
| `1 + speed` | speed 0, 1, 2 | 0.9, 0.9, 0.9 | 0.9, 0.9, 0.9 (difference 1.1e-16) | same |
| `0 + C(arm)` | a, b, c, a | 0.9 everywhere | 0.9, 0.5, 0.5, 0.9 | |
| `0 + quantile_bs(speed)` | linspace(0, 10, 50) | 0.9 everywhere | between 0.5 and 0.7872 | |

Detector path (`NonLocalSortedSpikesDetector`, 4 states, diagonal 0.75, 0.85, 0.9, 0.95, `fit` then `predict`, no EM): with `"0 + speed"` the fitted `discrete_state_transitions_` has that diagonal at every time, while the transitions `predict` decodes with (`_decode_discrete_transitions`, [models/base.py:2130](src/non_local_detector/models/base.py#L2130)) have diagonal 0.25 in every state at speed 0 and 0.9959, 0.9994, 0.9998, 1.0 at speed 3. With `"1 + speed"` they are 0.75, 0.85, 0.9, 0.95 at both speeds. Frozen rows: `_fit_covariate_transition` with both rows frozen returns diagonal 0.5, 0.9, 0.9878 for the configured 0.9, because frozen rows keep their coefficients and the M-step recomputes their transitions from them ([_transition_estimation.py:449-458](src/non_local_detector/_transition_estimation.py#L449)).

**Reach.** Public detector path: any detector fitted without EM and then decoded, and any frozen row under `estimate_parameters`, when the formula has no intercept. Under EM the unfrozen rows are refit, so there only the starting point is wrong. Formulas with an intercept (the default `"1 + quantile_bs(speed)"`) are unaffected.

**Existing tests.** None would catch it. `test_no_intercept_is_allowed_without_smoothness` ([test_covariate_transition_smoothing.py:971](tests/transitions/test_covariate_transition_smoothing.py#L971)) uses a uniform matrix, whose logits are all zero, and only calls `make_state_transition`. No test compares predicted transitions with `transition_matrix` for a no-intercept formula.

**Direction of a fix.** Decide whether a no-intercept formula is supported at all. If not, require the intercept for every covariate transition, as is already done under a smoothness penalty. If so, set the initial coefficients by solving `design @ coefficients = logits` (exact for `0 + C(arm)`, where the columns sum to one), refuse or warn when the constant is not in the column space, and return `softmax(design @ coefficients)` as `transition_matrix` so the two cannot disagree.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B1.py`

### transitions.E2 (medium, confirmed): no test pins which steps `RandomWalk(direction=...)` allows

**What is wrong.** `test_random_walk_with_a_direction_is_row_normalized_on_its_steps` sets `allowed = transition > 0` (line 196) and asserts `transition == row_normalized(kernel * allowed)` (line 198). For any mask `m` the code might apply, `transition = row_normalized(kernel * m)`, so `transition > 0` recovers `m` wherever the kernel is positive and the assertion holds. Line 197 only requires that some but not all steps were removed, which both directions satisfy (the diagonal is always kept).

**Wrong implementations that still pass.** Swapping `np.greater_equal` and `np.less_equal` in `direction_func` ([continuous_state_transitions.py:857-860](src/non_local_detector/continuous_state_transitions.py#L857)); or taking `np.argmin` of the centrality at line 866. The other tests that set a direction compare eager with deferred distances through the same code ([test_transition_operators.py:50](tests/transitions/test_transition_operators.py#L50), [:82](tests/transitions/test_transition_operators.py#L82)), check shape, finiteness and row sums ([test_transition_contract.py:64-69](tests/transitions/test_transition_contract.py#L64)), or check errors. Searched `tests`, `docs`, `notebooks`, `scripts`, `benchmarks` for `inward`, `outward`, `closeness_centrality`, `center_node`; there is no golden-regression or property test with a direction.

**Reach.** Tests only. The option itself is narrow (`use_manifold_distance=True` on a grid without a track graph), which is why this is not higher; it is medium because the test's stated subject cannot make it fail, and E7's suggested change edits exactly the lines it leaves unpinned.

**Direction of a fix.** One test with an expected mask written independently of the code: on a 1-D grid with `use_manifold_distance=True` and `direction="inward"`, a row left of the center must be zero for every destination farther from the center than its own bin and positive for the nearer ones; the reverse for `"outward"`.

### transitions.E1 (low, mechanism confirmed, effect unmeasured): fused operator stores small Gaussian blocks dense on every backend

**What the code does.** `_small_gaussian_as_dense` converts a (restricted) `GaussianGridBlock` to a `DenseBlock` whenever its float32 matrix is at most `_DENSE_GAUSSIAN_BLOCK_BYTES = 16 MiB` (2,048 bins) and fits the dense budget ([transition_operators.py:1009-1029](src/non_local_detector/transition_operators.py#L1009)). There is no backend condition. The comment above the constant and commit c2650b98 cite only A100 timings and give kernel launch latency as the reason, which does not apply to XLA's compiled CPU loop. `fused()` has one caller in `src`, [models/_checkpointed.py:194](src/non_local_detector/models/_checkpointed.py#L194), for every structured predict and E-step; the conversion itself runs once per call, and the resulting block's product runs in every scan step (forward, backward and pair products).

**Arithmetic.** For a 40 x 40 grid the dense product is 1,600^2 = 2.56e6 multiply-adds per call; the separable product is two `tensordot`s of (40, 40) with (40, 40), 1.28e5, plus elementwise work on 1,600 values ([transition_operators.py:355-427](src/non_local_detector/transition_operators.py#L355), `_axes_product` at line 122). On a 1-D grid the block has a single n x n factor, so there is nothing to gain there; only grids of two or more dimensions are concerned.

**How hot.** As claimed: `estimate_parameters` defaults to `"auto"`, which keeps structured EM when the float32 interior transition over all states exceeds 16 MiB ([models/_em.py:116](src/non_local_detector/models/_em.py#L116), [:803](src/non_local_detector/models/_em.py#L803)). A non-local detector on a 2-D field with 1,023 to 2,048 interior bins per spatial state is therefore structured with its random-walk block stored dense.

**What is not established.** That the dense product is slower on CPU, and by how much. Timing runs were outside this review's limits and no CPU comparison exists in `benchmarks/` or `docs/performance_artifacts/` (searched for `_DENSE_GAUSSIAN_BLOCK_BYTES`, `small_gaussian_as_dense`). I rate it low until measured; it would be medium if the measurement below shows the separable form at least twice as fast per step.

**How to measure at small size.** On CPU, `op = build_transition_operator([[RandomWalk()]], [env], (n,)).restricted(mask)` for a 40 x 40 grid; time a jitted `lax.scan` of 5,000 `forward` and `backward` calls after warm-up for `op.fused()` (DenseBlock) and for `op.fused(max_dense_bytes=0)` (keeps the separable block, as `test_dense_gaussian_blocks_count_against_the_dense_budget` does). Repeat at 25 x 25 and 45 x 45. A few seconds and under 100 MB.

**Existing tests.** [test_transition_operators.py:1103](tests/transitions/test_transition_operators.py#L1103) and [:1142](tests/transitions/test_transition_operators.py#L1142) check which blocks become dense and that the products agree, not speed.

**Direction of a fix.** Measure first. If the CPU crossover is much lower, make the threshold depend on the backend.

### transitions.B2 (low, confirmed): covariate transition classes accept lists at construction and fail at fit

**What is wrong.** `__post_init__` validates through `np.asarray`, so lists pass. `make_state_transition` then uses the raw attribute: `make_transition_from_diag(self.diagonal_values)` computes `1.0 - diag` ([discrete_state_transitions.py:1329](src/non_local_detector/discrete_state_transitions.py#L1329), [:605](src/non_local_detector/discrete_state_transitions.py#L605)) and `_initial_nonstationary_transition(self.values, ...)` indexes `discrete_transition[np.newaxis]` (line 1407, 1239). The stationary classes convert first (lines 1131, 1183).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B2.py`:

- `DiscreteStationaryDiagonal([0.9, 0.8])` and `DiscreteStationaryCustom([[0.7, 0.3], [0.2, 0.8]])`: `make_state_transition()` succeeds, shape (2, 2).
- `DiscreteNonStationaryDiagonal([0.9, 0.8], formula="1 + speed")` constructs; `make_state_transition` raises `TypeError: unsupported operand type(s) for -: 'float' and 'list'`.
- `DiscreteNonStationaryCustom([[0.7, 0.3], [0.2, 0.8]], formula="1 + speed")` constructs; `make_state_transition` raises `TypeError: list indices must be integers or slices, not NoneType`.
- `NonLocalSortedSpikesDetector(discrete_transition_type=DiscreteNonStationaryDiagonal([0.75, 0.85, 0.9, 0.95], ...)).fit(...)` raises the first `TypeError`.

**Reach.** Public detector path, at `fit`. A loud failure with an easy workaround, no wrong result.

**Existing tests.** None: every non-stationary construction in `tests` uses `np.array` or `np.full`; lists are passed only to `DiscreteStationaryDiagonal` ([test_discrete_state_transitions.py:328](tests/transitions/test_discrete_state_transitions.py#L328), [:585](tests/transitions/test_discrete_state_transitions.py#L585)).

**Direction of a fix.** Convert with `np.asarray` in the two `make_state_transition` methods, as the stationary classes do.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B2.py`

### transitions.B3 (low, confirmed): a loaded formula can overwrite the caller's covariate arrays through `out=`

**What is wrong.** `_offending_call` refuses only `**` keywords and then checks each argument value ([_formula_grammar.py:389-402](src/non_local_detector/_formula_grammar.py#L389)). `out=speed` is a covariate name, so it passes, and patsy hands the caller's own array to the ufunc as `out`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B3.py`:

- `check_formula` accepts `"1 + np.exp(speed, out=speed)"`, `"1 + np.maximum(speed, 0, out=speed)"`, `"1 + np.exp(speed, where=speed)"` and `"1 + np.exp(speed, dtype=None)"`; it refuses `casting='unsafe'` (a string).
- `DiscreteNonStationaryDiagonal(np.array([.9, .9]), formula=LoadedFormula("1 + np.exp(speed, out=speed)")).make_state_transition({"speed": s})` with `s = [0, 1, 2]` leaves `s = [2.718, 15.154, 1618.178]`, which is `exp(exp(s))`: patsy evaluates the factor twice when it builds a design. The design column is the same `exp(exp(s))`.
- `predict_discrete_state_transitions` with `[0, 0.5, 1]` leaves `[1, 1.649, 2.718]`, `exp` applied once. So the decode design also differs from the fit design.

**Reach.** Public detector path (`fit` and `predict` pass the caller's covariates straight to patsy, [models/base.py:1350](src/non_local_detector/models/base.py#L1350), [:2130](src/non_local_detector/models/base.py#L2130)), but only for a saved model whose stored formula contains `out=`. That needs a hand-edited or hostile file: it is not code execution, and the recorded scope of the grammar is to stop code execution from files. A user's own in-session formula is not checked and is their own code.

**Existing tests.** None with `out=`, `where=` or `dtype=` on a numpy call in `tests/model_format/test_formula_grammar.py` or `test_formula_safety.py`.

**Direction of a fix.** Refuse every keyword argument on `np.<name>(...)` calls; none of the allowed functions needs one in a formula.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B3.py`

### transitions.B4 (low, confirmed): the sign of a nonzero `movement_mean` changed since v0.6.9 with no CHANGELOG entry

**What is wrong.** v0.6.9 built the Euclidean kernel with `np.stack([multivariate_normal(mean=center + movement_mean, ...).pdf(centers) for center in centers], axis=1)` (`git show v0.6.9:src/non_local_detector/continuous_state_transitions.py`, `_euclidean_random_walk`), so entry `[j, i]` was the density at `x_j` of a Gaussian centred on `x_i + mean`: from row `j` the step was `-mean`. Commit a15aedf5 (2026-04-17; `git merge-base --is-ancestor a15aedf5 v0.6.9` says not in v0.6.9) changed `axis=1` to `axis=0`, and main documents and tests the `+mean` step. `CHANGELOG.md` mentions `movement_mean` only at lines 20 (uniform-density scaling for a zero mean) and 316 (finite-value validation).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B4.py`: 1-D grid, 2 cm bins on 0-100 cm, `movement_mean=4`, `movement_var=4`, row of the bin at 49 cm. Main: peak at 53 cm, mean step +4.000 cm. v0.6.9 kernel rebuilt from its source text and row-normalized: peak at 45 cm, mean step -4.000 cm. The largest difference between the two matrices over interior rows is 0.40.

**Reach.** Public detector path, for any stored `RandomWalk` with a nonzero `movement_mean` on a grid without a track graph (Spyglass parameter rows included) that is refit on main. The default zero mean, track graphs and `use_manifold_distance` are unaffected (the graph-distance kernel is symmetric in the pair). The new behaviour is the documented one; what is missing is the record.

**Existing tests.** [test_continuous_transitions.py:87-110](tests/transitions/test_continuous_transitions.py#L87) and [:151-172](tests/transitions/test_continuous_transitions.py#L151) pin the current orientation against a row-by-row SciPy oracle.

**Direction of a fix.** A "Fixed (changes results)" entry under [Unreleased] stating the old and new step direction and who is affected.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B4.py`

### transitions.B5 (low, confirmed): `RandomWalkDirection1/2` accept environments that are not 1-D

**What is wrong.** Both docstrings say "Only valid for 1D environments". Neither `make_state_transition` checks the environment: they take `np.triu` / `np.tril` of the (n_bins, n_bins) matrix over flattened bin indices ([continuous_state_transitions.py:1260-1264](src/non_local_detector/continuous_state_transitions.py#L1260), [:1322-1326](src/non_local_detector/continuous_state_transitions.py#L1322)).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B5.py`: 8 x 8 grid of 5 cm bins (36 interior), `movement_var=25`. `RandomWalkDirection1` returns an upper-triangular matrix whose interior rows sum to 1 (min 0.9999999999999998, max 1.0000000000000002), no exception. From the interior bin at (17.5, 12.5): steps to larger x with any y (dy from -10 to +15) carry probability 0.514, steps to smaller x carry 0, and at the same x only dy of 0, 5, 10, 15 are allowed. `RandomWalkDirection2` is the mirror image (0.519 to smaller x, 0 to larger x). A `NonLocalSortedSpikesDetector` on a 2-D grid with its `RandomWalk` replaced by `RandomWalkDirection1()` fits and decodes with a finite posterior and no warning.

**Reach.** Public detector path, for a user who puts these classes on a 2-D environment against their docstring.

**Existing tests.** Two tests pin the current behaviour and would fail if the classes raised: `test_directional_random_walks_keep_one_triangle_of_the_normalized_gaussian` ([test_continuous_transitions.py:130-148](tests/transitions/test_continuous_transitions.py#L130)) asserts the flat-index triangle bit for bit on the 2-D `grid_with_hole` geometry, and `test_continuous_transition_contract` ([test_transition_contract.py:186](tests/transitions/test_transition_contract.py#L186)) builds both on the "2-D with holes" layout.

**Direction of a fix.** Raise `ConfigurationError` when the environment has more than one position dimension, and restrict those two tests to 1-D layouts; or change the docstring if the 2-D output is meant to stay as released.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.B5.py`

### transitions.E3 (low, confirmed): `EmpiricalMovement(speedup > 1)` has no test of its values

**What is wrong.** [continuous_state_transitions.py:1202](src/non_local_detector/continuous_state_transitions.py#L1202) returns `np.linalg.matrix_power(state_transition, self.speedup)`. `rg "speedup|matrix_power" tests` finds three uses with a speedup above 1, none with an independent expected matrix.

**Wrong implementation that still passes.** `state_transition ** self.speedup` (elementwise).

- `test_empirical_movement_with_speedup_leaking_mass_is_accepted` ([test_transition_operators.py:1426](tests/transitions/test_transition_operators.py#L1426)) takes `expected` from the method itself and asserts that some row sum lies in (0, 0.99). Its one mixed row is (0.75, 0.25); squared elementwise it sums to 0.625, so the assertion holds. The later comparisons are against `expected`.
- `test_continuous_transition_contract` ([test_transition_contract.py:58](tests/transitions/test_transition_contract.py#L58), speedup 3, time reversed) checks shape, finiteness, non-negativity, row sums at most 1 and interior destinations, all of which an elementwise cube keeps.
- `test_valid_speedup_constructs` ([test_continuous_transitions.py:807](tests/transitions/test_continuous_transitions.py#L807)) only constructs.

**Direction of a fix.** One test: positions visiting bins 0, 1, 2, ... in order with `speedup=2`, asserting row `i` puts probability 1 on bin `i + 2`.

### transitions.E4 (low, mechanism confirmed, effect unmeasured): the covariate M-step repeats loss passes it already holds

**What the code does.** Each pass loops over every 65,536-row block of the recording. In `_fit_covariate_row` ([_transition_estimation.py:826-960](src/non_local_detector/_transition_estimation.py#L826)) with the default `trust-exact`:

1. `_start_is_converged` computes the loss and gradient at the start and discards the loss (line 1011), plus the Hessian.
2. `scipy.optimize.minimize` evaluates `fun(x0)` again: only the start Hessian is memoized (lines 883-887), `fun` is passed as is (line 890).
3. Line 938 recomputes `_blocked_loss(result.x)`, which is `result.fun`.
4. Line 939 computes `_blocked_loss(x0)`, the third evaluation of the start loss.
5. Under REML, `laml` computes `_blocked_loss(beta)` once more for the fit `fit_row` just returned (line 735).

That is four repeated passes per fit, in a fit of about 2k + 7 passes for k Newton steps (the reviewer counted 2k + 6 and the same four repeats).

**One more repeat, found while reading.** When the start is already converged, `_fit_covariate_row` returns it and drops `start_hessian` (line 880-881); `laml` then calls `_blocked_hessian(beta, ...)` at the same point with the same penalty (line 732). There two of the five passes are repeats and one of them is a Hessian pass.

**How hot.** As claimed: one such fit per REML candidate strength (19 grid points plus refinement, more with several spline terms) per row per EM iteration ([_transition_estimation.py:92](src/non_local_detector/_transition_estimation.py#L92), `_reml_row`).

**What is not established.** The share of time. The reviewer's "a fifth to a third" counts passes; the repeats in the main list are loss or loss-and-gradient passes, which do a matrix product of n x p x (K-1), while a Hessian pass does the `tc,tjk,td->cjdk` contraction, of order n x p^2 x (K-1)^2. The time share of the repeats is therefore probably well below their share of passes, except for the converged-start Hessian repeat.

**How to measure at small size.** Wrap `_transition_estimation._blocked_loss`, `_blocked_loss_and_gradient` and `_blocked_hessian` (module globals, looked up at call time) with counters keyed on the coefficient bytes, run `_fit_covariate_transition(..., smoothness="reml")` on 3,000 bins, 3 states, `"1 + quantile_bs(x)"`, and report evaluations per distinct point and the summed time per kind of pass.

**Existing tests.** `test_converged_start_is_kept_without_optimizing` ([test_covariate_transition_smoothing.py:488](tests/transitions/test_covariate_transition_smoothing.py#L488)) counts optimizer calls, not passes.

**Direction of a fix.** Have `_start_is_converged` return the start loss and Hessian and `_fit_covariate_row` return the final loss (and the start Hessian when it keeps the start), so the checks and `laml` reuse them.

### transitions.E5 (low, partly confirmed): four functions have no caller in `src`; the operator-product part is wrong

**Confirmed.** `estimate_non_stationary_state_transition_from_responses` and `dirichlet_neg_log_likelihood` ([_transition_estimation.py:108](src/non_local_detector/_transition_estimation.py#L108), [:1407](src/non_local_detector/_transition_estimation.py#L1407)), `predict_discrete_state_transition_intervals` ([discrete_state_transitions.py:1524](src/non_local_detector/discrete_state_transitions.py#L1524)) and `estimate_movement_var` ([continuous_state_transitions.py:269](src/non_local_detector/continuous_state_transitions.py#L269)) are referenced in `src` only by docstrings (including the cross-reference at [models/base.py:1424](src/non_local_detector/models/base.py#L1424)). EM calls `_discrete_transition_from_statistics`; the detector calls `_transition_intervals`. Searched `src`, `tests`, `docs`, `notebooks`, `scripts`, `benchmarks`, `research`, `README.md`, `CONTRIBUTING.md`, `CHANGELOG.md`, `mkdocs.yml`: the other hits are tests (18, 21, 7 and 13 lines), CHANGELOG entries, one design note under `docs/plans/`, CI logs under `docs/performance_artifacts/`, and one notebook that imports `estimate_movement_var` from `replay_trajectory_classification` with a different signature. None is in `__all__` or the package `__init__`; there is no registry or `getattr` lookup of them. The local clones `~/Documents/GitHub/spyglass`, `spyglass-nld-contracts` and `continuum-swr-replay` do not mention any of the four names (the clones may be behind upstream).

**Wrong.** `BlockTransitionOperator.forward`, `backward` and `pair_products` are not test-only. `benchmarks/benchmark_transition_operators.py:76` calls `op.forward` and `op.backward` on the unfused operator, and `BlockTransitionOperator` is named as an implementer of the `TransitionOperator` protocol that the core drivers accept ([core.py:700-709](src/non_local_detector/core.py#L700)), so the unfused products are low-level public API. Only the detector path always fuses.

**Overstated.** The tests of the covariate M-step do not go only through the wrapper: `tests` has 36 references to `_fit_covariate_transition` and `_discrete_transition_from_statistics`, the functions EM calls.

**Direction of a fix.** By the rule that code used only by tests is dead, the four can go with their tests moved to the internal functions. `predict_discrete_state_transition_intervals` and `estimate_movement_var` are public names in public modules, so removing them is a breaking change to note; the other two already live in a private module (CHANGELOG line 398).

### transitions.E6 (low, confirmed): `estimate_movement_var` documents a per-dimension variance and returns a covariance

The Returns section says `movement_var : np.ndarray, shape (n_position_dim,)` ([continuous_state_transitions.py:280](src/non_local_detector/continuous_state_transitions.py#L280)); line 285 returns `np.cov(steps[...], rowvar=False)`. Observed (`transitions.additional_items.py`): shape `(2, 2)` for 2-D position and `()` for 1-D. `test_estimate_movement_var_2d_position` ([test_continuous_transitions.py:850](tests/transitions/test_continuous_transitions.py#L850)) asserts the `(2, 2)` covariance, so the tests follow the code. `RandomWalk` reads a 1-D `movement_var` as per-dimension variances and a 2-D one as a covariance, so the shape matters to a caller. Reach: the function is called by nothing in `src` (see E5). Fix: correct the docstring, or remove the function with E5.

### transitions.E7 (low, partly confirmed): the directional walk finds its center with networkx all-pairs Dijkstra

**Confirmed.** [continuous_state_transitions.py:862-867](src/non_local_detector/continuous_state_transitions.py#L862) calls `nx.closeness_centrality(environment.track_graphDD, distance="distance")`, a Python Dijkstra from every node, and uses only its argmax. The dense all-pairs matrix is already in `distance_data` (line 818-822) and is indexed in the next statement. The package's own distances come from SciPy's compiled `csgraph.dijkstra` (`graph_distances.py`), so the networkx pass is not shared with anything.

**Narrower than claimed.** It runs once per `fit` and once per saved-model rebuild, only for `RandomWalk(use_manifold_distance=True, direction=...)` on a grid without a track graph. By the rule for a real mechanism on a once-per-fit path this is low. The "tens of seconds at 2,500 bins" is the reviewer's estimate and was not measured.

**How to measure at small size.** On a 40 x 40 grid, time `RandomWalk(use_manifold_distance=True, direction="inward").make_state_transition([env])` against the same walk with `direction=None`; the difference is the centrality.

**Direction of a fix.** Compute closeness from the matrix's finite entries (row sum and count), and check that its argmax, ties included, equals networkx's on a grid with holes and on one with a disconnected part. Add the E2 test first: nothing currently pins the center.

### transitions.E8 (low, confirmed): unreachable fallback and guards in the `RandomWalk` build

**Deciding code.** With `track_graph is None`, every grid comes from `Environment._grid_place_grid`, which always sets `track_graphDD` and a `distance_between_nodes` that is an `ndarray` or a `LazyGraphDistances` ([environment.py:1452-1470](src/non_local_detector/environment.py#L1452), `_graph_distances` at line 240). Environments pickled by older releases are backfilled with both in `_legacy_place_grid` ([environment.py:415-427](src/non_local_detector/environment.py#L415)); v0.6.9 stored an `ndarray`. `RandomWalk._handle_no_track_graph` densifies the lazy form first (lines 819-822). So:

- the `else` at [lines 829-833](src/non_local_detector/continuous_state_transitions.py#L829), which silently substitutes the Euclidean walk for "dict or None" distances, is not reached;
- the guard at lines 836-854 is not reached;
- in `_handle_with_track_graph`, `get_track_grid` always gives 1-D centers and a nodes table ([environment.py:1496-1527](src/non_local_detector/environment.py#L1496)), and every release read `place_bin_centers_nodes_df_` on this path, so the two raises at lines 878-888 are not reached.

The only writers of these fields outside `environment.py` are `transition_operators.py:1971` (a dense array) and the test helper `tests/conftest.py:set_place_grid`. The one test of the guard, `test_random_walk_inward_no_trackgraphDD_raises` ([test_continuous_transitions.py:685](tests/transitions/test_continuous_transitions.py#L685)), builds its state by hand with that helper. No test reaches lines 829-833.

**Reach.** Internal. No wrong result today; the cost is a silent model substitution kept for a state the package cannot produce, which the comment at [transition_operators.py:1926-1929](src/non_local_detector/transition_operators.py#L1926) plans around.

**Direction of a fix.** Remove the fallback, the guard and its test; if a defence is wanted, one `raise` for a distance container that is neither array nor lazy.

## Refuted and unverified findings

No finding was refuted outright and none is left unverified. Two parts of findings are wrong or overstated and are recorded above: the unfused operator products in E5 are not test-only, and E5's statement that the M-step tests only go through the public wrapper does not hold (36 references to the internal functions). For E1, E4 and E7 the mechanism is confirmed and the effect size is not: each section says how to measure it at small size.

## Additional one-line items that were checked

Run with `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/transitions/transitions.additional_items.py`. These have no finding ids.

- **Per-dimension or matrix `movement_var` with `use_manifold_distance=True`: reproduced.** `RandomWalk(movement_var=np.array([4.0, 4.0]), use_manifold_distance=True)` constructs and `make_state_transition` on a 2-D grid raises `ValueError: cannot reshape array of size 2 into shape (1,1)` from SciPy (size 4 for a 2 x 2 matrix). A misleading error at fit on an input the validator accepts; low.
- **`RandomWalk` unpickled from a release up to 0.5.12 with `use_diffusion=True`: reproduced at the class level, not with a real 0.5.12 pickle.** After `__setstate__` with that release's four fields, `vars(walk)` still holds `use_diffusion=True`; `RandomWalk(**vars(walk))` raises the intended `ValidationError`, but `walk.make_state_transition([grid])` succeeds and equals the Euclidean walk bit for bit. A stored detector's fitted matrix is unaffected; only a refit of the unpickled detector silently swaps the removed diffusion walk for the Euclidean one. Low, but it concerns stored artifacts.
- **`estimate_movement_var` shape:** same as E6, observed `(2, 2)` and `()`.

The other additional items were not checked.

## Reviewers' notes, copied for the record

### Behaviour reviewer

**Coverage.** Read in full: `continuous_state_transitions.py`, `discrete_state_transitions.py`, `_transition_estimation.py`, `transition_operators.py`, `_formula_grammar.py` (7,688 lines). Followed calls into core.py (filter/smoother scans, ratio scaling), models/base.py (fit order, decode transitions), `models/_em.py` (transition E/M-step), `models/_state_space.py`, `model_format/_detector.py` (`_rebuild_discrete`), environment.py (track grid, N-D graph, `get_bin_ind`), and v0.6.9 sources via git show. Read plan overview, phases 5 and 9, and CHANGELOG [Unreleased]. Tests only searched, not read. Not reached: `graph_distances.py`. Nothing was run.

**Checked and found sound.** Covariate M-step alignment: design[:-1] rows, smoother pairs t to t+1, and the filter's weight at row t agree. Closed-form Hessian, gradient, Kronecker penalty ordering, and the covariance reshape in the delta-method intervals. Dirichlet MAP, prior-per-bin, LAML pseudo-determinant. Stationary counts with per-column power-of-two scaling. `quantile_bs` and `cyclic_bs` folding and curvature penalties. Uniform-density scaling: dense and GaussianGridBlock build the same matrix; old pickles restore `column_scale`. Block and fused forward, backward and pair products. LazyDenseTransition index shapes against NumPy. Formula grammar against call, attribute, string and starred-argument bypasses.

**Additional one-line items.**

- RandomWalk with a per-dimension or matrix `movement_var` on a graph-distance path (track graph, or `use_manifold_distance`=True) passes `_validate_movement_var` and then fails at fit inside SciPy with a broadcasting ValueError (`continuous_state_transitions.py`:335 and :825).
- `estimate_movement_var` returns np.cov's (`n_dims`, `n_dims`) covariance, 0-d for 1-D position, not the documented shape (`n_position_dim`,) (`continuous_state_transitions.py`:269-285); nothing in src calls it.
- `estimate_stationary_state_transition_from_counts` takes (stickiness, concentration) positionally, the reverse of `get_transition_prior` and `estimate_non_stationary_state_transition_from_responses` (`_transition_estimation.py`:1089-1094); in-package callers use keywords.
- Low confidence, not traced through a real pickle: a RandomWalk unpickled from <=0.5.12 with `use_diffusion`=True keeps that attribute (`__setstate__` at `continuous_state_transitions.py`:676 strips only False), so refitting the unpickled detector in place builds the Euclidean walk without the error RandomWalk(**vars(t)) raises.
- Low confidence: `quantile_bs` on a covariate with no finite values reaches np.quantile on an empty array (`discrete_state_transitions.py`:651-652) and fails there, instead of patsy's missing-value error from `NA_action`="raise".

### Engineering reviewer

**Coverage.** Read in full: `continuous_state_transitions.py`, `discrete_state_transitions.py`, `_transition_estimation.py`, `transition_operators.py`, `_formula_grammar.py`. Tests: read `tests/_transition_statistics.py` and large parts of `test_continuous_transitions.py`, `test_random_walk_uniform_density.py`, `test_transition_operators.py` (helpers, product, pair and speedup tests), `test_transition_contract.py`, `test_discrete_state_transitions.py`, the counts and non-stationary estimator classes of `test_discrete_transitions_estimation.py`, the REML reference in `test_covariate_transition_smoothing.py`; listed every test name in tests/transitions and `tests/model_format/test_formula_grammar.py`. Followed callers in `models/_em.py`, `models/_checkpointed.py`, environment.py, core.py. Not reached: `test_descriptor_round_trip.py` body, `test_formula_safety.py`, core scan drivers, benchmarks beyond two call sites.

**Checked and found sound.** Stationary counts: 256 MiB row blocks, jit with static `n_states`, two shapes per recording, tested against an independent NumPy loop including the overflow scaling. Blocked Euclidean and track-graph kernels are tested bit-for-bit against SciPy with ragged blocks. Dense and structured RandomWalk share `_uniform_density_scaling`; float32 parity at 1e-6, stationarity on line, holed field, Y track and disconnected tracks, and the earlier pickle layout are tested. Operator products are compared with the dense constructor for every block type, restricted and fused; pytree static fields are hashable tuples. Covariate loss, gradient and Hessian are checked by finite differences, autodiff and an independent float64 objective; REML against a 37-point grid. RandomWalk, GaussianGridBlock and formula-grammar docstrings match the code. No plan or phase references in sources or tests.

**Additional one-line items.**

- performance: the manifold-distance walk calls `multivariate_normal.pdf` on all n^2 distances at once (`continuous_state_transitions.py`:824-828), about five n^2 float64 temporaries (4 GB at 10,000 bins), where the Euclidean path was blocked down to 3 MB.
- performance: each EM iteration of a covariate transition re-uploads design blocks and syncs to the host per block in three places: `_fit_covariate_transition`:451-458, `_max_transition_change` (recomputes old and new transitions the detector already holds) and `_transition_log_prior`:1570-1582 (float() per block per row). About 1 s per iteration at 1e6 bins by estimate.
- performance: fused() rebuilds each small Gaussian block's dense matrix through fancy-indexed entries on every E-step and predict (`transition_operators.py`:1027); roughly 0.5 s and 300 MB of index temporaries at 2,048 bins.
- tests: TestDirichletNegLogLikelihood (`tests/transitions/test_discrete_state_transitions.py`:283-320) asserts only nll > 0 and weak != strong; `test_returns_correct_shapes` and `test_produces_valid_probabilities` (`test_discrete_transitions_estimation.py`:1672-1709) assert properties any softmax has. Stronger tests cover the values elsewhere.
- tests: bit-exact `assert_array_equal` against SciPy's `multivariate_normal.pdf` (`test_continuous_transitions.py`:148, 172, 256, 332) breaks on a SciPy or NumPy rounding change although saved models are checked to 1e-6; `test_stationary_counts_do_not_loop_over_time` pins jaxpr primitive names.
- tests: the non-convergence ConfigurationError of `_uniform_density_scaling` (`continuous_state_transitions.py`:257-266) and the degree < 2 branch of `_QuantileBSpline.curvature_penalty` (`discrete_state_transitions.py`:702-703) have no test.
- maintainability: transitions from design times coefficients are computed in three places (`_transitions_on_design`, the loop at `_transition_estimation.py`:450-458, `centered_softmax_forward` in plotting); `_newton_decrement` and `_start_is_converged` both compute the Newton decrement and treat NaN differently.
- docs: DiscreteNonStationaryDiagonal and DiscreteNonStationaryCustom repeat the formula and smoothness paragraphs verbatim; the summary lines of `centered_softmax_inverse` and `jax_centered_log_softmax_forward` are copies of the forward softmax's; RandomWalkDirection1 and RandomWalkDirection2 are two 60-line classes differing in triu and tril.
