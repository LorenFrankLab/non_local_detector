# Clusterless likelihoods: GMM and mark-mixture GLM: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `likelihoods/clusterless_gmm.py`, `likelihoods/gmm.py`, `likelihoods/clusterless_mark_glm.py` under `src/non_local_detector/`.

How this was checked. The two behaviour findings (B1, B2) were reproduced with scripts, B1 against NumPy/SciPy float64 references, both through `NonLocalClusterlessDetector.fit`. The eight engineering findings were checked by reading the code, its callers and the tests. For six of them a short script was also run: E1 and E8 compile the kernels for abstract shapes and read XLA's memory analysis and optimized HLO (nothing is executed), E2 counts jit cache entries through a detector, E6 measures host allocation with `tracemalloc` at small size, and E3 and E4 are the reference comparisons the test suite lacks. No script times anything, so every run-time effect below is unmeasured, and each performance section says how to measure it at small size. E1 is the one finding where the script changed the verdict that reading alone gave. Scripts were run one at a time from the repository root with `uv run python <script>`; the package was confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py` (JAX 0.9.0, macOS arm64, XLA CPU, float32, x64 off). Nothing was run on a GPU, on x86 or on JAX 0.12.

Already known? Two findings are already recorded. E2: `CHANGELOG.md:658` scopes the recompilation fix to "the default path without bin tiles" and `docs/performance_validation.md:622` says the `bin_tile_size` path is unchanged; no issue tracks finishing it. E5: `CHANGELOG.md:722` records the single-thread KMeans as the price of bit-identical seeded fits, with a measurement (fit time 2.1 s to 4.9 s at 200,000 spikes, 6 features, 64 components, 18-core CPU). The other eight are in neither `CHANGELOG.md` [Unreleased], `.claude/docs/plans/numerical-audit-fixes/` (phase 4 covers only the unresolved-occupancy rule), nor the open issues (31, 81, 139, 180, 181, 231, 232, 233) and PRs (105, 106, 229, 230). PR 106 changes the mark GLM's local spline matrices and does not touch the GMM tiled path.

Result: 8 confirmed, 2 partly confirmed, 0 refuted, 0 unverified. Three are medium (E2 performance, E3 and E4 tests); the rest are low. No finding shows a wrong decoded value at default settings beyond 0.05 nats in the GMM log occupancy (B1, 40 min at 500 Hz).

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/`. Each has the claim at the top and its observed output at the bottom.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| clusterless-gmm-glm.E2 | performance | confirmed (mechanism; run time unmeasured); already recorded | medium | [clusterless_gmm.py:1269](src/non_local_detector/likelihoods/clusterless_gmm.py#L1269) | With `bin_tile_size` set, each electrode's final spike block compiles two kernels anew for every new spike count: 5 to 8 new executables of each per decode on 3 electrodes, against 0 for the untiled path. |
| clusterless-gmm-glm.E3 | tests | confirmed | medium | [test_gmm_numerical_hardening.py:130](tests/likelihoods/test_gmm_numerical_hardening.py#L130) | The full-covariance M-step, used by every clusterless GMM fit, is never compared with an independent covariance; it is correct today (3.8e-7 relative against float64). |
| clusterless-gmm-glm.E4 | tests | confirmed | medium | [clusterless_mark_glm.py:193](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L193) | `MarkMixture.responsibilities` is never called by a test and is one-hot to 5e-27 on the suite's fixtures, so dropping the weights or the log-determinant, or transposing the precision factor, changes no asserted value; it is correct today (2.9e-15 against SciPy). |
| clusterless-gmm-glm.B1 | correctness | partly confirmed | low | [gmm.py:413](src/non_local_detector/likelihoods/gmm.py#L413) | The float32 mean contraction loses accuracy with many near-equal rows, but through a detector with the default 32 occupancy components it is 2.3e-4 cm at 183,000 rows per well and 0.025 cm at 366,000, not 0.1 to 2 cm; 2-D position is unaffected. |
| clusterless-gmm-glm.E1 | performance | partly confirmed | low | [clusterless_gmm.py:170](src/non_local_detector/likelihoods/clusterless_gmm.py#L170) | Refuted for the mark GLM and the default GMM kernel (XLA scatters straight into the output; workspace does not grow with rows). Real only for the GMM `bin_tile_size` kernel, which copies an (n_rows, tile) slice out and back on every call. |
| clusterless-gmm-glm.B2 | contracts | confirmed | low | [clusterless_gmm.py:886](src/non_local_detector/likelihoods/clusterless_gmm.py#L886) | A NaN training feature makes a GMM detector fit raise "X contains non-finite values", where the KDE, mark-GLM and diffusion fits say "spike_waveform_features must contain only finite values". |
| clusterless-gmm-glm.E5 | performance | confirmed (mechanism; effect unmeasured here); already recorded | low | [gmm.py:1560](src/non_local_detector/likelihoods/gmm.py#L1560) | Each GMM fit initialises with scikit-learn KMeans over all kept rows on one OpenMP thread, once for occupancy and once per electrode. |
| clusterless-gmm-glm.E6 | performance | confirmed (memory measured at small size; time unmeasured) | low | [clusterless_mark_glm.py:167](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L167) | Fit-time mark responsibilities hold two (n_spikes, n_components, n_features) float64 arrays at peak: 161 MB at 20,000 x 32 x 16 against 33 MB for a per-component loop. |
| clusterless-gmm-glm.E7 | maintainability | confirmed | low | [gmm.py:1414](src/non_local_detector/likelihoods/gmm.py#L1414) | `predict`, `predict_proba`, restarts, random initialisation and the two KMeans options of `GaussianMixtureModel` have no caller in `src`. |
| clusterless-gmm-glm.E8 | docs | confirmed | low | [clusterless_gmm.py:1088](src/non_local_detector/likelihoods/clusterless_gmm.py#L1088) | The documented O(spike_block_size x n_bins) workspace omits the component factor: compiled workspace is 999.5 MB for one default block at 2,000 bins and 64 components, 131 times block x bins x 4 bytes. |

## Confirmed and partly confirmed findings

### clusterless-gmm-glm.E2 (medium, mechanism confirmed, run time unmeasured, already recorded): the `bin_tile_size` path compiles for each final spike block

What is wrong. With `bin_tile_size < n_bins`, `add_electrode` in `predict_clusterless_gmm_log_likelihood` is a Python loop over spike blocks and bin tiles ([clusterless_gmm.py:1269-1303](src/non_local_detector/likelihoods/clusterless_gmm.py#L1269)). The block is the unpadded slice `elect_feats[spike_start:spike_end]`, so the last block of each electrode has `n_spikes % spike_block_size` rows. Each tile calls `score_samples`, the jitted `estimate_log_prob_resp` on `(block * tile, n_dims)`, and the jitted `_accumulate_log_likelihood_block` on `(block, tile)`. Both are shape-specialised. The untiled branch a few lines above pads spikes with `padded_spike_count` for exactly this reason. `jnp.tile`, `jnp.repeat` and `jnp.concatenate` at lines 1279-1285 are also dispatched eagerly per tile.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E2.py` fits a three-electrode detector with `clusterless_algorithm_params={"spike_block_size": 16, "bin_tile_size": ...}` and counts new jit cache entries over four `predict` calls with different spike counts per electrode (the fourth repeats the first):

```text
untiled (bin_tile_size=None): new executables per decode
  decode 0, spikes (41, 47, 53): estimate_log_prob_resp +1, _accumulate_log_likelihood_block +0, _add_electrode_gmm_intensities +2
  decode 1, spikes (35, 39, 43): +0, +0, +0
  decode 2, spikes (45, 33, 38): +0, +0, +0
  decode 3, spikes (41, 47, 53): +0, +0, +0
tiled (bin_tile_size=20 of 50 bins): new executables per decode
  decode 0, spikes (41, 47, 53): estimate_log_prob_resp +8, _accumulate_log_likelihood_block +8, _add_electrode_gmm_intensities +0
  decode 1, spikes (35, 39, 43): +6, +6, +0
  decode 2, spikes (45, 33, 38): +5, +6, +0
  decode 3, spikes (41, 47, 53): +0, +0, +0
```

Each electrode adds up to two shapes per function (its remainder times the full tile and the short last tile). The reviewer's "about 6,400 compilations" for 32 electrodes and 50 chunks is an upper bound that the code cannot reach in general: the remainder lies in 1..`spike_block_size`, so one mixture shape has at most `2 * spike_block_size` shapes per function (4,000 executables in total at the default 1,000), and chunks that repeat a count reuse the entry. The growth with electrodes times chunks up to that bound is real.

Reach. Public detector path: `bin_tile_size` is a fit parameter and an execution setting, so `clusterless_algorithm_params` reaches it (shown by the script). It is off by default. The cost is paid once per new shape in a session; EM iterations and repeated predicts over the same data reuse the cache.

Already recorded. `CHANGELOG.md:658` describes the fix as covering "the default path without bin tiles", and `docs/performance_validation.md:622` says "The GMM `bin_tile_size` path ... unchanged". No issue or plan item covers the tiled path.

Existing tests. `test_clusterless_gmm_padding.py::test_electrodes_with_nearby_spike_counts_share_compiled_kernels` asserts one executable per kernel for the untiled kernels only. The tiled tests check values.

How to measure. Run the script's four decodes with `jax.config.update("jax_log_compiles", True)` and time the first and the fourth call of the tiled detector; the difference is compilation. A realistic size needs a GPU host.

Direction. Pad the final block as the untiled branch does and take the tile as a column range of one compiled kernel, or run the existing untiled kernel on a column slice of the output per tile. Either also removes the E1 slice copy.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E2.py`

### clusterless-gmm-glm.E3 (medium, confirmed): the full-covariance M-step has no reference test

What is wrong. `fit_clusterless_gmm_encoding_model` defaults both mixtures to `covariance_type="full"`, so every clusterless GMM fit goes through `_estimate_gaussian_covariances_full` ([gmm.py:69-113](src/non_local_detector/likelihoods/gmm.py#L69)). The two M-step reference tests, `test_covariance_updates_are_exact_for_tight_distant_components` and `test_covariance_updates_match_centered_reference` ([test_gmm_numerical_hardening.py:92](tests/likelihoods/test_gmm_numerical_hardening.py#L92) and [:130](tests/likelihoods/test_gmm_numerical_hardening.py#L130)), parametrize `["diag", "spherical", "tied"]`.

Evidence (reading). `grep -rn "_estimate_gaussian_covariances_full\|sklearn.mixture\|GaussianMixture(\|np.cov(\|covariances_" tests` gives no test that names the full estimator and no comparison with scikit-learn's `GaussianMixture`. Every assertion on a fitted `covariances_` compares two runs of the package: `test_gmm_numerical_hardening.py:211-285` (padded, rescaled and zero-weight fits), `test_gmm.py:479` (padded fit against `_em_fit_while_loop`), `test_clusterless_gmm_optimization.py:551` and `test_clusterless_weights.py:313, 453` (weighted against subset fits), `test_gmm_reproducibility.py:43` (repeat fits). The one EM test with an independent reference, `test_weighted_objective_and_restart_selection_use_pre_m_step_parameters`, checks `lower_bound_` and `means_`. The remaining users either set covariances by hand (`test_kde_gmm_equivalence.py:65`, `test_clusterless_gmm_log_intensity.py:71`) or read whatever was fitted (`test_gmm_process_normalization.py:74`, `test_marked_point_process_gof.py:180`). End-to-end thresholds are `LEVEL_TOLERANCE = 1.5` nats per spike for the GMM (`test_ground_truth_likelihoods.py:83`) and Spearman correlation above 0.3 (`test_likelihood_cross_model.py:189`), on isotropic mark clusters. `tests/test_golden_regression.py` does not use the GMM.

A wrong implementation that would still pass: `per_component` returning only the diagonal of its matrix (full behaving as diag), or the weighted covariance ignoring `sample_weight`. I did not run that mutation (the suite was not run); the statement rests on the list above.

Evidence (script). `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E3.py` is the missing comparison: 600 correlated 3-D rows, 3 components, soft responsibilities, unequal sample weights, against a float64 NumPy computation from the definition.

```text
component offset 0:    max |package - float64 reference| / max |reference| = 3.84e-07
    a diagonal-only estimator would differ by 3.21e-01; one ignoring sample_weight by 2.26e-02
component offset 1000: max |package - float64 reference| / max |reference| = 6.38e-07
    a diagonal-only estimator would differ by 1.00e+00; one ignoring sample_weight by 7.91e-02
```

So the estimator is correct today; the gap is only that nothing pins it.

Reach. Not applicable (test coverage). The code it leaves unpinned is on the public detector path.

Direction. Add `"full"` to the two parametrized reference tests and add the weighted, soft-responsibility comparison above at `rtol` about 1e-5.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E3.py`

### clusterless-gmm-glm.E4 (medium, confirmed): mark responsibilities are untested where components overlap

What is wrong. The rate maps are fit to soft counts from `MarkMixture.responsibilities` ([clusterless_mark_glm.py:180-197](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L180)), a NumPy float64 density used only at fit, through `_soft_cell_counts` (line 720). Predict uses a separate JAX density (`_masked_log_density`). `grep -rn "responsibilities\|log_component_density" tests` finds no call to either method. The predict-side density is checked against SciPy (`test_nonlocal_matches_a_direct_computation`, `test_local_matches_a_direct_computation_for_a_moving_animal`); the fit-side one is reached only through fixtures whose mark clusters are 10 to 15 standard deviations apart per feature.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E4.py` rebuilds the marks of the suite's two mark-GLM fixtures (simulation code copied from the test file), fits their mixtures with the default settings, and applies three deliberate errors to a copy of the method:

```text
track_1d (unit marks 60/100/140, sd 4), electrode 0: 1869 spikes, 3 components; largest distance of a responsibility from 0 or 1: 2.4e-28
    largest change in any responsibility: mixture weights dropped 3.6e-29; log-determinant dropped 7.9e-29; precision factor transposed 1.8e-28
track_1d, electrode 1: 1680 spikes, 3 components; 5.2e-27
    mixture weights dropped 4.5e-29; log-determinant dropped 1.4e-27; precision factor transposed 4.8e-27
2-D arena test (unit marks 60/120, sd 4), electrode 0: 872 spikes, 2 components; 1.2e-52
    mixture weights dropped 4.2e-53; log-determinant dropped 3.0e-56; precision factor transposed 1.2e-52
```

The tightest assertion on the fitted maps is `rtol=1e-5` (`test_2d_rate_maps_match_a_sorted_fit_with_the_true_units`), more than 20 orders of magnitude above these changes. `test_soft_counts_split_each_spike_by_its_sample_shares` sums over components, which any row-normalised matrix satisfies. `test_ground_truth_likelihoods.py` uses `MARK_SPACING=80, MARK_SD=8` (10 sd; read, not rerun). A gross error, such as uniform responsibilities, would fail the rate-map tests; an error that only matters under overlap would not.

The same script's second part is the direct test the suite lacks, two overlapping correlated components with weights 0.85 and 0.15:

```text
package against SciPy: max |difference| 2.9e-15
mixture weights dropped: 0.41;  log-determinant dropped: 0.15;  precision factor transposed: 0.86
```

So the method is correct today.

Reach. Not applicable (test coverage). The overlap regime is the one the module docstring's limitations describe, and where real tetrode marks are.

Direction. Add the SciPy comparison above as a unit test of `MarkMixture.responsibilities`.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E4.py`

### clusterless-gmm-glm.B1 (low, partly confirmed): float32 component means over many near-equal rows

What is wrong. `_estimate_gaussian_parameters` computes `jnp.matmul(resp.T, X, precision=HIGHEST) / nk` in float32 over all rows ([gmm.py:412-414](src/non_local_detector/likelihoods/gmm.py#L412)). Once a running partial sum passes 2^24 (1.7e7), float32 spacing is 2 or more and each added coordinate is rounded to it, a bias of the same sign on every row when the rows are nearly equal. The covariance, centred on that mean, gains the squared shift.

What is narrower than claimed. The size depends on which matmul kernel the shapes select, and the claim's 0.1 to 2 cm is the single-component (dot product) case. With the detector's default 32 occupancy components the error is 100 to 1,000 times smaller at the same row count, and with 2-D position it is negligible.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B1.py`. All references are NumPy/SciPy float64.

1. The claim's check, one component, all responsibilities one, rows at 300.37 with jitter sd 0.01: error 8.6e-3 cm at 10,000 rows, 0.251 cm at 100,000, 1.865 cm at 500,000 (variance 3.48 against 1.0e-4). With jitter sd 0.5: 1.7e-4, 0.074, 1.09 cm. Confirmed as stated for this shape.
2. One-hot components, component 0 holding the well rows (jitter 0.5), the others sharing 100,000 uniform rows. Error of component 0's mean in cm:

| components | well rows | 1-D position | 2-D position |
| --- | --- | --- | --- |
| 2 | 100,000 | 2.7e-4 | 7.4e-2 |
| 2 | 500,000 | 1.2e-1 | 1.09 |
| 32 | 100,000 | 2.7e-4 | 1.6e-6 |
| 32 | 200,000 | 4.4e-4 | 1.6e-5 |
| 32 | 300,000 | 4.4e-2 | 3.1e-5 |
| 32 | 500,000 | 1.2e-1 | 5.9e-6 |
| 32 | 1,000,000 | 1.2e-2 | 2.2e-5 |

   For 1-D position the jump between 200,000 and 300,000 rows at 300 cm is where a four-lane partial sum passes 2^24. The bad 2-D case is two components only.
3. `GaussianMixtureModel.fit`, 2 components, `reg_covar=1.0`, the claim's second check: well mean off by 0.041 cm at 100,000 well rows and 0.235 cm at 500,000 (variance 1.055 against 1.0001).
4. Through `NonLocalClusterlessDetector.fit` with `clusterless_gmm` defaults, a 1-D track at 500 Hz where the animal spends 12 s of every 40 s at each well (10.37 and 300.37 cm, jitter sd 0.5 cm). The comparison is the package's float32 M-step against a float64 M-step on the same responsibilities, computed from the fitted occupancy model:

| recording | rows in the 300 cm well component | float32 minus float64 mean | fitted sd | largest over 32 components | max change in log occupancy at resolved bin centers |
| --- | --- | --- | --- | --- | --- |
| 20 min (600,000 rows) | 182,933 | -2.3e-4 cm | 1.152 cm | 4.1e-3 cm | 1.1e-3 nats |
| 40 min (1,200,000 rows) | 365,818 | -2.5e-2 cm | 1.154 cm | 3.8e-2 cm | 5.2e-2 nats |

   The well component at 10 cm is off by 2e-6 to 2e-5 cm in both, because its sum stays small.

Reach. Public detector path, for the occupancy mixture with 1-D (linearized) position when one component holds more than about 2e5 rows at a few hundred cm: long recordings at 500 Hz with long dwell far from the origin. At 40 min the effect is 2 % of the component's width and at most 0.05 nats in log occupancy; from the table it would reach about 0.1 cm at 500,000 rows. 2-D position (below 4e-5 cm at 1e6 rows) and the per-electrode joint mixtures (64 components, at least 2 columns, far fewer rows) are not affected. `gmm_components_occupancy` of 1 or 2 selects the worse kernels, but a single component spans the whole track, where a 1 cm shift is immaterial. These numbers are for XLA CPU on arm64; x86 vector widths and GPU reductions order the sum differently and were not run.

Existing tests. None compares means on 1e5 or more rows with a float64 reference; `test_gmm_numerical_hardening.py` passes NumPy means into the covariance tests (2 to 400 rows) and checks fitted means on 5 and 12 rows.

Direction. Sum the contraction in short partial products, as `_blocked_contraction` does for the transition counts (`discrete_state_transitions.py:242-262`), or subtract a common reference point from `X` before the product and add it back. A regression test is part 2 of the script at 32 components, 1-D, 500,000 rows (0.12 cm now).

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B1.py`

### clusterless-gmm-glm.E1 (low, partly confirmed): the per-block full-size temporary exists only on the GMM tiled path

What the claim says. On CPU, `deterministic_row_add` builds `segment_sum` into zeros of `(n_rows, tile_columns)`, then slices, adds and writes back ([common/reductions.py:330-337](src/non_local_detector/likelihoods/common/reductions.py#L330), and its docstring says so), inside a `fori_loop` over spike blocks in the mark-GLM kernel ([clusterless_mark_glm.py:891](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L891)) and the GMM kernels ([clusterless_gmm.py:264](src/non_local_detector/likelihoods/clusterless_gmm.py#L264), [:170](src/non_local_detector/likelihoods/clusterless_gmm.py#L170)), so each block costs a pass over the whole likelihood.

What is true. That is the traced program, not the compiled one. When the tile is the whole width, XLA folds `output + scatter_add(zeros, rows, values)` into one scatter into the loop-carried output, in place. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E1.py` compiles the three kernels for abstract shapes (16,000 padded spikes, blocks of 1,000, 500 bins, 8 components) and reads the compiled workspace in MB:

```text
 n_rows   output   mark GLM   GMM untiled   GMM tiled, one call, 100 of 500 columns
   2000      3.8        3.8          45.8        1.1   (n_rows x 100 x 4 bytes = 0.8)
  20000     38.1        3.8          45.8        8.0   (n_rows x 100 x 4 bytes = 7.6)
 200000    381.5        3.8          45.8       76.7   (n_rows x 100 x 4 bytes = 76.3)

Optimized HLO, 2,000 rows: operations on a full-height array
  mark GLM kernel:  scatter f32[2000,500]; no dynamic-slice, dynamic-update-slice or broadcast
  GMM tiled kernel: dynamic-slice f32[2000,100], scatter f32[2000,100], dynamic-update-slice f32[2000,500]
```

- Mark GLM and untiled GMM (the defaults, and the claim's failure scenario): refuted. The workspace is the same at 2,000 and 200,000 rows and the only full-height operation is the scatter of a block's rows into the output. Peak memory equals the arguments. The predicted "terabytes of memory traffic" for a 20 min mark-GLM decode does not occur on this backend.
- GMM with `bin_tile_size < n_bins` (`_accumulate_log_likelihood_block`): confirmed. Each call copies the `(n_rows, tile)` slice out, scatters into it and writes it back, so one spike block costs about two passes over the whole likelihood summed over its tiles. The comment at `clusterless_gmm.py:1292-1294` ("working arrays remain O(block_size x tile_size)") is wrong on CPU.

Reach. The confirmed part is on the public detector path only when `bin_tile_size` is set. Not checked on JAX 0.12 (CI) or off CPU, where `deterministic_row_add` takes the other branch.

Already known? No. `CHANGELOG.md:553` describes the off-CPU change only.

Existing tests. Values and compile counts only (`test_deterministic_spike_reduction.py`, `test_clusterless_gmm_padding.py`).

How to measure. On CPU, call `predict_clusterless_gmm_log_likelihood` (non-local) on a small fitted model with `bin_tile_size=100` of 500 bins and 16,000 decode spikes all inside the first 2,000 bins, once with 2,000 and once with 200,000 decode bins; time the second call of each. The spike work is identical, so growth is the slice copies.

Direction. Folding the tiled path into the padded compiled kernel (E2) removes this. The `deterministic_row_add` docstring should say that the full-width case compiles to an in-place scatter and only a proper tile is copied.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E1.py`

### clusterless-gmm-glm.B2 (low, confirmed): GMM fit reports a NaN feature as "X contains non-finite values"

What is wrong. `fit_clusterless_gmm_encoding_model` converts the in-support features ([clusterless_gmm.py:886](src/non_local_detector/likelihoods/clusterless_gmm.py#L886)) and passes `[position, features]` to the mixture fit (line 946) without checking them. The only finiteness check is `GaussianMixtureModel._validate_fit_inputs` ([gmm.py:1148-1161](src/non_local_detector/likelihoods/gmm.py#L1148)), whose message is about `X`. The mark GLM calls `validate_finite(..., "spike_waveform_features")` at its line 595.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B2.py` puts one NaN in a training feature of electrode 2 of 3 and calls `NonLocalClusterlessDetector.fit` with each clusterless algorithm:

```text
clusterless_gmm: ValidationError
    X contains non-finite values
    Expected: all entries of X with positive weight are finite
    Got: X has NaN or Inf entries
    Hint: Remove or impute NaN/Inf samples before fitting
    Example:
        X = X[np.all(np.isfinite(X), axis=1)]
clusterless_kde, clusterless_mark_glm, clusterless_diffusion: ValidationError
    spike_waveform_features must contain only finite values
```

None of the four names the electrode; the difference is that the GMM names an array the user never passed and an example they cannot apply.

Reach. Public detector path (the detector validates spike times but not features before the fit).

Existing tests. `test_clusterless_weights.py:303` expects `ValidationError` matching only "non-finite"; `test_gmm.py:241` pins the `X` text for the bare mixture.

Direction. Validate the supported, positive-weight features in the clusterless fit with the shared `validate_finite` before the joint fit, keeping the rule that zero-weight rows may be non-finite.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B2.py`

### clusterless-gmm-glm.E5 (low, mechanism confirmed, effect unmeasured here, already recorded): single-thread KMeans over all rows at every GMM fit

What is true. `_initialize_kmeans_resp` runs `KMeans(n_clusters, init=kmeans_init, n_init=kmeans_n_init, random_state=seed).fit(X_np, sample_weight)` on every kept row with scikit-learn's default `max_iter=300`, inside `threadpool_limits(limits=1, user_api="openmp")` whenever a seed is set ([gmm.py:1554-1570](src/non_local_detector/likelihoods/gmm.py#L1554)). `_fit_gmm_density` is the only constructor call in `src` and always uses `init_params="kmeans"` with `gmm_random_state=0` by default; it runs once for occupancy (every position sample) and once per electrode with spikes ([clusterless_gmm.py:849](src/non_local_detector/likelihoods/clusterless_gmm.py#L849), [:946](src/non_local_detector/likelihoods/clusterless_gmm.py#L946)). The only bypass is supplying all three init arrays, which `_fit_gmm_density` does not do. The mark GLM caps its scikit-learn fit at 20,000 spikes; the GMM has no cap.

How hot. Once per mixture per encoding fit. It repeats per EM iteration only with `estimate_encoding_model=True`, which defaults to False.

Already recorded. `CHANGELOG.md:722` introduces the single thread for bit-identical seeded fits and gives its cost: fit time unchanged at 20,000 spikes (0.3 to 0.5 s) and 2.1 s to 4.9 s at 200,000 spikes with 6 features and 64 components on an 18-core CPU. That measurement supports the claim that KMeans is more than half of a CPU fit at that size. The reviewer's "tens of seconds per electrode" at 5e5 to 1e6 spikes is a linear extrapolation of it and was not measured; nothing was measured on a GPU. What the CHANGELOG does not record is the proposal: a seeded subsample would keep reproducibility.

Existing tests. `test_gmm_reproducibility.py` (bit-identical refits) and `test_gmm.py::test_kmeans_first_restart_preserves_random_state` pin the current seeding; none measures time.

How to measure. For clustered `X` of shape (200,000, 6) and 64 components, time `model._initialize_kmeans_resp(X, key, 0)` and `model._fit_single(X, params)` after a warm-up, on CPU and on a GPU host.

Direction. Run KMeans on a seeded subsample and label all rows by nearest centre, comparing the final `lower_bound_`; the planned warm start removes it from refits.

### clusterless-gmm-glm.E6 (low, confirmed; memory measured at small size, time unmeasured): fit-time mark responsibilities allocate (n_spikes, n_components, n_features) arrays

What is wrong. `log_component_density` forms `marks[:, None] - self.means[None]`, an `np.einsum("nkd,kde->nke", ...)` result and `standardized**2`, each `(n_spikes, n_components, n_features)` float64 ([clusterless_mark_glm.py:167-177](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L167)). Two are alive at once. It is called from `_soft_cell_counts` (line 720) on every positive-weight encoding spike of an electrode (`marks = electrode_marks[spike_index[positive]]`, line 616), not on the `mark_fit_max_spikes` subsample. `fit_rate_maps` invokes the callable once, so this is once per electrode per fit.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E6.py` (`tracemalloc`, 20,000 spikes, 32 components, 16 features; one such array is 78 MB):

```text
MarkMixture.responsibilities peak allocation: 161 MB (2.06 such arrays)
per-component loop peak allocation:            33 MB; max |difference| in responsibilities 4.7e-31
extrapolated peak at 500000 spikes, 32 components, 31 features: 7.6 GB
extrapolated peak at 1000000 spikes, 32 components, 4 features: 2.0 GB
extrapolated peak at 100000 spikes, 16 components, 4 features: 0.1 GB
```

The extrapolations are arithmetic from the measured factor of 2.06, not runs. The reviewer's "8 to 12 GB" is 7.6 GB by this count.

Reach. Public detector path, host memory at fit. Negligible for tetrodes (0.1 GB at 100,000 spikes); it matters for high-channel shanks with 31-D marks.

Existing tests. None measures memory for the mark-GLM fit. The behaviour reviewer's third one-line item is this same finding.

How to measure time. Time both functions in the script at 200,000 spikes.

Direction. Loop over components, holding one `(n_spikes, n_features)` block, as the JAX density at predict does.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E6.py`

### clusterless-gmm-glm.E7 (low, confirmed): estimator options only tests reach

What is true. `_fit_gmm_density` ([clusterless_gmm.py:535-545](src/non_local_detector/likelihoods/clusterless_gmm.py#L535)) is the only `GaussianMixtureModel(...)` call in `src` and fixes `init_params="kmeans"`, `kmeans_init="k-means++"`, `kmeans_n_init=1`, leaving `n_init=1`. So the restart loop beyond the first pass with its discarded-restart warning, `_initialize_random`, the derived KMeans seeds for `init_index > 0`, and `predict` / `predict_proba` ([gmm.py:1414-1448](src/non_local_detector/likelihoods/gmm.py#L1414)) have no production caller.

What I searched. `grep -rn "predict_proba\|_initialize_random\|n_init=\|init_params=\|kmeans_init=\|kmeans_n_init"` over `src tests docs notebooks scripts benchmarks research`: hits in `gmm.py`, `clusterless_gmm.py:541-543`, `tests/likelihoods/test_gmm*.py`, two harness copies under `docs/performance_artifacts/`, and the saved-model field list `model_format/_builtins.py:110-123`. The only `.predict_proba(` call in `src` is scikit-learn's in `fit_mark_mixture`. No `.predict(` on a GMM in `tests/likelihoods/test_gmm*.py`. `gmm.py` has no `__all__`; neither `non_local_detector/__init__.py` nor `likelihoods/__init__.py` exports the class; `mkdocs.yml` and `docs/*.md` do not reference `likelihoods.gmm`. The local Spyglass checkouts (`~/Documents/GitHub/spyglass/src`, `spyglass-nld-contracts`) contain no `GaussianMixtureModel`, `likelihoods.gmm`, `clusterless_gmm` or `mark_glm`. `git ls-tree -r v0.6.9` has no GMM file, so no released artifact stores these fields; `.nld` files written from unreleased main do store the init fields (`gmm_init`), so the reader has to tolerate their absence if they go.

Tests that exist only for these options: `test_gmm.py::test_kmeans_restarts_differ_across_inits`, `::test_discarded_restarts_are_reported`, `test_gmm_numerical_hardening.py::test_weighted_objective_and_restart_selection_use_pre_m_step_parameters`, and the `init_params="random"` parametrizations (`test_gmm.py:443`, `test_gmm_numerical_hardening.py:227` and `:380`). `test_gmm.py::test_kmeans_first_restart_preserves_random_state` also builds its model with `n_init=5`.

Direction. Remove the unreachable options and their tests together; keep `weights_init` / `means_init` / `covariances_init`, which the planned warm start uses.

### clusterless-gmm-glm.E8 (low, confirmed): documented block and tile memory omits the component factor

What is wrong. The predict docstring says `spike_block_size` "Reduces memory from O(n_spikes x n_bins) to O(spike_block_size x n_bins)" and `bin_tile_size` to "O(spike_block_size x bin_tile_size)" ([clusterless_gmm.py:1088-1096](src/non_local_detector/likelihoods/clusterless_gmm.py#L1088)); the comments at 1263-1264 and 1292-1294 say the same and that the only recording-length array is the returned likelihood. The scoring intermediate is a `(block * n_bins, n_dims)` point array and a stacked `(n_components, block * n_bins)` Mahalanobis array from `lax.map` (`gmm.py:488`), then the weighted log probabilities before the logsumexp. The tiled path's `score_samples` also returns the unused `(N, K)` log responsibilities.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E8.py` (compile only; one block of 1,000 spikes, 6 mark features, 1-D position):

```text
 n_bins  components  block x n_bins x 4 B   compiled workspace   ratio
    500           1                1.9 MB             26.7 MB    14.0
    500          64                1.9 MB            249.9 MB   131.0
   2000           1                7.6 MB            106.8 MB    14.0
   2000           8                7.6 MB            221.3 MB    29.0
   2000          64                7.6 MB            999.5 MB   131.0
Tiled path, one estimate_log_prob_resp call on 1000 spikes x 500-bin tile, 64 components:
   workspace + returned arrays 259.4 MB (124.0 MB returned, including the unused log responsibilities), against 1.9 MB
```

The reviewer's "512 MB with several copies in flight" at 2,000 bins and 64 components is 999.5 MB of compiled workspace on XLA CPU. The CPU `(n_rows, tile)` copy in the tiled path is shown under E1; for the untiled path that part of the claim is wrong (E1).

Reach. Whoever sizes `spike_block_size` or `bin_tile_size` from the docstring, which detector users set through `clusterless_algorithm_params`. The direction of the advice (smaller block, less memory) is right; the size is off by about two orders of magnitude at the default 64 joint components.

Existing tests. `memory_analysis` tests exist for the KDE and diffusion likelihoods only.

Direction. State the workspace as proportional to `spike_block_size x n_bins x n_components` with the measured constant, and correct the two comments.

Script: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E8.py`

## Refuted and unverified

No finding is refuted in full and none is left unverified. Parts that did not hold:

- E1, for the mark-GLM kernel and the default GMM kernel: the per-block `(n_rows, n_bins)` temporary does not exist in the compiled program on XLA CPU (workspace 3.8 MB and 45.8 MB at both 2,000 and 200,000 rows). The claim's failure scenario, a 20 min mark-GLM decode, is therefore wrong. The `deterministic_row_add` docstring that the reviewer relied on describes the traced program.
- B1, for the size through a detector: 2.3e-4 cm (20 min) and 0.025 cm (40 min) with the default 32 occupancy components, not 0.1 to 2 cm, and no effect with 2-D position.
- E2, for the count: at most `2 * spike_block_size` shapes per function can exist for one mixture shape, so "6,400 compilations never reused" overstates the bound for 32 electrodes and 50 chunks.

Not settled within the limits, and what would settle it:

- B1 and E1 on x86, on a GPU and on JAX 0.12: rerun the two scripts there (B1 needs under 1 GB; E1 compiles only).
- Run time for E1 (tiled path), E2, E5 and E6: the "How to measure" lines above; E2 and E5 at realistic size need a GPU host.
- E3 and E4 mutations against the suite: edit a scratch copy as each reviewer describes and run `pytest tests/likelihoods -k "gmm"` and `tests/likelihoods/test_clusterless_mark_glm.py`. The suite was not run here.

## Reviewers' notes, copied for the record

### Behaviour reviewer

Coverage: Read in full: clusterless_gmm.py, gmm.py, clusterless_mark_glm.py. Also read in full to follow calls: clusterless_spikes.py, mark_reference.py, encoding_model.py, encoding_time.py, common/{padding,reductions,spike_rows,position,weights,numerics,validation}.py; the registry part of likelihoods/__init__.py; fit_rate_maps, glm_rates and make_spline_predict_matrix in sorted_spikes_glm.py; scikit-learn 1.8 BayesianGaussianMixture internals; the phase-4 plan and CHANGELOG entries. Skimmed: detector fit path (models/base.py), saved-model key filtering, model-checking GMMElectrode, test names. Not reached: fit_poisson_regressions, TrackGraphBasis internals, most test bodies. Nothing was executed.

Checked and found sound: GMM intensity algebra and Hz units with event weights and exposure weights; position marginal for all four covariance types; the unresolved-occupancy rule at all five uses (fit-time bins, tiled and untiled non-local spikes, local expected counts, local spike terms), consistent after reload; tile and untiled paths use the same formula and local row ids; padded spike counts are whole blocks and padding rows are dropped; -inf handling through logaddexp. Mark GLM: weighted variational overrides against scikit-learn 1.8 (M-step, initialisation, bound, priors, tolerance scaling), soft-count indexing, scaled matrix product cannot reach log(0) for finite marks, local and non-local use the same rates, zero-rate electrodes in both paths.

Additional one-line items (not verified, except where noted):

- gmm.py:859: GaussianMixtureModel is the only array-holding dataclass in the package without eq=False; comparing two fitted models with equal settings raises ValueError (ambiguous array truth value) and instances are unhashable, unlike MarkMixture and MarkReference.
- clusterless_mark_glm.py:361-367: fit_mark_mixture subsamples max_spikes uniformly among all positive-weight spikes; with EM posterior weights (most near zero) the kept 20,000 carry a small share of the available weighted spikes, so the mixture and the one-spike pruning see far fewer effective spikes than exist. Detector 0/1 mask weights are unaffected.
- clusterless_mark_glm.py:167-178: MarkMixture.log_component_density builds (n_spikes, n_components, n_features) float64 temporaries for every positive-weight spike at fit; mark_fit_max_spikes does not bound it (about 4 GB per temporary at 5e5 spikes, 32 components, 31 features). (Same as E6, confirmed there.)
- clusterless_gmm.py:1250 and 1506: a decode mark finite in float64 but beyond float32 range (3.4e38 or more) gives a NaN row in the GMM, while the mark GLM scores it as background (_masked_log_density); only unrealistic marks.
- clusterless_mark_glm.py:375-385: a mark mixture that does not converge surfaces as scikit-learn's ConvergenceWarning naming max_iter and tol, not the electrode or mark_max_iter / mark_tol; the GMM's non-convergence NumericalWarning (gmm.py:1377-1384) also names no electrode.
- Documented return schemas: the mark-GLM fit docstring gives summed_ground_process_intensity and mean_rates as jax.Array (both are np.ndarray, clusterless_mark_glm.py:679-680), and the GMM fit's Returns list omits environment_grid (clusterless_gmm.py:767-785). (Seen while reading: both statements match the code.)

### Engineering reviewer

Coverage: Read in full: clusterless_gmm.py, gmm.py, clusterless_mark_glm.py; also clusterless_spikes.py, common/padding.py, common/position.py, common/reductions.py, and parts of common/spike_rows.py, clusterless_kde.py (1159-1270), models/base.py (likelihood dispatch, chunking), likelihoods/__init__.py (registry), model_format/_builtins.py (GMM fields). Tests read: test_clusterless_gmm_padding, `_log_intensity` (1-360), `_optimization`, `_unresolved_occupancy` (1-400), `_overflow`, test_gmm, test_gmm_numerical_hardening, test_gmm_process_normalization, test_clusterless_mark_glm. Skimmed by search: test_gmm_convergence, test_gmm_reproducibility, test_kde_gmm_equivalence, test_ground_truth_likelihoods, test_likelihood_cross_model, test_algorithm_contract. Not reached: test_clusterless_weights, test_clusterless_mark_background, model-checking tests, fit_rate_maps internals. Nothing was run.

Checked and found sound: The occupancy-threshold fix is applied in every use in this unit (fit-time bin intensities, non-local tiled and untiled, local expected counts and spike terms). All jits are module-level with hashable static arguments; the untiled GMM kernel and the mark-GLM kernels pad spikes and components so electrodes and chunks share executables; weighted GMM fits pad kept rows on the host. E-step and M-step map over components and avoid (K, N, D). Full-covariance scoring and the position marginal are checked against SciPy; GMM log-intensity tests use closed-form float64 references; mark-GLM predict (local and non-local) is checked against a SciPy computation. Local paths keep recording-length position on the host. The GMM and mark GLM are absent from v0.6.9, so no released artifact holds them. (The v0.6.9 statement was rechecked here with `git ls-tree -r v0.6.9`: true.)

Additional one-line items (not verified, except where noted):

- performance (low): the untiled GMM kernel recomputes the DxD whitening of every bin for every spike (clusterless_gmm.py:257-262); precisions_chol is triangular, so `(x-mu_x)R[:dx]` can be formed once per electrode and `(m-mu_m)R[dx:]` once per spike, cutting per-pair work from D^2+D to n_mark_dims multiply-adds and removing the `(block*n_bins, D)` point arrays.
- performance (low): the mark-GLM local path builds dense design matrices unblocked, (n_rows, n_basis) at clusterless_mark_glm.py:1111 and (n_spikes, n_basis) per electrode at 1176-1183; spike_block_size is not applied there, and 1e6 rows x 500 tensor-spline columns is 4 GB float64 on the host before the device copy. (Seen while reading: the two matrices are built as described.)
- performance (low): _estimate_gaussian_covariances_full passes resp.T to lax.map (gmm.py:109), a (K, N) transposed copy each M-step that the diag and tied variants' comments say they avoid. (Seen while reading: line 109 does pass `resp.T`.)
- performance (low): compute_local_log_likelihood passes host interp_pos to the jitted expected-count kernel once per electrode (clusterless_gmm.py:1517-1524), re-transferring (n_rows, dims) each time. (Seen while reading: `interp_pos` is a host array at that call.)
- docs (low): fit_clusterless_mark_glm_encoding_model's Returns section says jax.Array for summed_ground_process_intensity and mean_rates (537-540) but both are NumPy (679-680); lines 665-669 round-trip through the device for nothing. (Seen while reading: true.)
- docs (low): ValidationError examples and warnings in gmm.py name a class GaussianMixture that does not exist (957-1026, 1379, 1394); the comment at 945-946 cites a circular import although exceptions is imported at module top (line 28). (Seen while reading: true.)
- maintainability (low): _gmm_sample_weight's only call passes weights_was_none=False (clusterless_gmm.py:814-816), so the parameter, its branch and half its docstring are unreachable. (Seen while reading: true.)
- maintainability (low): gmm_requested_components['gpi'] and effective_gpi_components duplicate the joint counts now that the GPI is the joint's marginal (clusterless_gmm.py:866, 934, 985, 990). (Seen while reading: true.)
- tests (low): the non-local reference in test_clusterless_gmm_padding.py:147 omits background_rate (invisible at atol 1e-4), and the comment at test_clusterless_gmm_optimization.py:256-260 still describes -inf overflow bins as expected after the threshold fix.
- maintainability (low): the log_occupancy_threshold=None decode-as-fitted path (optional TypedDict key, None branches in three places, four tests) serves only models saved from unreleased main; git ls-tree v0.6.9 has no GMM file.
