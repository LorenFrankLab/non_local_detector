# Model checking: time rescaling, conditional marks, HPD, posterior consistency: verified review findings (main at 23369aa3, 2026-11-19)

Fifteen findings from two reviewers who read the code without running it. All fifteen are confirmed; none is refuted and none is left unverified. Two describe the same defect (E5 duplicates B1). Four are medium and the rest are low.

The one that changes numbers is B1: `get_highest_posterior_threshold` returns a threshold one ulp above its boundary bin in 1 to 5% of rows when the rows do not sum to 1, which is every per-state slice of a multi-state posterior. The region then loses that bin, and every bin tied with it.

None of the findings is in the audit plan (`.claude/docs/plans/numerical-audit-fixes/`), CHANGELOG `[Unreleased]`, an open issue or an open PR. The CHANGELOG entry for the density-ranked HPD (line 61) does say that `coverage` is validated only with the new arguments and that other calls "return exactly what they did", which is the asymmetry B2 reports.

Reproduction scripts are in [repro/model-checking/](repro/model-checking/). Each runs from the repository root with `uv run python <script>` in under a minute, and each starts with the claim and the output observed on 2026-11-19 (macOS arm64, float32 default). `non_local_detector.__file__` was `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`.

No function in this unit is called by a detector's `fit` or `predict`. "Reach" below says whether a finding shows up when arrays taken straight from a detector (its results or `encoding_model_`) are passed to the public model-checking function, or only on a direct call with an input a detector does not produce.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| model-checking.B1 | correctness | confirmed | medium | [src/non_local_detector/model_checking/highest_posterior_density.py:81](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L81) | The mass threshold is `(x / const) * const`; on rows that do not sum to 1 it lands one ulp above the boundary bin in 1 to 5% of rows and drops that bin and its ties. |
| model-checking.E1 | performance | confirmed (effect unmeasured) | medium | [src/non_local_detector/model_checking/_clusterless_models.py:192](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L192) | Each `ircm_transform` call on a KDE model evaluates the shared occupancy KDE along the whole trajectory again. |
| model-checking.E2 | performance | confirmed (effect unmeasured) | medium | [src/non_local_detector/model_checking/clusterless.py:541](../../../../src/non_local_detector/model_checking/clusterless.py#L541) | `mdci_transform` rebuilds the `(n_bins, n_encoding)` position kernel and rescans the trajectory in every 512-spike chunk. |
| model-checking.E3 | tests | confirmed | medium | [tests/model_checking/test_marked_point_process_gof.py:573](../../../../tests/model_checking/test_marked_point_process_gof.py#L573) | IRCM's `u` from a fitted KDE or diffusion model is tested only statistically; a 5% error in the ground intensity moves `u` by 0.018 against a band of 0.039. |
| model-checking.B5 | contracts | confirmed | low | [src/non_local_detector/model_checking/posterior_consistency.py:86](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L86) | KL consistency is NaN in every row of a detector result that has non-interior bins (1,000 of 1,000 rows on a 2-D track). |
| model-checking.B4 | contracts | confirmed | low | [src/non_local_detector/model_checking/posterior_consistency.py:167](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L167) | HPD overlap is 0.0 for a row without mass, where the HPD threshold and size are NaN. |
| model-checking.B2 | contracts | confirmed | low | [src/non_local_detector/model_checking/highest_posterior_density.py:72](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L72) | The mass path accepts `coverage=95`, 0, negative and NaN silently; the `bin_width` path raises. |
| model-checking.B3 | contracts | confirmed | low | [src/non_local_detector/model_checking/sorted_spikes.py:883](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L883) | Column inputs: `point_process_residuals` returns `n_time**2` values, and the uncorrected `uniform_rescaled_ISIs` returns zeros or NaN. |
| model-checking.B6 | contracts | confirmed | low | [src/non_local_detector/model_checking/highest_posterior_density.py:212](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L212) | `get_HPD_spatial_coverage` rejects a stacked 2-D detector posterior without naming `unstack`, and its message says any `_position` suffix qualifies. |
| model-checking.B7 | contracts | confirmed | low | [src/non_local_detector/model_checking/sorted_spikes.py:711](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L711) | `uniform_rescaled_ISIs` defaults to the short-trial adjustment and `TimeRescaling` does not. |
| model-checking.E4 | performance | confirmed (multiples measured at 40 MB) | low | [src/non_local_detector/model_checking/highest_posterior_density.py:66](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L66) | HPD thresholds allocate 3.3 times (mass) and 10 times (density) the float32 posterior on top of it, with no chunking over time. |
| model-checking.E5 | maintainability | confirmed (duplicate of B1) | low | [src/non_local_detector/model_checking/highest_posterior_density.py:81](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L81) | The mass and density threshold rules are two copies that already differ in the way B1 describes. |
| model-checking.E6 | tests | confirmed | low | [src/non_local_detector/model_checking/sorted_spikes.py:691](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L691) | No test runs the short-trial adjustment of the uncorrected transform. |
| model-checking.E7 | performance | confirmed (effect unmeasured) | low | [src/non_local_detector/model_checking/sorted_spikes.py:199](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L199) | `TimeRescaling` scans all samples once per trial and recomputes the transform in every method. |
| model-checking.E8 | docs | confirmed | low | [src/non_local_detector/model_checking/conditional_marks.py:188](../../../../src/non_local_detector/model_checking/conditional_marks.py#L188) | `from_gmm` documents a scikit-learn `GaussianMixture` and raises `AttributeError` on one. |

## Confirmed findings

### model-checking.B1 (and E5): the HPD mass threshold can exceed its boundary bin by one ulp (medium)

**What is wrong.** `get_highest_posterior_threshold` divides the sorted row by its sum ([lines 66-68](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L66)) and returns the selected entry multiplied by the sum again ([lines 81-84](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L81)). In IEEE arithmetic `(x / c) * c` is not always `x`. When it rounds up, `posterior >= threshold` (the test both callers use, [highest_posterior_density.py:230](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L230) and [posterior_consistency.py:156](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L156)) drops the boundary bin and every bin tied with it, so the region holds less than `coverage`. `_highest_density_threshold` returns the sorted density itself, from the same division the membership test uses ([lines 121-123, 134](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L121)), and does not have the problem. That is the divergence E5 reports.

**Evidence.** Reference in every case: a float64 loop that sorts the row, accumulates until the fraction of the row's mass reaches `coverage`, and takes that bin's own mass as the threshold.

`uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-checking/model-checking.B1.py`

- `[[1.5234375, 0.2265625]]`, coverage 0.95: threshold 0.22656250000000003 against a boundary bin of 0.2265625. The mask is `[True, False]`, so the region holds 87.1% of the row in one bin; the reference region is both bins.
- float32 `[[1.52734375, 0.22265625]]`: threshold 0.2226562649 against 0.22265625; `get_HPD_spatial_coverage` returns 1.0 where the reference is 2.0.
- Ties, `[[0.25, 0.056640625, 0.056640625, 0.07421875]]`, coverage 0.8: both tied bins drop out and the region holds 74.1%.

How often, on 20,000 rows of 50 bins:

| rows | dtype | threshold equals no bin | threshold above boundary bin = region short of 95% | smallest fraction held |
| --- | --- | --- | --- | --- |
| uniform draws times 0.3 (unnormalised) | float64 | 8.96% | 4.45% | 0.9392 |
| same | float32 | 8.69% | 4.32% | 0.9365 |
| Dirichlet(1) times U(0.1, 0.9) | float64 | 6.44% | 3.20% | 0.9401 |
| same | float32 | 7.98% | 4.09% | 0.9390 |
| first set, normalised to sum 1 | float64 | 0.00% | 0.00% | 0.9500 |
| first set, normalised to sum 1 | float32 | 0.00% | 0.01% | 0.9500 |

`_highest_density_threshold` with unit widths is short in 0.00% of the unnormalised rows. The 0.01% in the last line is the float32 cumulative sum meeting float32(0.95), not the round trip; the density path shows the same 0.01%.

Through a detector, `uv run python .../model-checking.B1_detector.py`: `ContFragSortedSpikesClassifier` on a simulated 1-D track, 8 cells, 4,000 decoded bins, 2 cm bins, per-state slices `results.acausal_posterior.sel(state=...)`:

| slice | row sums | rows with region short of 95% | effect on `get_HPD_spatial_coverage` |
| --- | --- | --- | --- |
| Continuous | 0.7755 to 0.9998 | 1.05% | 2 cm (one bin) smaller in each such row |
| Fragmented | 0.0002 to 0.2245 | 4.52% | 2 cm smaller in each such row |
| sum over states | 1.0000 | 0.00% | none |

Worst case, `uv run python .../model-checking.B1_flat_rows.py`: a flat row (all 50 bins equal, row sum drawn U(0.01, 0.99)) has every bin tied with the boundary. The region is empty in 5.73% of 20,000 float64 rows and 5.53% of float32 rows, and `get_HPD_spatial_coverage` reports 0 cm for them and 100 cm for the rest. The same row normalised to sum 1 always keeps all 50 bins.

**Reach.** Detector output passed to the public function, when the rows do not sum to 1: one state's slice of any multi-state result. Rows that sum to 1 are unaffected, which covers single-state decoders (the tutorial's case) and `get_conditional_non_local_posterior`, which normalises. The usual size is one bin in 1 to 5% of rows; a boundary with ties loses all of them.

**Tests.** None covers it. `TestGetHighestPosteriorThreshold`, `TestGetHPDSpatialCoverage` and `TestHPDUnequalBinWidths::test_equal_widths_give_the_mass_region` use rows that sum to 1 and compare with tolerances; no test asserts the mass a region holds. `test_default_detector_conditional_nonlocal_posterior` checks only that thresholds are finite and positive.

**Direction.** Take the threshold from the unnormalised sorted row, or compute the mass threshold with the density function at unit widths so there is one rule. Thresholds then change by one ulp in the affected rows, which the CHANGELOG line "calls without these arguments return exactly what they did" would need to reflect. A test on unnormalised rows should assert that the threshold equals a bin of the row and that the region holds at least `coverage`.

Scripts: [repro/model-checking/model-checking.B1.py](repro/model-checking/model-checking.B1.py), [model-checking.B1_detector.py](repro/model-checking/model-checking.B1_detector.py), [model-checking.B1_flat_rows.py](repro/model-checking/model-checking.B1_flat_rows.py).

### model-checking.E1: IRCM evaluates the shared occupancy KDE along the trajectory for every electrode (medium, effect unmeasured)

**What is wrong.** `ircm_transform` builds a `KDEElectrode` and calls `ground_intensity` twice ([clusterless.py:397-400](../../../../src/non_local_detector/model_checking/clusterless.py#L397)). Each call evaluates `kde_log_density(self.occupancy_model, positions)` ([_clusterless_models.py:193-195](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L193)), and the constructor evaluates the occupancy at the bins ([lines 188-190](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L188)). None of the three depends on the electrode, and nothing caches them. The fit already stores the bin values as `model["log_occupancy"]` ([clusterless_kde.py:1662, 1731](../../../../src/non_local_detector/likelihoods/clusterless_kde.py#L1662)).

**How often it runs.** Once per `ircm_transform` call, so once per electrode in the per-tetrode loop of `docs/tutorials/06_choosing_and_checking_models.py:593-604`. It is not in any fit, predict or EM path.

**Evidence.** `uv run python .../model-checking.E1.py` records every `kde_log_density` call for 3 electrodes (2,000 encoding position samples, 1,500-sample checked period). Each electrode makes the same five calls: occupancy at bins (36, 2000), ground process along the trajectory (1500, n_enc), occupancy along the trajectory (1500, 2000), then both at the spike positions. Occupancy kernel evaluations total 9,688,000 for the three electrodes against 518,705 electrode-specific ones, so 95% of the kernel evaluations are the shared term. The occupancy along the trajectory is bit-identical for the three electrodes, and the constructor's occupancy at bins equals `model["log_occupancy"]` exactly.

The recompile claim holds in part: `_compiled_scaled_kde_log_density` is jitted per `(n_points, n_samples)` shape, and four of the five shapes differ between electrodes (they contain the electrode's encoding or test spike count). The `(n_time, n_occupancy)` shape is the same for every electrode and compiles once.

The reviewer's figure (3.6e11 kernels per electrode at 6e5 samples in both periods, minutes per electrode) follows from the shapes but was not timed. The transform also computes the mark CDFs, `n_test x n_encoding x n_features` normal CDFs in NumPy, so the share of the whole call is unknown.

**To measure at small size.** Fit a KDE model with about 40,000 position samples and 4 electrodes, wrap `kernel_density.true_kde_log_density` with a timer keyed on its shapes, and run `ircm_transform` per electrode with `jax.config.update("jax_log_compiles", True)`. Compare the time in the `(n_time, n_occupancy)` call with the total.

**Tests.** None on cost. `test_marked_point_process_gof.py` uses one electrode.

**Direction.** Evaluate the occupancy along the trajectory once and reuse it across electrodes, through an entry point that takes several electrodes or a cache keyed on the occupancy model and positions; read `model["log_occupancy"]` for the bins when the model has it.

Script: [repro/model-checking/model-checking.E1.py](repro/model-checking/model-checking.E1.py).

### model-checking.E2: MDCI rebuilds the position kernel and rescans the trajectory in every 512-spike chunk (medium, effect unmeasured)

**What is wrong.** In the loop at [clusterless.py:539-555](../../../../src/non_local_detector/model_checking/clusterless.py#L539), `KDEElectrode.log_intensity_at_bins` calls `_log_position_kernel_at_bins()` ([_clusterless_models.py:211-216](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L211)), which builds the float64 `(n_bins, n_encoding)` kernel from scratch. `_log_matmul_exp` then forms `log_a - row_shift` and its exponential ([line 582](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L582)), two more arrays of that shape, neither blocked over rows. The kernel does not depend on the chunk's marks. `_time_in_bins` runs `np.diff`, `searchsorted` and two `np.add.at` over all `n_time` samples for each chunk ([clusterless.py:440-452](../../../../src/non_local_detector/model_checking/clusterless.py#L440)). `time_integrated_mark_cdf` builds the kernel once more ([_clusterless_models.py:236](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L236)).

The diffusion electrode stores `log_heat` in its constructor and does not rebuild it; its `_log_matmul_exp` call still exponentiates `(n_bins, n_sources)` per chunk. The GMM electrode has no such kernel.

**How often it runs.** Once per 512 test spikes in each `mdci_transform` call.

**Evidence.** `uv run python .../model-checking.E2.py`, 36 bins, 174 encoding spikes, 1,100 test spikes, 1,500 trajectory samples: the `(36, 174)` position kernel is built 4 times (3 chunks plus the mark CDFs) and the four arrays are identical; `_time_in_bins` is called 4 times, each over all 1,500 samples, with 1, 512, 512 and 76 queries. Peak memory is three `(n_bins, n_encoding)` float64 arrays by reading; at 2,000 bins and 2e5 encoding spikes that is 3 x 3.2 GB.

Seconds and peak memory were not measured. The per-chunk matrix product `(n_bins, n_encoding) @ (n_encoding, 512)` is needed in any case and is of the same order as the kernel rebuild, so "more than half the transform's time" is plausible but not established.

**To measure at small size.** 500 bins, 20,000 encoding spikes, 3,000 test spikes: time `mdci_transform` as is and with `np.exp(position - row_shift)` computed once outside the loop; `tracemalloc` peak should be near `3 * n_bins * n_encoding * 8` bytes.

**Tests.** `test_mdci_equals_a_direct_sum_over_bins` uses 15 spikes, one chunk. The multi-chunk path runs only in the slow statistical tests (about 2,500 spikes).

**Direction.** Build the shifted, exponentiated position kernel once per transform, in row blocks, and pass it to the per-chunk product. Carry the cumulative time-in-bins forward from the previous chunk's last query, or assign every interval to its first query once.

Script: [repro/model-checking/model-checking.E2.py](repro/model-checking/model-checking.E2.py).

### model-checking.E3: no exact test of IRCM's rescaled intervals for KDE and diffusion models (medium)

**What is wrong.** `test_ircm_mark_cdfs_equal_the_models_conditional_mixture` discards `u` ([line 573](../../../../tests/model_checking/test_marked_point_process_gof.py#L573): `_, v = ircm_transform(...)`). `u` is asserted only by `ks_uniformity_test(...).p_value.min() > 1e-3` on simulated spikes ([line 333](../../../../tests/model_checking/test_marked_point_process_gof.py#L333)) and by rejection of a doubled rate ([line 368](../../../../tests/model_checking/test_marked_point_process_gof.py#L368)). `test_mdci_equals_a_direct_sum_over_bins` is exact but uses `log_intensity_at_bins`, not `ground_intensity`, and its `u` and `v` are ratios in which a constant factor cancels. So `KDEElectrode.ground_intensity` and `DiffusionElectrode._ground_at_bins` are never compared with a reference value. A search of `tests/` for `ground_intensity(`, `KDEElectrode` and `DiffusionElectrode` finds only the GMM exact comparison (`tests/likelihoods/test_clusterless_gmm_unresolved_occupancy.py:405-429`) and zero and sign checks for diffusion (`tests/likelihoods/test_clusterless_mark_background.py:428-430`).

**A wrong implementation that would pass.** A ground intensity multiplied by 1.05.

**Evidence.** `uv run python .../model-checking.E3.py` makes the comparison the missing test would make: small KDE and diffusion fits (6,000 samples, 618 encoding spikes), 120 test spikes, `u` against `1 - exp(-integral)` of an independent ground intensity (float64 brute-force KDE ratio; for diffusion the fit's stored `summed_ground_process_intensity` at each sample's bin), integrated piecewise-linearly with `numpy.trapezoid`.

| model | max abs difference of `u` from reference | with the ground intensity times 1.05 |
| --- | --- | --- |
| clusterless_kde | 1.0e-06 | 0.0179 |
| clusterless_diffusion | 2.0e-08 | 0.0179 |

So the values are right today. A 5% error moves `u` by at most 0.018, and the KS distance that gives p = 1e-3 at 2,500 spikes is 0.039. I did not run the slow test with the intensity altered, so "would pass" rests on that comparison of sizes.

**Direction.** Add the exact comparison for KDE and diffusion; the script is the body of the test.

Script: [repro/model-checking/model-checking.E3.py](repro/model-checking/model-checking.E3.py).

### model-checking.B5: KL consistency is NaN for every row when the result has non-interior bins (low)

**What is wrong.** `posterior_consistency_kl_divergence` passes its inputs to `scipy.stats.entropy` after a shape check ([line 86](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L86)). Detector results hold NaN in non-interior bins, and `entropy` propagates it. The HPD functions replace NaN with 0 per row first ([highest_posterior_density.py:58, 115](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L58)). The docstring asks for flattened input and says nothing about missing bins.

**Evidence.** `uv run python .../model-checking.B5.py`. Direct: `[[0.5, nan, 0.5]]` against itself gives `[nan]` from the KL function and `[1.]` from the overlap function. Through a detector: `SortedSpikesDecoder` on a simulated L-shaped 2-D track, 5 cm bins, `predict(..., return_outputs="log_likelihood")`, 1,000 decoded bins. The posterior and the log likelihood each have 67 NaN bins of 81 in every row, and the KL is NaN in 1,000 of 1,000 rows. After dropping the NaN columns there are no NaN rows and the result matches a float64 `sum(p * log(p / q))` to 5.5e-07. The overlap function on the same arrays, NaN bins left in, has no NaN rows.

**Reach.** Detector output passed to the public function, for any environment with non-interior bins. I ran the 2-D case; gap bins of a track graph were not run. The failure is visible (every value is NaN), so no wrong number results. The tutorial's straight 1-D track has no such bins; its own `log_likelihood.max(axis=1)` would also return NaN there.

**Tests.** `TestPosteriorConsistencyKLDivergence` uses complete rows only.

**Direction.** Treat bins that are NaN in both inputs as absent, as the HPD functions do, or state in the docstring that the caller must drop them.

Script: [repro/model-checking/model-checking.B5.py](repro/model-checking/model-checking.B5.py).

### model-checking.B4: HPD overlap is 0.0 for rows without mass (low)

**What is wrong.** For a row that is all NaN or all zero, `get_highest_posterior_threshold` returns NaN, both masks are empty, and [line 167](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L167) clips the zero denominator to 1, giving 0/1. The `bin_width` branch writes zeros on purpose ([lines 192-197](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L192), "An empty region (a row without mass) has no overlap"). The sibling `get_HPD_spatial_coverage` returns NaN for the same row, and its test says "An undefined frame must not appear to have zero uncertainty".

**Evidence.** `uv run python .../model-checking.B4.py`: a posterior whose first row is all NaN and whose second row equals the likelihood gives `[0., 1.]` with and without `bin_width`, and for an all-zero first row. The mean is 0.5 although the only defined row agrees fully. The threshold of the same posterior is `[nan, 0.125]` and `get_HPD_spatial_coverage` gives `[nan, 4.]`.

**Reach.** Direct call. `get_conditional_non_local_posterior` documents NaN rows where the non-local states have no mass, so such rows can come from a detector; I did not produce one from a fit.

**Tests.** `TestPosteriorConsistencyHPDOverlap` has no row without mass.

**Direction.** Return NaN where either threshold is NaN, in both branches.

Script: [repro/model-checking/model-checking.B4.py](repro/model-checking/model-checking.B4.py).

### model-checking.B2: the mass path accepts any `coverage` (low)

**What is wrong.** `get_highest_posterior_threshold` never checks `coverage`. For 95 or NaN the test `cumsum >= coverage` ([line 72](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L72)) never passes, and the fallback meant for rounding at coverage 1.0 ([lines 77-79](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L77)) returns the smallest positive bin, so the region is the whole support. `posterior_consistency_hpd_overlap` validates only when `bin_width` is given ([line 173](../../../../src/non_local_detector/model_checking/posterior_consistency.py#L173)).

**Evidence.** `uv run python .../model-checking.B2.py` with `p = [[0.5, 0.25, 0.125, 0.125]]` and `q` its reverse:

| call | result |
| --- | --- |
| overlap, `coverage=0.5` | `[0.]` |
| overlap, `coverage=95` | `[1.]` |
| overlap, `coverage=nan` | `[1.]` |
| overlap, `coverage=0` | `[0.]` |
| overlap, `coverage=95, bin_width=np.ones(4)` | `ValueError: coverage must be in (0, 1]; got 95.` |
| threshold, `coverage=95` or `nan` | `[0.125]`, the row minimum |
| threshold, `coverage=0` or `-1` | `[0.5]`, the top bin |
| `get_HPD_spatial_coverage(post, threshold(post, coverage=95))` | `[4.]`, the full track |

**Reach.** Direct call with an out-of-range argument. A percentage in place of a fraction returns an overlap of 1.0, which reads as full agreement.

**Known.** CHANGELOG line 61 states that `coverage` must be in (0, 1] "with these arguments" and that other calls are unchanged, so the asymmetry was a choice. The silent result for 95 is not recorded.

**Tests.** `TestHPDUnequalBinWidths::test_rejects_coverage_outside_unit_interval` covers the `bin_width` path only.

**Direction.** Call `_check_density_coverage` on the mass path too.

Script: [repro/model-checking/model-checking.B2.py](repro/model-checking/model-checking.B2.py).

### model-checking.B3: column inputs on two paths that commit a8913e33 did not cover (low)

**What is wrong.** Commit a8913e33 made the corrected `uniform_rescaled_ISIs` squeeze `(n_time, 1)` inputs. Two sibling paths do not.

- `point_process_residuals`: with expected counts the integral is `np.cumsum(intensity)`, which flattens, so its shape `(n,)` equals a 1-D `is_spike` and the check at [line 878](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L878) passes. [Line 883](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L883) then subtracts `(n, 1)` from `(n,)`, an `(n, n)` array. The `legacy_residuals` flag exists only to pick `cumsum` over `cumulative_trapezoid` for an array whose shape alone is used, and the flattening is what lets the column through.
- `uniform_rescaled_ISIs(..., discrete_time_correction=False)`: the squeeze at [lines 815-820](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L815) runs only with the correction, and `cumulative_trapezoid` at [line 482](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L482) integrates along the length-1 last axis.

**Evidence.** `uv run python .../model-checking.B3.py`:

| call | result |
| --- | --- |
| residuals, 1-D inputs, 5 bins | shape `(5,)`, equal to `np.cumsum(spikes - ci)` |
| residuals, column intensity, 1-D spikes | shape `(25,)` |
| residuals, column intensity, column spikes | `ValueError: is_spike must match conditional_intensity rows` (they do match) |
| residuals, `rate_units="Hz"`, column intensity | `ValueError: conditional_intensity must have nonempty one-dimensional rows` |
| uniform ISIs, corrected, columns | three values in (0, 1) |
| uniform ISIs, uncorrected, columns, no adjustment | `[0. 0. 0.]` |
| uniform ISIs, uncorrected, columns, default adjustment | `[nan nan nan]` with a RuntimeWarning |
| uniform ISIs, uncorrected, 1-D | `[0.18126925 0.32967995 0.32967995]` |
| `TimeRescaling`, uncorrected, columns | the 1-D values |

At 1e5 bins the first failing call would ask for an `(n, n)` float64 array of 80 GB; not run.

**Reach.** Direct call with a column intensity, for example a design matrix times a column of coefficients.

**Tests.** `test_column_inputs_give_the_one_dimensional_result` covers only the corrected function.

**Direction.** Squeeze or reject non-1-D inputs at the top of both functions, as the corrected path does. Comparing the two inputs' shapes directly would also remove the need for `legacy_residuals`.

Script: [repro/model-checking/model-checking.B3.py](repro/model-checking/model-checking.B3.py).

### model-checking.B6: `get_HPD_spatial_coverage` on a stacked 2-D posterior (low)

**What is wrong.** A per-state or conditional non-local posterior of a 2-D environment has dims `(time, state_bins)`, with `x_position` and `y_position` as index levels. `get_HPD_spatial_coverage` finds no position dimension and raises a message that gives the naming rule but not the remedy ([lines 211-217](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L211)). The message and the docstring ([lines 156-159](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L156)) say names ending in `_position` qualify, while `_position_dims._is_position_dim` accepts a closed list on purpose (`position`, x/y/z/w/v/u, `dim{i}`).

**Evidence.** `uv run python .../model-checking.B6.py`. `NonLocalSortedSpikesDetector` on a 2-D environment: `get_conditional_non_local_posterior(results)` has dims `('time', 'state_bins')`, `get_highest_posterior_threshold` accepts it, and `get_HPD_spatial_coverage` raises `posterior must have a 'position' dim or dims ending in '_position'; got ('time', 'state_bins')`. After `.unstack("state_bins")` it returns areas of 110 to 113.3 cm². A dimension named `linear_position` is rejected with the same message.

**Reach.** Detector output of any 2-D fit passed to the public function. The error is immediate.

**Tests.** `test_hpd_spatial_coverage_rejects_unknown_dims` checks that a dim named `unsupported` raises; the 2-D and 3-D tests build unstacked arrays.

**Direction.** When `state_bins` is a dimension, say to unstack it; list the accepted names in the message and docstring.

Script: [repro/model-checking/model-checking.B6.py](repro/model-checking/model-checking.B6.py).

### model-checking.B7: the function and the class default differently on the short-trial adjustment (low)

**What is wrong.** `TimeRescaling` has `adjust_for_short_trials=False` ([line 122](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L122)) and `uniform_rescaled_ISIs` has `True` ([line 711](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L711)). Every other default is the same, including the seed. Each docstring states only its own default.

**Evidence.** `uv run python .../model-checking.B7.py`, 50 bins of expected count 0.05, spikes in bins 10 and 30. Reference: the documented formula in NumPy with the seed-0 draw.

| | values | KS |
| --- | --- | --- |
| `uniform_rescaled_ISIs(ci, s)` | 0.4492, 0.7209 (equals the adjusted reference) | 0.199 |
| `TimeRescaling(ci, s).uniform_rescaled_ISIs()` | 0.4123, 0.6183 (equals the unadjusted reference) | 0.162 |

The ratio is the divisor `1 - exp(-remaining mass)`, 0.918 and 0.858. With the flag passed to both they are identical. On one long recording (20,000 bins, 416 spikes) only the last 12 values differ by more than 1e-6, by at most 0.035, and the KS value is 0.0360 from both; the difference matters for short trials.

**Tests.** `test_module_function_matches_class_with_adjustment` passes `True` to both.

**Direction.** One default for both, or each docstring names the other's.

Script: [repro/model-checking/model-checking.B7.py](repro/model-checking/model-checking.B7.py).

### model-checking.E4: HPD thresholds hold several copies of the posterior (low, multiples measured at 40 MB)

**What is wrong.** The mass path allocates a NaN-filled copy, a boolean-indexed copy, a sorted copy, a normalised copy and a cumulative sum ([lines 58-72](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L58)). The density path adds a float64 density, its negation, an int64 argsort and two gathered copies ([lines 115-127](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L115)). Rows are independent and nothing is chunked over time.

**How often it runs.** Once per call, on whatever the caller passes; the tutorial passes the whole decoded period.

**Evidence.** `uv run python .../model-checking.E4.py`, `tracemalloc` peak inside each call for a float32 posterior of 20,000 x 500 (40.0 MB), on top of the input:

| call | peak | times the input |
| --- | --- | --- |
| `get_highest_posterior_threshold` | 130.3 MB | 3.26 |
| the same in 2,000-row slices | 13.2 MB | 0.33, thresholds identical |
| `get_HPD_spatial_coverage(posterior, threshold)` | 270.0 MB | 6.75 |
| `get_HPD_spatial_coverage(bin_width=..., coverage=...)` | 400.3 MB | 10.01 |
| the same in 2,000-row slices | 40.2 MB | 1.0, sizes identical |
| `posterior_consistency_hpd_overlap`, with / without `bin_width` | 400.4 / 130.4 MB | 10.01 / 3.26 of one input |

Scaled to the reviewer's 1e6 x 1,000 float32 posterior (4 GB) these are 13 GB and 40 GB on top of the input, which agrees with the estimated totals of 17 GB and 44 GB. Not run at that size.

**Why low.** The density path takes one position dimension only, where a posterior of 1e6 x 200 bins is 0.8 GB and the peaks are 2.6 GB (mass) and 8 GB (density). The multiples bite for 1,000-bin tracks or whole-epoch 2-D posteriors, and slicing time in the caller gives identical output.

**Tests.** At most 6 rows by 100 bins, float64.

**Direction.** Loop over time blocks inside the functions; keep the density and the mask-times-width products in the input's precision or reduce them per block.

Script: [repro/model-checking/model-checking.E4.py](repro/model-checking/model-checking.E4.py).

### model-checking.E5: two copies of the HPD threshold rule (low, duplicate of B1)

The mass rule is the density rule at unit widths: sort, accumulate normalised mass, cut at the first bin that reaches `coverage`, fall back to the last positive bin. The two copies differ in what they return, which is the defect in B1; the numbers are there. The reviewer's estimate of "roughly 10 percent" of unnormalised rows with a threshold that equals no bin was 6.4 to 9.0% in my runs, about half of them above the boundary bin. `test_equal_widths_give_the_mass_region` compares the two only on normalised Dirichlet rows, where they agree.

### model-checking.E6: the short-trial adjustment of the uncorrected transform has no test (low)

**What is wrong.** With `discrete_time_correction=False` and `adjust_for_short_trials=True`, [lines 691-696](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L691) call `_max_transformed_interval` ([lines 428-452](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L428)). Every use of `discrete_time_correction=False` in `tests/` (test_sorted_spikes.py lines 141, 509, 685; test_physical_rate_units.py lines 100, 127, 155, 178, 284) also passes `adjust_for_short_trials=False`; `grep` finds no other use in `tests/`, `docs/`, `notebooks/`, `scripts/` or `benchmarks/`. `TestShortTrialCorrection` describes the `expon.cdf` divisor in its docstring but runs with the default correction, so it exercises [line 633](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L633). `uniform_rescaled_ISIs(ci, spikes, discrete_time_correction=False)`, which the CHANGELOG offers for the previous transform, takes the untested path because the function's adjustment defaults to `True`.

**A wrong implementation that would pass.** `_max_transformed_interval` without `+ rescaled_ISIs`.

**Evidence.** `uv run python .../model-checking.E6.py` compares the path with the closed form for a constant expected count: values `[0.4587, 0.5895, 0.8792]`, equal to the reference to 2.2e-16, from the function and from the class. Without `+ rescaled_ISIs` they would be `[0.5141, 0.7880, 3.6141]`. The code is right today.

**Direction.** Add that comparison as a test and correct the class docstring.

Script: [repro/model-checking/model-checking.E6.py](repro/model-checking/model-checking.E6.py).

### model-checking.E7: `TimeRescaling` scans all samples once per trial and recomputes in every method (low, effect unmeasured)

**What is wrong.** [Line 199](../../../../src/non_local_detector/model_checking/sorted_spikes.py#L199) runs `np.flatnonzero(np.isin(self.trial_id, trial))` inside the loop over `np.unique(self.trial_id)`, so grouping costs `n_time x n_trials` comparisons. `ks_statistic`, `rescaled_ISI_autocorrelation`, `plot_ks` and `plot_qq` each call `self.uniform_rescaled_ISIs()` (lines 242, 258, 292, 323), although the within-bin draws are fixed in `__init__`, and each call repeats the warnings (the test at test_sorted_spikes.py:266-280 expects the warning from both the method and `ks_statistic`).

**How often it runs.** Once per method call per cell. With 1e6 bins and 5,000 trials one call makes 5e9 comparisons; with ripple windows (5,000 trials of 50 bins) 1.25e9. Not timed.

**To measure.** Time `TimeRescaling(q, spikes, trial_id).uniform_rescaled_ISIs()` at `n_time = 1e5` with 10, 1,000 and 5,000 equal trials and compare with slicing one `np.argsort(trial_id, kind="stable")`.

**Tests.** `TestTrialGrouping` checks the grouping result; the largest case is 2,000 trials of 50 bins.

**Direction.** Group once with a stable sort, and keep the transform after the first call.

### model-checking.E8: `from_gmm` documents a scikit-learn model it cannot take (low)

**What is wrong.** The docstring gives the type as `sklearn.mixture.GaussianMixture` and says it "must expose `weights_`, `means_`, `covariances_` and `covariance_type`" ([lines 188-190](../../../../src/non_local_detector/model_checking/conditional_marks.py#L188)). The first statement is `model._check_fitted()` ([line 205](../../../../src/non_local_detector/model_checking/conditional_marks.py#L205)), which only `non_local_detector.likelihoods.gmm.GaussianMixtureModel` has. The only caller in `src` is `GMMElectrode` ([_clusterless_models.py:406](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L406)), which passes the package's model.

**Evidence.** `uv run python .../model-checking.E8.py`: `from_gmm(GaussianMixture(2).fit(X))` raises `AttributeError: 'GaussianMixture' object has no attribute '_check_fitted'`. The constructor with the same four attributes works, and its first column equals the mixture's marginal CDF from `scipy.stats.norm` exactly.

**Tests.** `test_gmm_wrapper_snapshots_fitted_parameters_and_batches` passes the package's model only.

**Direction.** Name the package's class in the docstring, or drop the `_check_fitted()` call so that any object with the four attributes works.

Script: [repro/model-checking/model-checking.E8.py](repro/model-checking/model-checking.E8.py).

## Refuted and unverified findings

None refuted. None unverified.

Three effect sizes remain unmeasured, because timing runs were out of bounds: the seconds saved by E1, E2 and E7. Each section above says how to measure them at small size. The 80 GB allocation in B3 and the 17 GB and 44 GB peaks in E4 are extrapolated from small runs.

## Reviewers' notes, copied for the record

### Behaviour reviewer

**Coverage.** Read in full: all seven files of src/non_local_detector/model_checking/ (3,435 lines). Read in part to check behaviour against the fits: likelihoods/common/position.py, clusterless_kde.py (fit), clusterless_diffusion.py (fit, kernel columns, log_intensity_scale), likelihoods/__init__.py (registry, legacy keys), gmm.py covariances, environment.get_bin_ind, models/_persistence.py, models/_results.py, _position_dims.py, tutorial 06, phase-7 plan, CHANGELOG. Tests: test_model_checking.py and test_physical_rate_units.py mostly, others by test name. Not reached: clusterless_gmm.py and kernel_density.py internals. Nothing was executed; every expected output is derived by hand.

**Checked and found sound.** Discrete-time rescaling: the between-bin sum, truncated-exponential within-bin term and Wiener divisor give a unit exponential; runs restart per trial; first-sample spike left out. _compute_rescaled_isi piecewise-linear integral. _time_in_bins full and partial interval split. MDCI ratio in log space. GaussianMixtureConditionalCDF gains, Schur variances, responsibility updates, diag and full position conditioning. KDE, diffusion and GMM electrode intensities match the fit code (weights, mean rate, occupancy scale and threshold, kernel columns). _log_matmul_exp fallback. Density-ranked HPD uses one division for threshold and membership. Chi-square degrees of freedom, Monte Carlo p-value. 0.6 pickles are refused clearly. The diffusion MDCI unresolved-bin gap is recorded in commit 67b0bdfb.

**Additional one-line items** (not verified unless marked):

- sorted_spikes.py:130-168: TimeRescaling with 2-D (n_time, n_neurons) expected-count inputs constructs without error; uniform_rescaled_ISIs() then raises an IndexError from flat indices into axis 0. Hz mode rejects the same input in the constructor with a clear message.
- sorted_spikes.py:243 and 380: TimeRescaling.ks_statistic returns max|u_(i) - (i - 0.5)/n|, which is the KS statistic D_n minus 1/(2n); the tutorial compares it with the D_n band 1.36/sqrt(n). Follows the Brown et al. plot convention; matters only for small n.
- sorted_spikes.py:931-932 and 987-988: axis labels of plot_ks and plot_qq are swapped relative to what is plotted (plot_qq puts the uniform quantiles on the axis labelled 'Empirical quantiles'). *Read: true. `plot_qq` scatters `(uniform_quantiles, sorted_ISIs)` under x "Empirical quantiles", y "Expected quantiles"; `plot_ks` scatters `(sorted ISIs, (i - 0.5)/n)` under x "Empirical CDF", y "Expected CDF".*
- clusterless.py:695: multivariate_ks_test defaults to rng=None, so its p-value changes on every call, while the time-rescaling siblings default to the fixed seed 0 for repeatable goodness-of-fit numbers. *Read: true.*
- sorted_spikes.py:469-483: with discrete_time_correction=False and expected counts, the cumulative integral keeps the input dtype, so float32 intensities accumulate in float32 over 1e5 to 1e6 bins. Deliberate legacy arithmetic per the comment; low confidence on size of effect, not run.
- sorted_spikes.py:401-404: module-level ks_statistic turns any non-broadcastable shape mismatch into NaN (documented and tested), but broadcastable mismatches such as (n,) against (1,) compute silently.
- docs/time_grid_migration.md:286 still says interval_rescaling_transform defaults to rate_units='Hz'; the function no longer has that argument (CHANGELOG line 809). *Read: true. Lines 286-295 also mention joint mark intensities and `rate_units="expected_counts"`, both removed from that function.*

### Engineering reviewer

**Coverage.** Read in full: all seven files of src/non_local_detector/model_checking/ and all six test files plus conftest in tests/model_checking/. Read in part, to follow calls: likelihoods/common/kernel_density.py (KDEModel, kde_log_density, scaled pass, block rows), common/position.py, clusterless_kde.py fit, gmm.py (_check_fitted, score_samples), clusterless_diffusion.spatial_kernel_columns, two tests in tests/likelihoods that build electrode classes, the audit overview and phase 7, CHANGELOG model-checking entries, tutorial 06 and docs/likelihood_mark_calibration.md. Notebooks, scripts, benchmarks and research were searched by name only. Nothing was run; every performance figure is an estimate.

**Checked and found sound.** The discrete-time formula in _discrete_time_uniform_rescaled_ISIs matches its docstring, including the short-trial divisor. _max_transformed_interval reduces to the integrated intensity from the previous spike to the trial end. _time_in_bins splits full and partial intervals correctly. _compute_rescaled_isi integrates the linear rate exactly. _highest_density_threshold uses the same division as its membership test. The autocorrelation lag axis counts ISIs. pearson_chi_squared_test cells and degrees of freedom are right. The recipe cache in GaussianMixtureConditionalCDF stays bounded. No jit is applied inside loops in this unit. CHANGELOG entries for phase 7 match the code. No plan or phase names appear in the unit.

**Additional one-line items** (not verified unless marked):

- sorted_spikes.py:461-483, 870-883: the legacy_residuals flag only selects how to compute a cumulative array whose values point_process_residuals discards (it uses .shape); _bin_integrated_intensity (529-533) also computes a full integral just to validate. *Read: true for `legacy_residuals`, and it is the mechanism of B3: `cumsum` flattens a column, so the shape check passes.*
- sorted_spikes.py:986-988: plot_qq labels the uniform quantiles on x "Empirical quantiles" and the sorted ISIs on y "Expected quantiles", the reverse of its data and of plot_ks; the plot tests are smoke tests. *Read: true, as above.*
- conditional_marks.py:459-463: transform exponentiates the responsibilities twice per feature (inside logsumexp, then again); one shifted exp would cut the per-element cost of the O(n_test x n_encoding x n_features) mark CDFs. The KDE and diffusion IRCM paths also fix batch_size=128 whatever n_components is, while _log_weighted_mixture_cdf sizes batches to 2**20 elements.
- gaussian_mixture_rosenblatt_transform is public (in __all__, re-exported from clusterless.py) but called only by tests/model_checking/test_mark_calibration.py:233; searched src, docs, notebooks, scripts, benchmarks and research. Spyglass could import it, though it is unreleased. *Search of `*.py`, `*.md`, `*.ipynb`, `*.rst`, `*.toml` outside `.venv`: the definition, the re-export, that test and CHANGELOG line 707, which announces it as added API.*
- Non-identity feature_order with dependent marks, and tied and spherical covariances, are compared only with the implementation itself (test_mark_calibration.py:104-114, 139-146); test_marked_point_process_gof.py:373-390 asserts only "not allclose" and range. *Read: true for lines 373-390.*
- _multivariate_ks_statistic has no reference-value test (in one dimension it should equal scipy's KS statistic); the Monte Carlo p-value is calibrated against the same function, and the max_samples subsample branch (clusterless.py:728-729) is never run.
- MDCI's multi-chunk path (more than 512 spikes, so _time_in_bins with queries starting mid-trajectory) is reached only by the slow statistical tests. *Read: true; see E2.*
- multivariate_ks_test defaults to rng=None, so its p-value is not repeatable, while TimeRescaling and uniform_rescaled_ISIs were given rng=0 for repeatability. *Read: true.*
- _clusterless_models.py:487: GMMElectrode.log_intensity_at_bins batches marks by 512, but its only caller already passes at most 512, so the loop never runs twice. *Read: true; the only callers are clusterless.py:541 and one test that passes 3 marks.*
- sorted_spikes.py:200-201, 468, 856, 882: comments and one docstring describe history ("existing callers", "legacy") instead of behaviour. They are the only explanation for expected-counts paths keeping the input dtype (float32 cumulative sums) while Hz paths promote to float64.
- highest_posterior_density.py:72: posterior_less_than_coverage holds cumsum >= coverage, and the Notes say "first exceeds" where the code uses "reaches". *Read: true.*
- TimeRescaling defaults adjust_for_short_trials=False and the uniform_rescaled_ISIs function True; each is documented, but the two entry points give different numbers for the same arguments. *This is B7.*
- HPD tests that cannot fail on a wrong answer: test_non_negative, the three test_output_shape cases and test_overlap_in_unit_range in test_model_checking.py. *Read: true for `test_non_negative` (asserts `coverage >= 0`) and `test_overlap_in_unit_range` (asserts the range only).*
