# Sorted-spikes likelihoods: GLM, KDE, MRF, diffusion: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `likelihoods/sorted_spikes_glm.py`, `sorted_spikes_kde.py`, `sorted_spikes_mrf.py`, `sorted_spikes_diffusion.py` and `diffusion.py` under `src/non_local_detector/`.

How this was checked. The four behaviour findings (B1 to B4) were each reproduced with a script against an independent reference: a float64 dense heat kernel `scipy.linalg.expm(-tL)`, a float64 NumPy Poisson term, a float64 NumPy Newton solve, and a closed form. The eight engineering findings were checked by reading the code, its callers and the tests. For three of them a short script was also run, because the deciding fact was a runtime value: whether the tests' assertions still hold under a wrong objective (E2), the compiled workspace of one function and how many candidates the search evaluates (E3), and how many cells are still active at each Newton pass (E8). Those scripts count and compare; none of them times anything, so every performance effect size below is unmeasured, and each performance section says how to measure it at small size. The E2 script replaces one function in memory; nothing under `src/` or `tests/` was edited. Scripts were run one at a time from the repository root with `uv run python <script>`; the package was confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py` (JAX 0.9.0, macOS arm64 CPU, float32).

Already known? None of the twelve is recorded in `CHANGELOG.md` [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in the open issues (31, 81, 139, 180, 181, 231, 232, 233) and PRs (105, 106, 229, 230). B1 is what remains of a fix the CHANGELOG records as made (the occupancy floor of `sorted_spikes_diffusion`, CHANGELOG line 711).

Result: 10 confirmed, 2 partly confirmed, 0 refuted, 0 unverified. Two are medium (E1 performance, E2 tests); the rest are low. E6 is the same defect as B3 plus one documentation claim. I lowered two severities the reviewers gave as medium (B1 and E3) and say why in their sections.

One result that is not a defect: the MRF REML objective agrees with an independent float64 computation (largest difference 1.0e-4 on values up to 640; minimiser `log(lambda)` 2.5488 against 2.5484). E2 is therefore a gap in the tests, not an error in the objective.

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/`. Each has the claim at the top and the output observed at the bottom.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| likelihoods-sorted.E1 | performance | confirmed (mechanism; effect unmeasured) | medium | [sorted_spikes_glm.py:1626](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1626) | The sorted GLM fit stacks every neuron's per-sample event counts into a float64 `(n_neurons, n_samples)` array, held twice at its peak, before summing them into position cells. |
| likelihoods-sorted.E2 | tests | confirmed | medium | [sorted_spikes_mrf.py:566](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L566) | No test compares the MRF REML score or the selected penalty with a reference; the nine REML-exercising test bodies I ran pass with the rank term dropped, the log-determinant doubled, or the log-determinant removed. |
| likelihoods-sorted.B1 | correctness | partly confirmed | low | [sorted_spikes_diffusion.py:585](src/non_local_detector/likelihoods/sorted_spikes_diffusion.py#L585) | At a truncated rank, heat-kernel noise in the spike fields is stored as a rate: about 2e-7 Hz instead of the floor in visited bins far from the field, and up to 0.08 Hz (not about 1 Hz) in never-visited bins near the occupancy cut. No effect on a non-local decode was measurable. |
| likelihoods-sorted.B4 | contracts | confirmed | low | [sorted_spikes_mrf.py:329](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L329) | The MRF stores `5e-4 * exp(-n_iter)` Hz for a neuron with no encoding spikes (3.1e-9 Hz over 100 s, 8.4e-9 Hz over 50 s), where the KDE, GLM and diffusion fits store `RATE_EPS_HZ` (5e-13 Hz). |
| likelihoods-sorted.B3 | contracts | confirmed | low | [sorted_spikes_mrf.py:314](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L314) | An MRF `tol` below 1e-6 is replaced by 1e-6: `tol=1e-12`, `1e-10` (the documented default) and `1e-6` give bitwise-identical fits. |
| likelihoods-sorted.E6 | docs | confirmed (same defect as B3, plus one claim) | low | [sorted_spikes_mrf.py:314](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L314) | As B3; also the "rate error ~1e-7" statement holds on a dense fixture (2.5e-7) but not on a place-cell fit (1.5e-6 to 4.3e-6 in the field, up to 1.2e-3 in its tails). |
| likelihoods-sorted.B2 | contracts | confirmed | low | [sorted_spikes_diffusion.py:235](src/non_local_detector/likelihoods/sorted_spikes_diffusion.py#L235) | In direct calls, the diffusion and MRF local likelihoods score a row with a NaN position at the bin nearest coordinate 0; KDE and GLM return NaN. A detector masks such rows. |
| likelihoods-sorted.E3 | performance | partly confirmed (mechanism; effect unmeasured) | low | [sorted_spikes_mrf.py:286](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L286) | The MRF Hessian materialises an `n_bins * rank * min(rank, n_neurons)` float32 intermediate and every REML candidate restarts Newton; the search took 12 candidates of 4 to 7 steps on a small problem, not 20 of 10. |
| likelihoods-sorted.E8 | performance | confirmed (mechanism; effect unmeasured) | low | [sorted_spikes_glm.py:1233](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1233) | Each GLM Newton pass re-evaluates every cell's Hessian; in two small simulations 45% and 55% of those were for cells that had already stopped. |
| likelihoods-sorted.E5 | maintainability | confirmed | low | [sorted_spikes_mrf.py:570](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L570) | `mrf_reml_objective` is called only by one zero-neuron test, `validate=False` is never passed, and three docstrings say the REML search passes it. |
| likelihoods-sorted.E7 | maintainability | confirmed | low | [sorted_spikes_glm.py:1278](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1278) | `fit_poisson_regression`, `heat_kernel_rank` and the label-less branches of `heat_kernel_apply` have no caller in `src`. |
| likelihoods-sorted.E4 | maintainability | confirmed | low | [sorted_spikes_kde.py:197](src/non_local_detector/likelihoods/sorted_spikes_kde.py#L197) | The `log_occupancy=None` mode of `_local_kde_log_likelihood` is reached only by three tests. |

## Confirmed and partly confirmed findings

### likelihoods-sorted.E1 (medium, mechanism confirmed, effect unmeasured): the GLM fit builds a dense `(n_neurons, n_samples)` float64 count matrix

What is wrong. [sorted_spikes_glm.py:1626-1633](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1626) builds

```python
event_counts = np.stack(
    [np.asarray(support.event_counts(neuron_spike_times, weights))[support.indices]
     for neuron_spike_times in spike_times]
).reshape(len(spike_times), -1)
```

`EncodingSupport.event_counts` ([encoding_time.py:403-412](src/non_local_detector/encoding_time.py#L403)) returns a float64 vector of length `n_samples` and builds it with two `np.bincount(..., minlength=n_samples)` per tracking segment, so each neuron costs several passes over all samples whatever its spike count. The list comprehension holds one indexed copy per neuron and `np.stack` copies them again, so the peak is `2 * n_neurons * n_support_samples * 8` bytes. The stacked array stays referenced by the local `event_counts` of `fit_sorted_spikes_glm_encoding_model` until that function returns, that is through `fit_rate_maps` and the whole Newton fit: `fit_rate_maps` rebinds only its own name at lines 1419 and 1431. `_aggregate_by_position_cell` then reduces the array with one `np.bincount` per row (lines 855-860).

The path that avoids this already exists. `_aggregate_by_position_cell` accepts a callable (lines 852-853, "it avoids a dense per-sample array when the events are sparse"), and [clusterless_mark_glm.py:640-645](src/non_local_detector/likelihoods/clusterless_mark_glm.py#L640) passes `_soft_cell_counts`, built from `support.event_basis`, which is proportional to the number of spikes. The sorted fit's own docstring (lines 1514-1516) says "The fit's cost then scales with the number of occupied cells, not with the number of tracking samples."

How often it runs. Once per environment and encoding group in every detector fit. It runs again on each EM iteration only with `estimate_encoding_model=True`, which is not the default (`models/base.py:3794`, `4710`).

Size, by arithmetic and not measured: for the CHANGELOG's 305 units and 709k samples, a 1.73 GB array plus a 1.73 GB list of vectors at the peak; for 300 units and two hours at 500 Hz (3.6e6 samples), 8.6 GB plus 8.6 GB.

Reach. Public detector path, `sorted_spikes_glm`.

Existing tests. None measures the fit's memory. The tree has `tracemalloc` tests for prediction (`tests/likelihoods/test_row_slice_edge_cases.py:1145`) and saved models, none for this fit.

Direction of a fix. Pass `fit_rate_maps` a callable that adds each neuron's `event_basis` shares, times the weights of the bracketing samples as `event_counts` does, into the position cells; the result is `(n_neurons, n_position_cells)`.

How to measure. Wrap the fit in `tracemalloc` with 50 neurons and 2e5 samples on a 1-D environment. The current code should show at least `2 * 50 * 2e5 * 8 B = 160 MB` attributed to lines 1626-1633.

### likelihoods-sorted.E2 (medium, confirmed): no test would notice a wrong MRF REML objective

What is wrong. The default `sorted_spikes_mrf` fit (`penalty=None`) chooses `lambda` by minimising `_reml_score_jax` ([sorted_spikes_mrf.py:566](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L566)). No test compares that score, or the penalty it selects, with an independent computation. I searched all of `tests/` for `select_penalty_by_reml`, `mrf_reml_objective`, `mrf_penalty`, `penalty_rank`, `slogdet` and `logdet`: outside `tests/likelihoods/test_sorted_spikes_mrf.py` the only hits are key lists (`tests/models/test_algorithm_selection.py:459-463`) and references for other models (GMM, covariate transitions). The stored-artifact tests decode from stored MRF place fields and do not refit. In the MRF file the REML tests assert `0 < penalty < inf`, correlation above 0.95 with a simulated field, a peak within one bin, a narrow-to-wide mean-rate ratio within 0.01 of 1, a uniform 10 Hz rate within 10%, or `== 0.0` for zero neurons.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E2.py <mode>`.

Mode `reference` shows the objective is right. On the 60-bin fixture of `test_reml_recovers_smooth_field`, a float64 NumPy version of the negative Laplace REML of Wood (2011) (Newton to a 1e-12 step, `slogdet`) against `mrf_reml_objective` on `log(lambda) = -8, -6, ..., 20`:

```text
float64 reference:  [ 35.4156  11.4196 -12.551  -36.3357 -58.8335 -74.3549 -63.4044  47.6633 354.6196 ... 639.6459]
mrf_reml_objective: [ 35.4156  11.4195 -12.551  -36.3357 -58.8335 -74.3549 -63.4044  47.6633 354.6195 ... 639.6459]
max abs difference 1.032e-04 (objective values about 640; range over the grid 714.0)
minimiser: float64 log(lambda) = 2.5484 (objective -75.4436); select_penalty_by_reml log(lambda) = 2.5488 (objective -75.4437)
```

The other modes replace `sorted_spikes_mrf._reml_score_jax` in memory by a copy with one term changed and call nine test bodies of `test_sorted_spikes_mrf.py` directly. All nine pass unmutated, and all nine pass under each of the three wrong objectives:

| objective | `log(lambda)` selected on the smooth-field fixture | test bodies passing |
| --- | --- | --- |
| unmutated | 2.549 | 9 of 9 |
| `- 0.5 * penalty_rank * log_penalty` dropped | -7.861 (the lower bound is -8) | 9 of 9 |
| `+ logdet` in place of `+ 0.5 * logdet` | 2.179 | 9 of 9 |
| log-determinant term dropped | 2.991 | 9 of 9 |

The nine are `test_reml_recovers_smooth_field`, `test_population_recovers_distinct_place_fields`, `test_reml_robust_to_ill_conditioned_hessian`, `test_reml_helpers_handle_zero_neurons`, `test_uniform_rate_is_recovered_under_sparse_tracking`, `test_flat_rate_stays_flat_across_unequal_bins[None]`, `test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]`, `test_fit_encoding_dict_keys_and_full_grid_shapes` and `test_fit_with_default_rank_is_valid`. With the rank term dropped, the fit is nearly unpenalised (`lambda` about 4e-4), and the float64 fit at that penalty still correlates 0.9934 with the true field against the asserted 0.95 (0.9954 at the REML optimum).

Not run under the mutations: the remaining tests of that file, which use fixed penalties or compare two fits made under the same objective, and the MRF cases of `tests/likelihoods/test_ground_truth_likelihoods.py`. Those assert correlations above 0.8 and 0.85 against measured values of 0.96 to 1.00; their module-scoped fixtures fit every algorithm, which is more than one small run, so whether they would notice is open. Nothing in them compares a REML value.

Reach. Not a runtime defect. The untested path is the default of `sorted_spikes_mrf` through a detector.

Direction of a fix. One test that compares the score at a few `log(lambda)` and the selected `lambda` with a float64 NumPy reference. `float64_reml` in the script is such a reference; the agreement observed was 1.0e-4 in the score and 4e-4 in `log(lambda)` (the search's `xatol` is 1e-3).

### likelihoods-sorted.B1 (low, partly confirmed): truncated heat-kernel noise in spike fields is stored as a rate

What is wrong. [sorted_spikes_diffusion.py:583-587](src/non_local_detector/likelihoods/sorted_spikes_diffusion.py#L583) applies `resolved_occupancy` to occupancy only and uses `marginals / safe_occupancy` as it is. With `rank=None` on a grid fine relative to `position_std`, `cached_heat_kernel_eigenbasis` keeps the modes with weight at least 1e-6 (`diffusion.py:72`, `382-396`), so each spike field carries truncation noise of either sign. `diffuse` clips the negative lobes to zero (`diffusion.py:580`), which become the floor; the positive lobes are divided by occupancy and kept. Where occupancy is just above its own cut of 1e-6 of the maximum, the quotient is largest.

The mechanism is as the reviewer describes. The magnitudes are about ten times smaller than the scenario states, and I measured no effect on a decode, which is why I give it low and not medium.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B1.py`. The reviewer's scenario: 1-D grid 0-200 cm, 0.5 cm bins, all interior, `position_std=6`, the animal on 0-100 cm, one cell firing at 20 Hz while the animal is at 20-30 cm (58 spikes in 40 s). `heat_kernel_rank` gives 57 of 400. Rates by region, against a float64 `expm` kernel applied to the same binned counts:

| region | float64 reference, max | `rank=400`, max | `rank=None`, max | `rank=None`, bins at the floor |
| --- | --- | --- | --- | --- |
| in field, 20-30 cm | 11.8 Hz | 11.8 Hz | 11.8 Hz | 0% |
| visited, 60-80 cm | 4.78e-6 Hz | 4.78e-6 Hz | 4.92e-6 Hz | 35% |
| visited, 80-100 cm | 1.2e-15 Hz | 5e-13 Hz (floor) | 1.76e-7 Hz | 52% |
| never visited, 100-115 cm | 3.7e-29 Hz | floor | 3.59e-6 Hz | 47% |
| never visited, 115-135 cm | 9.4e-40 Hz | floor | 0.0425 Hz | 60% |
| never visited, past 135 cm | 1.1e-52 Hz | floor | floor | 100% |

Over three more seeds the largest `rank=None` rate past 116 cm was 0.0624, 0.0015 and 0.078 Hz, at full rank always the floor. The reviewer's scenario says "up to about 1 Hz" there and "about 1e-6 Hz" in visited bins; I saw at most 0.078 Hz and 3.3e-7 Hz. A decode spike scores up to 12.8 nats above the floor in the visited 80-100 cm bins, and those bins are still 18.0 nats below the field's peak.

Effect on a decode. Ten cells with fields at 5 to 95 cm on the same track, fitted at `rank=None` and at full rank, 20 ms non-local likelihood over 20 s (361 time bins with spikes). The likelihood peaks past 116 cm in 56 of them at both ranks, and the flat-prior posterior mass past 116 cm is 0.0545 on average at `rank=None` against 0.0532 at full rank (largest 0.370 against 0.362). The truncation noise changes nothing I could measure there. The 56 bins are a different matter, described under "Notes".

Reach. Public detector path: `SortedSpikesDecoder(sorted_spikes_algorithm="sorted_spikes_diffusion", sorted_spikes_algorithm_params={"position_std": 6.0}, infer_track_interior=False)` with 0.5 cm bins gives the same 1.76e-7 Hz and 0.0425 Hz. It needs a truncated basis, which the defaults (2 cm bins, `position_std` 3.54) never use:

| grid | bin | `position_std` | resolved rank |
| --- | --- | --- | --- |
| 1-D, 200 cm | 2 cm | 3.54 or 6 | dense |
| 1-D, 200 cm | 1 cm | 6 | dense |
| 1-D, 200 cm | 1 cm | 10 | 34 of 200 |
| 1-D, 200 cm | 0.5 cm | 6 | 57 of 400 |
| 2-D, 80 x 80 cm | 2 cm | 3.54 or 6 | dense |
| 2-D, 80 x 80 cm | 2 cm | 8 | 269 of 1600 |
| 2-D, 80 x 80 cm | 1 cm | 6 | 441 of 4195 |

With an inferred interior there are few never-visited bins, so what a user would see is the comb of about 1e-7 Hz and floor values far from each field.

Existing tests. `test_fit_auto_truncation_is_near_lossless_and_reduces_rank` (`tests/likelihoods/test_sorted_spikes_diffusion.py:189`) compares only bins above 10% of each peak. `test_unvisited_interior_bins_get_floor_rate` (line 785) asserts only bins more than 130 cm, ten bandwidths past the data, and its `rank=None` case (1 cm bins, `position_std=3`) resolves to the dense basis, so it does not exercise truncation.

Direction of a fix. Treat a diffused spike-field value below `FIELD_RESOLUTION` of that field's maximum as unresolved before forming the ratio, as `clusterless_diffusion.py:638-642` does for its kernel columns.

### likelihoods-sorted.B4 (low, confirmed): the MRF gives a silent neuron `5e-4 * exp(-n_iter)` Hz

What is wrong. [sorted_spikes_mrf.py:329](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L329) starts a neuron with no counts at `log(1e-6 * rate_scale)`, 5e-4 Hz. Its Newton step lowers a constant log-rate by exactly 1 per iteration, the loop stops on the largest relative decrease over all neurons (lines 344, 410-412), and `assemble_place_fields` floors only at 5e-13 Hz. The stored rate is therefore `5e-4 * exp(-mrf_n_iter)` Hz.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B4.py` (1-D track, 50 interior bins, 500 Hz tracking). The KDE, GLM and diffusion fits store 5e-13 Hz in every interior bin for the silent neuron. The MRF, with the closed form beside it:

| batch and recording | `mrf_n_iter` | silent neuron's field | `5e-4 * exp(-n_iter)` | above the floor |
| --- | --- | --- | --- | --- |
| with a 20 Hz place cell, 100 s | 12 | 3.10e-9 Hz | 3.07e-9 Hz | 8.7 nats per spike |
| with a 2 Hz place cell, or a 3-spike neuron, or alone, 100 s | 12 | 3.10e-9 Hz | 3.07e-9 Hz | 8.7 |
| with a 20 Hz place cell, first 50 s | 11 | 8.41e-9 Hz | 8.35e-9 Hz | 9.7 |
| with a 20 Hz place cell, 100 s, `penalty=1e-6` | 14 | 4.4e-10 Hz | 4.16e-10 Hz | 6.8 |
| with a 20 Hz place cell, 100 s, `max_iter=5` | 5 | 3.37e-6 Hz | 3.37e-6 Hz | 15.7 |

The value follows the exposure and the iteration count. It follows the companion neurons only when one of them needs more iterations than the silent neuron does by itself, as in the `penalty=1e-6` row; three different companions at the default settings left it unchanged.

Reach. Public detector path, any MRF fit with a unit that has no encoding spikes. The field is uniform over the interior, so the position posterior is unchanged; what moves is the level of a decode spike from that unit, by 7 to 10 nats against states scored without this field and against the other three algorithms.

Existing tests. None for the MRF. `test_fit_silent_cell_and_zero_neurons` in the diffusion file asserts `RATE_EPS_HZ` for that algorithm only; the MRF file tests zero neurons, not a silent one.

Direction of a fix. Give a zero-count neuron the floor rate directly, as the zero-exposure branch at lines 1041-1052 does, or keep it out of the Newton batch.

### likelihoods-sorted.B3 and likelihoods-sorted.E6 (low, confirmed): MRF `tol` below 1e-6 is silently 1e-6

What is wrong. [sorted_spikes_mrf.py:314-316](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L314) sets `tol = jnp.maximum(tol, _FIT_TOL_FLOOR)` with `_FIT_TOL_FLOOR = 1e-6` (line 119), and line 433 returns `rel_decrease < tol` with that value. The four docstrings at lines 471-473, 604-606, 685-687 and 897-899 give the default as 1e-10 and mention no floor.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B3.py`, on the 40-bin fixture of `test_population_fit_matches_per_neuron_reference`:

```text
tol=1e-12: n_iter=4, converged=True, max_step=5.636e-04
tol=1e-10: n_iter=4, converged=True, max_step=5.636e-04
tol=1e-06: n_iter=4, converged=True, max_step=5.636e-04
tol=0.001: n_iter=3, converged=True, max_step=6.397e-02
coefficients at tol=1e-12 bitwise equal to tol=1e-6: True
coefficients at tol=1e-10 bitwise equal to tol=1e-6: True
coefficients at tol=1e-3 bitwise equal to tol=1e-6: False (max abs difference 5.64e-04)
```

Through `fit_sorted_spikes_mrf_encoding_model(penalty=1.0, rank=50)` on a 1-D place-cell simulation, `tol=1e-12` and `tol=1e-6` give `mrf_n_iter=8`, `mrf_converged=True` and bitwise-equal place fields.

E6's second claim, the "~1e-7" rate error stated at lines 28 and 108, is partly right. Against a float64 Newton optimum the largest relative rate error is 2.5e-7 on the dense 40-bin fixture, which matches. On the place-cell fit it is 1.5e-6 and 4.3e-6 where the rate is above 10% of its peak (peaks 19.7 and 18.4 Hz), and 4.8e-4 and 1.2e-3 over all bins, the largest values being in the tails where the rate is small. The tests assert 1e-5 on log fields and 5e-4 on coefficients.

Reach. Public detector path: `_resolve_fit_params` accepts `sorted_spikes_algorithm_params={"tol": 1e-9}`.

Existing tests. `test_fixed_penalty_solver_controls_are_reported` and `test_mrf_nonconvergence_warns` pass `tol=1e-12` (lines 423, 456) and check only that the controls are stored and that `max_iter=1` warns.

Direction of a fix. State the floor in the four docstrings and make the default the value that applies, or reject a `tol` below the floor. Replace "~1e-7" by what the fit delivers on place fields.

### likelihoods-sorted.B2 (low, confirmed): diffusion and MRF local likelihood is finite for a NaN position

What is wrong. [sorted_spikes_diffusion.py:235](src/non_local_detector/likelihoods/sorted_spikes_diffusion.py#L235) replaces NaN with 0.0 before `environment.get_bin_ind`, and lines 259-260 fall back to that bin's rates whenever the interpolation is not finite.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B2.py`. A track on 40-140 cm, three place cells, one position sample set to NaN in the predict call while the animal is at 125.4 cm; `get_bin_ind(0.0)` is bin 0, centred at 41.0 cm. Rows 49 and 50 read the NaN position (row 51 does not):

```text
sorted_spikes_diffusion: local log likelihood on rows [49, 50, 51] [-0.011 -0.011 -0.027]; Poisson term at the bin of coordinate 0: [-0.011 -0.011 -0.011] (abs difference per row [8.21e-10 8.21e-10 1.61e-02])
sorted_spikes_mrf: local log likelihood on rows [49, 50, 51] [-0.0072 -0.0072 -0.0332]; Poisson term at the bin of coordinate 0: [-0.0072 -0.0072 -0.0072] (abs difference per row [4.58e-10 4.58e-10 2.60e-02])
sorted_spikes_kde: local log likelihood on rows [49, 50, 51] [    nan     nan -0.0279]
sorted_spikes_glm: local log likelihood on rows [49, 50, 51] [    nan     nan -0.0328]
detector: _missing_bins marks rows [49, 50, 51] as missing
```

Reach. Direct calls of the two predict functions only. `_missing_bins` marks every such row missing before a detector uses it.

Existing tests. None: `tests/likelihoods/test_sorted_spikes_diffusion.py` has no NaN case.

Direction of a fix. Return NaN rates for rows whose position is not finite, as the KDE and GLM local paths do.

### likelihoods-sorted.E3 (low, partly confirmed, effect unmeasured): MRF Hessian workspace and cold-start REML candidates

What is right. `_penalized_hessian` ([sorted_spikes_mrf.py:286](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L286)) is `jnp.einsum("br,bk,bs->krs", basis, mu, basis)`, contracted pairwise, and it is not blocked the way the GLM blocks the same product. It is called at every Newton step (line 355) and once more per candidate for the log-determinant (line 564). `_reml_score_jax` calls `_newton_fit_jax` afresh for each candidate (line 556), which recomputes the constant-rate start and its `lstsq` (lines 328-331). Rows with zero exposure and zero counts add nothing to the gradient or Hessian and are carried through.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E3.py` reads XLA's memory analysis of the compiled Hessian (shapes only, nothing executed) and counts calls on a 60-bin problem:

```text
n_bins=2000, rank=100, n_neurons=50: temp 40.1 MiB, output 1.9 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 38.1 MiB
n_bins=2000, rank=50, n_neurons=100: temp 20.0 MiB, output 1.0 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 19.1 MiB
n_bins=4000, rank=100, n_neurons=50: temp 78.2 MiB, output 1.9 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 76.3 MiB
select_penalty_by_reml (60 bins, rank 25, 4 neurons): 12 candidates
  Newton steps per candidate (cold start): [5, 4, 6, 7, 5, 5, 5, 5, 5, 5, 5, 6]
  Hessians built in the search: 63 + 12 = 75; candidates within 1 of the selected log(lambda): 9
```

The workspace is the reviewer's formula. Extrapolated by that formula, and not measured: 2.5 GB at 1e4 bins with rank 250 and at least 250 neurons, 10 GB at 4e4 bins.

What is milder than claimed. The search took 12 candidates of 4 to 7 Newton steps here, 75 Hessians, where the scenario assumes about 20 of 10, 200. Whether the Hessian dominates the fit at realistic size is not established. The path runs once per fit, and per EM iteration only with the non-default `estimate_encoding_model=True`. I lowered the severity for these reasons; the workspace alone would justify medium for a grid of 1e4 bins or more.

Reach. Public detector path, `sorted_spikes_mrf` on large 2-D grids.

Existing tests. None measures time or memory for the MRF fit.

Direction of a fix. Accumulate the Hessian over row blocks as `_poisson_regression_sums` does, and start each candidate from the previous candidate's coefficients: 9 of the 12 candidates lay within 1 of the selected `log(lambda)`.

How to measure. The script's memory analysis at the intended size gives the workspace without running anything. For time, at `n_bins=2000`, `rank=100`, `n_neurons=50`, compare one `select_penalty_by_reml` call with a variant that warm-starts and drops zero-exposure rows.

### likelihoods-sorted.E8 (low, mechanism confirmed, effect unmeasured): every GLM Newton pass re-evaluates all cells

What is wrong. In `fit_poisson_regressions`, [sorted_spikes_glm.py:1233](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1233) calls `evaluate(coefficients, derivatives=True)` for all cells after each step. `_poisson_regression_sums` (lines 1030-1049) has no cell mask and its Hessian term costs `n_cells * n_rows * n_coefficients**2`; only the host solve at line 1193 is restricted to `hessian[active]`. The line search at line 1220 also evaluates all cells, without the Hessian.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E8.py` counts calls during `fit_sorted_spikes_glm_encoding_model` on two simulations of 30 cells with peak rates from 0.3 to 40 Hz over 40 s:

```text
1-D track, 200 cm: 30 cells, 29 coefficients; Hessian evaluations 10, each over {30} cells; active cells per Newton pass [30, 30, 30, 30, 23, 11, 7, 3, 1]
  cell-Hessians evaluated 300, needed by a later step 165 (45% for cells already stopped); value-only line-search evaluations 83 (all cells each)
2-D open field, 60 x 60 cm: 30 cells, 92 coefficients; Hessian evaluations 10, each over {30} cells; active cells per Newton pass [27, 27, 27, 26, 16, 6, 2, 1, 1]
  cell-Hessians evaluated 300, needed by a later step 136 (55% for cells already stopped); value-only line-search evaluations 36 (all cells each)
```

These simulations have few spikes per cell (1 to 216), so the share on a real recording is not known from this. The fit runs once per detector fit.

Reach. Public detector path, `sorted_spikes_glm`, and the clusterless mark-mixture GLM through `fit_rate_maps`.

Existing tests. `TestBatchedPoissonRegression` checks the optimum, block invariance and singular systems; nothing counts evaluations.

Direction of a fix. Evaluate derivatives for the active cells only, in a few fixed batch sizes so the compiled shapes stay few.

How to measure. The script's counts on a real recording give the share of Hessian work spent on stopped cells; time one fit against a variant that gathers the active cells.

### likelihoods-sorted.E5 (low, confirmed): `mrf_reml_objective` and `validate` are leftovers

What is wrong. `select_penalty_by_reml` minimises its own closure over `_reml_score_jax` ([sorted_spikes_mrf.py:734-750](src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L734)). `mrf_reml_objective` (lines 570-650) makes the same call with the same `_penalty_rank`. Its docstring and those of `mrf_penalized_poisson_fit` say the REML search passes `validate=False` (lines 474-477, 587-588, 607-609), and `select_penalty_by_reml`'s says it "Minimizes `mrf_reml_objective`" (line 666); neither is so.

What I searched. `mrf_reml_objective(` over the repository outside `.venv` and the agent worktrees: one call, `tests/likelihoods/test_sorted_spikes_mrf.py:665`, which asserts `== 0.0` for zero neurons. `validate=False` over `src`, `tests`, `benchmarks`, `scripts` and `docs`: only the docstring sentence. The name is not in the module's `__all__`, in `tests/test_public_api.py` or in the docs. The MRF is in no release tag (`git tag --contains 28327254` lists only `backup/spyglass-compat-agent`), and the local Spyglass checkout imports nothing from this module. CHANGELOG line 172 does list both functions among public functions whose `validate` became keyword-only.

Direction of a fix. Remove `mrf_reml_objective` and the `validate` keyword, move the zero-neuron assertion to `select_penalty_by_reml`, and correct the docstrings. If the function is kept for the reference test proposed under E2, have `select_penalty_by_reml` call it so there is one objective.

### likelihoods-sorted.E7 (low, confirmed): three paths have no caller in `src`

What I searched, over `src`, `docs`, `scripts`, `benchmarks`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md` and `tests`, plus `__all__`, `tests/test_public_api.py` and the local Spyglass checkout:

- `fit_poisson_regression` ([sorted_spikes_glm.py:1278](src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1278)): in `src` only its definition and the module docstring (line 41). `tests/likelihoods/test_sorted_spikes_glm.py` mentions it on 12 lines. It is in every release tag from v0.1.0.dev0 to v0.6.9 and CHANGELOG entries name it (lines 700, 780, 831), so external code could import it; the local Spyglass checkout imports nothing from `non_local_detector.likelihoods`.
- `heat_kernel_rank` ([diffusion.py:408](src/non_local_detector/likelihoods/diffusion.py#L408)): called at seven places in `tests/likelihoods/test_diffusion.py` and at `test_sorted_spikes_diffusion.py:216`. Production resolves the rank through `_adaptive_heat_kernel_basis` in `cached_heat_kernel_eigenbasis`. Docstrings refer to it (`diffusion.py:358`, `1043`, `1061`; `sorted_spikes_diffusion.py:455`). It is in no release.
- `heat_kernel_apply` with `component_labels=None` or `n_components=None` ([diffusion.py:699-708](src/non_local_detector/likelihoods/diffusion.py#L699)): the one call in `src` (`clusterless_diffusion.py:635`) passes both. `test_diffusion_device_cache.py:40` passes no labels; `test_diffusion_device_cache.py:78` and `test_clusterless_diffusion.py:542` pass labels without the count. The docstring calls the derived count a "convenience for tests".

Under the maintainer's rule that code used only by tests counts as dead, all three qualify. `fit_poisson_regressions` is also tested directly (`TestBatchedPoissonRegression`), so removing the one-cell wrapper loses no coverage of the production function.

Direction of a fix. Point the tests at `fit_poisson_regressions(...)[0]` and `_adaptive_heat_kernel_basis(...)[0]`, make both arguments of `heat_kernel_apply` required, and decide whether `fit_poisson_regression` needs a deprecation because releases contain it.

### likelihoods-sorted.E4 (low, confirmed): `_local_kde_log_likelihood` keeps a mode only tests use

What is wrong. [sorted_spikes_kde.py:197](src/non_local_detector/likelihoods/sorted_spikes_kde.py#L197) defaults `log_occupancy` to None. The only call in `src` (lines 691-702) always passes it, and then lines 279-286 turn a row with a NaN marginal, NaN occupancy or NaN weights into NaN, which overrides the NaN-to-zero step at line 253. Without it, such a row gets the `EPS` rate. `tests/likelihoods/test_local_poisson_accumulation.py` calls the kernel without `log_occupancy` at lines 238, 365 and 446. The last of these has a `missing` case (line 414) and compares with a reference that has the NaN-to-zero step (lines 436-443), so it pins a finite `EPS`-rate value for a row that `predict_sorted_spikes_kde_log_likelihood` returns as NaN (see B2's output).

What I searched. `_local_kde_log_likelihood` over `src`, `tests`, `docs`, `scripts` and `benchmarks`: one production call, the three test calls and a spy (`test_local_poisson_accumulation.py:214`); the hits under `docs/performance_artifacts` are compile-count logs.

Reach. None at runtime. The production mode is covered through `predict` (`test_large_local_kde_request_uses_bounded_compiled_blocks`, `test_kde_tail_density_ratios.py`).

Direction of a fix. Make `log_occupancy` required, drop line 253, and have the three tests pass `jnp.log(occupancy)`.

## Refuted and unverified findings

None refuted and none unverified. Parts of confirmed findings that turned out milder than stated:

- B1: spurious rates in never-visited bins reached 0.078 Hz over four seeds, not about 1 Hz, and about 2e-7 Hz in visited bins, not 1e-6 Hz. A non-local decode did not change measurably.
- B4: the silent neuron's rate depends on the batch only when another neuron needs more Newton iterations than it does.
- E3: 12 candidates of 4 to 7 Newton steps, not about 20 of 10; that the Hessian dominates the fit is not established.
- E6: the "~1e-7" accuracy statement holds on a dense fixture (2.5e-7).

## Notes

- Outside the listed findings, seen while checking B1 and not investigated further: at full rank as well as at `rank=None`, a cell whose field lies at the edge of the visited range keeps its rate through the never-visited bins where occupancy still passes the 1e-6 cut. In the ten-cell simulation the cell at 95 cm has up to 17 Hz past 116 cm, out to about 129 cm (five bandwidths past the last visited position), and the non-local likelihood peaks past 116 cm in 56 of 361 time bins with spikes. This is the ratio of two heat-kernel tails inside the occupancy cut, not truncation noise, and it needs bins the animal never visited to be interior. The numbers are in the "decode effect" lines of the B1 script.
- The three scripts run for engineering findings (E2, E3, E8) do not time anything. E2 replaces `_reml_score_jax` in memory for the life of the process only.

## Reviewers' notes, copied for the record

These are the reviewers' own statements. Nothing in this section was verified unless a line says so.

### Behaviour reviewer

Coverage: Read in full: likelihoods/diffusion.py, `sorted_spikes_diffusion.py`, `sorted_spikes_mrf.py`, `sorted_spikes_glm.py`, `sorted_spikes_kde.py`. Followed calls into common/position.py, poisson.py, numerics.py, weights.py, parts of `kernel_density.py` (kde, traced blocks, `log_density_intensity`, `prepare_kde_local_inputs`), `encoding_time.py` (EncodingSupport, `prepare_encoding_support`), environment.py (`get_bin_ind`, `decoding_position`, cache, track-grid and N-D graph builders), the registry in `likelihoods/__init__.py`, `encoding_model.py`, `clusterless_diffusion.py:596-643`, `models/_input_validation.py:_missing_bins`. Read plan overview and phases 3, 6, 9; searched CHANGELOG [Unreleased]. Skimmed tests for sorted diffusion and MRF. Not reached: GLM/KDE test files, `model_format`, detector classes. Nothing was executed.

Checked and found sound: Finite-volume operator: 1/h within an arm, `g_i` `g_j` / sum g at vertices, A/h on grids, zero-length merge, mass kernel `M^1/2` Q exp(-t Lambda) `Q^T` `M^-1/2`, per-component renormalisation, density conversion; operator-named cache keys. Diffusion rate equals smoothed counts over smoothed exposure. Local stencil safety at gaps and unconnected arms. GLM: not-a-knot and periodic spline systems, branch orientation, edge tie rule, cell aggregation, Poisson gradient/Hessian with floor, penalty not scaling with exposure, prior-to-penalty formula, basis pickling. MRF: gradient, Hessian, REML terms, Dirichlet-energy penalty on unequal bins, unoccupied components. KDE: weighted rate formula, leaf-group ordering, tail rows. Hz times seconds in all Poisson terms; TypedDict keys match returns and predict signatures.

Additional one-line items (not verified):

- `sorted_spikes_glm.py:717`: a negative `emission_knot_spacing` on a track graph silently gives one knot interval per branch (max(int(ceil(L / spacing)), 1)); zero raises OverflowError from int(inf); without a track graph both raise a NumPy error about the number of samples. Reachable through `sorted_spikes_algorithm_params`.
- `sorted_spikes_diffusion.py:546`: an explicit rank is passed to `cached_eigenbasis` unvalidated (a float or bool reaches scipy eigsh), whereas the MRF fit validates rank with `_as_positive_int`.
- `sorted_spikes_mrf.py:752-776`: a REML optimum at either end of `log_penalty_bounds` is returned without a warning; only `mrf_penalty` and `mrf_log_penalty_bounds` in the encoding model reveal it.
- `sorted_spikes_glm.py:1142-1143` with TrackGraphBasis: the non-intercept columns sum to 1 on every branch, so the intercept is exactly collinear with them and `l2_penalty=0.0` leaves every cell's Newton system singular on a track graph. Rates are unaffected in exact arithmetic; not run, low confidence on the practical effect.
- `sorted_spikes_diffusion.py:657-660`: the predict docstring calls `mean_rates` unused, but line 725 validates its length against `spike_times`. (Seen to be so while reading for B2: lines 639-641 and 660 against lines 722-727.)

### Engineering reviewer

Coverage: Read in full: `sorted_spikes_glm.py`, `sorted_spikes_kde.py`, `sorted_spikes_mrf.py`, `sorted_spikes_diffusion.py`, diffusion.py. Followed into common/poisson.py (full), `encoding_time.py` (`event_counts`, `event_basis`), `clusterless_mark_glm.py` (rate-map call, `_soft_cell_counts`), `prepare_kde_local_inputs`, and the installed jnp.einsum. Tests read: `test_sorted_spikes_kde.py` (full); large parts of `test_sorted_spikes_mrf.py`, `test_sorted_spikes_glm.py`, `test_sorted_spikes_diffusion.py`, `test_ground_truth_likelihoods.py`, `test_local_poisson_accumulation.py`. Names only: `test_diffusion.py`, `test_glm_track_graph_basis.py`, `test_glm_binned_fit.py`, `test_glm_open_field_basis_pickling.py`. Not reached: `model_format` and models tests, most of `common/kernel_density.py`. Nothing was executed.

Checked and found sound: GLM Hessian einsum is row-blocked: either contraction order stays within `_GLM_BLOCK_BYTES`. GLM fit shapes do not depend on weights, so EM refits do not recompile `_poisson_regression_sums`. jit static arguments are hashable and stable (`block_sizes` tuple, `max_iter`, `block_rows`); `rate_scale` is traced. Diffusion eigenbasis and heat-kernel rank are cached per environment, so EM refits do no eigensolves; `select_penalty_by_reml` moves arrays to the device once. GLM Newton is tested against a float64 BFGS optimum, MRF Newton against an independent Cholesky IRLS, diffusion/MRF non-local likelihood against an independent Poisson reference. Knot-spacing docstring numbers (10.5 at 21, 7.14 at 100) match the code. No plan or phase references in the unit.

Additional one-line items (not verified, except where a line says what I saw while reading):

- `sorted_spikes_glm.py:1396-1458` (`fit_rate_maps`): each EM refit rebuilds the weight-independent basis (TensorSplineBasis built twice via replace), reruns np.unique over all samples, and evaluates the patsy design at the same points three times; seconds per iteration on 2-D grids.
- `sorted_spikes_diffusion.py:358` (`pixellate_interior_fields`): per-neuron dense `event_counts` over all tracking samples; streamed, but O(`n_neurons` x `n_samples`) per fit where `event_basis` would give O(`n_spikes`). It is the dominant cost of an otherwise cheap diffusion refit. (The mechanism is the one confirmed in E1; here one vector is held at a time.)
- diffusion.py:1016-1032 (`cached_eigenbasis`): a request with rank > `n_bins` is not served from a cached full basis, and a full basis cached under an integer key does not serve rank=None; each case repeats the dense eigh and stores a second `n_bins^2` array.
- `tests/likelihoods/test_sorted_spikes_diffusion.py:313` (`test_nonuniform_weights_parity_with_kde`) calls itself the load-bearing check that spike fields are weighted, but its weights are i.i.d. uniform(0.1, 1), which barely change a normalised density; low confidence that it would fail on unweighted spike fields. The MRF subset-weight test covers the shared pixellation.
- `sorted_spikes_kde.py:657-666`: a per-call loop checks isinstance(model, KDEModel) and fitted state for every neuron, marked type: ignore[unreachable]; validation of a case the fit cannot produce.
- `sorted_spikes_mrf.py:196-270` (`_validate_mrf_problem`): array validation for helpers whose only production caller builds the arrays itself, run twice per fit (`select_penalty_by_reml`, then `mrf_penalized_poisson_fit`). (Seen: line 717 and lines 497-502 with the default `validate=True`.)
- Stale comments: `sorted_spikes_glm.py:1614-1615` ('Use `position_time` directly...') describes code no longer there; `sorted_spikes_diffusion.py:747-750` refers to a removed per-neuron loop; `sorted_spikes_mrf.py:1013` and 1102 narrate history ('docstring-only before', 'previously silent'); `sorted_spikes_kde.py:46` says the module uses SciPy. (Seen: all four comments read as described.)
- `sorted_spikes_diffusion.py:639-641` and 660: the predict docstring says `mean_rates` is unused, but `validate_population_lengths` reads it. (Seen.)
- The GLM, KDE and diffusion predict functions repeat the same preamble and the same 10-line `blocked_nonlocal_poisson_log_likelihood` tail (`sorted_spikes_glm.py:1828`, `sorted_spikes_kde.py:712`, `sorted_spikes_diffusion.py:786`); `glm_rates` and `_local_glm_log_likelihood` (`sorted_spikes_glm.py:121-154`) compute the same floored rate separately.
- `sorted_spikes_mrf.py:28` and 108: the '~1e-7' float32 accuracy statement appears twice; `mrf_penalized_poisson_fit` documents eta as basis @ coeffs although it is clipped to +/-30 plus log(`rate_scale`). (The accuracy statement is measured under B3 and E6.)
