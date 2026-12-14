# Detector support: EM, input validation, checkpointing, defaults, persistence, results, state space, plotting: verified review findings (main at 23369aa3, 2026-11-19)

Eleven findings from two reviewers who read the code without running it. Ten are confirmed and one is partly confirmed; none is refuted. One is medium and new, one is medium but already recorded in the CHANGELOG, and the rest are low.

Three of the four behaviour findings are the same defects the models-detectors verifier confirmed in [models-detectors.md](models-detectors.md) (noted per finding). They were re-run here on different inputs and the results agree.

Reproduction scripts are in [repro/models-support/](repro/models-support/). Each runs from the repository root with `uv run python <script>` in under a minute, and each ends with the output observed on 2026-11-19 (macOS arm64, float32). `non_local_detector.__file__` was `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`.

## Summary

| id | aspect | verdict | severity | location | statement |
|---|---|---|---|---|---|
| models-support.B1 | contracts | confirmed | medium | [src/non_local_detector/models/_state_space.py:504](../../../../src/non_local_detector/models/_state_space.py#L504) | A ragged `continuous_transition_types` grid is accepted; the dense fit leaves the missing block zero and `predict` decodes on it. Same defect as models-detectors.B2. |
| models-support.E1 | performance | confirmed (effect unmeasured); already in CHANGELOG | medium | [src/non_local_detector/models/_em.py:1330](../../../../src/non_local_detector/models/_em.py#L1330) | Structured EM evaluates the likelihood again on every E-step, also when the encoding model is fixed. |
| models-support.B4 | correctness | confirmed | low | [src/non_local_detector/models/_plotting.py:93](../../../../src/non_local_detector/models/_plotting.py#L93) | `plot_discrete_state_transition(convert_to_seconds=True)` shows dwell times in bins under a "Seconds" label, and `1 / (1 - p)` in off-diagonal cells. |
| models-support.E2 | tests | confirmed (duplicate of B4) | low | [tests/models/test_plot_discrete_state_transition.py:68](../../../../tests/models/test_plot_discrete_state_transition.py#L68) | The only test of the conversion restates the plot's formula for all 16 cells with the rate passed explicitly. |
| models-support.B2 | contracts | confirmed | low | [src/non_local_detector/models/_persistence.py:113](../../../../src/non_local_detector/models/_persistence.py#L113) | A `NonLocal*Detector` pickled by a release loads without its two penalty parameters. Same defect as models-detectors.B5. |
| models-support.B3 | contracts | confirmed | low | [src/non_local_detector/models/_input_validation.py:2459](../../../../src/non_local_detector/models/_input_validation.py#L2459) | An int, `np.float32` or 0-d `discrete_transition_stickiness` raises a bare `TypeError`. Also spot-checked in models-detectors.md. |
| models-support.E3 | performance | confirmed (effect unmeasured) | low | [src/non_local_detector/models/_checkpointed.py:140](../../../../src/non_local_detector/models/_checkpointed.py#L140) | The cached log likelihood reaches result assembly, and `log_likelihood_`, as a JAX device array. |
| models-support.E4 | tests | confirmed | low | [src/non_local_detector/models/_plotting.py:262](../../../../src/non_local_detector/models/_plotting.py#L262) | `plot_initial_conditions` and the multi-state grid of `plot_continuous_state_transition` are never run by a test or tutorial. |
| models-support.E5 | tests | confirmed | low | [src/non_local_detector/models/_em.py:1429](../../../../src/non_local_detector/models/_em.py#L1429) | The effective-sample-size guard on encoding refits has no test, and its default of 1.0 can never cause a skip. |
| models-support.E6 | tests | partly confirmed | low | [tests/models/test_checkpointed_prediction.py:67](../../../../tests/models/test_checkpointed_prediction.py#L67) | Which rows `selected_intervals` selects is pinned for one on-edge interval only. A rule that keeps every partly covered bin would be caught; a one-sided error and a missing format check would not. |
| models-support.E7 | maintainability | confirmed | low | [src/non_local_detector/models/_checkpointed.py:198](../../../../src/non_local_detector/models/_checkpointed.py#L198) | The interior joint transition is assembled in four places. |

None of these is in the audit plan (`.claude/docs/plans/numerical-audit-fixes/`), an open issue or an open PR. E1 is described in CHANGELOG `[Unreleased]` (lines 474 and 639) and in the `estimate_parameters` docstring.

## Confirmed findings

### models-support.B1: a ragged `continuous_transition_types` grid decodes on the dense path (medium)

**What is wrong.** `_validate_initial_conditions` compares only `len(continuous_transition_types)` with the number of states ([_input_validation.py:2430-2457](../../../../src/non_local_detector/models/_input_validation.py#L2430)). The dense builder allocates zeros and writes only the blocks each row lists ([_state_space.py:501-543](../../../../src/non_local_detector/models/_state_space.py#L501)). `core._check_transition_rows` deliberately allows joint rows that sum below 1 ([core.py:2015-2029](../../../../src/non_local_detector/core.py#L2015)), so decoding proceeds. The structured builder refuses the same grid ([transition_operators.py:1875-1879](../../../../src/non_local_detector/transition_operators.py#L1875)).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B1.py`. `ContFragSortedSpikesClassifier(continuous_transition_types=[[RandomWalk(), Uniform()], [Uniform()]])`, 8 simulated cells, 6,000 bins, 35 bins per state, compared with the square grid on the same data:

| | ragged grid | square grid |
|---|---|---|
| construct, dense `fit`, `predict` | return normally, no warning | return normally |
| Fragmented to Fragmented block sum | 0 | 35 (one per row) |
| joint transition row sums from Fragmented bins | 0.02 | 1.00 |
| mean P(Fragmented) | 0.0002 | 0.4338 |
| longest run of bins with P(Fragmented) > 0.5 | 0 | 67 |

The largest difference in a state probability is 0.50. The ragged result still sums to 1 per bin, so nothing in the output shows the loss. On the same ragged grid `fit(transition_representation="structured")` and `estimate_parameters` (default `"auto"`) raise `ValueError: transition_types must be an n_states by n_states grid`.

**Reach.** Public `fit`/`predict` of any detector given a hand-written grid with a missing entry. The ready-made defaults are square. `fit` uses the dense representation by default, so the silent path is the default one.

**Tests.** None. `rg "n_states by n_states|len\(row\)"` over `tests/` finds nothing; `tests/models/test_base_validation.py` tests a row-count mismatch only.

**Direction.** Check that the grid is n_states by n_states once at construction, next to the row-count check, with a package error, so dense, structured and `set_params` agree.

**Already recorded.** Not in the CHANGELOG, plan, issues or PRs. It is models-detectors.B2 in this review (short first row; mean P(Fragmented) 0.0057 against 0.4338 there).

### models-support.E1: structured EM evaluates the likelihood again on every E-step (medium, already in the CHANGELOG)

**What is wrong.** The checkpointed branch of `_em_e_step` sets `log_likelihood = None` ([_em.py:1316-1331](../../../../src/non_local_detector/models/_em.py#L1316)), so `state.run_log_likelihoods` stays None. `_checkpointed_e_step` builds a new callback each time ([_checkpointed.py:256-273](../../../../src/non_local_detector/models/_checkpointed.py#L256)) and the driver's forward pass calls it for every chunk ([checkpointed_inference.py:1005](../../../../src/non_local_detector/checkpointed_inference.py#L1005)). The replay cache holds filtered rows or likelihoods within one E-step only (`cached_rows` and `cached_likelihoods` are local to the pass, lines 955-956). With `estimate_encoding_model=False`, the default ([base.py:3794](../../../../src/non_local_detector/models/base.py#L3794), [4710](../../../../src/non_local_detector/models/base.py#L4710)), the likelihood is the same in every E-step. Dense EM with `n_chunks > 1` repeats it too, because `_predict` turns caching off ([base.py:2519-2521](../../../../src/non_local_detector/models/base.py#L2519)).

**How often.** Once per chunk per E-step when the chunk fits the replay cache, twice otherwise; EM runs `n_iter + 1` E-steps (the loop at [_em.py:1009-1010](../../../../src/non_local_detector/models/_em.py#L1009) and the final one at 1043). `"auto"`, the default for `estimate_parameters`, picks structured EM for large state spaces or when dense EM does not fit memory.

**Already recorded.** CHANGELOG line 474: "Structured EM bounds memory by recomputing the likelihood on every E-step", with 137 s against 15 s per E-step on a 567k-bin clusterless decode, and a warning when memory alone forces the choice. The `_run_em` docstring (lines 938-940) and `_choose_em_representation` (789-791) say the same. What the reviewer adds is that the repeat is avoidable when the encoding model is fixed and T x N float32 rows fit the host budget (2 GB for 1e6 bins by 500 state bins, against a default replay budget of 16 GiB). That option is not recorded anywhere.

**Size of the effect.** Not measured here. The reviewer's 10-13 s of likelihood beside about 20 s of filter and smoother is quoted from maintainer notes and was not checked. To measure at small size: read the driver's own counter `result.diagnostics["likelihood_evaluations"]` on a structured `estimate_parameters(estimate_encoding_model=False, chunk_size=50, max_iter=3)` over 300 bins (expect 24 = 6 chunks x 4 E-steps where 6 would do), then time the callback against a whole E-step on up to 20,000 bins with a clusterless KDE.

**Tests.** `test_checkpointed_em_replay_cache_does_not_change_results` counts evaluations with `estimate_encoding_model=True`, where recomputing is required. None counts them with the encoding model fixed.

**Direction.** When the encoding model is not re-estimated and the rows fit a host budget, keep the likelihood rows from the first E-step and feed later passes from them; otherwise keep today's behaviour.

### models-support.B4 and E2: the seconds conversion of `plot_discrete_state_transition` (low)

**What is wrong.** With `convert_to_seconds=True` the plot draws `1 / (1 - P) / sampling_frequency` for the whole matrix and labels it "Seconds" ([_plotting.py:92-97](../../../../src/non_local_detector/models/_plotting.py#L92)). `sampling_frequency` is the method's own argument with default 1 (line 55); the detector's `sampling_frequency` is never read. `1 / (1 - p_ii)` is the expected dwell in bins for a diagonal entry and has no meaning for an off-diagonal one. A diagonal of exactly 1 divides by zero.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B4.py`. Default `NonLocalSortedSpikesDetector` (`sampling_frequency=500.0`) fitted on 3,000 simulated bins, then `plot_discrete_state_transition(convert_to_seconds=True)`:

| | Local | No-Spike | Non-Local Continuous | Non-Local Fragmented |
|---|---|---|---|---|
| diagonal cell drawn, labelled "Seconds" | 100.000 | 50.000 | 25.000 | 25.000 |
| expected dwell, closed form `1 / (1 - p_ii) / 500` (s) | 0.200 | 0.100 | 0.050 | 0.050 |
| mean dwell of a simulated chain, 400,000 steps (s) | 0.198 | 0.102 | 0.049 | 0.049 |

The drawn values are 500 times the dwell in seconds. The Local to No-Spike cell (p = 0.005) shows 1.005 "Seconds". With `sampling_frequency=500` passed the diagonal is right (0.2, 0.1, 0.05, 0.05) and the off-diagonal cells of row 0 show 0.00201. A one-state matrix `[[1.0]]` draws and annotates `inf` with a `RuntimeWarning: divide by zero`.

**Reach.** Public method of every detector. Nothing in `src`, `docs`, `notebooks`, `scripts` or `research` calls it with `convert_to_seconds` (`rg convert_to_seconds`), so the exposure is a user who tries the option. The docstring does state the default rate of 1, which is why this is low.

**Tests (E2).** `test_expected_duration_heatmap_content` ([tests/models/test_plot_discrete_state_transition.py:68-82](../../../../tests/models/test_plot_discrete_state_transition.py#L68)) passes `sampling_frequency=500` and expects `(1 / (1 - TRANSITIONS)) / 500` for all 16 cells. It pins the off-diagonal conversion, never uses the default rate, and would fail on a corrected plot. E2 is the test-side view of B4, not a separate defect.

**Direction.** Convert the diagonal only, take the rate from the detector's fitted bin width unless one is passed, and show an infinite dwell for a diagonal of 1; rewrite the test against the dwell-time identity.

### models-support.B2: penalty parameters are not restored on old NonLocal pickles (low)

**What is wrong.** `_PARAMETERS_BEFORE_THEY_EXISTED` backfills three constructor parameters ([_persistence.py:113-117](../../../../src/non_local_detector/models/_persistence.py#L113)). `non_local_position_penalty` and `non_local_penalty_std` were added in b528212b (2026-03-29, not 2026-04-02 as the finding says); `git show v0.6.9:src/non_local_detector/models/non_local_model.py` has neither name, and the classes declare them as bare annotations ([non_local_model.py:142-143](../../../../src/non_local_detector/models/non_local_model.py#L142)). CHANGELOG line 419 says detectors of every release print and report `get_params()` after loading.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B2.py`. The old pickle is emulated: a current detector's state without the five parameters v0.6.9 lacked, restored through `__setstate__`.

- `NonLocalSortedSpikesDetector`: the three listed parameters are restored, the two penalty parameters are not. `repr`, `get_params`, `sklearn.clone` and `set_params` raise `AttributeError: ... no attribute 'non_local_penalty_std'`. `fit` succeeds; `predict` after it raises `AttributeError: ... no attribute 'non_local_position_penalty'`.
- `SortedSpikesDetector` restored from the same state (control): all six calls succeed.

**Reach.** `load_model` or `pickle.load` of a NonLocal-class instance saved by a release or by main before 2026-03-29. Not a Spyglass artifact: Spyglass builds `SortedSpikesDetector(**decoding_params)` and `ClusterlessDetector(**decoding_params)` (`spyglass/decoding/v1/sorted_spikes.py:296`, `clusterless.py:311`), and the v0.5 to v0.6.9 files in `tests/compat_data` are base-class instances for that reason.

**Tests.** `test_saved_model_can_be_displayed_and_its_parts_rebuilt` runs on those base-class pickles only.

**Direction.** Backfill the two penalty parameters, at the values that reproduce no penalty, on classes that define them. Whether this falls under the compatibility policy is the maintainer's call; the CHANGELOG entry currently promises it.

**Already recorded.** Not in the CHANGELOG, plan, issues or PRs. It is models-detectors.B5 in this review.

### models-support.B3: a non-float scalar `discrete_transition_stickiness` raises `TypeError` (low)

**What is wrong.** [_input_validation.py:2459](../../../../src/non_local_detector/models/_input_validation.py#L2459) treats the value as a scalar only when `isinstance(value, float)` and otherwise calls `len(value)`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B3.py` (constructor and `set_params` only, no fit):

| value | `ContFragSortedSpikesClassifier(discrete_transition_stickiness=value)` |
|---|---|
| `0.0`, `np.float64(0.0)`, `np.zeros(2)`, `[0, 0]` | ok |
| `0`, `1` | `TypeError: object of type 'int' has no len()` |
| `np.float32(0.0)` | `TypeError: object of type 'numpy.float32' has no len()` |
| `np.int64(0)` | `TypeError: object of type 'numpy.int64' has no len()` |
| `np.asarray(0.0)` | `TypeError: len() of unsized object` |

`set_params(discrete_transition_stickiness=1)` raises the same `TypeError`, although its docstring names `ValidationError`. `get_transition_prior(1.0, value, 2)`, where the value ends up, returns `[[1, 1], [1, 1]]` for `0`, `np.float32(0.0)` and a 0-d array ([discrete_state_transitions.py:519](../../../../src/non_local_detector/discrete_state_transitions.py#L519)).

**Reach.** Every detector constructor and `set_params`. It fails loudly at construction, so no result is affected.

**Tests.** None for a non-float scalar at the constructor.

**Direction.** Decide scalar-ness with `np.ndim(value) == 0`, as the estimator does.

**Already recorded.** Not in the CHANGELOG, plan, issues or PRs. The models-detectors verifier spot-checked the same item (their "additional items").

### models-support.E3: the cached log likelihood is a device array at result assembly (low, effect unmeasured)

**What is wrong.** With a cached likelihood, `chunked_filter_smoother` keeps the callback's return value and hands it back unchanged ([core.py:2933-2939](../../../../src/non_local_detector/core.py#L2933), [3106-3107](../../../../src/non_local_detector/core.py#L3106); the comment there says "may be None or NumPy"). The detectors' callback returns `jnp.where(...)` ([base.py:2016](../../../../src/non_local_detector/models/base.py#L2016)). `_predict` stores it in `_PosteriorOutputs.log_likelihood` ([base.py:2597](../../../../src/non_local_detector/models/base.py#L2597)), and `requested_results` wraps the causal and predictive posteriors in `np.asarray` but passes the log likelihood through ([_checkpointed.py:140-162](../../../../src/non_local_detector/models/_checkpointed.py#L140)). `create_masked_posterior` then runs `block[:, columns] = data[start : start + rows]` once per 1 MiB block ([_results.py:179-182](../../../../src/non_local_detector/models/_results.py#L179)), which is one eager JAX slice and one device-to-host copy per block. `store_log_likelihood=True` assigns the same device array to `log_likelihood_` ([_em.py:1061-1062](../../../../src/non_local_detector/models/_em.py#L1061)).

**How often.** Once per dense `predict` or final EM E-step that returns the log likelihood with caching on, with `n_time / rows` blocks: about 3,800 for 1e6 bins by 1,000 state bins (262 rows per block). The reviewer's 177k by 20,178 example gives 14,750 blocks, but its arrays are 14.3 GB each, which a dense `return_outputs="all"` decode would not hold. With `n_chunks > 1` the log likelihood is accumulated on the host and the path is not taken.

**Size of the effect.** Not measured; the reviewer's 0.2-0.5 ms per slice is a guess. To measure at small size: time `create_masked_posterior` on a (5000, 30) `jnp` array against the same NumPy array with `_MASKED_POSTERIOR_BLOCK_BYTES` patched to give one row per block, and wrap the function during a dense `predict(return_outputs="all")` to record `type(data)`.

**Tests.** `tests/models/test_masked_posterior.py` passes NumPy data only.

**Direction.** Copy the log likelihood to the host once where the posteriors are copied, and before storing `log_likelihood_`. The `_PosteriorOutputs` docstring calls the field `np.ndarray`.

### models-support.E4: two plots never run (low)

**What is wrong.** `rg "plot_initial_conditions"` over `src`, `tests`, `docs`, `notebooks`, `scripts`, `benchmarks`, `research` and the local Spyglass checkout finds only the definition. `plot_continuous_state_transition` is called in `tests/models/test_progress_labels_and_transition_plot.py:62` (asserting `n_discrete_states_ == 1`) and at `docs/tutorials/02_decoding_sorted_spikes.py:230` and `:610`, both on `SortedSpikesDecoder`, so its multi-state grid ([_plotting.py:217-260](../../../../src/non_local_detector/models/_plotting.py#L217)) never runs. Both are public methods, so they are untested rather than dead.

Read line by line, `plot_initial_conditions` makes a row of panels 1.1 inch tall with `width_ratios=bin_sizes` (lines 277-283) and draws `initial_conditions_[ind][:, np.newaxis]`, an `(n_bins, 1)` mesh (lines 288-290). `pcolormesh` puts the first axis on y, so the bins stack vertically inside the 1.1 inch and the scaled width holds one column. The one-state case is reached by catching `TypeError` from `enumerate(axes)` around the whole loop (lines 285 and 300), so a `TypeError` raised inside the loop for a multi-state detector lands in `axes.pcolormesh` on an ndarray and surfaces as `AttributeError`.

**Evidence.** Read only, per the rules for test findings; the layout was not rendered.

**Direction.** One content test each for a four-state detector; lay the bins along x; replace the `try`/`except TypeError` with `np.atleast_1d(axes)`.

### models-support.E5: the ESS guard on encoding refits is untested and inert by default (low)

**What is wrong.** [_em.py:1423-1430](../../../../src/non_local_detector/models/_em.py#L1423) skips the refit when `mass < min_encoding_local_mass or ess < min_encoding_local_ess`, with `ess = mass**2 / sum_sq`. For nonnegative weights `(sum w)^2 >= sum w^2`, so `ess >= 1` whenever any weight is positive, and all-zero weights give `mass = 0`, which the default mass threshold of 1.0 already catches. The default `min_encoding_local_ess=1.0` therefore never changes the decision.

`rg min_encoding_local_ess tests` gives eight uses: seven pass 0 or 0.0 (guard off) and one passes -1.0 (argument validation). `test_local_mass_guard_skips_encoding_refit` ([tests/models/test_em_monotonicity.py:203-239](../../../../tests/models/test_em_monotonicity.py#L203)) varies only the mass threshold.

**A wrong implementation that passes.** Deleting `or ess < settings.min_encoding_local_ess`, or computing `ess` as `mass`, leaves every test green.

**Direction.** One case in the existing parametrized test with `min_encoding_local_mass=0` and `min_encoding_local_ess=np.inf` expecting no refit. Either document that the default is off or pick a default that can act.

### models-support.E6: `selected_intervals` row selection is thinly pinned (low, partly confirmed)

**What is right.** `test_incremental_selected_rows_keep_entire_recording_context` compares values with `reference.sel(time=result.time)` ([tests/models/test_checkpointed_prediction.py:67](../../../../tests/models/test_checkpointed_prediction.py#L67)), so it holds for any set of selected rows. The only test of which rows are selected is `tests/models/test_checkpointed_diagnostics.py:58`, `source_row == arange(5, 10)` for `[[0.1, 0.2]]` on 20 ms bins, with both ends on bin edges. No test matches the message "ordered non-overlapping start/stop pairs" for `selected_intervals`; `rg "start/stop pairs" tests` is empty and the "non-overlapping" match at `tests/models/test_input_checks.py:984` is for `valid_position_intervals`.

**What is narrower than claimed.** The reviewer's example, a rule that keeps every bin partly inside an interval, would not pass: `test_selected_intervals_that_select_no_bins_are_rejected` uses `[0.0, 1e-6]`, which such a rule would turn into bin 0 instead of an error.

**A wrong implementation that does pass.** Replacing the lower-edge condition at [_checkpointed.py:384](../../../../src/non_local_detector/models/_checkpointed.py#L384) with `upper > start + lower_tol` keeps a bin that starts before the interval. It still selects rows 5-9 for `[0.1, 0.2]`, still selects nothing for `[0.0, 1e-6]` and `[1000, 1001]`, and gives rows 5-8 instead of 6-8 for `[0.105, 0.195]`. Deleting the format check at lines 353-361 also passes.

**Direction.** Pin `source_row` for an interval that ends inside bins and for two adjacent intervals; one test for the format error.

### models-support.E7: the interior joint transition is assembled in four places (low)

**What is wrong.** `continuous[interior, interior] * discrete[state_ind, state_ind]` is formed at [_checkpointed.py:198-202](../../../../src/non_local_detector/models/_checkpointed.py#L198), [base.py:2559-2561](../../../../src/non_local_detector/models/base.py#L2559) (`_predict`), [base.py:2826-2827](../../../../src/non_local_detector/models/base.py#L2826) (Viterbi) and [discrete_state_transitions.py:456-457](../../../../src/non_local_detector/discrete_state_transitions.py#L456) (EM counts). [_em.py:1212-1214](../../../../src/non_local_detector/models/_em.py#L1212) extracts the interior continuous block a fifth time for `_EMSettings`. `StateSpace` offers `interior_state_ind` but no joint matrix. Found with `rg "np.ix_\(|jnp.ix_\(" src`.

In dense EM each E-step forms the product in `_predict` (host, float64) and again in the count estimator (device), and the settings hold the interior float64 block for the run. The reviewer's "three 800 MB temporaries at 1e4 interior bins" follows from the shapes but applies only to explicit `transition_representation="dense"`, since `"auto"` goes structured at that size.

**Tests.** Dense-against-structured EM parity and `estimate_parameters`-against-`predict` tests would catch a numerical divergence between some pairs of sites. Nothing ties the four to one definition.

**Direction.** One method on `StateSpace` that returns the interior joint transition for a given discrete matrix, used by all four.

## Refuted and unverified

No finding is refuted and none is left unverified. Two details inside confirmed findings are wrong and are corrected above: the date of b528212b in B2 (2026-03-29), and the first failure scenario of E6.

## One-line items that were spot-checked

`uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/additional-items.py`

- **`n_chunks <= 0` (behaviour reviewer): confirmed, low.** `estimate_parameters(..., n_chunks=0, transition_representation="dense")` and `n_chunks=-1` both raise `ValueError: number sections must be larger than 0.` after the internal fit. The detector is left unfitted, as it was before the call, so the atomic-failure fix holds. `_validate_estimation_arguments` checks only `n_chunks > n_bins` ([_em.py:400](../../../../src/non_local_detector/models/_em.py#L400)).
- **Empty `em_previous_objectives` through netCDF (behaviour reviewer, "unverified"): no defect on the installed backends.** A `max_iter=0` result has `em_previous_objectives` of shape (0,). After `save_results` and `load_results` it is a float64 array of shape (0,), and `marginal_log_likelihoods` and `em_objectives` are float64 of shape (1,). Plain xarray writes and reads an empty float64 attribute with `engine="netcdf4"` and `engine="scipy"` (netCDF3). h5netcdf is not installed in the project environment, so that backend is still untested.
- **Stale convergence docstring (behaviour reviewer): confirmed by reading, low.** `SortedSpikesDetector.estimate_parameters` says the 1e-4 transition-change rule applies "With `discrete_transition_prior_weight > 0` or REML smoothness" ([base.py:4781-4784](../../../../src/non_local_detector/models/base.py#L4781)). The code applies it whenever the transitions are estimated ([_em.py:1610-1613](../../../../src/non_local_detector/models/_em.py#L1610)), as CHANGELOG line 203 and the clusterless docstring ([base.py:3867-3869](../../../../src/non_local_detector/models/base.py#L3867)) say. The `_em_update_discrete_transitions` docstring ([_em.py:1464-1466](../../../../src/non_local_detector/models/_em.py#L1464)) has the same old wording, while lines 1527-1534 set `transition_change` unconditionally.

The other one-line items below were not checked.

## Reviewers' notes, copied for the record

### Behaviour reviewer

**Coverage.** Read in full: models/_em.py, _input_validation.py, _checkpointed.py, _defaults.py, _persistence.py, _plotting.py, _results.py, _state_space.py. Followed into (partial reads): models/base.py (constructor, _fit, _predict, _predict_spikes, _estimate_spike_parameters, _log_likelihood_rows, _restore_state_on_error, SortedSpikes fit/fit_encoding_model), non_local_model.py mixin, checkpointed_inference.py replay tail, core.check_converged and _check_transition_rows, time_edges and _validation helpers, model_format changed_layout_parameters, compat test and its generator, plan overview and phase 9, CHANGELOG [Unreleased]. Not reached: result_store, model_format save/load internals, core filter/smoother. No code was run.

**Checked and found sound.** EM bookkeeping: objectives, previous_objectives and next_log_prior are each evaluated under the prior of the M-step between the two E-steps, including the final E-step check; the marginal is accumulated in float64. Merged fixes are complete: exact-zero rule for continuous_initial_conditions_, and the max_iter<2 warning. Missing-bin spans match scipy interpn's interval convention ([t[k-1], t[k+1]), end-interval extrapolation), and _bins_meeting_spans handles the final closed edge. selected_intervals bin selection is correct. Default transition rows sum to 1 and match their dwell-time comments. Restore-on-error holds: EM edits in place only arrays the internal fit rebuilt. Dense and checkpointed results are labelled alike.

**Additional one-line items.**

- n_chunks <= 0 passes _validate_estimation_arguments and _validate_em_options (_em.py:400, 209); estimate_parameters then runs the internal fit and fails in the E-step with NumPy's 'number sections must be larger than 0'. (Spot-checked above: confirmed.)
- A detector given only initialize_environments + fit_encoding_model gets 'Saved model has a legacy or unknown time contract; refit before decoding' from _validate_time_contract (_input_validation.py:2691-2700), although it was never saved; the trigger is the missing transition_time_bin_width_.
- SortedSpikesDetector.estimate_parameters docstring (base.py:4781-4784) still says the 1e-4 transition-change rule applies only with prior_weight > 0 or REML; _em_record_iteration (_em.py:1610-1613) applies it whenever transitions are estimated, as the CHANGELOG and the clusterless docstring say. The _em_update_discrete_transitions docstring (_em.py:1464-1466) has the same stale wording. (Spot-checked above: confirmed by reading.)
- plot_discrete_state_transition ignores ax, cmap and convert_to_seconds for covariate-dependent transitions and opens one new figure per covariate (_plotting.py:168-187).
- Unverified: save_results of a max_iter=0 EM result writes a zero-length em_previous_objectives attribute; no test round-trips an empty array attribute through netCDF4, h5netcdf or netCDF3. Settle by saving and loading such a result under each backend. (Spot-checked above: works with netCDF4 and netCDF3; h5netcdf not installed.)

### Engineering reviewer

**Coverage.** Read in full: all eight unit files (_em, _input_validation, _checkpointed, _defaults, _persistence, _plotting, _results, _state_space). Followed calls into base.py (_predict, _predict_spikes, _estimate_spike_parameters, _decode_likelihood_callback, _log_likelihood_rows), core.py chunked filter/smoother body, the checkpointed_inference driver loop, transition_operators (restricted, fused, entries, LazyDenseTransition), _transition_estimation log prior, and the installed JAX 0.9.0 slice dispatch. Tests read: test_em_monotonicity, test_encoding_update_local_observations, test_masked_posterior, both plot tests, and parts of test_checkpointed_em, test_initial_conditions, test_detector_time_edges, test_checkpointed_prediction/diagnostics, test_em_predict_consistency. Test names only: test_input_checks, test_result_schema. Not reached: stored-artifact and model_format tests, result_store internals.

**Checked and found sound.** EM objective bookkeeping (objectives, previous objectives, next log prior) matches the docstring and the tests that reproduce every check. The exact-zero initial-condition rule and the max_iter=1/0 warning text (audit phase 9 B and C) are merged and tested. Encoding weights are interpolated and zeroed outside the edges, tested against an independent np.interp. Dense EM drops its cached likelihood after a refit. The auto dense/structured thresholds match their docstrings; the dense fallback does not refit the encoding model twice. _bins_meeting_spans index bounds and selected-interval candidate ranges are correct. Eager JAX slicing does not recompile per block. save_results/load_results stay lazy and atomic. No plan or phase references; no function without a src caller except plot_initial_conditions.

**Additional one-line items.**

- docs: convert_results_to_xarray (_results.py:210-226) and _PosteriorOutputs (_checkpointed.py:101-107) give spatial arrays as (n_time, n_state_bins), but they must be interior-only; requested_results says "posteriors are host arrays" although log_likelihood may be a device array.
- docs: _EMEStep.first_smoothed is documented as None "when the checkpointed driver did not return it" (_em.py:647-649); the driver always returns it and the M-step uses it unconditionally (1547-1549).
- maintainability/tests: the covariate branch of plot_discrete_state_transition (_plotting.py:145-187) ignores `ax`, opens one figure per covariate, and re-implements _transitions_on_design with centered_softmax_forward (its only src caller); its tests only check that it does not raise.
- maintainability: the encoding_fit_arguments guard in _em_settings (_em.py:1108-1120) is reachable only by direct _run_em calls from tests; _validate_estimation_arguments runs twice per estimate_parameters call (base.py:2297 and _em.py:1101).
- performance (small): _checkpointed_e_step rebuilds the restricted and fused operator every E-step (_checkpointed.py:189-196), re-deriving dense Gaussian blocks up to 16 MiB on the host, although only discrete_weights change.
- performance: plot_continuous_state_transition calls pcolormesh on full n_state_bins^2 matrices (_plotting.py:211, 237), which is 1e7 or more quads on 2-D grids; imshow or a rasterized mesh would scale.
- performance: dense result assembly keeps every interior array (device and host) alive while padding each one (base.py:2243-2252, _em.py:1871-1880); padding and releasing one at a time would lower the peak for return_outputs="all".
- performance: the dense constructor allocates (n_state_bins)^2 float64 including non-interior bins (_state_space.py:502), about 3.2 GB for two 1e4-bin spatial states, while decoding reads only the interior block in float32; this is the default for fit().
- tests: the comment at tests/models/test_checkpointed_em.py:67-68 says structured EM "must drop its cached likelihood after each refit", but structured EM keeps no likelihood between E-steps.
