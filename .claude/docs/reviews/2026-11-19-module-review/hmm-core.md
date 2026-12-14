# HMM core: filter, smoother, Viterbi, checkpointed inference, initial conditions: verified review findings (main at 23369aa3, 2026-11-19)

All thirteen findings hold. None was refuted and none is left unverified. Two are medium, eleven are low. One (E1) is already recorded as open issue 233.

The five behaviour findings were reproduced with scripts in [repro/hmm-core/](repro/hmm-core/), run with `uv run python <script>` from the repository root against `src/non_local_detector` (JAX on CPU, float32). The eight engineering findings were checked by reading code; where they concern cost, the mechanism is confirmed and the size of the effect is not measured.

The numerical audit's Viterbi fix was re-run as a side check: `.claude/docs/plans/numerical-audit-fixes/repro/core/viterbi_float32_drift.py 200000` now gives 0 of 200,000 bins differing between the float32 and float64 paths and a score deficit of 0.0 nats (12.8% and 101 nats before the fix).

## Summary

| Id | Aspect | Verdict | Severity | Location | Statement |
| --- | --- | --- | --- | --- | --- |
| hmm-core.E1 | performance | confirmed (known: issue 233) | medium | [src/non_local_detector/core.py:3055](../../../../src/non_local_detector/core.py#L3055) | A dense `predict` keeps the (n_time, n_state_bins) predictive posterior on the device through the backward pass although nothing reads it. |
| hmm-core.B1 | contracts | confirmed | medium | [src/non_local_detector/core.py:552](../../../../src/non_local_detector/core.py#L552) | `filter` and `filter_covariate_dependent` raise a JAX concretization error when the transition or initial distribution is traced and the likelihood is not. |
| hmm-core.B4 | contracts | confirmed | low | [src/non_local_detector/checkpointed_inference.py:849](../../../../src/non_local_detector/checkpointed_inference.py#L849) | A failed `row_slice_aware` check leaves the result writer's hidden staging directory beside `result_path`. |
| hmm-core.B2 | contracts | confirmed | low | [src/non_local_detector/core.py:484](../../../../src/non_local_detector/core.py#L484) | The NaN / `+inf` likelihood `DataError` gives a count of time bins and no indices. |
| hmm-core.B3 | contracts | confirmed | low | [src/non_local_detector/core.py:2917](../../../../src/non_local_detector/core.py#L2917) | The chunked drivers donate, and so delete, a caller's JAX `initial_distribution` and an uncached callback's returned array. |
| hmm-core.B5 | correctness | confirmed | low | [src/non_local_detector/core.py:129](../../../../src/non_local_detector/core.py#L129) | The filtered row at an all `-inf` bin sums below 1 when the transition loses mass. |
| hmm-core.E3 | docs | confirmed | low | [src/non_local_detector/core.py:3895](../../../../src/non_local_detector/core.py#L3895) | No docstring says that row t of `discrete_transition_matrix` governs the move from bin t to bin t+1. |
| hmm-core.E2 | maintainability | confirmed | low | [src/non_local_detector/core.py:3599](../../../../src/non_local_detector/core.py#L3599) | Four of the six single-shot passes are called only by tests; the other two also by one benchmark and one notebook. |
| hmm-core.E6 | performance | confirmed (effect unmeasured) | low | [src/non_local_detector/core.py:792](../../../../src/non_local_detector/core.py#L792) | Each dense covariate product is an (n_states, N) by (N, N) matrix product, n_states times the multiply-adds of the stationary one. |
| hmm-core.E7 | performance | confirmed (effect unmeasured) | low | [src/non_local_detector/core.py:1277](../../../../src/non_local_detector/core.py#L1277) | Every smoother program contains both the plain and the scaled scan under `lax.cond`; memory and compile cost were not measured when it was added. |
| hmm-core.E5 | maintainability | confirmed | low | [src/non_local_detector/checkpointed_inference.py:977](../../../../src/non_local_detector/checkpointed_inference.py#L977) | Chunk boundary state is written to `.npz` files and read back in the same call, which cannot resume. |
| hmm-core.E4 | maintainability | confirmed | low | [src/non_local_detector/checkpointed_inference.py:319](../../../../src/non_local_detector/checkpointed_inference.py#L319) | The checkpointed forward pass runs as a side effect of a generator consumed by a hand-written IEEE sum. |
| hmm-core.E8 | tests | confirmed | low | [tests/core/test_hmm_algorithms.py:117](../../../../tests/core/test_hmm_algorithms.py#L117) | About eleven older test functions (about nineteen cases) assert only shape, finiteness or row sums. |

## Confirmed findings

### hmm-core.E1: dense predict holds the predictive posterior on the device for nothing (medium, already known)

**What is wrong.** `_chunked_filter_smoother` appends every chunk's predicted rows ([core.py:3028-3029](../../../../src/non_local_detector/core.py#L3028)), concatenates them before the backward loop (3055-3057) and returns them. `keep_predictive_posterior` exists, but `chunked_filter_smoother` never passes it (3251-3266) and the covariate driver passes `not transition_responses` (4051). The public dense `predict` calls `_predict` without telling the driver which outputs were requested ([models/base.py:2229-2240](../../../../src/non_local_detector/models/base.py#L2229)), and copies `predictive_posterior` to the host only when it was requested ([models/_checkpointed.py:158-162](../../../../src/non_local_detector/models/_checkpointed.py#L158)). So one (n_time, n_state_bins) device array is held from the forward pass until `predict` returns, and read only for its state marginals, which were already taken per chunk (3030-3032).

**Evidence (code reading, nothing measured).** Arrays the driver holds during the backward pass with `n_chunks=1`:

- default `predict` (`cache_likelihood=False`, [base.py:3564](../../../../src/non_local_detector/models/base.py#L3564)): causal, predictive, and the gathered copy of causal that is donated to the smoother and becomes the smoothed rows. Three arrays where two would do.
- with cached likelihoods (`estimate_parameters`, or `predict(cache_likelihood=True)`): the cached likelihood as well. Four where three would do.

The reviewer's "about 20 GB against about 12 GB" at 1e6 by 1,000 counts a second likelihood copy as live during the smoother. That copy (`log_likelihoods_jax[time_inds]`, line 2969) is real but is donated to the filter, so by this reading it is not held through the backward pass; the saving is one array (4 GB at that size), not two. With `n_chunks > 1` the chunk lists and both concatenations coexist briefly (deleted at 3060), so the predictive rows count twice at that point.

One caller does need the array: stationary EM with `transition_statistics == "counts"` passes it to `estimate_discrete_transition_counts_from_factorized_posteriors` ([models/_em.py:1353-1360](../../../../src/non_local_detector/models/_em.py#L1353)). A fix must keep it there.

**Already known.** Open issue 233 (opened 2026-11-19, written against 2d730c3a) describes this and proposes a `return_outputs`-style argument for the driver. Its host-copy half is already fixed on main by `host_outputs=False`; the device concatenation it mentions is what remains.

**Reach.** Every dense `predict` and the final E-step of `estimate_parameters`. The path runs once per call, not per time bin.

**Tests.** `tests/transitions/test_discrete_transitions_estimation.py:975` asserts `predictive_posterior is None` only with `transition_responses=True`. No test measures the dense driver's device memory (searched tests for `live_arrays`, `memory_analysis`, `keep_predictive`).

**Direction.** Let `_predict` tell the driver whether the predictive posterior is wanted (requested output, or stationary EM counts) and pass `keep_predictive_posterior` accordingly. To measure at small size: call `core.chunked_filter_smoother(host_outputs=False, n_chunks=1)` at 50,000 by 400, wrap `core._smoother_internal` to count the (50000, 400) arrays in `jax.live_arrays()` at entry, and repeat through `core._chunked_filter_smoother(keep_predictive_posterior=False)`.

### hmm-core.B1: public filter raises when only the transition or initial distribution is traced (medium)

**What is wrong.** `filter` skips its input checks when any argument is traced ([core.py:1649](../../../../src/non_local_detector/core.py#L1649)), but `_report_degenerate_timesteps` returns early only when `log_likelihoods` is a tracer (547) and then calls `float(marginal_log_likelihood)` (552). With a concrete likelihood and a traced transition or initial distribution the marginal is a tracer. The docstring (1628-1631) and the CHANGELOG entry for these passes say they compose with `jit`, `vmap` and `grad`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.B1.py`:

| Call | Result |
| --- | --- |
| `jax.grad` of the evidence with respect to the transition, `core.filter` | `ConcretizationTypeError`, raised at core.py:552 |
| the same through `core._filter_jit` | `[[1.0, 0.1353], [0, 0]]` |
| float64 central finite differences of the brute-force evidence | `[[1.0, 0.1353], [0, 0]]` |
| `jax.vmap` over initial distributions, `core.filter` | `ConcretizationTypeError` |
| `jax.jit` over the transition with the likelihood closed over | `ConcretizationTypeError` |
| `jax.grad` with respect to the discrete transitions, `core.filter_covariate_dependent` | `ConcretizationTypeError` |
| `jax.jit(filter)` with every argument traced | works |
| `core.viterbi` and `core.smoother` under `vmap` over the transition | work (Viterbi tests every argument with `_is_traced`; the smoother has no host diagnostic) |

**Reach.** Direct calls to `core.filter` and `core.filter_covariate_dependent` only. No detector differentiates or maps the filter, and `core` is listed in `docs/internal_modules.txt`. The severity is medium because composing under transformations is what these two functions are documented for, and a gradient with respect to the transition is the obvious use; it would be low on reach alone. If E2 leads to removing the single-shot passes, this goes with them.

**Tests.** `TestFilterJitComposable` (tests/core/test_hmm_algorithms.py:727-760) and `test_public_passes_skip_checks_under_jit` (tests/core/test_driver_input_validation.py:723) jit the whole function, so the likelihood is a tracer and the early return is taken. The transition-gradient test calls `_filter_jit` with a comment that the public filter needs a concrete evidence value (tests/core/test_conditioning_reference.py:584-588). Nothing calls `filter` with a concrete likelihood and a traced transition. Not in the CHANGELOG, the audit plan, or an open issue.

**Direction.** Skip the diagnostic when the marginal (or any argument) is traced, as `viterbi` already does, and add the grad and vmap cases of the script as tests.

### hmm-core.B4: failed callback check leaves the result writer's staging directory (low)

**What is wrong.** `IncrementalResultWriter` is constructed at [checkpointed_inference.py:839-847](../../../../src/non_local_detector/checkpointed_inference.py#L839); its `__init__` makes a hidden `.<name>-XXXX` directory beside `result_path` and saves every coordinate there (result_store.py:59-103). `_require_row_slice_aware` runs at 849-854. The `try` whose `finally` calls `writer.abort()` starts at 941.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.B4.py`:

- `checkpointed_forward_backward` with an unmarked callback, `chunk_size=2`, 5 rows, `result_path=tmp/out`: `ValidationError`, and `tmp` then holds a `.out-XXXXXXXX` directory with 7 `coordinate-*.npy` files. Three attempts leave three directories. `out` itself does not exist.
- Control: a marked callback that raises inside the forward pass leaves the parent empty.
- Detector path: `SortedSpikesDecoder` with a replaced, unmarked `compute_log_likelihood`, `predict(inference_mode="checkpointed", result_path=..., chunk_size=50)` on 200 bins raises the `ValidationError` and leaves one `.result-XXXXXXXX` directory, 8 files, 9,552 bytes. That is about 43 bytes per decode bin, so about 43 MB at one million bins, per failed attempt.

**Reach.** Public `predict` and `estimate_parameters` in checkpointed mode, but only for a detector whose likelihood was replaced and not marked `row_slice_aware`. The built-in likelihoods are marked.

**Tests.** tests/core/test_checkpointed_inference.py and tests/core/test_result_store.py cover abort for failures inside the passes. None inspects the parent directory after the unmarked-callback error.

**Direction.** Run the callback check before constructing the writer, or start the `try` before it.

### hmm-core.B2: NaN likelihood error has a count and no indices (low)

**What is wrong.** `_accumulate_chunk_degeneracy` returns global indices for all `-inf` rows and `int(nan_mask.sum())` for NaN rows ([core.py:340-341](../../../../src/non_local_detector/core.py#L340)); the checkpointed driver likewise keeps a count (checkpointed_inference.py:987). The `DataError` (core.py:479-491) reports "k/n time step(s)" and nothing else, and the pass returns nothing.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.B2.py`:

- `chunked_filter_smoother` with NaN in rows 7 and 11 of 20: "HMM filtering encountered 2/20 time step(s) with NaN or +inf log-likelihoods". Neither index appears in the text, and the exception has no data attribute.
- `checkpointed_forward_backward` (`chunk_size=5`): the same message.
- `SortedSpikesDecoder.predict` with a replaced likelihood that is NaN in bins 7 and 11 of 200: "2/200 time step(s)", no index.
- For comparison, an all `-inf` row 3 in the same driver is located: `result.degenerate_indices == [3]`.

**Reach.** Public `predict` and `estimate_parameters`, whenever a likelihood row has a NaN or `+inf`. That is a likelihood bug, which is when the location is most wanted.

**Already known?** Not as a defect. The CHANGELOG records the change that removed `nan_indices` and `nan_row_mask_hex` from checkpointed results when NaN became an error, so the loss of location was a side effect of a deliberate change.

**Tests.** tests/core/test_hmm_algorithms.py:951 and tests/core/test_checkpointed_inference.py:287 match the count wording only.

**Direction.** Keep the NaN mask's indices as the all `-inf` ones are kept, and put the first few time bins (and state bin, if cheap) in the message.

### hmm-core.B3: chunked drivers delete a caller's JAX arrays through donation (low)

**What is wrong.** `jnp.asarray(initial_distribution, dtype=dtype)` ([core.py:2917](../../../../src/non_local_detector/core.py#L2917)) returns the caller's own object when it is already a JAX array of the working dtype, and chunk 0 donates it (3014-3020; donation at 1571-1573 and 3593-3596). Without cached likelihoods, the array the callback returned is donated the same way (2985-2987, 3018).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.B3.py`:

| Case | After the call |
| --- | --- |
| stationary driver, JAX float32 `initial_distribution` | `is_deleted()` is True; `init.sum()` raises "Array has been deleted with shape=float32[3]" |
| covariate driver, same | deleted |
| second call with the same JAX `initial_distribution` | `RuntimeError` "Array has been deleted" from inside the driver |
| NumPy `initial_distribution` | intact |
| callback returns an array it keeps, `cache_log_likelihoods=False` | the kept array is deleted |
| same callback, `cache_log_likelihoods=True` (the driver's default) | intact; the returned `log_likelihoods` is the callback's object |
| `log_likelihoods=` or `transition_matrix` given as JAX arrays | intact |

**Reach.** Direct calls with JAX arrays. The detectors pass `self.initial_conditions_[is_track_interior]` (a new NumPy array) and a callback that builds a fresh array per call (models/base.py:1823-1830, 2557). A replaced `compute_log_likelihood` that returns an array it keeps would be affected with `cache_likelihood=False`, which is `predict`'s default.

**Tests.** tests/core/test_buffer_donation.py calls the internal jitted functions with fresh arrays and checks for donation warnings only.

**Direction.** Copy the initial distribution on entry (it is one row), and either copy or do not donate a callback result the driver did not create. The comments at 3005-3010 and 3066-3068 should be corrected at the same time (see the additional items).

### hmm-core.B5: filtered row at an impossible bin sums below 1 under a mass-losing transition (low)

**What is wrong.** At a zero normalizer `_condition_on_primal` returns the predicted vector as it is ([core.py:129](../../../../src/non_local_detector/core.py#L129)), and predictions are never renormalized (1165). A transition row that sums below 1 is accepted (`_check_transition_rows`, 2015-2045), so the fallback row sums to the mass the prediction kept.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.B5.py`:

- `core.filter([.5, .5], [[.5, .5], [0, 0]], [[0, 0], [-inf, -inf]])`: causal rows `[[0.5, 0.5], [0.25, 0.25]]`, row sums 1.0 and 0.5.
- `chunked_filter_smoother` on the same inputs: `causal_state_probabilities[1]` sums to 0.5, `acausal_state_probabilities[1]` to 1.0.
- Three rows (finite, all `-inf`, finite), three bins, one zero transition row: causal row sums 1.0, 0.5568, 1.0. A float64 NumPy recursion with the same fallback gives 0.556765 (package against it: 3.0e-8). The same recursion with the fallback row normalized gives identical rows 0 and 2 (difference 1.4e-17) and smoothed rows matching the package's to 6.7e-8. So only the fallback row is affected, by the factor of mass kept. The evidence is `-inf` either way.
- Controls: a row-stochastic transition gives 1.0 at the fallback row; the lossy transition with the bin marked missing instead of `-inf` gives 1.0.

**Reach.** Shown through direct calls only. Through a detector it needs both an all `-inf` likelihood bin and posterior mass on a bin with an all-zero transition row (an `EmpiricalMovement` bin never visited). I did not construct that through a detector.

**Tests.** `test_public_filter_chains_through_a_lossy_prediction` (tests/core/test_driver_input_validation.py:625) uses finite likelihoods; the degenerate-row tests in tests/core/test_hmm_algorithms.py use row-stochastic transitions. No test combines the two.

**Direction.** Normalize the prediction at the fallback (the smoother already cancels its scale), or document that the fallback row carries the prediction's mass.

### hmm-core.E3: no docstring states which step a row of `discrete_transition_matrix` governs (low)

**What is wrong.** `_filter_scan` conditions row t and then calls `operator.forward(filtered, weight)` with the same row's weight to predict row t+1 ([core.py:1152-1165](../../../../src/non_local_detector/core.py#L1152)). `_viterbi_scan` passes `log_weights[:-1]` (1461). The smoother zeroes the terminal row's term (1254-1256, 1262). So row t governs the move from bin t to bin t+1, and the last row affects no posterior and no path (only the filter's `predicted_probs_next`).

**Evidence (docstrings compared with the code).** The parameter is described as "at each time bin" or "time-varying" with its shape and row sums at core.py:3615-3617, 3784-3786, 3895-3897, 4133-4135, 4224-4226 and checkpointed_inference.py:514-517. A search of `core.py`, `checkpointed_inference.py`, `discrete_state_transitions.py`, `models/base.py`, `models/_em.py` and `docs/*.md` for the convention found it nowhere. It is written only in a test helper (tests/core/test_conditioning_reference.py:116-119). The stationary `filter` docstring writes `P(z_t | z_{t-1})`, the textbook form a reader would carry over.

The detectors' `predict` docstring has the same gap: `discrete_transition_covariate_data` is "one row per decode bin, each the covariate's value at the bin center" (models/base.py:3605-3610), without saying that bin t's covariates set the transition out of bin t.

**Reach.** A direct caller who builds `D[t]` as the transition into bin t gets a decode shifted by one bin with no error. Through the detectors the alignment is the package's own, so the gap is one of interpretation: an abrupt covariate takes effect one bin later than a reader of the textbook form expects.

**Tests.** `test_time_varying_transition_changes_the_optimal_path` and `test_covariate_dependent_filter_and_smoother` pin the behaviour.

**Direction.** One sentence in each of the six docstrings and in `predict`'s covariate parameter.

### hmm-core.E2: the single-shot passes have no production caller (low)

**What is wrong.** `filter_covariate_dependent`, `smoother_covariate_dependent`, `viterbi` and `viterbi_covariate_dependent` are called only by tests. `filter` and `smoother` are also imported by `benchmarks/benchmark_checkpointed_inference.py:30` and `notebooks/01_models_and_validation/chunked_filtering_test.ipynb`.

**Evidence (searches).** In `src`, the only imports from `core` are in `models/base.py:45-51` (the two chunked drivers, the two `most_likely_sequence` drivers, `row_slice_aware`), `checkpointed_inference.py:29-44` (`_filter_scan`, `_smoother_scan` and helpers), `models/_em.py` (`check_converged`), `discrete_state_transitions.py` (`_log2_max_ratio`) and `transition_operators.py` (`TransitionOperator`). No `core.<name>` attribute access or `getattr` lookup of these names exists in `src`. `core.__all__` is `["row_slice_aware"]` and `core` is in `docs/internal_modules.txt`. `scripts` and `research` have no caller. The local Spyglass checkouts (`../spyglass/src`, `../Spyglass/src`) import nothing from `non_local_detector.core`. Their private support is used nowhere else: `_filter_jit` (one benchmark, two tests), `_smoother_jit`, `_filter_covariate_dependent_jit`, `_smoother_covariate_dependent_jit`, `_check_smoother_rows`, `_report_degenerate_timesteps` and the `initial_mass_loss` argument have no caller outside these wrappers. The six wrappers with `_check_smoother_rows` and `_report_degenerate_timesteps` are about 616 lines, mostly docstrings.

**Caveat.** These passes are not forgotten code: the CHANGELOG under [Unreleased] has three recent entries that add input checks and diagnostics to them as "the jit-composable passes", and `docs/performance_prediction.md:104` names `filter` and `filter_covariate_dependent`. The checkpointed tests use them as the dense reference (tests/core/test_checkpointed_inference.py:38-48). Under the rule that code used only by tests is dead, four of the six qualify; whether to keep them as a supported low-level surface is the maintainer's call. B1 is a defect in that surface.

**Direction.** Either remove the four (and move the tests' dense reference to `_filter_jit` and the chunked drivers) or state in `core`'s module docstring that they are a supported surface.

### hmm-core.E6: dense covariate products do n_states times the multiply-adds (low, effect unmeasured)

**What is wrong.** `_covariate_forward_product` computes `matmul(one_hot * probs, C)` ([core.py:792-797](../../../../src/non_local_detector/core.py#L792)): an (n_states, N) by (N, N) dense product whose left rows have disjoint support, so n_states times N squared multiply-adds where N squared are nonzero. `_covariate_backward_product` is the mirror (829-834). XLA does not exploit the zeros. The stationary operator does one N-squared product (966-973).

**How hot.** Per time bin: one product in the filter step, two in the smoother step (`forward` at 1242 and `backward` at 1253), and with pair statistics `backward_and_pairs` forms the forward product again (1087-1091, unless XLA merges it with the one at 1242). It runs in every dense covariate decode and every dense covariate E-step.

**Not confirmed.** That this costs up to n_states times the stationary pass. Reading C dominates at large N, and the reviewer marked the factor a hypothesis. The structured representation already applies per-block products (`transition_operators.py:775`), so large problems that use it are not affected. Splitting the dense C by state needs static per-state shapes, which the current traced `state_ind` does not give.

**Tests.** tests/core/test_covariate_products.py checks values against the joint transition; nothing times the products.

**Direction and measurement.** On CPU after a warm-up call, time `core._filter_covariate_dependent_jit` against `core._filter_jit` at 20,000 rows, N of 128, 512 and 2,048, four equal states and constant discrete rows. A ratio near 4 at small N that falls toward 1 at large N would confirm the hypothesis and show where it matters.

### hmm-core.E7: the smoother's overflow rerun is compiled into every smoother program (low, effect unmeasured)

**What is wrong.** `_smoother_scan` runs `scan(scaled=False)` and returns `lax.cond(isfinite(smoothed_rows).all(), lambda: result, lambda: scan(scaled=True))` ([core.py:1273-1281](../../../../src/non_local_detector/core.py#L1273)). Both scans, each unrolled 8 steps (`_HMM_SCAN_UNROLL`, 659), are traced and compiled for every smoother program: dense, covariate, checkpointed (`_backward_chunk`, checkpointed_inference.py:237), and each chunk shape. Under `vmap` the predicate is batched, so both scans run. Viterbi makes the equivalent decision on the host with a second jit specialisation (`_viterbi_decode`, 3342-3346).

**Evidence.** Commit 11ab3981 and its CHANGELOG entry report time only ("take the same time"; scaling every step cost a third more per step on an A100). Neither reports compile time or `memory_analysis`. Whether the branch that returns the first scan's result needs a second (n_rows, n_state_bins) buffer is not established by reading.

**Reach.** Every smoothing pass. The extra work at run time happens only when a pass is not finite.

**Tests.** tests/core/test_hmm_algorithms.py:298-336 check the rerun's values. Nothing sees memory or compile time.

**Direction and measurement.** Compile `jax.jit(core._smoother_impl).lower(T, F).compile()` at 20,000 by 500 and compare `memory_analysis().temp_size_in_bytes` plus output size, and compile wall time, with a local copy of the scan that omits the `cond`; repeat on a GPU. Growth near 40 MB (rows times bins times 4 bytes) would confirm an extra buffer. If it does, a host-level rerun like Viterbi's avoids it at the cost of one host sync per pass.

### hmm-core.E5: boundary state goes to disk and back within one call (low)

**What is wrong.** Each chunk's predicted row, evidence scalar and checksum are saved with `np.savez` and stat-ed ([checkpointed_inference.py:976-983](../../../../src/non_local_detector/checkpointed_inference.py#L976)) inside a `TemporaryDirectory` (942-945), and loaded in the replay of the same call (1055-1060). Nothing else reads the files (searched `src` for `.npz` and `checkpoints-`). The docstring says the pass "is not resumable after a crash" (line 456). The parent defaults to `result_path`'s parent (830-836). Meanwhile the replay cache keeps whole chunks of filtered rows in host dicts (955-956).

**Size.** Boundary state is n_chunks times n_bins times 4 bytes: at 16,930 state bins and a chunk of about 4,000 rows, 17 MB per million rows. Only a very small `chunk_size` makes it large (at `chunk_size=1` it equals the full spatial posterior).

**Tests.** tests/core/test_checkpointed_inference.py:108, 300, 394 and 1221 assert no `checkpoints-*` directory remains, and `test_checkpoint_directory_failure_leaves_no_output_staging` (663) tests the disk mechanism. No test depends on the files except through cleanup.

**Caveat.** `checkpoint_dir` is a public argument of `predict` (models/base.py:3570, 4577), so removing the mechanism changes a public signature or leaves an unused argument.

**Direction.** A host dict keyed by chunk start would replace the directory, the per-chunk save, stat and load, and the `checkpoint_bytes` diagnostic.

### hmm-core.E4: checkpointed evidence is summed through a generator with side effects (low)

**What is wrong.** `forward_increment_sums` ([checkpointed_inference.py:994-1035](../../../../src/non_local_detector/checkpointed_inference.py#L994)) updates `predicted` and `evidence` through `nonlocal` and yields each chunk's float64 sum; the caller either hands it to `_sum_evidence` or drains it in an empty loop (1037-1042). `_sum_evidence` (319-342) builds a list of every value first (325), then applies `math.fsum` to the finite ones, with flags for infinities and NaN and an `OverflowError` fallback. The dense driver adds the same per-chunk float64 sums with `+=` (core.py:3037-3039). The two drivers therefore sum chunk evidence by different rules, and nothing is streamed despite the test name `test_million_row_streaming_accumulator`.

**Evidence.** Five tests exercise the machinery itself: `test_ieee_nonfinite_sum`, `test_million_row_streaming_accumulator`, `test_stable_fsum_overflow_exhausts_input_and_preserves_ieee_total`, `test_sum_evidence_propagates_chunk_source_errors` and `test_likelihood_overflow_error_aborts_stable_checkpointed_pass` (tests/core/test_checkpointed_inference.py:1035-1125). The result is checked for both drivers in tests/core/test_evidence_accumulation.py.

**Not a wrong result.** Sequential float64 addition of per-chunk sums would also be exact in `test_long_recording_full_driver`: each partial sum is a multiple (up to 400,000) of one 24-bit float32 value and fits in 53 bits.

**Direction.** A plain loop that collects chunk sums and adds them as the dense driver does.

### hmm-core.E8: older core tests that assert only shape, finiteness or row sums (low)

**What is wrong.** With zero or constant log likelihoods the posterior equals the prediction, so these pass for wrong implementations:

| Test (tests/core/test_hmm_algorithms.py) | Asserts | A wrong implementation that passes |
| --- | --- | --- |
| `test_filter_scales_to_many_states` (117-134), `test_filter_with_all_zero_likelihood_handles_gracefully` (161-174), `test_filter_single_timestep` (176-188) | shape, `isfinite`, row sums | a filter that skips the Bayes update |
| `test_smoother_scales_to_many_states` (238-256) | shape, `isfinite`, row sums | a smoother that returns the filtered rows |
| `test_viterbi_returns_correct_shape` (365-377), `test_viterbi_scales_to_many_states` (466-482) | shape, index range | a Viterbi that returns zeros |

`tests/core/test_core_utilities.py:56-65, 194-203, 332-342 and 449-459` check only the output shape of `_normalize`, `_safe_log`, `_divide_safe` and `_condition_on`.

Two also mislead. `test_filter_with_all_zero_likelihood_handles_gracefully` feeds a constant log likelihood of -1000, not a zero likelihood. `test_filter_initial_conditions_matter` (101-115) unpacks `_, filtered1 = filter(...)`, which binds the `(filtered, predicted)` tuple, so `filtered1[0]` is the whole filtered array and not row 0 as its comment says.

**Covered elsewhere.** `TestMultiStepEnumerationReference` and `TestViterbiEnumerationReference` (tests/core/test_conditioning_reference.py:711-1094) compare the same functions with path enumeration, so the suite does catch those wrong implementations. These tests add run time and reading, not protection. The count is about eleven functions, about nineteen cases with parametrization.

**Direction.** Delete them or fold the shape assertions into the reference tests; fix the unpacking and the name of the two misleading ones if they stay.

## Refuted and unverified

None refuted. None unverified.

Parts of confirmed findings that did not hold or were not established:

- E1: the second likelihood copy is not an extra array held through the backward pass (it is donated to the filter); the saving is one (n_time, n_state_bins) array, not two.
- E6: the "up to n_states times" cost and E7: the extra-buffer hypothesis are unmeasured. Each section says how to measure at small size.
- B5: not shown through a detector.

## Additional one-line items, spot-checked

`uv run python .claude/docs/reviews/2026-11-19-module-review/repro/hmm-core/hmm-core.additional-items.py`:

- `n_chunks=0` and `n_chunks=-1` in `chunked_filter_smoother` raise NumPy's `ValueError: number sections must be larger than 0.`; no check of `n_chunks >= 1` was found in `src/non_local_detector/models`. Confirmed at the driver; `predict(n_chunks=0)` not run.
- `row_slice_aware` on a bound method raises `AttributeError: 'method' object has no attribute 'accepts_row_slice' and no __dict__ for setting new attributes`. Confirmed.
- With three discrete states in `discrete_transition_matrix` and `state_ind = [0, 0, 1]`, the covariate driver returns state probabilities of shape (5, 2) without error. Confirmed for direct calls; no detector builds a discrete state without bins.

Confirmed by reading while checking the findings: the `filter_covariate_dependent` Returns section lists four flat values but the function returns `((marginal, predicted_next), (causal, predicted))` (core.py:3627-3636, 3698); the donation comments at core.py:3005-3010 and 3066-3068 contradict 1778-1783 (`initial` is not donated, and there is no small-array threshold); the module docstring says the passes run "in log-space" though filter and smoother work on normalized probabilities (core.py:1-9); `tests/properties` holds only `__pycache__`; the float32 running total of `filter` is documented in `docs/performance_prediction.md:102-105` though not in its docstring. The remaining items below were not checked.

## Reviewers' record

### Behaviour reviewer

**Coverage.** Read in full: src/non_local_detector/core.py (all 4403 lines), checkpointed_inference.py (1202), initial_conditions.py, observation_models.py. Read the audit overview and phase-1 Viterbi plan, CHANGELOG [Unreleased] entries for core, and git log for the unit. Followed calls into models/base.py (_predict, Viterbi engine, _log_likelihood_rows), models/_em.py (E-step, convergence), models/_checkpointed.py, models/_state_space.py (initial conditions, state layout), result_store.py (writer lifecycle), v0.6.9 versions of the small files. Tests only grepped, not read through. Nothing was executed.

**Checked and found sound.** _condition_on: shifts, tiny floor, masking of unreachable states; no spurious zero normalizer when any reachable state is finite. Custom JVP formula. Filter/smoother weight alignment (D_t governs t to t+1) in dense, chunked, covariate and checkpointed paths; chunk-boundary smoothing; pair statistics (stationary and covariate) sum to one and cannot overflow unseen; scaled smoother rerun (exponent bounds, pair rescaling). Viterbi re-centring, drop/stuck rules, first-row cases, comparator ties, and the docstring's four-dropped-rows example traced by hand. Covariate forward/backward/pair products. Checkpointed short-last-chunk slicing, replay cache branches, checksum order, responses/counts indexing, evidence summation. Input validators. UniformInitialConditions flattening order matches state_layout. ObservationModel pickle compatibility.

**Additional one-line items.**

- core.py:2912 — n_chunks of 0 or negative reaches np.array_split and raises NumPy's 'number sections must be larger than 0' instead of a ValidationError; reachable through predict(n_chunks=0).
- core.py:1821 — row_slice_aware on a bound method raises a bare AttributeError from setattr; the docstring says function or unbound method but the error does not.
- checkpointed_inference.py:696 — is_missing is cast with dtype=bool, so NaN or 2 marks a bin missing; the dense drivers do not cast. Detectors validate the mask first, so direct calls only.
- core.py:2989 vs 3107 — returned log_likelihoods are zeroed at missing rows on the accumulate path but returned as the callback gave them on the cached path; they differ only for a replaced callback that ignores is_missing.
- core.py:1602-1605 — filter's docstring calls its first return the log probability of the observations, but it is the float32 running sum (the _float64_evidence docstring measures 713 nats of drift over a million rows); the chunked drivers return the float64 sum.
- core.py:1953 — dense drivers accept any 1-D time_edges of length two or more (unsorted, non-uniform, NaN) while checkpointed_forward_backward requires validated uniform edges; detectors validate before either.

### Engineering reviewer

**Coverage.** Read in full: core.py (4,403 lines), checkpointed_inference.py (1,202), initial_conditions.py, observation_models.py. Tests read: test_hmm_algorithms.py 1-490 and 1090-1450, test_conditioning_reference.py 100-260 and 705-1119, test_checkpointed_inference.py 1-365 and 880-1120, test_buffer_donation.py, test_evidence_accumulation.py, parts of test_core_utilities.py; test names only for the other tests/core files, test_initial_conditions.py and test_observation_models.py. Skimmed callers in models/base.py, models/_em.py, models/_checkpointed.py and discrete_state_transitions.py. Not reached: structured operators, result_store.py, tests/models. tests/properties no longer exists (deleted in c24964bb). Nothing was run.

**Checked and found sound.** Jit entry points are module-level and chunk closures pass device arrays as arguments, so chunks and EM iterations reuse compiled programs; static arguments are hashable and stable. No per-row host syncs: one mask transfer per chunk, evidence summed after the loop. Covariate paths never build an (N, N) joint transition per step. The phase-1 Viterbi fix is present in the one shared scan (re-centred carry, pinned dtype) with float64-comparison tests at 2k, 20k and 200k rows; its tolerance is 1e-3 nats and at most max(1e-4·T, 8) differing bins, not the plan's zero. Path-enumeration references cover filter, smoother, Viterbi, both chunked drivers and transition responses. Every private helper has a caller.

**Additional one-line items.**

- docs: core.py:1-9 says filtering and smoothing run in log-space; they run on normalised probabilities, and only Viterbi and the evidence are log-domain.
- docs: filter_covariate_dependent Returns (core.py:3627-3636) lists four flat values; it returns ((marginal, predicted_next), (causal, predicted)).
- docs: donation comments at core.py:3005-3010 and 3066-3068 are stale: they claim a small-array donation threshold and that `initial` is donated, contradicting 1778-1783 and tests/core/test_buffer_donation.py.
- docs: FilterSmootherResult.log_likelihoods is documented and annotated as np.ndarray (core.py:2779, 2804) but with caching it is whatever the callback returned, a jax.Array for the detectors; _smoother_impl (1682) calls `initial` an initial state distribution.
- performance: _prepare_chunk computes the replay checksum for chunks that will be served from the replay cache, where it is never compared (checkpointed_inference.py:1003-1005, 1068, 1072).
- performance (hypothesis): the two Viterbi scans (core.py:1456, 1499) are not unrolled, unlike filter and smoother, whose unroll gave 1.7x on an A100 at 514 bins.
- maintainability: state marginals have two implementations, core._state_marginals (one-hot matmul) and checkpointed_inference._sum_state_rows (gather and sum), so dense and checkpointed state probabilities round differently.
- maintainability: both chunked drivers discard _validate_hmm_inputs' n_states (core.py:3211, 3976) and recompute it from max(state_ind) with a device round trip (2923); the covariate operator uses D.shape[-1], so the two can disagree for a trailing state with no bins (for the behaviour reviewer).
- maintainability: constant diagnostics checkpoint_cache_entries=1 and global_gradients_supported=False are written into every checkpointed result (checkpointed_inference.py:860, 862).
- tests: emit's non-contiguous branch (checkpointed_inference.py:917) and Boolean-mask selected_rows (292-300) have no test; every selected_rows in tests is contiguous within a chunk.
- tests: test_million_row_streaming_accumulator[1] runs 1.8M Python iterations to test math.fsum, and test_long_recording_full_driver[256] runs 1,563 chunks; neither is marked slow.
- tests: tests/core/test_host_outputs.py:83 and tests/core/test_row_slice_callback.py:315 pin the positional order of an internal driver's results and arguments (see the comment at core.py:3127).
- tests: test_subnormal_prediction_does_not_turn_the_smoother_nan (test_hmm_algorithms.py:338) is skipped on CPU; CPU runs reach the scaled branch only through a scaled `initial` at the last row.
- JAX use, unverified (for the behaviour reviewer): without caching, the driver donates the array the callback returned (core.py:2985-3018), so a custom callback that returns a device array it keeps would find it deleted. (Verified here: see B3.)
- outside this unit: pyproject.toml:222 says JAX on CPU cannot reuse donated buffers, while tests/core/test_buffer_donation.py turns that warning into an error; one of the two is stale.
