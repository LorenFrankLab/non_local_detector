# Detector classes: base detector and the concrete detector/decoder models: verified review findings (main at 23369aa3, 2026-11-19)

All fifteen findings hold. None was refuted and none is left unverified. Six are medium and nine are low. Two pairs overlap: B8 and E4 are the same docstring defect, and E1 is the caller's side of hmm-core.E1. Two are already recorded as open issues: E1 as issue 233, and the visible half of B1 as issue 232.

The seven behaviour findings that concern runtime behaviour were reproduced with scripts in [repro/models-detectors/](repro/models-detectors/), run with `uv run python <script>` from the repository root against `src/non_local_detector` (JAX on CPU, float32). B8 and the seven engineering findings were checked by reading code. Where an engineering finding concerns cost, the mechanism is confirmed and the size of the effect is not measured.

## Summary

| Id | Aspect | Verdict | Severity | Location | Statement |
| --- | --- | --- | --- | --- | --- |
| models-detectors.B1 | correctness | confirmed (predict symptom known: issue 232) | medium | [src/non_local_detector/models/base.py:984](../../../../src/non_local_detector/models/base.py#L984) | With `local_position_std` set, EM's initial-condition update turns the Local kernel's `n_bins` scaling into an `n_bins`-fold gain at the first bin, and a later `predict` that starts elsewhere gives Local zero probability there. |
| models-detectors.B2 | contracts | confirmed | medium | [src/non_local_detector/models/base.py:506](../../../../src/non_local_detector/models/base.py#L506) | A ragged `continuous_transition_types` grid is accepted; the dense fit leaves the missing blocks zero and `predict` returns a result. |
| models-detectors.B3 | contracts | confirmed | medium | [src/non_local_detector/models/base.py:2243](../../../../src/non_local_detector/models/base.py#L2243) | A track-graph environment plus an open field fits and decodes, then fails with a NumPy concatenation error while labelling the results. |
| models-detectors.E1 | performance | confirmed (known: issue 233; effect unmeasured) | medium | [src/non_local_detector/models/base.py:2554](../../../../src/non_local_detector/models/base.py#L2554) | Dense `predict` never tells the driver that the predictive posterior is not wanted, so one (n_time, n_state_bins) device array is held until `predict` returns. |
| models-detectors.E2 | tests | confirmed | medium | [src/non_local_detector/models/base.py:978](../../../../src/non_local_detector/models/base.py#L978) | No test fixes the width of the Local kernel or of the non-local penalty; a wrong constant in either exponent passes every test. |
| models-detectors.E3 | maintainability | confirmed | medium | [src/non_local_detector/models/cont_frag_model.py:54](../../../../src/non_local_detector/models/cont_frag_model.py#L54) | `ContFrag*.get_posterior` recomputes `acausal_state_probabilities` from the full posterior, so it fails on compact results and copies the posterior on dense ones. |
| models-detectors.B5 | contracts | confirmed | low | [src/non_local_detector/models/non_local_model.py:162](../../../../src/non_local_detector/models/non_local_model.py#L162) | A `NonLocal*Detector` pickled before the penalty parameters existed loads without them; `repr`, `get_params`, `clone` and `set_params` raise `AttributeError`. |
| models-detectors.B4 | contracts | confirmed | low | [src/non_local_detector/models/base.py:1350](../../../../src/non_local_detector/models/base.py#L1350) | `fit` and `estimate_parameters` ignore covariates without a word when the transition is stationary; `predict` and `most_likely_sequence` raise for the same argument. |
| models-detectors.B7 | contracts | confirmed | low | [src/non_local_detector/models/base.py:1184](../../../../src/non_local_detector/models/base.py#L1184) | `initialize_environments` does not use the input step: 1-D position and lists raise NumPy errors, and `inf` rows are dropped where `fit` raises. |
| models-detectors.B6 | contracts | confirmed | low | [src/non_local_detector/models/base.py:2911](../../../../src/non_local_detector/models/base.py#L2911) | `fit_encoding_model` before the environments are fitted raises a bare `AttributeError`. |
| models-detectors.B8 | contracts | confirmed | low | [src/non_local_detector/models/base.py:4781](../../../../src/non_local_detector/models/base.py#L4781) | `SortedSpikesDetector.estimate_parameters` documents the old, conditional transition-change rule. |
| models-detectors.E4 | docs | confirmed (duplicate of B8) | low | [src/non_local_detector/models/base.py:4781](../../../../src/non_local_detector/models/base.py#L4781) | The same docstring defect as B8. |
| models-detectors.E6 | performance | confirmed (effect unmeasured) | low | [src/non_local_detector/models/base.py:857](../../../../src/non_local_detector/models/base.py#L857) | Kernel and penalty each build a float64 (n_rows, n_interior) distance array and run about ten full-size device operations on every row request, for a result that depends only on the animal's bin. |
| models-detectors.E5 | maintainability | confirmed | low | [src/non_local_detector/models/base.py:848](../../../../src/non_local_detector/models/base.py#L848) | The NaN-position branches of the kernel and penalty cannot be reached from decoding; three unit tests of the private methods keep them. |
| models-detectors.E7 | docs | confirmed | low | [src/non_local_detector/models/base.py:814](../../../../src/non_local_detector/models/base.py#L814) | Two docstrings describe a Euclidean fallback that does not exist, and `ClusterlessDetector.predict` describes the marginal log likelihood as a float under a singular name. |

## Confirmed findings

### models-detectors.B1: EM's initial conditions and the multi-bin Local kernel (medium; the predict symptom is issue 232)

**What is wrong.** With `local_position_std` set, the Local state spans all interior bins and its likelihood block gets a position kernel scaled to sum to `n_interior_bins` ([base.py:952-962](../../../../src/non_local_detector/models/base.py#L952), [984-988](../../../../src/non_local_detector/models/base.py#L984)). The docstring at 901-906 says why: it cancels the 1/n continuous initial condition. `estimate_parameters` (default `estimate_initial_conditions=True`) then replaces the initial conditions of every state bin with the first bin's smoothed posterior ([_em.py:1547-1563](../../../../src/non_local_detector/models/_em.py#L1547)), which for Local is concentrated on the animal's bin at the start of the fitted recording. The scaling is no longer cancelled. Two consequences:

1. On the fitted recording, from the second E-step on, Local's evidence at the first bin is multiplied by up to `n_bins`. The other states' first-bin posterior, and so their initial probability, shrinks by about that factor every iteration.
2. A later `predict` on a window where the animal starts in another bin multiplies an initial condition peaked at the old bin by a kernel peaked at the new one. Local's probability at the first bin is exactly 0 with the delta kernel and about 1e-17 with a 5 cm Gaussian. The first bin is decided by whatever initial mass the other states have left, and Local takes many bins to recover.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B1.py`. `NonLocalSortedSpikesDetector`, 12 simulated cells, 35 position bins, 6 s fitted at 1500 Hz, 1 s decoded from where the animal is 60 cm from its starting position. Two detectors per setting: one after `fit`, one after `estimate_parameters(max_iter=3)` with only the initial conditions estimated, so they differ in nothing else.

| `local_position_std` | P(Local), decode bin 0: fit / after EM | Bins until P(Local) > 0.5 after EM | Local continuous IC after EM | First-bin Local evidence on the fitted data, after EM / fit |
| --- | --- | --- | --- | --- |
| `None` (one-bin Local, control) | 0.996 / 0.9975 | 0 | 1 bin | 1.00 |
| `0.0` | 0.996 / 0 exactly | 17 | one-hot at the starting bin (fit: 1/35 everywhere) | 35.00 (= n_bins) |
| `5.0` | 0.9959 / 7.5e-18 | 18 | 0.816 at the starting bin | 18.49 |

The evidence ratio is a float64 NumPy sum of `initial_conditions_ * exp(log likelihood row 0)` over Local's bins per unit of Local's discrete initial probability. After three iterations the other three states' initial probabilities are about 1e-6 (0.003 in the control). With the default call (`max_iter=20`, transitions estimated too, `local_position_std=5.0`) EM converges in 6 iterations with discrete initial conditions `[1, 1.4e-11, 2.5e-26, 5.0e-27]`, and the first decoded bin of the other window is No-Spike with probability 1.0 on the strength of that 1.4e-11.

**Already known, in part.** Open issue 232 (2026-11-17, written against 2d730c3a) reports the second consequence: all-zero state probabilities from `predict` on a window that starts elsewhere after `estimate_parameters`. Its example has 259 state bins, which is 3 x 86 + 1, so it used a multi-bin Local state although the text does not say so. The one-bin control above shows no such effect on main (largest difference in P(Local) 0.0015). On main the result is not all-zero at these sizes; Local is zero and the other states are renormalised. Not recorded anywhere: the first consequence, and that the cause is the kernel's `n_bins` scaling meeting an estimated initial condition. The fix proposed in issue 232 (fall back to the prior initial conditions on another stretch of time) would leave the first consequence in place. [docs/plans/2026-04-20-predict-time-local-state-initial-conditions.md](../../../../docs/plans/2026-04-20-predict-time-local-state-initial-conditions.md) describes the coupling of the uniform initial condition and the scaling but not what EM does to it.

**Reach.** Public path: any detector with a Local state and `local_position_std` set (not the default), after `estimate_parameters` with its defaults. The default one-bin Local state is not affected.

**Tests.** None. No test file combines `local_position_std` with `estimate_parameters` (the three files that mention both use them in separate tests). `tests/models/test_local_position_std.py:815` records that the cancellation needs exactly 1/n per bin.

**Direction.** Keep the multi-bin Local state's continuous initial condition uniform through the M-step (update only its discrete mass), or carry out the 2026-04-20 plan (initial condition at the animal's first bin of each call, kernel without the `n_bins` scaling). Either should be checked against issue 232's example.

**Reproduction.** [repro/models-detectors/models-detectors.B1.py](repro/models-detectors/models-detectors.B1.py)

### models-detectors.B2: a ragged `continuous_transition_types` grid decodes on the dense path (medium)

**What is wrong.** `_validate_initial_conditions` compares only `len(continuous_transition_types)` with the number of states ([_input_validation.py:2430-2457](../../../../src/non_local_detector/models/_input_validation.py#L2430)). The dense builder fills just the blocks each row lists ([_state_space.py:501-543](../../../../src/non_local_detector/models/_state_space.py#L501)), so a short row leaves zero blocks. The structured builder refuses the same grid ([transition_operators.py:1878](../../../../src/non_local_detector/transition_operators.py#L1878)).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B2.py`. `ContFragSortedSpikesClassifier(continuous_transition_types=[[RandomWalk()], [Uniform(), Uniform()]])`, 8 simulated cells, 6,000 bins:

- construction, dense `fit` and `predict` all return normally;
- the Continuous-to-Fragmented block sums to 0 (35 in the square grid, one per row); joint transition rows from Continuous bins sum to 0.98 instead of 1;
- mean P(Fragmented) is 0.0057 against 0.4338 with the square grid; the largest difference in a state probability is 0.50; the marginal log likelihood is -360.3 against -266.9;
- `fit(transition_representation="structured")` and `estimate_parameters` (default `"auto"`) raise `ValueError: transition_types must be an n_states by n_states grid`;
- a too-long row raises a bare `IndexError: list index out of range` at dense `fit`.

**Reach.** Public path, for anyone who writes a custom grid and drops an entry. The ready-made defaults are square.

**Tests.** None. `tests/models/test_base_validation.py` tests a row-count mismatch only; no test mentions "n_states by n_states".

**Direction.** Check the grid's shape once at construction (where the row count is already checked) with a package error, so dense, structured and `set_params` agree.

**Reproduction.** [repro/models-detectors/models-detectors.B2.py](repro/models-detectors/models-detectors.B2.py)

### models-detectors.B3: environments of different decoding dimensionality fail only when results are labelled (medium)

**What is wrong.** A track-graph environment has (n, 1) `place_bin_centers_`; an open field has (n, 2). `_require_position_columns` compares raw position columns, which are 2 for both, so construction, `fit` and the decode pass. `state_bin_positions` then concatenates the bin centers of all states along axis 0 ([_results.py:61-70, 254](../../../../src/non_local_detector/models/_results.py#L61)), as does `convert_seq_to_df` (399).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B3.py`. `MultiEnvironmentSortedSpikesClassifier` with a 100 cm track graph as `env1` and a default `Environment` as `env2`, 6,000 samples with `environment_labels`:

- construct and `fit` succeed; `place_bin_centers_` shapes are (20, 1) and (100, 2);
- `predict` raises `ValueError: all the input array dimensions except for the concatenation axis must match exactly...` from `convert_results_to_xarray` (`_results.py:254`) after one complete filter-smoother pass;
- `most_likely_sequence` raises the same from `convert_seq_to_df` (`_results.py:399`) after the Viterbi pass;
- `estimate_parameters(max_iter=1)` raises the same from `_em_results` after two filter-smoother passes.

**Reach.** Public path. A linear track and an open field (or a sleep box) is a natural pair for the multi-environment classifier, and the whole decode is spent before the error.

**Tests.** None. `tests/models/test_multi_environment_encoding.py` uses two grids of the same dimensionality; no test mixes a track graph with an open field.

**Direction.** Decide whether the combination is supported. If not, refuse it at `fit` with a package error that names the two environments; if so, the results layout needs position levels that can hold both.

**Reproduction.** [repro/models-detectors/models-detectors.B3.py](repro/models-detectors/models-detectors.B3.py)

### models-detectors.E1: dense predict does not tell the driver which posteriors it needs (medium, already known, effect unmeasured)

**What is wrong.** `_predict` calls `chunked_filter_smoother` with `host_outputs=False` and nothing else about outputs ([base.py:2554-2589](../../../../src/non_local_detector/models/base.py#L2554)). `_chunked_filter_smoother` defaults to `keep_predictive_posterior=True` ([core.py:2827, 3028-3029, 3055-3057](../../../../src/non_local_detector/core.py#L3028)), so the predictive rows are kept through the backward pass and returned in `_PosteriorOutputs`. `_predict_spikes` holds `posterior` while it copies and pads the smoothed posterior ([base.py:2229-2252](../../../../src/non_local_detector/models/base.py#L2229)), and `requested_results` reads `predictive_posterior` only when it was requested ([_checkpointed.py:158-162](../../../../src/non_local_detector/models/_checkpointed.py#L158)). With one chunk `jnp.concatenate` of a single array returns it, so the cost is one (n_time, n_interior_state_bins) float32 device array, not two.

**How often.** Once per dense `predict` (the default `inference_mode`), over the whole recording. Stationary EM needs the array for its transition counts ([_em.py:1353-1360](../../../../src/non_local_detector/models/_em.py#L1353)), so only `predict` and EM's final decode waste it. Not measured here.

**Already known.** Open issue 233 (2026-11-19, written against 2d730c3a) asks for a `return_outputs`-style argument on the driver and `_predict`. Its host-copy half is fixed on main (`host_outputs=False`, CHANGELOG "Less memory and work in chunked decoding", which says device memory was unchanged). This finding is the part that remains. It is the same defect as hmm-core.E1 in the core report.

**Tests.** `tests/core/test_host_outputs.py` and `tests/models/test_return_outputs.py` check which outputs are returned, not what is held. `tests/transitions/test_discrete_transitions_estimation.py:975` covers the drop only with `transition_responses=True`.

**Direction.** Pass the requested outputs (or a keep flag) from `_predict_spikes` through `_predict` to the driver; EM's count path keeps the array. To measure at small size: at 4,000 x 400, sum `a.nbytes` over `jax.live_arrays()` inside a wrapper around `core._smoother_internal`, with `keep_predictive_posterior` True and False (commit 74d8021d measured 26.5 against 20.1 MB this way for the covariate E-step).

### models-detectors.E2: nothing fixes the width of the Local kernel or the penalty (medium)

**What is wrong.** The exponent `-0.5 * d**2 / sigma**2` appears at [base.py:864-866](../../../../src/non_local_detector/models/base.py#L864) (penalty) and [977-979](../../../../src/non_local_detector/models/base.py#L977) (kernel). Every assertion on either function is unchanged by the constant in the exponent.

**Evidence (tests read; nothing run).**

- Kernel, `tests/models/test_local_position_std.py`: row sums equal `n_interior` (354, 469, 518, 655; true of any exponent after the `logsumexp` normalisation), peak within one bin of the animal (383), narrower std gives a higher peak (416), shape, NaN rows uniform (465, 679), `-inf` on the other arm, and the delta kernel's one-hot values (632, 810). None compares an off-peak value with a Gaussian.
- Penalty, `tests/models/test_non_local_penalty_topology.py`: peak equals `-penalty` (82), zero on the other arm (89), finite (125), monotone in graph distance (247). Line 85 computes a Gaussian only to show the linear-coordinate distance would have given a large penalty. `test_non_local_penalty_effect.py` asserts the non-local mass within one std falls below a tenth.
- Whole pipeline: `tests/integration/test_local_spatial_uncertainty.py` uses std 0.01 and 1000 (both limits) and, at std 5.0, asserts only valid posteriors. `tests/models/test_checkpointed_prediction.py:251` and `tests/model_format/test_scenarios.py:256` compare the code with itself. No golden or compat artifact enables either option (searched `tests/test_golden_regression.py` and `tests/compat_data/*.py`).

A wrong implementation that passes: `-sq_dist / local_position_std**2` at line 978 (kernel narrower by sqrt 2), or `-0.25 * sq_dist / ...` at line 865 (penalty wider by sqrt 2, which suppresses more within one std, so the effect test passes too).

**Direction.** One value test each on a 1-D track: `log_kernel[0, j] - log_kernel[0, peak] == -0.5 * (centers[j] - centers[peak])**2 / sigma**2` and `penalty[0, j] == -A * exp(-0.5 * d**2 / sigma**2)`.

### models-detectors.E3: `ContFrag*.get_posterior` rebuilds a stored variable from the full posterior (medium)

**What is wrong.** `_state_probabilities_from_results` unstacks `results.acausal_posterior` and sums over the position dimensions ([cont_frag_model.py:54-63](../../../../src/non_local_detector/models/cont_frag_model.py#L54)). Every result already holds those sums as `acausal_state_probabilities` (`core._state_marginals`, [core.py:3080-3082](../../../../src/non_local_detector/core.py#L3080)).

**Evidence (code and docs read; nothing run).**

- Compact checkpointed results have no `acausal_posterior` ([docs/result_layout.md:85](../../../../docs/result_layout.md), "In compact results: No"), so line 54 raises `AttributeError` on a result kind `predict` offers for long recordings.
- On a spatial checkpointed result the variable is a lazy padded view that refuses reads above `max_read_bytes` ([result_store.py:502](../../../../src/non_local_detector/result_store.py#L502)); unstacking needs the whole array. Not run.
- On a dense result the unstack copies the posterior into (time, state, position...) and the sum reads it again: about one extra posterior-sized array for an (n_time, 2) answer.

**Reach.** Public method, shown in both class docstrings (lines 197 and 349). Only the two ContFrag classifiers have it.

**Tests.** `tests/models/test_model_variants.py:93` calls it on a synthetic dataset and asserts shape and rows summing to 1. It never compares with `acausal_state_probabilities` and never uses a `predict` result. `tests/models/test_exception_categories.py:126` covers the no-position-dimension error.

**Direction.** Return `results.acausal_state_probabilities` with the `states` dimension renamed to `state`, which keeps the documented `sel(state=...)`. Results saved by old releases have the variable too. Running `get_posterior` on a compact result and on a dense result against `acausal_state_probabilities` would settle the two runtime statements above.

### models-detectors.B5: penalty parameters are not restored on old NonLocal pickles (low)

**What is wrong.** `_PARAMETERS_BEFORE_THEY_EXISTED` restores `discrete_transition_prior_weight`, `frozen_discrete_transition_rows` and `local_position_std` ([_persistence.py:113-117](../../../../src/non_local_detector/models/_persistence.py#L113)). `non_local_position_penalty` and `non_local_penalty_std` were added on 2026-03-29 (b528212b); v0.6.9's `NonLocalSortedSpikesDetector.__init__` has neither (`git show v0.6.9:src/non_local_detector/models/non_local_model.py`). CHANGELOG line 419 says detectors of every release print and report `get_params()` after loading.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B5.py`. The old pickle is emulated: a fitted detector's state without the five parameters, restored through `__setstate__`.

- `NonLocalSortedSpikesDetector`: the three listed parameters are restored, the two penalty parameters are not. `repr`, `get_params`, `clone` and `set_params` raise `AttributeError: ... no attribute 'non_local_penalty_std'`; `predict` and `compute_log_likelihood` raise `... no attribute 'non_local_position_penalty'`.
- `SortedSpikesDetector` (control) restored from the same state: all six calls succeed.

A real 0.6 pickle cannot decode in any case (its rates are not in Hz and decoding asks for a refit), so what is lost in practice is display, `get_params` and `clone`, which is what the CHANGELOG entry promises.

**Reach.** `load_model` or `pickle.load` of a `NonLocal*Detector` instance saved by a release or by main before 2026-03-29. Spyglass `master` builds the base class from its parameter row, so its stored pickles are base-class instances and are not affected; that is also why `tests/compat_data/v0.6.9` holds none of the NonLocal class.

**Tests.** `test_saved_model_can_be_displayed_and_its_parts_rebuilt` runs on the compat pickles, all base-class for the releases.

**Direction.** Restore the two penalty parameters, at the values that reproduce no penalty, for the classes that define them.

**Reproduction.** [repro/models-detectors/models-detectors.B5.py](repro/models-detectors/models-detectors.B5.py)

### models-detectors.B4: covariates are ignored without notice when the transition is stationary (low)

**What is wrong.** `_initialize_discrete_state_transition` passes the covariates to `make_state_transition`, which the stationary types ignore, and stores `None` ([base.py:1350-1360](../../../../src/non_local_detector/models/base.py#L1350)). `_estimate_spike_parameters` checks covariates only for non-stationary types (2311-2320). `_decode_discrete_transitions` raises for the same situation (2118-2129).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B4.py`, default `NonLocalSortedSpikesDetector` with `discrete_transition_covariate_data={"speed": speed}`:

- `fit`: returns, no warning, `discrete_transition_coefficients_` is None, transitions identical to a fit without covariates;
- `estimate_parameters(max_iter=2)`: returns, no warning, (4, 4) transitions and posteriors identical to the run without covariates;
- `predict` and `most_likely_sequence`: `ConfigurationError: discrete_transition_coefficients_ is None but covariate data provided`.

**Reach.** Public path; a user who forgot `discrete_transition_type=DiscreteNonStationaryCustom(...)` gets stationary transitions from EM and no sign of it until the first `predict` with covariates.

**Tests.** None (searched tests for "covariate data provided" and "does not depend on covariates").

**Direction.** Raise the same `ConfigurationError` in `fit` and `estimate_parameters`.

**Reproduction.** [repro/models-detectors/models-detectors.B4.py](repro/models-detectors/models-detectors.B4.py)

### models-detectors.B7: `initialize_environments` does not use the input step (low)

**What is wrong.** `initialize_environments` hands `position` and `environment_labels` straight to `_fit_environments` ([base.py:1142-1147](../../../../src/non_local_detector/models/base.py#L1142)), which assumes a 2-D ndarray (1178, 1182, 1184). CHANGELOG line 77 says every public detector method takes its data through one private step.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B7.py`, `SortedSpikesDecoder` with a 1-D environment:

| `position` | `initialize_environments` | `fit` |
| --- | --- | --- |
| (n_time, 1) array | ok, 16 interior bins | ok, 16 interior bins |
| (n_time,) array | `AxisError: axis 1 is out of bounds for array of dimension 1` | ok |
| list of floats | `AttributeError: 'list' object has no attribute 'shape'` | ok |
| one row of `inf` | ok (row dropped) | `DataError: Found non-finite values in position` |
| one row of NaN | ok | ok |

**Reach.** Public method, documented for an unfitted detector; its signature documents a 2-D array, and Spyglass passes one.

**Tests.** `tests/models/test_base_initialization.py` and the stored-artifact tests call it with valid 2-D arrays only.

**Direction.** Take `position` and `environment_labels` through the same step as `fit` does.

**Reproduction.** [repro/models-detectors/models-detectors.B7.py](repro/models-detectors/models-detectors.B7.py)

### models-detectors.B6: `fit_encoding_model` on a detector without fitted environments (low)

**What is wrong.** `_get_environment_by_name` reads `self.environments_` ([base.py:2911](../../../../src/non_local_detector/models/base.py#L2911)), which only `fit` and `initialize_environments` set (1201). There is no check before it.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B6.py`. On a freshly constructed `SortedSpikesDecoder` and `ClusterlessDecoder`, `fit_encoding_model(...)` raises `AttributeError: '...' object has no attribute 'environments_'` at `base.py:2911`; it is not a `NotFittedError`. After `initialize_environments(position)` the same call succeeds. The reviewer's "emits the encoding warnings first" did not occur on this input (no warning was emitted), though the inputs are validated before the failure.

**Reach.** Public method; a wrong call order, with an error that does not say what to call first.

**Tests.** None; every test that calls `fit_encoding_model` does so after `fit` or `initialize_environments`.

**Direction.** Raise `NotFittedError` with a hint naming `fit` or `initialize_environments`, as the fitted properties at 1203-1209 do.

**Reproduction.** [repro/models-detectors/models-detectors.B6.py](repro/models-detectors/models-detectors.B6.py)

### models-detectors.B8 and E4: the sorted-spikes `tolerance` docstring states the old convergence rule (low)

**What is wrong.** [base.py:4781-4784](../../../../src/non_local_detector/models/base.py#L4781) (`SortedSpikesDetector.estimate_parameters`): "With `discrete_transition_prior_weight > 0` or REML smoothness the last M-step must also change every transition probability by less than 1e-4." The code applies the rule whenever EM estimates the discrete transitions ([_em.py:1610-1613](../../../../src/non_local_detector/models/_em.py#L1610)): `converged = objective_converged and (not estimate_discrete_transition or transition_change < 1e-4)`. The clusterless copy says so (3866-3869). Commit e55cff9f changed the rule and one of the two docstrings (its diff of `base.py` is 3 insertions, 4 deletions).

**Reach.** Readers of the sorted-spikes docstring: with the default prior weight EM runs longer than `tolerance` suggests, or ends with `converged_` False at `max_iter`, and the text gives no reason.

**Tests.** Not applicable to docstring text; `tests/models/test_detector_signatures.py` compares signatures, not docstrings.

**Direction.** Copy the clusterless sentence. The two `estimate_parameters` docstrings are about 160 near-identical lines, which is how they drifted.

### models-detectors.E6: kernel and penalty redo a full-size distance computation on every row request (low, effect unmeasured)

**What is wrong.** For each row request `_log_likelihood_rows` calls `_compute_non_local_position_penalty` and `_compute_local_position_kernel` once per environment ([base.py:1987-2011](../../../../src/non_local_detector/models/base.py#L1987)); the `env_penalties` and `env_kernels` dictionaries live for one call. Each function interpolates and bins the animal's position, gathers a host float64 (n_rows, n_interior) array from `Environment.get_distances_to_interior_bins` (documented as `8 * n_positions * n_interior_bins` bytes, [environment.py:1893-1896](../../../../src/non_local_detector/environment.py#L1893)), copies it to the device and runs un-jitted full-size operations: about eight for the penalty (840-871) and about ten for the kernel (971-992). Both results depend only on the animal's bin, since the distance lookup goes through `get_bin_ind`.

**How often.** Once per row request: the whole recording for a default dense `predict`, every chunk with `n_chunks > 1` or checkpointed inference (forward and replay), and every E-step that does not reuse a cached likelihood. Only when `local_position_std > 0` or `non_local_position_penalty > 0` (neither is the default). With both on, the interpolation, binning and distance gather run twice per environment. The two float64 arrays are not alive at the same time.

**Size, not measured.** The transient host array is 8 bytes per (row, interior bin) beside a likelihood block of 4 bytes per (row, state bin), so the peak of this step rises by a small factor; the time is small next to the filter. The reviewer's table of final values per animal bin works where an (n_interior, n_interior) array is affordable, which a dense fit already assumes; with deferred N-D distances (`LazyGraphDistances`) the table would have to be per visited bin.

**Tests.** None on cost. To measure at small size: `tracemalloc` and wall time around `detector._compute_non_local_position_penalty(time, position_time, position, env)` for 20,000 bins on a fitted 2-D environment with about 1,500 interior bins, against `table[row_of(env.get_bin_ind(animal_position))]` with `table = -A * exp(-0.5 * D**2 / s**2)`, asserting equal values.

**Direction.** Compute the animal's interior-bin row once per request and gather from a per-environment table of final float32 values.

### models-detectors.E5: NaN-position handling in the kernel and penalty is unreachable from decoding (low)

**What is wrong.** Both functions detect NaN animal positions, substitute zeros and overwrite those rows ([base.py:843-856, 868-871](../../../../src/non_local_detector/models/base.py#L843), [938-942, 954-962, 990-992](../../../../src/non_local_detector/models/base.py#L938)); the penalty also maps NaN distances to `inf` (862).

**Evidence (code read; nothing run).**

- The only callers in `src` are the two calls in `_log_likelihood_rows` (1991, 2004), with `context.position_context.position`. Searched `src`, `tests`, `docs`, `notebooks`, `scripts` and `benchmarks`; the other mentions are the two unit-test files and three plan documents under `docs/`.
- `_LikelihoodPositionContext.prepare` replaces every non-finite row with the first finite row, or sets `all_missing` ([base.py:196-203](../../../../src/non_local_detector/models/base.py#L196)), and `_log_likelihood_rows` returns zeros for `all_missing` before any kernel is built (1891-1892). `_DecodeContext` is built in one place (1771).
- `get_position_at_time` interpolates with `interpn(..., fill_value=None)`, which extrapolates, so finite input gives finite output.
- `get_bin_ind` returns an interior bin unless the grid has none, and interior-to-interior graph distances are finite or `inf`, never NaN ([environment.py:1921-1958](../../../../src/non_local_detector/environment.py#L1921)).
- The affected bins are marked missing and zeroed at 2016.

The three sites also differ: the Gaussian path (971) passes the raw position to the distance lookup without the zero substitution the other two make.

**Tests.** `test_penalty_zero_for_nan_animal_position` (`test_non_local_penalty_topology.py:138`), `test_nan_positions_produce_uniform_kernel` (`test_local_position_std.py:441`) and `test_nan_position_produces_uniform_fallback` (658) pass NaN straight to the private methods. Decode-level handling of missing tracking is tested in `test_decode_outside_tracking.py` and `test_optional_position.py`.

**Direction.** Remove the branches and the three tests with them. A spy on both methods during `predict` with NaN rows, all-NaN position and bins outside tracking would confirm at runtime that no non-finite position arrives.

### models-detectors.E7: docstrings describe a Euclidean fallback and a scalar marginal likelihood (low)

**What is wrong.**

- [base.py:814](../../../../src/non_local_detector/models/base.py#L814) ("No precomputed distance matrix: Euclidean fallback") and [888](../../../../src/non_local_detector/models/base.py#L888) ("Euclidean fallback when no graph is fitted"). Both methods call `Environment.get_distances_to_interior_bins`, whose three branches all return graph shortest-path distances: the track-graph bin matrix, `LazyGraphDistances.cross_distances`, or the all-pairs array ([environment.py:1910-1958](../../../../src/non_local_detector/environment.py#L1910)). There is no Euclidean branch.
- `ClusterlessDetector.predict`: line 3669 says "`marginal_log_likelihood` [is] always included" and [3696](../../../../src/non_local_detector/models/base.py#L3696) lists "marginal_log_likelihoods : float (in attrs)". Results store `np.atleast_1d(np.asarray(..., dtype=np.float64))` under the plural name only ([_results.py:299-301](../../../../src/non_local_detector/models/_results.py#L299)); the CHANGELOG (line 261) records that change.

**Reach.** Readers; `results.attrs["marginal_log_likelihood"]` raises `KeyError`, and the plural attribute is a length-1 array, not a float.

**Tests.** `tests/models/test_result_schema.py` checks `docs/result_layout.md` against results, not these docstrings.

**Direction.** Delete the two fallback phrases; give the attribute's real name, type and shape in `predict`.

## Refuted and unverified

None refuted. None unverified.

Parts of confirmed findings that did not hold, are narrower than claimed, or rest on reading alone:

- B1: on main the decode of another window is not all-zero (issue 232's symptom on 2d730c3a) at the sizes run here; Local is zero and the other states are renormalised. With more EM iterations the other states' initial probabilities keep shrinking (1e-26 after six), so exact zeros are plausible on longer fits; not run.
- B5: shown on an emulated state, not on a real v0.6.9 pickle of a NonLocal class. One generated with 0.6.9 would settle the remaining differences.
- B6: no warning was emitted before the error on the input used.
- E1: one device array, not two, with one chunk. The 24-32 GB example is the reviewer's arithmetic; nothing was measured.
- E3: the failure on compact results follows from the code and the result layout; the failure on a lazy spatial result above `max_read_bytes` was read, not run.
- E6: the two float64 distance arrays are consecutive, not simultaneous; the suggested table needs an (n_interior, n_interior) array.

## Additional one-line items, spot-checked

`uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/additional-items.py` (constructor level, no decoding):

- `NonLocalSortedSpikesDetector(discrete_transition_stickiness=0)` raises `TypeError: object of type 'int' has no len()`; so does `np.float32(0)`. `0.0` is accepted. Confirmed ([_input_validation.py:2459](../../../../src/non_local_detector/models/_input_validation.py#L2459) tests `isinstance(..., float)`).
- `discrete_transition_intervals` on an unfitted detector raises `AttributeError: ... no attribute 'discrete_transition_design_matrix_'`. Confirmed.
- Two environments both named `"env1"` are accepted at construction. Confirmed; what `fit` and decoding then do was not run.

The other one-line items were not checked.

## Reviewers' record

### Behaviour reviewer

**Coverage.** Read in full: models/base.py (all 5001 lines), `non_local_model.py`, `cont_frag_model.py`, decoder.py, `multienvironment_model.py`, `nospike_cont_frag_model.py`, `models/__init__.py`. Followed calls into `_defaults.py`, `_state_space.py` and `_results.py` (full), `_input_validation.py` (input step, missing bins, spike and constructor checks), `_persistence._upgrade_saved_state`, parts of `_em.py`, `environment.get_bin_ind` / `get_distances_to_interior_bins`, core row checks and driver signatures, and the stored-artifact tests. Not reached: `_checkpointed.py` and `_plotting.py` bodies, `model_format`, likelihood internals, core recursions. Nothing was run.

**Checked and found sound.** Likelihood assembly in `_log_likelihood_rows`: per-state block shapes, reuse keyed by `(environment, group, is_local)`, penalty and kernel added per block, missing rows zeroed. Position placeholders are always covered by `_missing_bins` spans. Delta and Gaussian Local kernels sum to `n_interior_bins` and snap off-track positions to interior bins. Joint transition and initial distribution are restricted to interior bins consistently in `_predict` and `_run_viterbi`. Default transition matrices and one-transition-after initial conditions sum to 1; docstring dwell times match. `set_params`, clone and repr round trips keep parameter identity. fit and `estimate_parameters` restore state on error. Core driver signatures match the calls. Spyglass base-class pickles are backfilled and tested.

**Additional one-line items.**

- `_validate_initial_conditions` (`_input_validation.py:2459`, reached from every constructor): an integer `discrete_transition_stickiness` such as 0 raises TypeError "object of type 'int' has no len()", although the error text offers a scalar. (Spot-checked above: confirmed.)
- `discrete_transition_intervals` on an unfitted detector (base.py:1439) raises a bare AttributeError for `discrete_transition_design_matrix_` rather than NotFittedError. (Spot-checked above: confirmed.)
- ClusterlessDetector.predict docstring (base.py:3696) lists `marginal_log_likelihoods` as a float in attrs; `convert_results_to_xarray` stores a 1-D float64 array. (Same as the second part of E7.)
- Duplicate `environment_name` values in environments are not rejected at construction (base.py:994-1018); every lookup returns the first match, so the second environment is fitted but never used. (Spot-checked above: construction accepts them; the rest not run.)
- Low confidence: in a custom multi-environment model with `non_local_position_penalty` > 0, the penalty for states in another environment is computed from the animal's position in that environment's coordinates (base.py:1987-1996); decoding takes no environment labels. (Not checked.)
- Low confidence: ContFrag `get_posterior` unstacks `state_bins` (`cont_frag_model.py:54`); it is untested on results that include states without place bins (NaN position level), where xarray's unstack may misplace values. (Not checked. Only the two ContFrag classifiers have `get_posterior`, and both of their default states have place bins.)

### Engineering reviewer

**Coverage.** Read in full: models/base.py (all 5001 lines), `cont_frag_model.py`, decoder.py, `multienvironment_model.py`, `non_local_model.py`, `nospike_cont_frag_model.py`, `models/__init__.py`; also `_defaults.py` and `_results.py`. Read in part to follow calls: `_input_validation.py` (`_validated_inputs`, `_missing_bins`, spike checks), `_em.py` (E-step, convergence), `_checkpointed.py` (`_PosteriorOutputs`), `_state_space.py`, core.py dense driver (2880-3266), environment.py (`get_bin_ind`, distances), analysis/posterior.py. Tests read: penalty and kernel tests, local-uncertainty integration, golden regression, model variants, simulation models, conditional posterior, `return_outputs`. Other tests/models files only searched. Nothing was run.

**Checked and found sound.** Constructor docstring defaults of all ten model classes match `_defaults.py` (transition matrices, initial conditions, stickiness, dwell times). Sorted and clusterless class pairs in each model file are exact mirrors (diffed). Documented byte defaults (256 MiB, 512 MiB, 16 GiB) match the constants. `_log_likelihood_rows` computes each `(environment, group, is_local)` likelihood once, has no jit, closure or host sync in its loops, and its per-chunk validation reads shapes only. ClusterlessDetector's tolerance text matches `_em.py:1610`. `acausal_state_probabilities` are per-state sums of the posterior (`core._state_marginals`). Conditional non-local posterior tests compare against hand-computed values at rtol 1e-12. Golden tests fail on a missing pickle.

**Additional one-line items** (none checked beyond what the findings above cover).

- base.py:2013-2016: `_log_likelihood_rows` concatenates the blocks and then always makes a full `jnp.where(is_missing...)` copy, even when no bin is missing; one extra (`n_rows`, `n_state_bins`) transient per row request.
- base.py:2558-2561 and 2825-2828: `_predict` and `_run_viterbi` rebuild the dense interior transition on the host (two np.ix_ gathers and a product, three n^2 float64 temporaries) on every call, so every dense EM iteration; negligible under EM 'auto' (16 MiB cap), about 2.4 GB transient at 1e4 state bins with explicit dense.
- base.py:122 and 128: `_validate_penalty_params` and `_ModelUnpickler` are re-exported from models.base only because tests import them from there (the noqa comments say so).
- base.py:3373-3405 and 4420-4452: the two fit bodies are still duplicated after the decode bodies were shared; fit validates the same arrays twice (stage 'fit', then 'encoding') and `estimate_parameters` three times.
- base.py:2311-2320: `estimate_parameters` builds the full covariate design and (`n_time`, `n_states`, `n_states`) transition once only to count rows, then the internal fit builds it again.
- base.py:1524: a dense fit asks every N-D environment for all-pairs graph distances (`8 * n_bins^2` bytes plus all-pairs Dijkstra, repeated per `estimate_parameters` call) although default models never read them; this looks like a deliberate legacy contract for custom transitions, so low confidence.
- base.py:864-866: `_compute_non_local_position_penalty` is defined on `_DetectorBase` but reads `non_local_position_penalty` and `non_local_penalty_std`, which only `_NonLocalMixin` subclasses define.
- base.py:3862-3869 and 4776-4784: both tolerance docstrings say 'times the number of time bins'; the code uses the bins not marked missing (`_em.py:1163`, 1608).
