# Batch J: oracle test audit and end-to-end detector oracle

Status: DONE_WITH_CONCERNS (concerns are small; see the end)
Branch: `test/end-to-end-detector-oracle` (from origin/main `cbb1763b`)
Commit: `539a7233` Test detectors end to end against a float64 reference
Change: tests only. One new file, `tests/models/test_detector_end_to_end_oracle.py`: 765 lines added, 0 removed. No `src/` change, no CHANGELOG entry (nothing user-visible).

Report location: the harness refused a write to the shared checkout, so this report is at the same relative path inside the worktree, untracked and not committed:
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a91e2bf6fc9813512/.claude/docs/plans/module-review-fixes/handoff/batch-J-report.md`.

## Part 2: end-to-end oracle tests

### What the new file does

The problem is small enough to write out by hand:

- a 12 cm 1-D grid in six 2 cm bins, all interior;
- position sampled at 50 Hz for 4 s;
- eight 20 ms decode bins (1.00 to 1.16 s), with zero, one and several spikes per bin;
- 3 sorted cells, or 2 clusterless electrodes with 2 features (one electrode carries two units).

Everything on the reference side is float64 NumPy/SciPy built from the documented definitions. Nothing comes from `state_space_`, the transition classes or the likelihood kernels:

- **Likelihoods.**
  - Sorted KDE: `mean_rate * KDE(spike positions) / KDE(occupancy)`, then `sum count*log(rate*dt) - rate*dt`. Non-local is evaluated at bin centres; Local at the position interpolated at the bin centre.
  - Clusterless KDE: the marked intensity from `tests/likelihoods/_kde_reference.py`, combined by `logaddexp` with the background `RATE_EPS_HZ * q(m)`. `q` is the mark reference: a per-feature `scipy.stats.t` with 3 degrees of freedom, centred on the mean of the training marks, with scale `sqrt(var + waveform_std**2)`. The expected count is `mean_rate * gpi / occupancy + RATE_EPS_HZ`. The Local state scores each spike at the animal's position at that spike's time.
  - No-Spike: Poisson at `no_spike_rate`, plus `log q(m)` per spike for clusterless.
  - Local position kernel (`local_position_std`): a Gaussian in the distance from the centre of the animal's bin to each bin centre, normalized to sum to `n_bins`, added to the Non-Local likelihood.
- **Transitions.** The joint matrix is `np.block` of `P[i, j] * C_ij`, and the joint initial distribution is `pi_i / n_bins_i`.
  - A zero-mean RandomWalk is the doubly stochastic scaling of the Gaussian kernel, found by Sinkhorn balancing. That is a different algorithm from the package's fixed-point iteration, and the scaling is unique.
  - A mean-step RandomWalk is the Gaussian kernel with each row normalized.
  - Every Uniform or Discrete entry is `1/n` over the destination bins.
- **Posterior.** A plain float64 log-space forward-backward. `test_forward_backward_matches_path_enumeration` checks it against `enumerate_reference` from `tests/core/test_conditioning_reference.py`, on the first 4 bins of the sorted problem (14 state bins, 14^4 paths), to rtol 1e-12.

**Outputs compared:**
- `log_likelihood` (per state bin);
- `acausal_posterior`, `causal_posterior`, `predictive_posterior`;
- `acausal_state_probabilities`, `causal_state_probabilities`;
- `marginal_log_likelihoods`.

**Tests (6, file marked `integration`):**

| Test | Detector / layout |
|---|---|
| `test_forward_backward_matches_path_enumeration` | the forward-backward reference against path enumeration |
| `test_non_local_sorted_spikes_detector_matches_reference[None]` | NonLocalSortedSpikesDetector with a one-bin Local |
| `test_non_local_sorted_spikes_detector_matches_reference[2.0]` | the same, with a 6-bin Local and position kernel |
| `test_non_local_clusterless_detector_matches_reference[None]` | NonLocalClusterlessDetector (`clusterless_kde`) with a one-bin Local |
| `test_non_local_clusterless_detector_matches_reference[2.0]` | the same, with a 6-bin Local and position kernel |
| `test_cont_frag_sorted_spikes_classifier_matches_reference` | ContFragSortedSpikesClassifier with `RandomWalk(movement_mean=1.5)` (asymmetric, row-normalized) |

**Detector settings:**
- The non-local detectors use the default continuous transitions and RandomWalk's default `movement_var` of 6.0.
- They are given an explicit discrete matrix with no symmetric off-diagonal pair, and initial conditions with all entries different. With the defaults, swapping NLC and NLF would go undetected.
- `no_spike_rate=1.0` gives No-Spike some mass in silent bins.
- Every state keeps non-trivial mass. For example, in the sorted one-bin Local case the per-state minimum and maximum probabilities are Local 0.0019–0.41, No-Spike 3e-4–0.04, NLC 0.24–0.48 and NLF 0.32–0.54.

**Runtime:** the whole file takes 3.6 s; the slowest test (sorted `[None]`, including compilation) takes 1.3 s.

### Tolerances (justified in the file)

- **Sorted:** log likelihood atol 1e-5 nats; probabilities rtol 1e-5, atol 1e-6.
- **Clusterless:** log likelihood atol 1e-4 nats; probabilities rtol 5e-5, atol 5e-6. The float32 scaled GEMM holds each spike's log intensity to a few 1e-5 nats. The existing reference tests of the estimator allow 3e-5 to 1e-4, and `test_kde_nonlocal_profiles.py` measured 1.4e-5. A posterior inherits that relative error. At rtol 1e-5 the clusterless case passed, but used 86% of the tolerance, so I set 5e-5 to leave room for other platforms. This is roughly the requested 1e-5 scale, but not exactly it; flagging it.

### Numerical comparison (package float32 against float64 reference)

| Case | max abs Δ log lik (nats) | acausal max abs / max rel (p>1e-3) | causal max rel | predictive max rel | state probs max abs | marginal LL rel |
|---|---|---|---|---|---|---|
| sorted, one-bin Local | 1.7e-6 | 1.0e-7 / 2.0e-6 | 1.1e-6 | 2.8e-7 | 1.3e-7 | 4.5e-9 |
| sorted, kernel Local | 1.7e-6 | 8.8e-8 / 6.9e-7 | 6.9e-7 | 2.5e-7 | 7.6e-8 | 2.4e-8 |
| clusterless, one-bin Local | 1.8e-5 | 4.0e-6 / 1.8e-5 | 1.7e-5 | 8.1e-6 | 4.0e-6 | 3.3e-7 |
| clusterless, kernel Local | 1.8e-5 | 1.6e-6 / 1.8e-5 | 1.8e-5 | 2.0e-6 | 5.5e-7 | 4.7e-7 |
| ContFrag sorted | 1.7e-6 | 1.2e-7 / 1.5e-6 | 1.2e-6 | 2.3e-7 | 6.9e-8 | 2.0e-8 |

Share of the tolerance used, as the maximum of |Δ| / (atol + rtol·|ref|) over the three posteriors: sorted ≤ 0.04, clusterless ≤ 0.17, ContFrag ≤ 0.04. The clusterless log-likelihood error sits in the Non-Local columns (Local 0.6e-6, No-Spike 0.9e-6), as expected from the scaled GEMM.

No disagreement beyond float32 rounding: **no possible bugs found.**

### Injected composition mistakes (each applied to `src/`, tests run, `src/` restored; `git status` clean afterwards)

| Mistake injected | Where | Tests that fail | How |
|---|---|---|---|
| A state's likelihood paired with another state's bins: Local and No-Spike exchange likelihoods (one-bin Local only, where the shapes allow it) | `base._log_likelihood_rows` | sorted `[None]`, clusterless `[None]` | assertion (log likelihood) |
| A likelihood paired with the wrong bins: the Non-Local likelihood of bin b scored at bin n-1-b | `base._log_likelihood_rows` | all 5 detector tests | assertion (log likelihood) |
| Initial conditions applied to the wrong states (`discrete_initial_conditions[::-1]`) | `_state_space.initial_conditions` | all 5 | assertion (posteriors) |
| Discrete transition blocks transposed (`P.T`) | `base._predict` | all 5 | core's row-sum validation (`ValidationError`) fires first |
| Discrete transposed, then rows renormalized (passes validation) | `base._predict` | all 5 | assertion (posteriors) |
| Within-state continuous block transposed | `_state_space.continuous_state_transitions` | ContFrag | core's row-sum validation |
| Within-state continuous block transposed, then rows renormalized | same | ContFrag | assertion (posteriors) |
| Local position-std kernel dropped | `base._log_likelihood_rows` | sorted `[2.0]`, clusterless `[2.0]` | assertion (log likelihood) |

A transposed within-state block is caught only by ContFrag, and that is correct. The zero-mean RandomWalk the non-local detectors use is symmetric by construction, as are the Uniform blocks, so transposing them changes nothing.

### Checks run

- `uv run --no-sync pytest tests/models/test_detector_end_to_end_oracle.py -p no:randomly -o addopts=""`: 6 passed. Also 6 passed with the default addopts (random order).
- Each mutation above: one run of the file per mutation.
- `ruff check src/ tests/`, `ruff format --check src/ tests/` and `mypy` are all clean.
- The golden and stored-artifact tests were not run, because `src/` is unchanged.

## Part 1: oracle audit

"Independent" means a float64 NumPy/SciPy computation from the definition, path enumeration or a closed form. "Read" says whether I opened the test body (yes), saw only its name or docstring (doc), or read only its helper (helper).

### HMM core

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| Filter (stationary, covariate, chunked drivers) | `tests/core/test_conditioning_reference.py::TestMultiStepEnumerationReference::test_stationary_filter_and_smoother`, `::test_covariate_dependent_filter_and_smoother`, `::test_chunked_drivers_match_enumeration`, `::test_chunked_driver_on_a_single_row_matches_enumeration`; one-step `TestConditionOnReference::*` | float64 enumeration of every path (`enumerate_reference`); one step: float64 Bayes by logsumexp | yes | — |
| Smoother | same tests as the filter | enumeration | yes | — |
| Evidence | same, plus `::test_reverse_mode_evidence_gradient_equals_smoothed_marginals` | enumeration (log Z, and its gradient equal to the smoothed marginals) | yes | — |
| Viterbi | `TestViterbiEnumerationReference::test_stationary_viterbi_matches_enumeration`, `::test_covariate_viterbi_matches_enumeration`, `::test_driver_with_a_missing_row_matches_enumeration`, impossible-row cases | `enumerate_most_likely_path`, which scores every path | helper (bodies not opened) | — |
| Checkpointed inference | none independent: compared with the dense driver (`tests/core/test_checkpointed_inference.py`, `tests/models/test_checkpointed_*`) | self-comparison | grep only | Feed the enumeration fixtures to `checkpointed_forward_backward` directly. The dense driver is enumeration-anchored, so the gap is transitive only. |
| E-step pair statistics (expected discrete transitions) | `tests/transitions/test_discrete_transitions_estimation.py::TestExpandedDiscreteTransitionCounts::test_factorized_counts_match_numpy_reference`, `::test_covariate_smoother_responses_match_numpy_reference`, `::test_stationary_counts_over_many_rows_match_float64` | NumPy ξ computed one row at a time (`tests/_transition_statistics.expanded_responses`) | yes | — |

### Transitions

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| Structured transition operators | none independent. `tests/transitions/test_transition_operators.py::test_simple_exact_products`, `::test_separable_gaussian_products_...`, `::test_hmm_filter_smoother_and_evidence_match_dense_reference` (`:910`), `::test_hmm_boundary_gradients_match_dense_reference` (`:1061`) compare with `dense_reference`, which **calls the package's own `continuous_state_transitions`** and, for the HMM, the package's `_filter_impl`. | self-comparison (structured against dense) | yes | Build the expected matrix in NumPy (`np.block` of 1/n, identity, a Sinkhorn-scaled Gaussian), as the new file does, and compare `operator.forward(l)` / `.backward(r)` with `l @ M` / `M @ r`. |
| RandomWalk, 1-D grid, kernel | `tests/transitions/test_continuous_transitions.py::test_euclidean_random_walk_matches_scipy_row_by_row` (n_dims=1), `::test_euclidean_random_walk_accepts_flat_1d_centers` | `scipy.stats.multivariate_normal` row by row (the private kernel) | yes | — |
| RandomWalk, 1-D grid, mean step (row-normalized) | `::test_random_walk_with_a_mean_step_is_the_row_normalized_gaussian` (line); `::test_directional_random_walks_keep_one_triangle_...` | SciPy kernel with each row normalized | yes | — |
| RandomWalk, 1-D grid, zero mean (uniform-density scaling) | **new** `test_detector_end_to_end_oracle.py` (6 bins; Sinkhorn balancing, inside the detector tests). Before this only properties: `tests/transitions/test_random_walk_uniform_density.py::test_uniform_stays_uniform_on_a_line` (rows and stationarity), `::test_rows_far_from_the_walls_are_the_normalized_gaussian` (oracle only ≥13 sd from the walls), `::test_close_to_image_reflection_on_a_line` (within 0.01) | Sinkhorn, unique doubly stochastic scaling | yes | A transition-level test (not through a detector) on a longer line would isolate it. |
| RandomWalk, 2-D grid | kernel: `test_euclidean_random_walk_matches_scipy_row_by_row` (n_dims=2,3); mean step: `test_random_walk_with_a_mean_step_...` (grid_with_hole); direction: `::test_random_walk_with_a_direction_is_row_normalized_on_its_steps`; zero-mean scaled: properties only (`test_uniform_stays_uniform_in_a_field_with_a_hole`, `test_uniform_density_on_a_grid_with_graph_distance`) | SciPy kernel; scaled form by properties | yes | Sinkhorn balancing of the masked SciPy kernel, compared as a whole matrix. |
| RandomWalk, track graph | kernel: `::test_track_graph_random_walk_matches_scipy_per_pair` (graph distances read from `env.distance_between_nodes_`); directional triangles on `y_track`; zero-mean scaled: property `test_uniform_density_stays_uniform_on_a_track_graph_with_unequal_bins` | SciPy kernel at the package's graph distances | yes (kernel); doc (scaled) | Independent shortest-path distances (networkx on the hand graph) plus volume-weighted Sinkhorn `diag(d) K diag(w d)`. |
| Uniform | `::test_uniform_transition_within_env`, `::test_uniform_transition_between_envs` (1-D) | closed form 1/n | yes | 2-D masked grid and track graph with gap bins: closed form 1/n_interior (same code path, untested geometry). |
| Identity | `::test_identity_transition_is_identity_masked` (1-D) | closed form | yes | 2-D / track graph: closed form, not tested. |

### Discrete transitions and their estimation

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| Stationary matrix | `tests/transitions/test_discrete_state_transitions.py::TestTransitionMatrixConstruction::*` | closed form | doc | — |
| Covariate matrix (evaluation) | `::TestPredictDiscreteStateTransitions::test_predict_matches_softmax_of_design_times_coefficients` | closed-form softmax | doc | — |
| Stationary M-step (Dirichlet MAP) | `test_discrete_transitions_estimation.py` tests that use `_closed_form_stationary_map` (around lines 2288–2331); `TestPriorWeightScaling::test_prior_weight_matches_closed_form_adaptive_prior` (`:2382`) | closed form | yes | — |
| Covariate M-step | `TestEstimateNonStationaryStateTransition::test_reaches_the_float64_minimum_of_its_objective` (Nelder–Mead); `TestNonStationaryPriorAndConvergence::test_reaches_optimum_on_long_recording` (BFGS); `::test_intercept_only_design_matches_stationary_map_estimate`; `TestTransitionLogPrior::*` | SciPy float64 optimizer on the written-out objective (compares objective gaps < 1e-3 nats, not coefficients) | yes | — |
| EM, stationary discrete | `TestEMConvergesToMaximumLikelihood::test_em_fixed_point_is_the_mle_from_any_start`, `TestEMConvergesToMapEstimate::test_em_fixed_point_is_the_map_estimate_from_any_start` | direct BFGS maximization of a float64 forward-algorithm likelihood (`_direct_transition_map`) | helper, partial body | — |
| EM, covariate discrete (whole loop) | none (only the M-step) | — | grep | Direct maximization of the expanded-HMM marginal likelihood over softmax coefficients, as the stationary case does. |

### Initial conditions

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| Initial conditions | `tests/test_initial_conditions.py::test_uniform_initial_conditions_local_and_no_spike`, `::test_uniform_initial_conditions_nonlocal_with_mask`; joint: `TestContinuousICUpdate::test_nonzero_states_are_joint_ic_over_discrete_ic` (doc); **new** end-to-end (joint `pi_i / n_i` layout) | closed form | yes | — |

### Likelihoods

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| Shared KDE density | `tests/likelihoods/test_kde_common.py::test_kde_model_predict_and_predict_log_match_the_gaussian_kde`, `::test_std_extremes_match_the_gaussian_kde` | NumPy/SciPy product-Gaussian KDE | yes | — |
| Sorted KDE, non-local | `tests/likelihoods/test_kde_nonlocal_profiles.py::test_sorted_kde_nonlocal_profile_matches_gaussian_reference` (fit and predict from the definition); Poisson sum: `test_sorted_nonlocal_accumulation.py::test_sorted_accumulation_matches_per_neuron_xlogy`, `test_likelihood_edge_cases.py::test_sorted_kde_many_neurons_few_spikes` (fields from the package); **new** end-to-end | SciPy KDE rate plus Poisson | yes | — |
| Sorted KDE, Local | partial: `test_local_poisson_accumulation.py::test_compiled_local_kde_matches_probability_space_rates_away_from_tails` and `test_sorted_spikes_kde.py::test_local_likelihood_zero_spikes_equals_negative_rate_sum` (densities from the package's `KDEModel.predict`); **new** end-to-end (full NumPy); metamorphic `test_local_nonlocal_agreement.py` | Poisson at the KDE rate | yes | covered now |
| Sorted GLM | fit: `test_sorted_spikes_glm.py::TestBatchedPoissonRegression::test_batched_fit_reaches_the_float64_optimum` (helper `_poisson_optimum64`, float64 Newton); non-local predict: `test_sorted_accumulation_matches_per_neuron_xlogy[glm]`; Local: `test_row_slice_edge_cases.py::test_local_glm_chunks_match_float64_reference` (rates from the package's patsy `design_info`), `test_local_poisson_accumulation.py::test_compiled_local_glm_matches_per_neuron_rates_and_gradient` (doc) | float64 Newton; Poisson from the definition | helper / yes | spline basis: no independent check of the patsy basis |
| Sorted MRF | fit: `test_sorted_spikes_mrf.py::test_population_fit_matches_per_neuron_reference` (Cholesky IRLS; the basis comes from the package's `diffusion_eigenbasis`), `::test_reml_objective_and_selected_penalty_match_a_float64_reference`; predict: **none MRF-specific** (metamorphic Local = Non-Local only) | float64 IRLS / REML | yes | Poisson LL from the MRF's `place_fields` (as diffusion's test does), and its Local interpolation from the definition. |
| Sorted diffusion | heat kernel: `test_diffusion.py::test_mode_reconstruction_matches_expm` (`scipy.linalg.expm`), `::test_to_density_nonuniform_matches_oracle` (`expm_multiply`); predict: `test_sorted_spikes_diffusion.py::test_invariants_place_fields_and_likelihood` (Poisson from the package's place fields); Local: metamorphic | expm; Poisson | doc / yes | place field from fit: compare with `expm`-diffused histograms divided, end to end |
| Clusterless KDE, non-local | `test_kde_nonlocal_profiles.py::test_clusterless_kde_nonlocal_profile_matches_gaussian_reference` (background through the package's `background_log_intensity`); estimator: `test_clusterless_kde_position_tiling.py`, `test_marked_kde_blocks.py`, `test_log_kde_batch_invariance.py` against `_kde_reference`; **new** end-to-end (SciPy Student-t background) | brute-force logsumexp | yes (profile, helper) | — |
| Clusterless KDE, Local | **new** end-to-end only (each spike at its own time); metamorphic `test_local_nonlocal_agreement.py` | `_kde_reference` at the spike-time position | yes | covered now |
| Clusterless GMM | fit: `test_gmm_numerical_hardening.py::test_gaussian_feature_accumulation_matches_reference`, `::test_covariance_updates_match_centered_reference`, `::test_weighted_full_covariance_m_step_matches_float64_reference`, `::test_gaussian_scores_match_centered_float64_reference`; predict: `test_clusterless_gmm_log_intensity.py::TestTailSpikeIntensity::test_non_local_event_term_matches_reference`, `::test_local_event_term_matches_reference` (hand-set mixtures, closed-form Gaussians) | float64 definition | doc (fit) / yes (predict) | expected-count term against a closed form (only the underflow case is pinned) |
| Clusterless diffusion | `test_clusterless_diffusion.py::test_absolute_log_likelihood_small_fixture`, `::test_nonuniform_dv_log_likelihood_matches_hand_computation`, `::test_exact_repair_scores_flagged_spikes_among_others`; Local: `::test_local_equals_nonlocal_per_spike` (metamorphic) | NumPy hand computation that **uses the package's `cached_eigenbasis` heat kernel** (itself checked against expm in `test_diffusion.py`). **Correction to the grep list: this file does not call `scipy.linalg.expm`.** | yes (`:478`) / doc | Use `scipy.linalg.expm(-tL)` in place of `cached_eigenbasis` in `_hand_log_likelihood`. |
| Clusterless mark GLM | predict: `test_clusterless_mark_glm.py::test_nonlocal_matches_a_direct_computation` (SciPy from fitted mixtures and log rate maps; background through the package's `background_log_intensity`), `::test_local_matches_a_direct_computation_for_a_moving_animal`; fit: `::test_responsibilities_of_overlapping_components_match_scipy`, weighted bound against replicated spikes (metamorphic) | SciPy / scikit-learn | yes / doc | — |
| No-Spike, sorted | `test_local_poisson_accumulation.py::test_no_spike_matches_per_neuron_reference`; **new** end-to-end | per-neuron `xlogy` | yes | — |
| No-Spike, clusterless, and mark reference q | `tests/models/test_no_spike_mark_reference.py::test_no_spike_adds_training_reference_log_density_per_spike` (Student-t from the training marks, by hand); **new** end-to-end | `scipy.stats.t` | yes | — |
| Background β·q in active states | `test_no_spike_mark_reference.py::test_outlier_spike_favors_no_spike_by_rate_ratio` (closed-form odds `log(β / r)`); **new** end-to-end (clusterless KDE) | closed form | yes | — |

### EM M-step

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| EM M-step | discrete: closed form (stationary) and SciPy optimizer (covariate), above; encoding refits are the algorithms' weighted fits: weighted KDE density (`test_kde_common`), weighted GLM Newton (weights in `_poisson_optimum64`), weighted GMM M-step (`test_gmm_numerical_hardening`); whole EM loop with encoding refit: **none** | — | yes / doc | A tiny problem where the posterior-weighted refit has a closed form: posterior weights by enumeration, then a weighted KDE. |

### Detector state layouts

| Component | Oracle test(s) | What the oracle is | Read | If none or partial: what's needed |
|---|---|---|---|---|
| NonLocal, sorted | **new** `test_non_local_sorted_spikes_detector_matches_reference[None/2.0]` | full float64 composition | yes | — |
| NonLocal, clusterless | **new** `test_non_local_clusterless_detector_matches_reference[None/2.0]` | full float64 composition | yes | — |
| ContFrag | **new** `test_cont_frag_sorted_spikes_classifier_matches_reference` (sorted); clusterless: none | full float64 composition | yes | clusterless: same frame with `clusterless_kde_log_likelihoods()["non_local"]` |
| NoSpikeContFrag | none | — | grep | Same frame: [No-Spike (1 bin), Continuous, Fragmented]; the helpers extend directly. |
| MultiEnvironment | none | — | grep | Two environments with rectangular Uniform cross-environment blocks (n1×n2) and per-environment encoding. |
| Decoder | none | — | grep | One RandomWalk block; the helpers cover it. |
| Other detector-level tests | `tests/models/test_prediction_precision_benchmark.py` (float64 against float32 using the model's own arrays), golden regression, checkpointed-against-dense, `tests/test_oracle_correctness.py` (ground-truth recovery) | not oracles | yes / grep | — |

## Possible bugs found

None. The package matches the float64 reference within float32 rounding everywhere (numbers above).

## Observations (documentation, not numerics)

1. **Clusterless Local scores each spike at the animal's position at the spike's own time**, with the expected count at the bin-centre position. Sorted Local uses the bin-centre position for both. This is intended, and my first reference got it wrong by up to 0.08 nats in the Local column. Neither `predict_clusterless_kde_log_likelihood` nor `compute_local_log_likelihood` says it ("Compute the log likelihood at the animal's position"). A one-line docstring note would help.
2. **`Environment.get_distances_to_interior_bins` docstring** says it computes "distances from each position to every interior bin center". The grid and track-graph paths actually compute them from the centre of the bin holding the position (`get_bin_ind`, then a bin-to-bin lookup). The Local kernel's docstring in `base._compute_local_position_kernel` implies bin snapping, and the reference follows the code.
3. **`dense_reference` in `tests/transitions/test_transition_operators.py`** is the package's own dense constructor. Its name suggests an independent reference; that is why the structured operators have no independent oracle.

## Concerns

- **Clusterless tolerance** is rtol 5e-5 on probabilities, not 1e-5. It is justified by the KDE estimator's float32 accuracy, and the measured error is 1.8e-5. At 1e-5 the test passes, but at 86% of the tolerance.
- **Mark reference recomputed.** The mark reference q is recomputed from its documented definition (Student-t from the training marks), not read from the detector. If the training-spike selection rules change (for example, encoding support at the edges), the reference must follow. All encoding spikes here are inside the tracked interval.
- **Transposition caught by validation.** A plain transposition is caught by core's row-sum validation, not by the reference comparison. The transposed-and-renormalized variants show the reference catches it on its own as well.
- **Report location.** This report is inside the worktree (untracked), because the write to the shared path was refused.

---

## Round 2: closing the audit's gaps

Status: DONE_WITH_CONCERNS (minor; see "Round 2 concerns")
Branch: `test/end-to-end-detector-oracle` (PR #296), on top of `539a7233`. Not pushed.

Tests only, no `src/` change. Across 4 files: 1,474 lines added, 627 removed; most of the removals are the reference code that moved into the shared module.

### Commits

| Commit | What it does |
|---|---|
| `0e4f4a6f` | Check every inference driver against the detector reference. The reference moves to `tests/models/_detector_reference.py`, and each detector test runs four ways (gaps 1 and 2). |
| `9c8e2c6f` | Test four more detector layouts against the reference: ContFrag clusterless, NoSpikeContFrag, MultiEnvironment and Decoder (gap 3). |
| `c9e65473` | Check the zero-mean random walk on a 2-D grid and a track graph (gap 4). |
| `43cdf4e9` | Test the MRF likelihood in a detector against the reference (gap 5). |
| `5628c334` | Check one EM iteration of a detector against a float64 reference (gap 6). |

### What was added

**Gaps 1 and 2: structured transitions and checkpointed inference.**
- Every detector test in `test_detector_end_to_end_oracle.py` is now parametrized over four modes, `(transition_representation, inference_mode)`:
  - `dense`: dense transitions, dense driver;
  - `dense-checkpointed`: dense transitions, checkpointed driver;
  - `structured`: the block operator's dense view (`LazyDenseTransition`) on the dense driver;
  - `structured-checkpointed`: the `FusedBlockTransition` on the checkpointed driver.
- The checkpointed runs use `chunk_size=3`, so the eight decode bins form three chunks and the replay crosses chunk boundaries.
- Spatial checkpointed output (`result_path=tmp_path`) gives every output the dense run gives.
- The fused operator stores Gaussian blocks under 16 MB dense, from the same entries the dense view uses, so its separable products are never reached on small grids. The structured modes therefore monkeypatch `transition_operators._DENSE_GAUSSIAN_BLOCK_BYTES` to 0, which makes the fused path run `GaussianGridBlock.forward`/`.backward`.
- This checks the structured operator (Identity, Uniform, rank-one fused, and Gaussian blocks, including the mean-step row-normalized walk and the multi-bin Local blocks) against the independent `np.block` reference, not against the package's dense constructor.

**Gap 3: missing layouts.** All are tested in all four modes.
- `ContFragClusterlessClassifier`, on the clusterless KDE reference.
- `NoSpikeContFragSortedSpikesClassifier`, with explicit asymmetric 3×3 transitions and initial conditions.
- `MultiEnvironmentSortedSpikesClassifier`:
  - env1 has six 2 cm bins and is fit on t < 2 s; env2 has four 3 cm bins and is fit on t ≥ 2 s;
  - each environment has its own random walk, and the cross-environment Uniform blocks are rectangular (6×4 and 4×6);
  - each environment's encoding is the KDE weighted by its environment labels;
  - spikes next to the label switch use the documented share-weighted placement (`weighted_encoding_spikes` in the reference).
- `SortedSpikesDecoder`. A one-state decoder returns its state probabilities without the state dimension, so the comparison reshapes them.

**Gap 4: zero-mean random walk on a 2-D grid and a track graph.** Two tests in `tests/transitions/test_random_walk_uniform_density.py`:
- **Open field with a hole (25×25 grid):** `T = diag(d) K diag(d)` found by Sinkhorn balancing (`balanced_kernel`). `K` is the isotropic Gaussian density of the step between the centres of bins on the track.
- **Y track:**
  - Distances come from a networkx Dijkstra graph I build from the track graph's nodes and the bin centres, each placed on its edge at its Euclidean offset from the edge's first node. The package's `distance_between_nodes_` is not used.
  - Each bin's width is its edge's length divided by its number of bins.
  - `T = diag(1/w) · A`, where `A` is the symmetric scaling of `K` whose row and column sums are `w`.
- Measured maximum difference: field 6.7e-13, track 2.9e-13; asserted atol 1e-10. Both sides are float64, and the package stops at a row error of 1e-12.

**Gap 5: MRF predict.**
- The basis cannot be rebuilt independently. The Laplacian eigenvectors have arbitrary signs, so coefficients fit in the package's basis cannot be read in mine without copying its basis.
- So the test uses the closed form instead: unpenalized (`penalty=0`) at full rank (`rank=6`), the MRF's maximum-likelihood rate in each bin is its pixellated spike count over its exposure, which is basis-free.
  - The documented pixellation adds each sample's `dt` to its bin, and splits each spike between its two bracketing samples' bins by its interpolation fraction (`pixellated_rates`).
- The test runs a four-state detector on `sorted_spikes_mrf`:
  - Non-local states score Poisson at those rates.
  - Local scores the rates linearly interpolated between bin centres at the animal's position.
- The encoding spikes add a spike every fourth sample, so every bin has spikes and a finite rate.
- Measured log-likelihood error 2.0e-6; posterior 1.4e-6 relative. Tolerance is the sorted one.

**Gap 6: EM (`tests/models/test_em_reference.py`).**
- **Setup.**
  - The E-step is the reference forward-backward over the whole 4 s recording: 200 bins from `time_edges_from_centers(position_time)`, decoding the encoding spikes.
  - `expected_transitions` gives the per-bin ξ, aggregated by state.
  - Settings: concentration 1.5, stickiness `[2, 1, 3, 0.5]`, no frozen rows, `max_iter=1`.
- **Stationary** (`dense` and `structured`; structured EM accumulates its counts in the checkpointed replay): `(counts + alpha − 1)` normalized by row. Measured 1.9e-8; asserted atol 1e-6. The M-step moves the transitions by up to 0.09.
- **Covariate**, `DiscreteNonStationaryCustom(formula="1 + speed")`:
  - The slopes start at 0, so the E-step is the stationary reference.
  - Each row is minimized with `scipy.optimize` (BFGS, gtol 1e-10) on the documented objective: `−Σ_t (r_t + (α−1)/n)·log p_t + λ|slopes|²`, with `p_t = softmax([X_t β, 0])` and design row `t` for the transition from `t` to `t+1`.
  - Measured 1.1e-6 in probability; asserted atol 1e-5. The tolerance comes from the optimum moving with the float32 responses.
- **Encoding refit:** the place fields equal the sorted KDE weighted by the Local state's smoothed posterior at each sample. That weighting covers the weighted occupancy, the share-weighted spike positions and weights, and the weighted mean rate.
  - Measured 6.9e-7 relative; asserted rtol 1e-5. Unweighted fields differ by 16%.
  - The test ignores the "Final E-step … decreased" warning, because a Local-weighted refit is documented as not being an exact M-step.

### Numbers (package float32 against reference)

All four modes agree with each other to about 1e-7, and every mode stays within the share of the tolerance listed here:

| Test | max abs Δ log lik | max rel posterior (p>1e-3) | marginal LL rel | share of tolerance |
|---|---|---|---|---|
| NonLocal sorted, both Local settings | 1.7e-6 | 2.0e-6 | ≤ 3e-8 | ≤ 0.04 |
| NonLocal clusterless, both Local settings | 1.8e-5 | 1.8e-5 | ≤ 4.9e-7 | ≤ 0.17 |
| ContFrag sorted | 1.7e-6 | 1.5e-6 | ≤ 3.1e-8 | ≤ 0.04 |
| ContFrag clusterless | 1.8e-5 | 1.7e-5 | 4.7e-7 | 0.11 |
| NoSpikeContFrag | 1.7e-6 | 1.7e-6 | ≤ 8.6e-9 | 0.03 |
| MultiEnvironment | 1.3e-6 | 1.4e-6 | ≤ 5.2e-8 | 0.07 |
| Decoder | 1.7e-6 | 1.6e-6 | ≤ 1.9e-8 | 0.04 |
| NonLocal on MRF | 2.0e-6 | 1.4e-6 | 4.0e-8 | 0.07 |

No tolerance was changed: the clusterless and sorted tolerances are those of round 1. **No disagreement beyond rounding, so no possible bugs found.**

**Runtime.** Total for `test_detector_end_to_end_oracle.py` (38 tests), `test_em_reference.py` (4) and `test_random_walk_uniform_density.py` (15, 13 of them already there):
- 20.7 s with the JAX compilation cache off (`NLD_TEST_JAX_CACHE=0`);
- 8.2 s with the cache warm.

The slowest single test takes 1.8 s cold, so nothing is marked `slow`.

### Injected mistakes (each applied to `src/`, the files run, `src/` restored; tree clean afterwards)

| Mistake | Where | Tests that fail | Caught by |
|---|---|---|---|
| Structured predict binds the transposed discrete matrix, rows renormalized | `models/_checkpointed.py` | every `structured-checkpointed` test except Decoder (8) | reference assertion |
| Fused forward uses transposed discrete weights | `FusedBlockTransition.forward` | the same 8 | package check ("products do not apply one transition") |
| Gaussian block forward drops its column scale | `GaussianGridBlock.forward` | 7 `structured-checkpointed` tests (all with a zero-mean walk) | package check |
| Gaussian block entries drop the column scale (dense view) | `GaussianGridBlock.entries` | 7 `structured` tests | package row-sum check |
| Gaussian block backward applies Kᵀ | `GaussianGridBlock.backward` | ContFrag sorted and clusterless `structured-checkpointed` | package row-sum check |
| Checkpointed replay restarts each chunk from the initial distribution | `checkpointed_inference.py` | all 18 checkpointed tests | reference assertion |
| Initial conditions reversed | `_state_space.initial_conditions` | 32 of 37 (every multi-state layout, all modes) | reference assertion |
| Non-Local bins reversed | `base._log_likelihood_rows` | 36 of 37 (every layout, Decoder included) | reference assertion |
| Zero-mean walk row-normalized instead of scaled | `RandomWalk.make_state_transition` | both new random-walk tests | reference assertion |
| Track-graph walk scaled with equal volumes | `_bin_volumes` | track-graph random-walk test | reference assertion |
| MRF/diffusion Local reads the nearest bin | `sorted_spikes_diffusion._local_rates` path | MRF test | reference assertion |
| Pixellation halves each spike's count | `pixellate_interior_fields` | MRF test | reference assertion |
| Stationary M-step adds transposed counts | `estimate_stationary_state_transition_from_counts` | stationary EM, dense and structured | reference assertion |
| Stationary M-step drops the Dirichlet pseudo-counts | same | stationary EM, dense and structured | reference assertion |
| Covariate M-step penalizes the intercept | `_penalty_matrix` | covariate EM | reference assertion |
| Encoding refit weighted by No-Spike instead of Local | `_em_update_encoding_model` | encoding refit | reference assertion |
| Encoding refit without the share-weighted spike placement | `place_encoding_spikes` | encoding refit | reference assertion |

One change made no difference, so it isn't counted: starting the last chunk's backward pass from `filtered[0]` rather than `filtered[-1]`. The smoother takes its last row from the filter itself, so that value is never used.

### Audit rows updated

| Component | Before | Now |
|---|---|---|
| Structured transition operators | self-comparison only | **new** all `structured*` modes in `test_detector_end_to_end_oracle.py`, 1-D grids (Gaussian, Uniform, Identity, rank-one fused, rectangular cross-environment, multi-bin Local). Structured blocks on 2-D grids and track graphs: still only against dense. |
| Checkpointed inference | against dense only | **new** all `*-checkpointed` modes, three-bin chunks |
| RandomWalk, zero mean, 2-D grid | properties only | **new** `test_random_walk_uniform_density.py::test_zero_mean_walk_in_a_field_with_a_hole_is_the_balanced_gaussian` |
| RandomWalk, zero mean, track graph | properties only | **new** `::test_zero_mean_walk_on_a_track_graph_is_the_volume_balanced_gaussian` |
| Sorted MRF predict | none | **new** `test_non_local_detector_with_mrf_likelihood_matches_reference` (unpenalized full-rank closed form; penalized fits still rely on the IRLS/REML reference tests) |
| EM, stationary (dense and structured) | whole-loop check against direct maximization (3 states, no detector) | **new** `test_em_reference.py::test_stationary_m_step_is_the_closed_form_dirichlet_map` (one detector iteration) |
| EM, covariate | M-step only, function level | **new** `::test_covariate_m_step_minimizes_the_documented_objective` (one detector iteration) |
| EM encoding refit | none | **new** `::test_encoding_refit_is_the_local_posterior_weighted_kde` (sorted KDE) |
| NoSpikeContFrag, MultiEnvironment, Decoder, ContFrag clusterless | none | **new** in `test_detector_end_to_end_oracle.py` |

**Still open:**
- the clusterless variants of NoSpikeContFrag, MultiEnvironment and Decoder;
- the clusterless encoding refit;
- covariate transitions on the checkpointed driver;
- structured Gaussian blocks on 2-D grids;
- the clusterless diffusion hand reference still uses the package's heat kernel.

### Round 2 concerns

- **Private constant.** The structured modes monkeypatch a private constant, `transition_operators._DENSE_GAUSSIAN_BLOCK_BYTES`, so that the fused operator's separable Gaussian products run at all on test-sized grids. If it is renamed, `monkeypatch.setattr` raises, so the breakage is loud.
- **Package checks catch some mistakes first.** Several structured-operator mistakes (Gaussian column scale, a plain transposition) trip the package's own row-sum checks before the reference comparison. The transposed-and-renormalized binding shows the reference catches a discrete-weight mistake on its own. There is no stochasticity-preserving mistake in a Gaussian block that would reach the reference.
- **Covariate comparison.** The covariate EM test compares transition probabilities, not coefficients. Its atol is 1e-5, against a measured 1.1e-6, and the tolerance rests on the M-step optimizing float32 responses.
- **MRF covers one case.** The MRF test covers only the unpenalized full-rank fit, the only basis-free closed form.
- **Report location.** This report is still inside the worktree (untracked).
