# Batch K report: closing the remaining oracle-test gaps

Status: DONE_WITH_CONCERNS (minor; see "Concerns")
Branch: `test/oracle-remaining-gaps`, on `d6dbf6db` (origin/main). Not pushed.
Worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-ac7d335c80c763a54`

Tests only, no `src/` change (`git diff d6dbf6db -- src/` is empty). Across 5 files: 701 lines added, 139 removed. Most of the removals are sorted-test setup that moved into helpers shared with the new clusterless tests.

All five items have a test. Nothing was skipped. The only partial item is 4, whose track-graph case does not apply (see below). The package agreed with every reference to within float32 rounding, so **no possible bugs were found**.

## Commits

| Commit | What it does |
|---|---|
| `6e1a1077` | Item 1: the clusterless NoSpikeContFrag, MultiEnvironment and Decoder layouts against the reference, in all four modes. The clusterless KDE reference now takes per-sample weights, bin centres and decoding spikes. The environment switch moves so that one spike falls between samples of the two environments. |
| `9c1883c0` | Item 2: the clusterless encoding refit from one EM iteration. |
| `132de965` | Item 3: covariate discrete transitions in every mode against a reference that applies one matrix per bin. `forward_backward` now takes per-step matrices. `fit_and_predict` is split into `fit_in_mode` and `predict_in_mode`. |
| `8fc636af` | Item 4: the fused three-state operator on a 2-D grid with a hole, against `np.block` / Sinkhorn. `gaussian_step_kernel` and the walk helpers now take N-D centres and a per-axis variance. |
| `4a2dda01` | Item 5: the clusterless diffusion hand reference builds its heat kernel itself, as `scipy.linalg.expm`. |
| `ef0fe56c` | Item 2, faster: the refit test reads the final E-step (`return_outputs="all"`) instead of running a separate predict (3.2 s down to 1.7 s cold). |
| `8cdb1ea8` | Tidy: the covariate test checks its environment's bins, and the 2-D walk uses `MOVEMENT_VAR` instead of a literal 6.0. |

## What was added

### Item 1: clusterless layouts (`tests/models/test_detector_end_to_end_oracle.py`)
- **Tests.** `test_no_spike_cont_frag_clusterless_classifier_matches_reference`, `test_multi_environment_clusterless_classifier_matches_reference` and `test_clusterless_decoder_matches_reference`, each run in all four modes.
- **Shared helpers.** The sorted and clusterless tests of each layout now share one kwargs helper and one reference builder (`_no_spike_cont_frag_kwargs`/`no_spike_cont_frag_reference`, `_multi_environment_kwargs`/`multi_environment_reference`, `_decoder_kwargs`/`assert_decoder_matches_reference`), the way `cont_frag_reference` already was.
- **Weighted clusterless reference.** In `_detector_reference.py`:
  - `clusterless_kde_log_likelihoods(bin_centers, decoding_times, decoding_marks, time_edges, sample_weights)` mirrors `sorted_kde_log_likelihoods`.
  - A new `clusterless_encoding(electrode, sample_weights)` places each encoding spike with `weighted_encoding_spikes`, the documented share-weighted rule, and returns the weighted mean rate.
  - The weights apply to the occupancy KDE, the ground-process KDE and the joint mark KDE (through `encoding_weights`).
  - The mark reference `q(m)` stays unweighted. A detector fits it once, on every training spike of the requested environments (`_fit_mark_reference`), so both environments share it.
- **Docs and code agree.** The rule in `fit_clusterless_kde_encoding_model`'s docstring ("weights … interpolated onto each spike's time … share-weighted mean of their positions") is the rule the code applies, so there was nothing to stop and report.
- **Finding: main's MultiEnvironment test never exercised the share-weighted rule.**
  - With the switch at `POSITION_TIME < 2.0`, no encoding spike falls between samples of different environments.
  - I injected the mistake of always using the interpolated position. Main's sorted MultiEnvironment test passed all 4 modes.
  - The switch is now `< 2.01`, so the spike at 2.011 s has its left sample (2.00 s) in env1 and its right one (2.02 s) in env2. It gets weight 0.45 at 6.0 cm in env1 and weight 0.55 at 6.35 cm in env2.
  - The same injection now fails the sorted and the clusterless MultiEnvironment tests (8 tests) and both EM refit tests.
  - The batch-J report states that the switch spikes use the share-weighted placement. That was true of the reference, but the data never had such a spike.

### Item 2: clusterless encoding refit (`tests/models/test_em_reference.py`)
- **Test:** `test_clusterless_encoding_refit_is_the_local_posterior_weighted_kde`. One `estimate_parameters(max_iter=1, estimate_discrete_transition=False, estimate_encoding_model=True, return_outputs="all")` on a clusterless KDE NonLocal detector, over the 200-bin recording, decoding the encoding spikes.
- **Reference E-step:** the clusterless likelihood of those bins, then `forward_backward`.
- **The weights.** The Local state's smoothed posterior in each decode bin becomes the weight of the position sample at that bin's centre; the bins are centred on the samples. Each spike's weight and position are evaluated at the spike's time by the share-weighted rule, not taken from the bin. The mark reference stays at its initial fit.
- **Comparison.** The final E-step's outputs (log likelihood, all posteriors, marginal) must match `forward_backward` on the weighted reference within `CLUSTERLESS_TOLERANCE`. The weighting moves the reference log likelihood by up to 0.33 nats (Local weights run from 0.35 to 0.73).
- `_settings()` holds the detector settings the sorted and clusterless fits share. `reference_e_step` now takes the log likelihoods.

### Item 3: covariate transitions (`test_detector_end_to_end_oracle.py`)
- **Test:** `test_covariate_transitions_match_reference`, run in all four modes (the brief asked for the two checkpointed ones; the dense two cost about 0.5 s).
- **Model.**
  - A NonLocal sorted detector with `DiscreteNonStationaryCustom(formula="1 + speed")`.
  - After the fit, `discrete_transition_coefficients_` is set to known values: intercepts `log(P[i, j] / P[i, -1])` of `NON_LOCAL_TRANSITIONS` and an asymmetric slope matrix.
  - The predict speed changes every bin (`[0.2, 1.6, 0.1, 2.0, 0.5, 1.8, 0.0, 1.2]`), so every three-bin chunk and every chunk boundary crosses a change.
  - The transitions move by up to 0.53 from the stationary matrix, and by up to 0.51 from one bin to the next.
- **Reference.**
  - `D_t = softmax([b0 + b1 * speed_t, 0])`, the last state being the reference category, as documented in `jax_centered_log_softmax_forward` and as the covariate EM test assumes.
  - The joint matrix `D_t[i, j] * C_ij` applies to the step from bin `t` to `t + 1`. `forward_backward` now accepts `(n_time - 1, n, n)`.

### Item 4: structured Gaussian blocks on a 2-D grid (`tests/transitions/test_random_walk_uniform_density.py`)
- **Test:** `test_fused_operator_on_a_grid_with_a_hole_matches_the_block_reference`, at operator level.
- **Field.** 12 × 10 bins of 2 cm, with a 2 × 2-bin interior obstacle and a masked corner bin.
- **States.**
  - A zero-mean walk with diagonal covariance `diag(4, 9)`: anisotropic and balanced.
  - A walk with a mean step of 1.0 (row-normalized, and shifted along both axes per `K_ij = N(x_j − x_i − mean)`).
  - A uniform state.
  - Identity and uniform off-diagonal blocks.
- **Operator.** `build_transition_operator(...).bind_discrete(P).fused()` under the existing monkeypatch of `_DENSE_GAUSSIAN_BLOCK_BYTES = 0`. The test asserts that both Gaussian blocks stay separable.
- **Checks.**
  - `forward`, `backward` and `pair_products`, once with the bound matrix and once with a per-step override (the covariate path).
  - The reference is `np.block` of the discrete weights times each block, built from its definition on the bins on the track and zero on the hole and corner: `uniform_density_random_walk` (Sinkhorn `balanced_kernel` of the N-D Gaussian), `row_normalized_random_walk`, `uniform_block`, `np.eye`.
  - Inputs are positive, so float32 rounding is relative. `FIELD_RTOL = 1e-6`, against a measured 2.3e-7.
- **Track graph: not applicable.** `_gaussian_block` raises `UnsupportedTransitionError` for a track graph. A track-graph RandomWalk always takes the dense fallback, so there are no structured Gaussian blocks to test there. The batch-J test `test_zero_mean_walk_on_a_track_graph_is_the_volume_balanced_gaussian` already covers the dense track-graph walk.

### Item 5: clusterless diffusion hand reference (`tests/likelihoods/test_clusterless_diffusion.py`)
- **Before.** `_hand_log_likelihood` used the package's `environment_graph` (node order, bin sizes, graph), `cached_eigenbasis`, `connected_component_labels` and `diffuse`.
- **New helper.** `_finite_volume_heat_kernel(env, position_std)` builds the operator from its documented definition:
  - volumes `m` are the bin widths from `place_bin_edges_`;
  - consecutive bins on the track are joined with conductance `1/h`, `h` the distance between their centres. That is the face conductance `A/h` of a 1-D grid (`A = 1`), and the series conductance through the degree-2 vertex of the connected track;
  - bins separated by off-track bins are not joined;
  - the kernel is `scipy.linalg.expm(−t (D − C) M⁻¹)` with `t = σ²/2`;
  - interior bins are taken in flat order rather than from the package's node order.
- **What stays from the package.** The position-to-bin and weight-interpolation helpers (`get_position_at_time`, `interior_bin_indices`, `interpolate_weights_at_spike_times`) are still the package's. They are not part of the heat kernel, which is what this item covers.
- **Measured.**
  - The new kernel equals the package's eigenbasis kernel to 3e-15 on all three fixtures, at σ = 1.5 and 6.
  - The log-likelihood comparisons are unchanged: 3.5e-7 (3-bin), 2.0e-6 (two components) and 3.1e-6 (connected), against the existing atol 1e-5 / rtol 5e-6. The test's stale "measured" comments were updated.
- The old comparison could not catch an operator mistake; this one does (injection 5a below).

## Tests run

| Selection | Result |
|---|---|
| `tests/models/test_detector_end_to_end_oracle.py` | 54 passed (16 new: 12 clusterless layout cases, 4 covariate) |
| `tests/models/test_em_reference.py` | 5 passed (1 new) |
| `tests/transitions/test_random_walk_uniform_density.py` | 16 passed (1 new) |
| `tests/likelihoods/test_clusterless_diffusion.py` (whole file) | 44 passed |
| **All touched files together** | **119 passed** |
| `ruff check src/ tests/`, `ruff format --check src/ tests/`, `mypy` | clean |

The golden regression and stored-artifact tests were not run because `src/` is unchanged.

**Runtime** (all four touched files, 119 tests):
- JAX cache off (`NLD_TEST_JAX_CACHE=0`): 55.8 s, of which the existing diffusion file takes most;
- cache warm: 20.0 s.

The three oracle files alone (75 tests) take 29.7 s cold and 11.8 s warm. Batch J measured 20.7 s and 8.2 s for 57 tests.

**Slowest new tests, cold:**
- clusterless refit: 1.64 s;
- MultiEnvironment sorted [dense]: 1.18 s (existing test, now with the moved switch);
- covariate [structured-checkpointed]: 0.96 s;
- 2-D fused: 0.93 s.

Every new test is under 2 s cold, so none is marked `slow`.

**Memory:** peak RSS of the 119-test process is 2.3 GB.

**Markers:** the new tests follow their files' markers (`integration` module marks in the models files, `unit` in the random-walk file, the diffusion file's existing marks).

## Numbers (package float32 against the float64 reference, maximum over modes)

The share of tolerance is the largest, over every output, of `|Δ| / (atol + rtol·|ref|)` (log likelihood: `|Δ| / tol`; marginal: `rel / rtol`).

| Test | max abs Δ log lik | max rel posterior (p > 1e-3) | marginal LL rel | share of tolerance |
|---|---|---|---|---|
| NoSpikeContFrag clusterless (new) | 1.8e-5 | 1.7e-5 | 4.6e-7 | 0.18 |
| MultiEnvironment clusterless (new) | 1.6e-5 | 1.5e-5 | 3.6e-7 | 0.16 |
| ClusterlessDecoder (new) | 1.8e-5 | 1.9e-5 | 4.8e-7 | 0.19 |
| Covariate transitions, sorted (new) | 1.7e-6 | 1.8e-6 | 1.1e-8 | 0.17 |
| Clusterless encoding refit, 200 bins (new) | 1.1e-5 | 1.4e-5 | 3.9e-8 | 0.13 |
| MultiEnvironment sorted (switch moved) | 2.6e-6 | 1.1e-6 | 5.7e-9 | 0.26 |
| 2-D fused operator (forward/backward/pairs) | n/a | 2.3e-7 relative per product | n/a | 0.23 of `FIELD_RTOL` |
| Diffusion hand reference, 3 fixtures | 3.5e-7 / 2.0e-6 / 3.1e-6 | n/a | n/a | ≤ 0.05 |

The existing tests are unchanged (for example NonLocal clusterless 1.8e-5, share 0.18). The shares here are larger than batch J's because this column includes the log-likelihood share (`1.7e-6 / 1e-5`).

**Tolerances.** Only `FIELD_RTOL` is new, justified in its comment from float32 rounding of positive sums. Every other test reuses `SORTED_TOLERANCE` and `CLUSTERLESS_TOLERANCE`, or the diffusion file's existing tolerances, unchanged.

## Injected mistakes

Each mistake was applied to `src/` by a script that restored the file from memory afterwards. Afterwards `git status` showed only my test edits and `git diff d6dbf6db -- src/` is empty. "Caught by" says whether the reference assertion failed, or a package check failed first.

| # | Mistake | Where | Tests that fail | Caught by |
|---|---|---|---|---|
| 1a | Share-weighted placement dropped (every spike at its interpolated position) | `place_encoding_spikes` | MultiEnvironment sorted and clusterless, all modes (8); both EM refit tests | reference |
| 1a′ | Same mistake, against main's test file | same | none of main's MultiEnvironment tests (0 of 4) | not caught before this batch |
| 1b | No-Spike drops `log q(m)` of each spike | `mark_reference_log_likelihood` | NoSpikeContFrag clusterless, all modes (4) | reference |
| 1c | Clusterless ground intensity not divided by the occupancy | `fit_clusterless_kde_encoding_model` | all 24 clusterless detector tests, ClusterlessDecoder included (4 of them) | reference |
| 1d | Ground-process KDE fitted without weights | same | MultiEnvironment clusterless (4); clusterless EM refit | reference |
| 2a | Encoding refit weighted by No-Spike instead of Local | `_em_update_encoding_model` | sorted and clusterless EM refit | reference |
| 2b | Spike weight and position taken from the nearest sample instead of at the spike's time | `place_encoding_spikes` (`fraction` rounded) | sorted and clusterless EM refit | reference |
| 2c | Mark reference refit with the Local weights | `_refit_encoding_model` (`refit_mark_reference=True`) | clusterless EM refit | reference |
| 3a | Checkpointed forward uses bin `t+1`'s discrete matrix | `checkpointed_inference.py` forward chunk weights | covariate [dense-checkpointed], [structured-checkpointed] | reference |
| 3b | Checkpointed backward uses bin `t+1`'s discrete matrix | same, backward chunk weights | covariate [dense-checkpointed], [structured-checkpointed] | reference |
| 3c | Fused per-step discrete weights transposed, rows renormalized | `FusedBlockTransition._weights` | covariate [structured-checkpointed]; 2-D fused test | package row check (detector); reference (2-D test) |
| 4a | Gaussian block forward drops its column scale | `GaussianGridBlock.forward` | 2-D fused test | reference |
| 4b | Mean step applied with the wrong sign | `_gaussian_block` factors | 2-D fused test | reference |
| 4c | Diagonal covariance averaged over axes | `_gaussian_block` variance | 2-D fused test | reference |
| 4d | Fused forward uses transposed bound discrete weights | `FusedBlockTransition.forward` | 2-D fused test | reference |
| 5a | Track conductance `1/length²` instead of `1/length` | `_center_conductances` | both non-uniform-dV hand tests (max diff 1.06 and 1.10 nats) | reference. **Main's version of the hand reference passed (3 of 3)**, because it used the package's eigenbasis |
| 5b | Heat kernel at `t = σ²` | `_heat_kernel_apply_jit` | all 3 hand tests (both new and main's versions) | reference |

## Skipped or stopped

Nothing was stopped: there was no disagreement beyond rounding and no tolerance change. Item 4's track-graph case does not apply (no structured Gaussian block exists on a track graph).

## Concerns

- **Mode coverage of item 3.** The covariate test runs in all four modes, not just the two checkpointed ones; this is a superset of the request. Injection 3c on the detector is caught first by the package's row check ("transition_operator rows must be probability distributions"); the reference catches it at operator level in the 2-D test.
- **Private attribute.** The covariate test sets `detector.discrete_transition_coefficients_` after the fit. Other tests already do this (`test_predict_covariate_transitions.py`, `test_checkpointed_prediction.py`), but it relies on predict reading that attribute.
- **Item 5 independence is partial by scope.** The heat kernel, volumes and bin order are independent. The binning of positions to interior bins and the interpolation of weights to spike times still use package helpers, as before.
- **Commit split.** The refit test's speed-up is its own commit (`ef0fe56c`) rather than squashed into `9c1883c0`, because interactive rebase is not available here.

## Unrelated issues noticed

- The batch-J report states that MultiEnvironment switch spikes use the share-weighted placement. Main's data had no such spike, so that test did not exercise it (fixed here by moving the switch; see item 1).
- `test_nonuniform_dv_log_likelihood_matches_hand_computation`'s "measured" comment said 2.0e-6; the connected case measures 3.1e-6. The comment is updated; the tolerance is unchanged.
