# Phase 2 — Velocity-augmented state in the detector (decoder level)

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D6, D7](designs.md#d6-hidden-layout-in-the-detector)

Adds the public `Momentum` transition and the detector plumbing that lets one
discrete state carry hidden velocity bins. This covers the inference layout,
likelihood expansion, driver projections and velocity outputs. The phase is
validated on simulated data with the simplest model, a single-state decoder
with pooled place fields, from simple to hard:

1. a 1-D linear track (track graph, one edge);
2. a W-track graph (junctions);
3. a 2-D open field.

Existing models stay bitwise unchanged.

**Inputs to read first:**

- `src/non_local_detector/models/base.py:1952-2004` (`initialize_state_index`),
  `:2006-2036` (`initialize_initial_conditions`) and `:2038-2223`
  (`initialize_continuous_state_transition`; structured path `:2091-2114`).
- `src/non_local_detector/models/base.py:4960` and `:6230`
  (`compute_log_likelihood`, clusterless and sorted). Assembly is at
  `:5110-5219` and `:6378-6486`, including the cache key at `:6400-6405` and
  the column writes at `:6435-6451`.
- `src/non_local_detector/models/base.py:2713-2866` (`_predict`),
  `:2891-2926` (`_checkpointed_transition_args`), `:2928-2985`
  (`_checkpointed_e_step`) and `:2987-3181` (`_predict_checkpointed`;
  output-name mapping `:3100-3112`, driver call `:3154-3176`).
- `src/non_local_detector/models/base.py:3769-3784` (EM initial conditions)
  and `:3267-3304` (`_choose_em_representation`).
- `src/non_local_detector/models/base.py:4367-4551`
  (`_convert_results_to_xarray`) and `:170-221` (`_label_checkpointed_result`).
- `src/non_local_detector/checkpointed_inference.py:44-54`, `:590-692` and
  `:924-943` (output names, allocation, per-chunk outputs).
- `src/non_local_detector/transition_operators.py:1007-1055`
  (`_structured_block`) and `:1095-1285` (`build_transition_operator`).
- `src/non_local_detector/time_edges.py:254` (`uniform_time_edges`, the
  bin-width tolerance).
- The Phase 1 modules: `velocity.py`, `MomentumBlock`, `simulate/momentum.py`.

**Contracts referenced:**

- [Momentum transition type](shared-contracts.md#1-momentum-transition-type):
  created here.
- [Detector layout attributes](shared-contracts.md#3-detector-layout-attributes):
  created here; later phases rely on the names.
- [Projection protocol](shared-contracts.md#4-projection-protocol): created
  here; Phase 7 adds projections.
- [Result variables](shared-contracts.md#5-result-variables): created here.
- [Invariant 4](shared-contracts.md#7-invariants-do-not-weaken): existing
  models bitwise unchanged.

**Designs referenced:** [D6](designs.md#d6-hidden-layout-in-the-detector),
[D7](designs.md#d7-driver-projections).

## Tasks

- **Baseline capture (before any edit).** Write
  `benchmarks/capture_layout_baseline.py`. It fits and predicts
  `NonLocalSortedSpikesDetector`, `NonLocalClusterlessDetector` and
  `ContFragClusterlessClassifier` on the `make_simulated_data` and
  `make_simulated_run_data` simulations. It runs dense and checkpointed
  (compact, and spatial with `result_path`) predictions, plus 2 EM iterations,
  and saves every output array to an `.npz` in the scratchpad. Run it on the
  unmodified branch and keep the file; the validation slice reruns it after
  the change.
- **`Momentum` class** in `continuous_state_transitions.py`, per contract §1.
  - `make_block(environment, time_step)` calls Phase 1's `momentum_block`.
  - Validate parameters in `__post_init__`.
  - Export from `non_local_detector/__init__.py`.
- **Operator builder.** In `build_transition_operator` and
  `_structured_block`:
  - Dispatch `Momentum` on the diagonal to `make_block(environment,
    1 / sampling_frequency)`. Add a `time_step` argument; the detector passes
    `1 / self.sampling_frequency`.
  - Add a `velocity_priors` argument (one entry per state, `None` for normal
    states).
  - Build blocks into and out of a hidden state with the weighted
    destination and tiled source vectors from the D6 table.
  - Raise `ValueError` for `Momentum` off the diagonal, and for
    `RandomWalk`/`Identity`/`EmpiricalMovement` blocks touching a hidden
    state.
- **Layout attributes** in `initialize_state_index` (D6 code). Add the
  restriction checks, raised as `ConfigurationError` with a hint:
  - at most one hidden state (Phase 5 raises this to two);
  - not Local or No-Spike;
  - `Momentum.direction_coupling` must be None (Phase 5 adds the others).

  Grid and track-graph environments are both supported (D4 / D4b).
- **Initial conditions.** For hidden states, use
  `np.kron(prior, position_ic)` in `initialize_initial_conditions`.
- **Continuous transitions.** In `initialize_continuous_state_transition`,
  pass `inference_bin_sizes_` and the velocity priors. If
  `transition_representation == "dense"` and a hidden state exists, raise
  `ValidationError` naming `"structured"` / `"auto"`.
- **Likelihood expansion.** In both `compute_log_likelihood` methods, after
  the existing assembly (`:5219` and `:6486`), apply
  `log_likelihood[:, self._likelihood_expand_index_]`. The index maps interior
  inference bins to interior output columns; it is the identity (skipped) when
  there is no hidden state. Also expand the all-missing early return
  (`:5110`, `:6378`).
- **Driver projections** (D7).
  - Add `HiddenMarginal` and `WeightedSums` to `checkpointed_inference.py`.
    Use reshape-and-sum only: no `segment_sum` and no scatter-add (invariant 5).
  - Add the `projections` argument: allocation, validation, per-chunk
    evaluation and result dims.
  - Compute `cache_rows` (`:771-775`) and the replay's `keep_predictive`
    (`:896-899`) from the union of output names **and projection sources**
    (D7), so `"predictive"` and `"log_likelihood"` projections never receive
    `None`.
  - Update the docstring's output list.
- **Detector inference paths.** Switch `_predict`,
  `_checkpointed_transition_args`, `_checkpointed_e_step` and
  `_predict_checkpointed` to `is_track_interior_inference_bins_` /
  `inference_state_ind_`.
  - **Dense path.** `_predict` keeps returning **joint (inference-layout)
    arrays**, because dense EM's `_discrete_transition_statistics`
    (`base.py:3627-3729`) needs them. `predict` applies `HiddenMarginal`
    projections only when building user results.
  - **Checkpointed path.** Map user outputs to projections: posterior →
    `HiddenMarginal(over="velocity")`; velocity posterior →
    `HiddenMarginal(over="position")`.
  - **EM representation.** `_choose_em_representation` (`:3267-3304`) always
    keeps the operator (structured, checkpointed EM) when
    `self.has_velocity_.any()`, and logs the reason.
  - **EM initial conditions** (`:3769-3784`). For hidden states, update the
    position part from `first_smoothed` summed over velocity, and keep the
    velocity prior.
- **Results.** In `_convert_results_to_xarray` and
  `_label_checkpointed_result`, add `acausal_velocity_posterior` /
  `causal_velocity_posterior` with dims `(time, velocity_state, velocity_bins)`
  and coordinates `x_velocity`/`y_velocity` (2-D) or `velocity` (1-D signed
  speed; along the edge on a track graph). Also add `acausal_mental_velocity`
  / `causal_mental_velocity` (D7, physical velocity via
  `graph_bin_tangents` on graphs). Document that on graphs the `velocity`
  coordinate is edge-relative and must not be read as a heading. Whether a
  state is velocity-augmented comes from `has_velocity_`, never from
  `hidden_sizes_ > 1`.
- **Inference-entry checks.**
  - Add `_DetectorBase._validate_hidden_time_step(time_edges)` (D6 last row).
    Call it at the start of both `predict` methods and of
    `_DetectorBase.estimate_parameters` (`:3306`); both subclass
    `estimate_parameters` overrides delegate to it (`:5792`, `:6968`).
  - `most_likely_sequence` raises `NotImplementedError` for hidden states.
- **Placeholder defaults.** Run the 2-D recovery suite over `persistence` ∈
  {0.9, 0.95, 0.98, 0.995} × `acceleration_std` ∈ {5, 20, 80} cm/s per step on
  momentum-generated data. Record combinations the kernel irreducibility
  check rejects as "rejected", not as failures. Set the `Momentum` defaults
  to the best accepted setting and record the sweep table in the docs page. If no setting is clearly best, keep
  the placeholders, say so in the docstring, and report it.
- **Documentation:**
  - New `docs/velocity_transitions.md`, covering:
    - the model (`v_t`, `x_t` equations);
    - the layout;
    - wall rules (reflect/slide/stick, with a diagram of the per-axis reset);
    - velocity-space edges;
    - the numerical-diffusion bound;
    - why a bin-centre Gaussian with sigma < bin fails (the 0.2 → 0.003 cm
      example);
    - the requirement `time_edges` width = `1/sampling_frequency`;
    - the outputs;
    - a runnable `SortedSpikesDecoder` example with
      `transition_representation="structured"`.
  - README "State Transition Models" (`README.md:171-173`): add `Momentum`.
  - CHANGELOG `[Unreleased]`: bullets for `Momentum`, velocity posteriors and
    driver projections.

## Deliberately not in this phase

- Non-local detector defaults, classes and replay simulation: Phase 6.
- Real geometries, GPU benchmarks and performance optimizations: Phase 3.
- Direction-conditioned place fields and forward/reverse-consistent states:
  Phases 4–5.
- Direction measures: Phase 7. Only the generic `projections` hook is added here.
- Viterbi support and EM of velocity parameters:
  [overview non-goals](overview.md#non-goals).
- Dense EM for velocity-augmented models. They always use structured EM in
  this version (invariant 9); revisit only with a measured reason.
- Renaming or restructuring existing `state_ind_` semantics. The output layout
  stays as is; inference attributes are added alongside.

## Validation slice

| Test | Asserts |
| --- | --- |
| `tests/models/test_hidden_layout.py::test_identity_layout_attributes` | For `NonLocalSortedSpikesDetector` and `ContFragClusterlessClassifier` on `sorted_sim`/`clusterless_sim`: `inference_*` attributes equal the output ones and `_likelihood_expand_index_` is None. |
| Baseline comparison (manual, before/after) | Run the "Baseline capture" task's script again after the change and compare. Every saved array is **bitwise** equal (dense and checkpointed, sorted and clusterless). Existing golden tests (`tests/test_golden_regression.py`) and snapshot tests pass with no data update. |
| `tests/models/test_hidden_layout.py::test_layout_attributes` | One-state decoder with `Momentum` (S = 9) on `simple_2d_environment`: sizes, tiling, `inference_to_output_` and `inference_velocity_` as specified. |
| `tests/models/test_hidden_layout.py::test_restrictions_raise` | Two hidden states, `Momentum` off the diagonal, `RandomWalk` into a hidden state, a non-None `direction_coupling` and dense representation each raise the documented error. |
| `tests/models/test_momentum_decoder.py::test_zero_velocity_equals_random_walk` | `Momentum(VelocityGrid([[0,0]]), position_std=sqrt(6))` decoder vs `RandomWalk(movement_var=6)` decoder (both structured): posteriors equal within float32 rounding (rtol 1e-5); marginal log-likelihood within 1e-4 relative. |
| `tests/models/test_momentum_decoder.py::test_dense_and_checkpointed_agree` | Small 1-D momentum decoder: dense `inference_mode` vs `"checkpointed"` (compact and spatial with `result_path`) give equal posteriors and velocity posteriors within 1e-5. |
| `tests/models/test_momentum_decoder.py::test_velocity_posterior_sums` | `acausal_velocity_posterior.sum(["velocity_state", "velocity_bins"]) == 1` within 1e-6 (float32) for a one-state decoder. In a two-state model it equals the hidden state's probability. Both hold for the one-bin grid `VelocityGrid([[0, 0]])`, whose velocity posterior must equal the state probability, not 0. |
| `tests/models/test_momentum_decoder.py::test_mental_velocity_uses_joint` | On a two-edge graph whose edges point in opposite physical directions, build two joint posteriors with identical position and signed-speed marginals but opposite physical velocity. `acausal_mental_velocity` differs in sign between them, and equals the NumPy reference `sum P(k, i) * v_k * tangent_i`. On a 2-D grid it equals the velocity-marginal mean. |
| `tests/models/test_momentum_decoder.py::test_bin_width_check` | With a bin width ≠ 1/sampling_frequency, `predict` **and** `estimate_parameters` each raise `ValidationError` before any likelihood is computed. A model with no velocity-augmented state accepts the same edges. |
| `tests/models/test_momentum_decoder.py::test_em_runs` (`integration`) | Two-state model (Momentum + Uniform fragmented) on a model small enough that `"auto"` would pick dense EM for an equivalent `RandomWalk` model. `estimate_parameters` with `"auto"` selects structured EM (asserted from `em_transition_representation` in the results and the log). It completes, the log-likelihood is non-decreasing over 3 iterations (existing EM monotonicity helper), and the velocity part of the initial conditions equals the prior. |
| `tests/models/test_momentum_decoder.py::test_dense_predict_returns_joint` | `_predict` arrays have `is_track_interior_inference_bins_.sum()` columns. `predict` results have the output-layout width plus velocity variables. |
| `tests/models/test_momentum_recovery.py::test_calibration_exact_model_1d` (`slow`) | Data sampled with `sample_from_operator` on a 1-D strip (S = 11, 20 place cells, 2,000 rows, 5 seeds): 95% HPD coverage of true position in [0.90, 0.99]; velocity PIT KS p > 0.01 (pooled). |
| `tests/models/test_momentum_recovery.py::test_recovery_linear_track` (`slow`) | Graph momentum on a 200 cm linear track at 2 cm bins (signed speeds ±{10, 30, 100, 300} cm/s + 0), 40 cells, realism options on (participation 0.5, gain log-std 0.3, overdispersion shape 5), 3,000 rows: velocity-sign accuracy ≥ 0.8 on moving rows after 20 steps; position median error ≤ best `RandomWalk` of 3 variances. |
| `tests/models/test_momentum_recovery.py::test_recovery_w_track_junctions` (`slow`) | The same on a W-track graph with trajectories crossing junctions (`simulate_graph_momentum_trajectory`). Decoded mass follows the true branch after a junction: the posterior on the true arm exceeds 0.5 within 20 steps in ≥ 80% of crossings. No mass in gap bins. |
| `tests/models/test_momentum_recovery.py::test_recovery_2d_open_field` (`slow`) | Continuous-model trajectories in a 100×100 cm box at 4 cm bins, polar grid 8 headings, 60 cells, 3,000 rows: heading argmax accuracy after 20 steps ≥ 3× chance; position median error ≤ best `RandomWalk` of 3 variances. |
| `tests/models/test_momentum_recovery.py::test_model_selection_both_directions` (`slow`) | 10 seeds: momentum data → momentum marginal LL > best `RandomWalk` in ≥ 9; pure-diffusion data → best `RandomWalk` > momentum in ≥ 9. |
| `tests/test_checkpointed_projections.py::test_reference_values` (`unit`) | `HiddenMarginal` (both `over` values) and `WeightedSums` outputs equal float64 NumPy references. Position and velocity marginals of a normalized joint row sum to 1 within 1e-6 in float32 on a 225 × 2,500 joint. A projection over a short last chunk returns only the requested rows. Unknown sources raise. |
| `tests/test_checkpointed_projections.py::test_sources_with_replay_cache` (`unit`, parametrized: source ∈ {causal, predictive, acausal, log_likelihood} × `replay_cache_bytes` ∈ {0, large}) | Each projection output is finite and equals the same projection applied to the corresponding full-array output from a run without caching (within 1e-6). No source ever receives `None`. |
| `tests/test_checkpointed_projections.py::test_repeatable` (`gpu` variant marked; CPU always) | Two runs of the driver with projections give bitwise-equal outputs. |

Slow tests must each finish in under 60 s on CPU. If one cannot, move the
recovery runs to `benchmarks/momentum_recovery.py`, keep one reduced-size
seed in the test suite, and record the full-sweep numbers in
`docs/velocity_transitions.md`.

## Fixtures

All synthesized. Reuse `sorted_sim` and `clusterless_sim`
(`tests/models/conftest.py:11-19`) and `simple_2d_environment`
(`tests/conftest.py:137`). Add to `tests/models/conftest.py`:

- `momentum_sim_1d`: strip, `sample_from_operator`;
- `graph_momentum_sim_linear` / `graph_momentum_sim_w_track`: track-graph
  environments, `simulate_graph_momentum_trajectory`, realism options on;
- `momentum_sim_2d`: box, `simulate_momentum_trajectory`;
- `diffusion_sim_2d`: the same box, with persistence 0 and large
  `acceleration_std`, which gives a diffusion-like path.

All are seeded with `np.random.default_rng(seed)`.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Golden regression and snapshot tests pass **without** any data update (invariant 4); if anything changes, stop and follow the snapshot approval process in `CLAUDE.md`.
- Run `scientific-code-change-audit` on the layout and likelihood-expansion diff: indexing, tiling and reductions are where silent errors hide.
