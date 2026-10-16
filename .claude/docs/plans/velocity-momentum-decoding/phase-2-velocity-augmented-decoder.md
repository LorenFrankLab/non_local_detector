# Phase 2 — Velocity-augmented state in the detector (decoder level)

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D6, D7](designs.md#d6-hidden-layout-in-the-detector)

## Goal

Make the Phase 1 momentum operator usable from the detectors. This phase adds
the public `Momentum` transition and the detector plumbing that lets one
discrete state carry hidden velocity bins: an inference layout alongside
today's output layout, likelihood expansion, driver projections and velocity
outputs. Phase 3 benchmarks this decoder on real geometries, and Phases 5–7
build on its layout attributes, projection hook and result variables, so the
names created here are contracts.

It is validated on simulated data with the simplest model, a single-state
decoder with pooled place fields, from simple to hard:

1. a 1-D linear track (track graph, one edge);
2. a W-track graph (junctions);
3. a 2-D open field.

Existing models stay bitwise unchanged.

## Done when

- A baseline captured before any edit is reproduced bitwise after the change
  for existing models (dense and checkpointed, sorted and clusterless), and
  golden regression and snapshot tests pass with no data update.
- A one-state `Momentum` decoder fits and predicts on grids and track graphs,
  dense and checkpointed agree, and its results carry the velocity posterior
  and physical mental velocity defined in
  [result variables](shared-contracts.md#5-result-variables).
- EM runs on a velocity-augmented model through structured EM, with
  non-decreasing log-likelihood.
- Unsupported configurations (see restrictions below) and a mismatched
  time-bin width raise documented errors before any likelihood work.
- Simulated recovery on the linear track, W-track and open field has been run
  and its measurements recorded, and the `Momentum` defaults are either set
  from the parameter sweep or explicitly kept as placeholders with the reason.
- `docs/velocity_transitions.md`, the README and the CHANGELOG are updated.

## Fixed decisions and constraints

Line numbers below are from commit 9344c321 and drift; locate by symbol name.
D6 and D7 in designs.md are *interface sketches*: the attribute names,
projection interface and invariants are fixed, the internals are yours.

- **Existing models are bitwise unchanged** ([invariant 4](shared-contracts.md#7-invariants)).
  When `not self.has_velocity_.any()`, every inference attribute equals its
  output counterpart and the likelihood expansion is skipped
  (`_likelihood_expand_index_` is None), so existing code paths and results
  are unchanged.
  This is checked against a baseline captured *before* any source edit (see
  step 1 below). No golden or snapshot file is updated without the approval
  process in `CLAUDE.md`.
- **`has_velocity_` decides whether a state is velocity-augmented, never
  `hidden_sizes_ > 1`.** `Momentum(VelocityGrid([[0, 0]]))` has S = 1 but is
  still velocity-augmented, and its velocity posterior must equal the state
  probability, not 0.
- **Dense `_predict` returns joint (inference-layout) arrays.** Dense EM passes
  its causal, predictive and acausal posteriors to
  `_discrete_transition_statistics` (`base.py:3627-3729`) with the interior
  transition, which needs the joint. `predict` applies `HiddenMarginal`
  projections only when building user results.
- **Velocity-augmented models always use structured (checkpointed) EM**
  ([invariant 9](shared-contracts.md#7-invariants)).
  `_choose_em_representation` (`base.py:3267-3304`) keeps the operator when
  `self.has_velocity_.any()` and logs the reason. Dense EM for these models is
  out of scope in this version; revisit only with a measured reason.
- **Projections use reshape-and-sum (or matmul) only, no `segment_sum` and no
  scatter-add** ([invariant 5](shared-contracts.md#7-invariants)).
  Repeated-index accumulation has float32 roundoff that the driver already
  avoids for state marginals (`_sum_state_rows`,
  `checkpointed_inference.py:329-337`), and it is not bitwise repeatable on
  GPU.
- **Projection sources drive the cache and replay decisions.** `cache_rows`
  (`checkpointed_inference.py:771-775`) and the replay's `keep_predictive`
  (`:896-899`) are computed from the union of output names *and projection
  sources* (D7 snippet). Otherwise a `"predictive"` or `"log_likelihood"`
  projection receives `None` on a cached or non-predictive replay (`:879-881`).
- **Time-step check in both `predict` and `estimate_parameters`**
  ([invariant 10](shared-contracts.md#7-invariants)). The drift
  `v * dt` is built with `dt = 1 / sampling_frequency`, so a velocity-augmented
  model must reject a decode bin width (from `uniform_time_edges`,
  `time_edges.py:254`, within that function's tolerance) that differs from it.
  The check is `_DetectorBase._validate_hidden_time_step(time_edges)`, called
  at the start of both `predict` methods and of
  `_DetectorBase.estimate_parameters` (`base.py:3306`, which receives its own
  `time_edges`), before any likelihood or E-step work. Both subclass
  `estimate_parameters` overrides delegate to it (`:5792`, `:6968`). Models
  without a velocity-augmented state accept the same edges.
- **`acausal_mental_velocity` is projected from the joint.** On a track graph
  the `velocity` coordinate is signed speed relative to each bin's edge, so two
  joint posteriors with the same position and signed-speed marginals can have
  opposite physical velocities. The weights are `v_k * graph_bin_tangents(environment)[i]`
  on graphs (D4b), `v_k` on grids (D7). Documentation states that the graph
  `velocity` coordinate is edge-relative and is not a heading.
- **Restrictions**, each raised as `ConfigurationError` with a hint (D6):
  at most one velocity-augmented state (Phase 5 raises this to two); it is not
  Local or No-Spike; `Momentum.direction_coupling` is None (Phase 5 adds the
  others). In the operator builder, `Momentum` off the diagonal, and
  `RandomWalk`/`Identity`/`EmpiricalMovement` blocks touching a hidden state,
  raise `ValueError`. `transition_representation == "dense"` with a hidden
  state raises `ValidationError` naming `"structured"` / `"auto"`, because
  `Momentum` has no dense constructor (contract §1). `most_likely_sequence`
  (`base.py:4057-4150`) raises `NotImplementedError` for hidden states.
- **Contracts created here** (later phases rely on the names):
  [Momentum transition type §1](shared-contracts.md#1-momentum-transition-type),
  [detector layout attributes §3](shared-contracts.md#3-detector-layout-attributes),
  [projection protocol §4](shared-contracts.md#4-projection-protocol) (Phase 7
  adds projections), [result variables §5](shared-contracts.md#5-result-variables).
- **Output layout is unchanged.** `state_ind_` and related attributes keep
  their meaning and all result conversion keeps using them; inference
  attributes are added alongside.

## Context to read

- `src/non_local_detector/models/base.py`:
  - `initialize_state_index` (`:1952-2004`), `initialize_initial_conditions`
    (`:2006-2036`), `initialize_continuous_state_transition` (`:2038-2223`;
    structured path `:2091-2114`);
  - `compute_log_likelihood`, clusterless (`:4960`) and sorted (`:6230`).
    Assembly is at `:5110-5219` and `:6378-6486`, including the cache key at
    `:6400-6405` and the column writes at `:6435-6451`;
  - `_predict` (`:2713-2866`), `_checkpointed_transition_args` (`:2891-2926`),
    `_checkpointed_e_step` (`:2928-2985`), `_predict_checkpointed`
    (`:2987-3181`; output-name mapping `:3100-3112`, driver call `:3154-3176`);
  - EM initial conditions (`:3769-3784`) and `_choose_em_representation`
    (`:3267-3304`);
  - `_convert_results_to_xarray` (`:4367-4551`) and `_label_checkpointed_result`
    (`:170-221`).
- `src/non_local_detector/checkpointed_inference.py:44-54`, `:590-692` and
  `:924-943` (output names, allocation, per-chunk outputs).
- `src/non_local_detector/transition_operators.py:1007-1055`
  (`_structured_block`) and `:1095-1285` (`build_transition_operator`).
- `src/non_local_detector/time_edges.py:254` (`uniform_time_edges`, the
  bin-width tolerance).
- The Phase 1 modules: `velocity.py`, `MomentumBlock`, `simulate/momentum.py`.
- [D6](designs.md#d6-hidden-layout-in-the-detector) (layout attributes and the
  per-consumer table) and [D7](designs.md#d7-driver-projections) (projections,
  cache/replay hook points, detector use, physical mental velocity).

## Suggested approach

You may restructure, rename internals or choose a different method when you
have a reason, as long as the fixed items above hold; record notable
deviations in the PR description. The one ordering requirement is step 1.

1. **Baseline capture, before any source edit.** Write
   `benchmarks/capture_layout_baseline.py`. It fits and predicts
   `NonLocalSortedSpikesDetector`, `NonLocalClusterlessDetector` and
   `ContFragClusterlessClassifier` on the `make_simulated_data` and
   `make_simulated_run_data` simulations, runs dense and checkpointed
   (compact, and spatial with `result_path`) predictions plus 2 EM iterations,
   and saves every output array to an `.npz` in the scratchpad. Run it on the
   unmodified branch and keep the script; validation reruns it after the
   change. Capturing afterwards would compare the change against itself.

2. **The rest, in whatever order suits you:**

   - **`Momentum` class** in `continuous_state_transitions.py`, per contract
     §1. `make_block(environment, time_step)` calls Phase 1's
     `momentum_block`; parameters are validated in `__post_init__`.
   - **Operator builder** (`build_transition_operator`, `_structured_block`).
     Dispatch `Momentum` on the diagonal to `make_block(environment, time_step)`
     via a new `time_step` argument (the detector passes
     `1 / self.sampling_frequency`). A new `velocity_priors` argument carries
     one entry per state (`None` for normal states). Blocks into and out of a
     hidden state use the weighted destination and tiled source vectors from
     the D6 table.
   - **Layout attributes** in `initialize_state_index` (D6), with the
     restriction checks. Grid and track-graph environments are both supported
     (D4 / D4b).
   - **Initial conditions**: `np.kron(prior, position_ic)` for hidden states.
     The prior is explicit (`Momentum.velocity_prior` or
     `default_velocity_prior`), never kernel-derived.
   - **Continuous transitions**: pass `inference_bin_sizes_` and the velocity
     priors to the builder.
   - **Likelihood expansion** in both `compute_log_likelihood` methods: after
     the existing assembly (`:5219`, `:6486`), apply
     `log_likelihood[:, self._likelihood_expand_index_]`, mapping interior
     inference bins to interior output columns. It is None (skipped) without a
     hidden state. The all-missing early return (`:5110`, `:6378`) needs the
     same expansion.
   - **Driver projections** (D7): `HiddenMarginal` and `WeightedSums` in
     `checkpointed_inference.py`, and a `projections` argument covering
     allocation, name validation, per-chunk evaluation, result dims and the
     docstring's output list.
   - **Detector inference paths**: `_predict`, `_checkpointed_transition_args`,
     `_checkpointed_e_step` and `_predict_checkpointed` switch to
     `is_track_interior_inference_bins_` / `inference_state_ind_`. On the
     checkpointed path, posterior → `HiddenMarginal(over="velocity")` and
     velocity posterior → `HiddenMarginal(over="position")`. EM E-steps request
     no spatial projection; they use transition statistics and
     `first_smoothed`, both in the inference layout.
   - **EM initial conditions** (`:3769-3784`): for hidden states, update the
     position part from `first_smoothed` summed over velocity, and keep the
     velocity prior (`kron(prior, position_row / sum)`).
   - **Results** (`_convert_results_to_xarray`, `_label_checkpointed_result`):
     `acausal_velocity_posterior` / `causal_velocity_posterior` with dims
     `(time, velocity_state, velocity_bins)` and coordinates
     `x_velocity`/`y_velocity` (2-D) or `velocity` (1-D signed speed; along the
     edge on a track graph), plus `acausal_mental_velocity` /
     `causal_mental_velocity` (D7). Full semantics: contract §5.

3. **Momentum defaults.** The numeric defaults (persistence 0.98,
   `acceleration_std` 20 cm/s) are placeholders (contract §1). Run the 2-D
   recovery suite over `persistence` ∈ {0.9, 0.95, 0.98, 0.995} ×
   `acceleration_std` ∈ {5, 20, 80} cm/s per step on momentum-generated data.
   Combinations the kernel irreducibility check (invariant 8) rejects are
   recorded as "rejected", not as failures. Set the defaults to the best
   accepted setting and put the sweep table in the docs page. If no setting is
   clearly best, keep the placeholders, say so in the docstring, and report it.

4. **Documentation** (ships with the change):
   - New `docs/velocity_transitions.md`: the model (`v_t`, `x_t` equations);
     the layout; wall rules (reflect/slide/stick, with a diagram of the
     per-axis reset); velocity-space edges; the numerical-diffusion bound; why
     a bin-centre Gaussian with sigma < bin fails (the 0.2 → 0.003 cm
     example); the requirement `time_edges` width = `1/sampling_frequency`;
     the outputs (including that graph `velocity` is edge-relative); and a
     runnable `SortedSpikesDecoder` example with
     `transition_representation="structured"`.
   - README "State Transition Models" (`README.md:171-173`): add `Momentum`.
   - CHANGELOG `[Unreleased]`: bullets for `Momentum`, velocity posteriors and
     driver projections.

### Fixtures

All synthesized and seeded with `np.random.default_rng(seed)`. Reuse
`sorted_sim` and `clusterless_sim` (`tests/models/conftest.py:11-19`) and
`simple_2d_environment` (`tests/conftest.py:137`). Suggested additions to
`tests/models/conftest.py`:

- `momentum_sim_1d`: strip, `sample_from_operator`;
- `graph_momentum_sim_linear` / `graph_momentum_sim_w_track`: track-graph
  environments, `simulate_graph_momentum_trajectory`, realism options on;
- `momentum_sim_2d`: box, `simulate_momentum_trajectory`;
- `diffusion_sim_2d`: the same box with persistence 0 and large
  `acceleration_std`, which gives a diffusion-like path.

## Validation

Test names are suggestions. **Hard** rows are invariants, regression checks or
numerical tolerances: keep them exact. **Target** rows are initial statistical
recovery thresholds chosen to show the model recovers what it simulates; if a
measurement misses, investigate and report the measured value rather than
loosening the threshold (tolerance changes need user approval per
`CLAUDE.md`).

| Behaviour to establish | Evidence | Kind |
| --- | --- | --- |
| Identity layout for existing models | e.g. `tests/models/test_hidden_layout.py::test_identity_layout_attributes`: for `NonLocalSortedSpikesDetector` and `ContFragClusterlessClassifier` on `sorted_sim`/`clusterless_sim`, `inference_*` attributes equal the output ones and `_likelihood_expand_index_` is None. | Hard |
| Existing models bitwise unchanged | Rerun the step-1 baseline script after the change: every saved array is **bitwise** equal (dense and checkpointed, sorted and clusterless). `tests/test_golden_regression.py` and snapshot tests pass with no data update. | Hard |
| Layout attributes for a momentum state | e.g. `test_hidden_layout.py::test_layout_attributes`: one-state decoder with `Momentum` (S = 9) on `simple_2d_environment`: sizes, tiling, `inference_to_output_` and `inference_velocity_` as specified in contract §3. | Hard |
| Restrictions raise | e.g. `test_hidden_layout.py::test_restrictions_raise`: two hidden states, `Momentum` off the diagonal, `RandomWalk` into a hidden state, a non-None `direction_coupling` and dense representation each raise the documented error. | Hard |
| Zero-velocity momentum reduces to a random walk | e.g. `tests/models/test_momentum_decoder.py::test_zero_velocity_equals_random_walk`: `Momentum(VelocityGrid([[0,0]]), position_std=sqrt(6))` decoder vs `RandomWalk(movement_var=6)` decoder (both structured): posteriors equal within float32 rounding (rtol 1e-5); marginal log-likelihood within 1e-4 relative. | Hard |
| Dense and checkpointed agree | e.g. `test_momentum_decoder.py::test_dense_and_checkpointed_agree`: small 1-D momentum decoder, dense `inference_mode` vs `"checkpointed"` (compact, and spatial with `result_path`): posteriors and velocity posteriors equal within 1e-5. | Hard |
| Velocity posterior normalization | e.g. `test_momentum_decoder.py::test_velocity_posterior_sums`: `acausal_velocity_posterior.sum(["velocity_state", "velocity_bins"]) == 1` within 1e-6 (float32) for a one-state decoder; in a two-state model it equals the hidden state's probability. Both hold for `VelocityGrid([[0, 0]])`, whose velocity posterior equals the state probability, not 0. | Hard |
| Mental velocity uses the joint | e.g. `test_momentum_decoder.py::test_mental_velocity_uses_joint`: on a two-edge graph whose edges point in opposite physical directions, two joint posteriors with identical position and signed-speed marginals but opposite physical velocity give `acausal_mental_velocity` of opposite sign, equal to the NumPy reference `sum P(k, i) * v_k * tangent_i`. On a 2-D grid it equals the velocity-marginal mean. | Hard |
| Bin-width check at both entry points | e.g. `test_momentum_decoder.py::test_bin_width_check`: with a bin width ≠ 1/sampling_frequency, `predict` **and** `estimate_parameters` each raise `ValidationError` before any likelihood is computed. A model with no velocity-augmented state accepts the same edges. | Hard |
| EM forced to structured and monotone (`integration`) | e.g. `test_momentum_decoder.py::test_em_runs`: two-state model (Momentum + Uniform fragmented), small enough that `"auto"` would pick dense EM for an equivalent `RandomWalk` model. `estimate_parameters` with `"auto"` selects structured EM (asserted from `em_transition_representation` in the results and the log), completes, has non-decreasing log-likelihood over 3 iterations (existing EM monotonicity helper), and keeps the velocity part of the initial conditions equal to the prior. | Hard |
| Dense `_predict` is joint | e.g. `test_momentum_decoder.py::test_dense_predict_returns_joint`: `_predict` arrays have `is_track_interior_inference_bins_.sum()` columns; `predict` results have the output-layout width plus velocity variables. | Hard |
| Calibration under the exact model (`slow`) | e.g. `tests/models/test_momentum_recovery.py::test_calibration_exact_model_1d`: data from `sample_from_operator` on a 1-D strip (S = 11, 20 place cells, 2,000 rows, 5 seeds): 95% HPD coverage of true position in [0.90, 0.99]; velocity PIT KS p > 0.01 (pooled). | Target |
| Linear-track recovery (`slow`) | e.g. `test_momentum_recovery.py::test_recovery_linear_track`: graph momentum on a 200 cm linear track at 2 cm bins (signed speeds ±{10, 30, 100, 300} cm/s + 0), 40 cells, realism options on (participation 0.5, gain log-std 0.3, overdispersion shape 5), 3,000 rows: velocity-sign accuracy ≥ 0.8 on moving rows after 20 steps; position median error ≤ best `RandomWalk` of 3 variances. | Target |
| W-track junction recovery (`slow`) | e.g. `test_momentum_recovery.py::test_recovery_w_track_junctions`: the same on a W-track graph with trajectories crossing junctions (`simulate_graph_momentum_trajectory`). Posterior on the true arm exceeds 0.5 within 20 steps in ≥ 80% of crossings (target). No mass in gap bins (hard). | Target / Hard |
| Open-field recovery (`slow`) | e.g. `test_momentum_recovery.py::test_recovery_2d_open_field`: continuous-model trajectories in a 100×100 cm box at 4 cm bins, polar grid 8 headings, 60 cells, 3,000 rows: heading argmax accuracy after 20 steps ≥ 3× chance; position median error ≤ best `RandomWalk` of 3 variances. | Target |
| Model selection both ways (`slow`) | e.g. `test_momentum_recovery.py::test_model_selection_both_directions`: 10 seeds; momentum data → momentum marginal LL > best `RandomWalk` in ≥ 9; pure-diffusion data → best `RandomWalk` > momentum in ≥ 9. | Target |
| Projection reference values (`unit`) | e.g. `tests/test_checkpointed_projections.py::test_reference_values`: `HiddenMarginal` (both `over` values) and `WeightedSums` equal float64 NumPy references. Position and velocity marginals of a normalized joint row sum to 1 within 1e-6 in float32 on a 225 × 2,500 joint. A projection over a short last chunk returns only the requested rows. Unknown sources raise. | Hard |
| Every source available on every replay path (`unit`) | e.g. `test_checkpointed_projections.py::test_sources_with_replay_cache`, parametrized over source ∈ {causal, predictive, acausal, log_likelihood} × `replay_cache_bytes` ∈ {0, large}: each projection output is finite and equals the same projection applied to the corresponding full-array output of an uncached run (within 1e-6). No source ever receives `None`. | Hard |
| Projections repeatable | e.g. `test_checkpointed_projections.py::test_repeatable` (CPU always; `gpu` variant marked): two driver runs with projections give bitwise-equal outputs. | Hard |

Slow tests should each finish in under 60 s on CPU. If one cannot, move the
recovery runs to `benchmarks/momentum_recovery.py`, keep one reduced-size seed
in the test suite, and record the full-sweep numbers in
`docs/velocity_transitions.md`.

## Out of scope

- Non-local detector defaults, classes and replay simulation: Phase 6.
- Real geometries, GPU benchmarks and performance optimizations: Phase 3.
- Direction-conditioned place fields and forward/reverse-consistent states:
  Phases 4–5.
- Direction measures: Phase 7. Only the generic `projections` hook is added
  here.
- Viterbi support and EM of velocity parameters:
  [overview non-goals](overview.md#non-goals).
- Dense EM for velocity-augmented models (invariant 9; see fixed decisions).
- Multi-environment momentum models (one momentum state per environment), per
  D6.
- Renaming or restructuring existing `state_ind_` semantics: the output layout
  stays as is so downstream code sees the usual `state_bins` layout.

## Review

Before opening the PR, have an independent reviewer (`code-reviewer` or
equivalent) check the diff, and confirm:

- The fixed decisions above hold and the out-of-scope list is respected.
- Golden regression and snapshot tests pass **without** any data update
  (invariant 4); if anything changes, stop and follow the snapshot approval
  process in `CLAUDE.md`.
- Slow and integration tests are marked; tests exercise the asserted
  behaviour rather than tautologies or mocks (`testing-anti-patterns`).
- User-facing documentation is updated, not deferred.
- Run `scientific-code-change-audit` on the layout and likelihood-expansion
  diff: indexing, tiling and reductions are where silent errors hide.
