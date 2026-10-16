# Overview — Scope, dependencies, integration, risks

[← back to PLAN.md](PLAN.md)

All work happens in the worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/velocity-decoding`
on branch `feat/velocity-decoding`, created from `origin/main` at `9344c321`.
Each phase branches from the previous phase's merged result (or from this
branch while earlier PRs are under review) and opens its own PR against `main`.

## Current codebase integration points

Paths are relative to `src/non_local_detector/`. Line numbers are from
`9344c321`.

**Transitions and operators**
- `continuous_state_transitions.py:137-323`: `RandomWalk`, untouched. The new
  `Momentum` class sits beside it.
- `transition_operators.py:106-296`: block types (`UniformBlock`,
  `IdentityBlock`, `GaussianGridBlock`, `DenseBlock`, `RestrictedBlock`).
  `MomentumBlock` is added. `UniformBlock.forward` (`:119-124`) already
  multiplies by destination *values*, which carries the velocity-prior entry
  weights.
- `transition_operators.py:299-521`: `BlockTransitionOperator`, with
  `restricted` (`:343-363`), `pair_products` (`:402-441`) and `fused`
  (`:443-485`). These are unchanged and consume the new block through its
  `forward` and `backward`.
- `transition_operators.py:885-1004`: `_gaussian_block`, reused for the
  optional position blur. Its grid checks (`:894-907`) are reused.
- `transition_operators.py:1007-1055`: `_structured_block`, which dispatches
  `Momentum` and builds hidden-state entry and exit vectors.
- `transition_operators.py:1095-1285`: `build_transition_operator`, which gains
  per-state velocity priors.

**Inference drivers**
- `checkpointed_inference.py:44-54`: the output name sets. `:455-1015` is the
  driver, which gains `projections`. Hooks are at `:602-605`, `:651-692` and
  `:924-943`.
- `checkpointed_inference.py:194-211`: `default_chunk_size`, which sizes from
  the bins passed in (the inference bins).
- `core.py:814-1078`: `chunked_filter_smoother`, dense in-memory only and
  untouched. The detector reduces its outputs afterwards.

**Detector (`models/base.py`)**
- `:1952-2004`: `initialize_state_index`. Adds the inference layout attributes.
- `:2006-2036`: `initialize_initial_conditions`. Velocity prior ⊗ position.
- `:2038-2223`: `initialize_continuous_state_transition`. The structured path
  is at `:2091-2114`; the dense path raises for hidden states.
- `:5168-5219` (clusterless) and `:6435-6486` (sorted): likelihood assembly,
  inside `compute_log_likelihood`. Expand to inference columns once at the end.
- `:2713-2866` `_predict`, `:2891-2926` `_checkpointed_transition_args`,
  `:2928-2985` `_checkpointed_e_step`, `:2987-3181` `_predict_checkpointed`:
  switch to the inference layout and request projections.
- `:3769-3784`: EM initial-conditions update. `:3267-3304`
  `_choose_em_representation`.
- `:4367-4551` `_convert_results_to_xarray` and `:170-221`
  `_label_checkpointed_result`: output layout unchanged; add velocity variables.
- `:4057-4150`: `most_likely_sequence`, which raises for hidden states.

**Models and defaults**
- `models/_defaults.py:124-201` (`non_local_defaults`) and
  `models/non_local_model.py:231-291`, `:417-477`: the pattern for the
  Phase 6 momentum defaults and classes.
- `models/non_local_model.py:24-76`: `_get_conditional_non_local_posterior`
  indexes states 2 and 3 by position. It works unchanged on the output layout.
- `models/cont_frag_model.py:24-47`: `_state_probabilities_from_results`.
  Untouched, since the output layout is unchanged.

**Simulation and analysis**
- `simulate/_common.py:71` and `:109`: N-D place-field rate and Poisson
  helpers, reused. Every existing trajectory or replay generator is 1-D.
- `analysis/distance2D.py:284` (`head_direction_simliarity`) and `:437`
  (`get_velocity`) are reused in Phases 4 and 7. No forward/reverse
  classifier exists today.

**Track graphs and encoding**
- `environment.py:1630-1763` (`get_track_grid`): `place_bin_centers_nodes_df_`
  has one row per bin, sorted by `linear_position` and aligned with
  `place_bin_centers_`, with `edge_id` / `node_id` (gap bins `-1`).
- `likelihoods/diffusion.py:594-685` (`environment_graph`): the interior
  bin-centre adjacency graph of a track graph (junctions linked, gaps
  excluded, cached), reused by the graph drift stencil.
- `likelihoods/sorted_spikes_kde.py:266-452`
  (`fit_sorted_spikes_kde_encoding_model`, `weights` at `:271`, return dict
  at `:443-452`): used by Phase 4 per direction group and by Phase 5's
  encoding fit.

**Tests and benchmarks**
- `tests/conftest.py:137`: `simple_2d_environment` (50×50, 5-unit bins).
- `tests/environment/test_track_graph.py:18` and
  `tests/likelihoods/test_diffusion.py:845`: small graph fixtures.
- Markers are in `pyproject.toml:154-161` (`slow`, `gpu`, `integration`,
  `unit`, `property`, `snapshot`). CI runs plain `pytest`, so slow tests run
  in CI. Keep them under a minute or move them to `benchmarks/`.
- `benchmarks/benchmark_transition_operators.py`: the pattern for the Phase 3
  operator benchmark. `docs/performance_artifacts/em/real-track/README.md`
  shows the real-recording benchmark format.

## Scope and dependency policy

### Goals

- **Velocity-augmented decoding.** A state whose continuous state is
  position × velocity in two representations:
  - **graph-aware 1-D** on linearized tracks: signed speed along edges,
    branching at junctions, rules at dead ends;
  - **2-D grids**: wall rules plus velocity-space boundary rules.
- **Tractability.** It must be usable on full recordings on one A100 through
  the structured operator and checkpointed inference, without materializing
  the joint posterior.
- **Measured encoding structure.** Whether place fields depend on travel
  direction is measured on real running data (Phase 4) before direction is
  built in. If it is, forward- and reverse-consistent states use
  direction-conditioned fields without naming maps (Phase 5).
- **Non-local detector variant.** Momentum replaces Non-Local Continuous;
  Local, No-Spike and Fragmented are unchanged. The part of a theta sweep that
  moves away from the animal counts as non-local (decision recorded in
  [D11](designs.md#d11-theta-sweeps-simulation-and-labels)).
- **Direction measures.** Generalized forward/reverse (experienced flow,
  goal, animal heading, radial) and theta-sweep descriptors.
- **Staged validation, simple to hard.**
  1. Simulated data: 1-D linear track, then W-track graph, then 2-D open
     field. Realistic spiking (participation, gain variability,
     overdispersion) is used throughout.
  2. Simulated spikes on real track geometries and real behavioural paths
     (Jaq W-track, j16 bandit maze), with theta sweeps and hover-and-jump
     events.
  3. Real running data (encoding structure).
  4. Real recordings with the full detector.

### Non-Goals

- Changing any existing transition, likelihood or model default. Existing
  models stay bitwise unchanged.
- Learning the velocity-kernel parameters by EM. Discrete transitions and
  encoding refits keep working under EM.
- Viterbi for velocity-augmented states.
- More than two velocity-augmented states, or momentum in multi-environment
  models. Remote replay of another environment needs the existing
  multi-environment models.
- Journey-conditioned (port-to-port) maps in the decoder. Phase 4 may find
  them ([Q6](#open-questions)); building them in is deferred.
- An animal-centred theta-sweep *state*. Sweeps are handled by the non-local
  decision and *described* in Phase 7.
- Flow-following (direction-biased) *dynamics*. Direction enters only through
  the Phase 5 likelihood coupling and the Phase 7 post-hoc measures.

### Decision log

Decisions that later work relies on. Change one only after asking the user.

| Date | Decision | Reason | Source |
|---|---|---|---|
| 2026-10-16 | Velocity lives inside one discrete state ("velocity-augmented"), not one discrete state per velocity bin | Wall reflection moves mass between velocity bins inside a step, which the existing `w × C` block factorization cannot express. One state also keeps group-level priors, EM and outputs simple. | Design, accepted by user |
| 2026-10-16 | The part of a theta sweep that moves away from the animal counts as non-local; labels are reported by running state, theta phase and distance ahead | Sweeps are non-local content at the theta timescale | User |
| 2026-10-16 | Measure direction dependence of place fields on held-out running spikes before building it in. Never name maps; if direction wins, use forward- and reverse-consistent states. | Inbound/outbound maps are established on linear tracks and the W-track, but not on tracks in general | User |
| 2026-10-16 | Graph-aware 1-D momentum for tracks; 2-D grids for open fields | Both real datasets are tracks with narrow corridors, where 2-D wall reflection is unphysiological | User |
| 2026-10-16 | Additive only; existing models stay bitwise unchanged. Work in a worktree on `feat/velocity-decoding`. | Ongoing analyses depend on current results | User |
| 2026-10-16 | The velocity prior is explicit (uniform by default), and the kernel is checked for irreducibility in float32 | An eigenvector-derived prior gave a (+237.5, 0) cm/s directional bias on a nearly reducible kernel | Code review |
| 2026-10-16 | Velocity-augmented models use structured EM; `_predict` returns joint arrays | Dense EM statistics need the joint posterior | Code review |
| 2026-10-16 | Optional `position_std` blur keeps `RandomWalk` semantics; the no-wall-crossing guarantee covers the drift | It preserves the parity tests against today's detector. Blur is off by default and unused on graphs. | Code review |

### Dependency policy

No new runtime dependencies. Everything uses NumPy, SciPy and JAX, which are
already required.

## Tractability

Notation: `n` = interior position bins, `S` = velocity bins, `N = S·n`
(inference bins of the velocity-augmented state), `R` = decode rows
(709,319 for the 23.6-min j16 run at 500 Hz).

| Quantity | Formula | 2 cm open field, n = 2,500 |
|---|---|---|
| Dense float32 transition | `4 N²` bytes | S = 9: 2.0 GB; S = 25: 15.6 GB; S = 225: 1.3 TB, which is why the structured block is required |
| Velocity mixing per step | `S² n` MAC | S = 25: 1.6 M; S = 225: 127 M |
| Drift gathers per step | `n_substeps · N · E_in` | S = 25, E_in ≈ 10: 0.6 M |
| Likelihood chunk row | `4 N` bytes | S = 25: 250 kB, so about 1,070 rows per 256 MiB chunk |
| Full joint posterior | `4 R N` bytes | S = 25: 177 GB, so never stored |
| Position-marginal output | `4 R n` bytes | 7.1 GB, same as today's 2-D output |

Graph-aware 1-D is far cheaper. The j16 linearized track has 514 bins (498
interior) at 2 cm (`docs/performance_artifacts/em/real-track/README.md`).
With S = 21 signed speeds that is about 10.5 k inference bins. A dense
float32 transition is then about 0.44 GB, small enough for dense reference
checks in tests. Direction coupling (Phase 5) multiplies likelihood work by
`G + 1` (3 on graphs).

These are estimates. Phase 3 measures the real numbers: per-step time, compile
time, device peak and the bin counts of the real geometries. Two scaling
hazards have measurement-based triggers in Phase 3:

1. **Likelihood tiling.** A tiled likelihood scales with `S`, so chunks
   shrink to about 120 rows at S = 225.
2. **Full-grid overhead.** The `RestrictedBlock` scatter/gather
   (`transition_operators.py:271-289`) runs over the full grid. Narrow mazes
   have mostly exterior bins.

Hardware: breeze and zephyr each have 10× A100 80 GB, shared. Pick a free GPU
with `nvidia-smi` and pin it with `CUDA_VISIBLE_DEVICES`. See
[appendix](appendix.md#gpu-hosts).

## Metrics

Correctness items are hard requirements. The statistical numbers below are
initial targets chosen to show the method works: a missed target is a finding
to investigate and report, not a test to loosen. See "Thresholds" in
[PLAN.md](PLAN.md#how-to-work-with-this-plan).

- **Correctness.** The invariants in
  [shared-contracts §7](shared-contracts.md#7-invariants) are
  tested. Existing golden and snapshot tests pass unchanged.
- **Calibration.** On data sampled from the exact grid model, 95% highest
  posterior density regions cover the true position in 0.90–0.99 of rows.
  Velocity-bin PIT histograms are flat (KS p > 0.01 over pooled seeds).
- **Recovery** on continuous-model simulations with the realism options on:
  - Heading argmax accuracy (2-D) is at least 3× chance, and direction-sign
    accuracy (graphs) at least 0.8, once a trajectory has run for 20 steps.
  - The momentum model's position error is no worse than the best of three
    `RandomWalk` variances.
  - On graphs, decoded mass follows the true branch after junctions.
- **Model selection in both directions.**
  - Momentum-generated data: the momentum model has higher marginal
    log-likelihood than the best random walk in at least 9/10 seeds.
  - Diffusion-generated data: the reverse holds in at least 9/10 seeds.
- **Encoding structure.** Phase 4 detects simulated directional fields and
  does not flag pooled ones (≤ 10% of cells).
- **Detector.** On simulated replay sessions:
  - immobility rows: per-row classification (Local / Non-Local / No-Spike)
    matches today's detector within 2 percentage points on non-momentum
    events and improves on momentum events;
  - running rows: non-local recall for sweep segments beyond 20 cm ahead is
    at least today's.
- **Real data.** Decoded mental velocity during running shows
  theta-sequence structure (cycle-averaged agreement with the animal, forward
  sweeps resetting at a consistent theta phase) beyond the per-cycle random-phase-offset
  control.
- **Tractability.** These are targets, to be measured in Phase 3: S = 25 on
  the j16 run predicts in ≤ 15 min warm and fits in ≤ 40 GB device memory on
  one A100. If a target is missed, report the measurement instead of tuning
  the test.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Momentum not identifiable on a grid. A bin-centre Gaussian with sigma ≥ bin hides the drift. | Multilinear drift (D4) adds at most bin²/4 per sub-step. Phase 2 tests model selection in both directions. |
| Numerical diffusion accumulates as `n·f(1-f)·bin²` | Report it in the docs. Phase 3 measures position-error growth along long trajectories for 2 cm vs 4 cm bins. |
| Narrow corridors (6.5 cm hallways in the bandit maze) make 2-D reflection bounce | Graph-aware 1-D momentum is the planned representation for tracks. Phase 3 compares it with 2-D (reflect, slide, stick) on the real geometries. |
| Simulations too optimistic (all cells fire, Poisson, constant rates) | Realism options (participation, gain variability, overdispersion) are on in recovery tests. A test without them must say so in its name. |
| Direction built in where fields are not directional, or reverse replay penalized | Phase 4 measures direction dependence on held-out running spikes first. Phase 5 keeps forward- and reverse-consistent states both present, and is skipped if direction does not win. |
| Theta sweeps relabel running time as non-local | This is intended (decision in D11). Labels are reported by running state, theta phase and distance ahead, so the change is measured rather than hidden. |
| Hover-and-jump replay mistaken for smooth momentum | Hover-and-jump events are in the Phase 6 simulator. Identifiability is measured, not assumed; Phase 8 inspects decoded-speed spectra. |
| Likelihood tiling memory at large S | Phase 3 trigger: if chunk rows < 500 at the chosen S, implement a broadcast-aware likelihood expansion. |
| Compile time grows with S | No per-velocity Python loops in jitted code: one matmul plus `n_substeps` gathers. Phase 3 records compile time. |
| GPU nondeterminism or float32 accumulation error in operators and projections | Gathers, reshape-reductions and matmuls only; no `segment_sum` or scatter-add (invariant 5). Repeatability is tested. |
| Near-reducible velocity kernel creates absorbing rows and an arbitrary, directionally biased prior | Explicit uniform default prior; float32 irreducibility check in the kernel builder (invariant 8). The rejected 33-bin configuration is a regression test. |
| Diagonal moves cut through one-bin diagonal barriers | No-corner-cutting reachability rule (invariant 7) with a regression test |
| EM or projections read the wrong layout | `_predict` returns joint arrays; velocity-augmented models always use structured EM (invariant 9). Projection sources drive replay and cache decisions, tested per source. |
| Model trained or decoded at a bin width different from the one its drift assumes | Shared time-step check in `predict` and `estimate_parameters` (invariant 10) |
| Polar-grid density bias in the velocity kernel | Phase 2 measures heading and speed recovery for polar vs Cartesian grids and records the result. |
| Changing existing results | Invariant 4. The identity layout is tested bitwise. |

## Rollout Strategy

Additive and opt-in. `Momentum`, the velocity-grid helpers, the momentum
detector classes and the direction measures are new public API. Nothing
changes for users who don't use them. Each phase updates `CHANGELOG.md` under
`[Unreleased]` and documents its public API. No deprecations are needed.

## Open Questions

1. **Default velocity grid and kernel for non-local momentum.** Current best
   answer: log-spaced speeds from about 2.5 to 1,280 cm/s plus zero. On 2-D,
   use a heading count that is a multiple of 4 and contains the arm angles
   (12 for the bandit maze). The placeholder kernel (persistence 0.98,
   acceleration_std 20 cm/s) is rejected as reducible on coarse speed grids,
   so the final defaults need a larger acceleration_std or
   `redraw_probability > 0`. Phase 3 measures; Phase 6 sets the detector
   defaults.
2. **Default wall and dead-end rules, and branch weights.** Current best
   answer: reflect (2-D), reflect (graph dead ends), uniform branches. Phase 3
   decides them on the real geometries.
3. **Representation per geometry.** Resolved to *planned*: graph-aware 1-D
   for both tracks, 2-D for open fields. Phase 3 confirms with the 1-D vs 2-D
   comparison.
4. **Should Local → Momentum entry be centred on the animal** (replay launched
   from the current location)? This needs a time-varying entry block, which
   does not exist yet. Deferred. Trigger: the `event_start_distance` measured
   in Phases 6 and 8 shows most momentum events start within 20 cm of the
   animal.
5. **Learning ρ and acceleration_std by EM.** Deferred. Trigger: Phase 8 shows
   that results change materially across a 2× range of the persistence
   timescale or of acceleration_std.
6. **Journey-conditioned maps on the bandit task.** Deferred. Trigger: Phase 4
   finds port-to-port (journey) fields beat direction-conditioned fields on
   held-out running spikes.
7. **Theta-phase-dependent velocity dynamics** (persistent within a cycle,
   reset between cycles). Deferred. Trigger: Phase 8 finds forward sweeps that
   reset at a consistent theta phase, and the stationary kernel fits them
   poorly (sweep length or reset timing biased versus the per-cycle random-phase-offset
   control).
8. **Wall-respecting position blur** (nearest-neighbour diffusion on the
   interior adjacency, instead of the `RandomWalk`-equivalent masked
   Gaussian). Deferred. Trigger: Phase 3 or 6 finds that a non-zero
   `position_std` improves fit or recovery on a geometry with internal walls.

## Estimated Effort

About 6,000–7,500 LOC including tests:

| Phase | LOC |
|---|---|
| 1 | about 1,200 (grid and graph stencils, operator, simulators, tests) |
| 2 | about 1,500 (detector layout, driver projections, outputs, tests, docs) |
| 3 | about 600 (exports, benchmarks, scripts, possible optimizations) |
| 4 | about 600 (encoding-structure helpers, comparison script, tests, report) |
| 5 | about 700 (direction-group encoding, coupled likelihood, two-state layout, tests); 0 if skipped |
| 6 | about 900 (defaults, classes, replay simulator with theta and hover-and-jump, tests) |
| 7 | about 900 (measures, sweep descriptors, tests) |
| 8 | about 500 (analysis scripts and report, no core changes expected) |
