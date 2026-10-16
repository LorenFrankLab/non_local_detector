# Phase 1 — Velocity grids, momentum operator and simulators

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D2-D5, D8](designs.md#d2-velocity-grids)

## Goal

Build and test the numerical core of velocity-augmented decoding, with no
detector changes:

- velocity grids and the velocity kernel;
- the drift stencil for 2-D grids, with wall rules;
- the drift stencil for linearized track graphs, with junction branching and
  dead ends;
- the `MomentumBlock` transition operator;
- simulators.

The operator is exercised directly through the existing checkpointed driver
on small 1-D, track-graph and 2-D problems. Phase 2 wires `MomentumBlock`
into the detector through `_structured_block`, and Phases 2, 3 and 6 use the
simulators for recovery tests. Shipping the core first means Phase 2's layout
refactor is reviewed against an operator already known to be correct.

## Done when

- `src/non_local_detector/velocity.py` provides the
  [velocity grid API](shared-contracts.md#2-velocity-grid-api) plus
  `graph_min_spacing` and `check_reflection_closure`, with the behaviour of
  designs D2–D4b, exported from the package.
- `momentum_block(...)` builds a `MomentumBlock` on 1-D strips, 2-D grids
  and track graphs. Tests evidence invariants 1–3 and 5–8. The block runs
  unchanged inside `BlockTransitionOperator` and through
  `checkpointed_forward_backward`, matching `core.chunked_filter_smoother` on
  its dense matrix.
- The four code-review regressions (see [Validation](#regression-cases))
  are tests and pass.
- `simulate/momentum.py` provides the D8 items 1–3 simulators. They are
  deterministic given `rng`, and their statistical checks pass.
- A CPU forward + backward benchmark baseline exists for Phase 3.
- Public docstrings and the `CHANGELOG.md` entry ship in the same PR.
  Existing transition types and `_structured_block` are unchanged.

## Fixed decisions and constraints

- **D2, D3, D4 and D4b are verified reference implementations.** Their code
  was executed on test geometries during review. Port it with its semantics
  intact. If you find a bug, fix it with a test and note it in the PR.
  **D5 and D8 are interface sketches**: the signatures, invariants and listed
  behaviours are fixed, and the internals are yours.
- **Builder signature.** Phase 2's `_structured_block` calls it:

  ```python
  def momentum_block(environment, velocity_grid, time_step, *, persistence,
                     acceleration_std, redraw_probability=0.0,
                     velocity_prior=None, boundary="reflect",
                     dead_end="reflect", branch_weights=None,
                     position_std=None) -> MomentumBlock
  ```

- **Dispatch.**
  - If `environment.track_graph` is set, use
    `graph_drift_stencil(..., dead_end=dead_end, branch_weights=branch_weights)`
    with `ceil(max |v| dt / graph_min_spacing(environment))` sub-steps.
    `boundary` is ignored.
  - Otherwise require a complete canonical Cartesian grid, using the same
    checks as `_gaussian_block`. Use `drift_stencil(..., boundary=boundary)`
    with sub-steps from the bin size. `dead_end` and `branch_weights` are
    ignored.
  - Sub-stepping keeps each move at most one bin per axis, and each graph
    branch fraction at most 1. That is what stops drift crossing a one-bin
    wall.
- **Rejections.** Raise `UnsupportedTransitionError` for:
  - a non-canonical or incomplete grid;
  - `position_std` on a track graph, because graph blur would need graph
    distances and non-zero |v| already spreads mass;
  - more than 2 dimensions.

  Track graphs are supported, not rejected.
- **Explicit velocity prior.** `default_velocity_prior` is uniform. There is
  no eigenvector-based stationary prior. On a nearly reducible kernel an
  eigensolver returns an arbitrary vector from a degenerate eigenspace. With
  the provisional 33-bin grid that gave a prior mean of (+237.5, 0) cm/s
  (D3). `velocity_transition_matrix` checks irreducibility in float32 and
  raises if the check fails.
- **Reflection closure.** `check_reflection_closure(grid)` calls
  `grid.index_of` on each per-axis negation. It raises `ValueError` naming
  the fix (for a polar grid, `n_headings % 4 == 0`), because `reflect` sends
  mass to the negated velocity bin.
- **No corner cutting.** `drift_stencil` uses the `_is_reachable` rule: a
  move that changes more than one axis needs every intermediate bin interior.
  With destination-only checks, mass passed through a one-bin diagonal
  barrier; review reproduced this.
- **Gathers and float64 checks.**
  - Forward and backward gather from padded in/out tables built from the
    summed COO stencil. They use no scatter-add and no `segment_sum`
    (invariant 5). Scatter-add is not bitwise reproducible on GPU, and the
    checkpointed driver recomputes forward passes during replay.
  - `_numpy_forward` (float64) is the reference implementation and backs
    `entries` and `to_dense`.
  - The builder runs the float64 interior row-sum check (invariant 1, 1e-12).
- **The optional blur has `RandomWalk` semantics.** `position_std` calls
  `_gaussian_block` and can cross walls thinner than about 2σ. The
  no-wall-crossing guarantee therefore covers the drift only (D5 step 5,
  invariant 7). The docstring says so.
- **Simulated spike times** are the bin centre plus `U(-dt/2, dt/2)`, not
  `[t, t+dt)`. Decode bins from `time_edges_from_centers` are centred on
  samples, so uncentred spikes produce a false recovery bias.
- **Simulators** take `rng: np.random.Generator` and are deterministic given
  it ([contracts §6](shared-contracts.md#6-simulator-api)).
- **Synthetic data only.** This phase uses no real data.
- The invariants are in [shared-contracts §7](shared-contracts.md#7-invariants).
  This phase establishes 1–3 and 5–8.

## Context to read

Line numbers are from commit 9344c321 and drift; locate by symbol name.

- `src/non_local_detector/transition_operators.py`:
  - `:32-54` `_register_operator`: the pytree registration every block uses.
  - `:106-296` existing block types: the `forward`/`backward`/`entries`
    conventions, and `_nan_result` (`:81-83`).
  - `:885-1004` `_gaussian_block`: its canonical-grid checks (`:894-907`)
    are reused, and it is called for the optional blur.
  - `:299-441` `BlockTransitionOperator` (`forward`, `backward`,
    `restricted`, `pair_products`): it must accept the new block unchanged.
- `src/non_local_detector/checkpointed_inference.py:455-560`: the driver
  signature and operator contract. `transition_operator` is a registered
  pytree with `forward(p, w)` / `backward(v, w)`; see `:622-650`.
- `src/non_local_detector/simulate/_common.py:71-145`: N-D place-field rate
  and Poisson helpers to reuse.
- `src/non_local_detector/likelihoods/diffusion.py:594-685`
  (`environment_graph`): the interior bin-centre graph of a track graph,
  reused by the graph stencil.
- `src/non_local_detector/environment.py:1630-1763` (`get_track_grid`): how
  `place_bin_centers_nodes_df_` (columns `edge_id`, `node_id`,
  `linear_position`; gap bins have `edge_id == -1`) aligns with
  `place_bin_centers_`.
- `src/non_local_detector/tests/conftest.py`: `simple_2d_environment`
  (`:137`), and the probability and stochastic-matrix assertion helpers at
  `:282-464`.
- Designs: [D2](designs.md#d2-velocity-grids),
  [D3](designs.md#d3-velocity-transition-kernel),
  [D4](designs.md#d4-drift-stencil-and-wall-rules),
  [D4b](designs.md#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph),
  [D5](designs.md#d5-momentumblock-operator) and
  [D8 items 1–3](designs.md#d8-simulators).
- Contracts: [velocity grid API](shared-contracts.md#2-velocity-grid-api)
  (created here) and [simulator API](shared-contracts.md#6-simulator-api).
  The simulator API is created here except `simulate_replay_session`, which
  is Phase 6.

## Suggested approach

You may restructure, rename private helpers, reorder the work or choose a
different method when you have a reason, as long as the fixed items above
hold. Record notable deviations in the PR description.

- **`velocity.py`:**
  - `VelocityGrid` and the three grid builders;
  - `velocity_transition_matrix` and `default_velocity_prior`;
  - `drift_stencil`;
  - `check_reflection_closure`.

  Port these from D2–D4. The operator and simulators depend on this module,
  so building and testing it first is natural.
- **Graph stencil.** `graph_drift_stencil`, `graph_min_spacing` and
  `behavioral_branch_weights` go in `velocity.py`, following D4b. D4b
  covers:
  - per-branch fractions;
  - dead-end spacing from geometry, never a constant;
  - missing branch-weight keys meaning uniform.

  `behavioral_branch_weights` is first used on real geometries in Phase 3.
- **`MomentumBlock` and `momentum_block`** go in `transition_operators.py`,
  following D5:
  - The step is `T = M · D^n_substeps · B`.
  - Internally the block uses the interior-compressed layout
    (`S * n_interior`). Its external shape stays `(S * n_full,) * 2`, so
    `state_sizes` and `restricted()` keep their meaning.
- **`simulate/momentum.py`**, D8 items 1–3, exported from
  `simulate/__init__.py`:
  - `simulate_momentum_trajectory`;
  - `simulate_graph_momentum_trajectory`;
  - `sample_from_operator`;
  - `simulate_place_cells`;
  - `simulate_spikes_at_positions`. It has four realism options:
    participation, lognormal rate gain, gamma-Poisson overdispersion and
    direction-tuned fields.
- **Benchmark baseline.** Time one forward + backward for S ∈ {9, 25} on a
  50×50 grid on CPU, as the baseline for Phase 3. Phase 3 extends
  `benchmarks/benchmark_momentum_block.py`, so a new file with that name, in
  the style of `benchmarks/benchmark_transition_operators.py`, is the simplest
  handoff. Extending the existing file also works.
- **Documentation.**
  - Public docstrings explain:
    - the wall rules;
    - the sub-step rule;
    - the bin²/4 per-sub-step numerical-diffusion bound;
    - the blur exception above.
  - `CHANGELOG.md` `[Unreleased]` gets a new "Velocity-augmented
    transitions" section. One bullet covers the grid, kernel and stencil
    helpers and the momentum simulators. It marks them as building blocks
    and says detector support follows.
  - `docs/velocity_transitions.md` is Phase 2.

## Validation

Put new tests under `src/non_local_detector/tests/transitions/`, and the
simulator tests under `src/non_local_detector/tests/`. Mark them `unit`
unless noted. Keep each test under about 5 s on CPU, because CI runs plain
`pytest`, including slow tests. Test names are suggestions.

**Threshold kinds.**

- *Hard* thresholds stay exact: invariants, regressions and bitwise equality.
- *Target* thresholds are initial statistical targets: chi-square p, ±SE and
  ±% bounds. If a measured value misses a target, investigate and report the
  measurement. Do not loosen the threshold silently: tolerance changes need
  user approval (CLAUDE.md).

### Regression cases

These reproduce bugs found in code review. They are hard requirements: keep
the geometries and numbers as given. Where it is cheap, confirm that each
test fails under the old rule.

| Behaviour | Evidence (suggested test) |
| --- | --- |
| No corner cutting through a diagonal barrier | `test_momentum_block.py::test_no_corner_cutting_diagonal_barrier`. Setup: 5×5 grid, blocked bins on `i + j = 3`, velocity (1, 1) per step from (1, 1). For every boundary mode, zero mass crosses the barrier and rows stay stochastic. Under `reflect`, the mass stays at (1, 1) with velocity (−1, −1). The property test repeats this with random diagonal barriers. Old rule: destination-only checks let all the mass through. |
| Reducible velocity kernel is rejected | `test_velocity_grid.py::test_kernel_rejects_reducible_float32`. Setup: the provisional 33-bin polar grid (8 headings × {25, 100, 400, 1000} cm/s + stationary), persistence 0.98, acceleration_std 20. It raises `ValueError` reporting 17 groups and the 19.1 cm/s spacing. The same grid with `redraw_probability=0.01` is accepted. |
| Branch-weighted displacement is exact | `test_graph_stencil.py::test_branch_weighted_mean_displacement`. Setup: a fitted Y-track with unequal edge lengths (7, 9 and 12 cm at 2 cm bins) and 9:1 branch weights at the junction. The mean path displacement from the junction-end bin equals speed × dt within 1e-12. The old unweighted-mean-spacing rule gave 0.1956 cm instead of 0.2 cm. Branch-weight keys absent from the dict mean uniform. |
| High speeds build at dead ends | `test_graph_stencil.py::test_high_speed_dead_ends`. Setup: 1,280 cm/s at 500 Hz on 2 cm bins. It builds with ceil(max speed × dt / `graph_min_spacing`) sub-steps (two here) for every dead-end rule. Rows stay stochastic and non-negative. The old 1.0 dead-end spacing raised "exceeds one bin" here. |

### Behaviour

| Behaviour | Evidence (suggested test) | Kind |
| --- | --- | --- |
| Grid builders | `test_velocity_grid.py::test_builders_shapes_and_zero`. Each builder has exactly one zero row. Polar size is `1 + len(speeds)*n_headings`. Cartesian drops corners with speed above `max_speed`. | Hard |
| Reflection closure check | `test_reflection_closure`. A polar grid with `n_headings` 8 passes, and 6 raises with the fix in the message. Odd Cartesian grids pass. | Hard |
| Velocity kernel | `test_velocity_kernel_rows_and_edges`. `A` is row-stochastic. Rows at the edge of the velocity grid renormalize, so no mass is lost. `redraw_probability=1` gives rows equal to the prior. | Hard |
| Default prior and kernel symmetry | `test_default_prior_symmetric`, for signed-speed, polar (n_headings 8 and 16) and Cartesian grids. `default_velocity_prior(grid) @ grid.velocities == 0` within 1e-12. `A[np.ix_(p, p)] == A` for the axis-reflection permutations `p`, and for the 90° rotation on polar grids. | Hard |
| Stochastic rows (inv. 1) | `test_momentum_block.py::test_rows_sum_to_one`, parametrized over 1-D/2-D × reflect/slide/stick × with/without blur. `to_dense()` interior rows sum to 1 ± 1e-12 in float64. Exterior rows and columns are 0. | Hard |
| Open-space drift moments (inv. 3) | `test_open_space_mean_and_variance`, on interior sources whose stencil stays interior. The mean displacement per velocity bin equals `v·dt` within 1e-10. The per-axis variance equals `n_substeps·f(1-f)·bin²`. | Hard |
| Forward/backward are transposes (inv. 2) | `test_forward_backward_match_dense`, with random `p` and `v`. `forward(p) ≈ p @ dense` and `backward(v) ≈ dense @ v`, rtol 1e-5 in float32 against the float64 dense reference. The identity `u·(Tv) = (uT)·v` holds within 1e-5. | Hard |
| Reflection (inv. 6) | `test_reflection_flips_velocity`, on a 1-D strip with a wall. Mass in a velocity bin moving into the wall ends at the same position with the negated velocity. Total mass is unchanged. | Hard |
| Slide and stick | `test_slide_and_stick`. Slide maps to `nearest(v with blocked axes zeroed)`. Stick keeps `k`. Both conserve mass. | Hard |
| Sub-steps stop wall crossing (inv. 7) | `test_substeps_prevent_wall_crossing`. Setup: a one-bin-thick wall between two open regions, with speed × dt = 1.8 bins. No mass reaches the far side after one step. | Hard |
| Holes and corners | `test_holes_and_corners`, on a grid with an interior hole and an L-shaped corner. Rows are stochastic. The equal split between two minimal fixes is symmetric when the geometry is mirrored. | Hard |
| Composes with existing operators | `test_inside_block_operator`. Build a `BlockTransitionOperator` with blocks `[[MomentumBlock]]` and apply `.restricted(mask).fused()`. Forward, backward and `pair_products` match a dense reference. | Hard |
| Bitwise repeatable (inv. 5) | `test_deterministic_repeat`. Two jitted forward calls on the same input are bitwise equal. The CPU test always runs; the GPU variant is marked `gpu`. | Hard |
| Checkpointed driver matches dense core | `test_checkpointed_driver_matches_dense_core` (`integration`). Setup: a 1-D strip, S = 7, 300 rows and a synthetic Gaussian likelihood. The smoothed posterior from `checkpointed_forward_backward(transition_operator=...)` equals `core.chunked_filter_smoother` with `to_dense()` within rtol 1e-5. Marginal log-likelihoods agree within 1e-4 relative. | Hard |
| Operator properties | `properties/test_momentum_properties.py` (`property`, at most 25 hypothesis examples). Inputs: random small masks (6×6, ≥ 50% interior, connected), random polar or Cartesian grids, and random boundary modes. Checks: rows are stochastic, the transpose identity holds and no entry is negative. No one-step transition links two interior bins whose axis-aligned intermediates are both blocked. | Hard |
| Graph rows and gaps (inv. 1, 6) | `test_graph_stencil.py::test_rows_and_gaps`, parametrized over dead-end rules, on the Y-track and on a W-track graph (6 nodes, 5 edges: 3 arms plus 2 bottom segments, so one 3-way junction below the centre arm and two 2-way corners; `edge_spacing > 0`). Interior rows sum to 1 ± 1e-12. No mass enters bins with `edge_id == -1`. | Hard |
| Junction branching and arrival sign | `test_junction_branching_and_sign`. Start from each arm's junction-end bin, moving toward the junction. The moved fraction splits equally, or by `branch_weights`, into the other arms' first bins. The arrival sign is + when entering an edge at its low-linear-position end and − at its high end. | Hard |
| Dead-end rules | `test_dead_ends`. `reflect` gives the same bin with `-v`. `stop` gives the zero-velocity bin. `stick` keeps `v`. Mass is conserved. | Hard |
| Along-edge displacement | `test_mean_displacement_along_edge`. Away from junctions and ends, the mean signed displacement along the edge equals `v·dt`. | Hard |
| Short edges rejected | `test_rejects_short_edges`. An edge with one bin raises `ValueError`, because its entry end would be ambiguous. | Hard |
| Continuous trajectory stays interior | `test_simulator_momentum.py::test_trajectory_stays_interior`. Setup: 10,000 steps in an L-shaped mask. Every position's bin is interior (hard). Speed statistics match the AR(1) stationary std `σ_a/sqrt(1-ρ²)` within 10% (target). | Hard / Target |
| Graph trajectory follows edges | `test_graph_trajectory_follows_edges`. `simulate_graph_momentum_trajectory` positions always lie on track edges (hard). Junction branch frequencies match `branch_weights` with chi-square p > 0.001 (target). | Hard / Target |
| Grid sampler matches operator | `test_sample_from_operator_matches_rows`. Empirical one-step transition frequencies from 20,000 samples match the dense rows, with chi-square p > 0.001. | Target |
| Spike realism options | `test_spike_realism_options`. With participation p, about 1 − p of cells are silent per segment (±3 SE). Gamma-Poisson counts have variance/mean ≈ 1 + mean/shape (±10%). Gain variability gives the requested log-std. | Target |
| Centred spike jitter | `test_spikes_centered_jitter`. Spike times stay within ±dt/2 of their bin centres (hard). Counts match Poisson means within 3 SE (target). | Hard / Target |

### Fixtures

Synthesize the fixtures in a new `tests/transitions/conftest.py`. Each is a
small `Environment` fit from synthetic positions, with `place_bin_size` 1–2
unless stated:

- a 1-D strip, 30 bins;
- a 2-D 12×12 open box;
- a 2-D box with a central hole;
- an L-shaped corridor 2 bins wide;
- a "wall" fixture: two 6×6 rooms joined by a doorway;
- track graphs:
  - the Y-track, built as in `tests/likelihoods/test_diffusion.py:845`;
  - the Y-track with 7, 9 and 12 cm edges at 2 cm bins, for the
    branch-weight regression;
  - a W-track: 3 arms joined by 2 bottom segments (6 nodes, 5 edges, one 3-way junction below the centre arm; `edge_spacing > 0`).

## Out of scope

- **Phase 2 work:** the `Momentum` transition class, `_structured_block`
  wiring, detector integration, driver projections, result variables and
  `docs/velocity_transitions.md`. Mixing the layout refactor with the
  numerical core would make review hard.
- **Performance tuning** (gather vs. scatter variants, the restricted fast
  path): Phase 3, and only with a measured trigger.
- **The replay-session simulator:** Phase 6.
- **Changes to existing transition types**, including `RandomWalk` with a
  vector `movement_mean`. Momentum uses the new block, and existing models
  must stay bitwise unchanged (invariant 4).

## Review

Before opening the PR, dispatch an independent reviewer (`code-reviewer` or
equivalent) on the diff. Confirm:

- Every "Done when" item holds, and the out-of-scope list is respected.
- The four regression cases are present with their exact geometries and
  numbers.
- The ported D2–D4b code keeps the reference semantics. Any change is
  justified by a test.
- The `numerical-validation` skill was run for the new operator, and its
  invariants are evidenced by the tests above.
- The tests exercise the asserted behaviour and are not tautologies
  (`testing-anti-patterns`). Slow, integration and GPU tests are marked.
