# Phase 1 — Velocity grids, momentum operator and simulators

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs D2-D5, D8](designs.md#d2-velocity-grids)

Builds and tests the mathematical core in isolation, with no detector
changes. It covers:

- velocity grids and the velocity kernel;
- the drift stencil for grids, with wall rules;
- the drift stencil for linearized track graphs, with junction branching and
  dead ends;
- the `MomentumBlock` operator;
- simulators.

The operator is exercised directly through the existing checkpointed driver
on small 1-D, track-graph and 2-D problems.

**Inputs to read first:**

- `src/non_local_detector/transition_operators.py:32-54`: `_register_operator`,
  the pytree registration every block uses.
- `src/non_local_detector/transition_operators.py:106-296`: existing block
  types. Copy the `forward`/`backward`/`entries` conventions and `_nan_result`
  (`:81-83`).
- `src/non_local_detector/transition_operators.py:885-1004`: `_gaussian_block`.
  Reuse its canonical-grid checks (`:894-907`) and call it for the optional blur.
- `src/non_local_detector/transition_operators.py:299-441`:
  `BlockTransitionOperator` forward/backward/`restricted`/`pair_products`,
  which must accept the new block unchanged.
- `src/non_local_detector/checkpointed_inference.py:455-560`: driver
  signature and operator contract (`transition_operator` must be a registered
  pytree with `forward(p, w)` / `backward(v, w)`; see `:622-650`).
- `src/non_local_detector/simulate/_common.py:71-145`: N-D place-field rate
  and Poisson helpers to reuse.
- `src/non_local_detector/likelihoods/diffusion.py:594-685`
  (`environment_graph`): the interior bin-centre graph of a track graph,
  reused by the graph stencil.
- `src/non_local_detector/environment.py:1630-1763` (`get_track_grid`): how
  `place_bin_centers_nodes_df_` (columns `edge_id`, `node_id`,
  `linear_position`; gap bins have `edge_id == -1`) aligns with
  `place_bin_centers_`.
- `src/non_local_detector/tests/conftest.py:137` (`simple_2d_environment`) and
  `:282-464` (probability and stochastic-matrix assertion helpers).

**Contracts referenced:**

- [Velocity grid API](shared-contracts.md#2-velocity-grid-api): created here.
- [Simulator API](shared-contracts.md#6-simulator-api): created here, except
  `simulate_replay_session` (Phase 6).
- [Invariants 1, 2, 3, 5, 6](shared-contracts.md#7-invariants-do-not-weaken):
  established and tested here.

**Designs referenced:** [D2](designs.md#d2-velocity-grids),
[D3](designs.md#d3-velocity-transition-kernel),
[D4](designs.md#d4-drift-stencil-and-wall-rules),
[D4b](designs.md#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph),
[D5](designs.md#d5-momentumblock-operator), [D8 items 1-3](designs.md#d8-simulators).

## Tasks

- **Create `src/non_local_detector/velocity.py`**, implementing D2-D4 exactly:
  - `VelocityGrid`, `signed_speed_grid`, `polar_velocity_grid` and
    `cartesian_velocity_grid`;
  - `velocity_transition_matrix`, with its float32 irreducibility check, and
    `default_velocity_prior`. Do not add an eigenvector-based stationary
    prior; the prior policy is explicit (D3);
  - `drift_stencil`, with the no-corner-cutting `_is_reachable` rule;
  - `check_reflection_closure(grid)`, which calls `grid.index_of` on each
    per-axis negation and raises `ValueError` naming the fix (for a polar
    grid, `n_headings % 4 == 0`).

  Use NumPy-style docstrings with array shapes. Export the public names from
  `non_local_detector/__init__.py`.
- **Graph stencil.** Add `graph_drift_stencil`, `graph_min_spacing` and
  `behavioral_branch_weights` to `velocity.py`, following D4b. That design
  covers per-branch fractions, dead-end spacing from geometry, and
  missing branch-weight keys meaning uniform.
- **Add `MomentumBlock` and `momentum_block(...)` to
  `transition_operators.py`**, following D5. The builder signature is:

  ```python
  def momentum_block(environment, velocity_grid, time_step, *, persistence,
                     acceleration_std, redraw_probability=0.0,
                     velocity_prior=None, boundary="reflect",
                     dead_end="reflect", branch_weights=None,
                     position_std=None) -> MomentumBlock
  ```

  - **Dispatch.** If `environment.track_graph` is set, use
    `graph_drift_stencil(..., dead_end=dead_end, branch_weights=branch_weights)`.
    Sub-steps are `ceil(max |v| dt / graph_min_spacing(environment))`.
    `boundary` is ignored.
  - **Otherwise** require a complete canonical Cartesian grid. Use
    `drift_stencil(..., boundary=boundary)` with sub-steps from the bin size;
    `dead_end` and `branch_weights` are ignored.
  - **Raise `UnsupportedTransitionError`** for a non-canonical or incomplete
    grid, for `position_std` on a track graph, and for more than 2 dimensions.
    Track graphs are supported, not rejected.
  - **Checks and tables.** Implement `_numpy_forward` (float64) and use it for
    `entries`. Build the padded in/out gather tables from the summed COO
    stencil. Run the float64 row-sum check (invariant 1) inside the builder.
  - Do **not** wire it into `_structured_block` yet; that is Phase 2.
- **Create `src/non_local_detector/simulate/momentum.py`** with
  `simulate_momentum_trajectory`, `simulate_graph_momentum_trajectory`,
  `sample_from_operator`, `simulate_place_cells` and
  `simulate_spikes_at_positions` (D8 items 1-3).
  - `simulate_spikes_at_positions` includes the realism options:
    participation, lognormal rate gain, gamma-Poisson overdispersion and
    direction-tuned fields.
  - Spike times are bin centre plus `U(-dt/2, dt/2)`.
  - Export the functions from `simulate/__init__.py`.
- **Add an operator benchmark entry.** Extend
  `benchmarks/benchmark_transition_operators.py`, or add
  `benchmarks/benchmark_momentum_block.py` in the same style. It times one
  forward + backward for S ∈ {9, 25} on a 50×50 grid on CPU, as a baseline
  for Phase 3.
- **Documentation:**
  - NumPy docstrings on every public function, explaining the wall rules, the
    sub-step rule and the bin²/4 numerical-diffusion bound.
  - `CHANGELOG.md` `[Unreleased]`: a new "Velocity-augmented transitions"
    section with one bullet for the grid/kernel/stencil helpers and the
    momentum simulators. Mark them as building blocks; detector support
    follows.

## Deliberately not in this phase

- `Momentum` transition class, detector integration, driver projections and
  result variables: Phase 2. Doing them here would mix the layout refactor
  with the numerical core and make review hard.
- Performance tuning (gather vs. scatter variants, restricted fast path):
  Phase 3, and only with a measured trigger.
- Replay-session simulator: Phase 6.
- Any change to existing transition types, including `RandomWalk` with a
  vector `movement_mean`. Not needed: momentum uses the new block.

## Validation slice

New test files go under `src/non_local_detector/tests/transitions/` and
`src/non_local_detector/tests/` (simulator), marked `unit` unless noted.

| Test | Asserts |
| --- | --- |
| `test_velocity_grid.py::test_builders_shapes_and_zero` | Each builder has exactly one zero row. Polar size is `1 + len(speeds)*n_headings`. Cartesian drops corners with speed above `max_speed`. |
| `test_velocity_grid.py::test_reflection_closure` | Polar with `n_headings` 8 passes and 6 raises with the fix in the message. Cartesian odd grids pass. |
| `test_velocity_grid.py::test_velocity_kernel_rows_and_edges` | `A` is row-stochastic. Rows at the edge of the velocity grid renormalize (no mass lost). `redraw_probability=1` gives rows equal to the prior. |
| `test_velocity_grid.py::test_kernel_rejects_reducible_float32` | Regression for the provisional 33-bin polar grid (8 headings × {25, 100, 400, 1000} cm/s + stationary), persistence 0.98, acceleration_std 20: raises `ValueError` reporting 17 groups and the 19.1 cm/s spacing. The same grid with `redraw_probability=0.01` is accepted. |
| `test_velocity_grid.py::test_default_prior_symmetric` | For signed-speed, polar (n_headings 8, 16) and Cartesian grids: `default_velocity_prior(grid) @ grid.velocities == 0` within 1e-12, and `A[np.ix_(p, p)] == A` for the axis-reflection permutations `p` (and the 90° rotation on polar grids). |
| `test_momentum_block.py::test_rows_sum_to_one` (parametrized: 1-D/2-D × reflect/slide/stick × with/without blur) | `to_dense()` interior rows sum to 1 ± 1e-12 (float64). Exterior rows and columns are 0. |
| `test_momentum_block.py::test_open_space_mean_and_variance` | On interior sources whose stencil stays interior, the mean displacement per velocity bin equals `v·dt` within 1e-10. The per-axis variance equals `n_substeps·f(1-f)·bin²`. |
| `test_momentum_block.py::test_forward_backward_match_dense` | For random `p`, `v`: `forward(p) ≈ p @ dense` and `backward(v) ≈ dense @ v`. rtol 1e-5 in float32 against the float64 dense reference; exact identity `u·(Tv) = (uT)·v` within 1e-5. |
| `test_momentum_block.py::test_reflection_flips_velocity` | On a 1-D strip with a wall, mass in a velocity bin moving into the wall ends at the same position with the negated velocity, and total mass is unchanged. |
| `test_momentum_block.py::test_slide_and_stick` | Slide maps to `nearest(v with blocked axes zeroed)`. Stick keeps `k`. Both conserve mass. |
| `test_momentum_block.py::test_substeps_prevent_wall_crossing` | A one-bin-thick wall between two open regions with speed × dt = 1.8 bins: no mass reaches the far side after one step. |
| `test_momentum_block.py::test_no_corner_cutting_diagonal_barrier` | 5×5 grid with blocked bins on `i + j = 3`, velocity (1, 1) per step from (1, 1). For every boundary mode, zero mass crosses the barrier, rows stay stochastic, and under `reflect` the mass stays at (1, 1) with velocity (−1, −1). Repeat with random diagonal barriers in the property test. |
| `test_graph_stencil.py::test_rows_and_gaps` (parametrized over dead-end rules) | On the Y-track and on a W-track graph (5 nodes, 4 edges, `edge_spacing > 0`): interior rows sum to 1 ± 1e-12, and no mass enters bins with `edge_id == -1`. |
| `test_graph_stencil.py::test_junction_branching_and_sign` | From each arm's junction-end bin moving toward the junction, the moved fraction splits equally (or by `branch_weights`) into the other arms' first bins. Arrival sign is + when entering an edge at its low-linear-position end and − at its high end. |
| `test_graph_stencil.py::test_dead_ends` | Reflect gives the same bin with `-v`; stop gives the zero-velocity bin; stick keeps `v`. Mass is conserved. |
| `test_graph_stencil.py::test_mean_displacement_along_edge` | Away from junctions and ends, mean signed displacement along the edge equals `v·dt`. |
| `test_graph_stencil.py::test_branch_weighted_mean_displacement` | Regression. On a fitted Y-track with unequal edge lengths (7, 9 and 12 cm at 2 cm bins), with 9:1 branch weights at the junction, the mean path displacement from the junction-end bin equals speed × dt within 1e-12. The old unweighted-mean-spacing rule gave 0.1956 cm instead of 0.2 cm. Branch-weight keys absent from the dict mean uniform. |
| `test_graph_stencil.py::test_high_speed_dead_ends` | Regression. 1,280 cm/s at 500 Hz on 2 cm bins builds with ceil(max speed × dt / `graph_min_spacing`) sub-steps for every dead-end rule (it previously raised at dead ends). Rows stay stochastic and non-negative. |
| `test_graph_stencil.py::test_rejects_short_edges` | An edge with one bin raises `ValueError`. |
| `test_simulator_momentum.py::test_graph_trajectory_follows_edges` | `simulate_graph_momentum_trajectory` positions always lie on track edges; junction branch frequencies match `branch_weights` (chi-square p > 0.001). |
| `test_simulator_momentum.py::test_spike_realism_options` | Participation p gives about p of cells silent per segment (±3 SE). Gamma-Poisson counts have variance/mean ≈ 1 + mean/shape (±10%). Gain variability gives the requested log-std. |
| `test_momentum_block.py::test_holes_and_corners` | A grid with an interior hole and an L-shaped corner: rows stochastic. The equal split between two minimal fixes is symmetric under mirroring the geometry. |
| `test_momentum_block.py::test_inside_block_operator` | A `BlockTransitionOperator` with blocks `[[MomentumBlock]]`, after `.restricted(mask).fused()`: forward/backward/`pair_products` match a dense reference. |
| `test_momentum_block.py::test_deterministic_repeat` | Two jitted forward calls on the same input are bitwise equal. (Marked `gpu` for the GPU variant; CPU always runs.) |
| `test_momentum_block.py::test_checkpointed_driver_matches_dense_core` (`integration`) | 1-D strip, S = 7, 300 rows with a synthetic Gaussian likelihood: `checkpointed_forward_backward(transition_operator=...)` smoothed posterior equals `core.chunked_filter_smoother` with `to_dense()` within rtol 1e-5. Marginal log-likelihoods are equal within 1e-4 relative. |
| `properties/test_momentum_properties.py` (`property`, hypothesis ≤ 25 examples) | For random small masks (6×6, ≥ 50% interior, connected), random polar or Cartesian grids and boundary modes: rows stochastic, transpose identity, no negative entries, and no one-step transition between two interior bins whose axis-aligned intermediates are both blocked. |
| `test_simulator_momentum.py::test_trajectory_stays_interior` | 10,000 steps in an L-shaped mask: every position's bin is interior. Speed statistics match the AR(1) stationary std `σ_a/sqrt(1-ρ²)` within 10%. |
| `test_simulator_momentum.py::test_sample_from_operator_matches_rows` | Empirical one-step transition frequencies from 20,000 samples match dense rows (chi-square p > 0.001). |
| `test_simulator_momentum.py::test_spikes_centered_jitter` | Spike times stay within ±dt/2 of their bin centres. Counts match Poisson means within 3 SE. |

Keep each test under about 5 s on CPU (CI runs slow tests too).

## Fixtures

Synthesized in a new `tests/transitions/conftest.py`. All are small
`Environment`s fit from synthetic positions with `place_bin_size` 1–2:

- a 1-D strip, 30 bins;
- a 2-D 12×12 open box;
- a 2-D box with a central hole;
- an L-shaped corridor 2 bins wide;
- a "wall" fixture: two 6×6 rooms joined by a doorway;
- track graphs: the Y-track (same construction as
  `tests/likelihoods/test_diffusion.py:845`), and a W-track with 3 arms
  joined by a bottom segment (edge_spacing > 0).

No real data.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Numerical validation (`numerical-validation` skill) is run for the new operator: invariants 1-3, 5, 6 are evidenced by the tests above.
