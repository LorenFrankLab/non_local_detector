# Shared contracts

[← back to PLAN.md](PLAN.md) · [designs](designs.md)

Cross-phase API and invariants. Implementation code for each item lives in
[designs.md](designs.md); this file states what later phases rely on.

- [1. Momentum transition type](#1-momentum-transition-type)
- [2. Velocity grid API](#2-velocity-grid-api)
- [3. Detector layout attributes](#3-detector-layout-attributes)
- [4. Projection protocol](#4-projection-protocol)
- [5. Result variables](#5-result-variables)
- [6. Simulator API](#6-simulator-api)
- [7. Invariants](#7-invariants)

## 1. Momentum transition type

Public class in `src/non_local_detector/continuous_state_transitions.py`,
exported from `non_local_detector/__init__.py`:

```python
@dataclass
class Momentum:
    """Position moves with a hidden velocity that changes slowly.

    Placed on the diagonal of ``continuous_transition_types`` for one state;
    that state's bins become (velocity bin x position bin). Velocities are in
    cm/s; the step is 1 / sampling_frequency of the detector.

    Attributes
    ----------
    velocity_grid : VelocityGrid
    environment_name : str
    persistence : float
        Velocity carried to the next step (0-1).
    acceleration_std : float
        Std of the velocity change per step, cm/s.
    redraw_probability : float
        Per-step probability of drawing a new velocity from ``velocity_prior``.
    velocity_prior : np.ndarray | None, shape (n_velocity,)
        Entry, redraw and initial-condition distribution; None = uniform over
        velocity bins (``default_velocity_prior``). Never derived from the
        kernel's eigenvectors.
    boundary : {"reflect", "slide", "stick"}
        Wall rule on grid environments.
    dead_end : {"reflect", "stop", "stick"}
        Rule at graph dead ends (track-graph environments).
    branch_weights : dict | None
        Junction branch weights on track graphs; None = uniform
        (see ``behavioral_branch_weights``).
    position_std : float | None
        Optional extra position noise per step, cm (grids only).
    direction_coupling : {None, "forward", "reverse"}
        Which direction-group likelihood each velocity bin uses (Phase 5).
        None = pooled for every bin.
    direction_groups : {"graph"} | int
        Direction groups for coupling: the two travel directions along each
        edge, or an even number of heading sectors (Phase 5).
    direction_min_speed : float
        Training samples slower than this (cm/s) only fit the pooled model.
    """

    velocity_grid: VelocityGrid
    environment_name: str = ""
    persistence: float = 0.98
    acceleration_std: float = 20.0
    redraw_probability: float = 0.0
    velocity_prior: np.ndarray | None = None
    boundary: str = "reflect"
    dead_end: str = "reflect"
    branch_weights: dict | None = None
    position_std: float | None = None
    direction_coupling: str | None = None  # accepted from Phase 5 on; earlier phases raise if not None
    direction_groups: str | int = "graph"
    direction_min_speed: float = 4.0

    @property
    def n_velocity(self) -> int: ...

    def make_block(self, environment: Environment, time_step: float) -> "MomentumBlock": ...

    def resolved_velocity_prior(self) -> np.ndarray: ...
```

`make_state_transition` is **not** provided. A dense constructor would
mis-size the block (`transition_operators.py:1243-1247`). Dense access goes
through the operator's `entries`.

The numeric defaults (0.98, 20 cm/s) are placeholders for the decoder phase.
Phase 2 replaces them with values justified by its simulated recovery runs and
records the justification in the docstring. The defaults must pass the
kernel irreducibility check (invariant 8) on every built-in grid used in the
docs and in Phase 6's detector defaults. The provisional 33-bin polar grid
with (0.98, 20 cm/s) does **not** pass: minimum spacing is 19.1 cm/s, and the
kernel splits into 17 groups.

## 2. Velocity grid API

`src/non_local_detector/velocity.py` (public; exported from the package):
`VelocityGrid`, `signed_speed_grid`, `polar_velocity_grid`,
`cartesian_velocity_grid`, `velocity_transition_matrix`,
`default_velocity_prior`, `drift_stencil`, `graph_drift_stencil`,
`behavioral_branch_weights`. Signatures and semantics:
[designs D2-D4b](designs.md#d2-velocity-grids).

## 3. Detector layout attributes

Set by `initialize_state_index` and fitted with the model
([designs D6](designs.md#d6-hidden-layout-in-the-detector)):

| Attribute | Shape | Meaning |
|---|---|---|
| `state_ind_`, `bin_sizes_`, `is_track_interior_state_bins_` | unchanged | Output (position) layout, as today |
| `has_velocity_` | `(n_states,)` bool | State's diagonal transition is `Momentum`. This is the only test for "velocity-augmented"; a one-bin `VelocityGrid([[0, 0]])` is still `True` |
| `hidden_sizes_` | `(n_states,)` | Velocity bins per state (1 if none) |
| `inference_state_ind_` | `(n_inference_bins,)` | State of each inference bin |
| `inference_bin_sizes_` | `(n_states,)` | `bin_sizes_ * hidden_sizes_` |
| `is_track_interior_inference_bins_` | `(n_inference_bins,)` | Interior mask, tiled per velocity |
| `inference_to_output_` | `(n_inference_bins,)` | Output bin of each inference bin |
| `inference_velocity_` | `(n_inference_bins,)` | Velocity index, -1 if not hidden |

Inference code (filtering, EM and the likelihood width passed to the drivers)
uses the inference layout. Result conversion uses the output layout.

## 4. Projection protocol

A projection is a registered JAX pytree with a static `n_outputs` and
`__call__(values: (rows, n_bins), row_start: int) -> (rows, n_outputs)`.
It must be pure and bitwise repeatable: static slices, reshapes, `jnp.sum`,
gathers and matmuls only. No `segment_sum`, no scatter-add.
`checkpointed_forward_backward(..., projections={name: (source, projection)})`;
`source in {"causal", "predictive", "acausal", "log_likelihood"}`. The driver
must make every requested source available on every replay path: cached
filtered-only chunks, replayed chunks and non-predictive replays.
Built-ins `HiddenMarginal` and `WeightedSums`:
[designs D7](designs.md#d7-driver-projections). From Phase 5,
`HiddenMarginal` takes a tuple of static `(start, n_velocity, n_position)`
slices, one per velocity-augmented state.

## 5. Result variables

When a model has a velocity-augmented state:

- `acausal_posterior` / `causal_posterior`: **output layout** (velocity summed),
  same coords as today.
- `acausal_state_probabilities` etc.: unchanged.
- `acausal_velocity_posterior` (and `causal_velocity_posterior` with
  `"filter"`): dims `(time, velocity_state, velocity_bins)`.
  - `velocity_state` holds the names of the velocity-augmented states
    (length 1, or 2 from Phase 5).
  - Velocity coords are `x_velocity`, `y_velocity` (2-D) or `velocity`
    (1-D; on a track graph this is signed speed along the edge), in cm/s.
  - Values are joint probabilities `P(state = s, velocity = k)`, so for each
    `velocity_state` they sum to that state's probability, not to 1.
- `acausal_mental_velocity` (and `causal_mental_velocity` with `"filter"`):
  dims `(time, velocity_state, velocity_axis)`, physical velocity in cm/s,
  joint-weighted (D7).
  - On track graphs this is the only valid source of physical direction: the
    `velocity` coordinate there is edge-relative signed speed, and its
    marginal cannot be turned into a heading.
  - On 2-D grids it equals the velocity marginal's mean.
- Phase 7 adds direction variables named `direction_<frame>` with dims
  `(time, <frame>_category)`.

## 6. Simulator API

`src/non_local_detector/simulate/momentum.py`:
`simulate_momentum_trajectory`, `simulate_graph_momentum_trajectory`,
`sample_from_operator`, `simulate_place_cells`, `simulate_spikes_at_positions`
(with participation, gain and overdispersion options) and
`simulate_replay_session` (with theta sweeps and hover-and-jump events).
Semantics: [designs D8](designs.md#d8-simulators) and
[D11](designs.md#d11-theta-sweeps-simulation-and-labels).
All take `rng: np.random.Generator` and are deterministic given it.

## 7. Invariants

These are the properties that tests and reviewers check and that later phases rely on. Changing one needs the user's agreement.

1. Every interior row of a `MomentumBlock` sums to 1 (host float64 check,
   1e-12), for every boundary mode and velocity grid.
2. `forward` and `backward` are exact transposes. The test is
   `u @ (T @ v) == (u @ T) @ v` to float32 rounding, and equality with
   `to_dense` products on small grids.
3. In open space (all stencil targets interior), the mean displacement of
   velocity bin `k` is exactly `v_k * dt`, and the per-axis variance added by
   one sub-step is `f(1-f) bin**2`.
4. Models without a velocity-augmented state are **bitwise unchanged**,
   including golden regression and snapshot tests. No golden or snapshot file is
   updated by this plan without the approval process in `CLAUDE.md`.
5. Forward, backward and projections are bitwise repeatable on GPU: gathers,
   reshape-reductions and matmuls only. The `.at[].set` expansion onto unique
   interior indices is allowed; scatter-add and `segment_sum` are not.
6. Reflection conserves mass and sends it to the negated velocity bin. On a
   track graph, drift follows graph connections only. It never crosses
   `edge_spacing` gaps, and a bin entering a new edge gets the sign of that
   edge's travel direction (D4b).
7. **The drift** never moves mass across a wall, including diagonal
   barriers. The optional `position_std` blur is excluded: it has
   `RandomWalk` semantics and can cross walls thinner than about 2σ
   (documented, off by default; D5 step 5). A move that changes
   more than one axis needs every intermediate bin interior (no corner
   cutting).
8. The velocity kernel is irreducible in float32 (one strongly connected
   component); otherwise the builder raises. The velocity prior is explicit,
   either user-given or uniform. On the symmetric built-in grids the default
   prior has zero mean and the kernel commutes with axis reflections.
9. Models whose diagonal transition is `Momentum` never run dense EM in this
   version; `_predict` returns joint arrays wherever EM consumes them.
10. Every inference entry point with `time_edges` (`predict`,
    `estimate_parameters`) rejects a bin width ≠ `1 / sampling_frequency`
    when a velocity-augmented state exists.
