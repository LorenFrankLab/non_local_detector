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
- [7. Invariants (do not weaken)](#7-invariants-do-not-weaken)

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
        Entry and redraw distribution; None = stationary distribution of the kernel.
    boundary : {"reflect", "slide", "stick"}
    position_std : float | None
        Optional extra position noise per step, cm.
    """

    velocity_grid: VelocityGrid
    environment_name: str = ""
    persistence: float = 0.98
    acceleration_std: float = 20.0
    redraw_probability: float = 0.0
    velocity_prior: np.ndarray | None = None
    boundary: str = "reflect"
    position_std: float | None = None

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
records the justification in the docstring.

## 2. Velocity grid API

`src/non_local_detector/velocity.py` (public; exported from the package):
`VelocityGrid`, `signed_speed_grid`, `polar_velocity_grid`,
`cartesian_velocity_grid`, `velocity_transition_matrix`,
`stationary_distribution`, `drift_stencil`. Signatures and semantics:
[designs D2-D4](designs.md#d2-velocity-grids).

## 3. Detector layout attributes

Set by `initialize_state_index` and fitted with the model
([designs D6](designs.md#d6-hidden-layout-in-the-detector)):

| Attribute | Shape | Meaning |
|---|---|---|
| `state_ind_`, `bin_sizes_`, `is_track_interior_state_bins_` | unchanged | Output (position) layout, as today |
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
It must be pure and deterministic (no scatter with atomics).
`checkpointed_forward_backward(..., projections={name: (source, projection)})`;
`source in {"causal", "predictive", "acausal", "log_likelihood"}`.
Built-ins `SegmentSum` and `WeightedSums`:
[designs D7](designs.md#d7-driver-projections).

## 5. Result variables

When a model has a velocity-augmented state:

- `acausal_posterior` / `causal_posterior`: **output layout** (velocity summed),
  same coords as today.
- `acausal_state_probabilities` etc.: unchanged.
- `acausal_velocity_posterior` (and `causal_velocity_posterior` with
  `"filter"`): dims `(time, velocity_bins)`. Coords are `x_velocity`,
  `y_velocity` (2-D) or `velocity` (1-D), in cm/s. Values are joint
  probabilities `P(state = hidden state, velocity = k)`, so they sum to that
  state's probability, not to 1.
- Phase 5 adds direction variables named `direction_<frame>` with dims
  `(time, <frame>_category)`.

## 6. Simulator API

`src/non_local_detector/simulate/momentum.py`:
`simulate_momentum_trajectory`, `sample_from_operator`,
`simulate_place_cells`, `simulate_spikes_at_positions`,
`simulate_replay_session`. Semantics: [designs D8](designs.md#d8-simulators).
All take `rng: np.random.Generator` and are deterministic given it.

## 7. Invariants (do not weaken)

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
5. Forward and backward are deterministic on GPU: gathers only.
6. Reflection conserves mass and sends it to the negated velocity bin.
