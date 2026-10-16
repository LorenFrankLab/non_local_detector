# Designs — velocity-augmented states

[← back to PLAN.md](PLAN.md) · [shared contracts](shared-contracts.md) · [overview](overview.md)

One section per component. Phases link here by anchor; task lists live in the
phase files. All units are cm and seconds unless stated.

- [D1. Joint state layout](#d1-joint-state-layout)
- [D2. Velocity grids](#d2-velocity-grids)
- [D3. Velocity transition kernel](#d3-velocity-transition-kernel)
- [D4. Drift stencil and wall rules](#d4-drift-stencil-and-wall-rules)
- [D5. MomentumBlock operator](#d5-momentumblock-operator)
- [D6. Hidden layout in the detector](#d6-hidden-layout-in-the-detector)
- [D7. Driver projections](#d7-driver-projections)
- [D8. Simulators](#d8-simulators)
- [D9. Direction measures](#d9-direction-measures)

---

## D1. Joint state layout

A velocity-augmented discrete state owns `S * n_full` bins, where `S` is the
number of velocity bins and `n_full` the number of grid bins of its environment
(interior and exterior, as `place_bin_centers_` counts them). Bins are
**velocity-major**: bin `k * n_full + i` is velocity `k` at grid bin `i`.

Why one discrete state, not one discrete state per velocity bin: the existing
`BlockTransitionOperator` factorizes each (source state, target state) block as
`w[source, target] * C[source, target]`
([transition_operators.py:373-384](../../../../src/non_local_detector/transition_operators.py)).
Reflection at walls (D4) moves mass between velocity bins *inside* the drift
step, which that product cannot express. A single state also keeps
"Non-Local Continuous" one discrete state for priors, stickiness, EM and
outputs; the velocity prior spreads its entry probability across velocity bins
(D6).

Velocity enters only through dynamics: the likelihood depends on position
alone and is the same for every velocity bin at a position.

## D2. Velocity grids

New module `src/non_local_detector/velocity.py` (no JAX).

```python
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VelocityGrid:
    """Discrete velocities of a velocity-augmented state.

    Attributes
    ----------
    velocities : np.ndarray, shape (n_velocity, n_dims)
        Velocity of each bin in cm/s. Exactly one row is all zeros.
    """

    velocities: np.ndarray

    def __post_init__(self):
        velocities = np.asarray(self.velocities, dtype=float)
        if velocities.ndim != 2 or not np.all(np.isfinite(velocities)):
            raise ValueError("velocities must be a finite (n_velocity, n_dims) array")
        if np.count_nonzero(np.all(velocities == 0, axis=1)) != 1:
            raise ValueError("VelocityGrid needs exactly one zero-velocity bin")
        object.__setattr__(self, "velocities", velocities)

    @property
    def n_velocity(self) -> int:
        return self.velocities.shape[0]

    @property
    def n_dims(self) -> int:
        return self.velocities.shape[1]

    @property
    def zero_index(self) -> int:
        return int(np.flatnonzero(np.all(self.velocities == 0, axis=1))[0])

    def index_of(self, targets: np.ndarray) -> np.ndarray:
        """Exact grid index of each target velocity; raises if one is absent."""
        targets = np.atleast_2d(targets)
        scale = max(1.0, float(np.abs(self.velocities).max()))
        distance = np.abs(self.velocities[None] - targets[:, None]).max(axis=-1)
        index = distance.argmin(axis=1)
        if np.any(distance[np.arange(len(targets)), index] > 1e-9 * scale):
            raise ValueError("velocity grid is not closed under this map")
        return index

    def nearest(self, targets: np.ndarray) -> np.ndarray:
        """Index of the nearest grid velocity (Euclidean) to each target."""
        targets = np.atleast_2d(targets)
        return np.linalg.norm(
            self.velocities[None] - targets[:, None], axis=-1
        ).argmin(axis=1)


def _clean(values: np.ndarray, scale: float) -> np.ndarray:
    # cos(pi/2) * s is ~6e-17 * s, not 0; snap so reflection closure is exact.
    return np.where(np.abs(values) < 1e-12 * scale, 0.0, values)


def signed_speed_grid(speeds) -> VelocityGrid:
    """1-D grid: -speeds[::-1], 0, +speeds. ``speeds`` positive, increasing."""
    speeds = np.asarray(speeds, dtype=float)
    if speeds.ndim != 1 or np.any(speeds <= 0) or np.any(np.diff(speeds) <= 0):
        raise ValueError("speeds must be positive and strictly increasing")
    return VelocityGrid(np.concatenate([-speeds[::-1], [0.0], speeds])[:, None])


def polar_velocity_grid(speeds, n_headings: int) -> VelocityGrid:
    """2-D grid: one stationary bin plus n_headings headings per speed.

    Headings are 2*pi*h/n_headings, h = 0..n_headings-1. With n_headings a
    multiple of 4 the grid is closed under negating either axis (needed by
    boundary="reflect").
    """
    speeds = np.asarray(speeds, dtype=float)
    if speeds.ndim != 1 or np.any(speeds <= 0) or np.any(np.diff(speeds) <= 0):
        raise ValueError("speeds must be positive and strictly increasing")
    if n_headings < 1:
        raise ValueError("n_headings must be positive")
    angles = 2 * np.pi * np.arange(n_headings) / n_headings
    moving = (speeds[:, None, None] * np.stack([np.cos(angles), np.sin(angles)], -1)[None]).reshape(-1, 2)
    moving = _clean(moving, speeds.max())
    return VelocityGrid(np.vstack([np.zeros((1, 2)), moving]))


def cartesian_velocity_grid(max_speed: float, n_per_axis: int, n_dims: int = 2) -> VelocityGrid:
    """Grid of equally spaced velocities on each axis, |v| <= max_speed.

    n_per_axis must be odd so zero is on the grid. Corners with |v| > max_speed
    are dropped (a round velocity domain).
    """
    if n_per_axis < 3 or n_per_axis % 2 == 0:
        raise ValueError("n_per_axis must be odd and >= 3")
    axis = np.linspace(-max_speed, max_speed, n_per_axis)
    axis[n_per_axis // 2] = 0.0
    grid = np.stack(np.meshgrid(*([axis] * n_dims), indexing="ij"), -1).reshape(-1, n_dims)
    keep = np.linalg.norm(grid, axis=1) <= max_speed * (1 + 1e-9)
    return VelocityGrid(grid[keep])
```

## D3. Velocity transition kernel

Also in `velocity.py`. `A[j, k] = P(v_t = v_k | v_{t-1} = v_j)`.

```python
def velocity_transition_matrix(
    grid: VelocityGrid,
    persistence: float,
    acceleration_std: float,
    redraw_probability: float = 0.0,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    """Row-stochastic (n_velocity, n_velocity) velocity kernel for one step.

    Persistent part: isotropic Gaussian on velocity vectors centred on
    ``persistence * v_j`` with std ``acceleration_std`` (cm/s per step).
    Each row is renormalized over the grid, so mass that would leave the
    velocity domain returns to it (the velocity-space boundary rule).
    Redraw part: with ``redraw_probability`` draw a fresh velocity from
    ``prior`` (default uniform) — a sudden change of direction.
    """
    if not 0 <= persistence <= 1:
        raise ValueError("persistence must be in [0, 1]")
    if acceleration_std <= 0:
        raise ValueError("acceleration_std must be positive")
    if not 0 <= redraw_probability <= 1:
        raise ValueError("redraw_probability must be in [0, 1]")
    v = grid.velocities
    squared = np.sum((v[None, :, :] - persistence * v[:, None, :]) ** 2, axis=-1)
    log_kernel = -0.5 * squared / acceleration_std**2
    persistent = np.exp(log_kernel - log_kernel.max(axis=1, keepdims=True))
    persistent /= persistent.sum(axis=1, keepdims=True)
    n = grid.n_velocity
    prior = np.full(n, 1.0 / n) if prior is None else np.asarray(prior, float) / np.sum(prior)
    return (1 - redraw_probability) * persistent + redraw_probability * prior[None, :]


def stationary_distribution(matrix: np.ndarray) -> np.ndarray:
    """Left eigenvector of a row-stochastic matrix for eigenvalue 1, sum 1."""
    values, vectors = np.linalg.eig(matrix.T)
    vector = np.real(vectors[:, np.argmin(np.abs(values - 1))])
    vector = np.abs(vector)
    return vector / vector.sum()
```

Known limitation, recorded in the docstring: on a polar grid the points are
denser near zero speed, so the Gaussian kernel is not uniform in velocity
space. This is acceptable for the first version; Phase 2 measures recovery.

## D4. Drift stencil and wall rules

Also in `velocity.py`, host NumPy. One drift step moves velocity bin `k`'s mass
by `v_k * dt` with a multilinear split onto the `2**D` surrounding bins. That is
exact in the mean, with per-axis variance `f(1-f) * bin**2 <= bin**2 / 4`. A
bin-centre Gaussian with sigma below one bin is badly biased (the exploration
measured 0.2 cm → 0.003 cm at sigma = bin/4).

**Sub-steps.** `n_substeps = max(1, ceil(max_k max_a |v_ka| dt / bin_a))`.
The stencil is built for `dt / n_substeps`, so every displacement is at most
one bin per axis. Mass then cannot cross a one-bin wall in a single move.

**Walls.** If a stencil target bin is outside the grid or not interior, find
the smallest set `B` of moved axes whose reset to the source coordinate gives
an interior bin. Try single axes first, then pairs; the source bin itself is
always interior. When several sets of the same size work, split the weight
equally among them so the rule has no axis-order bias. That part of the mass
lands on the reset bin with target velocity:

- `reflect`: `grid.index_of(v_k with axes B negated)`; the grid must be closed
  under axis negation, checked at build time.
- `slide`: `grid.nearest(v_k with axes B set to 0)`.
- `stick`: `k` (velocity unchanged; this is today's mask-and-renormalize
  behaviour, kept for comparison).

All three keep every row summing to 1. The position error at a wall is under
one bin and the mass is conserved.

```python
import itertools


def drift_stencil(
    centers: np.ndarray,          # (n_full, D) canonical ij-ordered grid centres
    grid_shape: tuple[int, ...],
    interior: np.ndarray,         # (n_full,) bool
    grid: VelocityGrid,
    dt: float,                    # duration of ONE sub-step
    boundary: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """COO entries (source_flat, target_flat, weight) of one drift sub-step.

    Flat index = velocity * n_full + grid_bin. Sources are interior bins only;
    duplicate (source, target) pairs are summed by the caller.
    """
    D = len(grid_shape)
    if boundary not in ("reflect", "slide", "stick"):
        raise ValueError("boundary must be 'reflect', 'slide' or 'stick'")
    axes = [np.unique(centers[:, a]) for a in range(D)]
    steps = np.array([ax[1] - ax[0] for ax in axes])
    n_full = len(centers)
    mask_grid = interior.reshape(grid_shape)
    sources = np.flatnonzero(interior)
    source_coords = np.stack(np.unravel_index(sources, grid_shape), axis=1)
    rows, cols, weights = [], [], []
    for k, v in enumerate(grid.velocities):
        displacement = v * dt / steps
        if np.any(np.abs(displacement) > 1 + 1e-12):
            raise ValueError("sub-step displacement exceeds one bin")
        base = np.floor(displacement).astype(int)
        frac = displacement - base
        for corner in itertools.product((0, 1), repeat=D):
            corner = np.array(corner)
            weight = float(np.prod(np.where(corner == 1, frac, 1 - frac)))
            if weight == 0.0:
                continue
            offset = base + corner
            target = source_coords + offset
            unresolved = ~_is_interior(target, mask_grid)
            # interior targets keep velocity k
            ok = ~unresolved
            rows.append(k * n_full + sources[ok])
            cols.append(k * n_full + np.ravel_multi_index(target[ok].T, grid_shape))
            weights.append(np.full(ok.sum(), weight))
            moved = np.flatnonzero(offset != 0)
            for size in range(1, len(moved) + 1):
                if not unresolved.any():
                    break
                options = []
                for subset in itertools.combinations(moved, size):
                    candidate = target.copy()
                    candidate[:, subset] = source_coords[:, subset]
                    options.append((subset, candidate, _is_interior(candidate, mask_grid)))
                n_ok = np.sum([valid for _, _, valid in options], axis=0) * unresolved
                for subset, candidate, valid in options:
                    take = unresolved & valid
                    if not take.any():
                        continue
                    new_velocity = _wall_velocity(grid, k, subset, boundary)
                    rows.append(k * n_full + sources[take])
                    cols.append(new_velocity * n_full + np.ravel_multi_index(candidate[take].T, grid_shape))
                    weights.append(weight / n_ok[take])
                unresolved &= n_ok == 0
            assert not unresolved.any()  # resetting every moved axis is the source
    return np.concatenate(rows), np.concatenate(cols), np.concatenate(weights)


def _is_interior(coords, mask_grid):
    inside = np.all((coords >= 0) & (coords < np.array(mask_grid.shape)), axis=1)
    result = np.zeros(len(coords), dtype=bool)
    result[inside] = mask_grid[tuple(coords[inside].T)]
    return result


def _wall_velocity(grid, k, axes, boundary):
    v = grid.velocities[k].copy()
    if boundary == "stick":
        return k
    if boundary == "reflect":
        v[list(axes)] *= -1
        return int(grid.index_of(v)[0])
    v[list(axes)] = 0.0
    return int(grid.nearest(v)[0])
```

Velocity grids are checked against `boundary="reflect"` at build time: call
`grid.index_of` on every per-axis negation and re-raise with a message naming
the fix (for example, a polar grid with `n_headings % 4 != 0`).

## D5. MomentumBlock operator

Added to `transition_operators.py` next to `GaussianGridBlock` and registered
with `_register_operator` (`transition_operators.py:32-54`). It satisfies the
block contract used by `BlockTransitionOperator`, `RestrictedBlock`,
`FusedBlockTransition` and `LazyDenseTransition`: `shape`, `forward`,
`backward` and `entries`. `pair_products` and `fused` work through
`backward` (`transition_operators.py:402-485`).

Internally the block works on the **interior-compressed** layout
(`S * n_interior`). Its external shape stays `(S * n_full,) * 2` so
`state_sizes` and `restricted()` keep their meaning.

Forward and backward both use **gathers** from precomputed padded tables
(incoming and outgoing). Scatter-add with atomics is avoided because it is not
bitwise reproducible on GPU, and the checkpointed driver recomputes forward
passes during replay.

Transition per step: `T = M · D^n_substeps · B`. Here `M` is velocity mixing
(`A` acting on the velocity index), `D` the drift stencil (D4) and `B` an
optional per-velocity position blur. Forward is `p @ T`; backward is
`T @ v`, applied in exactly reverse order.

```python
@_register_operator
@dataclass(frozen=True)
class MomentumBlock:
    """Velocity mixing, then drift with wall rules, then optional blur.

    Bins are velocity-major (k * n_full + i). Shape (S * n_full, S * n_full).
    """

    mixing: object        # (S, S) row-stochastic velocity kernel A
    interior: object      # (n_int,) int32 interior grid indices
    in_index: object      # (S * n_int, E_in) int32 compressed sources of each target
    in_weight: object     # (S * n_int, E_in) one-sub-step weights (0 = padding)
    out_index: object     # (S * n_int, E_out) int32 compressed targets of each source
    out_weight: object    # (S * n_int, E_out)
    blur: object = None   # GaussianGridBlock over the full grid, or None
    n_full: int = field(default=0, metadata={"static": True})
    n_substeps: int = field(default=1, metadata={"static": True})

    @property
    def n_velocity(self):
        return np.shape(self.mixing)[0]

    @property
    def shape(self):
        size = self.n_velocity * self.n_full
        return (size, size)

    def _compress(self, values):
        return values.reshape(self.n_velocity, self.n_full)[:, self.interior]

    def _expand(self, compressed, dtype):
        full = jnp.zeros((self.n_velocity, self.n_full), dtype=dtype)
        return full.at[:, self.interior].set(compressed).ravel()

    def forward(self, values):
        p = jnp.matmul(
            jnp.asarray(self.mixing, values.dtype).T,
            self._compress(values),
            precision=jax.lax.Precision.HIGHEST,
        ).ravel()
        weight = jnp.asarray(self.in_weight, values.dtype)
        for _ in range(self.n_substeps):
            p = jnp.sum(p[self.in_index] * weight, axis=1)
        out = self._expand(p.reshape(self.n_velocity, -1), values.dtype)
        if self.blur is not None:
            out = jax.vmap(self.blur.forward)(out.reshape(self.n_velocity, self.n_full)).ravel()
        return _nan_result(out, values)

    def backward(self, values):
        v = values
        if self.blur is not None:
            v = jax.vmap(self.blur.backward)(v.reshape(self.n_velocity, self.n_full)).ravel()
        v = self._compress(v).ravel()
        weight = jnp.asarray(self.out_weight, values.dtype)
        for _ in range(self.n_substeps):
            v = jnp.sum(v[self.out_index] * weight, axis=1)
        v = jnp.matmul(
            jnp.asarray(self.mixing, values.dtype),
            v.reshape(self.n_velocity, -1),
            precision=jax.lax.Precision.HIGHEST,
        )
        return _nan_result(self._expand(v, values.dtype), values)

    def entries(self, rows, columns):
        """Host float64 entries via NumPy forward of unit rows (budgeted callers only)."""
        rows, columns = np.broadcast_arrays(rows, columns)
        result = np.zeros(rows.shape)
        for row in np.unique(rows):
            unit = np.zeros(self.shape[0]); unit[row] = 1.0
            dense_row = self._numpy_forward(unit)
            selected = rows == row
            result[selected] = dense_row[columns[selected]]
        return result
```

`_numpy_forward` mirrors `forward` in NumPy float64. It is used only by
`entries`, `to_dense` and the tests, and it serves as the reference for the
JAX path.

**Builder** (`transition_operators.py`, called from `_structured_block` for a
`Momentum` transition, see [contracts §1](shared-contracts.md#1-momentum-transition-type)):

1. Require a complete canonical Cartesian grid, using the same checks as
   `_gaussian_block` (`transition_operators.py:894-907`). Raise
   `UnsupportedTransitionError` for track-graph environments.
2. `A = velocity_transition_matrix(...)`, then
   `n_substeps = ceil(max |v| dt / bin)` and the stencil for `dt / n_substeps`.
3. Sum duplicate COO pairs (`np.unique` on `row * N + col` with
   `np.add.at`). Map full flat indices to compressed ones and build padded
   in/out tables, padding with index 0 and weight 0.
4. Assert on the host, in float64, that every interior row sums to 1 within
   1e-12, so the stencil is stochastic.
5. If `position_std` is set, `blur = _gaussian_block(RandomWalk(movement_var=position_std**2,
   environment_name=...), environment)` (`transition_operators.py:885-1004`),
   or raise if it is unsupported.

## D6. Hidden layout in the detector

Two layouts coexist in `_DetectorBase`, `models/base.py`:

- **Output layout**: today's `state_ind_`, `bin_sizes_` and
  `is_track_interior_state_bins_`
  (`initialize_state_index`, `models/base.py:1952-2004`), one bin per position.
  All result conversion keeps using it (`_convert_results_to_xarray`
  `models/base.py:4367-4551`, `_label_checkpointed_result` `:170-221`), so
  existing downstream code sees the usual `state_bins` layout.
- **Inference layout**: for a velocity-augmented state, `S` copies of the
  state's bins, velocity-major. New attributes are set in
  `initialize_state_index`:

```python
# after the existing loop; hidden[s] = S for a Momentum diagonal, else 1
self.hidden_sizes_ = np.asarray(hidden, dtype=int)
self.inference_bin_sizes_ = self.bin_sizes_ * self.hidden_sizes_
self.inference_state_ind_ = np.repeat(np.arange(n_states), self.inference_bin_sizes_)
# interior mask: each hidden state's position mask tiled S times
self.is_track_interior_inference_bins_ = np.concatenate([
    np.tile(mask, h) for mask, h in zip(per_state_masks, self.hidden_sizes_)])
# for every inference bin, the output bin it belongs to (full layouts)
self.inference_to_output_ = np.concatenate([
    offset + np.tile(np.arange(size), h)
    for offset, size, h in zip(output_offsets, self.bin_sizes_, self.hidden_sizes_)])
# velocity index of each inference bin (-1 for non-hidden states)
self.inference_velocity_ = np.concatenate([
    np.repeat(np.arange(h), size) if h > 1 else np.full(size, -1)
    for size, h in zip(self.bin_sizes_, self.hidden_sizes_)])
```

When no state is velocity-augmented, every inference attribute equals its
output counterpart, `inference_to_output_ == arange` and the reductions are
identities. The existing paths must then stay **bitwise unchanged**;
Phase 2's regression test checks this.

How each consumer switches to the inference layout:

| Consumer | Change |
|---|---|
| `initialize_initial_conditions` (`base.py:2006-2036`) | Hidden state: `np.kron(velocity_prior, position_ic)`. Default prior is `stationary_distribution(A)`. |
| `initialize_continuous_state_transition` (`base.py:2038-2223`) | Pass `self.inference_bin_sizes_` and per-state velocity priors to `build_transition_operator`. Dense representation with a hidden state raises `ValidationError` ("use transition_representation='structured' or 'auto'"). |
| `_structured_block` (`transition_operators.py:1007-1055`) | Destination vector of any block entering a hidden state is `np.kron(prior, mask / mask.sum())`. Source vector of any block leaving it is `np.tile(mask, S)`. Both are expressed as `UniformBlock(source, destination, normalization=1.0)` with a weighted destination; `UniformBlock` already multiplies by its destination values (`transition_operators.py:119-136`). |
| Likelihood assembly (`base.py:5168-5219` clusterless, `6435-6486` sorted) | Unchanged in the output layout, then expanded once: `log_likelihood[:, self._likelihood_expand_index_]`, a gather from interior output columns to interior inference columns. |
| `_predict` (`base.py:2713-2866`) and `_checkpointed_*` (`2891-3181`) | Use `inference_state_ind_` and `is_track_interior_inference_bins_`. Posteriors are reduced to the output layout with `SegmentSum` ([D7](#d7-driver-projections)), plus a velocity projection. |
| EM initial conditions (`base.py:3769-3784`) | For hidden states, update the position part from the reduced first row and keep the velocity prior: `kron(prior, position_row / sum)`. |
| `_choose_em_representation` (`base.py:3267-3304`) | Size by inference interior bins. |
| `most_likely_sequence` (`base.py:4057-4150`) | Raise `NotImplementedError` for hidden states (deferred). |
| `predict` | When a hidden state exists, check the decode bin width equals `1 / sampling_frequency` within the tolerance of `uniform_time_edges` (`time_edges.py:254`), because `v * dt` was built with it. Raise `ValidationError` otherwise. |

Restrictions in the first version, each validated with a clear error: at most
one velocity-augmented state per model; `Momentum` only on the diagonal; blocks
into or out of it must be `Uniform` or `Discrete`; its environment must be a
grid (no track graph); it cannot be Local or No-Spike.

## D7. Driver projections

`checkpointed_forward_backward` (`checkpointed_inference.py:455`) gains
`projections: Mapping[str, tuple[str, Projection]] | None = None`. Each key
is an output name; the value is `(source, projection)`, where `source` is one
of `"causal"`, `"predictive"`, `"acausal"` or `"log_likelihood"`. Projection
outputs are allowed in compact and spatial modes. Their dims are
`("time", f"{name}_bins")` and their length is `projection.n_outputs`.

```python
@_register_operator
@dataclass(frozen=True)
class SegmentSum:
    """(rows, n_bins) -> (rows, n_segments); bins with id == n_segments dropped."""
    segment_ids: object                       # (n_bins,) int32
    n_outputs: int = field(metadata={"static": True})

    def __call__(self, values, row_start):
        summed = jax.ops.segment_sum(values.T, self.segment_ids, self.n_outputs + 1)
        return summed[: self.n_outputs].T


@_register_operator
@dataclass(frozen=True)
class WeightedSums:
    """(rows, n_bins) -> (rows, m) = values @ weights."""
    weights: object                           # (n_bins, m)
    n_outputs: int = field(metadata={"static": True})

    def __call__(self, values, row_start):
        return jnp.matmul(values, jnp.asarray(self.weights, values.dtype),
                          precision=jax.lax.Precision.HIGHEST)
```

`row_start` is the global row index of `values[0]`. The driver always requests
full `chunk_size` rows (`checkpointed_inference.py:716-733`), so shapes stay
static. Projections that need per-row covariates (D9) slice their own
`(n_time, ...)` arrays with `jax.lax.dynamic_slice_in_dim`.

Where it hooks in:

- Allocation sits next to `checkpointed_inference.py:651-692`.
- Name validation goes next to `:602-605`.
- Per-chunk computation goes inside the output loop at `:924-943`, after
  `chunk_outputs` is filled: `chunk_outputs[name] = projection(source_value, first)`.

The detector's dense `_predict` path applies the same projection objects to its
full in-memory arrays with `row_start=0`.

Detector use: user output `acausal_posterior` (and `causal_posterior`) becomes
the projection `SegmentSum(output index of each interior inference bin)`, so
the result has the usual output layout. New outputs `acausal_velocity_posterior`
and `causal_velocity_posterior` use `SegmentSum(inference_velocity_,
n_outputs=S)`, with non-hidden bins mapped to the dropped id. Their dims are
`(time, velocity_bins)`, with coordinates `x_velocity` / `y_velocity`, or
`velocity` in 1-D.

## D8. Simulators

New module `src/non_local_detector/simulate/momentum.py`.

1. **Continuous-model trajectory** (realistic; not the grid model):

```python
def simulate_momentum_trajectory(
    n_steps, dt, environment, persistence, acceleration_std,
    redraw_probability=0.0, redraw_speed=None, boundary="reflect",
    start=None, initial_velocity=None, rng=None,
):
    """Off-grid integrated-AR(1) path inside environment.is_track_interior_.

    v_t = persistence * v_{t-1} + N(0, acceleration_std**2 I)  (else redraw:
    uniform heading, speed redraw_speed, with prob redraw_probability)
    x_t = x_{t-1} + v_t * dt; walls are checked per axis on the bin of the
    candidate position: a blocked axis keeps x_{t-1}[a] and negates (reflect),
    zeroes (slide) or keeps (stick) v[a].

    Returns position (n_steps, D), velocity (n_steps, D).
    """
```

2. **Exact grid-model sampler**, for calibration tests on small problems:
   `sample_from_operator(block, initial_bin, n_steps, rng)` samples a chain of
   joint bins using rows of `block.to_dense`-style host rows (`_numpy_forward`
   of a unit vector). It returns grid bin and velocity indices.

3. **Place cells and spikes**: `simulate_place_cells(environment, n_cells,
   field_std, peak_rate, rng)` puts centres on interior bins.
   `simulate_spikes_at_positions(place_cells, mental_position, time,
   peak_rate, rng)` returns a list of spike-time arrays. Spike counts at
   mental positions come from the existing N-D rate
   `simulate_place_field_firing_rate` (`simulate/_common.py:71`) and Poisson.
   Spike times are bin centre plus `U(-dt/2, dt/2)`. Do not use `[t, t+dt)`:
   decode bins from `time_edges_from_centers` are centred on samples.

4. **Replay session** (Phase 4): `simulate_replay_session(environment,
   behavior_position, events, place_cells, rng)` returns spikes and a
   per-row truth table (`state`, `mental_position`, `mental_velocity`).
   `events` is a list of `(start_row, duration_rows, kind, params)` where
   `kind` is one of `"momentum"`, `"diffusion"`, `"stationary"`,
   `"fragmented"` or `"no_spike"`. Rows outside events are Local: the mental
   position is the animal's position and the peak rate is the behavioural
   rate. Inside events the peak rate is `params["peak_rate"]`.

## D9. Direction measures

New module `src/non_local_detector/analysis/replay_direction.py`. Measures are
projections (D7) evaluated during inference, or post-hoc functions of the
velocity posterior. Every measure returns per-row probabilities of
categories; it never returns an average angle alone.

| Frame | Inputs | Categories | Implementation |
|---|---|---|---|
| Experienced flow | Behaviour position and velocity, interior grid | holding, forward, reverse, both, novel | Static `WeightedSums` over the hidden state's inference bins |
| Toward goal | Goal bins; environment distances | holding, toward, away, sideways | Static `WeightedSums`; goal direction = minus the gradient of the path distance to the nearest goal |
| Animal heading | Head direction per decode row | holding, ahead, behind, left, right | Post hoc from `acausal_velocity_posterior` (needs velocity only) |
| Radial from animal | Animal position per decode row | holding, outward, inward, sideways | Per-row projection, `dynamic_slice` of animal position by `row_start` |

**Experienced-flow field.** Bin behaviour samples with speed above
`min_speed` by position bin and heading bin. Use the same headings as the
velocity grid, or 16 bins for a Cartesian grid. Smooth spatially with the
environment's Gaussian (sigma = `smoothing_std`) and circularly over headings,
then normalize per bin into `H[i, h]`. Velocity bin `k` at position `i` is
forward-consistent if `H[i, heading(k)] >= consistency_threshold * max_h H[i, h]`
and reverse-consistent if the same holds for `heading(k) + pi`. Bins with
`|v_k| < min_mental_speed` are "holding". Thresholds are explicit arguments
with documented defaults (`consistency_threshold=0.5`).

**Angle categories.** These apply to toward-goal, animal-heading and radial.
For a unit reference `u`: forward if `cos(v, u) >= cos(45°)`, reverse if
`<= -cos(45°)`, otherwise sideways. Left and right split sideways by the
sign of the 2-D cross product.

**Theta-sweep descriptors** (post hoc). Given theta-cycle boundaries (rows),
each cycle's sweep vector is the summed posterior-mean mental velocity
(over the velocity-augmented state, weighted by its probability) times
`dt`. Report length, angle relative to head direction, and lateral sign.

**Null.** `rotate_reference(frame, angle)` rotates every reference direction
by `angle`. The event-level null distribution is the measure recomputed with
rotations drawn uniformly from (30°, 330°).
