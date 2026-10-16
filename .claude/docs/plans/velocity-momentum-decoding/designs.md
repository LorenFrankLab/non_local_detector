# Designs — velocity-augmented states

[← back to PLAN.md](PLAN.md) · [shared contracts](shared-contracts.md) · [overview](overview.md)

One section per component. Phases link here by anchor; task lists live in the
phase files. All units are cm and seconds unless stated.

**How much of each design is fixed.** Every section's stated behaviour,
interfaces and invariants (see
[shared-contracts §7](shared-contracts.md#7-invariants)) are what matter. How
much of the code is meant literally varies by section:

| Status | Sections | What it means |
|---|---|---|
| **Verified reference implementation** | D2, D3, D4, D4b | The code was run on test geometries and the stated results were checked (row sums, exact drift, junction branching, regression cases from review). Start from it; restructure freely, but keep the behaviour and re-run the same checks. |
| **Interface sketch** | D5, D6, D7, D8, D9, D10, D11 | Interfaces, invariants and the reasons given are the commitment. The internals are a plausible way to meet them. Replace them if you find a better one, and say why in the PR. |

- [D1. Joint state layout](#d1-joint-state-layout)
- [D2. Velocity grids](#d2-velocity-grids)
- [D3. Velocity transition kernel](#d3-velocity-transition-kernel)
- [D4. Drift stencil and wall rules](#d4-drift-stencil-and-wall-rules)
- [D4b. Graph drift stencil (1-D momentum on a track graph)](#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph)
- [D5. MomentumBlock operator](#d5-momentumblock-operator)
- [D6. Hidden layout in the detector](#d6-hidden-layout-in-the-detector)
- [D7. Driver projections](#d7-driver-projections)
- [D8. Simulators](#d8-simulators)
- [D9. Direction measures](#d9-direction-measures)
- [D10. Direction-coupled likelihood](#d10-direction-coupled-likelihood)
- [D11. Theta sweeps: simulation and labels](#d11-theta-sweeps-simulation-and-labels)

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
from scipy.sparse.csgraph import connected_components


def default_velocity_prior(grid: VelocityGrid) -> np.ndarray:
    """Uniform over velocity bins.

    For the symmetric grids built here (signed-speed, polar, Cartesian), the
    mean prior velocity is exactly zero.
    """
    return np.full(grid.n_velocity, 1.0 / grid.n_velocity)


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
    ``prior`` (default `default_velocity_prior`) — a sudden change of direction.

    Raises
    ------
    ValueError
        If the kernel, cast to float32 as it is used at run time, is not
        irreducible: some velocity bins can never be reached from others, so
        rows become absorbing. The message reports the smallest distance
        between grid velocities against ``acceleration_std`` and suggests a
        larger ``acceleration_std``, a finer grid, or ``redraw_probability > 0``.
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
    prior = default_velocity_prior(grid) if prior is None else np.asarray(prior, float) / np.sum(prior)
    kernel = (1 - redraw_probability) * persistent + redraw_probability * prior[None, :]
    n_components, _ = connected_components(
        kernel.astype(np.float32) > 0, directed=True, connection="strong"
    )
    if n_components != 1:
        spacing = np.min(
            np.linalg.norm(v[:, None] - v[None], axis=-1)[~np.eye(len(v), dtype=bool)]
        )
        raise ValueError(
            f"velocity kernel splits into {n_components} unreachable groups in float32 "
            f"(acceleration_std={acceleration_std} cm/s vs minimum grid spacing "
            f"{spacing:.3g} cm/s); increase acceleration_std, refine the grid, or set "
            "redraw_probability > 0"
        )
    return kernel
```

**Prior policy.** The velocity prior is used for entry into the state, for
redraws and for the initial conditions. It is **always explicit**: the
user's `velocity_prior`, or `default_velocity_prior` (uniform over bins). It
is never derived from the kernel's eigenvectors. An eigenvector solver on a
nearly reducible kernel returns an arbitrary vector from a degenerate
eigenspace. With the provisional 33-bin polar grid, persistence 0.98 and
acceleration_std 20 cm/s, that gave a prior mean velocity of
(+237.5, 0) cm/s. Sixteen rows were absorbing in float32, the
eigenvalue-1 eigenspace had 17 dimensions, and `pi @ A ≈ pi` still passed.
The irreducibility check above rejects that configuration.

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

**Walls.** A stencil target is *reachable* if it is interior and, when it
differs from the source on more than one axis, every intermediate bin is
interior too. An intermediate bin is the source moved along a proper,
non-empty subset of the moved axes; in 2-D, that is both bins that share a side
with the source and the target. This **no corner cutting** rule stops a
diagonal move from crossing a one-bin diagonal barrier. Example: blocked bins
on `i + j = 3`, and a step from (1, 1) to (2, 2). Destination checks alone
would let all the mass through; the review reproduced this. The builder
supports `D` in {1, 2} and raises otherwise.

If a target is not reachable, find the smallest set `B` of moved axes whose
reset to the source coordinate gives a reachable bin. Try single axes first, then pairs; the source bin itself is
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
    if D not in (1, 2):
        raise ValueError("drift_stencil supports 1-D and 2-D grids")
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
            unresolved = ~_is_reachable(source_coords, target, mask_grid)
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
                    options.append(
                        (subset, candidate, _is_reachable(source_coords, candidate, mask_grid))
                    )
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


def _is_reachable(source_coords, target, mask_grid):
    """Interior target with every intermediate bin interior (no corner cutting)."""
    result = _is_interior(target, mask_grid)
    moved = target != source_coords                      # (n, D)
    for size in range(1, target.shape[1]):
        for subset in itertools.combinations(range(target.shape[1]), size):
            intermediate = source_coords.copy()
            intermediate[:, subset] = target[:, subset]
            # only a proper subset of the moved axes forms an intermediate
            applies = moved[:, subset].all(axis=1) & (
                moved.sum(axis=1) > size
            )
            result &= ~applies | _is_interior(intermediate, mask_grid)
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

## D4b. Graph drift stencil (1-D momentum on a track graph)

For environments with a `track_graph`, position is linearized: one bin per row
of `place_bin_centers_nodes_df_`. That table is sorted by `linear_position`
and aligned with `place_bin_centers_`; gap bins have `edge_id == -1`
(`environment.py:1694-1745`). The velocity grid is 1-D
(`signed_speed_grid`). **The sign is relative to the bin's edge: +
means increasing linear position along that edge.** Drift follows graph
connections (`track_graph_with_bin_centers_edges_`), never the linear
coordinate. Mass therefore never crosses the inserted `edge_spacing` gaps or
jumps to a segment that is merely adjacent in the 1-D coordinate.

**Neighbours.** For each interior bin `b` and side `s` in {+1, -1}, the
side-`s` neighbours are the nearest bin-centre nodes reached from `b`'s node
by walking through non-centre nodes (bin-edge and original track nodes),
with their path distance:

- Same edge: the next bin along the edge, arriving with sign `s`.
- Across a junction: one bin per other incident edge. The arrival sign is `+`
  if the bin is its edge's lowest-`linear_position` bin (entering at its
  start) and `-` if it is the highest. Each edge must have ≥ 2 bins, or the
  builder raises (otherwise the entry end would be ambiguous).

**One sub-step** for velocity `v_k` (`s = sign(v_k)`) from bin `b`. Each
side-`s` neighbour `j` sits at path distance `d_j` and has branch weight
`w_j` (normalized, uniform by default):

- Neighbour `j` receives `w_j * |v_k| dt / d_j`, arriving with velocity
  `grid.index_of(sigma_j * |v_k|)`, where `sigma_j` is its arrival sign.
- The rest, `1 - sum_j w_j |v_k| dt / d_j`, stays at `(b, k)`.
- The expected path displacement is `sum_j (w_j |v_k| dt / d_j) d_j = |v_k| dt`
  **exactly**, for any branch weights and unequal neighbour distances. An
  earlier rule (one moved fraction from the unweighted mean spacing, then
  split by weight) gave 0.1956 cm instead of 0.2 cm with 9:1 weights on a
  fitted Y-track; the review reproduced 0.1784 cm on another graph.
- **Dead end** (no side-`s` neighbour, e.g. a reward port). A fraction
  `|v_k| dt / d_b` stays at `b` with velocity `-v_k` (`dead_end="reflect"`),
  zero (`"stop"`) or `v_k` (`"stick"`). Here `d_b` is the bin's own spacing:
  the distance to its nearest same-edge neighbour, which exists because every
  edge has ≥ 2 bins. It is never a hard-coded constant.
- Zero velocity: all weight stays.

**Sub-steps.** `n_substeps = ceil(max |v| dt / graph_min_spacing(environment))`,
where `graph_min_spacing` is the smallest neighbour distance in the graph.
That distance also bounds every `d_b`, so every per-branch fraction is ≤ 1.
For 1,280 cm/s at 500 Hz on 2 cm bins this gives two sub-steps; the earlier
`1.0` dead-end spacing raised "exceeds one bin" there.

Neighbours reuse `environment_graph` (`likelihoods/diffusion.py:594-685`).
It already contracts `track_graph_with_bin_centers_edges_` to an interior
bin-centre adjacency graph with `"distance"` edge weights, links arms at
junctions and excludes gap bins. Its result is cached on the environment.

Checks run on fitted track graphs (Y-track fixture, and a Y-track with 7, 9
and 12 cm edges at 2 cm bins):

- Interior rows sum to 1 and are non-negative for every dead-end rule.
- No mass enters gap bins.
- Mass leaving an arm toward the junction splits into the other arms' first
  bins with arrival sign +.
- Weighted mean displacement is exact.
- 1,280 cm/s with two sub-steps builds.

```python
import numpy as np

from non_local_detector.likelihoods.diffusion import environment_graph


def _bin_sides(environment):
    """Neighbours by side and each bin's own spacing.

    Returns
    -------
    sides : dict[(int, int), list[(int, int, float)]]
        (bin, side) -> [(neighbour_bin, arrival_sign, path_distance)].
    own_spacing : dict[int, float]
        Distance from each interior bin to its nearest same-edge neighbour.
    interior_bins : np.ndarray
    """
    graph, node_order, _ = environment_graph(environment)
    table = environment.place_bin_centers_nodes_df_
    edge_id = table.edge_id.to_numpy()
    linear = table.linear_position.to_numpy()
    edges = np.unique(edge_id[edge_id >= 0])
    if any(np.count_nonzero(edge_id == e) < 2 for e in edges):
        raise ValueError("every track edge needs at least 2 bins for momentum")
    lo = {e: linear[edge_id == e].min() for e in edges}
    hi = {e: linear[edge_id == e].max() for e in edges}
    sides, own_spacing = {}, {}
    for node in graph.nodes:
        b = int(node_order[node])
        for neighbour in graph.neighbors(node):
            j = int(node_order[neighbour])
            distance = graph.edges[node, neighbour]["distance"]
            if edge_id[j] == edge_id[b]:
                side = arrival = int(np.sign(linear[j] - linear[b]))
                own_spacing[b] = min(own_spacing.get(b, np.inf), distance)
            else:  # through a junction: leave b's edge at its high or low end
                side = 1 if np.isclose(linear[b], hi[edge_id[b]]) else -1
                arrival = 1 if np.isclose(linear[j], lo[edge_id[j]]) else -1
            sides.setdefault((b, side), []).append((j, arrival, distance))
    return sides, own_spacing, np.sort(np.asarray(node_order))


def graph_min_spacing(environment):
    """Smallest neighbour path distance; sizes the sub-steps."""
    sides, _, _ = _bin_sides(environment)
    return min(d for neighbours in sides.values() for _, _, d in neighbours)


def graph_drift_stencil(environment, grid, dt, dead_end="reflect", branch_weights=None):
    """COO (source_flat, target_flat, weight) of one drift sub-step on a track graph.

    Parameters
    ----------
    environment : Environment
        Fitted with a track_graph (1-D linearized bins).
    grid : VelocityGrid
        1-D signed-speed grid; + means increasing linear position on the edge.
    dt : float
        Duration of one sub-step, s. Requires ``max |v| dt <= graph_min_spacing``.
    dead_end : {"reflect", "stop", "stick"}
    branch_weights : dict[(int, int), dict[int, float]] | None
        (bin, side) -> {neighbour bin: weight}. Missing keys (and None) mean
        uniform; only junction keys normally need entries.

    Returns
    -------
    rows, cols, weights : np.ndarray
        Flat index = velocity * n_full + bin. Duplicates are summed by the caller.
    """
    if grid.n_dims != 1:
        raise ValueError("graph momentum needs a 1-D signed-speed grid")
    if dead_end not in ("reflect", "stop", "stick"):
        raise ValueError("dead_end must be 'reflect', 'stop' or 'stick'")
    sides, own_spacing, interior_bins = _bin_sides(environment)
    branch_weights = branch_weights or {}
    n_full = len(environment.place_bin_centers_)
    rows, cols, weights = [], [], []
    for k, (v,) in enumerate(grid.velocities):
        for b in interior_bins:
            source = k * n_full + b
            if v == 0:
                rows.append(source); cols.append(source); weights.append(1.0)
                continue
            side = int(np.sign(v))
            neighbours = sides.get((b, side), [])
            if not neighbours:  # dead end: geometry-derived spacing
                fraction = abs(v) * dt / own_spacing[b]
                if fraction > 1 + 1e-12:
                    raise ValueError("sub-step displacement exceeds the bin spacing")
                target_velocity = {
                    "reflect": int(grid.index_of(np.array([[-v]]))[0]),
                    "stop": grid.zero_index,
                    "stick": k,
                }[dead_end]
                rows += [source, source]
                cols += [source, target_velocity * n_full + b]
                weights += [1 - fraction, fraction]
                continue
            given = branch_weights.get((b, side))
            share = np.array(
                [1.0 if given is None else given[j] for j, _, _ in neighbours]
            )
            share = share / share.sum()
            moved = []
            for (j, arrival, distance), w in zip(neighbours, share):
                if abs(v) * dt / distance > 1 + 1e-12:
                    raise ValueError("sub-step displacement exceeds the bin spacing")
                moved.append(w * abs(v) * dt / distance)
                target_velocity = int(grid.index_of(np.array([[arrival * abs(v)]]))[0])
                rows.append(source); cols.append(target_velocity * n_full + j)
                weights.append(moved[-1])
            rows.append(source); cols.append(source); weights.append(1 - sum(moved))
    return np.asarray(rows), np.asarray(cols), np.asarray(weights)


def graph_bin_tangents(environment):
    """Unit (x, y) direction of + travel at each bin, from node positions.

    Used to turn edge-relative signed speed into physical velocity. Each
    bin's tangent points from it toward its + same-edge neighbour (or away
    from its - neighbour at the + end of the edge). Rows for gap bins are NaN.

    Returns
    -------
    tangents : np.ndarray, shape (n_full, 2)
    """
    sides, _, interior_bins = _bin_sides(environment)
    table = environment.place_bin_centers_nodes_df_
    xy = table[["x_position", "y_position"]].to_numpy(dtype=float)
    edge_id = table.edge_id.to_numpy()
    tangents = np.full((len(table), 2), np.nan)
    for b in interior_bins:
        j, side = next(
            (j, side)
            for side in (1, -1)
            for j, _, _ in sides.get((b, side), [])
            if edge_id[j] == edge_id[b]
        )
        direction = side * (xy[j] - xy[b])
        tangents[b] = direction / np.linalg.norm(direction)
    return tangents
```
**Behavioural branch weights.** `behavioral_branch_weights(environment,
track_segment_id, time)` counts the animal's edge-to-edge transitions at each
junction and adds one (Laplace) to every allowed branch. It is used from
Phase 3 on real geometries.

Reflection closure is automatic for signed-speed grids. `position_std` blur
is not supported on graphs (it raises): Gaussian blur along a graph needs
graph distances, and a non-zero `|v|` already spreads mass.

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

1. If `environment.track_graph` is set, use `graph_drift_stencil` (D4b).
   Otherwise require a complete canonical Cartesian grid, using the same checks
   as `_gaussian_block` (`transition_operators.py:894-907`), and use
   `drift_stencil` (D4).
2. `A = velocity_transition_matrix(...)`, then
   `n_substeps = ceil(max |v| dt / bin)` and the stencil for `dt / n_substeps`.
3. Sum duplicate COO pairs (`np.unique` on `row * N + col` with
   `np.add.at`). Map full flat indices to compressed ones and build padded
   in/out tables, padding with index 0 and weight 0.
4. Assert on the host, in float64, that every interior row sums to 1 within
   1e-12, so the stencil is stochastic.
5. If `position_std` is set (grids only; the default is None),
   `blur = _gaussian_block(RandomWalk(movement_var=position_std**2,
   environment_name=...), environment)` (`transition_operators.py:885-1004`),
   or raise if it is unsupported.

   **Blur has `RandomWalk` semantics and can cross thin walls.** It is a
   masked, renormalized separable Gaussian between bin centres. It does not
   look at the bins in between, so mass can jump a wall thinner than about
   2σ. Measured across a one-bin wall: 1.3% at movement_var 0.5, 7.8% at 1.0
   and 18.7% at 2.0 cm². The no-wall-crossing guarantee (invariant 7) therefore
   covers the **drift** only. The docstring and `docs/velocity_transitions.md`
   state this exception.

   It is kept this way on purpose. Blur is optional and off by default.
   Tracks use the graph representation, which has no blur. And this
   equivalence is what lets the zero-velocity momentum state reproduce
   today's `RandomWalk` exactly in the Phase 2 and 6 regression tests. A
   wall-respecting blur (nearest-neighbour diffusion on the interior
   adjacency) is deferred ([overview Q8](overview.md#open-questions)).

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
# after the existing loop. Whether a state is velocity-augmented is decided by
# its transition type, never by its bin count: Momentum(VelocityGrid([[0, 0]]))
# has S = 1 but is still velocity-augmented.
# has_velocity[s] = isinstance(continuous_transition_types[s][s], Momentum)
# hidden[s] = that Momentum's n_velocity if has_velocity[s] else 1
self.has_velocity_ = np.asarray(has_velocity, dtype=bool)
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
# velocity index of each inference bin (-1 for states without velocity)
self.inference_velocity_ = np.concatenate([
    np.repeat(np.arange(h), size) if has else np.full(size, -1)
    for size, h, has in zip(self.bin_sizes_, self.hidden_sizes_, self.has_velocity_)])
```

When no state is velocity-augmented (`not self.has_velocity_.any()`), every inference attribute equals its
output counterpart, `inference_to_output_ == arange` and the reductions are
identities. The existing paths must then stay **bitwise unchanged**;
Phase 2's regression test checks this.

How each consumer switches to the inference layout:

| Consumer | Change |
|---|---|
| `initialize_initial_conditions` (`base.py:2006-2036`) | Hidden state: `np.kron(velocity_prior, position_ic)`. The prior is the explicit `Momentum.velocity_prior`, or `default_velocity_prior` (D3); it is never kernel-derived. |
| `initialize_continuous_state_transition` (`base.py:2038-2223`) | Pass `self.inference_bin_sizes_` and per-state velocity priors to `build_transition_operator`. Dense representation with a hidden state raises `ValidationError` ("use transition_representation='structured' or 'auto'"). |
| `_structured_block` (`transition_operators.py:1007-1055`) | Destination vector of any block entering a hidden state is `np.kron(prior, mask / mask.sum())`. Source vector of any block leaving it is `np.tile(mask, S)`. Both are expressed as `UniformBlock(source, destination, normalization=1.0)` with a weighted destination; `UniformBlock` already multiplies by its destination values (`transition_operators.py:119-136`). |
| Likelihood assembly (`base.py:5168-5219` clusterless, `6435-6486` sorted) | Unchanged in the output layout, then expanded once: `log_likelihood[:, self._likelihood_expand_index_]`, a gather from interior output columns to interior inference columns. |
| `_predict` (`base.py:2713-2866`) | Use `inference_state_ind_` and `is_track_interior_inference_bins_`. It **keeps returning joint (inference-layout) arrays**, because dense EM passes its causal, predictive and acausal posteriors to `_discrete_transition_statistics` with the interior transition (`base.py:3627-3729`). Reduction to the output layout and the velocity marginal happens only when `predict` builds user results. |
| `_checkpointed_*` (`base.py:2891-3181`) | Same layout switch. User-facing posteriors are requested as `HiddenMarginal` projections ([D7](#d7-driver-projections)). EM E-steps request no spatial projection; they use transition statistics and `first_smoothed`, both in the inference layout. |
| EM initial conditions (`base.py:3769-3784`) | For hidden states, update the position part from `first_smoothed` summed over velocity, and keep the velocity prior: `kron(prior, position_row / sum)`. |
| `_choose_em_representation` (`base.py:3267-3304`) | When `self.has_velocity_.any()`, always keep the operator (structured, checkpointed EM) and log why. Dense EM is never chosen for these models in this version. |
| `most_likely_sequence` (`base.py:4057-4150`) | Raise `NotImplementedError` for hidden states (deferred). |
| Time-step check | New `_validate_hidden_time_step(time_edges)` on `_DetectorBase`. When `self.has_velocity_.any()`, the decode bin width from `uniform_time_edges` (`time_edges.py:254`) must equal `1 / sampling_frequency` within that function's tolerance, because `v * dt` was built with it; otherwise raise `ValidationError`. Called at the start of **both** `predict` methods, and at the start of `_DetectorBase.estimate_parameters` (`base.py:3306`, which receives its own `time_edges`), before any likelihood or E-step work. Both subclass `estimate_parameters` overrides delegate to it (`base.py:5792`, `:6968`). |

Restrictions, each validated with a clear error:

- Velocity-augmented states per model: at most one through Phase 4. At most
  two from Phase 5 (the forward- and reverse-consistent pair, D10), and the
  two must share environment, velocity grid and kernel.
- `Momentum` only on the diagonal.
- Blocks into or out of a velocity-augmented state must be `Uniform` or
  `Discrete`.
- It cannot be Local or No-Spike.
- Multi-environment models (one momentum state per environment) are out of
  scope. Remote replay of another environment still needs the existing
  multi-environment models.

Grids use D4 and track graphs use D4b.

## D7. Driver projections

`checkpointed_forward_backward` (`checkpointed_inference.py:455`) gains
`projections: Mapping[str, tuple[str, Projection]] | None = None`. Each key
is an output name; the value is `(source, projection)`, where `source` is one
of `"causal"`, `"predictive"`, `"acausal"` or `"log_likelihood"`. Projection
outputs are allowed in compact and spatial modes. Their dims are
`("time", f"{name}_bins")` and their length is `projection.n_outputs`.

Reductions use static slices, reshapes and `jnp.sum`, or matmuls. They never
use `jax.ops.segment_sum` or scatter-add. Those lower to repeated-index
accumulation, which the driver already avoids for state marginals because of
float32 roundoff (`_sum_state_rows`, `checkpointed_inference.py:329-337`), and
which is not bitwise repeatable on GPU.

After interior restriction, a velocity-augmented state's bins are one
contiguous, velocity-major slice of the row. With `n_int` interior positions,
`values[:, start : start + S * n_int]` reshapes to `(rows, S, n_int)`.

```python
@_register_operator
@dataclass(frozen=True)
class HiddenMarginal:
    """Sum the velocity-augmented state's bins over velocity or over position.

    over="velocity": (rows, n_inference) -> (rows, n_output), the output
    layout; other states' columns pass through unchanged.
    over="position": (rows, n_inference) -> (rows, S), the joint probability
    of (hidden state, velocity k).
    """
    start: int = field(metadata={"static": True})
    n_velocity: int = field(metadata={"static": True})
    n_position: int = field(metadata={"static": True})
    over: str = field(metadata={"static": True})
    n_outputs: int = field(metadata={"static": True})

    def __call__(self, values, row_start):
        stop = self.start + self.n_velocity * self.n_position
        block = values[:, self.start:stop].reshape(
            values.shape[0], self.n_velocity, self.n_position
        )
        if self.over == "position":
            return jnp.sum(block, axis=2)
        return jnp.concatenate(
            [values[:, : self.start], jnp.sum(block, axis=1), values[:, stop:]],
            axis=1,
        )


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
- **Replay and cache decisions must count projection sources.** Today the
  driver decides two things from fixed output names:
  - whether a cached chunk may keep only filtered rows
    (`cache_rows`, `checkpointed_inference.py:771-775`);
  - whether the replayed forward pass keeps predictive rows
    (`keep_predictive`, `:896-899`).

  If those decisions ignored projections, a projection with source
  `"predictive"` or `"log_likelihood"` would receive `None` on a cached or
  non-predictive replay (`:879-881`). Compute both from the union of output
  names and projection sources:

  ```python
  sources = {source for source, _ in (projections or {}).values()}
  needs_predictive = bool(outputs & {"predictive_posterior",
                                     "predictive_state_probabilities"}) or "predictive" in sources
  needs_likelihood = "log_likelihood" in outputs or "log_likelihood" in sources
  cache_rows = not (needs_predictive or needs_likelihood)
  # ... keep_predictive=needs_predictive in the replayed _forward_chunk call
  ```

The detector's dense `_predict` path returns joint arrays (D6). `predict`
applies the same projection objects to them with `row_start=0` when building
results.

Detector use (checkpointed): user output `acausal_posterior` (and
`causal_posterior`) becomes `HiddenMarginal(over="velocity")`, so the result
has the usual output layout. New outputs `acausal_velocity_posterior` and
`causal_velocity_posterior` use `HiddenMarginal(over="position")`. Their dims
are `(time, velocity_state, velocity_bins)`, with coordinates
`x_velocity` / `y_velocity`, or `velocity` in 1-D.

**Physical mental velocity.** On a track graph, `velocity` is signed speed
*relative to each bin's edge*, so its physical direction depends on position.
Two joint posteriors can share the same position and signed-speed marginals
yet have opposite physical velocities. The velocity marginal alone therefore
cannot give a heading on graphs, and anything that needs physical direction
must be projected from the joint first. The detector always adds
`acausal_mental_velocity` (and `causal_mental_velocity` with `"filter"`),
with dims `(time, velocity_state, velocity_axis)`. It is a `WeightedSums`
projection with weights `v_phys(k, i)`, restricted to each velocity
state's bins:

- 2-D grid: `v_phys(k, i) = v_k`;
- track graph: `v_phys(k, i) = v_k * graph_bin_tangents(environment)[i]`
  (D4b), in cm/s along x and y;
- 1-D grid (no track graph): `v_k`, one axis.

Values are joint-weighted sums, `sum over (k, i) of P(state, k, i) * v_phys(k, i)`.
Divide by the state probability for the conditional mean.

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

   Track-graph variant: `simulate_graph_momentum_trajectory(n_steps, dt,
   environment, persistence, acceleration_std, dead_end="reflect",
   branch_weights=None, start_bin=None, rng=None)`. It uses the same AR(1)
   on signed speed and continuous position along edges. At a junction it
   picks a branch with the branch weights. It returns linear position,
   2-D position (from the node table) and signed speed.

2. **Exact grid-model sampler**, for calibration tests on small problems:
   `sample_from_operator(block, initial_bin, n_steps, rng)` samples a chain of
   joint bins using rows of `block.to_dense`-style host rows (`_numpy_forward`
   of a unit vector). It returns grid bin and velocity indices.

3. **Place cells and spikes**: `simulate_place_cells(environment, n_cells,
   field_std, peak_rate, rng)` puts centres on interior bins.
   `simulate_spikes_at_positions(place_cells, mental_position, time,
   peak_rate, rng, *, segments=None, participation=1.0, rate_gain_std=0.0,
   overdispersion=None, direction_fields=None, mental_direction=None)`
   returns a list of spike-time arrays.
   - The rate at the mental position comes from the existing N-D rate
     `simulate_place_field_firing_rate` (`simulate/_common.py:71`).
   - With `direction_fields`, each cell has one field per direction group and
     the group of `mental_direction` is used (D10). On a graph the groups are
     the two travel directions; in 2-D they are heading sectors.
   - Realism options apply per `segments` (row ranges, e.g. events):
     - each cell takes part with probability `participation`;
     - its rate is scaled by a lognormal gain with log-std `rate_gain_std`;
     - counts are Poisson, or gamma-Poisson with shape `overdispersion`
       (smaller = more overdispersed).
   - Spike times are bin centre plus `U(-dt/2, dt/2)`. Do not use
     `[t, t+dt)`: decode bins from `time_edges_from_centers` are centred on
     samples.

   Recovery tests use the realism options. A test that passes only with
   `participation=1`, no gain variability and Poisson counts must say so in
   its name and docstring.

4. **Replay session** (Phase 6): `simulate_replay_session(environment,
   behavior_position, events, place_cells, rng, *, theta=None)` returns
   spikes and a per-row truth table. The table's columns are `state`,
   `mental_position`, `mental_velocity`, `distance_ahead` (signed, along the
   animal's heading or the graph), `theta_phase`, and `event_start_distance`
   (on event rows). `events` is a list of
   `(start_row, duration_rows, kind, params)`, where `kind` is one of:
   - `"momentum"`;
   - `"diffusion"`;
   - `"stationary"`;
   - `"hover_jump"`: hold for `hover_ms` (e.g. 20–40 ms, slow-gamma
     periods), then jump `step_cm` along the path, repeated;
   - `"fragmented"`;
   - `"no_spike"`.

   Rows outside events follow the animal. With `theta` (D11) set, running
   rows carry theta sweeps; otherwise the mental position is the animal's
   position. Inside events the peak rate, participation and gain come from
   `params`.

## D9. Direction measures

New module `src/non_local_detector/analysis/replay_direction.py`. Measures are
projections (D7) evaluated during inference, or post-hoc functions of the
velocity posterior. Every measure returns per-row probabilities of
categories; it never returns an average angle alone.

| Frame | Inputs | Categories | Implementation |
|---|---|---|---|
| Experienced flow | Behaviour position and velocity, interior grid | holding, forward, reverse, both, novel | Static `WeightedSums` over the hidden state's inference bins |
| Toward goal | Goal bins; environment distances | holding, toward, away, sideways | Static `WeightedSums`; goal direction = minus the gradient of the path distance to the nearest goal |
| Animal heading | Head direction per decode row | holding, ahead, behind, left, right | **2-D grid:** post hoc from `acausal_velocity_posterior`, valid because `v_phys` does not depend on position there. **Track graph:** per-row projection on the joint, comparing `v_phys(k, i)` (edge tangents) with the head direction from `dynamic_slice` by `row_start`; the velocity marginal is insufficient (see D7). |
| Radial from animal | Animal position per decode row | holding, outward, inward, sideways | **2-D:** per-row projection comparing `v_phys(k, i)` with `x_i - animal_t`. **Graph:** per-row projection on the sign of the change in graph distance from the animal's bin when moving from `i` in direction `sign(v_k)`. It uses a precomputed interior distance matrix (`n_int²`; small on graphs), gathered at the animal's bin for each row. |

**Experienced-flow field.** Bin behaviour samples with speed above
`min_speed` by position bin and heading bin. Use the same headings as the
velocity grid, or 16 bins for a Cartesian grid. Smooth spatially with the
environment's Gaussian (sigma = `smoothing_std`) and circularly over headings,
then normalize per bin into `H[i, h]`. Velocity bin `k` at position `i` is
forward-consistent if `H[i, heading(k)] >= consistency_threshold * max_h H[i, h]`
and reverse-consistent if the same holds for `heading(k) + pi`. Bins with
`|v_k| < min_mental_speed` are "holding". Thresholds are explicit arguments
with documented defaults (`consistency_threshold=0.5`). On a track graph the
two "headings" are the two travel directions along each edge (D4b sign
convention), so H has two columns per bin.

If Phase 5's forward-/reverse-consistent momentum states are present,
report their posterior probabilities beside the experienced-flow measure.
They are two independent readings of replay direction: one from the dynamics
plus behaviour, one from direction-tuned fields.

**Angle categories.** These apply to toward-goal, animal-heading and radial.
For a unit reference `u`: forward if `cos(v, u) >= cos(45°)`, reverse if
`<= -cos(45°)`, otherwise sideways. Left and right split sideways by the
sign of the 2-D cross product.

**Theta-sweep descriptors** (post hoc). Cut cycles at a fixed theta phase.
Each cycle's sweep vector is `dt` times the sum over its rows of
`acausal_mental_velocity` (physical, D7). It is never computed from the
velocity marginal, which on graphs is edge-relative. Report length, angle
relative to head direction and lateral sign. On graphs also report the branch
entered past a junction, from the position marginal.

**Theta-phase null.** Permuting whole cycles does not remove phase locking.
Each cycle keeps its own phase trace aligned with its own decoded activity,
and with a fixed-frequency simulator every cycle has the same trace, so a
permutation changes nothing. The null therefore adds a random offset to each
cycle's phase:

- `theta_phase_null(theta_phase, cycle_ids, rng)` returns
  `(theta_phase + phi_c) mod 2pi`, with `phi_c ~ Uniform(0, 2pi)` drawn
  independently per original cycle.
- Cycles are then re-cut on the offset phase and every descriptor is
  recomputed. If the cut phase was chosen by maximizing sweep length,
  re-optimize it inside each null draw, so the null pays the same selection
  cost.
- The locking statistic is the Rayleigh resultant length of sweep-reset
  phases. Report the true value against the null distribution from 1,000
  draws.

**Null for reference frames.** `rotate_reference(frame, angle)` rotates every
reference direction by `angle`. The event-level null distribution is the
measure recomputed with rotations drawn uniformly from (30°, 330°).

## D10. Direction-coupled likelihood

Built in Phase 5, and only if Phase 4 shows direction-conditioned fields
predict held-out running spikes better than pooled fields. "Inbound/outbound"
maps are established on linear tracks and the W-track, but not on tracks in
general. So this design never names maps. It conditions fields on the
direction of travel and lets two states differ only in how that direction
relates to the replayed motion.

**Direction groups.** `G` groups plus a pooled group:

- track graph: `G = 2`, the two travel directions along an edge (D4b sign);
- 2-D: `G = H` heading sectors, with `H` even so the opposite sector is
  `(h + H/2) mod H`;
- open fields are expected to favour pooled fields (one group). Phase 4
  decides.

**Encoding.** Fit a pooled encoding model on all training samples, plus one
model per direction group on the samples whose behavioural direction falls in
that group (speed > `min_speed`). Store them as
`encoding_model_[(environment_name, ("direction", g))]` beside the pooled
`encoding_model_[(environment_name, encoding_group)]`. A sector with
low occupancy at a position must not invent a field. Phase 4 measures whether
plain per-group fits overfit, by held-out likelihood. If they do, Phase 5
uses a shrinkage estimate (group field pulled toward the pooled field by
occupancy) instead.

**Coupling.** `Momentum.direction_coupling` is one of:

- `None`: every velocity bin uses the pooled likelihood (Phases 1–4 behaviour);
- `"forward"`: velocity bin `k` with direction group `g(k)` uses group
  `g(k)`'s likelihood. The replay moves the way the cells were tuned.
- `"reverse"`: uses the opposite group's likelihood. The sequence is played
  backward relative to the tuning.

The zero-velocity bin always uses pooled. A model may hold one `"forward"`
and one `"reverse"` momentum state, which share environment, grid and kernel.
On a linear track they are exactly "outbound map, outbound motion" and
"outbound map, inbound motion"; no map labels are needed. Neither replay
direction is penalized, because both states are always present.

**Likelihood assembly.** Compute the pooled and `G` direction likelihoods
once each, in the output layout, as columns `(G + 1) * n_int`. The expansion
for a coupled state is a gather: inference bin `(k, i)` reads column
`group_column(k, coupling) * n_int + i`. This generalizes the single
`_likelihood_expand_index_` (D6) to one gather index per state. Cost:
`G + 1` likelihood evaluations instead of 1.

## D11. Theta sweeps: simulation and labels

**Decision (2026-10-16).** The part of a theta sweep that moves away from the
animal counts as **non-local**; the part near the animal stays Local. Labels
are therefore expected to switch within a theta cycle. Every detector
evaluation reports labels by running state, theta phase and distance ahead of
the animal.

**Simulated sweeps** (`theta=` in `simulate_replay_session`):

- Theta phase advances at `theta_frequency` (default 8 Hz).
- In each cycle, while the animal runs at speed `u`, the mental position
  moves along the animal's heading (2-D) or along the graph in the travel
  direction (1-D, branching at junctions). It goes linearly from
  `-behind_cm` to `ahead_cm(u) = ahead_base_cm + ahead_gain_s * u`, then
  resets at the cycle boundary. Sweeps extend further ahead at higher speed
  ([Gupta et al. 2012](https://www.nature.com/articles/nn.3138)).
- At junctions, `alternate=True` sends successive cycles down alternating
  branches ([Kay et al. 2020](https://www.biorxiv.org/content/10.1101/528976v2)).
- Spikes come from the mental position with the behavioural rate.

**Truth labels for evaluation.** A running row is non-local in truth when
`|distance_ahead| > local_radius_cm`. Report metrics at `local_radius_cm` in
{5, 10, 20}; no single threshold is privileged. Compare against the detector's
Local / Non-Local labels. The non-local position penalty
(`models/base.py:1394-1471`) affects where the decoded boundary falls, so
report its setting.

**Real data.** Theta phase is in the cached bandit sessions
(`theta_phase`, [appendix](appendix.md#real-data)). The Jaq pickles have no
theta, so theta-locked analyses use j16 only unless Jaq LFP is found.
