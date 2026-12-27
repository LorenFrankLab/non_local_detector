"""Poisson Generalized Linear Model (GLM) for Sorted Spikes using Spatial Splines.

This module provides functions to fit and predict neural activity using a
Generalized Linear Model (GLM) assuming Poisson firing statistics. It is
specifically designed for **sorted spikes**, where each spike train corresponds
to a distinct, pre-identified neural unit.

The core idea is to model the firing rate of each neuron as a function of the
animal's position. This relationship (the place field) is captured flexibly
using natural cubic regression splines over the spatial dimensions (a tensor
product across dimensions) or, on a track graph, cubic splines along the
track's branches. The model assumes:
  `spike_count ~ Poisson(rate)`
  `log(rate) = design_matrix @ coefficients`
where the `design_matrix` is constructed using spatial spline basis functions
derived from the animal's position, and `coefficients` are parameters fitted
to the data.

Key functionalities include:
1.  **Spline Basis Generation:**
    - `make_spline_design_matrix`: Creates the spline basis using `patsy`
      natural cubic regression splines (`cr`) with the specified knot spacing.
      The fit defines it on the environment (interior bin centers plus the
      track ends), not on the tracked positions, and stores it as a
      `TensorSplineBasis`, which keeps the inputs that define it so that a
      fitted model can be pickled.
    - `make_track_graph_basis`: On a track graph, cubic splines along each
      branch of the track (a path between leaves or junctions), sharing their
      values at junctions (`TrackGraphBasis`). A spline over linear position
      would join segments that are only neighbors in `edge_order` and depend on
      `edge_spacing`; this basis depends only on the track's geometry and
      connections.
    - `make_spline_predict_matrix`: Generates the corresponding matrix for new
      positions based on the fitted model's design information, ensuring
      consistent basis functions for prediction.

2.  **Model Fitting:**
    - `fit_poisson_regressions`: Fits the L2-regularized Poisson GLM
      coefficients of many neurons that share one design matrix and exposure,
      from their weighted spike counts, with damped Newton steps taken
      together (`fit_poisson_regression` fits a single neuron the same way).
    - `fit_sorted_spikes_glm_encoding_model`: Orchestrates the fitting process
      for *all neurons*: it builds every neuron's weighted spike counts, sums
      them and the exposure over position cells a sixteenth of the knot
      spacing wide (`prepare_rate_map_basis`), fits all the neurons to the
      cells in one call of the same solver (`fit_prepared_rate_maps`), and
      computes the resulting place fields (expected firing rate across
      space).

3.  **Likelihood Prediction:**
    - `predict_sorted_spikes_glm_log_likelihood`: Calculates the log-likelihood
      of observing spike trains during a *decoding* period, given the fitted
      GLM. It uses the Poisson log-likelihood formula:
      `sum_{neurons} [ k * log(lambda) - lambda ]`
      where `k` is the observed spike count and `lambda` is the predicted rate
      from the model. It supports both:
        - **Non-local decoding:** Computing likelihood across all spatial bins.
        - **Local decoding:** Computing likelihood only at the animal's
          interpolated position at each time point.

Every rate the model reports is the fitted map clamped at the neuron's rate
cap, ``min(lambda_n(x), rate_caps[n])``: the largest fitted rate over the
fit's training positions (see ``training_rate_caps``). A spline expansion can
extrapolate far above that where the fit had no data, such as unvisited bins
and the centers of edge bins. ``coefficients`` hold the unclamped maps.

This module integrates with the `non_local_detector.environment` for spatial
context and uses common helper functions for spike counting and position
interpolation.
"""

import importlib
import itertools
import operator
import warnings
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from typing import Any, Literal, NamedTuple, TypedDict, cast, get_args

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import scipy.spatial
from numpy.typing import ArrayLike
from patsy import build_design_matrices, dmatrix
from patsy.design_info import DesignInfo

from non_local_detector._jax_typing import optimization_barrier
from non_local_detector._warnings import user_stacklevel
from non_local_detector.encoding_time import (
    EncodingSupport,
    prepare_encoding_support,
    warn_if_no_encoding_exposure,
)
from non_local_detector.environment import Environment, get_n_bins
from non_local_detector.exceptions import NumericalWarning, ValidationError
from non_local_detector.likelihoods.common import (
    EPS,
    RATE_EPS_HZ,
    SpikeTimeOrder,
    _count_block_rows,
    as_array,
    as_arrays,
    blocked_nonlocal_poisson_log_likelihood,
    concatenate_row_blocks,
    environment_grid_fingerprint,
    get_position_at_time,
    host_floating,
    pad_rows,
    padded_repair_count,
    padded_tile_count,
    poisson_row_log_likelihood,
    power_of_two_below,
    prepare_decode_rows,
    require_position,
    snap_off_track_positions,
    spike_counts_matrix,
    validate_encoding_contract,
    validate_population_lengths,
    validate_positive_int,
)
from non_local_detector.likelihoods.common.padding import (
    _default_device_is_accelerator,
)
from non_local_detector.likelihoods.diffusion import (
    cached_eigenbasis,
    environment_graph,
    n_connected_components,
)
from non_local_detector.likelihoods.encoding_model import SortedSpikesEncodingModel
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    _grid_axes,
    _linear_interpolation_safe_mask,
)
from non_local_detector.time_edges import (
    _DecodeTimeGrid,
    decode_bin_centers,
    requires_time_edges,
)

__all__ = [
    "SortedSpikesGLMEncodingModel",
    "fit_sorted_spikes_glm_encoding_model",
    "predict_sorted_spikes_glm_log_likelihood",
]


class StencilDesign(NamedTuple):
    """An eigenmode basis at positions, as grid values and interpolation stencils.

    Stands in for the design matrix ``combine_stencil(grid_values, indices,
    weights)`` without forming it: a linear function of the basis is evaluated
    at the grid bins and combined with each position's stencil.

    Attributes
    ----------
    grid_values : jax.Array, shape (n_grid_bins, n_basis)
        ``EigenmodeBasis.grid_values()``.
    indices : jax.Array of int, shape (n_rows, n_corners)
        Full flat grid bins of each position's stencil.
    weights : jax.Array, shape (n_rows, n_corners)
        Their weights; zero on padded rows.
    """

    grid_values: jax.Array
    indices: jax.Array
    weights: jax.Array


def rate_map_design(
    design_info: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    position: np.ndarray,
    n_rows: int | None = None,
    dtype: Any = None,
) -> "jax.Array | StencilDesign":
    """Evaluate the rate-map basis at positions, for ``glm_rates``.

    An eigenmode basis gives its grid values and the positions' interpolation
    stencils; any other basis gives its design matrix,
    ``make_spline_predict_matrix``.

    Parameters
    ----------
    design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The encoding model's ``emission_design_info``.
    position : np.ndarray, shape (n_positions, n_position_dims)
        Positions.
    n_rows : int, optional
        Rows of the result, at least ``n_positions``; rows past the positions
        are zero, so their linear predictor is zero. Default ``n_positions``.
    dtype : dtype, optional
        Float type of the values; JAX's default float type by default.

    Returns
    -------
    design : jax.Array, shape (n_rows, n_basis), or StencilDesign
    """
    n_rows = len(position) if n_rows is None else n_rows
    design = [
        jnp.asarray(pad_rows(array, n_rows))
        for array in host_rate_map_design(design_info, position, dtype)
    ]
    if isinstance(design_info, EigenmodeBasis):
        return StencilDesign(design_info.device_grid_values(dtype), *design)
    return design[0]


def host_rate_map_design(
    design_info: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    position: np.ndarray,
    dtype: Any = None,
) -> tuple[np.ndarray, ...]:
    """Evaluate ``rate_map_design``'s basis at positions on the host.

    No JAX operation runs, so positions of a new count compile nothing.

    Parameters
    ----------
    design_info, position
        As ``rate_map_design``.
    dtype : dtype, optional
        Float type of the values; by default the basis's, canonicalized
        (JAX's default float type).

    Returns
    -------
    design : tuple of np.ndarray
        The design matrix ``(n_positions, n_basis)``
        (``host_spline_predict_matrix``), or for an eigenmode basis the
        positions' interpolation stencil indices and weights, each
        ``(n_positions, n_corners)`` (see ``StencilDesign``), the indices in
        their canonical integer type.
    """

    def values(array: np.ndarray) -> np.ndarray:
        return array.astype(
            jax.dtypes.canonicalize_dtype(array.dtype if dtype is None else dtype),
            copy=False,
        )

    if isinstance(design_info, EigenmodeBasis):
        indices, weights = design_info.interpolation_stencil(position)
        return (
            indices.astype(jax.dtypes.canonicalize_dtype(indices.dtype), copy=False),
            values(weights),
        )
    return (values(host_spline_predict_matrix(design_info, position)),)


def _finite_rate(rate: jax.Array) -> jax.Array:
    """``rate`` in Hz, at least ``RATE_EPS_HZ`` and at most its dtype's largest value."""
    return jnp.clip(rate, min=RATE_EPS_HZ, max=np.finfo(rate.dtype).max)


@jax.jit
def glm_rates(
    design: "jax.Array | StencilDesign", coefficients: jax.Array
) -> jax.Array:
    """Floored rates at each design row, as the local likelihood computes them.

    Parameters
    ----------
    design : jax.Array, shape (n_rows, n_basis), or StencilDesign
        Design matrix, or an eigenmode basis at the rows' positions
        (``rate_map_design``), whose linear predictor is the grid bins'
        combined with each row's stencil in corner order.
    coefficients : jax.Array, shape (n_cells, n_basis)
        Fitted GLM coefficients for each cell.

    Returns
    -------
    rates : jax.Array, shape (n_rows, n_cells)
        Hz, and finite: nothing holds down a rate where the fit had no exposure,
        and an infinite one times zero exposure would be NaN. The products request
        HIGHEST precision, so CUDA does not use TF32 and non-local place fields
        agree with the local rates.
    """
    if isinstance(design, StencilDesign):
        grid = jnp.matmul(
            design.grid_values, coefficients.T, precision=jax.lax.Precision.HIGHEST
        )
        linear = jnp.zeros((design.indices.shape[0], grid.shape[1]), grid.dtype)
        for corner in range(design.indices.shape[1]):
            linear = (
                linear
                + grid[design.indices[:, corner]] * design.weights[:, corner, None]
            )
    else:
        linear = jnp.matmul(design, coefficients.T, precision=jax.lax.Precision.HIGHEST)
    return _finite_rate(jnp.exp(linear))


@jax.jit
def _local_glm_log_likelihood(
    design: jax.Array,
    coefficients: jax.Array,
    counts: jax.Array,
    durations: jax.Array,
    rate_caps: jax.Array | None,
) -> jax.Array:
    if counts.shape[1] == 0:
        return jnp.zeros((counts.shape[0],))
    rate = optimization_barrier(
        jnp.exp(jnp.matmul(design, coefficients.T, precision=jax.lax.Precision.HIGHEST))
    )
    rate = optimization_barrier(capped_rates(_finite_rate(rate), rate_caps))
    expected = optimization_barrier(rate * durations[:, None])
    return cast(jax.Array, poisson_row_log_likelihood(counts, expected))


def _spline_inner_knots(
    position: np.ndarray, place_bin_edges: np.ndarray, knot_spacing: float
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Varying dimensions of ``position`` and the spline's inner knots in each.

    Parameters
    ----------
    position : np.ndarray, shape (n_points, n_position_dims)
        Position samples.
    place_bin_edges : np.ndarray, shape (n_edge_points, n_position_dims)
        Place-bin edges; the knot grid spans their range in each dimension.
    knot_spacing : float
        Requested spacing between knots, in position units. In each varying
        dimension the knots split the extent of ``place_bin_edges`` into
        ``ceil(extent / knot_spacing) - 1`` equal intervals, so the realised
        spacing is ``extent / (ceil(extent / knot_spacing) - 1)``, larger than
        the request: for a 7.07 cm request, 10.5 cm at a 21 cm extent and
        7.14 cm at 100 cm. When no knot falls strictly inside the range of
        ``position`` (always for an extent of at most twice the request), the
        dimension gets one knot at the midpoint of that range. The track-graph
        basis (``make_track_graph_basis``) instead splits each branch of
        length ``L`` into ``ceil(L / knot_spacing)`` intervals, so its spacing
        is at most the request.

    Returns
    -------
    varying_dimensions : np.ndarray, shape (n_varying_dims,)
    inner_knots : list of np.ndarray
        Knots strictly inside each varying dimension's range of ``position``.
    """
    varying_dimensions = np.flatnonzero(np.ptp(position, axis=0) > 0)
    inner_knots = []
    for ind in varying_dimensions:
        pos, edges = position[:, ind], place_bin_edges[:, ind]
        n_points = get_n_bins(edges, bin_size=knot_spacing)
        knots = np.linspace(edges.min(), edges.max(), n_points)[1:-1]
        knots = knots[(knots > pos.min()) & (knots < pos.max())]
        if not len(knots):
            knots = np.asarray([(pos.min() + pos.max()) / 2])
        inner_knots.append(knots)
    return varying_dimensions, inner_knots


def _narrowest_knot_interval(basis: "TensorSplineBasis | TrackGraphBasis") -> float:
    """Narrowest interval between adjacent knots of a spline basis.

    The knots are those the basis was built with: along each branch of a
    ``TrackGraphBasis``, or, for a ``TensorSplineBasis``, each dimension's
    inner knots and its boundary knots at the range of its ``basis_positions``.
    An intercept-only basis returns its ``knot_spacing``.
    """
    if isinstance(basis, TrackGraphBasis):
        return float(min(np.diff(knots).min() for knots in basis.branch_knots))
    basis_positions = basis.basis_positions
    varying_dimensions, inner_knots = _spline_inner_knots(
        basis_positions, basis.place_bin_edges, basis.knot_spacing
    )
    if not len(varying_dimensions):
        return float(basis.knot_spacing)
    return float(
        min(
            np.diff(
                np.concatenate(
                    [
                        [basis_positions[:, ind].min()],
                        knots,
                        [basis_positions[:, ind].max()],
                    ]
                )
            ).min()
            for ind, knots in zip(varying_dimensions, inner_knots, strict=True)
        )
    )


def make_spline_design_matrix(
    position: np.ndarray,
    place_bin_edges: np.ndarray,
    knot_spacing: float = np.sqrt(12.5) * 2,
) -> np.ndarray:
    """Create a design matrix for a spline basis.

    Parameters
    ----------
    position : np.ndarray, shape (n_points, n_position_dims)
        Positions that define the basis; inner knots lie strictly inside their
        range. The encoding fit passes the interior bin centers plus the track
        ends.
    place_bin_edges : np.ndarray, shape (n_edge_points, n_position_dims)
        Place-bin edge coordinates (``Environment.place_bin_edges_``); only
        each dimension's extent is used, to place the knots.
    knot_spacing : float, optional
        Requested spacing of spline knots, in coordinate units, by default
        ``2 * sqrt(12.5)``. The knots usually end up farther apart than this;
        see ``fit_sorted_spikes_glm_encoding_model`` for the rule.

    Returns
    -------
    design_matrix : np.ndarray, shape (n_points, n_spline_basis)
        Spline design matrix with an intercept column.
    """
    position = position if position.ndim > 1 else position[:, np.newaxis]
    # ``inner_knots`` is read by name by the patsy formula below.
    varying_dimensions, inner_knots = _spline_inner_knots(  # noqa: RUF059
        position, place_bin_edges, knot_spacing
    )
    if not len(varying_dimensions):
        return cast(
            np.ndarray, dmatrix("1", pd.DataFrame(index=np.arange(len(position))))
        )

    data: dict[str, np.ndarray] = {}
    formula = "1 + te("
    for knot_ind, ind in enumerate(varying_dimensions):
        formula += f"cr(x{ind}, knots=inner_knots[{knot_ind}])"
        formula += ", "
        data[f"x{ind}"] = position[:, ind]

    formula += 'constraints="center")'
    return cast(np.ndarray, dmatrix(formula, data))


# A rebuilt spline design must reproduce the fitted one's fingerprint to this
# relative tolerance (float32 rounding, the same as the saved-model rebuild
# checks, so a rounding-level change to the basis code does not lock out
# fitted models), plus this absolute tolerance per basis point: the entries
# are at most about 1, and the centered columns sum to about 0.
_SPLINE_REBUILD_RTOL = 1e-6
_SPLINE_REBUILD_ATOL_PER_POINT = 1e-12


def _read_only_copy(array: ArrayLike) -> np.ndarray:
    """Return a copy of ``array`` that cannot be written to."""
    copied = np.array(array)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, eq=False)
class TensorSplineBasis:
    """Log-rate tensor-product cubic regression splines over position.

    The basis of a GLM fitted without a track graph, in 1-D or 2-D: the patsy
    design ``make_spline_design_matrix`` builds from ``basis_positions``,
    restricted to ``columns``. patsy cannot pickle its design, so this keeps the
    inputs that define it instead (read-only copies), and rebuilds the design
    from them on first use after unpickling or copying. The knots and the
    centering constraint depend only on these inputs, but their arithmetic can
    change with the NumPy or patsy version, or with this package's knot
    placement, so the rebuilt design must match a fingerprint of the fitted
    one.

    Attributes
    ----------
    basis_positions : np.ndarray, shape (n_basis_points, n_position_dims)
        Positions that define the spline: the environment's interior bin
        centers plus each varying dimension's extent along it.
    place_bin_edges : np.ndarray, shape (n_edge_points, n_position_dims)
        Place-bin edge coordinates (``Environment.place_bin_edges_``).
    knot_spacing : float
        Spacing of the spline knots, in coordinate units.
    columns : np.ndarray, shape (n_used_columns,), optional
        Indices of the spline columns the fit uses, the intercept (column 0)
        first; by default None, every column.
    design_fingerprint : np.ndarray, shape (2, n_spline_columns)
        Of the design of every column at ``basis_positions``: its column sums
        weighted by a ramp from 1 to 2 over the basis points, and its column
        sums of squares. Set on construction.
    """

    basis_positions: np.ndarray
    place_bin_edges: np.ndarray
    knot_spacing: float
    columns: np.ndarray | None = None
    design_fingerprint: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "basis_positions", _read_only_copy(self.basis_positions)
        )
        object.__setattr__(
            self, "place_bin_edges", _read_only_copy(self.place_bin_edges)
        )
        if self.columns is not None:
            object.__setattr__(self, "columns", _read_only_copy(self.columns))
        design_info, fingerprint = self._build_design()
        object.__setattr__(self, "design_fingerprint", _read_only_copy(fingerprint))
        self.__dict__["design_info"] = design_info

    def _build_design(self) -> tuple[DesignInfo, np.ndarray]:
        """Return the patsy design of every column, and its fingerprint."""
        design = make_spline_design_matrix(
            self.basis_positions, self.place_bin_edges, knot_spacing=self.knot_spacing
        )
        values = np.asarray(design, dtype=np.float64)
        ramp = np.linspace(1.0, 2.0, len(values))
        fingerprint = np.stack([ramp @ values, np.sum(values**2, axis=0)])
        return cast(Any, design).design_info, fingerprint

    @cached_property
    def design_info(self) -> DesignInfo:
        """The patsy design of every spline column, before ``columns`` selects.

        Built on construction; rebuilt on first use after unpickling or copying.

        Raises
        ------
        ValidationError
            If the rebuilt design does not match ``design_fingerprint``.
        """
        design_info, fingerprint = self._build_design()
        expected = self.design_fingerprint
        if fingerprint.shape != expected.shape or not np.allclose(
            fingerprint,
            expected,
            rtol=_SPLINE_REBUILD_RTOL,
            atol=_SPLINE_REBUILD_ATOL_PER_POINT * len(self.basis_positions),
        ):
            if fingerprint.shape == expected.shape:
                largest = np.max(np.abs(fingerprint - expected))
                difference = f"largest fingerprint difference {largest:.3g}"
            else:
                difference = (
                    f"{fingerprint.shape[1]} columns instead of {expected.shape[1]}"
                )
            msg = (
                "The GLM's spline basis, rebuilt from the saved encoding model, "
                f"differs from the one it was fitted with ({difference}), "
                "probably because the NumPy or patsy version, or the "
                "non_local_detector code that builds the basis, changed since "
                "the model was saved. Refit the model, or decode it with the "
                "versions that fitted it."
            )
            raise ValidationError(msg)
        return design_info

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the patsy design, which cannot be pickled."""
        state = dict(self.__dict__)
        state.pop("design_info", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the inputs as read-only arrays; the design is rebuilt on use."""
        for name in (
            "basis_positions",
            "place_bin_edges",
            "columns",
            "design_fingerprint",
        ):
            if state.get(name) is not None:
                state[name] = _read_only_copy(state[name])
        self.__dict__.update(state)


def _track_branches(graph: Any) -> list[list[tuple[Any, Any]]]:
    """Maximal paths of the track graph between nodes whose degree is not 2.

    Each branch is a list of directed edges ``(a, b)``; a cycle of degree-2 nodes
    is one branch that starts and ends at the same node.
    """
    anchors = {node for node, degree in graph.degree() if degree != 2}
    seen: set[frozenset[Any]] = set()
    branches: list[list[tuple[Any, Any]]] = []

    def walk(start: Any, first: Any) -> list[tuple[Any, Any]]:
        path, previous, current = [(start, first)], start, first
        seen.add(frozenset((start, first)))
        while current not in anchors and current != start:
            following = next(n for n in graph.neighbors(current) if n != previous)
            if frozenset((current, following)) in seen:
                break
            path.append((current, following))
            seen.add(frozenset((current, following)))
            previous, current = current, following
        return path

    for node in sorted(anchors, key=str):
        for neighbor in sorted(graph.neighbors(node), key=str):
            if frozenset((node, neighbor)) not in seen:
                # A loop, not a comprehension: walk() adds to the `seen` the
                # condition reads.
                branches.append(walk(node, neighbor))  # noqa: PERF401
    for u, v in sorted(graph.edges(), key=str):  # cycles with no anchor
        if frozenset((u, v)) not in seen:
            branches.append(walk(u, v))
    return branches


def _cubic_cardinal_basis(
    knots: np.ndarray, x: np.ndarray, *, periodic: bool = False
) -> np.ndarray:
    """Cubic splines through unit values at each knot, evaluated at ``x``.

    Column ``j`` is the cubic spline that is 1 at ``knots[j]`` and 0 at the other
    knots, so coefficients are the spline's values at the knots. The ends are
    not-a-knot (the third derivative is continuous at the second and second-last
    knots, so any cubic is reproduced and nothing is forced flat at the ends), or
    natural with fewer than four knots. With ``periodic``, the last knot is the
    first one again (a closed loop): there is no column for it and the spline is
    smooth through it.

    Parameters
    ----------
    knots : np.ndarray, shape (n_knots,)
        Strictly increasing, at least two (at least four with ``periodic``).
    x : np.ndarray, shape (n_points,)
        Clipped to the knots.
    periodic : bool, optional
        Treat the last knot as the first, by default False.

    Returns
    -------
    basis : np.ndarray, shape (n_points, n_knots), or (n_points, n_knots - 1)
        with ``periodic``.
    """
    n_knots = knots.size
    x = np.clip(x, knots[0], knots[-1])
    widths = np.diff(knots)
    n_values = n_knots - 1 if periodic else n_knots
    # Second derivatives at the knots as a linear map of the knot values:
    # system @ second = rhs @ values.
    system = np.zeros((n_knots, n_knots))
    rhs = np.zeros((n_knots, n_values))
    for i in range(1, n_knots - 1):
        system[i, i - 1 : i + 2] = (
            widths[i - 1],
            2.0 * (widths[i - 1] + widths[i]),
            widths[i],
        )
        rhs[i, i - 1] += 6.0 / widths[i - 1]
        rhs[i, i % n_values] += -6.0 / widths[i - 1] - 6.0 / widths[i]
        rhs[i, (i + 1) % n_values] += 6.0 / widths[i]
    if periodic:
        # Smooth through the first knot: equal second derivatives at both ends,
        # and the usual continuity equation there, wrapping around the loop.
        system[0, 0], system[0, -1] = 1.0, -1.0
        system[-1, -2], system[-1, -1], system[-1, 1] = (
            widths[-1],
            2.0 * (widths[-1] + widths[0]),
            widths[0],
        )
        rhs[-1, n_values - 1] += 6.0 / widths[-1]
        rhs[-1, 0] += -6.0 / widths[-1] - 6.0 / widths[0]
        rhs[-1, 1] += 6.0 / widths[0]
    elif n_knots >= 4:
        system[0, :3] = widths[1], -(widths[0] + widths[1]), widths[0]
        system[-1, -3:] = widths[-1], -(widths[-2] + widths[-1]), widths[-2]
    else:
        system[0, 0] = system[-1, -1] = 1.0
    second_derivative = np.linalg.solve(system, rhs)
    values = np.eye(n_knots, n_values)
    if periodic:
        values[-1, 0] = 1.0
    interval = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, n_knots - 2)
    width = widths[interval]
    a = (knots[interval + 1] - x) / width
    b = 1.0 - a
    return cast(
        np.ndarray,
        a[:, None] * values[interval]
        + b[:, None] * values[interval + 1]
        + (
            (a**3 - a)[:, None] * second_derivative[interval]
            + (b**3 - b)[:, None] * second_derivative[interval + 1]
        )
        * (width**2 / 6.0)[:, None],
    )


@dataclass(frozen=True, eq=False)
class TrackGraphBasis:
    """Log-rate cubic splines along the branches of a track graph.

    A branch is a maximal path between nodes whose degree is not 2 (leaves and
    junctions), so how a branch is split into edges does not matter. Each branch
    has a cubic spline parameterized by the log-rate at knots spaced evenly along
    it. The value at a leaf or junction is one coefficient shared by every branch
    that ends there, so a field is continuous through junctions, and edges that
    are only neighbors in ``edge_order`` are not coupled. Branch ends are
    not-a-knot rather than natural, so a field at a reward well at the end of an
    arm is not forced flat there. A loop of degree-2 nodes is a periodic spline;
    a loop that leaves and returns to one junction is continuous there, like any
    junction, but not smooth through it. Column 0 of the design is the intercept.

    Attributes
    ----------
    edge_starts : np.ndarray, shape (n_edges,)
        Linear position of each edge's first node, in ``edge_order``.
    edge_lengths : np.ndarray, shape (n_edges,)
    edge_branches : np.ndarray, shape (n_edges,)
        Branch holding each edge.
    edge_branch_starts : np.ndarray, shape (n_edges,)
        Distance along its branch to the end of the edge that the branch reaches
        first.
    edge_forward : np.ndarray, shape (n_edges,)
        Whether the branch runs from the edge's first node in ``edge_order``.
    branch_knots : tuple of np.ndarray
        Knot positions along each branch, from 0 to its length.
    branch_columns : tuple of np.ndarray
        Design column of each branch's knots (without the repeated last knot of
        a loop).
    branch_periodic : tuple of bool
        Whether each branch is a loop of degree-2 nodes.
    n_columns : int
        Number of design columns, including the intercept.
    """

    edge_starts: np.ndarray
    edge_lengths: np.ndarray
    edge_branches: np.ndarray
    edge_branch_starts: np.ndarray
    edge_forward: np.ndarray
    branch_knots: tuple[np.ndarray, ...]
    branch_columns: tuple[np.ndarray, ...]
    branch_periodic: tuple[bool, ...]
    n_columns: int

    def edge_index(self, linear_position: np.ndarray) -> np.ndarray:
        """Edge (index into ``edge_order``) holding each linear position.

        A position in a gap between edges belongs to the nearest edge.

        Parameters
        ----------
        linear_position : np.ndarray, shape (n_points,) or (n_points, 1)
            Linear positions, in the environment's linearized coordinates.

        Returns
        -------
        edge : np.ndarray, shape (n_points,)
            Index into ``edge_order`` of the edge holding each position.
        """
        x = np.asarray(linear_position, dtype=float).reshape(-1)
        # Edges are laid out in order along the linear axis: the candidates are
        # the last edge starting at or before x and the next one. With no gap,
        # an edge's end and the next edge's start share a linear position; that
        # point belongs to the earlier edge.
        ends = self.edge_starts + self.edge_lengths
        edge = np.clip(np.searchsorted(self.edge_starts, x, side="right") - 1, 0, None)
        at_previous_end = (edge > 0) & (x <= ends[np.maximum(edge - 1, 0)])
        edge = np.where(at_previous_end, edge - 1, edge)
        following = np.minimum(edge + 1, self.edge_starts.size - 1)
        past_end = x - ends[edge]
        short_of_next = self.edge_starts[following] - x
        return np.where((past_end > 0) & (short_of_next < past_end), following, edge)

    def design_matrix(
        self, linear_position: np.ndarray, edge: np.ndarray | None = None
    ) -> np.ndarray:
        """Design matrix at linear positions.

        A position in a gap between edges is read at the nearest edge end.

        Parameters
        ----------
        linear_position : np.ndarray, shape (n_points,) or (n_points, 1)
            Linear positions, in the environment's linearized coordinates.
        edge : np.ndarray, shape (n_points,), optional
            Edge (index into ``edge_order``) holding each position, by default
            ``edge_index(linear_position)``. Positions are read at the nearest
            point of their edge.

        Returns
        -------
        design : np.ndarray, shape (n_points, n_columns)
            Design matrix, with an intercept in the first column.
        """
        x = np.asarray(linear_position, dtype=float).reshape(-1)
        edge = self.edge_index(x) if edge is None else np.asarray(edge, dtype=int)
        offset = np.clip(x - self.edge_starts[edge], 0.0, self.edge_lengths[edge])
        along_branch = self.edge_branch_starts[edge] + np.where(
            self.edge_forward[edge], offset, self.edge_lengths[edge] - offset
        )
        branch = self.edge_branches[edge]
        design = np.zeros((x.size, self.n_columns))
        design[:, 0] = 1.0
        for index, (knots, columns, periodic) in enumerate(
            zip(
                self.branch_knots,
                self.branch_columns,
                self.branch_periodic,
                strict=True,
            )
        ):
            on_branch = np.flatnonzero(branch == index)
            if on_branch.size:
                # add.at accumulates repeated columns: a branch that leaves and
                # returns to one junction has that junction's column at both ends.
                np.add.at(
                    design,
                    (on_branch[:, None], columns[None, :]),
                    _cubic_cardinal_basis(
                        knots, along_branch[on_branch], periodic=periodic
                    ),
                )
        return design


def make_track_graph_basis(
    environment: Environment, knot_spacing: float = np.sqrt(12.5) * 2
) -> TrackGraphBasis:
    """Cubic spline basis along the branches of a track-graph environment.

    Knots are evenly spaced at most ``knot_spacing`` apart along each branch
    (a loop has at least four). Edges are laid out in linear position as the
    environment linearizes positions: in ``edge_order``, each starting at its
    first node, separated by ``edge_spacing``.

    Parameters
    ----------
    environment : Environment
        Fitted, with a ``track_graph``, ``edge_order`` and ``edge_spacing``.
    knot_spacing : float, optional
        Largest distance between knots along a branch, by default
        ``2 * sqrt(12.5)``.

    Returns
    -------
    basis : TrackGraphBasis
        The spline basis along the branches of the track graph.
    """
    graph = cast(Any, environment.track_graph)
    edge_order = [
        tuple(edge) for edge in cast(list[tuple[Any, ...]], environment.edge_order)
    ]
    lengths = np.asarray([float(graph.edges[edge]["distance"]) for edge in edge_order])
    spacing = cast("float | list[float]", environment.edge_spacing)
    gaps = (
        np.full(len(edge_order) - 1, float(cast(float, spacing)))
        if np.ndim(spacing) == 0
        else np.asarray(spacing, dtype=float)
    )
    starts = np.concatenate([[0.0], np.cumsum(lengths[:-1] + gaps)])
    edge_index = {frozenset(edge): index for index, edge in enumerate(edge_order)}
    edge_branches = np.zeros(len(edge_order), dtype=int)
    edge_branch_starts = np.zeros(len(edge_order))
    edge_forward = np.zeros(len(edge_order), dtype=bool)

    branches = _track_branches(graph)
    periodic = [
        branch[0][0] == branch[-1][1] and graph.degree(branch[0][0]) == 2
        for branch in branches
    ]
    node_column: dict[Any, int] = {}
    for branch, is_loop in zip(branches, periodic, strict=True):
        if not is_loop:
            for node in (branch[0][0], branch[-1][1]):
                node_column.setdefault(node, 1 + len(node_column))
    next_column = 1 + len(node_column)
    branch_knots: list[np.ndarray] = []
    branch_columns: list[np.ndarray] = []
    for index, (branch, is_loop) in enumerate(zip(branches, periodic, strict=True)):
        along = 0.0
        for a, b in branch:
            edge = edge_index[frozenset((a, b))]
            edge_branches[edge] = index
            edge_branch_starts[edge] = along
            edge_forward[edge] = edge_order[edge][0] == a
            along += lengths[edge]
        n_intervals = max(int(np.ceil(along / knot_spacing)), 3 if is_loop else 1)
        knots = np.linspace(0.0, along, n_intervals + 1)
        if is_loop:
            columns = np.arange(next_column, next_column + n_intervals)
            next_column += n_intervals
        else:
            inner = np.arange(next_column, next_column + n_intervals - 1)
            next_column += n_intervals - 1
            columns = np.concatenate(
                [[node_column[branch[0][0]]], inner, [node_column[branch[-1][1]]]]
            )
        branch_knots.append(knots)
        branch_columns.append(columns)
    return TrackGraphBasis(
        edge_starts=starts,
        edge_lengths=lengths,
        edge_branches=edge_branches,
        edge_branch_starts=edge_branch_starts,
        edge_forward=edge_forward,
        branch_knots=tuple(branch_knots),
        branch_columns=tuple(branch_columns),
        branch_periodic=tuple(periodic),
        n_columns=next_column,
    )


RateMapBasis = Literal["spline", "eigenmodes"]


def is_open_field(environment: Environment) -> bool:
    """Whether a fitted environment has 2 or more dimensions and no track graph."""
    return (
        environment.track_graph is None and environment.place_bin_centers_.shape[1] >= 2
    )


def default_rate_map_basis(
    rate_map_basis: RateMapBasis | None, environment: Environment
) -> RateMapBasis:
    """Return ``rate_map_basis``, or for None the default rate-map basis.

    The default is ``"eigenmodes"`` in 2-D or more without a track graph
    (graph-Laplacian modes that do not smooth across walls the animal never
    crossed) and ``"spline"`` otherwise: branch splines that follow a track
    graph's topology, or the 1-D spline, where there are no walls to respect.
    """
    if rate_map_basis is not None:
        return rate_map_basis
    return "eigenmodes" if is_open_field(environment) else "spline"


def _validate_rate_map_basis(
    rate_map_basis: str,
    environment: Environment,
) -> None:
    """Check the rate-map basis name and its environment."""
    if rate_map_basis not in get_args(RateMapBasis):
        msg = f"rate_map_basis must be one of {get_args(RateMapBasis)}"
        raise ValidationError(msg, got=repr(rate_map_basis))
    if rate_map_basis == "eigenmodes" and environment.track_graph is not None:
        msg = (
            'rate_map_basis="eigenmodes" needs an environment without a track '
            "graph: on a track graph the branch splines already follow its topology"
        )
        raise ValidationError(msg, hint='Use rate_map_basis="spline".')


@dataclass(frozen=True, eq=False)
class EigenmodeBasis:
    """Log-rate basis of the environment's smoothest graph-Laplacian eigenmodes.

    Column 0 is the intercept, a constant 1. The other columns are the next
    smoothest eigenmodes of the interior-bin graph Laplacian that
    ``sorted_spikes_mrf`` uses, scaled the same way, so a rate map's smoothing
    follows the environment's connectivity: it does not reach across a wall or
    gap the animal never crossed, as a tensor-product spline over the bounding
    box does. A position whose interpolation stencil is interior and connected
    takes the multilinear interpolation of its bins' values; any other
    position takes its nearest interior bin's.

    Attributes
    ----------
    environment : Environment
        The fitted environment the modes are defined on.
    modes : np.ndarray, shape (n_interior_bins, n_columns)
        Basis values at the interior bin centers, in interior flat-bin order.
    """

    environment: Environment
    modes: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", _read_only_copy(self.modes))

    def grid_values(self) -> np.ndarray:
        """Basis values on the environment's full place grid.

        Returns
        -------
        values : np.ndarray, shape (n_grid_bins, n_columns)
            The modes at the interior bins, in full flat-bin order; zero at
            the other bins.
        """
        _, node_order, _ = environment_graph(self.environment)
        n_grid_bins = np.asarray(self.environment.is_track_interior_).size
        values = np.zeros((n_grid_bins, self.modes.shape[1]))
        values[node_order] = self.modes
        return values

    def device_grid_values(self, dtype: Any = None) -> jax.Array:
        """``grid_values()`` as a JAX array, made once per float type.

        The local likelihoods evaluate the basis for every electrode on every
        call; this keeps them from rebuilding and copying the grid each time.

        Parameters
        ----------
        dtype : dtype, optional
            Float type; JAX's default float type by default.

        Returns
        -------
        values : jax.Array, shape (n_grid_bins, n_columns)
        """
        values = self._device_grid_values.get(dtype)
        if values is None:
            values = jnp.asarray(self.grid_values(), dtype=dtype)
            self._device_grid_values[dtype] = values
        return values

    @cached_property
    def _device_grid_values(self) -> dict[Any, jax.Array]:
        """``device_grid_values`` by float type; not pickled."""
        return {}

    @cached_property
    def _stencil_verdicts(self) -> dict[tuple[int, ...], bool]:
        """Whether each interpolation stencil seen so far is interior and connected.

        Filled by ``interpolation_stencil``; not pickled.
        """
        return {}

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the device grid values or stencil verdicts."""
        state = dict(self.__dict__)
        state.pop("_device_grid_values", None)
        state.pop("_stencil_verdicts", None)
        return state

    def interpolation_stencil(
        self, position: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Grid bins and weights whose weighted sum is the basis at each position.

        The basis at a position is ``sum_c weights[:, c] * values[indices[:, c]]``
        with ``values = grid_values()``, summed in column order. A position
        whose interpolation stencil is interior and connected takes the
        multilinear interpolation weights of its grid cell's corners, as
        ``scipy.interpolate.interpn``; any other position takes weight one on
        its nearest interior bin (column 0) and zero on the others. Any
        linear function of the basis, such as rate maps, is then evaluated
        once per grid bin and combined with these weights.

        Parameters
        ----------
        position : array_like, shape (n_positions, n_position_dims)
            Positions in the environment's coordinates.

        Returns
        -------
        indices : np.ndarray of int, shape (n_positions, 2**n_position_dims)
            Full flat grid bins.
        weights : np.ndarray, shape (n_positions, 2**n_position_dims)
            NaN for a position with a NaN coordinate.
        """
        environment = self.environment
        position = np.asarray(position, dtype=float)
        position = position.reshape(
            len(position), environment.place_bin_centers_.shape[1]
        )
        is_nan = np.any(np.isnan(position), axis=1)
        position = np.where(is_nan[:, np.newaxis], 0.0, position)
        _, node_order, _ = environment_graph(environment)
        nearest = node_order[
            scipy.spatial.cKDTree(environment.place_bin_centers_[node_order])
            .query(position)[1]
            .astype(np.int64)
        ]
        axes = _grid_axes(environment)
        is_interior = np.asarray(environment.is_track_interior_, dtype=bool).ravel()
        # Each dimension's lower grid node and fractional distance to the next,
        # and the corners' weights as products in RegularGridInterpolator's
        # order, so the interpolated basis is the one interpn returns.
        lower, fraction = [], []
        for dim, axis in enumerate(axes):
            index = np.clip(
                np.searchsorted(axis, position[:, dim], side="right") - 1,
                0,
                axis.size - 2,
            )
            lower.append(index)
            fraction.append(
                (position[:, dim] - axis[index]) / (axis[index + 1] - axis[index])
            )
        indices, weights = [], []
        for corner in itertools.product(
            *[((i, 1 - y), (i + 1, y)) for i, y in zip(lower, fraction, strict=True)]
        ):
            corner_indices, corner_weights = zip(*corner, strict=True)
            weight = np.ones(len(position))
            for factor in corner_weights:
                weight = weight * factor
            indices.append(
                np.ravel_multi_index(corner_indices, [axis.size for axis in axes])
            )
            weights.append(weight)
        use_interpolation = _linear_interpolation_safe_mask(
            environment, position, is_interior, node_order, axes, self._stencil_verdicts
        )[:, np.newaxis]
        on_nearest = (np.arange(len(indices)) == 0).astype(float)
        stencil_indices = np.where(
            use_interpolation, np.stack(indices, axis=1), nearest[:, np.newaxis]
        )
        stencil_weights = np.where(
            use_interpolation, np.stack(weights, axis=1), on_nearest[np.newaxis]
        )
        stencil_weights[is_nan] = np.nan
        return stencil_indices, stencil_weights

    def design_matrix(self, position: ArrayLike) -> np.ndarray:
        """Evaluate the basis at positions.

        Parameters
        ----------
        position : array_like, shape (n_positions, n_position_dims)
            Positions in the environment's coordinates.

        Returns
        -------
        design : np.ndarray, shape (n_positions, n_columns)
            Rows with a NaN position are NaN.
        """
        indices, weights = self.interpolation_stencil(position)
        return combine_stencil(self.grid_values(), indices, weights)


def combine_stencil(
    grid_values: np.ndarray, indices: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Weighted sum of grid rows at each position's stencil.

    Parameters
    ----------
    grid_values : np.ndarray, shape (n_grid_bins, n_columns)
        Values at the full grid bins, such as ``EigenmodeBasis.grid_values()``
        or a linear function of it.
    indices : np.ndarray of int, shape (n_positions, n_corners)
        Grid bins of each position's stencil, from
        ``EigenmodeBasis.interpolation_stencil``.
    weights : np.ndarray, shape (n_positions, n_corners)
        Their weights, from ``EigenmodeBasis.interpolation_stencil``.

    Returns
    -------
    values : np.ndarray, shape (n_positions, n_columns)
        ``sum_c weights[:, c] * grid_values[indices[:, c]]``, summed in
        corner order from zero.
    """
    values = np.zeros((len(indices), grid_values.shape[1]))
    for corner in range(indices.shape[1]):
        values = values + grid_values[indices[:, corner]] * weights[:, corner, None]
    return values


def _eigenmode_eigenbasis(
    environment: Environment, n_columns: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the cached Laplacian eigenbasis an ``n_columns`` eigenmode basis uses.

    ``cached_eigenbasis`` keeps every connected component's null mode, so it
    needs at least as many modes as components.

    Parameters
    ----------
    environment : Environment
        A fitted environment without a track graph.
    n_columns : int
        Number of basis columns, the intercept included; at most the number of
        interior bins.

    Returns
    -------
    eigenvalues : np.ndarray, shape (n_modes,)
        Ascending Laplacian eigenvalues, ``n_modes >= n_columns``.
    eigenvectors : np.ndarray, shape (n_interior, n_modes)
        Orthonormal eigenvectors of the symmetric Laplacian.
    """
    return cached_eigenbasis(
        environment, max(n_columns, n_connected_components(environment))
    )


def make_eigenmode_basis(environment: Environment, n_columns: int) -> EigenmodeBasis:
    """Build the eigenmode rate-map basis with ``n_columns`` columns.

    Parameters
    ----------
    environment : Environment
        A fitted environment without a track graph.
    n_columns : int
        Number of columns, the intercept included; at most the number of
        interior bins.

    Returns
    -------
    basis : EigenmodeBasis
    """
    _, node_order, bin_sizes = environment_graph(environment)
    n_columns = min(n_columns, node_order.shape[0])
    _, eigenvectors = _eigenmode_eigenbasis(environment, n_columns)
    # As in sorted_spikes_mrf: sqrt(max(m) / m) * q makes the null mode a
    # constant log-rate. The smallest mode is a null mode; the intercept takes
    # its place, which leaves the span unchanged (the constant is in the null
    # space, and with several components the remaining null modes complete it).
    scaled = eigenvectors * np.sqrt(np.max(bin_sizes) / bin_sizes)[:, np.newaxis]
    modes = np.column_stack([np.ones(len(scaled)), scaled[:, 1:n_columns]])
    return EigenmodeBasis(environment=environment, modes=modes)


def _rate_map_basis_of(
    rate_map_basis: RateMapBasis,
    spline_basis: "TensorSplineBasis | TrackGraphBasis",
    environment: Environment,
    interior_place_bin_centers: jax.Array,
    n_rate_map_modes: int | None,
) -> "TensorSplineBasis | TrackGraphBasis | EigenmodeBasis":
    """Return the spline basis, or an eigenmode basis with as many columns by default."""
    if rate_map_basis == "spline":
        return spline_basis
    if n_rate_map_modes is None:
        n_rate_map_modes = int(
            host_spline_predict_matrix(
                spline_basis, np.asarray(interior_place_bin_centers)[:1]
            ).shape[1]
        )
    return make_eigenmode_basis(environment, n_rate_map_modes)


# Spline columns whose largest absolute value is at most this at every interior
# bin center and every fit position are dropped: an environment that fills a
# small part of its bounding box (a maze) leaves most tensor-product columns with
# almost no support on it.
_GLM_COLUMN_SUPPORT_TOL = 1e-2


def _select_supported_columns(
    basis: TensorSplineBasis, positions: np.ndarray
) -> TensorSplineBasis:
    """Drop spline columns with almost no support at ``positions``.

    The fit passes the interior bin centers, where place fields are reported,
    and its own fit positions. A column that is negligible at every fit position
    is set only by the coefficient prior, which holds it near zero, so dropping it
    leaves the rates at other positions, such as the animal's position between
    bin centers in a local likelihood, unchanged.

    Parameters
    ----------
    basis : TensorSplineBasis
        A basis with every column.
    positions : np.ndarray, shape (n_points, n_position_dims)
        Positions at which column support is evaluated.

    Returns
    -------
    basis : TensorSplineBasis
        ``basis`` itself if every column has support, otherwise ``basis``
        restricted to the supported columns.
    """
    # In JAX's default float type, as the threshold has always read it.
    full = host_floating(host_spline_predict_matrix(basis, positions))
    support = (
        np.max(np.abs(full[:, 1:]), axis=0) if len(full) else np.ones(full.shape[1] - 1)
    )
    columns = np.concatenate(
        [[0], 1 + np.flatnonzero(support > _GLM_COLUMN_SUPPORT_TOL)]
    )
    if columns.size == full.shape[1]:
        return basis
    return replace(basis, columns=columns)


# The fit sums counts and exposure over position cells this fraction of the knot
# spacing wide: the basis barely changes within a cell, and a 2-D fit no longer
# scales with the number of tracking samples.
_GLM_FIT_CELL_FRACTION = 1.0 / 16.0


def _spike_cell_counts(
    support: EncodingSupport,
    spike_times: Sequence[ArrayLike],
    weights: np.ndarray,
) -> Callable[[np.ndarray, int], np.ndarray]:
    """Each neuron's weighted events summed into position cells, from its spikes.

    ``EncodingSupport.event_counts`` at the support samples, summed into
    cells, without the dense (n_neurons, n_samples) array: each spike's
    unit event is split between its bracketing samples, which are always
    support samples, so the cost scales with the number of spikes.

    Parameters
    ----------
    support : EncodingSupport
        The encoding support.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Spike times of each neuron, in seconds.
    weights : np.ndarray, shape (n_time_position,)
        Dimensionless weight per position sample.

    Returns
    -------
    counts : callable
        Takes each support sample's position-cell index, shape
        (n_support_samples,), and the number of cells, and returns the
        weighted event counts, shape (n_neurons, n_cells) (see
        ``prepare_rate_map_basis``).
    """
    support_position = np.full(len(support.time), -1)
    support_position[support.indices] = np.arange(len(support.indices))
    events = []
    for neuron_spike_times in spike_times:
        _, left, right, fraction = support.event_basis(neuron_spike_times)
        events.append(
            (
                support_position[left],
                support_position[right],
                (1 - fraction) * weights[left],
                fraction * weights[right],
            )
        )

    def counts(cell: np.ndarray, n_cells: int) -> np.ndarray:
        if not events:
            return np.zeros((0, n_cells))
        return np.stack(
            [
                np.bincount(cell[left], weights=left_share, minlength=n_cells)
                + np.bincount(cell[right], weights=right_share, minlength=n_cells)
                for left, right, left_share, right_share in events
            ]
        )

    return counts


def make_spline_predict_matrix(
    design_info: "DesignInfo | TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    position: jax.Array | np.ndarray,
) -> jax.Array:
    """Create a prediction matrix for a rate-map basis.

    Parameters
    ----------
    design_info : patsy.design_info.DesignInfo, TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        Description of the basis: the encoding model's ``emission_design_info``
        (a ``TrackGraphBasis``, ``TensorSplineBasis`` or ``EigenmodeBasis``),
        or the design of a ``make_spline_design_matrix`` result.
    position : jax.Array, shape (n_position_bins, n_position_dims)
        Positions; linear positions, shape ``(n_position_bins, 1)``, for a
        ``TrackGraphBasis``.

    Returns
    -------
    predict_matrix : jax.Array, shape (n_position_bins, n_spline_basis)
        Basis evaluated at ``position``; rows with a NaN position are NaN.
    """
    return jnp.asarray(host_spline_predict_matrix(design_info, position))


def host_spline_predict_matrix(
    design_info: "DesignInfo | TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    position: jax.Array | np.ndarray,
) -> np.ndarray:
    """Evaluate ``make_spline_predict_matrix``'s basis on the host.

    No JAX operation runs, so positions of a new count compile nothing.
    A patsy basis is evaluated at the positions in JAX's default float type.

    Parameters
    ----------
    design_info, position
        As ``make_spline_predict_matrix``.

    Returns
    -------
    predict_matrix : np.ndarray, shape (n_position_bins, n_spline_basis)
        Basis evaluated at ``position``; rows with a NaN position are NaN.
    """
    if isinstance(design_info, EigenmodeBasis):
        return np.asarray(design_info.design_matrix(position))
    if isinstance(design_info, TensorSplineBasis):
        full = host_spline_predict_matrix(design_info.design_info, position)
        if design_info.columns is None:
            return full
        return full[:, np.asarray(design_info.columns)]
    if isinstance(design_info, TrackGraphBasis):
        # Choose each position's edge before any float32 conversion: with no
        # gap, an edge's end and the next edge's start share a linear position,
        # and rounding up would read the next, possibly unrelated, edge.
        linear = np.asarray(position, dtype=float)[:, 0]
        is_nan = np.isnan(linear)
        design_matrix = design_info.design_matrix(np.where(is_nan, 0.0, linear))
        design_matrix[is_nan] = np.nan
        return design_matrix
    position = host_floating(position)
    is_nan = np.any(np.isnan(position), axis=1)
    position = np.where(is_nan[:, np.newaxis], 0.0, position)

    predict_data = {}
    for ind in range(position.shape[1]):
        predict_data[f"x{ind}"] = position[:, ind]

    data = predict_data if design_info.factor_infos else pd.DataFrame(predict_data)
    design_matrix = build_design_matrices([design_info], data)[0]
    design_matrix[is_nan] = np.nan

    return np.asarray(design_matrix)


# Prior standard deviation, in nats, of a place field's log-rate deviation
# from the cell's baseline across the environment's bins. Firing rates span
# orders of magnitude. CA1 place cells fire up to ~40 Hz in
# field and below ~0.1-0.5 Hz out of field, a log-rate range of up to
# log(40 / 0.1) ~= 6 nats; spanning that with three standard deviations gives
# 2. The same SD is the root-mean-square log-rate deviation across bins of a
# field 6 nats above baseline over 10-15% of the bins, 6 * sqrt(0.12 * 0.88)
# ~= 2.
GLM_LOG_RATE_PRIOR_STD = 2.0


def _validate_log_rate_prior_std(log_rate_prior_std: float) -> None:
    """Refuse a log-rate prior SD that is not positive and finite."""
    if not (np.isfinite(log_rate_prior_std) and log_rate_prior_std > 0):
        msg = "log_rate_prior_std must be a positive, finite standard deviation"
        raise ValidationError(
            msg,
            expected="a float > 0 (nats of log-rate)",
            got=repr(log_rate_prior_std),
            hint=f"The default is {GLM_LOG_RATE_PRIOR_STD}.",
        )


def log_rate_prior_l2_penalty(
    predict_matrix: np.ndarray, log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD
) -> float:
    """Coefficient penalty that gives the spline log-rate a prior SD.

    With independent ``Normal(0, tau**2)`` priors on the spline coefficients,
    the log-rate deviation from baseline at bin ``k``, ``f_k = B_k @ beta``,
    has prior variance ``tau**2 * ||B_k||**2``. Choosing ``tau**2 =
    log_rate_prior_std**2 / mean_k ||B_k||**2`` makes its average over the
    bins ``log_rate_prior_std**2`` whatever the knot spacing or the number of
    dimensions; the penalty is ``1 / (2 * tau**2)``. For the environment
    anchored ``cr`` bases, the per-bin prior SD is about 0.7-1.2 times the
    target, depending on the geometry and knot spacing.

    Parameters
    ----------
    predict_matrix : np.ndarray, shape (n_bins, n_coefficients)
        Spline basis at the environment's interior bin centers. Column 0 is
        the unpenalized intercept.
    log_rate_prior_std : float, optional
        Prior SD of the log-rate deviation, in nats, by default
        ``GLM_LOG_RATE_PRIOR_STD``.

    Returns
    -------
    l2_penalty : float
        Penalty on the sum of squared non-intercept coefficients against the
        total log likelihood, as ``fit_poisson_regressions`` takes it; 0.0
        for an intercept-only basis.
    """
    _validate_log_rate_prior_std(log_rate_prior_std)
    spline = np.asarray(predict_matrix, dtype=np.float64)[:, 1:]
    if spline.shape[1] == 0:
        return 0.0
    mean_squared_norm = float(np.mean(np.sum(spline**2, axis=1)))
    return mean_squared_norm / (2.0 * log_rate_prior_std**2)


def _validate_penalty_matrix(
    penalty_matrix: np.ndarray | jax.Array, n_coefficients: int
) -> np.ndarray:
    """Validate a symmetric positive semidefinite quadratic penalty matrix."""
    mat = np.asarray(penalty_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape != (n_coefficients, n_coefficients):
        msg = "penalty_matrix must have shape (n_coefficients, n_coefficients)"
        raise ValidationError(
            msg,
            expected=f"shape ({n_coefficients}, {n_coefficients})",
            got=f"shape {mat.shape}",
        )
    if not np.all(np.isfinite(mat)):
        msg = "penalty_matrix must contain only finite values"
        raise ValidationError(
            msg, expected="all finite entries", got="non-finite values"
        )
    if not np.allclose(mat, mat.T, rtol=1e-6, atol=1e-10):
        msg = "penalty_matrix must be symmetric"
        raise ValidationError(
            msg,
            expected="symmetric matrix (P == P.T)",
            got=f"max |P - P.T| = {float(np.max(np.abs(mat - mat.T))):.3e}",
        )
    sym = 0.5 * (mat + mat.T)
    if n_coefficients > 0:
        min_eig = float(np.linalg.eigvalsh(sym)[0])
        scale = max(1.0, float(np.max(np.abs(sym))))
        if min_eig < -1e-10 * scale:
            msg = "penalty_matrix must be positive semidefinite"
            raise ValidationError(
                msg,
                expected="all eigenvalues >= 0",
                got=f"minimum eigenvalue {min_eig:.3e}",
            )
    return sym


# Gradient inf-norm above which a fit is treated as genuinely non-converged.
# Set well above GLM_GRADIENT_TOL, which float32 sums over long recordings
# cannot always reach, so stopping at the precision limit does not warn.
GLM_CONVERGENCE_GRAD_TOL = 1e-3
# A fit stops once its gradient inf-norm is below this, or once no step
# lowers its objective.
GLM_GRADIENT_TOL = 1e-5
GLM_MAX_NEWTON_STEPS = 50
_GLM_MAX_STEP_HALVINGS = 30
# Bounds the (n_cells, block_rows) rate blocks of the data and gradient sums
# (sized for n_coefficients columns), and the per-chunk sums, per-block
# coefficient products and rate blocks of the Hessian sums.
_GLM_BLOCK_BYTES = 256 * 2**20
# Bounds the float64 (n_chunk, n_coefficients, n_coefficients) Hessians that
# are solved together.
_GLM_SOLVE_CHUNK_BYTES = 256 * 2**20
# Smallest curvature of a combination of coefficients, relative to that of the
# data along each coefficient alone, with which a Newton system summed in float32
# is solved as it is. Rounding of the sums leaves up to 8e-7 of a combination
# without curvature (4 to 200 coefficients, 300 to 20,000 rows); at the starts of
# three recordings' probe mixture fits (18,000 systems) the smallest was 2e-4,
# and under smoothness priors of any length it was above 0.5.
_GLM_MIN_CURVATURE = 1e-5
# Largest eigenvalue, relative to the system's largest, of a combination of
# coefficients that counts as undetermined, in a system summed in float64 and
# scaled to a unit diagonal. Rounding left at most 2e-15. A larger threshold
# would also drop combinations that only a small penalty determines: one of 1e-7
# is already below this one beyond about 1e5 spikes.
_GLM_NULL_EIGENVALUE = 1e-12


def _float64_context() -> AbstractContextManager[Any]:
    """Context in which JAX arrays and computations may be float64.

    ``jax.enable_x64`` from JAX 0.8 on, ``jax.experimental.enable_x64`` before.
    """
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is not None:
        return cast(AbstractContextManager[Any], enable_x64(True))  # noqa: FBT003
    return cast(
        AbstractContextManager[Any],
        importlib.import_module("jax.experimental").enable_x64(),
    )


def _cholesky_direction(
    hessian: jax.Array, data_diagonal: jax.Array, gradient: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Newton direction of one cell from float32 sums, solved in float64.

    Parameters
    ----------
    hessian : jax.Array, shape (n_coefficients, n_coefficients)
        float64 Hessian of the cell's loss.
    data_diagonal : jax.Array, shape (n_coefficients,)
        The data's part of the Hessian's diagonal, without the penalty. A
        curvature that is tiny next to it cannot be told from the rounding
        of the sums over rows.
    gradient : jax.Array, shape (n_coefficients,)
        float64 gradient of the cell's loss.

    Returns
    -------
    direction : jax.Array, shape (n_coefficients,)
        ``-hessian^-1 @ gradient``; NaN where the system may be singular
        (``_GLM_MIN_CURVATURE``), so that the direction may be rounding.
    singular : jax.Array, shape ()
        Whether the system may be singular.
    """
    factor = jnp.linalg.cholesky(hessian)

    def solve(vector: jax.Array) -> jax.Array:
        return jax.scipy.linalg.cho_solve((factor, True), vector)

    # Inverse iteration from an arbitrary vector: the second step lengthens it
    # by about one over the smallest curvature, relative to the data's.
    scale = jnp.sqrt(data_diagonal)
    start = np.random.default_rng(0).normal(size=gradient.shape)
    # The first step in one call with the direction.
    both = solve(jnp.stack([gradient, scale * start], axis=1))
    once = scale * both[:, 1]
    twice = scale * solve(scale * once)
    # False also where the factorization failed: its factor is NaN.
    resolved = jnp.linalg.norm(_GLM_MIN_CURVATURE * twice) <= jnp.linalg.norm(once)
    return jnp.where(resolved, -both[:, 0], jnp.nan), ~resolved


def _least_squares_direction(
    hessian: jax.Array, gradient: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Newton direction of one cell from float64 sums, by eigendecomposition.

    As ``_cholesky_direction``, but it costs more and leaves out the combinations
    of coefficients without curvature (``_GLM_NULL_EIGENVALUE``), so the direction
    is one of descent and the shortest that solves the system. ``singular`` is
    whether any were left out.
    """
    diagonal = jnp.diagonal(hessian)
    # With a unit diagonal, a coefficient with little exposure is not taken for
    # an undetermined one.
    scale = jnp.where(diagonal > 0, 1.0 / jnp.sqrt(jnp.abs(diagonal)), 1.0)
    eigenvalues, eigenvectors = jnp.linalg.eigh(scale[:, None] * hessian * scale)
    null = eigenvalues <= _GLM_NULL_EIGENVALUE * eigenvalues[-1]
    inverse = jnp.where(null, 0.0, 1.0 / jnp.where(null, 1.0, eigenvalues))
    direction = -scale * (
        eigenvectors @ (inverse * (eigenvectors.T @ (scale * gradient)))
    )
    # That is shortest in the scaled coefficients. In the coefficients themselves it
    # can still move far along the combinations left out: their float32 rounding would
    # change the exposed rows' rates, and the rates elsewhere would be extreme. The
    # eigenvalues ascend, so these combinations are the first columns, and an
    # orthonormal basis of them the first columns of Q.
    left_out = jnp.where(null, scale[:, None] * eigenvectors, 0.0)
    basis = jnp.where(null, jnp.linalg.qr(left_out)[0], 0.0)
    return direction - basis @ (basis.T @ direction), jnp.any(null)


def _times_exposure(weights: jax.Array, rate: jax.Array) -> jax.Array:
    """``weights * rate``, and zero without exposure even where the rate overflows.

    Nothing holds down the rate of a row without exposure. Zero times infinity
    would make the row sums NaN, and the fit would refuse every longer step.
    """
    return jnp.where(weights > 0.0, weights * rate, 0.0)


@partial(jax.jit, static_argnames=("block_rows",))
def _poisson_regression_sums(
    design_matrix: jax.Array,
    spikes: jax.Array,
    weights: jax.Array,
    coefficients: jax.Array,
    rate_floor: float | jax.Array,
    *,
    block_rows: int,
) -> tuple[jax.Array, jax.Array]:
    """Per-cell sums over rows of the Poisson data term and its gradient.

    Parameters
    ----------
    design_matrix : jax.Array, shape (n_rows, n_coefficients)
        ``n_rows`` is a multiple of ``block_rows``; padding rows have zero
        weight and spikes.
    spikes : jax.Array, shape (n_cells, n_rows)
        Event count of each cell in each row.
    weights : jax.Array, shape (n_rows,)
        Exposure of each row, which multiplies the rate.
    coefficients : jax.Array, shape (n_cells, n_coefficients)
        GLM coefficients of each cell.
    rate_floor : float
        Lower bound applied to the rate ``exp(design_matrix @ coefficients)``.
    block_rows : int
        Number of rows processed per block.

    Returns
    -------
    data : jax.Array, shape (n_cells,)
        ``sum_i [spikes_i * log(rate_i) - weights_i * rate_i]`` with
        ``rate = max(exp(design_matrix @ coefficients), rate_floor)``.
    gradient : jax.Array, shape (n_cells, n_coefficients)
        Gradient of the data term.
    """
    highest = jax.lax.Precision.HIGHEST
    n_cells, n_coefficients = coefficients.shape

    def add_block(
        block: jax.Array, sums: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        start = block * block_rows
        X = jax.lax.dynamic_slice_in_dim(design_matrix, start, block_rows)
        y = jax.lax.dynamic_slice_in_dim(spikes, start, block_rows, axis=1)
        w = jax.lax.dynamic_slice_in_dim(weights, start, block_rows)
        unfloored = jnp.exp(jnp.matmul(coefficients, X.T, precision=highest))
        above_floor = unfloored > rate_floor
        rate = jnp.where(above_floor, unfloored, rate_floor)
        expected = _times_exposure(w, rate)
        data = jnp.sum(jax.scipy.special.xlogy(y, rate) - expected, axis=1)
        residual = jnp.where(above_floor, y - expected, 0.0)
        return (
            sums[0] + data,
            sums[1] + jnp.matmul(residual, X, precision=highest),
        )

    dtype = design_matrix.dtype
    return cast(
        tuple[jax.Array, jax.Array],
        jax.lax.fori_loop(
            0,
            design_matrix.shape[0] // block_rows,
            add_block,
            (jnp.zeros(n_cells, dtype), jnp.zeros((n_cells, n_coefficients), dtype)),
        ),
    )


@partial(jax.jit, static_argnames=("cells_per_chunk", "block_rows"))
def _poisson_hessian_sums(
    design_matrix: jax.Array,
    weights: jax.Array,
    coefficients: jax.Array,
    rate_floor: float | jax.Array,
    *,
    cells_per_chunk: int,
    block_rows: int,
) -> jax.Array:
    """Per-cell negated Hessian of the Poisson data term.

    The Hessian is symmetric, so only its distinct entries are summed: for
    each block of rows, one matrix product of the cells' curvatures with the
    rows' coefficient products ``x_p x_q`` (``p <= q``), accumulated over the
    blocks. Summing per block also keeps the float32 rounding of long row
    sums down.

    Parameters
    ----------
    design_matrix : jax.Array, shape (n_rows, n_coefficients)
        Padding rows have zero weight.
    weights : jax.Array, shape (n_rows,)
        Exposure of each row, which multiplies the rate.
    coefficients : jax.Array, shape (n_cells, n_coefficients)
        GLM coefficients of each cell.
    rate_floor : float
        Lower bound applied to the rate ``exp(design_matrix @ coefficients)``.
    cells_per_chunk : int
        Number of cells summed together; padding cells complete the last
        chunk.
    block_rows : int
        Rows per block; the last block may be shorter.

    Returns
    -------
    hessian : jax.Array, shape (n_cells, n_coefficients, n_coefficients)
        ``sum_i weights_i * rate_i * x_i x_i^T`` over unfloored rows.
    """
    highest = jax.lax.Precision.HIGHEST
    n_cells, n_coefficients = coefficients.shape
    n_rows = design_matrix.shape[0]
    first, second = np.triu_indices(n_coefficients)
    pair_index = np.empty((n_coefficients, n_coefficients), dtype=np.int32)
    pair_index[first, second] = np.arange(first.size)
    pair_index[second, first] = np.arange(first.size)

    def block_sums(
        chunk_coefficients: jax.Array, design: jax.Array, exposure: jax.Array
    ) -> jax.Array:
        unfloored = jnp.exp(jnp.matmul(chunk_coefficients, design.T, precision=highest))
        expected = _times_exposure(exposure, unfloored)
        curvature = jnp.where(unfloored > rate_floor, expected, 0.0)
        return jnp.matmul(
            curvature, design[:, first] * design[:, second], precision=highest
        )

    def chunk_sums(chunk_coefficients: jax.Array) -> jax.Array:
        def add_block(block: jax.Array, total: jax.Array) -> jax.Array:
            start = block * block_rows
            return total + block_sums(
                chunk_coefficients,
                jax.lax.dynamic_slice_in_dim(design_matrix, start, block_rows),
                jax.lax.dynamic_slice_in_dim(weights, start, block_rows),
            )

        n_blocks = n_rows // block_rows
        total: jax.Array = jax.lax.fori_loop(
            0,
            n_blocks,
            add_block,
            jnp.zeros((chunk_coefficients.shape[0], first.size), design_matrix.dtype),
        )
        if n_blocks * block_rows < n_rows:
            total = total + block_sums(
                chunk_coefficients,
                design_matrix[n_blocks * block_rows :],
                weights[n_blocks * block_rows :],
            )
        return total[:, pair_index]

    padded = jnp.pad(coefficients, ((0, -n_cells % cells_per_chunk), (0, 0)))
    return cast(
        jax.Array,
        jax.lax.map(chunk_sums, padded.reshape(-1, cells_per_chunk, n_coefficients)),
    ).reshape(-1, n_coefficients, n_coefficients)[:n_cells]


def _poisson_data_change_sums(
    design_matrix: jax.Array,
    spikes: jax.Array,
    weights: jax.Array,
    coefficients: jax.Array,
    step: jax.Array,
    rate_floor: float | jax.Array,
    *,
    block_rows: int,
) -> jax.Array:
    """Per-cell sums over rows of the change in the Poisson data term.

    Each row's change is computed from ``design_matrix @ step`` directly, not
    as the difference of two log-likelihood terms, so the float32 rounding of
    the sum scales with the change rather than with the data term itself.

    Parameters
    ----------
    design_matrix : jax.Array, shape (n_rows, n_coefficients)
        ``n_rows`` is a multiple of ``block_rows``; padding rows have zero
        weight and spikes.
    spikes : jax.Array, shape (n_cells, n_rows)
        Event count of each cell in each row.
    weights : jax.Array, shape (n_rows,)
        Exposure of each row, which multiplies the rate.
    coefficients : jax.Array, shape (n_cells, n_coefficients)
        GLM coefficients of each cell before the step.
    step : jax.Array, shape (n_cells, n_coefficients)
        Change of each cell's coefficients.
    rate_floor : float
        Lower bound applied to both rates, before and after the step.
    block_rows : int
        Number of rows processed per block.

    Returns
    -------
    data_change : jax.Array, shape (n_cells,)
        ``sum_i [spikes_i * (log(new_rate_i) - log(rate_i)) - weights_i *
        (new_rate_i - rate_i)]``, the data term of
        ``_poisson_regression_sums`` at ``coefficients + step`` minus that at
        ``coefficients``. Where both rates are above the floor, the log-rate
        change is ``x_i @ step`` and the rate change is
        ``rate_i * expm1(x_i @ step)``.
    """
    highest = jax.lax.Precision.HIGHEST
    log_floor = jnp.log(rate_floor)

    def add_block(block: jax.Array, total: jax.Array) -> jax.Array:
        start = block * block_rows
        X = jax.lax.dynamic_slice_in_dim(design_matrix, start, block_rows)
        y = jax.lax.dynamic_slice_in_dim(spikes, start, block_rows, axis=1)
        w = jax.lax.dynamic_slice_in_dim(weights, start, block_rows)
        log_rate = jnp.matmul(coefficients, X.T, precision=highest)
        log_rate_change = jnp.matmul(step, X.T, precision=highest)
        unfloored = jnp.exp(log_rate)
        new_unfloored = jnp.exp(log_rate + log_rate_change)
        above_floor = unfloored > rate_floor
        new_above_floor = new_unfloored > rate_floor
        rate = jnp.where(above_floor, unfloored, rate_floor)
        both_above = above_floor & new_above_floor
        log_change = jnp.where(
            both_above,
            log_rate_change,
            jnp.where(new_above_floor, log_rate + log_rate_change, log_floor)
            - jnp.where(above_floor, log_rate, log_floor),
        )
        rate_change = jnp.where(
            both_above,
            rate * jnp.expm1(log_rate_change),
            jnp.where(new_above_floor, new_unfloored, rate_floor) - rate,
        )
        return total + jnp.sum(y * log_change - _times_exposure(w, rate_change), axis=1)

    return cast(
        jax.Array,
        jax.lax.fori_loop(
            0,
            design_matrix.shape[0] // block_rows,
            add_block,
            jnp.zeros(coefficients.shape[0], design_matrix.dtype),
        ),
    )


class _NewtonState(NamedTuple):
    """``_newton_solve``'s cells after some steps: one row per cell, but ``n_steps``."""

    coefficients: jax.Array  # float64, holding float32 values
    loss: jax.Array  # per unit of exposure, as the gradient
    gradient: jax.Array
    active: jax.Array  # may take another step
    # In float32, stopped at a system that may be singular; in float64, a step left
    # out combinations of coefficients.
    singular: jax.Array
    n_steps: jax.Array  # shape ()


@partial(
    jax.jit,
    static_argnames=(
        "block_rows",
        "cells_per_chunk",
        "hessian_rows",
        "solve_chunk",
    ),
)
def _newton_solve(
    design_matrix: jax.Array,
    spikes: jax.Array,
    weights: jax.Array,
    spike_sum: jax.Array,
    initial_coefficients: jax.Array,
    penalty_matrix: jax.Array,
    total_exposure: jax.Array,
    rate_floor: jax.Array,
    gradient_tol: jax.Array,
    max_steps: jax.Array,
    *,
    warm_start: jax.Array,
    block_rows: int,
    cells_per_chunk: int,
    hessian_rows: int,
    solve_chunk: int,
) -> _NewtonState:
    """Take every cell's damped Newton steps in one compiled call.

    See ``fit_poisson_regressions`` for the method. Call inside
    ``_float64_context()``: the sums over rows are in the precision of
    ``design_matrix``, ``spikes`` and ``weights``; the penalty, the systems and
    the step tests are float64, and the coefficients float32 values. That
    precision also sets how the systems are solved. Rounding of float32 sums hides
    which combinations of coefficients have no curvature, so there a cell stops at
    a system that may be singular (``_cholesky_direction``). In float64 the steps
    leave those combinations out (``_least_squares_direction``).

    Parameters
    ----------
    design_matrix : jax.Array, shape (n_rows, n_coefficients)
        ``n_rows`` is a multiple of ``block_rows``; padding rows have zero
        weight and spikes.
    spikes : jax.Array, shape (n_cells, n_rows)
        Event mass per row and cell.
    weights : jax.Array, shape (n_rows,)
        Exposure of each row.
    spike_sum : jax.Array, shape (n_cells,)
        float64 total of each cell's ``spikes``.
    initial_coefficients : jax.Array, shape (n_cells, n_coefficients)
        Starting coefficients, float64 holding float32 values; not read without
        ``warm_start``.
    penalty_matrix : jax.Array, shape (n_coefficients, n_coefficients)
        ``P`` of the penalty ``beta^T P beta`` on the total log likelihood.
    total_exposure : jax.Array, shape ()
        Positive sum of ``weights``.
    rate_floor : jax.Array, shape ()
        Lower bound on the rate.
    gradient_tol : jax.Array, shape ()
        A cell stops once its gradient's inf-norm is at most this.
    max_steps : jax.Array, shape ()
        Most Newton steps.
    warm_start : jax.Array, shape ()
        Whether to start from ``initial_coefficients`` instead of the cold
        start, an intercept-only model at each cell's mean rate.
    block_rows, cells_per_chunk, hessian_rows : int
        Block sizes of the sums (``_row_blocks``, ``_hessian_layout``).
    solve_chunk : int
        Newton systems solved together.

    Returns
    -------
    state : _NewtonState
        Its loss and gradient are per unit of total exposure.
    """
    n_cells = initial_coefficients.shape[0]
    weight_sum = jnp.maximum(total_exposure, EPS)  # what loss and gradient are per
    dtype = design_matrix.dtype  # of the sums over rows

    def to_float32(values: jax.Array) -> jax.Array:
        """Round to float32 values: XLA may drop a cast there and back, not this."""
        return jax.lax.reduce_precision(values, exponent_bits=8, mantissa_bits=23)

    cold_rate = jnp.maximum(spike_sum / total_exposure, rate_floor)
    cold_coefficients = (
        jnp.zeros_like(initial_coefficients)
        .at[:, 0]
        .set(to_float32(jnp.log(cold_rate)))
    )
    start = jnp.where(warm_start, initial_coefficients, cold_coefficients)

    def evaluate(coefficients: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Penalized negative log likelihood and its gradient, per unit of exposure."""
        data, data_gradient = _poisson_regression_sums(
            design_matrix,
            spikes,
            weights,
            coefficients.astype(dtype),
            rate_floor.astype(dtype),
            block_rows=block_rows,
        )
        penalized = coefficients @ penalty_matrix
        loss = -data.astype(jnp.float64) + jnp.sum(coefficients * penalized, axis=1)
        gradient = -data_gradient.astype(jnp.float64) + 2.0 * penalized
        return loss / weight_sum, gradient / weight_sum

    def loss_change(coefficients: jax.Array, step: jax.Array) -> jax.Array:
        """Change of the loss from ``coefficients`` to ``coefficients + step``.

        Summed row by row: the difference of two losses would round by more
        than a step near the optimum lowers them.
        """
        data_change = _poisson_data_change_sums(
            design_matrix,
            spikes,
            weights,
            coefficients.astype(dtype),
            step.astype(dtype),
            rate_floor.astype(dtype),
            block_rows=block_rows,
        ).astype(jnp.float64)
        penalty_change = jnp.sum(
            step * ((2.0 * coefficients + step) @ penalty_matrix), axis=1
        )
        return (-data_change + penalty_change) / weight_sum

    def directions(
        coefficients: jax.Array, gradient: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Newton direction of every cell, ``solve_chunk`` at a time."""
        data_hessian = _poisson_hessian_sums(
            design_matrix,
            weights,
            coefficients.astype(dtype),
            rate_floor.astype(dtype),
            cells_per_chunk=cells_per_chunk,
            block_rows=hessian_rows,
        )

        def solve(cell: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            data_hessian, gradient = cell
            hessian = data_hessian.astype(jnp.float64) + 2.0 * penalty_matrix
            if dtype == jnp.float64:
                return _least_squares_direction(hessian / weight_sum, gradient)
            return _cholesky_direction(
                hessian / weight_sum, jnp.diagonal(data_hessian) / weight_sum, gradient
            )

        return cast(
            tuple[jax.Array, jax.Array],
            jax.lax.map(solve, (data_hessian, gradient), batch_size=solve_chunk),
        )

    def improvable(loss: jax.Array, gradient: jax.Array) -> jax.Array:
        """Whether each cell's gradient is above the tolerance."""
        gradient_norm = jnp.max(jnp.abs(gradient), axis=1)
        return jnp.isfinite(loss) & (gradient_norm > gradient_tol)

    def newton_step(state: _NewtonState) -> _NewtonState:
        direction, singular = directions(state.coefficients, state.gradient)
        slope = jnp.sum(state.gradient * direction, axis=1)
        # A system that was not solved has a NaN direction, and so slope.
        solved = jnp.isfinite(slope)

        def try_step(tried: tuple[Any, ...]) -> tuple[Any, ...]:
            """Try ``size`` of the direction for the cells still pending."""
            size, coefficients, pending = tried
            # The coefficients stay float32 values, which the sums use, so the
            # step tried is what remains of it after rounding to float32.
            candidate = to_float32(state.coefficients + size * direction)
            step = jnp.where(pending[:, None], candidate - state.coefficients, 0.0)
            change = loss_change(state.coefficients, step)
            # Armijo sufficient decrease, per cell.
            decreased = pending & jnp.isfinite(change) & (change <= 1e-4 * size * slope)
            return (
                0.5 * size,
                jnp.where(decreased[:, None], candidate, coefficients),
                pending & ~decreased,
            )

        def keep_trying(tried: tuple[Any, ...]) -> jax.Array:
            size, _, pending = tried
            return cast(
                jax.Array, (size > 0.5**_GLM_MAX_STEP_HALVINGS) & jnp.any(pending)
            )

        _, coefficients, pending = jax.lax.while_loop(
            keep_trying,
            try_step,
            (1.0, state.coefficients, state.active & solved),
        )
        loss, gradient = evaluate(coefficients)
        return _NewtonState(
            coefficients=coefficients,
            loss=loss,
            gradient=gradient,
            # A cell no step can improve has reached the precision limit.
            active=state.active & solved & ~pending & improvable(loss, gradient),
            singular=state.singular | (state.active & singular),
            n_steps=state.n_steps + 1,
        )

    loss, gradient = evaluate(start)
    # Warm-starting a cell whose previous fit sat at the rate floor (e.g. a
    # zero-spike EM component with beta = [log(rate_floor), 0, ...]) places
    # exp(eta) <= rate_floor where the clipped data gradient is identically
    # zero. Falling back to the intercept-only cold start whenever it
    # strictly lowers the penalized objective unblocks such cells while
    # guaranteeing monotonic non-increase of the objective.
    start_loss = jnp.where(jnp.isfinite(loss), loss, jnp.inf)
    # The cold start's rate is constant, so its loss needs no sum over rows. A
    # penalty on the intercept is left out here; ``restart`` compares the whole.
    cold_loss = (
        total_exposure * cold_rate - jax.scipy.special.xlogy(spike_sum, cold_rate)
    ) / weight_sum
    may_restart = (
        (max_steps > 0)
        & jnp.any(start != cold_coefficients, axis=1)
        & (cold_loss < start_loss)
    )

    def restart() -> tuple[jax.Array, jax.Array, jax.Array]:
        """Take the cold start where the summed loss, too, is lower there."""
        summed_loss, cold_gradient = evaluate(cold_coefficients)
        lower = may_restart & (summed_loss < start_loss)
        return (
            jnp.where(lower[:, None], cold_coefficients, start),
            jnp.where(lower, summed_loss, loss),
            jnp.where(lower[:, None], cold_gradient, gradient),
        )

    coefficients, loss, gradient = jax.lax.cond(
        jnp.any(may_restart), restart, lambda: (start, loss, gradient)
    )
    return jax.lax.while_loop(
        lambda state: (state.n_steps < max_steps) & jnp.any(state.active),
        newton_step,
        _NewtonState(
            coefficients=coefficients,
            loss=loss,
            gradient=gradient,
            active=improvable(loss, gradient),
            singular=jnp.zeros(n_cells, dtype=bool),
            n_steps=jnp.zeros((), dtype=max_steps.dtype),
        ),
    )


def _row_blocks(
    design_matrix: np.ndarray | jax.Array,
    spikes: np.ndarray | jax.Array,
    weights: np.ndarray,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Pad the rows to whole blocks for ``_poisson_regression_sums``.

    Parameters
    ----------
    design_matrix : np.ndarray or jax.Array, shape (n_time, n_coefficients)
        Design, in the precision of the sums, as are the others.
    spikes : np.ndarray or jax.Array, shape (n_cells, n_time)
        Event mass per row and cell. A device array is padded on its device,
        without a read-back.
    weights : np.ndarray, shape (n_time,)
        Exposure per row.

    Returns
    -------
    design : jax.Array, shape (n_padded, n_coefficients)
    counts : jax.Array, shape (n_cells, n_padded)
    exposure : jax.Array, shape (n_padded,)
        The inputs with zero padding rows.
    block_rows : int
        Rows per block; bounds the per-block products.
    """
    n_cells = spikes.shape[0]
    n_time, n_coefficients = design_matrix.shape
    block_rows = int(
        np.clip(
            _GLM_BLOCK_BYTES
            // (design_matrix.itemsize * max(n_cells, 1) * n_coefficients),
            1,
            n_time,
        )
    )
    n_padded = -(-n_time // block_rows) * block_rows
    padding = n_padded - n_time
    if not padding:
        design, counts, exposure = map(jnp.asarray, (design_matrix, spikes, weights))
        return design, counts, exposure, block_rows
    design = jnp.asarray(np.pad(design_matrix, ((0, padding), (0, 0))))
    counts = (
        jnp.pad(spikes, ((0, 0), (0, padding)))
        if isinstance(spikes, jax.Array)
        else jnp.asarray(np.pad(spikes, ((0, 0), (0, padding))))
    )
    exposure = jnp.asarray(np.pad(weights, (0, padding)))
    return design, counts, exposure, block_rows


def _hessian_layout(n_cells: int, design_matrix: jax.Array) -> tuple[int, int]:
    """Cells per chunk and rows per block of ``_poisson_hessian_sums``.

    Bounds each chunk's ``(n_chunk, n_pairs)`` sums, each block's
    ``(block_rows, n_pairs)`` coefficient products and each chunk's
    ``(n_chunk, block_rows)`` rates, ``n_pairs`` being the Hessian's distinct
    entries. The chunks are as equal as the bound allows, so few padded cells
    are summed.
    """
    n_rows, n_coefficients = design_matrix.shape
    n_pairs = n_coefficients * (n_coefficients + 1) // 2
    entries = _GLM_BLOCK_BYTES // design_matrix.itemsize
    largest_chunk = int(np.clip(entries // n_pairs, 1, n_cells))
    cells_per_chunk = -(-n_cells // -(-n_cells // largest_chunk))
    block_rows = int(np.clip(entries // max(n_pairs, cells_per_chunk), 1, n_rows))
    return cells_per_chunk, block_rows


def poisson_log_likelihood_and_hessian(
    design_matrix: np.ndarray | jax.Array,
    spikes: np.ndarray,
    weights: np.ndarray,
    coefficients: np.ndarray | jax.Array,
    rate_floor: float = EPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's Poisson log likelihood and its negated Hessian.

    The data term and curvature ``fit_poisson_regressions`` optimizes, at
    ``coefficients``, summed over rows on the device in float32.

    Parameters
    ----------
    design_matrix : np.ndarray, shape (n_time, n_coefficients)
        Design matrix shared by all cells.
    spikes : np.ndarray, shape (n_cells, n_time)
        Event mass per row and cell.
    weights : np.ndarray, shape (n_time,)
        Per-row exposure weight.
    coefficients : np.ndarray, shape (n_cells, n_coefficients)
        Coefficients of each cell.
    rate_floor : float, optional
        Lower bound on the rate, by default ``EPS``.

    Returns
    -------
    log_likelihood : np.ndarray, shape (n_cells,)
        ``sum_i [spikes_i * log(rate_i) - weights_i * rate_i]``, in float64.
    hessian : np.ndarray, shape (n_cells, n_coefficients, n_coefficients)
        ``sum_i weights_i * rate_i * x_i x_i^T`` over rows above the floor,
        in float64.
    """
    spikes = np.asarray(spikes, dtype=np.float32)
    n_cells = spikes.shape[0]
    design, counts, exposure, block_rows = _row_blocks(
        np.asarray(design_matrix, dtype=np.float32),
        spikes,
        np.asarray(weights, dtype=np.float32),
    )
    cells_per_chunk, hessian_rows = _hessian_layout(n_cells, design)
    device_coefficients = jnp.asarray(coefficients, dtype=jnp.float32)
    data, _ = _poisson_regression_sums(
        design,
        counts,
        exposure,
        device_coefficients,
        rate_floor,
        block_rows=block_rows,
    )
    hessian = _poisson_hessian_sums(
        design,
        exposure,
        device_coefficients,
        rate_floor,
        cells_per_chunk=cells_per_chunk,
        block_rows=hessian_rows,
    )
    return np.asarray(data, dtype=np.float64), np.asarray(hessian, dtype=np.float64)


def fit_poisson_regressions(
    design_matrix: np.ndarray | jax.Array,
    spikes: np.ndarray | jax.Array,
    weights: np.ndarray,
    l2_penalty: float = 1e-7,
    *,
    penalty_matrix: np.ndarray | None = None,
    rate_floor: float = EPS,
    initial_coefficients: np.ndarray | jax.Array | None = None,
    max_steps: int | None = None,
    warn_on_nonconvergence: bool = True,
) -> jax.Array:
    """Fit weighted Poisson regressions for many cells sharing one design.

    Each cell maximizes its total log likelihood ``sum_i [spikes_i *
    log(lambda_i) - weights_i * lambda_i]`` minus its quadratic coefficient
    penalty — either ``l2_penalty`` times the sum of squared non-intercept
    coefficients (when ``penalty_matrix`` is None) or ``beta^T penalty_matrix
    beta`` (when ``penalty_matrix`` is given) — with ``lambda =
    max(exp(design_matrix @ coefficients), rate_floor)``. This is the
    posterior mode under a Gaussian prior with density proportional to
    ``exp(-beta^T P beta)``, ``P`` the penalty matrix (``l2_penalty`` on the
    diagonal but for the intercept, or ``penalty_matrix``); the prior is flat,
    and so improper, along the directions ``P`` does not penalize, such as the
    intercept. The prior's weight against the data does not grow with the
    exposure. The event
    and exposure terms are weighted separately: ``spikes`` already carries each
    event's weight, so it is not multiplied by ``weights`` again.

    All cells take damped Newton steps together, in one compiled call
    (``_newton_solve``). The sums over rows run in float32, in row blocks; each
    cell's small Newton system is solved in float64, so basis functions with
    almost no weighted support are not moved by float32 rounding. Cells with a
    system that may be singular (``_GLM_MIN_CURVATURE``) are fitted again from
    the same start, with float64 sums and least-squares steps. Those leave the
    combinations of coefficients that neither the data nor the penalty determine
    near their starting values, and the fit warns, naming the cells.

    The optimizer works on the penalized objective divided by ``sum(weights)``,
    so the gradient tolerances are per second of exposure. A cell stops once that
    gradient's inf-norm is below ``GLM_GRADIENT_TOL`` or no step halving lowers
    its objective. Near the optimum a step lowers the objective by less than its
    float32 sum rounds, so the change is summed row by row instead
    (``_poisson_data_change_sums``). The coefficients are kept as float32 values
    and each step is judged after rounding to them: at a high rate even those
    nearest the optimum can have a gradient above ``GLM_GRADIENT_TOL``.

    Parameters
    ----------
    design_matrix : np.ndarray, shape (n_time, n_coefficients)
        Design matrix shared by all cells; its first column is the intercept.
    spikes : np.ndarray or jax.Array, shape (n_cells, n_time)
        Event mass per row and cell: the weighted spike counts from
        ``EncodingSupport.event_counts``, not multiplied by ``weights`` again.
        A JAX array is not read back: the fit rounds it to float32 and sums
        each cell's total on its device.
    weights : np.ndarray, shape (n_time,)
        Per-row exposure weight.
    l2_penalty : float, optional
        Penalty on the sum of squared non-intercept coefficients, in nats
        against the total log likelihood (not per second of exposure), by
        default 1e-7. Ignored when ``penalty_matrix`` is given.
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients), optional
        Symmetric positive semidefinite quadratic penalty matrix ``P`` for the
        penalty ``beta^T P beta`` against the total log likelihood, by default
        None (uses ``l2_penalty`` on non-intercept coefficients).
    rate_floor : float, optional
        Lower bound on the fitted rate, by default ``EPS``.
    initial_coefficients : np.ndarray or jax.Array, shape (n_cells, n_coefficients), optional
        Starting coefficients for warm-started damped Newton steps (e.g. inside
        generalized EM). By default None (intercept-only initialization at each
        cell's mean rate).
    max_steps : int, optional
        Maximum damped Newton steps, by default ``GLM_MAX_NEWTON_STEPS``.
    warn_on_nonconvergence : bool, optional
        If True (default), emit a ``NumericalWarning`` when a cell finishes
        with gradient norm above ``GLM_CONVERGENCE_GRAD_TOL``, or had a singular
        Newton system. Set False for capped intermediate generalized-EM steps.

    Returns
    -------
    coefficients : jax.Array, shape (n_cells, n_coefficients)
        Fitted coefficients of each cell.
    """
    return _fit_poisson_regressions(
        design_matrix,
        spikes,
        weights,
        l2_penalty,
        penalty_matrix=(
            None
            if penalty_matrix is None
            else _validate_penalty_matrix(penalty_matrix, np.shape(design_matrix)[1])
        ),
        rate_floor=rate_floor,
        initial_coefficients=initial_coefficients,
        max_steps=max_steps,
        warn_on_nonconvergence=warn_on_nonconvergence,
    )


def _fit_poisson_regressions(
    design_matrix: np.ndarray | jax.Array,
    spikes: np.ndarray | jax.Array,
    weights: np.ndarray,
    l2_penalty: float,
    *,
    penalty_matrix: np.ndarray | None,
    rate_floor: float,
    initial_coefficients: np.ndarray | jax.Array | None,
    max_steps: int | None,
    warn_on_nonconvergence: bool,
) -> jax.Array:
    """Fit as ``fit_poisson_regressions``, with ``penalty_matrix`` already checked.

    ``penalty_matrix`` is None or a matrix ``_validate_penalty_matrix``
    returned, so repeated fits on one penalty (generalized-EM M-steps) check
    it once. ``spikes`` given as a JAX array stays on its device: it is
    rounded to float32 and each cell's float64 total is summed there. See
    ``fit_poisson_regressions`` for the arguments and result.
    """
    if (
        isinstance(design_matrix, jax.Array)
        and isinstance(spikes, jax.Array)
        and design_matrix.devices() != spikes.devices()
    ):
        # One compiled call takes both: the design follows the counts' device.
        design_matrix = np.asarray(design_matrix)
    with _float64_context():
        # A prepared basis' float32 design is on the device, and stays there.
        design_matrix = (
            design_matrix.astype(jnp.float32)
            if isinstance(design_matrix, jax.Array)
            else np.asarray(design_matrix, dtype=np.float32)
        )
        if isinstance(spikes, jax.Array):
            spikes = spikes.astype(jnp.float32)
            # A call of its own on the float32 array: in one program with
            # the rounding, XLA may sum the float64 values instead.
            spike_sum = jnp.sum(spikes, axis=1, dtype=jnp.float64)
        else:
            spikes = np.asarray(spikes, dtype=np.float32)
            spike_sum = jnp.asarray(spikes.sum(axis=1, dtype=np.float64))
    weights = np.asarray(weights, dtype=np.float32)
    n_cells = spikes.shape[0]
    n_coefficients = design_matrix.shape[1]

    # Zero total exposure means no training coverage at all, so the rate is
    # unidentified and ``sum(spikes) / sum(weights)`` is 0/0. Return an
    # intercept-only model at the rate floor, which is exactly what a unit
    # with real exposure but no spikes gets from ``_newton_solve``'s cold start.
    # A small-but-positive exposure (a low-mass EM update) still fits normally.
    total_exposure = float(np.sum(weights, dtype=np.float64))
    # Nothing to fit: no exposure, or no cell (a prepared basis keeps its
    # exposure when no rate map is fit on it).
    if total_exposure <= 0.0 or n_cells == 0:
        coefficients = np.zeros((n_cells, n_coefficients))
        coefficients[:, 0] = np.log(rate_floor)
        return jnp.asarray(coefficients)
    warm_start = initial_coefficients is not None
    init = np.zeros((n_cells, n_coefficients))
    if warm_start:
        init = np.asarray(initial_coefficients, dtype=np.float64)
        if init.shape != (n_cells, n_coefficients):
            msg = "initial_coefficients shape does not match (n_cells, n_coefficients)"
            raise ValidationError(
                msg,
                expected=f"shape {(n_cells, n_coefficients)}",
                got=f"shape {init.shape}",
            )
        if not np.all(np.isfinite(init)):
            msg = "initial_coefficients must contain only finite values"
            raise ValidationError(msg)
        init = init.astype(np.float32).astype(np.float64)
    if penalty_matrix is None:
        ridge = np.full(n_coefficients, float(l2_penalty))
        ridge[0] = 0.0
        penalty_matrix = np.diag(ridge)

    def solve(
        spikes: np.ndarray | jax.Array,
        spike_sum: jax.Array,
        init: np.ndarray,
        dtype: type[np.floating],
    ) -> _NewtonState:
        """Fit cells with the sums over rows in ``dtype``."""
        design, counts, exposure, block_rows = _row_blocks(
            design_matrix.astype(dtype, copy=False),
            spikes.astype(dtype, copy=False),
            weights.astype(dtype, copy=False),
        )
        cells_per_chunk, hessian_rows = _hessian_layout(len(init), design)
        state = _newton_solve(
            design,
            counts,
            exposure,
            spike_sum,
            init,
            penalty_matrix,
            np.float64(total_exposure),
            np.float64(rate_floor),
            np.float64(GLM_GRADIENT_TOL),
            np.int32(
                GLM_MAX_NEWTON_STEPS if max_steps is None else operator.index(max_steps)
            ),
            warm_start=np.bool_(warm_start),
            block_rows=block_rows,
            cells_per_chunk=cells_per_chunk,
            hessian_rows=hessian_rows,
            solve_chunk=power_of_two_below(
                _GLM_SOLVE_CHUNK_BYTES // (8 * n_coefficients**2)
            ),
        )
        return cast(_NewtonState, state)

    with _float64_context():
        if _default_device_is_accelerator():
            # Repeats of the last cell bring their number to one of a few, so that
            # fits of other numbers of cells share the compiled solve.
            padding = padded_tile_count(n_cells) - n_cells
            if padding:
                chosen = np.pad(np.arange(n_cells), (0, padding), mode="edge")
                spikes, spike_sum = spikes[chosen], spike_sum[chosen]
                init = init[chosen]
        fit = solve(spikes, spike_sum, init, np.float32)
        if len(fit.singular) > n_cells:
            # On the host: on the device, a slice compiles for each number of cells.
            fit = jax.tree.map(
                lambda x: x[:n_cells] if x.ndim else x, jax.device_get(fit)
            )
        suspect = np.flatnonzero(np.asarray(fit.singular))
        if suspect.size:
            # The cells that stopped at a system that may be singular, again from
            # the start; few fits have one. Repeats of the last cell bring their
            # number to a power of two, so that few shapes compile.
            n_solved = padded_repair_count(suspect.size)
            chosen = np.pad(suspect, (0, n_solved - suspect.size), mode="edge")
            refit = solve(spikes[chosen], spike_sum[chosen], init[chosen], np.float64)
            fit = jax.tree.map(np.array, fit)  # writable copies
            for whole, part in zip(fit, jax.device_get(refit), strict=True):
                if whole.ndim:  # not the number of steps
                    whole[suspect] = part[: suspect.size]
    # On the device: the M-steps of an EM read nothing else of the fit back. Not
    # tied to the device of the inputs, or the coefficients could not be used with
    # arrays on another one.
    tied = getattr(fit.coefficients, "committed", False)  # a host copy has no device
    fitted = jnp.asarray(
        np.asarray(fit.coefficients) if tied else fit.coefficients,
        dtype=jnp.result_type(float),
    )
    if not warn_on_nonconvergence:
        return fitted
    fit = jax.device_get(fit)
    if np.any(fit.singular):
        cells = np.flatnonzero(fit.singular).tolist()
        warnings.warn(
            f"GLM Poisson regression had a singular Newton system for "
            f"{len(cells)} of {n_cells} cells (indices {cells[:20]}): the data "
            f"and the penalty do not determine some combinations of their "
            f"coefficients to float64 precision, e.g. a basis function without "
            f"weighted exposure when l2_penalty is 0. The fit left those "
            f"combinations near their starting values, which are arbitrary. A "
            f"stronger penalty (a larger l2_penalty, or a smaller "
            f"log_rate_prior_std) determines them.",
            NumericalWarning,
            stacklevel=user_stacklevel(),
        )

    # Judge convergence by the gradient inf-norm, and also warn when a fit
    # diverged to a non-finite loss or gradient (``NaN <= tol`` is ``False``).
    gradient_norm = np.max(np.abs(fit.gradient), axis=1)
    unconverged = ~(np.isfinite(fit.loss) & (gradient_norm <= GLM_CONVERGENCE_GRAD_TOL))
    if unconverged.any():
        worst = float(
            np.max(
                np.where(np.isfinite(gradient_norm), gradient_norm, np.inf)[unconverged]
            )
        )
        warnings.warn(
            f"GLM Poisson regression may not have converged for "
            f"{int(unconverged.sum())} of {n_cells} cells (indices "
            f"{np.flatnonzero(unconverged)[:20].tolist()}): largest final "
            f"gradient inf-norm {worst:.3e} vs tolerance "
            f"{GLM_CONVERGENCE_GRAD_TOL:.1e} (a non-finite gradient or loss means "
            f"the fit diverged). Place-field coefficients may be unreliable.",
            NumericalWarning,
            stacklevel=user_stacklevel(),
        )

    return fitted


def fit_poisson_regression(
    design_matrix: np.ndarray,
    spikes: np.ndarray,
    weights: np.ndarray,
    l2_penalty: float = 1e-7,
    *,
    penalty_matrix: np.ndarray | None = None,
    rate_floor: float = EPS,
) -> jax.Array:
    """Fit a weighted Poisson regression model for one cell.

    See :func:`fit_poisson_regressions`, which this calls with one cell.

    Parameters
    ----------
    design_matrix : np.ndarray, shape (n_time, n_coefficients)
        Design matrix; its first column is the intercept.
    spikes : np.ndarray, shape (n_time,)
        Event mass per row: the weighted spike counts from
        ``EncodingSupport.event_counts``, not multiplied by ``weights`` again.
    weights : np.ndarray, shape (n_time,)
        Per-row exposure weight.
    l2_penalty : float, optional
        Penalty on the sum of squared non-intercept coefficients against the
        total log likelihood, by default 1e-7. Ignored when ``penalty_matrix``
        is given.
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients), optional
        Symmetric positive semidefinite quadratic penalty matrix ``P`` for the
        penalty ``beta^T P beta``, by default None.
    rate_floor : float, optional
        Lower bound on the fitted rate, by default ``EPS``.

    Returns
    -------
    coefficients : jax.Array, shape (n_coefficients,)
        Fitted coefficients.
    """
    return fit_poisson_regressions(
        design_matrix,
        np.asarray(spikes)[None],
        weights,
        l2_penalty,
        penalty_matrix=penalty_matrix,
        rate_floor=rate_floor,
    )[0]


@dataclass(frozen=True, eq=False)
class PreparedRateMapBasis:
    """Cached spatial basis, position cells, and design matrices for repeated GLM fits.

    Iterative EM algorithms refit Poisson GLM rate maps many times on the same
    tracking trajectory and exposure while only the soft spike counts change.
    Precomputing the spline basis, position-cell assignment, cell exposure,
    design matrices, and prior penalty avoids rebuilding them each iteration.

    Attributes
    ----------
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        Fitted spatial basis.
    sample_cells : np.ndarray, shape (n_samples,)
        Position-cell index of each support sample (empty when exposure is empty).
    n_position_cells : int
        Number of position cells.
    cell_exposure : np.ndarray, shape (n_position_cells,)
        Weighted exposure summed into each position cell, in seconds.
    cell_weight : np.ndarray, shape (n_position_cells,)
        Summed weight of each position cell's samples that have exposure, in
        units of the largest such sample's weight (the number of those samples
        when all weights are equal).
    emission_design_matrix : jax.Array, shape (n_fit_rows, n_coefficients)
        Spline design evaluated at each occupied position cell (or interior bin
        centers when exposure is empty).
    emission_predict_matrix : jax.Array, shape (n_interior_bins, n_coefficients)
        Spline design evaluated at the interior place bin centers.
    l2_penalty : float
        Penalty on the squared non-intercept coefficients; 0.0, and unused,
        when ``penalty_matrix`` is given.
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients), optional
        Penalty matrix ``P`` of the smoothness prior, penalizing each map's
        ``beta^T P beta``, or None (default) for the ``l2_penalty`` ridge.
        Symmetric positive semidefinite: ``prepare_rate_map_basis`` checks it
        once, and ``fit_prepared_rate_maps`` uses it unchecked.
    """

    emission_design_info: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis"
    sample_cells: np.ndarray
    n_position_cells: int
    cell_exposure: np.ndarray
    cell_weight: np.ndarray
    emission_design_matrix: jax.Array
    emission_predict_matrix: jax.Array
    l2_penalty: float
    penalty_matrix: np.ndarray | None = None

    def coefficient_penalty(self, coefficients: np.ndarray) -> float:
        """Total coefficient penalty of the maps, as the fit subtracts it.

        Parameters
        ----------
        coefficients : np.ndarray, shape (n_maps, n_coefficients)
            Coefficients of each map.

        Returns
        -------
        penalty : float
            ``sum_k beta_k^T P beta_k`` with ``penalty_matrix``, otherwise
            ``l2_penalty`` times the sum of the squared non-intercept
            coefficients, in nats against the total log likelihood.
        """
        if self.penalty_matrix is None:
            return self.l2_penalty * float(
                np.sum(np.asarray(coefficients[:, 1:], dtype=np.float64) ** 2)
            )
        beta = np.asarray(coefficients, dtype=np.float64)
        return float(np.sum(beta * (beta @ self.penalty_matrix)))


def prepare_rate_map_basis(
    environment: Environment,
    place_bin_edges: np.ndarray,
    interior_place_bin_centers: jax.Array,
    encoding_positions: np.ndarray,
    exposure: np.ndarray,
    *,
    emission_knot_spacing: float,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    l2_penalty: float | None = None,
    log_rate_smoothness_length: float | None = None,
    log_rate_smoothness_std: float | None = None,
    rate_map_basis: RateMapBasis = "spline",
    n_rate_map_modes: int | None = None,
    sample_weights: np.ndarray | None = None,
) -> PreparedRateMapBasis:
    """Build and cache the spatial basis and position-cell aggregation once.

    Shared by the sorted-spikes GLM (one map per neuron) and the clusterless
    mark-mixture GLM and probe mixture (one map per mark component); see
    ``fit_sorted_spikes_glm_encoding_model`` for the basis and the log-rate
    prior. :func:`fit_prepared_rate_maps` then fits the maps from per-cell
    counts, repeatedly in an EM loop, with warm-started coefficients.

    The Poisson log likelihood ``sum_t [counts_t * log(rate(x_t)) - exposure_t *
    rate(x_t)]`` depends on position only through the rate, so samples in a
    small square cell share one rate, evaluated at their exposure-weighted mean
    position (the plain mean for a cell without exposure). On a track graph the
    cells are laid out along each edge from its first node, so they do not
    depend on the linear layout and never span two edges.

    Parameters
    ----------
    environment : Environment
        Environment whose track graph or grid defines the spline basis.
    place_bin_edges : np.ndarray, shape (n_edge_points, n_position_dims)
        Place-bin edge coordinates (``environment.place_bin_edges_``).
    interior_place_bin_centers : jax.Array, shape (n_interior_bins, n_position_dims)
        Centers of the interior place bins.
    encoding_positions : np.ndarray, shape (n_samples, n_position_dims)
        Position of each encoding sample; linear position on a track graph.
    exposure : np.ndarray, shape (n_samples,)
        Weighted exposure of each sample, in seconds.
    emission_knot_spacing : float
        Spacing of the spline knots in position units.
    log_rate_prior_std : float, optional
        Prior SD, in nats, of each map's log-rate deviation from its baseline,
        by default ``GLM_LOG_RATE_PRIOR_STD``. Ignored when ``l2_penalty`` is
        given.
    l2_penalty : float, optional
        Penalty on the squared non-intercept coefficients, by default None
        (derived from ``log_rate_prior_std``). Mutually exclusive with
        ``log_rate_smoothness_length``.
    log_rate_smoothness_length : float, optional
        Length scale ``ell``, in position units, of a Whittle-Matern smoothness
        prior on each map's log-rate, added to the ridge the fit uses without it, by
        default None (the ridge alone). The ridge, set by ``log_rate_prior_std``,
        pulls a map toward its baseline where no data constrain it; the
        Whittle-Matern term, with marginal SD ``log_rate_smoothness_std`` far from
        walls, correlates the log-rate over about ``sqrt(8 nu) * ell``
        (``nu = 2 - d / 2``: 3.5 ``ell`` in 1-D, 2.8 ``ell`` in 2-D); see
        :mod:`~non_local_detector.likelihoods.rate_map_prior`.
        Dense on a spline basis
        (:func:`~non_local_detector.likelihoods.rate_map_prior.log_rate_prior_smoothness_penalty`),
        diagonal on the eigenmodes
        (:func:`~non_local_detector.likelihoods.rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty`).
        Mutually exclusive with ``l2_penalty``.
    log_rate_smoothness_std : float, optional
        Marginal SD, in nats, of the Whittle-Matern term of the smoothness
        prior, by default None: ``log_rate_prior_std``. The ridge always uses
        ``log_rate_prior_std``. Needs a numeric ``log_rate_smoothness_length``.
    rate_map_basis : {"spline", "eigenmodes"}, optional
        The log-rate basis, by default ``"spline"``. ``"eigenmodes"`` uses the
        environment's smoothest graph-Laplacian eigenmodes (see
        ``EigenmodeBasis``) instead of the tensor-product spline, so maps do
        not smooth across walls; it needs an environment without a track graph.
    n_rate_map_modes : int, optional
        Number of eigenmode columns, the intercept included, by default None:
        as many as the spline basis at ``emission_knot_spacing`` has. Ignored
        for the spline basis.
    sample_weights : np.ndarray, shape (n_samples,), optional
        Dimensionless weight of each sample, the factor of ``exposure`` that
        is not time; only its ratios matter. By default None: 1 for every
        sample.

    Returns
    -------
    prepared : PreparedRateMapBasis
        Cached basis, cell assignment, cell exposure, design matrices, and penalty.
    """
    # Imported here: rate_map_prior imports the basis classes from this module.
    from non_local_detector.likelihoods.rate_map_prior import (
        rate_map_penalty_matrix,
        validate_penalty_options,
    )

    _validate_rate_map_basis(rate_map_basis, environment)
    n_rate_map_modes = validate_positive_int(
        "n_rate_map_modes", n_rate_map_modes, allow_none=True
    )
    if not emission_knot_spacing > 0:
        msg = "emission_knot_spacing must be positive"
        raise ValidationError(
            msg,
            expected="a spacing > 0, in position units",
            got=repr(emission_knot_spacing),
        )
    validate_penalty_options(
        l2_penalty,
        log_rate_smoothness_length,
        log_rate_smoothness_std=log_rate_smoothness_std,
    )
    # Define the spline on the environment, not on the tracking: interior bin
    # centers plus the physical edge extrema of each varying dimension, so the
    # natural-spline boundaries sit at the track ends. Bins the animal never
    # visited are then set by the penalty, near the map's baseline, instead
    # of a linear extrapolation of log-rate. A one-center dimension adds no
    # spline; a one-center grid is intercept-only.
    if environment.track_graph is not None:
        # Splines along the track's branches: one spline over linear position
        # would join segments that are only neighbors in edge_order.
        emission_design_info: TrackGraphBasis | TensorSplineBasis = (
            make_track_graph_basis(environment, knot_spacing=emission_knot_spacing)
        )
    else:
        basis_positions = np.asarray(interior_place_bin_centers)
        varying_dimensions = np.ptp(basis_positions, axis=0) > 0
        if np.any(varying_dimensions):
            boundary_positions = np.tile(basis_positions[0], (2, 1))
            boundary_positions[:, varying_dimensions] = np.vstack(
                (np.min(place_bin_edges, axis=0), np.max(place_bin_edges, axis=0))
            )[:, varying_dimensions]
            basis_positions = np.vstack((basis_positions, boundary_positions))
        # The basis keeps read-only copies, so it stays the fitted one if the
        # caller later changes the environment's arrays.
        emission_design_info = TensorSplineBasis(
            basis_positions=basis_positions,
            place_bin_edges=place_bin_edges,
            knot_spacing=emission_knot_spacing,
        )

    fit_edges = None
    if exposure.size:
        # The cells are bounded by the basis's actual knots, which can be closer
        # together than the requested spacing (an environment narrower than it).
        cell_size = _GLM_FIT_CELL_FRACTION * min(
            emission_knot_spacing,
            _narrowest_knot_interval(emission_design_info),
        )
        if isinstance(emission_design_info, TrackGraphBasis):
            linear = np.asarray(encoding_positions, dtype=float).reshape(-1)
            edge = emission_design_info.edge_index(linear)
            offset = linear - emission_design_info.edge_starts[edge]
            pos_arr = np.column_stack([offset, edge])
            region: np.ndarray | None = edge
        else:
            pos_arr = np.asarray(encoding_positions, dtype=float).reshape(
                len(exposure), -1
            )
            region = None
        key = np.floor(pos_arr / cell_size).astype(np.int64)
        if region is not None:
            key = np.column_stack([np.asarray(region, dtype=np.int64), key])
        _, cell = np.unique(key, axis=0, return_inverse=True)
        sample_cells = cell.ravel()
        n_position_cells = int(sample_cells.max()) + 1 if sample_cells.size else 0
        cell_exposure: np.ndarray = np.bincount(
            sample_cells, weights=exposure, minlength=n_position_cells
        )
        exposed_weight = np.where(
            exposure > 0, 1.0 if sample_weights is None else sample_weights, 0.0
        )
        cell_weight: np.ndarray = np.bincount(
            sample_cells, weights=exposed_weight, minlength=n_position_cells
        )
        # In units of the largest sample weight, so that multiplying every
        # weight by one constant changes no cell's weight.
        largest_weight = exposed_weight.max(initial=0.0)
        if largest_weight > 0:
            cell_weight = cell_weight / largest_weight
        weight = np.where(cell_exposure[sample_cells] > 0, exposure, 1.0)
        weight_sum = np.bincount(
            sample_cells, weights=weight, minlength=n_position_cells
        )
        mean_position = (
            np.stack(
                [
                    np.bincount(
                        sample_cells,
                        weights=weight * pos_arr[:, dim],
                        minlength=n_position_cells,
                    )
                    for dim in range(pos_arr.shape[1])
                ],
                axis=1,
            )
            / weight_sum[:, None]
        )
        if isinstance(emission_design_info, TrackGraphBasis):
            fit_edges = np.rint(mean_position[:, 1]).astype(int)
            fit_positions: np.ndarray = (
                emission_design_info.edge_starts[fit_edges] + mean_position[:, 0]
            )[:, None]
        else:
            fit_positions = mean_position
    else:
        sample_cells = np.zeros(0, dtype=np.int64)
        fit_positions = np.asarray(interior_place_bin_centers)
        n_position_cells = len(fit_positions)
        cell_exposure = np.zeros(n_position_cells)
        cell_weight = np.zeros(n_position_cells)

    if not isinstance(emission_design_info, TrackGraphBasis):
        # Support is checked where the fit evaluates the basis, not only at bin
        # centers: with knots closer than the bins, a column can vanish at every
        # center and still carry a field between them.
        emission_design_info = _select_supported_columns(
            emission_design_info,
            np.vstack(
                [np.asarray(interior_place_bin_centers), np.asarray(fit_positions)]
            ),
        )
    basis = _rate_map_basis_of(
        rate_map_basis,
        emission_design_info,
        environment,
        interior_place_bin_centers,
        n_rate_map_modes,
    )
    emission_predict_matrix = jnp.asarray(
        make_spline_predict_matrix(basis, interior_place_bin_centers)
    )
    penalty_matrix = None
    if log_rate_smoothness_length is not None:
        penalty_matrix = _validate_penalty_matrix(
            rate_map_penalty_matrix(
                basis,
                environment,
                np.asarray(emission_predict_matrix),
                log_rate_smoothness_length,
                log_rate_prior_std,
                log_rate_smoothness_std,
            ),
            int(emission_predict_matrix.shape[1]),
        )
        l2_penalty = 0.0
    elif l2_penalty is None:
        l2_penalty = log_rate_prior_l2_penalty(
            np.asarray(emission_predict_matrix), log_rate_prior_std
        )
    if fit_edges is None:
        emission_design_matrix = jnp.asarray(
            make_spline_predict_matrix(basis, fit_positions)
        )
    else:
        # A cell's mean position can round past its edge's end; with no gap
        # that is the next edge, so each cell keeps the edge it was built on.
        emission_design_matrix = jnp.asarray(
            cast(TrackGraphBasis, basis).design_matrix(fit_positions, edge=fit_edges)
        )
    return PreparedRateMapBasis(
        emission_design_info=basis,
        sample_cells=sample_cells,
        n_position_cells=n_position_cells,
        cell_exposure=cell_exposure,
        cell_weight=cell_weight,
        emission_design_matrix=emission_design_matrix,
        emission_predict_matrix=emission_predict_matrix,
        l2_penalty=float(l2_penalty),
        penalty_matrix=penalty_matrix,
    )


def fit_prepared_rate_maps(
    prepared: PreparedRateMapBasis,
    cell_event_counts: np.ndarray | jax.Array,
    *,
    initial_coefficients: np.ndarray | jax.Array | None = None,
    max_steps: int | None = None,
    warn_on_nonconvergence: bool = True,
) -> jax.Array:
    """Fit penalized Poisson GLM rate maps on a cached ``PreparedRateMapBasis``.

    Parameters
    ----------
    prepared : PreparedRateMapBasis
        Basis and position-cell exposure returned by :func:`prepare_rate_map_basis`.
    cell_event_counts : np.ndarray or jax.Array, shape (n_maps, n_position_cells)
        Weighted soft event counts summed into each position cell. A JAX
        array is not read back: the fit rounds it to float32 and sums each
        map's total on its device.
    initial_coefficients : np.ndarray or jax.Array, shape (n_maps, n_coefficients), optional
        Optional warm-start coefficients from a previous EM iteration.
    max_steps : int, optional
        Maximum damped Newton steps, by default ``GLM_MAX_NEWTON_STEPS``.
    warn_on_nonconvergence : bool, optional
        Whether to warn of maps whose final gradient exceeds
        ``GLM_CONVERGENCE_GRAD_TOL`` or that had a singular Newton system.

    Returns
    -------
    coefficients : jax.Array, shape (n_maps, n_coefficients)
        Fitted coefficients. ``glm_rates`` gives their rates: at the interior
        bin centers with ``prepared.emission_predict_matrix``, at the
        position cells with ``prepared.emission_design_matrix``.
    """
    # prepare_rate_map_basis checked the penalty matrix once.
    return _fit_poisson_regressions(
        prepared.emission_design_matrix,
        cell_event_counts,
        prepared.cell_exposure,
        prepared.l2_penalty,
        penalty_matrix=prepared.penalty_matrix,
        rate_floor=RATE_EPS_HZ,
        initial_coefficients=initial_coefficients,
        max_steps=max_steps,
        warn_on_nonconvergence=warn_on_nonconvergence,
    )


# A position cell counts as a training position for the rate caps when its
# samples' weights sum to at least this fraction of the fit's largest sample
# weight: half of one full-weight sample. Every cell of an unweighted or
# 0/1-masked fit that has exposure passes, while a cell seen only at weights
# far below the largest (as a posterior-weighted refit gives cells the state
# was rarely assigned to) does not, since the fit had effectively no data
# there. Multiplying every weight by one constant changes no cell.
MIN_TRAINING_CELL_WEIGHT = 0.5


def training_rate_caps(cell_rates: ArrayLike, cell_weight: ArrayLike) -> np.ndarray:
    """Each rate map's largest fitted rate over the training positions.

    A log-rate map is a basis expansion, so at positions the training data
    never reached (an unvisited region, an edge bin's center) it can
    extrapolate beyond any rate the data support. Clamping a map at this cap
    limits it to the range it reached over the training positions: the
    position cells whose samples' weights sum to at least
    ``MIN_TRAINING_CELL_WEIGHT`` times the fit's largest sample weight.

    Parameters
    ----------
    cell_rates : array_like, shape (n_position_cells, n_maps)
        Fitted rates in Hz at the fit's position cells, as :func:`glm_rates`
        returns them for ``PreparedRateMapBasis.emission_design_matrix``.
    cell_weight : array_like, shape (n_position_cells,)
        Summed weight of each position cell's samples that have exposure, in
        units of the largest sample weight
        (``PreparedRateMapBasis.cell_weight``).

    Returns
    -------
    rate_caps : np.ndarray, shape (n_maps,)
        Maximum of each map's rate over the training positions, in Hz and in
        ``cell_rates``' dtype; ``RATE_EPS_HZ``, the floor of every rate, when
        there is none.
    """
    trained = np.asarray(cell_weight) >= MIN_TRAINING_CELL_WEIGHT
    return cast(
        np.ndarray,
        np.max(np.asarray(cell_rates)[trained], axis=0, initial=RATE_EPS_HZ),
    )


class RateCapsKey(TypedDict, total=False):
    """The rate-cap key of mark-mixture encoding models.

    Every fit stores it; models stored by earlier versions lack it and decode
    without a cap, as they were fitted.
    """

    rate_caps: list[np.ndarray | None]


def capped_rates(rates: jax.Array, rate_caps: ArrayLike | None) -> jax.Array:
    """Clamp rates at ``rate_caps``; no clamp for None.

    A rate at or below its cap is returned unchanged, bit for bit.

    Parameters
    ----------
    rates : jax.Array, shape (n_rows, n_maps)
        Rates in Hz, as :func:`glm_rates` returns them.
    rate_caps : array_like or None, shape (n_maps,)
        Each map's cap in Hz (see :func:`training_rate_caps`); None for a
        model fit before caps were stored.

    Returns
    -------
    rates : jax.Array, shape (n_rows, n_maps)
    """
    if rate_caps is None:
        return rates
    return jnp.minimum(rates, jnp.asarray(rate_caps, dtype=rates.dtype))


def pad_rate_caps(rate_caps: ArrayLike | None, n_maps: int) -> np.ndarray | None:
    """Pad caps to ``n_maps`` with ``inf`` (no clamp) for padded maps.

    Parameters
    ----------
    rate_caps : array_like or None, shape (n_fitted_maps,)
        Caps of the fitted maps; None for a model fit before caps were stored.
    n_maps : int
        Padded number of maps, at least ``n_fitted_maps``.

    Returns
    -------
    rate_caps : np.ndarray or None, shape (n_maps,)
    """
    if rate_caps is None:
        return None
    caps = np.asarray(rate_caps)
    return np.concatenate([caps, np.full(n_maps - caps.size, np.inf, caps.dtype)])


def _select_log_rate_prior(
    environment: Environment,
    interior_place_bin_centers: jax.Array,
    encoding_positions: np.ndarray,
    event_counts: np.ndarray | Callable[[np.ndarray, int], np.ndarray],
    exposure: np.ndarray,
    *,
    emission_knot_spacing: float,
    log_rate_prior_std: float,
    l2_penalty: float | None,
    log_rate_smoothness_length: str,
    n_maps: int,
    rate_map_basis: RateMapBasis = "spline",
    n_rate_map_modes: int | None = None,
    log_rate_smoothness_std: float | None = None,
) -> tuple[float | None, float | None]:
    """Resolve ``log_rate_smoothness_length="reml"`` before a rate-map fit.

    Builds the fit's basis and position cells with ``prepare_rate_map_basis``
    and selects the prior with
    :func:`~non_local_detector.likelihoods.rate_map_prior.select_log_rate_prior`.
    Without a rate map above the rate floor there is no prior to select, and
    none is set.

    Parameters
    ----------
    environment : Environment
        The environment of the fit.
    interior_place_bin_centers : jax.Array, shape (n_interior_bins, n_position_dims)
        Centers of the interior place bins.
    encoding_positions : np.ndarray, shape (n_samples, n_position_dims)
        Position of each encoding sample; linear position on a track graph.
    event_counts : np.ndarray, shape (n_maps, n_samples), or callable
        Weighted events assigned to each sample, or a callable that sums
        them into position cells from ``(sample_cells, n_position_cells)``.
    exposure : np.ndarray, shape (n_samples,)
        Weighted exposure of each sample, in seconds.
    emission_knot_spacing : float
        Spacing of the spline knots in position units.
    log_rate_prior_std : float
        Scale of the prior on the SD, in nats.
    l2_penalty : float or None
        Must be None.
    log_rate_smoothness_length : str
        ``"reml"``.
    n_maps : int
        Number of rate maps.
    rate_map_basis : {"spline", "eigenmodes"}, optional
        The log-rate basis, by default ``"spline"``.
    n_rate_map_modes : int, optional
        Number of eigenmode columns, by default as many as the spline basis has.
    log_rate_smoothness_std : float, optional
        Must be None: the SD is selected.

    Returns
    -------
    log_rate_smoothness_length : float or None
        Selected length scale, in position units; None when ``n_maps`` is 0 or
        every map is at the rate floor.
    log_rate_smoothness_std : float or None
        Selected marginal SD of the Whittle-Matern term, in nats; None when
        ``n_maps`` is 0 or every map is at the rate floor.
    """
    # Imported here: rate_map_prior imports the basis classes from this module.
    from non_local_detector.likelihoods import rate_map_prior

    rate_map_prior.validate_penalty_options(
        l2_penalty,
        log_rate_smoothness_length,
        allow_reml=True,
        log_rate_smoothness_std=log_rate_smoothness_std,
    )
    if not n_maps:
        return None, None
    prepared = prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        interior_place_bin_centers,
        encoding_positions,
        exposure,
        emission_knot_spacing=emission_knot_spacing,
        rate_map_basis=rate_map_basis,
        n_rate_map_modes=n_rate_map_modes,
    )
    if callable(event_counts):
        cell_counts = event_counts(prepared.sample_cells, prepared.n_position_cells)
    else:
        cell_counts = np.stack(
            [
                np.bincount(
                    prepared.sample_cells,
                    weights=row,
                    minlength=prepared.n_position_cells,
                )
                for row in event_counts
            ]
        )
    selection = rate_map_prior.select_log_rate_prior(
        prepared, environment, cell_counts, log_rate_prior_std
    )
    if selection is None:
        return None, None
    return selection.log_rate_smoothness_length, selection.log_rate_smoothness_std


class _NeuronRateCaps(TypedDict, total=False):
    """Keys that encoding models stored by earlier versions lack."""

    rate_caps: np.ndarray


class SortedSpikesGLMEncodingModel(SortedSpikesEncodingModel, _NeuronRateCaps):
    """The encoding model ``fit_sorted_spikes_glm_encoding_model`` returns.

    Its keys are the encoding-model parameters of
    ``predict_sorted_spikes_glm_log_likelihood``, documented there. Every fit
    stores ``rate_caps``; a model stored without it decodes without a
    rate cap, as it was fitted.
    """

    coefficients: jax.Array
    emission_design_info: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis"
    no_spike_part_log_likelihood: jax.Array
    is_track_interior: np.ndarray


def fit_sorted_spikes_glm_encoding_model(
    position_time: ArrayLike,
    position: ArrayLike,
    spike_times: Sequence[ArrayLike],
    environment: Environment,
    weights: ArrayLike | None = None,
    *,
    emission_knot_spacing: float = np.sqrt(12.5) * 2,
    l2_penalty: float | None = None,
    disable_progress_bar: bool = False,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
    log_rate_smoothness_length: float | Literal["reml"] | None = None,
    log_rate_smoothness_std: float | None = None,
    encoding_time_range: ArrayLike | None = None,
    valid_position_intervals: ArrayLike | None = None,
    _encoding_support: EncodingSupport | None = None,
) -> SortedSpikesGLMEncodingModel:
    """Fit a GLM encoding model.

    The Poisson likelihood depends on position only through the basis, so the
    spike counts and exposure are summed over square position cells a sixteenth
    of ``emission_knot_spacing`` or of the spline's narrowest knot interval wide,
    whichever is smaller (on a track graph, along each edge), and
    the basis is evaluated at each cell's exposure-weighted mean position. The
    fit's cost then scales with the number of occupied cells, not with the
    number of tracking samples.

    Parameters
    ----------
    position_time : array_like, shape (n_time_position,)
        Time of each position sample, in seconds.
    position : array_like, shape (n_time_position, n_position_dims)
        Position samples.
    spike_times : sequence of array_like, each shape (n_spikes,)
        Spike times for each neuron.
    environment : Environment
        The fitted spatial environment. The extent of its place-bin edges
        (``place_bin_edges_``) sets the spline's boundaries and knots, and its
        interior bins (``is_track_interior_flat_``) are where the place fields
        are evaluated.
    weights : array_like, shape (n_time_position,), optional
        Sample weights for each position time point, by default None.
        If None, uniform weights are used.
    emission_knot_spacing : float, optional
        Requested spacing of the spline knots in position units, by default
        ``sqrt(12.5) * 2`` (about 7.07). Without a track graph, the knots split
        each varying dimension's place-bin-edge extent into
        ``ceil(extent / emission_knot_spacing) - 1`` equal intervals, so they
        end up farther apart than requested: at the default, 10.5 apart over a
        21-unit extent and 7.14 apart over 100 units. An extent of at most
        twice the spacing gets a single knot at its midpoint. On a track
        graph, each branch of length ``L`` is split into
        ``ceil(L / emission_knot_spacing)`` equal intervals (at least three on
        a closed loop), so the spacing along a branch is at most the request.
    l2_penalty : float, optional
        Penalty on the sum of squared spline (non-intercept) coefficients, in
        nats against the total log likelihood: a ``Normal(0, 1 / (2 *
        l2_penalty))`` prior on each coefficient. It does not scale with the
        recording length. By default None, which derives it from
        ``log_rate_prior_std`` with ``log_rate_prior_l2_penalty``; a value
        overrides ``log_rate_prior_std``.
    disable_progress_bar : bool, optional
        Stored in the encoding model for prediction's progress bars; the fit
        has none. By default False.
    log_rate_prior_std : float, optional
        Prior SD, in nats, of each neuron's log-rate deviation from its
        baseline across the interior bins, by default
        ``GLM_LOG_RATE_PRIOR_STD`` (2.0: three SDs span a peak-to-baseline
        ratio of ``exp(6)``, about 400). Ignored when ``l2_penalty`` is
        given.
    log_rate_smoothness_length : float, optional
        Length scale ``ell``, in position units, of a Whittle-Matern smoothness
        prior on each neuron's log-rate map, added to the ridge the fit uses without
        it, by default None (the ridge alone). The ridge, set by
        ``log_rate_prior_std``, pulls a map toward its baseline where no data
        constrain it; the Whittle-Matern term, with marginal SD
        ``log_rate_smoothness_std`` far from walls, correlates the log-rate over
        about ``sqrt(8 nu) * ell`` (``nu = 2 - d / 2``: 3.5 ``ell`` in 1-D, 2.8
        ``ell`` in 2-D); see
        :mod:`~non_local_detector.likelihoods.rate_map_prior`.
        ``"reml"`` selects ``ell`` and ``log_rate_smoothness_std`` together by restricted maximum
        likelihood, pooled over neurons, with ``log_rate_prior_std`` the scale
        of an exponential prior on that SD (see
        :func:`~non_local_detector.likelihoods.rate_map_prior.select_log_rate_prior`);
        the fit is then the one at the selected values, which are logged.
        Mutually exclusive with ``l2_penalty``.
    log_rate_smoothness_std : float, optional
        Marginal SD, in nats, of the Whittle-Matern term of the smoothness
        prior, by default None: ``log_rate_prior_std``. The ridge always uses
        ``log_rate_prior_std``. Needs a numeric ``log_rate_smoothness_length``.
    encoding_time_range : array_like, shape (2,), optional
        Acquisition start/stop in seconds, replacing the outer bounds of the
        encoding support. A range inside the samples clips it, using the
        original interpolation basis; a range past them extends it, holding
        position at the first or last sample. Uniform samples otherwise include
        endpoint half-cells; a singleton requires explicit bounds or a tracking
        interval.
    valid_position_intervals : array_like, shape (n_intervals, 2), optional
        Ordered, non-overlapping continuous tracking intervals in seconds.
        Required for irregular timestamps; each interval needs a finite sample.
        Positions are held at segment endpoints and NaN rows split support.
    _encoding_support : EncodingSupport, optional
        Internal: the detector's precomputed encoding support. Direct callers
        omit it and the support is built from the other arguments.

    Returns
    -------
    encoding_model : SortedSpikesGLMEncodingModel
        Keyword arguments for ``predict_sorted_spikes_glm_log_likelihood``,
        with the entries below.

        algorithm : str
            ``"sorted_spikes_glm"``.
        coefficients : jax.Array, shape (n_neurons, n_coefficients)
            Fitted coefficients for each neuron.
        emission_design_info : TrackGraphBasis or TensorSplineBasis
            The spline basis, or on a track graph the basis along the track.
        place_fields : jax.Array, shape (n_neurons, n_bins)
            Spatial firing rates in Hz for each neuron, clamped at
            ``rate_caps``.
        rate_caps : np.ndarray, shape (n_neurons,)
            Each neuron's largest fitted rate in Hz over the fit's training
            positions, the position cells whose samples' weights sum to at
            least half the largest sample weight. Every rate the model
            reports is clamped at it, so a place field does not extrapolate
            above the range its data reached where the animal never went.
        no_spike_part_log_likelihood : jax.Array, shape (n_bins,)
            Sum of (clamped) Hz rates across neurons; multiply by duration
            before scoring.
        is_track_interior : jax.Array, shape (n_bins,)
            Boolean array indicating track interior.
        disable_progress_bar : bool
            If True, suppresses the progress bar display.
        rate_units : str
            ``"Hz"``.
        encoding_exposure_seconds : float
            Weighted encoding occupancy time in seconds.
    """
    position_time = as_array(position_time)
    spike_times = as_arrays(spike_times)
    support, weights, exposure_weights, position = prepare_encoding_support(
        position_time,
        position,
        weights,
        encoding_time_range=encoding_time_range,
        valid_position_intervals=valid_position_intervals,
        _encoding_support=_encoding_support,
    )
    warn_if_no_encoding_exposure(
        exposure_weights, "Sorted-spikes GLM", clusterless=False
    )
    # Use position_time directly so spike counts, design matrix, and
    # weights all share the same time grid.

    is_track_interior = environment.is_track_interior_flat_
    interior_place_bin_centers = jnp.asarray(
        environment.place_bin_centers_[is_track_interior]
    )

    # The spline is defined on the track's 1-D bin edges, as the KDE fits and
    # the prediction path use linear position.
    encoding_positions = environment.decoding_position(position[support.indices])
    event_counts = _spike_cell_counts(support, spike_times, weights)
    if isinstance(log_rate_smoothness_length, str):
        log_rate_smoothness_length, log_rate_smoothness_std = _select_log_rate_prior(
            environment,
            interior_place_bin_centers,
            encoding_positions,
            event_counts,
            exposure_weights[support.indices],
            emission_knot_spacing=emission_knot_spacing,
            log_rate_prior_std=log_rate_prior_std,
            l2_penalty=l2_penalty,
            log_rate_smoothness_length=log_rate_smoothness_length,
            n_maps=len(spike_times),
            log_rate_smoothness_std=log_rate_smoothness_std,
        )
    prepared = prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        interior_place_bin_centers,
        encoding_positions,
        exposure_weights[support.indices],
        emission_knot_spacing=emission_knot_spacing,
        log_rate_prior_std=log_rate_prior_std,
        l2_penalty=l2_penalty,
        log_rate_smoothness_length=log_rate_smoothness_length,
        log_rate_smoothness_std=log_rate_smoothness_std,
        sample_weights=weights[support.indices],
    )
    emission_design_info = prepared.emission_design_info
    coefficients = fit_prepared_rate_maps(
        prepared, event_counts(prepared.sample_cells, prepared.n_position_cells)
    )
    interior_rates = glm_rates(prepared.emission_predict_matrix, coefficients)
    # Each neuron's map is clamped at its largest rate over the training
    # positions, so no map extrapolates above it where the fit had no data.
    rate_caps = training_rate_caps(
        glm_rates(prepared.emission_design_matrix, coefficients),
        prepared.cell_weight,
    )
    interior_rates = capped_rates(interior_rates, rate_caps)
    place_fields = (
        jnp.zeros((len(spike_times), is_track_interior.shape[0]))
        .at[:, is_track_interior]
        .set(interior_rates.T)
    )
    no_spike_part_log_likelihood = jnp.sum(place_fields, axis=0)

    return {
        "algorithm": "sorted_spikes_glm",
        "environment": environment,
        "environment_grid": environment_grid_fingerprint(environment),
        "coefficients": coefficients,
        # The sorted-spikes fit always uses the spline basis.
        "emission_design_info": cast(
            "TrackGraphBasis | TensorSplineBasis", emission_design_info
        ),
        "place_fields": place_fields,
        "rate_caps": rate_caps,
        "no_spike_part_log_likelihood": no_spike_part_log_likelihood,
        "is_track_interior": is_track_interior,
        "disable_progress_bar": disable_progress_bar,
        "rate_units": "Hz",
        "encoding_exposure_seconds": float(exposure_weights.sum()),
    }


@requires_time_edges
def predict_sorted_spikes_glm_log_likelihood(
    position_time: ArrayLike | None,
    position: ArrayLike | None,
    spike_times: Sequence[ArrayLike],
    *,
    environment: Environment,
    coefficients: jax.Array,
    emission_design_info: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    place_fields: jax.Array,
    no_spike_part_log_likelihood: jax.Array,
    is_track_interior: jax.Array,
    rate_caps: np.ndarray | None = None,
    disable_progress_bar: bool = False,
    is_local: bool = False,
    row_slice: slice | None = None,
    time_edges: np.ndarray,
    algorithm: str | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    rate_units: str = "Hz",
    encoding_exposure_seconds: float | None = None,  # noqa: ARG001 -- shared likelihood-algorithm signature
    environment_grid: dict[str, Any] | None = None,
    _spike_time_order: SpikeTimeOrder | None = None,
    _time_grid: _DecodeTimeGrid | None = None,
) -> jax.Array:
    """Predict the log likelihood of spikes given a fitted GLM encoding model.

    Calculates the log likelihood of observing the given spike times under
    either a non-local (over spatial bins) or local (at the animal's current
    position) GLM model.

    Parameters
    ----------
    position_time : array_like or None, shape (n_time_position,)
        Timestamps corresponding to the position data.
        May be None when ``is_local`` is False.
    position : array_like or None, shape (n_time_position, n_position_dims)
        Position data of the animal.
        May be None when ``is_local`` is False.
    spike_times : sequence of array_like, each shape (n_spikes,)
        List where each element is an array of spike times for a single neuron.
    environment : Environment
        The spatial environment object containing track geometry information.
    coefficients : jax.Array, shape (n_neurons, n_coefficients)
        Fitted GLM coefficients for each neuron.
    emission_design_info : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The encoding fit's basis (a ``TensorSplineBasis``, or a
        ``TrackGraphBasis`` on a track graph), needed for prediction. The
        sorted-spikes fit never stores an ``EigenmodeBasis``; prediction
        accepts one because the clusterless GLMs share this key.
    place_fields : jax.Array, shape (n_neurons, n_position_bins)
        Expected firing rate in Hz for each neuron in each position bin, derived
        from the fitted GLM (`exp(predict_matrix @ coefficients)`, clamped at
        ``rate_caps``).
    no_spike_part_log_likelihood : jax.Array, shape (n_position_bins,)
        Sum of Hz rates across neurons (`sum(place_fields)`), despite the
        historical key name. Multiply by bin duration and subtract to score
        no spikes.
    is_track_interior : jax.Array, shape (n_position_bins,)
        Boolean array indicating which position bins are part of the valid
        track area.
    rate_caps : np.ndarray, shape (n_neurons,), optional
        In Hz, from the fit: the Local state's rates at the animal's position
        are clamped at them (``place_fields`` already are). By default None,
        as models fit before caps were stored have it: no clamp.
    disable_progress_bar : bool, optional
        If True, suppresses the progress bar display. By default False.
    is_local : bool, optional
        If True, compute the log likelihood only at the animal's current
        interpolated position (local decoding); positions outside the track
        are moved to the nearest interior bin center so the spline is never
        extrapolated. If False, compute the log likelihood across all
        position bins (non-local decoding). By default False.
    row_slice : slice | None, optional
        Contiguous range of output rows to compute, by default None (all rows).
        ``time_edges`` always stay the FULL decoding edges, so spikes are binned
        against them and only those owned by the requested rows are counted; the
        result equals the full-time result sliced by ``row_slice``.
    time_edges : np.ndarray, shape (n_bins + 1,)
        Decoding bin edges.
    algorithm : str, optional
        The algorithm the fit recorded. Accepted so the encoding dictionary
        can be passed as keywords; unused.
    rate_units : str, default="Hz", keyword-only
        Rate units recorded by the encoding fit; anything other than ``"Hz"``
        raises ``ValidationError`` (refit legacy encoding models).
    encoding_exposure_seconds : float, optional, keyword-only
        Weighted encoding occupancy time in seconds, recorded by the fit.
        Accepted so the encoding dictionary can be passed as keywords; unused.
    environment_grid : dict | None, optional
        The fit's record of the environment's grid (see
        ``environment_grid_fingerprint``), by default None, which skips the
        check (a model fitted before the grid was recorded). Prediction raises
        if the environment has since been refit to another grid.
    _spike_time_order : SpikeTimeOrder | None, optional
        Internal ordering preparation that a detector prediction shares across
        observation states and chunks. Direct callers omit it; the spike-time
        ordering is then verified on this call.
    _time_grid : _DecodeTimeGrid, optional
        Internal prepared decode grid shared across a detector's states and
        chunks; direct callers omit it.

    Returns
    -------
    log_likelihood : jax.Array, shape (n_rows, n_interior_bins) or (n_rows, 1)
        Non-local or local (``is_local``) log likelihood, respectively; the
        non-local columns are the interior bins only. ``n_rows`` is ``n_bins``
        unless ``row_slice`` is given.
    """
    validate_encoding_contract(rate_units, environment, environment_grid)
    rows = prepare_decode_rows(time_edges, row_slice, _time_grid, _spike_time_order)
    spike_times = as_arrays(spike_times)
    validate_population_lengths(
        "neuron",
        spike_times=spike_times,
        coefficients=coefficients,
        place_fields=place_fields,
    )
    if rate_caps is not None:
        # Any other shape would broadcast over the neurons in the Local kernel.
        rate_caps = np.asarray(rate_caps)
        if rate_caps.shape != (len(spike_times),):
            msg = "rate_caps must hold one cap per neuron"
            raise ValidationError(
                msg,
                expected=f"shape ({len(spike_times)},)",
                got=f"shape {rate_caps.shape}",
                hint=(
                    "Pass the rate_caps the fit stored, or None for a model fit "
                    "before caps were stored."
                ),
            )
    durations = rows.durations()
    row_time = decode_bin_centers(rows.time_edges, rows.start, rows.stop)

    if is_local:
        # Need to interpolate position
        # The natural spline extrapolates log-rate linearly past its boundary
        # knots (the track-graph basis reads the nearest edge end); off-track
        # positions read the nearest interior bin instead.
        position_time, position = require_position(
            position_time, position, "local sorted-spikes GLM likelihood"
        )
        position = position if position.ndim > 1 else position[:, np.newaxis]
        interpolated_position = snap_off_track_positions(
            get_position_at_time(position_time, position, row_time, environment),
            environment,
        )
        coefficients = jnp.asarray(coefficients)
        caps = None if rate_caps is None else jnp.asarray(rate_caps)
        # A tensor basis evaluates every spline column, then selects the fit's.
        n_basis_columns = (
            emission_design_info.design_fingerprint.shape[1]
            if isinstance(emission_design_info, TensorSplineBasis)
            else coefficients.shape[1]
        )

        def evaluate(start: int, stop: int) -> jax.Array:
            block = slice(start - rows.start, stop - rows.start)
            counts = spike_counts_matrix(
                spike_times,
                rows.time_edges,
                "Local Likelihood",
                disable_progress_bar=True,
                row_slice=slice(start, stop),
                _spike_time_order=rows.spike_time_order,
            )
            return cast(
                jax.Array,
                _local_glm_log_likelihood(
                    make_spline_predict_matrix(
                        emission_design_info, interpolated_position[block]
                    ),
                    coefficients,
                    jnp.asarray(counts),
                    jnp.asarray(durations[block]),
                    caps,
                ),
            )

        log_likelihood = concatenate_row_blocks(
            rows.start,
            rows.stop,
            len(spike_times),
            evaluate,
            "Local Likelihood",
            disable_progress_bar=disable_progress_bar,
            # A block holds a float64 (rows, basis columns) design as well as
            # the (rows, neurons) counts; in 2-D the basis is often wider.
            block_rows=_count_block_rows(max(len(spike_times), n_basis_columns)),
        )[:, None]
    else:
        log_likelihood = blocked_nonlocal_poisson_log_likelihood(
            spike_times,
            rows.time_edges,
            rows.start,
            rows.stop,
            jnp.asarray(place_fields)[:, is_track_interior],
            jnp.asarray(durations),
            no_spike_part_log_likelihood[is_track_interior],
            disable_progress_bar=disable_progress_bar,
            _spike_time_order=rows.spike_time_order,
        )

    return log_likelihood
