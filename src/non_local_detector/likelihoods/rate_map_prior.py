r"""Smoothness priors on GLM log-rate maps.

A Whittle-Matern Gaussian-process prior on a rate map's log-rate deviation
``f`` from its baseline (the unpenalized intercept), as a quadratic penalty
``beta^T P beta`` on the basis coefficients. It is the stochastic partial
differential equation prior of order ``alpha = 2``, ``(kappa^2 - Delta) f``
being white noise, with ``kappa = 1 / ell`` and smoothness ``nu = 2 - d / 2``
in ``d`` dimensions. Its negative log density is

.. math::

    \frac{\Gamma(2 - d/2)}{2 (4\pi)^{d/2} \sigma^2}
    \int_\Omega \left(\ell^{-d} f^2 + 2 \ell^{2-d} \|\nabla f\|^2
    + \ell^{4-d} (\Delta f)^2\right) dx

over the environment's interior ``Omega``. Far from its boundary, ``f`` has
marginal SD ``sigma`` and the Matern correlation of smoothness ``nu`` and range
parameter ``ell``: the correlation falls to about 0.13 at ``sqrt(8 nu) * ell``
(``3.5 ell`` in 1-D, ``2.8 ell`` in 2-D). The integral has no boundary term, so
near walls and track ends, in corners and in corridors narrower than ``ell``
the marginal SD is larger than ``sigma``.

The fits add this to the ridge they use without it
(``log_rate_prior_l2_penalty`` from ``log_rate_prior_std``), with ``sigma =
log_rate_smoothness_std`` (by default ``log_rate_prior_std``). The precisions
add, so the combined prior's SD is below either term's. The Whittle-Matern
term alone extends nearby fields smoothly into bins no data constrain; the
ridge pulls them back toward the map's baseline.

On a spline basis (``TensorSplineBasis``, ``TrackGraphBasis``) the penalty is
dense, integrated with the spline's exact derivatives. On the graph-Laplacian
eigenmodes (``EigenmodeBasis``) it is diagonal in the eigenvalues.
``rate_map_penalty_matrix`` picks the form for a basis;
``prepare_rate_map_basis`` in ``sorted_spikes_glm`` uses it when
``log_rate_smoothness_length`` is set.

``select_log_rate_prior`` chooses ``ell`` and ``sigma`` together by restricted
maximum likelihood (a Laplace approximation, pooled over maps), with the ridge
fixed and a weak exponential prior on ``sigma``. The encoding fits take
``log_rate_smoothness_length="reml"`` for it.
"""

import logging
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any, Literal, NamedTuple

import numpy as np
import scipy.optimize
from patsy import build_design_matrices
from scipy.special import gamma as scipy_gamma

from non_local_detector._warnings import user_stacklevel
from non_local_detector.environment import Environment
from non_local_detector.exceptions import NumericalWarning, ValidationError
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.diffusion import environment_graph
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    EigenmodeBasis,
    PreparedRateMapBasis,
    TensorSplineBasis,
    TrackGraphBasis,
    _eigenmode_eigenbasis,
    _fit_poisson_regressions,
    _narrowest_knot_interval,
    _spline_inner_knots,
    _validate_log_rate_prior_std,
    log_rate_prior_l2_penalty,
    poisson_log_likelihood_and_hessian,
)

logger = logging.getLogger(__name__)

# ``log_rate_smoothness_length`` value that selects the prior by REML.
REML: Literal["reml"] = "reml"


def validate_smoothness_length(value: Any) -> float:
    """Validate a positive finite spatial smoothness length scale.

    Parameters
    ----------
    value : Any
        A real (integer or floating) scalar: a Python or NumPy number, or a
        0-d NumPy or JAX array. Booleans are refused.

    Returns
    -------
    length : float
    """
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in "iuf":
        msg = "log_rate_smoothness_length must be a positive, finite length scale"
        raise ValidationError(
            msg,
            expected="a float > 0 (position units)",
            got=repr(value),
        )
    ell = float(array)
    if not (np.isfinite(ell) and ell > 0.0):
        msg = "log_rate_smoothness_length must be a positive, finite length scale"
        raise ValidationError(
            msg,
            expected="a float > 0 (position units)",
            got=repr(value),
        )
    return ell


def is_reml(log_rate_smoothness_length: Any) -> bool:
    """Whether ``log_rate_smoothness_length`` asks for REML selection.

    Parameters
    ----------
    log_rate_smoothness_length : Any
        The option's value.

    Returns
    -------
    reml : bool
    """
    return isinstance(log_rate_smoothness_length, str) and (
        log_rate_smoothness_length == REML
    )


def validate_penalty_options(
    l2_penalty: float | None,
    log_rate_smoothness_length: float | str | None,
    *,
    allow_reml: bool = False,
    log_rate_smoothness_std: float | None = None,
) -> None:
    """Refuse both penalties at once and check the smoothness options.

    Parameters
    ----------
    l2_penalty : float or None
        The ridge penalty option.
    log_rate_smoothness_length : float, "reml" or None
        The smoothness prior's length scale option.
    allow_reml : bool, optional
        Whether ``"reml"`` is accepted, by default False.
    log_rate_smoothness_std : float or None, optional
        The Whittle-Matern term's SD option, by default None.
    """
    if l2_penalty is not None and log_rate_smoothness_length is not None:
        msg = "l2_penalty and log_rate_smoothness_length cannot both be set"
        raise ValidationError(
            msg,
            expected="at most one of l2_penalty or log_rate_smoothness_length",
            got=(
                f"l2_penalty={l2_penalty!r}, "
                f"log_rate_smoothness_length={log_rate_smoothness_length!r}"
            ),
            hint=(
                "Pass log_rate_smoothness_length with log_rate_prior_std for a "
                "spatial smoothness prior, or l2_penalty alone for a diagonal ridge."
            ),
        )
    if log_rate_smoothness_length is not None and not (
        allow_reml and is_reml(log_rate_smoothness_length)
    ):
        validate_smoothness_length(log_rate_smoothness_length)
    if log_rate_smoothness_std is not None:
        if log_rate_smoothness_length is None or is_reml(log_rate_smoothness_length):
            msg = "log_rate_smoothness_std needs a numeric log_rate_smoothness_length"
            raise ValidationError(
                msg,
                got=(
                    f"log_rate_smoothness_length={log_rate_smoothness_length!r}, "
                    f"log_rate_smoothness_std={log_rate_smoothness_std!r}"
                ),
                hint='With "reml" the SD is selected; leave log_rate_smoothness_std unset.',
            )
        if not (np.isfinite(log_rate_smoothness_std) and log_rate_smoothness_std > 0):
            msg = (
                "log_rate_smoothness_std must be a positive, finite standard deviation"
            )
            raise ValidationError(
                msg,
                expected="a float > 0 (nats of log-rate)",
                got=repr(log_rate_smoothness_std),
            )


def _check_n_dims(n_dims: int) -> None:
    """Refuse a prior in more than three dimensions."""
    if n_dims > 3:
        msg = (
            "Whittle-Matern smoothness penalty is only defined for spatial "
            "dimensions 1, 2, or 3"
        )
        raise ValidationError(
            msg,
            expected="1 <= n_varying_dims <= 3",
            got=f"{n_dims} varying spatial dimensions",
        )


def _whittle_matern_scale(n_dims: int, log_rate_prior_std: float) -> float:
    """Return the prior's constant, ``Gamma(2 - d/2) / (2 (4 pi)^(d/2) sigma^2)``.

    Parameters
    ----------
    n_dims : int
        Number of varying spatial dimensions ``d``, 1 to 3.
    log_rate_prior_std : float
        Marginal prior SD ``sigma`` of the log-rate deviation, in nats.

    Returns
    -------
    scale : float
    """
    return float(scipy_gamma(2.0 - 0.5 * n_dims)) / float(
        2.0 * ((4.0 * np.pi) ** (0.5 * n_dims)) * (float(log_rate_prior_std) ** 2)
    )


# Exact integration of piecewise cubics. Within a knot cell every spline column
# is a polynomial of degree at most 3 in each coordinate, so its values at 4 nodes
# per axis give its monomial coefficients exactly, and the integrands of the prior
# (degree at most 6 per axis) integrate exactly against the cell's moments.
_N_NODES = 4
_NODES = np.cos(np.pi * (np.arange(_N_NODES) + 0.5) / _N_NODES)  # Chebyshev, in (-1, 1)
_FROM_NODES = np.linalg.inv(np.vander(_NODES, _N_NODES, increasing=True))
_DERIVATIVE = np.diag(np.arange(1.0, _N_NODES), k=1)  # d/du on monomial coefficients
_N_MOMENTS = 2 * _N_NODES - 1
# Bounds the (cells, nodes, coefficients) design block evaluated at once.
_MAX_BLOCK_VALUES = 2**24


def _interval_moments(
    lower: np.ndarray, upper: np.ndarray, center: np.ndarray, half_width: np.ndarray
) -> np.ndarray:
    """``int_lower^upper ((x - center) / half_width)^p dx`` for ``p = 0, ..., 6``.

    Parameters
    ----------
    lower, upper, center, half_width : np.ndarray
        Broadcastable arrays; ``upper >= lower``.

    Returns
    -------
    moments : np.ndarray, shape (..., 7)
    """
    power = np.arange(_N_MOMENTS) + 1
    u_lower = ((lower - center) / half_width)[..., np.newaxis]
    u_upper = ((upper - center) / half_width)[..., np.newaxis]
    return np.asarray(
        half_width[..., np.newaxis] * (u_upper**power - u_lower**power) / power
    )


def _cell_kernels(
    moments: np.ndarray,
    half_widths: np.ndarray,
    weight_sets: Sequence[tuple[float, float, float]],
    scale: float,
) -> list[np.ndarray]:
    """Quadratic forms of the prior's integrand in each cell's nodal values.

    Parameters
    ----------
    moments : np.ndarray, shape (n_cells, 7, ..., 7)
        Moments of the cell's integration region (one axis of 7 per dimension)
        in the cell's local coordinates ``u = (x - center) / half_width``.
    half_widths : np.ndarray, shape (n_cells, n_dims)
        Half-widths of each cell along each axis.
    weight_sets : sequence of (float, float, float)
        Weights of the integrals of ``f^2``, ``|grad f|^2`` and
        ``(Delta f)^2``: ``(ell^-d, 2 ell^(2-d), ell^(4-d))`` for the prior.
    scale : float
        Factor on every weighted sum, the prior's constant.

    Returns
    -------
    kernels : list of np.ndarray, each shape (n_cells, 4**n_dims, 4**n_dims)
        One per weight set: ``values^T kernel values`` is the weighted
        integral over the cell's region of the polynomial taking ``values``
        at the cell's nodes.
    """
    n_dims = half_widths.shape[1]
    powers = np.array(list(product(range(_N_NODES), repeat=n_dims)))
    summed = powers[:, np.newaxis, :] + powers[np.newaxis, :, :]
    gram = moments[(slice(None), *(summed[..., k] for k in range(n_dims)))]
    identity = np.eye(_N_NODES)
    from_nodes: np.ndarray = _FROM_NODES
    derivatives = []
    for axis in range(n_dims):
        factors = [identity] * n_dims
        factors[axis] = _DERIVATIVE
        operator: np.ndarray = factors[0]
        for factor in factors[1:]:
            operator = np.kron(operator, factor)
        derivatives.append(operator)
    for _ in range(n_dims - 1):
        from_nodes = np.kron(from_nodes, _FROM_NODES)
    inverse_squares = half_widths**-2.0  # (n_cells, n_dims)
    gradient = sum(
        inverse_squares[:, axis, np.newaxis, np.newaxis]
        * np.einsum("ji,cjk,kl->cil", operator, gram, operator)
        for axis, operator in enumerate(derivatives)
    )
    laplacian = sum(
        inverse_squares[:, axis, np.newaxis, np.newaxis] * (operator @ operator)
        for axis, operator in enumerate(derivatives)
    )
    curvature = np.einsum("cji,cjk,ckl->cil", laplacian, gram, laplacian)
    return [
        np.asarray(
            np.einsum(
                "ji,cjk,kl->cil",
                from_nodes,
                scale * (w0 * gram + w1 * gradient + w2 * curvature),
                from_nodes,
            )
        )
        for w0, w1, w2 in weight_sets
    ]


def _integrate_prior(
    half_widths: np.ndarray,
    moments: np.ndarray,
    cell_values: Callable[[np.ndarray], np.ndarray],
    n_coefficients: int,
    weight_sets: Sequence[tuple[float, float, float]],
    scale: float,
) -> list[np.ndarray]:
    """Sum the prior's integral over cells into penalties on the coefficients.

    Parameters
    ----------
    half_widths : np.ndarray, shape (n_cells, n_dims)
        Half-widths of each cell along each axis.
    moments : np.ndarray, shape (n_cells, 7, ..., 7)
        Moments of each cell's integration region; see ``_cell_kernels``.
    cell_values : callable
        Takes cell indices, shape (n_block,), and returns the non-intercept
        basis columns at those cells' nodes, shape (n_block, 4**n_dims,
        n_coefficients - 1).
    n_coefficients : int
        Number of basis columns, the intercept included.
    weight_sets : sequence of (float, float, float)
        See ``_cell_kernels``.
    scale : float
        See ``_cell_kernels``.

    Returns
    -------
    penalties : list of np.ndarray, each shape (n_coefficients, n_coefficients)
        One per weight set, zero in the intercept's row and column.
    """
    n_cells, n_dims = half_widths.shape
    penalties = [np.zeros((n_coefficients, n_coefficients)) for _ in weight_sets]
    n_nodes = _N_NODES**n_dims
    block = max(1, _MAX_BLOCK_VALUES // (n_nodes * n_coefficients))
    for start in range(0, n_cells, block):
        cells = np.arange(start, min(start + block, n_cells))
        values = cell_values(cells)
        for penalty, kernels in zip(
            penalties,
            _cell_kernels(moments[cells], half_widths[cells], weight_sets, scale),
            strict=True,
        ):
            # kernel = R^T R with R = sqrt(eigenvalues) U^T, so the sum stays
            # positive semidefinite in floating point.
            eigenvalues, eigenvectors = np.linalg.eigh(
                0.5 * (kernels + np.swapaxes(kernels, 1, 2))
            )
            factors = np.sqrt(np.clip(eigenvalues, 0.0, None))[
                :, :, np.newaxis
            ] * np.swapaxes(eigenvectors, 1, 2)
            weighted = (factors @ values).reshape(-1, n_coefficients - 1)
            penalty[1:, 1:] += weighted.T @ weighted
    for penalty in penalties:
        penalty[1:, 1:] = 0.5 * (penalty[1:, 1:] + penalty[1:, 1:].T)
    return penalties


def _tensor_spline_prior(
    environment: Environment,
    basis: TensorSplineBasis,
    weight_sets: Callable[[int], list[tuple[float, float, float]]],
    log_rate_prior_std: float,
    n_coefficients: int,
) -> list[np.ndarray]:
    """Integrate the prior on a tensor spline over the interior bins."""
    positions = np.asarray(basis.basis_positions, dtype=np.float64)
    varying, inner_knots = _spline_inner_knots(
        positions, basis.place_bin_edges, basis.knot_spacing
    )
    n_dims = len(varying)
    _check_n_dims(n_dims)
    # The spline's pieces along each varying axis: between its boundary knots
    # (the range of the basis positions) and inner knots, plus the linear
    # extrapolation past a boundary knot inside the grid's extent.
    breaks = []
    for axis, knots in zip(varying, inner_knots, strict=True):
        edges = np.asarray(environment.edges_[axis], dtype=np.float64)
        axis_breaks = np.concatenate(
            [[positions[:, axis].min()], knots, [positions[:, axis].max()]]
        )
        # A boundary knot within a sliver of the grid's edge (the fit's basis
        # positions are float32) extends its interval instead: a separate,
        # nearly empty cell would scale its derivatives by its tiny width, and
        # a natural spline's second derivative is 0 at a boundary knot, so the
        # cubic and its linear extrapolation agree to third order there.
        sliver = 1e-3 * np.diff(axis_breaks)[[0, -1]]
        if edges[0] < axis_breaks[0] - sliver[0]:
            axis_breaks = np.concatenate([[edges[0]], axis_breaks])
        else:
            axis_breaks[0] = min(axis_breaks[0], edges[0])
        if edges[-1] > axis_breaks[-1] + sliver[1]:
            axis_breaks = np.concatenate([axis_breaks, [edges[-1]]])
        else:
            axis_breaks[-1] = max(axis_breaks[-1], edges[-1])
        breaks.append(axis_breaks)
    # The interior region over the varying axes: interior bins all share one
    # index along each non-varying axis.
    is_interior = np.asarray(environment.is_track_interior_, dtype=bool).reshape(
        environment.centers_shape_
    )
    other_axes = tuple(sorted(set(range(is_interior.ndim)) - set(varying.tolist())))
    if other_axes:
        is_interior = np.asarray(is_interior.any(axis=other_axes))
    # Moments of each (bin, knot interval) overlap along each axis, then of the
    # interior region in each knot cell: sums of products over interior bins.
    axis_moments = []
    for axis, axis_breaks in zip(varying, breaks, strict=True):
        edges = np.asarray(environment.edges_[axis], dtype=np.float64)
        lower = np.maximum(edges[:-1, np.newaxis], axis_breaks[np.newaxis, :-1])
        upper = np.maximum(
            np.minimum(edges[1:, np.newaxis], axis_breaks[np.newaxis, 1:]), lower
        )
        center = np.broadcast_to(
            0.5 * (axis_breaks[:-1] + axis_breaks[1:]), lower.shape
        )
        half_width = np.broadcast_to(0.5 * np.diff(axis_breaks), lower.shape)
        axis_moments.append(_interval_moments(lower, upper, center, half_width))
    bins, spans, powers = "abc", "ijk", "pqr"
    subscripts = (
        bins[:n_dims]
        + ","
        + ",".join(f"{bins[k]}{spans[k]}{powers[k]}" for k in range(n_dims))
        + "->"
        + spans[:n_dims]
        + powers[:n_dims]
    )
    region_moments = np.einsum(
        subscripts, is_interior.astype(np.float64), *axis_moments, optimize=True
    )
    cells = np.array(list(product(*(range(len(b) - 1) for b in breaks))))
    region_moments = region_moments.reshape(len(cells), *([_N_MOMENTS] * n_dims))
    occupied = region_moments[(slice(None), *([0] * n_dims))] > 0.0
    cells, region_moments = cells[occupied], region_moments[occupied]
    centers = np.stack(
        [0.5 * (b[:-1] + b[1:])[cells[:, k]] for k, b in enumerate(breaks)], axis=1
    )
    half_widths = np.stack(
        [0.5 * np.diff(b)[cells[:, k]] for k, b in enumerate(breaks)], axis=1
    )
    local_nodes = np.array(list(product(_NODES, repeat=n_dims)))
    design_info = basis.design_info

    def cell_values(block: np.ndarray) -> np.ndarray:
        nodes = (
            centers[block, np.newaxis, :]
            + half_widths[block, np.newaxis, :] * local_nodes[np.newaxis]
        ).reshape(-1, n_dims)
        points = np.tile(positions[0], (len(nodes), 1))
        points[:, varying] = nodes
        data = {f"x{axis}": points[:, axis] for axis in range(points.shape[1])}
        design = np.asarray(
            build_design_matrices([design_info], data)[0], dtype=np.float64
        )
        if basis.columns is not None:
            design = design[:, basis.columns]
        return design[:, 1:].reshape(len(block), len(local_nodes), -1)

    return _integrate_prior(
        half_widths,
        region_moments,
        cell_values,
        n_coefficients,
        weight_sets(n_dims),
        _whittle_matern_scale(n_dims, log_rate_prior_std),
    )


def _track_graph_prior(
    basis: TrackGraphBasis,
    weight_sets: Callable[[int], list[tuple[float, float, float]]],
    log_rate_prior_std: float,
) -> list[np.ndarray]:
    """Integrate the prior on a track-graph spline along every edge."""
    starts: list[float] = []
    half_widths: list[float] = []
    edges: list[int] = []
    for edge, (edge_length, branch, branch_start, forward) in enumerate(
        zip(
            basis.edge_lengths,
            basis.edge_branches,
            basis.edge_branch_starts,
            basis.edge_forward,
            strict=True,
        )
    ):
        # The branch's knots inside this edge, as offsets from the edge's start.
        knots = basis.branch_knots[branch]
        inside = knots[(knots > branch_start) & (knots < branch_start + edge_length)]
        offsets = (
            inside - branch_start if forward else branch_start + edge_length - inside
        )
        pieces = np.unique(np.concatenate([[0.0, edge_length], offsets]))
        starts.extend(pieces[:-1])
        half_widths.extend(0.5 * np.diff(pieces))
        edges.extend([edge] * (len(pieces) - 1))
    piece_start = np.asarray(starts)
    piece_half = np.asarray(half_widths)
    piece_edge = np.asarray(edges, dtype=int)
    # Each piece is integrated whole: u runs over [-1, 1].
    moments = _interval_moments(
        -piece_half, piece_half, np.zeros_like(piece_half), piece_half
    )

    def cell_values(block: np.ndarray) -> np.ndarray:
        offset = piece_start[block, np.newaxis] + piece_half[block, np.newaxis] * (
            1.0 + _NODES[np.newaxis]
        )
        edge = np.repeat(piece_edge[block], _N_NODES)
        linear = basis.edge_starts[edge] + offset.ravel()
        design = basis.design_matrix(linear, edge=edge)
        return design[:, 1:].reshape(len(block), _N_NODES, -1)

    return _integrate_prior(
        piece_half[:, np.newaxis],
        moments,
        cell_values,
        basis.n_columns,
        weight_sets(1),
        _whittle_matern_scale(1, log_rate_prior_std),
    )


def log_rate_prior_smoothness_penalty(
    environment: Environment,
    basis: TensorSplineBasis | TrackGraphBasis,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
) -> np.ndarray:
    r"""Whittle-Matern smoothness penalty matrix on spline coefficients.

    Builds the symmetric positive semidefinite ``P`` with ``beta^T P beta``
    the negative log density, up to a constant, of the module's
    Whittle-Matern prior on ``f = B[:, 1:] @ beta[1:]``, the spline part of
    the log-rate (``P[0, :] = P[:, 0] = 0``):

    .. math::

        \beta^\top P \beta
        = \frac{\Gamma(2 - d/2)}{2 (4\pi)^{d/2} \sigma^2}
          \int_\Omega \left(
              \ell^{-d} f(x)^2
              + 2 \ell^{2-d} \|\nabla f(x)\|^2
              + \ell^{4-d} (\Delta f(x))^2
          \right) dx

    with ``f``, its gradient and Laplacian taken from the spline exactly. On a
    ``TensorSplineBasis`` ``Omega`` is the union of the environment's interior
    bins, over the axes the spline varies along, and the integral is exact
    for the piecewise-cubic columns; the place-bin size enters only through
    that region. On a ``TrackGraphBasis`` ``Omega`` is every edge of the track
    (``d = 1``), integrated exactly along each; the branches meeting at a
    junction share their value there but not their derivatives. The penalty
    is invariant to rescaling the coordinates together with ``ell``.

    Parameters
    ----------
    environment : Environment
        The fitted environment the basis is defined on.
    basis : TensorSplineBasis or TrackGraphBasis
        The rate-map spline basis; column 0 is the unpenalized intercept.
    log_rate_smoothness_length : float
        Positive finite length scale ``ell = 1 / kappa`` in position units.
        Larger values enforce smoother log-rate maps.
    log_rate_prior_std : float, optional
        Marginal prior SD ``sigma`` of the log-rate deviation far from the
        boundary, in nats, by default ``GLM_LOG_RATE_PRIOR_STD``.

    Returns
    -------
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients)
        Penalty against the total log likelihood. All zeros for an
        intercept-only basis.
    """
    ell = validate_smoothness_length(log_rate_smoothness_length)
    _validate_log_rate_prior_std(log_rate_prior_std)

    def weight_sets(n_dims: int) -> list[tuple[float, float, float]]:
        return [(ell ** (-n_dims), 2.0 * ell ** (2 - n_dims), ell ** (4 - n_dims))]

    return _spline_prior_terms(environment, basis, weight_sets, log_rate_prior_std)[0]


def _spline_prior_terms(
    environment: Environment,
    basis: TensorSplineBasis | TrackGraphBasis,
    weight_sets: Callable[[int], list[tuple[float, float, float]]],
    log_rate_prior_std: float,
) -> list[np.ndarray]:
    """Weighted integrals of the prior's three terms on a spline basis.

    Parameters
    ----------
    environment : Environment
        The fitted environment the basis is defined on.
    basis : TensorSplineBasis or TrackGraphBasis
        The rate-map spline basis.
    weight_sets : callable
        Takes the number of dimensions and returns the weight sets of
        ``_cell_kernels``.
    log_rate_prior_std : float
        Marginal SD ``sigma`` in the prior's constant.

    Returns
    -------
    penalties : list of np.ndarray, each shape (n_coefficients, n_coefficients)
        One per weight set; all zeros for an intercept-only basis.
    """
    if isinstance(basis, TrackGraphBasis):
        n_coefficients = basis.n_columns
        if n_coefficients <= 1:
            return [np.zeros((n_coefficients, n_coefficients)) for _ in weight_sets(1)]
        return _track_graph_prior(basis, weight_sets, log_rate_prior_std)
    n_coefficients = (
        len(basis.design_info.column_names)
        if basis.columns is None
        else len(basis.columns)
    )
    if n_coefficients <= 1:
        return [np.zeros((n_coefficients, n_coefficients)) for _ in weight_sets(1)]
    return _tensor_spline_prior(
        environment, basis, weight_sets, log_rate_prior_std, n_coefficients
    )


def _varying_volumes(environment: Environment) -> tuple[int, np.ndarray]:
    """Return the number of varying axes and each interior bin's volume over them.

    Parameters
    ----------
    environment : Environment
        A fitted environment without a track graph.

    Returns
    -------
    n_dims : int
        Number of axes the interior bin centers vary along.
    effective_volumes : np.ndarray, shape (n_interior,)
        Each interior bin's graph volume divided by its widths along the
        non-varying axes, in graph-node order.
    """
    _, node_order, bin_sizes = environment_graph(environment)
    effective_volumes = np.asarray(bin_sizes, dtype=np.float64)
    interior_centers = np.asarray(
        environment.place_bin_centers_[environment.is_track_interior_flat_],
        dtype=np.float64,
    )
    varying = np.ptp(interior_centers, axis=0) > 0
    n_dims = int(np.sum(varying))
    _check_n_dims(n_dims)
    if not np.all(varying):
        widths = [np.diff(edge) for edge in environment.edges_]
        interior_indices = np.unravel_index(node_order, environment.centers_shape_)
        for axis in np.flatnonzero(~varying):
            effective_volumes = effective_volumes / widths[axis][interior_indices[axis]]
    return n_dims, effective_volumes


def log_rate_prior_eigenmode_smoothness_penalty(
    basis: EigenmodeBasis,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
) -> np.ndarray:
    r"""Whittle-Matern smoothness penalty on eigenmode coefficients, a diagonal.

    The module's prior on the log-rate ``f = B[:, 1:] @ gamma`` of an
    ``EigenmodeBasis``, with the integrals taken on the interior-bin graph
    (``f^T M f``, ``f^T (D - C) f`` and ``f^T (D - C) M^{-1} (D - C) f`` for
    bin volumes ``M`` and conductances ``C``). Mode ``j`` is
    ``sqrt(max(m) / m) * q_j`` with ``q_j`` an orthonormal eigenvector of the
    environment's symmetric Laplacian ``L = M^{-1/2} (D - C) M^{-1/2}`` and
    eigenvalue ``lambda_j``, so the three integrals are ``V |gamma|^2``,
    ``V gamma^T Lambda gamma`` and ``V gamma^T Lambda^2 gamma``, with ``V``
    the volume of the largest bin over the varying axes (``max(m)`` when every
    axis varies). The quadratic form is then diagonal:

    .. math::

        \gamma^\top P \gamma
        = \frac{\Gamma(2 - d/2)}{2 (4\pi)^{d/2} \sigma^2}\, V\, \ell^{-d}
          \sum_{j \ge 1} \left(1 + \ell^2 \lambda_j\right)^2 \gamma_j^2

    Every mode's penalty is positive.

    Parameters
    ----------
    basis : EigenmodeBasis
        The eigenmode rate-map basis; column 0 is the unpenalized intercept.
    log_rate_smoothness_length : float
        Positive finite length scale ``ell = 1 / kappa`` in position units.
        Larger values enforce smoother log-rate maps.
    log_rate_prior_std : float, optional
        Marginal prior SD ``sigma`` of the log-rate deviation far from the
        boundary, in nats, by default ``GLM_LOG_RATE_PRIOR_STD``.

    Returns
    -------
    penalty : np.ndarray, shape (n_columns,)
        Diagonal of the penalty matrix against the total log likelihood; 0 for
        the intercept, and all zeros for an intercept-only basis or an
        environment with a single interior bin.
    """
    ell = validate_smoothness_length(log_rate_smoothness_length)
    _validate_log_rate_prior_std(log_rate_prior_std)
    n_columns = basis.modes.shape[1]
    penalty = np.zeros(n_columns)
    if n_columns <= 1:
        return penalty
    environment = basis.environment
    n_dims, effective_volumes = _varying_volumes(environment)
    if n_dims == 0:
        return penalty
    eigenvalues, _ = _eigenmode_eigenbasis(environment, n_columns)
    _, _, bin_sizes = environment_graph(environment)
    # sqrt(m_eff) * mode_j = sqrt(max(m) * m_eff / m) * q_j, and m_eff / m is the
    # same for every bin (the reciprocal widths along the non-varying axes).
    volume = float(effective_volumes[np.argmax(bin_sizes)])
    penalty[1:] = (
        _whittle_matern_scale(n_dims, log_rate_prior_std)
        * volume
        * ell ** (-n_dims)
        * (1.0 + ell**2 * eigenvalues[1:n_columns]) ** 2
    )
    return penalty


def rate_map_penalty_matrix(
    basis: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    environment: Environment,
    predict_matrix: np.ndarray,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
    log_rate_smoothness_std: float | None = None,
) -> np.ndarray:
    """Build the smoothness prior's penalty matrix for a rate-map basis.

    The ridge the fits use without a smoothness prior,
    ``log_rate_prior_l2_penalty(predict_matrix, log_rate_prior_std)`` on every
    non-intercept coefficient, plus the Whittle-Matern penalty with marginal
    SD ``log_rate_smoothness_std``: dense on a spline basis
    (:func:`log_rate_prior_smoothness_penalty`), diagonal on an
    ``EigenmodeBasis`` (:func:`log_rate_prior_eigenmode_smoothness_penalty`).
    The ridge pulls a map back toward its baseline where no data constrain
    it, as the fit without the smoothness prior does, instead of leaving it
    to the Whittle-Matern prior's smooth continuation of nearby fields.

    Parameters
    ----------
    basis : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate-map basis.
    environment : Environment
        The environment the basis is defined on.
    predict_matrix : np.ndarray, shape (n_interior_bins, n_coefficients)
        The basis at the interior bin centers.
    log_rate_smoothness_length : float
        Length scale ``ell`` in position units.
    log_rate_prior_std : float
        Prior SD, in nats, that sets the ridge.
    log_rate_smoothness_std : float, optional
        Marginal SD of the Whittle-Matern term, in nats, by default
        ``log_rate_prior_std``.

    Returns
    -------
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients)
        Symmetric positive definite on the non-intercept coefficients, zero
        in the intercept's row and column; against the total log likelihood.
    """
    smoothness_std = (
        log_rate_prior_std
        if log_rate_smoothness_std is None
        else log_rate_smoothness_std
    )
    if isinstance(basis, EigenmodeBasis):
        penalty = np.diag(
            log_rate_prior_eigenmode_smoothness_penalty(
                basis, log_rate_smoothness_length, smoothness_std
            )
        )
    else:
        penalty = log_rate_prior_smoothness_penalty(
            environment, basis, log_rate_smoothness_length, smoothness_std
        )
    ridge = log_rate_prior_l2_penalty(predict_matrix, log_rate_prior_std)
    penalty[1:, 1:] += ridge * np.eye(len(penalty) - 1)
    return penalty


# Selecting the prior by restricted maximum likelihood.
#
# Under REML the Whittle-Matern SD gets an exponential prior with
# P(sigma > log_rate_prior_std) = _SIGMA_PRIOR_TAIL. Data that cover the space
# identify (ell, sigma), but on sparsely sampled data the marginal likelihood
# is nearly flat along sigma / ell^nu (only that combination is identified):
# without the prior the selection drifts along it, toward long lengths and
# large SDs where the term is a pure curvature penalty. The prior picks the
# smallest SD the data support. Its weight does not grow with the data.
_SIGMA_PRIOR_TAIL = 0.05
_REML_X_TOL = 0.01  # in log(ell) and log(sigma)
_REML_F_TOL = 0.05  # nats
_REML_MAX_ITER = 200


class LogRatePriorSelection(NamedTuple):
    """The smoothness prior chosen by REML.

    Attributes
    ----------
    log_rate_smoothness_length : float
        Selected length scale ``ell``, in position units.
    log_rate_smoothness_std : float
        Selected marginal SD of the Whittle-Matern term, in nats.
    reml_objective : float
        Negative restricted log likelihood at the selection, plus the SD's
        prior term, in nats (lower is better).
    """

    log_rate_smoothness_length: float
    log_rate_smoothness_std: float
    reml_objective: float


@dataclass(frozen=True)
class _PriorTerms:
    """The prior's terms, to combine for any (ell, sigma).

    ``terms`` are the integrals of ``f^2``, ``|grad f|^2`` and ``(Delta f)^2``
    times the Whittle-Matern constant at ``sigma = 1``: dense matrices, shape
    (n_coefficients, n_coefficients), or diagonals, shape (n_coefficients,).
    ``ridge`` is the fixed ridge on the non-intercept coefficients.
    """

    n_dims: int
    terms: tuple[np.ndarray, np.ndarray, np.ndarray]
    ridge: float

    def penalty(self, length: float, sigma: float) -> np.ndarray:
        """Return the penalty matrix at ``(length, sigma)``.

        Parameters
        ----------
        length : float
            Length scale ``ell``.
        sigma : float
            Marginal SD of the Whittle-Matern term.

        Returns
        -------
        penalty : np.ndarray, shape (n_coefficients, n_coefficients)
        """
        d = self.n_dims
        combined = (
            length ** (-d) * self.terms[0]
            + 2.0 * length ** (2 - d) * self.terms[1]
            + length ** (4 - d) * self.terms[2]
        ) / sigma**2
        penalty = np.diag(combined) if combined.ndim == 1 else combined.copy()
        penalty[1:, 1:] += self.ridge * np.eye(len(penalty) - 1)
        return np.asarray(penalty)


def _prior_terms(
    basis: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    environment: Environment,
    predict_matrix: np.ndarray,
    log_rate_prior_std: float,
) -> _PriorTerms:
    """Return the prior's terms on ``basis``, as ``rate_map_penalty_matrix`` builds it."""
    if isinstance(basis, EigenmodeBasis):
        n_columns = basis.modes.shape[1]
        n_dims, effective_volumes = _varying_volumes(environment)
        eigenvalues, _ = _eigenmode_eigenbasis(environment, n_columns)
        _, _, bin_sizes = environment_graph(environment)
        scaled = (
            _whittle_matern_scale(n_dims, 1.0)
            * float(effective_volumes[np.argmax(bin_sizes)])
            * np.concatenate([[0.0], np.ones(n_columns - 1)])
        )
        lam = np.concatenate([[0.0], eigenvalues[1:n_columns]])
        return _PriorTerms(
            n_dims,
            (scaled, scaled * lam, scaled * lam**2),
            log_rate_prior_l2_penalty(predict_matrix, log_rate_prior_std),
        )
    recorded: list[int] = []

    def unit_weights(n_dims: int) -> list[tuple[float, float, float]]:
        recorded.append(n_dims)
        return [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]

    first, second, third = _spline_prior_terms(environment, basis, unit_weights, 1.0)
    return _PriorTerms(
        recorded[0],
        (first, second, third),
        log_rate_prior_l2_penalty(predict_matrix, log_rate_prior_std),
    )


def _length_bounds(
    basis: TrackGraphBasis | TensorSplineBasis | EigenmodeBasis,
    environment: Environment,
) -> tuple[float, float]:
    """REML search interval for ``ell``: half the basis resolution to twice the extent."""
    if isinstance(basis, TrackGraphBasis):
        return 0.5 * _narrowest_knot_interval(basis), 2.0 * float(
            np.sum(basis.edge_lengths)
        )
    if isinstance(basis, TensorSplineBasis):
        positions = np.asarray(basis.basis_positions, dtype=np.float64)
        return 0.5 * _narrowest_knot_interval(basis), 2.0 * float(
            np.max(np.ptp(positions, axis=0))
        )
    n_dims, effective_volumes = _varying_volumes(environment)
    centers = environment.place_bin_centers_[environment.is_track_interior_flat_]
    resolution = (float(np.sum(effective_volumes)) / basis.modes.shape[1]) ** (
        1.0 / max(n_dims, 1)
    )
    return 0.5 * resolution, 2.0 * float(np.max(np.ptp(centers, axis=0)))


def select_log_rate_prior(
    prepared: PreparedRateMapBasis,
    environment: Environment,
    cell_event_counts: np.ndarray,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
) -> LogRatePriorSelection | None:
    """Select the smoothness prior's length and SD by restricted likelihood.

    Minimizes, over ``(ell, sigma)``, the Laplace approximation to the
    negative restricted log likelihood of the rate maps, pooled over maps
    (one prior for all), as ``sorted_spikes_mrf`` selects its penalty::

        sum_k [ -loglik_k(beta_k) + beta_k^T P beta_k
                + 1/2 log|H_k + 2 P| ] - n_maps / 2 log|2 P_+|
        + rate * sigma

    with ``beta_k`` the penalized fit of map ``k`` at ``P =
    rate_map_penalty_matrix(ell, log_rate_prior_std, sigma)`` (the fixed
    ridge from ``log_rate_prior_std`` plus the Whittle-Matern term with SD
    ``sigma``), ``H_k`` its data Hessian and ``P_+`` the block of the
    penalized (non-intercept) coefficients. The last term is an exponential
    prior on ``sigma`` with ``P(sigma > log_rate_prior_std) = 0.05``. ``log(ell)`` is searched from half the basis resolution (its
    narrowest knot interval, or for eigenmodes the interior volume per column)
    to twice the environment's extent, and ``log(sigma)`` from
    ``log_rate_prior_std / 1000`` to ``100 log_rate_prior_std``: a 5 x 5 grid,
    then Nelder-Mead from its best point, to 0.01 in each log and 0.05 nats.
    The selection is logged at INFO level.

    A map with no more events than the rate floor ``RATE_EPS_HZ`` expects over
    the exposure (a silent neuron, an empty mark component) is fit at the
    floor, where the likelihood has no curvature. It says nothing about the
    prior and is left out of the sum. Such maps are found where the fit starts,
    at each map's mean rate, by the curvature the fit itself computes there: a
    map whose float32 rate is the floor stays there.

    Parameters
    ----------
    prepared : PreparedRateMapBasis
        Basis, position cells and exposure (``prepare_rate_map_basis``).
    environment : Environment
        The environment the basis is defined on.
    cell_event_counts : np.ndarray, shape (n_maps, n_position_cells)
        Weighted event counts summed into each position cell.
    log_rate_prior_std : float, optional
        Prior SD that sets the ridge and the scale of the prior on
        ``sigma``, in nats, by default ``GLM_LOG_RATE_PRIOR_STD``.

    Returns
    -------
    selection : LogRatePriorSelection or None
        None if every map is at the rate floor: there is nothing to select
        the prior from.

    Raises
    ------
    ValidationError
        If the event counts or the exposure are not finite, or no candidate
        gives finite, positive definite penalized Hessians.

    Warns
    -----
    NumericalWarning
        If the Nelder-Mead search stops before converging; its best point is
        still returned.
    """
    _validate_log_rate_prior_std(log_rate_prior_std)
    basis = prepared.emission_design_info
    predict_matrix = np.asarray(prepared.emission_predict_matrix, dtype=np.float64)
    terms = _prior_terms(basis, environment, predict_matrix, log_rate_prior_std)
    design = np.asarray(prepared.emission_design_matrix, dtype=np.float32)
    counts = np.asarray(cell_event_counts, dtype=np.float64)
    exposure = np.asarray(prepared.cell_exposure, dtype=np.float64)
    if not (np.all(np.isfinite(counts)) and np.all(np.isfinite(exposure))):
        msg = "REML needs finite event counts and exposure in every position cell"
        raise ValidationError(
            msg, expected="all finite entries", got="non-finite values"
        )
    fit_start = _fit_poisson_regressions(
        design,
        counts,
        exposure,
        0.0,
        penalty_matrix=None,
        rate_floor=RATE_EPS_HZ,
        initial_coefficients=None,
        max_steps=0,
        warn_on_nonconvergence=False,
    )
    _, curvature = poisson_log_likelihood_and_hessian(
        design, counts, exposure, fit_start, RATE_EPS_HZ
    )
    counts = counts[curvature[:, 0, 0] > 0.0]
    n_maps = counts.shape[0]
    if not n_maps:
        return None
    rate = -np.log(_SIGMA_PRIOR_TAIL) / log_rate_prior_std
    length_bounds = np.log(_length_bounds(basis, environment))
    sigma_bounds = np.log([log_rate_prior_std / 1000.0, 100.0 * log_rate_prior_std])
    warm: dict[str, np.ndarray | None] = {"coefficients": None}

    def objective(theta: np.ndarray) -> float:
        length, sigma = np.exp(theta)
        penalty = terms.penalty(float(length), float(sigma))
        coefficients = np.asarray(
            _fit_poisson_regressions(
                design,
                counts,
                exposure,
                0.0,
                penalty_matrix=penalty,
                rate_floor=RATE_EPS_HZ,
                initial_coefficients=warm["coefficients"],
                max_steps=None,
                warn_on_nonconvergence=False,
            ),
            dtype=np.float64,
        )
        if not np.all(np.isfinite(coefficients)):
            return np.inf
        warm["coefficients"] = coefficients
        log_likelihood, hessian = poisson_log_likelihood_and_hessian(
            design, counts, exposure, coefficients, RATE_EPS_HZ
        )
        try:
            factor = np.linalg.cholesky(hessian + 2.0 * penalty)
            prior_factor = np.linalg.cholesky(2.0 * penalty[1:, 1:])
        except np.linalg.LinAlgError:
            return np.inf
        value = (
            float(
                np.sum(
                    -log_likelihood
                    + np.einsum("kp,pq,kq->k", coefficients, penalty, coefficients)
                )
            )
            + float(np.sum(np.log(np.diagonal(factor, axis1=-2, axis2=-1))))
            - n_maps * float(np.sum(np.log(np.diag(prior_factor))))
            + rate * float(sigma)
        )
        return value if np.isfinite(value) else np.inf

    log_lengths = np.linspace(length_bounds[0], length_bounds[1], 7)[1:-1]
    log_sigmas = np.log(log_rate_prior_std) + np.log(2.0) * np.arange(-3, 2)
    grid = [
        np.array([log_length, log_sigma])
        for log_length in log_lengths
        for log_sigma in log_sigmas
    ]
    values = [objective(theta) for theta in grid]
    if not np.any(np.isfinite(values)):
        msg = "REML found no smoothness prior with a finite restricted likelihood"
        raise ValidationError(
            msg,
            expected="positive definite penalized Hessians for some (ell, sigma)",
            got="non-finite objective at every starting candidate",
        )
    start = grid[int(np.argmin(values))]
    # An explicit simplex half a grid step wide: the default scales with the
    # start's coordinates and collapses along one that is 0 (sigma = 1).
    steps = 0.5 * np.array([log_lengths[1] - log_lengths[0], np.log(2.0)])
    result = scipy.optimize.minimize(
        objective,
        start,
        method="Nelder-Mead",
        bounds=[tuple(length_bounds), tuple(sigma_bounds)],
        options={
            "xatol": _REML_X_TOL,
            "fatol": _REML_F_TOL,
            "maxiter": _REML_MAX_ITER,
            "initial_simplex": np.vstack([start, start + np.diag(steps)]),
        },
    )
    length, sigma = (float(value) for value in np.exp(result.x))
    selection = LogRatePriorSelection(length, sigma, float(result.fun))
    if not result.success:
        warnings.warn(
            f"REML search for the log-rate smoothness prior did not converge; "
            f"using its best point, log_rate_smoothness_length={length:.4g}, "
            f"log_rate_smoothness_std={sigma:.4g}. The selected prior may be "
            f"unreliable; pass log_rate_smoothness_length and "
            f"log_rate_smoothness_std to set it directly. Optimizer message: "
            f"{result.message}",
            NumericalWarning,
            stacklevel=user_stacklevel(),
        )
    logger.info(
        "REML selected log_rate_smoothness_length=%.4g, log_rate_smoothness_std=%.4g "
        "(objective %.6g, %d evaluations)",
        length,
        sigma,
        selection.reml_objective,
        result.nfev + len(grid),
    )
    return selection
