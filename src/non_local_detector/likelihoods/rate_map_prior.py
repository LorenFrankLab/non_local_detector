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
marginal SD ``sigma = log_rate_prior_std`` and the Matern correlation of
smoothness ``nu`` and range parameter ``ell``: the correlation falls to about
0.13 at ``sqrt(8 nu) * ell`` (``3.5 ell`` in 1-D, ``2.8 ell`` in 2-D). The
integral has no boundary term, so near walls and track ends, in corners and in
corridors narrower than ``ell`` the marginal SD is larger than ``sigma``.

On a spline basis (``TensorSplineBasis``, ``TrackGraphBasis``) the penalty is
dense, integrated with the spline's exact derivatives. On the graph-Laplacian
eigenmodes (``EigenmodeBasis``) it is diagonal in the eigenvalues.
``rate_map_penalty_matrix`` picks the form for a basis; ``fit_rate_maps`` and
``prepare_rate_map_basis`` in ``sorted_spikes_glm`` use it when
``log_rate_smoothness_length`` is set.
"""

from collections.abc import Callable
from itertools import product
from typing import Any

import numpy as np
from patsy import build_design_matrices
from scipy.special import gamma as scipy_gamma

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.diffusion import environment_graph
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    EigenmodeBasis,
    TensorSplineBasis,
    TrackGraphBasis,
    _eigenmode_eigenbasis,
    _spline_inner_knots,
    _validate_log_rate_prior_std,
    log_rate_prior_l2_penalty,
)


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


def validate_penalty_options(
    l2_penalty: float | None, log_rate_smoothness_length: float | None
) -> None:
    """Refuse both penalties at once and check the smoothness length.

    Parameters
    ----------
    l2_penalty : float or None
        The ridge penalty option.
    log_rate_smoothness_length : float or None
        The smoothness prior's length scale option.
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
    if log_rate_smoothness_length is not None:
        validate_smoothness_length(log_rate_smoothness_length)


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
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
) -> np.ndarray:
    """Quadratic forms of the prior's integrand in each cell's nodal values.

    Parameters
    ----------
    moments : np.ndarray, shape (n_cells, 7, ..., 7)
        Moments of the cell's integration region (one axis of 7 per dimension)
        in the cell's local coordinates ``u = (x - center) / half_width``.
    half_widths : np.ndarray, shape (n_cells, n_dims)
        Half-widths of each cell along each axis.
    log_rate_smoothness_length : float
        Length scale ``ell``.
    log_rate_prior_std : float
        Marginal SD ``sigma``.

    Returns
    -------
    kernels : np.ndarray, shape (n_cells, 4**n_dims, 4**n_dims)
        ``values^T kernel values`` is the prior's integral over the cell's
        region of the polynomial taking ``values`` at the cell's nodes.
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
    scale = _whittle_matern_scale(n_dims, log_rate_prior_std)
    ell = log_rate_smoothness_length
    gradient = sum(
        inverse_squares[:, axis, np.newaxis, np.newaxis]
        * np.einsum("ji,cjk,kl->cil", operator, gram, operator)
        for axis, operator in enumerate(derivatives)
    )
    laplacian = sum(
        inverse_squares[:, axis, np.newaxis, np.newaxis] * (operator @ operator)
        for axis, operator in enumerate(derivatives)
    )
    kernel = scale * (
        ell ** (-n_dims) * gram
        + 2.0 * ell ** (2 - n_dims) * gradient
        + ell ** (4 - n_dims)
        * np.einsum("cji,cjk,ckl->cil", laplacian, gram, laplacian)
    )
    return np.asarray(np.einsum("ji,cjk,kl->cil", from_nodes, kernel, from_nodes))


def _integrate_prior(
    half_widths: np.ndarray,
    moments: np.ndarray,
    cell_values: Callable[[np.ndarray], np.ndarray],
    n_coefficients: int,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
) -> np.ndarray:
    """Sum the prior's integral over cells into a penalty on the coefficients.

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
    log_rate_smoothness_length : float
        Length scale ``ell``.
    log_rate_prior_std : float
        Marginal SD ``sigma``.

    Returns
    -------
    penalty : np.ndarray, shape (n_coefficients, n_coefficients)
        Zero in the intercept's row and column.
    """
    n_cells, n_dims = half_widths.shape
    penalty = np.zeros((n_coefficients, n_coefficients))
    n_nodes = _N_NODES**n_dims
    block = max(1, _MAX_BLOCK_VALUES // (n_nodes * n_coefficients))
    for start in range(0, n_cells, block):
        cells = np.arange(start, min(start + block, n_cells))
        kernels = _cell_kernels(
            moments[cells],
            half_widths[cells],
            log_rate_smoothness_length,
            log_rate_prior_std,
        )
        # kernel = R^T R with R = sqrt(eigenvalues) U^T, so the sum stays
        # positive semidefinite in floating point.
        eigenvalues, eigenvectors = np.linalg.eigh(
            0.5 * (kernels + np.swapaxes(kernels, 1, 2))
        )
        factors = np.sqrt(np.clip(eigenvalues, 0.0, None))[
            :, :, np.newaxis
        ] * np.swapaxes(eigenvectors, 1, 2)
        weighted = (factors @ cell_values(cells)).reshape(-1, n_coefficients - 1)
        penalty[1:, 1:] += weighted.T @ weighted
    penalty[1:, 1:] = 0.5 * (penalty[1:, 1:] + penalty[1:, 1:].T)
    return penalty


def _tensor_spline_prior(
    environment: Environment,
    basis: TensorSplineBasis,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
    n_coefficients: int,
) -> np.ndarray:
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
        log_rate_smoothness_length,
        log_rate_prior_std,
    )


def _track_graph_prior(
    basis: TrackGraphBasis,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
) -> np.ndarray:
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
        log_rate_smoothness_length,
        log_rate_prior_std,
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
    if isinstance(basis, TrackGraphBasis):
        if basis.n_columns <= 1:
            return np.zeros((basis.n_columns, basis.n_columns))
        return _track_graph_prior(basis, ell, log_rate_prior_std)
    n_coefficients = (
        len(basis.design_info.column_names)
        if basis.columns is None
        else len(basis.columns)
    )
    if n_coefficients <= 1:
        return np.zeros((n_coefficients, n_coefficients))
    return _tensor_spline_prior(
        environment, basis, ell, log_rate_prior_std, n_coefficients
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
) -> np.ndarray:
    """Build the smoothness prior's penalty matrix for a rate-map basis.

    Diagonal for an ``EigenmodeBasis``. On a spline basis, the dense
    :func:`log_rate_prior_smoothness_penalty` plus a ridge of ``1e-6`` times
    ``log_rate_prior_l2_penalty`` on the non-intercept coefficients, which
    keeps the fit's Newton systems definite for a spline column that is zero
    over the whole interior.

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
        Marginal prior SD of the log-rate deviation, in nats.

    Returns
    -------
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients)
        Symmetric positive semidefinite penalty against the total log
        likelihood, zero in the intercept's row and column.
    """
    if isinstance(basis, EigenmodeBasis):
        return np.diag(
            log_rate_prior_eigenmode_smoothness_penalty(
                basis, log_rate_smoothness_length, log_rate_prior_std
            )
        )
    penalty = log_rate_prior_smoothness_penalty(
        environment, basis, log_rate_smoothness_length, log_rate_prior_std
    )
    floor = 1e-6 * log_rate_prior_l2_penalty(predict_matrix, log_rate_prior_std)
    penalty[1:, 1:] += floor * np.eye(len(penalty) - 1)
    return penalty
