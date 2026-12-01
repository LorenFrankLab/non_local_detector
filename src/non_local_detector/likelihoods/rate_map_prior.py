"""Smoothness priors on GLM log-rate maps.

A Whittle-Matern Gaussian-process prior on a rate map's log-rate deviation from
its baseline, as a quadratic penalty ``beta^T P beta`` on the basis
coefficients: dense on the spline bases (``TensorSplineBasis``,
``TrackGraphBasis``) and diagonal on the graph-Laplacian eigenmodes
(``EigenmodeBasis``). ``rate_map_penalty_matrix`` picks the form for a basis;
``fit_rate_maps`` and ``prepare_rate_map_basis`` in ``sorted_spikes_glm`` use it
when ``log_rate_smoothness_length`` is set.
"""

from typing import Any

import numpy as np
import scipy.sparse
from scipy.special import gamma as scipy_gamma

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.diffusion import (
    cached_laplacian,
    environment_graph,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    GLM_LOG_RATE_PRIOR_STD,
    EigenmodeBasis,
    TensorSplineBasis,
    TrackGraphBasis,
    _eigenmode_eigenbasis,
    _validate_log_rate_prior_std,
    log_rate_prior_l2_penalty,
)


def validate_smoothness_length(value: Any) -> float:
    """Validate a positive finite spatial smoothness length scale."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        msg = "log_rate_smoothness_length must be a positive, finite length scale"
        raise ValidationError(
            msg,
            expected="a float > 0 (position units)",
            got=repr(value),
        )
    ell = float(value)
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


def _whittle_matern_geometry(
    environment: Environment,
) -> tuple[int, scipy.sparse.csr_matrix, np.ndarray]:
    """Dimension, Laplacian and integration volumes of the smoothness prior.

    Parameters
    ----------
    environment : Environment
        A fitted environment.

    Returns
    -------
    n_dims : int
        Number of spatial dimensions the interior varies along: 1 on a track
        graph, otherwise the axes whose interior bin centers are not all equal.
    laplacian : scipy.sparse.csr_matrix, shape (n_interior, n_interior)
        The symmetric finite-volume operator ``M^{-1/2} (D - C) M^{-1/2}``.
    effective_volumes : np.ndarray, shape (n_interior,)
        Each interior bin's volume over the varying axes only: its graph
        volume divided by its widths along the non-varying axes.

    Raises
    ------
    ValidationError
        If the interior varies along more than three axes.
    """
    laplacian, node_order, bin_sizes = cached_laplacian(environment)
    effective_volumes = np.asarray(bin_sizes, dtype=np.float64)
    if environment.track_graph is not None:
        return 1, laplacian, effective_volumes
    interior_centers = np.asarray(
        environment.place_bin_centers_[environment.is_track_interior_flat_],
        dtype=np.float64,
    )
    varying = np.ptp(interior_centers, axis=0) > 0
    n_dims = int(np.sum(varying))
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
    if not np.all(varying):
        widths = [np.diff(edge) for edge in environment.edges_]
        interior_indices = np.unravel_index(node_order, environment.centers_shape_)
        non_varying_scale = np.ones_like(effective_volumes)
        for axis, is_var in enumerate(varying):
            if not is_var:
                non_varying_scale = (
                    non_varying_scale * widths[axis][interior_indices[axis]]
                )
        effective_volumes = effective_volumes / non_varying_scale
    return n_dims, laplacian, effective_volumes


def _whittle_matern_scale(n_dims: int, log_rate_prior_std: float) -> float:
    """Return the smoothness prior's constant ``Gamma(2 - d/2) / (2 (4 pi)^(d/2) sigma^2)``.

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


def log_rate_prior_smoothness_penalty(
    environment: Environment,
    predict_matrix: np.ndarray,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
) -> np.ndarray:
    r"""Whittle-Matern spatial smoothness penalty matrix on spline coefficients.

    Builds the symmetric positive semidefinite quadratic penalty ``P`` such that
    ``beta^T P beta`` approximates the negative log prior density of a
    Whittle-Matern Gaussian process (SPDE order ``alpha = 2``, smoothness
    ``nu = 2 - d / 2``) with correlation length ``ell = log_rate_smoothness_length``
    and marginal standard deviation ``sigma = log_rate_prior_std`` over the
    environment's interior bins:

    .. math::

        \beta_s^\top P_s \beta_s
        = \frac{\Gamma(2 - d/2)}{2 (4\pi)^{d/2} \sigma^2}
          \int_\Omega \left(
              \ell^{-d} f(x)^2
              + 2 \ell^{2-d} \|\nabla f(x)\|^2
              + \ell^{4-d} (\Delta f(x))^2
          \right) dx

    where ``f = B[:, 1:] @ beta_s`` is the spatial log-rate deviation from the
    unpenalized intercept (``P[0, :] = P[:, 0] = 0``). The spatial integrals and
    Laplacian use the environment's finite-volume graph operator from
    :func:`~non_local_detector.likelihoods.diffusion.cached_laplacian`, so the
    penalty respects walls, non-convex interiors, track-graph junctions, and
    unequal bin widths, and is invariant to coordinate unit rescaling and place
    bin size. A small diagonal ridge floor (``1e-6`` of the equivalent
    :func:`log_rate_prior_l2_penalty`) keeps ``P[1:, 1:]`` strictly positive
    definite when basis columns outnumber interior bins.

    Parameters
    ----------
    environment : Environment
        Fitted spatial environment defining the interior-bin graph and volumes.
    predict_matrix : np.ndarray, shape (n_interior_bins, n_coefficients)
        Spline basis evaluated at the environment's interior bin centers.
        Column 0 is the unpenalized intercept.
    log_rate_smoothness_length : float
        Positive finite spatial correlation length scale ``ell`` in position
        units. Larger values enforce smoother log-rate maps.
    log_rate_prior_std : float, optional
        Marginal prior SD of the log-rate deviation, in nats, by default
        ``GLM_LOG_RATE_PRIOR_STD``.

    Returns
    -------
    penalty_matrix : np.ndarray, shape (n_coefficients, n_coefficients)
        Symmetric positive semidefinite penalty matrix against the total log
        likelihood, as ``fit_poisson_regressions(..., penalty_matrix=...)``
        takes it. All zeros for an intercept-only basis.
    """
    ell = validate_smoothness_length(log_rate_smoothness_length)
    # Reuse log_rate_prior_l2_penalty for consistent log_rate_prior_std validation
    # and the coordinate-invariant diagonal ridge floor.
    basis = np.asarray(predict_matrix, dtype=np.float64)
    ridge_scale = log_rate_prior_l2_penalty(basis, log_rate_prior_std)
    n_interior, n_coefficients = basis.shape
    penalty = np.zeros((n_coefficients, n_coefficients), dtype=np.float64)
    if n_coefficients <= 1:
        return penalty

    n_dims, laplacian, eff_bin_sizes = _whittle_matern_geometry(environment)
    if n_interior != len(eff_bin_sizes):
        msg = "predict_matrix rows do not match the environment's interior bins"
        raise ValidationError(
            msg,
            expected=f"{len(eff_bin_sizes)} rows (interior bins)",
            got=f"{n_interior} rows",
        )
    if n_dims == 0:
        return penalty

    spline = basis[:, 1:]
    weighted_spline = np.sqrt(eff_bin_sizes)[:, None] * spline
    lap_weighted = laplacian @ weighted_spline
    m0 = weighted_spline.T @ weighted_spline
    m1 = weighted_spline.T @ lap_weighted
    m2 = lap_weighted.T @ lap_weighted

    scale = _whittle_matern_scale(n_dims, log_rate_prior_std)
    p_spline = scale * (
        (ell ** (-n_dims)) * m0
        + 2.0 * (ell ** (2 - n_dims)) * m1
        + (ell ** (4 - n_dims)) * m2
    )
    p_spline = 0.5 * (p_spline + p_spline.T)
    p_spline[np.diag_indices_from(p_spline)] += 1e-6 * ridge_scale
    penalty[1:, 1:] = p_spline
    return penalty


def log_rate_prior_eigenmode_smoothness_penalty(
    basis: EigenmodeBasis,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float = GLM_LOG_RATE_PRIOR_STD,
) -> np.ndarray:
    r"""Whittle-Matern smoothness penalty on eigenmode coefficients, a diagonal.

    The prior of :func:`log_rate_prior_smoothness_penalty` on the log-rate
    ``f = B[:, 1:] @ gamma`` of an ``EigenmodeBasis``. Mode ``j`` is
    ``sqrt(max(m) / m) * q_j`` with ``q_j`` an orthonormal eigenvector of the
    environment's symmetric Laplacian ``L = M^{-1/2} (D - C) M^{-1/2}`` (bin
    volumes ``m``) and eigenvalue ``lambda_j``, so the three integrals of the
    prior are ``V |gamma|^2``, ``V gamma^T Lambda gamma`` and ``V gamma^T
    Lambda^2 gamma``, with ``V`` the volume of the largest bin over the
    varying axes (``max(m)`` when every axis varies). The quadratic form is
    then diagonal:

    .. math::

        \gamma^\top P \gamma
        = \frac{\Gamma(2 - d/2)}{2 (4\pi)^{d/2} \sigma^2}\, V\, \ell^{-d}
          \sum_{j \ge 1} \left(1 + \ell^2 \lambda_j\right)^2 \gamma_j^2

    It equals the dense form evaluated through the modes at the bin centers,
    without that form's ridge floor: every mode's penalty is already positive.

    Parameters
    ----------
    basis : EigenmodeBasis
        The eigenmode rate-map basis; column 0 is the unpenalized intercept.
    log_rate_smoothness_length : float
        Positive finite spatial correlation length scale ``ell`` in position
        units. Larger values enforce smoother log-rate maps.
    log_rate_prior_std : float, optional
        Marginal prior SD of the log-rate deviation, in nats, by default
        ``GLM_LOG_RATE_PRIOR_STD``.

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
    n_dims, _, effective_volumes = _whittle_matern_geometry(environment)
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
    basis: "TrackGraphBasis | TensorSplineBasis | EigenmodeBasis",
    environment: Environment,
    predict_matrix: np.ndarray,
    log_rate_smoothness_length: float,
    log_rate_prior_std: float,
) -> np.ndarray:
    """Build the smoothness prior's penalty matrix for a rate-map basis.

    Diagonal for an ``EigenmodeBasis``, dense on a spline basis.

    Parameters
    ----------
    basis : TrackGraphBasis, TensorSplineBasis or EigenmodeBasis
        The rate-map basis.
    environment : Environment
        The environment the basis is defined on.
    predict_matrix : np.ndarray, shape (n_interior_bins, n_coefficients)
        The basis at the interior bin centers.
    log_rate_smoothness_length : float
        Spatial correlation length scale in position units.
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
    return log_rate_prior_smoothness_penalty(
        environment, predict_matrix, log_rate_smoothness_length, log_rate_prior_std
    )
