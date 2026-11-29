"""Classes for constructing different types of movement models.

Every continuous transition satisfies the :class:`ContinuousTransition`
protocol: ``make_state_transition(environments, context=None)`` returns the
block of transition probabilities between the place bins of two states.
``context`` is a :class:`TransitionContext` holding the fit data that
data-driven transitions such as :class:`EmpiricalMovement` read.
"""

import inspect
import operator
from collections.abc import Callable, Sequence
from dataclasses import InitVar, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import networkx as nx
import numpy as np
from scipy.stats import multivariate_normal

from non_local_detector import _validation as val
from non_local_detector._validation import PROBABILITY_SUM_TOLERANCE
from non_local_detector.environment import Environment, find_environment_by_name
from non_local_detector.exceptions import ConfigurationError, ValidationError
from non_local_detector.graph_distances import LazyGraphDistances
from non_local_detector.observation_models import ObservationModel

if TYPE_CHECKING:
    from non_local_detector.transition_operators import Block

__all__ = [
    "ContinuousTransition",
    "Discrete",
    "EmpiricalMovement",
    "Identity",
    "RandomWalk",
    "RandomWalkDirection1",
    "RandomWalkDirection2",
    "TransitionContext",
    "Uniform",
]


@dataclass(frozen=True, eq=False)
class TransitionContext:
    """Fit data a continuous transition may read.

    With ``position``, an unset ``is_training`` selects every time point and
    unset ``encoding_group_labels`` puts every time point in encoding group 0,
    as in a detector fit, so an ``EmpiricalMovement`` for another group gets
    no samples. ``is_training`` is squeezed to one dimension.

    Attributes
    ----------
    position : np.ndarray, shape (n_time, n_position_dims), optional
        Position of the animal.
    is_training : np.ndarray, shape (n_time,), optional
        Which time points to train on; all of them by default.
    encoding_group_labels : np.ndarray, shape (n_time,), optional
        Encoding group of each time point; group 0 by default.
    environment_labels : np.ndarray, shape (n_time,), optional
        Environment name of each time point. None means every time point is
        in every environment.
    """

    position: np.ndarray | None = None
    is_training: np.ndarray | None = None
    encoding_group_labels: np.ndarray | None = None
    environment_labels: np.ndarray | None = None

    def __post_init__(self) -> None:
        is_training = self.is_training
        if self.position is not None:
            n_time = self.position.shape[0]
            if is_training is None:
                is_training = np.ones((n_time,), dtype=bool)
            if self.encoding_group_labels is None:
                object.__setattr__(
                    self,
                    "encoding_group_labels",
                    np.zeros((n_time,), dtype=np.int32),
                )
        if is_training is not None:
            object.__setattr__(self, "is_training", np.asarray(is_training).squeeze())


class _RebuildContext(TransitionContext):
    """Context of a load, which rebuilds the blocks a fit accepted."""


@runtime_checkable
class ContinuousTransition(Protocol):
    """A model of movement between the place bins of two discrete states.

    The detectors call ``make_state_transition`` only for blocks between two
    spatial states or two one-bin states, and check that the block it
    returns has the two states' shape, is finite and non-negative, has
    rows that sum to at most 1 (1 when every bin the walk can reach is
    modeled, 0 for bins nothing can leave), and keeps the rows of interior
    bins on interior bins. A block between a
    one-bin state (No-Spike, or Local without ``local_position_std``) and a
    spatial state is set without calling it: from the one-bin state it is
    uniform over the interior bins of the transition's destination
    environment (``environment2_name`` when set, else ``environment_name``,
    so ``Discrete`` cannot set it); into the one-bin state every bin moves
    there with probability 1. The environments a transition declares must
    be its states': the destination always, and the source
    (``environment_name``) for a block between two spatial states.

    A transition has a structured operator only if it implements
    ``transition_operators.SupportsStructuredBlock``, as the package's
    ``Uniform``, ``Identity``, ``Discrete`` and Euclidean ``RandomWalk`` (on a
    complete Cartesian grid) do. With ``transition_representation=
    "structured"`` any other transition raises ``UnsupportedTransitionError``;
    with ``"auto"`` its dense block is built from ``make_state_transition``,
    but a transition without ``SupportsStructuredBlock`` is refused when an
    environment's graph distances are deferred (as for an open-field grid fit
    with a non-dense representation). Use ``"dense"`` for such a transition.
    """

    @property
    def environment_name(self) -> str | None:
        """Name of the environment of the source bins.

        None for a transition without place bins, such as ``Discrete``.
        """
        ...

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,
    ) -> np.ndarray:
        """Transition probabilities from each source bin to each destination bin.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments, looked up by name.
        context : TransitionContext, optional
            Fit data, for transitions estimated from it.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_source_bins, n_destination_bins)
            Rows sum to at most 1: to 1, or to 0 for bins nothing can
            leave, or in between when probability leaves the modeled bins.
        """
        ...


def _normalize_row_probability(x: np.ndarray) -> np.ndarray:
    """Ensure the state transition matrix rows sum to 1.

    Parameters
    ----------
    x : np.ndarray, shape (n_rows, n_cols)
        Unnormalized transition matrix.

    Returns
    -------
    normalized_x : np.ndarray, shape (n_rows, n_cols)

    """
    # Handle cases where the sum is zero to avoid division by zero -> NaN
    row_sums = x.sum(axis=1, keepdims=True)
    # Use np.errstate to temporarily ignore invalid division warnings
    with np.errstate(invalid="ignore"):
        normalized_x = np.where(row_sums > 0, x / row_sums, 0.0)
    # Ensure any remaining NaNs (though unlikely with the above) are zero
    normalized_x[np.isnan(normalized_x)] = 0.0
    return normalized_x


def _bin_volumes(environment: Environment) -> np.ndarray:
    """Relative volume of each place bin, the weights of ``RandomWalk``'s scaling.

    On a track graph the volume is the bin's width along the track, divided
    by the largest interior width, so nominally equal bins weigh 1 to
    rounding. On a grid every interior bin weighs exactly 1, even on a
    grid whose bins differ in size (``fit_place_grid_from_edges`` with
    unequal edges), where the walk then keeps an equal mass per bin, not a
    uniform density, stationary. Bins off the track weigh 0.

    Parameters
    ----------
    environment : Environment
        A fitted environment.

    Returns
    -------
    volumes : np.ndarray, shape (n_bins,)
    """
    is_interior = environment.is_track_interior_flat_
    if environment.track_graph is None or not is_interior.any():
        return is_interior.astype(float)
    widths = np.diff(np.asarray(environment.edges_[0], dtype=float))
    return np.where(is_interior, widths / widths[is_interior].max(), 0.0)


# Convergence of ``_uniform_density_scaling``: every row of the scaled
# matrix sums to one within the tolerance, well above float64 rounding
# (about 5e-15). Over 574 dense builds (1-D tracks, open fields with and
# without holes, two rooms joined by a one-bin door, track graphs up to an
# 8-arm radial maze and a 32-arm star, grid graph distances, variances from
# 1e-300 to 1e300, per-axis and full covariances) the scale took 0 to 43
# updates: at most 1 when the step is far smaller than a bin, tens otherwise
# (40 on the radial maze, 43 on the star at 25 cm**2). The cap leaves a
# factor of 23 before an unconverged scaling raises.
_UNIFORM_DENSITY_TOLERANCE = 1e-12
_UNIFORM_DENSITY_MAX_ITERATIONS = 1000


def _uniform_density_scaling(
    kernel_product: Callable[[np.ndarray], np.ndarray], volumes: np.ndarray
) -> np.ndarray:
    """Scale a symmetric kernel so that a uniform density is stationary.

    Finds ``d >= 0`` with ``d_i * (K @ (volumes * d))_i = 1`` for every bin
    whose kernel row has mass, by the symmetric fixed-point iteration
    ``d <- d / sqrt(d * (K @ (volumes * d)))``. Then ``T = diag(d) K
    diag(volumes * d)`` has rows summing to one, and because ``K`` is
    symmetric ``volumes_i * T_ij`` is symmetric too, so ``volumes @ T =
    volumes``: the chain is reversible with respect to the bin volumes.

    Parameters
    ----------
    kernel_product : callable
        ``kernel_product(v)`` returns ``K @ v`` for a symmetric, non-negative
        kernel ``K`` of shape (n_bins, n_bins) that is zero on rows and
        columns of bins off the track, in float64.
    volumes : np.ndarray, shape (n_bins,)
        Relative volume of each bin, 0 off the track.

    Returns
    -------
    scale : np.ndarray, shape (n_bins,)
        ``d``; 0 for bins whose kernel row is empty or not finite, whose
        rows the caller leaves zero as row normalization would.

    Raises
    ------
    ConfigurationError
        If the rows do not reach ``_UNIFORM_DENSITY_TOLERANCE`` within
        ``_UNIFORM_DENSITY_MAX_ITERATIONS`` iterations.
    """
    row_mass = kernel_product(volumes)
    has_mass = np.isfinite(row_mass) & (row_mass > 0)
    scale = np.zeros_like(row_mass)
    scale[has_mass] = 1.0 / np.sqrt(row_mass[has_mass])
    for _ in range(_UNIFORM_DENSITY_MAX_ITERATIONS):
        row_sums = scale * kernel_product(volumes * scale)
        error = np.abs(row_sums[has_mass] - 1.0)
        # NaN never compares as converged, so it ends in the error below.
        if np.all(error <= _UNIFORM_DENSITY_TOLERANCE):
            return scale
        scale[has_mass] /= np.sqrt(row_sums[has_mass])
    msg = (
        "The random walk could not be scaled to keep a uniform density: rows "
        f"still differ from 1 by {np.max(error):.3g} after "
        f"{_UNIFORM_DENSITY_MAX_ITERATIONS} iterations"
    )
    raise ConfigurationError(
        msg,
        hint="Check movement_var against the bin size and the environment's "
        "track interior; please report this configuration.",
    )


def estimate_movement_var(position: np.ndarray) -> np.ndarray:
    """Estimate the movement variance based on position differences.

    Parameters
    ----------
    position : np.ndarray, shape (n_time, n_position_dim)
        Position of the animal. Steps into or out of a NaN sample are left
        out; no step is taken across a stretch of NaN samples.

    Returns
    -------
    movement_var : np.ndarray, shape (n_position_dim,)
        Variance of the movement per time bin.
    """
    position = position if position.ndim > 1 else position[:, np.newaxis]
    steps = np.diff(position, axis=0)
    return np.cov(steps[~np.any(np.isnan(steps), axis=1)], rowvar=False)


# Entries of a random-walk transition evaluated per block of rows by
# ``_random_walk_on_track_graph`` and ``_euclidean_random_walk``: each
# temporary is 64 Ki float64 (512 KiB), so a block stays in cache and the
# build's transient memory is a few megabytes.
_RANDOM_WALK_BLOCK_ENTRIES = 2**16


def _random_walk_on_track_graph(
    place_bin_centers: np.ndarray,
    movement_mean: float,
    movement_var: float,
    place_bin_center_ind_to_node: np.ndarray,
    distance_between_nodes: dict[int, dict[int, float]],
) -> np.ndarray:
    """Estimate the random walk probabilities from the track graph topology.

    Parameters
    ----------
    place_bin_centers : np.ndarray, shape (n_position_bins,)
        Center positions of the bins (assumed 1D for track graph).
    movement_mean : float
        Mean displacement for the random walk.
    movement_var : float
        Variance of the displacement for the random walk.
    place_bin_center_ind_to_node : np.ndarray, shape (n_position_bins,)
        Mapping from the place bin center index to the corresponding node ID
        in the track graph. Bins not on the track might map to a sentinel value like -1.
    distance_between_nodes : dict[dict]
        Nested dictionary where `distance_between_nodes[node1][node2]` gives the
        shortest path distance between `node1` and `node2` on the track graph.

    Returns
    -------
    random_walk : np.ndarray, shape (n_position_bins, n_position_bins)
        Transition probabilities between place bins based on graph distance.
        Pairs without a distance (bins off the track, or nodes not connected)
        are 0.

    Notes
    -----
    The graph distances are gathered and their Gaussian density evaluated
    in blocks of rows, with one ``scipy.stats.multivariate_normal``; the
    result is bit-identical to evaluating its ``pdf`` at each distance.
    """
    n_bins = place_bin_centers.size
    nodes = list(place_bin_center_ind_to_node)
    state_transition = np.zeros((n_bins, n_bins))
    gaussian = multivariate_normal(mean=movement_mean, cov=movement_var)

    rows_per_block = max(1, _RANDOM_WALK_BLOCK_ENTRIES // max(n_bins, 1))
    for start in range(0, n_bins, rows_per_block):
        block_nodes = nodes[start : start + rows_per_block]
        distance = np.full((len(block_nodes), n_bins), np.nan)
        for row, node in enumerate(block_nodes):
            # Bins off the track (node -1) have no distances.
            node_distances = distance_between_nodes.get(node)
            if node_distances is not None:
                distance[row] = [node_distances.get(other, np.nan) for other in nodes]
        has_distance = ~np.isnan(distance)
        if np.any(has_distance):
            block = state_transition[start : start + len(block_nodes)]
            block[has_distance] = gaussian.pdf(distance[has_distance])

    return state_transition


def _euclidean_random_walk(
    environment: Environment, movement_mean: float, movement_var: float
) -> np.ndarray:
    """Estimate the random walk probabilities from the Euclidean distance.

    Parameters
    ----------
    environment : Environment
        Environment whose ``place_bin_centers_`` define the bins, shape
        (n_position_bins, n_position_dims), or (n_position_bins,) for 1-D.
    movement_mean : float
        Mean displacement added to each bin center.
    movement_var : float
        Covariance of the Gaussian step distribution.

    Returns
    -------
    transition : np.ndarray, shape (n_position_bins, n_position_bins)
        Row ``i`` is the density of ``N(center_i + movement_mean,
        movement_var)`` at every bin center. Square even for one bin, which
        a row-by-row scipy build squeezed to shape (1,).

    Notes
    -----
    The covariance is shared by every row, so it is validated and decomposed
    once by ``scipy.stats.multivariate_normal``, and the log density
    ``-0.5 * (rank * log(2 pi) + log_pdet + |d @ U|^2)`` of every
    displacement ``d = center_j - (center_i + movement_mean)`` is evaluated
    with scipy's whitening matrix ``U``, one coordinate at a time over blocks
    of rows. With a scalar or diagonal covariance (``U`` diagonal, so the
    products it skips are exact zeros) every operation rounds as scipy's
    does, and the result is bit-identical to evaluating
    ``multivariate_normal(center_i + movement_mean, movement_var).pdf`` row
    by row; with a full covariance the whitening's sums of products round
    differently from scipy's matrix product, a relative difference of about
    ``eps * |d @ U|^2``.
    """
    place_bin_centers = np.asarray(environment.place_bin_centers_, dtype=float)
    if place_bin_centers.ndim == 1:
        place_bin_centers = place_bin_centers[:, np.newaxis]
    n_bins = len(place_bin_centers)
    sources = place_bin_centers + movement_mean
    n_dims = sources.shape[1]
    covariance = multivariate_normal(mean=np.zeros(n_dims), cov=movement_var).cov_object
    whitening = covariance.whiten(np.eye(n_dims))  # (n_dims, n_dims)
    log_normalizer = covariance.rank * np.log(2 * np.pi) + covariance.log_pdet
    destinations = [
        np.ascontiguousarray(place_bin_centers[:, dim]) for dim in range(n_dims)
    ]

    transition = np.empty((n_bins, n_bins))
    rows_per_block = max(1, _RANDOM_WALK_BLOCK_ENTRIES // max(n_bins, 1))
    for start in range(0, n_bins, rows_per_block):
        rows = slice(start, start + rows_per_block)
        displacement = [
            destinations[dim][np.newaxis] - sources[rows, dim, np.newaxis]
            for dim in range(n_dims)
        ]
        block = transition[rows]  # a view: filled in place
        for out_dim in range(n_dims):
            # Zero entries of U add exact zeros to the sum; skip them.
            terms = [
                displacement[dim] * whitening[dim, out_dim]
                for dim in range(n_dims)
                if whitening[dim, out_dim] != 0
            ]
            whitened = terms[0]
            for term in terms[1:]:
                whitened += term
            if out_dim == 0:
                np.square(whitened, out=block)
            else:
                block += np.square(whitened, out=whitened)
        block += log_normalizer
        block *= -0.5
        np.exp(block, out=block)
    return transition


class _DropsLegacyEnvironment:
    """Unpickle without the environment that earlier releases stored.

    Before 0.7.0, ``make_state_transition`` stored the environment it was
    built on as ``environment`` (``environment1`` and ``environment2`` for
    ``Uniform``). Pickles made then carry those attributes, which would keep
    the old grid alive and break ``type(t)(**vars(t))``.
    """

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the fields, dropping legacy environment attributes."""
        for name in ("environment", "environment1", "environment2"):
            state.pop(name, None)
        self.__dict__.update(state)


class _EnvironmentBlock:
    """``SupportsStructuredBlock`` defaults of a transition within one environment.

    Its dense block spans the bins of ``environment_name`` in both
    directions, and it reads no graph distances.
    """

    environment_name: str

    def dense_block_shape(self, environments: Sequence[Environment]) -> tuple[int, int]:
        """Return ``(n_bins, n_bins)`` of ``environment_name``, unbuilt."""
        environment = find_environment_by_name(environments, self.environment_name)
        n_bins = len(environment.place_bin_centers_)
        return (n_bins, n_bins)

    def graph_distance_environment(
        self,
        environments: Sequence[Environment],  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> Environment | None:
        """None: ``make_state_transition`` reads no graph distances."""
        return None


def _no_structured_block(transition: object) -> "Block":
    """Refuse a structured block for a transition that has none."""
    from non_local_detector.transition_operators import (
        _DENSE_BLOCK_HINT,
        UnsupportedTransitionError,
    )

    msg = f"{type(transition).__name__} has no structured operator; {_DENSE_BLOCK_HINT}"
    raise UnsupportedTransitionError(msg)


_DIRECTIONS = ("inward", "outward")


def _validate_direction(direction: str | None) -> None:
    """Check a ``RandomWalk.direction``.

    Raises
    ------
    ValidationError
        If it is not None, "inward" or "outward" (case-insensitive).
    """
    if direction is not None and direction.lower() not in _DIRECTIONS:
        msg = f"direction must be 'inward' or 'outward', got {direction!r}"
        raise ValidationError(
            msg, hint="Use direction=None for an unconstrained random walk."
        )


def _validate_movement_var(movement_var: Any, owner: str) -> None:
    """Check a random walk's ``movement_var`` as its Gaussian step reads it.

    The step is ``scipy.stats.multivariate_normal(cov=movement_var)``, so the
    accepted values are those SciPy accepts without ``allow_singular``: a
    positive variance, one positive variance per dimension, or a positive
    definite covariance matrix.

    Parameters
    ----------
    movement_var : float or array_like, shape (), (n_dims,) or (n_dims, n_dims)
        The variance (or covariance) of the displacement in one time step.
    owner : str
        Class name for the error message.

    Raises
    ------
    ValidationError
        If it is not numeric and finite, or not a positive variance or
        positive definite covariance.
    """
    expected = (
        "a finite variance > 0, one per dimension, or a positive definite "
        "covariance matrix"
    )
    hint = (
        "movement_var is the variance of the Gaussian step per time bin, in "
        "squared position units (cm**2), e.g. 6.0."
    )
    msg = f"{owner}.movement_var must be {expected}"
    try:
        covariance = np.asarray(movement_var, dtype=float)
    except (TypeError, ValueError):
        raise ValidationError(
            msg, expected=expected, got=repr(movement_var), hint=hint
        ) from None
    if covariance.ndim > 2 or not np.all(np.isfinite(covariance)):
        raise ValidationError(msg, expected=expected, got=repr(movement_var), hint=hint)
    n_dims = 1 if covariance.ndim == 0 else covariance.shape[0]
    try:
        # Only a probe: a valid but extreme variance (1e-310) overflows in
        # SciPy's pseudo-inverse, which the transition build reports itself.
        with np.errstate(all="ignore"):
            multivariate_normal(mean=np.zeros(n_dims), cov=covariance)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ValidationError(
            msg, expected=expected, got=f"{movement_var!r} ({error})", hint=hint
        ) from None


def _validate_movement_mean(movement_mean: Any) -> None:
    """Check that ``RandomWalk.movement_mean`` is numeric and finite.

    Parameters
    ----------
    movement_mean : float or array_like, shape () or (n_dims,)
        Mean displacement in one time step.

    Raises
    ------
    ValidationError
        If it is not numeric or holds NaN or infinity.
    """
    try:
        mean = np.asarray(movement_mean, dtype=float)
    except (TypeError, ValueError):
        mean = np.array(np.nan)
    if not np.all(np.isfinite(mean)):
        msg = "RandomWalk.movement_mean must be finite"
        raise ValidationError(
            msg,
            expected="a finite displacement, or one per dimension",
            got=repr(movement_mean),
            hint="movement_mean is the mean step per time bin; 0.0 is unbiased.",
        )


@dataclass
class RandomWalk(_DropsLegacyEnvironment, _EnvironmentBlock):
    """A transition where the movement stays locally close in space.

    Attributes
    ----------
    environment_name : str, optional
        Name of environment to fit, defaults to "".
    movement_var : float, optional
        Variance of the displacement in one time step. Defaults to 6.0.
    movement_mean : float, optional
        Mean displacement in one time step. Defaults to 0.0.
    use_manifold_distance : bool, optional
        Whether to use graph distance (if available) or Euclidean distance.
        Defaults to False (Euclidean).
    direction : ("inward", "outward"), optional
        If using manifold distance on a 2D track, constrain movement direction
        relative to the track center (case-insensitive). Defaults to None (no
        constraint).
    use_diffusion : bool, optional
        Not stored. Releases up to 0.5.12 stored it, so their parameter sets
        (for example Spyglass rows) rebuild with it; only False, the default,
        is accepted, as the diffusion random walk it selected was removed.

    Raises
    ------
    ValidationError
        If ``direction`` is not None, "inward" or "outward",
        ``use_diffusion`` is True, ``movement_var`` is not a positive variance
        (or positive definite covariance), or ``movement_mean`` is not finite.

    Notes
    -----
    The walk starts from the Gaussian density ``K_ij`` of the step from bin
    center ``i`` to bin center ``j`` (Euclidean, or along the track graph or
    the grid's graph), zero for bins off the track. Without a mean step or
    a direction ``K`` is symmetric, and the transition is

    ``T = diag(d) K diag(w d)``,

    with ``w`` the bin volumes (the bin widths along a track graph, 1 for
    every bin of a grid) and ``d`` chosen so that every row sums to one. Then
    ``w_i T_ij`` is symmetric, so ``sum_i w_i T_ij = w_j``: with a flat
    likelihood a uniform density stays uniform, at walls, track ends,
    holes and junctions alike. Far from any boundary ``d`` is constant and
    each row is the Gaussian divided by its sum; the boundary correction
    decays like ``exp(-sqrt(pi) x / sd)`` with the distance ``x`` to the
    boundary, and in 1-D the walk is close to reflecting the Gaussian at
    the wall. Truncating ``K`` at the boundary and normalizing each row
    instead would make the stationary distribution proportional to the row
    sums, depleting walls and track ends and piling mass onto junctions.
    On a grid whose bins differ in size (``fit_place_grid_from_edges`` with
    unequal edges) every bin still weighs 1, so the walk keeps an equal mass
    per bin, not a uniform density, stationary there.

    The scaling applies exactly when ``movement_mean`` is zero (every
    component exactly 0) and ``direction`` is None, on a Euclidean grid,
    with ``use_manifold_distance`` and on a track graph. Any other walk,
    with any nonzero ``movement_mean`` however small or with a
    ``direction``, has rows ``K`` divided by their sums over the bins on the
    track, and keeps that construction's boundary bias. On a Euclidean grid
    a nonzero mean shifts the Gaussian, ``K_ij = N(x_j - x_i - mean)``, so
    ``K`` is not symmetric and the symmetric scaling does not apply; a
    ``direction`` keeps only steps toward (or away from) the center, so no
    uniform density can be stationary. Along graph distances (a track graph
    or ``use_manifold_distance``), wherever a nonzero mean is accepted, it
    is not scaled either: ``K_ij = N(d_ij - mean)`` is symmetric, but when
    the Gaussian's peak is off the diagonal the scaling can converge slowly
    or not at all. ``RandomWalkDirection1/2`` keep one triangle of the
    row-normalized ``K``, without the scaling.
    """

    environment_name: str = ""
    movement_var: float = 6.0
    movement_mean: float = 0.0
    use_manifold_distance: bool = False
    direction: Literal["inward", "outward"] | None = None
    use_diffusion: InitVar[bool] = False

    def __post_init__(self, use_diffusion: bool) -> None:
        if use_diffusion:
            msg = "RandomWalk(use_diffusion=True) is no longer supported"
            raise ValidationError(
                msg,
                hint="The diffusion random walk of releases up to 0.5.12 was "
                "removed in 0.5.13. use_manifold_distance=True is the closest: "
                "a Gaussian in distance along the environment, not diffusion.",
            )
        _validate_direction(self.direction)
        _validate_movement_var(self.movement_var, "RandomWalk")
        _validate_movement_mean(self.movement_mean)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore the fields, including those of releases up to 0.5.12.

        Those stored ``use_diffusion`` and neither ``use_manifold_distance``
        nor ``direction``; ``use_diffusion=False`` was this Euclidean walk.
        """
        if state.get("use_diffusion") is False:
            del state["use_diffusion"]
            state.setdefault("use_manifold_distance", False)
            state.setdefault("direction", None)
        super().__setstate__(state)

    def structured_block(self, environments: Sequence[Environment]) -> "Block":
        """Separable Gaussian block of a Euclidean random walk on a complete grid.

        The grid is Cartesian.

        Raises
        ------
        UnsupportedTransitionError
            For a track graph, manifold distance, a direction, a
            non-separable covariance or a grid whose float32 product would
            underflow.
        """
        from non_local_detector.transition_operators import _gaussian_block

        return _gaussian_block(
            self, find_environment_by_name(environments, self.environment_name)
        )

    def graph_distance_environment(
        self, environments: Sequence[Environment]
    ) -> Environment | None:
        """Return the environment whose graph distances the walk reads.

        A manifold-distance random walk reads them; None for a Euclidean one.
        """
        if not self.use_manifold_distance:
            return None
        return find_environment_by_name(environments, self.environment_name)

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create a transition matrix for a given environment.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_position_bins, n_position_bins)
            Transition probabilities; rows of bins on the track sum to one,
            and a uniform density is stationary unless the walk has a mean
            step or a direction (see the class Notes).

        Raises
        ------
        ConfigurationError
            If ``direction`` is set on a path that would ignore it, or the
            scaling that keeps a uniform density does not converge.
        """
        environment = find_environment_by_name(environments, self.environment_name)
        transition_matrix = self._masked_kernel(environment)
        if not self._keeps_uniform_density():
            return _normalize_row_probability(transition_matrix)
        volumes = _bin_volumes(environment)
        scale = _uniform_density_scaling(
            lambda values: transition_matrix @ values, volumes
        )
        transition_matrix *= scale[:, np.newaxis]
        transition_matrix *= (volumes * scale)[np.newaxis, :]
        # Bins with no finite kernel mass stay zero (not NaN from 0 * inf).
        is_empty = scale == 0
        transition_matrix[is_empty] = 0.0
        transition_matrix[:, is_empty] = 0.0
        return transition_matrix

    def _row_normalized(self, environments: Sequence[Environment]) -> np.ndarray:
        """Return the kernel on the track divided by its row sums, without scaling.

        ``RandomWalkDirection1/2`` keep one triangle of this matrix.
        """
        environment = find_environment_by_name(environments, self.environment_name)
        return _normalize_row_probability(self._masked_kernel(environment))

    def _masked_kernel(self, environment: Environment) -> np.ndarray:
        """Return the Gaussian kernel ``K``, zero on rows and columns off the track.

        Raises
        ------
        ConfigurationError
            If ``direction`` is set on a path that would ignore it.
        """
        # ``direction`` is only consulted on the N-D-grid manifold-distance path
        # (no track_graph + use_manifold_distance=True). On every other path it
        # would be silently ignored, so surface the misconfiguration loudly.
        if self.direction is not None and not (
            environment.track_graph is None and self.use_manifold_distance
        ):
            msg = (
                "direction-aware RandomWalk is only applied on an N-D grid "
                "environment with use_manifold_distance=True; got "
                f"track_graph={'set' if environment.track_graph is not None else 'None'}"
                f", use_manifold_distance={self.use_manifold_distance}. The "
                "direction= argument would otherwise be silently ignored."
            )
            raise ConfigurationError(
                (msg),
                hint=(
                    "Set use_manifold_distance=True on an environment without a "
                    "track_graph (a fitted N-D grid), or remove the direction= "
                    "argument."
                ),
            )
        if environment.track_graph is None:
            transition_matrix = self._handle_no_track_graph(environment)
        else:
            # Linearized position
            transition_matrix = self._handle_with_track_graph(environment)
        is_track_interior = environment.is_track_interior_flat_
        transition_matrix[~is_track_interior] = 0.0
        transition_matrix[:, ~is_track_interior] = 0.0
        return transition_matrix

    def _keeps_uniform_density(self) -> bool:
        """Whether the walk is scaled to keep a uniform density.

        Only with ``movement_mean`` exactly zero and no ``direction`` (see the
        class Notes); any other walk is row-normalized.
        """
        return self.direction is None and bool(
            np.all(np.asarray(self.movement_mean) == 0)
        )

    def _handle_no_track_graph(self, environment: Environment) -> np.ndarray:
        """Calculate transition for environments without a defined track graph."""
        if not self.use_manifold_distance:
            transition_matrix = _euclidean_random_walk(
                environment, self.movement_mean, self.movement_var
            )
        else:
            distance_data = environment.distance_between_nodes_
            if isinstance(distance_data, LazyGraphDistances):
                # Deferred graph distances are densified within their own byte
                # budget; falling back to Euclidean would change the model.
                distance_data = distance_data.to_dense()
            if isinstance(distance_data, np.ndarray):
                transition_matrix = (
                    multivariate_normal(mean=self.movement_mean, cov=self.movement_var)
                    .pdf(distance_data.flat)
                    .reshape(distance_data.shape)
                )
            else:
                # Fallback for dict or None case
                transition_matrix = _euclidean_random_walk(
                    environment, self.movement_mean, self.movement_var
                )

            if self.direction is not None:
                if environment.track_graphDD is None or not isinstance(
                    distance_data, np.ndarray
                ):
                    msg = (
                        "direction-aware RandomWalk requires an N-D track graph "
                        "and an array-valued distance_between_nodes_; got "
                        f"track_graphDD={environment.track_graphDD!r}, "
                        "distance_between_nodes_="
                        f"{type(environment.distance_between_nodes_).__name__}."
                    )
                    raise ConfigurationError(
                        (msg),
                        hint=(
                            "Either remove the direction= argument, or fit the "
                            "environment as an N-D grid (do not pass a track_graph) "
                            "so it has a track_graphDD and an array-valued "
                            "distance_between_nodes_."
                        ),
                    )
                # ``direction`` may have been reassigned since construction.
                _validate_direction(self.direction)
                direction_func = {
                    "inward": np.greater_equal,
                    "outward": np.less_equal,
                }[self.direction.lower()]

                centrality = nx.closeness_centrality(
                    environment.track_graphDD, distance="distance"
                )
                center_node_id = list(centrality.keys())[
                    np.argmax(list(centrality.values()))
                ]
                transition_matrix *= direction_func(
                    distance_data[:, [center_node_id]],
                    distance_data[[center_node_id]],
                )

        return transition_matrix

    def _handle_with_track_graph(self, environment: Environment) -> np.ndarray:
        """Calculate transition for environments with a defined track graph (typically 1D)."""
        n_position_dims = environment.place_bin_centers_.shape[1]
        if n_position_dims != 1:
            msg = "Random walk with track graph is only implemented for 1D environments"
            raise NotImplementedError(msg)

        if environment.place_bin_centers_nodes_df_ is not None:
            place_bin_center_ind_to_node = np.asarray(
                environment.place_bin_centers_nodes_df_.node_id
            )
        else:
            msg = "Environment must have defined place_bin_centers_nodes_df_ for track graph"
            raise ValueError(msg)

        return _random_walk_on_track_graph(
            environment.place_bin_centers_,
            self.movement_mean,
            self.movement_var,
            place_bin_center_ind_to_node,
            # A track graph's distances are a dict of dicts (get_track_grid).
            cast(dict[int, dict[int, float]], environment.distance_between_nodes_),
        )


@dataclass
class Uniform(_DropsLegacyEnvironment, _EnvironmentBlock):
    """Transition where all valid destination bins are equally likely.

    Attributes
    ----------
    environment_name : str, optional
        Name of the source environment. Defaults to "".
    environment2_name : str, optional
        Name of the destination environment if different from the source.
        If None, assumes transition within the same environment. Defaults to None.
    """

    environment_name: str = ""
    environment2_name: str | None = None

    def structured_block(self, environments: Sequence[Environment]) -> "Block":
        """Rank-one block from the interior of ``environment_name`` to its target.

        The target is the interior of ``environment2_name`` (or the same
        environment).
        """
        from non_local_detector.transition_operators import UniformBlock

        source = find_environment_by_name(
            environments, self.environment_name
        ).is_track_interior_flat_
        destination = (
            source.copy()
            if self.environment2_name is None
            else find_environment_by_name(
                environments, self.environment2_name
            ).is_track_interior_flat_
        )
        return UniformBlock(
            source,
            destination,
            np.array(1.0 / destination.sum() if destination.any() else 0.0),
        )

    def dense_block_shape(self, environments: Sequence[Environment]) -> tuple[int, int]:
        """``(n_bins1, n_bins2)`` of the two environments."""
        n_bins1, _ = super().dense_block_shape(environments)
        if self.environment2_name is None:
            return (n_bins1, n_bins1)
        environment2 = find_environment_by_name(environments, self.environment2_name)
        return (n_bins1, len(environment2.place_bin_centers_))

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create a uniform transition matrix between environments.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_bins1, n_bins2)
            Row-normalized uniform transition probability matrix.
        """
        environment1 = find_environment_by_name(environments, self.environment_name)
        n_bins1 = environment1.place_bin_centers_.shape[0]

        is_track_interior1 = environment1.is_track_interior_flat_

        if self.environment2_name is None:
            n_bins2 = n_bins1
            is_track_interior2 = is_track_interior1.copy()
        else:
            environment2 = find_environment_by_name(
                environments, self.environment2_name
            )
            n_bins2 = environment2.place_bin_centers_.shape[0]

            is_track_interior2 = environment2.is_track_interior_flat_

        transition_matrix = np.ones((n_bins1, n_bins2))

        transition_matrix[~is_track_interior1] = 0.0
        transition_matrix[:, ~is_track_interior2] = 0.0

        return _normalize_row_probability(transition_matrix)


@dataclass
class Identity(_DropsLegacyEnvironment, _EnvironmentBlock):
    """A transition where the movement must stay within the same place bin.

    Attributes
    ----------
    environment_name : str, optional
        Name of environment to fit. Defaults to "".
    """

    environment_name: str = ""

    def structured_block(self, environments: Sequence[Environment]) -> "Block":
        """Identity block on the interior of ``environment_name``."""
        from non_local_detector.transition_operators import IdentityBlock

        return IdentityBlock(
            find_environment_by_name(
                environments, self.environment_name
            ).is_track_interior_flat_
        )

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create an identity transition matrix for a given environment.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_position_bins, n_position_bins)
            Identity matrix where invalid bins have zero probability.
        """
        environment = find_environment_by_name(environments, self.environment_name)
        n_bins = environment.place_bin_centers_.shape[0]
        transition_matrix = np.identity(n_bins)

        is_track_interior = environment.is_track_interior_flat_
        transition_matrix[~is_track_interior] = 0.0
        transition_matrix[:, ~is_track_interior] = 0.0

        return _normalize_row_probability(transition_matrix)


@dataclass
class EmpiricalMovement(_DropsLegacyEnvironment, _EnvironmentBlock):
    """A transition matrix estimated from the animal's actual movement patterns.

    Attributes
    ----------
    environment_name : str, optional
        Name of environment to fit. Defaults to "".
    encoding_group : str or int, optional
        Name of encoding group to filter data by. Defaults to 0.
    speedup : int, optional
        Factor by which to speed up the estimated transitions. Corresponds to
        taking matrix powers of the one-step transition matrix. Defaults to 1.
    is_time_reversed : bool, optional
        If True, estimate transitions based on p(z_{t-1} | z_t) instead of p(z_{t+1} | z_t).
        Defaults to False.

    Raises
    ------
    ValidationError
        If ``speedup`` is not an integer >= 1.
    """

    environment_name: str = ""
    encoding_group: str | int = 0
    speedup: int = 1
    is_time_reversed: bool = False

    def __post_init__(self) -> None:
        """Reject a ``speedup`` that is not an integer >= 1."""
        # matrix_power(M, 0) is the identity (no movement) and a negative
        # power inverts M; neither is a faster version of the movement.
        try:
            power = operator.index(self.speedup)
        except TypeError:
            power = 0
        if isinstance(self.speedup, (bool, np.bool_)) or power < 1:
            msg = "EmpiricalMovement.speedup must be an integer >= 1"
            raise ValidationError(
                msg,
                expected="an integer >= 1",
                got=repr(self.speedup),
                hint="speedup is the number of observed movement steps per "
                "time bin (the power of the one-step transition matrix); "
                "1 is the observed movement.",
            )

    def structured_block(
        self,
        environments: Sequence[Environment],  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> "Block":
        """None exists; raises ``UnsupportedTransitionError``."""
        return _no_structured_block(self)

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,
    ) -> np.ndarray:
        """Create a transition matrix based on observed animal movement.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext
            Required; its ``position`` is binned. On a track graph,
            multi-dimensional position is linearized and one-column position
            is taken as linear (see ``Environment.decoding_position``). Only
            steps between consecutive time points that are both training
            points, in ``encoding_group``, in this environment (all if
            ``environment_labels`` is None) and finite are counted, so no
            step is taken across an excluded stretch; see
            ``TransitionContext`` for the defaults. A sample beyond the
            grid's outer edges is left out like a non-finite one. Positions
            are binned by ``Environment.get_bin_ind``, so a position in a bin
            off the track interior counts in the nearest interior bin.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_position_bins, n_position_bins)
            Row-normalized transition probability matrix, potentially powered by `speedup`.

        Raises
        ------
        ValueError
            If ``context`` or its ``position`` is None.
        ValidationError
            If no step is left: no two consecutive samples are used.
        """
        if context is None or context.position is None:
            msg = (
                "EmpiricalMovement needs the animal's position: pass "
                "context=TransitionContext(position=...)"
            )
            raise ValueError(msg)
        environment = find_environment_by_name(environments, self.environment_name)

        position = context.position
        n_time = position.shape[0]
        # A context with position has set is_training and the group labels.
        is_training = cast(np.ndarray, context.is_training)
        is_encoding = (
            cast(np.ndarray, context.encoding_group_labels) == self.encoding_group
        )

        if context.environment_labels is None:
            is_environment = np.ones((n_time,), dtype=bool)
        else:
            is_environment = context.environment_labels == self.environment_name

        position = position if position.ndim > 1 else position[:, np.newaxis]
        is_used = is_training & is_encoding & is_environment
        used_position = environment.decoding_position(position[is_used])
        # Steps are formed on the whole series: pairing the used samples after
        # dropping the others would take a step across each excluded stretch.
        position = np.full((n_time, used_position.shape[1]), np.nan)
        position[is_used] = used_position
        # A sample beyond the grid's outer edges is left out like a
        # non-finite one: get_bin_ind would pin it to the edge bin.
        is_in_grid = np.all(
            [
                (position[:, dim] >= edges[0]) & (position[:, dim] <= edges[-1])
                for dim, edges in enumerate(environment.edges_)
            ],
            axis=0,
        )
        is_step = is_in_grid[:-1] & is_in_grid[1:]
        in_step = np.zeros(n_time, dtype=bool)
        in_step[:-1] |= is_step
        in_step[1:] |= is_step
        # Bins as everywhere else in the package: a position in a bin off the
        # track interior (an edge_spacing gap, a rarely visited bin) snaps to
        # the nearest interior bin, which the decoder keeps.
        bin_ind = np.zeros(n_time, dtype=np.intp)
        bin_ind[in_step] = environment.get_bin_ind(position[in_step])
        source, destination = bin_ind[:-1][is_step], bin_ind[1:][is_step]
        if source.size == 0:
            msg = (
                "EmpiricalMovement has no steps to count: no two consecutive "
                "samples remain"
            )
            raise ValidationError(
                msg,
                expected="two consecutive finite samples on the grid in is_training, "
                f"encoding group {self.encoding_group!r} and environment "
                f"{self.environment_name!r}",
                got=f"{int(np.sum(is_used))} of {n_time} samples used",
                hint="Use a contiguous is_training (a step is only counted between "
                "consecutive samples), or another continuous transition.",
            )
        if self.is_time_reversed:
            source, destination = destination, source
        n_bins = environment.place_bin_centers_.shape[0]
        counts = np.bincount(source * n_bins + destination, minlength=n_bins**2)
        state_transition = _normalize_row_probability(
            counts.reshape((n_bins, n_bins)).astype(float)
        )

        return np.linalg.matrix_power(state_transition, self.speedup)


@dataclass
class RandomWalkDirection1(_DropsLegacyEnvironment, _EnvironmentBlock):
    """A Gaussian random walk constrained to move in one direction (increasing index).

    Only valid for 1D environments.

    Attributes
    ----------
    environment_name : str, optional
        Name of environment to fit. Defaults to "".
    movement_var : float, optional
        Variance of the displacement. Defaults to 6.0.

    Raises
    ------
    ValidationError
        If ``movement_var`` is not a positive variance.
    """

    environment_name: str = ""
    movement_var: float = 6.0

    def __post_init__(self) -> None:
        """Reject a ``movement_var`` that is not a positive variance."""
        _validate_movement_var(self.movement_var, "RandomWalkDirection1")

    def structured_block(
        self,
        environments: Sequence[Environment],  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> "Block":
        """None exists; raises ``UnsupportedTransitionError``."""
        return _no_structured_block(self)

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create a unidirectional transition matrix.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_position_bins, n_position_bins)
            Row-normalized upper triangular transition matrix: the upper
            triangle of the Gaussian kernel divided by its row sums, then
            row-normalized again, without ``RandomWalk``'s uniform-density
            scaling.
        """
        random = RandomWalk(self.environment_name, self.movement_var)._row_normalized(
            environments
        )

        return _normalize_row_probability(np.triu(random))


@dataclass
class RandomWalkDirection2(_DropsLegacyEnvironment, _EnvironmentBlock):
    """A Gaussian random walk constrained to move in one direction (decreasing index).

    Only valid for 1D environments.

    Attributes
    ----------
    environment_name : str, optional
        Name of environment to fit. Defaults to "".
    movement_var : float, optional
        Variance of the displacement. Defaults to 6.0.

    Raises
    ------
    ValidationError
        If ``movement_var`` is not a positive variance.
    """

    environment_name: str = ""
    movement_var: float = 6.0

    def __post_init__(self) -> None:
        """Reject a ``movement_var`` that is not a positive variance."""
        _validate_movement_var(self.movement_var, "RandomWalkDirection2")

    def structured_block(
        self,
        environments: Sequence[Environment],  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> "Block":
        """None exists; raises ``UnsupportedTransitionError``."""
        return _no_structured_block(self)

    def make_state_transition(
        self,
        environments: Sequence[Environment],
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create a unidirectional transition matrix.

        Parameters
        ----------
        environments : sequence of Environment
            The model's fitted environments.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (n_position_bins, n_position_bins)
            Row-normalized lower triangular transition matrix: the lower
            triangle of the Gaussian kernel divided by its row sums, then
            row-normalized again, without ``RandomWalk``'s uniform-density
            scaling.
        """
        random = RandomWalk(self.environment_name, self.movement_var)._row_normalized(
            environments
        )

        return _normalize_row_probability(np.tril(random))


class Discrete:
    """Creates a continuous transition matrix for a discrete state space.

    Essentially, there is no continuous state space, so the transition matrix
    is just an identity matrix.
    """

    def __repr__(self) -> str:
        """``Discrete()``: it has no parameters."""
        return "Discrete()"

    @property
    def environment_name(self) -> None:
        """None: a discrete state has no place bins."""
        return None

    def structured_block(
        self,
        environments: Sequence[Environment] = (),  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> "Block":
        """Return the (1, 1) identity block."""
        from non_local_detector.transition_operators import IdentityBlock

        return IdentityBlock(np.ones(1, dtype=bool))

    def dense_block_shape(
        self,
        environments: Sequence[Environment] = (),  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> tuple[int, int]:
        """(1, 1): a discrete state has one bin."""
        return (1, 1)

    def graph_distance_environment(
        self,
        environments: Sequence[Environment] = (),  # noqa: ARG002 -- SupportsStructuredBlock signature
    ) -> Environment | None:
        """None: no graph distances are read."""
        return None

    def make_state_transition(
        self,
        environments: Sequence[Environment] = (),  # noqa: ARG002 -- ContinuousTransition signature
        context: TransitionContext | None = None,  # noqa: ARG002 -- ContinuousTransition signature
    ) -> np.ndarray:
        """Create a continuous transition matrix for a discrete state space.

        Since there is no continuous spatial component, the transition matrix
        is effectively a 1x1 identity matrix representing staying within the
        single discrete "location".

        Parameters
        ----------
        environments : sequence of Environment, optional
            Ignored; a discrete state has no place bins.
        context : TransitionContext, optional
            Ignored; this transition does not depend on the fit data.

        Returns
        -------
        state_transition_matrix : np.ndarray, shape (1, 1)
            The 1x1 identity transition matrix.
        """
        return np.ones((1, 1))


def _is_multi_bin_local(
    observation: ObservationModel, local_position_std: float | None
) -> bool:
    """Return whether a state is a Local state with place bins."""
    return observation.is_local and local_position_std is not None


def _is_block_into_multi_bin_local(
    from_observation: ObservationModel,
    to_observation: ObservationModel,
    local_position_std: float | None,
) -> bool:
    """Return whether a block enters a multi-bin Local state from a spatial state.

    Such a block must be ``Discrete`` or ``Uniform``; a block from No-Spike,
    which has one bin, is uniform over the destination whatever its
    transition.
    """
    return (
        _is_multi_bin_local(to_observation, local_position_std)
        and not from_observation.is_no_spike
    )


def _multi_bin_local_transition(
    transition: ContinuousTransition,
    from_observation: ObservationModel,
    to_observation: ObservationModel,
    local_position_std: float | None,
    block: tuple[int, int],
) -> ContinuousTransition:
    """Return the transition to build for a block with a multi-bin Local state.

    A multi-bin Local state (``local_position_std`` set) has place bins, so a
    ``Discrete`` block into or out of it becomes ``Uniform`` over the Local
    state's environment; a (1, 1) ``Discrete`` block would otherwise be
    broadcast over every bin pair. Other transitions out of it, or between
    other states, are returned unchanged.

    The Local likelihood adds ``log(n_interior_bins)`` to its position
    kernel, which cancels a 1/n chance of entering each Local bin, so a block
    from a spatial state into a multi-bin Local state must be ``Discrete`` or
    ``Uniform``. Any other block leaves the factor uncancelled and scales the
    Local evidence by a factor between 0 and ``n_interior_bins`` per time
    step. A block from No-Spike, which has one bin, is uniform over the
    destination whatever its transition, so it is not refused.

    Parameters
    ----------
    transition : ContinuousTransition
        Continuous transition declared for the block.
    from_observation, to_observation : ObservationModel
        Observation models of the block's source and destination states.
    local_position_std : float or None
        The detector's Local width; None keeps a single-bin Local state.
    block : tuple of int
        ``(from_state, to_state)`` of the block, named in the error.

    Returns
    -------
    transition : ContinuousTransition

    Raises
    ------
    ValidationError
        If a block from a spatial state into a multi-bin Local state is
        neither ``Discrete`` nor ``Uniform``.
    ValueError
        If the ``Discrete`` block joins states in different environments.
    """
    if local_position_std is None:
        return transition
    if _is_block_into_multi_bin_local(
        from_observation, to_observation, local_position_std
    ) and not isinstance(transition, (Discrete, Uniform)):
        from_state, to_state = block
        msg = (
            "A block into the multi-bin Local state must be uniform: "
            f"continuous_transition_types[{from_state}][{to_state}]"
        )
        raise ValidationError(
            msg,
            expected="Discrete() or Uniform() into the Local state",
            got=f"{type(transition).__name__}",
            hint=(
                "The Local state is placed by its position kernel "
                "(local_position_std), so entering it cannot depend on the "
                "previous position. Use Discrete() into Local, or set "
                "local_position_std=None for a one-bin Local state."
            ),
        )
    if not isinstance(transition, Discrete):
        return transition
    if not (from_observation.is_local or to_observation.is_local):
        return transition
    # Cross-environment transitions with multi-bin local are not supported.
    if from_observation.environment_name != to_observation.environment_name:
        msg = (
            f"Cross-environment Discrete() transition between "
            f"'{from_observation.environment_name}' and "
            f"'{to_observation.environment_name}' is not supported with "
            f"multi-bin local (local_position_std is set). Use explicit "
            f"Uniform(environment_name=..., environment2_name=...) instead."
        )
        raise ValueError(msg)
    local_observation = (
        from_observation if from_observation.is_local else to_observation
    )
    return Uniform(environment_name=local_observation.environment_name)


def _check_continuous_transition(transition: object) -> None:
    """Check that a transition has the ``ContinuousTransition`` members.

    Raises
    ------
    ValidationError
        If it lacks ``make_state_transition`` or ``environment_name``.
    """
    if not isinstance(transition, ContinuousTransition):
        missing = [
            name
            for name in ("make_state_transition", "environment_name")
            if not hasattr(transition, name)
        ]
        msg = f"{type(transition).__name__} is not a ContinuousTransition"
        raise ValidationError(
            msg,
            expected=(
                "make_state_transition(environments, context=None) and an "
                "environment_name attribute"
            ),
            got=f"an object without {' or '.join(missing)}",
            hint=(
                "Give the transition an environment_name: the environment of "
                "its source bins, or None if it has no place bins."
            ),
        )


@runtime_checkable
class _NamesDestinationEnvironment(Protocol):
    """A transition into another environment, such as ``Uniform``."""

    @property
    def environment2_name(self) -> str | None:
        """Name of the destination environment; None for the source's."""
        ...


def _declared_destination(transition: ContinuousTransition) -> str | None:
    """Return the environment a transition moves into.

    This is its ``environment2_name`` when set, else its ``environment_name``.
    """
    if (
        isinstance(transition, _NamesDestinationEnvironment)
        and transition.environment2_name is not None
    ):
        return transition.environment2_name
    return transition.environment_name


def _check_block_environments(
    transition: ContinuousTransition,
    environments: Sequence[Environment],
    source_environment_name: str | None,
    destination_environment_name: str | None,
    source_size: int,
    target_size: int,
) -> None:
    """Check the environments a transition declares against its block's states.

    The dense and the structured constructors call this for every block, so
    a mismatch raises the same error from both. A block into a one-bin state
    (probability 1 into its single bin) and a transition without place bins
    (``environment_name=None``, as ``Discrete``) are not checked here.

    Parameters
    ----------
    transition : ContinuousTransition
        Continuous transition declared for the block.
    environments : sequence of Environment
        Environments in which the declared names are looked up.
    source_environment_name, destination_environment_name : str or None
        Environments of the block's source and destination states (their
        observation models' ``environment_name``); None when unknown, which
        skips that comparison.
    source_size, target_size : int
        Bins of the source and destination states.

    Raises
    ------
    ValidationError
        If a declared environment does not exist, the declared destination
        (``environment2_name`` when set, else ``environment_name``) is not
        the destination state's environment, or, between two spatial states,
        the declared source (``environment_name``) is not the source state's.
    """
    if target_size == 1 or transition.environment_name is None:
        return
    declared_source = transition.environment_name
    declared_destination = cast(str, _declared_destination(transition))
    find_environment_by_name(environments, declared_source)
    find_environment_by_name(environments, declared_destination)
    checks = [("destination", declared_destination, destination_environment_name)]
    if source_size > 1:
        checks.insert(0, ("source", declared_source, source_environment_name))
    for role, declared, state_environment in checks:
        if state_environment is not None and declared != state_environment:
            msg = (
                f"{type(transition).__name__} declares {role} environment "
                f"{declared!r}, but the {role} state is in environment "
                f"{state_environment!r}"
            )
            raise ValidationError(
                msg,
                expected=f"{role} environment {state_environment!r}",
                got=f"{role} environment {declared!r}",
                hint=(
                    "Name the states' environments in the transition: "
                    "environment_name is the source, and environment2_name "
                    "(Uniform) the destination when it differs, e.g. "
                    f"Uniform({declared_source!r}, {state_environment!r})."
                    if role == "destination"
                    else "Name the source state's environment in the "
                    "transition's environment_name."
                ),
            )


def _scalar_to_spatial_destination(
    transition: ContinuousTransition, environments: Sequence[Environment]
) -> np.ndarray:
    """Destination bins of a block from a state without place bins.

    A block from a single-bin state (such as Local or No-Spike) to a spatial
    state is uniform over the interior bins of the transition's declared
    destination environment (``environment2_name`` when set, else
    ``environment_name``), whatever the transition;
    ``_check_block_environments`` checks that this is the destination
    state's environment.

    Parameters
    ----------
    transition : ContinuousTransition
        Continuous transition declared for the block.
    environments : sequence of Environment
        Environments in which the declared destination is looked up.

    Returns
    -------
    destination : np.ndarray, shape (n_destination_bins,)
        Boolean interior mask of the destination environment.

    Raises
    ------
    ValidationError
        If the transition's ``environment_name`` is None, or its declared
        destination names no environment.
    """
    destination = _declared_destination(transition)
    if destination is None:
        # No fallback may broadcast a scalar block across the destination bins.
        msg = (
            f"{type(transition).__name__} has environment_name=None, so it "
            "cannot set a block from a one-bin state to a spatial state"
        )
        raise ValidationError(
            msg,
            hint=(
                "Use a transition naming the destination environment, e.g. "
                "Uniform(environment_name=...)."
            ),
        )
    return find_environment_by_name(environments, destination).is_track_interior_flat_


def _check_block_shape(
    transition: object, shape: tuple[int, ...], expected: tuple[int, int]
) -> None:
    """Check the shape of a transition's block against its two states.

    Used for the dense block, a planned structured block and a planned dense
    shape alike, so every representation reports a mismatch the same way.

    Raises
    ------
    ValidationError
        If ``shape`` is not ``expected``.
    """
    if tuple(shape) == expected:
        return
    msg = (
        f"{type(transition).__name__} gives a block with the wrong shape for "
        "its two states"
    )
    raise ValidationError(
        msg,
        expected=f"shape {expected}, (source state bins, destination state bins)",
        got=f"shape {tuple(shape)}",
        hint=(
            "Return one row per bin of the source state's environment and "
            "one column per bin of the destination state's environment; a "
            "Discrete transition joins only states without place bins."
        ),
    )


def _check_interior_destinations(
    transition: ContinuousTransition,
    environments: Sequence[Environment],
    block: np.ndarray,
) -> None:
    """Check that no interior bin moves mass onto an exterior bin.

    The model holds interior bins only, so such mass is discarded. Rows of
    exterior bins hold no probability and are not read. A block without place
    bins (between two one-bin states, as ``Discrete`` gives) is not checked.

    Parameters
    ----------
    transition : ContinuousTransition
        Continuous transition that built the block.
    environments : sequence of Environment
        Environments in which its declared names are looked up.
    block : np.ndarray, shape (n_source_bins, n_destination_bins)
        Its block.

    Raises
    ------
    ValidationError
        If a row of an interior bin puts more than
        ``PROBABILITY_SUM_TOLERANCE`` on exterior bins.
    """
    if block.shape == (1, 1) or transition.environment_name is None:
        return
    is_source_interior = find_environment_by_name(
        environments, transition.environment_name
    ).is_track_interior_flat_
    is_destination_exterior = ~find_environment_by_name(
        environments, cast(str, _declared_destination(transition))
    ).is_track_interior_flat_
    exterior_mass = block[np.ix_(is_source_interior, is_destination_exterior)].sum(
        axis=1
    )
    if np.any(exterior_mass > PROBABILITY_SUM_TOLERANCE):
        msg = (
            f"{type(transition).__name__}.make_state_transition moves mass onto "
            "exterior bins, where it would be discarded"
        )
        raise ValidationError(
            msg,
            expected="columns of exterior bins zero in the rows of interior bins",
            got=f"up to {exterior_mass.max():g} of a row's mass on exterior bins",
            hint="Zero the columns of ~environment.is_track_interior_flat_ and "
            "keep a row's mass on interior bins, as the built-in transitions do.",
        )


def _make_transition_block(
    transition: ContinuousTransition,
    environments: Sequence[Environment],
    context: TransitionContext | None,
    shape: tuple[int, int],
) -> np.ndarray:
    """Call ``transition.make_state_transition(environments, context)``.

    The block it returns is checked.

    Parameters
    ----------
    transition : ContinuousTransition
        Continuous transition whose block is built.
    environments : sequence of Environment
        Environments passed to ``make_state_transition``.
    context : TransitionContext or None
        Context passed to ``make_state_transition``. A ``_RebuildContext``
        marks a load, which skips the exterior-mass check: what a fit accepted
        must load.
    shape : tuple of int
        ``(n_source_bins, n_destination_bins)`` of the two states.

    Returns
    -------
    state_transition_matrix : np.ndarray, shape (n_source_bins, n_destination_bins)

    Raises
    ------
    ValidationError
        If ``make_state_transition`` cannot take ``(environments, context)``,
        as a custom transition written before ``context`` existed, or returns
        a block that is not ``shape``, has negative values, has a row that
        sums to more than 1 (beyond ``PROBABILITY_SUM_TOLERANCE``), or moves
        an interior bin's mass to exterior bins.
    DataError
        If the block has NaN or infinite values.
    """
    name = type(transition).__name__
    try:
        inspect.signature(transition.make_state_transition).bind(environments, context)
    except TypeError:
        msg = (
            f"{name}.make_state_transition cannot be "
            "called as make_state_transition(environments, context)"
        )
        raise ValidationError(
            msg,
            hint=(
                "Continuous transitions receive the fit data as a second "
                "argument; add `context=None` to the method's parameters, "
                "e.g. `def make_state_transition(self, environments, "
                "context=None)`."
            ),
        ) from None
    block = np.asarray(transition.make_state_transition(environments, context))
    _check_block_shape(transition, block.shape, shape)
    label = f"{name}.make_state_transition(...)"
    val.ensure_all_finite(block, label)
    val.ensure_all_non_negative(block, label)
    val.ensure_substochastic_matrix(block, label)
    # What a fit accepted must load, including fits from before this check.
    if not isinstance(context, _RebuildContext):
        _check_interior_destinations(transition, environments, block)
    return block
