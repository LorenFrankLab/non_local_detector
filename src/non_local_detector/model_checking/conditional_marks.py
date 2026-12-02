"""Analytical conditional CDFs for fixed Gaussian-mixture mark models.

The sequential transform conditions component responsibilities and Gaussian
parameters on observed position and preceding marks. Query marks never fit a
distribution or empirical CDF. The sequential CDFs run as one compiled float64
JAX pass per block of query rows, on the default device; temporary arrays
scale with the block size times the number of components, and full
covariances add a regression gain of components times coordinates per mark
feature.
"""

from collections.abc import Callable, Sequence
from numbers import Integral
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import betainc, gammaln, ndtr
from numpy.typing import ArrayLike

from non_local_detector.discrete_state_transitions import _float64_jax
from non_local_detector.likelihoods.mark_reference import MarkReference

__all__ = [
    "GaussianMixtureConditionalCDF",
    "gaussian_mixture_rosenblatt_transform",
]


class GaussianMixtureConditionalCDF:
    """A training-fixed callable ``(times, observed_marks, feature_order)``.

    Parameters
    ----------
    weights : array_like, shape (n_components,)
        Nonnegative fitted component weights with positive total mass.
    means : array_like, shape (n_components, n_position_dims + n_features)
        Fitted means. Position coordinates precede mark coordinates.
    covariances : array_like
        Full ``(K,D,D)``, tied ``(D,D)``, diagonal ``(K,D)``, or spherical
        ``(K,)`` fitted covariances, according to ``covariance_type``.
    covariance_type : {"full", "tied", "diag", "spherical"}, default="full"
        Covariance parameterization. Diagonal/spherical evaluation avoids full
        covariance matrices, which is useful for KDE components.
    n_position_dims : int, default=0
        Number of leading position coordinates to condition on.
    position_at_time : callable or None
        Maps a query time vector to its ``(n_queries,n_position_dims)`` observed
        positions. Required by the callable interface when position is modeled;
        ``transform`` can instead accept positions directly.
    batch_size : int, default=128
        Maximum query rows evaluated together. Workspace is proportional to
        ``batch_size * n_components * n_conditioning_coordinates``.

    Notes
    -----
    Parameters are copied and made read-only. A diagnostic remains fixed when
    the original encoding model is subsequently refitted. Positions and all
    preceding marks condition mixture weights, rather than merely rearranging
    marginal CDF output columns. Correct held-out transforms have independent
    uniform coordinates for a correctly specified continuous mark model.
    """

    def __init__(
        self,
        weights: ArrayLike,
        means: ArrayLike,
        covariances: ArrayLike,
        covariance_type: str = "full",
        *,
        n_position_dims: int = 0,
        position_at_time: Callable[[np.ndarray], ArrayLike] | None = None,
        batch_size: int = 128,
    ) -> None:
        weights = np.array(weights, dtype=float, copy=True)
        means = np.array(means, dtype=float, copy=True)
        covariance = np.array(covariances, dtype=float, copy=True)
        if means.ndim != 2 or means.shape[0] == 0 or means.shape[1] == 0:
            msg = "means must be a finite nonempty component-by-coordinate matrix"
            raise ValueError(msg)
        if (
            weights.shape != (means.shape[0],)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or not np.any(weights > 0)
        ):
            msg = "weights must be finite nonnegative component weights with positive total mass"
            raise ValueError(msg)
        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, Integral)  # type: ignore[unreachable]  # runtime validation of a typed argument
            or batch_size < 1  # type: ignore[unreachable]  # runtime validation of a typed argument
        ):
            msg = "batch_size must be a positive integer"
            raise ValueError(msg)
        if (  # type: ignore[unreachable]  # mypy treats the batch_size check above as always true
            isinstance(n_position_dims, bool)
            or not isinstance(n_position_dims, Integral)
            or not 0 <= n_position_dims < means.shape[1]
        ):
            msg = "n_position_dims must leave at least one mark feature"
            raise ValueError(msg)
        n_components, n_dims = means.shape
        self._n_given_components: int = n_components
        if covariance_type == "full":
            expected = (n_components, n_dims, n_dims)
        elif covariance_type == "tied":
            expected = (n_dims, n_dims)
        elif covariance_type == "diag":
            expected = (n_components, n_dims)
        elif covariance_type == "spherical":
            expected = (n_components,)
        else:
            msg = "covariance_type must be full, tied, diag, or spherical"
            raise ValueError(msg)
        if covariance.shape != expected:
            msg = f"covariances must be finite with shape {expected}"
            raise ValueError(msg)
        keep = weights > 0
        self._kept_components: np.ndarray = np.flatnonzero(keep)
        means, weights = means[keep], weights[keep]
        weights = weights / weights.max()
        weights = weights / weights.sum()
        if covariance_type == "tied":
            covariance = np.broadcast_to(
                covariance, (len(weights), n_dims, n_dims)
            ).copy()
        else:
            covariance = covariance[keep]
        if not np.isfinite(means).all() or not np.isfinite(covariance).all():
            msg = "Positive-weight Gaussian component parameters must be finite"
            raise ValueError(msg)
        self.variances: np.ndarray | None = None
        self.covariances: np.ndarray | None = None
        if covariance_type in ("diag", "spherical"):
            if covariance_type == "spherical":
                covariance = np.broadcast_to(
                    covariance[:, None], (len(weights), n_dims)
                ).copy()
            if np.any(covariance <= 0):
                msg = "Gaussian component variances must be positive"
                raise ValueError(msg)
            self.variances = covariance
        else:
            # Fitted covariances are symmetric only to rounding (scikit-learn's
            # differ from their transposes by about 1e-14); symmetrize those.
            transposed = np.swapaxes(covariance, 1, 2)
            scale = np.abs(covariance).max(axis=(1, 2), keepdims=True)
            if not np.all(np.abs(covariance - transposed) <= 1e-10 * scale):
                msg = "Gaussian component covariances must be symmetric"
                raise ValueError(msg)
            covariance = 0.5 * (covariance + transposed)
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError as exc:
                msg = "Gaussian component covariances must be positive definite"
                raise ValueError(msg) from exc
            self.covariances = covariance
        self.weights: np.ndarray = weights
        self.means: np.ndarray = means
        self.n_position_dims: int = int(n_position_dims)
        self.n_features: int = n_dims - self.n_position_dims
        self.position_at_time: Callable[[np.ndarray], ArrayLike] | None = (
            position_at_time
        )
        self.batch_size: int = int(batch_size)
        self._recipes: dict[
            tuple[int, ...], list[tuple[np.ndarray, np.ndarray, np.ndarray]]
        ] = {}
        self._position_precision: np.ndarray | None = None
        self._position_log_normalizer: np.ndarray | None = None
        if self.n_position_dims and self.covariances is not None:
            chol = np.linalg.cholesky(
                self.covariances[:, : self.n_position_dims, : self.n_position_dims]
            )
            self._position_precision = np.swapaxes(np.linalg.inv(chol), 1, 2)
            self._position_log_normalizer = np.log(
                np.diagonal(chol, axis1=1, axis2=2)
            ).sum(axis=1) + 0.5 * self.n_position_dims * np.log(2 * np.pi)
        for fitted in (self.weights, self.means, self.variances, self.covariances):
            if fitted is not None:
                fitted.setflags(write=False)

    @classmethod
    def from_gmm(
        cls,
        model: Any,
        *,
        n_position_dims: int = 0,
        position_at_time: Callable[[np.ndarray], ArrayLike] | None = None,
        batch_size: int = 128,
    ) -> "GaussianMixtureConditionalCDF":
        """Capture a fitted GMM's parameters, supporting every covariance type.

        Parameters
        ----------
        model : sklearn.mixture.GaussianMixture
            Fitted Gaussian mixture; must expose ``weights_``, ``means_``,
            ``covariances_`` and ``covariance_type``.
        n_position_dims : int, optional
            Number of leading position coordinates of the mixture to condition
            on, by default 0.
        position_at_time : callable or None, optional
            Maps a query time vector to its ``(n_queries, n_position_dims)``
            observed positions, by default None.
        batch_size : int, optional
            Maximum query rows evaluated together, by default 128.

        Returns
        -------
        cdf : GaussianMixtureConditionalCDF
            Conditional CDF built from the model's parameters.
        """
        model._check_fitted()
        return cls(
            model.weights_,
            model.means_,
            model.covariances_,
            model.covariance_type,
            n_position_dims=n_position_dims,
            position_at_time=position_at_time,
            batch_size=batch_size,
        )

    @classmethod
    def from_kde(
        cls,
        encoding_marks: ArrayLike,
        waveform_std: ArrayLike,
        *,
        weights: ArrayLike | None = None,
        encoding_positions: ArrayLike | None = None,
        position_std: ArrayLike | None = None,
        position_at_time: Callable[[np.ndarray], ArrayLike] | None = None,
        batch_size: int = 128,
    ) -> "GaussianMixtureConditionalCDF":
        """Build the exact Gaussian-mixture CDF of a fixed mark or joint KDE.

        The component means are encoding samples and component weights are
        encoding spike weights. With positions, the conditional weights include
        their position-kernel densities. No query sample fits a component.

        Parameters
        ----------
        encoding_marks : array_like, shape (n_encoding_spikes, n_features)
            Marks of the encoding spikes; they are the component means.
        waveform_std : array_like, shape (n_features,) or scalar
            Gaussian kernel standard deviation of each mark feature.
        weights : array_like, shape (n_encoding_spikes,), optional
            Encoding spike weights; equal weights by default.
        encoding_positions : array_like, shape (n_encoding_spikes, n_position_dims), optional
            Positions of the encoding spikes. If given, the mixture also models
            position and `position_std` is required, by default None.
        position_std : array_like, shape (n_position_dims,) or scalar, optional
            Gaussian kernel standard deviation of each position dimension.
            Required with `encoding_positions`.
        position_at_time : callable or None, optional
            Maps a query time vector to its ``(n_queries, n_position_dims)``
            observed positions, by default None.
        batch_size : int, optional
            Maximum query rows evaluated together, by default 128.

        Returns
        -------
        cdf : GaussianMixtureConditionalCDF
            Conditional CDF of the KDE as a diagonal-covariance Gaussian
            mixture.
        """
        marks = np.asarray(encoding_marks, dtype=float)
        if marks.ndim != 2:
            msg = "encoding_marks must be a two-dimensional matrix"
            raise ValueError(msg)
        std = np.broadcast_to(np.asarray(waveform_std, dtype=float), (marks.shape[1],))
        n_position_dims = 0
        means = marks
        if encoding_positions is not None:
            positions = np.asarray(encoding_positions, dtype=float)
            if (
                positions.ndim != 2
                or positions.shape[0] != marks.shape[0]
                or position_std is None
            ):
                msg = "encoding_positions must align with marks and have position_std"
                raise ValueError(msg)
            n_position_dims = positions.shape[1]
            std = np.concatenate(
                (
                    np.broadcast_to(
                        np.asarray(position_std, dtype=float), (n_position_dims,)
                    ),
                    std,
                )
            )
            means = np.concatenate((positions, marks), axis=1)
        if not np.isfinite(std).all() or np.any(std <= 0):
            msg = "KDE standard deviations must be finite and positive"
            raise ValueError(msg)
        mixture_weights = np.ones(marks.shape[0]) if weights is None else weights
        variances = np.broadcast_to(std**2, means.shape)
        return cls(
            mixture_weights,
            means,
            variances,
            "diag",
            n_position_dims=n_position_dims,
            position_at_time=position_at_time,
            batch_size=batch_size,
        )

    def _feature_order(
        self, feature_order: Sequence[int] | np.ndarray | None
    ) -> np.ndarray:
        order = (
            np.arange(self.n_features)
            if feature_order is None
            else np.asarray(feature_order)
        )
        if (
            order.shape != (self.n_features,)
            or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(self.n_features))
        ):
            msg = "feature_order must be a permutation of every mark coordinate"
            raise ValueError(msg)
        return order

    def _conditional_recipes(
        self, order: np.ndarray
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        key = tuple(int(i) for i in order)
        if key not in self._recipes:
            # Keep only the latest order; random permutations must not grow a
            # factorial number of component-parameter caches.
            self._recipes.clear()
            prefix = list(range(self.n_position_dims))
            recipes = []
            for coordinate in self.n_position_dims + order:
                if self.variances is not None:
                    gain = np.empty((len(self.weights), 0))
                    variance = self.variances[:, coordinate]
                elif not prefix:
                    assert (
                        self.covariances is not None
                    )  # set whenever variances is None
                    gain = np.zeros((len(self.weights), 0))
                    variance = self.covariances[:, coordinate, coordinate]
                else:
                    assert (
                        self.covariances is not None
                    )  # set whenever variances is None
                    covariance_prefix = self.covariances[:, prefix][:, :, prefix]
                    cross_covariance = self.covariances[:, prefix, coordinate]
                    gain = np.linalg.solve(
                        covariance_prefix, cross_covariance[..., None]
                    )[..., 0]
                    # Last Cholesky diagonal is the conditional standard deviation.
                    # This avoids cancellation in variance - cross*inverse*cross.
                    indices = [*prefix, int(coordinate)]
                    chol = np.linalg.cholesky(
                        self.covariances[:, indices][:, :, indices]
                    )
                    variance = chol[:, -1, -1] ** 2
                recipes.append((np.asarray(prefix, dtype=int), gain, np.sqrt(variance)))
                prefix.append(int(coordinate))
            self._recipes[key] = recipes
        return self._recipes[key]

    def _ordered_parameters(
        self, order: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Component parameters with the mark features in conditioning order.

        Parameters
        ----------
        order : np.ndarray, shape (n_features,)
            Conditioning order of the mark features.

        Returns
        -------
        means : np.ndarray, shape (n_components, n_position_dims + n_features)
            Position coordinates, then the mark features in ``order``.
        std : np.ndarray, shape (n_features, n_components)
            Each feature's standard deviation given the coordinates before it.
        gain : np.ndarray or None
            Shape ``(n_features, n_components, n_position_dims + n_features)``:
            each feature's regression on the coordinates before it in the
            order of ``means``, zero on the others. None for diagonal
            covariances, whose features are independent given the component.
        """
        recipes = self._conditional_recipes(order)
        columns = np.concatenate(
            (np.arange(self.n_position_dims), self.n_position_dims + order)
        )
        means = self.means[:, columns]
        std = np.stack([feature_std for _, _, feature_std in recipes])
        if self.variances is not None:
            return means, std, None
        gain = np.zeros((self.n_features, *means.shape))
        for feature, (_, feature_gain, _) in enumerate(recipes):
            gain[feature, :, : feature_gain.shape[1]] = feature_gain
        return means, std, gain

    def transform(
        self,
        observed_marks: ArrayLike,
        *,
        feature_order: Sequence[int] | np.ndarray | None = None,
        given_positions: ArrayLike | None = None,
        component_log_weights: Callable[[int, int], np.ndarray]
        | ArrayLike
        | None = None,
        background: MarkReference | None = None,
        background_log_ratio: ArrayLike = -np.inf,
    ) -> np.ndarray:
        """Evaluate sequential fitted CDFs in the requested conditioning order.

        Blocks of ``batch_size`` query rows run as one compiled float64 JAX
        pass each, on JAX's default device, whatever JAX's global 64-bit
        mode.

        Parameters
        ----------
        observed_marks : array_like, shape (n_queries, n_features)
            Marks to transform; must be finite.
        feature_order : sequence of int, optional
            Conditioning order of the mark features; identity by default.
        given_positions : array_like, shape (n_queries, n_position_dims), optional
            Positions conditioning the mixture when it models position.
        component_log_weights : callable or array_like, optional
            Log weights multiplying the fitted weights of the components,
            which condition a mark-only mixture on something other than a
            Gaussian position, such as a heat kernel. Either a callable
            ``component_log_weights(first, last)`` returning the log weight of
            every component for query rows ``first:last``, shape
            ``(last - first, n_components)``, or an array of shape
            ``(n_components,)`` applied to every row. Columns follow the
            components passed to the constructor, including zero-weight ones.
        background : MarkReference, optional
            A mark density outside the fitted mixture, such as the decoder's
            background ``q(m)``, mixed with it: each row's distribution is
            ``(f(m | x) + r q(m)) / (1 + r)``, with ``f`` the fitted mixture
            conditioned on the position and weighted by
            ``component_log_weights``, and ``r`` the row's
            ``exp(background_log_ratio)``. Its features are independent
            Student-t variables, so its own conditionals are their CDFs.
        background_log_ratio : float or array_like, shape (n_queries,)
            ``log r``, by default ``-inf`` (no background); ``+inf`` leaves the
            background alone, for a row where the fitted mixture has no mass.

        Returns
        -------
        cdf : np.ndarray, shape (n_queries, n_features)
            Column ``l`` is the CDF of feature ``feature_order[l]`` given the
            position and the features before it in that order.
        """
        marks = np.asarray(observed_marks, dtype=float)
        if (
            marks.ndim != 2
            or marks.shape[1] != self.n_features
            or not np.isfinite(marks).all()
        ):
            msg = "observed_marks must be finite with the fitted mark dimensionality"
            raise ValueError(msg)
        positions = (
            np.empty((len(marks), 0))
            if given_positions is None
            else np.asarray(given_positions, dtype=float)
        )
        if (
            positions.shape != (len(marks), self.n_position_dims)
            or not np.isfinite(positions).all()
        ):
            msg = "given_positions must be finite and match query rows and fitted position dimensions"
            raise ValueError(msg)
        order = self._feature_order(feature_order)
        means, std, gain = self._ordered_parameters(order)
        log_weights = np.log(self.weights)[None]
        row_log_weights = None
        if callable(component_log_weights):
            row_log_weights = component_log_weights
        elif component_log_weights is not None:
            given = np.asarray(component_log_weights, dtype=float)
            if given.shape != (self._n_given_components,):
                msg = "component_log_weights must give one log weight per component"
                raise ValueError(msg)
            log_weights = log_weights + given[self._kept_components]
        values = np.concatenate((positions, marks[:, order]), axis=1)
        n_rows = len(values)
        log_ratio = np.broadcast_to(
            np.asarray(background_log_ratio, dtype=float), (n_rows,)
        )
        if background is None:
            log_ratio = np.full(n_rows, -np.inf)
            # Any finite Student-t: its weight is zero.
            reference = (np.zeros(self.n_features), np.ones(self.n_features), 1.0)
        else:
            if background.location.shape != (self.n_features,):
                msg = "background must have one location per mark feature"
                raise ValueError(msg)
            reference = (
                background.location[order],
                background.scale[order],
                background.degrees_of_freedom,
            )
        if np.any(np.isnan(log_ratio)):
            msg = "background_log_ratio must not be NaN"
            raise ValueError(msg)
        if n_rows == 0:
            return np.empty((0, self.n_features))
        # A power of two at most batch_size: few distinct compiled shapes.
        block = min(self.batch_size, 1 << int(np.ceil(np.log2(n_rows))))
        position_variance = position_precision = position_log_normalizer = None
        if self.n_position_dims and self.variances is not None:
            position_variance = self.variances[:, : self.n_position_dims]
        elif self.n_position_dims:
            position_precision = self._position_precision
            position_log_normalizer = self._position_log_normalizer
        blocks = []
        with _float64_jax():
            parameters = jax.tree_util.tree_map(
                jnp.asarray,
                (
                    means,
                    std,
                    gain,
                    position_variance,
                    position_precision,
                    position_log_normalizer,
                ),
            )
            fixed_log_weights = jnp.asarray(log_weights)
            reference_parameters = tuple(jnp.asarray(r, dtype=float) for r in reference)
            for first in range(0, n_rows, block):
                last = min(first + block, n_rows)
                # Pad the last block with copies of its last row, so every
                # block has the same shape and compiles once.
                rows = np.minimum(np.arange(first, first + block), last - 1)
                block_log_weights = fixed_log_weights
                if row_log_weights is not None:
                    given = np.asarray(row_log_weights(first, last), dtype=float)
                    block_log_weights = fixed_log_weights + jnp.asarray(
                        given[rows - first][:, self._kept_components]
                    )
                blocks.append(
                    (
                        _sequential_cdf_block(
                            jnp.asarray(values[rows]),
                            block_log_weights,
                            *parameters,
                            jnp.asarray(log_ratio[rows]),
                            *reference_parameters,
                        ),
                        last - first,
                    )
                )
            result = np.concatenate(
                [np.asarray(cdf, dtype=float)[:n] for (cdf, _), n in blocks]
            )
            finite = np.concatenate([np.asarray(ok)[:n] for (_, ok), n in blocks])
        if not finite.all():
            msg = "conditioning density is outside the float64 numerical range"
            raise ValueError(msg)
        # Summing normalized positive component probabilities can stray a few
        # ulps beyond a CDF endpoint. Restore the mathematical [0, 1] bounds.
        return cast(np.ndarray, np.clip(result, 0.0, 1.0))

    def __call__(
        self, times: np.ndarray, observed_marks: np.ndarray, feature_order: np.ndarray
    ) -> np.ndarray:
        """Adapt fixed mixture CDFs to ``interval_rescaling_transform``."""
        times = np.asarray(times, dtype=float)
        if times.shape != (len(observed_marks),) or not np.isfinite(times).all():
            msg = "times must be finite and have one value per mark"
            raise ValueError(msg)
        positions = None
        if self.n_position_dims:
            if self.position_at_time is None:
                msg = "Position-conditioned CDF needs position_at_time or transform(given_positions=...)"
                raise ValueError(msg)
            positions = self.position_at_time(times)
        return self.transform(
            observed_marks, feature_order=feature_order, given_positions=positions
        )


_HALF_LOG_2PI = 0.5 * float(np.log(2 * np.pi))


def _student_t_cdf(z: jax.Array, dof: jax.Array) -> jax.Array:
    """Evaluate the standard Student-t CDF with the regularized incomplete beta."""
    tail = 0.5 * betainc(0.5 * dof, 0.5, dof / (dof + z * z))
    return jnp.where(z < 0, tail, 1.0 - tail)


def _student_t_log_pdf(z: jax.Array, dof: jax.Array) -> jax.Array:
    """Evaluate the standard Student-t log density, as ``MarkReference.log_density``."""
    return (
        gammaln(0.5 * (dof + 1.0))
        - gammaln(0.5 * dof)
        - 0.5 * jnp.log(dof * jnp.pi)
        - 0.5 * (dof + 1.0) * jnp.log1p(z * z / dof)
    )


@jax.jit
def _sequential_cdf_block(
    values: jax.Array,
    log_weights: jax.Array,
    means: jax.Array,
    std: jax.Array,
    gain: jax.Array | None,
    position_variance: jax.Array | None,
    position_precision: jax.Array | None,
    position_log_normalizer: jax.Array | None,
    background_log_ratio: jax.Array,
    background_location: jax.Array,
    background_scale: jax.Array,
    background_dof: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Sequential conditional CDFs of one block of query rows.

    Parameters
    ----------
    values : jax.Array, shape (n_rows, n_position_dims + n_features)
        Each row's position, then its marks in conditioning order.
    log_weights : jax.Array, shape (n_rows, n_components) or (1, n_components)
        Log component weights before conditioning on position or marks.
    means : jax.Array, shape (n_components, n_position_dims + n_features)
        Component means in the order of ``values``.
    std : jax.Array, shape (n_features, n_components)
        Each feature's standard deviation given the coordinates before it.
    gain : jax.Array or None
        Shape ``(n_features, n_components, n_position_dims + n_features)``:
        each feature's regression on the coordinates before it, zero on the
        others; None when the features are independent given the component.
    position_variance : jax.Array or None
        Shape ``(n_components, n_position_dims)``: diagonal position
        covariances, or None.
    position_precision : jax.Array or None
        Shape ``(n_components, n_position_dims, n_position_dims)``: transposed
        inverse Cholesky factor of each position covariance, or None.
    position_log_normalizer : jax.Array or None
        Shape ``(n_components,)``: log normalizer of each position Gaussian,
        with ``position_precision``.
    background_log_ratio : jax.Array, shape (n_rows,)
        Log mass of the background relative to the mixture's after the
        position: ``-inf`` for none, ``+inf`` for the background alone.
    background_location, background_scale : jax.Array, shape (n_features,)
        The background's Student-t centres and scales in conditioning order.
    background_dof : jax.Array, scalar
        Its degrees of freedom.

    Returns
    -------
    cdf : jax.Array, shape (n_rows, n_features)
        Conditional CDF of each feature given the position and the features
        before it, not clipped to ``[0, 1]``.
    finite : jax.Array of bool, shape (n_rows,)
        Whether every conditioning normalizer of the row is finite.
    """
    n_features = std.shape[0]
    n_position_dims = values.shape[1] - n_features
    log_responsibility = jnp.broadcast_to(
        log_weights, (values.shape[0], means.shape[0])
    )
    if n_position_dims:
        residual = values[:, None, :n_position_dims] - means[None, :, :n_position_dims]
        if position_variance is not None:
            log_responsibility = log_responsibility - 0.5 * jnp.sum(
                residual**2 / position_variance[None]
                + jnp.log(2 * jnp.pi * position_variance)[None],
                axis=2,
            )
        else:
            assert position_precision is not None  # set with full covariances
            assert position_log_normalizer is not None
            whitened = jnp.einsum(
                "bkp,kpq->bkq",
                residual,
                position_precision,
                precision=jax.lax.Precision.HIGHEST,
            )
            log_responsibility = (
                log_responsibility
                - 0.5 * jnp.sum(whitened**2, axis=2)
                - position_log_normalizer[None]
            )
    # Residuals of every coordinate, which full covariances regress on.
    full_residual = None if gain is None else values[:, None, :] - means[None]

    # The background's log mass, relative to the mixture's after the position;
    # +inf removes the mixture.
    background_only = jnp.isposinf(background_log_ratio)
    log_background = jnp.where(
        background_only,
        0.0,
        jax.nn.logsumexp(log_responsibility, axis=1) + background_log_ratio,
    )
    log_responsibility = (
        log_responsibility + jnp.where(background_only, -jnp.inf, 0.0)[:, None]
    )

    def condition(
        carry: tuple[jax.Array, jax.Array],
        feature: tuple[
            jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array, jax.Array
        ],
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        log_responsibility, log_background = carry
        observed, mean, feature_std, feature_gain, location, scale = feature
        mean = mean[None]
        if feature_gain is not None:
            assert full_residual is not None  # set whenever gain is
            mean = mean + jnp.sum(full_residual * feature_gain[None], axis=2)
        z = (observed[:, None] - mean) / feature_std[None]
        background_z = (observed - location) / scale
        log_normalizer = jnp.logaddexp(
            jax.nn.logsumexp(log_responsibility, axis=1), log_background
        )
        responsibility = jnp.exp(log_responsibility - log_normalizer[:, None])
        cdf = jnp.sum(responsibility * ndtr(z), axis=1) + jnp.exp(
            log_background - log_normalizer
        ) * _student_t_cdf(background_z, background_dof)
        log_responsibility = (
            log_responsibility
            - 0.5 * z * z
            - jnp.log(feature_std)[None]
            - _HALF_LOG_2PI
        )
        log_background = (
            log_background
            + _student_t_log_pdf(background_z, background_dof)
            - jnp.log(scale)
        )
        return (log_responsibility, log_background), (
            cdf,
            jnp.isfinite(log_normalizer),
        )

    _, (cdf, finite) = jax.lax.scan(
        condition,
        (log_responsibility, log_background),
        (
            values[:, n_position_dims:].T,
            means[:, n_position_dims:].T,
            std,
            gain,
            background_location,
            background_scale,
        ),
    )
    return cdf.T, jnp.all(finite, axis=0)


def gaussian_mixture_rosenblatt_transform(
    samples: ArrayLike,
    weights: ArrayLike,
    means: ArrayLike,
    covariances: ArrayLike,
    *,
    covariance_type: str = "full",
    feature_order: Sequence[int] | None = None,
    given_positions: ArrayLike | None = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Evaluate a fitted mixture's sequential CDFs with optional given positions.

    ``means`` contain leading position columns when ``given_positions`` is
    supplied. Reuse ``GaussianMixtureConditionalCDF`` for repeated evaluations
    rather than copying/revalidating component parameters on every call.

    Parameters
    ----------
    samples : array_like, shape (n_queries, n_features)
        Mark vectors to transform.
    weights : array_like, shape (n_components,)
        Nonnegative mixture component weights with positive total mass.
    means : array_like, shape (n_components, n_position_dims + n_features)
        Component means. Position coordinates precede mark coordinates.
    covariances : array_like
        Full ``(K, D, D)``, tied ``(D, D)``, diagonal ``(K, D)``, or spherical
        ``(K,)`` covariances, according to `covariance_type`.
    covariance_type : {"full", "tied", "diag", "spherical"}, optional
        Covariance parameterization, by default "full".
    feature_order : sequence of int, optional
        Conditioning order of the mark features; identity by default.
    given_positions : array_like, shape (n_queries, n_position_dims), optional
        Positions conditioning the mixture. When given, the leading
        ``n_position_dims`` coordinates of `means` are position.
    batch_size : int, optional
        Maximum query rows evaluated together, by default 128.

    Returns
    -------
    cdf : np.ndarray, shape (n_queries, n_features)
        Column ``l`` is the CDF of feature ``feature_order[l]`` given the
        position and the features before it in that order.
    """
    if given_positions is not None and np.ndim(given_positions) != 2:
        msg = "given_positions must be a two-dimensional matrix"
        raise ValueError(msg)
    n_position_dims = 0 if given_positions is None else np.shape(given_positions)[1]
    fitted = GaussianMixtureConditionalCDF(
        weights,
        means,
        covariances,
        covariance_type,
        n_position_dims=n_position_dims,
        batch_size=batch_size,
    )
    return fitted.transform(
        samples, feature_order=feature_order, given_positions=given_positions
    )
