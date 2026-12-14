"""Highest posterior density (HPD) thresholds and spatial coverage of posteriors."""

from typing import cast

import numpy as np
import xarray as xr

from non_local_detector._position_dims import get_position_dims
from non_local_detector._state_bins import PLACE_BIN_COORD, place_bin_rows

__all__ = [
    "get_HPD_spatial_coverage",
    "get_highest_posterior_threshold",
]


def get_highest_posterior_threshold(
    posterior: xr.DataArray | np.ndarray, coverage: float = 0.95
) -> np.ndarray:
    """Estimate the posterior threshold for highest posterior density (HPD) regions.

    Computes the threshold values that define the highest posterior density
    regions containing a specified coverage probability. This approach can
    handle multimodal distributions by selecting regions with highest density
    rather than requiring a single contiguous interval.

    Parameters
    ----------
    posterior : xarray.DataArray or np.ndarray, shape (n_time, n_position_bins) or (n_time, n_x_bins, n_y_bins)
        Posterior probability distributions over position at each time point.
        The non-time dimensions are flattened for processing.
    coverage : float, optional
        Desired coverage probability for the HPD region, in ``(0, 1]``.
        Default is 0.95 for 95% coverage.

    Returns
    -------
    threshold : np.ndarray, shape (n_time,)
        Threshold values for each time point: the posterior value of the
        region's boundary bin. Posterior values at or above this threshold
        define the HPD region, which holds at least `coverage` of the row's
        mass, whether or not the row sums to one. Rows without any posterior
        mass have a NaN threshold. Missing bins are ignored independently in
        each row.

    Raises
    ------
    ValueError
        If `coverage` is not in ``(0, 1]`` (NaN included).

    Notes
    -----
    The algorithm sorts posterior values in descending order and finds the
    threshold where the cumulative probability first reaches the desired
    coverage.
    For reference see: https://stats.stackexchange.com/questions/240749/how-to-find-95-credible-interval

    Bins are ranked by mass, which is the highest-density region only when
    the bins have equal widths. For bins of unequal widths, such as a track
    graph's arms, use ``get_HPD_spatial_coverage(posterior,
    bin_width=bin_width, coverage=coverage)``, which ranks bins by density.
    """
    # Reshape non-time dimensions into a single dimension
    n_time = posterior.shape[0]
    posterior_array = np.asarray(posterior).reshape((n_time, -1))
    # Mass is density at unit widths, so both rankings share one rule.
    return _highest_density_threshold(posterior_array, coverage)


def _highest_density_threshold(
    posterior: np.ndarray, coverage: float, bin_width: np.ndarray | None = None
) -> np.ndarray:
    """Density threshold of the highest-density region holding `coverage`.

    Parameters
    ----------
    posterior : np.ndarray, shape (n_time, n_position_bins)
        Posterior mass; NaN bins are ignored. Rows need not sum to one.
    coverage : float
        Fraction of each row's mass the region must reach, in ``(0, 1]``.
    bin_width : np.ndarray, shape (n_position_bins,), optional
        Positive width of each bin. None means unit widths, which rank the
        bins by mass.

    Returns
    -------
    threshold : np.ndarray, shape (n_time,)
        Density ``posterior / bin_width`` of the region's boundary bin (its
        mass when `bin_width` is None); NaN for rows without mass.

    Raises
    ------
    ValueError
        If `coverage` is not in ``(0, 1]`` (NaN included).
    """
    if not 0.0 < coverage <= 1.0:
        msg = f"coverage must be in (0, 1]; got {coverage}."
        raise ValueError(msg)
    # Missing bins in one frame must not remove those bins from other frames.
    posterior = np.where(np.isnan(posterior), 0.0, posterior)
    threshold = np.full(posterior.shape[0], np.nan)
    const = np.sum(posterior, axis=1, keepdims=True)
    has_mass = np.isfinite(const[:, 0]) & (const[:, 0] > 0.0)
    if not np.any(has_mass):
        return threshold
    if bin_width is None:
        # At unit widths density is mass: a plain sort ranks the bins.
        sorted_density = sorted_mass = np.sort(posterior[has_mass], axis=1)[:, ::-1]
    else:
        # The same division as the membership test in get_HPD_spatial_coverage,
        # so the boundary bin compares equal to the threshold.
        mass = posterior[has_mass]
        density = mass / bin_width
        order = np.argsort(-density, axis=1, kind="stable")
        sorted_density = np.take_along_axis(density, order, axis=1)
        sorted_mass = np.take_along_axis(mass, order, axis=1)
    reached = np.cumsum(sorted_mass / const[has_mass], axis=1) >= coverage
    crit_ind = np.argmax(reached, axis=1)
    # Rounding can leave the full cumulative mass just below one. Fall back
    # to the last positive bin, so missing/zero-mass bins stay outside the HPD.
    no_cutoff = ~reached.any(axis=1)
    last_positive = np.count_nonzero(sorted_density > 0.0, axis=1) - 1
    crit_ind[no_cutoff] = last_positive[no_cutoff]
    threshold[has_mass] = sorted_density[np.arange(len(crit_ind)), crit_ind]
    return threshold


def get_HPD_spatial_coverage(
    posterior: xr.DataArray,
    hpd_threshold: np.ndarray | None = None,
    bin_width: np.ndarray | None = None,
    *,
    coverage: float | None = None,
) -> np.ndarray:
    """Compute total spatial measure covered by highest posterior density regions.

    Calculates the total spatial measure (length in 1D, area in 2D, volume in
    3D) of the environment covered by posterior values that exceed the HPD
    threshold at each time point. This provides a measure of spatial
    uncertainty in the posterior distribution.

    Parameters
    ----------
    posterior : xarray.DataArray
        Shape ``(n_time, *n_position_bins)`` with time as the leading axis and
        the position dimensions trailing. Position dims follow the canonical
        naming: ``position`` (1D) or names ending in ``_position``
        (``x_position``/``y_position`` for 2D, ``z_position`` and so on for
        higher dimensions).
    hpd_threshold : np.ndarray, shape (n_time,), optional
        HPD threshold values for each time point, typically obtained from
        `get_highest_posterior_threshold`. Bins whose posterior mass is at
        or above it are in the region. Required unless `coverage` is given.
    bin_width : np.ndarray, shape (n_position_bins,), optional
        Exact width of each position bin, used when the bins are *not*
        uniformly spaced — e.g. ``np.diff(environment.edges_[0])`` for a
        linearized track-graph environment whose segments have different
        lengths (different per-arm bin widths) or ``edge_spacing`` gap bins.
        For a posterior over the bins on the track that names their rows in
        the environment's full grid (the ``place_bin_ind`` coordinate that
        ``get_position_posterior`` keeps), it may instead hold the width of
        every place bin of the grid, shape (n_place_bins,), as
        ``np.diff(environment.edges_[0])`` does.
        Only valid when the posterior has a single position dimension. When
        omitted, uniform spacing is assumed (see Notes); this is exact for
        open-field grids and single-segment tracks, which the
        ``Environment`` builds with equal-width bins.
    coverage : float, optional
        Compute the highest-density region with this coverage, in
        ``(0, 1]``, instead of taking `hpd_threshold`: bins are ranked by
        density, ``posterior / bin_width``, and their mass is accumulated in
        that order until it reaches `coverage`. The region is that density level
        set: every bin in it is at least as dense as every bin outside. It
        holds at least `coverage`, possibly more, since the last bin enters
        whole, with every bin of equal density. With discrete bins it is not
        always the narrowest set of bins holding `coverage`. Requires
        `bin_width` and excludes `hpd_threshold`. Use it when the bin widths
        differ; with a mass threshold, a wide bin can enter before a narrower
        one of higher density.

    Returns
    -------
    spatial_coverage : np.ndarray, shape (n_time,)
        Total spatial measure covered by the highest posterior density regions
        at each time point. Units depend on the spatial coordinate system and
        the dimensionality of the posterior (e.g., cm for 1D, cm² for 2D,
        cm³ for 3D). A NaN threshold produces NaN coverage for that frame.

    Notes
    -----
    With ``bin_width=None`` the function assumes uniform spatial bin spacing
    along each axis and uses the first difference of each position coordinate;
    the bin measure is the product of the per-dimension bin widths (a length in
    1D, an area in 2D, a volume in 3D, and so on). Each position coordinate must
    be strictly increasing (so the first difference is a valid bin width); a
    non-monotonic or descending coordinate, or a degenerate single-bin axis,
    raises a ``ValueError``. A posterior over the bins on the track has gaps of
    several bin widths in its coordinates. In one dimension the bin width is
    then the distance between the first two bins that are neighbours in the
    environment's grid (by their ``place_bin_ind``), and a ``ValueError`` is
    raised when no two are. In more dimensions, where the posterior lacks the
    rows and columns that are wholly off the track, it is the smallest
    difference along each dimension, which is the bin width unless no two
    neighbouring rows of the grid both hold a bin on the track; pad such a
    posterior first with ``non_local_detector.analysis.to_full_grid``. Pass
    ``bin_width`` to integrate exact per-bin widths
    instead (1D only); the widths cannot be recovered from the bin centers alone
    when the spacing is non-uniform.

    With `hpd_threshold`, the region holds the bins of highest posterior
    *mass*, whatever `bin_width` is. With `coverage` and `bin_width` it holds
    the bins of highest *density*; bins of equal density are all in or all
    out, as bins of equal mass are with a threshold.
    """
    position_dims = get_position_dims(posterior)
    if not position_dims:
        msg = (
            "posterior must have a 'position' dim or dims ending in "
            f"'_position'; got {tuple(posterior.dims)}"
        )
        raise ValueError(msg)
    if coverage is not None and (hpd_threshold is not None or bin_width is None):
        msg = (
            "coverage computes a highest-density region from bin_width; pass "
            "bin_width and no hpd_threshold."
        )
        raise ValueError(msg)
    if coverage is None and hpd_threshold is None:
        msg = "pass hpd_threshold, or coverage with bin_width."
        raise ValueError(msg)
    if hpd_threshold is not None:
        # Broadcast the per-time threshold over the trailing position axes.
        threshold = hpd_threshold[(slice(None), *([np.newaxis] * len(position_dims)))]
        isin_hpd = posterior >= threshold

    if bin_width is not None:
        if len(position_dims) != 1:
            msg = (
                "bin_width is only supported for a single (linearized) position "
                f"dimension; the posterior has {len(position_dims)} position "
                f"dims {tuple(position_dims)}. Multidimensional grids are "
                "uniformly spaced, so omit bin_width."
            )
            raise ValueError(msg)
        (dim,) = position_dims
        bin_width = np.asarray(bin_width, dtype=float)
        if (
            PLACE_BIN_COORD in posterior.coords
            and bin_width.ndim == 1
            and len(bin_width) != posterior.sizes[dim]
        ):
            # One width per place bin of the full grid: each bin takes its own.
            place_bins = place_bin_rows(posterior, [dim], len(bin_width))
            if (place_bins >= 0).all():
                bin_width = bin_width[place_bins]
        if bin_width.shape != (posterior.sizes[dim],):
            msg = (
                f"bin_width must have shape ({posterior.sizes[dim]},) to match "
                f"the posterior's '{dim}' dimension; got {bin_width.shape}."
            )
            raise ValueError(msg)
        # Weight each in-HPD bin by its exact width and reduce over the position
        # axis identified by name, so the result does not depend on whether the
        # position axis is trailing.
        axis = posterior.dims.index(dim)
        weight_shape = [1] * posterior.ndim
        weight_shape[axis] = bin_width.shape[0]
        if coverage is None:
            row_threshold = cast(np.ndarray, hpd_threshold)
            isin_values = np.asarray(isin_hpd.values)
        else:
            if not np.all(np.isfinite(bin_width) & (bin_width > 0)):
                msg = "bin_width must be finite and positive to rank by density."
                raise ValueError(msg)
            values = np.moveaxis(np.asarray(posterior.values), axis, -1)
            row_threshold = _highest_density_threshold(values, coverage, bin_width)
            isin_values = np.moveaxis(
                values / bin_width >= row_threshold[:, np.newaxis], -1, axis
            )
        weighted = isin_values * bin_width.reshape(weight_shape)
        return np.where(np.isnan(row_threshold), np.nan, weighted.sum(axis=axis))

    # Uniform spacing: bin measure is the product of per-dimension bin widths,
    # taken from the first difference of each (strictly increasing) coordinate.
    bin_measure = 1.0
    for dim in position_dims:
        coord = np.asarray(posterior[dim].values)
        if coord.size < 2:
            msg = (
                f"position dimension '{dim}' has size {coord.size}; at least 2 "
                "bins are required to infer the bin width from coordinates. Pass "
                "an explicit bin_width for a single-bin 1D grid."
            )
            raise ValueError(msg)
        diffs = np.diff(coord)
        if np.any(diffs <= 0):
            msg = (
                f"position coordinate '{dim}' must be strictly increasing to "
                "infer a uniform bin width; got non-monotonic or descending "
                "coordinates. Sort the posterior along this dimension, or pass an "
                "explicit bin_width for a 1D non-uniform grid."
            )
            raise ValueError(msg)
        if len(position_dims) > 1:
            # The bins on the track of a uniform grid can lack whole rows.
            bin_measure *= float(diffs.min())
        elif PLACE_BIN_COORD in posterior.coords:
            # Bins on the track can lie either side of a gap: the width is the
            # distance between two that are neighbours in the full grid.
            place_bins = np.asarray(posterior[PLACE_BIN_COORD].values)
            neighbours = np.flatnonzero(
                (np.diff(place_bins) == 1) & (place_bins[:-1] >= 0)
            )
            if not neighbours.size:
                msg = (
                    f"no two bins of '{dim}' are neighbours in the environment's "
                    "grid, so the bin width cannot be inferred from their "
                    "positions. Pass an explicit bin_width."
                )
                raise ValueError(msg)
            bin_measure *= float(diffs[neighbours[0]])
        else:
            bin_measure *= float(diffs[0])
    measure = (isin_hpd * bin_measure).sum(position_dims).values
    return np.where(np.isnan(cast(np.ndarray, hpd_threshold)), np.nan, measure)
