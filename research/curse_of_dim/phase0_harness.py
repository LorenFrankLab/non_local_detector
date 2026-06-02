"""Phase-0 diagnostics harness for the clusterless-curse mechanism plan.

See ``docs/research/clusterless_curse_mechanism_plan.md`` (Phase 0). This module
holds the diagnostics and honest-model-selection machinery the later phases reuse.
Most leading indicators (ESS, mark-NN distance, posterior entropy, degenerate-bin
fraction) already exist in ``shank_mark_sweep.py`` and are reused from there; this
module adds the one the plan defines precisely and the existing code lacks: the
bin-width-invariant true-position log-DENSITY proper score.
"""

from __future__ import annotations

import numpy as np

# Floor for the interpolated density before taking a log, so a degenerate
# (all-zero) posterior row yields a large finite penalty instead of -inf/nan.
_DENSITY_FLOOR = 1e-300


def true_position_log_density(
    bins: np.ndarray,
    posterior: np.ndarray,
    true_position: np.ndarray,
    *,
    eps: float = _DENSITY_FLOOR,
) -> float:
    """Mean per-time-bin log posterior *density* at the true position.

    Unlike the raw posterior mass at the nearest bin (which is bin-width
    dependent and not comparable across discretizations), this converts the
    per-bin probability mass to a density (mass / bin width) and evaluates it at
    the true position by linear interpolation between bin centers, so the score
    is comparable across bin widths and across estimators (KDE/GMM). This is the
    proper-score leading indicator specified in the mechanism plan's Phase 0.

    Parameters
    ----------
    bins : np.ndarray, shape (n_bins,)
        Sorted place-bin centers with (approximately) uniform spacing.
    posterior : np.ndarray, shape (n_time, n_bins)
        Posterior probability mass per bin (each row a normalized acausal
        posterior; rows that summed to zero are treated as degenerate and
        floored, not special-cased).
    true_position : np.ndarray, shape (n_time,)
        True position at each decode time bin.
    eps : float, optional
        Density floor before the log (default ``1e-300``).

    Returns
    -------
    float
        Mean over time bins of ``log(density_at_true_position)``.
    """
    bins = np.asarray(bins, dtype=float)
    posterior = np.asarray(posterior, dtype=float)
    true_position = np.asarray(true_position, dtype=float)

    # Uniform place bins -> a single bin width; median diff is robust to a stray
    # edge bin. density = mass / width converts the discrete posterior to a density.
    bin_width = float(np.median(np.diff(bins)))
    density = posterior / bin_width  # (n_time, n_bins)

    # Interpolate each row's density at its own true position. np.interp clamps
    # to the end bins outside the track, which is the intended behavior.
    interp_density = np.array(
        [np.interp(pos, bins, density[t]) for t, pos in enumerate(true_position)]
    )
    return float(np.mean(np.log(np.clip(interp_density, eps, None))))
