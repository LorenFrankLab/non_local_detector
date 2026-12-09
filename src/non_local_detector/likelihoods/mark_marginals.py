"""Exact marginals of Gaussian mark mixtures over unobserved features.

A clusterless spike whose waveform feature is NaN has that reading
unobserved, for example because the contact it was measured on is dead or
noisy at the time. Its mark density is then the fitted density integrated
over the unobserved features. For a Gaussian component that integral is the
Gaussian on the observed features with the observed rows of the mean and the
observed block of the covariance, so the fitted model needs no refit.

This holds for any feature that is measured on one contact (per-contact
amplitudes, for example). A linear feature that combines many contacts, such
as a principal component of the whole space-time waveform, mixes every
contact into every feature: no feature is unobserved when one contact fails,
and these functions do not apply to it.

The clusterless likelihoods that support unobserved readings
(``clusterless_probe_mixture``, ``clusterless_mark_glm``) group each
electrode's spikes by their pattern of observed features and score each group
with the marginal mixture from this module. The No-Spike reference ``q(m)`` is
a product over features, so it drops the unobserved factors
(``MarkReference.log_density``).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, cast

import numpy as np

from non_local_detector.exceptions import ValidationError

if TYPE_CHECKING:
    from non_local_detector.likelihoods.clusterless_mark_glm import MarkMixture
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        ProbeMarkMixture,
    )

__all__ = [
    "marginal_mark_mixture",
    "marginal_probe_mixture",
    "mark_mixture_gaussians",
    "observation_patterns",
    "probe_mixture_gaussians",
]


def observation_patterns(marks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distinct patterns of observed (non-NaN) features and each spike's pattern.

    Parameters
    ----------
    marks : np.ndarray, shape (n_spikes, n_features)
        Waveform features; NaN marks an unobserved reading.

    Returns
    -------
    patterns : np.ndarray of bool, shape (n_patterns, n_features)
        True for observed features.
    pattern_of_spike : np.ndarray of int, shape (n_spikes,)
        Row of ``patterns`` for each spike.
    """
    patterns, pattern_of_spike = np.unique(
        ~np.isnan(marks), axis=0, return_inverse=True
    )
    return patterns, pattern_of_spike.reshape(-1)


def _validate_observed(observed: np.ndarray, n_features: int) -> np.ndarray:
    observed = np.asarray(observed, dtype=bool)
    if observed.shape != (n_features,) or not observed.any():
        msg = "a marginal needs one observed flag per feature and at least one observed"
        raise ValidationError(
            msg,
            expected=f"boolean array of shape ({n_features},) with a True entry",
            got=f"shape {observed.shape}, {int(observed.sum())} observed",
        )
    return observed


def mark_mixture_gaussians(mixture: MarkMixture) -> tuple[np.ndarray, np.ndarray]:
    """Means and covariances of a mark GLM mixture's components, in mark units.

    Parameters
    ----------
    mixture : MarkMixture
        A fitted mark GLM mixture.

    Returns
    -------
    means : np.ndarray, shape (n_components, n_features)
    covariances : np.ndarray, shape (n_components, n_features, n_features)
    """
    # (m - mu) @ L is standard normal, so Sigma = (L L^T)^-1 = L^-T L^-1.
    inverse = np.linalg.inv(np.asarray(mixture.precisions_cholesky, float))
    covariances = np.swapaxes(inverse, 1, 2) @ inverse
    return (
        np.asarray(mixture.means, float),
        0.5 * (covariances + np.swapaxes(covariances, 1, 2)),
    )


def marginal_mark_mixture(mixture: MarkMixture, observed: np.ndarray) -> MarkMixture:
    """Marginalise a mark GLM mixture to the observed features.

    Parameters
    ----------
    mixture : MarkMixture
        A fitted mark GLM mixture.
    observed : np.ndarray of bool, shape (n_features,)
        True for the features kept.

    Returns
    -------
    marginal : MarkMixture
        Same weights; each component the exact Gaussian marginal on the
        observed features.
    """
    means, covariances = mark_mixture_gaussians(mixture)
    observed = _validate_observed(observed, means.shape[1])
    block = covariances[:, observed][:, :, observed]
    # sklearn's convention: (m - mu) @ L is standard normal for L = chol(P)^T
    # upper factor, i.e. L L^T = Sigma^-1 with L = inv(chol(Sigma))^T.
    cholesky = np.linalg.cholesky(block)
    identity = np.broadcast_to(np.eye(block.shape[1]), block.shape)
    precisions_cholesky = np.swapaxes(np.linalg.solve(cholesky, identity), 1, 2)
    return dataclasses.replace(
        mixture,
        means=means[:, observed],
        precisions_cholesky=precisions_cholesky,
    )


def _check_probe_marginal(mixture: ProbeMarkMixture) -> None:
    if mixture.tail_df is not None and not mixture.all_full_support:
        msg = (
            "heavy-tailed probe mixture components (tail_df) on local contact "
            "supports have no Gaussian-mixture form: each off-support channel "
            "has its own scale mixture in noise-whitened coordinates, so the "
            "components have no closed-form mark CDF or marginal over a contact"
        )
        raise ValidationError(
            msg,
            expected="tail_df=None, or every component spanning every channel",
            got=f"tail_df={mixture.tail_df!r} with local contact supports",
            hint="Refit with tail_df=None, or without contact_positions.",
        )


def probe_mixture_gaussians(mixture: ProbeMarkMixture) -> tuple[np.ndarray, np.ndarray]:
    """Means and covariances of a probe mixture's components, in mark units.

    Component ``k`` is Gaussian in the noise-whitened coordinates ``y = m W``
    (``y = m`` without a whitener): on its contact support ``S_k`` with the
    fitted mean and covariance, and on every other channel independent around
    ``background_mean`` with variance ``noise_variance``. In mark units it is
    therefore one full-covariance Gaussian, with mean ``mu_y W^-1`` and
    covariance ``W^-T Sigma_y W^-1``. With ``tail_df`` and full support,
    component ``k`` is a scale mixture of this Gaussian (see
    ``ProbeMarkMixture``); the returned Gaussian is its unit-scale member.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        A fitted probe mixture.

    Returns
    -------
    means : np.ndarray, shape (n_components, n_channels)
    covariances : np.ndarray, shape (n_components, n_channels, n_channels)

    Raises
    ------
    ValidationError
        If the mixture has heavy tails (``tail_df``) on local supports: such a
        component is not a scale mixture of one Gaussian.
    """
    _check_probe_marginal(mixture)
    n_components, n_channels = mixture.n_components, mixture.n_channels
    std = np.sqrt(np.asarray(mixture.noise_variance, float))
    means = np.tile(np.asarray(mixture.background_mean, float), (n_components, 1))
    covariances = np.zeros((n_components, n_channels, n_channels))
    covariances[:, np.arange(n_channels), np.arange(n_channels)] = std**2
    for k in range(n_components):
        on_support = mixture.support_mask[k]
        channels = mixture.support_indices[k, on_support]
        basis = np.asarray(mixture.basis[k, on_support], float)
        # Standardized covariance (I - Q Q^T) + Q diag(lam) Q^T on S_k.
        local = (
            np.eye(channels.size)
            + (basis * (np.asarray(mixture.basis_variances[k], float) - 1.0)) @ basis.T
        )
        means[k, channels] = mixture.means[k, on_support]
        covariances[k][np.ix_(channels, channels)] = (
            std[channels, None] * local * std[None, channels]
        )
    if mixture.noise_whitener is not None:
        unwhitener = np.linalg.inv(np.asarray(mixture.noise_whitener, float))
        means = means @ unwhitener
        covariances = unwhitener.T @ covariances @ unwhitener
    return means, 0.5 * (covariances + np.swapaxes(covariances, 1, 2))


def _symmetric_inverse_sqrt(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    return cast(np.ndarray, (eigenvectors / np.sqrt(eigenvalues)) @ eigenvectors.T)


def marginal_probe_mixture(
    mixture: ProbeMarkMixture, observed: np.ndarray
) -> ProbeMarkMixture:
    """Marginalise a probe mixture to the observed channels.

    Each component of the result is the exact marginal of the fitted one on
    the observed channels. It is stored with full support on those channels,
    whitened by the observed block of the measured noise covariance (no
    whitener when the fit had none), so its density costs ``O(n_observed^2)``
    per spike and component, more than a component on a small local support.

    Parameters
    ----------
    mixture : ProbeMarkMixture
        A fitted probe mixture.
    observed : np.ndarray of bool, shape (n_channels,)
        True for the channels kept.

    Returns
    -------
    marginal : ProbeMarkMixture
        Same weights and ``tail_df``.

    Raises
    ------
    ValidationError
        If the mixture has heavy tails (``tail_df``) on local supports, whose
        marginals have no closed form.
    """
    means, covariances = probe_mixture_gaussians(mixture)
    observed = _validate_observed(observed, mixture.n_channels)
    means = means[:, observed]
    covariances = covariances[:, observed][:, :, observed]
    whitener: np.ndarray | None = None
    log_det_whitener = 0.0
    if mixture.noise_whitener is not None:
        # The whitener is the symmetric Sigma_noise^{-1/2}.
        full_whitener = np.asarray(mixture.noise_whitener, float)
        noise = np.linalg.inv(full_whitener @ full_whitener)
        whitener = _symmetric_inverse_sqrt(noise[np.ix_(observed, observed)])
        log_det_whitener = float(np.linalg.slogdet(whitener)[1])
        means = means @ whitener
        covariances = whitener @ covariances @ whitener
        covariances = 0.5 * (covariances + np.swapaxes(covariances, 1, 2))
    variances, basis = np.linalg.eigh(covariances)
    n_components, n_observed = means.shape
    contact_positions = (
        None
        if mixture.contact_positions is None
        else np.asarray(mixture.contact_positions)[observed]
    )
    return dataclasses.replace(
        mixture,
        means=means,
        basis=basis,
        basis_variances=variances,
        support_indices=np.tile(
            np.arange(n_observed, dtype=np.int32), (n_components, 1)
        ),
        support_mask=np.ones((n_components, n_observed), dtype=bool),
        noise_variance=np.ones(n_observed),
        background_mean=np.zeros(n_observed),
        noise_whitener=whitener,
        log_det_whitener=log_det_whitener,
        contact_positions=contact_positions,
        component_peak_channels=np.argmax(np.abs(means), axis=1).astype(np.int32),
    )
