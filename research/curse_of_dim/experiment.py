"""Decode-and-score harness + feature transforms for the n_contacts sweep.

Given a PhysicsSimOutput (or any object exposing the same decoder-ready fields),
fit a basic ClusterlessDecoder on a training slice, decode the held-out slice,
and score decode RMSE vs ground-truth position. Supports a pluggable feature
transform (identity / PCA-k / ZCA-whiten) fit on TRAINING spikes only.

Posterior extraction: predict() returns `acausal_posterior` over `state_bins`;
the aligned `position` coord gives each bin's track location (verified in
_validate_decode.py).
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

# A transform maps (features, train_mask) -> (transformed_features, n_out_dims).
Transform = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, int]]


def identity_transform(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, int]:
    return X, int(X.shape[1])


def pca_transform(n_components: int) -> Transform:
    """PCA fit on training spikes; project all spikes to `n_components`."""

    def _t(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, int]:
        from sklearn.decomposition import PCA

        k = min(n_components, X.shape[1], int(train_mask.sum()))
        pca = PCA(n_components=k)
        pca.fit(X[train_mask])
        return pca.transform(X).astype(np.float64), k

    return _t


def whiten_transform(eps: float = 1e-6) -> Transform:
    """ZCA-style whitening fit on training spikes (decorrelate + unit variance)."""

    def _t(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, int]:
        Xtr = X[train_mask]
        mu = Xtr.mean(0)
        cov = np.cov(Xtr - mu, rowvar=False)
        vals, vecs = np.linalg.eigh(cov)
        W = vecs @ np.diag(1.0 / np.sqrt(np.maximum(vals, eps))) @ vecs.T
        return ((X - mu) @ W).astype(np.float64), int(X.shape[1])

    return _t


def localization_transform(contact_positions: np.ndarray) -> Transform:
    """Physics-aware reduction: amplitude-per-contact -> (source_x, source_y, size).

    For each spike, estimate the extracellular source location as the
    amplitude-weighted center of mass of the contacts, and a size feature as the
    log total amplitude. This collapses the n_contacts-dim mark to a 3-D,
    geometry-aware, probe-transferable latent (the user's chosen fix direction).

    Parameters
    ----------
    contact_positions : np.ndarray, shape (n_contacts, n_space_dims)
        Contact coordinates (um), aligned to the mark feature columns.
    """

    def _t(X: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, int]:
        w = np.clip(X, 0.0, None)  # (n_spikes, n_contacts)
        total = w.sum(axis=1, keepdims=True)
        safe = np.where(total > 0, total, 1.0)
        com = (w @ contact_positions) / safe  # (n_spikes, n_space_dims)
        size = np.log1p(total)  # (n_spikes, 1)
        feat = np.concatenate([com, size], axis=1)
        return feat.astype(np.float64), int(feat.shape[1])

    return _t


@dataclass
class DecodeResult:
    n_contacts: int
    n_out_dims: int
    transform: str
    rmse_mean: float
    rmse_map: float
    median_abs_err: float
    predict_seconds: float
    fit_seconds: float
    n_spikes: int
    n_train_spikes: int


def decode_and_score(
    sim,
    *,
    train_frac: float = 0.6,
    transform: Transform = identity_transform,
    transform_name: str = "identity",
    waveform_std: float = 24.0,
    position_std: float = 6.0,
    algorithm: str = "clusterless_kde",
    decode_stride: int = 1,
    sampling_frequency: float | None = None,
) -> DecodeResult:
    """Fit on the first `train_frac`, decode the rest, score vs true position."""
    pt = sim.position_time
    pos = sim.position
    st = sim.spike_times[0]
    X = sim.spike_waveform_features[0]
    fs = sampling_frequency or getattr(sim, "sampling_frequency", 1000.0)

    t_split = pt[int(train_frac * pt.size)]
    is_training_pos = pt < t_split
    train_spike = st < t_split

    Xt, n_out = transform(X, train_spike)
    waveform_std_vec = np.full(n_out, waveform_std, dtype=float)

    dec = ClusterlessDecoder(
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={
            "waveform_std": waveform_std_vec,
            "position_std": position_std,
            "block_size": 10000,
        },
        sampling_frequency=fs,
    )
    t0 = _time.perf_counter()
    dec.fit(pt, pos, [st], [Xt], is_training=is_training_pos)
    fit_s = _time.perf_counter() - t0

    test_time = pt[~is_training_pos][::decode_stride]
    t0 = _time.perf_counter()
    res = dec.predict([st], [Xt], time=test_time)
    predict_s = _time.perf_counter() - t0

    post = res["acausal_posterior"]
    if "state" in post.dims:
        post = post.sum("state")
    bins = np.asarray(res["position"].values, dtype=float)
    P = np.asarray(post.values, dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    decoded_mean = P @ bins
    decoded_map = bins[np.argmax(P, axis=1)]
    true_pos = np.interp(test_time, pt, pos[:, 0])

    err_mean = decoded_mean - true_pos
    err_map = decoded_map - true_pos
    return DecodeResult(
        n_contacts=int(X.shape[1]),
        n_out_dims=int(n_out),
        transform=transform_name,
        rmse_mean=float(np.sqrt(np.mean(err_mean**2))),
        rmse_map=float(np.sqrt(np.mean(err_map**2))),
        median_abs_err=float(np.median(np.abs(err_mean))),
        predict_seconds=float(predict_s),
        fit_seconds=float(fit_s),
        n_spikes=int(st.size),
        n_train_spikes=int(train_spike.sum()),
    )
