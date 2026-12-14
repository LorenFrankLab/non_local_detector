"""Do stored component peak contacts go stale over EM, and does it matter?

Run from the worktree root so ``tests`` is importable.
"""

from __future__ import annotations

import dataclasses
import sys
import warnings

import numpy as np

import non_local_detector
from non_local_detector import ClusterlessDecoder, time_edges_from_centers
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    predict_clusterless_probe_mixture_log_likelihood,
)
from tests.likelihoods.test_clusterless_probe_mixture import (
    _make_dense_probe_recording,
)

print("source:", non_local_detector.__file__)
warnings.simplefilter("ignore")


def fitted_peaks(mixture) -> np.ndarray:
    """Peak contact of each component's fitted mean (whitened coordinates)."""
    peaks = np.zeros(mixture.n_components, dtype=np.int32)
    for k in range(mixture.n_components):
        full = mixture.background_mean.copy()
        mask = mixture.support_mask[k]
        full[mixture.support_indices[k, mask]] = mixture.means[k, mask]
        peaks[k] = int(np.argmax(np.abs(full - mixture.background_mean)))
    return peaks


def run(seed: int, n_em: int | None, n_components: int, k_cand: int) -> None:
    rec = _make_dense_probe_recording(
        n_channels=32, n_units=8, duration=60.0, seed=seed
    )
    time, pos = rec["position_time"], rec["position"]
    split = int(0.75 * len(time))
    t_cut = time[split]
    (s,), (m,) = rec["spike_times"], rec["spike_waveform_features"]
    params = {
        "contact_positions": rec["contact_positions"],
        "max_local_channels": 10,
        "covariance_rank": 3,
        "n_mark_components": n_components,
        "em_validation_blocks": 0,
        "disable_progress_bar": True,
    }
    if n_em is not None:
        params["n_em_iterations"] = n_em
    decoder = ClusterlessDecoder(
        environments=rec["environment"],
        sampling_frequency=100.0,
        clusterless_algorithm="clusterless_probe_mixture",
        clusterless_algorithm_params=params,
    ).fit(time[:split], pos[:split], [s[s < t_cut]], [m[s < t_cut]])
    (enc,) = decoder.encoding_model_.values()
    mixture = enc["mark_mixtures"][0]
    stored = np.asarray(mixture.component_peak_channels)
    fitted = fitted_peaks(mixture)
    moved = stored != fitted
    contacts = mixture.contact_positions
    shift = np.linalg.norm(contacts[stored] - contacts[fitted], axis=1)
    print(
        f"seed={seed} n_em={n_em} K={mixture.n_components}: "
        f"{moved.sum()} of {len(moved)} stored peaks differ from the fitted "
        f"mean's peak; shift um (moved only) = {np.round(shift[moved], 1)}; "
        f"weights of moved = {np.round(mixture.weights[moved], 3)}"
    )
    if not moved.any():
        return

    te_s, te_m = [s[s >= t_cut]], [m[s >= t_cut]]
    te_edges = time_edges_from_centers(time[split:])

    def predict(mix, max_cand):
        model = {**enc, "mark_mixtures": [mix], "max_candidate_components": max_cand}
        return np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_s,
                te_m,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=False,
                **model,
            )
        )

    exact = predict(mixture, None)
    refreshed = dataclasses.replace(mixture, component_peak_channels=fitted)
    for label, mix in (("stored peaks", mixture), ("refreshed peaks", refreshed)):
        err = np.abs(predict(mix, k_cand) - exact)
        print(
            f"    k_cand={k_cand} {label}: max |ll - exact| = {err.max():.4g}, "
            f"mean = {err.mean():.4g}, bins with error > 0.1 nat = "
            f"{int((err.max(axis=1) > 0.1).sum())} of {err.shape[0]}"
        )


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    run(seed=9, n_em=0, n_components=16, k_cand=4)
    for seed in (9, 3, 5):
        run(seed=seed, n_em=None, n_components=16, k_cand=4)
