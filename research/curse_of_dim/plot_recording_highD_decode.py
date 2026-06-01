"""High-D curse test on REAL gen_recordings marks (dense-probe npz).

The study's headline -- raw/z-scored clusterless KDE collapses to the spatial
prior once a single electrode's mark dimensionality grows (D>=32), while a
low-rank (PCA-k) mark recovers -- was established on TEMPLATE-derived marks with
SYNTHETIC nuisances (gain ridge, hash, unit overlap). This script re-tests it on
a real MEArec ``gen_recordings`` recording (distance-correlated colored noise,
bursting, collisions) detected with the Frank-Lab/spyglass 100 uV clusterless
params -- so the high-D behavior is driven by real recording noise, not injected.

Generate the dense-probe npz first (Python 3.11 env), e.g. a 100-contact compact
grid where a spike's ~50-100 um footprint covers many contacts:

    uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec \
        --with LFPy --with MEAutility --with neo --with quantities \
        --with scipy --with numpy \
        python research/curse_of_dim/mearec_gen_recording.py SqMEA-10-15

Then:

    uv run python research/curse_of_dim/plot_recording_highD_decode.py \
        research/curse_of_dim/_cache/recording_marks_sqmea_10_15.npz

Method: grow a SHARED D-contact feature space (contacts ordered by mark energy,
so every spike marks on the same D contacts), and at each D decode with two
encoders that differ only in dimensionality reduction:
  * zscore : all D contact amplitudes, standardized (the study's collapse arm)
  * pca-k  : top-k whitened principal components (the rescue arm)
Both are standardized so ONE bandwidth grid (std units) applies; we report the
best-over-bandwidth MAP RMSE. Encoders/transforms are fit on training spikes
only. A spatial-prior baseline marks the collapse floor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from non_local_detector.models.decoder import ClusterlessDecoder

D_GRID = [4, 8, 16, 32, 64, 100]
PCA_K_LO = 3  # the toy point-source rank (study's "rescue"); too small for real marks
PCA_K_HI = (
    16  # matched to the real spatial code's intrinsic rank (~n distinguishable units)
)
BW_GRID = [0.25, 0.5, 1.0, 2.0]  # KDE mark bandwidth in standardized units
POSITION_STD = 6.0
TRAIN_FRAC = 0.6
DECODE_STRIDE = 10
FIG_DIR = Path(__file__).parent / "_figs"


def _decode_rmse(
    spike_times: np.ndarray,
    feature: np.ndarray,
    position_time: np.ndarray,
    position: np.ndarray,
    is_training: np.ndarray,
    waveform_std: float,
) -> float:
    """Fit a ClusterlessDecoder on the training window, decode held-out time,
    return MAP RMSE. ``feature`` is the (n_spikes, k) standardized mark."""
    fs_decode = 1.0 / np.median(np.diff(position_time))
    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": waveform_std,
            "position_std": POSITION_STD,
            "block_size": 10000,
            "disable_progress_bar": True,
        },
        sampling_frequency=fs_decode,
    )
    decoder.fit(
        position_time,
        position[:, None],
        [spike_times],
        [feature.astype(np.float64)],
        is_training=is_training,
    )
    decode_time = position_time[~is_training][::DECODE_STRIDE]
    result = decoder.predict(
        [spike_times], [feature.astype(np.float64)], time=decode_time
    )
    posterior = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    posterior = np.where(np.isfinite(posterior), posterior, 0.0)
    row_sums = posterior.sum(axis=1, keepdims=True)
    posterior = posterior / np.where(row_sums > 0, row_sums, 1.0)
    true_position = np.interp(decode_time, position_time, position)
    decoded_map = bins[np.argmax(posterior, axis=1)]
    return float(np.sqrt(np.mean((decoded_map - true_position) ** 2)))


def _best_over_bandwidth(
    spike_times: np.ndarray,
    feature: np.ndarray,
    position_time: np.ndarray,
    position: np.ndarray,
    is_training: np.ndarray,
) -> float:
    """Min MAP RMSE over the bandwidth grid (mirrors the harness methodology)."""
    rmses = []
    for bw in BW_GRID:
        try:
            rmses.append(
                _decode_rmse(
                    spike_times, feature, position_time, position, is_training, bw
                )
            )
        except Exception as e:  # noqa: BLE001
            print(f"    bw={bw}: decode failed ({e!r})")
    return min(rmses) if rmses else float("nan")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: plot_recording_highD_decode.py <dense-probe-marks.npz>\n"
            "Generate it with mearec_gen_recording.py <DenseProbe> first."
        )
    npz = Path(sys.argv[1])
    if not npz.exists():
        raise SystemExit(f"Missing {npz}. Generate it with mearec_gen_recording.py.")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    d = np.load(npz, allow_pickle=True)
    spike_times = np.asarray(d["spike_times"], dtype=float)
    marks = np.asarray(d["marks"], dtype=float)  # (n_spikes, n_channels)
    position_time = np.asarray(d["position_time"], dtype=float)
    position = np.asarray(d["position"], dtype=float)
    n_ch = marks.shape[1]
    print(f"{marks.shape[0]} marks, {n_ch} channels from {npz.name}")

    duration = float(position_time[-1])
    is_training = position_time < (TRAIN_FRAC * duration)
    train_spikes = spike_times < (TRAIN_FRAC * duration)

    # Shared feature space grown by mark energy: order contacts by total
    # amplitude on TRAINING spikes (most-informative first), then take the top D.
    energy = marks[train_spikes].sum(axis=0) if train_spikes.any() else marks.sum(0)
    order = np.argsort(energy)[::-1]

    ds = [D for D in D_GRID if D <= n_ch]
    if n_ch not in ds:
        ds.append(n_ch)

    def _pca_rmse(md: np.ndarray, k: int) -> float:
        k = min(k, md.shape[1])
        p = PCA(n_components=k, whiten=True).fit(md[train_spikes]).transform(md)
        return _best_over_bandwidth(
            spike_times, p, position_time, position, is_training
        )

    zscore_rmse, pca_lo_rmse, pca_hi_rmse = [], [], []
    for D in ds:
        md = marks[:, order[:D]]
        z = StandardScaler().fit(md[train_spikes]).transform(md)
        rz = _best_over_bandwidth(spike_times, z, position_time, position, is_training)
        rlo = _pca_rmse(md, PCA_K_LO)
        rhi = _pca_rmse(md, PCA_K_HI)
        zscore_rmse.append(rz)
        pca_lo_rmse.append(rlo)
        pca_hi_rmse.append(rhi)
        print(
            f"  D={D:3d}: zscore-{D}d={rz:5.2f} | "
            f"pca-{min(PCA_K_LO, D)}d={rlo:5.2f} | pca-{min(PCA_K_HI, D)}d={rhi:5.2f} cm"
        )

    # Spatial-prior floor: RMSE of always guessing the track midpoint.
    decode_time = position_time[~is_training][::DECODE_STRIDE]
    truth = np.interp(decode_time, position_time, position)
    prior_floor = float(np.sqrt(np.mean((truth - np.median(position)) ** 2)))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(ds, zscore_rmse, "o-", color="tab:red", lw=2, label="z-score (all D dims)")
    ax.plot(
        ds,
        pca_lo_rmse,
        "s--",
        color="tab:blue",
        lw=2,
        label=f"PCA-{PCA_K_LO} (toy point-source rank)",
    )
    ax.plot(
        ds,
        pca_hi_rmse,
        "^-",
        color="tab:green",
        lw=2,
        label=f"PCA-{PCA_K_HI} (matched to real code rank)",
    )
    ax.axhline(
        prior_floor,
        color="0.5",
        ls="--",
        lw=1.5,
        label="spatial-prior floor (collapse)",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ds)
    ax.set_xticklabels([str(D) for D in ds])
    ax.set_xlabel("mark dimensionality D (shared contacts)")
    ax.set_ylabel("best-over-bandwidth MAP RMSE (cm)")
    ax.set_title(
        f"Clusterless curse on REAL recording marks ({npz.stem.replace('recording_marks_', '')})",
        fontweight="bold",
    )
    ax.legend()
    ax.grid(alpha=0.3)
    out = FIG_DIR / f"recording_highD_{npz.stem.replace('recording_marks_', '')}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
