"""DECODE the MEArec gen_recordings clusterless marks (tetrode).

Loads the recording-derived marks produced by ``mearec_gen_recording.py`` (real
gen_recordings noise + bursting, detected with the Frank-Lab/spyglass 100 uV
clusterless params), fits a ``ClusterlessDecoder`` on the first part of the run,
decodes held-out time, and plots the posterior over position with the true path
and MAP overlaid, reporting MAP RMSE. This validates that marks from a realistic
recording (not reduced templates) are actually decodable. The marks themselves
are rendered by ``plot_recording_marks.py``.

Run once per shipped clusterless likelihood on the SAME train/test split, so the
two figures (``recording_decode_tetrode.png`` for KDE,
``recording_decode_tetrode_gmm.png`` for GMM) are directly comparable.

    uv run python research/curse_of_dim/plot_recording_decode.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

# Decode-side tuning (the position trajectory + sampling rate come from the npz,
# written by mearec_gen_recording.py, so they need not be re-declared here).
WAVEFORM_STD = 24.0  # KDE mark bandwidth (uV) for the amplitude marks
DECODE_STRIDE = 10

# The two shipped clusterless likelihoods, decoded on the SAME split/stride so the
# pair of figures is directly comparable (only the density estimator differs). GMM
# uses reg_covar >= 1e-3 so its full-covariance EM fit converges (the hardcoded
# 1e-6 default fails at the component counts needed to match KDE's resolution).
ALGORITHMS = {
    "kde": (
        "clusterless_kde_log",
        {
            "waveform_std": WAVEFORM_STD,
            "position_std": 6.0,
            "block_size": 10000,
            "disable_progress_bar": True,
        },
        "KDE",
    ),
    "gmm": (
        "clusterless_gmm",
        {
            "gmm_components_occupancy": 64,
            "gmm_components_gpi": 64,
            "gmm_components_joint": 64,
            "gmm_reg_covar": 1e-3,
        },
        "GMM",
    ),
}

CACHE = Path(__file__).parent / "_cache"
FIG_DIR = Path(__file__).parent / "_figs"
MARKS_NPZ = CACHE / "recording_marks_tetrode_r0.npz"


def _decode(
    times: np.ndarray,
    marks: np.ndarray,
    position_time: np.ndarray,
    position: np.ndarray,
    out: Path,
    algorithm: str,
    params: dict,
    title_tag: str,
) -> float:
    fs_decode = 1.0 / np.median(np.diff(position_time))
    duration = float(position_time[-1])
    is_training = position_time < (0.6 * duration)

    spike_times = [times]
    features = [marks.astype(np.float64)]

    decoder = ClusterlessDecoder(
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params=params,
        sampling_frequency=fs_decode,
    )
    decoder.fit(
        position_time, position[:, None], spike_times, features, is_training=is_training
    )

    decode_time = position_time[~is_training][::DECODE_STRIDE]
    result = decoder.predict(spike_times, features, time=decode_time)
    posterior = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    posterior = np.where(np.isfinite(posterior), posterior, 0.0)
    row_sums = posterior.sum(axis=1, keepdims=True)
    # Degenerate (all-zero) posterior bins are excluded from the RMSE: argmax
    # would otherwise score an arbitrary bins[0] decode.
    valid = row_sums[:, 0] > 0
    posterior = posterior / np.where(row_sums > 0, row_sums, 1.0)

    true_position = np.interp(decode_time, position_time, position)
    decoded_map = bins[np.argmax(posterior, axis=1)]
    rmse = float(np.sqrt(np.mean((decoded_map[valid] - true_position[valid]) ** 2)))
    rel_t = decode_time - decode_time[0]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    mesh = ax.pcolormesh(
        rel_t, bins, posterior.T, cmap="bone_r", shading="auto", vmin=0
    )
    ax.plot(rel_t, true_position, color="tab:green", lw=2.0, label="true position")
    ax.plot(rel_t, decoded_map, ".", color="tab:red", ms=4, alpha=0.7, label="MAP")
    ax.set_xlabel("time (s, held-out)")
    ax.set_ylabel("position (cm)")
    ax.set_title(
        f"Decode of gen_recordings clusterless marks — {title_tag} "
        f"(MAP RMSE = {rmse:.2f} cm)",
        fontweight="bold",
    )
    ax.legend(loc="upper right", framealpha=0.9)
    fig.colorbar(mesh, ax=ax, label="posterior", fraction=0.025, pad=0.02)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}  (MAP RMSE {rmse:.2f} cm)")
    return rmse


def main() -> None:
    if not MARKS_NPZ.exists():
        raise SystemExit(
            f"Missing {MARKS_NPZ}. Generate it first:\n"
            "  uv run --no-project --python 3.11 --with 'NEURON<9' --with MEArec "
            "--with LFPy --with MEAutility --with neo --with quantities --with scipy "
            "--with numpy python research/curse_of_dim/mearec_gen_recording.py"
        )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = np.load(MARKS_NPZ, allow_pickle=True)
    times = np.asarray(d["spike_times"], dtype=float)
    marks = np.asarray(d["marks"], dtype=float)
    position_time = np.asarray(d["position_time"], dtype=float)
    position = np.asarray(d["position"], dtype=float)
    print(f"{marks.shape[0]} marks, {marks.shape[1]} channels")

    # The marks themselves are rendered by plot_recording_marks.py (one figure per
    # probe); this script owns the held-out decode figures — one per shipped
    # clusterless likelihood (KDE and GMM), on the same split so they are comparable.
    for key, (algorithm, params, title_tag) in ALGORITHMS.items():
        out = FIG_DIR / (
            "recording_decode_tetrode.png"
            if key == "kde"
            else f"recording_decode_tetrode_{key}.png"
        )
        _decode(
            times,
            marks,
            position_time,
            position,
            out,
            algorithm,
            params,
            title_tag,
        )


if __name__ == "__main__":
    main()
