"""Plot and DECODE the MEArec gen_recordings clusterless marks.

Loads the recording-derived marks produced by ``mearec_gen_recording.py`` (real
gen_recordings noise + bursting, detected with the Frank-Lab/spyglass 100 uV
clusterless params), then:

  1. renders the lower-triangular mark matrix (mark amplitude vs position +
     pairwise channel joints), and
  2. fits a ``ClusterlessDecoder`` on the first part of the run and decodes
     held-out time, plotting the posterior over position with the true path and
     MAP overlaid, and reporting MAP RMSE.

This validates that marks from a realistic recording (not reduced templates) are
actually decodable.

    uv run python research/curse_of_dim/plot_recording_decode.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

# Must match mearec_gen_recording.py's position model.
TRACK_HEIGHT = 175.0
SPEED = 15.0
DURATION = 120.0
FS_DECODE = 500  # decode-bin rate (Hz)
WAVEFORM_STD = 24.0  # KDE mark bandwidth (uV) for the amplitude marks
DECODE_STRIDE = 10

CACHE = Path(__file__).parent / "_cache"
FIG_DIR = Path(__file__).parent / "_figs"
MARKS_NPZ = CACHE / "recording_marks_tetrode.npz"


def _position(t: np.ndarray) -> np.ndarray:
    period = 2.0 * TRACK_HEIGHT / SPEED
    half = TRACK_HEIGHT / 2.0
    return half * np.sin(2.0 * np.pi * t / period - np.pi / 2.0) + half


def _plot_marks(marks: np.ndarray, spike_pos: np.ndarray, out: Path) -> None:
    n_ch = marks.shape[1]
    amp_hi = float(np.percentile(marks, 99))
    lo = float(np.percentile(marks, 1))
    fig, ax = plt.subplots(n_ch, n_ch, figsize=(2.4 * n_ch, 2.4 * n_ch))
    for r in range(n_ch):
        for c in range(n_ch):
            a = ax[r, c]
            if c == 0:
                a.scatter(spike_pos, marks[:, r], s=5, alpha=0.35, color="k")
                a.set_ylabel(f"Ch{r + 1} (uV)")
                a.set_ylim(lo, amp_hi)
                if r == n_ch - 1:
                    a.set_xlabel("position (cm)")
            elif c <= r:
                a.scatter(marks[:, c - 1], marks[:, r], s=5, alpha=0.35, color="k")
                a.set_xlim(lo, amp_hi)
                a.set_ylim(lo, amp_hi)
                if r == n_ch - 1:
                    a.set_xlabel(f"Ch{c} (uV)")
            else:
                a.axis("off")
    fig.suptitle(
        f"gen_recordings tetrode clusterless marks (spyglass 100 uV detect, "
        f"n={marks.shape[0]})",
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


def _decode(times: np.ndarray, marks: np.ndarray, out: Path) -> float:
    position_time = np.arange(0.0, DURATION, 1.0 / FS_DECODE)
    position = _position(position_time)[:, None]
    is_training = position_time < (0.6 * DURATION)

    spike_times = [times]
    features = [marks.astype(np.float64)]

    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": WAVEFORM_STD,
            "position_std": 6.0,
            "block_size": 10000,
            "disable_progress_bar": True,
        },
        sampling_frequency=FS_DECODE,
    )
    decoder.fit(position_time, position, spike_times, features, is_training=is_training)

    decode_time = position_time[~is_training][::DECODE_STRIDE]
    result = decoder.predict(spike_times, features, time=decode_time)
    posterior = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    posterior = np.where(np.isfinite(posterior), posterior, 0.0)
    row_sums = posterior.sum(axis=1, keepdims=True)
    posterior = posterior / np.where(row_sums > 0, row_sums, 1.0)

    true_position = _position(decode_time)
    decoded_map = bins[np.argmax(posterior, axis=1)]
    rmse = float(np.sqrt(np.mean((decoded_map - true_position) ** 2)))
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
        f"Decode of gen_recordings clusterless marks (MAP RMSE = {rmse:.2f} cm)",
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
    spike_pos = np.asarray(d["true_position"], dtype=float)
    print(f"{marks.shape[0]} marks, {marks.shape[1]} channels")

    _plot_marks(marks, spike_pos, FIG_DIR / "recording_marks_tetrode.png")
    _decode(times, marks, FIG_DIR / "recording_decode_tetrode.png")


if __name__ == "__main__":
    main()
