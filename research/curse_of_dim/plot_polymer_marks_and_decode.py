"""Plot clusterless marks from an 8-channel polymer shank and a decode.

Generates a polymer probe with 8 contacts per shank (the "polymer 4x8"
condition), then produces two figures:

  1. clusterless marks for ONE shank's 8 channels (per-channel place tuning,
     the 2-D mark manifold colored by position, and a spikes x channels heatmap)
  2. a decode: the acausal posterior over position vs time on held-out data,
     with the true position and MAP estimate overlaid.

    uv run python research/curse_of_dim/plot_polymer_marks_and_decode.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder
from non_local_detector.simulate import load_npz_template_amplitudes
from non_local_detector.simulate.mearec_placefield_simulation import (
    make_mearec_placefield_run_data,
)
from non_local_detector.simulate.probe_layouts import polymer_probe_layout

FIG_DIR = Path(__file__).parent / "_figs"
TEMPLATE_NPZ = Path(__file__).parent / "_cache" / "templates_polymer_4s.npz"
WAVEFORM_STD = 6.0  # KDE mark bandwidth for raw amplitudes (matches sweep best)
SHANK_TO_SHOW = 0


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if not TEMPLATE_NPZ.exists():
        raise SystemExit(
            f"Missing {TEMPLATE_NPZ}. Generate real polymer MEArec templates first:\n"
            "  uv run --no-project --python 3.11 --with 'NEURON<9' --with MEArec "
            "--with LFPy --with MEAutility --with pyyaml --with numpy "
            "python research/curse_of_dim/mearec_gen_polymer.py 6 4"
        )

    # Real polymer MEArec templates, 8 contacts per shank (column-subsampled from
    # the full 128-contact polymer probe). The synthetic point-source model is gone.
    full = polymer_probe_layout()
    amps = load_npz_template_amplitudes(TEMPLATE_NPZ)
    sim = make_mearec_placefield_run_data(
        probe_layout=full,
        contacts_per_shank=8,
        unit_contact_amplitudes=amps,
        n_units_per_shank=4,
        sampling_frequency=500,
        n_runs=10,
        max_rate=30.0,
        seed=7,
    )
    assert sim.ground_truth is not None
    marks = sim.spike_waveform_features[SHANK_TO_SHOW]  # (n_spikes, 8)
    spike_pos = sim.ground_truth.spike_true_position[SHANK_TO_SHOW]  # (n_spikes,)
    n_channels = marks.shape[1]
    print(f"Shank {SHANK_TO_SHOW}: {marks.shape[0]} spikes x {n_channels} channels")

    _plot_marks(marks, spike_pos, n_channels)
    _plot_decode(sim)


def _plot_marks(marks: np.ndarray, spike_pos: np.ndarray, n_channels: int) -> None:
    fig = plt.figure(figsize=(14, 5.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.0, 1.1], wspace=0.32, top=0.78)

    # (a) per-channel amplitude vs animal position (place tuning of each channel).
    ax0 = fig.add_subplot(gs[0, 0])
    colors = plt.cm.viridis(np.linspace(0, 1, n_channels))
    order = np.argsort(spike_pos)
    for ch in range(n_channels):
        ax0.scatter(
            spike_pos,
            marks[:, ch],
            s=4,
            color=colors[ch],
            alpha=0.25,
            edgecolors="none",
        )
    ax0.set_xlabel("animal position (cm)")
    ax0.set_ylabel("peak amplitude (a.u.)")
    ax0.set_title(f"(a) 8-channel marks vs position\n(shank {SHANK_TO_SHOW})")

    # (b) 2-D mark manifold: the two highest-variance channels, colored by position.
    ax1 = fig.add_subplot(gs[0, 1])
    var = marks.var(axis=0)
    c_i, c_j = np.argsort(var)[-2:]
    sca = ax1.scatter(
        marks[:, c_i],
        marks[:, c_j],
        c=spike_pos,
        s=8,
        cmap="plasma",
        alpha=0.6,
        edgecolors="none",
    )
    ax1.set_xlabel(f"channel {int(c_i)} amplitude")
    ax1.set_ylabel(f"channel {int(c_j)} amplitude")
    ax1.set_title("(b) mark space\n(colored by position)")
    fig.colorbar(sca, ax=ax1, label="position (cm)", fraction=0.046, pad=0.04)

    # (c) marks heatmap: spikes sorted by position x 8 channels.
    ax2 = fig.add_subplot(gs[0, 2])
    im = ax2.imshow(
        marks[order],
        aspect="auto",
        cmap="magma",
        interpolation="nearest",
        extent=[0, n_channels, spike_pos[order][-1], spike_pos[order][0]],
    )
    ax2.set_xlabel("channel")
    ax2.set_ylabel("animal position at spike (cm)")
    ax2.set_title("(c) marks (spikes sorted by position)")
    fig.colorbar(im, ax=ax2, label="amplitude (a.u.)", fraction=0.046, pad=0.04)

    fig.suptitle(
        "Clusterless marks — polymer probe, 8 channels per shank",
        fontweight="bold",
        y=0.97,
    )
    out = FIG_DIR / "polymer_8ch_marks.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


def _plot_decode(sim) -> None:
    position_time = sim.position_time
    split_time = position_time[int(0.6 * position_time.size)]
    is_training_position = position_time < split_time

    # Raw amplitude marks (decode uses all 4 conditionally-independent shanks).
    features = [np.asarray(f, dtype=float) for f in sim.spike_waveform_features]

    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": WAVEFORM_STD,
            "position_std": 6.0,
            "block_size": 10000,
            "disable_progress_bar": True,
        },
        sampling_frequency=500,
    )
    decoder.fit(
        position_time,
        sim.position,
        sim.spike_times,
        features,
        is_training=is_training_position,
    )

    decode_time = position_time[~is_training_position][::4]
    result = decoder.predict(sim.spike_times, features, time=decode_time)
    posterior = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    posterior = np.where(np.isfinite(posterior), posterior, 0.0)
    row_sums = posterior.sum(axis=1, keepdims=True)
    posterior = posterior / np.where(row_sums > 0, row_sums, 1.0)

    true_position = np.interp(decode_time, position_time, sim.position[:, 0])
    decoded_map = bins[np.argmax(posterior, axis=1)]
    rmse = float(np.sqrt(np.mean((decoded_map - true_position) ** 2)))
    rel_time = decode_time - decode_time[0]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    mesh = ax.pcolormesh(
        rel_time, bins, posterior.T, cmap="bone_r", shading="auto", vmin=0
    )
    ax.plot(rel_time, true_position, color="tab:green", lw=2.0, label="true position")
    ax.plot(
        rel_time, decoded_map, ".", color="tab:red", ms=4, alpha=0.7, label="MAP decode"
    )
    ax.set_xlabel("time (s, held-out)")
    ax.set_ylabel("position (cm)")
    ax.set_title(
        "Clusterless decode — polymer 4 shanks x 8 channels, raw marks "
        f"(MAP RMSE = {rmse:.2f} cm)",
        fontweight="bold",
    )
    ax.legend(loc="upper right", framealpha=0.9)
    fig.colorbar(mesh, ax=ax, label="posterior prob.", fraction=0.025, pad=0.02)
    out = FIG_DIR / "polymer_8ch_decode.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}  (MAP RMSE {rmse:.2f} cm)")


if __name__ == "__main__":
    main()
