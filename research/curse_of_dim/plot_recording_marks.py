"""Visualize the MEArec recording-derived (simulated) clusterless marks for a probe.

Renders the detected per-contact marks as a grid of "mark amplitude vs animal
position" panels (one per contact, ordered along the shank). Each place-tuned
unit shows up as an amplitude bump at the positions where it fires, on the
contacts nearest its soma -- this is what the clusterless decoder consumes.
Scales from a tetrode (4 contacts) to a polymer shank (32 contacts).

    uv run python research/curse_of_dim/plot_recording_marks.py \
        research/curse_of_dim/_cache/recording_marks_tetrode_r0.npz \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r0.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).parent / "_figs"


def _plot_one(path: str) -> None:
    d = np.load(path, allow_pickle=True)
    marks = np.asarray(d["marks"], dtype=float)  # (n_spikes, n_contacts)
    spike_pos = np.asarray(d["true_position"], dtype=float)
    chan_pos = np.asarray(d["channel_positions"], dtype=float)
    meta = json.loads(str(d["meta"]))
    probe = str(meta.get("probe", "unknown"))
    n_spikes, n_ch = marks.shape

    # Order contacts top->bottom along the shank (by depth y) so the grid reads
    # like the physical probe.
    order = (
        np.argsort(-chan_pos[:, 1]) if chan_pos.shape[0] == n_ch else np.arange(n_ch)
    )
    amp_hi = float(np.percentile(marks, 99.5))

    ncols = min(8, n_ch)
    nrows = int(np.ceil(n_ch / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(1.7 * ncols, 1.7 * nrows), squeeze=False, sharex=True
    )
    for panel, c in enumerate(order):
        ax = axes[panel // ncols][panel % ncols]
        ax.scatter(spike_pos, marks[:, c], s=3, alpha=0.25, color="k", linewidths=0)
        ax.set_ylim(0, amp_hi)
        ax.set_title(
            f"c{c} (y={chan_pos[c, 1]:.0f})" if chan_pos.shape[0] == n_ch else f"c{c}",
            fontsize=7,
        )
        ax.tick_params(labelsize=6)
        if panel % ncols == 0:
            ax.set_ylabel("amp (uV)", fontsize=7)
        if panel // ncols == nrows - 1:
            ax.set_xlabel("position (cm)", fontsize=7)
    for panel in range(n_ch, nrows * ncols):  # blank unused cells
        axes[panel // ncols][panel % ncols].axis("off")

    fig.suptitle(
        f"{probe} MEArec recording-derived (simulated) marks: per-contact amplitude vs position "
        f"(n={n_spikes}, {n_ch} contacts, {meta.get('duration_s', '?')} s)",
        fontweight="bold",
        fontsize=10,
        y=0.997,
    )
    out = FIG_DIR / f"recording_marks_{probe.replace('-', '_')}.png"
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}  ({probe}: {n_spikes} marks x {n_ch} contacts)")


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: plot_recording_marks.py <recording_marks_*.npz> [...]")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for path in sys.argv[1:]:
        _plot_one(path)


if __name__ == "__main__":
    main()
