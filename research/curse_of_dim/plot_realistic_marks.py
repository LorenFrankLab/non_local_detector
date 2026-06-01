"""Reproduce real-data clusterless mark structure on a simulated tetrode.

Turns on the realism knobs (hash population, shared per-spike gain, unit
overlap) and renders the lower-triangular mark matrix in the style of a real
tetrode observation model: column 1 is each channel's mark amplitude vs
linearized position (the place-tuned intensity), and the off-diagonal panels are
the pairwise channel-vs-channel joint mark densities (the diagonal ridge).

Compare against a real tetrode observation model (e.g. J Neurophysiol
2016 clusterless decoding figure): a dominant low-amplitude blob flat over
position, a diagonal cross-channel ridge, and a sparse position-tuned tail.

    uv run python research/curse_of_dim/plot_realistic_marks.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.simulate import load_npz_template_amplitudes
from non_local_detector.simulate.mearec_placefield_simulation import (
    make_mearec_placefield_run_data,
)
from non_local_detector.simulate.probe_layouts import tetrode_probe_layout

FIG_DIR = Path(__file__).parent / "_figs"
# Real tetrode MEArec templates: 4 tightly-clustered contacts where every spike
# appears on all four (the dense geometry that produces the diagonal ridge). The
# synthetic point-source model was removed; hash_amplitude is scaled to the
# templates so the hash forms the near-threshold blob.
# NOTE: this template set has only 4 units (mearec_gen_dense tetrode 2 2); a
# larger tetrode set (regen in the py3.11 env) would give richer tuned tails.
TEMPLATE_NPZ = Path(__file__).parent / "_cache" / "templates_tetrode_2x2.npz"


def _sim(realistic: bool):
    if not TEMPLATE_NPZ.exists():
        raise SystemExit(
            f"Missing {TEMPLATE_NPZ}. Generate real tetrode MEArec templates first:\n"
            "  uv run --no-project --python 3.11 --with 'NEURON<9' --with MEArec "
            "--with LFPy --with MEAutility --with numpy "
            "python research/curse_of_dim/mearec_gen_dense.py tetrode 2 2"
        )
    amps = load_npz_template_amplitudes(TEMPLATE_NPZ)
    peak = float(np.percentile(amps, 95))
    knobs = (
        {
            "amplitude_nuisance_log_std": 0.5,
            "unit_overlap": 0.3,
            "hash_rate": 60.0,
            "hash_amplitude": 0.25 * peak,
        }
        if realistic
        else {}
    )
    return make_mearec_placefield_run_data(
        probe_layout=tetrode_probe_layout(),
        unit_contact_amplitudes=amps,
        n_units_per_shank=4,
        sampling_frequency=500,
        n_runs=14,
        max_rate=30.0,
        seed=7,
        **knobs,
    )


def _plot_matrix(sim, title: str, out: Path) -> None:
    marks = sim.spike_waveform_features[0]  # (n_spikes, 4)
    assert sim.ground_truth is not None
    pos = sim.ground_truth.spike_true_position[0]
    n_ch = marks.shape[1]
    amp_hi = float(np.percentile(marks, 99.5))
    pos_lo, pos_hi = float(pos.min()), float(pos.max())

    fig, axes = plt.subplots(n_ch, n_ch, figsize=(2.6 * n_ch, 2.6 * n_ch))
    for r in range(n_ch):
        for c in range(n_ch):
            ax = axes[r, c]
            if c == 0:
                # Column 1: channel-r mark amplitude vs linearized position.
                ax.hist2d(
                    pos,
                    marks[:, r],
                    bins=40,
                    range=[[pos_lo, pos_hi], [0, amp_hi]],
                    cmap="Greys",
                )
                ax.set_ylabel(f"Ch {r + 1} max (a.u.)")
                if r == n_ch - 1:
                    ax.set_xlabel("Linearized position")
            elif c <= r:
                # Lower triangle: channel-(c-1) vs channel-r joint mark density.
                ax.hist2d(
                    marks[:, c - 1],
                    marks[:, r],
                    bins=40,
                    range=[[0, amp_hi], [0, amp_hi]],
                    cmap="Greys",
                )
                if r == n_ch - 1:
                    ax.set_xlabel(f"Ch {c} max (a.u.)")
            else:
                ax.axis("off")
    fig.suptitle(title, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _plot_matrix(
        _sim(realistic=False),
        "Simulated tetrode marks — CLEAN (no hash / gain / overlap)",
        FIG_DIR / "tetrode_marks_clean.png",
    )
    real = _sim(realistic=True)
    n_hash = int((real.ground_truth.spike_unit_ids[0] == -1).sum())
    n_tot = real.spike_waveform_features[0].shape[0]
    print(
        f"realistic: {n_tot} spikes on shank 0, {n_hash} hash ({100 * n_hash / n_tot:.0f}%)"
    )
    _plot_matrix(
        real,
        "Simulated tetrode marks — REALISTIC (hash + shared gain + unit overlap)",
        FIG_DIR / "tetrode_marks_realistic.png",
    )


if __name__ == "__main__":
    main()
