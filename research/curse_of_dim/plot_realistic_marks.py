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
from non_local_detector.simulate.probe_layouts import (
    polymer_probe_layout,
    tetrode_probe_layout,
)

FIG_DIR = Path(__file__).parent / "_figs"
CACHE = Path(__file__).parent / "_cache"
# Real MEArec templates. The tetrode's 4 contacts are tightly clustered (every
# spike appears on all four -> strong diagonal ridge); the polymer shank's
# contacts are 26 um apart (sparse footprints, max_visible_contacts enforced), so
# its per-shank marks are MORE separable -- which is why per-shank polymer
# decoding is easier. The synthetic point-source model was removed; hash_amplitude
# is scaled to the templates so the hash forms the near-threshold blob.
TETRODE_NPZ = CACHE / "templates_tetrode_6x4.npz"
POLYMER_NPZ = CACHE / "templates_polymer_4s.npz"


# Exact py3.11 generation command for each template set (so a clean checkout can
# reproduce the figures without hunting for the generator invocation).
_GEN_COMMANDS = {
    "templates_tetrode_6x4.npz": (
        "uv run --no-project --python 3.11 --with 'NEURON<9' --with MEArec "
        "--with LFPy --with MEAutility --with numpy "
        "python research/curse_of_dim/mearec_gen_dense.py tetrode 6 4"
    ),
    "templates_polymer_4s.npz": (
        "uv run --no-project --python 3.11 --with 'NEURON<9' --with MEArec "
        "--with LFPy --with MEAutility --with pyyaml --with numpy "
        "python research/curse_of_dim/mearec_gen_polymer.py 8 6"
    ),
}


def _sim(npz, layout, *, contacts_per_shank, n_units_per_shank, realistic, sparsify):
    if not npz.exists():
        cmd = _GEN_COMMANDS.get(npz.name, "(see research/curse_of_dim/README.md)")
        raise SystemExit(
            f"Missing {npz}.\nGenerate it first (Python 3.11 env):\n  {cmd}"
        )
    amps = load_npz_template_amplitudes(npz)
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
    if realistic and sparsify is not None:
        knobs["max_visible_contacts"] = sparsify
    return make_mearec_placefield_run_data(
        probe_layout=layout,
        contacts_per_shank=contacts_per_shank,
        unit_contact_amplitudes=amps,
        n_units_per_shank=n_units_per_shank,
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


def _hash_fraction(sim) -> str:
    n_hash = int((sim.ground_truth.spike_unit_ids[0] == -1).sum())
    n_tot = sim.spike_waveform_features[0].shape[0]
    return f"{n_tot} spikes on shank 0, {n_hash} hash ({100 * n_hash / max(n_tot, 1):.0f}%)"


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Tetrode: 4 tightly-clustered contacts -> strong diagonal ridge.
    tet = {
        "npz": TETRODE_NPZ,
        "layout": tetrode_probe_layout(),
        "contacts_per_shank": None,
        "n_units_per_shank": 8,
        "sparsify": None,
    }
    _plot_matrix(
        _sim(**tet, realistic=False),
        "Simulated TETRODE marks — CLEAN (no hash / gain / overlap)",
        FIG_DIR / "tetrode_marks_clean.png",
    )
    real_tet = _sim(**tet, realistic=True)
    print(f"tetrode realistic: {_hash_fraction(real_tet)}")
    _plot_matrix(
        real_tet,
        "Simulated TETRODE marks — REALISTIC (hash + shared gain + unit overlap)",
        FIG_DIR / "tetrode_marks_realistic.png",
    )

    # Polymer: one 6-contact shank (26 um pitch), spikes visible on <=3 contacts.
    # Sparse footprints -> marks are more separable than a dense tetrode.
    poly = {
        "npz": POLYMER_NPZ,
        "layout": polymer_probe_layout(),
        "contacts_per_shank": 6,
        "n_units_per_shank": 6,
        "sparsify": 3,
    }
    _plot_matrix(
        _sim(**poly, realistic=False),
        "Simulated POLYMER shank marks — CLEAN (6 contacts, 26 um pitch)",
        FIG_DIR / "polymer_marks_clean.png",
    )
    real_poly = _sim(**poly, realistic=True)
    print(f"polymer realistic: {_hash_fraction(real_poly)}")
    _plot_matrix(
        real_poly,
        "Simulated POLYMER shank marks — REALISTIC (hash + gain + overlap, "
        "<=3 visible contacts)",
        FIG_DIR / "polymer_marks_realistic.png",
    )


if __name__ == "__main__":
    main()
