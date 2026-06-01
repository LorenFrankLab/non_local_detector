"""Figure for the real-marks contacts x transform sweep.

Reads a shank_mark_sweep.py ``--recording-npz`` results JSON (real gen_recordings
detected marks) and plots best-over-bandwidth MAP RMSE vs contacts-per-shank, one
line per transform family (raw / zscore / whiten / pca-k / physics), averaged over
replicate probes (mean +/- std). This is the figure for the comprehensive test:
raw collapses as contacts grow while the transforms rescue it.

    uv run python research/curse_of_dim/plot_real_marks_sweep.py \
        research/curse_of_dim/_results_real_marks_polymer.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).parent / "_figs"
# Transform family -> (display label, color). pca keeps its component count.
STYLE = {
    "raw": ("raw", "tab:red"),
    "zscore": ("zscore", "tab:orange"),
    "whiten": ("whiten", "tab:purple"),
    "pca2": ("pca-2", "#9ecae1"),
    "pca4": ("pca-4", "#4292c6"),
    "pca8": ("pca-8", "tab:blue"),
    "physics": ("physics", "tab:green"),
}


def _family(row: dict) -> str:
    method = row["transform_method"]
    if method == "pca":
        return f"pca{row['n_components']}"
    return method


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: plot_real_marks_sweep.py <results.json>")
    rows = json.loads(Path(sys.argv[1]).read_text())
    ok = [r for r in rows if r.get("status") == "OK" and r.get("rmse_map") is not None]
    if not ok:
        raise SystemExit("no OK rows with rmse_map in results")
    layout = ok[0]["layout"]

    # best-over-bandwidth per (contacts, family, seed), then mean +/- std over seeds.
    best: dict[tuple, float] = {}
    for r in ok:
        key = (int(r["contacts_per_shank"]), _family(r), r.get("seed"))
        best[key] = min(best.get(key, float("inf")), float(r["rmse_map"]))
    agg: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for (contacts, family, _seed), rmse in best.items():
        agg[family][contacts].append(rmse)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for family in STYLE:
        if family not in agg:
            continue
        ks = sorted(agg[family])
        means = [float(np.mean(agg[family][k])) for k in ks]
        stds = [float(np.std(agg[family][k])) for k in ks]
        label, color = STYLE[family]
        ax.errorbar(
            ks, means, yerr=stds, marker="o", lw=2, capsize=3, color=color, label=label
        )

    ax.set_xscale("log", base=2)
    all_ks = sorted({int(r["contacts_per_shank"]) for r in ok})
    ax.set_xticks(all_ks)
    ax.set_xticklabels([str(k) for k in all_ks])
    ax.set_xlabel("contacts per shank (contiguous block)")
    ax.set_ylabel("best-over-bandwidth MAP RMSE (cm)")
    ax.set_title(
        f"Real recording marks: contacts x transform ({layout})",
        fontweight="bold",
    )
    ax.legend(ncol=2)
    ax.grid(alpha=0.3)
    out = FIG_DIR / f"real_marks_sweep_{layout.replace('-', '_')}.png"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
