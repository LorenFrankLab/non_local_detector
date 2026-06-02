"""Phase 2.1a: per-TRUE-UNIT mark Gaussianity (label-free baseline).

Whether GMM is misspecified on the marks (the Q7b discriminator) hinges on how
Gaussian each *unit's* mark cloud is. An earlier check assigned clusters with a GMM
and tested those for normality — circular (a GMM carves Gaussian-ish chunks). Now
that ``mearec_gen_recording.py`` persists the ground-truth ``true_unit`` per
detection, we can test each TRUE unit's marks directly, with no clustering step.

For each unit with enough matched (optionally collision-free) detections, report the
per-channel skewness, excess kurtosis, and a D'Agostino-Pearson normaltest, then
aggregate: the fraction of unit-channels that pass the normaltest and the median
|skew| / |excess-kurtosis|. This is the baseline the Phase-2.1 bursting upgrade must
move (toward real-data non-Gaussianity) for the sim to discriminate GMM from KDE.

    uv run python research/curse_of_dim/measure_mark_gaussianity.py \
        research/curse_of_dim/_cache/recording_marks_tetrode_r0.npz
"""

from __future__ import annotations

import sys

import numpy as np
from scipy import stats

MIN_SPIKES = 100  # need enough detections per unit for a meaningful normaltest


def _summarize(npz_path: str, *, drop_collisions: bool) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    if "true_unit" not in d.files:
        raise SystemExit(f"{npz_path} has no 'true_unit' — regenerate the marks first.")
    marks = np.asarray(d["marks"], dtype=float)
    true_unit = np.asarray(d["true_unit"], dtype=int)
    n_in_window = np.asarray(d["n_true_in_window"], dtype=int)

    keep = true_unit >= 0
    if drop_collisions:
        keep &= n_in_window < 2
    marks, true_unit = marks[keep], true_unit[keep]

    skews, kurts, pass_normal = [], [], []
    n_units = 0
    for u in np.unique(true_unit):
        x = marks[true_unit == u]
        if x.shape[0] < MIN_SPIKES:
            continue
        n_units += 1
        for c in range(x.shape[1]):
            col = x[:, c]
            if np.ptp(col) == 0:  # a contact that never sees this unit -> skip
                continue
            skews.append(abs(float(stats.skew(col))))
            kurts.append(abs(float(stats.kurtosis(col))))  # excess (0 = Gaussian)
            pass_normal.append(stats.normaltest(col).pvalue > 0.05)
    n_chan = len(pass_normal)
    return {
        "n_units_tested": n_units,
        "n_unit_channels": n_chan,
        "frac_gaussian": float(np.mean(pass_normal)) if n_chan else float("nan"),
        "median_abs_skew": float(np.median(skews)) if skews else float("nan"),
        "median_abs_exkurt": float(np.median(kurts)) if kurts else float("nan"),
    }


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("pass one or more recording-marks npz (with true_unit)")
    print(
        f"{'npz':42s} {'set':14s} {'units':>5} {'uchan':>5} "
        f"{'%gauss':>7} {'|skew|':>7} {'|exkurt|':>8}"
    )
    for path in paths:
        name = path.split("/")[-1]
        for label, drop in [("matched", False), ("collision-free", True)]:
            r = _summarize(path, drop_collisions=drop)
            print(
                f"{name:42s} {label:14s} {r['n_units_tested']:>5d} "
                f"{r['n_unit_channels']:>5d} {100 * r['frac_gaussian']:>6.0f}% "
                f"{r['median_abs_skew']:>7.3f} {r['median_abs_exkurt']:>8.3f}"
            )


if __name__ == "__main__":
    main()
