"""Per-group clusterless decode of MEArec recording-derived (simulated) marks at
ACTUAL probe geometries (no contact subsampling, no pooling).

The Frank-Lab/spyglass clusterless decoder consumes a LIST of
``(spike_times, features)`` -- one marked point process per conditionally
independent electrode group -- and uses each group's full set of contacts as the
mark. So we decode each probe at its defined geometry:

  * tetrode     : 1 group  x  4 contacts
  * polymer     : 4 shanks x 32 contacts, each shank a conditionally-independent
                  group (4 separate point processes; shanks are >=350 um apart so
                  a unit on one shank is invisible to the others)
  * neuropixels : 1 group  x 128 contacts (one continuous probe, no sub-grouping)

Each input npz comes from ``mearec_gen_recording.py <probe> <run>``. Runs of the
SAME probe are interpreted by geometry:
  - polymer-shank: consecutive groups of SHANKS_PER_POLYMER runs form one polymer
    probe (its shanks); multiple such groups are replicate probes.
  - tetrode / neuropixels: each run is a replicate single-group probe.
We report best-over-bandwidth MAP RMSE, mean +/- std over replicate probes.

    uv run python research/curse_of_dim/plot_recording_pergroup_decode.py \
        research/curse_of_dim/_cache/recording_marks_tetrode_r*.npz \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r*.npz \
        research/curse_of_dim/_cache/recording_marks_neuropixels_r*.npz
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

SHANKS_PER_POLYMER = 4
BW_GRID_UV = [12.0, 24.0, 48.0]  # KDE mark bandwidth grid (uV, raw amplitudes)
POSITION_STD = 6.0
TRAIN_FRAC = 0.6
DECODE_STRIDE = 10
FIG_DIR = Path(__file__).parent / "_figs"
# Display order + labels.
PROBE_ORDER = ["tetrode", "polymer-shank", "neuropixels"]
PROBE_LABEL = {
    "tetrode": "tetrode\n(1x4c)",
    "polymer-shank": f"polymer\n({SHANKS_PER_POLYMER}x32c groups)",
    "neuropixels": "neuropixels\n(1x128c)",
}


def _decode_rmse(
    spike_times, features, position_time, position, is_training, bw
) -> float:
    """Per-group ClusterlessDecoder: lists hold one (point process, mark) per
    conditionally-independent group. MAP RMSE on held-out time."""
    fs_decode = 1.0 / np.median(np.diff(position_time))
    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": bw,
            "position_std": POSITION_STD,
            "block_size": 10000,
            "disable_progress_bar": True,
        },
        sampling_frequency=fs_decode,
    )
    feats = [f.astype(np.float64) for f in features]
    decoder.fit(
        position_time, position[:, None], spike_times, feats, is_training=is_training
    )
    decode_time = position_time[~is_training][::DECODE_STRIDE]
    result = decoder.predict(spike_times, feats, time=decode_time)
    posterior = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    posterior = np.where(np.isfinite(posterior), posterior, 0.0)
    row_sums = posterior.sum(axis=1, keepdims=True)
    # Bins whose posterior was entirely zero/non-finite are degenerate: argmax
    # would score an arbitrary bins[0] decode, so exclude them from the RMSE.
    valid = row_sums[:, 0] > 0
    posterior = posterior / np.where(row_sums > 0, row_sums, 1.0)
    truth = np.interp(decode_time, position_time, position)
    decoded = bins[np.argmax(posterior, axis=1)]
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.mean((decoded[valid] - truth[valid]) ** 2)))


def _best_over_bw(spike_times, features, position_time, position, is_training) -> float:
    """Min MAP RMSE over the bandwidth grid; one decode of a list of groups.

    Decode failures are SURFACED, not hidden: the exception type + count are
    printed, a partial grid is flagged (the reported min is over survivors only),
    and an all-failed grid returns NaN so a systemic harness bug is visible rather
    than masquerading as an optimistic best-bandwidth number."""
    rmses: list[float] = []
    failures: list[tuple[float, Exception]] = []
    for bw in BW_GRID_UV:
        try:
            rmses.append(
                _decode_rmse(
                    spike_times, features, position_time, position, is_training, bw
                )
            )
        except Exception as e:  # noqa: BLE001 - surfaced below with type + count
            failures.append((bw, e))
    if failures:
        detail = ", ".join(f"bw={bw}:{type(e).__name__}" for bw, e in failures)
        status = "min over SURVIVORS" if rmses else "ALL FAILED -> NaN"
        print(
            f"      WARNING: {len(failures)}/{len(BW_GRID_UV)} bandwidths failed "
            f"({detail}); reporting {status}. first error: {failures[0][1]!r}"
        )
    return min(rmses) if rmses else float("nan")


def _probe_of(d) -> str:
    try:
        return str(json.loads(str(d["meta"])).get("probe", "unknown"))
    except Exception:  # noqa: BLE001
        return "unknown"


def _run_of(path: str) -> int:
    m = re.search(r"_r(\d+)\.npz$", path)
    return int(m.group(1)) if m else 0


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: plot_recording_pergroup_decode.py <marks_*.npz> [...]")
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Each probe carries its own trajectory (session length can differ between
    # probes, e.g. 900 s polymer/tetrode vs 120 s Neuropixels), so read the
    # trajectory per probe from its own npz rather than sharing one.
    by_probe: dict[str, list[tuple[int, np.ndarray, np.ndarray]]] = defaultdict(list)
    traj_by_probe: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for path in sorted(sys.argv[1:], key=_run_of):
        d = np.load(path, allow_pickle=True)
        probe = _probe_of(d)
        by_probe[probe].append(
            (
                _run_of(path),
                np.asarray(d["spike_times"], dtype=float),
                np.asarray(d["marks"], dtype=float),
            )
        )
        traj_by_probe.setdefault(
            probe,
            (
                np.asarray(d["position_time"], dtype=float),
                np.asarray(d["position"], dtype=float),
            ),
        )

    prior_floor = 0.0
    results = {}  # probe -> (mean, std, per_probe_rmses)
    for probe, runs in by_probe.items():
        runs.sort(key=lambda r: r[0])
        position_time, position = traj_by_probe[probe]
        is_training = position_time < (TRAIN_FRAC * float(position_time[-1]))
        decode_time = position_time[~is_training][::DECODE_STRIDE]
        truth = np.interp(decode_time, position_time, position)
        prior_floor = float(np.sqrt(np.mean((truth - np.median(position)) ** 2)))
        if probe == "polymer-shank":
            # Consecutive groups of SHANKS_PER_POLYMER runs = one polymer probe's
            # conditionally-independent shanks; extra groups -> replicate probes.
            probes = [
                runs[i : i + SHANKS_PER_POLYMER]
                for i in range(0, len(runs), SHANKS_PER_POLYMER)
            ]
            probes = [p for p in probes if len(p) == SHANKS_PER_POLYMER]
            per_probe = [
                _best_over_bw(
                    [t for _, t, _ in p],
                    [m for _, _, m in p],
                    position_time,
                    position,
                    is_training,
                )
                for p in probes
            ]
        else:
            # Each run is a replicate single-group probe.
            per_probe = [
                _best_over_bw([t], [m], position_time, position, is_training)
                for _, t, m in runs
            ]
        per_probe = np.asarray(per_probe, dtype=float)
        results[probe] = (float(per_probe.mean()), float(per_probe.std()), per_probe)
        n_c = runs[0][2].shape[1]
        print(
            f"{probe}: {len(runs)} run(s), {n_c} c/group -> "
            f"{len(per_probe)} probe decode(s): RMSE "
            f"{per_probe.mean():6.2f} +/- {per_probe.std():5.2f} cm "
            f"{np.round(per_probe, 1).tolist()}"
        )

    # Bar chart, one bar per probe geometry.
    probes = [p for p in PROBE_ORDER if p in results] + [
        p for p in results if p not in PROBE_ORDER
    ]
    means = [results[p][0] for p in probes]
    stds = [results[p][1] for p in probes]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(
        range(len(probes)),
        means,
        yerr=stds,
        capsize=5,
        color=["tab:green", "tab:blue", "tab:red"][: len(probes)],
    )
    ax.axhline(prior_floor, color="0.5", ls="--", lw=1.5, label="spatial-prior floor")
    ax.set_xticks(range(len(probes)))
    ax.set_xticklabels([PROBE_LABEL.get(p, p) for p in probes])
    ax.set_ylabel("best-over-bandwidth MAP RMSE (cm)")
    ax.set_title(
        "Per-group clusterless decode of simulated marks at actual probe geometries",
        fontweight="bold",
        fontsize=11,
    )
    for b, m in zip(bars, means, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, m, f"{m:.1f}", ha="center", va="bottom")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    out = FIG_DIR / "recording_pergroup_decode.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
