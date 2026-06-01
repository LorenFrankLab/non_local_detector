"""Does clusterless_gmm hit the contact-dimensionality curse like clusterless_kde?

Decodes the polymer probe (4 conditionally-independent shanks) at its real
gen_recordings marks, per-group, across contacts-per-shank, with BOTH shipped
clusterless likelihoods:

  * clusterless_kde_log  (best over a small bandwidth grid)
  * clusterless_gmm      (best over a small GMM-component grid)

Each likelihood gets its own "best config" (KDE's bandwidth ~ GMM's component
count), so the comparison is the algorithm, not a single tuning. GMM fit/predict
failures are recorded as FAIL (a failure mode in itself), not hidden.

    uv run python research/curse_of_dim/compare_kde_gmm_curse.py \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r{0,1,2,3}.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

CONTACTS = [2, 4, 6, 8, 10, 12, 16, 24, 32]
KDE_STDS = [12.0, 24.0, 48.0]
# GMM gets a fair grid: enough components to match KDE's resolution, with
# reg_covar large enough that the full-covariance EM fit actually converges
# (reg_covar=1e-6 fails at >=32 components on hash-dominated real marks).
GMM_COMPONENTS = [16, 32, 48, 64]
GMM_REG_COVAR = [1e-3, 1e-2]
TRAIN_FRAC = 0.6
DECODE_STRIDE = 10
FIG_DIR = Path(__file__).parent / "_figs"


def _contiguous_k(marks, positions, k, train_mask):
    if k >= marks.shape[1]:
        return marks
    order = np.argsort(positions[:, 1])
    energy = marks[train_mask].sum(axis=0)[order]
    window = np.array([energy[i : i + k].sum() for i in range(len(order) - k + 1)])
    s = int(window.argmax())
    return marks[:, order[s : s + k]]


def _decode(spike_times, features, position_time, position, is_training, algo, params):
    fs = 1.0 / np.median(np.diff(position_time))
    dec = ClusterlessDecoder(
        clusterless_algorithm=algo,
        clusterless_algorithm_params=params,
        sampling_frequency=fs,
    )
    dec.fit(
        position_time, position[:, None], spike_times, features, is_training=is_training
    )
    decode_time = position_time[~is_training][::DECODE_STRIDE]
    result = dec.predict(spike_times, features, time=decode_time)
    post = np.asarray(result["acausal_posterior"].values, dtype=float)
    bins = np.asarray(result["position"].values, dtype=float)
    post = np.where(np.isfinite(post), post, 0.0)
    rs = post.sum(axis=1, keepdims=True)
    valid = rs[:, 0] > 0
    post = post / np.where(rs > 0, rs, 1.0)
    truth = np.interp(decode_time, position_time, position)
    decoded = bins[np.argmax(post, axis=1)]
    if not valid.any():
        return float("nan")
    return float(np.sqrt(np.mean((decoded[valid] - truth[valid]) ** 2)))


def _best(spike_times, features, position_time, position, is_training, algo, configs):
    """Best RMSE over the algorithm's config grid; None if every config errors."""
    rmses = []
    for params in configs:
        try:
            rmses.append(
                _decode(
                    spike_times,
                    features,
                    position_time,
                    position,
                    is_training,
                    algo,
                    params,
                )
            )
        except Exception as e:  # noqa: BLE001 - record algorithm failures as data
            print(f"      {algo} {params}: FAIL {type(e).__name__}")
    return min(rmses) if rmses else None


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit("pass the 4 polymer shank npz (runs 0-3)")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    first = np.load(sys.argv[1], allow_pickle=True)
    position_time = np.asarray(first["position_time"], dtype=float)
    position = np.asarray(first["position"], dtype=float)
    duration = float(position_time[-1])
    is_training = position_time < (TRAIN_FRAC * duration)
    split_time = position_time[int(TRAIN_FRAC * position_time.size)]

    shanks = []
    for path in sys.argv[1:5]:
        d = np.load(path, allow_pickle=True)
        shanks.append(
            (
                np.asarray(d["spike_times"], dtype=float),
                np.asarray(d["marks"], dtype=float),
                np.asarray(d["channel_positions"], dtype=float),
            )
        )

    kde_rmse, gmm_rmse = [], []
    for k in CONTACTS:
        st = [s[0] for s in shanks]
        ft = [_contiguous_k(s[1], s[2], k, s[0] < split_time) for s in shanks]
        rk = _best(
            st,
            ft,
            position_time,
            position,
            is_training,
            "clusterless_kde_log",
            [
                {
                    "waveform_std": b,
                    "position_std": 6.0,
                    "block_size": 10000,
                    "disable_progress_bar": True,
                }
                for b in KDE_STDS
            ],
        )
        gmm_configs: list[dict] = []
        for n in GMM_COMPONENTS:
            for reg in GMM_REG_COVAR:
                cfg: dict = {
                    f"gmm_components_{x}": n for x in ("occupancy", "gpi", "joint")
                }
                cfg["gmm_reg_covar"] = reg
                gmm_configs.append(cfg)
        rg = _best(
            st, ft, position_time, position, is_training, "clusterless_gmm", gmm_configs
        )
        kde_rmse.append(rk if rk is not None else np.nan)
        gmm_rmse.append(rg if rg is not None else np.nan)
        gtxt = f"{rg:.2f}" if rg is not None else "ALL-FAIL"
        print(f"  contacts/shank={k:3d}: KDE={rk:.2f} cm | GMM={gtxt} cm")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        CONTACTS, kde_rmse, "o-", color="tab:blue", lw=2, label="clusterless_kde_log"
    )
    ax.plot(CONTACTS, gmm_rmse, "s-", color="tab:red", lw=2, label="clusterless_gmm")
    ax.set_xscale("log", base=2)
    ax.set_xticks(CONTACTS)
    ax.set_xticklabels([str(k) for k in CONTACTS])
    ax.set_xlabel("contacts per shank (polymer, 4-shank per-group decode)")
    ax.set_ylabel("best-over-config MAP RMSE (cm)")
    ax.set_title(
        "Curse on real marks: KDE vs GMM clusterless likelihoods", fontweight="bold"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    out = FIG_DIR / "kde_vs_gmm_curse_polymer.png"
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
