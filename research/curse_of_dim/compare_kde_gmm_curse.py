"""Does clusterless_gmm hit the contact-dimensionality curse like clusterless_kde?

Decodes the polymer probe (4 conditionally-independent shanks) at its MEArec
recording-derived (simulated) marks, per-group, across contacts-per-shank, with
BOTH shipped clusterless likelihoods:

  * clusterless_kde_log  (best over a small bandwidth grid)
  * clusterless_gmm      (best over a small GMM-component grid)

Each likelihood gets its own "best config" (KDE's bandwidth ~ GMM's component
count), so the comparison is the algorithm, not a single tuning. GMM fit/predict
failures are recorded as FAIL (a failure mode in itself), not hidden.

LIMITATIONS — this is a *provisional* diagnostic, NOT a GMM-vs-KDE verdict, and is
superseded by the mechanism plan's Phase-0 rules
(``docs/research/clusterless_curse_mechanism_plan.md``):
  * **Best-over-TEST selection.** Each config's RMSE is computed on the held-out
    decode period and the minimum is reported — an optimistic, leaky selection. It
    also favors GMM, which searches more configs (components x reg_covar) than KDE
    (bandwidth only). Phase 0 replaces this with chronological validation selection.
  * **Gaussian-by-construction marks.** gen_recordings marks are ~Gaussian-friendly,
    so a well-specified GMM tying KDE is near-circular and says little about real
    (non-Gaussian) data.
Read any below-cliff "parity" through both caveats.

    uv run python research/curse_of_dim/compare_kde_gmm_curse.py \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r{0,1,2,3}.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder

CONTACTS = [2, 4, 6, 8, 10, 12, 16, 24, 32]
# Include 6.0: the dimensionality note finds raw 8-contact KDE is rescued at
# waveform_std=6, so omitting it under-tuned KDE below the cliff (unfair vs GMM's
# larger grid). It is unlikely to rescue 10+ contacts but can shift below-cliff parity.
KDE_STDS = [6.0, 12.0, 24.0, 48.0]
# GMM gets a fair grid: enough components to match KDE's resolution, with
# reg_covar large enough that the full-covariance EM fit actually converges
# (reg_covar=1e-6 fails at >=32 components on hash-dominated recording-derived marks).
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


def _eval_configs(
    spike_times, features, position_time, position, is_training, algo, configs
):
    """Evaluate every config in the grid; return a self-describing record with the
    per-config rmse/failure, the best (min) rmse, and the winning config so the
    result is auditable as data (not just a printed best)."""
    per_config = []
    for params in configs:
        try:
            rmse = _decode(
                spike_times,
                features,
                position_time,
                position,
                is_training,
                algo,
                params,
            )
            # A non-finite RMSE means the decode degenerated (no valid posterior
            # row -> _decode returns nan). That is a failure mode, NOT a usable
            # config: record it as INVALID so it cannot win min(...) below.
            if np.isfinite(rmse):
                per_config.append({"params": params, "rmse": rmse, "status": "OK"})
            else:
                per_config.append({"params": params, "rmse": None, "status": "INVALID"})
                print(f"      {algo} {params}: INVALID (non-finite RMSE)")
        except Exception as e:  # noqa: BLE001 - record algorithm failures AS DATA
            per_config.append(
                {
                    "params": params,
                    "rmse": None,
                    "status": "FAIL",
                    "error_type": type(e).__name__,
                }
            )
            print(f"      {algo} {params}: FAIL {type(e).__name__}")
    # Select only finite (OK) configs; FAIL and INVALID are both excluded. Count
    # them separately: a thrown FAIL (estimator crashed) and an INVALID (the fit
    # ran but the decode degenerated to a non-finite RMSE) are distinct scientific
    # diagnostics.
    ok = [r for r in per_config if r["status"] == "OK"]
    best = min(ok, key=lambda r: r["rmse"]) if ok else None
    return {
        "algorithm": algo,
        "best_rmse": best["rmse"] if best else None,
        "best_params": best["params"] if best else None,
        "n_fail": sum(r["status"] == "FAIL" for r in per_config),
        "n_invalid": sum(r["status"] == "INVALID" for r in per_config),
        "per_config": per_config,
    }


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

    records, kde_rmse, gmm_rmse = [], [], []
    for k in CONTACTS:
        st = [s[0] for s in shanks]
        ft = [_contiguous_k(s[1], s[2], k, s[0] < split_time) for s in shanks]
        kde = _eval_configs(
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
        gmm = _eval_configs(
            st, ft, position_time, position, is_training, "clusterless_gmm", gmm_configs
        )
        records.append(
            {"contacts_per_shank": k, "n_shanks": len(shanks), "kde": kde, "gmm": gmm}
        )
        rk, rg = kde["best_rmse"], gmm["best_rmse"]
        kde_rmse.append(rk if rk is not None else np.nan)
        gmm_rmse.append(rg if rg is not None else np.nan)
        gtxt = f"{rg:.2f}" if rg is not None else "ALL-FAIL"
        ktxt = f"{rk:.2f}" if rk is not None else "ALL-FAIL"
        print(
            f"  contacts/shank={k:3d}: KDE={ktxt} cm | GMM={gtxt} cm "
            f"(GMM fail={gmm['n_fail']} invalid={gmm['n_invalid']}/{len(gmm_configs)})"
        )

    out_json = Path(__file__).parent / "_results_kde_gmm_curse.json"
    out_json.write_text(json.dumps(records, indent=2, default=float))
    print(f"WROTE {out_json}")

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
        "Curse on MEArec recording-derived marks: KDE vs GMM", fontweight="bold"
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
