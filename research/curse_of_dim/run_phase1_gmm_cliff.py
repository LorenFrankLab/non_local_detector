"""Phase 1 (GMM): does a correctly-specified parametric smoother also cliff?

The KDE cliff (run_phase1_cliff.py) was a high-D statistical sparsity threshold,
not a KDE-specific quirk. This asks the parametric version (mechanism plan Q7a): on
the Gaussian-friendly gen_recordings marks (where a GMM is well-specified — see the
plan's load-bearing constraint), does ``clusterless_gmm`` cliff at the same ~10
contacts, and is the collapse STATISTICAL (the joint density goes position-flat,
like KDE) or a PARAMETRIC FIT failure (EM diverges / degenerate covariances)?

Sweeps the 4-shank polymer marks over contacts-per-shank x a small GMM grid
(components x reg_covar), decoding with clusterless_gmm and recording the
algorithm-agnostic posterior diagnostics (RMSE, true-position log-density, entropy,
degenerate-bin fraction) plus whether the EM fit succeeded. The mark-space sparsity
itself is identical to the KDE run (same marks).

    uv run python research/curse_of_dim/run_phase1_gmm_cliff.py \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r*.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from phase0_harness import true_position_log_density
from shank_mark_sweep import (
    _contiguous_k,
    _posterior_metrics,
    _posterior_to_position_posterior,
    _real_marks_probes,
)

from non_local_detector.models.decoder import ClusterlessDecoder

CONTACTS = (6, 8, 10, 12, 16, 32)
GMM_COMPONENTS = (32, 64)
GMM_REG_COVAR = (1e-3, 1e-2)
TRAIN_FRAC = 0.6
DECODE_STRIDE = 10


def _is_finite_decode(res: dict) -> bool:
    """A config is usable only if the operating metrics are finite."""
    return all(
        np.isfinite(float(res.get(key, np.nan)))
        for key in ("rmse_map", "log_density", "entropy")
    )


def _gmm_params(n_components: int, reg_covar: float) -> dict:
    params: dict = {
        f"gmm_components_{x}": n_components for x in ("occupancy", "gpi", "joint")
    }
    params["gmm_reg_covar"] = reg_covar
    return params


def _decode_gmm(shanks, position_time, position, k, params, fs):
    """Fit clusterless_gmm on the first TRAIN_FRAC, decode the held-out window."""
    duration = float(position_time[-1])
    is_training = position_time < (TRAIN_FRAC * duration)
    split_time = position_time[int(TRAIN_FRAC * position_time.size)]
    decode_time = position_time[~is_training][::DECODE_STRIDE]

    spike_times_list, features_list = [], []
    for times, marks, chan_pos in shanks:
        marks_k, _ = _contiguous_k(marks, chan_pos, k, times < split_time)
        spike_times_list.append(times)
        features_list.append(marks_k)

    decoder = ClusterlessDecoder(
        clusterless_algorithm="clusterless_gmm",
        clusterless_algorithm_params={**params, "disable_progress_bar": True},
        sampling_frequency=fs,
    )
    decoder.fit(
        position_time,
        position.reshape(-1, 1),
        spike_times_list,
        features_list,
        is_training=is_training,
    )
    result = decoder.predict(spike_times_list, features_list, time=decode_time)
    bins, probabilities, degenerate = _posterior_to_position_posterior(result)
    valid = ~degenerate
    if not valid.any():
        return {
            "rmse_map": float("nan"),
            "log_density": float("nan"),
            "entropy": float("nan"),
            "degen": float(np.mean(degenerate)) if degenerate.size else float("nan"),
        }
    truth = np.interp(decode_time, position_time, position)
    decoded_map = bins[np.argmax(probabilities, axis=1)]
    rmse = float(np.sqrt(np.mean((decoded_map[valid] - truth[valid]) ** 2)))
    log_density = true_position_log_density(bins, probabilities[valid], truth[valid])
    entropy = _posterior_metrics(bins, probabilities[valid], truth[valid])[
        "posterior_entropy_mean"
    ]
    return {
        "rmse_map": rmse,
        "log_density": log_density,
        "entropy": entropy,
        "degen": float(np.mean(degenerate)),
    }


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("pass the polymer shank npz (runs 0-3)")
    probe, _replicate, position_time, position, shanks = _real_marks_probes(paths)[0]
    n_contacts = next(int(m.shape[1]) for _, m, _ in shanks)
    fs = 1.0 / float(np.median(np.diff(position_time)))

    records = []
    print(f"probe={probe} shanks={len(shanks)} contacts={n_contacts} fs={fs:.0f}")
    print(
        f"{'k':>3} {'best_rmse':>9} {'@cfg':>14} {'logdens':>9} {'entropy':>8} "
        f"{'degen':>6} {'n_fail':>7} {'n_inv':>6}"
    )
    for k in [c for c in CONTACTS if c <= n_contacts]:
        by_cfg = {}
        n_fail = 0
        n_invalid = 0
        for n in GMM_COMPONENTS:
            for reg in GMM_REG_COVAR:
                params = _gmm_params(n, reg)
                tag = f"{n}c/reg{reg:g}"
                try:
                    res = _decode_gmm(shanks, position_time, position, k, params, fs)
                    if _is_finite_decode(res):
                        res["status"] = "OK"
                    else:
                        res["status"] = "INVALID"
                        n_invalid += 1
                except Exception as e:  # noqa: BLE001 - record fit failures AS DATA
                    res = {"status": "FAIL", "error_type": type(e).__name__}
                    n_fail += 1
                by_cfg[tag] = res
                records.append(
                    {
                        "contacts_per_shank": k,
                        "config": tag,
                        "components": n,
                        "reg_covar": reg,
                        **res,
                    }
                )
        ok = {t: r for t, r in by_cfg.items() if r["status"] == "OK"}
        if ok:
            best_tag = min(ok, key=lambda t: ok[t]["rmse_map"])
            b = ok[best_tag]
            print(
                f"{k:>3} {b['rmse_map']:>9.2f} {best_tag:>14} {b['log_density']:>9.3f} "
                f"{b['entropy']:>8.3f} {b['degen']:>6.3f} {n_fail:>7} {n_invalid:>6}"
            )
        else:
            print(
                f"{k:>3} {'ALL-FAIL':>9} {'':>14} {'':>9} {'':>8} {'':>6} "
                f"{n_fail:>7} {n_invalid:>6}"
            )

    out = Path(__file__).parent / "_results_phase1_gmm_cliff.json"
    out.write_text(json.dumps(records, indent=2, default=float))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
