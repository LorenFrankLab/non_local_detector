"""Phase 1: decompose the raw-KDE contact cliff (mechanism plan, Phase 1).

The oracle baseline (Phase 0) proved the position information is fully present in
the detected spikes — the cliff is in the high-dimensional mark representation. This
sweeps RAW marks over contacts-per-shank x a WIDE bandwidth grid on the polymer
probe and records the Phase-0 leading indicators, to attribute the ~10-contact cliff
across four axes:

  * BANDWIDTH   — best RMSE over the bandwidth grid at each k. If no bandwidth
                  crosses the cliff, it is not a tuning failure.
  * SPARSITY    — mark-space nearest-neighbor distance and KDE effective sample size
                  vs dimension. If test marks become isolated (NN grows, ESS -> ~1)
                  exactly at the cliff, it is the high-D sparsity signature.
  * UNDERFLOW   — degenerate-bin fraction. ~0 at the cliff means the collapse is not
                  numerical (no all-zero posteriors) ...
  * STATISTICAL — ... and a near-maximal posterior entropy means the likelihood went
                  flat across position (posterior -> spatial prior), i.e. the marks
                  stopped being informative, not that the math broke.

(Sample-size is addressed separately: the prior recording sweep found the cliff sits
at ~10 c regardless of session length, 120 s vs 900 s — structural, not sample-size.)

    uv run python research/curse_of_dim/run_phase1_cliff.py \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r*.npz
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from shank_mark_sweep import (
    SweepCondition,
    TransformSpec,
    _make_real_marks_sim,
    _real_marks_probes,
    decode_and_score_shank_marks,
)

CONTACTS = (6, 8, 10, 12, 16, 32)
RAW_BANDWIDTHS = (6.0, 12.0, 24.0, 48.0, 96.0, 192.0)  # deliberately wide
TRAIN_FRAC = 0.6
DECODE_STRIDE = 10


def _is_valid_result(result) -> bool:
    """A row must have finite operating metrics before it can win a sweep."""
    return all(
        value is not None and np.isfinite(float(value))
        for value in (
            result.rmse_map,
            result.true_position_log_density_mean,
            result.posterior_entropy_mean,
        )
    )


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("pass the polymer shank npz (runs 0-3)")
    probe, _replicate, position_time, position, shanks = _real_marks_probes(paths)[0]
    n_shanks = len(shanks)
    n_contacts = next(int(m.shape[1]) for _, m, _ in shanks)
    fs = 1.0 / float(np.median(np.diff(position_time)))

    records = []
    by_k = {}
    print(f"probe={probe} shanks={n_shanks} contacts={n_contacts} fs={fs:.0f}")
    for k in [c for c in CONTACTS if c <= n_contacts]:
        sim = _make_real_marks_sim(position_time, position, shanks, k, TRAIN_FRAC)
        condition = SweepCondition(
            name=f"{probe}_{n_shanks}x{k}",
            layout_name=probe,
            contacts_per_shank=k,
            n_shanks=n_shanks,
            total_contacts=n_shanks * k,
            simulator="real_marks",
        )
        by_bw = {}
        for bw in RAW_BANDWIDTHS:
            spec = TransformSpec(f"raw_bw{bw:g}", "raw", waveform_std=bw)
            result = decode_and_score_shank_marks(
                sim,
                condition,
                spec,
                algorithm="clusterless_kde_log",
                train_frac=TRAIN_FRAC,
                decode_stride=DECODE_STRIDE,
                position_std=6.0,
                block_size=10000,
                sampling_frequency=fs,
                diagnostic_seed=0,
                seed=None,
            )
            by_bw[bw] = result
            status = "OK" if _is_valid_result(result) else "INVALID"
            records.append(
                {
                    "contacts_per_shank": k,
                    "waveform_std": bw,
                    "status": status,
                    "rmse_map": result.rmse_map,
                    "true_position_log_density_mean": result.true_position_log_density_mean,
                    "mark_nn_median": result.mark_nn_median,
                    "mark_nn_p90": result.mark_nn_p90,
                    "mark_kde_ess_median": result.mark_kde_ess_median,
                    "posterior_entropy_mean": result.posterior_entropy_mean,
                    "degenerate_bin_frac": result.degenerate_bin_frac,
                }
            )
        by_k[k] = by_bw

    # BANDWIDTH axis: the full RMSE(k, bandwidth) matrix. If every bandwidth column
    # collapses at and beyond the cliff, the cliff is not a tuning failure.
    print("\nBANDWIDTH axis -- RMSE(cm) by contacts x waveform_std:")
    print("  k  " + "".join(f"bw{b:<7.0f}" for b in RAW_BANDWIDTHS))
    for k, by_bw in by_k.items():

        def _rmse_cell(result):
            if not _is_valid_result(result):
                return f"{'INVALID':<9s}"
            return f"{result.rmse_map:<9.1f}"

        print(f"{k:>3}  " + "".join(_rmse_cell(by_bw[b]) for b in RAW_BANDWIDTHS))

    # Other axes, reported at each k's OWN best bandwidth (the operating point) --
    # reporting at a fixed wide bandwidth would mask the collapse.
    print("\nDIAGNOSTICS at each k's best bandwidth (operating point):")
    print(
        f"{'k':>3} {'bw':>4} {'rmse':>7} {'nn_med':>7} {'nn_p90':>7} {'ess':>7} "
        f"{'entropy':>8} {'logdens':>9} {'degen':>6}"
    )
    for k, by_bw in by_k.items():
        valid_bandwidths = [
            b for b, result in by_bw.items() if _is_valid_result(result)
        ]
        if not valid_bandwidths:
            print(f"{k:>3} {'--':>4} {'ALL-INVALID':>7}")
            continue
        bw = min(valid_bandwidths, key=lambda b: by_bw[b].rmse_map)
        r = by_bw[bw]
        print(
            f"{k:>3} {bw:>4.0f} {r.rmse_map:>7.2f} {r.mark_nn_median:>7.3f} "
            f"{r.mark_nn_p90:>7.3f} {r.mark_kde_ess_median:>7.1f} "
            f"{r.posterior_entropy_mean:>8.3f} "
            f"{r.true_position_log_density_mean:>9.3f} {r.degenerate_bin_frac:>6.3f}"
        )

    out = Path(__file__).parent / "_results_phase1_cliff.json"
    out.write_text(json.dumps(records, indent=2, default=float))
    print(f"\nWROTE {out}")


if __name__ == "__main__":
    main()
