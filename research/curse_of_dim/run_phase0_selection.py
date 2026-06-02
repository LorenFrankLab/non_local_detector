"""Phase-0 validation-selected decode over contacts-per-shank (the honest
replacement for best-over-test).

For each probe and contacts-per-shank, fit the encoder on the first ``train_frac``
of the session, select the transform/bandwidth on a held-out **validation** window
by the bin-width-invariant true-position log-density (a proper score), then report
the winner's full diagnostics on a separate **test** window. Writes a self-describing
JSON so the selection is auditable (every config's validation score + the winner +
the winner's test metrics). See ``docs/research/clusterless_curse_mechanism_plan.md``
(Phase 0).

    uv run python research/curse_of_dim/run_phase0_selection.py \
        research/curse_of_dim/_cache/recording_marks_tetrode_r*.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from phase0_harness import select_and_report
from shank_mark_sweep import (
    SweepCondition,
    _make_real_marks_sim,
    _real_marks_probes,
    _transform_specs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_npz", nargs="+")
    parser.add_argument("--algorithm", default="clusterless_kde_log")
    parser.add_argument("--contacts", type=int, nargs="+", default=None)
    parser.add_argument("--train-frac", type=float, default=0.5)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--decode-stride", type=int, default=10)
    parser.add_argument("--position-std", type=float, default=6.0)
    parser.add_argument("--block-size", type=int, default=10000)
    parser.add_argument(
        "--raw-waveform-stds", type=float, nargs="+", default=(6.0, 12.0, 24.0, 48.0)
    )
    parser.add_argument("--scaled-waveform-stds", type=float, nargs="+", default=(1.0,))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    default_contacts = (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
    records = []
    for probe, replicate, position_time, position, shanks in _real_marks_probes(
        args.recording_npz
    ):
        n_contacts = next(int(m.shape[1]) for _, m, _ in shanks)
        n_shanks = len(shanks)
        fs = 1.0 / float(np.median(np.diff(position_time)))
        contacts = args.contacts or default_contacts
        for k in [c for c in contacts if c <= n_contacts]:
            sim = _make_real_marks_sim(
                position_time, position, shanks, k, args.train_frac
            )
            condition = SweepCondition(
                name=f"{probe}_{n_shanks}x{k}",
                layout_name=probe,
                contacts_per_shank=k,
                n_shanks=n_shanks,
                total_contacts=n_shanks * k,
                simulator="real_marks",
            )
            specs = _transform_specs(
                k,
                include_physics=True,
                bandwidth_sweep=True,
                raw_waveform_stds=tuple(args.raw_waveform_stds),
                scaled_waveform_stds=tuple(args.scaled_waveform_stds),
            )
            report = select_and_report(
                sim,
                condition,
                specs,
                algorithm=args.algorithm,
                train_frac=args.train_frac,
                val_frac=args.val_frac,
                decode_stride=args.decode_stride,
                position_std=args.position_std,
                block_size=args.block_size,
                sampling_frequency=fs,
            )
            records.append(
                {
                    "probe": probe,
                    "replicate": replicate,
                    "contacts_per_shank": k,
                    **report,
                }
            )
            win = report["winner"]
            test = report["test"]
            if win is None:
                print(f"  {probe} k={k:2d}: ALL-FAIL")
            else:
                print(
                    f"  {probe} k={k:2d}: winner={win['transform']:14s} "
                    f"test_rmse_map={test['rmse_map']:6.2f} "
                    f"test_log_density={test['true_position_log_density_mean']:7.3f}"
                )

    probes_seen = {r["probe"] for r in records}
    # Avoid a misleading single-probe filename when several probes are in one run.
    probe_tag = records[0]["probe"] if len(probes_seen) == 1 else "multi"
    if not records:
        probe_tag = "none"
    out = Path(
        args.output or Path(__file__).parent / f"_results_phase0_{probe_tag}.json"
    )
    out.write_text(json.dumps(records, indent=2, default=float))
    print(f"WROTE {out}")


if __name__ == "__main__":
    main()
