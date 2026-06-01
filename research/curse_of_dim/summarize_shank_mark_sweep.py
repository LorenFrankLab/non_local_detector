"""Summarize shank-mark sweep JSON results.

The sweep emits one row per condition, transform, and bandwidth.  This script
selects the best bandwidth per transform family and prints compact tables for
quick calibration while keeping the raw JSON as the source of truth.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_INPUT = Path(__file__).parent / "_results_shank_mark_sweep.json"

# A row whose decode degenerated on more than this fraction of bins scored its
# RMSE on only an easy subset; such rows must not win "best-over-bandwidth" over
# a row that decoded (nearly) all bins, and are flagged when they are the best
# available.
DEGENERATE_FRAC_THRESHOLD = 0.05

NUMERIC_SUMMARY_FIELDS = (
    "n_spikes",
    "n_train_spikes",
    "fit_seconds",
    "predict_seconds",
    "rmse_mean",
    "rmse_map",
    "median_abs_err_mean",
    "median_abs_err_map",
    "p90_abs_err_map",
    "posterior_entropy_mean",
    "hpd95_coverage",
    "hpd_mass_at_true_median",
    "true_position_log_posterior_mean",
    "mark_nn_median",
    "mark_nn_p90",
    "mark_kde_ess_median",
    "degenerate_bin_frac",
)


def _load_results(path: Path) -> list[dict[str, Any]]:
    """Load ALL result rows (including FAIL/SKIPPED), so the caller can account
    for a punctured bandwidth grid instead of silently dropping failures."""
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise ValueError(f"Expected a list of records in {path}")
    return data


def _transform_family(row: dict[str, Any]) -> str:
    method = row.get("transform_method") or row.get("transform", "")
    n_components = row.get("n_components")
    if method == "pca" and n_components is not None:
        return f"pca{n_components}"
    if str(row.get("transform", "")).startswith("pca") and method in {"", "pca"}:
        return str(row["transform"]).split("_bw", maxsplit=1)[0]
    return str(method or row.get("transform", "unknown")).split("_bw", maxsplit=1)[0]


def _waveform_std(row: dict[str, Any]) -> float:
    value = row.get("waveform_std")
    if value is not None:
        return float(value)
    family = _transform_family(row)
    return 24.0 if family == "raw" else 1.0


def _run_config_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """Run-configuration knobs that make two rows NOT comparable.

    Best-over-bandwidth and failure accounting must group within a single run
    configuration; otherwise an easy config (e.g. clean templates, no noise) can
    silently win the "best" slot over a hard one for the same condition/family.
    """
    return (
        str(row.get("template_source", "npz")),
        str(row.get("place_soma_coupling", "ordered")),
        row.get("max_visible_contacts"),
        float(row.get("common_mode_noise_std", 0.0)),
        float(row.get("amplitude_nuisance_log_std", 0.0)),
        float(row.get("template_jitter_std", 0.0)),
        float(row.get("unit_overlap", 0.0)),
        float(row.get("hash_rate", 0.0)),
        float(row.get("hash_amplitude", 40.0)),
    )


def _finite_values(group: list[dict[str, Any]], field: str) -> list[float]:
    values = []
    for row in group:
        value = row.get(field)
        if value is None:
            continue
        value = float(value)
        if np.isfinite(value):
            values.append(value)
    return values


def _aggregate_replicates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (
                str(row["condition"]),
                _transform_family(row),
                _waveform_std(row),
                row.get("n_components"),
                str(row.get("transform_method")),
                int(row.get("contacts_per_shank", 0)),
                int(row.get("n_shanks", 0)),
                int(row.get("total_contacts", 0)),
                tuple(row.get("feature_dims") or []),
                # Run-configuration knobs: never average across different template
                # source / coupling / sparsity / noise as "replicates".
                *_run_config_key(row),
            )
        ].append(row)

    aggregated = []
    for group in grouped.values():
        summary = dict(group[0])
        seeds = sorted(
            seed for seed in {row.get("seed") for row in group} if seed is not None
        )
        summary["seed"] = seeds[0] if len(seeds) == 1 else None
        summary["seeds"] = seeds
        summary["n_seed_replicates"] = len(seeds) if seeds else len(group)
        summary["transform_family"] = _transform_family(summary)
        summary["waveform_std"] = _waveform_std(summary)
        for field in NUMERIC_SUMMARY_FIELDS:
            values = _finite_values(group, field)
            if not values:
                summary[field] = None
                summary[f"{field}_std"] = None
                continue
            summary[field] = float(np.mean(values))
            summary[f"{field}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else None
            )
        aggregated.append(summary)
    return aggregated


def _best_by_condition_family(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = _aggregate_replicates(rows)
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[
            (str(row["condition"]), _transform_family(row), _run_config_key(row))
        ].append(row)
    best_rows = []
    for group in grouped.values():
        best = min(
            group,
            key=lambda row: (
                # Deprioritize rows that only decoded an easy subset: a low RMSE
                # over few valid bins must not beat a full decode.
                1
                if (row.get("degenerate_bin_frac") or 0.0) > DEGENERATE_FRAC_THRESHOLD
                else 0,
                float("inf") if row.get("rmse_map") is None else row["rmse_map"],
                float("inf")
                if row.get("median_abs_err_map") is None
                else row["median_abs_err_map"],
            ),
        )
        if best.get("rmse_map") is None:
            # Every bandwidth in this family produced a non-finite RMSE: the
            # "winner" is an arbitrary all-inf-keyed row. Flag it, don't pretend.
            best = {**best, "status": "DEGENERATE"}
        elif (best.get("degenerate_bin_frac") or 0.0) > DEGENERATE_FRAC_THRESHOLD:
            # Best available still degenerated on a large fraction of bins: its
            # RMSE is over a subset only. Flag so the table does not read clean.
            best = {**best, "degenerate_subset": True}
        best_rows.append(best)
    return sorted(
        best_rows,
        key=lambda row: (
            str(row.get("layout")),
            int(row.get("n_shanks", 0)),
            int(row.get("contacts_per_shank", 0)),
            _transform_family(row),
        ),
    )


CONFIG_LABEL_WIDTH = 28


def _config_label(row: dict[str, Any]) -> str:
    """Compact run-config tag so duplicate condition/family rows are unambiguous.

    The realism KNOBS come first (they distinguish clean vs realistic runs of the
    same condition) and the template-source filename comes last, so the leading,
    most-discriminating part survives the table's column truncation.
    """
    parts = []
    if str(row.get("place_soma_coupling", "ordered")) != "ordered":
        parts.append("shuf")
    if row.get("max_visible_contacts") is not None:
        parts.append(f"vis{int(row['max_visible_contacts'])}")
    if float(row.get("common_mode_noise_std", 0.0)):
        parts.append(f"cm{float(row['common_mode_noise_std']):g}")
    if float(row.get("amplitude_nuisance_log_std", 0.0)):
        parts.append(f"amp{float(row['amplitude_nuisance_log_std']):g}")
    if float(row.get("template_jitter_std", 0.0)):
        parts.append(f"jit{float(row['template_jitter_std']):g}")
    if float(row.get("unit_overlap", 0.0)):
        parts.append(f"ov{float(row['unit_overlap']):g}")
    if float(row.get("hash_rate", 0.0)):
        # Include the hash amplitude when hash is on (rate alone is ambiguous).
        parts.append(
            f"hash{float(row['hash_rate']):g}@{float(row.get('hash_amplitude', 40.0)):g}"
        )
    # Strip the redundant "npz:" prefix; keep the filename so the source is known.
    source = str(row.get("template_source", "npz")).removeprefix("npz:")
    parts.append(source)
    return "|".join(parts)


def _format_float(value: Any, width: int = 8, digits: int = 2) -> str:
    if value is None:
        return " " * (width - 2) + "NA"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value).rjust(width)
    if not np.isfinite(value):
        return " " * (width - 2) + "NA"
    return f"{value:{width}.{digits}f}"


def _print_best_table(best_rows: list[dict[str, Any]]) -> None:
    print("\nBest Bandwidth Per Condition And Transform")
    print(
        f"condition              family     {'config':{CONFIG_LABEL_WIDTH}s} bw"
        "        n  cps shanks rmse_map  rmse_sd   med_abs   p90_abs       ess"
        "  pred_s     degen"
    )
    print("-" * (138 + CONFIG_LABEL_WIDTH - 15))
    for row in best_rows:
        print(
            f"{str(row['condition'])[:22]:22s} "
            f"{_transform_family(row)[:10]:10s} "
            f"{_config_label(row)[:CONFIG_LABEL_WIDTH]:{CONFIG_LABEL_WIDTH}s} "
            f"{_format_float(_waveform_std(row), width=7, digits=2)} "
            f"{int(row.get('n_seed_replicates', 1)):4d} "
            f"{int(row.get('contacts_per_shank', 0)):4d} "
            f"{int(row.get('n_shanks', 0)):6d} "
            f"{_format_float(row.get('rmse_map'))} "
            f"{_format_float(row.get('rmse_map_std'))} "
            f"{_format_float(row.get('median_abs_err_map'))} "
            f"{_format_float(row.get('p90_abs_err_map'))} "
            f"{_format_float(row.get('mark_kde_ess_median'))} "
            f"{_format_float(row.get('predict_seconds'), width=7, digits=2)} "
            f"{_format_float(row.get('degenerate_bin_frac'), width=9, digits=3)}"
            f"{'  *DEGENERATE*' if row.get('status') == 'DEGENERATE' else ''}"
            f"{'  *DEGEN-SUBSET*' if row.get('degenerate_subset') else ''}"
            f"{'  *PARTIAL(' + str(row.get('n_failed_bandwidths', 0)) + ' failed σ)*' if row.get('partial') else ''}"
        )


def _print_contact_trends(best_rows: list[dict[str, Any]]) -> None:
    # Group by run-config too, so a contacts trend never compares endpoints from
    # different configurations (e.g. a clean low-D vs a realistic high-D).
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in best_rows:
        grouped[
            (
                str(row.get("layout")),
                str(row.get("simulator")),
                int(row.get("n_shanks", 0)),
                _transform_family(row),
                _run_config_key(row),
            )
        ].append(row)

    print("\nContact-Dimensionality Trends")
    print(
        f"layout                         family     {'config':{CONFIG_LABEL_WIDTH}s}"
        " shanks cps_range      delta_rmse"
    )
    print("-" * (96 + CONFIG_LABEL_WIDTH - 15))
    for key, group in sorted(grouped.items(), key=lambda kv: str(kv[0])):
        layout, _simulator, n_shanks, family, _config = key
        if len(group) < 2:
            continue
        group = sorted(group, key=lambda row: int(row.get("contacts_per_shank", 0)))
        first, last = group[0], group[-1]
        first_rmse = first.get("rmse_map")
        last_rmse = last.get("rmse_map")
        if first_rmse is None or last_rmse is None:
            continue
        # If either endpoint's σ grid was punctured or its decode degenerated on a
        # subset, the delta compares best-over-DIFFERENT subsets -> flag it.
        punctured = any(
            r.get("partial")
            or r.get("status") == "DEGENERATE"
            or r.get("degenerate_subset")
            for r in (first, last)
        )
        flag = "  *PARTIAL-GRID*" if punctured else ""
        print(
            f"{layout[:30]:30s} {family[:10]:10s} "
            f"{_config_label(first)[:CONFIG_LABEL_WIDTH]:{CONFIG_LABEL_WIDTH}s} "
            f"{n_shanks:6d} "
            f"{int(first['contacts_per_shank']):3d}->{int(last['contacts_per_shank']):3d} "
            f"{float(last_rmse) - float(first_rmse):15.2f}{flag}"
        )


def _write_summary_json(best_rows: list[dict[str, Any]], output: Path) -> None:
    summary_rows = []
    for row in best_rows:
        summary = dict(row)
        summary["transform_family"] = _transform_family(row)
        summary["waveform_std"] = _waveform_std(row)
        summary_rows.append(summary)
    output.write_text(json.dumps(summary_rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    all_rows = _load_results(args.input)
    ok_rows = [row for row in all_rows if row.get("status") == "OK"]

    # Account for the punctured grid: count non-OK rows per (condition, family,
    # run-config) so a "best-over-bandwidth" taken over a subset is flagged, not
    # hidden, and is not blamed on a different run configuration.
    fail_counts: dict[tuple[Any, ...], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    for row in all_rows:
        status = str(row.get("status"))
        if status != "OK":
            key = (str(row["condition"]), _transform_family(row), _run_config_key(row))
            fail_counts[key][status] += 1

    best_rows = _best_by_condition_family(ok_rows)
    for row in best_rows:
        key = (str(row["condition"]), _transform_family(row), _run_config_key(row))
        fc = fail_counts.get(key, {})
        row["n_failed_bandwidths"] = int(sum(fc.values()))
        if fc:
            row["partial"] = True

    total_fail = sum(int(sum(fc.values())) for fc in fail_counts.values())
    if total_fail:
        print(
            f"\nWARNING: {total_fail} non-OK result row(s) excluded from the "
            "best-over-bandwidth selection (the σ grid is punctured for these "
            "condition/transform/config families; their 'best' is over a SUBSET):"
        )
        for (cond, fam, cfg), fc in sorted(
            fail_counts.items(), key=lambda kv: str(kv[0])
        ):
            print(f"  {cond} / {fam} / {cfg}: {dict(fc)}")

    _print_best_table(best_rows)
    _print_contact_trends(best_rows)
    if args.output_json is not None:
        _write_summary_json(best_rows, args.output_json)
        print(f"\nWROTE {args.output_json}")


if __name__ == "__main__":
    main()
