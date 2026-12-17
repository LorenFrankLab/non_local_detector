"""Report and ``LATEST.md`` text from the rows of the record.

Both documents are built from the same :class:`record.rules.Comparison`, so a
flag reads the same in each.

Run as a script on a checkout of the record branch, it rewrites
``LATEST.md`` there and, with ``--commit``, writes that point's report::

    python benchmarks/record/report.py RECORD_DIR
    python benchmarks/record/report.py RECORD_DIR --commit SHA --report-file PATH
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from record import rules

MIB = 2**20

# Columns of the current-numbers table: (heading, measurement).
LATEST_COLUMNS = (
    ("fit first (s)", "fit_first_s"),
    ("predict first (s)", "predict_first_s"),
    ("EM first (s)", "em_first_s"),
    ("fit host peak (MiB)", "fit_host_peak_bytes"),
    ("predict host peak (MiB)", "predict_host_peak_bytes"),
    ("EM host peak (MiB)", "em_host_peak_bytes"),
    ("fit device peak (MiB)", "fit_device_peak_bytes"),
    ("predict device peak (MiB)", "predict_device_peak_bytes"),
    ("EM device peak (MiB)", "em_device_peak_bytes"),
    ("held-out log-lik per s", "heldout_log_likelihood_per_s"),
    ("position error (cm)", "position_error_cm"),
    ("position error excluded bins", "position_error_excluded_bins"),
)


def load_record(directory: Path) -> tuple[list[rules.Row], str | None, list[rules.Row]]:
    """Read the record branch layout from a directory.

    Parameters
    ----------
    directory : Path
        A checkout of the record branch (``rows/*.jsonl``, ``reference.json``,
        ``acknowledged.jsonl``).

    Returns
    -------
    rows : list of dict
        Every row of every point.
    reference_commit : str or None
        From ``reference.json``; None when the file is absent.
    acknowledged : list of dict
        Lines of ``acknowledged.jsonl``; empty when the file is absent.
    """
    rows: list[rules.Row] = []
    for path in sorted((directory / "rows").glob("*.jsonl")):
        rows += rules.parse_jsonl(path.read_text(), str(path))
    reference_path = directory / "reference.json"
    reference = (
        json.loads(reference_path.read_text())["commit"]
        if reference_path.exists()
        else None
    )
    ack_path = directory / "acknowledged.jsonl"
    acknowledged = (
        rules.parse_jsonl(ack_path.read_text(), str(ack_path))
        if ack_path.exists()
        else []
    )
    return rows, reference, acknowledged


def format_value(measurement: str, value: float) -> str:
    """Return a measurement's value as printed in the report and ``LATEST.md``.

    Parameters
    ----------
    measurement : str
        Field name; it sets the unit and precision: bytes in whole MiB, bin
        counts whole, movement in scientific notation, the held-out
        log-likelihood to four significant digits, the non-local share to
        three decimals, everything else to two.
    value : float
        The value, in the row's units.

    Returns
    -------
    str
    """
    if measurement.endswith("_bytes"):
        return f"{value / MIB:.0f}"
    if measurement.endswith("_bins"):
        return f"{value:.0f}"
    if measurement.endswith("_max_abs"):
        return f"{value:.2e}"
    if measurement == "heldout_log_likelihood_per_s":
        return f"{value:.4g}"
    if measurement == "nonlocal_probability_share":
        return f"{value:.3f}"
    return f"{value:.2f}"


def _range_text(measurement: str, bounds: tuple[float, float] | None) -> str:
    if bounds is None:
        return ""
    low, high = (format_value(measurement, v) for v in bounds)
    return low if low == high else f"{low} to {high}"


def _unit(measurement: str) -> str:
    return " (MiB)" if measurement.endswith("_bytes") else ""


def _flag_table(flags: Sequence[rules.Flag], point_column: bool = False) -> list[str]:
    """Markdown table of flags; ``point_column`` adds the point each is raised at.

    A flag raised the same way against the previous point and the reference,
    when they are one commit, is one line.
    """
    point = "| point " if point_column else ""
    lines = [
        f"| case {point}| measurement | direction | against | this point | baseline |",
        "| --- " * (6 + point_column) + "|",
    ]
    roles: dict[rules.Flag, list[str]] = {}
    for f in flags:
        roles.setdefault(dataclasses.replace(f, against_role=None), []).append(
            str(f.against_role)
        )
    for f, flag_roles in roles.items():
        if f.against_commit is None:
            against = "this point"
            this = (
                f"invariants_ok false in {f.detail}"
                if f.measurement == rules.INVARIANTS
                else "non-finite value in an ok row"
            )
            baseline = ""
        else:
            against = f"{' and '.join(flag_roles)} {rules.short(f.against_commit)}"
            this = (
                _range_text(f.measurement, f.target_range)
                if f.target_range
                else "not measured (null)"
            )
            baseline = (
                f"floor {format_value(f.measurement, f.floor)}"
                if f.floor is not None
                else _range_text(f.measurement, f.baseline_range)
            )
            if this == baseline and f.target_range and f.baseline_range:
                # The gap between the ranges is smaller than the printed digits.
                gap = max(
                    f.target_range[0] - f.baseline_range[1],
                    f.baseline_range[0] - f.target_range[1],
                )
                unit = MIB if f.measurement.endswith("_bytes") else 1
                this += f" (differs by {gap / unit:.1e})"
        at = f"| {rules.short(f.commit)} " if point_column else ""
        lines.append(
            f"| {f.case} {at}| {f.measurement}{_unit(f.measurement)} | {f.direction} "
            f"| {against} | {this} | {baseline} |"
        )
    return lines


def _ok_plain(
    point: rules.Point | None, case: str, key: tuple[Any, ...]
) -> list[rules.Row]:
    if point is None:
        return []
    return [
        r
        for r in point.rows
        if r.get("kind") == "run"
        and r["case"] == case
        and rules.group_key(r) == key
        and r.get("process_kind") == "plain"
        and r.get("exit_status") == "ok"
    ]


def _target_key(point: rules.Point, case: str) -> tuple[Any, ...] | None:
    rows = [r for r in point.rows if r.get("kind") == "run" and r["case"] == case]
    return rules.group_key(rules.latest_group(rows)[0]) if rows else None


def _beside(
    comparison: rules.Comparison,
    points: Mapping[str, rules.Point],
) -> list[str]:
    """Context numbers printed beside the flags of each flagged case."""
    lines = []
    target = points[comparison.commit]
    seen: set[tuple[str, str | None]] = set()
    for flag in comparison.flags:
        key = (flag.case, flag.against_commit)
        if key in seen:
            continue
        seen.add(key)
        target_key = _target_key(target, flag.case)
        if target_key is None:
            continue
        mine = _ok_plain(target, flag.case, target_key)
        theirs = _ok_plain(points.get(flag.against_commit or ""), flag.case, target_key)
        parts = []
        for measurement in rules.CONTEXT_MEASUREMENTS:
            now = rules.value_range(mine, measurement)
            before = rules.value_range(theirs, measurement)
            if now is None:
                continue
            before_text = format_value(measurement, before[1]) if before else "none"
            parts.append(
                f"{measurement} {before_text} → {format_value(measurement, now[1])}"
            )
        if parts:
            against = (
                f"{flag.against_role} {rules.short(flag.against_commit)}"
                if flag.against_commit
                else "this point"
            )
            lines.append(
                f"- {flag.case} against {against} (medians): " + "; ".join(parts)
            )
    return lines


def _step_rows(
    point: rules.Point | None, case: str, key: tuple[Any, ...]
) -> rules.Row | None:
    if point is None:
        return None
    rows = [
        r
        for r in point.rows
        if r.get("kind") == "run"
        and r["case"] == case
        and rules.group_key(r) == key
        and r.get("process_kind") == "instrumented"
        and r.get("exit_status") == "ok"
        and r.get("steps")
    ]
    return max(rows, key=lambda r: r["run_started"]) if rows else None


def _step_tables(
    comparison: rules.Comparison, points: Mapping[str, rules.Point]
) -> list[str]:
    lines: list[str] = []
    target = points[comparison.commit]
    pairs = sorted(
        {
            (f.case, f.against_commit)
            for f in comparison.flags
            if f.against_commit is not None
        }
    )
    for case, against in pairs:
        key = _target_key(target, case)
        if key is None or against is None:
            continue
        now = _step_rows(target, case, key)
        before = _step_rows(points.get(against), case, key)
        lines += ["", f"## Steps: {case} against {rules.short(against)}", ""]
        if now is None or before is None:
            missing = "this point" if now is None else rules.short(against)
            lines.append(f"No instrumented row at {missing}, so no step table.")
            continue
        now_steps = {s["name"]: s for s in now["steps"]}
        before_steps = {s["name"]: s for s in before["steps"]}
        names = list(now_steps) + [n for n in before_steps if n not in now_steps]
        lines += [
            (
                f"| step | {rules.short(against)} (s) | {rules.short(comparison.commit)} (s) "
                "| change (s) | compile here (s) |"
            ),
            "| --- | --- | --- | --- | --- |",
        ]
        for name in names:
            a, b = before_steps.get(name), now_steps.get(name)
            a_s = f"{a['seconds']:.2f}" if a else "-"
            b_s = f"{b['seconds']:.2f}" if b else "-"
            change = f"{b['seconds'] - a['seconds']:+.2f}" if a and b else "-"
            compiled = f"{b['compile_seconds']:.2f}" if b else "-"
            lines.append(f"| {name} | {a_s} | {b_s} | {change} | {compiled} |")
        untimed = [
            f"at {rules.short(row['commit'])}: {', '.join(map(str, row['steps_combined']))}"
            for row in (before, now)
            if row.get("steps_combined")
        ]
        if untimed:
            lines += [
                "",
                "Steps with no target on the commit, so not timed on their own; "
                "their time is inside the step that encloses them: "
                + "; ".join(untimed)
                + ".",
            ]
    return lines


def _not_compared_lines(comparison: rules.Comparison) -> list[str]:
    lines = []
    for n in comparison.not_compared:
        role = f" ({n.against_role})" if n.against_role else ""
        lines.append(f"- {n.case}{role}: {n.reason}")
    for row in comparison.failed_rows:
        detail = row.get("error") or row.get("exit_status")
        lines.append(
            f"- {row['case']}: run not used, repetition {row.get('repetition')} "
            f"({row.get('process_kind')}) was {row.get('exit_status')}: {detail}"
        )
    lines += [
        f"- {row.get('case')}: a row with commit {row.get('commit')!r} and "
        f"commit date {row.get('commit_date')!r} belongs to no point and was "
        f"not used (repetition {row.get('repetition')}, "
        f"{row.get('exit_status')}: {row.get('error')})"
        for row in comparison.unplaced_rows
    ]
    return lines


def _acknowledged_lines(comparison: rules.Comparison) -> list[str]:
    roles: dict[rules.Acknowledged, list[str]] = {}
    for item in comparison.acknowledged:
        merged = dataclasses.replace(
            item, flag=dataclasses.replace(item.flag, against_role=None)
        )
        roles.setdefault(merged, []).append(str(item.flag.against_role))
    lines = []
    for item, item_roles in roles.items():
        f = item.flag
        against = (
            f"{' and '.join(item_roles)} {rules.short(f.against_commit)}"
            if f.against_commit
            else "invariants"
        )
        lines.append(
            f"- {f.case} {f.measurement} {f.direction} against {against}: "
            f"{item.reason} ({item.date})"
        )
    return lines


def _note_lines(comparison: rules.Comparison) -> list[str]:
    if not comparison.notes:
        return []
    cases_by_reason: dict[str, list[str]] = {}
    for note in comparison.notes:
        cases_by_reason.setdefault(note.reason, []).append(note.case)
    return [
        "",
        "## Notes",
        "",
        *(f"- {', '.join(cases)}: {why}" for why, cases in cases_by_reason.items()),
    ]


def _unmatched_lines(comparison: rules.Comparison) -> list[str]:
    if not comparison.unmatched_acknowledgements:
        return []
    return [
        "",
        "## Acknowledgements that match no recorded point",
        "",
        (
            "These have no effect: an acknowledgement names the recorded point "
            "where the flag first appears."
        ),
        "",
        *(
            f"- {a.get('case')} {a.get('measurement')} at "
            f"{rules.short(str(a.get('commit')))}: {a.get('reason', '')} "
            f"({a.get('date', '')})"
            for a in comparison.unmatched_acknowledgements
        ),
    ]


def _header(comparison: rules.Comparison) -> list[str]:
    previous = (
        rules.short(comparison.previous_commit)
        if comparison.previous_commit
        else "none"
    )
    reference = (
        rules.short(comparison.reference_commit)
        if comparison.reference_commit
        else "none"
    )
    lines = [
        (
            f"Commit {comparison.commit} ({comparison.ref_kind}: {comparison.ref_name}), "
            f"dated {comparison.commit_date}."
        ),
        (
            f"Previous main point: {previous}. Reference: {reference}. "
            f"Cases at this point: {len(comparison.cases)}."
        ),
    ]
    elsewhere = [
        f"{case} ({rules.short(commit)})"
        for case, commit in comparison.previous_by_case.items()
        if commit is not None and commit != comparison.previous_commit
    ]
    if elsewhere:
        lines.append(
            "Compared with an earlier main point, the latest with an ok run of them: "
            + ", ".join(elsewhere)
            + "."
        )
    return lines


def render_report(comparison: rules.Comparison, rows: Iterable[rules.Row]) -> str:
    """Return the report of one run as Markdown.

    Parameters
    ----------
    comparison : Comparison
        From :func:`record.rules.compare_point`.
    rows : iterable of dict
        The rows the comparison was made from; used for step tables and the
        numbers printed beside a flag.

    Returns
    -------
    str
        Open flags, what could not be compared, notes (a changed recording),
        a step table per flagged case, then acknowledged flags.
    """
    points = {p.commit: p for p in rules.build_points(rows)}
    lines = [f"# Benchmark report: {rules.short(comparison.commit)}", ""]
    lines += _header(comparison)
    lines += ["", "## Open flags", ""]
    if comparison.flags:
        lines += _flag_table(comparison.flags)
        beside = _beside(comparison, points)
        if beside:
            lines += ["", "Beside the flags (never flags themselves):", *beside]
    else:
        lines.append("No open flags.")
    lines += ["", "## Not compared", ""]
    not_compared = _not_compared_lines(comparison)
    lines += not_compared or ["Everything present was compared."]
    lines += _note_lines(comparison)
    lines += _step_tables(comparison, points)
    acknowledged = _acknowledged_lines(comparison)
    if acknowledged:
        lines += ["", "## Acknowledged", "", *acknowledged]
    lines += _unmatched_lines(comparison)
    return "\n".join(lines) + "\n"


def _cell(measurement: str, rows: list[rules.Row]) -> str:
    summary = rules.value_range(rows, measurement)
    if summary is None:
        return "-"
    low, median, high = (format_value(measurement, v) for v in summary)
    return median if low == high else f"{median} [{low} to {high}]"


def _latest_by_case(points: Sequence[rules.Point]) -> dict[str, rules.Point]:
    """Map each case to the latest ``main`` point that holds it."""
    latest: dict[str, rules.Point] = {}
    for point in points:
        if point.ref_kind != "main":
            continue
        for row in point.rows:
            if row.get("kind") == "run":
                latest[row["case"]] = point
    return latest


def render_latest(
    rows: Iterable[rules.Row],
    reference_commit: str | None,
    acknowledged: Sequence[Mapping[str, Any]],
) -> str:
    """Return ``LATEST.md``: open flags, then current numbers per case group.

    Parameters
    ----------
    rows : iterable of dict
        Every row of the record.
    reference_commit : str or None
        From ``reference.json``.
    acknowledged : sequence of dict
        Lines of ``acknowledged.jsonl``.

    Returns
    -------
    str
        Markdown headed by the newest ``main`` point. Each case's flags,
        notes and numbers come from the latest ``main`` point with a row of
        the case, ok or not (a case that failed there shows as failing), so a
        point holding only some cases (a follow-up run) does not hide the
        others; each line names its point. Branch points are ignored.
    """
    rows = list(rows)
    points = rules.build_points(rows)
    main_points = [p for p in points if p.ref_kind == "main"]
    if not main_points:
        return "# Benchmark record: latest\n\nNo main point has been recorded yet.\n"
    newest = main_points[-1]
    latest = _latest_by_case(main_points)
    cases_at: dict[str, set[str]] = {newest.commit: set()}
    for case, point in latest.items():
        cases_at.setdefault(point.commit, set()).add(case)
    comparisons = {
        commit: rules.compare_point(rows, commit, reference_commit, acknowledged)
        for commit in cases_at
    }
    header = comparisons[newest.commit]
    merged = rules.Comparison(
        commit=header.commit,
        commit_date=header.commit_date,
        ref_kind=header.ref_kind,
        ref_name=header.ref_name,
        previous_commit=header.previous_commit,
        reference_commit=header.reference_commit,
        cases=sorted(latest),
        unplaced_rows=header.unplaced_rows,
        acknowledgements_in_effect=header.acknowledgements_in_effect,
        unmatched_acknowledgements=header.unmatched_acknowledgements,
    )
    for commit, comparison in comparisons.items():
        mine = cases_at[commit]
        merged.flags += [f for f in comparison.flags if f.case in mine]
        merged.not_compared += [
            n
            for n in comparison.not_compared
            if n.case in mine or (n.case == "*" and commit == newest.commit)
        ]
        merged.failed_rows += [r for r in comparison.failed_rows if r["case"] in mine]
        merged.notes += [n for n in comparison.notes if n.case in mine]
    from_earlier = len(latest) - len(cases_at[newest.commit])
    lines = ["# Benchmark record: latest", "", *_header(header)]
    if from_earlier:
        lines.append(
            f"{from_earlier} case(s) are not at this point; their flags and numbers "
            "come from the latest main point that holds them."
        )
    lines += ["", "## Open flags", ""]
    lines += (
        _flag_table(merged.flags, point_column=True)
        if merged.flags
        else ["No open flags."]
    )
    lines += ["", "## Not compared", ""]
    lines += _not_compared_lines(merged) or ["Everything present was compared."]
    lines += _note_lines(merged)
    in_effect = [
        f"- {a['case']} {a['measurement']} at {rules.short(a['commit'])}: "
        f"{a.get('reason', '')} ({a.get('date', '')})"
        for a in merged.acknowledgements_in_effect
    ]
    if in_effect:
        lines += ["", "## Acknowledged", "", *in_effect]
    lines += _unmatched_lines(merged)
    groups: dict[str, list[str]] = {}
    for case in merged.cases:
        groups.setdefault(case.split("/", 1)[0] if "/" in case else "other", []).append(
            case
        )
    headings = " | ".join(h for h, _ in LATEST_COLUMNS)
    for group in sorted(groups):
        lines += [
            "",
            f"## {group}",
            "",
            (
                "Median [range] over the ok plain repetitions of the case's "
                "latest main point."
            ),
            "",
            f"| case | point | {headings} |",
            "| --- | --- |" + " --- |" * len(LATEST_COLUMNS),
        ]
        for case in groups[group]:
            point = latest[case]
            case_rows = [
                r for r in point.rows if r.get("kind") == "run" and r["case"] == case
            ]
            key = rules.group_key(rules.latest_group(case_rows)[0])
            ok = _ok_plain(point, case, key)
            cells = " | ".join(_cell(m, ok) for _, m in LATEST_COLUMNS)
            lines.append(f"| {case} | {rules.short(point.commit)} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Rewrite ``LATEST.md`` of a record checkout; write or print one report.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success; 1 when ``--commit`` names no recorded point
        (``LATEST.md`` is rewritten first either way).
    """
    parser = argparse.ArgumentParser(
        description="Rewrite LATEST.md of a benchmark-record checkout and "
        "write one point's report."
    )
    parser.add_argument(
        "record", type=Path, help="checkout of the record branch (rows/, ...)"
    )
    parser.add_argument("--commit", help="a recorded point to report on")
    parser.add_argument(
        "--report-file",
        type=Path,
        help="where to write the report (default: print it); needs --commit",
    )
    args = parser.parse_args(argv)
    if args.report_file is not None and args.commit is None:
        parser.error("--report-file needs --commit")
    rows, reference, acknowledged = load_record(args.record)
    (args.record / "LATEST.md").write_text(render_latest(rows, reference, acknowledged))
    if args.commit is not None:
        try:
            comparison = rules.compare_point(rows, args.commit, reference, acknowledged)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        text = render_report(comparison, rows)
        if args.report_file is None:
            print(text, end="")
        else:
            args.report_file.parent.mkdir(parents=True, exist_ok=True)
            args.report_file.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
