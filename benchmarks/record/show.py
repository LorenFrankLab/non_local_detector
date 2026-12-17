"""Read the benchmark record from the fetched record branch, without a checkout.

``show.py`` prints ``LATEST.md``: the current numbers, open flags and
acknowledged flags. With ``--case`` and ``--measurement`` it prints that
number's history across points instead.

The branch is read through git (``git show``), so this works from any branch
or worktree of a repository where ``git fetch origin benchmark-record`` has
been run. If the branch is missing, the exit status is non-zero and the fetch
command is printed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from record import report, rules

DEFAULT_REF = "origin/benchmark-record"
# The numbers a history can show.
HISTORY_MEASUREMENTS = (
    rules.RANGE_MEASUREMENTS + rules.CONTEXT_MEASUREMENTS + rules.MOVEMENT
)
FETCH_HINT = (
    "The record branch is not available here. Fetch it with:\n"
    "    git fetch origin benchmark-record"
)


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _show_file(repo: Path, ref: str, path: str) -> str | None:
    result = _git(repo, "show", f"{ref}:{path}")
    return result.stdout if result.returncode == 0 else None


def _read_rows(repo: Path, ref: str) -> list[rules.Row]:
    listing = _git(repo, "ls-tree", "-r", "--name-only", ref, "rows/")
    rows: list[rules.Row] = []
    for path in sorted(listing.stdout.splitlines()):
        if path.endswith(".jsonl"):
            rows += rules.parse_jsonl(
                _show_file(repo, ref, path) or "", f"{ref}:{path}"
            )
    return rows


def history_lines(rows: Sequence[rules.Row], case: str, measurement: str) -> list[str]:
    """Return a Markdown table of one measurement across points.

    Parameters
    ----------
    rows : sequence of dict
        Every row of the record.
    case : str
        Case name.
    measurement : str
        One of ``HISTORY_MEASUREMENTS``: a range or context measurement
        (``fit_first_s``, ...) or a movement measurement
        (``state_probability_max_abs``, ``posterior_max_abs``).

    Returns
    -------
    list of str
        Table lines, oldest point first; empty when the record holds no value.
        Run rows are grouped by comparability key, so a change of environment
        or of the case's definition shows as columns changing, not as one
        number moving; ``n`` counts the
        values, not the rows.
    """
    lines: list[str] = []
    if measurement in rules.MOVEMENT:
        lines += [
            "| commit | date | ref | against | value | floor |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        floor_field = f"floor_{measurement}"
        for point in rules.build_points(rows):
            for row in point.rows:
                if (
                    row.get("kind") == "movement"
                    and row["case"] == case
                    and measurement in row
                ):
                    lines.append(
                        f"| {rules.short(point.commit)} | {point.commit_date[:10]} "
                        f"| {point.ref_kind} | {row['against_role']} "
                        f"{rules.short(row['against_commit'])} "
                        f"| {report.format_value(measurement, row[measurement])} "
                        f"| {report.format_value(measurement, row[floor_field])} |"
                    )
        return lines if len(lines) > 2 else []
    lines += [
        "| commit | date | ref | case key | host | device | jax | x64 | n | median | range |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for point in rules.build_points(rows):
        runs = [
            r
            for r in point.rows
            if r.get("kind") == "run"
            and r["case"] == case
            and r.get("process_kind") == "plain"
            and r.get("exit_status") == "ok"
        ]
        groups: dict[tuple[object, ...], list[rules.Row]] = {}
        for row in runs:
            groups.setdefault(rules.group_key(row), []).append(row)
        for group in groups.values():
            values = rules.values_of(group, measurement)
            summary = rules.value_range(group, measurement)
            if summary is None:
                continue
            low, median, high = (report.format_value(measurement, v) for v in summary)
            first = group[0]
            lines.append(
                f"| {rules.short(point.commit)} | {point.commit_date[:10]} "
                f"| {point.ref_kind} | {first['case_key']} | {first['host']} "
                f"| {first['device_kind']} "
                f"| {first['jax']} | {first['x64']} | {len(values)} "
                f"| {median} | {low} to {high} |"
            )
    return lines if len(lines) > 2 else []


def main(argv: Sequence[str] | None = None) -> int:
    """Run the read command; return the exit status.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success; 1 when the branch is missing or has no such number.
    """
    parser = argparse.ArgumentParser(
        description="Print the benchmark record's summary, or one number's history."
    )
    parser.add_argument("--case", help="case name, for a history (needs --measurement)")
    parser.add_argument(
        "--measurement", help="measurement name, for a history (needs --case)"
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_REF,
        help=f"record branch to read (default {DEFAULT_REF})",
    )
    parser.add_argument(
        "--repo", type=Path, default=Path(), help="repository to read (default: here)"
    )
    args = parser.parse_args(argv)
    if (args.case is None) != (args.measurement is None):
        parser.error("--case and --measurement go together")
    if args.measurement is not None and args.measurement not in HISTORY_MEASUREMENTS:
        parser.error(
            f"no measurement {args.measurement!r}; choose one of: "
            + ", ".join(HISTORY_MEASUREMENTS)
        )

    exists = _git(
        args.repo, "rev-parse", "--verify", "--quiet", f"{args.ref}^{{commit}}"
    )
    if exists.returncode != 0:
        print(FETCH_HINT, file=sys.stderr)
        return 1

    if args.case is None:
        text = _show_file(args.repo, args.ref, "LATEST.md")
        if text is None:
            print(f"{args.ref} has no LATEST.md yet.", file=sys.stderr)
            return 1
        print(text, end="")
        return 0

    rows = _read_rows(args.repo, args.ref)
    cases = sorted({r["case"] for r in rows})
    if args.case not in cases:
        print(
            f"No rows for case {args.case!r}. Cases in the record:\n  "
            + "\n  ".join(cases),
            file=sys.stderr,
        )
        return 1
    lines = history_lines(rows, args.case, args.measurement)
    if not lines:
        print(
            f"No {args.measurement} values recorded for {args.case}.", file=sys.stderr
        )
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
