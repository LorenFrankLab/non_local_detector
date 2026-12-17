"""Turn one commit's finished runs into a point of the benchmark record.

Usage::

    python benchmarks/record/finish_point.py RECORD RAW --commit SHA

``RAW`` is the directory the queue runner gave ``run_case.py --output`` for
each case of the commit (one subdirectory per case, holding
``plain-r<k>.json`` and ``instrumented-r<k>.json``). The point's file
``rows/<date>_<sha7>.jsonl`` is written from every row found there, with the
point's movement rows after them; then ``LATEST.md`` and
``reports/<run date>_<sha7>.md`` are rewritten and the changes are committed
in ``RECORD``, a clone of the record branch. Nothing is pushed.

Running it again rewrites the same point from the same rows, so a restart
after a failure here, or a later run that added cases to the commit, gives
one consistent file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import movement, report, rules


def run_rows(raw: Path, commit: str, tree: Path | None = None) -> list[rules.Row]:
    """Read the rows the runner wrote for ``commit`` under ``raw``.

    Parameters
    ----------
    raw : Path
        The commit's output directory: ``<case directory>/<kind>-r<k>.json``.
    commit : str
        The commit the rows must belong to.
    tree : Path, optional
        The measured tree; a row that imported the package from elsewhere is
        refused.

    Returns
    -------
    list of dict
        Ordered by case, process kind and repetition.

    Raises
    ------
    ValueError
        If a row belongs to another commit, or imported the package from
        outside ``tree``.
    """
    found = []
    for path in sorted(raw.glob("*/*-r*.json")):
        row = json.loads(path.read_text())
        if not rules.same_commit(str(row.get("commit")), commit):
            msg = f"{path} holds a row of commit {row.get('commit')}, not {commit}"
            raise ValueError(msg)
        package = row.get("package_path")
        if (
            tree is not None
            and package is not None
            and not Path(package).resolve().is_relative_to(tree.resolve())
        ):
            msg = f"{path} imported the package from {package}, not from {tree}"
            raise ValueError(msg)
        found.append(row)
    return sorted(
        found,
        key=lambda r: (r["case"], r.get("process_kind", ""), r.get("repetition", 0)),
    )


def point_file(record: Path, row: rules.Row) -> Path:
    """``rows/<YYYY-MM-DD>_<sha7>.jsonl`` for the point ``row`` belongs to."""
    return record / "rows" / f"{row['commit_date'][:10]}_{row['commit'][:7]}.jsonl"


def _git(record: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(record), *args], check=True, capture_output=True, text=True
    ).stdout


def finish(
    record: Path, raw: Path, commit: str, tree: Path | None = None
) -> Path | None:
    """Write, report and commit one point.

    Parameters
    ----------
    record : Path
        Clone of the record branch.
    raw : Path
        The commit's output directory.
    commit : str
        Full SHA of the measured commit.
    tree : Path, optional
        The measured tree, checked against each row's ``package_path``.

    Returns
    -------
    Path or None
        The point's file; None when ``raw`` holds no rows.
    """
    rows = run_rows(raw, commit, tree)
    if not rows:
        return None
    path = point_file(record, rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    others, reference, acknowledged = report.load_record(record)
    others = [r for r in others if not rules.same_commit(r["commit"], commit)]
    moved = movement.movement_rows(others + rows, reference, acknowledged, commit)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows + moved))
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    report_path = record / "reports" / f"{today}_{commit[:7]}.md"
    report.main([str(record), "--commit", commit, "--report-file", str(report_path)])
    _git(record, "add", "rows", "reports", "LATEST.md")
    if _git(record, "status", "--porcelain", "--", "rows", "reports", "LATEST.md"):
        ref = rows[0].get("ref_name") or rows[0].get("ref_kind")
        _git(record, "commit", "-q", "-m", f"record {commit[:7]} ({ref})")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Finish one point.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 when a point was written; 1 when ``RAW`` holds no rows.
    """
    parser = argparse.ArgumentParser(
        description="Write, report and commit one benchmark-record point."
    )
    parser.add_argument("record", type=Path, help="clone of the record branch")
    parser.add_argument(
        "raw", type=Path, help="the commit's run_case.py output directory"
    )
    parser.add_argument(
        "--commit", required=True, help="full SHA of the measured commit"
    )
    parser.add_argument(
        "--tree",
        type=Path,
        help="the measured tree; rows must import the package from it",
    )
    args = parser.parse_args(argv)
    path = finish(args.record, args.raw, args.commit, args.tree)
    if path is None:
        print(f"no rows under {args.raw}", file=sys.stderr)
        return 1
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
