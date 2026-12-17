"""Start a run of ``main`` when it has moved since the record's last main point.

The record's timer: run weekly on the measuring host, it compares ``main`` on
GitHub with the newest ``main`` point in the record and, when they differ,
starts ``queue_runner.sh`` for that commit in its own tmux session. It
starts nothing while a run of that commit exists, running or finished.

The timer is on while this loop runs::

    tmux new -d -s nld_record_timer 'cd /cumulus/edeno/nld-benchmark-record && while true; do venv/bin/python tools/benchmarks/record/start_if_main_moved.py >> logs/timer.log 2>&1; sleep 7d; done'

and off when that session is not there (``tmux kill-session -t =nld_record_timer``).
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import report, rules


def run_name(commit: str) -> str:
    """Name the runner's status files for a run of ``main`` at ``commit``."""
    return f"main_{commit[:7]}"


def check(
    rows: Sequence[rules.Row],
    remote_main: str,
    status: Path,
    start: Callable[[str], None],
) -> str:
    """Start a run of ``remote_main`` if the record has not recorded it.

    Parameters
    ----------
    rows : sequence of dict
        Every row of the record.
    remote_main : str
        Full SHA of ``main`` on GitHub.
    status : Path
        The runner's status directory, for runs already started.
    start : callable
        Starts the runner for one commit.

    Returns
    -------
    str
        What was decided, for the log.
    """
    main_points = [p for p in rules.build_points(rows) if p.ref_kind == "main"]
    latest = main_points[-1].commit if main_points else None
    if latest is not None and rules.same_commit(latest, remote_main):
        return f"main has not moved since {rules.short(latest)}; nothing started"
    if (status / f"run_{run_name(remote_main)}.sha").exists():
        return f"a run of {rules.short(remote_main)} exists; nothing started"
    start(remote_main)
    return f"main moved to {rules.short(remote_main)}; run started"


def main(argv: Sequence[str] | None = None) -> int:
    """Check ``main`` once and start a run if it has moved.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        Always 0; the decision is printed.
    """
    parser = argparse.ArgumentParser(
        description="Record main when it has moved since the record's last main point."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get("RECORD_ROOT", "/cumulus/edeno/nld-benchmark-record")
        ),
        help="holds tools/, record/ and status/ (default: $RECORD_ROOT or the lab path)",
    )
    args = parser.parse_args(argv)
    tools, record = args.root / "tools", args.root / "record"
    remote = subprocess.run(
        ["git", "-C", str(tools), "ls-remote", "origin", "refs/heads/main"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()[0]
    runner = Path(__file__).resolve().parent / "queue_runner.sh"

    def start(commit: str) -> None:
        command = (
            f"RECORD_ROOT={shlex.quote(str(args.root))} REF_KIND=main REF_NAME=main "
            f"bash {shlex.quote(str(runner))} {commit} {run_name(commit)}"
        )
        subprocess.run(
            ["tmux", "new", "-d", "-s", f"nld_record_{run_name(commit)}", command],
            check=True,
        )

    decision = check(report.load_record(record)[0], remote, args.root / "status", start)
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {decision}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
