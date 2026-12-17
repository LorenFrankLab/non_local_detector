"""Find the merge that moved one case between two recorded points.

Bisects the first-parent commits of ``main`` between an earlier point and a
later one, recording only the case at each midpoint (``queue_runner.sh`` with
``CASES`` set), until two adjacent commits differ. A midpoint is placed on
the later side when the record's own rules, with the earlier point as the
reference, flag the measurement there. The rows each midpoint adds are
ordinary rows of that case.

Run it on the measuring host, in tmux; each midpoint is a full run of one
case::

    tmux new -d -s nld_record_follow_up 'cd /cumulus/edeno/nld-benchmark-record && venv/bin/python tools/benchmarks/record/follow_up.py --case spine/clusterless_kde --measurement fit_first_s --between <earlier sha> <later sha>'
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import movement, report, rules

MEASUREMENTS = rules.RANGE_MEASUREMENTS + rules.MOVEMENT


def merges_between(tools: Path, before: str, after: str) -> list[str]:
    """List the first-parent commits after ``before`` up to ``after``, oldest first.

    Parameters
    ----------
    tools : Path
        A clone of the repository that holds both commits.
    before, after : str
        The two points.

    Returns
    -------
    list of str
        Full SHAs; the last is ``after``.
    """
    out = subprocess.run(
        [
            "git",
            "-C",
            str(tools),
            "rev-list",
            "--first-parent",
            "--reverse",
            f"{before}..{after}",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.split()


def _holds(rows: Sequence[rules.Row], commit: str, case: str) -> bool:
    return any(
        r.get("kind") == "run"
        and r["case"] == case
        and rules.same_commit(r["commit"], commit)
        for r in rows
    )


def run_name(status: Path, case: str, commit: str) -> str:
    """Name a run of ``case`` at ``commit`` that the runner will accept.

    Parameters
    ----------
    status : Path
        The runner's status directory.
    case : str
        Case name.
    commit : str
        The midpoint.

    Returns
    -------
    str
        The first name not finished yet: an interrupted run keeps its name
        and resumes; after a finished one a new name runs the failed
        processes again.
    """
    base = f"follow_up_{case.replace('/', '_')}_{commit[:7]}"
    name, attempt = base, 1
    while (status / f"FINISHED_{name}").exists():
        attempt += 1
        name = f"{base}_{attempt}"
    return name


def moved(
    rows: Sequence[rules.Row], case: str, measurement: str, commit: str, before: str
) -> bool:
    """Say whether ``measurement`` of ``case`` at ``commit`` differs from ``before``.

    Parameters
    ----------
    rows : sequence of dict
        Every row of the record.
    case, measurement : str
        What is followed.
    commit : str
        The point to place.
    before : str
        The earlier point, used as the reference.

    Returns
    -------
    bool
        True when the rules flag the measurement against ``before``.

    Raises
    ------
    ValueError
        When the rules cannot compare the two points for this measurement.
    """
    run = [r for r in rows if r.get("kind") == "run" and r["case"] == case]
    if measurement in rules.MOVEMENT:
        run += movement.movement_rows(run, before, [], commit)
    comparison = rules.compare_point(run, commit, before)
    if any(
        f.measurement == measurement and f.against_role == "reference"
        for f in comparison.flags
    ):
        return True
    # When ``before`` is also the previous point, what could not be compared
    # with it is listed once, under that role.
    blocking = [
        n
        for n in comparison.not_compared
        if (
            n.against_role in (None, "reference")
            or rules.same_commit(n.against_commit or "", before)
        )
        and n.measurement in (None, measurement)
    ]
    no_movement = measurement in rules.MOVEMENT and not any(
        r.get("kind") == "movement" and r["against_role"] == "reference" for r in run
    )
    if blocking or no_movement:
        why = blocking[0].reason if blocking else "no output movement measured"
        msg = f"cannot place {rules.short(commit)} against {rules.short(before)}: {why}"
        raise ValueError(msg)
    return False


def search(
    load: Callable[[], Sequence[rules.Row]],
    case: str,
    measurement: str,
    before: str,
    merges: Sequence[str],
    measure: Callable[[str], None],
) -> str:
    """Bisect ``merges`` for the first one at which ``measurement`` moved.

    Parameters
    ----------
    load : callable
        Returns every row of the record, read again after each measurement.
    case, measurement : str
        What is followed.
    before : str
        The earlier point.
    merges : sequence of str
        The first-parent commits after ``before``, oldest first; the last is
        the later point, which must already be in the record.
    measure : callable
        Records ``case`` at one commit. A midpoint already in the record is
        measured only when it cannot be placed as it is (its processes
        failed, or ran in another environment), and then once.

    Returns
    -------
    str
        The first merge on the later side.

    Raises
    ------
    ValueError
        If ``merges`` is empty, the later point does not differ from
        ``before``, or a point cannot be compared.
    """
    if not merges:
        msg = (
            f"no first-parent commits after {rules.short(before)} up to the later "
            "point; give the earlier point first"
        )
        raise ValueError(msg)
    rows = load()
    if not moved(rows, case, measurement, merges[-1], before):
        msg = (
            f"{rules.short(merges[-1])} does not differ from {rules.short(before)} "
            f"in {measurement} of {case}"
        )
        raise ValueError(msg)
    low, high = -1, len(merges) - 1
    while high - low > 1:
        middle = (low + high) // 2
        commit = merges[middle]
        held = _holds(rows, commit, case)
        if held:
            try:
                differs = moved(rows, case, measurement, commit, before)
            except ValueError as error:
                print(f"{error}; measuring it again", flush=True)
                held = False
        if not held:
            measure(commit)
            rows = load()
            differs = moved(rows, case, measurement, commit, before)
        if differs:
            high = middle
        else:
            low = middle
    return merges[high]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the follow-up search on the measuring host.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 when a merge was found; 1 when the search could not decide.
    """
    parser = argparse.ArgumentParser(
        description="Find the merge between two recorded points that moved one case."
    )
    parser.add_argument("--case", required=True)
    parser.add_argument("--measurement", required=True, choices=MEASUREMENTS)
    parser.add_argument(
        "--between", nargs=2, required=True, metavar=("EARLIER", "LATER")
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get("RECORD_ROOT", "/cumulus/edeno/nld-benchmark-record")
        ),
        help="holds tools/ and record/ (default: $RECORD_ROOT or the lab path)",
    )
    args = parser.parse_args(argv)
    tools, record = args.root / "tools", args.root / "record"
    resolve = ["git", "-C", str(tools), "rev-parse", "--verify"]
    before, after = (
        subprocess.run(
            [*resolve, f"{c}^{{commit}}"], check=True, capture_output=True, text=True
        ).stdout.strip()
        for c in args.between
    )
    merges = merges_between(tools, before, after)
    runner = Path(__file__).resolve().parent / "queue_runner.sh"

    def measure(commit: str) -> None:
        env = {
            **os.environ,
            "RECORD_ROOT": str(args.root),
            "CASES": args.case,
            "REF_KIND": "main",
            "REF_NAME": "main",
        }
        print(f"recording {args.case} at {rules.short(commit)}", flush=True)
        subprocess.run(
            [
                "bash",
                str(runner),
                commit,
                run_name(args.root / "status", args.case, commit),
            ],
            check=True,
            env=env,
        )

    try:
        found = search(
            lambda: report.load_record(record)[0],
            args.case,
            args.measurement,
            before,
            merges,
            measure,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{args.measurement} of {args.case} moved at {found}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
