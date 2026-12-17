"""List the cases one run of ``queue_runner.sh`` measures, and where each writes.

Usage::

    CASES="spine/clusterless_kde ..." python benchmarks/record/run_plan.py RAW

prints ``<case> <device> <directory>`` per line for the cases named in
``CASES`` (every case of the record when it is empty). ``RAW`` is the measured
commit's output directory, and ``<directory>`` the case's own directory in it.

That directory is the case's name, unless it already holds rows that the next
ones could not be compared with: another JAX version or host, or an earlier
definition of the case. The case then gets a second directory, so a commit
recorded again under a new environment is measured again and keeps the rows
and saved outputs it had.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import cases, run_case


def upcoming_identity(case: cases.Case) -> dict[str, Any]:
    """Return the comparability fields of the rows ``case`` would write now.

    The device kind is left out: it is known only once JAX has started.
    ``x64`` is part of the case key.

    Parameters
    ----------
    case : cases.Case
        The case.

    Returns
    -------
    fields : dict
    """
    return {
        "case_key": cases.case_key(case),
        "method_version": run_case.METHOD_VERSION,
        "host": socket.gethostname(),
        "jax": version("jax"),
    }


def output_directory(raw: Path, case: str, identity: Mapping[str, Any]) -> str:
    """Return the directory of ``raw`` that rows with ``identity`` belong in.

    Parameters
    ----------
    raw : Path
        The commit's output directory; it need not exist.
    case : str
        Case name.
    identity : mapping
        From ``upcoming_identity``.

    Returns
    -------
    name : str
        The case's name with ``/`` as ``__``, followed by a hash of
        ``identity`` when that directory holds a row that differs from it. A
        field a row never learned (its process died first) is no difference.
    """
    name = case.replace("/", "__")
    rows = [json.loads(path.read_text()) for path in (raw / name).glob("*-r*.json")]
    if all(
        row.get(field) in (None, value)
        for row in rows
        for field, value in identity.items()
    ):
        return name
    text = json.dumps(dict(identity), sort_keys=True)
    return f"{name}.{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def main(argv: Sequence[str] | None = None) -> int:
    """Print the run's cases, devices and directories.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success; 1 when ``CASES`` names no case.
    """
    parser = argparse.ArgumentParser(
        description="List the cases of one run, their devices and output directories."
    )
    parser.add_argument("raw", type=Path, help="the commit's output directory")
    args = parser.parse_args(argv)
    wanted = os.environ.get("CASES", "").split()
    unknown = sorted(set(wanted) - {case.name for case in cases.CASES})
    if unknown:
        print(
            f"no case {', '.join(unknown)}; run_case.py --list shows the cases",
            file=sys.stderr,
        )
        return 1
    for case in cases.CASES:
        if (case.name in wanted) if wanted else case.in_record:
            directory = output_directory(args.raw, case.name, upcoming_identity(case))
            print(case.name, case.device, directory)
    return 0


if __name__ == "__main__":
    sys.exit(main())
