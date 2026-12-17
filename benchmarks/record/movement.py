"""How far a case's decode output moved between two recorded points.

A point's movement rows compare its saved outputs (the ``.npz`` files the
runner writes beside each plain row, named in the row's ``saved_output``)
with those of two baselines: the previous ``main`` point holding the case
(``rules.previous_in_effect``) and the reference in effect
(``rules.reference_in_effect``). The change is the largest absolute
difference between the baseline's first repetition and any repetition of
the point; the floor is the larger of the two points' own spreads, each
point's first repetition against its other repetitions.

Usage::

    python benchmarks/record/movement.py RECORD --commit SHA [--output FILE]

writes the movement rows of one recorded point as JSON lines (to standard
output by default). ``RECORD`` is a checkout of the record branch whose
``rows/`` already hold the point's run rows.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import report, rules

# Copied from the point's run row onto its movement rows.
IDENTITY_FIELDS = (
    "case",
    "case_key",
    "method_version",
    "commit",
    "commit_date",
    "ref_kind",
    "ref_name",
    "host",
    "device_kind",
    "jax",
    "numpy",
    "python",
    "x64",
    "xla_flags",
)
# One movement row covers both measurements; the reference is looked up for
# the first, as an acknowledgement of either moves both.
REFERENCE_MEASUREMENT = rules.MOVEMENT[0]


def largest_difference(first: NDArray[Any], second: NDArray[Any]) -> float:
    """Largest absolute difference between two arrays of one shape.

    Parameters
    ----------
    first, second : NDArray
        The two outputs. NaN in the same place in both (off-track bins) is no
        difference; NaN in only one of them is an infinite one.

    Returns
    -------
    float
        0.0 for empty arrays; infinity when the shapes differ.
    """
    if first.shape != second.shape:
        return float("inf")
    if first.size == 0:
        return 0.0
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    a_nan, b_nan = np.isnan(a), np.isnan(b)
    if np.any(a_nan != b_nan):
        return float("inf")
    both = ~a_nan
    if not both.any():
        return 0.0
    return float(np.max(np.abs(a[both] - b[both])))


def output_change(
    first: Mapping[str, NDArray[Any]], second: Mapping[str, NDArray[Any]]
) -> tuple[float, float]:
    """Largest change in state probabilities and in the shared posterior rows.

    Parameters
    ----------
    first, second : mapping of str to NDArray
        Saved outputs: ``state_probabilities`` (n_time, n_states),
        ``posterior_rows`` (n_saved, n_state_bins) and ``posterior_row_index``
        (n_saved,), the decode rows the posterior rows are.

    Returns
    -------
    state_probability_max_abs : float
    posterior_max_abs : float
        Over the posterior rows both outputs saved; 0.0 when neither saved a
        posterior (compact output); infinity when only one did, or when they
        share no row.
    """
    states = largest_difference(
        first["state_probabilities"], second["state_probabilities"]
    )
    index_a = np.asarray(first["posterior_row_index"])
    index_b = np.asarray(second["posterior_row_index"])
    if index_a.size == 0 and index_b.size == 0:
        return states, 0.0
    _, rows_a, rows_b = np.intersect1d(index_a, index_b, return_indices=True)
    if rows_a.size == 0:
        return states, float("inf")
    posterior = largest_difference(
        np.asarray(first["posterior_rows"])[rows_a],
        np.asarray(second["posterior_rows"])[rows_b],
    )
    return states, posterior


class _Outputs:
    """Saved outputs loaded once each."""

    def __init__(self) -> None:
        self._loaded: dict[str, dict[str, NDArray[Any]]] = {}

    def __call__(self, path: str) -> dict[str, NDArray[Any]]:
        if path not in self._loaded:
            with np.load(path) as saved:
                self._loaded[path] = {key: saved[key] for key in saved.files}
        return self._loaded[path]


def _change(
    baseline: Sequence[str], target: Sequence[str], load: _Outputs
) -> tuple[float, float]:
    """Largest change from the baseline's first output to each target output."""
    pairs = [output_change(load(baseline[0]), load(path)) for path in target]
    return max(p[0] for p in pairs), max(p[1] for p in pairs)


def _floor(paths: Sequence[str], load: _Outputs) -> tuple[float, float]:
    """Measure a point's own spread: its first output against each of the others."""
    if len(paths) < 2:
        return 0.0, 0.0
    return _change(paths[:1], paths[1:], load)


def _saved_outputs(
    rows: Iterable[rules.Row], case: str, key: tuple[Any, ...]
) -> list[str]:
    """List the saved outputs of the ok plain rows of ``case`` in group ``key``, by repetition."""
    chosen = [
        r
        for r in rows
        if r.get("kind") == "run"
        and r["case"] == case
        and r.get("process_kind") == "plain"
        and r.get("exit_status") == "ok"
        and r.get("saved_output")
        and rules.group_key(r) == key
    ]
    return [r["saved_output"] for r in sorted(chosen, key=lambda r: r["repetition"])]


def movement_rows(
    rows: Sequence[rules.Row],
    reference: str | None,
    acknowledged: Sequence[Mapping[str, Any]],
    commit: str,
) -> list[rules.Row]:
    """Compute the movement rows of one recorded point.

    Parameters
    ----------
    rows : sequence of dict
        Every row of the record, the point's run rows included.
    reference : str or None
        From ``reference.json``.
    acknowledged : sequence of dict
        Lines of ``acknowledged.jsonl``.
    commit : str
        The point.

    Returns
    -------
    list of dict
        One row per case and baseline role with a comparable baseline whose
        saved outputs exist. A case without one is left out with a warning on
        standard error; the rules then list it as not compared.

    Raises
    ------
    ValueError
        If the record has no run rows for ``commit``.
    """
    target_rows = [
        r
        for r in rows
        if r.get("kind") == "run" and rules.same_commit(r["commit"], commit)
    ]
    if not target_rows:
        msg = f"no run rows for commit {commit}"
        raise ValueError(msg)
    load = _Outputs()
    # The point's last run time, so writing the rows again gives the same rows.
    started = max((r["run_started"] for r in target_rows), default="")
    found: list[rules.Row] = []
    for case in sorted({r["case"] for r in target_rows}):
        case_rows = [r for r in target_rows if r["case"] == case]
        # The latest environment first; a point recorded again under a new one
        # is still compared in the old one with a baseline that has only that.
        keys = dict.fromkeys(
            rules.group_key(r) for r in [rules.latest_group(case_rows)[0], *case_rows]
        )
        targets = {
            key: saved
            for key in keys
            if (saved := _saved_outputs(case_rows, case, key))
        }
        if not targets:
            continue
        baselines = {
            "previous": rules.previous_in_effect(rows, case, commit),
            "reference": rules.reference_in_effect(
                rows, acknowledged, case, REFERENCE_MEASUREMENT, commit, reference
            ),
        }
        for role, against in baselines.items():
            if against is None:
                continue
            against_rows = [r for r in rows if rules.same_commit(r["commit"], against)]
            baselines_by_key = {
                key: _saved_outputs(against_rows, case, key) for key in targets
            }
            key = next((k for k in targets if baselines_by_key[k]), next(iter(targets)))
            target, baseline = targets[key], baselines_by_key[key]
            missing = [p for p in baseline + target if not Path(p).exists()]
            if not baseline or missing:
                why = (
                    "no comparable ok run" if not baseline else f"missing {missing[0]}"
                )
                print(
                    f"movement of {case} against {rules.short(against)} ({role}) "
                    f"not measured: {why}",
                    file=sys.stderr,
                )
                continue
            state, posterior = _change(baseline, target, load)
            floors = [_floor(baseline, load), _floor(target, load)]
            first = next(
                r
                for r in target_rows
                if r["case"] == case and r.get("saved_output") == target[0]
            )
            identity = {field: first.get(field) for field in IDENTITY_FIELDS}
            found.append(
                {
                    **identity,
                    "kind": "movement",
                    "run_started": started,
                    "against_commit": against,
                    "against_role": role,
                    "state_probability_max_abs": state,
                    "posterior_max_abs": posterior,
                    "floor_state_probability_max_abs": max(f[0] for f in floors),
                    "floor_posterior_max_abs": max(f[1] for f in floors),
                }
            )
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Write the movement rows of one recorded point.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments; ``sys.argv[1:]`` when omitted.

    Returns
    -------
    int
        0 on success; 1 when the record has no rows for ``--commit``.
    """
    parser = argparse.ArgumentParser(
        description="Write the output-movement rows of one benchmark-record point."
    )
    parser.add_argument("record", type=Path, help="checkout of the record branch")
    parser.add_argument("--commit", required=True, help="the recorded point")
    parser.add_argument(
        "--output", type=Path, help="JSON-lines file to write (default: print)"
    )
    args = parser.parse_args(argv)
    rows, reference, acknowledged = report.load_record(args.record)
    try:
        found = movement_rows(rows, reference, acknowledged, args.commit)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    text = "".join(json.dumps(row) + "\n" for row in found)
    if args.output is None:
        print(text, end="")
    else:
        args.output.write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
