"""Rows written by the runner, read back and passed through the comparison."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from record import cases, report, rules, run_case, show

FIRST, SECOND = "1" * 40, "2" * 40
CASE = "simulated/sorted_spikes_kde"


@pytest.fixture(scope="module")
def runner_rows(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """Two plain repetitions and one instrumented row of one point, from files."""
    output = tmp_path_factory.mktemp("runner-rows")
    identity = {
        "commit": FIRST,
        "commit_date": "2026-12-14T16:02:11-08:00",
        "ref_kind": "main",
        "ref_name": "main",
    }
    case = cases.find(CASE)
    runs = [(0, "plain"), (1, "plain"), (0, "instrumented")]
    for repetition, kind in runs:
        assert run_case.run(case, repetition, output, kind, **identity) == 0
    return [
        json.loads((output / f"{kind}-r{repetition}.json").read_text())
        for repetition, kind in runs
    ]


def second_point(rows: list[dict[str, Any]], **changes: Any) -> list[dict[str, Any]]:
    """The same rows as a later point, with ``changes`` in its plain rows."""
    later = []
    for row in rows:
        moved = copy.deepcopy(row)
        moved.update(commit=SECOND, commit_date="2026-12-15T09:00:00-08:00")
        if moved["process_kind"] == "plain":
            moved.update(changes)
        later.append(moved)
    return later


def test_one_runner_point_against_an_identical_one_raises_nothing(
    runner_rows: list[dict[str, Any]],
) -> None:
    rows = runner_rows + second_point(runner_rows)
    comparison = rules.compare_point(rows, SECOND, reference_commit=FIRST)
    assert comparison.cases == [CASE]
    assert comparison.previous_by_case == {CASE: FIRST}
    assert comparison.flags == []
    # The outputs were saved, but no movement rows were written for them.
    assert [n.kind for n in comparison.not_compared] == ["no_movement"]
    assert comparison.notes == []
    assert comparison.failed_rows == []
    assert comparison.unplaced_rows == []


def test_a_changed_runner_score_is_flagged_and_reported(
    runner_rows: list[dict[str, Any]],
) -> None:
    worse = runner_rows[0]["position_error_cm"] + 1.0
    rows = runner_rows + second_point(runner_rows, position_error_cm=worse)
    comparison = rules.compare_point(rows, SECOND, reference_commit=FIRST)
    assert {(f.measurement, f.direction, f.against_role) for f in comparison.flags} == {
        ("position_error_cm", "worse", "previous"),
        ("position_error_cm", "worse", "reference"),
    }
    text = report.render_report(comparison, rows)
    assert f"## Steps: {CASE} against {FIRST[:7]}" in text
    assert "| fit/encoding_fit |" in text
    latest = report.render_latest(rows, FIRST, [])
    assert f"| {CASE} | {SECOND[:7]} |" in latest
    history = show.history_lines(rows, CASE, "position_error_cm")
    assert [line[:9] for line in history[2:]] == ["| 1111111", "| 2222222"]


def test_runner_rows_survive_the_record_file_layout(
    runner_rows: list[dict[str, Any]], tmp_path: Path
) -> None:
    (tmp_path / "rows").mkdir()
    (tmp_path / "rows" / "point.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in runner_rows)
    )
    rows, reference, acknowledged = report.load_record(tmp_path)
    assert rows == runner_rows
    assert (reference, acknowledged) == (None, [])
