"""Output movement between recorded points, from saved arrays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from record import movement, rules

from tests.conftest import FLOAT64_ROUNDING, approx

from .helpers import make_reps

OLD, NEW = "a" * 40, "c" * 40
CASE = "spine/clusterless_kde"


def _save(path: Path, states: np.ndarray, rows: np.ndarray, index: np.ndarray) -> str:
    np.savez(
        path, state_probabilities=states, posterior_rows=rows, posterior_row_index=index
    )
    return str(path)


def _outputs(states: np.ndarray, rows: np.ndarray, index: np.ndarray) -> dict[str, Any]:
    return {
        "state_probabilities": states,
        "posterior_rows": rows,
        "posterior_row_index": index,
    }


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (np.array([0.1, 0.5]), np.array([0.1, 0.25]), 0.25),
        (np.array([np.nan, 0.5]), np.array([np.nan, 0.5]), 0.0),
        (np.array([np.nan, 0.5]), np.array([0.0, 0.5]), float("inf")),
        (np.zeros(2), np.zeros(3), float("inf")),
        (np.zeros(0), np.zeros(0), 0.0),
    ],
)
def test_largest_difference(
    first: np.ndarray, second: np.ndarray, expected: float
) -> None:
    assert movement.largest_difference(first, second) == expected


def test_posterior_rows_are_compared_where_both_saved_them() -> None:
    states = np.full((20, 2), 0.5)
    first_rows = np.zeros((3, 4))
    second_rows = np.zeros((3, 4))
    first_rows[1] = 0.9  # row 5, saved only by the first output: not compared
    second_rows[1, 2] = 0.25  # row 9 in the second output
    state, posterior = movement.output_change(
        _outputs(states, first_rows, np.array([0, 5, 9])),
        _outputs(states, second_rows, np.array([0, 9, 12])),
    )
    assert state == 0.0
    assert posterior == 0.25


def test_compact_outputs_and_a_posterior_on_one_side_only() -> None:
    states = np.full((4, 2), 0.5)
    empty = _outputs(states, np.zeros((0, 0)), np.zeros(0, dtype=np.intp))
    full = _outputs(states, np.zeros((2, 3)), np.array([0, 3]))
    assert movement.output_change(empty, empty) == (0.0, 0.0)
    assert movement.output_change(empty, full)[1] == float("inf")


def _point(
    tmp_path: Path,
    commit: str,
    date: str,
    shifts: list[float],
    **fields: Any,
) -> list[dict[str, Any]]:
    """Three plain repetitions whose saved state probabilities are shifted."""
    rows = make_reps(
        commit,
        {"fit_first_s": [10.0, 10.0, 10.0][: len(shifts)]},
        case=CASE,
        commit_date=date,
        **fields,
    )
    for row, shift in zip(rows, shifts, strict=True):
        states = np.full((50, 3), 0.2)
        states[7, 1] += shift
        posterior = np.full((4, 6), 0.1)
        posterior[2, 3] += 2 * shift
        row["saved_output"] = _save(
            tmp_path / f"{commit[:3]}-r{row['repetition']}.npz",
            states,
            posterior,
            np.array([0, 10, 20, 49]),
        )
        row["run_started"] = f"{date[:10]}T00:0{row['repetition']}:00"
    return rows


def test_change_is_against_the_baseline_and_the_floor_is_the_larger_spread(
    tmp_path: Path,
) -> None:
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.002])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.1, 0.11, 0.1])
    found = movement.movement_rows(old + new, None, [], NEW)
    assert [r["against_role"] for r in found] == ["previous"]
    row = found[0]
    assert row["against_commit"] == OLD
    assert row["state_probability_max_abs"] == approx(0.11, FLOAT64_ROUNDING)
    assert row["posterior_max_abs"] == approx(0.22, FLOAT64_ROUNDING)
    # The new point's spread (0.01) is larger than the old one's (0.002).
    assert row["floor_state_probability_max_abs"] == approx(0.01, FLOAT64_ROUNDING)
    assert row["floor_posterior_max_abs"] == approx(0.02, FLOAT64_ROUNDING)
    assert row["commit"] == NEW
    assert row["case"] == CASE
    assert row["kind"] == "movement"
    assert row["run_started"] == max(r["run_started"] for r in new)


def test_the_reference_gets_its_own_row(tmp_path: Path) -> None:
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.0])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.1, 0.1, 0.1])
    found = movement.movement_rows(old + new, OLD, [], NEW)
    assert sorted(r["against_role"] for r in found) == ["previous", "reference"]
    assert {r["against_commit"] for r in found} == {OLD}


def test_the_rules_flag_the_rows_it_writes(tmp_path: Path) -> None:
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.0])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.1, 0.1, 0.1])
    rows = old + new
    rows += movement.movement_rows(rows, OLD, [], NEW)
    comparison = rules.compare_point(rows, NEW, OLD, [])
    moved = {
        (f.measurement, f.against_role)
        for f in comparison.flags
        if f.measurement in rules.MOVEMENT
    }
    assert moved == {
        ("state_probability_max_abs", "previous"),
        ("posterior_max_abs", "previous"),
        ("state_probability_max_abs", "reference"),
        ("posterior_max_abs", "reference"),
    }
    assert not [n for n in comparison.not_compared if n.reason.startswith("stale")]


def test_a_point_with_unchanged_outputs_raises_no_movement_flag(tmp_path: Path) -> None:
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.001, 0.0])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.0, 0.0, 0.001])
    rows = old + new
    rows += movement.movement_rows(rows, None, [], NEW)
    comparison = rules.compare_point(rows, NEW, None, [])
    assert not [f for f in comparison.flags if f.measurement in rules.MOVEMENT]


def test_missing_arrays_or_another_environment_write_no_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.0])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.1, 0.1, 0.1])
    Path(old[0]["saved_output"]).unlink()
    assert movement.movement_rows(old + new, None, [], NEW) == []
    assert "missing" in capsys.readouterr().err

    other = _point(
        tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.0], jax="0.8.0"
    )
    assert movement.movement_rows(other + new, None, [], NEW) == []


def test_a_point_recorded_again_keeps_its_movement_in_the_old_environment(
    tmp_path: Path,
) -> None:
    for name in ("old", "new", "again"):
        (tmp_path / name).mkdir()
    old = _point(
        tmp_path / "old", OLD, "2026-01-01T00:00:00+00:00", [0.0] * 3, jax="0.8.0"
    )
    new = _point(
        tmp_path / "new", NEW, "2026-02-01T00:00:00+00:00", [0.1] * 3, jax="0.8.0"
    )
    again = _point(
        tmp_path / "again", NEW, "2026-02-01T00:00:00+00:00", [0.3] * 3, jax="0.9.0"
    )
    for row in again:
        row["run_started"] = f"2026-03-01T00:0{row['repetition']}:00"
    (row,) = movement.movement_rows(old + new + again, None, [], NEW)
    assert row["jax"] == "0.8.0"
    assert row["state_probability_max_abs"] == approx(0.1, FLOAT64_ROUNDING)


def test_command_line_writes_json_lines(tmp_path: Path) -> None:
    record = tmp_path / "record"
    (record / "rows").mkdir(parents=True)
    old = _point(tmp_path, OLD, "2026-01-01T00:00:00+00:00", [0.0, 0.0, 0.0])
    new = _point(tmp_path, NEW, "2026-02-01T00:00:00+00:00", [0.1, 0.1, 0.1])
    (record / "rows" / "points.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in old + new)
    )
    output = tmp_path / "moved.jsonl"
    assert movement.main([str(record), "--commit", NEW, "--output", str(output)]) == 0
    written = rules.parse_jsonl(output.read_text())
    assert [r["against_role"] for r in written] == ["previous"]
    assert movement.main([str(record), "--commit", "f" * 40]) == 1
