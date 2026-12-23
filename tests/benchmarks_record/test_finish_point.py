"""Finishing a point: rows, movement, report and the record commit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from record import finish_point, rules

from tests.conftest import FLOAT64_ROUNDING, approx

from .helpers import make_reps, make_steps

OLD, NEW = "a" * 40, "c" * 40
CASES = ("spine/clusterless_kde", "spine/sorted_spikes_kde")


def _git(record: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(record), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def record(tmp_path: Path) -> Path:
    """A clone of the record branch holding only its README."""
    path = tmp_path / "record"
    path.mkdir()
    _git(path, "init", "-q", "-b", "benchmark-record")
    _git(path, "config", "user.name", "test")
    _git(path, "config", "user.email", "test@example.invalid")
    (path / "README.md").write_text("record\n")
    _git(path, "add", "README.md")
    _git(path, "commit", "-q", "-m", "readme")
    return path


def _raw(tmp_path: Path, commit: str, date: str, shift: float) -> Path:
    """What the queue runner leaves for one commit: three plain rows and one
    instrumented row per case, with saved arrays."""
    raw = tmp_path / "raw" / commit
    for case in CASES:
        directory = raw / case.replace("/", "__")
        directory.mkdir(parents=True)
        rows: list[dict[str, Any]] = make_reps(
            commit, {"fit_first_s": [10.0, 10.1, 10.2]}, case=case, commit_date=date
        )
        for row in rows:
            states = np.full((30, 4), 0.25)
            states[3, 0] += shift
            path = directory / f"plain-r{row['repetition']}.npz"
            np.savez(
                path,
                state_probabilities=states,
                posterior_rows=np.zeros((0, 0)),
                posterior_row_index=np.zeros(0, dtype=np.intp),
            )
            row["saved_output"] = str(path)
            (directory / f"plain-r{row['repetition']}.json").write_text(json.dumps(row))
        steps = make_steps(
            commit, [("likelihood", 1.0, 0.5)], case=case, commit_date=date
        )
        (directory / "instrumented-r0.json").write_text(json.dumps(steps))
    return raw


def test_a_point_is_written_reported_and_committed(
    record: Path, tmp_path: Path
) -> None:
    first = finish_point.finish(
        record, _raw(tmp_path, OLD, "2026-01-01T09:00:00-05:00", 0.0), OLD
    )
    assert first == record / "rows" / "2026-01-01_aaaaaaa.jsonl"
    second = finish_point.finish(
        record, _raw(tmp_path, NEW, "2026-02-01T09:00:00-05:00", 0.1), NEW
    )
    assert second is not None
    rows = rules.parse_jsonl(second.read_text())
    assert sum(r["kind"] == "run" for r in rows) == 8
    moved = [r for r in rows if r["kind"] == "movement"]
    assert sorted(r["case"] for r in moved) == sorted(CASES)
    assert all(r["against_commit"] == OLD for r in moved)
    assert all(
        r["state_probability_max_abs"] == approx(0.1, FLOAT64_ROUNDING) for r in moved
    )
    assert (record / "LATEST.md").exists()
    reports = sorted((record / "reports").glob("*_ccccccc.md"))
    assert len(reports) == 1
    assert "state_probability_max_abs" in reports[0].read_text()
    log = _git(record, "log", "--format=%s").splitlines()
    assert log[:2] == ["record ccccccc (main)", "record aaaaaaa (main)"]
    assert not _git(record, "status", "--porcelain")


def test_finishing_again_changes_nothing(record: Path, tmp_path: Path) -> None:
    raw = _raw(tmp_path, OLD, "2026-01-01T09:00:00-05:00", 0.0)
    path = finish_point.finish(record, raw, OLD)
    assert path is not None
    before = path.read_text(), _git(record, "rev-parse", "HEAD")
    finish_point.finish(record, raw, OLD)
    assert (path.read_text(), _git(record, "rev-parse", "HEAD")) == before


def test_a_row_of_another_commit_is_refused(record: Path, tmp_path: Path) -> None:
    raw = _raw(tmp_path, OLD, "2026-01-01T09:00:00-05:00", 0.0)
    with pytest.raises(ValueError, match="not " + NEW):
        finish_point.finish(record, raw, NEW)


def test_no_rows_is_reported(record: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert finish_point.main([str(record), str(empty), "--commit", OLD]) == 1


def test_a_row_that_imported_the_package_elsewhere_is_refused(
    record: Path, tmp_path: Path
) -> None:
    raw = _raw(tmp_path, OLD, "2026-01-01T09:00:00-05:00", 0.0)
    tree = tmp_path / "trees" / OLD
    (tree / "src" / "non_local_detector").mkdir(parents=True)
    for path in raw.glob("*/*-r*.json"):
        row = json.loads(path.read_text())
        row["package_path"] = str(tree / "src" / "non_local_detector")
        path.write_text(json.dumps(row))
    assert finish_point.finish(record, raw, OLD, tree) is not None

    stray = next(raw.glob("*/plain-r1.json"))
    row = json.loads(stray.read_text())
    row["package_path"] = str(tmp_path / "elsewhere" / "non_local_detector")
    stray.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="imported the package from"):
        finish_point.finish(record, raw, OLD, tree)


def test_finishing_again_uses_only_the_rows_now_on_disk(
    record: Path, tmp_path: Path
) -> None:
    finish_point.finish(
        record, _raw(tmp_path, OLD, "2026-01-01T09:00:00-05:00", 0.0), OLD
    )
    raw = _raw(tmp_path, NEW, "2026-02-01T09:00:00-05:00", 0.1)
    finish_point.finish(record, raw, NEW)
    # The rows go; the saved arrays stay, as after a case is dropped from the list.
    for path in (raw / CASES[0].replace("/", "__")).glob("*.json"):
        path.unlink()
    point = finish_point.finish(record, raw, NEW)
    assert point is not None
    rows = rules.parse_jsonl(point.read_text())
    assert {r["case"] for r in rows} == {CASES[1]}
