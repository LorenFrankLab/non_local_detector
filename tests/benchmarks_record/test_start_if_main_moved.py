"""The weekly check: record main only when it has moved since the last point."""

from __future__ import annotations

from pathlib import Path

from record import start_if_main_moved

from .helpers import make_reps

OLD, NEW = "a" * 40, "c" * 40


def _rows() -> list[dict]:
    return make_reps(OLD, {"fit_first_s": [10.0, 10.1]}) + make_reps(
        "b" * 40,
        {"fit_first_s": [10.0, 10.1]},
        ref_kind="branch",
        ref_name="feature",
        commit_date="2026-03-01T00:00:00+00:00",
    )


def _check(tmp_path: Path, remote: str) -> list[str]:
    started: list[str] = []
    start_if_main_moved.check(_rows(), remote, tmp_path / "status", started.append)
    return started


def test_nothing_starts_when_main_has_not_moved(tmp_path: Path) -> None:
    # The newest point is a branch; the newest main point is OLD.
    assert _check(tmp_path, OLD) == []


def test_main_is_recorded_when_it_has_moved(tmp_path: Path) -> None:
    assert _check(tmp_path, NEW) == [NEW]


def test_a_run_already_started_for_main_is_not_started_again(tmp_path: Path) -> None:
    status = tmp_path / "status"
    status.mkdir()
    (status / f"run_{start_if_main_moved.run_name(NEW)}.sha").write_text(NEW)
    assert _check(tmp_path, NEW) == []


def test_an_empty_record_records_main(tmp_path: Path) -> None:
    started: list[str] = []
    start_if_main_moved.check([], NEW, tmp_path / "status", started.append)
    assert started == [NEW]
