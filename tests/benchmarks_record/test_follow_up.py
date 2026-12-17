"""The follow-up search: which merge between two points moved one case."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from record import follow_up

from .helpers import make_reps

CASE = "spine/clusterless_kde"
BEFORE = "b" * 40
MERGES = [
    f"{i}" * 40 for i in range(1, 8)
]  # 1111…, …, 7777…; the last is the later point


def _date(commit: str) -> str:
    day = 1 if commit == BEFORE else 1 + int(commit[0])
    return f"2026-01-{day:02d}T09:00:00+00:00"


class Record:
    """A made-up record whose numbers change at one known merge."""

    def __init__(
        self,
        changed_from: int,
        tmp_path: Path | None = None,
        times: dict[str, list[float]] | None = None,
    ) -> None:
        self.changed_from = changed_from
        self.times = times or {}
        self.tmp_path = tmp_path
        self.rows: list[dict[str, Any]] = []
        self.measured: list[str] = []
        self._add(BEFORE)
        self._add(MERGES[-1])

    def _moved(self, commit: str) -> bool:
        return commit != BEFORE and MERGES.index(commit) >= self.changed_from

    def _add(self, commit: str, **fields: Any) -> None:
        moved = self._moved(commit)
        times = self.times.get(
            commit,
            [20.0, 20.1, 20.2]
            if moved and self.tmp_path is None
            else [10.0, 10.1, 10.2],
        )
        rows = make_reps(
            commit,
            {"fit_first_s": times},
            case=CASE,
            commit_date=_date(commit),
            **fields,
        )
        if self.tmp_path is not None:
            for row in rows:
                states = np.full((20, 4), 0.25)
                states[5, 0] += 0.2 if moved else 0.0
                path = self.tmp_path / f"{commit[:7]}-r{row['repetition']}.npz"
                np.savez(
                    path,
                    state_probabilities=states,
                    posterior_rows=np.zeros((0, 0)),
                    posterior_row_index=np.zeros(0, dtype=np.intp),
                )
                row["saved_output"] = str(path)
        self.rows += rows

    def load(self) -> list[dict[str, Any]]:
        return list(self.rows)

    def measure(self, commit: str) -> None:
        self.measured.append(commit)
        self._add(commit)


def test_the_search_names_the_merge_that_moved_a_timing() -> None:
    record = Record(changed_from=4)
    found = follow_up.search(
        record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure
    )
    assert found == MERGES[4]
    # Seven merges, the last already measured: three midpoints.
    assert record.measured == [MERGES[2], MERGES[4], MERGES[3]]


@pytest.mark.parametrize("changed_from", [0, 6])
def test_the_search_reaches_either_end(changed_from: int) -> None:
    record = Record(changed_from=changed_from)
    found = follow_up.search(
        record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure
    )
    assert found == MERGES[changed_from]


def test_a_midpoint_is_placed_against_the_earlier_point_not_its_neighbour() -> None:
    # The third merge overlaps the earlier point but sits just above it; the
    # fourth overlaps the earlier point but not the third.
    times = {MERGES[2]: [10.15, 10.25, 10.35], MERGES[3]: [9.9, 9.95, 10.05]}
    record = Record(changed_from=4, times=times)
    found = follow_up.search(
        record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure
    )
    assert found == MERGES[4]


def test_a_midpoint_already_in_the_record_is_not_measured_again() -> None:
    record = Record(changed_from=4)
    record._add(MERGES[2])
    follow_up.search(record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure)
    assert MERGES[2] not in record.measured
    assert len(record.measured) == 2


def test_the_search_follows_output_movement(tmp_path: Path) -> None:
    record = Record(changed_from=2, tmp_path=tmp_path)
    found = follow_up.search(
        record.load, CASE, "state_probability_max_abs", BEFORE, MERGES, record.measure
    )
    assert found == MERGES[2]


def test_a_later_point_that_does_not_differ_is_refused() -> None:
    record = Record(changed_from=99)
    with pytest.raises(ValueError, match="does not differ"):
        follow_up.search(
            record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure
        )
    assert record.measured == []


def test_a_midpoint_without_a_comparable_run_stops_the_search() -> None:
    record = Record(changed_from=4)

    def measure_failing(commit: str) -> None:
        record.measured.append(commit)
        record._add(commit, exit_status="error", error="RuntimeError: boom")

    with pytest.raises(ValueError, match=f"cannot place {MERGES[2][:7]}"):
        follow_up.search(
            record.load, CASE, "fit_first_s", BEFORE, MERGES, measure_failing
        )


def test_a_midpoint_that_failed_in_an_earlier_search_is_measured_again() -> None:
    record = Record(changed_from=4)
    record._add(MERGES[2], exit_status="error", error="RuntimeError: boom")
    found = follow_up.search(
        record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measure
    )
    assert found == MERGES[4]
    assert record.measured == [MERGES[2], MERGES[4], MERGES[3]]


def test_a_midpoint_that_fails_again_is_measured_once() -> None:
    record = Record(changed_from=4)
    record._add(MERGES[2], exit_status="error", error="RuntimeError: boom")
    with pytest.raises(ValueError, match=f"cannot place {MERGES[2][:7]}"):
        follow_up.search(
            record.load, CASE, "fit_first_s", BEFORE, MERGES, record.measured.append
        )
    assert record.measured == [MERGES[2]]


def test_each_run_of_a_midpoint_gets_a_name_the_runner_accepts(tmp_path: Path) -> None:
    first = follow_up.run_name(tmp_path, CASE, BEFORE)
    assert first == "follow_up_spine_clusterless_kde_bbbbbbb"
    # Interrupted: the same name resumes it.
    (tmp_path / f"run_{first}.sha").touch()
    assert follow_up.run_name(tmp_path, CASE, BEFORE) == first
    (tmp_path / f"FINISHED_{first}").touch()
    assert follow_up.run_name(tmp_path, CASE, BEFORE) == f"{first}_2"


def test_a_midpoint_not_comparable_with_the_earlier_point_stops_the_search() -> None:
    # The earlier point is the midpoint's previous point too, so the rules
    # list the refusal under that role only.
    record = Record(changed_from=0)

    def measure_under_new_jax(commit: str) -> None:
        record._add(commit, jax="0.10.0")

    with pytest.raises(ValueError, match=f"cannot place {MERGES[2][:7]}.*jax"):
        follow_up.search(
            record.load, CASE, "fit_first_s", BEFORE, MERGES, measure_under_new_jax
        )


def test_points_given_in_the_wrong_order_are_refused() -> None:
    record = Record(changed_from=4)
    with pytest.raises(ValueError, match="no first-parent commits"):
        follow_up.search(record.load, CASE, "fit_first_s", BEFORE, [], record.measure)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_merges_between_are_the_first_parent_commits(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "start")
    start = _git(repo, "rev-parse", "HEAD")
    merges = []
    for name in ("one", "two"):
        _git(repo, "checkout", "-q", "-b", name)
        _git(repo, "commit", "-q", "--allow-empty", "-m", f"{name} a")
        _git(repo, "commit", "-q", "--allow-empty", "-m", f"{name} b")
        _git(repo, "checkout", "-q", "main")
        _git(repo, "merge", "-q", "--no-ff", "-m", f"merge {name}", name)
        merges.append(_git(repo, "rev-parse", "HEAD"))
    assert follow_up.merges_between(repo, start, merges[-1]) == merges
