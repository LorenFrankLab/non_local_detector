from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from record import show

from tests.benchmarks_record.helpers import make_movement, make_reps

A, B = "a" * 40, "b" * 40
CASE = "spine/clusterless_kde"
SHOW_PY = Path(__file__).resolve().parents[2] / "benchmarks" / "record" / "show.py"


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


@pytest.fixture
def record_repo(tmp_path: Path) -> Path:
    """A repository whose ``origin/benchmark-record`` holds a small record."""
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.email", "t@example.com")
    git(repo, "config", "user.name", "t")
    (repo / "code.txt").write_text("code")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "code")
    git(repo, "checkout", "-q", "--orphan", "benchmark-record")
    git(repo, "rm", "-rq", "--cached", ".")
    (repo / "code.txt").unlink()
    (repo / "rows").mkdir()
    rows_a = make_reps(
        A, {"fit_first_s": [10.0, 10.2]}, commit_date="2026-01-01T00:00:00+00:00"
    )
    rows_b = [
        *make_reps(
            B, {"fit_first_s": [14.0, 14.4]}, commit_date="2026-01-02T00:00:00+00:00"
        ),
        make_movement(
            B, A, "previous", 0.5, 0.0, commit_date="2026-01-02T00:00:00+00:00"
        ),
    ]
    (repo / "rows" / "2026-01-01_aaaaaaa.jsonl").write_text(jsonl(rows_a))
    (repo / "rows" / "2026-01-02_bbbbbbb.jsonl").write_text(jsonl(rows_b))
    (repo / "LATEST.md").write_text("# Benchmark record: latest\n\nthe summary\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "record")
    git(repo, "update-ref", "refs/remotes/origin/benchmark-record", "HEAD")
    git(repo, "checkout", "-q", "main")
    git(repo, "branch", "-q", "-D", "benchmark-record")
    return repo


def test_prints_latest_from_the_fetched_branch(
    record_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert show.main(["--repo", str(record_repo)]) == 0
    assert "the summary" in capsys.readouterr().out


def test_prints_one_history(
    record_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = show.main(
        ["--repo", str(record_repo), "--case", CASE, "--measurement", "fit_first_s"]
    )
    assert code == 0
    lines = capsys.readouterr().out.splitlines()
    first, second = (line for line in lines if line.startswith(("| a", "| b")))
    assert first.startswith("| aaaaaaa")
    assert "10.10" in first
    assert "10.00 to 10.20" in first
    assert second.startswith("| bbbbbbb")
    assert "14.20" in second


def test_prints_a_movement_history(
    record_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = show.main(
        [
            "--repo",
            str(record_repo),
            "--case",
            CASE,
            "--measurement",
            "state_probability_max_abs",
        ]
    )
    assert code == 0
    assert "5.00e-01" in capsys.readouterr().out


def test_unknown_case_lists_the_cases_and_exits_non_zero(
    record_repo: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = show.main(
        ["--repo", str(record_repo), "--case", "nope", "--measurement", "fit_first_s"]
    )
    assert code != 0
    assert CASE in capsys.readouterr().err


def test_without_the_branch_prints_the_fetch_hint_and_exits_non_zero(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "plain"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    result = subprocess.run(
        [sys.executable, str(SHOW_PY), "--repo", str(repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "git fetch origin benchmark-record" in result.stderr


def test_script_prints_latest_when_run_directly(record_repo: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(SHOW_PY), "--repo", str(record_repo)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "the summary" in result.stdout


def test_case_without_measurement_is_a_usage_error(record_repo: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        show.main(["--repo", str(record_repo), "--case", CASE])
    assert excinfo.value.code == 2


@pytest.mark.parametrize("measurement", ["host", "fit_frist_s"])
def test_an_unknown_measurement_lists_the_valid_names(
    record_repo: Path, capsys: pytest.CaptureFixture[str], measurement: str
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        show.main(
            ["--repo", str(record_repo), "--case", CASE, "--measurement", measurement]
        )
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "fit_first_s" in err
    assert "posterior_max_abs" in err


def test_history_tells_two_definitions_of_a_case_apart() -> None:
    rows = [
        row
        for key in ("a" * 12, "b" * 12)
        for row in make_reps(A, {"fit_first_s": [1.0, 1.0]}, case_key=key)
    ]
    first, second = show.history_lines(rows, CASE, "fit_first_s")[2:]
    assert "| aaaaaaaaaaaa |" in first
    assert "| bbbbbbbbbbbb |" in second


def test_history_counts_values_not_rows() -> None:
    rows = make_reps(
        A,
        {"position_error_cm": [12.0, None, 12.5]},
        commit_date="2026-01-01T00:00:00+00:00",
    )
    (line,) = show.history_lines(rows, CASE, "position_error_cm")[2:]
    assert "| 2 | 12.25 |" in line
