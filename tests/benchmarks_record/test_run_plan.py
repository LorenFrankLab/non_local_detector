"""Which cases a run measures, and which directory each writes to."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from record import cases, run_plan

CASE = "simulated/sorted_spikes_kde"
NAME = "simulated__sorted_spikes_kde"


def _write(raw: Path, directory: str, **fields: Any) -> None:
    identity = run_plan.upcoming_identity(cases.find(CASE))
    (raw / directory).mkdir(parents=True, exist_ok=True)
    (raw / directory / "plain-r0.json").write_text(json.dumps({**identity, **fields}))


def _directory(raw: Path) -> str:
    return run_plan.output_directory(
        raw, CASE, run_plan.upcoming_identity(cases.find(CASE))
    )


def test_a_case_keeps_its_directory_while_its_rows_are_comparable(
    tmp_path: Path,
) -> None:
    assert _directory(tmp_path) == NAME
    _write(tmp_path, NAME)
    assert _directory(tmp_path) == NAME


@pytest.mark.parametrize(
    "change",
    [{"jax": "0.0.1"}, {"host": "elsewhere"}, {"case_key": "0"}, {"method_version": 0}],
)
def test_rows_of_another_environment_get_the_case_a_second_directory(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    _write(tmp_path, NAME, **change)
    second = _directory(tmp_path)
    assert second.startswith(f"{NAME}.")
    # A restart, with the first rows now written there, finds it again.
    _write(tmp_path, second)
    assert _directory(tmp_path) == second


def test_a_row_that_died_before_its_environment_keeps_the_directory(
    tmp_path: Path,
) -> None:
    _write(tmp_path, NAME, jax=None, exit_status="error")
    assert _directory(tmp_path) == NAME


def test_the_command_lists_the_named_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CASES", CASE)
    assert run_plan.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out == f"{CASE} cpu {NAME}\n"
    monkeypatch.setenv("CASES", "")
    assert run_plan.main([str(tmp_path)]) == 0
    listed = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert listed == [case.name for case in cases.CASES if case.in_record]
    monkeypatch.setenv("CASES", f"{CASE} spine/typo")
    assert run_plan.main([str(tmp_path)]) == 1
    assert "no case spine/typo" in capsys.readouterr().err
