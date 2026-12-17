from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from record import report, rules

from tests.benchmarks_record.helpers import (
    MIB,
    make_movement,
    make_reps,
    make_row,
    make_steps,
)

A, B, C = "a" * 40, "b" * 40, "c" * 40
DATES = {
    A: "2026-01-01T00:00:00+00:00",
    B: "2026-01-02T00:00:00+00:00",
    C: "2026-01-03T00:00:00+00:00",
}
CASE = "spine/clusterless_kde"


def point(
    commit: str, values: dict[str, list[float]], **fields: Any
) -> list[dict[str, Any]]:
    fields.setdefault("commit_date", DATES[commit])
    return make_reps(commit, values, **fields)


def regressed_rows() -> list[dict[str, Any]]:
    return [
        *point(
            A,
            {
                "fit_first_s": [10.0, 10.2],
                "predict_first_s": [20.0, 20.1],
                "predict_repeat_s": [5.0, 5.1],
            },
        ),
        make_steps(
            A, [("likelihood", 6.0, 2.0), ("filter", 1.0, 0.0)], commit_date=DATES[A]
        ),
        *point(
            B,
            {
                "fit_first_s": [14.0, 14.4],
                "predict_first_s": [30.0, 30.1],
                "predict_repeat_s": [7.0, 7.1],
            },
        ),
        make_steps(
            B, [("likelihood", 9.0, 2.5), ("filter", 1.1, 0.0)], commit_date=DATES[B]
        ),
    ]


def test_report_orders_open_flags_not_compared_steps_acknowledged() -> None:
    rows = regressed_rows() + point(
        B, {"fit_first_s": [1.0, 1.0]}, case="spine/new", case_key="999999999999"
    )
    ack = [
        {
            "case": CASE,
            "measurement": "predict_first_s",
            "commit": B,
            "reason": "r",
            "date": "d",
        }
    ]
    comparison = rules.compare_point(rows, B, reference_commit=A, acknowledged=ack)
    text = report.render_report(comparison, rows)
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Open flags",
        "## Not compared",
        f"## Steps: {CASE} against {A[:7]}",
        "## Acknowledged",
    ]


def test_open_flag_line_carries_direction_ranges_commits_and_context() -> None:
    rows = regressed_rows()
    text = report.render_report(rules.compare_point(rows, B), rows)
    flag_line = next(
        line for line in text.splitlines() if "fit_first_s" in line and "worse" in line
    )
    for expected in [CASE, "previous", A[:7], "14", "10"]:
        assert expected in flag_line
    # predict_repeat_s is shown beside the flag, never as one
    assert "predict_repeat_s" in text
    assert not any(
        "predict_repeat_s" in line and "worse" in line for line in text.splitlines()
    )


def test_step_table_shows_both_points() -> None:
    rows = regressed_rows()
    text = report.render_report(rules.compare_point(rows, B), rows)
    table = [line for line in text.splitlines() if line.startswith("| likelihood")]
    assert len(table) == 1
    assert "6.00" in table[0]
    assert "9.00" in table[0]


def test_no_flags_says_so_and_has_no_step_tables() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    text = report.render_report(rules.compare_point(rows, B), rows)
    assert "No open flags." in text
    assert "## Steps" not in text
    assert "## Acknowledged" not in text


def test_refusal_and_failures_are_listed_with_the_bridge() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(
        B, {"fit_first_s": [1.0, 1.0, 1.0]}, jax="0.10.0"
    )
    rows[-1].update(exit_status="error", error="ValueError: boom")
    text = report.render_report(rules.compare_point(rows, B), rows)
    assert "jax" in text
    assert f"record {A[:7]} again" in text
    assert "ValueError: boom" in text


def test_movement_flag_prints_value_and_floor() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    rows.append(make_movement(B, A, "previous", 0.5, 0.0, floor_state=0.01))
    text = report.render_report(rules.compare_point(rows, B), rows)
    line = next(
        line for line in text.splitlines() if "state_probability_max_abs" in line
    )
    assert "5.00e-01" in line
    assert "1.00e-02" in line


def test_latest_has_a_table_per_group_with_median_and_range() -> None:
    rows = (
        point(
            A,
            {
                "fit_first_s": [10.0, 10.2, 10.1],
                "fit_device_peak_bytes": [1000 * MIB] * 3,
            },
        )
        + point(
            B,
            {
                "fit_first_s": [10.0, 10.4, 10.2],
                "fit_device_peak_bytes": [1000 * MIB] * 3,
            },
        )
        + point(
            B,
            {"fit_first_s": [3.0, 3.0]},
            case="variation/em",
            case_key="777777777777",
        )
    )
    text = report.render_latest(rows, reference_commit=A, acknowledged=[])
    assert "## spine" in text
    assert "## variation" in text
    spine_row = next(line for line in text.splitlines() if line.startswith(f"| {CASE}"))
    assert "10.20 [10.00 to 10.40]" in spine_row
    assert "1000" in spine_row
    assert text.index("Open flags") < text.index("## spine")


def test_latest_uses_the_newest_main_point_and_ignores_branches() -> None:
    rows = (
        point(A, {"fit_first_s": [10.0, 10.0]})
        + point(B, {"fit_first_s": [11.0, 11.0]})
        + point(C, {"fit_first_s": [99.0, 99.0]}, ref_kind="branch", ref_name="x")
    )
    text = report.render_latest(rows, reference_commit=A, acknowledged=[])
    assert B[:7] in text
    assert "99.00" not in text


def test_latest_lists_open_then_acknowledged_flags() -> None:
    rows = regressed_rows()
    text = report.render_latest(rows, reference_commit=A, acknowledged=[])
    assert "fit_first_s" in text.split("## spine")[0]
    ack = [
        {
            "case": CASE,
            "measurement": m,
            "commit": B,
            "reason": "faster algorithm",
            "date": "2026-01-02",
        }
        for m in ("fit_first_s", "predict_first_s")
    ]
    text = report.render_latest(rows, reference_commit=A, acknowledged=ack)
    assert "faster algorithm" in text
    assert "No open flags." in text


def test_load_record_reads_the_branch_layout(tmp_path: Path) -> None:
    (tmp_path / "rows").mkdir()
    rows = point(A, {"fit_first_s": [1.0, 1.0]})
    (tmp_path / "rows" / "2026-01-01_aaaaaaa.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n"
    )
    (tmp_path / "reference.json").write_text(json.dumps({"commit": A}))
    ack = {
        "case": CASE,
        "measurement": "fit_first_s",
        "commit": A,
        "reason": "r",
        "date": "d",
    }
    (tmp_path / "acknowledged.jsonl").write_text(json.dumps(ack) + "\n")
    loaded_rows, reference, acknowledged = report.load_record(tmp_path)
    assert loaded_rows == rows
    assert reference == A
    assert acknowledged == [ack]


def test_load_record_tolerates_missing_optional_files(tmp_path: Path) -> None:
    (tmp_path / "rows").mkdir()
    assert report.load_record(tmp_path) == ([], None, [])


def test_latest_keeps_listing_an_acknowledgement_after_a_newer_point() -> None:
    rows = regressed_rows() + point(
        C, {"fit_first_s": [14.0, 14.4], "predict_first_s": [30.0, 30.1]}
    )
    ack = [
        {
            "case": CASE,
            "measurement": m,
            "commit": B,
            "reason": "faster algorithm",
            "date": "2026-01-02",
        }
        for m in ("fit_first_s", "predict_first_s")
    ]
    text = report.render_latest(rows, reference_commit=A, acknowledged=ack)
    assert C[:7] in text.splitlines()[2]
    section = text.split("## Acknowledged")[1].split("\n## ")[0]
    assert "faster algorithm" in section
    assert "fit_first_s" in section
    assert text.index("## Open flags") < text.index("## Acknowledged")


def test_non_finite_score_flag_reads_as_such() -> None:
    rows = point(A, {"position_error_cm": [12.0, 12.1]}) + point(
        B, {"position_error_cm": [float("nan")] * 2}
    )
    text = report.render_report(rules.compare_point(rows, B), rows)
    line = next(line for line in text.splitlines() if "position_error_cm" in line)
    assert "non-finite" in line
    assert "invariants" not in line


def test_score_that_stopped_being_measured_reads_as_not_measured() -> None:
    rows = point(A, {"position_error_cm": [12.0, 12.1]}) + point(
        B, {"position_error_cm": [None, None]}
    )
    text = report.render_report(rules.compare_point(rows, B), rows)
    line = next(line for line in text.splitlines() if "position_error_cm" in line)
    assert "not measured" in line
    assert "12.00" in line


def test_latest_shows_em_memory_columns_with_null_as_a_dash() -> None:
    rows = point(
        A,
        {"em_device_peak_bytes": [2000 * MIB] * 2, "em_host_peak_bytes": [None, None]},
    )
    text = report.render_latest(rows, reference_commit=None, acknowledged=[])
    header = next(line for line in text.splitlines() if line.startswith("| case"))
    assert "EM host peak (MiB)" in header
    assert "EM device peak (MiB)" in header
    cells = [
        c.strip()
        for c in next(
            row_line
            for row_line in text.splitlines()
            if row_line.startswith(f"| {CASE}")
        )
        .strip("|")
        .split("|")
    ]
    columns = [c.strip() for c in header.strip("|").split("|")]
    assert cells[columns.index("EM device peak (MiB)")] == "2000"
    assert cells[columns.index("EM host peak (MiB)")] == "-"


def test_em_memory_flag_is_reported_in_mib() -> None:
    rows = point(A, {"em_device_peak_bytes": [1000 * MIB] * 2}) + point(
        B, {"em_device_peak_bytes": [1400 * MIB] * 2}
    )
    text = report.render_report(rules.compare_point(rows, B), rows)
    line = next(line for line in text.splitlines() if "em_device_peak_bytes" in line)
    assert "(MiB)" in line
    assert "1400" in line
    assert "worse" in line


def test_a_row_that_belongs_to_no_point_is_listed() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]})
    unplaced = make_row(
        None, commit_date=None, exit_status="error", error="ImportError: broken"
    )
    comparison = rules.compare_point([*rows, unplaced], A)
    text = report.render_report(comparison, [*rows, unplaced])
    line = next(
        line
        for line in text.split("## Not compared")[1].splitlines()
        if "no point" in line
    )
    assert "ImportError: broken" in line
    assert "ImportError: broken" in report.render_latest([*rows, unplaced], None, [])


def test_latest_takes_each_case_from_the_latest_point_that_holds_it() -> None:
    other = {"case": "spine/sorted_spikes_kde", "case_key": "bbbbbbbbbbbb"}
    rows = (
        point(A, {"fit_first_s": [10.0, 10.0]})
        + point(A, {"fit_first_s": [30.0, 30.0]}, **other)
        + point(B, {"fit_first_s": [10.0, 10.0]})
        + point(B, {"fit_first_s": [40.0, 40.0]}, **other)
        + point(C, {"fit_first_s": [11.0, 11.0]})  # a follow-up of one case
    )
    text = report.render_latest(rows, reference_commit=None, acknowledged=[])
    assert C[:7] in text.splitlines()[2]
    table = {
        line.split("|")[1].strip(): line
        for line in text.split("## spine")[1].splitlines()
        if line.startswith("| spine/")
    }
    assert set(table) == {CASE, other["case"]}
    assert f"| {C[:7]} | 11.00 |" in table[CASE]
    assert f"| {B[:7]} | 40.00 |" in table[other["case"]]
    # B's flag on the other case stays open although C does not hold it.
    flags = text.split("## Open flags")[1].split("## Not compared")[0]
    assert other["case"] in flags
    assert f"| {B[:7]} |" in flags


def test_an_acknowledgement_naming_no_recorded_point_is_shown() -> None:
    rows = regressed_rows()
    ack = [
        {
            "case": CASE,
            "measurement": "fit_first_s",
            "commit": "e" * 40,
            "reason": "the commit that caused it",
            "date": "2026-01-02",
        }
    ]
    for text in (
        report.render_report(
            rules.compare_point(rows, B, reference_commit=A, acknowledged=ack), rows
        ),
        report.render_latest(rows, reference_commit=A, acknowledged=ack),
    ):
        section = text.split("## Acknowledgements that match no recorded point")[1]
        assert "eeeeeee" in section
        assert "the commit that caused it" in section


REPORT_PY = Path(report.__file__)


def write_record(directory: Path, rows: list[dict[str, Any]]) -> None:
    (directory / "rows").mkdir(parents=True)
    (directory / "rows" / "points.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (directory / "reference.json").write_text(json.dumps({"commit": A}))


def test_command_rewrites_latest_and_writes_the_report(tmp_path: Path) -> None:
    rows = regressed_rows()
    write_record(tmp_path / "record", rows)
    (tmp_path / "record" / "LATEST.md").write_text("stale\n")
    out = tmp_path / "reports" / "b.md"
    result = subprocess.run(
        [
            sys.executable,
            str(REPORT_PY),
            str(tmp_path / "record"),
            "--commit",
            B[:7],
            "--report-file",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert out.read_text() == report.render_report(comparison, rows)
    assert (tmp_path / "record" / "LATEST.md").read_text() == report.render_latest(
        rows, A, []
    )


def test_command_prints_the_report_without_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = regressed_rows()
    write_record(tmp_path, rows)
    assert report.main([str(tmp_path), "--commit", B]) == 0
    assert capsys.readouterr().out.startswith(f"# Benchmark report: {B[:7]}")


def test_command_with_an_unknown_commit_rewrites_latest_and_exits_non_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = regressed_rows()
    write_record(tmp_path, rows)
    (tmp_path / "LATEST.md").write_text("stale\n")
    assert report.main([str(tmp_path), "--commit", "e" * 40]) == 1
    assert "no rows" in capsys.readouterr().err
    assert (tmp_path / "LATEST.md").read_text() == report.render_latest(rows, A, [])


def test_steps_without_a_target_are_named_per_point_not_as_one_step() -> None:
    rows = [
        *point(A, {"fit_first_s": [10.0, 10.2]}),
        make_steps(
            A,
            [("predict/decode/filter_smoother", 6.0, 2.0)],
            commit_date=DATES[A],
            steps_combined=["discrete_m_step", "filter", "smoother"],
        ),
        *point(B, {"fit_first_s": [14.0, 14.4]}),
        make_steps(
            B,
            [("predict/decode/filter_smoother/filter", 3.0, 1.0)],
            commit_date=DATES[B],
        ),
    ]
    text = report.render_report(rules.compare_point(rows, B), rows)
    assert "one step" not in text
    line = next(line for line in text.splitlines() if "not timed on their own" in line)
    assert f"at {A[:7]}: discrete_m_step, filter, smoother" in line
    assert f"at {B[:7]}" not in line


def test_a_flag_against_previous_and_reference_at_one_commit_is_one_line() -> None:
    rows = point(A, {"fit_first_s": [10.0, 10.1]}) + point(
        B, {"fit_first_s": [12.0, 12.1]}
    )
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert {f.against_role for f in comparison.flags} == {"previous", "reference"}
    text = report.render_report(comparison, rows)
    (line,) = [line for line in text.splitlines() if "| fit_first_s |" in line]
    assert f"previous and reference {A[:7]}" in line

    ack = [
        {
            "case": CASE,
            "measurement": "fit_first_s",
            "commit": B,
            "reason": "slower on purpose",
            "date": "d",
        }
    ]
    comparison = rules.compare_point(rows, B, reference_commit=A, acknowledged=ack)
    text = report.render_report(comparison, rows)
    (line,) = [line for line in text.splitlines() if "slower on purpose" in line]
    assert f"previous and reference {A[:7]}" in line


def test_load_record_names_the_file_with_a_truncated_line(tmp_path: Path) -> None:
    (tmp_path / "rows").mkdir()
    (tmp_path / "rows" / "2026-01-01_aaaaaaa.jsonl").write_text('{"commit": "a"\n')
    with pytest.raises(ValueError, match=r"2026-01-01_aaaaaaa\.jsonl, line 1"):
        report.load_record(tmp_path)


def test_excluded_bins_are_shown_beside_a_flag_and_in_latest() -> None:
    rows = point(
        A, {"position_error_cm": [12.0, 12.1], "position_error_excluded_bins": [0, 0]}
    ) + point(
        B, {"position_error_cm": [30.0, 30.1], "position_error_excluded_bins": [7, 7]}
    )
    text = report.render_report(rules.compare_point(rows, B), rows)
    beside = text.split("Beside the flags")[1].split("##")[0]
    assert "position_error_excluded_bins 0 → 7" in beside
    latest = report.render_latest(rows, reference_commit=None, acknowledged=[])
    latest = latest.split("## spine")[1]
    header = next(line for line in latest.splitlines() if line.startswith("| case"))
    columns = [c.strip() for c in header.strip("|").split("|")]
    row = next(line for line in latest.splitlines() if line.startswith(f"| {CASE}"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[columns.index("position error excluded bins")] == "7"


def test_a_failed_invariant_names_the_failing_check() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    rows[-1].update(
        invariants_ok=False,
        invariants={
            "rows_sum_to_one_max_deviation": 0.2,
            "state_probabilities_in_range": True,
            "nan_outside_off_track": 0,
            "inf_count": 3,
        },
    )
    text = report.render_report(rules.compare_point(rows, B), rows)
    line = next(line for line in text.splitlines() if "| invariants_ok |" in line)
    assert "repetition 1" in line
    assert "rows_sum_to_one_max_deviation 0.2" in line
    assert "inf_count 3" in line


def test_a_changed_recording_is_noted_in_the_report_and_latest() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}, recording_sha256="1" * 64) + point(
        B, {"fit_first_s": [1.0, 1.0]}, recording_sha256="2" * 64
    )
    comparison = rules.compare_point(rows, B, reference_commit=A)
    (note,) = comparison.notes
    assert (note.case, note.against_commit) == (CASE, A)
    for text in (
        report.render_report(comparison, rows),
        report.render_latest(rows, reference_commit=A, acknowledged=[]),
    ):
        section = text.split("## Notes")[1]
        assert "1" * 12 in section
        assert "2" * 12 in section
    same = point(A, {"fit_first_s": [1.0, 1.0]}, recording_sha256="1" * 64) + point(
        B, {"fit_first_s": [1.0, 1.0]}, recording_sha256="1" * 64
    )
    assert rules.compare_point(same, B, reference_commit=A).notes == []


def test_no_previous_point_or_reference_is_said_not_silent() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]})
    text = report.render_report(rules.compare_point(rows, A), rows)
    assert "Previous main point: none. Reference: none." in text


def test_latest_shows_a_case_that_failed_at_its_newest_point_as_failing() -> None:
    """The failed point is not the case's baseline, but LATEST.md shows it."""
    failed = [
        make_row(
            B,
            run_started=f"2026-01-01T00:0{i}:00",
            repetition=i,
            commit_date=DATES[B],
            exit_status="error",
            error="RuntimeError: x",
            fit_first_s=None,
        )
        for i in range(2)
    ]
    rows = [*point(A, {"fit_first_s": [10.0, 10.1]}), *failed]
    text = report.render_latest(rows, None, [])
    assert "repetition 0 (plain) was error: RuntimeError: x" in text
    (line,) = [x for x in text.splitlines() if x.startswith(f"| {CASE} |")]
    assert line.startswith(f"| {CASE} | {B[:7]} | - |")


def test_a_flag_whose_ranges_print_alike_states_the_difference() -> None:
    score = "position_error_cm"
    rows = point(A, {score: [8.0, 8.0]}) + point(B, {score: [8.00001, 8.00002]})
    text = report.render_report(rules.compare_point(rows, B), rows)
    (line,) = [row for row in text.splitlines() if f"| {score} |" in row]
    assert "| 8.00 (differs by 1.0e-05) | 8.00 |" in line


def test_a_flag_whose_ranges_print_differently_states_no_difference() -> None:
    rows = regressed_rows()
    assert "differs by" not in report.render_report(rules.compare_point(rows, B), rows)


def test_points_measured_with_different_runner_code_are_noted_in_one_line() -> None:
    other = {"case": "spine/sorted_spikes_kde", "case_key": "b" * 12}
    times = {"fit_first_s": [1.0, 1.0]}
    rows = [
        row
        for commit, digest in ((A, "1" * 64), (B, "2" * 64))
        for case in ({}, other)
        for row in point(commit, times, runner_sha256=digest, **case)
    ]
    text = report.render_report(rules.compare_point(rows, B, reference_commit=A), rows)
    (line,) = [row for row in text.splitlines() if "runner's code" in row]
    assert line.startswith(f"- {CASE}, spine/sorted_spikes_kde: ")
    same = [{**row, "runner_sha256": "1" * 64} for row in rows]
    assert rules.compare_point(same, B, reference_commit=A).notes == []


def test_only_rows_that_are_compared_give_a_note() -> None:
    times = {"fit_first_s": [1.0, 1.0]}
    later = [f"2026-02-01T00:0{i}:00" for i in range(2)]
    again = point(A, times, runner_sha256="2" * 64, jax="0.10.0")
    again = [{**r, "run_started": t} for r, t in zip(again, later, strict=True)]
    rows = (
        point(A, times, runner_sha256="1" * 64)
        + again
        + point(B, times, runner_sha256="2" * 64, jax="0.10.0")
    )
    assert rules.compare_point(rows, B).notes == []
