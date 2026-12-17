from __future__ import annotations

from typing import Any

import pytest
from record import rules

from tests.benchmarks_record.helpers import MIB, make_movement, make_reps, make_row

A, B, C, D = "a" * 40, "b" * 40, "c" * 40, "d" * 40
DATES = {
    A: "2026-01-01T00:00:00+00:00",
    B: "2026-01-02T00:00:00+00:00",
    C: "2026-01-03T00:00:00+00:00",
    D: "2026-01-04T00:00:00+00:00",
}


def point(
    commit: str, values: dict[str, list[float]], **fields: Any
) -> list[dict[str, Any]]:
    fields.setdefault("commit_date", DATES[commit])
    return make_reps(commit, values, **fields)


def flags_of(
    rows: list[dict[str, Any]], commit: str, reference: str | None = None, **kw: Any
) -> dict[tuple[str, str, str | None], rules.Flag]:
    comparison = rules.compare_point(rows, commit, reference_commit=reference, **kw)
    return {(f.case, f.measurement, f.against_role): f for f in comparison.flags}


CASE = "spine/clusterless_kde"


def test_timing_ranges_that_separate_are_flagged_both_ways() -> None:
    rows = point(A, {"fit_first_s": [10.0, 10.2, 10.1]}) + point(
        B, {"fit_first_s": [12.0, 12.3, 12.1]}
    )
    flag = flags_of(rows, B)[(CASE, "fit_first_s", "previous")]
    assert flag.direction == "worse"
    assert flag.target_range == (12.0, 12.3)
    assert flag.baseline_range == (10.0, 10.2)
    assert (flag.commit, flag.against_commit) == (B, A)

    rows = point(A, {"fit_first_s": [12.0, 12.3, 12.1]}) + point(
        B, {"fit_first_s": [10.0, 10.2, 10.1]}
    )
    assert flags_of(rows, B)[(CASE, "fit_first_s", "previous")].direction == "better"


@pytest.mark.parametrize(
    "new",
    [
        [10.2, 10.5, 10.4],  # touches at one end
        [10.1, 10.6, 10.3],  # overlaps
        [9.0, 9.5, 10.0],  # touches from below
        [10.0, 10.2, 10.1],  # identical
    ],
)
def test_timing_ranges_that_touch_or_overlap_are_not_flagged(new: list[float]) -> None:
    rows = point(A, {"fit_first_s": [10.0, 10.2, 10.1]}) + point(
        B, {"fit_first_s": new}
    )
    assert not any(f.measurement == "fit_first_s" for f in flags_of(rows, B).values())


def test_device_peak_under_one_block_is_not_flagged_but_larger_is() -> None:
    base = {"fit_device_peak_bytes": [1000 * MIB, 1001 * MIB]}
    small = {"fit_device_peak_bytes": [1100 * MIB, 1101 * MIB]}  # gap 99 MiB
    large = {"fit_device_peak_bytes": [1200 * MIB, 1201 * MIB]}  # gap 199 MiB
    rows = point(A, base) + point(B, small)
    assert (CASE, "fit_device_peak_bytes", "previous") not in flags_of(rows, B)
    rows = point(A, base) + point(B, large)
    flag = flags_of(rows, B)[(CASE, "fit_device_peak_bytes", "previous")]
    assert flag.direction == "worse"


def test_host_peak_has_no_block_threshold() -> None:
    rows = point(A, {"fit_host_peak_bytes": [1000 * MIB, 1001 * MIB]}) + point(
        B, {"fit_host_peak_bytes": [1010 * MIB, 1011 * MIB]}
    )
    assert (
        flags_of(rows, B)[(CASE, "fit_host_peak_bytes", "previous")].direction
        == "worse"
    )


def test_null_device_peaks_on_cpu_are_skipped() -> None:
    cpu = {
        "device_kind": "cpu",
        "fit_device_peak_bytes": None,
        "predict_device_peak_bytes": None,
    }
    rows = point(A, {"fit_first_s": [1.0, 1.0]}, **cpu) + point(
        B, {"fit_first_s": [1.0, 1.0]}, **cpu
    )
    comparison = rules.compare_point(rows, B)
    assert comparison.flags == []
    assert comparison.not_compared == []


def test_position_error_change_in_last_digit_is_flagged() -> None:
    same = {"position_error_cm": [12.0, 12.0, 12.0]}
    nudged = {"position_error_cm": [12.000000000000002] * 3}
    rows = point(A, same) + point(B, nudged)
    flag = flags_of(rows, B)[(CASE, "position_error_cm", "previous")]
    assert flag.direction == "worse"
    assert flags_of(point(A, same) + point(B, same), B) == {}


@pytest.mark.parametrize(
    ("gap", "direction"),
    [(-0.15, "worse"), (-0.05, None), (0.05, None), (0.15, "better")],
)
def test_log_likelihood_is_flagged_only_past_its_smallest_gap(
    gap: float, direction: str | None
) -> None:
    score = "heldout_log_likelihood_per_s"
    # The gap is between the ranges, not between their medians.
    near, far = (-4500.0, -4500.3) if gap > 0 else (-4500.0, -4499.7)
    rows = point(A, {score: [near, far]}) + point(B, {score: [near + gap] * 2})
    flag = flags_of(rows, B).get((CASE, score, "previous"))
    assert (flag and flag.direction) == direction


def test_small_log_likelihood_steps_are_flagged_once_they_add_up() -> None:
    score = "heldout_log_likelihood_per_s"
    rows = [
        row
        for commit, value in ((A, -50.0), (B, -50.07), (C, -50.14))
        for row in point(commit, {score: [value, value]})
    ]
    assert list(flags_of(rows, C, reference=A)) == [(CASE, score, "reference")]


def test_score_directions() -> None:
    up = {"heldout_log_likelihood_per_s": [-40.0, -40.5]}
    down = {"heldout_log_likelihood_per_s": [-50.0, -50.5]}
    f = flags_of(point(A, down) + point(B, up), B)
    assert f[(CASE, "heldout_log_likelihood_per_s", "previous")].direction == "better"
    err_up = {"position_error_cm": [15.0, 15.5]}
    err_down = {"position_error_cm": [12.0, 12.5]}
    f = flags_of(point(A, err_down) + point(B, err_up), B)
    assert f[(CASE, "position_error_cm", "previous")].direction == "worse"


def test_non_flagging_measurements_never_flag() -> None:
    rows = point(
        A, {"predict_repeat_s": [1.0, 1.1], "nonlocal_probability_share": [0.1, 0.1]}
    ) + point(
        B, {"predict_repeat_s": [9.0, 9.1], "nonlocal_probability_share": [0.5, 0.5]}
    )
    assert flags_of(rows, B) == {}


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.011, True), (0.01, False), (0.005, False)],
)
def test_movement_flagged_only_above_its_floor(value: float, expected: bool) -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    rows.append(make_movement(B, A, "previous", value, 0.0, floor_state=0.01))
    flags = flags_of(rows, B)
    flag = flags.get((CASE, "state_probability_max_abs", "previous"))
    assert (flag is not None) is expected
    if flag is not None:
        assert flag.direction == "changed"
        assert flag.floor == 0.01
    assert (CASE, "posterior_max_abs", "previous") not in flags


def test_movement_with_zero_floor_flags_any_change() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    rows.append(make_movement(B, A, "previous", 0.0, 1e-12))
    assert (CASE, "posterior_max_abs", "previous") in flags_of(rows, B)


def test_invariant_failure_in_a_plain_row_is_flagged() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    rows[-1]["invariants_ok"] = False
    flag = flags_of(rows, B)[(CASE, "invariants_ok", None)]
    assert flag.direction == "worse"


@pytest.mark.parametrize(
    "field", ["case_key", "method_version", "host", "device_kind", "jax", "x64"]
)
def test_rows_differing_in_one_field_are_refused_naming_it(field: str) -> None:
    other = {
        "case_key": "bbbbbbbbbbbb",
        "method_version": 2,
        "host": "zephyr",
        "device_kind": "cpu",
        "jax": "0.10.0",
        "x64": True,
    }[field]
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(
        B, {"fit_first_s": [5.0, 5.0]}, **{field: other}
    )
    comparison = rules.compare_point(rows, B)
    assert comparison.flags == []
    (refusal,) = [n for n in comparison.not_compared if n.kind == "refused"]
    assert refusal.fields == [field]
    assert field in refusal.reason
    assert refusal.against_commit == A


@pytest.mark.parametrize("field", ["jax", "x64", "host", "device_kind"])
def test_environment_change_names_the_commit_to_record_again(field: str) -> None:
    other = {"jax": "0.10.0", "x64": True, "host": "zephyr", "device_kind": "cpu"}[
        field
    ]
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(
        B, {"fit_first_s": [5.0, 5.0]}, **{field: other}
    )
    (refusal,) = rules.compare_point(rows, B).not_compared
    assert refusal.bridge_commit == A
    assert "record" in refusal.reason
    assert A[:7] in refusal.reason


def test_case_definition_change_does_not_ask_for_environment_bridge() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(
        B, {"fit_first_s": [1.0, 1.0]}, method_version=2
    )
    (refusal,) = rules.compare_point(rows, B).not_compared
    assert refusal.fields == ["method_version"]


def test_rerun_under_new_environment_makes_the_baseline_comparable() -> None:
    old_env = {"jax": "0.9.0"}
    new_env = {"jax": "0.10.0"}
    rows = (
        point(A, {"fit_first_s": [1.0, 1.0]}, **old_env)
        + make_reps(A, {"fit_first_s": [1.0, 1.0]}, commit_date=DATES[A], jax="0.10.0")
        + point(B, {"fit_first_s": [2.0, 2.0]}, **new_env)
    )
    comparison = rules.compare_point(rows, B)
    assert comparison.not_compared == []
    assert [f.direction for f in comparison.flags] == ["worse"]


def test_drift_is_flagged_against_the_reference_only() -> None:
    rows = (
        point(A, {"fit_first_s": [10.0, 10.5]})
        + point(B, {"fit_first_s": [10.4, 11.0]})
        + point(C, {"fit_first_s": [10.9, 11.5]})
        + point(D, {"fit_first_s": [11.3, 12.0]})
    )
    flags = flags_of(rows, D, reference=A)
    assert (CASE, "fit_first_s", "previous") not in flags
    assert flags[(CASE, "fit_first_s", "reference")].direction == "worse"
    assert flags[(CASE, "fit_first_s", "reference")].against_commit == A


def test_acknowledged_change_is_not_flagged_at_the_next_point_but_a_further_one_is() -> (
    None
):
    rows = (
        point(A, {"fit_first_s": [10.0, 10.1]})
        + point(B, {"fit_first_s": [12.0, 12.1]})
        + point(C, {"fit_first_s": [12.0, 12.1]})
        + point(D, {"fit_first_s": [15.0, 15.1]})
    )
    ack = [
        {
            "case": CASE,
            "measurement": "fit_first_s",
            "commit": B[:7],
            "reason": "intended",
            "date": "2026-01-02",
        }
    ]
    # at B itself: open before the acknowledgement, acknowledged after it
    assert (CASE, "fit_first_s", "previous") in flags_of(rows, B, reference=A)
    at_b = rules.compare_point(rows, B, reference_commit=A, acknowledged=ack)
    assert at_b.flags == []
    assert {a.flag.measurement for a in at_b.acknowledged} == {"fit_first_s"}
    assert {a.flag.against_role for a in at_b.acknowledged} == {"previous", "reference"}
    assert at_b.acknowledged[0].reason == "intended"
    # same numbers one point later: nothing, against previous or reference
    assert flags_of(rows[:6], C, reference=A) != {}  # without the ack the drift shows
    assert flags_of(rows[:6], C, reference=A, acknowledged=ack) == {}
    # a further change is flagged against both baselines
    flags = flags_of(rows, D, reference=A, acknowledged=ack)
    assert set(flags) == {
        (CASE, "fit_first_s", "previous"),
        (CASE, "fit_first_s", "reference"),
    }
    assert flags[(CASE, "fit_first_s", "reference")].against_commit == B


def test_acknowledgement_is_per_case_and_measurement() -> None:
    rows = (
        point(A, {"fit_first_s": [10.0, 10.1], "predict_first_s": [20.0, 20.1]})
        + point(B, {"fit_first_s": [12.0, 12.1], "predict_first_s": [25.0, 25.1]})
        + point(C, {"fit_first_s": [12.0, 12.1], "predict_first_s": [25.0, 25.1]})
    )
    ack = [
        {
            "case": CASE,
            "measurement": "fit_first_s",
            "commit": B,
            "reason": "r",
            "date": "d",
        }
    ]
    flags = flags_of(rows, C, reference=A, acknowledged=ack)
    assert set(flags) == {(CASE, "predict_first_s", "reference")}


def test_case_at_one_point_only_is_listed_new_or_missing() -> None:
    rows = (
        point(
            A, {"fit_first_s": [1.0, 1.0]}, case="spine/gone", case_key="111111111111"
        )
        + point(A, {"fit_first_s": [1.0, 1.0]})
        + point(B, {"fit_first_s": [1.0, 1.0]})
        + point(
            B, {"fit_first_s": [1.0, 1.0]}, case="spine/added", case_key="222222222222"
        )
    )
    comparison = rules.compare_point(rows, B)
    kinds = {n.case: n.kind for n in comparison.not_compared}
    assert kinds == {"spine/gone": "missing", "spine/added": "new"}


def test_case_with_an_error_row_or_one_ok_repetition_is_not_compared() -> None:
    errored = point(B, {"fit_first_s": [50.0, 50.0]})
    errored[1].update(exit_status="error", error="ValueError: boom", fit_first_s=None)
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + errored
    comparison = rules.compare_point(rows, B)
    assert comparison.flags == []
    (n,) = comparison.not_compared
    assert n.kind == "too_few"
    assert "1" in n.reason
    (failed,) = comparison.failed_rows
    assert failed["error"] == "ValueError: boom"

    rows = point(A, {"fit_first_s": [1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    (n,) = rules.compare_point(rows, B).not_compared
    assert n.kind == "too_few"
    assert n.against_commit == A


def test_error_and_contaminated_rows_do_not_enter_the_ranges() -> None:
    new = point(B, {"fit_first_s": [10.0, 10.1, 99.0]})
    new[2].update(exit_status="contaminated")
    rows = point(A, {"fit_first_s": [10.0, 10.1]}) + new
    comparison = rules.compare_point(rows, B)
    assert comparison.flags == []
    assert [r["exit_status"] for r in comparison.failed_rows] == ["contaminated"]


def test_branch_point_is_compared_with_main_and_never_a_baseline() -> None:
    branch = {"ref_kind": "branch", "ref_name": "perf/x"}
    rows = (
        point(A, {"fit_first_s": [10.0, 10.1]})
        + point(B, {"fit_first_s": [20.0, 20.1]}, **branch)
        + point(C, {"fit_first_s": [10.0, 10.1]})
    )
    at_branch = rules.compare_point(rows, B, reference_commit=A)
    assert {(f.against_role, f.against_commit) for f in at_branch.flags} == {
        ("previous", A),
        ("reference", A),
    }
    at_c = rules.compare_point(rows, C, reference_commit=A)
    assert at_c.previous_commit == A
    assert at_c.flags == []


def test_branch_point_cannot_be_the_reference() -> None:
    branch = {"ref_kind": "branch", "ref_name": "perf/x"}
    rows = point(A, {"fit_first_s": [10.0, 10.1]}, **branch) + point(
        B, {"fit_first_s": [20.0, 20.1]}
    )
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert comparison.flags == []
    assert comparison.previous_commit is None


def test_a_reference_with_no_main_rows_is_said_not_silent() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(B, {"fit_first_s": [1.0, 1.0]})
    comparison = rules.compare_point(rows, B, reference_commit="e" * 40)
    (note,) = comparison.not_compared
    assert (note.kind, note.against_role) == ("no_baseline", "reference")
    assert "eeeeeee" in note.reason
    assert comparison.reference_commit is None


def test_instrumented_rows_do_not_enter_ranges() -> None:
    from tests.benchmarks_record.helpers import make_steps

    # Were the instrumented row's 1.0 in B's range, it would touch A's and
    # hide the flag.
    instrumented = make_steps(B, [("likelihood", 1.0, 0.1)], commit_date=DATES[B])
    instrumented["fit_first_s"] = 1.0
    rows = (
        point(A, {"fit_first_s": [1.0, 1.0]})
        + point(B, {"fit_first_s": [2.0, 2.0]})
        + [instrumented]
    )
    (flag,) = rules.compare_point(rows, B).flags
    assert (flag.measurement, flag.target_range) == ("fit_first_s", (2.0, 2.0))


def test_parse_jsonl_skips_blank_lines() -> None:
    text = '{"a": 1}\n\n{"a": 2}\n'
    assert rules.parse_jsonl(text) == [{"a": 1}, {"a": 2}]


def test_unknown_commit_is_an_error() -> None:
    with pytest.raises(ValueError, match="no rows"):
        rules.compare_point(point(A, {"fit_first_s": [1.0, 1.0]}), B)


def drift_rows() -> list[dict[str, Any]]:
    return (
        point(A, {"fit_first_s": [10.0, 10.5]})
        + point(B, {"fit_first_s": [10.4, 11.0]})
        + point(C, {"fit_first_s": [10.9, 11.5]})
        + point(D, {"fit_first_s": [11.3, 12.0]})
    )


def drift_ack(commit: str) -> list[dict[str, str]]:
    return [
        {
            "case": CASE,
            "measurement": "fit_first_s",
            "commit": commit,
            "reason": "accepted drift",
            "date": "d",
        }
    ]


def test_drift_acknowledged_at_its_own_point_is_acknowledged_not_lost() -> None:
    comparison = rules.compare_point(
        drift_rows(), D, reference_commit=A, acknowledged=drift_ack(D)
    )
    assert comparison.flags == []
    assert [
        (a.flag.measurement, a.flag.against_role) for a in comparison.acknowledged
    ] == [("fit_first_s", "reference")]


def test_acknowledgements_in_effect_cover_earlier_points_only() -> None:
    rows = drift_rows()
    at_d = rules.compare_point(rows, D, reference_commit=A, acknowledged=drift_ack(B))
    assert [a["commit"] for a in at_d.acknowledgements_in_effect] == [B]
    at_c = rules.compare_point(rows, C, reference_commit=A, acknowledged=drift_ack(D))
    assert at_c.acknowledgements_in_effect == []


def test_reference_in_effect_follows_acknowledgements_before_the_target() -> None:
    rows = drift_rows()
    args = (rows, drift_ack(B), CASE, "fit_first_s")
    assert rules.reference_in_effect(*args, target_commit=A, reference_commit=A) is None
    assert rules.reference_in_effect(*args, target_commit=B, reference_commit=A) == A
    assert rules.reference_in_effect(*args, target_commit=C, reference_commit=A) == B
    other = (rows, drift_ack(B), CASE, "predict_first_s")
    assert rules.reference_in_effect(*other, target_commit=D, reference_commit=A) == A
    assert rules.reference_in_effect(*args, target_commit=D) == B
    assert rules.reference_in_effect(rows, [], CASE, "fit_first_s", D) is None


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize(
    "measurement", ["position_error_cm", "heldout_log_likelihood_per_s"]
)
def test_non_finite_score_in_an_ok_row_is_flagged_worse(
    bad: float, measurement: str
) -> None:
    rows = point(A, {measurement: [12.0, 12.1]}) + point(B, {measurement: [12.0, 12.1]})
    rows[-1][measurement] = bad
    comparison = rules.compare_point(rows, B)
    (flag,) = [f for f in comparison.flags if f.measurement == measurement]
    assert flag.direction == "worse"
    assert flag.against_commit is None
    assert not any(n.kind == "one_sided" for n in comparison.not_compared)


def test_non_finite_score_is_flagged_even_when_the_baseline_is_too() -> None:
    rows = point(A, {"position_error_cm": [float("nan")] * 2}) + point(
        B, {"position_error_cm": [float("nan")] * 2}
    )
    flags = rules.compare_point(rows, B).flags
    assert [f.measurement for f in flags] == ["position_error_cm"]


def test_null_timing_that_the_contract_allows_is_not_flagged() -> None:
    rows = point(A, {"em_first_s": [None, None]}) + point(
        B, {"em_first_s": [None, None]}
    )
    assert rules.compare_point(rows, B).flags == []


NULL_SCORE = {"position_error_cm": [None, None]}


def test_null_score_at_both_points_is_not_a_measurement() -> None:
    rows = point(A, NULL_SCORE) + point(B, NULL_SCORE)
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert comparison.flags == []
    assert comparison.not_compared == []


def test_null_score_at_the_first_point_is_nothing() -> None:
    comparison = rules.compare_point(point(A, NULL_SCORE), A, reference_commit=A)
    assert comparison.flags == []
    assert comparison.not_compared == []


def test_score_that_stopped_being_measured_is_flagged_against_the_baseline() -> None:
    rows = point(A, {"position_error_cm": [12.0, 12.2]}) + point(B, NULL_SCORE)
    comparison = rules.compare_point(rows, B, reference_commit=A)
    flags = {f.against_role: f for f in comparison.flags}
    assert set(flags) == {"previous", "reference"}
    flag = flags["previous"]
    assert (flag.measurement, flag.direction) == ("position_error_cm", "worse")
    assert (flag.against_commit, flag.target_range) == (A, None)
    assert flag.baseline_range == (12.0, 12.2)
    assert comparison.not_compared == []


def test_nan_score_with_a_null_baseline_is_flagged() -> None:
    rows = point(A, NULL_SCORE) + point(B, {"position_error_cm": [float("nan")] * 2})
    flags = rules.compare_point(rows, B, reference_commit=A).flags
    assert [(f.measurement, f.against_commit) for f in flags] == [
        ("position_error_cm", None)
    ]


def test_em_host_peak_is_flagged_without_a_block_threshold() -> None:
    rows = point(A, {"em_host_peak_bytes": [1000 * MIB, 1001 * MIB]}) + point(
        B, {"em_host_peak_bytes": [1010 * MIB, 1011 * MIB]}
    )
    flag = flags_of(rows, B)[(CASE, "em_host_peak_bytes", "previous")]
    assert flag.direction == "worse"


def test_em_device_peak_needs_a_gap_of_one_block() -> None:
    base = {"em_device_peak_bytes": [1000 * MIB, 1001 * MIB]}
    small = {"em_device_peak_bytes": [1100 * MIB, 1101 * MIB]}
    large = {"em_device_peak_bytes": [1200 * MIB, 1201 * MIB]}
    assert (CASE, "em_device_peak_bytes", "previous") not in flags_of(
        point(A, base) + point(B, small), B
    )
    flag = flags_of(point(A, base) + point(B, large), B)[
        (CASE, "em_device_peak_bytes", "previous")
    ]
    assert flag.direction == "worse"


def test_fields_null_on_both_sides_in_an_em_case_give_no_flag_and_no_note() -> None:
    em_case = {
        "fit_first_s": None,
        "fit_host_peak_bytes": None,
        "fit_device_peak_bytes": None,
        "em_first_s": 30.0,
        "em_host_peak_bytes": 2000 * MIB,
        "em_device_peak_bytes": 3000 * MIB,
    }
    rows = make_reps(
        A, {"em_first_s": [30.0, 30.1]}, **{**em_case, "commit_date": DATES[A]}
    ) + make_reps(
        B, {"em_first_s": [30.0, 30.1]}, **{**em_case, "commit_date": DATES[B]}
    )
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert comparison.flags == []
    assert comparison.not_compared == []


def test_timing_null_at_the_target_but_finite_at_the_baseline_is_not_compared() -> None:
    rows = point(A, {"fit_first_s": [10.0, 10.1]}) + point(
        B, {"fit_first_s": [None, None]}
    )
    comparison = rules.compare_point(rows, B)
    assert comparison.flags == []
    (note,) = comparison.not_compared
    assert (note.kind, note.measurement) == ("one_sided", "fit_first_s")


@pytest.mark.parametrize(
    "identity",
    [
        {"commit": None, "commit_date": None, "ref_kind": None, "ref_name": None},
        {"commit": C, "commit_date": None},
        {"commit": C, "commit_date": "2026-01"},
    ],
    ids=["no-identity", "no-date", "bad-date"],
)
def test_a_row_that_belongs_to_no_point_is_listed_not_fatal(
    identity: dict[str, Any],
) -> None:
    rows = point(A, {"fit_first_s": [10.0, 10.1]}) + point(
        B, {"fit_first_s": [12.0, 12.1]}
    )
    unplaced = make_row(
        identity.pop("commit"), exit_status="error", error="ImportError: x", **identity
    )
    comparison = rules.compare_point([*rows, unplaced], B)
    assert comparison.unplaced_rows == [unplaced]
    assert [(f.measurement, f.against_commit) for f in comparison.flags] == [
        ("fit_first_s", A)
    ]
    assert [p.commit for p in rules.build_points([*rows, unplaced])] == [A, B]


OTHER = {"case": "spine/sorted_spikes_kde", "case_key": "bbbbbbbbbbbb"}


def partial_rows() -> list[dict[str, Any]]:
    """A and C hold two cases; B, between them, holds one (a follow-up)."""
    return (
        point(A, {"fit_first_s": [10.0, 10.1]})
        + point(A, {"fit_first_s": [10.0, 10.1]}, **OTHER)
        + point(B, {"fit_first_s": [10.0, 10.1]})
        + point(C, {"fit_first_s": [10.0, 10.1]})
        + point(C, {"fit_first_s": [20.0, 20.1]}, **OTHER)
    )


def test_each_case_is_compared_with_the_latest_point_that_holds_it() -> None:
    comparison = rules.compare_point(partial_rows(), C)
    assert comparison.previous_commit == B
    assert comparison.previous_by_case == {CASE: B, OTHER["case"]: A}
    (flag,) = comparison.flags
    assert (flag.case, flag.direction, flag.against_role, flag.against_commit) == (
        OTHER["case"],
        "worse",
        "previous",
        A,
    )
    assert comparison.not_compared == []


def test_a_point_where_the_case_only_failed_is_not_its_previous() -> None:
    """A full; B, a follow-up where the case only failed; C full."""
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
    rows = (
        point(A, {"fit_first_s": [10.0, 10.1]})
        + failed
        + point(C, {"fit_first_s": [20.0, 20.1]})
    )
    assert rules.previous_in_effect(rows, CASE, C) == A
    comparison = rules.compare_point(rows, C)
    assert comparison.previous_by_case == {CASE: A}
    assert [(f.measurement, f.against_commit) for f in comparison.flags] == [
        ("fit_first_s", A)
    ]


def test_a_row_that_died_before_its_environment_does_not_hide_ok_rows() -> None:
    """Two ok repetitions, then a process killed before it knew its JAX."""
    died = make_row(
        B,
        run_started="2026-01-01T00:09:00",
        repetition=2,
        commit_date=DATES[B],
        exit_status="error",
        error="the process ended before the case finished (killed or crashed)",
        fit_first_s=None,
        host=None,
        jax=None,
        device_kind=None,
        x64=None,
    )
    rows = (
        point(A, {"fit_first_s": [10.0, 10.1]})
        + point(B, {"fit_first_s": [20.0, 20.1]})
        + [died]
    )
    comparison = rules.compare_point(rows, B)
    assert [(f.measurement, f.against_commit) for f in comparison.flags] == [
        ("fit_first_s", A)
    ]
    assert comparison.failed_rows == [died]
    assert all(n.kind != "too_few" for n in comparison.not_compared)


def test_previous_in_effect_is_per_case() -> None:
    rows = partial_rows()
    assert rules.previous_in_effect(rows, OTHER["case"], C) == A
    assert rules.previous_in_effect(rows, CASE, C) == B
    assert rules.previous_in_effect(rows, CASE, A) is None
    with pytest.raises(ValueError, match="no rows"):
        rules.previous_in_effect(rows, CASE, D)


def test_a_case_no_earlier_point_holds_reads_as_new() -> None:
    rows = point(A, {"fit_first_s": [1.0, 1.0]}) + point(
        B, {"fit_first_s": [1.0, 1.0]}, **OTHER
    )
    notes = {n.case: n for n in rules.compare_point(rows, B).not_compared}
    assert notes[OTHER["case"]].kind == "new"
    assert notes[OTHER["case"]].reason.startswith("new")


def test_a_bridged_point_is_compared_in_the_environment_it_shares() -> None:
    """B recorded again under a new JAX: no request to record A again."""
    new_jax = [
        dict(r, run_started=f"2026-02-01T00:0{i}:00")
        for i, r in enumerate(point(B, {"fit_first_s": [1.0, 1.0]}, jax="0.10.0"))
    ]
    rows = (
        point(A, {"fit_first_s": [1.0, 1.0]})
        + point(B, {"fit_first_s": [1.0, 1.0]})
        + new_jax
        + point(C, {"fit_first_s": [2.0, 2.0]}, jax="0.10.0")
    )
    at_b = rules.compare_point(rows, B, reference_commit=A)
    assert at_b.not_compared == []
    assert at_b.flags == []
    at_c = rules.compare_point(rows, C, reference_commit=A)
    assert [(f.against_role, f.against_commit) for f in at_c.flags] == [("previous", B)]
    # The reference has no rows under the new JAX: recording it again is the
    # bridge, and that is all that is asked.
    (refusal,) = at_c.not_compared
    assert (refusal.against_role, refusal.bridge_commit) == ("reference", A)


def three_points() -> list[dict[str, Any]]:
    return (
        point(A, {"fit_first_s": [1.0, 1.0]})
        + point(B, {"fit_first_s": [1.0, 1.0]})
        + point(C, {"fit_first_s": [1.0, 1.0]})
    )


def movement_ack(measurement: str, commit: str) -> list[dict[str, str]]:
    return [
        {
            "case": CASE,
            "measurement": measurement,
            "commit": commit,
            "reason": "output changed on purpose",
            "date": "d",
        }
    ]


def test_movement_against_a_commit_other_than_the_previous_is_listed() -> None:
    rows = [*three_points(), make_movement(C, A, "previous", 0.5, 0.5)]
    comparison = rules.compare_point(rows, C)
    assert comparison.flags == []
    (note,) = comparison.not_compared
    assert (note.kind, note.against_commit) == ("stale_previous", A)
    assert B[:7] in note.reason


def test_one_movement_acknowledgement_moves_the_reference_of_both_numbers() -> None:
    ack = movement_ack("posterior_max_abs", B)
    against_b = [*three_points(), make_movement(C, B, "reference", 0.5, 0.0)]
    comparison = rules.compare_point(against_b, C, reference_commit=A, acknowledged=ack)
    assert not any(n.kind == "stale_reference" for n in comparison.not_compared)
    assert [(f.measurement, f.against_commit) for f in comparison.flags] == [
        ("state_probability_max_abs", B)
    ]
    assert (
        rules.reference_in_effect(
            against_b, ack, CASE, "state_probability_max_abs", C, A
        )
        == B
    )

    against_a = [*three_points(), make_movement(C, A, "reference", 0.5, 0.0)]
    comparison = rules.compare_point(against_a, C, reference_commit=A, acknowledged=ack)
    stale = [n for n in comparison.not_compared if n.kind == "stale_reference"]
    assert len(stale) == 1
    assert comparison.flags == []


def test_one_movement_acknowledgement_accepts_both_flags_at_its_point() -> None:
    rows = [*three_points(), make_movement(C, B, "previous", 0.5, 0.5)]
    ack = movement_ack("state_probability_max_abs", C)
    comparison = rules.compare_point(rows, C, acknowledged=ack)
    assert comparison.flags == []
    assert {a.flag.measurement for a in comparison.acknowledged} == set(rules.MOVEMENT)


def test_an_acknowledgement_naming_no_recorded_point_is_listed() -> None:
    rows = drift_rows()
    unmatched = drift_ack("e" * 40)
    comparison = rules.compare_point(
        rows, D, reference_commit=A, acknowledged=[*drift_ack(B), *unmatched]
    )
    assert comparison.unmatched_acknowledgements == unmatched
    assert [a["commit"] for a in comparison.acknowledgements_in_effect] == [B]


def test_a_truncated_line_names_its_file_and_line() -> None:
    text = '{"a": 1}\n\n{"a": 2, "b"\n'
    with pytest.raises(ValueError, match=r"rows/x\.jsonl, line 3"):
        rules.parse_jsonl(text, "rows/x.jsonl")


def saving(commit: str, **fields: Any) -> list[dict[str, Any]]:
    """Two ok repetitions that saved their decode."""
    return point(commit, {"fit_first_s": [1.0, 1.0]}, saved_output="r.npz", **fields)


def test_outputs_saved_but_never_compared_are_listed() -> None:
    rows = saving(A) + saving(B)
    (note,) = rules.compare_point(rows, B, reference_commit=A).not_compared
    assert (note.kind, note.against_role, note.against_commit) == (
        "no_movement",
        "previous",
        A,
    )
    rows.append(make_movement(B, A, "previous", 0.0, 0.0))
    assert rules.compare_point(rows, B).not_compared == []


def test_missing_movement_against_a_separate_reference_is_listed() -> None:
    rows = [
        *saving(A),
        *saving(B),
        *saving(C),
        make_movement(C, B, "previous", 0.0, 0.0),
    ]
    (note,) = rules.compare_point(rows, C, reference_commit=A).not_compared
    assert (note.kind, note.against_role, note.against_commit) == (
        "no_movement",
        "reference",
        A,
    )


def test_a_refused_comparison_is_not_also_listed_as_missing_movement() -> None:
    rows = saving(A, jax="0.8.0") + saving(B)
    comparison = rules.compare_point(rows, B, reference_commit=A)
    assert [n.kind for n in comparison.not_compared] == ["refused"]
