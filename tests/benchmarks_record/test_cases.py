import dataclasses
import re

import pytest
from record import cases, recordings


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, str):
        return value + "-changed"
    if value is None:
        return 1
    pytest.fail(f"no change rule for {value!r}")


@pytest.mark.parametrize(
    "field", [field.name for field in dataclasses.fields(cases.Case)]
)
@pytest.mark.parametrize(
    "case", [cases.CASES[0], cases.CASES[-1]], ids=lambda c: c.name
)
def test_case_key_changes_when_any_field_changes(case, field):
    changed = dataclasses.replace(case, **{field: _changed(getattr(case, field))})
    assert cases.case_key(changed) != cases.case_key(case)


def test_case_key_does_not_depend_on_list_order():
    forward = {case.name: cases.case_key(case) for case in cases.CASES}
    backward = {case.name: cases.case_key(case) for case in reversed(cases.CASES)}
    assert forward == backward
    assert all(re.fullmatch(r"[0-9a-f]{12}", key) for key in forward.values())


def test_case_names_and_keys_are_unique():
    names = [case.name for case in cases.CASES]
    assert len(set(names)) == len(names)
    assert len({cases.case_key(case) for case in cases.CASES}) == len(names)


def test_only_real_recordings_enter_the_record():
    for case in cases.CASES:
        simulated = case.recording in recordings.SIMULATED
        assert case.in_record is not simulated, case.name
        assert (case.recording_path is None) is simulated, case.name
        assert simulated or case.recording in recordings.LOADERS, case.name
    assert any(not case.in_record for case in cases.CASES)


def test_find_names_the_known_cases():
    case = cases.CASES[0]
    assert cases.find(case.name) is case
    with pytest.raises(KeyError, match="no case"):
        cases.find("no/such-case")
