import dataclasses
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from record import cases, recordings


def _changed(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, float):
        return value + 1.0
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


@pytest.mark.parametrize(
    "case", [cases.CASES[0], cases.CASES[-1]], ids=lambda c: c.name
)
def test_a_new_field_with_a_default_leaves_the_key_alone(case):
    extended = dataclasses.make_dataclass(
        "Extended",
        [("new_option", int, dataclasses.field(default=0))],
        bases=(cases.Case,),
        frozen=True,
    )
    fields = {
        field.name: getattr(case, field.name) for field in dataclasses.fields(case)
    }
    assert cases.case_key(extended(**fields)) == cases.case_key(case)
    assert cases.case_key(extended(**fields, new_option=1)) != cases.case_key(case)


def test_case_key_is_the_same_in_another_process():
    # Rows from different processes, hosts and days must share a case's key,
    # so the key cannot depend on per-process state such as string hashing.
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); from record import cases; "
        "print('\\n'.join(cases.case_key(case) for case in cases.CASES))"
    )
    keys = [cases.case_key(case) for case in cases.CASES]
    for seed in ("1", "2"):
        other = subprocess.run(
            [sys.executable, "-c", script, str(Path(cases.__file__).parents[1])],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        )
        assert other.stdout.split() == keys
    assert all(re.fullmatch(r"[0-9a-f]{12}", key) for key in keys)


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
