"""Closeness checks in tests/ state their bounds by name.

A tolerance written as a number at the call does not say why it has that
value; the named bounds in ``tests/conftest.py``, and module constants whose
comments give the measured error, do. Two literal forms are allowed: zero
(``rtol=0`` beside a named ``atol`` makes the check absolute), and any number
in a negated check (``assert not np.allclose(...)``), which states how far
apart two results must be rather than how close.
"""

import ast
from pathlib import Path

import pytest

from tests import conftest

TESTS = Path(__file__).parent
TOLERANCE_KEYWORDS = {"rtol", "atol", "rel", "abs"}
# Tolerances passed by position: the argument's index and the keyword it fills.
POSITIONAL_TOLERANCES = {
    "assert_allclose": {2: "rtol", 3: "atol"},
    "allclose": {2: "rtol", 3: "atol"},
    "isclose": {2: "rtol", 3: "atol"},
    "approx": {1: "rel", 2: "abs"},
}
# Derived bounds whose ``limit`` keyword is a tolerance too.
LIMITED_BOUNDS = {"scaled", "conditioned"}


def _is_nonzero_number(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value != 0
    )


def _called_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _tolerance_arguments(call: ast.Call) -> list[tuple[str, ast.expr]]:
    name = _called_name(call)
    by_position = [
        (keyword, call.args[index])
        for index, keyword in POSITIONAL_TOLERANCES.get(name, {}).items()
        if index < len(call.args)
    ]
    by_keyword = [
        (keyword.arg, keyword.value)
        for keyword in call.keywords
        if keyword.arg in TOLERANCE_KEYWORDS
        or (keyword.arg == "limit" and name in LIMITED_BOUNDS)
    ]
    return by_position + by_keyword


def literal_tolerances(source: str) -> list[str]:
    """Each tolerance given a nonzero number, outside a negated call, as
    ``"line: keyword=value"``: the keywords ``rtol``, ``atol``, ``rel`` and
    ``abs``, the same tolerances passed by position to ``assert_allclose``,
    ``allclose``, ``isclose`` and ``approx``, and the ``limit`` of ``scaled``
    and ``conditioned``."""
    tree = ast.parse(source)
    negated = {
        id(node.operand)
        for node in ast.walk(tree)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    }
    return [
        f"{node.lineno}: {keyword}={ast.unparse(value)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and id(node) not in negated
        for keyword, value in _tolerance_arguments(node)
        if _is_nonzero_number(value)
    ]


@pytest.mark.parametrize(
    ("source", "n_found"),
    [
        ("np.testing.assert_allclose(a, b, atol=1e-6)", 1),
        ("np.testing.assert_allclose(a, b, rtol=1e-5, atol=-1e-7)", 2),
        ("assert x == pytest.approx(1.0, rel=1e-6)", 1),
        ("assert np.isclose(a, b, rtol=1e-3).any()", 1),
        ("np.testing.assert_allclose(a, b, rtol=0, atol=BOUND)", 0),
        ("np.testing.assert_allclose(a, b, **FLOAT32_ROUNDING)", 0),
        ("assert not np.allclose(a, b, rtol=1e-3)", 0),
        ("np.testing.assert_allclose(a, b, 0.1, 0.1)", 2),
        ("np.testing.assert_allclose(a, b, 0, BOUND)", 0),
        ("assert jnp.allclose(a, b, 1e-5)", 1),
        ("assert np.isclose(a, b, 1e-5, 1e-8).all()", 2),
        ("assert x == pytest.approx(1.0, 1e-6, 1e-12)", 2),
        ("assert x == approx(1.0, FLOAT64_ROUNDING)", 0),
        ("assert not np.allclose(a, b, 1e-3)", 0),
        ("scaled(n, np.float64, scale, limit=1e-8)", 1),
        ("conditioned(kappa, np.float64, limit=LIMIT)", 0),
        ("quad(f, 0.0, 1.0, limit=200)", 0),
    ],
)
def test_literal_tolerances_finds_numbers_given_as_bounds(source, n_found):
    assert len(literal_tolerances(source)) == n_found


def test_row_sum_bound_does_not_follow_a_loosened_scaling(monkeypatch):
    """The bound is derived from the package's stopping tolerance, up to a limit
    set by the tests."""
    assert conftest.uniform_density_scaling()["atol"] <= conftest.UNIFORM_DENSITY_LIMIT
    monkeypatch.setattr(
        conftest, "_UNIFORM_DENSITY_TOLERANCE", conftest.UNIFORM_DENSITY_LIMIT
    )
    with pytest.raises(AssertionError, match="exceeds the limit"):
        conftest.uniform_density_scaling()


def test_tests_name_their_tolerances():
    found = [
        f"{path.relative_to(TESTS)}:{hit}"
        for path in sorted(TESTS.rglob("*.py"))
        for hit in literal_tolerances(path.read_text())
    ]
    assert not found, (
        "Name these bounds (tests/conftest.py, or a module constant whose "
        "comment gives the measured error):\n" + "\n".join(found)
    )
