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

TESTS = Path(__file__).parent
TOLERANCE_KEYWORDS = {"rtol", "atol", "rel", "abs"}


def _is_nonzero_number(node: ast.expr) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value != 0
    )


def literal_tolerances(source: str) -> list[str]:
    """Each call keyword ``rtol``, ``atol``, ``rel`` or ``abs`` given a nonzero
    number, outside a negated call, as ``"line: keyword=value"``."""
    tree = ast.parse(source)
    negated = {
        id(node.operand)
        for node in ast.walk(tree)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    }
    return [
        f"{node.lineno}: {keyword.arg}={ast.unparse(keyword.value)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and id(node) not in negated
        for keyword in node.keywords
        if keyword.arg in TOLERANCE_KEYWORDS and _is_nonzero_number(keyword.value)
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
    ],
)
def test_literal_tolerances_finds_numbers_given_as_bounds(source, n_found):
    assert len(literal_tolerances(source)) == n_found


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
