"""The smoother's float32 division is correctly rounded on every platform.

XLA compiles a float32 division for NVIDIA GPUs to an approximate
instruction, off by up to 2 units in the last place, so
``core._divide_correctly_rounded_float32`` corrects the quotient with exact
residuals. These tests run on the default backend: on a CPU they check the
correction itself (where XLA contracts multiplies and adds into FMAs), on a
GPU also against the approximate division it replaces.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core

_corrected = jax.jit(core._divide_correctly_rounded_float32)
_dispatched = jax.jit(core._divide_rounded)
_plain = jax.jit(lambda a, b: a / b)

N_PAIRS = 200_000


def _rounded_quotient(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The float32 nearest ``a / b``: a float64 quotient rounds to it, as
    float64 has more than twice float32's significand bits plus two."""
    return (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)


def _signed_log_uniform(rng, low, high, n):
    exponent = rng.integers(low, high, n)
    sign = rng.choice([-1.0, 1.0], n)
    return (sign * rng.uniform(1, 2, n) * 2.0**exponent).astype(np.float32)


def _pairs(kind: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(
        ["uniform", "log_uniform", "equal", "midpoint"].index(kind)
    )
    if kind == "uniform":
        return (
            rng.uniform(0, 1, N_PAIRS).astype(np.float32),
            rng.uniform(0, 1, N_PAIRS).astype(np.float32),
        )
    if kind == "log_uniform":
        # Numerator, denominator and quotient within the corrected range.
        return (
            _signed_log_uniform(rng, -40, 40, N_PAIRS),
            _signed_log_uniform(rng, -40, 40, N_PAIRS),
        )
    if kind == "equal":
        a = rng.uniform(0, 1, N_PAIRS).astype(np.float32)
        return a, a
    # A numerator that rounds the product of a midpoint between two floats
    # and the denominator: the quotient is within a few units of 2**-48 of
    # the midpoint, where an approximate quotient rounds either way.
    quotient = _signed_log_uniform(rng, -20, 20, N_PAIRS)
    midpoint = quotient.astype(np.float64) + np.spacing(np.abs(quotient)) / 2
    b = _signed_log_uniform(rng, -20, 20, N_PAIRS)
    return (midpoint * b).astype(np.float32), b


@pytest.mark.parametrize("kind", ["uniform", "log_uniform", "equal", "midpoint"])
def test_quotients_are_correctly_rounded(kind):
    a, b = _pairs(kind)

    np.testing.assert_array_equal(np.asarray(_corrected(a, b)), _rounded_quotient(a, b))
    np.testing.assert_array_equal(
        np.asarray(_dispatched(a, b)), _rounded_quotient(a, b)
    )


def test_a_value_over_itself_is_one():
    """``0.499 / 0.499`` is ``1 - 2**-24`` with a GPU's approximate division."""
    a = np.float32([0.499, 0.60663575, 0.9350724, 0.81585354, 3e-10, 7e20])

    np.testing.assert_array_equal(np.asarray(_corrected(a, a)), 1.0)


EDGE_VALUES = np.float32(
    [
        0.0,
        -0.0,
        np.inf,
        -np.inf,
        np.nan,
        1e-45,  # subnormal
        1e-39,  # subnormal
        2.0**-100,
        2.0**-61,
        2.0**-60,
        1e-20,
        0.499,
        1.0,
        3.0,
        2.0**100,
        2.0**126,
        np.finfo(np.float32).max,
    ]
)


def test_outside_its_range_it_is_the_plain_quotient():
    """Every pair of zeros, infinities, NaN, subnormal, tiny and huge values,
    either sign: inside the range the correctly rounded quotient, outside it
    the platform's own (NaN where that is NaN)."""
    values = np.concatenate([EDGE_VALUES, -EDGE_VALUES])
    a, b = (x.ravel() for x in np.meshgrid(values, values))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        quotient = np.abs(a.astype(np.float64) / b.astype(np.float64))
        expected = _rounded_quotient(a, b)
    in_range = (
        (np.abs(a) >= 2.0**-60)
        & (np.abs(a) < 2.0**126)
        & (np.abs(b) >= 2.0**-100)
        & np.isfinite(b)
        & (quotient >= 2.0**-100)
        & (quotient < 2.0**126)
    )

    corrected = np.asarray(_corrected(a, b))

    np.testing.assert_array_equal(corrected[in_range], expected[in_range])
    np.testing.assert_array_equal(
        corrected[~in_range], np.asarray(_plain(a, b))[~in_range]
    )


def test_float64_is_divided_plainly(x64):
    a, b = _pairs("log_uniform")
    a, b = a.astype(np.float64) * (1 + 1e-12), b.astype(np.float64)

    quotient = core._divide_rounded(jnp.asarray(a), jnp.asarray(b))

    assert quotient.dtype == jnp.float64
    np.testing.assert_array_equal(np.asarray(quotient), np.asarray(_plain(a, b)))


def test_derivative_is_that_of_the_plain_quotient():
    a, b = jnp.float32(0.499), jnp.float32(0.3)

    derivative = jax.grad(core._divide_correctly_rounded_float32, argnums=(0, 1))(a, b)
    plain = jax.grad(lambda a, b: a / b, argnums=(0, 1))(a, b)

    np.testing.assert_allclose(derivative, plain, rtol=1e-6)


@pytest.mark.parametrize("pair_statistics", [False, True])
def test_smoother_with_the_correction_is_the_correctly_rounded_smoother(
    monkeypatch, pair_statistics
):
    """The smoother's ratio goes through ``_divide_rounded``. With the
    correction forced, the smoother on CPU is bit-identical to one that
    divides with the correctly rounded quotient computed on the host: so
    the correction survives XLA's fusion of the smoother step and its FMA
    contraction, and the step reads no other quotient. On a GPU two
    compilations of one smoother can already round its sums differently
    (autotuned reduction emitters), so there only the ratio's path is
    checked; ``test_smoother_state_drift`` checks the GPU's results."""
    rng = np.random.default_rng(0)
    n_bins, n_time = 12, 40
    state_ind = np.repeat([0, 1], n_bins // 2)
    continuous = rng.uniform(0.1, 1, (n_bins, n_bins)).astype(np.float32)
    discrete = np.array([[0.9, 0.1], [0.2, 0.8]], np.float32)
    joint = continuous * discrete[state_ind][:, state_ind]
    joint /= joint.sum(axis=1, keepdims=True)
    operator = core._StationaryTransition(jnp.asarray(joint), jnp.asarray(state_ind), 2)
    (_, predicted_next), (filtered, predicted, _) = core._filter_scan(
        jnp.full(n_bins, 1 / n_bins, jnp.float32),
        0.0,
        jnp.asarray(rng.normal(size=(n_time, n_bins)).astype(np.float32)),
        None,
        operator,
        keep_rows=True,
    )

    def smooth():
        return jax.jit(
            lambda: core._smoother_scan(
                filtered,
                predicted,
                None,
                operator,
                filtered[-1],
                predicted_next,
                jnp.arange(n_time),
                n_time,
                pair_statistics=pair_statistics,
            )
        )()

    def rounded_on_host(a, b):
        # A quotient past the float32 range rounds to infinity, as a division.
        with np.errstate(over="ignore"):
            return _rounded_quotient(np.asarray(a), np.asarray(b))

    traced = []

    def host_quotient(a, b):
        traced.append(a.shape)
        return jax.pure_callback(
            rounded_on_host,
            jax.ShapeDtypeStruct(a.shape, jnp.float32),
            a,
            b,
        )

    monkeypatch.setattr(core, "_divide_rounded", core._divide_correctly_rounded_float32)
    corrected = smooth()
    monkeypatch.setattr(core, "_divide_rounded", host_quotient)
    reference = smooth()

    assert traced, "the smoother's ratio does not go through _divide_rounded"
    if jax.default_backend() != "cpu":
        return
    for got, expected in zip(
        jax.tree.leaves(corrected), jax.tree.leaves(reference), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
