"""The smoother's float32 division is correctly rounded on every platform.

XLA compiles a float32 division for NVIDIA GPUs to an approximate
instruction, off by up to 2 units in the last place, so
``core._divide_correctly_rounded_float32`` scales the operands into
``[1, 2)`` and corrects their quotient with exact residuals
(``core._refine_float32_quotient``). A CPU's division is already correctly
rounded, so on a CPU the correction is checked from quotients perturbed on
purpose; the other tests run on the default backend, on a GPU also against
the approximate division the correction replaces.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core

_corrected = jax.jit(core._divide_correctly_rounded_float32)
_refined = jax.jit(core._refine_float32_quotient)
_dispatched = jax.jit(core._divide_rounded)
_plain = jax.jit(lambda a, b: a / b)

N_PAIRS = 200_000
SMALLEST_NORMAL = np.finfo(np.float32).tiny


def _rounded_quotient(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The float32 nearest ``a / b``: a float64 quotient rounds to it, as
    float64 has more than twice float32's significand bits plus two."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return (a.astype(np.float64) / b.astype(np.float64)).astype(np.float32)


def _assert_correctly_rounded(a: np.ndarray, b: np.ndarray) -> None:
    """The correctly rounded quotient where both operands are finite and
    nonzero and it is normal or infinite; the plain quotient elsewhere. The
    dispatcher gives the correction off the CPU and the plain quotient on it."""
    rounded = _rounded_quotient(a, b)
    applies = (
        np.isfinite(a)
        & np.isfinite(b)
        & (a != 0)
        & (b != 0)
        & (np.abs(rounded) >= SMALLEST_NORMAL)
    )
    corrected = np.asarray(_corrected(a, b))
    plain = np.asarray(_plain(a, b))

    np.testing.assert_array_equal(corrected[applies], rounded[applies])
    np.testing.assert_array_equal(corrected[~applies], plain[~applies])
    np.testing.assert_array_equal(
        np.asarray(_dispatched(a, b)),
        plain if jax.default_backend() == "cpu" else corrected,
    )


def _signed_log_uniform(rng, low, high, n):
    exponent = rng.integers(low, high, n)
    sign = rng.choice([-1.0, 1.0], n)
    return (sign * rng.uniform(1, 2, n) * 2.0**exponent).astype(np.float32)


def _finite_bits(rng, n):
    """Random float32 bit patterns, finite (subnormals and zeros included)."""
    x = rng.integers(0, 2**32, n, dtype=np.uint64).astype(np.uint32).view(np.float32)
    return x[np.isfinite(x)]


def _inverse_modulo_power_of_two(x: np.ndarray) -> np.ndarray:
    """The inverse of odd ``x`` modulo ``2**64`` (Newton's iteration, each
    step doubling the correct low bits from the 3 of ``x`` itself)."""
    x = x.astype(np.uint64)
    inverse = x.copy()
    for _ in range(5):
        inverse *= np.uint64(2) - x * inverse
    return inverse


def _midpoint_significands(midpoint, residual, shift):
    """24-bit significands ``A``, ``B`` with ``A * 2**shift - midpoint * B ==
    residual``, and whether they exist.

    ``midpoint`` is odd in ``(2**24, 2**25)``, so ``midpoint * 2**-shift`` is
    halfway between two float32 values (in ``[1, 2)`` for a ``shift`` of 24,
    ``[1/2, 1)`` for 25), and ``A / B`` misses it by ``residual / (B *
    2**shift)``: with a residual of 1, by as little as a quotient of two
    float32 values can. ``B`` is ``-residual / midpoint`` modulo
    ``2**shift``.
    """
    midpoint, residual, shift = np.broadcast_arrays(
        np.int64(midpoint), np.int64(residual), np.int64(shift)
    )
    modulus = np.int64(1) << shift
    inverse = (
        _inverse_modulo_power_of_two(midpoint) % modulus.astype(np.uint64)
    ).astype(np.int64)
    b = ((-residual) % modulus) * inverse % modulus
    a = (midpoint * b + residual) >> shift
    exists = (b >= 2**23) & (b < 2**24) & (a >= 2**23) & (a < 2**24)
    np.testing.assert_array_equal(
        (a * modulus - midpoint * b)[exists], residual[exists]
    )
    return a, b, exists


def _random_midpoint_significands(rng, n):
    """Quotients in ``[1/2, 2)`` within ``5 * 2**-47`` of a midpoint."""
    shift = rng.choice([24, 25], 4 * n)
    midpoint = rng.integers(2**23, 2**24, 4 * n) * 2 + 1
    residual = rng.choice([-5, -3, -1, 1, 3, 5], 4 * n)
    a, b, exists = _midpoint_significands(midpoint, residual, shift)
    return a[exists][:n], b[exists][:n]


def _boundary_midpoint_significands():
    """Quotients within ``2**-41`` of the midpoints nearest 1: above
    it, where float32 values are ``2**-23`` apart, and below it, where they
    are ``2**-24`` apart."""
    offsets = np.arange(1, 2_000, 2)
    residuals = np.arange(-63, 64, 2)
    found = []
    for midpoints, shift in ((2**24 + offsets, 24), (2**25 - offsets, 25)):
        midpoint, residual = (x.ravel() for x in np.meshgrid(midpoints, residuals))
        a, b, exists = _midpoint_significands(midpoint, residual, shift)
        found.append((a[exists], b[exists]))
    return tuple(np.concatenate(x) for x in zip(*found, strict=True))


SIGNIFICAND_KINDS = ["uniform", "midpoint", "boundary", "hard"]
# Quotients 2**-24 units in the last place from a midpoint.
HARD_SIGNIFICANDS = (np.array([9786713, 15379120]), np.array([8388611, 8388611]))


def _significands(kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Integer significands ``A``, ``B`` in ``[2**23, 2**24)``."""
    rng = np.random.default_rng(SIGNIFICAND_KINDS.index(kind))
    if kind == "uniform":
        return rng.integers(2**23, 2**24, (2, N_PAIRS))
    if kind == "midpoint":
        return _random_midpoint_significands(rng, N_PAIRS)
    if kind == "boundary":
        return _boundary_midpoint_significands()
    return HARD_SIGNIFICANDS


def _float32(significands: np.ndarray, exponents) -> np.ndarray:
    """``significands * 2**(exponents - 23)`` in float32 (exact if normal)."""
    return np.ldexp(significands.astype(np.float64), np.asarray(exponents) - 23).astype(
        np.float32
    )


# Units in the last place to perturb the correctly rounded quotient by: a
# GPU's division is within 2; the refinement tolerates a relative 2**-7.
PERTURBATIONS = [-(2**16), -2, -1, 0, 1, 2, 2**16]


@pytest.mark.parametrize("ulps", PERTURBATIONS)
@pytest.mark.parametrize("kind", SIGNIFICAND_KINDS)
def test_refinement_from_a_perturbed_quotient(kind, ulps):
    """From a quotient off by ``ulps``, the correctly rounded one. On a CPU,
    whose division is correctly rounded, this is what tests the correction."""
    a, b = (_float32(x, 0) for x in _significands(kind))
    expected = _rounded_quotient(a, b)
    approximate = (
        (expected.view(np.uint32).astype(np.int64) + ulps)
        .astype(np.uint32)
        .view(np.float32)
    )
    assert np.all(np.abs(approximate / expected - 1) <= 2.0**-7)

    np.testing.assert_array_equal(np.asarray(_refined(a, b, approximate)), expected)


def test_midpoint_pairs_are_near_midpoints():
    """The constructed quotients are within ``2**-17`` units in the last place
    of a midpoint (a residual of at most 63 over a 24-bit denominator, in
    units of ``2**-24`` of the gap), on both sides of one, and the boundary
    ones on both sides of 1."""
    for kind in ("midpoint", "boundary"):
        a, b = _significands(kind)
        assert a.size > 1_000, kind
        quotient = a.astype(np.float64) / b
        rounded = _rounded_quotient(_float32(a, 0), _float32(b, 0))
        toward = np.nextafter(
            rounded,
            np.where(quotient > rounded, np.float32(np.inf), -np.float32(np.inf)),
        )
        offset = (quotient - rounded) / np.abs(toward.astype(np.float64) - rounded)
        assert np.all(np.abs(np.abs(offset) - 0.5) < 2.0**-17), kind
        assert np.any(offset > 0), kind
        assert np.any(offset < 0), kind
    a, b = _significands("boundary")
    assert np.any(a > b)
    assert np.any(a < b)


def _pairs(kind: str) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(100 + PAIR_KINDS.index(kind))
    if kind == "uniform":
        return (
            rng.uniform(0, 1, N_PAIRS).astype(np.float32),
            rng.uniform(0, 1, N_PAIRS).astype(np.float32),
        )
    if kind == "bits":
        a, b = _finite_bits(rng, N_PAIRS), _finite_bits(rng, N_PAIRS)
        n = min(a.size, b.size)
        return a[:n], b[:n]
    if kind == "equal":
        a = _finite_bits(rng, N_PAIRS)
        return a, a
    if kind == "small":
        # Numerators and denominators from the subnormals to 2**-60, or one
        # of them moderate.
        a = _signed_log_uniform(rng, -149, -60, N_PAIRS)
        b = _signed_log_uniform(rng, -149, -60, N_PAIRS)
        moderate = _signed_log_uniform(rng, -20, 20, N_PAIRS)
        which = rng.integers(0, 3, N_PAIRS)
        return np.where(which == 1, moderate, a), np.where(which == 2, moderate, b)
    # Significands near midpoints, given random signs and exponents, so the
    # quotients are near midpoints in every binade, on both sides of the
    # powers of two.
    a, b = _significands("midpoint" if kind == "midpoint" else "boundary")
    a_exponent = rng.integers(-126, 128, a.size)
    b_exponent = np.clip(a_exponent - rng.integers(-130, 130, a.size), -126, 127)
    sign = rng.choice([-1.0, 1.0], (2, a.size))
    return sign[0] * _float32(a, a_exponent), sign[1] * _float32(b, b_exponent)


PAIR_KINDS = ["uniform", "bits", "equal", "small", "midpoint", "boundary"]


@pytest.mark.parametrize("kind", PAIR_KINDS)
def test_quotients_are_correctly_rounded(kind):
    _assert_correctly_rounded(*_pairs(kind))


def test_hard_pairs_are_correctly_rounded():
    """The hard pairs in every binade of the numerator, either sign, with
    quotients from the subnormals past the largest float32."""
    exponents = np.arange(-126, 128)
    a, b = (np.repeat(x, exponents.size) for x in HARD_SIGNIFICANDS)
    exponents = np.tile(exponents, HARD_SIGNIFICANDS[0].size)
    sign = np.where(exponents % 2, -1.0, 1.0).astype(np.float32)

    _assert_correctly_rounded(
        sign * _float32(a, exponents), _float32(b, -exponents // 2)
    )


def test_a_value_over_itself_is_one():
    """``0.499 / 0.499`` is ``1 - 2**-24`` with a GPU's approximate division."""
    a = np.float32(
        [0.499, 0.60663575, 0.9350724, 0.81585354, 3e-10, 7e20, 1e-33, 1e-40, 3e38]
    )

    np.testing.assert_array_equal(np.asarray(_corrected(a, a)), 1.0)


EDGE_VALUES = np.float32(
    [
        0.0,
        -0.0,
        np.inf,
        -np.inf,
        np.nan,
        2.0**-149,  # smallest subnormal
        1e-39,  # subnormal
        2.0**-127,  # subnormal
        2.0**-126,  # smallest normal
        2.0**-100,
        2.0**-61,
        1e-20,
        0.499,
        1.0,
        3.0,
        2.0**100,
        2.0**126,
        2.0**127,
        np.finfo(np.float32).max,
    ]
)


def test_every_pair_of_edge_values():
    """Zeros, infinities, NaN, subnormal, tiny and huge values, either sign:
    the correctly rounded quotient where it is normal or infinite, else the
    platform's own (NaN where that is NaN)."""
    values = np.concatenate([EDGE_VALUES, -EDGE_VALUES])
    a, b = (x.ravel() for x in np.meshgrid(values, values))

    _assert_correctly_rounded(a, b)


@pytest.mark.skipif(
    jax.default_backend() == "cpu",
    reason="a CPU divides plainly, its float32 division correctly rounded",
)
def test_small_operands_are_divided_correctly_rounded_on_gpu():
    """Off the CPU, ``_divide_rounded`` corrects quotients of numerators and
    denominators down to the subnormals, where the quotient is normal."""
    rng = np.random.default_rng(7)
    a = _signed_log_uniform(rng, -149, -60, N_PAIRS)
    b = _signed_log_uniform(rng, -149, -60, N_PAIRS)
    unit = _signed_log_uniform(rng, -1, 1, N_PAIRS)
    for numerator, denominator in ((a, b), (unit, b), (a, unit)):
        rounded = _rounded_quotient(numerator, denominator)
        normal = np.isfinite(rounded) & (np.abs(rounded) >= SMALLEST_NORMAL)
        assert normal.sum() > N_PAIRS // 4
        np.testing.assert_array_equal(
            np.asarray(_dispatched(numerator, denominator))[normal], rounded[normal]
        )


def test_float64_is_divided_plainly(x64):
    rng = np.random.default_rng(3)
    a = _signed_log_uniform(rng, -40, 40, N_PAIRS).astype(np.float64) * (1 + 1e-12)
    b = _signed_log_uniform(rng, -40, 40, N_PAIRS).astype(np.float64)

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
