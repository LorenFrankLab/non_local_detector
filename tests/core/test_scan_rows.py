"""The unrolled scan of the dense passes writes its leftover rows in place."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.transition_operators import BlockTransitionOperator, DenseBlock

N_BINS = 5


def _step(carry, row):
    """A step with the filter's structure: tuple carry, None among the leaves.

    Integer arithmetic, so the outputs do not depend on how the step is
    compiled, only on the order of the rows.
    """
    total, state = carry
    values, weight, index = row
    assert weight is None
    state = (3 * state + values + index) % 1009
    return (total + state.sum(), state), (state, None, state.max())


def _inputs(n_rows):
    values = np.random.default_rng(0).integers(0, 1009, size=(n_rows, N_BINS))
    # The carried total starts as a Python float, as the filter's evidence does.
    return (0.0, jnp.zeros(N_BINS, jnp.int32)), (
        jnp.asarray(values, jnp.int32),
        None,
        jnp.arange(n_rows, dtype=jnp.int32),
    )


def _assert_leaves_match(actual, expected, *, dtype=None, rtol=0.0):
    """Leaf by leaf, ``expected``'s values, and its dtype or ``dtype``."""
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == (e.dtype if dtype is None else dtype)
        np.testing.assert_allclose(np.asarray(a), np.asarray(e), rtol=rtol, atol=0)


def _promotion_model(rng, n_rows):
    """A float64 transition between ``N_BINS`` bins in two discrete states."""
    transition = rng.random((N_BINS, N_BINS))
    transition /= transition.sum(axis=1, keepdims=True)
    state_ind = jnp.asarray([0, 0, 1, 1, 1])
    discrete = jnp.full((n_rows, 2, 2), 0.5)
    return jnp.asarray(transition), state_ind, discrete


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n_rows", [1, 7, 8, 9, 15, 16, 17, 31], ids=lambda n: f"{n}-rows"
)
def test_matches_lax_scan(n_rows, reverse):
    """Same carry and stacked outputs as ``lax.scan`` at the same unroll."""
    init, xs = _inputs(n_rows)
    expected = jax.lax.scan(
        _step, init, xs, reverse=reverse, unroll=core._HMM_SCAN_UNROLL
    )
    actual = core._scan_rows(_step, init, xs, reverse=reverse)

    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    _assert_leaves_match(actual, expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_matches_lax_scan_in_64_bit_mode(reverse, x64):
    """The carried start row has the default integer type in either mode."""
    values = jnp.asarray(np.random.default_rng(0).normal(size=(17, N_BINS)))
    assert values.dtype == jnp.float64

    def step(total, row):
        total = total + row.sum()
        return total, row * total

    expected = jax.lax.scan(
        step, 0.0, values, reverse=reverse, unroll=core._HMM_SCAN_UNROLL
    )
    actual = core._scan_rows(step, 0.0, values, reverse=reverse)

    _assert_leaves_match(actual, expected, rtol=1e-12)


def _lagging_step(carry, row):
    """A step whose carried total follows the state it is given, as the filter's does.

    The row promotes the state, and the total is promoted by the incoming
    state one step later; both per-row outputs are the incoming carry.
    """
    total, state = carry
    return (total + state.sum(), 0.5 * state + row), (state, total)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_rows", [0, 1, 8, 9], ids=lambda n: f"{n}-rows")
def test_carry_leaves_that_promote_each_other_settle(n_rows, reverse, x64):
    """Every carry leaf, and an output that returns the carry, takes the settled dtype.

    A float32 state for float64 rows, and a total that starts as a Python
    float: with no rows, fewer than one trip, whole trips, and leftover rows.
    """
    values = jnp.asarray(np.random.default_rng(0).normal(size=(n_rows, N_BINS)))
    init = (0.0, jnp.ones(N_BINS, jnp.float32))

    expected = jax.lax.scan(
        _lagging_step,
        (jnp.zeros(()), jnp.ones(N_BINS)),
        values,
        reverse=reverse,
        unroll=core._HMM_SCAN_UNROLL,
    )
    actual = core._scan_rows(_lagging_step, init, values, reverse=reverse)

    _assert_leaves_match(actual, expected, dtype=jnp.float64, rtol=1e-12)


def _weak_total_step(total, row):
    return total + 1.0, total + row


def _weak_pair_step(carry, row):
    return (carry[0] + 1.0, carry[0] + carry[1] + row), carry[1]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_rows", [0, 1, 8, 9], ids=lambda n: f"{n}-rows")
@pytest.mark.parametrize(
    ("step", "init"),
    [
        pytest.param(_weak_total_step, lambda: 0.0, id="python float"),
        pytest.param(
            _weak_pair_step,
            lambda: (jnp.add(0.0, 0.0), jnp.ones(N_BINS, jnp.float32)),
            id="weakly typed array",
        ),
    ],
)
def test_weakly_typed_carries_keep_the_types_of_lax_scan(
    step, init, n_rows, reverse, x64
):
    """A carry leaf that is a Python number or a weakly typed array stays weak,
    as in ``lax.scan``: float32 rows then give float32 outputs, with no rows,
    fewer than one trip, whole trips, and leftover rows."""
    values = jnp.asarray(
        np.random.default_rng(0).normal(size=(n_rows, N_BINS)), jnp.float32
    )
    expected = jax.lax.scan(step, init(), values, reverse=reverse)
    actual = core._scan_rows(step, init(), values, reverse=reverse)

    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert (a.dtype, a.weak_type) == (e.dtype, e.weak_type)
        np.testing.assert_array_equal(np.asarray(a), np.asarray(e))


@pytest.mark.parametrize("n_rows", [0, 1, 8, 9], ids=lambda n: f"{n}-rows")
def test_promoted_evidence_is_rounded_only_to_its_final_dtype(n_rows, x64):
    """Evidence that starts as a Python float is not rounded to float32 on its
    way to float64: a float32 start whose float64 transition promotes the
    carry keeps a start of -16777217, which float32 rounds by 1."""
    operator = core._StationaryTransition(
        jnp.eye(N_BINS, dtype=jnp.float64), jnp.zeros(N_BINS, jnp.int32), 1
    )

    def evidence(start):
        (total, _), _ = core._filter_scan(
            jnp.full(N_BINS, 1 / N_BINS, jnp.float32),
            start,
            jnp.zeros((n_rows, N_BINS), jnp.float32),
            None,
            operator,
            keep_rows=False,
            keep_predictive=False,
        )
        assert total.dtype == jnp.float64
        return float(total)

    # The rows add log normalizers of about 1e-8 (float32 1 / N_BINS).
    assert abs(evidence(-16777217.0) - (-16777217.0 + evidence(0.0))) < 1e-6


@pytest.mark.parametrize("likelihood_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n_rows", [1, 8, 9], ids=lambda n: f"{n}-rows")
def test_filters_promote_a_float32_start_with_a_float64_transition(
    n_rows, likelihood_dtype, x64
):
    """The filters return the promoted dtype with and without leftover rows.

    Every result is checked: the evidence total is the carry leaf that takes
    its dtype from the predicted row it is given.
    """
    rng = np.random.default_rng(0)
    transition, state_ind, discrete = _promotion_model(rng, n_rows)
    log_likelihoods = rng.normal(size=(n_rows, N_BINS)).astype(likelihood_dtype)
    initial = np.full(N_BINS, 1 / N_BINS, np.float32)

    def run(initial, log_likelihoods):
        return (
            core.filter(initial, transition, log_likelihoods),
            core.filter_covariate_dependent(
                initial, discrete, transition, state_ind, log_likelihoods
            ),
        )

    mixed = run(jnp.asarray(initial), jnp.asarray(log_likelihoods))
    expected = run(
        jnp.asarray(initial, jnp.float64), jnp.asarray(log_likelihoods, jnp.float64)
    )

    # A float32 likelihood is shifted in float32 before it is promoted.
    rtol = 1e-12 if likelihood_dtype is np.float64 else 1e-6
    _assert_leaves_match(mixed, expected, dtype=jnp.float64, rtol=rtol)


@pytest.mark.parametrize("n_rows", [1, 8, 9], ids=lambda n: f"{n}-rows")
def test_smoothers_promote_float32_rows_with_a_float64_transition(n_rows, x64):
    """The smoothed rows take the promoted dtype with and without leftover rows."""
    rng = np.random.default_rng(0)
    transition, state_ind, discrete = _promotion_model(rng, n_rows)
    filtered = rng.random((n_rows, N_BINS)).astype(np.float32)
    filtered /= filtered.sum(axis=1, keepdims=True)

    def run(rows):
        return (
            core.smoother(transition, rows),
            core.smoother_covariate_dependent(discrete, transition, state_ind, rows),
        )

    mixed = run(jnp.asarray(filtered))
    wanted = run(jnp.asarray(filtered, jnp.float64))
    _assert_leaves_match(mixed, wanted, dtype=jnp.float64, rtol=1e-12)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_rows", [9, 16, 17], ids=lambda n: f"{n}-rows")
def test_inputs_of_different_lengths_are_refused(n_rows, reverse):
    """A shorter input raises, as in ``lax.scan``, instead of reusing its rows."""
    init, (values, weight, index) = _inputs(n_rows)
    with pytest.raises(ValueError, match="leading axis sizes"):
        core._scan_rows(_step, init, (values, weight, index[:-1]), reverse=reverse)


def test_jitted_covariate_filter_refuses_a_short_transition_series():
    """Under ``jit`` the wrapper skips its shape checks; the scan must still refuse.

    With one discrete transition fewer than likelihood rows, reading past the
    end of the series would reuse its last row and return a wrong posterior.
    """
    n_time, n_states, bins_per_state = 9, 2, 3
    n_bins = n_states * bins_per_state
    state_ind = np.repeat(np.arange(n_states), bins_per_state)
    continuous = np.full((n_bins, n_bins), 1 / n_bins, np.float32)
    discrete = np.full((n_time - 1, n_states, n_states), 1 / n_states, np.float32)
    log_likelihoods = np.zeros((n_time, n_bins), np.float32)
    initial = np.full(n_bins, 1 / n_bins, np.float32)

    with pytest.raises(ValueError, match="leading axis sizes"):
        jax.jit(core.filter_covariate_dependent)(
            initial, discrete, continuous, state_ind, log_likelihoods
        )


def _smooth_step(carry, row):
    """A differentiable step with a carried total and two per-row outputs."""
    total, state = carry
    values, scale = row
    state = jnp.tanh(state + values) * scale
    return (total + state.sum(), state), (state, state.max())


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_rows", [9, 17, 31], ids=lambda n: f"{n}-rows")
def test_reverse_mode_gradient_matches_lax_scan(n_rows, reverse):
    """The leftover-row path is reverse-differentiable, like ``lax.scan``."""
    rng = np.random.default_rng(0)
    values = jnp.asarray(rng.normal(size=(n_rows, N_BINS)), jnp.float32)
    scale = jnp.asarray(1 + rng.random(n_rows), jnp.float32)

    def loss(scan, values, scale):
        (total, state), (states, peaks) = scan(
            _smooth_step, (0.0, jnp.zeros(N_BINS, jnp.float32)), (values, scale)
        )
        return total + state.sum() + (states**2).sum() + peaks.sum()

    def lax_scan(step, init, xs):
        return jax.lax.scan(
            step, init, xs, reverse=reverse, unroll=core._HMM_SCAN_UNROLL
        )

    def scan_rows(step, init, xs):
        return core._scan_rows(step, init, xs, reverse=reverse)

    expected = jax.grad(lambda *args: loss(lax_scan, *args), argnums=(0, 1))(
        values, scale
    )
    actual = jax.grad(lambda *args: loss(scan_rows, *args), argnums=(0, 1))(
        values, scale
    )
    for a, e in zip(actual, expected, strict=True):
        # Float32 sums of the same terms in another order: equal to rounding
        # at the gradient's scale, not entry by entry.
        scale_of_gradient = float(np.abs(np.asarray(e)).max())
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(e), rtol=0, atol=1e-5 * scale_of_gradient
        )


@pytest.mark.parametrize("n_rows", [8, 17], ids=lambda n: f"{n}-rows")
def test_filter_evidence_gradient_is_the_smoothed_posterior(n_rows):
    """``d log Z / d ll[t, s] = p(s_t = s | y)`` on a row count with leftovers.

    Reverse-mode differentiation through the whole filter, checked against
    the smoother, which shares none of the differentiation machinery.
    """
    rng = np.random.default_rng(1)
    n_bins = 6
    transition = rng.random((n_bins, n_bins)).astype(np.float32)
    transition /= transition.sum(axis=1, keepdims=True)
    initial = jnp.full(n_bins, 1 / n_bins, jnp.float32)
    log_likelihoods = jnp.asarray(rng.normal(size=(n_rows, n_bins)), jnp.float32)

    gradient = jax.grad(lambda ll: core._filter_jit(initial, transition, ll)[0][0])(
        log_likelihoods
    )

    _, (filtered, _, _) = core._filter_jit(initial, transition, log_likelihoods)
    smoothed = core._smoother_jit(transition, filtered)
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(smoothed), rtol=0, atol=1e-5
    )


def _filter_workspace(n_rows: int) -> int:
    """Compiled workspace, in bytes, of the filter over ``n_rows`` rows."""
    n_bins = 64
    compiled = (
        core._filter_jit.lower(
            initial_distribution=jax.ShapeDtypeStruct((n_bins,), jnp.float32),
            transition_matrix=jax.ShapeDtypeStruct((n_bins, n_bins), jnp.float32),
            log_likelihoods=jax.ShapeDtypeStruct((n_rows, n_bins), jnp.float32),
        )
        .compile()
        .memory_analysis()
    )
    return int(compiled.temp_size_in_bytes)


def _smoother_workspace(n_rows: int) -> int:
    """Compiled workspace, in bytes, of the smoother over ``n_rows`` rows."""
    n_bins = 64
    compiled = (
        core._smoother_jit.lower(
            transition_matrix=jax.ShapeDtypeStruct((n_bins, n_bins), jnp.float32),
            filtered_probs=jax.ShapeDtypeStruct((n_rows, n_bins), jnp.float32),
            initial=jax.ShapeDtypeStruct((n_bins,), jnp.float32),
            ind=jax.ShapeDtypeStruct((n_rows,), jnp.int32),
            n_time=n_rows,
        )
        .compile()
        .memory_analysis()
    )
    return int(compiled.temp_size_in_bytes)


def _block_smoother_workspace(n_rows: int) -> int:
    """As ``_smoother_workspace``, for an operator predicted a block at a time."""
    n_bins = 64
    matrix = np.full((n_bins, n_bins), 1 / n_bins)
    operator = BlockTransitionOperator(
        ((DenseBlock(matrix),),), (n_bins,), np.ones((1, 1))
    )
    assert operator.vmappable_forward

    def smooth(filtered):
        return core._smoother_scan(
            filtered, None, operator, filtered[-1], jnp.arange(n_rows), n_rows
        )[1]

    compiled = (
        jax.jit(smooth)
        .lower(jax.ShapeDtypeStruct((n_rows, n_bins), jnp.float32))
        .compile()
        .memory_analysis()
    )
    return int(compiled.temp_size_in_bytes)


@pytest.mark.slow
@pytest.mark.parametrize("workspace", [_filter_workspace, _smoother_workspace])
def test_leftover_rows_do_not_copy_the_outputs(workspace):
    """A row count off a multiple of the unroll costs no posterior-sized copy.

    ``lax.scan`` concatenates its leftover rows onto the stacked outputs: one
    more (n_rows, n_state_bins) array of workspace per pass, two in the
    smoother, whose two branches each hold one.
    """
    n_rows = 16_384
    assert n_rows % core._HMM_SCAN_UNROLL == 0
    posterior_bytes = n_rows * 64 * 4
    extra = workspace(n_rows + 1) - workspace(n_rows)
    assert extra < 0.25 * posterior_bytes, f"{extra / posterior_bytes:.2f} posteriors"


BLOCK = core._SMOOTHER_BLOCK_ROWS
BLOCK_SIZES = [1, 7, BLOCK - 1, BLOCK, BLOCK + 1, BLOCK + 9, 2 * BLOCK, 2 * BLOCK + 77]


def _block_step(carry, row):
    """As ``_step``, with one more per-row input that ``_prepare`` supplies."""
    total, state = carry
    _, weight, index, mixed = row
    assert weight is None
    state = (3 * state + mixed + index) % 1009
    return (total + state.sum(), state), (state, None, state.max())


def _prepare(block):
    """Add an input computed from a whole block of rows at once."""
    values, weight, index = block
    return values, weight, index, (2 * values + index[:, None]) % 1009


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("n_rows", BLOCK_SIZES, ids=lambda n: f"{n}-rows")
def test_block_scan_matches_lax_scan_over_prepared_rows(n_rows, reverse):
    """Same carry and outputs as ``lax.scan`` over all rows prepared at once."""
    init, xs = _inputs(n_rows)
    expected = jax.lax.scan(
        _block_step, init, _prepare(xs), reverse=reverse, unroll=core._HMM_SCAN_UNROLL
    )
    actual = core._scan_row_blocks(_block_step, init, xs, _prepare, reverse=reverse)

    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == e.dtype
        np.testing.assert_array_equal(np.asarray(a), np.asarray(e))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n_rows", [BLOCK - 15, 2 * BLOCK + 5], ids=lambda n: f"{n}-rows"
)
def test_block_scan_matches_lax_scan_in_64_bit_mode(n_rows, reverse, x64):
    """The carried start row has the default integer type in either mode."""
    values = jnp.asarray(np.random.default_rng(0).normal(size=(n_rows, N_BINS)))
    assert values.dtype == jnp.float64

    def step(total, row):
        total = total + row.sum()
        return total, row * total

    def prepare(block):
        return jnp.cumsum(block, axis=1)

    expected = jax.lax.scan(
        step, 0.0, prepare(values), reverse=reverse, unroll=core._HMM_SCAN_UNROLL
    )
    actual = core._scan_row_blocks(step, 0.0, values, prepare, reverse=reverse)

    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == e.dtype
        np.testing.assert_allclose(np.asarray(a), np.asarray(e), rtol=1e-12, atol=0)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n_rows", [1, 8, BLOCK - 1, BLOCK, BLOCK + 9], ids=lambda n: f"{n}-rows"
)
def test_block_scan_init_takes_the_dtype_of_the_carry(n_rows, reverse, x64):
    """A float32 start for a float64 carry, below and above one block of rows."""
    values = jnp.asarray(np.random.default_rng(0).normal(size=(n_rows, N_BINS)))
    init = jnp.ones(N_BINS, jnp.float32)

    def step(state, row):
        state = 0.5 * state + row
        return state, state.sum()

    expected = jax.lax.scan(
        step,
        init.astype(jnp.float64),
        values,
        reverse=reverse,
        unroll=core._HMM_SCAN_UNROLL,
    )
    actual = core._scan_row_blocks(step, init, values, lambda x: x, reverse=reverse)

    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(a), np.asarray(e), rtol=1e-12, atol=0)


@pytest.mark.parametrize("n_rows", [BLOCK, BLOCK + 9, 3 * BLOCK + 5])
def test_block_scan_prepares_one_block_at_a_time(n_rows):
    """``prepare`` never sees more rows than a block.

    Preparing every row at once would hold the prepared rows of the whole
    recording: for the smoother, one more posterior.
    """
    seen = []

    def prepare(block):
        seen.append(block[0].shape[0])
        return _prepare(block)

    init, xs = _inputs(n_rows)
    core._scan_row_blocks(_block_step, init, xs, prepare, reverse=True)

    assert max(seen) == BLOCK
    # One row to learn the output types, the short block if any, the block.
    assert set(seen) <= {1, n_rows % BLOCK, BLOCK}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n_rows", [BLOCK + 9, 2 * BLOCK, 2 * BLOCK + 77], ids=lambda n: f"{n}-rows"
)
def test_block_scan_refuses_inputs_of_different_lengths(n_rows, reverse):
    """A shorter input raises, as in ``lax.scan``, instead of reusing its rows."""
    init, (values, weight, index) = _inputs(n_rows)
    with pytest.raises(ValueError, match="leading axis sizes"):
        core._scan_row_blocks(
            _block_step, init, (values, weight, index[:-1]), _prepare, reverse=reverse
        )


def test_jitted_covariate_smoother_refuses_a_short_transition_series():
    """Under ``jit`` the wrapper skips its shape checks; the scan must still refuse."""
    n_time, n_states, bins_per_state = 2 * BLOCK + 3, 2, 3
    n_bins = n_states * bins_per_state
    state_ind = np.repeat(np.arange(n_states), bins_per_state)
    continuous = np.full((n_bins, n_bins), 1 / n_bins, np.float32)
    discrete = np.full((n_time - 1, n_states, n_states), 1 / n_states, np.float32)
    filtered = np.full((n_time, n_bins), 1 / n_bins, np.float32)

    with pytest.raises(ValueError, match="leading axis sizes"):
        jax.jit(core.smoother_covariate_dependent)(
            discrete, continuous, state_ind, filtered
        )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "n_rows", [BLOCK + 9, 2 * BLOCK + 77], ids=lambda n: f"{n}-rows"
)
def test_block_scan_reverse_mode_gradient_matches_lax_scan(n_rows, reverse):
    """Reverse-differentiable through ``prepare`` and the steps."""
    rng = np.random.default_rng(0)
    values = jnp.asarray(rng.normal(size=(n_rows, N_BINS)), jnp.float32)
    scale = jnp.asarray(1 + rng.random(n_rows), jnp.float32)
    mixing = jnp.asarray(rng.normal(size=(N_BINS, N_BINS)), jnp.float32)

    def prepare(block):
        values, scale = block
        # HIGHEST: at the default GPU precision (TF32) the product of a block
        # and of all rows round differently, by about 1e-3.
        mixed = jnp.matmul(values, mixing, precision=jax.lax.Precision.HIGHEST)
        return jnp.tanh(mixed), scale

    def loss(scan, values, scale):
        (total, state), (states, peaks) = scan((values, scale))
        return total + state.sum() + (states**2).sum() + peaks.sum()

    init = (0.0, jnp.zeros(N_BINS, jnp.float32))

    def lax_scan(xs):
        return jax.lax.scan(
            _smooth_step,
            init,
            prepare(xs),
            reverse=reverse,
            unroll=core._HMM_SCAN_UNROLL,
        )

    def block_scan(xs):
        return core._scan_row_blocks(_smooth_step, init, xs, prepare, reverse=reverse)

    expected = jax.grad(lambda *args: loss(lax_scan, *args), argnums=(0, 1))(
        values, scale
    )
    actual = jax.grad(lambda *args: loss(block_scan, *args), argnums=(0, 1))(
        values, scale
    )
    for a, e in zip(actual, expected, strict=True):
        scale_of_gradient = float(np.abs(np.asarray(e)).max())
        np.testing.assert_allclose(
            np.asarray(a), np.asarray(e), rtol=0, atol=1e-5 * scale_of_gradient
        )


@pytest.mark.slow
def test_smoother_blocks_hold_no_posterior_sized_predictions():
    """The smoother's predicted rows exist one block at a time.

    On CPU the smoother's workspace is one posterior (its rerun branch) plus
    the blocks; predicted rows for the whole recording would add another.
    """
    n_rows = 16_384
    posterior_bytes = n_rows * 64 * 4
    for rows in (n_rows, n_rows + 1):
        workspace = _block_smoother_workspace(rows)
        assert workspace < 1.25 * posterior_bytes, (
            f"{workspace / posterior_bytes:.2f} posteriors"
        )
