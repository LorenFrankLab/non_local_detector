"""The filter conditions each row on a likelihood shifted by the row's largest value.

The shifts are taken a block of rows at a time, so the row loop itself takes
no maximum. A block with a row that cannot be conditioned that way (a NaN or
``+inf`` log likelihood, a row whose log likelihoods are all ``-inf``, no
overlap between prediction and likelihood, or a normalizer below the floor)
is rerun with the guarded step, whose results it must reproduce.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector import core
from non_local_detector.checkpointed_inference import _forward_chunk
from non_local_detector.transition_operators import (
    BlockTransitionOperator,
    DenseBlock,
    UniformBlock,
)
from tests.conftest import (
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    tolerance,
)

# A float32 row of filtered probabilities sums to 1 within a few ulps: 4.8e-7
# measured.
ROW_SUM_FLOAT32 = {"rtol": 1e-7, "atol": 1e-6}
# The log normalizers of the underflow case (magnitudes up to 690): 1.2e-6
# measured in float32. In float64 their derived bound, magnitude * eps, runs at
# 0.30 of itself on every platform measured.
UNDERFLOW_LOG_NORMALIZER_TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}
# The underflow case's filtered probabilities: in float64 the derived bound,
# magnitude * eps relative, runs at 0.67 of itself on every platform measured.
UNDERFLOW_FILTERED_TOLERANCE = {"rtol": 1e-4, "atol": 1e-6}
# Gradients through the shifted and the guarded filter, on the scale of the
# largest one.
GRADIENT_PEAK_FRACTION = {"rtol": 0.0, "atol": 1e-6}

# Float32 log-normalizer increments against float64, on log likelihoods offset
# by up to 3e4: 9.8e-4 at most (0.05 of this bound); the bound before the named
# bounds, for terms much larger than FLOAT32_ROUNDING's atol.
INCREMENT_FLOAT32 = {"rtol": 1e-6, "atol": 1e-5}
# The shifted pass against the guarded one, a separately compiled program:
# 1.3e-6 relative (0.21 of FLOAT32_ROUNDING) on CPU, beyond it under XLA's CPU
# fast math; the bound before the named bounds.
GUARDED_PASS_FLOAT32 = {"rtol": 1e-5, "atol": 2e-6}

# Float32 evidence summed over time against float64: 0.95 at 3e6 (0.32 of
# FLOAT32_ROUNDING here, too close to it for that default).
EVIDENCE_SUM_TOLERANCE = {"rtol": 1e-5, "atol": 1e-4}

N_BINS = 12
BLOCK = core._FILTER_BLOCK_ROWS
ROW_COUNTS = [7, 8, 9, 100, BLOCK, 2 * BLOCK + 77]
# The float32 filter exponentiates log terms of magnitude up to ~110, which
# amplifies their rounding by that magnitude: the underflow case's first row
# is checked relatively (its smallest entry is ~1e-30) at rtol 1e-4.
UNDERFLOW_ROW_FLOAT32 = {"rtol": 1e-4, "atol": 0.0}


def _model(n_rows: int, seed: int = 0, offset: float = -40.0):
    """A dense transition, an initial distribution and log likelihoods.

    Returns
    -------
    transition : np.ndarray, shape (n_bins, n_bins)
    initial : np.ndarray, shape (n_bins,)
    log_likelihoods : np.ndarray, shape (n_rows, n_bins)
    """
    rng = np.random.default_rng(seed)
    transition = rng.random((N_BINS, N_BINS)) ** 4 + 1e-3
    transition /= transition.sum(axis=1, keepdims=True)
    initial = rng.random(N_BINS)
    initial /= initial.sum()
    log_likelihoods = offset + 3.0 * rng.normal(size=(n_rows, N_BINS))
    return transition, initial.astype(np.float32), log_likelihoods.astype(np.float32)


def _reference(transition, initial, log_likelihoods):
    """Float64 filter, one row per step.

    Returns
    -------
    filtered : np.ndarray, shape (n_rows, n_bins)
    increments : np.ndarray, shape (n_rows,)
        Log normalizer of each row.
    predicted : np.ndarray, shape (n_bins,)
        Prediction for the row after the last.
    """
    predicted = initial.astype(np.float64)
    log_likelihoods = log_likelihoods.astype(np.float64)
    filtered = np.empty_like(log_likelihoods)
    increments = np.empty(len(log_likelihoods))
    for t, row in enumerate(log_likelihoods):
        shift = row.max()
        joint = predicted * np.exp(row - shift)
        norm = joint.sum()
        filtered[t] = joint / norm
        increments[t] = np.log(norm) + shift
        predicted = filtered[t] @ transition
    return filtered, increments, predicted


def _log_space_reference(transition, initial, log_likelihoods):
    """Float64 filter in log space, in which no bin's mass underflows.

    Returns
    -------
    filtered : np.ndarray, shape (n_rows, n_bins)
    increments : np.ndarray, shape (n_rows,)
        Log normalizer of each row.
    """
    with np.errstate(divide="ignore"):
        log_transition = np.log(np.asarray(transition, np.float64))
        log_predicted = np.log(np.asarray(initial, np.float64))
    log_likelihoods = np.asarray(log_likelihoods, np.float64)
    filtered = np.empty_like(log_likelihoods)
    increments = np.empty(len(log_likelihoods))
    for t, row in enumerate(log_likelihoods):
        log_joint = log_predicted + row
        increments[t] = logsumexp(log_joint)
        log_filtered = log_joint - increments[t]
        filtered[t] = np.exp(log_filtered)
        log_predicted = logsumexp(log_filtered[:, None] + log_transition, axis=0)
    return filtered, increments


def _filter(transition, initial, log_likelihoods):
    """The filter in the dtype of ``initial``."""
    dtype = initial.dtype
    operator = core._StationaryTransition(jnp.asarray(transition, dtype))
    (evidence, predicted), (filtered, _, increments) = core._filter_scan(
        jnp.asarray(initial),
        jnp.zeros((), dtype),
        jnp.asarray(log_likelihoods),
        None,
        operator,
        keep_rows=True,
        keep_increments=True,
    )
    return evidence, predicted, filtered, increments


def _guarded_filter(transition, initial, log_likelihoods):
    """The same pass with the guarded conditioning step on every row."""
    operator = core._StationaryTransition(jnp.asarray(transition, jnp.float32))

    def step(carry, ll):
        total, predicted = carry
        filtered, increment = core._condition_on(predicted, ll)
        return (total + increment, operator.forward(filtered, None)), (
            filtered,
            increment,
        )

    (evidence, predicted), (filtered, increments) = jax.lax.scan(
        step,
        (jnp.zeros((), jnp.float32), jnp.asarray(initial)),
        jnp.asarray(log_likelihoods),
        unroll=core._HMM_SCAN_UNROLL,
    )
    return evidence, predicted, filtered, increments


def _row_loops(jaxpr):
    """Bodies of the innermost loops reached without entering a conditional."""
    found = []
    for equation in jaxpr.eqns:
        name = equation.primitive.name
        if name == "cond":
            continue
        for value in equation.params.values():
            inner = getattr(value, "jaxpr", value)
            if not hasattr(inner, "eqns"):
                continue
            nested = _row_loops(inner)
            found.extend(nested if nested or name not in ("while", "scan") else [inner])
    return found


def _count(jaxpr, name: str) -> int:
    total = 0
    for equation in jaxpr.eqns:
        total += equation.primitive.name == name
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    total += _count(inner, name)
    return total


@pytest.mark.parametrize("n_rows", [64, 2 * BLOCK + 77])
def test_row_loop_takes_no_maximum(n_rows):
    """The loop over rows that always runs has no reduction to a maximum."""
    transition, initial, log_likelihoods = _model(n_rows)
    jaxpr = jax.make_jaxpr(lambda ll: _filter(transition, initial, ll)[2])(
        jnp.asarray(log_likelihoods)
    ).jaxpr
    loops = _row_loops(jaxpr)
    assert loops
    assert [_count(loop, "reduce_max") for loop in loops] == [0] * len(loops)


@pytest.mark.parametrize("n_rows", ROW_COUNTS)
@pytest.mark.parametrize("offset", [-40.0, 3.0e4])
def test_matches_float64_reference(n_rows, offset):
    transition, initial, log_likelihoods = _model(n_rows, seed=n_rows, offset=offset)
    evidence, predicted, filtered, increments = _filter(
        transition, initial, log_likelihoods
    )
    expected_filtered, expected_increments, expected_predicted = _reference(
        transition, initial, log_likelihoods
    )
    np.testing.assert_allclose(filtered, expected_filtered, **FLOAT32_ROUNDING)
    np.testing.assert_allclose(predicted, expected_predicted, **FLOAT32_ROUNDING)
    np.testing.assert_allclose(increments, expected_increments, **INCREMENT_FLOAT32)
    np.testing.assert_allclose(filtered.sum(axis=1), 1.0, **ROW_SUM_FLOAT32)
    np.testing.assert_allclose(
        evidence, expected_increments.sum(), **EVIDENCE_SUM_TOLERANCE
    )


def _with_nan(transition, initial, log_likelihoods):
    log_likelihoods[5, 3] = np.nan
    return transition, initial, log_likelihoods


def _with_positive_infinity(transition, initial, log_likelihoods):
    log_likelihoods[5, 3] = np.inf
    return transition, initial, log_likelihoods


def _with_impossible_row(transition, initial, log_likelihoods):
    log_likelihoods[5] = -np.inf
    return transition, initial, log_likelihoods


def _with_largest_likelihood_out_of_reach(transition, initial, log_likelihoods):
    # Bin 0 is never predicted, and holds a likelihood so far above the others
    # that shifting by it underflows every reachable bin.
    transition[:, 0] = 0.0
    transition /= transition.sum(axis=1, keepdims=True)
    initial[0] = 0.0
    initial /= initial.sum()
    log_likelihoods[:, 0] += 500.0
    return transition, initial, log_likelihoods


def _with_no_overlap(transition, initial, log_likelihoods):
    # Row 5 allows only bin 0, which the prediction never reaches.
    transition[:, 0] = 0.0
    transition /= transition.sum(axis=1, keepdims=True)
    initial[0] = 0.0
    initial /= initial.sum()
    log_likelihoods[5, 1:] = -np.inf
    return transition, initial, log_likelihoods


@pytest.mark.parametrize(
    "abnormal",
    [
        _with_nan,
        _with_positive_infinity,
        _with_impossible_row,
        _with_largest_likelihood_out_of_reach,
        _with_no_overlap,
    ],
)
@pytest.mark.parametrize("n_rows", [9, 100, 2 * BLOCK + 77])
def test_abnormal_rows_get_the_guarded_step(abnormal, n_rows):
    """Rows the shifted step cannot handle are conditioned by the guarded step.

    With several blocks only the abnormal row's block is rerun, from the
    carry the shifted step left it. Within one block the whole pass is
    rerun, but in a different compiled program from the guarded pass (inside
    a ``cond``), so in both cases the pass agrees with the guarded pass to
    rounding, not bit for bit.
    """
    transition, initial, log_likelihoods = abnormal(*_model(n_rows, seed=1))
    for actual, expected in zip(
        _filter(transition, initial, log_likelihoods),
        _guarded_filter(transition, initial, log_likelihoods),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, **GUARDED_PASS_FLOAT32)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_a_bin_whose_joint_term_underflows_keeps_its_mass(precision, request):
    """A bin is not set to zero because its prediction times likelihood underflows.

    Bin 2 starts with almost no mass and the first row disfavours it, so its
    joint term underflows while its filtered probability, about 1e-30 (1e-300
    in float64), does not. The normalizer, about 4e-18 (7e-218), is far above
    the floor, so that block is not rerun. From the next block on only bin 2
    fits the data, and with the identity transition nothing refills a bin
    that was set to zero. That block's first normalizer is bin 2's mass,
    below the floor, so that block is rerun with the guarded step from the
    carry the first block left.
    """
    if precision == "float64":
        request.getfixturevalue("x64")
        initial = [1e-250, 1.0, 1e-300]
        first_row, later_rows = [0.0, -500.0, -500.0], [-1000.0, -1000.0, 0.0]
    else:
        initial = [1e-20, 1.0, 1e-30]
        first_row, later_rows = [0.0, -40.0, -40.0], [-200.0, -200.0, 0.0]
    initial = np.asarray(initial, precision)
    initial /= initial.sum()
    n_short = 20
    log_likelihoods = np.zeros((n_short + BLOCK, 3), precision)
    log_likelihoods[0] = first_row
    log_likelihoods[n_short:] = later_rows
    transition = np.eye(3)

    evidence, _, filtered, increments = _filter(transition, initial, log_likelihoods)

    expected_filtered, expected_increments = _log_space_reference(
        transition, initial, log_likelihoods
    )
    # The first row holds the underflowing bin's tiny mass: check it relatively.
    x64 = precision == "float64"
    relative = FLOAT64_RELATIVE if x64 else UNDERFLOW_ROW_FLOAT32
    np.testing.assert_allclose(filtered[0], expected_filtered[0], **relative)
    np.testing.assert_allclose(
        filtered, expected_filtered, **UNDERFLOW_FILTERED_TOLERANCE
    )
    np.testing.assert_allclose(
        increments, expected_increments, **UNDERFLOW_LOG_NORMALIZER_TOLERANCE
    )
    np.testing.assert_allclose(evidence, expected_increments.sum(), **tolerance(x64))


def _mark_guarded_rows(monkeypatch):
    """Replace the guarded step by one that fills its rows with -1.

    A block the filter runs again then shows in its output.
    """

    def marked(predicted, ll):
        return jnp.full_like(predicted, -1.0), jnp.zeros((), predicted.dtype)

    monkeypatch.setattr(core, "_condition_on", marked)


def test_ordinary_rows_take_the_shifted_step(monkeypatch):
    """No block of ordinary rows is run again with the guarded step.

    The rows' scales differ by up to 500 nats, so each row must be shifted
    by its own largest log likelihood: shifted by the block's, a row far
    below it underflows. A row with no possible state shows that a rerun
    block is seen.
    """
    _mark_guarded_rows(monkeypatch)
    n_rows = 2 * BLOCK + 77
    transition, initial, log_likelihoods = _model(n_rows)
    rng = np.random.default_rng(0)
    log_likelihoods += rng.uniform(-500.0, 0.0, (n_rows, 1)).astype(np.float32)

    filtered = _filter(transition, initial, log_likelihoods)[2]
    assert (np.asarray(filtered) >= 0).all()

    filtered = _filter(*_with_impossible_row(*_model(n_rows)))[2]
    np.testing.assert_array_equal(filtered[: n_rows % BLOCK], -1.0)


def _mark_guarded_increments(monkeypatch):
    """Make the guarded step's increments NaN, keeping its filtered rows.

    A block the filter runs again then shows in its increments, while the
    carry it hands the next block is the guarded step's own.
    """
    condition_on = core._condition_on

    def marked(predicted, ll):
        filtered, _ = condition_on(predicted, ll)
        return filtered, jnp.full((), jnp.nan, predicted.dtype)

    monkeypatch.setattr(core, "_condition_on", marked)


def test_a_rerun_is_confined_to_its_block(monkeypatch):
    """Only the block that holds an abnormal row is run again, from its own carry.

    The short block, then a full block with a row of no possible state, then
    another full block. Every row of the middle block, and no other, carries
    the guarded step's marked increment; the block after it starts from the
    rerun's carry, and every filtered row matches the guarded pass.
    """
    _mark_guarded_increments(monkeypatch)
    n_rows = 2 * BLOCK + 77
    n_short = n_rows % BLOCK
    transition, initial, log_likelihoods = _model(n_rows, seed=2)
    log_likelihoods[n_short + BLOCK // 2] = -np.inf

    _, predicted, filtered, increments = _filter(transition, initial, log_likelihoods)

    rerun = np.zeros(n_rows, bool)
    rerun[n_short : n_short + BLOCK] = True
    np.testing.assert_array_equal(np.isnan(increments), rerun)
    _, expected_predicted, expected_filtered, _ = _guarded_filter(
        transition, initial, log_likelihoods
    )
    np.testing.assert_allclose(filtered, expected_filtered, **FLOAT32_ROUNDING)
    np.testing.assert_allclose(predicted, expected_predicted, **FLOAT32_ROUNDING)


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_a_normalizer_below_the_floor_reruns_its_block(precision, request, monkeypatch):
    """A normalizer above zero but below ``tiny / eps**2`` reruns its block.

    The first row's largest likelihood is in bin 0, which holds 1e-30 of the
    prediction (1e-290 in float64), and every other bin's joint term is far
    below that: the normalizer is a normal number under the floor. Whether a
    term lost below it would change the result depends on whether the
    backend keeps subnormal numbers, so the rerun itself is what is checked.
    """
    if precision == "float64":
        request.getfixturevalue("x64")
        mass, others = 1e-290, -800.0
    else:
        mass, others = 1e-30, -100.0
    _mark_guarded_rows(monkeypatch)
    transition, initial, log_likelihoods = _model(9)
    initial = initial.astype(precision)
    initial[0] = mass
    initial[1:] = (1 - mass) / (N_BINS - 1)
    log_likelihoods = log_likelihoods.astype(precision)
    log_likelihoods[0] = others
    log_likelihoods[0, 0] = 0.0

    filtered = _filter(transition, initial, log_likelihoods)[2]

    np.testing.assert_array_equal(filtered, -1.0)


def _with_zero_prior(transition, initial, log_likelihoods):
    initial[:3] = 0.0
    initial /= initial.sum()
    return transition, initial, log_likelihoods


def _unchanged(transition, initial, log_likelihoods):
    return transition, initial, log_likelihoods


@pytest.mark.parametrize(
    "case",
    [
        _unchanged,
        _with_zero_prior,
        _with_impossible_row,
        _with_no_overlap,
    ],
)
@pytest.mark.parametrize("n_rows", [40, BLOCK + 9])
def test_gradient_is_that_of_the_guarded_step(case, n_rows):
    """Derivatives of the evidence are those of the guarded step's own rule.

    Differentiating the shifted step would give NaN wherever a row's
    normalizer is zero, even though that row's block is run again: the rerun
    replaces the values, not the derivatives taken through them.
    """
    transition, initial, log_likelihoods = case(*_model(n_rows, seed=3))

    def evidence(function, initial, log_likelihoods):
        return function(transition, initial, log_likelihoods)[0]

    arguments = (jnp.asarray(initial), jnp.asarray(log_likelihoods))
    actual = jax.grad(lambda *a: evidence(_filter, *a), argnums=(0, 1))(*arguments)
    expected = jax.grad(lambda *a: evidence(_guarded_filter, *a), argnums=(0, 1))(
        *arguments
    )
    for got, want in zip(actual, expected, strict=True):
        assert np.isfinite(got).all()
        # On the scale of the largest gradient (up to 3.3): 2.4e-7 measured.
        scale = float(np.abs(np.asarray(want)).max())
        np.testing.assert_allclose(got / scale, want / scale, **GRADIENT_PEAK_FRACTION)


def test_batched_filter_matches_each_recording():
    """Under ``vmap`` a recording with an abnormal row does not disturb the others."""
    models = [_model(BLOCK + 9, seed=seed) for seed in range(3)]
    models[1] = _with_no_overlap(*models[1])
    transition, initial, log_likelihoods = (
        jnp.asarray(np.stack(a)) for a in zip(*models, strict=True)
    )

    batched = jax.vmap(_filter)(transition, initial, log_likelihoods)
    for index, model in enumerate(models):
        for actual, expected in zip(batched, _filter(*model), strict=True):
            np.testing.assert_allclose(actual[index], expected, **FLOAT32_ROUNDING)


def test_float32_likelihoods_with_a_float64_prediction(x64):
    """The shifted likelihood is taken in the prediction's precision.

    In float32, ``exp(-100)`` underflows: 3.7e-44 is subnormal and flushed
    to zero on XLA CPU. A float64 prediction can still put all but 1e-200 of
    its mass on that bin: the normalizer, 1e-200, clears the float64 floor
    although the term that should dominate it was lost.
    """
    transition = jnp.full((2, 2), 0.5, jnp.float64)
    initial = jnp.asarray([1e-200, 1.0], jnp.float64)
    log_likelihoods = jnp.asarray([[0.0, -100.0]] * 3, jnp.float32)
    operator = core._StationaryTransition(transition)

    (evidence, _), (filtered, _, increments) = core._filter_scan(
        initial,
        0.0,
        log_likelihoods,
        None,
        operator,
        keep_rows=True,
        keep_increments=True,
    )

    assert filtered.dtype == jnp.float64
    np.testing.assert_allclose(increments[0], -100.0, **FLOAT64_RELATIVE)
    np.testing.assert_allclose(
        filtered[0], [np.exp(100.0) * 1e-200, 1.0], **FLOAT64_RELATIVE
    )
    np.testing.assert_allclose(
        increments[1:], np.log(0.5 + 0.5 * np.exp(-100.0)), **FLOAT64_RELATIVE
    )
    np.testing.assert_allclose(evidence, increments.sum(), **FLOAT64_RELATIVE)


def _detector_operator():
    """A fused block operator shaped like a detector's, with 42 state bins.

    Two one-bin states and two 20-bin states; the first 20-bin state moves
    by a random walk (a dense block), every other block is uniform. This is
    the operator of the structured-EM fits whose results once depended on
    the rows kept.

    Returns
    -------
    operator : FusedBlockTransition
    """
    sizes = (1, 1, 20, 20)
    bins = np.arange(sizes[2])
    walk = np.exp(-0.5 * (bins[:, None] - bins[None]) ** 2 / 6.0)
    walk /= walk.sum(axis=1, keepdims=True)
    blocks = tuple(
        tuple(
            DenseBlock(walk.astype(np.float32))
            if (source, target) == (2, 2)
            else UniformBlock(
                np.ones(n_source, np.float32),
                np.ones(n_target, np.float32),
                np.float32(1 / n_target),
            )
            for target, n_target in enumerate(sizes)
        )
        for source, n_source in enumerate(sizes)
    )
    discrete = np.array(
        [
            [0.99, 0.005, 0.0025, 0.0025],
            [0.0067, 0.98, 0.0067, 0.0067],
            [0.0175, 0.005, 0.96, 0.0175],
            [0.0175, 0.005, 0.0175, 0.96],
        ]
    )
    discrete /= discrete.sum(axis=1, keepdims=True)
    operator = BlockTransitionOperator(
        blocks, sizes, discrete_weights=discrete.astype(np.float32)
    )
    return operator.fused()


@pytest.mark.parametrize("n_rows", [50, BLOCK + 9])
def test_kept_rows_do_not_change_the_carry(n_rows):
    """The carry and increments do not depend on which rows are emitted.

    The checkpointed drivers filter a chunk keeping its rows or not, as row
    placement and the replay cache decide, and their results must not
    depend on that choice. Each choice is its own compiled program.
    """
    operator = _detector_operator()
    n_bins = 42
    rng = np.random.default_rng(n_rows)
    initial = rng.random(n_bins).astype(np.float32)
    initial /= initial.sum()
    log_likelihoods = (rng.normal(size=(n_rows, n_bins)) * 3 - 10).astype(np.float32)
    arguments = (
        jnp.asarray(initial),
        jnp.zeros((), jnp.float32),
        jnp.asarray(log_likelihoods),
        None,
        operator,
    )

    (evidence, predicted), (_, _, increments) = _forward_chunk(
        *arguments, keep_rows=True, keep_increments=True
    )
    (evidence_only, predicted_only), increments_only = _forward_chunk(
        *arguments, keep_rows=False, keep_increments=True
    )
    (evidence_none, predicted_none), _ = _forward_chunk(
        *arguments, keep_rows=False, keep_increments=False
    )

    np.testing.assert_array_equal(increments_only, increments)
    for got in (evidence_only, evidence_none):
        np.testing.assert_array_equal(got, evidence)
    for got in (predicted_only, predicted_none):
        np.testing.assert_array_equal(got, predicted)


@pytest.mark.parametrize(
    ("likelihood_dtype", "prediction_dtype", "guarded"),
    [
        (jnp.float16, jnp.float16, True),
        (jnp.bfloat16, jnp.bfloat16, True),
        (jnp.float16, jnp.float32, False),
    ],
)
def test_a_narrow_working_dtype_takes_the_guarded_step(
    likelihood_dtype, prediction_dtype, guarded, monkeypatch
):
    """Below float32 precision every row takes the guarded step.

    The working dtype is the likelihood's and the prediction's promoted
    together, so a float16 likelihood with a float32 prediction still takes
    the shifted step.
    """
    _mark_guarded_rows(monkeypatch)
    transition, initial, log_likelihoods = _model(2 * BLOCK + 77, offset=-5.0)
    operator = core._StationaryTransition(jnp.asarray(transition, prediction_dtype))
    _, (filtered, _, _) = core._filter_scan(
        jnp.asarray(initial, prediction_dtype),
        jnp.zeros((), prediction_dtype),
        jnp.asarray(log_likelihoods, likelihood_dtype),
        None,
        operator,
        keep_rows=True,
    )
    filtered = np.asarray(filtered, np.float32)
    if guarded:
        np.testing.assert_array_equal(filtered, -1.0)
    else:
        assert (filtered >= 0).all()


def test_a_bfloat16_prediction_can_start_the_next_call():
    """The prediction a bfloat16 filter returns is a distribution.

    The shifted step's rounding of ``log(norm)`` would leave it summing to
    1.0625 here, which the next call's input check rejects.
    """
    initial = jnp.array([0.5, 0.5], jnp.bfloat16)
    transition = jnp.eye(2, dtype=jnp.bfloat16)
    log_likelihoods = jnp.array([[-30, 0], [0, -60]], jnp.bfloat16)
    (_, predicted), _ = core.filter(initial, transition, log_likelihoods)
    core.filter(predicted, transition, log_likelihoods[:1])
