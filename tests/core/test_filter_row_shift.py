"""The filter conditions each row on a likelihood shifted by the row's largest value.

The shifts are taken a block of rows at a time, so the row loop itself takes
no maximum. A block with a row that cannot be conditioned that way (a NaN or
infinite likelihood, no overlap between prediction and likelihood) is rerun
with the guarded step, whose results it must reproduce.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core

N_BINS = 12
BLOCK = core._FILTER_BLOCK_ROWS
ROW_COUNTS = [7, 8, 9, 100, BLOCK, 2 * BLOCK + 77]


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


def _filter(transition, initial, log_likelihoods):
    operator = core._StationaryTransition(jnp.asarray(transition, jnp.float32))
    (evidence, predicted), (filtered, _, increments) = core._filter_scan(
        jnp.asarray(initial),
        jnp.zeros((), jnp.float32),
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
    np.testing.assert_allclose(filtered, expected_filtered, atol=2e-6)
    np.testing.assert_allclose(predicted, expected_predicted, atol=2e-6)
    np.testing.assert_allclose(increments, expected_increments, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(filtered.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        evidence, expected_increments.sum(), rtol=1e-5, atol=1e-4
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
    """Rows the shifted step cannot handle come out as the guarded step leaves them.

    Within one block the pass is the guarded pass, bit for bit. With several
    blocks only the abnormal row's block is rerun, so the others agree with
    the guarded pass to rounding.
    """
    transition, initial, log_likelihoods = abnormal(*_model(n_rows, seed=1))
    for actual, expected in zip(
        _filter(transition, initial, log_likelihoods),
        _guarded_filter(transition, initial, log_likelihoods),
        strict=True,
    ):
        if n_rows < BLOCK:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=2e-6)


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
        scale = float(np.abs(np.asarray(want)).max())
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6 * scale)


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
            np.testing.assert_allclose(actual[index], expected, rtol=1e-5, atol=2e-6)


def test_float32_likelihoods_with_a_float64_prediction(x64):
    """The shifted likelihood is taken in the prediction's precision.

    In float32, ``exp(-100)`` is zero, and a float64 prediction can still
    put all but 1e-200 of its mass on that bin: the normalizer, 1e-200,
    clears the float64 floor although the term that should dominate it was
    lost.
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
    np.testing.assert_allclose(increments[0], -100.0, rtol=1e-12)
    np.testing.assert_allclose(filtered[0], [np.exp(100.0) * 1e-200, 1.0], rtol=1e-12)
    np.testing.assert_allclose(
        increments[1:], np.log(0.5 + 0.5 * np.exp(-100.0)), rtol=1e-12
    )
    np.testing.assert_allclose(evidence, increments.sum(), rtol=1e-12)
