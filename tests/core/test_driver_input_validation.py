"""The public HMM drivers enforce one input contract at entry.

The dense drivers (``chunked_filter_smoother``, ``most_likely_sequence`` and
their covariate-dependent variants) and ``checkpointed_forward_backward`` share
one validator: the same shapes, dtype rule and probability constraints, raised
as ``ValidationError`` before any likelihood is evaluated. The jit-composable
passes (``filter``, ``smoother``, ``viterbi`` and their covariate-dependent
variants) apply its shape and probability checks to concrete inputs.
"""

import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.core import (
    PROBABILITY_SUM_TOLERANCE,
    chunked_filter_smoother,
    chunked_filter_smoother_covariate_dependent,
    most_likely_sequence,
    most_likely_sequence_covariate_dependent,
    row_slice_aware,
)
from non_local_detector.exceptions import ValidationError
from tests._transition_statistics import filter_and_smooth, filter_and_smooth_covariate
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    exact_on_cpu,
    precision_mode,
)

N_TIME, N_STATES = 6, 2
STATE_IND = np.array([0, 0, 1])
N_BINS = STATE_IND.size


def _inputs():
    rng = np.random.default_rng(0)
    continuous = np.full((N_BINS, N_BINS), 1 / N_BINS)
    return {
        "time_edges": np.arange(N_TIME + 1, dtype=float),
        "state_ind": STATE_IND,
        "initial_distribution": np.full(N_BINS, 1 / N_BINS),
        "transition_matrix": continuous,
        "continuous_transition_matrix": continuous,
        "discrete_transition_matrix": np.full((N_TIME, N_STATES, N_STATES), 0.5),
        "log_likelihoods": rng.normal(size=(N_TIME, N_BINS)),
        "is_missing": np.zeros(N_TIME, dtype=bool),
    }


DENSE_DRIVERS = {
    "chunked": (
        chunked_filter_smoother,
        ("time_edges", "state_ind", "initial_distribution", "transition_matrix"),
    ),
    "chunked_covariate": (
        chunked_filter_smoother_covariate_dependent,
        (
            "time_edges",
            "state_ind",
            "initial_distribution",
            "discrete_transition_matrix",
            "continuous_transition_matrix",
        ),
    ),
    "viterbi": (
        most_likely_sequence,
        ("time_edges", "initial_distribution", "transition_matrix"),
    ),
    "viterbi_covariate": (
        most_likely_sequence_covariate_dependent,
        (
            "time_edges",
            "state_ind",
            "initial_distribution",
            "discrete_transition_matrix",
            "continuous_transition_matrix",
        ),
    ),
}
CHECKPOINTED_DRIVERS = {
    "checkpointed": ("transition_matrix",),
    "checkpointed_covariate": (
        "discrete_transition_matrix",
        "continuous_transition_matrix",
    ),
}
ALL_DRIVERS = [*DENSE_DRIVERS, *CHECKPOINTED_DRIVERS]
COVARIATE_DRIVERS = [name for name in ALL_DRIVERS if name.endswith("covariate")]
STATIONARY_DRIVERS = [name for name in ALL_DRIVERS if name not in COVARIATE_DRIVERS]


def _call(name, inputs, **overrides):
    if name in CHECKPOINTED_DRIVERS:
        return _call_checkpointed(name, inputs, **overrides)
    driver, keys = DENSE_DRIVERS[name]
    kwargs = {key: inputs[key] for key in keys}
    kwargs.update(
        log_likelihood_func=None,
        log_likelihood_args=(),
        log_likelihoods=inputs["log_likelihoods"],
        is_missing=inputs["is_missing"],
    )
    kwargs.update(overrides)
    return driver(**kwargs)


def _call_checkpointed(name, inputs, **overrides):
    calls = []

    @row_slice_aware
    def likelihood(*, time_edges, row_slice, is_missing):
        calls.append(row_slice)
        return inputs["log_likelihoods"][row_slice]

    kwargs = {key: inputs[key] for key in CHECKPOINTED_DRIVERS[name]}
    kwargs.update(
        state_ind=inputs["state_ind"],
        is_missing=inputs["is_missing"],
        chunk_size=4,
    )
    kwargs.update(overrides)
    try:
        return checkpointed_forward_backward(
            np.arange(N_TIME + 1) * 0.002,
            kwargs.pop("initial_distribution", inputs["initial_distribution"]),
            likelihood,
            **kwargs,
        )
    finally:
        # Validation happens before the likelihood is ever evaluated.
        _call_checkpointed.last_calls = calls


@pytest.mark.parametrize("name", ALL_DRIVERS)
def test_valid_inputs_pass(name):
    _call(name, _inputs())


def _raises(name, inputs, *pieces, **overrides):
    """Assert the driver raises a ValidationError whose message has ``pieces``."""
    with pytest.raises(ValidationError) as caught:
        _call(name, inputs, **overrides)
    message = str(caught.value)
    for piece in pieces:
        assert piece in message, message
    assert "Hint:" in message, message
    if name in CHECKPOINTED_DRIVERS:
        assert _call_checkpointed.last_calls == []
    return message


# (argument, bad value, the message's first line, its expected and got parts)
BAD_SHAPES = {
    "short log_likelihoods": (
        "log_likelihoods",
        np.zeros((N_TIME - 1, N_BINS)),
        "log_likelihoods has the wrong shape",
        f"shape ({N_TIME}, {N_BINS})",
        f"shape ({N_TIME - 1}, {N_BINS})",
    ),
    "wrong-bin log_likelihoods": (
        "log_likelihoods",
        np.zeros((N_TIME, N_BINS + 1)),
        "log_likelihoods has the wrong shape",
        f"shape ({N_TIME}, {N_BINS})",
        f"shape ({N_TIME}, {N_BINS + 1})",
    ),
    "short is_missing": (
        "is_missing",
        np.zeros(N_TIME - 1, dtype=bool),
        "is_missing has the wrong shape",
        f"shape ({N_TIME},)",
        f"shape ({N_TIME - 1},)",
    ),
    "2-D time_edges": (
        "time_edges",
        np.zeros((N_TIME + 1, 1)),
        "time_edges must be a vector of at least two bin edges",
        "shape (n_time + 1,) with n_time >= 1",
        f"shape ({N_TIME + 1}, 1)",
    ),
    "one time edge": (
        "time_edges",
        np.zeros(1),
        "time_edges must be a vector of at least two bin edges",
        "shape (n_time + 1,) with n_time >= 1",
        "shape (1,)",
    ),
}


@pytest.mark.parametrize("name", DENSE_DRIVERS)
@pytest.mark.parametrize("case", BAD_SHAPES)
def test_mismatched_shapes_raise(name, case):
    key, value, first_line, expected, got = BAD_SHAPES[case]
    message = _raises(
        name,
        _inputs(),
        f"Expected: {expected}",
        f"Got: {got}",
        **{key: value},
    )
    assert message.startswith(first_line + "\n"), message


@pytest.mark.parametrize("name", CHECKPOINTED_DRIVERS)
def test_checkpointed_short_is_missing_raises(name):
    _raises(
        name,
        _inputs(),
        "is_missing has the wrong shape",
        f"Expected: shape ({N_TIME},)",
        is_missing=np.zeros(N_TIME - 1, dtype=bool),
    )


@pytest.mark.parametrize("name", ALL_DRIVERS)
@pytest.mark.parametrize(
    ("dtype", "got"),
    [(jnp.int32, "int32"), (jnp.float16, "float16"), (jnp.bfloat16, "bfloat16")],
)
def test_unsupported_dtypes_raise(name, dtype, got):
    """Floating dtypes other than float32/float64 are rejected, not downcast."""
    _raises(
        name,
        _inputs(),
        "dtype must be float32 or float64",
        f"Got: {got}",
        dtype=dtype,
    )


@pytest.mark.parametrize("name", ALL_DRIVERS)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_supported_dtypes_pass(name, dtype):
    with precision_mode(dtype == jnp.float64):
        _call(name, _inputs(), dtype=dtype)


@pytest.mark.parametrize("name", ALL_DRIVERS)
def test_float64_without_x64_raises(name):
    """Every driver refuses float64 with x64 off instead of computing in float32."""
    with precision_mode(False):
        _raises(
            name,
            _inputs(),
            "float64 requires JAX's 64-bit mode",
            "JAX_ENABLE_X64",
            dtype=jnp.float64,
        )


@pytest.mark.parametrize("name", ALL_DRIVERS)
@pytest.mark.parametrize(
    ("initial", "got"),
    [
        # Each entry 5: the unnormalized distribution of the original report,
        # which the drivers accepted and turned into a +log(15) evidence gain.
        (np.full(N_BINS, 5.0), "sums to 15"),
        (np.array([0.5, 0.6, -0.1]), "minimum entry -0.1"),
        (np.array([0.5, np.nan, 0.5]), "nan"),
        (np.array([0.5, 0.2, 0.2]), "sums to 0.9"),
    ],
)
def test_initial_distribution_must_be_a_distribution(name, initial, got):
    _raises(
        name,
        _inputs(),
        "initial_distribution must be a probability distribution",
        got,
        initial_distribution=initial,
    )


@pytest.mark.parametrize("name", STATIONARY_DRIVERS)
@pytest.mark.parametrize(
    ("transition", "got"),
    [
        # Rows summing to 7: the original report's marginal of +10.49.
        (np.full((N_BINS, N_BINS), 7 / N_BINS), "row 0 sums to 7"),
        (
            np.array([[1.1, -0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "minimum entry -0.1",
        ),
        (
            np.array([[1.0, 0.0, 0.0], [0.0, np.nan, 0.0], [0.0, 0.0, 1.0]]),
            "nan",
        ),
        (
            np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
            "1 of 3 rows",
        ),
    ],
)
def test_transition_rows_must_not_create_mass(name, transition, got):
    _raises(
        name,
        _inputs(),
        "transition_matrix rows must be probability distributions",
        got,
        transition_matrix=transition,
    )


@pytest.mark.parametrize("name", STATIONARY_DRIVERS)
def test_substochastic_transition_rows_pass(name):
    """Rows below 1 are bins with no (or partial) outgoing transitions.

    The detectors build them: a continuous transition row is all zero for a
    bin nothing leaves (e.g. an ``EmpiricalMovement`` bin never visited), so
    the joint row keeps only its other discrete states' mass.
    """
    transition = np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.25, 0.0]])
    _call(name, _inputs(), transition_matrix=transition)


@pytest.mark.parametrize("name", ALL_DRIVERS)
def test_float32_rounded_distributions_pass(name):
    """Float32 normalization error is far inside the tolerance."""
    rng = np.random.default_rng(1)
    inputs = _inputs()
    initial = rng.random(N_BINS, dtype=np.float32)
    inputs["initial_distribution"] = initial / initial.sum()
    discrete = rng.random((N_TIME, N_STATES, N_STATES), dtype=np.float32)
    inputs["discrete_transition_matrix"] = discrete / discrete.sum(-1, keepdims=True)
    transition = rng.random((N_BINS, N_BINS), dtype=np.float32)
    inputs["transition_matrix"] = transition / transition.sum(1, keepdims=True)
    _call(name, inputs)


@pytest.mark.parametrize("name", STATIONARY_DRIVERS)
def test_row_sum_tolerance_boundary(name):
    within = np.eye(N_BINS)
    within[0, 0] += 0.5 * PROBABILITY_SUM_TOLERANCE
    _call(name, _inputs(), transition_matrix=within)
    beyond = np.eye(N_BINS)
    beyond[0, 0] += 2 * PROBABILITY_SUM_TOLERANCE
    _raises(
        name,
        _inputs(),
        "transition_matrix rows must be probability distributions",
        transition_matrix=beyond,
    )


@pytest.mark.parametrize("name", COVARIATE_DRIVERS)
@pytest.mark.parametrize(
    ("scale", "shift", "got"),
    [(2.0, 0.0, "sums to 2"), (1.0, -0.6, "minimum entry -0.1")],
)
def test_discrete_transition_rows_must_sum_to_one(name, scale, shift, got):
    inputs = _inputs()
    discrete = inputs["discrete_transition_matrix"].copy()
    discrete[3, 1] = discrete[3, 1] * scale + np.array([shift, -shift])
    _raises(
        name,
        inputs,
        "discrete_transition_matrix rows must be probability distributions",
        got,
        "time 3",
        discrete_transition_matrix=discrete,
    )


@pytest.mark.parametrize("name", COVARIATE_DRIVERS)
def test_continuous_block_rows_must_not_create_mass(name):
    """Each bin's row within one target state's bins sums to at most 1.

    The joint transition ``C[i, j] * D[s_i, s_j]`` then has rows summing to at
    most 1 for every discrete transition ``D``.
    """
    continuous = np.full((N_BINS, N_BINS), 0.5)  # bins 0, 1 -> state 0 sum to 1
    continuous[2, :2] = 0.6  # bin 2 -> state 0 sums to 1.2
    _raises(
        name,
        _inputs(),
        "continuous_transition_matrix rows must be probability distributions",
        "bin 2 to discrete state 0 sums to 1.2",
        continuous_transition_matrix=continuous,
    )
    _raises(
        name,
        _inputs(),
        "continuous_transition_matrix rows must be probability distributions",
        "minimum entry -0.5",
        continuous_transition_matrix=np.where(np.eye(N_BINS) > 0, -0.5, 0.5),
    )


@pytest.mark.parametrize("name", DENSE_DRIVERS)
def test_mismatched_transition_raises(name):
    key = DENSE_DRIVERS[name][1][-1]
    _raises(
        name,
        _inputs(),
        f"{key} has the wrong shape",
        f"Expected: shape ({N_BINS}, {N_BINS})",
        f"Got: shape ({N_BINS + 1}, {N_BINS + 1})",
        **{key: np.eye(N_BINS + 1)},
    )


@pytest.mark.parametrize(
    "name", ["chunked_covariate", "viterbi_covariate", "checkpointed_covariate"]
)
def test_discrete_transitions_must_match_time_and_states(name):
    inputs = _inputs()
    _raises(
        name,
        inputs,
        "discrete_transition_matrix has the wrong shape",
        f"Expected: shape ({N_TIME}, {N_STATES}, {N_STATES})",
        discrete_transition_matrix=inputs["discrete_transition_matrix"][1:],
    )


@pytest.mark.parametrize("name", ["chunked_covariate", "viterbi_covariate"])
def test_state_ind_must_name_a_discrete_state(name):
    _raises(
        name,
        _inputs(),
        "state_ind refers to a discrete state the transitions do not have",
        "Got: discrete state 1 with discrete_transition_matrix of 1 states",
        discrete_transition_matrix=np.ones((N_TIME, 1, 1)),
    )


@pytest.mark.parametrize("name", ["chunked", "chunked_covariate", "checkpointed"])
def test_state_ind_must_be_integer_per_bin(name):
    _raises(
        name,
        _inputs(),
        "state_ind has the wrong shape",
        f"Expected: shape ({N_BINS},)",
        "Got: shape (2,)",
        state_ind=STATE_IND[:-1],
    )
    _raises(
        name,
        _inputs(),
        "state_ind must hold nonnegative integers",
        "Got: dtype float64",
        state_ind=STATE_IND.astype(float),
    )
    _raises(
        name,
        _inputs(),
        "state_ind must hold nonnegative integers",
        "Got: minimum -1",
        state_ind=np.array([-1, 0, 1]),
    )


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("name", ["chunked", "chunked_covariate"])
def test_callback_rows_must_match_the_request(name, cache):
    """A callback returning one row too few would silently truncate outputs."""
    inputs = _inputs()

    @row_slice_aware
    def short(*, time_edges, is_missing=None, row_slice=None):
        rows = inputs["log_likelihoods"][row_slice or slice(None)]
        return rows[:-1]

    with pytest.raises(
        ValidationError, match=r"^log_likelihood_func output has the wrong shape"
    ):
        _call(
            name,
            inputs,
            log_likelihoods=None,
            log_likelihood_func=short,
            cache_log_likelihoods=cache,
            n_chunks=2,
        )


@pytest.mark.parametrize("name", ["chunked", "chunked_covariate"])
def test_too_many_chunks_raise(name):
    _raises(
        name,
        _inputs(),
        f"n_chunks ({N_TIME + 1}) cannot exceed n_time ({N_TIME})",
        n_chunks=N_TIME + 1,
    )


@pytest.mark.parametrize("name", CHECKPOINTED_DRIVERS)
def test_checkpointed_output_mode_raises_validation_error(name):
    _raises(name, _inputs(), "output_mode must be", output_mode="dense")


def test_checkpointed_missing_transition_raises():
    _raises(
        "checkpointed",
        _inputs(),
        "checkpointed_forward_backward needs a transition",
        "Got: no transition_matrix",
        transition_matrix=None,
    )


def test_error_lists_offending_row_count():
    inputs = _inputs()
    transition = np.full((N_BINS, N_BINS), 2 / N_BINS)
    message = _raises("chunked", inputs, transition_matrix=transition)
    assert re.search(r"3 of 3 rows sum above 1", message), message


@pytest.mark.parametrize("name", ["chunked", "chunked_covariate"])
def test_result_reports_no_degenerate_steps_as_an_empty_integer_array(name):
    result = _call(name, _inputs())
    assert result.degenerate_indices.shape == (0,)
    assert result.degenerate_indices.dtype.kind == "i"


def test_checkpointed_spatial_without_state_ind_names_the_discrete_matrix():
    """Without ``state_ind`` every bin is its own state; the error says so
    instead of blaming a ``state_ind`` the caller never passed."""
    inputs = _inputs()
    message = _raises(
        "checkpointed_covariate",
        inputs,
        "discrete_transition_matrix needs one discrete state per hidden bin "
        "without state_ind",
        f"Expected: shape ({N_TIME}, {N_BINS}, {N_BINS})",
        f"Got: shape ({N_TIME}, {N_STATES}, {N_STATES})",
        state_ind=None,
        output_mode="spatial",
    )
    assert "Pass state_ind" in message


def _filtered():
    return np.full((N_TIME, N_BINS), 1 / N_BINS)


def _predictions():
    """The filter's predictions for ``_filtered()``: uniform, as those rows are."""
    return {
        "predicted_probs": np.full((N_TIME, N_BINS), 1 / N_BINS, np.float32),
        "predicted_probs_next": np.full(N_BINS, 1 / N_BINS, np.float32),
    }


def _given_next_rows(smoother):
    """``smoother`` given ``_predictions()`` and a uniform ``initial`` (the
    rows after the last that rows within a longer recording require),
    unless a call overrides them."""

    def smooth(*args, **keywords):
        initial = np.full(N_BINS, 1 / N_BINS, np.float32)
        return smoother(*args, **{**_predictions(), "initial": initial, **keywords})

    return smooth


# Each public pass with its inputs, in its positional order.
PUBLIC_PASSES = {
    "filter": (
        core.filter,
        ("initial_distribution", "transition_matrix", "log_likelihoods"),
    ),
    "smoother": (
        _given_next_rows(core.smoother),
        ("transition_matrix", "filtered_probs"),
    ),
    "viterbi": (
        core.viterbi,
        ("initial_distribution", "transition_matrix", "log_likelihoods"),
    ),
    "filter_covariate": (
        core.filter_covariate_dependent,
        (
            "initial_distribution",
            "discrete_transition_matrix",
            "continuous_transition_matrix",
            "state_ind",
            "log_likelihoods",
        ),
    ),
    "smoother_covariate": (
        _given_next_rows(core.smoother_covariate_dependent),
        (
            "discrete_transition_matrix",
            "continuous_transition_matrix",
            "state_ind",
            "filtered_probs",
        ),
    ),
    "viterbi_covariate": (
        core.viterbi_covariate_dependent,
        (
            "initial_distribution",
            "discrete_transition_matrix",
            "continuous_transition_matrix",
            "state_ind",
            "log_likelihoods",
        ),
    ),
}


def _public_args(name, **overrides):
    inputs = {**_inputs(), "filtered_probs": _filtered(), **overrides}
    return [
        jnp.asarray(inputs[key], jnp.int32 if key == "state_ind" else jnp.float32)
        for key in PUBLIC_PASSES[name][1]
    ]


def _public_raises(name, *pieces, **overrides):
    with pytest.raises(ValidationError) as caught:
        PUBLIC_PASSES[name][0](*_public_args(name, **overrides))
    message = str(caught.value)
    for piece in pieces:
        assert piece in message, message
    assert "Hint:" in message, message


@pytest.mark.parametrize("name", PUBLIC_PASSES)
def test_public_passes_accept_valid_inputs(name):
    PUBLIC_PASSES[name][0](*_public_args(name))


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in PUBLIC_PASSES
        if "initial_distribution" in PUBLIC_PASSES[name][1]
    ],
)
def test_public_passes_check_initial_distribution(name):
    """``filter(3 * p0, 1.5 * A, ll)`` returned a marginal of 17.82, not 9.02."""
    _public_raises(
        name,
        "initial_distribution must be a probability distribution",
        "sums to 3",
        initial_distribution=np.full(N_BINS, 1.0),
    )


@pytest.mark.parametrize("covariate", [False, True])
def test_public_filter_chains_through_a_lossy_prediction(covariate):
    """A filter's final prediction is a valid next initial distribution.

    With a bin nothing can leave (an all-zero continuous row), the
    prediction sums below 1. Passing it on to the next call must give the
    marginal of one call over the whole recording, as the chunked drivers
    do by carrying it across chunks.
    """
    inputs = _inputs()
    continuous = inputs["continuous_transition_matrix"].copy()
    continuous[2] = 0.0
    if covariate:
        pass_ = core.filter_covariate_dependent
        transitions = [
            inputs["discrete_transition_matrix"],
            continuous,
            inputs["state_ind"],
        ]
    else:
        pass_ = core.filter
        transitions = [continuous]
    ll = inputs["log_likelihoods"]
    split = N_TIME // 2

    def run(initial, rows):
        sliced = [t[rows] if t.ndim == 3 else t for t in map(np.asarray, transitions)]
        return pass_(initial, *sliced, ll[rows])

    (whole, _), _ = run(inputs["initial_distribution"], slice(None))
    (first, prediction), _ = run(inputs["initial_distribution"], slice(split))
    assert float(np.sum(prediction)) < 1 - 1e-3
    (second, _), _ = run(prediction, slice(split, None))
    np.testing.assert_allclose(
        float(first) + float(second), float(whole), **FLOAT32_ROUNDING
    )


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in PUBLIC_PASSES
        if "initial_distribution" in PUBLIC_PASSES[name][1]
    ],
)
def test_public_passes_reject_initial_negative_entries(name):
    _public_raises(
        name,
        "initial_distribution must be a probability distribution",
        "minimum entry -0.1",
        initial_distribution=np.array([0.5, 0.6, -0.1]),
    )


@pytest.mark.parametrize("name", ["filter", "smoother", "viterbi"])
def test_public_stationary_passes_check_transition_rows(name):
    _public_raises(
        name,
        "transition_matrix rows must be probability distributions",
        "row 0 sums to 1.5",
        transition_matrix=np.full((N_BINS, N_BINS), 1.5 / N_BINS),
    )


@pytest.mark.parametrize(
    "name", ["filter_covariate", "smoother_covariate", "viterbi_covariate"]
)
def test_public_covariate_passes_check_transitions(name):
    discrete = np.full((N_TIME, N_STATES, N_STATES), 0.5)
    discrete[3, 1] = 1.0
    _public_raises(
        name,
        "discrete_transition_matrix rows must be probability distributions",
        "time 3",
        discrete_transition_matrix=discrete,
    )
    continuous = np.full((N_BINS, N_BINS), 0.5)
    continuous[2, :2] = 0.6
    _public_raises(
        name,
        "continuous_transition_matrix rows must be probability distributions",
        "bin 2 to discrete state 0 sums to 1.2",
        continuous_transition_matrix=continuous,
    )


@pytest.mark.parametrize("name", PUBLIC_PASSES)
def test_public_passes_check_transition_shape(name):
    key = PUBLIC_PASSES[name][1][1 if name != "smoother" else 0]
    if key == "discrete_transition_matrix":
        key = "continuous_transition_matrix"
    _public_raises(
        name,
        f"{key} has the wrong shape",
        f"Expected: shape ({N_BINS}, {N_BINS})",
        **{key: np.eye(N_BINS + 1)},
    )


@pytest.mark.parametrize("name", PUBLIC_PASSES)
def test_public_passes_skip_checks_under_jit(name):
    """Traced inputs are not checked, so the passes compose with ``jax.jit``.

    The jitted pass of valid inputs equals the checked call, and the jitted
    pass of invalid inputs runs without a host transfer of its traced
    arguments.
    """
    function = PUBLIC_PASSES[name][0]
    args = _public_args(name)
    jitted = jax.jit(function)
    for expected, actual in zip(
        jax.tree_util.tree_leaves(function(*args)),
        jax.tree_util.tree_leaves(jitted(*args)),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    bad = _public_args(
        name,
        initial_distribution=np.full(N_BINS, 1.0),
        transition_matrix=np.full((N_BINS, N_BINS), 1.5 / N_BINS),
        discrete_transition_matrix=np.ones((N_TIME, N_STATES, N_STATES)),
    )
    with jax.transfer_guard_device_to_host("disallow"):
        jax.block_until_ready(jitted(*bad))


SMOOTHERS = ["smoother", "smoother_covariate"]


def _smooth(name, **keywords):
    return PUBLIC_PASSES[name][0](*_public_args(name), **keywords)


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_default_rows_with_n_time(name):
    """``n_time`` alone means the rows are the whole recording's first rows.

    The rows default to ``arange(n_rows)`` from the static shape, so giving
    ``n_time`` without ``ind`` no longer builds an index from a traced value.
    """
    np.testing.assert_array_equal(
        _smooth(name, n_time=N_TIME), _smooth(name, ind=np.arange(N_TIME))
    )
    np.testing.assert_array_equal(
        _smooth(name, n_time=N_TIME + 3),
        _smooth(name, ind=np.arange(N_TIME), n_time=N_TIME + 3),
    )


def _random_filter_and_smooth(covariate):
    """A filter pass and its smoothing on random transitions (non-uniform
    predictions, so the prediction after the last row differs from the
    last predicted row), with a call that smooths its rows again."""
    rng = np.random.default_rng(3)
    inputs = _inputs()
    initial = jnp.asarray(inputs["initial_distribution"], jnp.float32)
    log_likelihoods = jnp.asarray(inputs["log_likelihoods"], jnp.float32)
    continuous = rng.uniform(0.1, 1, (N_BINS, N_BINS))
    continuous /= continuous.sum(axis=1, keepdims=True)
    continuous = jnp.asarray(continuous, jnp.float32)
    if covariate:
        discrete = rng.uniform(0.1, 1, (N_TIME, N_STATES, N_STATES))
        discrete = jnp.asarray(discrete / discrete.sum(axis=2, keepdims=True))
        discrete = discrete.astype(jnp.float32)
        state_ind = jnp.asarray(STATE_IND, jnp.int32)
        run = filter_and_smooth_covariate(
            initial, discrete, continuous, state_ind, log_likelihoods
        )

        def smooth(**keywords):
            return core.smoother_covariate_dependent(
                discrete, continuous, state_ind, run.filtered, **keywords
            )

    else:
        run = filter_and_smooth(initial, continuous, log_likelihoods)

        def smooth(**keywords):
            return core.smoother(continuous, run.filtered, **keywords)

    return run, smooth


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("n_time", [None, N_TIME])
def test_public_smoothers_need_no_next_rows_for_the_whole_recording(covariate, n_time):
    """The rows after the recording's last row are unread: the prediction
    omitted (and ``initial``, as always here), the posterior is the one
    given the filter's prediction, to float32 rounding (bit for bit on a
    CPU; on a GPU two runs of the same float32 smoother can differ by an
    ulp)."""
    run, smooth = _random_filter_and_smooth(covariate)
    assert not np.array_equal(run.predicted_next, run.predicted[-1])
    np.testing.assert_allclose(
        smooth(predicted_probs=run.predicted, n_time=n_time),
        smooth(
            predicted_probs=run.predicted,
            predicted_probs_next=run.predicted_next,
            n_time=n_time,
        ),
        **exact_on_cpu(FLOAT32_RELATIVE),
    )


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("rows", "got"),
    [
        ({"ind": np.arange(N_TIME)}, "ind given"),
        ({"n_time": N_TIME + 3}, f"n_time = {N_TIME + 3}"),
    ],
    ids=["ind", "longer_n_time"],
)
@pytest.mark.parametrize(
    "missing",
    [("initial",), ("predicted_probs_next",), ("initial", "predicted_probs_next")],
    ids=["initial", "next_prediction", "both"],
)
def test_public_smoothers_require_the_next_rows_within_a_recording(
    covariate, jit, rows, got, missing
):
    """Rows that may stop before the recording's end need the smoothed row
    and the prediction of the row after them. Whether they may is known from
    the arguments alone, so a jitted call raises too, instead of reading a
    placeholder."""
    run, smooth = _random_filter_and_smooth(covariate)
    given = {"initial": run.smoothed[-1], "predicted_probs_next": run.predicted_next}
    for name in missing:
        del given[name]

    def call(predicted):
        return smooth(predicted_probs=predicted, **given, **rows)

    with pytest.raises(ValidationError) as caught:
        (jax.jit(call) if jit else call)(run.predicted)
    names = " and ".join(missing)
    message = str(caught.value)
    for piece in (
        f"{names} must be given for rows within a longer recording",
        f"Got: {names} None with {got}",
        "Hint:",
        *missing,
    ):
        assert piece in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    ("keywords", "pieces"),
    [
        (
            {"initial": np.full(N_BINS + 1, 1 / (N_BINS + 1))},
            ("initial has the wrong shape", f"Expected: shape ({N_BINS},)"),
        ),
        (
            {"initial": np.array([0.6, 0.5, -0.1])},
            ("initial must be nonnegative weights", "minimum entry -0.1"),
        ),
        (
            {"initial": np.array([0.5, np.inf, 0.5])},
            ("initial must be nonnegative weights", "non-finite entries"),
        ),
        (
            {"initial": np.zeros(N_BINS)},
            ("initial must be nonnegative weights", "sums to 0"),
        ),
        (
            {"ind": np.arange(N_TIME - 1)},
            ("ind has the wrong shape", f"Expected: shape ({N_TIME},)"),
        ),
        (
            {"ind": np.arange(N_TIME, dtype=float)},
            ("ind must hold recording row indices", "dtype float64"),
        ),
        (
            {"ind": np.arange(N_TIME) + 1},
            ("ind must hold recording row indices", f"maximum {N_TIME}"),
        ),
        (
            {"ind": np.arange(N_TIME) - 1},
            ("ind must hold recording row indices", "minimum -1"),
        ),
    ],
    ids=[
        "initial_shape",
        "initial_negative",
        "initial_infinite",
        "initial_zero",
        "ind_length",
        "ind_float",
        "ind_past_n_time",
        "ind_negative",
    ],
)
def test_public_smoothers_check_initial_and_ind(name, keywords, pieces):
    with pytest.raises(ValidationError) as caught:
        _smooth(name, **keywords)
    message = str(caught.value)
    for piece in pieces:
        assert piece in message, message
    assert "Hint:" in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_reject_filtered_probs_that_are_not_rows(name):
    _public_raises(
        name,
        "filtered_probs must have one row of state bins per time bin",
        f"Got: shape (1, {N_TIME}, {N_BINS})",
        filtered_probs=_filtered()[None],
    )


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_accept_initial_of_any_positive_scale(name):
    """The smoothed rows are normalized, so ``initial`` is a weight vector.

    With rows before the recording's end (``n_time`` beyond them) the
    smoother starts from ``initial``; doubling it changes nothing.
    """
    keywords = {"ind": np.arange(N_TIME), "n_time": N_TIME + 3}
    np.testing.assert_allclose(
        _smooth(name, initial=np.full(N_BINS, 2.0), **keywords),
        _smooth(name, initial=np.full(N_BINS, 1 / N_BINS), **keywords),
        **FLOAT32_RELATIVE,
    )


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_accept_rows_within_a_longer_recording(name):
    """``ind`` values below a given ``n_time`` pass the range check."""
    _smooth(name, ind=np.arange(N_TIME) + 3, n_time=N_TIME + 3)


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    ("keyword", "value", "pieces"),
    [
        (
            "predicted_probs",
            np.full((N_TIME - 1, N_BINS), 1 / N_BINS, np.float32),
            ("predicted_probs has the wrong shape", f"({N_TIME}, {N_BINS})"),
        ),
        (
            "predicted_probs_next",
            np.full(N_BINS + 1, 1 / N_BINS, np.float32),
            ("predicted_probs_next has the wrong shape", f"({N_BINS},)"),
        ),
        (
            "predicted_probs",
            np.ones((N_TIME, N_BINS), np.int32),
            (
                "must be the filter's prediction",
                "Expected: a floating dtype, float32 as filtered_probs",
                "Got: dtype int32",
            ),
        ),
        (
            "predicted_probs_next",
            np.full(N_BINS, 1 / N_BINS, np.float16),
            ("must be the filter's prediction", "dtype float16"),
        ),
        (
            "predicted_probs",
            np.full((N_TIME, N_BINS), np.nan, np.float32),
            ("must be the filter's prediction", "non-finite entries"),
        ),
        (
            "predicted_probs_next",
            np.array([0.6, 0.5, -0.1], np.float32),
            ("must be the filter's prediction", "minimum entry -0.1"),
        ),
        (
            "predicted_probs",
            np.eye(N_TIME, N_BINS, dtype=np.float32),
            ("must be the filter's prediction", "zero at row 0, state bin 1"),
        ),
    ],
    ids=[
        "rows_shape",
        "next_shape",
        "integer",
        "narrower",
        "nan",
        "negative",
        "zero_where_filtered",
    ],
)
def test_public_smoothers_check_predictions(name, keyword, value, pieces):
    with pytest.raises(ValidationError) as caught:
        _smooth(name, **{keyword: value})
    message = str(caught.value)
    for piece in pieces:
        assert piece in message, message
    assert "Hint:" in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize("keyword", ["predicted_probs", "predicted_probs_next"])
def test_public_smoothers_refuse_predictions_wider_than_the_rows(name, keyword, x64):
    """With x64 on, float64 predictions of float32 filtered rows raise.

    They cannot be the filter's own predictions, which take its filtered
    rows' dtype; accepted, they would silently make the posterior and the
    smoother's scan float64.
    """
    wider = {keyword: _predictions()[keyword].astype(np.float64)}
    with pytest.raises(ValidationError) as caught:
        _smooth(name, **wider)
    message = str(caught.value)
    for piece in (
        f"{keyword} must be the filter's prediction",
        "Expected: dtype float32, the dtype of filtered_probs",
        "Got: dtype float64",
        "Hint:",
    ):
        assert piece in message, message


@pytest.mark.parametrize("covariate", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_public_smoothers_accept_the_filters_rows_in_its_dtype(covariate, dtype, x64):
    """The filter's own rows pass at either precision; the posterior keeps it."""
    inputs = _inputs()
    initial = jnp.asarray(inputs["initial_distribution"], dtype)
    log_likelihoods = jnp.asarray(inputs["log_likelihoods"], dtype)
    if covariate:
        run = filter_and_smooth_covariate(
            initial,
            jnp.asarray(inputs["discrete_transition_matrix"], dtype),
            jnp.asarray(inputs["continuous_transition_matrix"], dtype),
            jnp.asarray(inputs["state_ind"], jnp.int32),
            log_likelihoods,
        )
    else:
        run = filter_and_smooth(
            initial, jnp.asarray(inputs["transition_matrix"], dtype), log_likelihoods
        )
    assert run.filtered.dtype == run.predicted.dtype == run.predicted_next.dtype
    assert run.filtered.dtype == run.smoothed.dtype == dtype


@pytest.mark.parametrize("covariate", [False, True])
def test_public_smoothers_check_concrete_rows_a_jitted_function_closes_over(
    covariate,
):
    """Rows a jitted function closes over are concrete, so they are checked
    in its trace: valid rows smooth as they do eagerly, and invalid ones
    raise instead of failing on a traced summary."""
    run, smooth = _random_filter_and_smooth(covariate)
    smoothed = jax.jit(
        lambda: smooth(
            predicted_probs=run.predicted, predicted_probs_next=run.predicted_next
        )
    )()
    np.testing.assert_allclose(smoothed, run.smoothed, **FLOAT32_RELATIVE)
    nan_rows = jnp.full_like(run.predicted, jnp.nan)
    with pytest.raises(ValidationError, match="non-finite entries"):
        jax.jit(
            lambda: smooth(
                predicted_probs=nan_rows, predicted_probs_next=run.predicted_next
            )
        )()


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize(
    ("n_time", "got"),
    [
        (N_TIME + 0.5, f"Got: {N_TIME + 0.5} of type float"),
        (float("nan"), "Got: nan of type float"),
        (np.array([N_TIME, N_TIME]), "Got: shape (2,)"),
        (str(N_TIME), f"Got: '{N_TIME}' of type str"),
        (True, "Got: True of type bool"),
        (0, "Got: n_time = 0"),
        (-1, "Got: n_time = -1"),
        (N_TIME - 2, f"Got: n_time = {N_TIME - 2} with {N_TIME} rows and no ind"),
    ],
    ids=["fraction", "nan", "array", "string", "bool", "zero", "negative", "short"],
)
def test_public_smoothers_check_n_time(name, jit, n_time, got):
    """``n_time`` is a positive integer, and without ``ind`` at least the
    row count: a fraction would be truncated to the row count, and a shorter
    recording would zero the rows from ``n_time`` on. A concrete one is
    checked under ``jax.jit`` too, the rows traced."""
    function = PUBLIC_PASSES[name][0]

    def call(*args):
        return function(*args, n_time=n_time)

    with pytest.raises(ValidationError) as caught:
        (jax.jit(call) if jit else call)(*_public_args(name))
    message = str(caught.value)
    for piece in (
        "n_time must be the number of rows in the whole recording",
        "Expected: a positive integer",
        got,
        "Hint:",
    ):
        assert piece in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    "n_time", [np.int64(N_TIME), jnp.asarray(N_TIME)], ids=["numpy", "jax"]
)
def test_public_smoothers_accept_integer_scalars_as_n_time(name, n_time):
    """A NumPy integer or 0-d integer array equal to the row count is the
    whole recording, as the Python int is."""
    np.testing.assert_array_equal(
        _smooth(name, n_time=n_time), _smooth(name, n_time=N_TIME)
    )


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_report_empty_rows_given_ind(name):
    """No rows, ``ind`` given: the shape of the rows is reported, not a
    missing row after the last."""
    with pytest.raises(ValidationError) as caught:
        PUBLIC_PASSES[name][0](
            *_public_args(name, filtered_probs=np.zeros((0, N_BINS))),
            predicted_probs=np.zeros((0, N_BINS), np.float32),
            initial=None,
            predicted_probs_next=None,
            ind=np.arange(0),
        )
    message = str(caught.value)
    for piece in (
        "filtered_probs must have one row of state bins per time bin",
        f"Got: shape (0, {N_BINS})",
    ):
        assert piece in message, message


_STRANDED_INITIAL = {
    "initial": np.array([0.5, 0.5, 0.0], np.float32),
    "predicted_probs_next": np.zeros(N_BINS, np.float32),
}


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    "rows",
    [{"ind": np.arange(N_TIME), "n_time": N_TIME + 3}, {"n_time": N_TIME + 3}],
    ids=["ind", "n_time"],
)
def test_public_smoothers_refuse_mass_where_the_next_prediction_is_zero(name, rows):
    """Before the recording's end, a zero prediction of the row after the
    last makes that row's smoothed probability zero, so ``initial`` positive
    there cannot be its smoothed row; the posterior would silently be
    zeroed."""
    with pytest.raises(ValidationError) as caught:
        _smooth(name, **_STRANDED_INITIAL, **rows)
    message = str(caught.value)
    for piece in (
        "initial must be zero wherever predicted_probs_next is",
        "Got: initial 0.5 at state bin 0, where predicted_probs_next is 0",
        "Hint:",
    ):
        assert piece in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    "rows",
    [{"ind": np.arange(N_TIME), "n_time": N_TIME}, {"n_time": N_TIME}, {}],
    ids=["ind", "n_time", "whole"],
)
def test_public_smoothers_leave_the_next_rows_unchecked_at_the_recordings_end(
    name, rows
):
    """At the recording's end both rows after the last are unread, and a
    final prediction can be zero where any placeholder ``initial`` is not."""
    np.testing.assert_array_equal(
        _smooth(name, **_STRANDED_INITIAL, **rows), _smooth(name, **rows)
    )


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_ask_for_a_floating_prediction_of_integer_rows(name):
    """Integer rows and predictions: the message asks for a floating dtype
    instead of the integer dtype the prediction already has."""
    integer_rows = np.ones((N_TIME, N_BINS), np.int32)
    with pytest.raises(ValidationError) as caught:
        PUBLIC_PASSES[name][0](
            *_public_args(name)[:-1],
            integer_rows,
            predicted_probs=integer_rows,
        )
    message = str(caught.value)
    for piece in (
        "predicted_probs must be the filter's prediction",
        "Expected: a floating dtype",
        "Got: dtype int32",
    ):
        assert piece in message, message
    assert "Expected: dtype int32" not in message, message


def _bfloat16_filter(covariate):
    """A bfloat16 filter pass, its inputs exact in bfloat16, and a call that
    smooths its rows."""
    dtype = jnp.bfloat16
    initial = jnp.asarray([0.5, 0.25, 0.25], dtype)
    log_likelihoods = jnp.asarray(_inputs()["log_likelihoods"], dtype)
    if covariate:
        # Each bin's row sums to 1 over each discrete state's bins.
        continuous = jnp.asarray(np.tile([0.5, 0.5, 1.0], (N_BINS, 1)), dtype)
        discrete = jnp.full((N_TIME, N_STATES, N_STATES), 0.5, dtype)
        state_ind = jnp.asarray(STATE_IND, jnp.int32)
        (_, predicted_next), (filtered, predicted) = core.filter_covariate_dependent(
            initial, discrete, continuous, state_ind, log_likelihoods
        )

        def smooth(rows, **keywords):
            return core.smoother_covariate_dependent(
                discrete, continuous, state_ind, rows, **keywords
            )

    else:
        transition = jnp.asarray(np.tile([0.5, 0.25, 0.25], (N_BINS, 1)), dtype)
        (_, predicted_next), (filtered, predicted) = core.filter(
            initial, transition, log_likelihoods
        )

        def smooth(rows, **keywords):
            return core.smoother(transition, rows, **keywords)

    return filtered, predicted, predicted_next, smooth


@pytest.mark.parametrize("covariate", [False, True])
def test_public_smoothers_accept_the_filters_bfloat16_rows(covariate):
    """bfloat16, whose NumPy kind is not "f", is the filter's floating dtype:
    its rows smooth, and a fault in them is reported."""
    filtered, predicted, predicted_next, smooth = _bfloat16_filter(covariate)
    assert filtered.dtype == predicted.dtype == predicted_next.dtype
    assert filtered.dtype == jnp.bfloat16
    smoothed = smooth(
        filtered, predicted_probs=predicted, predicted_probs_next=predicted_next
    )
    assert smoothed.dtype == jnp.bfloat16
    assert np.all(np.isfinite(np.asarray(smoothed, np.float32)))
    for keywords, got in (
        ({"predicted_probs": predicted.at[2, 1].set(-0.5)}, "row 2, state bin 1"),
        (
            {
                "predicted_probs": predicted,
                "predicted_probs_next": predicted_next.at[0].set(-0.5),
            },
            "state bin 0",
        ),
    ):
        with pytest.raises(ValidationError) as caught:
            smooth(filtered, **keywords)
        message = str(caught.value)
        assert f"Got: minimum entry -0.5 at {got}" in message, message


@pytest.mark.parametrize("name", SMOOTHERS)
def test_public_smoothers_accept_a_large_finite_next_prediction(name):
    """The next prediction's sum is taken in float64: large finite float32
    entries, whose float32 sum overflows, are not reported as non-finite."""
    large = np.full(N_BINS, 3e38, np.float32)
    assert large.sum(dtype=np.float64) > np.finfo(np.float32).max
    smoothed = _smooth(
        name, predicted_probs_next=large, ind=np.arange(N_TIME), n_time=N_TIME + 3
    )
    assert np.all(np.isfinite(smoothed))


@pytest.mark.parametrize("name", SMOOTHERS)
@pytest.mark.parametrize(
    ("keyword", "value", "expected", "hint"),
    [
        (
            "predicted_probs_next",
            np.array([0.6, 0.5, -0.1], np.float32),
            "Expected: nonnegative, finite entries\n",
            "filter(...)[0][1]",
        ),
        (
            "predicted_probs",
            np.full((N_TIME, N_BINS), -1.0, np.float32),
            (
                "Expected: nonnegative, finite entries, positive wherever the "
                "filtered row is"
            ),
            "filter(...)[1][1]",
        ),
    ],
    ids=["next", "rows"],
)
def test_public_smoothers_describe_each_prediction(
    name, keyword, value, expected, hint
):
    """Each prediction's message names its own contract and source: only the
    predicted rows have filtered rows to be positive with."""
    with pytest.raises(ValidationError) as caught:
        _smooth(name, **{keyword: value})
    message = str(caught.value)
    assert expected in message, message
    assert hint in message.split("Hint:")[1], message
