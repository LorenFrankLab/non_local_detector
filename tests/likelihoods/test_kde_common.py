import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common import (
    KDEModel,
    as_std_array,
    block_kde,
    block_log_kde,
    drop_zero_weight_samples,
    get_position_at_time,
    get_spikecount_per_time_bin,
    kde,
    kde_log_density,
    log_gaussian_pdf,
    log_kde,
    validate_population_lengths,
)
from tests.conftest import (
    EXACT,
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    precision_mode,
)
from tests.likelihoods.conftest import REGROUPED_FLOAT32

# A blocked float32 KDE against the unblocked one (0.02 to 0.3): 1.2e-7
# measured.
BLOCKED_KDE_FLOAT32 = {"rtol": 1e-5, "atol": 1e-7}

# The KDE at std 100 is a float32 mean of 100 nearly flat kernels, each from
# a scale, square, exp and normalization: 4-6 float32 ulp from the float64
# reference, too close to FLOAT32_RELATIVE's 8 to hold on every CPU.
WIDE_KERNEL_FLOAT32 = {"rtol": 1e-5, "atol": 0.0}


@pytest.mark.parametrize("sigma_kind", ["float32", "float64", "weak"])
def test_gaussian_mixed_dtype_preserves_true_division(sigma_kind):
    with precision_mode(True):
        x = jnp.array([0.4, 1.3, 2.2], dtype=jnp.float64)
        mean = jnp.float64(0.1)
        sigma = (
            0.7
            if sigma_kind == "weak"
            else jnp.asarray(
                0.7, dtype=jnp.float32 if sigma_kind == "float32" else jnp.float64
            )
        )
        reference = -0.5 * ((x - mean) / sigma) ** 2 - jnp.log(
            sigma * jnp.sqrt(2.0 * jnp.pi)
        )
        actual = log_gaussian_pdf(x, mean, sigma)
        assert actual.dtype == reference.dtype == jnp.float64
        np.testing.assert_allclose(actual, reference, **EXACT)


def test_gaussian_large_bandwidth_does_not_flush_standardized_coordinates():
    with precision_mode(False):
        sigma = np.float32(1e38)
        x = np.asarray([0, 1e38, 2e38], dtype=np.float32)
        reference = -0.5 * (x.astype(np.float64) / float(sigma)) ** 2 - np.log(
            float(sigma) * np.sqrt(2 * np.pi)
        )
        np.testing.assert_allclose(
            log_gaussian_pdf(jnp.asarray(x), jnp.float32(0), jnp.float32(sigma)),
            reference,
            **REGROUPED_FLOAT32,
        )


@pytest.mark.parametrize("x64", [False, True])
def test_integer_gaussian_and_kde_inputs_use_floating_arithmetic(x64):
    with precision_mode(x64):
        points = jnp.array([0, 1, 2])
        mean, sigma = jnp.array(0), jnp.array(1)
        expected = -0.5 * ((points - mean) / sigma) ** 2 - jnp.log(
            sigma * jnp.sqrt(2.0 * jnp.pi)
        )
        actual = log_gaussian_pdf(points, mean, sigma)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            kde(points[:, None], points[:, None], jnp.array([1]), jnp.ones(3)),
            kde(
                points[:, None].astype(actual.dtype),
                points[:, None].astype(actual.dtype),
                # Preserve the original bandwidth's normalization arithmetic;
                # only the coordinate true-division promotion is under test.
                jnp.array([1]),
                jnp.ones(3),
            ),
        )


def rng(seed=0):
    return np.random.default_rng(seed)


@pytest.mark.parametrize(
    "std",
    [
        2.0,  # Python float
        2,  # Python int
        np.float32(2.0),  # NumPy 32-bit scalar (missed by isinstance(int|float))
        np.float64(2.0),  # NumPy 64-bit scalar
        np.array(2.0),  # 0-d NumPy array (missed by isinstance(int|float))
        jnp.array(2.0),  # 0-d JAX scalar
    ],
)
def test_as_std_array_broadcasts_scalar_like_to_n_dims(std):
    """Every scalar-like std (including np.float32 / 0-d, which the old
    isinstance(std, int|float) check silently missed) broadcasts to (n_dims,)."""
    out = as_std_array(std, 3)
    assert out.shape == (3,)
    assert jnp.all(out == 2.0)


def test_as_std_array_passes_arrays_through():
    """A per-dimension array (ndim >= 1) is returned as-is (as a JAX array)."""
    std = jnp.array([1.0, 2.0, 3.0])
    out = as_std_array(std, 3)
    assert out.shape == (3,)
    assert jnp.allclose(out, std, **FLOAT32_ROUNDING)


def test_as_std_array_np_float32_matches_array_in_kde_model():
    """Behavioral guard: a NumPy-scalar std must broadcast per-dimension in
    KDEModel.predict, not stay 0-d and mis-broadcast against 2-D eval points."""
    samples = jnp.asarray(rng().standard_normal((40, 2)))
    eval_points = jnp.asarray(rng(1).standard_normal((7, 2)))
    scalar = KDEModel(std=np.float32(1.5)).fit(samples).predict(eval_points)
    array = KDEModel(std=jnp.array([1.5, 1.5])).fit(samples).predict(eval_points)
    assert scalar.shape == (7,)
    assert jnp.all(jnp.isfinite(scalar))
    assert jnp.allclose(scalar, array, **FLOAT32_ROUNDING)


def test_kde_and_block_kde_match_1d():
    r = rng(1)
    samples = r.normal(loc=0.0, scale=1.0, size=(200, 1))
    eval_points = np.linspace(-3, 3, 50)[:, None]
    std = jnp.array([1.0])
    w = jnp.ones((samples.shape[0],))

    base = kde(jnp.asarray(eval_points), jnp.asarray(samples), std, w)
    for bs in (1, 5, 17, 1000):
        blk = block_kde(
            jnp.asarray(eval_points),
            jnp.asarray(samples),
            std,
            block_size=bs,
            weights=w,
        )
        assert jnp.allclose(base, blk, **BLOCKED_KDE_FLOAT32)


def test_kde_and_block_kde_match_2d_weighted():
    r = rng(2)
    samples = r.normal(size=(150, 2))
    eval_points = r.normal(size=(40, 2))
    std = jnp.array([0.5, 1.25])
    weights = jnp.asarray(r.uniform(0.1, 2.0, size=(samples.shape[0],)))

    base = kde(jnp.asarray(eval_points), jnp.asarray(samples), std, weights)
    blk = block_kde(
        jnp.asarray(eval_points),
        jnp.asarray(samples),
        std,
        block_size=7,
        weights=weights,
    )
    assert jnp.allclose(base, blk, **FLOAT32_RELATIVE)


def test_kde_and_log_kde_raise_on_dimension_mismatch():
    """kde/log_kde must error, not silently truncate, when eval points, samples,
    and std disagree on n_dims.

    A ``strict=False`` zip over ``(eval_points.T, samples.T, std)`` stops at the
    shortest iterable, dropping trailing dimensions and returning a
    plausible-but-wrong density instead of raising.
    """
    eval_points = jnp.zeros((5, 3))
    samples = jnp.zeros((4, 2))  # 2-D samples vs 3-D eval points
    std = jnp.array([1.0, 1.0, 1.0])
    weights = jnp.ones((samples.shape[0],))

    with pytest.raises(
        ValueError, match=r"zip\(\) argument 2 is shorter than argument 1"
    ):
        kde(eval_points, samples, std, weights)
    with pytest.raises(
        ValueError, match=r"zip\(\) argument 2 is shorter than argument 1"
    ):
        log_kde(eval_points, samples, std, weights)


def test_kde_model_predict_raises_on_dimension_mismatch():
    """KDEModel fit on 2-D samples then predicting 3-D eval points must raise
    rather than silently truncating to the shared dimensions."""
    model = KDEModel(std=1.0).fit(jnp.zeros((10, 2)))
    with pytest.raises(
        ValueError, match=r"zip\(\) argument 2 is shorter than argument 1"
    ):
        model.predict(jnp.zeros((5, 3)))
    with pytest.raises(
        ValueError, match=r"zip\(\) argument 2 is shorter than argument 1"
    ):
        model.predict_log(jnp.zeros((5, 3)))


def test_kde_model_fit_rejects_bandwidth_of_wrong_dimension():
    """A per-dimension std that does not match the samples fails at fit."""
    with pytest.raises(ValidationError, match="wrong shape"):
        KDEModel(std=jnp.array([1.0, 1.0, 1.0])).fit(jnp.zeros((10, 2)))


@pytest.mark.parametrize("std", [0.0, -1.0, np.nan, np.inf, [1.0, 0.0]])
def test_kde_model_fit_rejects_unusable_bandwidth(std):
    """A zero, negative or non-finite std would give NaN densities."""
    with pytest.raises(ValidationError, match="std"):
        KDEModel(std=std).fit(jnp.zeros((10, 2)))


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (np.full(10, np.nan), "finite"),
        (np.r_[np.ones(9), np.inf], "finite"),
        (-np.ones(10), "non-negative"),
        (np.r_[np.ones(9), -1.0], "non-negative"),
        (np.ones(9), "shape"),
    ],
)
def test_kde_model_fit_rejects_invalid_weights(weights, match):
    """NaN or negative weights made ``predict`` return 0 silently."""
    with pytest.raises(ValidationError, match=match):
        KDEModel(std=1.0).fit(jnp.zeros((10, 2)), weights=weights)


@pytest.mark.parametrize(
    ("samples", "weights"),
    [(np.zeros((0, 2)), np.zeros(0)), (np.zeros((4, 2)), np.zeros(4))],
    ids=["empty", "zero-weight"],
)
def test_kde_model_without_mass_has_zero_density(samples, weights):
    """``predict``, ``predict_log`` and ``kde_log_density`` agree on zero mass."""
    model = KDEModel(std=1.0).fit(jnp.asarray(samples), weights=weights)
    points = jnp.zeros((3, 2))
    np.testing.assert_array_equal(np.asarray(model.predict(points)), 0.0)
    np.testing.assert_array_equal(np.asarray(model.predict_log(points)), -np.inf)
    np.testing.assert_array_equal(np.asarray(kde_log_density(model, points)), -np.inf)


def test_kde_model_predict_before_fit_raises():
    """predict/predict_log before fit raise a clear not-fitted RuntimeError
    (matching GaussianMixtureModel) rather than a bare AttributeError."""
    model = KDEModel(std=jnp.array([1.0, 1.0]))
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(jnp.zeros((3, 2)))
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict_log(jnp.zeros((3, 2)))


def test_log_kde_consistent_with_kde_log():
    r = rng(3)
    samples = r.normal(size=(120, 2))
    eval_points = r.normal(size=(30, 2))
    std = jnp.array([1.0, 0.75])
    weights = jnp.asarray(r.uniform(0.5, 1.5, size=(samples.shape[0],)))

    log_vals = log_kde(jnp.asarray(eval_points), jnp.asarray(samples), std, weights)
    lin_vals = kde(jnp.asarray(eval_points), jnp.asarray(samples), std, weights)
    # Use moderate tolerance; avoid -inf by clipping
    lin_vals = jnp.clip(lin_vals, min=1e-12)
    assert jnp.allclose(log_vals, jnp.log(lin_vals), **FLOAT32_ROUNDING)


def test_log_kde_zero_weight_sample_is_dropped():
    """A zero-weight sample must not change ``log_kde`` vs. omitting it entirely.

    Flooring a zero weight's log at LOG_EPS instead of -inf would let a zero-weight
    sample leak an ``EPS * kernel`` contribution into the log KDE. At an eval point
    that sits on the zero-weight sample but far from every positive-weight sample the
    legitimate density is ~0, so the leak dominates the result. Dropping the
    zero-weight sample (as the linear ``kde`` does exactly) must give the same value.
    """
    # Sample 0 (zero weight) sits at the origin; the positive-weight samples are far
    # away, and eval point 0 is at the origin -> only the leak can reach it.
    samples = jnp.array([[0.0, 0.0], [20.0, 20.0], [21.0, -21.0]])
    weights = jnp.array([0.0, 2.0, 1.5])
    eval_points = jnp.array([[0.0, 0.0], [20.0, 20.0], [5.0, 5.0]])
    std = jnp.array([1.0, 1.0])

    with_zero = log_kde(eval_points, samples, std, weights)
    without = log_kde(eval_points, samples[1:], std, weights[1:])

    assert jnp.allclose(with_zero, without, **FLOAT32_ROUNDING), (
        f"zero-weight sample leaked; max|diff|={jnp.abs(with_zero - without).max():.3e}"
    )


def test_block_log_kde_matches_log_kde():
    r = rng(4)
    samples = r.normal(size=(80, 1))
    eval_points = r.normal(size=(25, 1))
    std = jnp.array([0.8])
    weights = jnp.asarray(r.uniform(0.2, 3.0, size=(samples.shape[0],)))

    base = log_kde(jnp.asarray(eval_points), jnp.asarray(samples), std, weights)
    for bs in (1, 4, 16, 128):
        blk = block_log_kde(
            jnp.asarray(eval_points),
            jnp.asarray(samples),
            std,
            block_size=bs,
            weights=weights,
        )
        assert jnp.allclose(base, blk, **FLOAT32_ROUNDING)


def _gaussian_kde_reference(eval_points, samples, std, weights=None):
    """float64 product-Gaussian KDE, uniform weights by default, shape (n_eval,)."""
    return np.average(
        norm.pdf(eval_points[:, None, :], samples[None], np.asarray(std)).prod(axis=-1),
        axis=-1,
        weights=weights,
    )


def test_kde_model_predict_and_predict_log_match_the_gaussian_kde():
    r = rng(5)
    samples = r.normal(size=(50, 2)).astype(np.float32)
    eval_points = r.normal(size=(10, 2)).astype(np.float32)
    std = np.array([1.0, 2.0])
    model = KDEModel(std=jnp.asarray(std), block_size=5).fit(samples)
    expected = _gaussian_kde_reference(eval_points, samples, std)
    dens = model.predict(jnp.asarray(eval_points))
    log_dens = model.predict_log(jnp.asarray(eval_points))
    assert dens.shape == log_dens.shape == (eval_points.shape[0],)
    np.testing.assert_allclose(dens, expected, **FLOAT32_RELATIVE)
    np.testing.assert_allclose(log_dens, np.log(expected), **FLOAT32_ROUNDING)


def test_get_spikecount_per_time_bin_edges_and_outliers():
    time_edges = np.array([0.0, 1.0, 2.0, 3.0])
    # spikes include below-first, on edges, interior, and at last edge
    spikes = np.array([-0.5, 0.0, 0.4, 1.0, 2.99, 3.0, 3.5])
    counts = get_spikecount_per_time_bin(spikes, time_edges=time_edges)
    # Three bins [0, 1), [1, 2), [2, 3]: spikes outside [0, 3] are dropped, an
    # interior edge opens the bin to its right, and the last edge (3.0) closes
    # the final bin.
    assert counts.shape == (time_edges.shape[0] - 1,)
    assert counts.tolist() == [2, 1, 2]


def test_weights_scaling_invariance_and_reweighting_effect():
    r = rng(10)
    # Two clusters: near 0 and near 5
    samples = np.concatenate(
        [r.normal(0.0, 0.5, size=(200, 1)), r.normal(5.0, 0.5, size=(200, 1))], axis=0
    )
    eval_points = np.array([[0.0]])
    std = jnp.array([0.7])
    w_uniform = jnp.ones((samples.shape[0],))
    # Scale invariance: multiply weights by constant doesn't change
    dens1 = kde(jnp.asarray(eval_points), jnp.asarray(samples), std, w_uniform)
    dens2 = kde(jnp.asarray(eval_points), jnp.asarray(samples), std, 3.0 * w_uniform)
    assert jnp.allclose(dens1, dens2, **FLOAT32_RELATIVE)

    # Reweight: emphasize near 0, de-emphasize near 5 -> density at 0 increases
    w = np.ones(samples.shape[0])
    w[:200] = 2.0  # near 0
    w[200:] = 0.5  # near 5
    dens_reweighted = kde(
        jnp.asarray(eval_points), jnp.asarray(samples), std, jnp.asarray(w)
    )
    assert dens_reweighted > dens1


@pytest.mark.parametrize("std", [1e-6, 100.0])
def test_std_extremes_match_the_gaussian_kde(std):
    """Very narrow and very wide kernels keep the Gaussian KDE value.

    With std 1e-6 a point on a sample sees only that sample's peak,
    1 / (n * 2 pi * std**2), about 1.6e9, and points off the samples see zero;
    with std 100 every kernel is nearly flat at about 1 / (2 pi * 100**2).
    """
    r = rng(11)
    samples = r.normal(size=(100, 2)).astype(np.float32)
    eval_points = np.concatenate(
        [samples[:5], r.normal(size=(20, 2)).astype(np.float32)]
    )
    d = kde(
        jnp.asarray(eval_points),
        jnp.asarray(samples),
        jnp.array([std, std]),
        jnp.ones((samples.shape[0],)),
    )
    expected = _gaussian_kde_reference(eval_points, samples, [std, std])
    np.testing.assert_allclose(d, expected, **WIDE_KERNEL_FLOAT32)


def test_empty_eval_points_returns_empty():
    r = rng(12)
    samples = r.normal(size=(50, 2))
    eval_points = np.zeros((0, 2))
    std = jnp.array([1.0, 1.0])
    w = jnp.ones((samples.shape[0],))
    out = block_kde(
        jnp.asarray(eval_points), jnp.asarray(samples), std, block_size=7, weights=w
    )
    assert out.shape == (0,)


def test_empty_eval_points_kde_model_default_block_size():
    """KDEModel with block_size=None derives block_size from eval_points length.

    When eval_points is empty, block_size becomes 0, causing
    range(0, 0, 0) -> ValueError in block_kde/block_log_kde.
    """
    r = rng(20)
    samples = r.normal(size=(50, 2))
    eval_points = np.zeros((0, 2))
    model = KDEModel(std=jnp.array([1.0, 1.0]), block_size=None).fit(
        jnp.asarray(samples)
    )

    out = model.predict(jnp.asarray(eval_points))
    assert out.shape == (0,)

    out_log = model.predict_log(jnp.asarray(eval_points))
    assert out_log.shape == (0,)


def test_empty_eval_points_block_kde_zero_block_size():
    """block_kde and block_log_kde should handle block_size=0 without error."""
    r = rng(21)
    samples = r.normal(size=(50, 2))
    eval_points = np.zeros((0, 2))
    std = jnp.array([1.0, 1.0])
    w = jnp.ones((samples.shape[0],))

    out = block_kde(
        jnp.asarray(eval_points), jnp.asarray(samples), std, block_size=0, weights=w
    )
    assert out.shape == (0,)

    out_log = block_log_kde(
        jnp.asarray(eval_points), jnp.asarray(samples), std, block_size=0, weights=w
    )
    assert out_log.shape == (0,)


def test_dtype_parity_float32_float64():
    """The float32 KDE agrees with a float64 evaluation of the same inputs."""
    r = rng(13)
    samples64 = r.normal(size=(120, 2)).astype(np.float64)
    eval64 = r.normal(size=(15, 2)).astype(np.float64)
    with precision_mode(True):
        out64 = kde(
            jnp.asarray(eval64),
            jnp.asarray(samples64),
            jnp.array([0.9, 1.1], dtype=jnp.float64),
            jnp.ones((samples64.shape[0],), dtype=jnp.float64),
        )
        assert out64.dtype == jnp.float64
        out64 = np.asarray(out64)
    with precision_mode(False):
        out32 = kde(
            jnp.asarray(eval64.astype(np.float32)),
            jnp.asarray(samples64.astype(np.float32)),
            jnp.array([0.9, 1.1], dtype=jnp.float32),
            jnp.ones((samples64.shape[0],), dtype=jnp.float32),
        )
        assert out32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(out32, np.float64), out64, **FLOAT32_ROUNDING)


def test_get_position_at_time_linear_interpolation():
    # Simple 1D line; position equals time
    time = jnp.linspace(0.0, 10.0, 11)
    position = time[:, None]
    spike_times = jnp.array([0.0, 1.5, 5.0, 9.9])
    out = get_position_at_time(time, position, spike_times, env=None)
    # Expected equals spike_times in a column
    assert out.shape == (spike_times.shape[0], 1)
    assert jnp.allclose(out.squeeze(), spike_times, **FLOAT32_RELATIVE)


def test_validate_population_lengths_returns_common_length():
    """Matching parallel collections return their shared unit count."""
    n = validate_population_lengths(
        "neuron",
        spike_times=[np.zeros(3), np.zeros(0), np.zeros(5)],
        place_fields=np.zeros((3, 8)),
        mean_rates=jnp.zeros((3,)),
    )
    assert n == 3


def test_validate_population_lengths_no_populations_returns_zero():
    """No collections is a benign no-op that reports zero units."""
    assert validate_population_lengths("neuron") == 0


def test_validate_population_lengths_detects_short_non_first_collection():
    """A mismatch in a collection other than the first is still caught."""
    with pytest.raises(ValidationError, match="population lengths do not match") as exc:
        validate_population_lengths(
            "electrode",
            spike_times=[np.zeros(1), np.zeros(1), np.zeros(1)],
            joint_models=[None, None, None],
            mean_rates=jnp.zeros((2,)),  # short by one
        )
    message = str(exc.value)
    assert "mean_rates=2" in message
    assert "spike_times=3" in message


def test_drop_zero_weight_samples_preserves_density_and_shrinks_model():
    """Zero-weight samples add nothing to a weighted KDE, so dropping them keeps
    the density and stops every later evaluation from paying for them."""
    rng = np.random.default_rng(0)
    samples = rng.uniform(0.0, 100.0, size=(500, 2))
    weights = (np.arange(500) // 50 % 3 == 0).astype(float) * rng.uniform(0.5, 1.5, 500)
    eval_points = rng.uniform(0.0, 100.0, size=(64, 2))
    std = np.array([5.0, 5.0])

    kept_samples, kept_weights = drop_zero_weight_samples(samples, weights)
    full = KDEModel(std=std).fit(samples, weights)
    kept = KDEModel(std=std).fit(kept_samples, kept_weights)

    assert kept.samples_.shape[0] == np.count_nonzero(weights)
    np.testing.assert_allclose(
        kept.predict(eval_points), full.predict(eval_points), **FLOAT32_RELATIVE
    )
    # No positive weight: inputs are returned as-is (zero-exposure behavior).
    zeros = np.zeros(500)
    assert drop_zero_weight_samples(samples, zeros)[0] is samples


def _barrier_operand_sizes(jaxpr):
    sizes = []
    for equation in jaxpr.eqns:
        if equation.primitive.name == "optimization_barrier":
            sizes += [int(np.prod(var.aval.shape)) for var in equation.invars]
        for value in equation.params.values():
            for item in value if isinstance(value, (tuple, list)) else (value,):
                inner = getattr(item, "jaxpr", item)
                if hasattr(inner, "eqns"):
                    sizes += _barrier_operand_sizes(inner)
    return sizes


@pytest.mark.parametrize("x64", [False, True])
def test_kernel_matrix_barrier_is_vector_sized_for_float32_inputs(x64):
    from non_local_detector.likelihoods.common import _log_kernel_matrix

    with precision_mode(x64):
        n_eval, n_samples = 64, 2000
        eval_points = jnp.ones((n_eval, 2), jnp.float32)
        std = jnp.ones(2, jnp.float32)
        tiled = jax.make_jaxpr(_log_kernel_matrix)(
            eval_points, jnp.ones((n_samples, 2), jnp.float32), std
        )
        assert all(
            size <= max(n_eval, n_samples)
            for size in _barrier_operand_sizes(tiled.jaxpr)
        )
        # A singleton sample tail keeps its divisor guard.
        singleton = jax.make_jaxpr(_log_kernel_matrix)(
            eval_points, jnp.ones((1, 2), jnp.float32), std
        )
        assert _barrier_operand_sizes(singleton.jaxpr)


@pytest.mark.parametrize("log_space", [False, True])
def test_traced_block_kde_bounds_compiled_workspace(log_space):
    """Kernel workspace stays bounded when samples grow with the recording.

    A full 23.6 min clusterless recording evaluates the occupancy KDE at about
    40k decoding spikes against about 700k position samples. Row blocks of
    10,000 alone left a (rows x samples) workspace of 105.7 GiB.
    """
    import non_local_detector.likelihoods.common.kernel_density as kde_module

    traced = (
        kde_module._traced_block_log_kde if log_space else kde_module.traced_block_kde
    )
    compiled = (
        jax.jit(
            lambda points, samples, weights: traced(
                points, samples, jnp.ones(1), 10_000, weights
            )
        )
        .lower(
            jax.ShapeDtypeStruct((40_000, 1), jnp.float32),
            jax.ShapeDtypeStruct((700_000, 1), jnp.float32),
            jax.ShapeDtypeStruct((700_000,), jnp.float32),
        )
        .compile()
    )
    workspace = compiled.memory_analysis().temp_size_in_bytes
    assert workspace <= 4 * kde_module._KDE_BLOCK_KERNEL_BYTES, (
        f"{workspace / 2**30:.1f} GiB"
    )


def assert_kde_within_summation_rounding(
    actual, desired, points, samples, std, weights, log_space
):
    """Entrywise ``|actual - desired| <= 1e-6 |desired| + 2 eps sqrt(n) T``.

    ``actual`` and ``desired`` are float32 KDEs (log KDEs if ``log_space``) of
    the same inputs, shape (n_points,), whose ``n = n_samples`` weighted kernel
    terms were summed in different orders. ``T`` is each point's summed
    |terms| over the total weight: its float64 KDE, or 1 in log space.
    """
    # A float32 sum rounds at every addition, by up to half an epsilon of its
    # running total. Those roundings act like independent errors of either
    # sign, so they grow like a random walk: a sum of n terms stays within
    # about sqrt(n) * eps times its summed |terms|, far below the worst case,
    # which grows with n. The two KDEs sum the same terms in different orders
    # (a block's shape can select a different dot kernel), so each sum gets
    # that error, 2 * eps * sqrt(n) * T in all, on top of rtol for the
    # arithmetic after the sum. A log KDE moves by its mass's relative error,
    # and the mass's terms are positive, so there T is 1.
    eps = np.finfo(np.float32).eps
    n_terms = np.shape(samples)[0]
    summed_terms = (
        1.0
        if log_space
        else _gaussian_kde_reference(
            *(np.asarray(x, np.float64) for x in (points, samples, std, weights))
        )
    )
    actual = np.asarray(actual, dtype=np.float64)
    desired = np.asarray(desired, dtype=np.float64)
    assert actual.shape == desired.shape
    error = np.abs(actual - desired)
    bound = 1e-6 * np.abs(desired) + 2 * eps * np.sqrt(n_terms) * summed_terms
    worst = int(np.argmax(error / bound))
    assert np.all(error <= bound), (
        f"{int((error > bound).sum())} of {error.size} entries exceed the tolerance; "
        f"worst at {worst}: |{actual[worst]} - {desired[worst]}| = "
        f"{error[worst]:.3g} > {bound[worst]:.3g}"
    )


@pytest.mark.parametrize("log_space", [False, True])
def test_block_kde_rows_are_bounded_by_kernel_bytes(log_space, monkeypatch):
    """Eager blocks shrink so one block's kernel matrix fits the byte budget."""
    import non_local_detector.likelihoods.common.kernel_density as kde_module

    rng = np.random.default_rng(3)
    points = jnp.asarray(rng.normal(size=(300, 2)).astype(np.float32))
    samples = jnp.asarray(rng.normal(size=(5_000, 2)).astype(np.float32))
    weights = jnp.asarray(rng.uniform(size=5_000).astype(np.float32))
    std = jnp.array([0.7, 1.3])
    direct = (log_kde if log_space else kde)(points, samples, std, weights)

    # 64 rows of the kernel's dtype: float64 under x64 (8 bytes), else float32.
    itemsize = np.dtype(jax.dtypes.canonicalize_dtype(jnp.float64)).itemsize
    monkeypatch.setattr(kde_module, "_KDE_BLOCK_KERNEL_BYTES", 5_000 * itemsize * 64)
    kernel_name = "log_kde" if log_space else "kde"
    original = getattr(kde_module, kernel_name)
    rows = []

    def record(eval_points, *args):
        rows.append(eval_points.shape[0])
        return original(eval_points, *args)

    monkeypatch.setattr(kde_module, kernel_name, record)
    blocked = (block_log_kde if log_space else block_kde)(
        points, samples, std, 10_000, weights
    )

    assert max(rows) == 64
    assert sum(rows) == 300
    assert_kde_within_summation_rounding(
        blocked, direct, points, samples, std, weights, log_space
    )


@pytest.mark.parametrize("log_space", [False, True])
@pytest.mark.parametrize("all_float32", [False, True])
def test_block_rows_use_the_kernel_dtype(log_space, all_float32, monkeypatch):
    """Under x64 the kernel is float64 even when every operand is float32.

    Its accumulator starts as the default float, so sizing blocks by the
    operands alone assumed 4-byte elements and let the 8-byte kernel use twice
    the budget.
    """
    import non_local_detector.likelihoods.common.kernel_density as kde_module

    with precision_mode(True):
        rng = np.random.default_rng(3)
        points = jnp.asarray(rng.normal(size=(300, 2)).astype(np.float32))
        samples = jnp.asarray(rng.normal(size=(5_000, 2)).astype(np.float32))
        std = jnp.array([0.7, 1.3], dtype=jnp.float32 if all_float32 else None)
        weights = jnp.ones(5_000, dtype=jnp.float32) if all_float32 else None
        monkeypatch.setattr(kde_module, "_KDE_BLOCK_KERNEL_BYTES", 5_000 * 8 * 64)
        kernel_name = "log_kde" if log_space else "kde"
        original = getattr(kde_module, kernel_name)
        blocks = []

        def record(eval_points, *args):
            result = original(eval_points, *args)
            blocks.append((eval_points.shape[0], result.dtype.itemsize))
            return result

        monkeypatch.setattr(kde_module, kernel_name, record)
        (block_log_kde if log_space else block_kde)(
            points, samples, std, 10_000, weights
        )

    assert {itemsize for _, itemsize in blocks} == {8}
    assert max(rows for rows, _ in blocks) * 5_000 * 8 <= 5_000 * 8 * 64


@pytest.mark.parametrize("rows", [None, slice(0, 1), slice(3, 17), slice(20, 20)])
@pytest.mark.parametrize("prepared", [False, True])
def test_spike_counts_matrix_matches_per_neuron_counts(rows, prepared):
    """The population count matrix equals stacked per-neuron counts exactly."""
    from non_local_detector.likelihoods.common import (
        SpikeTimeOrder,
        spike_counts_matrix,
    )

    rng = np.random.default_rng(12)
    edges = np.arange(41) * 0.25
    spike_times = [
        np.sort(rng.uniform(-0.3, 10.3, 60)),
        rng.uniform(0.0, 10.0, 25),  # unsorted
        np.array([0.25, 0.25, 0.5, 10.0, 10.0]),  # duplicates, closed final edge
        np.array([]),
    ]
    order = SpikeTimeOrder() if prepared else None
    expected = np.stack(
        [
            get_spikecount_per_time_bin(
                times, row_slice=rows, time_edges=edges, _spike_time_order=order
            )
            for times in spike_times
        ],
        axis=1,
    )
    actual = spike_counts_matrix(
        spike_times,
        edges,
        "counts",
        disable_progress_bar=True,
        row_slice=rows,
        _spike_time_order=order,
    )

    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert spike_counts_matrix(
        [], edges, "counts", disable_progress_bar=True, row_slice=rows
    ).shape == (
        expected.shape[0],
        0,
    )


@pytest.mark.parametrize("log_space", [False, True])
def test_block_kde_runs_many_blocks_in_one_compiled_loop(log_space, monkeypatch):
    """More blocks than the unroll limit are one dispatch, not a Python loop.

    A 709k-sample occupancy KDE needs blocks of about 94 rows, so a full
    recording would otherwise dispatch thousands of small kernels per call.
    """
    import non_local_detector.likelihoods.common.kernel_density as kde_module

    rng = np.random.default_rng(4)
    points = jnp.asarray(rng.normal(size=(1_000, 1)).astype(np.float32))
    samples = jnp.asarray(rng.normal(size=(2_000, 1)).astype(np.float32))
    weights = jnp.asarray(rng.uniform(size=2_000).astype(np.float32))
    std = jnp.array([0.5])
    direct = (log_kde if log_space else kde)(points, samples, std, weights)

    # Blocks of 32 rows: 32 blocks, beyond the unrolled limit.
    monkeypatch.setattr(kde_module, "_KDE_BLOCK_KERNEL_BYTES", 2_000 * 4 * 32)
    kernel_name = "log_kde" if log_space else "kde"
    original = getattr(kde_module, kernel_name)
    calls = []

    def record(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(kde_module, kernel_name, record)
    blocked = (block_log_kde if log_space else block_kde)(
        points, samples, std, 10_000, weights
    )

    assert len(calls) <= 1  # traced once inside the compiled loop
    assert_kde_within_summation_rounding(
        blocked, direct, points, samples, std, weights, log_space
    )
