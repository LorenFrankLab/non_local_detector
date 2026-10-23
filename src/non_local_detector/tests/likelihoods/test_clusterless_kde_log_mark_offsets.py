"""Waveform offsets must preserve Gaussian distances and decoded evidence."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp  # type: ignore[import-untyped]

from non_local_detector import ClusterlessDecoder
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_kde import (
    _compute_log_mark_kernel_gemm,
    _expanded_log_mark_kernel,
    _expanded_mark_kernel_scale,
    _log_gaussian_normalizer,
    _scaled_mark_offsets,
    estimate_log_joint_mark_intensity,
    log_kde_distance,
)
from non_local_detector.tests.conftest import precision_mode
from non_local_detector.tests.likelihoods.conftest import (
    realistic_log_background,
    tolerance,
)

pytestmark = pytest.mark.unit


def _assert_allclose(actual, expected, x64=False):
    bounds = tolerance(x64)
    np.testing.assert_allclose(
        np.asarray(actual),
        np.asarray(expected),
        rtol=bounds["rtol"],
        atol=bounds["atol"],
    )


def _gaussian_log_kernel(decoding, encoding, std):
    """Float64 reference formed from each pair's original feature difference."""
    difference = (
        np.asarray(encoding, dtype=np.float64)[:, None, :]
        - np.asarray(decoding, dtype=np.float64)[None, :, :]
    ) / np.asarray(std, dtype=np.float64)
    return -0.5 * np.sum(difference**2, axis=-1) - np.sum(
        np.log(np.asarray(std, dtype=np.float64) * np.sqrt(2 * np.pi))
    )


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("n_features", [1, 4, 10])
def test_mark_kernel_preserves_nearby_distances_in_separated_clusters(x64, n_features):
    """A common origin cannot resolve nearby marks in every distant cluster."""
    with precision_mode(x64):
        dtype = "float64" if x64 else "float32"
        direction = np.where(np.arange(n_features) % 2, -1, 1).astype(dtype)
        encoding = np.array([0, 100000, 100024], dtype=dtype)[:, None] * direction
        decoding = np.array([100000, 100012, 0], dtype=dtype)[:, None] * direction
        std = np.full(n_features, 24.0, dtype=dtype)
        expected = _gaussian_log_kernel(decoding, encoding, std)
        actual = jax.jit(_compute_log_mark_kernel_gemm)(
            jnp.asarray(decoding), jnp.asarray(encoding), jnp.asarray(std)
        )
        assert np.isfinite(actual).all()
        _assert_allclose(actual, expected, x64)


def test_mark_kernel_identical_large_features_do_not_produce_nan():
    """Squaring the feature magnitude must not overflow before subtraction."""
    with precision_mode(False):
        base = np.float32(1e20)
        encoding = np.array([base, np.nextafter(base, np.float32(np.inf))])[:, None]
        decoding = np.array([[base]], dtype=np.float32)
        std = np.ones(1, dtype=np.float32)
        actual = jax.jit(_compute_log_mark_kernel_gemm)(
            jnp.asarray(decoding), jnp.asarray(encoding), jnp.asarray(std)
        )
        assert np.isfinite(actual).all()
        _assert_allclose(actual, _gaussian_log_kernel(decoding, encoding, std))


@pytest.mark.parametrize("x64", [False, True])
def test_mark_kernel_opposite_finite_features_with_large_bandwidth(x64):
    """A broad kernel can have finite distances even if feature subtraction overflows.

    The bandwidth keeps ``1 / sigma`` a normal float. From JAX 0.12, XLA
    divides by a scalar bandwidth by multiplying with its reciprocal, so a
    bandwidth within a factor of about 4 of the dtype's maximum flushes every
    distance to zero, overflowing or not.
    """
    with precision_mode(x64):
        dtype = "float64" if x64 else "float32"
        magnitude = np.float64(1e308) if x64 else np.float32(3e38)
        encoding = np.array([[magnitude], [-magnitude]], dtype=dtype)
        decoding = encoding[::-1].copy()
        sigma = magnitude / 16
        std = np.array([sigma], dtype=dtype)
        # The unlike pairs are exactly 32 standard deviations apart. Form the
        # normalizer separately: sigma * sqrt(2*pi) would overflow in float64.
        normalizer = -np.log(float(sigma)) - 0.5 * np.log(2 * np.pi)
        expected = normalizer - 0.5 * np.array([[32.0**2, 0.0], [0.0, 32.0**2]])
        actual = jax.jit(_compute_log_mark_kernel_gemm)(
            jnp.asarray(decoding), jnp.asarray(encoding), jnp.asarray(std)
        )
        assert np.isfinite(actual).all()
        _assert_allclose(actual, expected, x64)


@pytest.mark.parametrize(
    "dtype,encoding_value,decoding_value",
    [(np.uint16, 100, 124), (np.int16, 20000, -20000)],
)
def test_mark_kernel_integer_features_do_not_wrap(
    dtype, encoding_value, decoding_value
):
    """Raw ADC marks must be promoted before unsigned/signed subtraction."""
    encoding = np.array([[encoding_value]], dtype=dtype)
    decoding = np.array([[decoding_value]], dtype=dtype)
    std = np.array([24.0], dtype=np.float32)
    actual = jax.jit(_compute_log_mark_kernel_gemm)(
        jnp.asarray(decoding), jnp.asarray(encoding), jnp.asarray(std)
    )
    _assert_allclose(actual, _gaussian_log_kernel(decoding, encoding, std))


@pytest.mark.parametrize("n_features", [4, 10])
@pytest.mark.parametrize("path", ["full", "chunked", "streaming"])
def test_mark_offsets_match_weighted_gaussian_reference_on_every_path(n_features, path):
    """Both marginal algorithms retain weights and distances through tiling."""
    direction = np.where(np.arange(n_features) % 2, -1, 1).astype(np.float32)
    encoding = (
        np.array(
            [0, 24, 48, 100000, 100024, 100048, 100000, 100024, 100048],
            dtype=np.float32,
        )[:, None]
        * direction
    )
    decoding = np.array([100000, 100012], dtype=np.float32)[:, None] * direction
    std = np.full(n_features, 24.0, dtype=np.float32)
    encoding_position = np.linspace(0, 10, len(encoding), dtype=np.float32)[:, None]
    evaluation_position = np.linspace(0, 10, 5, dtype=np.float32)[:, None]
    position_std = np.array([2.0], dtype=np.float32)
    log_position = _gaussian_log_kernel(
        evaluation_position, encoding_position, position_std
    )
    weights = np.array([1, 0.5, 0, 2, 1, 0.25, 0.5, 0, 1], dtype=np.float32)
    log_weights = np.full(len(weights), -np.inf)
    log_weights[weights > 0] = np.log(
        weights[weights > 0].astype(float) / weights.sum()
    )
    # Keep every intensity above log_background + log(eps), the range where it
    # changes the spike's term and the estimate must be exact.
    occupancy = np.full(len(evaluation_position), 1e-6, dtype=np.float32)
    mean_rate = 5.0
    log_background = np.asarray(realistic_log_background(decoding), dtype=np.float64)
    log_intensity = (
        np.log(mean_rate)
        + logsumexp(
            _gaussian_log_kernel(decoding, encoding, std)[:, :, None]
            + log_position[:, None, :]
            + log_weights[:, None, None],
            axis=0,
        )
        - np.log(occupancy.astype(float))
    )
    assert (
        log_intensity > log_background[:, None] + np.log(np.finfo(np.float32).eps)
    ).all()
    expected = np.logaddexp(log_intensity, log_background[:, None])
    policy: dict[str, Any] = {}
    if path != "full":
        policy["enc_tile_size"] = 4
    if path == "streaming":
        policy.update(
            use_streaming=True,
            encoding_positions=jnp.asarray(encoding_position),
            position_eval_points=jnp.asarray(evaluation_position),
            position_std=jnp.asarray(position_std),
        )
    actual = estimate_log_joint_mark_intensity(
        jnp.asarray(decoding),
        jnp.asarray(encoding),
        jnp.asarray(std),
        jnp.asarray(occupancy),
        mean_rate,
        None if path == "streaming" else jnp.asarray(log_position),
        encoding_weights=jnp.asarray(weights),
        log_background=jnp.asarray(log_background, dtype=jnp.float32),
        **policy,
    )
    assert np.isfinite(actual).all()
    _assert_allclose(actual, expected)


@pytest.mark.parametrize("path", ["full", "chunked", "streaming"])
def test_public_decoder_posterior_is_invariant_to_waveform_translation(path):
    """Adding the same offset to training/decode marks preserves the posterior."""
    position_time = np.linspace(0, 10, 101)
    position = position_time[:, None]
    policy: dict[str, Any] = {}
    if path != "full":
        policy["enc_tile_size"] = 1
    if path == "streaming":
        policy["use_streaming"] = True

    def decode(offset):
        environment = Environment(place_bin_size=1.0, position_range=((0.0, 10.0),))
        decoder = ClusterlessDecoder(
            environments=[environment],
            infer_track_interior=False,
            clusterless_algorithm="clusterless_kde",
            clusterless_algorithm_params={
                "position_std": 1.0,
                "waveform_std": 24.0,
                "block_size": 16,
                "disable_progress_bar": True,
                **policy,
            },
        ).fit(
            position_time,
            position,
            [np.array([2.0, 8.0])],
            [np.array([[offset], [offset + 24.0]])],
        )
        result = decoder.predict(
            [np.array([0.001])],
            [np.array([[offset]])],
            time_edges=np.array([0.0, 0.002]),
        )
        return np.asarray(result.acausal_posterior)

    expected = decode(0.0)
    actual = decode(100000.0)
    assert np.isfinite(actual).all()
    _assert_allclose(actual.sum(), 1.0)
    _assert_allclose(actual, expected)


@pytest.fixture
def expanded_here(monkeypatch):
    """Enable the one-product kernel on this backend, and retrace around the test.

    Retracing makes patched module constants take effect and keeps them from
    leaking into other tests.
    """
    monkeypatch.setattr(
        clusterless_kde,
        "_EXPANDED_MARK_KERNEL_BACKENDS",
        frozenset({jax.default_backend()}),
    )
    estimate_log_joint_mark_intensity.clear_cache()
    yield
    estimate_log_joint_mark_intensity.clear_cache()


@pytest.mark.parametrize("n_features", [1, 4, 32])
def test_expanded_mark_kernel_error_is_within_its_rounding_bound(n_features):
    """The one-product kernel errs by at most k (|e|^2 + |d|^2) per entry.

    Marks spread over hundreds of bandwidths make the expansion's cancellation
    error visible; half the decoding spikes sit next to encoding spikes, where
    the kernel matters.
    """
    rng = np.random.default_rng(0)
    std = np.full(n_features, 24.0, np.float32)
    origin = rng.uniform(-1e4, 1e4, n_features)
    encoding = (origin + rng.normal(0, 300 * 24, (500, n_features))).astype(np.float32)
    decoding = (origin + rng.normal(0, 300 * 24, (300, n_features))).astype(np.float32)
    decoding[:150] = encoding[:150] + rng.normal(0, 24, (150, n_features))
    center = jnp.mean(jnp.asarray(encoding), axis=0)
    log_normalizer = _log_gaussian_normalizer(jnp.asarray(std), n_features)
    actual = jax.jit(_expanded_log_mark_kernel)(
        _scaled_mark_offsets(jnp.asarray(decoding), center, std, jnp.float32),
        _scaled_mark_offsets(jnp.asarray(encoding), center, std, jnp.float32),
        log_normalizer,
    )
    # Rounding never lifts a kernel above its peak, which the scaled
    # reduction's overflow bound relies on.
    assert (np.asarray(actual) <= np.asarray(log_normalizer)).all()
    expected = _gaussian_log_kernel(decoding, encoding, std)
    center = np.asarray(center, np.float64)
    encoding_sq_norms = np.sum(((encoding - center) / std) ** 2, axis=1)
    decoding_sq_norms = np.sum(((decoding - center) / std) ** 2, axis=1)
    bound = _expanded_mark_kernel_scale(n_features, np.float32) * (
        encoding_sq_norms[:, None] + decoding_sq_norms[None, :]
    )
    error = np.abs(np.asarray(actual, np.float64) - expected)
    # The cancellation is real: some entries err by more than 0.04 nats.
    assert error.max() > 0.04
    assert (error <= bound).all()


# The fewest features that take the one-product kernel.
N_EXPANDED_FEATURES = clusterless_kde._EXPANDED_MARK_KERNEL_MIN_FEATURES


def _two_cluster_marks(n_features=N_EXPANDED_FEATURES, n_far_encoding=2):
    """A large mark cluster near the encoding mean and a small one far away.

    The far cluster is 1000 bandwidths from the near one along each feature,
    which pulls the encoding mean about 5 bandwidths off the near cluster.
    """
    rng = np.random.default_rng(1)
    std = np.full(n_features, 24.0, np.float32)
    near = rng.uniform(-300, 300, n_features)
    far = near + 1000 * 24
    encoding = np.concatenate(
        [
            near + rng.normal(0, 24, (400 - n_far_encoding, n_features)),
            far + rng.normal(0, 24, (n_far_encoding, n_features)),
        ]
    ).astype(np.float32)
    decoding = np.concatenate(
        [
            near + rng.normal(0, 24, (20, n_features)),
            far + rng.normal(0, 24, (20, n_features)),
        ]
    ).astype(np.float32)
    encoding_positions = rng.uniform(0, 100, (400, 1)).astype(np.float32)
    bins = np.arange(0.5, 100, 2.0, dtype=np.float32)[:, None]
    log_position = np.asarray(
        log_kde_distance(
            jnp.asarray(bins),
            jnp.asarray(encoding_positions),
            jnp.asarray([5.0], jnp.float32),
        )
    )
    return decoding, encoding, std, log_position


def _two_cluster_intensity(decoding, encoding, std, log_position, occupancy):
    """Each spike's log intensity from float64 brute force (uniform weights, unit rate)."""
    log_marginal = logsumexp(
        _gaussian_log_kernel(decoding, encoding, std)[:, :, None]
        + log_position.astype(np.float64)[:, None, :],
        axis=0,
    ) - np.log(len(encoding))
    return log_marginal - np.log(occupancy.astype(np.float64))[None, :]


def _two_cluster_case(infinite_mark=False):
    """Marks, inputs, background and float64 reference terms of the two clusters.

    Each spike's background lies 5 nats below its largest intensity, so the
    intensity dominates the term and every kernel peak lies within the scaled
    reduction's window: only the expanded kernel's bound can flag a spike.
    """
    decoding, encoding, std, log_position = _two_cluster_marks()
    if infinite_mark:
        encoding[0, 1] = np.inf
    occupancy = np.full(log_position.shape[1], 0.01, np.float32)
    log_intensity = _two_cluster_intensity(
        decoding, encoding, std, log_position, occupancy
    )
    log_background = (log_intensity.max(axis=1) - 5).astype(np.float32)
    expected = np.logaddexp(log_intensity, log_background.astype(np.float64)[:, None])
    inputs = (decoding, encoding, std, log_position, occupancy, log_background)
    return inputs, expected


def _estimate_two_cluster_terms(
    decoding, encoding, std, log_position, occupancy, log_background
):
    return np.asarray(
        estimate_log_joint_mark_intensity(
            jnp.asarray(decoding),
            jnp.asarray(encoding),
            jnp.asarray(std),
            jnp.asarray(occupancy),
            1.0,
            jnp.asarray(log_position),
            log_background=jnp.asarray(log_background),
        ),
        np.float64,
    )


@pytest.mark.parametrize("infinite_mark", [False, True])
def test_expanded_mark_kernel_spikes_above_tolerance_are_recomputed_exactly(
    expanded_here, monkeypatch, infinite_mark
):
    """Spikes far from the encoding mean exceed the tolerance; the rest do not.

    Without the bound, the far spikes' intensities err by more than the
    tolerance. With it, only they are recomputed: the near spikes keep their
    one-product values bit for bit (which differ from their recomputed
    values), and every spike is within the tolerance
    of the float64 reference. An infinite encoding mark is centered out and
    masked rather than spread to every spike.
    """
    inputs, expected = _two_cluster_case(infinite_mark)
    near, far = slice(0, 20), slice(20, 40)
    actual = _estimate_two_cluster_terms(*inputs)
    tolerance = clusterless_kde._EXPANDED_MARK_KERNEL_TOLERANCE
    assert np.abs(actual - expected).max() <= tolerance

    estimate_log_joint_mark_intensity.clear_cache()
    monkeypatch.setattr(clusterless_kde, "_EXPANDED_MARK_KERNEL_TOLERANCE", np.inf)
    unchecked = _estimate_two_cluster_terms(*inputs)
    assert np.abs(unchecked[far] - expected[far]).max() > tolerance
    np.testing.assert_array_equal(actual[near], unchecked[near])
    # Recomputing every spike changes the near ones: they were not recomputed.
    estimate_log_joint_mark_intensity.clear_cache()
    monkeypatch.setattr(clusterless_kde, "_EXPANDED_MARK_KERNEL_TOLERANCE", -np.inf)
    recomputed = _estimate_two_cluster_terms(*inputs)
    assert (actual[near] != recomputed[near]).any()


@pytest.mark.parametrize(
    "per_kernel,n_features,other_backend,expanded",
    [
        (False, N_EXPANDED_FEATURES, False, True),
        (True, N_EXPANDED_FEATURES, False, False),
        (False, N_EXPANDED_FEATURES - 1, False, False),
        (False, N_EXPANDED_FEATURES, True, False),
    ],
    ids=["shared", "per-kernel", "few-features", "other-backend"],
)
def test_expanded_mark_kernel_serves_shared_bandwidths_of_many_features(
    expanded_here, monkeypatch, per_kernel, n_features, other_backend, expanded
):
    """Per-kernel bandwidths, few features and other backends keep the loop."""
    if other_backend:
        monkeypatch.setattr(
            clusterless_kde, "_EXPANDED_MARK_KERNEL_BACKENDS", frozenset()
        )
    traced = []

    def spy(*args):
        traced.append(True)
        return _expanded_log_mark_kernel(*args)

    monkeypatch.setattr(clusterless_kde, "_expanded_log_mark_kernel", spy)
    decoding, encoding, std, log_position = _two_cluster_marks(n_features)
    if per_kernel:
        std = np.broadcast_to(std, encoding.shape).copy()
    _estimate_two_cluster_terms(
        decoding,
        encoding,
        std,
        log_position,
        np.full(log_position.shape[1], 0.01, np.float32),
        realistic_log_background(decoding),
    )
    assert bool(traced) is expanded


@pytest.mark.parametrize(
    "encoding,decoding,check_gradients",
    [
        (np.r_[np.linspace(-2, 2, 49), 1e21], [0.0, 0.5, 1e21], True),
        # The per-feature kernel's own gradients are NaN at these magnitudes.
        (np.array([3e38, -3e38, -3e38]), [3e38, -3e38, 0.0], False),
    ],
    ids=["squared-offset-overflows", "offset-overflows"],
)
def test_expanded_mark_kernel_overflowing_marks_stay_finite_and_exact(
    expanded_here, encoding, decoding, check_gradients
):
    """Marks whose scaled offsets overflow take the exact kernel.

    A mark far from the encoding mean overflows its squared offset; a mark of
    one sign, against a mean of the other, overflows the offset itself. The
    kernel masks overflowed rows, so the intensities, and where the
    per-feature kernel has them the gradients, stay finite, and every spike
    still matches the float64 reference.
    """
    std = np.ones(N_EXPANDED_FEATURES, np.float32)
    encoding = np.repeat(np.asarray(encoding, np.float32)[:, None], len(std), axis=1)
    decoding = np.repeat(np.asarray(decoding, np.float32)[:, None], len(std), axis=1)
    log_position = np.zeros((len(encoding), 3), np.float32)
    occupancy = np.ones(3, np.float32)
    log_background = realistic_log_background(decoding)

    def terms(decoding, encoding):
        return estimate_log_joint_mark_intensity(
            decoding,
            encoding,
            jnp.asarray(std),
            jnp.asarray(occupancy),
            1.0,
            jnp.asarray(log_position),
            log_background=log_background,
        )

    actual = np.asarray(terms(jnp.asarray(decoding), jnp.asarray(encoding)))
    expected = np.logaddexp(
        _two_cluster_intensity(decoding, encoding, std, log_position, occupancy),
        np.asarray(log_background, np.float64)[:, None],
    )
    _assert_allclose(actual, expected)
    if not check_gradients:
        return
    gradients = jax.grad(lambda d, e: terms(d, e).sum(), argnums=(0, 1))(
        jnp.asarray(decoding), jnp.asarray(encoding)
    )
    assert all(np.isfinite(gradient).all() for gradient in gradients)
