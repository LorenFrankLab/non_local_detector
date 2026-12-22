"""Vectorized clusterless KDE kernels and reductions against direct references.

``log_kde_distance`` against scipy's normal density, the scaled
GEMM joint-intensity reduction against a float64 logsumexp oracle, and the
degeneracy rules of ``_log_joint_from_log_marginal``.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.likelihoods.clusterless_kde import (
    _log_joint_from_log_marginal,
    log_kde_distance,
)
from non_local_detector.likelihoods.common import EPS, LOG_EPS
from non_local_detector.likelihoods.mark_reference import MarkReference
from tests.conftest import FLOAT32_ROUNDING
from tests.likelihoods._kde_nonlocal import TILINGS, nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)

# Float32 tiled GEMM log terms against a float64 logsumexp: 1.2e-5 at
# magnitudes up to 39 (0.53 of FLOAT32_ROUNDING here, too close to it for that
# default).
FLOAT64_REFERENCE_ATOL = 1e-4


def test_log_kde_distance_matches_scipy():
    """The log kernel product against scipy's float64 normal density.

    Measured max error: 3.4e-6 nats (|log| up to 26). Using the variance for
    the std is a 20-nat error; a normalizer off by sqrt(2) per dimension is
    1.4 nats.
    """
    rng = np.random.default_rng(42)
    eval_points = rng.standard_normal((30, 4))
    samples = rng.standard_normal((50, 4))
    std = rng.uniform(0.5, 2.0, 4)
    np.testing.assert_allclose(
        log_kde_distance(*(jnp.asarray(x) for x in (eval_points, samples, std))),
        reference_log_position_kernel(eval_points, samples, std),
        **FLOAT32_ROUNDING,
    )


class TestScaledGemmJointIntensity:
    """The scaled-GEMM reduction matches a logsumexp oracle for any mark dimension.

    Each spike's term is ``logaddexp(log joint intensity, log background)``; the
    reduction must be exact wherever the intensity can change that term, with
    any tiling.
    """

    @staticmethod
    def _background(dec_wf):
        """Realistic per-spike background: rate floor times a broad mark density."""
        reference = MarkReference(
            np.zeros(dec_wf.shape[1]), np.full(dec_wf.shape[1], 50.0)
        )
        return LOG_EPS + reference.log_density(np.asarray(dec_wf))

    @staticmethod
    def _make_test_data(rng, n_enc, n_dec, n_pos, n_wf):
        """Create realistic test kernels from simulated spike data."""
        enc_wf = rng.standard_normal((n_enc, n_wf)) * 50
        dec_wf = rng.standard_normal((n_dec, n_wf)) * 50
        enc_pos = rng.uniform(0, 200, (n_enc, 1))
        eval_pos = np.linspace(0, 200, n_pos)[:, None]
        occupancy = np.ones(n_pos) * 0.01
        return dec_wf, enc_wf, enc_pos, eval_pos, occupancy

    def _assert_matches(self, rng, n_enc, n_dec, n_pos, n_wf, tiling):
        dec_wf, enc_wf, enc_pos, eval_pos, occupancy = self._make_test_data(
            rng, n_enc, n_dec, n_pos, n_wf
        )
        background = self._background(dec_wf)
        wf_std, pos_std = np.full(n_wf, 24.0), np.array([3.5])
        result = nonlocal_log_terms(
            dec_wf.astype(np.float32),
            enc_wf.astype(np.float32),
            enc_pos.astype(np.float32),
            eval_pos.astype(np.float32),
            wf_std,
            pos_std,
            np.log(occupancy).astype(np.float32),
            5.0,
            background.astype(np.float32),
            **tiling,
        )
        reference = reference_log_joint_mark_intensity(
            dec_wf,
            enc_wf,
            wf_std,
            occupancy,
            5.0,
            reference_log_position_kernel(eval_pos, enc_pos, pos_std),
            log_background=background,
        )
        np.testing.assert_allclose(
            result, reference, rtol=0, atol=FLOAT64_REFERENCE_ATOL
        )

    # At 8 features many intensities sit far below LOG_EPS; they still count.
    # Feature count does not select an approximation: 9D is exact too.
    @pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
    @pytest.mark.parametrize(
        ("seed", "n_enc", "n_dec", "n_pos", "n_wf"),
        [(42, 500, 50, 100, 4), (42, 500, 50, 100, 8), (900, 1000, 100, 200, 9)],
        ids=["4d", "8d", "9d"],
    )
    def test_matches_logsumexp(self, seed, n_enc, n_dec, n_pos, n_wf, tiling):
        self._assert_matches(
            np.random.default_rng(seed), n_enc, n_dec, n_pos, n_wf, tiling
        )

    def test_matches_across_multiple_seeds(self):
        for seed in range(5):
            self._assert_matches(
                np.random.default_rng(seed * 100), 1000, 100, 200, 4, {}
            )

    @pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
    def test_zero_occupancy_bins_score_the_background(self, tiling):
        """A bin without support has zero intensity: the background explains it."""
        rng = np.random.default_rng(42)
        n_enc, n_dec, n_pos, n_wf = 100, 10, 20, 4
        enc_wf = (rng.standard_normal((n_enc, n_wf)) * 50).astype(np.float32)
        dec_wf = (rng.standard_normal((n_dec, n_wf)) * 50).astype(np.float32)
        log_occupancy = np.full(n_pos, np.log(0.01), np.float32)
        log_occupancy[[5, 15]] = -np.inf
        background = self._background(dec_wf).astype(np.float32)

        result = nonlocal_log_terms(
            dec_wf,
            enc_wf,
            rng.uniform(0, 20, (n_enc, 1)).astype(np.float32),
            np.arange(n_pos, dtype=np.float32)[:, None],
            np.full(n_wf, 24.0),
            np.array([30.0]),
            log_occupancy,
            5.0,
            background,
            **tiling,
        )

        np.testing.assert_array_equal(result[:, 5], background)
        np.testing.assert_array_equal(result[:, 15], background)
        assert jnp.all(result[:, 0] > background)


class TestLogJointFromLogMarginal:
    """The shared degeneracy combiner: zero support is ``-inf`` (the caller's
    background then explains the spike), and NaN (a broken computation)
    propagates."""

    def test_finite_marginal_matches_formula(self):
        """A supported bin returns log(mean_rate) + log_marginal - log(occ)."""
        log_marginal = jnp.array([[-2.0]])
        occupancy = jnp.array([0.5])
        out = _log_joint_from_log_marginal(log_marginal, 2.5, occupancy)
        expected = jnp.log(2.5) + (-2.0) - jnp.log(0.5)
        assert jnp.allclose(out[0, 0], expected, **FLOAT32_ROUNDING)

    def test_neg_inf_marginal_at_occupied_bin_is_zero_intensity(self):
        log_marginal = jnp.array([[-2.0, -jnp.inf]])
        occupancy = jnp.array([0.5, 0.5])
        out = _log_joint_from_log_marginal(log_marginal, 2.5, occupancy)
        assert jnp.isfinite(out[0, 0])
        assert jnp.isneginf(out[0, 1])

    def test_zero_occupancy_is_zero_intensity(self):
        log_marginal = jnp.array([[-2.0, -1.0]])
        occupancy = jnp.array([0.5, 0.0])
        out = _log_joint_from_log_marginal(log_marginal, 2.5, occupancy)
        assert jnp.isneginf(out[0, 1])

    def test_nan_marginal_propagates(self):
        """A NaN marginal signals a broken computation and must reach the HMM's
        NaN diagnostics rather than becoming a finite value."""
        log_marginal = jnp.array([[-2.0, jnp.nan]])
        occupancy = jnp.array([0.5, 0.5])
        out = _log_joint_from_log_marginal(log_marginal, 2.5, occupancy)
        assert jnp.isfinite(out[0, 0])
        assert jnp.isnan(out[0, 1])

    def test_nan_marginal_at_zero_occupancy_still_propagates(self):
        """Occupancy can underflow to exactly 0 in float32, so a NaN could
        co-occur with it; the zero-support rule must not hide it."""
        log_marginal = jnp.array([[jnp.nan, -1.0]])
        occupancy = jnp.array([0.0, 0.5])
        out = _log_joint_from_log_marginal(log_marginal, 2.5, occupancy)
        assert jnp.isnan(out[0, 0])
        finite = _log_joint_from_log_marginal(jnp.array([[2.0, -1.0]]), 2.5, occupancy)
        assert jnp.isneginf(finite[0, 0])

    def test_subeps_mean_rate_preserves_its_true_positive_log(self):
        """Positive rates retain their magnitude; nothing floors them."""
        log_marginal = jnp.array([[2.0, -1.0]])
        occupancy = jnp.array([0.5, 0.5])
        out_tiny = _log_joint_from_log_marginal(log_marginal, 1e-20, occupancy)
        out_eps = _log_joint_from_log_marginal(log_marginal, EPS, occupancy)
        assert jnp.all(out_tiny < out_eps)
        expected = jnp.log(1e-20) + log_marginal - jnp.log(occupancy)[None, :]
        assert jnp.allclose(out_tiny, expected, **FLOAT32_ROUNDING)
        assert jnp.allclose(
            out_eps - out_tiny, jnp.log(EPS / 1e-20), **FLOAT32_ROUNDING
        )

    def test_zero_mean_rate_is_zero_intensity(self):
        """A zero mean rate (fully de-weighted electrode) has zero intensity at
        every bin, even with a finite marginal."""
        log_marginal = jnp.array([[2.0, -1.0]])
        occupancy = jnp.array([0.5, 0.5])
        out = _log_joint_from_log_marginal(log_marginal, 0.0, occupancy)
        assert jnp.all(jnp.isneginf(out))
