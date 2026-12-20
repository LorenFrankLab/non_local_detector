"""Encoding/position tiles preserve the log-space KDE and its background term."""

import jax.numpy as jnp
import numpy as np
import pytest

from tests.conftest import FLOAT32_ROUNDING, precision_mode, tolerance
from tests.likelihoods._kde_nonlocal import nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)
from tests.likelihoods.conftest import realistic_log_background

# Streamed tiles regroup the float32 log-sum-exps of the finished oracle and
# the baseline: up to 7.8e-6 (0.94 of FLOAT32_ROUNDING here; other CPUs
# round tiles differently). Main's bound.
STREAMED_TILES_FLOAT32 = {"rtol": 1e-6, "atol": 1e-5}

# Float32 tiles against float64: measured at most 1.1e-5 absolute on terms of
# order 5-40 (an eighth of this bound), past FLOAT32_ROUNDING's 0.5 margin;
# dropping one encoding spike moves terms by 0.24 or more.
TILE_TOLERANCE = {"rtol": 1e-5, "atol": 1e-5}


def weights_for(n_samples, kind):
    if kind == "none":
        return None
    return jnp.asarray(
        np.zeros(n_samples)
        if kind == "zero"
        else np.random.default_rng(7421).uniform(0, 2, n_samples)
    )


def joint_inputs(n_decoding, n_encoding, n_positions, weight_kind, n_position_dims=2):
    rng = np.random.default_rng(7423)
    decoding_features = jnp.asarray(rng.normal(size=(n_decoding, 3)))
    return {
        "decoding_features": decoding_features,
        "encoding_features": jnp.asarray(rng.normal(size=(n_encoding, 3))),
        "encoding_positions": jnp.asarray(
            rng.normal(size=(n_encoding, n_position_dims))
        ),
        "place_bin_centers": jnp.asarray(
            rng.normal(size=(n_positions, n_position_dims))
        ),
        "waveform_stds": jnp.asarray([0.7, 1.1, 1.3]),
        "position_std": jnp.asarray([0.8, 1.2][:n_position_dims]),
        "occupancy": jnp.asarray(
            np.where(np.arange(n_positions) == 1, 0.0, rng.uniform(0.2, 1, n_positions))
        ),
        "mean_rate": 0.2,
        "encoding_weights": weights_for(n_encoding, weight_kind),
        "log_background": realistic_log_background(decoding_features),
    }


def _reference_arguments(values):
    """``values`` in the float64 references' positional order."""
    return (
        values["decoding_features"],
        values["encoding_features"],
        values["waveform_stds"],
        values["occupancy"],
        values["mean_rate"],
        reference_log_position_kernel(
            values["place_bin_centers"],
            values["encoding_positions"],
            values["position_std"],
        ),
    )


def joint_oracle(values):
    """Float64 finished terms ``logaddexp(log intensity, log background)``."""
    return reference_log_joint_mark_intensity(
        *_reference_arguments(values),
        encoding_weights=values["encoding_weights"],
        log_background=values["log_background"],
    )


def _estimate(values, **options):
    with np.errstate(divide="ignore"):  # bin 1 has zero occupancy
        log_occupancy = np.log(np.asarray(values["occupancy"]))
    return nonlocal_log_terms(
        values["decoding_features"],
        values["encoding_features"],
        values["encoding_positions"],
        values["place_bin_centers"],
        values["waveform_stds"],
        values["position_std"],
        log_occupancy,
        values["mean_rate"],
        values["log_background"],
        encoding_weights=values["encoding_weights"],
        **options,
    )


def baseline_joint(values):
    """Untiled estimate with each electrode's position factors held."""
    return _estimate(values)


def streamed_joint(values, encoding_tile_size=256, position_tile_size=3, block_size=5):
    """Estimate forming the position factors per group of tiles and position tile."""
    return _estimate(
        values,
        block_size=block_size,
        enc_tile_size=encoding_tile_size,
        pos_tile_size=position_tile_size,
        use_streaming=True,
    )


@pytest.mark.parametrize("x64", [False, True])
@pytest.mark.parametrize("shape", [(1, 0, 5), (1, 7, 5), (13, 9, 7), (13, 600, 7)])
@pytest.mark.parametrize("weight_kind", ["none", "zero", "weighted"])
def test_joint_tiles_match_finished_oracle(x64, shape, weight_kind):
    with precision_mode(x64):
        values = joint_inputs(*shape, weight_kind)
        actual = streamed_joint(values)
        oracle = joint_oracle(values)
        assert actual.shape == (shape[0], shape[2])
        np.testing.assert_allclose(
            actual, oracle, **tolerance(x64, STREAMED_TILES_FLOAT32)
        )
        np.testing.assert_allclose(
            actual, baseline_joint(values), **tolerance(x64, STREAMED_TILES_FLOAT32)
        )


@pytest.mark.parametrize("n_position_dims", [1, 2])
@pytest.mark.parametrize(
    ("encoding_tile_size", "position_tile_size", "block_size"),
    [
        # One tile per group, a partial last position tile and decoding block.
        (256, 3, 5),
        # Groups of two tiles, the last one partial; one decoding block.
        (512, None, 16),
        # Fewer samples than a tile: one tile per group.
        (1, None, 16),
        # A limit above the encoding count.
        (4096, None, 16),
    ],
)
def test_streamed_tilings_match_finished_oracle(
    n_position_dims, encoding_tile_size, position_tile_size, block_size
):
    """Every encoding, position and decoding tiling gives the finished terms."""
    values = joint_inputs(13, 600, 7, "weighted", n_position_dims)
    actual = streamed_joint(values, encoding_tile_size, position_tile_size, block_size)
    oracle = joint_oracle(values)
    # Away from the zero-occupancy bin the background must not mask the
    # intensity, or the comparison is vacuous.
    supported = np.asarray(values["occupancy"]) > 0
    background = np.asarray(values["log_background"])[:, None]
    assert np.all(oracle[:, supported] > background + 1.0)
    np.testing.assert_allclose(actual, oracle, **TILE_TOLERANCE)
    np.testing.assert_allclose(actual, baseline_joint(values), **TILE_TOLERANCE)


@pytest.mark.parametrize("weight_kind", ["none", "zero"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_nonfinite_inputs_keep_baseline_masks_and_background(weight_kind, value):
    values = joint_inputs(7, 6, 5, weight_kind)
    values["encoding_features"] = values["encoding_features"].at[2, 0].set(value)
    actual = streamed_joint(values)
    expected = baseline_joint(values)
    np.testing.assert_array_equal(np.isfinite(actual), np.isfinite(expected))
    np.testing.assert_allclose(actual, expected, **FLOAT32_ROUNDING, equal_nan=True)


def test_float32_inputs_match_the_untiled_dtype_under_x64():
    with precision_mode(True):
        values = {
            key: (value.astype(jnp.float32) if hasattr(value, "dtype") else value)
            for key, value in joint_inputs(7, 6, 5, "weighted").items()
        }
        actual = streamed_joint(values)
        expected = baseline_joint(values)
        assert actual.dtype == expected.dtype
        np.testing.assert_allclose(actual, expected, **FLOAT32_ROUNDING)
