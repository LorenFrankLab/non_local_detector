"""Position tiling (``pos_tile_size``) of the GEMM KDE path matches the untiled result."""

import numpy as np
import pytest

from tests.likelihoods._kde_nonlocal import nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)
from tests.likelihoods.conftest import realistic_log_background

POSITION_STD = np.array([3.0])
# The GEMM path takes the log of float32 sums of exp-scaled kernel products
# over 100 encoding spikes; its rounding reaches ~16 ulp of the log terms
# (|values| 9-19) whether tiles regroup the sums or a float64 reference is the
# comparison: tiled and untiled differ by 1.5e-5 on CI's x86 CPU (JAX 0.12.1),
# past FLOAT32_ROUNDING, and by 7.6e-6 on the lab's CPUs. Main's bound.
GEMM_LOG_TERMS_FLOAT32 = {"rtol": 1e-5, "atol": 1e-6}


def make_data(seed, n_enc, n_dec, n_features, n_pos, waveform_stds=None):
    """Spikes over a 1-D grid of ``n_pos`` unit bins with unit occupancy."""
    rng = np.random.default_rng(seed)
    if waveform_stds is None:
        waveform_stds = np.abs(rng.standard_normal(n_features)) + 0.5
    decoding = rng.standard_normal((n_dec, n_features)).astype(np.float32)
    return {
        "decoding_features": decoding,
        "encoding_features": rng.standard_normal((n_enc, n_features)).astype(
            np.float32
        ),
        "encoding_positions": rng.uniform(0, n_pos, (n_enc, 1)).astype(np.float32),
        "place_bin_centers": np.arange(n_pos, dtype=np.float32)[:, None],
        "waveform_std": np.broadcast_to(
            np.asarray(waveform_stds, np.float32), (n_features,)
        ),
        "position_std": POSITION_STD,
        "log_occupancy": np.zeros(n_pos, np.float32),
        "mean_rate": 5.0,
        "log_background": np.asarray(realistic_log_background(decoding)),
    }


@pytest.fixture
def tiling_test_data():
    """Test data with a large position grid."""
    return make_data(42, n_enc=100, n_dec=50, n_features=4, n_pos=500)


@pytest.mark.parametrize("use_streaming", [False, True], ids=["held", "streamed"])
def test_log_space_no_tiling_vs_tiling(tiling_test_data, use_streaming):
    """Position tiles match no tiling, with held or streamed position factors."""
    streaming = {"enc_tile_size": 256, "use_streaming": True} if use_streaming else {}
    result_no_tile = nonlocal_log_terms(**tiling_test_data)
    result_tiled = nonlocal_log_terms(
        **tiling_test_data, pos_tile_size=100, **streaming
    )

    assert result_no_tile.shape == result_tiled.shape
    assert np.allclose(result_no_tile, result_tiled, **GEMM_LOG_TERMS_FLOAT32), (
        f"Tiled and non-tiled results differ: "
        f"max diff = {np.abs(result_no_tile - result_tiled).max()}"
    )


def test_various_tile_sizes(tiling_test_data):
    """Test that various tile sizes all produce same result."""
    reference = nonlocal_log_terms(**tiling_test_data)

    for tile_size in [50, 100, 150, 250, 600]:  # Last one > n_pos (500)
        result_tiled = nonlocal_log_terms(**tiling_test_data, pos_tile_size=tile_size)

        assert np.allclose(reference, result_tiled, **GEMM_LOG_TERMS_FLOAT32), (
            f"Tile size {tile_size} produces different result: "
            f"max diff = {np.abs(reference - result_tiled).max()}"
        )


def test_tiling_edge_cases():
    """Tiles of one bin, and tiles that do not divide the bins evenly."""
    # 11 bins, a prime number, for uneven tiling.
    data = make_data(123, n_enc=10, n_dec=5, n_features=2, n_pos=11, waveform_stds=1.0)
    reference = nonlocal_log_terms(**data)
    result_tile_1 = nonlocal_log_terms(**data, pos_tile_size=1)
    result_tile_3 = nonlocal_log_terms(**data, pos_tile_size=3)

    assert np.allclose(reference, result_tile_1, **GEMM_LOG_TERMS_FLOAT32)
    assert np.allclose(reference, result_tile_3, **GEMM_LOG_TERMS_FLOAT32)


def test_tiled_gemm_matches_float64_reference(tiling_test_data):
    """The position-tiled GEMM path matches a float64 logsumexp reference."""
    data = tiling_test_data
    result_gemm_tiled = nonlocal_log_terms(**data, pos_tile_size=100)
    reference = reference_log_joint_mark_intensity(
        data["decoding_features"],
        data["encoding_features"],
        data["waveform_std"],
        np.exp(data["log_occupancy"]),
        data["mean_rate"],
        reference_log_position_kernel(
            data["place_bin_centers"], data["encoding_positions"], POSITION_STD
        ),
        log_background=data["log_background"],
    )

    assert np.allclose(result_gemm_tiled, reference, **GEMM_LOG_TERMS_FLOAT32)


def test_tiling_very_large_grid():
    """Ten position tiles over a 5000-bin grid match the untiled result."""
    n_dec, n_pos = 50, 5000
    data = make_data(456, n_enc=100, n_dec=n_dec, n_features=4, n_pos=n_pos)
    reference = nonlocal_log_terms(**data)
    result = nonlocal_log_terms(**data, pos_tile_size=500)

    assert result.shape == (n_dec, n_pos)
    assert np.all(np.isfinite(result))
    assert np.allclose(result, reference, **GEMM_LOG_TERMS_FLOAT32), (
        f"max diff = {np.abs(result - reference).max()}"
    )
