"""Empty encoding tiles must be inert."""

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.likelihoods.common import _KDE_SAMPLE_TILE
from tests.conftest import assert_finite_allclose
from tests.likelihoods._kde_nonlocal import TILINGS, nonlocal_log_terms
from tests.likelihoods.conftest import realistic_log_background

# Zero-mass rows tiled apart from the rest: 3.1e-6 at magnitudes up to 2.4
# (0.90 of FLOAT32_ROUNDING here, too close to it for that default).
EMPTY_TILE_RTOL = 1e-4

# Tiled float32 terms against float64 direct products: 6.9e-6 at most over log
# terms of 1-36, 0.55 of FLOAT32_ROUNDING.
DIRECT_PRODUCT_TOL = {"rtol": 1e-4, "atol": 1e-5}


@pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
@pytest.mark.parametrize("empty_tile", [0, 1, 2, "all"])
def test_empty_encoding_tiles_match_independent_density(tiling, empty_tile):
    # 600 samples make two whole tiles and a partial last one.
    n_samples = 600
    enc = np.linspace(-1.0, 1.0, n_samples)[:, None]
    pos = np.linspace(0.0, 2.0, n_samples)[:, None]
    dec = np.array([[-0.7], [0.2], [0.6]])
    bins = np.array([[0.1], [0.8], [1.4]])
    occ = np.array([0.2, 0.4, 0.7])
    weights = np.linspace(0.5, 2.0, n_samples)
    if empty_tile == "all":
        weights[:] = 0.0
    else:
        weights[_KDE_SAMPLE_TILE * empty_tile : _KDE_SAMPLE_TILE * (empty_tile + 1)] = (
            0.0
        )
    log_background = np.asarray(realistic_log_background(dec))

    # Direct Gaussian products, with no max compensation or tiled reduction.
    mark_kernel = np.exp(-0.5 * (enc - dec.T) ** 2) / np.sqrt(2 * np.pi)
    position_kernel = np.exp(-0.5 * (pos - bins.T) ** 2) / np.sqrt(2 * np.pi)
    total = np.sum(weights)
    density = np.sum(
        weights[:, None, None] * mark_kernel[:, :, None] * position_kernel[:, None, :],
        axis=0,
    ) / (total if total > 0 else 1.0)
    positive = density > 0
    log_intensity = np.where(
        positive, np.log(np.where(positive, density, 1.0) * 0.7 / occ), -np.inf
    )
    expected = np.logaddexp(log_intensity, log_background[:, None])

    actual = nonlocal_log_terms(
        dec.astype(np.float32),
        enc.astype(np.float32),
        pos.astype(np.float32),
        bins.astype(np.float32),
        np.ones(1),
        np.ones(1),
        np.log(occ).astype(np.float32),
        0.7,
        log_background,
        encoding_weights=weights.astype(np.float32),
        **tiling,
    )
    assert_finite_allclose(actual, expected, DIRECT_PRODUCT_TOL)


@pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
@pytest.mark.parametrize("all_zero", [False, True])
def test_invalid_mark_is_not_hidden_by_empty_weights(tiling, all_zero):
    enc = np.zeros((9, 1), np.float32)
    enc[0, 0] = np.nan
    weights = np.zeros(9) if all_zero else np.ones(9)
    weights[:4] = 0.0
    actual = nonlocal_log_terms(
        np.zeros((2, 1), np.float32),
        enc,
        np.zeros((9, 1), np.float32),
        np.arange(3, dtype=np.float32)[:, None],
        np.ones(1),
        np.ones(1),
        np.zeros(3, np.float32),
        1.0,
        np.asarray(realistic_log_background(jnp.zeros((2, 1)))),
        encoding_weights=weights.astype(np.float32),
        **tiling,
    )
    assert np.isnan(actual).all()


@pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
def test_zero_mass_position_rows_do_not_poison_remaining_rows(tiling):
    """Samples whose position kernel is zero everywhere add nothing."""
    # Infinitely distant samples have a log position kernel of -inf; the
    # others sit at the bins with a flat kernel.
    positions = np.zeros((9, 1), np.float32)
    positions[:4] = np.inf
    log_background = np.asarray(realistic_log_background(jnp.zeros((2, 1))))
    actual = nonlocal_log_terms(
        np.zeros((2, 1), np.float32),
        np.zeros((9, 1), np.float32),
        positions,
        np.zeros((3, 1), np.float32),
        np.ones(1),
        np.ones(1),
        np.zeros(3, np.float32),
        1.0,
        log_background,
        **tiling,
    )
    expected = np.logaddexp(
        np.log(5 / 9 / (2 * np.pi)),
        np.broadcast_to(log_background[:, None], (2, 3)),
    )
    np.testing.assert_allclose(actual, expected, rtol=EMPTY_TILE_RTOL)
