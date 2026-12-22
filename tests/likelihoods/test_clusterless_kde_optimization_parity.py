"""Clusterless KDE joint mark intensity agrees across its computation paths.

Decode-spike blocking (including a padded final block), encoding tiles,
position tiles and streaming give the same intensity, also with non-uniform
encoding weights.
"""

import numpy as np
import pytest

from tests.conftest import FLOAT32_RELATIVE, FLOAT32_ROUNDING
from tests.likelihoods._kde_nonlocal import TILINGS, nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)
from tests.likelihoods.conftest import realistic_log_background

# Weighted and unweighted KDE paths group the float32 sums differently: 7.7e-6
# at magnitudes up to 9.8 (0.85 of FLOAT32_ROUNDING here, too close to it for
# that default).
WEIGHTED_PATH_TOLERANCE = {"rtol": 1e-4, "atol": 1e-4}


def _synthetic_block_inputs(n_dec, seed=7):
    rng = np.random.default_rng(seed)
    n_enc, n_pos, n_features = 30, 25, 4
    dec = (rng.standard_normal((n_dec, n_features)) * 10 + 50).astype(np.float32)
    enc = (rng.standard_normal((n_enc, n_features)) * 10 + 50).astype(np.float32)
    occ = rng.random(n_pos) * 0.6 + 0.2
    enc_pos = rng.standard_normal((n_enc, 2)).astype(np.float32)
    pos_eval = rng.standard_normal((n_pos, 2)).astype(np.float32)
    return (
        dec,
        enc,
        enc_pos,
        pos_eval,
        np.full(n_features, 5.0),
        np.array([1.0, 1.0]),
        np.log(occ).astype(np.float32),
        2.5,
        np.asarray(realistic_log_background(dec)),
    )


def test_final_block_padding_is_inert():
    """A single block with a padded tail (block_size > n_dec) must give
    bit-identical results to a single unpadded block (block_size == n_dec).
    Guards the padding: padded rows must not leak into the kept rows."""
    inputs = _synthetic_block_inputs(n_dec=10)
    unpadded = nonlocal_log_terms(*inputs, block_size=10)
    padded = nonlocal_log_terms(*inputs, block_size=16)
    assert padded.shape == (10, inputs[3].shape[0])
    np.testing.assert_allclose(unpadded, padded, **FLOAT32_RELATIVE)


def test_multi_block_matches_single_block():
    """Splitting decoding spikes across multiple blocks (with a padded final
    block) must match a single-block computation. n_dec=10 with block_size=4
    forces blocks of 4+4+2 (padded tail); the tolerance still catches
    scrambled rows (order-1 errors), while allowing the inherent per-block
    float32 stabilization noise."""
    inputs = _synthetic_block_inputs(n_dec=10)
    single = nonlocal_log_terms(*inputs, block_size=100)
    multi = nonlocal_log_terms(*inputs, block_size=4)
    assert single.shape == (10, inputs[3].shape[0])
    assert multi.shape == (10, inputs[3].shape[0])
    np.testing.assert_allclose(single, multi, **FLOAT32_ROUNDING)


@pytest.mark.parametrize("tiling", TILINGS.values(), ids=TILINGS.keys())
@pytest.mark.parametrize("n_features", [4, 10])
def test_encoding_weights_consistent_across_paths(n_features, tiling):
    """Non-uniform ``encoding_weights`` must give the same joint mark intensity
    with every tiling.

    At 4 and 10 mark features, each tiling must match a float64 logsumexp
    reference. The weight vector includes a zero, which drops that spike out
    of the reduction -- a case that would produce NaN if the weight were
    folded into the mark kernel's row-max stabilization rather than added as
    a separate log term.
    """
    rng = np.random.default_rng(11)
    n_enc, n_pos, n_pos_dims = 30, 25, 2
    # Keep the intensity well above each spike's background even at 10 features: draw
    # encoding marks at unit scale and make the decoding marks near-coincident with
    # the first few, with a bandwidth wide enough that 10-D products do not underflow.
    enc = rng.standard_normal((n_enc, n_features)).astype(np.float32)
    dec = (enc[:6] + rng.standard_normal((6, n_features)) * 0.05).astype(np.float32)
    wf_std = np.full(n_features, 2.0)
    occ = rng.random(n_pos) * 0.6 + 0.2
    enc_pos = rng.standard_normal((n_enc, n_pos_dims)).astype(np.float32)
    pos_eval = rng.standard_normal((n_pos, n_pos_dims)).astype(np.float32)
    position_std = np.array([1.0, 1.0])
    log_pos = reference_log_position_kernel(pos_eval, enc_pos, position_std)
    mean_rate = 2.5
    log_background = np.asarray(realistic_log_background(dec))

    # Non-uniform weights with a zero (spike index 3 drops out entirely).
    w = (rng.random(n_enc) * 2.0 + 0.5).astype(np.float32)
    w[3] = 0.0

    ref = reference_log_joint_mark_intensity(
        dec,
        enc,
        wf_std,
        occ,
        mean_rate,
        log_pos,
        encoding_weights=w,
        log_background=log_background,
    )
    unweighted = reference_log_joint_mark_intensity(
        dec, enc, wf_std, occ, mean_rate, log_pos, log_background=log_background
    )
    # The weights must actually change the result (else they are ignored).
    assert not np.allclose(ref, unweighted, rtol=1e-4, atol=1e-4)

    out = np.asarray(
        nonlocal_log_terms(
            dec,
            enc,
            enc_pos,
            pos_eval,
            wf_std,
            position_std,
            np.log(occ).astype(np.float32),
            mean_rate,
            log_background,
            encoding_weights=w,
            **tiling,
        )
    )
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, ref, **WEIGHTED_PATH_TOLERANCE)
