"""Blocked marked KDE estimation preserves the finished spike terms."""

import numpy as np
import pytest

from tests.likelihoods._kde_nonlocal import nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)
from tests.likelihoods.conftest import (
    FLOAT32_ROUNDING,
    realistic_log_background,
)

pytestmark = pytest.mark.unit

OCCUPANCY = np.array([0.2, 0.0, 0.7, 0.5])


def arguments(n_dec, n_enc, weight_kind):
    rng = np.random.default_rng(7304)
    decoding = rng.normal(size=(n_dec, 3)).astype(np.float32)
    weights = None
    if weight_kind != "none":
        weights = np.zeros(n_enc) if weight_kind == "zero" else rng.uniform(0, 2, n_enc)
    with np.errstate(divide="ignore"):  # bin 1 has zero occupancy
        log_occupancy = np.log(OCCUPANCY).astype(np.float32)
    return {
        "decoding_features": decoding,
        "encoding_features": rng.normal(size=(n_enc, 3)).astype(np.float32),
        "encoding_positions": rng.uniform(0, 4, (n_enc, 1)).astype(np.float32),
        "place_bin_centers": np.arange(4, dtype=np.float32)[:, None],
        "waveform_std": np.ones(3),
        "position_std": np.array([1.5]),
        "log_occupancy": log_occupancy,
        "mean_rate": 0.2,
        "log_background": np.asarray(realistic_log_background(decoding)),
        "encoding_weights": None if weights is None else weights.astype(np.float32),
    }


@pytest.mark.parametrize(("n_dec", "n_enc"), [(1, 0), (1, 7), (13, 9)])
@pytest.mark.parametrize("weight_kind", ["none", "zero", "weighted"])
def test_marked_blocks_match_finished_unblocked_intensity(n_dec, n_enc, weight_kind):
    values = arguments(n_dec, n_enc, weight_kind)
    actual = nonlocal_log_terms(**values, block_size=4)
    oracle = reference_log_joint_mark_intensity(
        values["decoding_features"],
        values["encoding_features"],
        values["waveform_std"],
        OCCUPANCY,
        values["mean_rate"],
        reference_log_position_kernel(
            values["place_bin_centers"],
            values["encoding_positions"],
            values["position_std"],
        ),
        encoding_weights=values["encoding_weights"],
        log_background=values["log_background"],
    )
    expected = nonlocal_log_terms(**values)
    assert actual.shape == (n_dec, 4)
    np.testing.assert_allclose(actual, expected, **FLOAT32_ROUNDING)
    np.testing.assert_allclose(actual, oracle, **FLOAT32_ROUNDING)
    assert np.isfinite(actual).all()
    # Zero occupancy: no intensity, so the term is the background.
    np.testing.assert_allclose(
        actual[:, 1], values["log_background"], **FLOAT32_ROUNDING
    )
