"""Clusterless KDE log joint mark intensity stays exact in deep tails.

Each spike's intensity must match a float64 reference wherever it can change
the background term, must not depend on the other spikes in its batch, and
must survive the grouped exact-path repair, encoding and position tiles,
streamed position kernels and mixed precision.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_kde import _repair_flagged_in_groups
from non_local_detector.likelihoods.common import (
    _KDE_SAMPLE_TILE,
    compute_log_mark_kernel_gemm,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    precision_mode,
    tolerance,
)
from tests.likelihoods._kde_nonlocal import nonlocal_log_terms
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)
from tests.likelihoods.conftest import realistic_log_background

# Float32 log KDEs of one decoding batch against another, above the cutoff
# (14 to 300 nats): 6e-5 measured.
BATCHED_LOG_KDE_FLOAT32 = {"rtol": 0.0, "atol": 1e-4}

# Float32 batches against a float64 logaddexp: 1.2e-5 at magnitudes up to 64
# (0.65 of FLOAT32_ROUNDING here, too close to it for that default).
BACKGROUND_LOGADDEXP_ATOL = 1e-4

# Below ``log_background + log(eps)`` an intensity cannot change a float32 term.
LOG_FLOAT32_EPS = np.log(np.finfo(np.float32).eps)
# A position bandwidth whose kernel peaks at exactly 1 (log 0).
UNIT_PEAK_STD = 1 / np.sqrt(2 * np.pi)
PLACE_FIELD_STD = np.array([6.0])
STREAMED = {"enc_tile_size": 256, "use_streaming": True}
# Closed-form tail intensities: float32 kernel exponents, normalizers and
# log rates of 30-150 nats cancel to a log intensity of 10-20, so their
# rounding is about ten times that of the result.
TAIL_CLOSED_FORM_TOL = {"rtol": 1e-5, "atol": 3e-5}
JOINT_CLOSED_FORM_TOL = {"rtol": 1e-5, "atol": 1e-4}
# Float32 terms with some spikes on the exact repair against a float64
# reference: 2.2e-4 at most over log terms of 12 to 1e4, 0.51 of FLOAT32_ROUNDING.
EXACT_REPAIR_TOL = {"rtol": 1e-5, "atol": 1e-3}
# A mixed-precision exact-path log term (about 22) against float64: 0.33 of
# FLOAT32_ROUNDING on the A100.
MIXED_PRECISION_TOL = {"rtol": 1e-5, "atol": 1e-4}


def _place_field_tile(seed=3, n_enc=400, n_dec=60, waveform_std=8.0):
    """Units with separated 4D uV marks and place fields on a 300 cm track.

    Returns decoding and encoding marks, mark bandwidths, the occupancy,
    encoding positions and bin centers.
    """
    rng = np.random.default_rng(seed)
    n_units = 12
    field_centers = rng.uniform(0, 300, n_units)
    mark_means = rng.uniform(40, 300, (n_units, 4))
    unit = rng.integers(0, n_units, n_enc)
    encoding_positions = np.clip(field_centers[unit] + rng.normal(0, 8, n_enc), 0, 300)
    encoding = mark_means[unit] + rng.normal(0, 12, (n_enc, 4))
    decoding = mark_means[rng.integers(0, n_units, n_dec)] + rng.normal(
        0, 12, (n_dec, 4)
    )
    decoding[: n_dec // 10] = rng.uniform(0, 500, (n_dec // 10, 4))
    bins = np.arange(0.5, 300, 1.0)[:, None]
    return (
        decoding.astype(np.float32),
        encoding.astype(np.float32),
        np.full(4, waveform_std, np.float32),
        np.full(bins.shape[0], 1.0 / 300, np.float32),
        encoding_positions[:, None].astype(np.float32),
        bins.astype(np.float32),
    )


def _terms(tile, log_background, **tiling):
    """Non-local terms of a place-field tile."""
    decoding, encoding, stds, occupancy, positions, bins = tile
    return np.asarray(
        nonlocal_log_terms(
            decoding,
            encoding,
            positions,
            bins,
            stds,
            PLACE_FIELD_STD,
            np.log(occupancy),
            1.0,
            log_background,
            **tiling,
        )
    )


def _reference(tile):
    """Float64 log intensity of a place-field tile."""
    decoding, encoding, stds, occupancy, positions, bins = tile
    return reference_log_joint_mark_intensity(
        decoding,
        encoding,
        stds,
        occupancy,
        1.0,
        reference_log_position_kernel(bins, positions, PLACE_FIELD_STD),
    )


def _single_bin_terms(
    decoding, encoding, std, log_position, occupancy, log_background, **tiling
):
    """Terms at one bin where sample ``e``'s log position kernel is ``log_position[e]``.

    Each sample sits ``sqrt(-2 log_position[e])`` bandwidths from the bin, at a
    bandwidth whose kernel peaks at 1. The bin's occupancy is ``occupancy``.
    """
    distance = np.sqrt(-2 * np.asarray(log_position, np.float64)) * UNIT_PEAK_STD
    return nonlocal_log_terms(
        decoding,
        encoding,
        distance[:, None].astype(np.asarray(decoding).dtype),
        np.zeros((1, 1), np.asarray(decoding).dtype),
        np.full(decoding.shape[1], std, np.float32),
        np.array([UNIT_PEAK_STD]),
        np.log(np.asarray([occupancy])),
        1.0,
        log_background,
        **tiling,
    )


@pytest.mark.parametrize("tiling", [{}, {"enc_tile_size": 1}, STREAMED])
def test_tail_intensity_is_independent_of_other_decoding_spikes(tiling):
    """A representable density ratio survives beside a much larger mark kernel."""
    std = 0.001
    remote = np.zeros((1, 8), dtype=np.float32)
    remote[0, 0] = np.sqrt(180.0) * std
    encoded = np.zeros((2, 8), np.float32)
    together_marks = np.concatenate([np.zeros_like(remote), remote])
    # One fixed background per spike, shared by both batches.
    log_background = np.asarray(realistic_log_background(together_marks))
    alone = _single_bin_terms(
        remote, encoded, std, [0.0, 0.0], 1e-14, log_background[1:], **tiling
    )
    together = _single_bin_terms(
        together_marks, encoded, std, [0.0, 0.0], 1e-14, log_background, **tiling
    )
    log_intensity = -90.0 - 8 * np.log(std * np.sqrt(2 * np.pi)) - np.log(1e-14)
    expected = np.logaddexp(log_intensity, float(log_background[1]))
    np.testing.assert_allclose(alone[0, 0], expected, **TAIL_CLOSED_FORM_TOL)
    np.testing.assert_allclose(together[1], alone[0], **FLOAT32_ROUNDING)


@pytest.mark.parametrize("tiling", [{}, {"enc_tile_size": 1}, STREAMED])
@pytest.mark.parametrize(
    ("n_features", "gap"),
    [
        (8, 100.0),  # beyond the unit-scaled window, inside the shifted one
        (16, 150.0),  # flushes even in the shifted GEMM: needs the exact reduction
    ],
)
def test_opposing_mark_and_position_support_preserves_joint_density(
    tiling, n_features, gap
):
    """Separate factor maxima are insufficient when different sources dominate.

    One sample matches the mark but is ``gap`` nats away in position; the other
    matches the position but is ``gap`` nats away in mark. Every product term
    is ``gap`` nats below the product of the factor maxima, yet the joint
    intensity is far above the spike's background and must be exact.
    """
    std = 0.001
    encoded = np.zeros((2, n_features), dtype=np.float32)
    encoded[1, 0] = np.sqrt(2 * gap) * std
    log_background = np.asarray(realistic_log_background(np.zeros((1, n_features))))
    out = _single_bin_terms(
        np.zeros((1, n_features), np.float32),
        encoded,
        std,
        [-gap, 0.0],
        1e-14,
        log_background,
        **tiling,
    )
    log_intensity = -gap - n_features * np.log(std * np.sqrt(2 * np.pi)) - np.log(1e-14)
    assert log_intensity > float(log_background[0]) - LOG_FLOAT32_EPS
    expected = np.logaddexp(log_intensity, float(log_background[0]))
    np.testing.assert_allclose(out[0, 0], expected, **JOINT_CLOSED_FORM_TOL)


@pytest.mark.parametrize(
    "tiling",
    [{}, {"enc_tile_size": 256}, {"enc_tile_size": 256, "pos_tile_size": 70}, STREAMED],
    ids=["untiled", "encoding-tiles", "encoding-and-position-tiles", "streamed"],
)
def test_estimates_are_exact_wherever_they_change_the_background_term(tiling):
    """Each term is ``logaddexp(log joint, log background)``, exact to float32.

    The fixture has spatial and mark tails hundreds of nats deep, so many
    intensities are far below the spike's background (where they need not be
    exact) while the rest must match a float64 brute-force reduction. The 400
    encoding spikes fill one tile and part of a second, and position tiles of
    70 of the 300 bins leave a partial last tile.
    """
    tile = _place_field_tile()
    log_background = np.asarray(realistic_log_background(tile[0]))
    out = _terms(tile, log_background, **tiling)
    reference = _reference(tile)
    background = log_background.astype(np.float64)[:, None]
    assert (reference < background - 100).any()
    assert (reference > background).any()
    assert np.all(out >= log_background[:, None])
    np.testing.assert_allclose(
        out, np.logaddexp(reference, background), rtol=0, atol=BACKGROUND_LOGADDEXP_ATOL
    )


@pytest.mark.parametrize("use_streaming", [False, True], ids=["held", "streamed"])
def test_gemm_matches_float64_reference_where_linear_kernels_underflow(use_streaming):
    """Intensities below float32's range above a lower background stay exact.

    When the decoding marks sit far from the encoding marks, most kernel
    products underflow float32, so summing them in linear space would return
    only the background there.
    """
    n_enc_spikes = 30
    n_dec_spikes = 10
    n_pos_bins = 20
    n_features = 4

    # Decoding and encoding marks are far apart: the largest log mark kernel
    # is about -46 and most are below -100, beyond float32 range.
    rng = np.random.default_rng(42)
    dec_features = (rng.standard_normal((n_dec_spikes, n_features)) * 50 + 100).astype(
        np.float32
    )
    enc_features = (rng.standard_normal((n_enc_spikes, n_features)) * 50 + 200).astype(
        np.float32
    )
    waveform_stds = np.full(n_features, 10.0, dtype=np.float32)
    occupancy = np.full(n_pos_bins, 0.1, dtype=np.float32)
    mean_rate = 2.0

    enc_positions = rng.uniform(0, 100, (n_enc_spikes, 1)).astype(np.float32)
    interior_bins = np.linspace(0, 100, n_pos_bins, dtype=np.float32)[:, None]
    position_std = np.array([5.0])

    log_intensity = reference_log_joint_mark_intensity(
        dec_features,
        enc_features,
        waveform_stds,
        occupancy,
        mean_rate,
        reference_log_position_kernel(interior_bins, enc_positions, position_std),
    )  # (n_dec_spikes, n_pos_bins)
    # A background 30 nats below each spike's smallest intensity: low enough
    # that the result is the mark intensity, not the floor.
    log_background = log_intensity.min(axis=1) - 30.0
    expected = np.logaddexp(log_intensity, log_background[:, None])

    # Premise: most intensities are below the smallest float32 subnormal
    # (log 1.4e-45 = -103.3), where every kernel product underflows.
    assert (log_intensity < -110.0).mean() > 0.5

    result = np.asarray(
        nonlocal_log_terms(
            dec_features,
            enc_features,
            enc_positions,
            interior_bins,
            waveform_stds,
            position_std,
            np.log(occupancy),
            mean_rate,
            log_background.astype(np.float32),
            **(STREAMED if use_streaming else {}),
        )
    )
    assert result.shape == (n_dec_spikes, n_pos_bins)
    assert np.all(result - log_background[:, None] > 25.0)
    np.testing.assert_allclose(result, expected, **FLOAT32_ROUNDING)


@pytest.mark.parametrize(
    ("n_dec", "tiling", "group_size"),
    [
        (8, {}, None),
        (90, {}, None),
        (90, STREAMED, None),
        (90, {}, 5),
        (90, STREAMED, 5),
    ],
    ids=[
        "within-slots",
        "beyond-slots",
        "beyond-slots-streamed",
        "beyond-slots-small-groups",
        "beyond-slots-streamed-small-groups",
    ],
)
def test_every_spike_flagged_for_exact_repair_matches_reference(
    n_dec, tiling, group_size, patch_and_retrace
):
    """Backgrounds far below every intensity flag all spikes for the exact path.

    Eight flagged spikes fit the 32 repair slots; ninety exceed every repair
    group and the slots, and each one must still match the float64 reduction.
    Groups of 5, as larger encoding and position tiles get, split the 32 slots
    over several groups.
    """
    tile = _place_field_tile(n_dec=n_dec)
    n_bins = tile[3].shape[0]
    if group_size is not None:
        # Budget one repair temporary (encoding tile x group x position bins)
        # at ``group_size`` spikes.
        patch_and_retrace(
            clusterless_kde,
            "_EXACT_REPAIR_ELEMENTS",
            group_size * _KDE_SAMPLE_TILE * n_bins,
        )
        traced_group_sizes = []

        def record_group_size(*args):
            traced_group_sizes.append(args[-1])
            return _repair_flagged_in_groups(*args)

        patch_and_retrace(
            clusterless_kde, "_repair_flagged_in_groups", record_group_size
        )
    log_background = np.full(n_dec, -400.0, np.float32)
    out = _terms(tile, log_background, **tiling)
    if group_size is not None:
        assert set(traced_group_sizes) == {group_size}
    expected = np.logaddexp(
        _reference(tile), log_background.astype(np.float64)[:, None]
    )
    above = expected > -300
    # Every spike has entries to check within the slots; beyond them, more
    # spikes than the 32 slots, twice over.
    n_checked = above.any(axis=1).sum()
    if n_dec <= 32:
        assert n_checked == n_dec
    else:
        assert n_checked > 64
    np.testing.assert_allclose(out[above], expected[above], **BATCHED_LOG_KDE_FLOAT32)


def _exact_rows(rows, scale=1.0):
    """Stand-in exact values that identify their row: ``scale * (1000 + row)``."""
    return scale * jnp.broadcast_to(1000.0 + rows[:, None], (rows.shape[0], 3))


@pytest.mark.parametrize("n", [7, 64, 100])
@pytest.mark.parametrize("group_size", [1, 3, 5, 32])
def test_grouped_repair_replaces_exactly_the_flagged_rows(n, group_size):
    """Every flag pattern, on the slot path or every group, replaces only flagged rows.

    Unflagged rows must keep their bits: unused slots of the last group must
    not write anywhere.
    """
    values = jnp.asarray(np.random.default_rng(0).normal(size=(n, 3)), jnp.float32)
    repair = jax.jit(
        lambda needs_exact: _repair_flagged_in_groups(
            values, needs_exact, _exact_rows, group_size
        )
    )
    rng = np.random.default_rng(1)
    patterns = {
        "none": [],
        "last": [n - 1],
        "three": rng.choice(n, min(n, 3), replace=False),
        "beyond-slots": rng.choice(n, min(n, 33), replace=False),
        "all": np.arange(n),
    }
    for name, flagged_rows in patterns.items():
        needs_exact = np.zeros(n, bool)
        needs_exact[flagged_rows] = True
        out = np.asarray(repair(jnp.asarray(needs_exact)))
        np.testing.assert_array_equal(
            out[~needs_exact], np.asarray(values)[~needs_exact], err_msg=name
        )
        np.testing.assert_array_equal(
            out[needs_exact],
            np.asarray(_exact_rows(jnp.flatnonzero(needs_exact))),
            err_msg=name,
        )


def test_grouped_repair_gradient_through_every_group():
    """With more flags than slots, gradients reach the exact values of each group.

    Unflagged rows pass their cotangent through; flagged rows take theirs from
    ``exact_rows`` alone.
    """
    n, group_size = 100, 3
    needs_exact = np.zeros(n, bool)
    needs_exact[np.random.default_rng(2).choice(n, 40, replace=False)] = True
    values = jnp.zeros((n, 3), jnp.float32)

    def total(values, scale):
        repaired = _repair_flagged_in_groups(
            values,
            jnp.asarray(needs_exact),
            lambda rows: _exact_rows(rows, scale),
            group_size,
        )
        return jnp.sum(repaired)

    d_values, d_scale = jax.grad(total, argnums=(0, 1))(values, 1.0)
    np.testing.assert_array_equal(
        np.asarray(d_values), np.repeat(~needs_exact[:, None], 3, axis=1)
    )
    expected = 3 * np.sum(1000.0 + np.flatnonzero(needs_exact))
    np.testing.assert_allclose(float(d_scale), expected, **FLOAT32_RELATIVE)


def test_mark_kernel_preserves_distances_after_large_translation():
    decoded = jnp.asarray([[1.0]])
    encoded = jnp.asarray([[0.0]])
    std = jnp.asarray([1.0])
    ordinary = compute_log_mark_kernel_gemm(decoded, encoded, std)
    translated = compute_log_mark_kernel_gemm(decoded + 10000, encoded + 10000, std)
    np.testing.assert_allclose(translated, ordinary, **FLOAT32_ROUNDING)


def test_broadcast_bandwidth_normalizes_every_mark_dimension():
    kernel = compute_log_mark_kernel_gemm(
        jnp.zeros((1, 2)), jnp.zeros((1, 2)), jnp.asarray([2.0])
    )
    expected = -2 * np.log(2 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(kernel, expected, **FLOAT32_ROUNDING)


@pytest.mark.parametrize("use_streaming", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reduction_dtypes_stay_consistent_with_x64_enabled(dtype, use_streaming):
    """Weakly typed loop carries must not change dtype when x64 is enabled."""
    rng = np.random.default_rng(4)
    encoding_positions = rng.uniform(0, 100, (300, 1))
    bins = np.arange(0.5, 100, 1.0)[:, None]
    encoding = rng.normal(150, 30, (300, 4))
    decoding = rng.normal(150, 30, (40, 4))
    occupancy = np.full(len(bins), 0.01)
    stds = np.full(4, 24.0)
    reference = reference_log_joint_mark_intensity(
        decoding,
        encoding,
        stds,
        occupancy,
        1.0,
        reference_log_position_kernel(bins, encoding_positions, [6.0]),
    )
    log_background = np.array(realistic_log_background(decoding))

    with precision_mode(True):
        out = nonlocal_log_terms(
            decoding.astype(dtype),
            encoding.astype(dtype),
            encoding_positions.astype(dtype),
            bins.astype(dtype),
            stds.astype(dtype),
            np.array([6.0], dtype),
            np.log(occupancy).astype(dtype),
            1.0,
            log_background.astype(dtype),
            enc_tile_size=256,
            use_streaming=use_streaming,
        )
    out = np.asarray(out, np.float64)
    assert np.isfinite(out).all()
    expected = np.logaddexp(reference, log_background.astype(np.float64)[:, None])
    np.testing.assert_allclose(out, expected, **tolerance(dtype == np.float64))


@pytest.mark.parametrize("tiling", [{}, {"enc_tile_size": 1}, STREAMED])
def test_mixed_precision_exact_path_does_not_overflow(tiling):
    """float32 marks beside float64 position kernels share one exponent shift."""
    std, gap, n_features = 0.001, 150.0, 16
    encoded = np.zeros((2, n_features), dtype=np.float32)
    encoded[1, 0] = np.sqrt(2 * gap) * std
    log_intensity = -gap - n_features * np.log(std * np.sqrt(2 * np.pi)) - np.log(1e-14)
    log_background = np.asarray(realistic_log_background(np.zeros((1, n_features))))
    expected = np.logaddexp(log_intensity, float(log_background[0]))
    with precision_mode(True):
        out = nonlocal_log_terms(
            np.zeros((1, n_features), np.float32),
            encoded,
            np.array([[np.sqrt(2 * gap) * UNIT_PEAK_STD], [0.0]], np.float64),
            np.zeros((1, 1), np.float64),
            np.full(n_features, std, np.float32),
            np.array([UNIT_PEAK_STD], np.float64),
            np.log([1e-14]),
            1.0,
            log_background.astype(np.float64),
            **tiling,
        )
    np.testing.assert_allclose(np.asarray(out)[0, 0], expected, **MIXED_PRECISION_TOL)


@pytest.mark.parametrize("n_flagged", [3, 40])
@pytest.mark.parametrize(
    "tiling",
    [{}, {"enc_tile_size": 256}, {"pos_tile_size": 37}, STREAMED],
    ids=["untiled", "encoding-tiled", "position-tiled", "streamed"],
)
def test_only_flagged_spikes_take_the_exact_repair(n_flagged, tiling):
    """Some spikes in a block need the exact repair and the rest do not.

    Scattered spikes get a background far below the kernels, which flags them;
    the rest keep a realistic background. Three flagged spikes use the bounded
    repair slots and forty exceed them. Every row must match the float64
    reference: repairing the wrong rows would leave flagged rows inexact.
    """
    n_dec = 100
    tile = _place_field_tile(n_dec=n_dec, waveform_std=1.0)
    rng = np.random.default_rng(4)
    flagged = rng.choice(n_dec, n_flagged, replace=False)
    log_background = np.array(realistic_log_background(tile[0]))
    log_background[flagged] = -1e4
    out = _terms(tile, log_background, **tiling)
    reference = _reference(tile)
    expected = np.logaddexp(reference, log_background[:, None])
    # The flagged rows are intensity-dominated, so a missed repair shows.
    assert (reference[flagged] > -1e4).mean() > 0.5
    np.testing.assert_allclose(out, expected, **EXACT_REPAIR_TOL)
