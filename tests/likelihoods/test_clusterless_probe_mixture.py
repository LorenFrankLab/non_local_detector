"""Tests for ``clusterless_probe_mixture`` and ``ProbeGeometry``."""

from __future__ import annotations

import dataclasses
import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal, norm

from non_local_detector import ClusterlessDecoder, Environment, time_edges_from_centers
from non_local_detector.exceptions import (
    DataQualityWarning,
    ParameterWarning,
    ValidationError,
)
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    clusterless_probe_mixture,
    probe_geometry,
)
from non_local_detector.likelihoods.clusterless_gmm import DEFAULT_GMM_REG_COVAR
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    ProbeMarkMixture,
    _mixture_to_vector,
    _vector_to_mixture,
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.likelihoods.probe_geometry import (
    COPIED_CONTACT_MIN_CORRELATION,
    COPIED_CONTACT_MIN_DISTANCE_UM,
    DEFAULT_NEIGHBORHOOD_RADIUS_UM,
    ProbeGeometry,
    build_probe_tiles,
    compute_local_neighborhoods,
    find_copied_contacts,
)
from tests.conftest import (
    EXACT,
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
    assert_finite_allclose,
    assert_within,
    scaled,
    traced_peak,
)
from tests.likelihoods.conftest import (
    REGROUPED_FLOAT32,
    capture_variational_fits,
    count_compilations,
    variational_fit_argument,
)

# Float32 scatter statistics over the component mass against the float64
# covariances (magnitudes 5e-4 to 16): 7.3e-9 measured.
SCATTER_COVARIANCE_FLOAT32 = {"rtol": 0.0, "atol": 1e-5}
# Float64 Woodbury and projected densities against the exact ones (13 to
# 5300): 1.8e-12 measured.
WOODBURY_DENSITY_FLOAT64 = {"rtol": 0.0, "atol": 1e-9}
# Two fits' mixtures, entry by entry: up to 0.64 of FLOAT64_ROUNDING on CPU and
# 0.998 on the A100 for one compile (covariances up to 1e13 that cancel to
# -2.6e9).
MIXTURE_MATCH_TOLERANCE = {"rtol": 1e-10, "atol": 1e-12}
# Float64 covariances rebuilt from factors, and the factors' Gram matrix:
# 3.1e-13 measured (magnitudes up to 5.9).
FACTOR_COVARIANCE_FLOAT64 = {"rtol": 0.0, "atol": 1e-12}
# Float64 first moments against a two-pass reference (460 to 3.7e4): 5.1e-11
# measured.
TWO_PASS_MOMENT_FLOAT64 = {"rtol": 1e-13, "atol": 0.0}

# Shared and separate fits of the same float32 log rate maps: 1.07e-6 at -1.96
# on CPU JAX 0.9.0 (1.07x an atol of 1e-6).
SHARED_FIT_LOG_RATE_MAP_ATOL = 1e-5
# Binary weights and the hard subset reach the summed ground intensity through
# different float32 sums: 1.3e-5 at magnitudes up to 30 (0.65 of
# FLOAT32_ROUNDING here, too close to it for that default).
WEIGHTED_SUBSET_INTENSITY_TOLERANCE = {"rtol": 1e-3, "atol": 1e-3}
# Rescaled marks shift local-support log likelihoods by the Jacobian through a
# different float32 computation: 4.5e-5 at magnitudes up to 142 (0.34 of
# FLOAT32_ROUNDING here, too close to it for that default).
UNIT_CHANGE_TOLERANCE = {"rtol": 1e-4, "atol": 1e-3}

# Responsibilities from the shared compiled E-step and the per-electrode one:
# up to 3.8e-6 apart, near responsibilities of 1 (2.0x FLOAT32_ROUNDING on
# CPU, 1.8x on the A100). They normalize exponentials of log densities whose
# magnitudes are inside the E-step, so the error cannot be derived here.
SHARED_E_STEP_RESPONSIBILITY_TOLERANCE = {"rtol": 1e-4, "atol": 1e-6}

# A component's normalized log integral is 0 up to the rounding of its log
# determinant, from a scatter that rounds indefinite: measured 1.5e-11 on the
# A100 and 3.1e-12 on CPU, 12.7x and 2.4x the first-order d * (cond + max |log
# variance|) * eps.
LOG_DETERMINANT_TOLERANCE = {"rtol": 1e-10, "atol": 1e-10}

# The simulated shanks here (8-32 channels) are mostly fit without measured
# noise. The warning that asks for it is tested in TestMeasuredNoiseWarning and
# is incidental everywhere else.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Clusterless probe mixture. electrodes .* no noise_covariances:UserWarning"
)

# Model-level tolerances (not rounding).
# The float32 Woodbury density's own error against the exact float64 Gaussian
# bounds the other float32 paths' error, with this margin.
WOODBURY_ERROR_FACTOR = 1.5
# Marks near 3000 lose ~1.2e-4 when cast to float32, before any arithmetic;
# the log densities carry that input rounding, far above FLOAT32_ROUNDING.
WOODBURY_FLOAT32_ERROR_MAX = 1e-2
# BFGS stops at its gradient tolerance (~1e-5), so its maximizer is this close.
OPTIMIZER_ATOL = 1e-4
OPTIMIZER_RTOL = 1e-4
# Its covariance (entries up to 5), from Cholesky factors: 4.6e-5 measured.
OPTIMIZER_COVARIANCE_ATOL = 1e-3
# Joint EM runs its E-step in float32; that rounding, carried through two EM
# iterations into the mark M-step, exceeds FLOAT32_ROUNDING's rtol.
UNIT_RESCALING_AFTER_EM = {"rtol": 1e-5, "atol": 1e-10}
# SQUAREM and plain EM stop at different points near the same fixed point.
EM_OBJECTIVE_ATOL = 1e-4
# Decoding accuracy (RMSE of the MAP position) on a simulated dense shank.
POSITION_RMSE_CM = 15.0
# A Riemann sum over a 1200-point mark grid approximates the mark integral.
MARK_GRID_QUADRATURE_RTOL = 1e-4
MARK_GRID_QUADRATURE_ATOL = 1e-5
# A responsibility this small is negligible next to the background's.
NEGLIGIBLE_RESPONSIBILITY = 1e-20
# Adaptive quadrature (scipy quad) of a 1-D Student-t density over a finite range.
ADAPTIVE_QUADRATURE_TOL = 1e-7
# Riemann sums of a 2-D factored Student-t density on a 4001-point grid.
TAIL_GRID_QUADRATURE_TOL = 1e-4
# At tail_df 1e5 the Student-t density only approximates the Gaussian.
LARGE_DF_RTOL = 1e-2
LARGE_DF_ATOL = 5e-2
# Estimated correlation of a planted copied contact: the detection threshold.
COPY_CORRELATION_MIN = 0.9
# Float32 responsibilities (median ~2e-4) from the device E-step against the
# per-block reference: the rounding of their exponentials reaches ~1.5e-5
# relative, above FLOAT32_RELATIVE, and FLOAT32_ROUNDING's atol hides most of them.
BATCHED_RESPONSIBILITY_TOLERANCE = {"rtol": 1e-5, "atol": 1e-7}
# The near component's one-pass scatter against the two-pass reference, the
# bound before it was derived from the sum: the limit on the derived bound.
NEAR_SCATTER_FLOAT64 = {"rtol": 1e-10, "atol": 1e-10}


def _make_two_column_probe(n_contacts: int, pitch: float = 20.0) -> np.ndarray:
    """Neuropixels-like staggered two-column contact geometry, in microns."""
    rows = np.arange(n_contacts) // 2
    cols = np.arange(n_contacts) % 2
    x = cols * pitch + (rows % 2) * (0.5 * pitch)
    z = rows * pitch
    return np.column_stack([x, z]).astype(np.float64)


def _make_dense_probe_recording(
    *,
    n_channels: int = 32,
    n_units: int = 8,
    duration: float = 30.0,
    fs: float = 100.0,
    footprint_sigma_um: float = 35.0,
    noise_sd: float = 5.0,
    seed: int = 0,
):
    """Simulate a single dense shank on a 100 cm 1-D track with local footprints."""
    rng = np.random.default_rng(seed)
    contact_positions = _make_two_column_probe(n_channels, pitch=20.0)
    z_min, z_max = contact_positions[:, 1].min(), contact_positions[:, 1].max()
    unit_z = np.linspace(z_min + 20.0, max(z_max - 20.0, z_min + 20.0), n_units)
    unit_x = np.full(n_units, 10.0)
    unit_pos_probe = np.column_stack([unit_x, unit_z])

    # Biophysical-like local amplitude footprint across contacts.
    d2 = np.sum(
        (unit_pos_probe[:, None, :] - contact_positions[None, :, :]) ** 2, axis=-1
    )
    peak_amps = rng.uniform(70.0, 120.0, size=n_units)
    templates = peak_amps[:, None] * np.exp(-0.5 * d2 / footprint_sigma_um**2)

    time = np.arange(int(duration * fs)) / fs
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    place_means = np.linspace(10.0, 90.0, n_units)
    place_sigma = 8.0
    rates = 0.2 + 25.0 * np.exp(
        -0.5 * ((position[:, 0:1] - place_means[None, :]) / place_sigma) ** 2
    )

    all_times = []
    all_marks = []
    for unit in range(n_units):
        counts = rng.poisson(rates[:, unit] / fs)
        spike_t = np.repeat(time, counts) + rng.uniform(
            -0.5 / fs, 0.5 / fs, counts.sum()
        )
        spike_t = np.clip(spike_t, time[0], time[-1])
        # Low-rank burst/gain variability + channel noise
        gain = 1.0 + rng.normal(0.0, 0.08, size=(len(spike_t), 1))
        marks = gain * templates[unit][None, :] + rng.normal(
            0.0, noise_sd, size=(len(spike_t), n_channels)
        )
        all_times.append(spike_t)
        all_marks.append(marks)

    spike_times = np.concatenate(all_times)
    spike_marks = np.concatenate(all_marks, axis=0)
    order = np.argsort(spike_times)
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    return {
        "environment": env,
        "position_time": time,
        "position": position,
        "spike_times": [spike_times[order]],
        "spike_waveform_features": [spike_marks[order]],
        "contact_positions": [contact_positions],
        "templates": templates,
        "place_means": place_means,
    }


def _make_overlapping_marks_recording(seed: int = 3):
    """Two units with overlapping marks (~2.5 SD apart) and opposite place fields."""
    rng = np.random.default_rng(seed)
    fs = 100.0
    time = np.arange(4000) / fs
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 8.0))[:, None]
    place_means = np.array([20.0, 80.0])
    rates = 0.2 + 30.0 * np.exp(
        -0.5 * ((position[:, 0:1] - place_means[None, :]) / 7.0) ** 2
    )
    # Separated by 2.4 SD so position-free clustering discovers both modes
    # while their overlapping tails mix place fields until joint EM separates them.
    mark_means = np.array([[0.0, 0.0, 0.0, 0.0], [24.0, 0.0, 0.0, 0.0]])
    times_list, marks_list = [], []
    for u in range(2):
        counts = rng.poisson(rates[:, u] / fs)
        t_u = np.clip(
            np.repeat(time, counts) + rng.uniform(-0.5 / fs, 0.5 / fs, counts.sum()),
            time[0],
            time[-1],
        )
        m_u = mark_means[u] + rng.normal(0.0, 10.0, size=(len(t_u), 4))
        times_list.append(t_u)
        marks_list.append(m_u)
    t_all = np.concatenate(times_list)
    m_all = np.concatenate(marks_list, axis=0)
    order = np.argsort(t_all)
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    return env, time, position, [t_all[order]], [m_all[order]]


def _one_electrode_e_step(
    mixture, cell_log_rates, marks, cells, shares, log_background, *, full_rank=None
):
    """Batched E-step of one electrode: responsibilities, LL and unscorable count.

    ``cells`` and ``shares`` are (left, right) pairs; returns the left and right
    responsibilities of the spikes, the summed log likelihood and the number of
    unscorable spikes. ``full_rank`` picks the density form; by default the
    one a fit uses for the mixture.
    """
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _electrode_e_step,
        _full_rank_on_supports,
        _orthonormal_bases,
        _spike_batch,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    n = len(marks)
    spikes, layout = _spike_batch(
        [(marks, *cells, *shares, log_background)], mixture.n_channels
    )
    with _float64_context():
        parameters = _batch_parameters(
            [mixture], mixture.n_components, mixture.n_channels
        )
        ll, n_unscorable, resp_l, resp_r = jax.device_get(
            _electrode_e_step(
                spikes,
                parameters,
                jnp.asarray(cell_log_rates, jnp.float32),
                all_full_support=mixture.all_full_support,
                full_rank=(
                    _full_rank_on_supports(mixture)
                    and bool(
                        _orthonormal_bases(parameters.basis, parameters.support_mask)[0]
                    )
                )
                if full_rank is None
                else full_rank,
                tail_df=mixture.tail_df,
            )
        )
    n_comp = mixture.n_components
    return (
        resp_l.reshape(-1, n_comp)[:n],
        resp_r.reshape(-1, n_comp)[:n],
        float(np.sum(ll[: layout.n_blocks[0]], dtype=np.float64)),
        int(np.sum(n_unscorable)),
    )


@pytest.fixture
def em_runs(monkeypatch):
    """The probe mixture EM runs of the test's fits, one entry per evaluation.

    Every ``_EMRun.evaluate`` call appends its run, so the last entry is the
    run evaluated last: the full-data run of the last fit.
    """
    from non_local_detector.likelihoods import clusterless_probe_mixture

    runs = []
    evaluate = clusterless_probe_mixture._EMRun.evaluate

    def recording_evaluate(self):
        runs.append(self)
        evaluate(self)

    monkeypatch.setattr(
        clusterless_probe_mixture._EMRun, "evaluate", recording_evaluate
    )
    return runs


class TestProbeGeometry:
    """Validation, shank splitting, default-radius neighborhoods, and tiling."""

    def test_probe_geometry_splits_by_shank_with_noise_cov(self):
        pos = np.vstack(
            [
                _make_two_column_probe(6, pitch=20.0),
                _make_two_column_probe(4, pitch=20.0) + np.array([250.0, 0.0]),
            ]
        )
        shank_ids = np.array([0] * 6 + [1] * 4)
        noise = np.eye(10) * 4.0
        noise[0, 1] = noise[1, 0] = 1.0
        noise[6, 7] = noise[7, 6] = 0.5

        geom = ProbeGeometry(
            contact_positions=pos,
            shank_ids=shank_ids,
            noise_covariance=noise,
            shank_order=[0, 1],
        )
        pos_list, cov_list = geom.split_by_shank()
        assert len(pos_list) == 2
        assert pos_list[0].shape == (6, 2)
        assert pos_list[1].shape == (4, 2)
        np.testing.assert_allclose(cov_list[0], noise[:6, :6], **EXACT)
        np.testing.assert_allclose(cov_list[1], noise[6:, 6:], **EXACT)

    def test_conditioning_is_checked_on_each_shank_block_not_the_whole_probe(self):
        """A common average across two shanks makes the whole-probe covariance
        singular, but each shank is whitened with its own well-conditioned
        block (condition number 2), so every contact can be kept."""
        from non_local_detector.likelihoods.probe_geometry import (
            resolve_probe_geometry,
        )

        pos = np.vstack(
            [
                _make_two_column_probe(2, pitch=20.0),
                _make_two_column_probe(2, pitch=20.0) + np.array([250.0, 0.0]),
            ]
        )
        shank_ids = np.array([0, 0, 1, 1])
        cross_shank_average = np.eye(4) - 1.0 / 4.0
        assert np.linalg.eigvalsh(cross_shank_average)[0] < 1e-12

        geom = ProbeGeometry(
            contact_positions=pos,
            shank_ids=shank_ids,
            noise_covariance=cross_shank_average,
            shank_order=[0, 1],
        )
        _, covariances = resolve_probe_geometry(geom, None, [2, 2])
        for block in covariances:
            eigvals = np.linalg.eigvalsh(block)
            assert eigvals[-1] / eigvals[0] == approx(2.0, FLOAT64_ROUNDING)

        # A shank whose own block is singular is still refused where it is used.
        within_shank_average = np.eye(4)
        within_shank_average[:2, :2] = np.eye(2) - 1.0 / 2.0
        singular_shank = ProbeGeometry(
            contact_positions=pos,
            shank_ids=shank_ids,
            noise_covariance=within_shank_average,
            shank_order=[0, 1],
        )
        with pytest.raises(ValidationError, match="electrode 0"):
            resolve_probe_geometry(singular_shank, None, [2, 2])

    def test_shanks_map_to_electrodes_in_shank_order(self):
        """String shank ids sort lexically ("10" before "2"); electrode e must
        receive the shank the user names at position e, not a sorted one."""
        from non_local_detector.likelihoods.probe_geometry import (
            resolve_probe_geometry,
        )

        n_shanks = 12
        shank = _make_two_column_probe(4, pitch=20.0)
        pos = np.vstack([shank + np.array([250.0 * i, 0.0]) for i in range(n_shanks)])
        shank_ids = np.repeat([str(i) for i in range(n_shanks)], 4)
        noise = np.kron(np.diag(1.0 + np.arange(n_shanks)), np.eye(4))
        # Contacts interleaved across shanks, as some channel maps order them.
        order = np.argsort(np.tile(np.arange(4), n_shanks), kind="stable")
        geom = ProbeGeometry(
            contact_positions=pos[order],
            shank_ids=shank_ids[order],
            noise_covariance=noise[np.ix_(order, order)],
            shank_order=[str(i) for i in range(n_shanks)],
        )
        positions, covariances = resolve_probe_geometry(geom, None, [4] * n_shanks)
        for electrode in range(n_shanks):
            np.testing.assert_array_equal(
                positions[electrode], shank + np.array([250.0 * electrode, 0.0])
            )
            np.testing.assert_array_equal(
                covariances[electrode], (1.0 + electrode) * np.eye(4)
            )

    def test_multi_shank_geometry_requires_shank_order(self):
        geom = ProbeGeometry(
            contact_positions=_make_two_column_probe(8),
            shank_ids=np.repeat(["a", "b"], 4),
        )
        with pytest.raises(ValidationError, match="shank_order"):
            geom.split_by_shank()
        with pytest.raises(ValidationError, match="shank_order"):
            ProbeGeometry(
                contact_positions=_make_two_column_probe(8),
                shank_ids=np.repeat(["a", "b"], 4),
                shank_order=["a", "a"],
            )
        with pytest.raises(ValidationError, match="shank_order"):
            ProbeGeometry(
                contact_positions=_make_two_column_probe(8),
                shank_ids=np.repeat(["a", "b"], 4),
                shank_order=["a", "c"],
            )
        single = ProbeGeometry(
            contact_positions=_make_two_column_probe(4), shank_ids=["a"] * 4
        )
        (positions,), _ = single.split_by_shank()
        np.testing.assert_array_equal(positions, _make_two_column_probe(4))

    def test_probe_geometry_rejects_bad_inputs(self):
        with pytest.raises(ValidationError, match="2-D"):
            ProbeGeometry(contact_positions=np.zeros(4))
        with pytest.raises(ValidationError, match="finite"):
            ProbeGeometry(contact_positions=np.array([[0.0, np.nan], [0.0, 20.0]]))
        with pytest.raises(ValidationError, match="positive definite"):
            ProbeGeometry(
                contact_positions=_make_two_column_probe(4),
                noise_covariance=np.zeros((4, 4)),
            )

    def test_numerically_singular_noise_covariance_is_rejected(self):
        """A common-average-referenced covariance has a zero eigenvalue that
        rounds to a tiny positive one; its whitener would amplify float noise."""
        from non_local_detector.likelihoods.probe_geometry import (
            validate_noise_covariance,
        )

        n_channels = 16
        depth = 30.0 * np.arange(n_channels)
        spatial = np.exp(-np.abs(depth[:, None] - depth[None, :]) / 60.0)
        single_reference = 64.0 * (0.5 + 0.3 * spatial + 0.2 * np.eye(n_channels))
        car = np.eye(n_channels) - 1.0 / n_channels
        common_average = car @ single_reference @ car
        eigvals = np.linalg.eigvalsh(0.5 * (common_average + common_average.T))
        assert eigvals[-1] / eigvals[0] > 1e12 or eigvals[0] <= 0.0
        validate_noise_covariance(single_reference, n_channels)
        with pytest.raises(ValidationError, match="ill-conditioned"):
            validate_noise_covariance(common_average, n_channels)
        with pytest.raises(ValidationError, match="ill-conditioned"):
            ProbeGeometry(
                contact_positions=_make_two_column_probe(n_channels),
                noise_covariance=common_average + 1e-7 * np.eye(n_channels),
            )

    def test_auto_neighborhoods_and_tiling_on_dense_probe(self):
        pos = _make_two_column_probe(32, pitch=20.0)
        indices, mask, radius = compute_local_neighborhoods(pos, max_local_channels=12)
        assert radius > 0.0
        assert indices.shape[0] == 32
        assert 1 <= indices.shape[1] <= 12
        assert mask.shape == indices.shape
        # Contact c is always entry 0 of its own neighborhood.
        np.testing.assert_array_equal(indices[:, 0], np.arange(32))
        assert np.all(mask[:, 0])

        tiles, tile_supports = build_probe_tiles(
            pos, radius=radius, max_local_channels=12
        )
        assert len(tiles) >= 2
        covered = sorted(c for tile in tiles for c in tile)
        assert covered == list(range(32))
        for tile, support in zip(tiles, tile_supports, strict=True):
            assert set(tile).issubset(set(support))

    def test_default_radius_is_physical_not_a_multiple_of_the_pitch(self):
        """Both pitches get the same 260 um radius, so the same footprint."""
        for pitch in (20.0, 40.0):
            pos = np.column_stack([np.zeros(40), pitch * np.arange(40)])
            indices, mask, radius = compute_local_neighborhoods(
                pos, max_local_channels=None
            )
            assert radius == DEFAULT_NEIGHBORHOOD_RADIUS_UM
            center = 20
            expected = np.flatnonzero(np.abs(pos[:, 1] - pos[center, 1]) <= radius)
            assert sorted(indices[center][mask[center]]) == list(expected)

    def test_single_contact_and_coincident_contacts(self):
        idx1, mask1, _ = compute_local_neighborhoods(np.array([[0.0, 0.0]]))
        np.testing.assert_array_equal(idx1, [[0]])
        np.testing.assert_array_equal(mask1, [[True]])

        idx4, mask4, _ = compute_local_neighborhoods(np.zeros((4, 2)))
        assert idx4.shape == (4, 4)
        assert np.all(mask4)


class TestProbeMarkMixtureMath:
    """Exact Woodbury orthonormal-basis log-density vs dense SciPy oracle."""

    @pytest.mark.parametrize(
        ("n_channels", "c_loc", "rank", "with_whitener", "bg_offset"),
        [
            (4, 4, 4, False, 0.0),
            (12, 12, 3, False, 0.0),
            (24, 8, 3, False, 15.0),
            (16, 6, 4, True, -10.0),
        ],
    )
    def test_log_component_density_matches_dense_multivariate_normal(
        self, n_channels, c_loc, rank, with_whitener, bg_offset
    ):
        rng = np.random.default_rng(42 + n_channels + c_loc + int(with_whitener))
        n_comp = 5
        pos = _make_two_column_probe(n_channels, pitch=20.0)
        nbr_idx, nbr_mask, _ = compute_local_neighborhoods(
            pos, max_local_channels=c_loc
        )
        peaks = np.linspace(0, n_channels - 1, n_comp, dtype=int)
        support_indices = nbr_idx[peaks]
        support_mask = nbr_mask[peaks]
        c_loc_actual = support_indices.shape[1]

        noise_variance = rng.uniform(1.0, 4.0, size=n_channels)
        bg_mean = rng.normal(bg_offset, 2.0, size=n_channels)

        if with_whitener:
            raw = rng.normal(size=(n_channels, n_channels))
            noise_cov = raw @ raw.T / n_channels + 0.5 * np.eye(n_channels)
            eigvals, eigvecs = np.linalg.eigh(noise_cov)
            whitener = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
            log_det_whitener = -0.5 * float(np.sum(np.log(eigvals)))
            inv_whitener = (eigvecs * np.sqrt(eigvals)[None, :]) @ eigvecs.T
        else:
            whitener = None
            log_det_whitener = 0.0
            inv_whitener = np.eye(n_channels)

        means = np.zeros((n_comp, c_loc_actual))
        basis = np.zeros((n_comp, c_loc_actual, rank))
        basis_variances = np.ones((n_comp, rank))
        for k in range(n_comp):
            valid = np.flatnonzero(support_mask[k])
            means[k, valid] = rng.normal(bg_offset, 10.0, size=len(valid))
            r_eff = min(rank, len(valid))
            q, _ = np.linalg.qr(rng.normal(size=(len(valid), r_eff)))
            basis[k, valid, :r_eff] = q
            basis_variances[k, :r_eff] = rng.uniform(0.3, 12.0, size=r_eff)

        mixture = ProbeMarkMixture(
            weights=np.full(n_comp, 1.0 / n_comp),
            means=means,
            basis=basis,
            basis_variances=basis_variances,
            support_indices=support_indices,
            support_mask=support_mask,
            noise_variance=noise_variance,
            background_mean=bg_mean,
            noise_whitener=whitener,
            log_det_whitener=log_det_whitener,
            contact_positions=pos,
            component_peak_channels=peaks,
        )

        marks = rng.normal(bg_offset, 8.0, size=(25, n_channels))
        got = mixture.log_component_density(marks)

        # Build exact full C x C mean and covariance in original coordinates.
        expected = np.empty_like(got)
        for k in range(n_comp):
            valid = np.flatnonzero(support_mask[k])
            ch = support_indices[k, valid]
            mu_w = bg_mean.copy()
            mu_w[ch] = means[k, valid]
            cov_w = np.diag(noise_variance)
            q_k = basis[k, valid]
            lam_k = basis_variances[k]
            std_loc = np.sqrt(noise_variance[ch])
            # Sigma_loc = D^(1/2) [I + Q diag(lam - 1) Q^T] D^(1/2)
            local_cov = (
                np.diag(noise_variance[ch])
                + (std_loc[:, None] * q_k)
                @ np.diag(lam_k - 1.0)
                @ (std_loc[:, None] * q_k).T
            )
            cov_w[np.ix_(ch, ch)] = local_cov
            # Map back from whitened coordinates: m = y @ inv_whitener
            mu_orig = mu_w @ inv_whitener
            cov_orig = inv_whitener.T @ cov_w @ inv_whitener
            expected[:, k] = multivariate_normal.logpdf(
                marks, mean=mu_orig, cov=cov_orig
            )

        np.testing.assert_allclose(got, expected, **FLOAT64_ROUNDING)

    def test_high_condition_number_and_offset_stay_accurate_in_float32(self):
        """Orthonormal Woodbury avoids catastrophic cancellation at s=1e4."""
        import jax.numpy as jnp

        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _woodbury_log_density,
        )

        n_channels = 8
        q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(n_channels, 2)))
        basis = q[None, :, :]  # (1, 8, 2)
        # Condition number 1e8 along basis[0]!
        basis_variances = np.array([[1.0 + 1e8, 1.0 + 1e4]])
        offset = np.full((1, n_channels), 100.0)
        means = offset.copy()
        noise_var = np.ones(n_channels)
        support_idx = np.arange(n_channels, dtype=np.int32)[None, :]
        support_mask = np.ones((1, n_channels), dtype=bool)

        mixture = ProbeMarkMixture(
            weights=np.array([1.0]),
            means=means,
            basis=basis,
            basis_variances=basis_variances,
            support_indices=support_idx,
            support_mask=support_mask,
            noise_variance=noise_var,
            background_mean=np.full(n_channels, 100.0),
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([0], dtype=np.int32),
        )
        # Point 500 units along the high-variance direction: true d^2 is tiny (~2.5e-3).
        marks = offset + 500.0 * q[:, 0][None, :]
        exact = mixture.log_component_density(marks)
        f32 = np.asarray(
            _woodbury_log_density(
                jnp.asarray(marks, dtype=jnp.float32),
                jnp.asarray(means, dtype=jnp.float32),
                jnp.asarray(basis, dtype=jnp.float32),
                jnp.asarray(basis_variances, dtype=jnp.float32),
                jnp.asarray(support_idx, dtype=jnp.int32),
                jnp.asarray(support_mask),
                jnp.asarray(noise_var, dtype=jnp.float32),
                jnp.asarray(mixture.background_mean, dtype=jnp.float32),
                jnp.asarray([True]),
                all_full_support=True,
            )
        )
        assert_finite_allclose(f32, exact, FLOAT32_ROUNDING)

    def test_full_support_moments_match_two_pass_per_component(self):
        """Blocked one-pass moments equal each component's two-pass weighted moments."""
        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        rng = np.random.default_rng(7)
        n_spikes, n_channels = 3001, 6
        # Components ~200 noise SDs from the spikes' mean with unit spread: their
        # second moments cancel ~4e4-fold when turned into covariances.
        centers = rng.normal(0.0, 200.0, size=(3, n_channels))
        labels = rng.integers(0, 3, size=n_spikes)
        marks = centers[labels] + rng.normal(size=(n_spikes, n_channels))
        gamma = rng.dirichlet(np.ones(4), size=n_spikes)
        gamma[:, 3] = 0.0  # a component without mass
        gamma *= rng.uniform(0.2, 1.0, size=(n_spikes, 1))
        comp_mass = gamma.sum(axis=0)

        means, covariances = cpm._weighted_full_support_moments(marks, gamma, comp_mass)

        for k in range(3):
            expected_mean = gamma[:, k] @ marks / comp_mass[k]
            diff = marks - expected_mean
            expected_cov = (diff * gamma[:, k, None]).T @ diff / comp_mass[k]
            np.testing.assert_allclose(means[k], expected_mean, **FLOAT64_RELATIVE)
            np.testing.assert_allclose(covariances[k], expected_cov, **FLOAT64_ROUNDING)
        np.testing.assert_array_equal(covariances, np.swapaxes(covariances, 1, 2))
        np.testing.assert_array_equal(means[3], 0.0)
        np.testing.assert_array_equal(covariances[3], 0.0)

    def test_full_support_moments_do_not_depend_on_block_size(self, monkeypatch):
        """Splitting spikes into blocks only reorders the float64 sums."""
        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        rng = np.random.default_rng(3)
        marks = rng.normal(5.0, 3.0, size=(500, 5))
        gamma = rng.dirichlet(np.ones(3), size=500)
        comp_mass = gamma.sum(axis=0)
        one_block = cpm._weighted_full_support_moments(marks, gamma, comp_mass)
        # 7 spikes per block: 15 channel pairs on 5 channels.
        monkeypatch.setattr(cpm, "_M_STEP_BLOCK_ELEMENTS", 7 * 15)
        many_blocks = cpm._weighted_full_support_moments(marks, gamma, comp_mass)
        for single, blocked in zip(one_block, many_blocks, strict=True):
            np.testing.assert_allclose(blocked, single, **FLOAT64_ROUNDING)


@pytest.mark.parametrize(
    "stretch", [1.0, 3e3], ids=["unit scale", "one direction times 3e3"]
)
@pytest.mark.parametrize("whitened", [True, False])
def test_device_full_support_mark_m_step_matches_the_host_m_step(
    whitened, stretch, patch_and_retrace
):
    """From the same float64 sums (``_batch_e_step_statistics``), the device
    M-step of a full-support full-covariance mixture is the host's
    (``_mark_update`` of ``_mark_moments_from_sums``) to float64 rounding:
    the same weights, means and covariances with the same variance floor (1
    for whitened marks, otherwise ``mark_reg_covar``, which binds here),
    components in their own support order, a noise variance reset to 1 from
    a fitted one, and a component left without mass keeps its previous
    parameters. The bases are orthonormal to float64 rounding, so they pass
    the full-rank E-step's check. Also with the marks stretched 3e3-fold
    along one direction, so each covariance's largest eigenvalue is about
    2e8 next to others of 1 to 50: the eigenvalues agree to float64 rounding
    of the largest. (Float32 moments and eigendecomposition resolve them
    only to about 20: they moved them by up to 15, the smallest 4.5-fold.)"""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _device_m_step_batch,
        _host_mixture,
        _mark_moments_from_sums,
        _mark_update,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(31)
    n_spikes, n_ch, n_comp = 9000, 6, 5
    centers = rng.normal(0.0, 8.0, (n_comp, n_ch))
    labels = rng.integers(n_comp - 1, size=n_spikes)  # the last component gets no mass
    marks = centers[labels] + rng.normal(size=(n_spikes, n_ch)) * rng.uniform(
        0.5, 3.0, n_ch
    )
    direction = rng.normal(size=n_ch)
    direction /= np.linalg.norm(direction)
    marks += (stretch - 1.0) * (marks @ direction)[:, None] * direction[None, :]
    resp_l = rng.dirichlet(np.ones(n_comp), size=n_spikes) * 0.3
    resp_l[np.arange(n_spikes), labels] += 0.7
    resp_r = np.roll(resp_l, 1, axis=0)
    resp_l[:, -1] = 0.0
    resp_r[:, -1] = 0.0
    left_share = rng.uniform(0.0, 1.0, n_spikes)
    right_share = 1.0 - left_share
    support = np.array([rng.permutation(n_ch) for _ in range(n_comp)], dtype=np.int32)
    previous = ProbeMarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        means=rng.normal(size=(n_comp, n_ch)),
        basis=np.tile(np.eye(n_ch), (n_comp, 1, 1)),
        basis_variances=np.full((n_comp, n_ch), 2.0),
        support_indices=support,
        support_mask=np.ones((n_comp, n_ch), dtype=bool),
        noise_variance=np.ones(n_ch) if whitened else rng.uniform(0.5, 2.0, n_ch),
        background_mean=np.zeros(n_ch),
        noise_whitener=np.eye(n_ch) if whitened else None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(n_comp, dtype=np.int32),
    )
    mark_reg_covar = 2.5  # above the smallest within-component variances
    variance_floor = 1.0 if whitened else mark_reg_covar

    sums = _support_sums_from_responsibilities(
        patch_and_retrace,
        marks,
        left_share,
        right_share,
        resp_l.astype(np.float32),
        resp_r.astype(np.float32),
        previous,
        n_components=n_comp,
        block=1024,
    )
    expected = _mark_update(
        previous,
        _mark_moments_from_sums(previous, *sums),
        covariance_rank=None,
        mark_reg_covar=mark_reg_covar,
    )
    if not whitened:
        assert np.any(np.isclose(expected.basis_variances, mark_reg_covar))
    if stretch > 1.0:
        largest = np.max(expected.basis_variances[:-1], axis=1)
        assert np.all(largest > 1e8)
        assert np.all(np.sort(expected.basis_variances[:-1], axis=1)[:, -2] < 1e2)
    with _float64_context():
        updated, mass, orthonormal = _device_m_step_batch(
            [sums],
            _batch_parameters([previous], n_comp, previous.n_channels),
            jnp.asarray([variance_floor], dtype=jnp.float64),
            all_full_support=True,
        )
    updated, mass, orthonormal = jax.device_get((updated, mass, orthonormal))
    got = _host_mixture(previous, updated, mass, position=0)

    # Eigenvalues are resolved to float64 rounding of the largest one.
    _assert_mixtures_match(got, expected, of_largest=1e-13 * (stretch > 1.0))
    np.testing.assert_array_equal(got.noise_variance, 1.0)
    # The massless component keeps its previous parameters.
    np.testing.assert_array_equal(got.means[-1], previous.means[-1])
    np.testing.assert_array_equal(got.basis[-1], previous.basis[-1])
    gram = np.einsum("kcr,kcs->krs", got.basis, got.basis)
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(n_ch), gram.shape), **FLOAT64_ROUNDING
    )
    assert bool(orthonormal[0])


@pytest.mark.parametrize(
    "second_channels", [5, 4], ids=["same channels", "one channel fewer"]
)
def test_device_mark_m_step_of_a_padded_batch_matches_each_electrode(
    second_channels, patch_and_retrace
):
    """The device M-step of a batch of two full-support electrodes whose
    component counts (10 and 9) share one padded size is each electrode's
    host M-step from the same float64 sums to float64 rounding, read back at
    its own batch position: the second electrode's mixture comes back
    without its padding component, and each electrode is floored at its own
    variance floor (``mark_reg_covar`` for the first, 1 for the second's
    whitened marks), each of which binds where the other would not. With
    one channel fewer, the second electrode's components span the batch's
    5 channels with a padding slot on its padding channel, and its sums are
    the E-step's on its marks padded with zero: it comes back on its own 4
    channels."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _device_m_step_batch,
        _host_mixture,
        _mark_moments_from_sums,
        _mark_update,
    )
    from non_local_detector.likelihoods.common import padded_tile_count
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(47)
    n_batch_channels, mark_reg_covar = 5, 2.5
    n_components = (10, 9)
    n_padded = padded_tile_count(10)
    assert padded_tile_count(9) == n_padded == 10
    electrodes = []
    for n_spikes, n_comp, whitened, n_ch in (
        (7000, 10, False, 5),
        (5000, 9, True, second_channels),
    ):
        centers = rng.normal(0.0, 8.0, (n_comp, n_ch))
        labels = rng.integers(n_comp, size=n_spikes)
        # Within-component variances 0.49 and 1.69 (below and between the two
        # floors), 4, 6.25 and 9.
        marks = centers[labels] + rng.normal(size=(n_spikes, n_ch)) * np.array(
            [0.7, 1.3, 2.0, 2.5, 3.0][:n_ch]
        )
        # Nearly hard responsibilities on both sides, so the covariances stay
        # near the within-component variances.
        resp_l, resp_r = (
            rng.dirichlet(np.ones(n_comp), size=n_spikes) * 1e-3 for _ in range(2)
        )
        resp_l[np.arange(n_spikes), labels] += 1.0 - 1e-3
        resp_r[np.arange(n_spikes), labels] += 1.0 - 1e-3
        left_share = rng.uniform(0.0, 1.0, n_spikes)
        previous = ProbeMarkMixture(
            weights=np.full(n_comp, 1.0 / n_comp),
            means=rng.normal(size=(n_comp, n_ch)),
            basis=np.tile(np.eye(n_ch), (n_comp, 1, 1)),
            basis_variances=np.full((n_comp, n_ch), 2.0),
            support_indices=np.array(
                [rng.permutation(n_ch) for _ in range(n_comp)], dtype=np.int32
            ),
            support_mask=np.ones((n_comp, n_ch), dtype=bool),
            noise_variance=np.ones(n_ch),
            background_mean=np.zeros(n_ch),
            noise_whitener=np.eye(n_ch) if whitened else None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.zeros(n_comp, dtype=np.int32),
        )
        own, padded = (
            _support_sums_from_responsibilities(
                patch_and_retrace,
                marks,
                left_share,
                1.0 - left_share,
                resp_l.astype(np.float32),
                resp_r.astype(np.float32),
                previous,
                n_components=n_padded,
                block=1024,
                n_channels=channels,
            )
            for channels in (n_ch, n_batch_channels)
        )
        expected, from_padded = (
            _mark_update(
                previous,
                _mark_moments_from_sums(previous, *sums),
                covariance_rank=None,
                mark_reg_covar=mark_reg_covar,
            )
            for sums in (own, padded)
        )
        # The host M-step leaves out the padding slot's sums.
        _assert_mixtures_match(from_padded, expected)
        electrodes.append((previous, expected, padded))
    variance_floor = (mark_reg_covar, 1.0)
    # Each floor binds, and the other floor would not give the same values.
    first, second = electrodes[0][1].basis_variances, electrodes[1][1].basis_variances
    assert np.any(np.isclose(first, mark_reg_covar))
    assert np.any(np.isclose(second, 1.0))
    assert np.any((second > 1.0) & (second < mark_reg_covar))

    with _float64_context():
        updated, mass, _ = _device_m_step_batch(
            [sums for _, _, sums in electrodes],
            _batch_parameters(
                [previous for previous, _, _ in electrodes], n_padded, n_batch_channels
            ),
            jnp.asarray(variance_floor, dtype=jnp.float64),
            all_full_support=True,
        )
    updated, mass = jax.device_get((updated, mass))
    np.testing.assert_array_equal(mass[1, n_components[1] :], 0.0)
    for position, (previous, expected, _) in enumerate(electrodes):
        got = _host_mixture(previous, updated, mass, position)
        assert got.n_components == n_components[position]
        _assert_mixtures_match(got, expected)


def test_device_local_support_bases_stay_orthonormal_at_any_scale():
    """The device M-step's bases span their supports with orthonormal
    columns however large the covariances are next to a zero eigenvalue:
    four electrodes of five components on 6 of 8 slots, padding slots among
    them, whose covariances' eigenvalues run from 0.5 to 1e17 with one zero,
    in random directions. A shift of the padding diagonal by a constant
    instead of by the covariance's scale lets padding eigenvectors mix with
    or take the supports' columns."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _device_m_step_batch,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(7)
    width, n_channels, n_valid, mass = 8, 10, (6,) * 5, 1000.0
    mixtures, sums = [], []
    for _ in range(4):
        parameters, _ = _local_support_components(
            rng, n_channels=n_channels, local_width=width, n_valid=n_valid
        )
        slots = np.stack([rng.permutation(width) for _ in n_valid])
        for name in ("means", "basis", "support_indices", "support_mask"):
            parameters[name] = np.take_along_axis(
                parameters[name],
                slots.reshape(slots.shape + (1,) * (parameters[name].ndim - 2)),
                axis=1,
            )
        mixtures.append(
            ProbeMarkMixture(
                weights=np.full(len(n_valid), 1.0 / len(n_valid)),
                **{**parameters, "noise_variance": np.ones(n_channels)},
                noise_whitener=np.eye(n_channels),
                log_det_whitener=0.0,
                contact_positions=None,
                component_peak_channels=np.zeros(len(n_valid), dtype=np.int32),
            )
        )
        scatter = np.zeros((len(n_valid), width, width))
        for k, n in enumerate(n_valid):
            q = np.linalg.qr(rng.normal(size=(n, n)))[0]
            variances = np.r_[np.geomspace(0.5, 1e17, n - 1), 0.0]
            on = parameters["support_mask"][k]
            scatter[k][np.ix_(on, on)] = mass * (q * variances) @ q.T
        sums.append(
            (
                np.full(len(n_valid), mass),
                mass * rng.normal(size=(len(n_valid), n_channels)),
                scatter,
            )
        )

    with _float64_context():
        updated, _, orthonormal = _device_m_step_batch(
            [tuple(jnp.asarray(part, dtype=jnp.float64) for part in s) for s in sums],
            _batch_parameters(mixtures, len(n_valid), n_channels),
            jnp.ones(len(mixtures), dtype=jnp.float64),
            all_full_support=False,
        )
    assert np.all(np.asarray(orthonormal))
    # Each basis is the identity on its support to float64 rounding.
    basis = np.where(np.asarray(updated.support_mask)[..., None], updated.basis, 0.0)
    gram = np.einsum("ekcr,ekcs->ekrs", basis, basis)[..., :6, :6]
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(6), gram.shape), **FLOAT64_ROUNDING
    )


@pytest.mark.parametrize("scale", [1.0, 1e6], ids=["unit scale", "marks times 1e6"])
def test_device_local_support_mark_m_step_matches_the_host_m_step(
    scale, patch_and_retrace
):
    """From the same float64 sums (``_batch_e_step_statistics``), the device
    M-step of whitened full-covariance mixtures on local supports is the
    host's (``_mark_update`` of ``_mark_moments_from_sums``) to float64
    rounding: a batch of two electrodes of 11 and 10 channels (the second's
    padded) and 5 and 4 components (the second's padded), supports of 3 to 8
    of the 8 slots with padding slots among them, covariances floored at 1
    where they fall below it, one
    of them singular on a support with a padding slot, the silent channels'
    background means, and a component without mass, which keeps its
    previous parameters. The bases span their supports, so the full-rank
    E-step can score the result. Also with the marks scaled by 1e6
    (covariance entries up to about 1e13): float64 still resolves the
    singular covariance's zero eigenvalue (off the channel axes) to about
    3e-3, well under the floor, which a larger scale would not."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _device_m_step_batch,
        _host_mixture,
        _mark_moments_from_sums,
        _mark_update,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(53)
    width, n_padded_components, n_batch_channels = 8, 5, 11
    electrodes = []
    for n_ch, n_valid, n_spikes in (
        (11, (8, 6, 8, 3, 7), 8000),
        (10, (8, 8, 4, 6), 6000),
    ):
        parameters, _ = _local_support_components(
            rng, n_channels=n_ch, local_width=width, n_valid=n_valid
        )
        n_comp = len(n_valid)
        # Padding slots among the channels, not only after them.
        slots = np.stack([rng.permutation(width) for _ in range(n_comp)])
        for name in ("means", "basis", "support_indices", "support_mask"):
            parameters[name] = np.take_along_axis(
                parameters[name],
                slots.reshape(slots.shape + (1,) * (parameters[name].ndim - 2)),
                axis=1,
            )
        previous = ProbeMarkMixture(
            weights=np.full(n_comp, 1.0 / n_comp),
            **{**parameters, "noise_variance": np.ones(n_ch)},
            noise_whitener=np.eye(n_ch),
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.zeros(n_comp, dtype=np.int32),
        )
        # Spikes about each component's own mean on its support, with
        # variances below and above the floor of 1; the last component gets
        # no mass.
        labels = rng.integers(n_comp - 1, size=n_spikes)
        marks = rng.normal(0.0, 1.5, (n_spikes, n_ch))
        for k in range(n_comp - 1):
            own = labels == k
            channels = previous.support_indices[k, previous.support_mask[k]]
            marks[np.ix_(own, channels)] = rng.normal(
                20.0, 1.0, len(channels)
            ) + rng.normal(size=(own.sum(), len(channels))) * rng.uniform(
                0.5, 3.0, len(channels)
            )
        resp = np.zeros((n_spikes, n_comp))
        resp[:, : n_comp - 1] = rng.dirichlet(np.ones(n_comp - 1), n_spikes) * 0.2
        resp[np.arange(n_spikes), labels] += 0.8
        shares = rng.uniform(0.2, 1.0, n_spikes)
        # Component 1 (a support of 6 of 8 slots on the first electrode)
        # takes only its own spikes, whose first two channels are equal: its
        # covariance has a zero eigenvalue along their difference, not along
        # a channel.
        resp[labels != 1, 1] = 0.0
        first_two = previous.support_indices[1, previous.support_mask[1]][:2]
        marks[labels == 1, first_two[0]] = marks[labels == 1, first_two[1]]
        marks *= scale
        # The E-step's float64 sums, from the spikes' left samples alone.
        sums = _support_sums_from_responsibilities(
            patch_and_retrace,
            np.pad(marks, ((0, 0), (0, n_batch_channels - n_ch))),
            shares,
            np.zeros(n_spikes),
            resp.astype(np.float32),
            np.zeros((n_spikes, n_comp), np.float32),
            previous,
            n_components=n_padded_components,
            block=1024,
        )
        expected = _mark_update(
            previous,
            _mark_moments_from_sums(previous, *sums),
            covariance_rank=None,
            mark_reg_covar=1e-3,
        )
        electrodes.append((previous, expected, sums))

    # The floor binds on some column within a support's size (the columns
    # past it are 1 whatever the floor does) of a component with mass.
    assert any(
        np.any(expected.basis_variances[k, : previous.support_mask[k].sum()] == 1.0)
        for previous, expected, _ in electrodes
        for k in range(previous.weights.size - 1)
    )
    with _float64_context():
        updated, mass, orthonormal = _device_m_step_batch(
            [sums for _, _, sums in electrodes],
            _batch_parameters(
                [previous for previous, _, _ in electrodes],
                n_padded_components,
                n_batch_channels,
            ),
            jnp.ones(2, dtype=jnp.float64),
            all_full_support=False,
        )
    updated, mass, orthonormal = jax.device_get((updated, mass, orthonormal))
    assert np.all(orthonormal)
    for position, (previous, expected, _) in enumerate(electrodes):
        got = _host_mixture(previous, updated, mass, position)
        assert got.n_components == previous.n_components
        assert got.n_channels == previous.n_channels
        _assert_mixtures_match(got, expected)
        # The background means of the silent channels moved.
        assert not np.allclose(got.background_mean, previous.background_mean)
        # The massless component keeps its previous parameters.
        np.testing.assert_array_equal(got.means[-1], previous.means[-1])
        np.testing.assert_array_equal(got.basis[-1], previous.basis[-1])
        np.testing.assert_array_equal(
            got.basis_variances[-1], previous.basis_variances[-1]
        )
        # Each basis spans its support: zero on padding slots and in the
        # columns past the support's size.
        for k in range(previous.n_components):
            n = int(previous.support_mask[k].sum())
            np.testing.assert_array_equal(got.basis[k][~previous.support_mask[k]], 0.0)
            np.testing.assert_array_equal(got.basis[k][:, n:], 0.0)
            np.testing.assert_array_equal(got.basis_variances[k, n:], 1.0)


def test_batched_e_step_matches_a_per_electrode_reference():
    """The batched E-steps equal each electrode scored on its own by
    ``_e_step_block``, for electrodes with unequal spike counts (one short
    block, two blocks, three blocks) and component counts (3, 2, 3, padded
    to 4): the log likelihoods of one validation call over all three, each
    electrode's call with its responsibilities, and the device-statistics
    E-step's call over all three, each block scored by its electrode's
    mixture and rate maps, with each electrode's log likelihood, masses and
    float64 mark sums, exactly those of scoring a float32 upload of the
    marks. The batches end in empty blocks (six filled of
    eight, and three of four for the last electrode on its own; ten of
    sixteen for the statistics), which are skipped, and padding components
    get nothing. The second electrode's bases are not orthonormal, so it is
    scored by the Woodbury densities while the others use the full-rank
    ones in the per-electrode calls; the statistics call scores every
    block by the Woodbury densities."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_columns,
        _batch_log_rates,
        _batch_parameters,
        _BatchShape,
        _device_statistics_batch,
        _e_step_batch,
        _e_step_block,
        _electrode_e_step,
        _electrode_inputs,
        _ElectrodeEvents,
        _full_rank_projection,
        _median_marks,
        _orthonormal_bases,
        _spike_batch,
        _weighted_full_support_moments,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(11)
    n_ch, n_samples, n_cells = 4, 500, 23
    n_spikes = (150, 4596, 9000)
    n_components = (3, 2, 3)
    n_padded = 4
    first_column = np.cumsum((0, *n_components[:-1]))
    sample_cells = rng.integers(n_cells, size=n_samples)
    cell_rates = rng.uniform(0.5, 30.0, (n_cells, sum(n_components)))
    mixtures, electrodes, events = [], [], []
    for e, (n, n_comp) in enumerate(zip(n_spikes, n_components, strict=True)):
        basis = np.stack(
            [np.linalg.qr(rng.normal(size=(n_ch, n_ch)))[0] for _ in range(n_comp)]
        )
        if e == 1:
            basis[:, :, 0] *= 1.0 + 1e-3  # not orthonormal to 1e-6
        mixtures.append(
            ProbeMarkMixture(
                weights=np.full(n_comp, 1.0 / n_comp),
                means=rng.normal(0.0, 4.0, (n_comp, n_ch)),
                basis=basis,
                basis_variances=rng.uniform(1.0, 9.0, (n_comp, n_ch)),
                support_indices=np.stack(
                    [rng.permutation(n_ch) for _ in range(n_comp)]
                ).astype(np.int32),
                support_mask=np.ones((n_comp, n_ch), dtype=bool),
                noise_variance=np.ones(n_ch),
                background_mean=np.zeros(n_ch),
                noise_whitener=np.eye(n_ch),
                log_det_whitener=-0.3,
                contact_positions=None,
                component_peak_channels=np.zeros(n_comp, dtype=np.int32),
            )
        )
        left = rng.integers(-1, n_samples - 1, size=n)
        right = np.where(left >= 0, left + 1, -1)
        left_share = rng.uniform(0.0, 1.0, n)
        right_share = 1.0 - left_share
        marks = rng.normal(0.0, 5.0, (n, n_ch))
        log_background = rng.normal(-12.0, 2.0, n)
        electrodes.append(
            (
                marks,
                sample_cells[np.maximum(left, 0)],
                sample_cells[np.maximum(right, 0)],
                left_share,
                right_share,
                log_background,
            )
        )
        events.append(
            _ElectrodeEvents(
                left=left,
                right=right,
                left_share=left_share,
                right_share=right_share,
                total_weight=left_share + right_share,
            )
        )
    spikes, layout = _spike_batch(electrodes, n_ch)
    assert layout.n_blocks == (1, 2, 3)
    assert spikes.marks.shape[0] == 8
    assert int(spikes.n_filled) == 6
    columns = _batch_columns(first_column, n_components, n_padded)
    rates = jnp.asarray(cell_rates, jnp.float32)
    with _float64_context():
        parameters = _batch_parameters(mixtures, n_padded, n_ch)
        orthonormal = tuple(
            bool(f)
            for f in _orthonormal_bases(parameters.basis, parameters.support_mask)
        )
        assert orthonormal == (True, False, True)
        block_ll, block_unscorable = jax.device_get(
            _e_step_batch(
                spikes,
                parameters,
                _batch_log_rates(rates, columns),
                all_full_support=True,
                full_rank=False,
                tail_df=None,
                most_blocks=1,
            )
        )
        electrode_parameters, electrode_log_rates = _electrode_inputs(
            parameters, rates, columns
        )
        # The device-statistics batch: float64 marks, in blocks up to a power
        # of two.
        _, statistics_spikes, count_layout = _device_statistics_batch(
            electrodes,
            events,
            sample_cells,
            n_cells,
            _BatchShape(
                len(electrodes), sum(layout.n_blocks), layout.block, n_ch, n_padded
            ),
            _median_marks([values[0] for values in electrodes]),
        )
        assert statistics_spikes.marks.dtype == jnp.float64

        log_rates = _batch_log_rates(rates, columns)

        def statistics_of(batch):
            return _batch_statistics(
                batch, count_layout, parameters, log_rates, mixtures
            )

        statistics = statistics_of(statistics_spikes)
        # Scoring the float32 roundings of the float64 marks is scoring a
        # float32 upload of them: the log likelihoods, counts and masses are
        # its. The mark sums are of the batch's own marks, in float64: the
        # float32 upload's are those of a float64 upload of its float32
        # values, and not the float64 batch's.
        float32_spikes, _ = _spike_batch(
            electrodes, n_ch, total_blocks=statistics_spikes.marks.shape[0]
        )
        assert float32_spikes.marks.dtype == jnp.float32
        float32_statistics = statistics_of(float32_spikes)
        for got, expected in zip(statistics[:4], float32_statistics[:4], strict=True):
            np.testing.assert_allclose(got, expected, **EXACT)
        rounded_spikes = float32_spikes._replace(
            marks=float32_spikes.marks.astype(jnp.float64)
        )
        for got, expected in zip(
            float32_statistics, statistics_of(rounded_spikes), strict=True
        ):
            np.testing.assert_allclose(got, expected, **EXACT)
        assert not np.array_equal(statistics[4], float32_statistics[4])
    assert block_unscorable.sum() == 0
    np.testing.assert_array_equal(block_ll[6:], 0.0)
    assert statistics[1] == 0
    np.testing.assert_array_equal(statistics[0][6:], 0.0)

    for e, (mixture, values) in enumerate(zip(mixtures, electrodes, strict=True)):
        marks, cells_left, cells_right, left_share, right_share, log_bg = values
        n_comp = n_components[e]

        def f32(values):
            return jnp.asarray(values, dtype=jnp.float32)

        log_rates = jnp.log(
            f32(cell_rates[:, first_column[e] : first_column[e] + n_comp])
        )
        projection = (
            _full_rank_projection(
                f32(mixture.means),
                f32(mixture.basis),
                f32(mixture.basis_variances),
                jnp.asarray(mixture.support_indices),
                jnp.asarray(mixture.support_mask),
                f32(mixture.noise_variance),
                f32(mixture.background_mean),
                f32(np.median(marks, axis=0)),
                all_full_support=True,
            )
            if e != 1
            else None
        )
        ref_l, ref_r, ref_ll, ref_unscorable = _e_step_block(
            f32(marks),
            f32(mixture.means),
            f32(mixture.basis),
            f32(mixture.basis_variances),
            jnp.asarray(mixture.support_indices),
            jnp.asarray(mixture.support_mask),
            f32(mixture.noise_variance),
            f32(mixture.background_mean),
            jnp.ones(n_comp, dtype=bool),
            log_rates[cells_left],
            log_rates[cells_right],
            f32(left_share),
            f32(right_share),
            f32(mixture.log_det_whitener),
            f32(log_bg),
            all_full_support=True,
            full_rank=projection,
            tail_df=None,
        )
        assert int(ref_unscorable) == 0
        blocks = slice(
            layout.first_block[e], layout.first_block[e] + layout.n_blocks[e]
        )
        np.testing.assert_allclose(
            np.sum(block_ll[blocks], dtype=np.float64),
            float(ref_ll),
            **FLOAT32_RELATIVE,
        )

        # The training E-step: one call per electrode, on its own spikes.
        own_spikes, own_layout = _spike_batch([values], n_ch)
        n_filled = own_layout.n_blocks[0]
        assert own_spikes.marks.shape[0] == (4 if e == 2 else n_filled)
        arguments = (
            own_spikes,
            electrode_parameters[e],
            electrode_log_rates[e],
        )
        options = {
            "all_full_support": True,
            "full_rank": orthonormal[e],
            "tail_df": None,
        }
        with _float64_context():
            own_ll, own_unscorable, resp_l, resp_r = jax.device_get(
                _electrode_e_step(*arguments, **options)
            )
        assert own_unscorable == 0
        # Skipped blocks and padding components get nothing.
        np.testing.assert_array_equal(own_ll[n_filled:], 0.0)
        np.testing.assert_array_equal(resp_l[n_filled:], 0.0)
        np.testing.assert_array_equal(resp_l[..., n_comp:], 0.0)
        np.testing.assert_array_equal(resp_r[..., n_comp:], 0.0)
        got_l = resp_l.reshape(-1, n_padded)[: n_spikes[e], :n_comp]
        got_r = resp_r.reshape(-1, n_padded)[: n_spikes[e], :n_comp]
        np.testing.assert_allclose(got_l, ref_l, **BATCHED_RESPONSIBILITY_TOLERANCE)
        np.testing.assert_allclose(got_r, ref_r, **BATCHED_RESPONSIBILITY_TOLERANCE)
        np.testing.assert_allclose(
            np.sum(own_ll, dtype=np.float64), float(ref_ll), **FLOAT32_RELATIVE
        )

        # The device statistics: nothing for padding components, and the
        # log likelihood and mark sums against float64 sums of the reference
        # responsibilities, which the Woodbury densities and another compiled
        # call round differently in float32.
        cell_counts, component_mass, first, scatter = (
            values[e] for values in statistics[2:]
        )
        np.testing.assert_allclose(
            np.sum(statistics[0][blocks], dtype=np.float64),
            float(ref_ll),
            **REGROUPED_FLOAT32,
        )
        np.testing.assert_array_equal(cell_counts[:, n_comp:], 0.0)
        np.testing.assert_array_equal(component_mass[n_comp:], 0.0)
        np.testing.assert_array_equal(first[n_comp:], 0.0)
        np.testing.assert_array_equal(scatter[n_comp:], 0.0)
        gamma = left_share[:, None] * np.asarray(ref_l, np.float64) + (
            right_share[:, None] * np.asarray(ref_r, np.float64)
        )
        mass = gamma.sum(axis=0)
        means, covariances = _weighted_full_support_moments(marks, gamma, mass)
        np.testing.assert_allclose(component_mass[:n_comp], mass, **FLOAT32_ROUNDING)
        np.testing.assert_allclose(
            first[:n_comp] / component_mass[:n_comp, None], means, **FLOAT32_ROUNDING
        )
        support = mixture.support_indices
        np.testing.assert_allclose(
            scatter[:n_comp] / component_mass[:n_comp, None, None],
            covariances[
                np.arange(n_comp)[:, None, None],
                support[..., None],
                support[:, None, :],
            ],
            **SCATTER_COVARIANCE_FLOAT32,
        )


def test_spike_batch_pivots_are_each_electrodes_median_mark():
    """Each electrode's pivot is its median mark, zero on its padding channels
    and for an electrode without spikes; medians the caller computed with
    ``_median_marks`` give the same batch."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _median_marks,
        _spike_batch,
    )

    rng = np.random.default_rng(4)
    electrodes = []
    for n, n_ch in [(7, 3), (10, 4)]:
        cells = rng.integers(5, size=(2, n))
        shares = rng.uniform(size=(2, n))
        electrodes.append(
            (rng.normal(size=(n, n_ch)), *cells, *shares, rng.normal(size=n))
        )
    electrodes.insert(1, None)
    spikes, _ = _spike_batch(electrodes, 4)
    expected = np.zeros((3, 4))
    expected[0, :3] = np.median(electrodes[0][0], axis=0)
    expected[2] = np.median(electrodes[2][0], axis=0)
    np.testing.assert_array_equal(np.asarray(spikes.pivot), expected.astype(np.float32))
    medians = _median_marks([None if e is None else e[0] for e in electrodes])
    given, _ = _spike_batch(electrodes, 4, medians)
    np.testing.assert_array_equal(np.asarray(given.pivot), np.asarray(spikes.pivot))


def test_cell_count_matrix_joins_device_counts_on_the_device():
    """Every electrode's position-cell counts, without its padding components,
    joined one row per rate map, and zero rows for the padding maps: device
    counts give the host counts' float64 matrix, joined on their device
    without a read-back. The electrodes' padded widths differ, as electrodes
    of different batches' may."""
    import types

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _ElectrodeStatistics,
        _EMRun,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(23)
    n_cells = 11
    n_components = (5, 8, 3)
    host_counts = [rng.uniform(0.0, 3.0, (n_cells, n)) for n in (6, 8, 4)]
    for counts, n in zip(host_counts, n_components, strict=True):
        counts[:, n:] = -1.0  # the padding; zero from an E-step, -1 to be seen
    run = types.SimpleNamespace(
        _templates=[types.SimpleNamespace(n_components=n) for n in n_components],
        n_padded_maps=20,
    )

    def count_matrix(counts):
        statistics = [
            _ElectrodeStatistics(
                cell_counts=c, mass=None, moments=None, responsibilities=None
            )
            for c in counts
        ]
        return _EMRun._cell_count_matrix(run, statistics)

    expected = np.zeros((20, n_cells))
    expected[:16] = np.concatenate(
        [c[:, :n].T for c, n in zip(host_counts, n_components, strict=True)]
    )
    host = count_matrix(host_counts)
    with _float64_context():
        device_counts = [jnp.asarray(c) for c in host_counts]
    with jax.transfer_guard_device_to_host("disallow"):
        device = count_matrix(device_counts)

    assert isinstance(host, np.ndarray)
    np.testing.assert_array_equal(host, expected)
    assert isinstance(device, jax.Array)
    assert device.dtype == jnp.float64
    assert device.devices() == device_counts[0].devices()
    np.testing.assert_array_equal(np.asarray(device), expected)


@pytest.mark.parametrize("n_padded_maps", [100, 400])
def test_host_cell_count_matrix_is_built_once(n_padded_maps):
    """The matrix is large with many position cells, so neither its maps nor
    its padding are allocated a second time on the way."""
    import types

    n_cells, n_components = 10_000, 25
    run = types.SimpleNamespace(
        _templates=[types.SimpleNamespace(n_components=n_components)] * 4,
        n_padded_maps=n_padded_maps,
    )
    statistics = [
        types.SimpleNamespace(cell_counts=np.ones((n_cells, n_components)))
        for _ in range(4)
    ]
    matrix, peak = traced_peak(
        lambda: clusterless_probe_mixture._EMRun._cell_count_matrix(run, statistics)
    )
    assert matrix.shape == (n_padded_maps, n_cells)
    assert peak < 1.1 * matrix.nbytes


def _initial_probe_mixture(
    marks, *, contact_positions, neighborhood_radius, max_local_channels, **settings
):
    """The initial mixture of unit-weight marks without measured noise.

    ``settings`` are ``_initialize_probe_mixture``'s, its mark-fit settings
    at their defaults unless given.
    """
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _initialize_probe_mixture,
        _tile_marks,
    )

    weights = np.ones(len(marks))
    tiled = _tile_marks(
        marks,
        weights,
        contact_positions=contact_positions,
        noise_covariance=None,
        neighborhood_radius=neighborhood_radius,
        max_local_channels=max_local_channels,
    )
    return _initialize_probe_mixture(
        marks,
        weights,
        tiled,
        **{
            "mark_weight_concentration": None,
            "mark_reg_covar": 1.0,
            "mark_fit_max_spikes": 20_000,
            "mark_max_iter": 100,
            "mark_tol": 1e-4,
            "mark_random_state": 0,
            **settings,
        },
    )


def _small_probe_mixture(
    *,
    use_geometry=True,
    covariance_rank=3,
    tail_df=None,
    n_channels=12,
    n_mark_components=6,
    mark_scale=1.0,
):
    """A short dense-probe recording's marks and their initial mixture.

    ``mark_scale`` multiplies the marks, whose whitened norms are about 125
    to 315 without it.
    """
    rec = _make_dense_probe_recording(
        n_channels=n_channels, n_units=4, duration=12.0, seed=2
    )
    marks = rec["spike_waveform_features"][0] * mark_scale
    mixture = _initial_probe_mixture(
        marks,
        contact_positions=rec["contact_positions"][0] if use_geometry else None,
        neighborhood_radius=None,
        max_local_channels=8,
        covariance_rank=covariance_rank,
        n_mark_components=n_mark_components,
        tail_df=tail_df,
    )
    assert mixture.n_components == n_mark_components
    return marks, mixture


def _position_free_events(n_spikes, seed=0):
    """Random bracketing samples and shares for ``n_spikes`` spikes: some
    outside the support, some sides without a share."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _ElectrodeEvents,
    )

    rng = np.random.default_rng(seed)
    n_samples, n_cells = 40, 9
    sample_cells = rng.integers(n_cells, size=n_samples)
    left = rng.integers(-1, n_samples - 1, size=n_spikes)
    right = np.where(left >= 0, left + 1, -1)
    left_share = rng.uniform(0.0, 1.0, n_spikes)
    left_share[::7] = 0.0
    right_share = 1.0 - left_share
    events = _ElectrodeEvents(
        left=left,
        right=right,
        left_share=left_share,
        right_share=right_share,
        total_weight=left_share + right_share,
    )
    return events, sample_cells, n_cells


def _assert_statistics_match(device, host):
    for d, h in zip(device, host, strict=True):
        assert d.dtype == np.float64
        assert d.shape == h.shape
        np.testing.assert_allclose(d, h, **FLOAT64_RELATIVE)


@pytest.mark.parametrize(
    ("n_mark_components", "mark_scale", "n_padding_components"),
    [(6, 1.0, 0), (9, 0.02, 15)],
    ids=["unpadded components", "padded components"],
)
@pytest.mark.parametrize(
    ("use_geometry", "covariance_rank", "tail_df"),
    [(False, None, None), (True, 3, None), (True, 3, 8.0)],
)
@pytest.mark.parametrize("one_hot_most_cells", [None, 0], ids=["one-hot", "cell runs"])
def test_device_position_free_statistics_match_the_host(
    use_geometry,
    covariance_rank,
    tail_df,
    n_mark_components,
    mark_scale,
    n_padding_components,
    one_hot_most_cells,
    monkeypatch,
):
    """The accelerator's float64 position-free cell counts and masses
    (iteration 0) are the host's up to float64 rounding, by one-hot products
    and by cell runs (the path for many position cells, forced here): full
    support, local supports with a factor-analysis rank, and heavy tails,
    each with the mixture's own component count and padded to well over twice
    as many, as where many more are requested than fitted.
    The padded case scales the marks to whitened norms of about 2 to 6,
    near enough to 0 that a padding component (mean 0, identity covariance)
    would take responsibility if it were not masked."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    if one_hot_most_cells is not None:
        monkeypatch.setattr(
            cpm, "_POSITION_FREE_ONE_HOT_MOST_CELLS", one_hot_most_cells
        )

    marks, mixture = _small_probe_mixture(
        use_geometry=use_geometry,
        covariance_rank=covariance_rank,
        tail_df=tail_df,
        n_mark_components=n_mark_components,
        mark_scale=mark_scale,
    )
    n_padded = mixture.n_components + n_padding_components
    whitened = mixture.whiten_marks(marks)
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(marks))
    spikes = _position_free_events(len(marks))
    # The reference is the host's NumPy path, also where an accelerator is
    # the default device.
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = cpm._position_free_statistics(
        mixture, whitened, np.log(12.0), log_background, *spikes, n_padded
    )
    device = cpm._position_free_statistics_device(
        mixture, whitened, np.log(12.0), log_background, *spikes, n_padded
    )
    _assert_statistics_match(device, host)


def test_device_position_free_statistics_run_during_the_accelerator_turn(
    monkeypatch,
):
    """The initial fits' position-free statistics run on the device from
    worker threads, so every one of their device calls is made while the
    thread holds its turn on the accelerator (``_accelerator_turn``):
    device work from another thread invalidates a CUDA graph capture."""
    import contextlib
    import threading

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    held = threading.local()

    @contextlib.contextmanager
    def turn():
        held.value = True
        try:
            yield
        finally:
            held.value = False

    kernel = cpm._position_free_statistics_block
    outside = []

    def checked(*args, **kwargs):
        outside.append(not getattr(held, "value", False))
        return kernel(*args, **kwargs)

    monkeypatch.setattr(cpm, "_accelerator_turn", turn)
    monkeypatch.setattr(cpm, "_position_free_statistics_block", checked)
    monkeypatch.setattr(cpm, "_POSITION_FREE_BLOCK", 64)
    marks, mixture = _small_probe_mixture()
    whitened = mixture.whiten_marks(marks[:250])
    cpm._position_free_statistics_device(
        mixture,
        whitened,
        np.log(12.0),
        np.random.default_rng(0).normal(-25.0, 5.0, len(whitened)),
        *_position_free_events(len(whitened)),
        mixture.n_components,
    )
    assert len(outside) > 1
    assert not any(outside)


@pytest.mark.parametrize("by_runs", [False, True], ids=["one-hot", "cell runs"])
@pytest.mark.parametrize(
    ("block", "spike_counts"),
    [
        pytest.param(512, (40, 130, 260), id="below-one-block"),
        pytest.param(64, (130, 250), id="several-blocks"),
    ],
)
def test_device_position_free_statistics_share_kernels_across_spike_counts(
    block, spike_counts, by_runs, monkeypatch
):
    """Electrodes with different spike counts share one compiled device kernel
    (the dispatch is forced each way, so this holds on a CPU and on an
    accelerator): spike counts below a block, which pad to a full one
    whatever power of two they round up to, and spike counts of several
    blocks, which go through block by block. The padding rows leave the
    counts and masses equal to the host's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_POSITION_FREE_BLOCK", block)
    if by_runs:
        monkeypatch.setattr(cpm, "_POSITION_FREE_ONE_HOT_MOST_CELLS", 0)

    marks, mixture = _small_probe_mixture()
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(marks))
    log_rate = np.log(12.0)
    assert len(marks) >= max(spike_counts)
    whitened = [mixture.whiten_marks(marks[:n]) for n in spike_counts]
    spikes = [_position_free_events(n) for n in spike_counts]

    def statistics():
        return [
            cpm._position_free_statistics(
                mixture,
                w,
                log_rate,
                log_background[: len(w)],
                *events,
                mixture.n_components,
            )
            for w, events in zip(whitened, spikes, strict=True)
        ]

    # The reference is the host's NumPy path, also where an accelerator is
    # the default device.
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = statistics()
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    kernel = (
        cpm._position_free_run_block if by_runs else cpm._position_free_statistics_block
    )
    kernel.clear_cache()
    device = statistics()
    assert kernel._cache_size() == 1
    for d, h in zip(device, host, strict=True):
        _assert_statistics_match(d, h)


@pytest.mark.parametrize(
    ("most_cells_offset", "kernel_used"),
    [(0, "_position_free_statistics_block"), (-1, "_position_free_run_block")],
    ids=["at the threshold", "above it"],
)
def test_device_position_free_statistics_sum_by_cell_runs_above_the_threshold(
    most_cells_offset, kernel_used, monkeypatch
):
    """With at most ``_POSITION_FREE_ONE_HOT_MOST_CELLS`` position cells the
    device sums are one-hot products, with more they are cell runs; in
    several blocks either way, the sums are the host's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    marks, mixture = _small_probe_mixture()
    whitened = mixture.whiten_marks(marks)[:300]
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(whitened))
    spikes = _position_free_events(len(whitened))
    n_cells = spikes[2]
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = cpm._position_free_statistics(
        mixture, whitened, np.log(12.0), log_background, *spikes, mixture.n_components
    )
    monkeypatch.setattr(cpm, "_POSITION_FREE_BLOCK", 64)
    monkeypatch.setattr(
        cpm, "_POSITION_FREE_ONE_HOT_MOST_CELLS", n_cells + most_cells_offset
    )
    calls = []
    for name in ("_position_free_statistics_block", "_position_free_run_block"):

        def spy(*args, kernel=getattr(cpm, name), name=name, **kwargs):
            calls.append(name)
            return kernel(*args, **kwargs)

        monkeypatch.setattr(cpm, name, spy)
    device = cpm._position_free_statistics_device(
        mixture, whitened, np.log(12.0), log_background, *spikes, mixture.n_components
    )
    assert calls == [kernel_used] * 5
    _assert_statistics_match(device, host)


@pytest.mark.parametrize(
    ("bound", "by_runs"),
    [
        ("_CELL_ARRAY_BYTES", False),
        ("_POSITION_FREE_ARRAY_BYTES", False),
        ("_POSITION_FREE_ARRAY_BYTES", True),
    ],
    ids=["cells", "components", "components, cell runs"],
)
def test_device_position_free_statistics_take_fewer_rows_with_large_arrays(
    bound, by_runs, monkeypatch
):
    """Blocks hold fewer rows where the one-hot spread of many position cells
    would exceed ``_CELL_ARRAY_BYTES``, or a (rows, components, local width)
    array, padding components included, ``_POSITION_FREE_ARRAY_BYTES``; the
    sums are the host's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    marks, mixture = _small_probe_mixture()
    whitened = mixture.whiten_marks(marks)[:300]
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(whitened))
    spikes = _position_free_events(len(whitened))
    n_padded = 2 * mixture.n_components
    arguments = (mixture, whitened, np.log(12.0), log_background, *spikes, n_padded)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = cpm._position_free_statistics(*arguments)
    if by_runs:
        monkeypatch.setattr(cpm, "_POSITION_FREE_ONE_HOT_MOST_CELLS", 0)
    row_bytes = {
        "_CELL_ARRAY_BYTES": 16 * spikes[2],
        "_POSITION_FREE_ARRAY_BYTES": 8 * n_padded * mixture.local_width,
    }[bound]
    # One byte under the array of 128 rows.
    monkeypatch.setattr(cpm, bound, 128 * row_bytes - 1)
    name = "_position_free_run_block" if by_runs else "_position_free_statistics_block"
    kernel = getattr(cpm, name)
    rows = []

    def spy(*args, **kwargs):
        # The cell runs' kernel takes the sums and the layout before the marks.
        rows.append(len(args[2 if by_runs else 0]))
        return kernel(*args, **kwargs)

    monkeypatch.setattr(cpm, name, spy)
    device = cpm._position_free_statistics_device(*arguments)
    assert rows == [64] * 5
    _assert_statistics_match(device, host)


@pytest.mark.parametrize(
    "smoothness_length",
    [None, 10.0, "reml"],
    ids=["ridge", "smoothness_prior", "reml_smoothness_prior"],
)
def test_device_e_step_statistics_reproduce_the_host_em(monkeypatch, smoothness_length):
    """With the M-step statistics computed on the device (forced here on the
    CPU), EM follows the host EM up to float32 rounding, with or without the
    rate-map smoothness prior, and every E-step, after a device M-step too,
    uses the full-rank densities."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    env, time, pos, spikes, marks = _make_overlapping_marks_recording(seed=5)

    def fit():
        return fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            spikes,
            marks,
            env,
            n_mark_components=2,
            covariance_rank=None,
            n_em_iterations=5,
            em_validation_blocks=0,
            em_tol=-np.inf,
            log_rate_smoothness_length=smoothness_length,
            disable_progress_bar=True,
        )

    host = fit()
    calls = []

    e_step = cpm._batch_e_step_statistics

    def recorded(*args, **kwargs):
        calls.append(kwargs["full_rank"])
        return e_step(*args, **kwargs)

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_batch_e_step_statistics", recorded)
    device = fit()
    # One call per batch (the electrode's) and E-step (iteration 0 and five
    # more), each computing the M-step's statistics with the full-rank
    # densities.
    assert len(marks) == 1
    assert calls == [True] * 6
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        **FLOAT32_RELATIVE,
    )
    np.testing.assert_allclose(
        device["log_rate_maps"][0], host["log_rate_maps"][0], **FLOAT32_ROUNDING
    )


def test_full_rank_e_step_densities_match_the_exact_gaussians():
    """The E-step's single-product densities for full-support, full-rank
    components are as close to the exact Gaussian log densities as the
    Woodbury densities: permuted supports, unequal noise variances, and marks
    far from the origin, where the float32 marks themselves are rounded to
    ~2e-4 (uncentred products would be about three times further off)."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _full_rank_log_density,
        _full_rank_projection,
        _woodbury_log_density,
    )

    rng = np.random.default_rng(4)
    n_ch, n_comp, n_spikes, offset = 6, 4, 400, 3000.0
    noise_var = rng.uniform(0.5, 2.0, n_ch)
    basis = np.stack(
        [np.linalg.qr(rng.normal(size=(n_ch, n_ch)))[0] for _ in range(n_comp)]
    )
    basis_var = rng.uniform(0.5, 20.0, (n_comp, n_ch))
    support = np.stack([rng.permutation(n_ch) for _ in range(n_comp)]).astype(np.int32)
    means = offset + rng.normal(scale=5.0, size=(n_comp, n_ch))  # support order
    owner = rng.integers(n_comp, size=n_spikes)
    features = np.empty((n_spikes, n_ch))
    features[np.arange(n_spikes)[:, None], support[owner]] = means[owner] + rng.normal(
        scale=3.0, size=(n_spikes, n_ch)
    )

    exact = np.empty((n_spikes, n_comp))
    for k in range(n_comp):
        local_std = np.sqrt(noise_var[support[k]])
        cov = (local_std[:, None] * (basis[k] * basis_var[k]) @ basis[k].T) * (
            local_std[None, :]
        )
        exact[:, k] = multivariate_normal(means[k], cov).logpdf(features[:, support[k]])

    f32 = {
        "features": jnp.asarray(features, jnp.float32),
        "means": jnp.asarray(means, jnp.float32),
        "basis": jnp.asarray(basis, jnp.float32),
        "basis_variances": jnp.asarray(basis_var, jnp.float32),
        "support_indices": jnp.asarray(support),
        "noise_variance": jnp.asarray(noise_var, jnp.float32),
    }
    projection = _full_rank_projection(
        f32["means"],
        f32["basis"],
        f32["basis_variances"],
        f32["support_indices"],
        jnp.ones((n_comp, n_ch), dtype=bool),
        f32["noise_variance"],
        jnp.zeros(n_ch, jnp.float32),
        jnp.asarray(np.median(features, axis=0), jnp.float32),
        all_full_support=True,
    )
    full_rank = np.asarray(_full_rank_log_density(f32["features"], projection))
    woodbury = np.asarray(
        _woodbury_log_density(
            **f32,
            support_mask=jnp.ones((n_comp, n_ch), dtype=bool),
            background_mean=jnp.zeros(n_ch, jnp.float32),
            is_component=jnp.ones(n_comp, dtype=bool),
            all_full_support=True,
        )
    )
    woodbury_error = np.max(np.abs(woodbury - exact))
    assert woodbury_error < WOODBURY_FLOAT32_ERROR_MAX
    assert np.max(np.abs(full_rank - exact)) <= WOODBURY_ERROR_FACTOR * woodbury_error


def _local_support_components(rng, *, n_channels, local_width, n_valid):
    """Gaussian components of full rank on local supports of ``n_valid`` channels.

    Returns the ``_woodbury_log_density`` parameters in float64, with padding
    slots (index 0, masked) and basis columns of zero past each support's
    size, and each component's ``(channels, mean, covariance)`` on its
    support.
    """
    n_comp = len(n_valid)
    noise_var = rng.uniform(0.5, 2.0, n_channels)
    parameters = {
        "means": np.zeros((n_comp, local_width)),
        "basis": np.zeros((n_comp, local_width, local_width)),
        "basis_variances": np.ones((n_comp, local_width)),
        "support_indices": np.zeros((n_comp, local_width), dtype=np.int32),
        "support_mask": np.arange(local_width)[None, :] < np.asarray(n_valid)[:, None],
        "noise_variance": noise_var,
        "background_mean": rng.normal(0.0, 2.0, n_channels),
    }
    on_support = []
    for k, n in enumerate(n_valid):
        channels = rng.permutation(n_channels)[:n]
        q = np.linalg.qr(rng.normal(size=(n, n)))[0]
        variances = rng.uniform(0.5, 20.0, n)
        mean = 40.0 + rng.normal(scale=5.0, size=n)
        parameters["support_indices"][k, :n] = channels
        parameters["means"][k, :n] = mean
        parameters["basis"][k, :n, :n] = q
        parameters["basis_variances"][k, :n] = variances
        local_std = np.sqrt(noise_var[channels])
        on_support.append(
            (
                channels,
                mean,
                (local_std[:, None] * (q * variances) @ q.T) * local_std[None, :],
            )
        )
    return parameters, on_support


def test_local_support_projection_densities_match_the_exact_gaussians():
    """The E-step's single-product densities for components of full rank on
    local supports are the exact Gaussian log densities: supports of unequal
    size in permuted channel order (padding slots, and basis columns of zero
    past a support's size), unequal noise variances, a background mean the
    channels outside each support are scored about, and two padding channels
    that hold values no density may read. In float64 they are exact; in
    float32 they are as close as the Woodbury densities."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _full_rank_log_density,
        _full_rank_projection,
        _woodbury_log_density,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(8)
    n_ch, n_padding, local_width, n_spikes = 9, 2, 5, 400
    n_valid = (5, 3, 4, 5)
    n_comp = len(n_valid)
    parameters, on_support = _local_support_components(
        rng, n_channels=n_ch, local_width=local_width, n_valid=n_valid
    )
    noise_var, background = parameters["noise_variance"], parameters["background_mean"]
    owner = rng.integers(n_comp, size=n_spikes)
    features = background + np.sqrt(noise_var) * rng.normal(size=(n_spikes, n_ch))
    for row, k in zip(features, owner, strict=True):
        channels, mean, _ = on_support[k]
        row[channels] = mean + rng.normal(scale=3.0, size=len(channels))

    exact = np.empty((n_spikes, n_comp))
    for k, (channels, mean, covariance) in enumerate(on_support):
        outside = np.setdiff1d(np.arange(n_ch), channels)
        exact[:, k] = multivariate_normal(mean, covariance).logpdf(
            features[:, channels]
        ) + np.sum(
            norm(background[outside], np.sqrt(noise_var[outside])).logpdf(
                features[:, outside]
            ),
            axis=1,
        )

    padded = np.pad(features, ((0, 0), (0, n_padding)), constant_values=7.0)
    is_channel = jnp.arange(n_ch + n_padding) < n_ch

    def densities(dtype):
        values = {
            name: jnp.asarray(value, value.dtype if value.dtype.kind in "ib" else dtype)
            for name, value in parameters.items()
        }
        values["noise_variance"] = jnp.pad(
            values["noise_variance"], (0, n_padding), constant_values=1.0
        )
        values["background_mean"] = jnp.pad(values["background_mean"], (0, n_padding))
        marks = jnp.asarray(padded, dtype)
        projection = _full_rank_projection(
            **values,
            pivot=jnp.asarray(np.median(padded, axis=0), dtype),
            is_channel=is_channel,
            all_full_support=False,
        )
        return (
            np.asarray(_full_rank_log_density(marks, projection)),
            np.asarray(
                _woodbury_log_density(
                    marks,
                    **values,
                    is_component=jnp.ones(n_comp, dtype=bool),
                    is_channel=is_channel,
                )
            ),
        )

    with _float64_context():
        projected, woodbury = densities(jnp.float64)
    assert projected.dtype == np.float64
    np.testing.assert_allclose(woodbury, exact, **WOODBURY_DENSITY_FLOAT64)
    assert_finite_allclose(projected, exact, WOODBURY_DENSITY_FLOAT64)

    projected, woodbury = densities(jnp.float32)
    woodbury_error = np.max(np.abs(woodbury - exact))
    assert woodbury_error < WOODBURY_FLOAT32_ERROR_MAX
    assert np.max(np.abs(projected - exact)) <= WOODBURY_ERROR_FACTOR * woodbury_error


@pytest.mark.parametrize("noise_variance", [1.0, 1e36])
def test_local_support_projection_densities_survive_a_mark_whose_square_overflows(
    noise_variance,
):
    """A finite mark of 2e19 squares to inf in float32. The component whose
    support holds that channel, with its mean there, keeps its density (the
    channel is not outside its support), and the component that scores the
    channel as background gets the Woodbury form's density: none with unit
    noise, and a finite one when the noise is as large as the mark."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _full_rank_log_density,
        _full_rank_projection,
        _woodbury_log_density,
    )

    large = 2e19
    features = jnp.asarray([[large, 0.0], [0.0, 0.0]], jnp.float32)
    # Component k's support is channel k.
    parameters = {
        "means": jnp.asarray([[large], [0.0]], jnp.float32),
        "basis": jnp.ones((2, 1, 1), jnp.float32),
        "basis_variances": jnp.ones((2, 1), jnp.float32),
        "support_indices": jnp.asarray([[0], [1]]),
        "support_mask": jnp.ones((2, 1), dtype=bool),
        "noise_variance": jnp.full(2, noise_variance, jnp.float32),
        "background_mean": jnp.zeros(2, jnp.float32),
    }
    projection = _full_rank_projection(
        **parameters, pivot=jnp.zeros(2, jnp.float32), all_full_support=False
    )
    projected = np.asarray(_full_rank_log_density(features, projection))
    woodbury = np.asarray(
        _woodbury_log_density(
            features, **parameters, is_component=jnp.ones(2, dtype=bool)
        )
    )
    assert np.isfinite(projected[0, 0])
    assert np.isfinite(projected[0, 1]) == (noise_variance > 1.0)
    np.testing.assert_allclose(projected, woodbury, **FLOAT32_RELATIVE)


def test_orthonormal_bases_must_span_their_supports():
    """The full-rank densities need each basis to span its component's
    support with orthonormal columns: a basis with a column of zero past the
    size of a smaller support qualifies, and one that is missing a direction
    of its support, is scaled by 1e-3, or reaches onto a padding slot's
    column does not. Each electrode is judged by its own components."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _orthonormal_bases,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(2)
    parameters, _ = _local_support_components(
        rng, n_channels=9, local_width=5, n_valid=(5, 3, 4)
    )
    basis, mask = parameters["basis"], parameters["support_mask"]
    missing_direction = basis.copy()
    missing_direction[1, :, 2] = 0.0
    scaled = basis.copy()
    scaled[2, :, 0] *= 1.0 + 1e-3
    extra_column = basis.copy()
    extra_column[1, :3, 4] = basis[1, :3, 0]
    with _float64_context():
        flags = np.asarray(
            _orthonormal_bases(
                jnp.asarray(np.stack([basis, missing_direction, scaled, extra_column])),
                jnp.asarray(np.stack([mask] * 4)),
            )
        )
    np.testing.assert_array_equal(flags, [True, False, False, False])


@pytest.mark.parametrize("tail_df", [None, 4.0])
def test_silent_channel_update_maximizes_expected_complete_data_likelihood(tail_df):
    """The background mean and the noise variance of a channel no component
    covers maximize the expected complete-data log likelihood when part of each
    spike belongs to the background ``beta q(m)``, which does not depend on
    them: only the component responsibilities of components that leave a
    channel off their support weigh that channel's marks. With heavy tails,
    each of those marks has its own latent scale, whose posterior is taken
    under the previous mixture."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _mark_m_step,
        _tail_scale_quadrature,
    )

    rng = np.random.default_rng(7)
    n_spikes, n_ch = 300, 5
    # Component 0 covers channels 0-1 and component 1 channels 2-3; channel 4
    # lies outside both supports.
    previous = ProbeMarkMixture(
        weights=np.array([0.5, 0.5]),
        means=np.array([[6.0, 4.0], [5.0, 7.0]]),
        basis=np.tile(np.eye(2), (2, 1, 1)),
        basis_variances=np.full((2, 2), 2.0),
        support_indices=np.array([[0, 1], [2, 3]], dtype=np.int32),
        support_mask=np.ones((2, 2), dtype=bool),
        noise_variance=np.array([1.0, 1.5, 0.8, 1.2, 2.0]),
        background_mean=np.zeros(n_ch),
        noise_whitener=None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.array([0, 2], dtype=np.int32),
        tail_df=tail_df,
    )
    marks = rng.normal(3.0, 3.0, size=(n_spikes, n_ch))
    # Responsibilities of the two components; the rest of each spike, on
    # average a third, is the background's.
    responsibilities = rng.dirichlet(np.ones(3), size=n_spikes)[:, :2]
    weights = rng.uniform(0.5, 1.5, n_spikes)
    gamma = weights[:, None] * responsibilities

    updated = _mark_m_step(
        marks,
        weights,
        responsibilities,
        previous,
        covariance_rank=None,
        mark_reg_covar=1e-6,
    )

    log_scale_weights, scales = (
        (np.zeros(1), np.ones(1))
        if tail_df is None
        else _tail_scale_quadrature(tail_df)
    )

    def log_density(mean: np.ndarray, variance: np.ndarray) -> np.ndarray:
        """Of each mark under each latent scale, shape (n_spikes, n_ch, n_scales)."""
        return norm.logpdf(
            marks[:, :, None], mean[:, None], np.sqrt(variance[:, None] / scales)
        )

    is_off_support = np.array([[0, 0, 1, 1, 1], [1, 1, 0, 0, 1]])
    log_joint = log_scale_weights + log_density(
        previous.background_mean, previous.noise_variance
    )
    gamma_scales = (gamma @ is_off_support)[:, :, None] * np.exp(
        log_joint - logsumexp(log_joint, axis=2, keepdims=True)
    )

    def negative_expected_log_likelihood(params: np.ndarray) -> float:
        variance = np.append(previous.noise_variance[:4], np.exp(params[n_ch]))
        return -float(
            np.sum(gamma_scales * log_density(params[:n_ch], variance)) / np.sum(gamma)
        )

    best = minimize(
        negative_expected_log_likelihood,
        np.zeros(n_ch + 1),
        method="BFGS",
    )
    assert best.success, best.message
    # The numerical maximizer is accurate to ~1e-5 (gradient tolerance).
    np.testing.assert_allclose(
        updated.background_mean, best.x[:n_ch], rtol=0, atol=OPTIMIZER_ATOL
    )
    np.testing.assert_allclose(
        updated.noise_variance[4], np.exp(best.x[n_ch]), rtol=OPTIMIZER_RTOL
    )


def test_heavy_tail_mark_update_maximizes_expected_complete_data_likelihood():
    """With heavy tails, each component's updated mean and covariance maximize
    the expected complete-data log likelihood over the spikes' latent scales,
    whose posterior is taken under the previous mixture. The marks have heavier
    tails than the model, so the expected scales do not average 1: weighting by
    them, and dividing by the responsibility mass rather than their sum, both
    matter."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _mark_m_step,
        _tail_scale_quadrature,
    )

    rng = np.random.default_rng(3)
    n_spikes, n_ch, tail_df = 400, 3, 4.0
    previous = ProbeMarkMixture(
        weights=np.array([0.5, 0.5]),
        means=np.array([[6.0, 4.0, 0.0], [0.0, 5.0, 7.0]]),
        basis=np.tile(np.eye(n_ch), (2, 1, 1)),
        basis_variances=np.array([[2.0, 1.0, 3.0], [1.5, 2.5, 1.0]]),
        support_indices=np.tile(np.arange(n_ch, dtype=np.int32), (2, 1)),
        support_mask=np.ones((2, n_ch), dtype=bool),
        noise_variance=np.ones(n_ch),
        background_mean=np.zeros(n_ch),
        noise_whitener=None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.array([0, 2], dtype=np.int32),
        tail_df=tail_df,
    )
    marks = previous.means[rng.integers(2, size=n_spikes)] + rng.standard_t(
        2.0, size=(n_spikes, n_ch)
    )
    # The rest of each spike, on average a third, is the background's.
    responsibilities = rng.dirichlet(np.ones(3), size=n_spikes)[:, :2]
    weights = rng.uniform(0.5, 1.5, n_spikes)
    log_scale_weights, scales = _tail_scale_quadrature(tail_df)

    updated = _mark_m_step(
        marks,
        weights,
        responsibilities,
        previous,
        covariance_rank=None,
        mark_reg_covar=1e-6,
    )

    diagonal, lower = np.diag_indices(n_ch), np.tril_indices(n_ch, -1)
    for k in range(2):
        log_joint = np.column_stack(
            [
                log_weight
                + multivariate_normal.logpdf(
                    marks, previous.means[k], np.diag(previous.basis_variances[k]) / s
                )
                for log_weight, s in zip(log_scale_weights, scales, strict=True)
            ]
        )
        scale_posterior = np.exp(log_joint - logsumexp(log_joint, axis=1)[:, None])
        gamma = (weights * responsibilities[:, k])[:, None] * scale_posterior

        def cholesky(params: np.ndarray) -> np.ndarray:
            factor = np.zeros((n_ch, n_ch))
            factor[diagonal] = np.exp(params[n_ch : 2 * n_ch])
            factor[lower] = params[2 * n_ch :]
            return factor

        def negative_expected_log_likelihood(
            params: np.ndarray, gamma: np.ndarray = gamma
        ) -> float:
            factor = cholesky(params)
            covariance = factor @ factor.T
            log_density = np.column_stack(
                [
                    multivariate_normal.logpdf(marks, params[:n_ch], covariance / s)
                    for s in scales
                ]
            )
            return -float(np.sum(gamma * log_density) / np.sum(gamma))

        best = minimize(
            negative_expected_log_likelihood,
            np.concatenate([previous.means[k], np.zeros(2 * n_ch)]),
            method="BFGS",
        )
        assert best.success, best.message
        # The numerical maximizer is accurate to ~1e-5 (gradient tolerance).
        np.testing.assert_allclose(
            updated.means[k], best.x[:n_ch], rtol=0, atol=OPTIMIZER_ATOL
        )
        factor = cholesky(best.x)
        np.testing.assert_allclose(
            _covariances_of_factors(
                updated.basis[[k]],
                updated.basis_variances[[k]],
                updated.noise_variance[None],
            )[0],
            factor @ factor.T,
            rtol=0,
            atol=OPTIMIZER_COVARIANCE_ATOL,
        )


def _covariances_of_factors(q, lam, noise):
    """The covariances the factors stand for: ``Psi^{1/2} (I + Q (lam - 1) Q^T)
    Psi^{1/2}``, shape (n, m, m)."""
    standardized = np.eye(q.shape[1]) + np.einsum("ncr,nr,ndr->ncd", q, lam - 1.0, q)
    scale = np.sqrt(noise)
    return scale[:, :, None] * standardized * scale[:, None, :]


@pytest.mark.parametrize("spare_columns", [0, 2])
@pytest.mark.parametrize(
    ("covariance_rank", "full_rank_floor"),
    [
        pytest.param(None, 0.5, id="full covariance with a floor"),
        pytest.param(2, None, id="two factors"),
        pytest.param(None, None, id="every factor"),
    ],
)
def test_factors_give_the_floored_or_truncated_covariance(
    covariance_rank, full_rank_floor, spare_columns
):
    """The factors of covariances built from known eigenvectors and
    eigenvalues stand for the covariance the route is defined to give. With
    a floor: the covariance with its eigenvalues below the floor raised to
    it, whatever the noise variance (rows in unit noise and not, one all
    zero, one of rank 1, and eigenvalues tied at the floor). Without one: the
    noise plus the leading factors of the covariance in noise units, each
    factor's variance at least the noise's (some leading eigenvalues are
    below 1). The kept columns are orthonormal with descending variances;
    the columns beyond them (unused factors, and spare columns) are zero
    with unit variance."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _eigendecompose_local_covariances,
    )

    rng = np.random.default_rng(8)
    n, m = 8, 5
    vectors = np.linalg.qr(rng.normal(size=(n, m, m)))[0]
    values = np.sort(rng.uniform(0.05, 4.0, (n, m)), axis=1)[:, ::-1]
    values[1] = 0.0
    values[2, 1:] = 0.0
    values[3] = [0.9, 0.8, 0.3, 0.2, 0.1]  # every factor at or below the noise
    noise = rng.uniform(0.5, 2.0, (n, m))
    noise[::2] = 1.0
    known = np.einsum("ncr,nr,ndr->ncd", vectors, values, vectors)
    if full_rank_floor is None:
        # The eigenvalues are those of the covariance in noise units.
        scale = np.sqrt(noise)
        covs = scale[:, :, None] * known * scale[:, None, :]
        n_factors = m if covariance_rank is None else covariance_rank
        kept = np.zeros(m, dtype=bool)
        kept[:n_factors] = True
        expected = _covariances_of_factors(
            vectors, np.where(kept, np.maximum(values, 1.0), 1.0), noise
        )
    else:
        covs = known
        assert np.sum(values < full_rank_floor) > m  # the floor binds, with ties
        n_factors = m
        expected = np.einsum(
            "ncr,nr,ndr->ncd", vectors, np.maximum(values, full_rank_floor), vectors
        )
    max_rank = n_factors + spare_columns

    q, lam = _eigendecompose_local_covariances(
        covs,
        noise,
        covariance_rank=covariance_rank,
        max_rank=max_rank,
        full_rank_floor=full_rank_floor,
    )

    assert q.shape == (n, m, max_rank)
    assert lam.shape == (n, max_rank)
    np.testing.assert_allclose(
        _covariances_of_factors(q, lam, noise), expected, **FACTOR_COVARIANCE_FLOAT64
    )
    gram = np.einsum("ncr,ncs->nrs", q[:, :, :n_factors], q[:, :, :n_factors])
    np.testing.assert_allclose(
        gram,
        np.broadcast_to(np.eye(n_factors), gram.shape),
        **FACTOR_COVARIANCE_FLOAT64,
    )
    assert np.all(np.diff(lam[:, :n_factors], axis=1) <= 0.0)
    np.testing.assert_array_equal(q[:, :, n_factors:], 0.0)
    np.testing.assert_array_equal(lam[:, n_factors:], 1.0)


@pytest.mark.parametrize(
    ("covariance_rank", "full_rank_floor"),
    [
        pytest.param(None, 1e-3, id="full covariance with a floor"),
        pytest.param(2, None, id="two factors"),
        pytest.param(None, None, id="every factor"),
    ],
)
def test_stacked_covariances_factor_as_each_alone(covariance_rank, full_rank_floor):
    """Covariances factored in one stack come out exactly as each factored
    alone. Under a floor, rows with unit noise (the direct
    eigendecomposition) are mixed with rows whose noise is not. Two all-zero
    and two rank-1 covariances are in the stack."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _eigendecompose_local_covariances,
    )

    rng = np.random.default_rng(5)
    n, m = 7, 5
    draws = rng.normal(size=(n, 3 * m, m))
    covs = np.einsum("nsc,nsd->ncd", draws, draws) / (3 * m)
    covs[2:4] = 0.0
    covs[4:6] = np.einsum("nc,nd->ncd", draws[4:6, 0], draws[4:6, 0])
    noise = rng.uniform(0.5, 2.0, (n, m))
    noise[::2] = 1.0
    options = {
        "covariance_rank": covariance_rank,
        "max_rank": m,
        "full_rank_floor": full_rank_floor,
    }

    q, lam = _eigendecompose_local_covariances(covs, noise, **options)

    assert q.shape == (n, m, m)
    assert lam.shape == (n, m)
    for i in range(n):
        q_i, lam_i = _eigendecompose_local_covariances(
            covs[i : i + 1], noise[i : i + 1], **options
        )
        np.testing.assert_array_equal(q[i], q_i[0])
        np.testing.assert_array_equal(lam[i], lam_i[0])
    # Not the same factors in every row.
    assert not np.allclose(lam[0], lam[1])


def _supports_of_five_components(kind, n_channels=6):
    """Five components' supports: on all channels, or on three slots each
    with two of them padded in different slots."""
    if kind == "full":
        indices = np.tile(np.arange(n_channels, dtype=np.int32), (5, 1))
        return indices, np.ones((5, n_channels), dtype=bool)
    indices = np.array(
        [[0, 1, 2], [2, 3, 4], [4, 5, 0], [1, 2, 3], [3, 4, 5]], dtype=np.int32
    )
    mask = np.array(
        [[True] * 3, [True, True, False], [False, True, True], [True] * 3, [True] * 3]
    )
    return indices, mask


@pytest.mark.parametrize(
    ("covariance_rank", "full_rank_floor"),
    [
        pytest.param(2, None, id="two factors"),
        pytest.param(None, 1e-3, id="full covariance with a floor"),
    ],
)
def test_covariances_are_factored_onto_each_components_own_slots(
    covariance_rank, full_rank_floor
):
    """Components are factored in groups of equal support size and written
    back to their own valid slots: two with a padding slot, in different
    places, get a smaller factor (with a full covariance, one column fewer
    than the others) and keep zeros in their padding rows, one without a
    covariance is left untouched, and each factor uses the noise variance
    of the component's own channels."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _eigendecompose_local_covariances,
        _factor_local_covariances,
    )

    rng = np.random.default_rng(6)
    support_indices, support_mask = _supports_of_five_components("local")
    n_comp, c_loc = support_indices.shape
    rank = c_loc if covariance_rank is None else covariance_rank
    noise_variance = rng.uniform(0.5, 2.0, 6)
    covariances = []
    for k in range(n_comp):
        m = int(support_mask[k].sum())
        draws = rng.normal(size=(4 * m, m))
        covariances.append(None if k == 3 else draws.T @ draws / (4 * m))
    basis = np.full((n_comp, c_loc, rank), 7.0)
    basis[~support_mask] = 0.0
    basis_variances = np.full((n_comp, rank), 7.0)
    options = {"covariance_rank": covariance_rank, "full_rank_floor": full_rank_floor}

    _factor_local_covariances(
        basis,
        basis_variances,
        support_indices,
        support_mask,
        covariances,
        noise_variance,
        **options,
    )

    for k in range(n_comp):
        if k == 3:
            np.testing.assert_array_equal(basis[k], 7.0)
            np.testing.assert_array_equal(basis_variances[k], 7.0)
            continue
        q_k, lam_k = _eigendecompose_local_covariances(
            covariances[k][None],
            noise_variance[support_indices[k, support_mask[k]]][None],
            max_rank=rank,
            **options,
        )
        np.testing.assert_array_equal(basis[k, support_mask[k]], q_k[0])
        np.testing.assert_array_equal(basis_variances[k], lam_k[0])
    np.testing.assert_array_equal(basis[~support_mask], 0.0)
    if covariance_rank is None:
        # Two valid channels give two factors; the third column is unused.
        padded = ~support_mask.all(axis=1)
        np.testing.assert_array_equal(basis[padded, :, 2], 0.0)
        np.testing.assert_array_equal(basis_variances[padded, 2], 1.0)


def _constrained_covariance(cov, noise, covariance_rank, floor):
    """One covariance under a route's constraint, by a direct eigendecomposition.

    A full covariance (``covariance_rank`` None) has its eigenvalues below
    ``floor`` raised to it. Otherwise it is the noise plus the
    ``covariance_rank`` leading factors of the covariance in noise units,
    each with at least the noise's variance.
    """
    if covariance_rank is None:
        values, vectors = np.linalg.eigh(cov)
        return (vectors * np.maximum(values, floor)) @ vectors.T
    scale = np.sqrt(noise)
    values, vectors = np.linalg.eigh(cov / np.outer(scale, scale))
    leading = vectors[:, -covariance_rank:]
    gain = np.maximum(values[-covariance_rank:], 1.0) - 1.0
    return np.outer(scale, scale) * (np.eye(len(cov)) + (leading * gain) @ leading.T)


_MARK_UPDATE_ROUTES = pytest.mark.parametrize(
    ("supports", "covariance_rank", "whitened", "mark_reg_covar"),
    [
        pytest.param("local", None, True, 1e-3, id="local supports, full covariance"),
        pytest.param(
            "local",
            None,
            False,
            1.5,
            id="local supports, full covariance, noise fitted",
        ),
        pytest.param(
            "local", 2, False, 1e-3, id="local supports, two factors, noise fitted"
        ),
        pytest.param(
            "full", 2, False, 1e-3, id="full support, two factors, noise fitted"
        ),
        pytest.param("full", None, False, 1.5, id="full support, full covariance"),
    ],
)


def _mark_update_case(supports, covariance_rank, whitened, mark_reg_covar):
    """One mark update of five components from random spikes.

    The channels' variances run from 0.25 to 9, on both sides of the floors,
    and the last component gets no responsibility. Returns the previous
    mixture, the update's moments, the updated mixture and the options.
    """
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _mark_moments,
        _mark_update,
    )

    rng = np.random.default_rng(12)
    n_spikes, n_ch = 600, 6
    support_indices, support_mask = _supports_of_five_components(supports)
    n_comp, c_loc = support_indices.shape
    rank = c_loc if covariance_rank is None else covariance_rank
    basis = np.tile(np.eye(c_loc, rank), (n_comp, 1, 1))
    basis[~support_mask] = 0.0
    previous = ProbeMarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        means=np.where(support_mask, rng.normal(4.0, 2.0, (n_comp, c_loc)), 0.0),
        basis=basis,
        basis_variances=np.full((n_comp, rank), 2.0),
        support_indices=support_indices,
        support_mask=support_mask,
        noise_variance=np.ones(n_ch) if whitened else rng.uniform(0.5, 2.0, n_ch),
        background_mean=rng.normal(size=n_ch),
        noise_whitener=np.eye(n_ch) if whitened else None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=support_indices[:, 0].copy(),
    )
    marks = rng.normal(size=(n_spikes, n_ch)) * np.linspace(0.5, 3.0, n_ch)
    weights = rng.uniform(0.2, 1.0, n_spikes)
    responsibilities = np.concatenate(
        [rng.dirichlet(np.ones(n_comp - 1), size=n_spikes), np.zeros((n_spikes, 1))],
        axis=1,
    )
    options = {"covariance_rank": covariance_rank, "mark_reg_covar": mark_reg_covar}
    moments = _mark_moments(marks, weights, responsibilities, previous)
    return previous, moments, _mark_update(previous, moments, **options), options


@_MARK_UPDATE_ROUTES
def test_mark_update_constrains_each_components_own_covariance(
    supports, covariance_rank, whitened, mark_reg_covar
):
    """The mark update gives each component, on its own channels, its sample
    covariance under the route's constraint in the updated noise variance:
    for a full covariance the eigenvalues below the floor (1 with measured
    noise, otherwise ``mark_reg_covar``) raised to it, otherwise the noise
    plus the leading factors. Supports of two sizes are updated together and
    a component without mass keeps its factors."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _local_covariances,
    )

    previous, moments, updated, _ = _mark_update_case(
        supports, covariance_rank, whitened, mark_reg_covar
    )

    floor = 1.0 if whitened else mark_reg_covar
    covariances = _local_covariances(updated)
    smallest = np.inf
    for k, sample_cov in enumerate(moments.covariances):
        mask = previous.support_mask[k]
        if sample_cov is None:
            assert k == previous.n_components - 1
            np.testing.assert_array_equal(updated.basis[k], previous.basis[k])
            continue
        np.testing.assert_allclose(
            covariances[k][np.ix_(mask, mask)],
            _constrained_covariance(
                sample_cov,
                updated.noise_variance[previous.support_indices[k, mask]],
                covariance_rank,
                floor,
            ),
            err_msg=f"component {k}",
            **FLOAT64_ROUNDING,
        )
        smallest = min(smallest, np.linalg.eigvalsh(sample_cov)[0])
    if covariance_rank is None:
        assert smallest < floor
    if not (whitened or (supports == "full" and covariance_rank is None)):
        # The factors are taken in the fitted noise variance, not the old one.
        assert np.all(updated.noise_variance != previous.noise_variance)


@_MARK_UPDATE_ROUTES
def test_updated_mixture_comes_back_from_its_parameter_vector(
    supports, covariance_rank, whitened, mark_reg_covar
):
    """An updated mixture, on padded local supports or on all channels, comes
    back from its parameter vector with the same weights, means, variances
    and covariances, to float64 rounding."""
    _, _, updated, options = _mark_update_case(
        supports, covariance_rank, whitened, mark_reg_covar
    )

    _assert_mixtures_match(
        _vector_to_mixture(_mixture_to_vector(updated), updated, **options), updated
    )


@pytest.mark.parametrize(
    ("covariance_rank", "whitened"),
    [
        pytest.param(None, True, id="full covariance, measured noise"),
        pytest.param(2, False, id="two factors, noise estimated"),
    ],
)
def test_one_group_initial_mixture_constrains_each_covariance_on_its_support(
    covariance_rank, whitened
):
    """A fitted mark mixture becomes a probe mixture whose components keep,
    on their own channels (two supports padded in different slots), the
    fitted means and the fitted covariance under the route's constraint."""
    from non_local_detector.likelihoods.clusterless_mark_glm import MarkMixture
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _local_covariances,
        _mark_mixture_to_probe_mixture,
    )

    rng = np.random.default_rng(13)
    n_ch, mark_reg_covar = 6, 1.5
    support_indices, support_mask = _supports_of_five_components("local")
    n_comp = len(support_indices)
    draws = rng.normal(size=(n_comp, 3 * n_ch, n_ch)) * np.linspace(0.5, 3.0, n_ch)
    fitted_covs = np.einsum("ksc,ksd->kcd", draws, draws) / (3 * n_ch)
    fitted = MarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        means=rng.normal(4.0, 2.0, (n_comp, n_ch)),
        precisions_cholesky=np.linalg.cholesky(np.linalg.inv(fitted_covs)),
    )

    mixture = _mark_mixture_to_probe_mixture(
        fitted,
        n_channels=n_ch,
        support_indices=support_indices,
        support_mask=support_mask,
        covariance_rank=covariance_rank,
        mark_reg_covar=mark_reg_covar,
        noise_whitener=np.eye(n_ch) if whitened else None,
        log_det_whitener=0.0,
        contact_positions=None,
        # Without spikes the noise variance stays the one the factors were
        # taken in.
        marks_whitened=np.zeros((0, n_ch)),
        spike_weights=np.zeros(0),
    )

    floor = 1.0 if whitened else mark_reg_covar
    covariances = _local_covariances(mixture)
    for k in range(n_comp):
        mask = support_mask[k]
        channels = support_indices[k, mask]
        np.testing.assert_array_equal(mixture.means[k, mask], fitted.means[k, channels])
        np.testing.assert_allclose(
            covariances[k][np.ix_(mask, mask)],
            _constrained_covariance(
                fitted_covs[k][np.ix_(channels, channels)],
                mixture.noise_variance[channels],
                covariance_rank,
                floor,
            ),
            err_msg=f"component {k}",
            **FLOAT64_ROUNDING,
        )
    np.testing.assert_array_equal(mixture.basis[~support_mask], 0.0)


def test_merged_tiles_initial_mixture_factors_padded_supports():
    """On a shank of several tiles whose edge contacts have fewer neighbours
    than the widest support, the merged initial mixture has padded supports:
    its factors are zero on the padding slots and orthonormal on each
    component's own channels, with variances at least the noise's."""
    rec = _make_dense_probe_recording(n_channels=32, n_units=4, duration=12.0, seed=2)
    marks = rec["spike_waveform_features"][0]
    positions = rec["contact_positions"][0]
    radius = 45.0
    assert (
        len(build_probe_tiles(positions, radius=radius, max_local_channels=None)[0]) > 1
    )

    mixture = _initial_probe_mixture(
        marks,
        contact_positions=positions,
        neighborhood_radius=radius,
        max_local_channels=None,
        covariance_rank=3,
        n_mark_components=6,
    )

    n_valid = mixture.support_mask.sum(axis=1)
    assert len(np.unique(n_valid)) > 1
    assert n_valid.min() >= mixture.basis_rank
    np.testing.assert_array_equal(mixture.basis[~mixture.support_mask], 0.0)
    gram = np.einsum("kcr,kcs->krs", mixture.basis, mixture.basis)
    np.testing.assert_allclose(
        gram,
        np.broadcast_to(np.eye(mixture.basis_rank), gram.shape),
        **FLOAT64_ROUNDING,
    )
    assert np.all(mixture.basis_variances >= 1.0)


def test_tiles_of_one_size_share_a_compiled_initial_fit_on_an_accelerator(
    monkeypatch,
):
    """The tiles of a shank split the electrode's mark components by their
    spikes, so their initial fits have different component counts. On an
    accelerator every tile's fit is compiled for the electrode's count, and
    for the shared contact count (the widest tile's), so the tiles share one
    compiled fit, and the merged initial mixture changes only by rounding."""
    from non_local_detector.likelihoods import clusterless_mark_glm

    variational_fit = clusterless_mark_glm._fit_variational_mixture
    calls = capture_variational_fits(monkeypatch)
    rec = _make_dense_probe_recording(n_channels=32, n_units=4, duration=12.0, seed=2)
    marks = rec["spike_waveform_features"][0]

    def initial_mixture(padded_widths=None):
        calls.clear()
        mixture = _initial_probe_mixture(
            marks,
            contact_positions=rec["contact_positions"][0],
            neighborhood_radius=45.0,
            max_local_channels=None,
            covariance_rank=3,
            n_mark_components=6,
            padded_widths=padded_widths,
        )
        # Each fit's marks' width, and the component count fitted and
        # compiled for.
        return mixture, [
            (
                args[0].shape[1],
                int(variational_fit_argument(args, "n_fitted")),
                kwargs["n_components"],
            )
            for args, kwargs, _ in calls
        ]

    # On the CPU each tile's fit is compiled for its own component count.
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    own_count, own_count_fits = initial_mixture()
    tile_sizes = {n_contacts for n_contacts, _, _ in own_count_fits}
    assert all(fitted == compiled for _, fitted, compiled in own_count_fits)
    assert len(set(own_count_fits)) > len(tile_sizes)

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    variational_fit.clear_cache()
    assert len(tile_sizes) > 1
    widest = max(tile_sizes)
    shared_count, shared_count_fits = initial_mixture(
        padded_widths=dict.fromkeys(tile_sizes, widest)
    )
    assert shared_count_fits == [(widest, fitted, 6) for _, fitted, _ in own_count_fits]
    assert variational_fit._cache_size() == 1

    np.testing.assert_array_equal(
        shared_count.support_indices, own_count.support_indices
    )
    np.testing.assert_array_equal(shared_count.support_mask, own_count.support_mask)
    # Measured max|diff| on a CPU: 6e-17 (weights), 7e-15 (means up to 105),
    # 1e-13 (variances up to 10); on an A100 0, 0 and 5e-14. The noise
    # variances and background means are equal.
    for name in (
        "weights",
        "means",
        "basis_variances",
        "noise_variance",
        "background_mean",
    ):
        np.testing.assert_allclose(
            getattr(shared_count, name),
            getattr(own_count, name),
            err_msg=name,
            **FLOAT64_ROUNDING,
        )
    # A factor's direction is arbitrary where the component's variances equal
    # the noise's (on an A100 one component's factors differ), so the factors
    # are compared through the component densities they give at the marks.
    # Measured max relative difference: 2e-15 on a CPU, 1e-15 on an A100.
    np.testing.assert_allclose(
        shared_count.log_component_density(marks),
        own_count.log_component_density(marks),
        **FLOAT64_ROUNDING,
    )


@pytest.mark.parametrize(
    ("channels", "geometry", "fits"),
    [
        ((7, 5), False, {(7, 7), (5, 7)}),
        ((7, 4), False, {(7, 7), (4, 4)}),
        ((7, 7), False, {(7, 7)}),
        # Tiles of 8, 14, 14 and 12 contacts.
        ((24,), True, {(8, 8), (14, 14), (12, 14)}),
    ],
    ids=["one power of two", "two powers of two", "one width", "tiles"],
)
def test_accelerator_initial_fits_are_padded_to_the_widest_of_their_power_of_two(
    accelerator_backend, monkeypatch, channels, geometry, fits
):
    """On an accelerator each initial mark-mixture fit of a probe-mixture fit
    (each shank's, or each tile's with ``contact_positions``) is compiled
    for the widest of the fits whose widths round up to the same power of
    two, so narrower ones share its compiled fit while a fit of another
    power of two keeps its own width, and shanks of one width are not
    padded: the fit's work grows with the square of its width."""
    calls = capture_variational_fits(monkeypatch)
    recordings = [
        _make_dense_probe_recording(
            n_channels=n_channels, n_units=4, duration=12.0, seed=2
        )
        for n_channels in channels
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ParameterWarning)
        fit_clusterless_probe_mixture_encoding_model(
            recordings[0]["position_time"],
            recordings[0]["position"],
            [rec["spike_times"][0] for rec in recordings],
            [rec["spike_waveform_features"][0] for rec in recordings],
            recordings[0]["environment"],
            contact_positions=(
                [rec["contact_positions"][0] for rec in recordings]
                if geometry
                else None
            ),
            noise_covariances=[np.eye(n) * 25.0 for n in channels],
            neighborhood_radius=45.0,
            max_local_channels=None,
            n_mark_components=4,
            n_em_iterations=1,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
    assert {
        (int(variational_fit_argument(args, "n_features")), args[0].shape[1])
        for args, _, _ in calls
    } == fits


def test_initial_fit_widths_are_those_of_the_tiles_fitted():
    """The widths that set the initial fits' padded widths are those of the
    fits that compile one: the tiles with two or more spikes. A tile with no
    spike is not fitted, and ``fit_mark_mixture`` fits one spike without a
    compiled fit."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import _tile_marks

    positions = _make_two_column_probe(24, pitch=20.0)
    tiles, supports = build_probe_tiles(positions, radius=45.0, max_local_channels=None)
    assert [len(support) for support in supports] == [8, 14, 14, 12]
    rng = np.random.default_rng(0)
    # 48 spikes peaking on the first tile's contacts in turn (a quarter of
    # the spikes each, so the contacts' baselines stay at the noise), and
    # one on the last tile's.
    peaks = np.r_[np.tile(tiles[0], 12), tiles[3][0]]
    marks = rng.normal(0.0, 1.0, (len(peaks), 24))
    marks[np.arange(len(peaks)), peaks] += 100.0
    tiled = _tile_marks(
        marks,
        np.ones(len(marks)),
        contact_positions=positions,
        noise_covariance=None,
        neighborhood_radius=45.0,
        max_local_channels=None,
    )
    np.testing.assert_array_equal(np.bincount(tiled.spike_tiles), [48, 0, 0, 1])
    assert tiled.fit_widths() == [8]
    # Without contact positions every channel is one fit, unless of one spike.
    for n_spikes, widths in ((2, [24]), (1, [])):
        tiled = _tile_marks(
            marks[:n_spikes],
            np.ones(n_spikes),
            contact_positions=None,
            noise_covariance=None,
            neighborhood_radius=None,
            max_local_channels=None,
        )
        assert tiled.fit_widths() == widths


def _statistics_batch(
    electrodes,
    mixtures,
    *,
    n_components,
    n_cells,
    n_channels=None,
    n_electrodes=None,
    n_blocks=None,
):
    """A batch of the device-statistics E-step, as ``_EMRun._start_batches`` builds it.

    ``electrodes`` holds, per electrode, ``(marks, cells_left, cells_right,
    left_share, right_share, log_background)``, each tracking sample its own
    position cell (of ``n_cells``). The mixtures are padded to
    ``n_components`` components and ``n_channels`` channels (by default the
    widest mixture's), the batch to ``n_electrodes`` electrodes (by default
    its own) and ``n_blocks`` filled blocks (by default its own). Returns the
    spikes, count layout, padded mixtures and log rates, and the electrodes'
    layout.
    """
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    n_channels = n_channels or max(mixture.n_channels for mixture in mixtures)
    own_layout = cpm._batch_layout([len(values[0]) for values in electrodes])
    layout, spikes, count_layout = cpm._device_statistics_batch(
        electrodes,
        [
            cpm._ElectrodeEvents(*values[1:5], total_weight=np.zeros(0))
            for values in electrodes
        ],
        np.arange(n_cells),
        n_cells,
        cpm._BatchShape(
            n_electrodes or len(electrodes),
            n_blocks or sum(own_layout.n_blocks),
            own_layout.block,
            n_channels,
            n_components,
        ),
        cpm._median_marks([values[0] for values in electrodes]),
    )
    own = [m.n_components for m in mixtures]
    rates = np.random.default_rng(0).uniform(0.5, 30.0, (n_cells, sum(own)))
    with _float64_context():
        parameters, log_rates = cpm._padded_batch_inputs(
            cpm._batch_parameters(mixtures, n_components, n_channels),
            jnp.asarray(rates, jnp.float32),
            cpm._batch_columns(np.cumsum([0, *own[:-1]]), own, n_components),
            n_electrodes=spikes.pivot.shape[0],
        )
    return spikes, count_layout, parameters, log_rates, layout


def _batch_statistics(
    spikes, count_layout, parameters, log_rates, mixtures, *, full_rank=False
):
    """``_batch_e_step_statistics`` of a ``_statistics_batch``, on the host."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_e_step_statistics,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    with _float64_context():
        return jax.device_get(
            _batch_e_step_statistics(
                spikes,
                parameters,
                log_rates,
                count_layout,
                all_full_support=all(m.all_full_support for m in mixtures),
                full_rank=full_rank,
            )
        )


def _sums_from_responsibilities(
    patch, electrodes, mixtures, *, n_components, block, n_cells=7, n_channels=None
):
    """The batched E-step's float64 sums of given responsibilities.

    ``electrodes`` holds, per electrode, ``(marks, cells_left, cells_right,
    left_share, right_share, resp_left, resp_right)``, the responsibilities
    float32 of shape (n_spikes, n_mixture_components). The spikes fill
    E-step blocks of ``block`` rows (``patch`` sets ``_E_STEP_BLOCK``),
    which each return the given responsibilities in place of their scored
    ones. Returns per electrode its counts, mass, first sums and scatter, and
    its pivot (``_SpikeBatch.pivot``).
    """
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    patch(cpm, "_E_STEP_BLOCK", block)
    spikes, count_layout, parameters, log_rates, layout = _statistics_batch(
        [(*values[:5], np.zeros(len(values[0]))) for values in electrodes],
        mixtures,
        n_components=n_components,
        n_cells=n_cells,
        n_channels=n_channels,
    )
    total, block = spikes.marks.shape[:2]
    sides = [
        jnp.asarray(
            cpm.rows_in_blocks(
                [
                    np.pad(values[side], ((0, 0), (0, n_components - m.n_components)))
                    for values, m in zip(electrodes, mixtures, strict=True)
                ],
                layout.first_block,
                block,
                total,
                shape=(n_components,),
            ).reshape(total, block, n_components),
            jnp.float32,
        )
        for side in (5, 6)
    ]

    def given(spikes, terms, index, electrode, **kwargs):
        return (
            sides[0][index],
            sides[1][index],
            jnp.zeros((), jnp.float32),
            jnp.zeros((), jnp.int32),
        )

    patch(cpm, "_score_block", given)
    _, _, counts, mass, first, scatter = _batch_statistics(
        spikes, count_layout, parameters, log_rates, mixtures
    )
    return [
        (counts[e], mass[e], first[e], scatter[e], np.asarray(spikes.pivot[e]))
        for e in range(len(electrodes))
    ]


def _support_sums_from_responsibilities(
    patch,
    marks,
    left_share,
    right_share,
    resp_left,
    resp_right,
    mixture,
    *,
    n_components,
    block,
    n_channels=None,
):
    """One electrode's mass, first sums and scatter (``_sums_from_responsibilities``).

    The mixture is padded to ``n_channels`` channels, by default the marks'.
    """
    cells = np.zeros(len(marks), dtype=np.int64)
    ((_, mass, first, scatter, _),) = _sums_from_responsibilities(
        patch,
        [(marks, cells, cells, left_share, right_share, resp_left, resp_right)],
        [mixture],
        n_components=n_components,
        block=block,
        n_channels=n_channels or marks.shape[1],
    )
    return mass, first, scatter


def _scatter_rounding_bound(squared_offset, about_mean, mass):
    """64 times the documented rounding scale of a scatter moved to its new mean.

    ``eps (1 + |m - c|^2 / sigma^2)`` of each component's scatter trace
    ``about_mean`` about its mean ``m``, with ``squared_offset`` its
    ``|m - c|^2`` from the centre and ``sigma^2`` the trace over the mass.
    """
    eps = np.finfo(np.float64).eps
    return 64 * eps * (1.0 + squared_offset / (about_mean / mass)) * about_mean


def _scatter_test_mixture(support_indices, support_mask, means=None):
    """A Gaussian mixture on the given supports, with ``means`` (zero by default).

    Only its supports and means (the two-pass centres) matter.
    """
    n_comp, c_loc = support_indices.shape
    n_ch = int(support_indices.max()) + 1
    return ProbeMarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        means=np.zeros((n_comp, c_loc)) if means is None else means,
        basis=np.tile(np.eye(c_loc), (n_comp, 1, 1)) * support_mask[:, :, None],
        basis_variances=np.ones((n_comp, c_loc)),
        support_indices=support_indices.astype(np.int32),
        support_mask=support_mask,
        noise_variance=np.ones(n_ch),
        background_mean=np.zeros(n_ch),
        noise_whitener=np.eye(n_ch),
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=support_indices[:, 0].astype(np.int32),
    )


def _two_pass_reference(marks, gamma, mixture, width, centres):
    """NumPy float64 sums of the batched E-step, scatter by two passes.

    Each component's weighted scatter on its support about its own weighted
    mean, ``sum_i gamma_ik (y_iS - mu_kS)(y_iS - mu_kS)^T``, with ``width``
    support slots (zero past the mixture's own and on its padding slots).
    Also returns each component's weighted second moment on its support
    about its centre (``centres``, shape (n_components, c_loc): the
    fixed-centre form's error scale) and about its own mean (the two-pass
    form's), shape (n_components,).
    """
    mass = gamma.sum(axis=0)
    first = gamma.T @ marks
    n_comp = mixture.n_components
    scatter = np.zeros((n_comp, width, width))
    about_centre = np.zeros(n_comp)
    about_mean = np.zeros(n_comp)
    for k in range(n_comp):
        mask = mixture.support_mask[k]
        channels = mixture.support_indices[k]
        deviation = (marks[:, channels] - first[k, channels] / mass[k]) * mask
        c_loc = len(channels)
        scatter[k, :c_loc, :c_loc] = (gamma[:, k : k + 1] * deviation).T @ deviation
        about_mean[k] = gamma[:, k] @ np.sum(deviation**2, axis=1)
        about_centre[k] = gamma[:, k] @ np.sum(
            ((marks[:, channels] - centres[k]) * mask) ** 2, axis=1
        )
    return first, scatter, about_centre, about_mean


def _scatter_inputs(rng, n_spikes, centers, spread, n_comp, n_cells=7):
    """Marks around ``centers``, position cells and float32 responsibilities.

    ``n_comp`` components share the spikes with a background; a seventh of
    the spikes have a zero right share and a ninth both shares zero. Returns
    ``(marks, cells_left, cells_right, left_share, right_share, resp_left,
    resp_right)`` and the share-weighted float64 responsibilities.
    """
    labels = rng.integers(len(centers), size=n_spikes)
    marks = centers[labels] + spread * rng.normal(size=(n_spikes, centers.shape[1]))
    cells_left = rng.integers(n_cells, size=n_spikes)
    cells_right = np.minimum(cells_left + 1, n_cells - 1)
    resp_left, resp_right = (
        (rng.dirichlet(np.ones(n_comp + 1), size=n_spikes)[:, :n_comp]).astype(
            np.float32
        )
        for _ in range(2)
    )
    left_share = rng.uniform(0.0, 1.0, n_spikes)
    right_share = rng.uniform(0.0, 1.0, n_spikes)
    right_share[::7] = 0.0
    left_share[::9] = 0.0
    right_share[::9] = 0.0
    gamma = left_share[:, None] * resp_left.astype(np.float64) + right_share[
        :, None
    ] * resp_right.astype(np.float64)
    return (
        marks,
        cells_left,
        cells_right,
        left_share,
        right_share,
        resp_left,
        resp_right,
    ), gamma


def _cell_counts_reference(values, n_cells):
    """float64 share-weighted responsibilities summed per position cell."""
    _, cells_left, cells_right, left_share, right_share, resp_left, resp_right = values
    counts = np.zeros((n_cells, resp_left.shape[1]))
    np.add.at(counts, cells_left, left_share[:, None] * resp_left.astype(np.float64))
    np.add.at(counts, cells_right, right_share[:, None] * resp_right.astype(np.float64))
    return counts


def _test_supports(rng, supports, n_ch, n_comp):
    """Every channel, permuted, or local supports of 3 slots, the third a
    padding slot for the first component."""
    if supports == "full":
        permuted = [rng.permutation(n_ch) for _ in range(n_comp)]
        return np.array(permuted), np.ones((n_comp, n_ch), dtype=bool)
    support_indices = np.stack(
        [np.sort(rng.choice(n_ch, 3, replace=False)) for _ in range(n_comp)]
    )
    support_mask = np.ones((n_comp, 3), dtype=bool)
    support_mask[0, 2] = False
    return support_indices, support_mask


# A float64 scatter's rounding scales with the second moment its form sums
# (about the pivot in one pass, about the mean in two), not with its entries.
SCATTER_ATOL_OF_SECOND_MOMENT = 1e-12


@pytest.mark.parametrize(
    ("supports", "n_spikes", "block", "n_channels"),
    [
        pytest.param("full", (700,), 128, None, id="full support, ragged blocks"),
        pytest.param(
            "full", (700,), 128, 8, id="full support, permuted, padded channels"
        ),
        pytest.param("local", (700,), 128, None, id="local supports, ragged blocks"),
        pytest.param("local", (13,), 4, None, id="local supports, blocks of 4 spikes"),
        pytest.param(
            "full", (300, 700, 1100), 32, None, id="full support, three electrodes"
        ),
        pytest.param(
            "local", (300, 700, 1100), 32, None, id="local supports, three electrodes"
        ),
    ],
)
def test_batched_e_step_sums_match_a_two_pass_reference_per_electrode(
    supports, n_spikes, block, n_channels, patch_and_retrace
):
    """``_batch_e_step_statistics``'s float64 sums of each electrode of a
    batch are a NumPy computation's of the same share-weighted float32
    responsibilities: the position-cell counts and masses, the first
    moments, and the scatter by two passes about each component's own mean.
    The batch takes full-support components' channel-pair products about their
    electrode's median mark (in their own support order, also padded to more
    channels), and components on local supports (one with a padding slot) about
    their current means, here their new means moved by 0.5 on every channel, as EM's
    last step would; then each moves its scatter to the new means. Each electrode's
    marks lie 1e4 from the last's, so a centre of another electrode's would round
    far more. The spikes fill blocks raggedly (each electrode's last one partly,
    then empty blocks: 67 filled of 80 for three electrodes in chunks of 16), some
    have zero shares, and the padding components get no mass. The counts, masses and
    first moments agree to float64 rounding; each component's scatter entries to
    1e-12 of its weighted second moment on its support about its centre, the scale
    of the rounding of moving it."""
    rng = np.random.default_rng(5)
    n_ch, n_comp = 6, 4
    n_cells = 7
    electrodes, mixtures, references = [], [], []
    for e, n in enumerate(n_spikes):
        support_indices, support_mask = _test_supports(rng, supports, n_ch, n_comp)
        # Each electrode's marks 1e4 from the last's: a centre of another
        # electrode's would cost about 1e7 times its scatter's epsilon.
        centers = rng.normal(300.0 + 1e4 * e, 20.0, (n_comp, n_ch))
        values, gamma = _scatter_inputs(rng, n, centers, 3.0, n_comp, n_cells)
        new_means = (gamma.T @ values[0]) / gamma.sum(axis=0)[:, None]
        means = np.take_along_axis(new_means, support_indices, axis=1) + 0.5
        mixture = _scatter_test_mixture(
            support_indices, support_mask, means * support_mask
        )
        assert mixture.all_full_support == (supports == "full")
        electrodes.append(values)
        mixtures.append(mixture)
        references.append(gamma)

    sums = _sums_from_responsibilities(
        patch_and_retrace,
        electrodes,
        mixtures,
        n_components=6,
        block=block,
        n_cells=n_cells,
        n_channels=n_channels,
    )

    if len(n_spikes) == 3:
        assert sum(-(-n // block) for n in n_spikes) == 67
    for values, mixture, gamma, (counts, mass, first, scatter, pivot) in zip(
        electrodes, mixtures, references, sums, strict=True
    ):
        width = scatter.shape[1]
        support = mixture.support_indices
        centres = pivot[support] if supports == "full" else mixture.means
        first_ref, scatter_ref, about_centre, about_mean = _two_pass_reference(
            values[0], gamma, mixture, width, centres
        )
        scale = about_centre if supports == "full" else about_mean
        np.testing.assert_allclose(
            counts[:, :n_comp],
            _cell_counts_reference(values, n_cells),
            **FLOAT64_ROUNDING,
        )
        np.testing.assert_array_equal(counts[:, n_comp:], 0.0)
        np.testing.assert_allclose(mass[:n_comp], gamma.sum(axis=0), **FLOAT64_ROUNDING)
        np.testing.assert_array_equal(mass[n_comp:], 0.0)
        np.testing.assert_allclose(
            first[:n_comp, :n_ch], first_ref, **TWO_PASS_MOMENT_FLOAT64
        )
        np.testing.assert_array_equal(first[n_comp:], 0.0)
        np.testing.assert_array_equal(first[:, n_ch:], 0.0)
        assert_within(
            scatter[:n_comp],
            scatter_ref,
            rtol=0,
            atol=SCATTER_ATOL_OF_SECOND_MOMENT * scale[:, None, None],
        )
        np.testing.assert_array_equal(scatter[n_comp:], 0.0)
        # Padding slots, the local one and those past the mixture's channels.
        np.testing.assert_array_equal(
            scatter[:n_comp][
                ~np.pad(
                    mixture.support_mask,
                    ((0, 0), (0, width - mixture.support_mask.shape[1])),
                )
            ],
            0.0,
        )


def _batch_electrodes(rng, n_spikes, n_cells, supports="full", n_channels=6):
    """Electrodes of ``n_spikes`` spikes and their mixtures for ``_statistics_batch``.

    ``n_channels`` channels and three components, on every channel or on
    local supports, with their means at the clusters' centres.
    """
    n_ch, n_comp = n_channels, 3
    electrodes, mixtures = [], []
    for n in n_spikes:
        support_indices, support_mask = _test_supports(rng, supports, n_ch, n_comp)
        centers = rng.normal(0.0, 4.0, (n_comp, n_ch))
        values, _ = _scatter_inputs(rng, n, centers, 1.0, n_comp, n_cells)
        means = np.take_along_axis(centers, support_indices, axis=1) * support_mask
        mixtures.append(_scatter_test_mixture(support_indices, support_mask, means))
        electrodes.append((*values[:5], rng.normal(-12.0, 2.0, n)))
    return electrodes, mixtures


@pytest.fixture
def chunks(patch_and_retrace):
    """Blocks per loop iteration of each batched E-step the test traces."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    chunk_loop = cpm._filled_chunk_loop
    taken = []

    def recorded(compute, add, n_blocks, n_filled, accumulated, chunk):
        taken.append(chunk)
        return chunk_loop(compute, add, n_blocks, n_filled, accumulated, chunk)

    patch_and_retrace(cpm, "_filled_chunk_loop", recorded)
    return taken


@pytest.mark.parametrize(
    ("supports", "n_channels"),
    [
        pytest.param("full", 6, id="full support, products on the supports"),
        pytest.param("full", 4, id="full support, channel pairs"),
        pytest.param("local", 6, id="local supports"),
    ],
)
def test_batched_e_step_padding_electrodes_and_blocks_change_nothing(
    supports, n_channels, patch_and_retrace
):
    """A batch's statistics and log likelihoods do not depend on its padding:
    padded to two more electrodes (without spikes, scored by nobody) and
    twice the blocks (empty, skipped), every electrode's are the unpadded
    batch's bitwise, scored by its own mixture. Blocks of 128 rows give the
    unpadded batch 18 blocks, so both batches score chunks of 16 blocks (a
    GPU rounds a chunk of fewer differently). Full-support electrodes of 4
    channels take the channel-pair products; of 6, the products on the
    supports. The count scatter is told its rows are distinct, and each
    block's are, padding rows included."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    patch_and_retrace(cpm, "_E_STEP_BLOCK", 128)
    n_cells = 7
    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(9),
        (300, 700, 1100),
        n_cells,
        supports=supports,
        n_channels=n_channels,
    )
    assert cpm._one_pass_scatter_fits(n_channels, 4) == (n_channels == 4)

    def statistics(**padding):
        spikes, count_layout, parameters, log_rates, layout = _statistics_batch(
            electrodes, mixtures, n_components=4, n_cells=n_cells, **padding
        )
        output = _batch_statistics(
            spikes, count_layout, parameters, log_rates, mixtures
        )
        for rows in np.asarray(count_layout.run_cell):
            assert np.unique(rows).size == rows.size
        return spikes, layout, output

    spikes, layout, own = statistics()
    padded_spikes, _, padded = statistics(n_electrodes=5, n_blocks=64)
    assert layout.n_blocks == (3, 6, 9)
    assert spikes.marks.shape[0] == 32
    assert padded_spikes.marks.shape[0] == 64
    assert int(spikes.n_filled) == int(padded_spikes.n_filled) == sum(layout.n_blocks)
    assert padded_spikes.pivot.shape[0] == 5
    assert own[1] == padded[1] == 0
    np.testing.assert_allclose(padded[0][:32], own[0], **EXACT)
    np.testing.assert_array_equal(padded[0][32:], 0.0)
    for got, expected in zip(padded[2:], own[2:], strict=True):
        np.testing.assert_allclose(got[:3], expected, **EXACT)
    # Padding electrodes get nothing.
    for got in padded[3:]:
        np.testing.assert_array_equal(got[3:], 0.0)


def _full_rank_mixture(rng, n_channels, n_components, noise_variance):
    """Components of full rank on every channel, their supports in any order."""
    return ProbeMarkMixture(
        weights=np.full(n_components, 1.0 / n_components),
        means=rng.normal(0.0, 40.0, (n_components, n_channels)),
        basis=np.linalg.qr(rng.normal(size=(n_components, n_channels, n_channels)))[0],
        basis_variances=10.0 ** rng.uniform(0.0, 3.0, (n_components, n_channels)),
        support_indices=np.stack(
            [rng.permutation(n_channels) for _ in range(n_components)]
        ).astype(np.int32),
        support_mask=np.ones((n_components, n_channels), dtype=bool),
        noise_variance=noise_variance,
        background_mean=np.zeros(n_channels),
        noise_whitener=np.eye(n_channels),
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(n_components, dtype=np.int32),
    )


def test_channel_pair_densities_are_the_gaussian_densities():
    """``_pair_density`` gives each component's log density from a mark's
    deviations from a pivot and their channel-pair products: SciPy's, for
    supports in any channel order, a noise variance that differs by channel,
    an electrode with padding channels and components, and a pivot far from
    the means."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(2)
    sizes = [(5, 4), (3, 2)]  # channels and components of each electrode
    mixtures = [
        _full_rank_mixture(rng, n_ch, n_comp, rng.uniform(0.5, 2.0, n_ch))
        for n_ch, n_comp in sizes
    ]
    pivot = rng.normal(0.0, 100.0, (2, 5))
    pivot[1, 3:] = 0.0  # padding channels
    row, column = np.triu_indices(5)
    with _float64_context():
        weights, constant = jax.device_get(
            cpm._pair_density(
                cpm._batch_parameters(mixtures, 4, 5), jnp.asarray(pivot), row, column
            )
        )
    for e, (mixture, (n_ch, n_comp)) in enumerate(zip(mixtures, sizes, strict=True)):
        marks = np.zeros((50, 5))
        marks[:, :n_ch] = rng.normal(0.0, 60.0, (50, n_ch))
        centered = marks - pivot[e]
        products = np.concatenate(
            [centered, centered[:, row] * centered[:, column]], axis=1
        )
        log_density = products @ weights[e] + constant[e]
        for k in range(n_comp):
            order = mixture.support_indices[k]
            root = np.sqrt(mixture.noise_variance[order])[:, None] * mixture.basis[k]
            expected = multivariate_normal(
                mixture.means[k], (root * mixture.basis_variances[k]) @ root.T
            ).logpdf(marks[:, order])
            np.testing.assert_allclose(
                log_density[:, k], expected, **MIXTURE_MATCH_TOLERANCE
            )


def test_full_rank_components_scored_by_channel_pairs_give_the_same_e_step(
    patch_and_retrace,
):
    """The batched E-step scores full-rank components on every channel by the
    channel-pair products it takes for their scatter, and projects no spike on
    their bases. Its log likelihoods and sums are those of the Woodbury
    densities to 8 float32 roundings of each array's largest value: off its
    diagonal, a scatter cancels to entries far smaller than that."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    forms = []

    def record(name):
        form = getattr(cpm, name)

        def recorded(*args, **kwargs):
            forms.append(name)
            return form(*args, **kwargs)

        patch_and_retrace(cpm, name, recorded)

    record("_pair_density")
    record("_full_rank_projection")
    rng = np.random.default_rng(9)
    n_cells, sizes = 7, [(4, 5), (3, 4)]
    electrodes, mixtures = [], []
    for n_ch, n_comp in sizes:
        mixture = _full_rank_mixture(rng, n_ch, n_comp, np.ones(n_ch))
        centers = np.empty((n_comp, n_ch))
        np.put_along_axis(centers, mixture.support_indices, mixture.means, axis=1)
        values, _ = _scatter_inputs(rng, 600, centers, 10.0, n_comp, n_cells)
        electrodes.append((*values[:5], rng.normal(-25.0, 2.0, 600)))
        mixtures.append(mixture)
    batch = _statistics_batch(electrodes, mixtures, n_components=6, n_cells=n_cells)[:4]
    pairs, woodbury = (
        _batch_statistics(*batch, mixtures, full_rank=full_rank)
        for full_rank in (True, False)
    )
    assert set(forms) == {"_pair_density"}
    assert pairs[1] == woodbury[1] == 0
    for got, expected in zip(pairs, woodbury, strict=True):
        largest = np.abs(expected).max()
        np.testing.assert_allclose(
            got, expected, rtol=0, atol=8 * float(np.finfo(np.float32).eps) * largest
        )


def test_validation_blocks_scored_together_give_each_blocks_log_likelihood(chunks):
    """A GPU's validation E-step scores up to 16 blocks at once, a CPU's one: the
    log likelihoods agree to float32 rounding, and the empty blocks that pad
    the batch have none."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    n_cells = 7
    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(9), (300, 700, 1100), n_cells
    )
    spikes, layout = cpm._spike_batch(electrodes, 6, block=128)
    *_, parameters, log_rates, _ = _statistics_batch(
        electrodes, mixtures, n_components=4, n_cells=n_cells
    )
    with _float64_context():
        outputs = [
            jax.device_get(
                cpm._e_step_batch(
                    spikes,
                    parameters,
                    log_rates,
                    all_full_support=True,
                    full_rank=False,
                    tail_df=None,
                    most_blocks=most_blocks,
                )
            )
            for most_blocks in (16, 1)
        ]
    assert chunks == [16, 1]
    (together, unscorable), (apart, _) = outputs
    assert together.shape == (32,)
    assert sum(layout.n_blocks) == 18
    assert not unscorable.any()
    np.testing.assert_array_equal(together[18:], 0.0)
    assert np.all(together[:18] != 0.0)
    np.testing.assert_allclose(together, apart, **FLOAT32_RELATIVE)


def test_validation_e_step_scores_as_many_blocks_as_fit_its_budget(
    chunks, patch_and_retrace
):
    """The validation E-step's chunk is the largest whose estimated workspace fits
    ``_E_STEP_CHUNK_ELEMENTS`` float64 elements: 16 blocks at exactly their
    workspace, 8 one element under it, and one block when not even that fits. A
    block's workspace is its float32 projections, here on the bases of 4
    components by the Woodbury densities (6 slots and 3 columns each), and its
    marks of 6 channels."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(9), (300, 700, 1100), 7
    )
    spikes, _ = cpm._spike_batch(electrodes, 6, block=128)
    *_, parameters, log_rates, _ = _statistics_batch(
        electrodes, mixtures, n_components=4, n_cells=7
    )
    width = sum(parameters.basis.shape[2:])
    one_block = 128 * (4 * width + 2 * 6) // 2
    for budget in (16 * one_block, 16 * one_block - 1, 1):
        patch_and_retrace(cpm, "_E_STEP_CHUNK_ELEMENTS", budget)
        with _float64_context():
            cpm._e_step_batch(
                spikes,
                parameters,
                log_rates,
                all_full_support=True,
                full_rank=False,
                tail_df=None,
                most_blocks=16,
            )
    assert chunks == [16, 8, 1]


@pytest.mark.parametrize(
    ("accelerator", "same_form", "tail_df", "expected"),
    [
        pytest.param(True, True, None, (True, 16), id="accelerator"),
        pytest.param(True, False, None, (False, 16), id="accelerator, mixed forms"),
        pytest.param(True, True, 5.0, (False, 1), id="accelerator, heavy tails"),
        pytest.param(False, True, None, (True, 1), id="CPU"),
        pytest.param(False, False, None, (False, 1), id="CPU, mixed forms"),
    ],
)
def test_validation_e_step_takes_the_batchs_form_and_the_devices_chunk(
    accelerator, same_form, tail_df, expected, monkeypatch
):
    """The validation E-step scores a batch by the full-rank densities only where
    every electrode can be (with ``mixed forms``, ``_full_rank_scoring`` is
    patched to refuse the second), and up to 16 blocks at once only on an
    accelerator, without heavy tails."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: accelerator)
    if not same_form:
        monkeypatch.setattr(
            cpm._EMRun,
            "_full_rank_scoring",
            lambda self, orthonormal: [(True, False) for _ in self.batches],
        )
    calls = set()
    e_step = cpm._e_step_batch

    def recorded(*args, **kwargs):
        calls.add((kwargs["full_rank"], kwargs["most_blocks"]))
        return e_step(*args, **kwargs)

    monkeypatch.setattr(cpm, "_e_step_batch", recorded)
    _fit_full_support_electrodes(
        (4, 4),
        measured_noise=True,
        covariance_rank=None,
        em_validation_blocks=2,
        n_em_iterations=1,
        tail_df=tail_df,
    )
    assert calls == {expected}


def test_single_spike_electrode_starts_from_the_noise_covariance():
    """An electrode of one spike starts from one component about it, whose
    covariance is ``mark_reg_covar`` on each channel, in the full-rank form (an
    orthonormal basis of every channel) and with fewer factors."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _local_covariances,
    )

    for covariance_rank in (None, 1):
        mixture = _fit_full_support_electrodes(
            (4, 4),
            measured_noise=False,
            covariance_rank=covariance_rank,
            spike_counts=(None, 1),
            n_em_iterations=0,
            mark_reg_covar=9.0,
        )["mark_mixtures"][1]
        np.testing.assert_allclose(
            _local_covariances(mixture), 9.0 * np.eye(4)[None], **FLOAT64_ROUNDING
        )


def test_single_spike_electrode_keeps_its_batch_in_the_full_rank_form(
    monkeypatch, em_runs
):
    """An electrode of one training spike starts as a full-rank mixture, like the
    others, so that every E-step of its batch takes the full-rank densities: a
    start in the other form would be compiled for its first E-step alone."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    forms = []
    e_step = cpm._batch_e_step_statistics

    def recorded(*args, **kwargs):
        forms.append(kwargs["full_rank"])
        return e_step(*args, **kwargs)

    monkeypatch.setattr(cpm, "_batch_e_step_statistics", recorded)
    _fit_full_support_electrodes(
        (4, 4), measured_noise=True, covariance_rank=None, spike_counts=(None, 1)
    )
    assert [len(batch.fit_indices) for batch in em_runs[-1].batches] == [2]
    assert forms
    assert all(forms)


@pytest.mark.parametrize("rate", [np.inf, np.nan])
def test_batched_e_step_rows_of_no_share_add_nothing_whatever_their_rate(rate):
    """A row whose signal is not finite gets no responsibility, so a row of an E-step
    block with no share adds nothing to the sums even where a rate at its cell is
    infinite or NaN: here no spike visits position cell 0, which the padding rows
    index, and a non-finite rate of the first component there leaves every
    electrode's log likelihood, counts, masses and sums as they are with a finite
    one."""
    n_cells = 9
    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(3), (300, 700), n_cells, n_channels=4
    )
    # No spike at position cell 0.
    electrodes = [
        (values[0], *(np.maximum(cells, 1) for cells in values[1:3]), *values[3:])
        for values in electrodes
    ]
    spikes, count_layout, parameters, log_rates, _ = _statistics_batch(
        electrodes, mixtures, n_components=4, n_cells=n_cells
    )
    finite = _batch_statistics(spikes, count_layout, parameters, log_rates, mixtures)
    log_rates = log_rates.at[0, 0, 0].set(np.log(rate))
    output = _batch_statistics(spikes, count_layout, parameters, log_rates, mixtures)
    for got, expected in zip(output, finite, strict=True):
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("rate", [np.inf, np.nan])
def test_batched_e_step_ignores_the_rates_of_padding_components(rate):
    """An electrode with fewer components than its batch is padded with
    components that take the batch's first rate map. A rate there that is not
    finite, at cells the electrode's spikes visit, leaves every electrode's
    log likelihood, counts, masses and sums as they are, in the training and
    the validation E-step."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import _e_step_batch
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    n_cells = 9
    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(3), (300, 700), n_cells, n_channels=4
    )
    spikes, count_layout, parameters, log_rates, _ = _statistics_batch(
        electrodes, mixtures, n_components=8, n_cells=n_cells
    )

    def outputs(log_rates):
        with _float64_context():
            validation = _e_step_batch(
                spikes,
                parameters,
                log_rates,
                all_full_support=all(m.all_full_support for m in mixtures),
                full_rank=False,
                tail_df=None,
                most_blocks=16,
            )
        return (
            *_batch_statistics(spikes, count_layout, parameters, log_rates, mixtures),
            *jax.device_get(validation),
        )

    is_component = np.asarray(parameters.is_component)
    assert not is_component.all(axis=1).any()
    expected = outputs(log_rates)
    assert np.all(expected[3][is_component] > 0.0)
    contaminated = jnp.where(is_component[:, None, :], log_rates, np.float32(rate))
    for got, value in zip(outputs(contaminated), expected, strict=True):
        np.testing.assert_array_equal(got, value)


@pytest.mark.parametrize(
    ("n_blocks", "n_channels", "n_components", "local_width", "full", "chunk"),
    [
        pytest.param(16, 32, 64, 16, False, 8, id="32 channels, 16-channel supports"),
        pytest.param(16, 384, 64, 16, False, 8, id="384 channels, 16-channel supports"),
        pytest.param(16, 384, 64, 8, False, 16, id="384 channels, 8-channel supports"),
        pytest.param(16, 384, 16, 4, False, 16, id="384 channels, 16 components"),
        pytest.param(16, 32, 64, 32, True, 16, id="32-channel shanks (RS58, gio053)"),
        pytest.param(16, 32, 128, 32, True, 16, id="32 channels, 128 components"),
        pytest.param(16, 8, 64, 8, True, 16, id="8 channels (hc3)"),
        pytest.param(1, 384, 64, 384, True, 1, id="384 channels, full support"),
    ],
)
def test_batched_e_step_compiled_workspace_is_within_its_budget(
    n_blocks,
    n_channels,
    n_components,
    local_width,
    full,
    chunk,
    chunks,
    patch_and_retrace,
):
    """The batched E-step's chunk for a batch of 4,096-spike blocks of these
    shapes is the largest whose estimated workspace fits
    ``_E_STEP_CHUNK_ELEMENTS`` float64 elements (checked on every host, from
    the lowered call), and with a budget under one block's workspace it is
    one block. On an accelerator, where the E-step computes the
    M-step's sums, the compiled call's temporary memory is within the budget
    where a chunk is more than one block. One block's workspace is its own,
    which the budget does not bound: a chunk is at least one block. (XLA:CPU,
    which runs this call only in tests, compiles some of these chunks to
    more than the budget, so the memory is not checked there.)"""
    from jax import ShapeDtypeStruct as Shape

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    block, n_cells = 4096, 20
    f4, f8, i4 = jnp.float32, jnp.float64, jnp.int32
    rows, components = (n_blocks, block), (1, n_components)
    spikes = cpm._SpikeBatch(
        marks=Shape((*rows, n_channels), f8),
        cells_left=Shape(rows, i4),
        cells_right=Shape(rows, i4),
        left_share=Shape(rows, f4),
        right_share=Shape(rows, f4),
        log_background=Shape(rows, f4),
        block_electrode=Shape((n_blocks,), i4),
        pivot=Shape((1, n_channels), f4),
        n_filled=Shape((), i4),
    )
    parameters = cpm._BatchParameters(
        means=Shape((*components, local_width), f8),
        basis=Shape((*components, local_width, local_width), f8),
        basis_variances=Shape((*components, local_width), f8),
        support_indices=Shape((*components, local_width), i4),
        support_mask=Shape((*components, local_width), jnp.bool_),
        noise_variance=Shape((1, n_channels), f8),
        background_mean=Shape((1, n_channels), f8),
        log_det_whitener=Shape((1,), f8),
        is_component=Shape(components, jnp.bool_),
        is_channel=Shape((1, n_channels), jnp.bool_),
    )
    layout = cpm._CountLayout(
        order=Shape((n_blocks, 2 * block), i4),
        weight=Shape((n_blocks, 2 * block), f8),
        run_start=Shape((n_blocks, 2 * block), jnp.bool_),
        run_cell=Shape((n_blocks, 2 * block), i4),
        share_left=Shape(rows, f8),
        share_right=Shape(rows, f8),
    )

    def lowered():
        with _float64_context():
            return cpm._batch_e_step_statistics.lower(
                spikes,
                parameters,
                Shape((1, n_cells, n_components), f4),
                layout,
                all_full_support=full,
                full_rank=full,
            )

    call = lowered()
    if chunk > 1 and any(device.platform != "cpu" for device in jax.devices()):
        workspace = call.compile().memory_analysis().temp_size_in_bytes
        assert workspace <= 8 * cpm._E_STEP_CHUNK_ELEMENTS
    patch_and_retrace(cpm, "_E_STEP_CHUNK_ELEMENTS", 1)
    lowered()
    assert chunks == [chunk, 1]


@pytest.mark.parametrize("block", [8, 16, 32, 64, 128])
def test_wide_full_support_scatter_takes_the_support_products(block, patch_and_retrace):
    """The channel-pair scatter holds every spike's channel-pair products,
    so full-support electrodes with many channels next to their components
    take the products on each component's support, which hold every
    component's deviations instead: RS58's shanks (32 channels, 64
    components) the channel pairs, 384 channels with 64 components or 512
    with 8 the supports. A full-support electrode of 6 channels and 2
    components takes the supports' products, about its components' current
    means, split over as many parts of a block's spikes (1, 2, 4, 8 and 8
    for blocks of 8 to 128) as the parts' products fit in its deviations;
    its mark sums and scatter are the two-pass reference's and the channel
    pairs', about its median mark, to float64 rounding."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    assert cpm._one_pass_scatter_fits(32, 64)
    assert not cpm._one_pass_scatter_fits(384, 64)
    assert not cpm._one_pass_scatter_fits(512, 8)

    rng = np.random.default_rng(6)
    n_ch, n_comp = 6, 2
    support_indices = np.array([rng.permutation(n_ch) for _ in range(n_comp)])
    centers = rng.normal(300.0, 20.0, (n_comp, n_ch))
    values, gamma = _scatter_inputs(rng, 300, centers, 3.0, n_comp)
    new_means = (gamma.T @ values[0]) / gamma.sum(axis=0)[:, None]
    mixture = _scatter_test_mixture(
        support_indices,
        np.ones((n_comp, n_ch), dtype=bool),
        np.take_along_axis(new_means, support_indices, axis=1) + 0.5,
    )
    assert mixture.all_full_support

    def scatter_sums():
        ((_, _, first, scatter, _),) = _sums_from_responsibilities(
            patch_and_retrace, [values], [mixture], n_components=n_comp, block=block
        )
        return first, scatter

    fits = cpm._one_pass_scatter_fits
    one_pass_taken = []

    def recording_fits(*shape):
        one_pass_taken.append(fits(*shape))
        return one_pass_taken[-1]

    patch_and_retrace(cpm, "_one_pass_scatter_fits", recording_fits)
    first, on_supports = scatter_sums()
    assert one_pass_taken == [False]
    patch_and_retrace(cpm, "_one_pass_scatter_fits", lambda *shape: True)
    pair_first, channel_pairs = scatter_sums()

    first_ref, scatter_ref, _, _ = _two_pass_reference(
        values[0], gamma, mixture, n_ch, mixture.means
    )
    np.testing.assert_allclose(first, first_ref, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(pair_first, first_ref, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(on_supports, scatter_ref, **FLOAT64_ROUNDING)
    np.testing.assert_allclose(on_supports, channel_pairs, **FLOAT64_ROUNDING)


def test_one_pass_scatter_far_from_the_pivot_stays_within_its_rounding_scale(
    patch_and_retrace,
):
    """The full-support one-pass scatter cancels digits for a component far
    from the pivot ``p`` (the electrode's median mark) relative to its own
    spread: each entry rounds by about ``eps (1 + |mu_k - p|^2 / sigma_k^2)``
    times the component's scatter about its own mean (``sigma_k^2``: that
    scatter's trace over its mass), as the host M-step's one-pass moments
    (``_weighted_full_support_moments``) do about theirs, the spikes'
    weighted mean: each is within that scale of a two-pass reference. Here
    a tight component (SD 1e-3, 10 spikes) lies 1e3 from the other 1,990,
    so the bound is about 1e12 times its scatter's epsilon, yet still a
    small fraction of the scatter itself: its entries must be within 64
    times the bound, which a zero scatter is not. The component near the
    pivot keeps its own scatter to float64 rounding. Two padding components
    make the batch narrow enough for the one pass. The host M-step's
    one-pass covariances are also checked against the reference, within the
    same scale about the spikes' weighted mean."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _one_pass_scatter_fits,
        _weighted_full_support_moments,
    )

    rng = np.random.default_rng(8)
    n_ch, n_comp, n_spikes = 4, 2, 2000
    support_indices = np.tile(np.arange(n_ch), (n_comp, 1))
    mixture = _scatter_test_mixture(
        support_indices, np.ones((n_comp, n_ch), dtype=bool)
    )
    n_far = 10
    near = rng.normal(size=(n_spikes - n_far, n_ch))
    far = 1e3 + 1e-3 * rng.normal(size=(n_far, n_ch))
    marks = np.concatenate([near, far])
    resp = np.zeros((n_spikes, n_comp), dtype=np.float32)
    resp[:-n_far, 0] = 1.0
    resp[-n_far:, 1] = 1.0
    left_share = rng.uniform(0.2, 1.0, n_spikes)
    right_share = np.zeros(n_spikes)
    cells = np.zeros(n_spikes, dtype=np.int64)
    gamma = left_share[:, None] * resp

    assert _one_pass_scatter_fits(n_ch, 4)
    ((_, mass, _, scatter, pivot),) = _sums_from_responsibilities(
        patch_and_retrace,
        [(marks, cells, cells, left_share, right_share, resp, resp)],
        [mixture],
        n_components=4,
        block=256,
    )

    first_ref, scatter_ref, _, about_mean = _two_pass_reference(
        marks, gamma, mixture, n_ch, np.zeros((n_comp, n_ch))
    )
    np.testing.assert_array_equal(pivot, np.median(marks, axis=0).astype(np.float32))
    new_means = first_ref / mass[:n_comp, None]

    def rounding_bound(centre):
        squared_offset = np.sum((new_means - centre) ** 2, axis=1)
        return _scatter_rounding_bound(squared_offset, about_mean, mass[:n_comp])

    # Not a named bound: the one-pass forms round the far component's scatter
    # by 2e-4 to 4e-4 of its largest entry (about 6e-6) here, on a CPU, device
    # and host. The documented bound, with a margin of 64, is about 5% of it.
    bound = rounding_bound(pivot)
    # The far component's bound is about 1e12 times its scatter's epsilon,
    # but under a tenth of its largest entry: a zero scatter fails it.
    assert bound[1] > 1e11 * np.finfo(np.float64).eps * about_mean[1]
    assert bound[1] < 0.1 * np.abs(scatter_ref[1]).max()
    assert_within(scatter[:n_comp], scatter_ref, rtol=0, atol=bound[:, None, None])
    # The near component's scatter sums one product per mark.
    np.testing.assert_allclose(
        scatter[0],
        scatter_ref[0],
        **scaled(
            len(marks),
            np.float64,
            float(np.abs(scatter_ref[0]).max()),
            limit=NEAR_SCATTER_FLOAT64["atol"]
            + NEAR_SCATTER_FLOAT64["rtol"] * float(np.abs(scatter_ref[0]).min()),
        ),
    )
    _, host_covariances = _weighted_full_support_moments(marks, gamma, mass[:n_comp])
    host_bound = rounding_bound(first_ref.sum(axis=0) / mass.sum())
    assert_within(
        mass[:n_comp, None, None] * host_covariances,
        scatter_ref,
        rtol=0,
        atol=host_bound[:, None, None],
    )


@pytest.mark.parametrize("supports", ["full", "local"])
def test_scatter_of_a_component_of_less_than_one_spike_of_mass(
    supports, patch_and_retrace
):
    """A component whose responsibilities sum to less than one spike (mass
    0.3 here) still has its new mean the weighted mean of its spikes: the
    shift from the centre divides the weighted deviations by the mass
    itself, not by at least one. Its scatter about that mean is the two-pass
    reference's, on full supports (channel pairs, about the median mark)
    and on local ones (the supports' products, about the current means)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    rng = np.random.default_rng(12)
    n_spikes = 600
    if supports == "local":
        n_ch = 6
        support_indices = np.array([[0, 1, 2], [3, 4, 5]])
        support_mask = np.ones((2, 3), dtype=bool)
    else:
        n_ch = 3
        support_indices = np.array([rng.permutation(n_ch) for _ in range(2)])
        support_mask = np.ones((2, n_ch), dtype=bool)
        assert cpm._one_pass_scatter_fits(n_ch, 4)
    width = support_indices.shape[1]
    marks = rng.normal(0.0, 1.0, (n_spikes, n_ch)) + 40.0
    resp = np.zeros((n_spikes, 2), dtype=np.float32)
    resp[:, 0] = 1.0
    # Component 1: 0.1 of three spikes, far from component 0's.
    resp[:3, 1] = 0.1
    resp[:3, 0] = 0.9
    marks[:3] += 7.0
    left_share = np.ones(n_spikes)
    right_share = np.zeros(n_spikes)
    gamma = left_share[:, None] * resp.astype(np.float64)
    centres = (
        np.take_along_axis(np.full((2, n_ch), 39.0), support_indices, axis=1)
        * support_mask
    )
    mixture = _scatter_test_mixture(support_indices, support_mask, centres)

    mass, _, scatter = _support_sums_from_responsibilities(
        patch_and_retrace,
        marks,
        left_share,
        right_share,
        resp,
        resp,
        mixture,
        n_components=4,
        block=256,
    )
    _, scatter_ref, _, _ = _two_pass_reference(marks, gamma, mixture, width, centres)
    np.testing.assert_allclose(mass[1], gamma[:, 1].sum(), **FLOAT64_ROUNDING)
    for k in range(2):
        np.testing.assert_allclose(
            scatter[k][:width, :width], scatter_ref[k], **FLOAT64_ROUNDING
        )


@pytest.mark.parametrize("case", ["far from the current means", "marks far from zero"])
def test_local_scatter_stays_within_its_rounding_scale(case, patch_and_retrace):
    """The local-support scatter, taken about each component's current mean
    ``c`` and shifted to its new mean ``m``, rounds each entry by about
    ``eps (1 + |m - c|^2 / sigma^2)`` times the component's scatter about
    ``m`` (``sigma^2``: that scatter's trace over its mass), and is within
    64 times that of a two-pass reference.

    Far from the current means, it cancels digits: a tight component (SD
    1e-3, 10 spikes) has a current mean 1e3 from its spikes, so the bound
    is about 1e12 times its scatter's epsilon, yet a small fraction of the
    scatter itself, which a zero scatter is not within. The component whose
    current mean is its spikes' keeps its scatter to float64 rounding.

    Of marks far from zero, it does not: the shift is taken from the
    weighted deviations from the current means, not from the mark sums, so
    tight components (SD 1e-4) of marks about 1e6, whose current means are
    0.5 from their spikes', keep the bound (about 2e-9 of their scatter;
    the mark sums' rounding, about 1e6 epsilon in each mean, would put it
    off by about 10%)."""
    n_ch, n_comp = 6, 2
    support_indices = np.array([[0, 1, 2], [3, 4, 5]])
    support_mask = np.ones((n_comp, 3), dtype=bool)
    if case == "far from the current means":
        rng = np.random.default_rng(9)
        counts, shift, block = (1990, 10), np.array([[0.0], [1e3]]), 256
        marks = np.concatenate(
            [rng.normal(size=(1990, n_ch)), 5.0 + 1e-3 * rng.normal(size=(10, n_ch))]
        )
    else:
        rng = np.random.default_rng(10)
        counts, shift, block = (2048, 2048), 0.5, 512
        marks = 1e6 + 1e-4 * rng.normal(size=(4096, n_ch))
    n_spikes = len(marks)
    resp = np.repeat(np.eye(n_comp, dtype=np.float32), counts, axis=0)
    left_share = rng.uniform(0.2, 1.0, n_spikes)
    gamma = left_share[:, None] * resp
    own_means = (gamma.T @ marks / gamma.sum(axis=0)[:, None])[
        np.arange(n_comp)[:, None], support_indices
    ]
    centres = own_means + shift
    mixture = _scatter_test_mixture(support_indices, support_mask, centres)

    mass, _, scatter = _support_sums_from_responsibilities(
        patch_and_retrace,
        marks,
        left_share,
        np.zeros(n_spikes),
        resp,
        resp,
        mixture,
        n_components=4,
        block=block,
    )

    first_ref, scatter_ref, _, about_mean = _two_pass_reference(
        marks, gamma, mixture, 3, centres
    )
    eps = np.finfo(np.float64).eps
    if case == "far from the current means":
        new_means = (
            first_ref[np.arange(n_comp)[:, None], support_indices] / mass[:n_comp, None]
        )
        squared_offset = np.sum((new_means - centres) ** 2, axis=1)
    else:
        squared_offset = 3 * 0.5**2
    # Not a named bound, as in the one-pass test above: the documented
    # rounding scale, with a margin of 64.
    bound = _scatter_rounding_bound(squared_offset, about_mean, mass[:n_comp])
    assert_within(scatter[:n_comp], scatter_ref, rtol=0, atol=bound[:, None, None])
    if case == "far from the current means":
        assert bound[1] > 1e11 * eps * about_mean[1]
        assert bound[1] < 0.1 * np.abs(scatter_ref[1]).max()
        np.testing.assert_allclose(scatter[0], scatter_ref[0], **FLOAT64_ROUNDING)
    else:
        assert np.all(bound < 1e-6 * about_mean)


def _assert_mixtures_match(actual, expected, *, of_largest=0.0):
    """The two mixtures' weights, means, variances and covariances agree.

    To float64 rounding; with ``of_largest``, an entry may also differ by
    that fraction of its array's largest magnitude.
    """
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _local_covariances,
    )

    arrays = {
        name: (getattr(actual, name), getattr(expected, name))
        for name in (
            "weights",
            "means",
            "basis_variances",
            "background_mean",
            "noise_variance",
        )
    }
    arrays["covariances"] = (_local_covariances(actual), _local_covariances(expected))
    for name, (got, want) in arrays.items():
        np.testing.assert_allclose(
            got,
            want,
            rtol=MIXTURE_MATCH_TOLERANCE["rtol"],
            atol=MIXTURE_MATCH_TOLERANCE["atol"] + of_largest * np.max(np.abs(want)),
            err_msg=name,
        )


def _assert_same_fit(actual, expected, *, float32_rounding=False):
    """Two probe-mixture fits' EM traces, mark mixtures and rate maps agree.

    The traces and rate maps exactly and the mixtures to float64 rounding
    (``_assert_mixtures_match``); with ``float32_rounding``, to float32
    rounding (relative for the traces, ``SHARED_FIT_LOG_RATE_MAP_ATOL`` for
    the log rate maps), and each mixture array to 8 float32 roundings of its
    largest value.
    """
    traces, rate_maps, of_largest = EXACT, EXACT, 0.0
    if float32_rounding:
        traces = FLOAT32_RELATIVE
        rate_maps = {"rtol": 0.0, "atol": SHARED_FIT_LOG_RATE_MAP_ATOL}
        of_largest = 8 * float(np.finfo(np.float32).eps)
    for trace in ("train_log_likelihood", "validation_log_likelihood"):
        np.testing.assert_allclose(
            actual["em_diagnostics"][trace],
            expected["em_diagnostics"][trace],
            **traces,
            err_msg=trace,
        )
    for got, want in zip(
        actual["mark_mixtures"], expected["mark_mixtures"], strict=True
    ):
        _assert_mixtures_match(got, want, of_largest=of_largest)
    for got, want in zip(
        actual["log_rate_maps"], expected["log_rate_maps"], strict=True
    ):
        np.testing.assert_allclose(got, want, **rate_maps)


@pytest.mark.parametrize(
    ("supports", "covariance_rank", "whitened"),
    [
        pytest.param("local", None, True, id="local supports, full covariance"),
        pytest.param("local", 1, True, id="local supports, one factor"),
        pytest.param("full", 2, True, id="full support, two factors"),
        pytest.param("full", 2, False, id="full support, two factors, noise fitted"),
        pytest.param("full", None, False, id="full support, full covariance"),
    ],
)
def test_mark_m_step_from_device_sums_matches_the_host(
    supports, covariance_rank, whitened, patch_and_retrace
):
    """The mark M-step from the E-step's device sums (each component's mass,
    its weighted mark sums over all channels, and its scatter on its own
    channels about its new mean, all float64) is the host M-step's from the
    same float32 responsibilities, to float64 rounding. Components on local
    supports (one with a padded slot) with silent channels and a background
    share, with a noise whitener; or on all channels, where without a
    whitener the noise variance is fitted from the same sums. A component
    without mass keeps its parameters; spikes span several E-step blocks,
    the last ones empty; and the device's padding components are ignored.
    The current means are near the marks, as after an EM step: on local
    supports the E-step's sums are taken about them, which rounds by about
    float64 epsilon times ``1 + |m - c|^2 / sigma^2`` of the scatter."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _mark_m_step,
        _mark_moments_from_sums,
        _mark_update,
    )

    rng = np.random.default_rng(11)
    n_spikes, n_ch, n_comp = 700, 6, 4
    if supports == "local":
        support_indices = np.array(
            [[0, 1, 2], [2, 3, 4], [4, 5, 0], [1, 2, 3]], dtype=np.int32
        )
        support_mask = np.array(
            [[True, True, True], [True, True, True], [True, True, False], [True] * 3]
        )
    else:
        support_indices = np.tile(np.arange(n_ch, dtype=np.int32), (n_comp, 1))
        support_mask = np.ones((n_comp, n_ch), dtype=bool)
    c_loc = support_indices.shape[1]
    rank = c_loc if covariance_rank is None else covariance_rank
    basis = np.tile(np.eye(c_loc, rank), (n_comp, 1, 1))
    basis[~support_mask] = 0.0
    previous = ProbeMarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        # Near the marks, as after an EM step: the E-step's sums on local
        # supports are taken about the current means.
        means=np.where(support_mask, rng.normal(300.0, 2.0, (n_comp, c_loc)), 0.0),
        basis=basis,
        basis_variances=np.full((n_comp, rank), 2.0),
        support_indices=support_indices,
        support_mask=support_mask,
        noise_variance=np.ones(n_ch) if whitened else rng.uniform(0.5, 2.0, n_ch),
        background_mean=rng.normal(size=n_ch),
        noise_whitener=np.eye(n_ch) if whitened else None,
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=support_indices[:, 0].copy(),
    )
    marks = rng.normal(300.0, 3.0, size=(n_spikes, n_ch))
    # Three components and the background share each spike; the last
    # component gets no responsibility.
    resp_left, resp_right = (
        np.concatenate(
            [rng.dirichlet(np.ones(4), size=n_spikes)[:, :3], np.zeros((n_spikes, 1))],
            axis=1,
        ).astype(np.float32)
        for _ in range(2)
    )
    left_share = rng.uniform(0.0, 1.0, n_spikes)
    right_share = rng.uniform(0.0, 1.0, n_spikes)
    right_share[::7] = 0.0

    weights = left_share + right_share
    gamma = left_share[:, None] * resp_left + right_share[:, None] * resp_right
    options = {"covariance_rank": covariance_rank, "mark_reg_covar": 1e-3}
    expected = _mark_m_step(
        marks, weights, gamma / weights[:, None], previous, **options
    )

    mass, first, scatter = _support_sums_from_responsibilities(
        patch_and_retrace,
        marks,
        left_share,
        right_share,
        resp_left,
        resp_right,
        previous,
        n_components=6,
        block=128,
    )
    assert first.shape == (6, n_ch)
    assert scatter.shape == (6, c_loc, c_loc)
    np.testing.assert_array_equal(mass[3:], 0.0)
    updated = _mark_update(
        previous, _mark_moments_from_sums(previous, mass, first, scatter), **options
    )

    assert not np.allclose(expected.means[:3], previous.means[:3])
    np.testing.assert_array_equal(updated.means[3], previous.means[3])
    np.testing.assert_array_equal(updated.basis[3], previous.basis[3])
    if not whitened and covariance_rank is not None:
        # The noise variance is fitted, not kept or reset to 1.
        assert np.all(expected.noise_variance != previous.noise_variance)
        assert np.all(expected.noise_variance != 1.0)
    _assert_mixtures_match(updated, expected)
    if supports == "local":
        assert not np.allclose(expected.background_mean, previous.background_mean)


# The probe-mixture fits that compare padded and unpadded shapes: four mark
# components and five EM iterations, without validation unless asked.
_FIVE_EM_ITERATIONS = {
    "n_mark_components": 4,
    "n_em_iterations": 5,
    "em_validation_blocks": 0,
    "em_tol": -np.inf,
    "disable_progress_bar": True,
}


def _fit_local_support_probe(mixed=False, small_shank=(6, 2), stretch=1.0, **options):
    """Fit Gaussian components on local supports with measured noise.

    One 12-contact shank whose components take 8 contacts each, its marks
    stretched ``stretch``-fold along the contacts' common mode. With
    ``mixed``, also a shank of ``small_shank``'s contacts and units: its
    components span all 6 of it by default, and take 8 of 10.
    """
    rec = _make_dense_probe_recording(n_channels=12, n_units=4, duration=30.0, seed=2)
    spike_times = list(rec["spike_times"])
    common = np.full(12, 1.0 / np.sqrt(12.0))
    marks = [
        rec["spike_waveform_features"][0]
        @ (np.eye(12) + (stretch - 1.0) * np.outer(common, common))
    ]
    contacts = list(rec["contact_positions"])
    if mixed:
        small = _make_dense_probe_recording(
            n_channels=small_shank[0], n_units=small_shank[1], duration=30.0, seed=3
        )
        spike_times += small["spike_times"]
        marks += small["spike_waveform_features"]
        contacts += small["contact_positions"]
    settings = {
        "noise_covariances": [np.eye(c.shape[0]) * 25.0 for c in contacts],
        "covariance_rank": None,
        "max_local_channels": 8,
        **_FIVE_EM_ITERATIONS,
        **options,
    }
    return fit_clusterless_probe_mixture_encoding_model(
        rec["position_time"],
        rec["position"],
        spike_times,
        marks,
        rec["environment"],
        contact_positions=contacts,
        **settings,
    )


@pytest.mark.parametrize(
    ("mixed", "options", "full_support", "device_m_step"),
    [
        pytest.param(False, {}, [False], True, id="one shank"),
        pytest.param(True, {}, [False, True], True, id="mixed shanks"),
        pytest.param(
            True,
            {"noise_covariances": [np.eye(12) * 25.0, None]},
            [False, True],
            True,
            id="mixed shanks, measured noise on the local one only",
        ),
        pytest.param(
            False, {"max_local_channels": 12}, [True], True, id="full supports"
        ),
        pytest.param(
            False,
            {"max_local_channels": 12, "noise_covariances": None},
            [True],
            True,
            id="full supports, no measured noise",
        ),
        pytest.param(
            False,
            {"max_local_channels": 12, "covariance_rank": 3},
            [True],
            False,
            id="low rank on full supports",
        ),
        pytest.param(
            False,
            {"max_local_channels": 12, "covariance_rank": 3, "noise_covariances": None},
            [True],
            False,
            id="low rank on full supports, noise variance updated",
        ),
    ],
)
def test_fit_with_device_statistics_matches_the_host_fit(
    mixed,
    options,
    full_support,
    device_m_step,
    monkeypatch,
    em_runs,
    rate_map_counts,
):
    """With Gaussian components whose mark M-step needs only sums over the spikes, the
    E-step on an accelerator (forced on the CPU) returns the M-step's sums and the
    M-step runs from them: the responsibilities are not read back, the host keeps no
    whitened marks, and after five EM iterations the fit is the host fit to within
    one float32 rounding step of each array's largest value, and the training log
    likelihood to float32 rounding (``REGROUPED_FLOAT32``). The two routes score the
    spikes in different compiled programs (the device route a chunk of blocks per
    loop iteration, as in production), whose float32 responsibilities and block log
    likelihoods can differ in the last bit; from the same responsibilities the sums
    give the host M-step to float64 rounding (the tests above). Full-covariance
    components on local supports with measured noise, on full supports with or
    without it, and runs that mix the two (also with measured noise on the local
    shank only, whose batch keeps its noise variance and a floor of 1 while the
    full-support batch resets it and floors at ``mark_reg_covar``) take the device
    mark M-step from the float64 sums; low-rank components, which span all channels,
    with or without measured noise, take the host M-step from them.

    The accelerator pads a batch to the requested components. A shank whose batch
    has the host's shape is compared as above. The small shank of a mixed run is
    padded from one or two components to four, which rounds its float32 sums
    differently: its fit is compared as the other padded fits are
    (``_assert_same_rate_map_inputs``, ``_assert_same_fit``)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    # The reference takes the host M-step also where the spikes are on an
    # accelerator.
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = _fit_local_support_probe(mixed, **options)
    assert not em_runs[-1]._device_statistics
    host_shapes = [batch.columns.shape for batch in em_runs[-1].batches]
    n_host_fits = len(rate_map_counts)
    assert [m.all_full_support for m in host["mark_mixtures"]] == full_support

    calls = []
    e_step = cpm._batch_e_step_statistics

    def recorded(spikes, parameters, log_rates, layout, **kwargs):
        calls.append(spikes.marks.dtype == "float64")
        return e_step(spikes, parameters, log_rates, layout, **kwargs)

    def refuse(*args, **kwargs):
        msg = "a host mark M-step ran"
        raise AssertionError(msg)

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_batch_e_step_statistics", recorded)
    monkeypatch.setattr(cpm, "_mark_m_step", refuse)
    if device_m_step:
        monkeypatch.setattr(cpm, "_mark_update", refuse)
    device = _fit_local_support_probe(mixed, **options)

    run = em_runs[-1]
    assert run._device_statistics
    assert run._device_mark_m_step == device_m_step
    assert run._marks_whitened == []
    # One call per batch (one per shank) and E-step (iteration 0 and five
    # more), each with the float64 marks of the M-step's sums.
    assert len(run.batches) == 1 + mixed
    assert calls == [True] * (6 * len(run.batches))
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        **REGROUPED_FLOAT32,
    )
    # One batch per shank, in order.
    same_shape = [
        batch.columns.shape == shape
        for batch, shape in zip(run.batches, host_shapes, strict=True)
    ]
    assert same_shape == ([True, False] if mixed else [True])
    if mixed:
        _assert_same_rate_map_inputs(
            rate_map_counts[n_host_fits:], rate_map_counts[:n_host_fits]
        )
        _assert_same_fit(device, host, float32_rounding=True)
    for shank in np.flatnonzero(same_shape):
        _assert_mixtures_match(
            device["mark_mixtures"][shank],
            host["mark_mixtures"][shank],
            of_largest=float(np.finfo(np.float32).eps),
        )
        np.testing.assert_allclose(
            device["log_rate_maps"][shank],
            host["log_rate_maps"][shank],
            **FLOAT64_ROUNDING,
        )


def test_full_support_device_fit_resolves_small_eigenvalues_next_to_large_ones(
    monkeypatch, em_runs
):
    """A full-support fit whose marks are stretched 1e3-fold along one
    direction, so each component's largest whitened covariance eigenvalue is
    5e6 to 2e7 next to others of 1 to 2, takes the same EM iterations
    (stopping at ``em_tol``) and the same eigenvalues with the device mark
    M-step (forced on the CPU) as with the host one: each eigenvalue within
    1e-6 relative, as the training log likelihoods, which the two routes
    compute in float32 from parameters that differ by float64 rounding. With
    float32 moments and eigendecomposition the device M-step resolved the
    small eigenvalues only to about 2: it moved them by up to 40% and EM
    stopped an iteration later."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    options = {
        "stretch": 1e3,
        "max_local_channels": 12,
        "n_em_iterations": 20,
        "em_tol": 1e-4,
    }
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = _fit_local_support_probe(**options)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    device = _fit_local_support_probe(**options)
    assert em_runs[-1]._device_mark_m_step

    # EM ran M-steps and stopped on em_tol before its last iteration.
    n_traced = len(host["em_diagnostics"]["train_log_likelihood"])
    assert 2 < n_traced < options["n_em_iterations"] + 1
    (expected,), (got,) = host["mark_mixtures"], device["mark_mixtures"]
    assert expected.all_full_support
    largest = np.max(expected.basis_variances, axis=1)
    assert np.all(largest > 1e6)
    assert np.all(np.sort(expected.basis_variances, axis=1)[:, -2] < 3.0)
    np.testing.assert_allclose(
        got.basis_variances, expected.basis_variances, **FLOAT32_RELATIVE
    )
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        **FLOAT32_RELATIVE,
    )


@pytest.mark.parametrize(
    ("options", "device_statistics", "device_m_step"),
    [
        pytest.param({}, True, True, id="measured noise"),
        pytest.param(
            {"covariance_rank": 3}, True, False, id="measured noise, low rank"
        ),
        # 8-contact supports of 12 contacts: a rank of the support width
        # covers each support, one less does not.
        pytest.param(
            {"covariance_rank": 8}, True, True, id="measured noise, support rank"
        ),
        pytest.param(
            {"covariance_rank": 7},
            True,
            False,
            id="measured noise, one under the support rank",
        ),
        pytest.param(
            {"noise_covariances": None}, False, False, id="noise variance updated"
        ),
        pytest.param({"tail_df": 5.0}, False, False, id="heavy tails"),
        pytest.param(
            {"mixed": True, "noise_covariances": [None, np.eye(6) * 25.0]},
            False,
            False,
            id="one shank without measured noise",
        ),
    ],
)
def test_device_statistics_for_local_supports_need_what_the_sums_cover(
    options, device_statistics, device_m_step, monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU), the E-step computes the mark
    M-step's sums for local supports only where they are all the M-step needs
    from the spikes: not when it updates the noise variance from the silent
    channels' residuals (no measured noise), nor with heavy tails, whose
    weights are per spike, and only where that holds for every shank of the
    run. The mark M-step runs on the device too for full-covariance
    components, and on the host from the sums for low-rank ones."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    model = _fit_local_support_probe(n_em_iterations=1, **options)
    assert not model["mark_mixtures"][0].all_full_support
    run = em_runs[-1]
    assert run._device_statistics == device_statistics
    assert run._device_mark_m_step == device_m_step
    assert len(run._marks_whitened) == (
        0 if device_statistics else len(model["mark_mixtures"])
    )


@pytest.mark.parametrize("tail_df", [None, 8.0], ids=["gaussian", "heavy tails"])
def test_padding_channels_leave_the_component_densities_unchanged(tail_df):
    """Marks padded with channels that ``is_channel`` marks as padding give
    the unpadded mixture's component log densities to float64 rounding:
    Gaussian components, and heavy-tailed ones, whose off-support channels
    each add a term of their own. Without padding, the channel mask changes
    nothing."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _woodbury_log_density,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    marks, mixture = _small_probe_mixture(tail_df=tail_df)
    assert not mixture.all_full_support
    whitened = mixture.whiten_marks(marks)[:300]

    def log_density(extra=0, *, masked=True):
        n_channels = mixture.n_channels + extra
        with _float64_context():
            return np.asarray(
                _woodbury_log_density(
                    # Padding channels hold values the densities must not read.
                    jnp.asarray(
                        np.pad(whitened, ((0, 0), (0, extra)), constant_values=7.0)
                    ),
                    jnp.asarray(mixture.means),
                    jnp.asarray(mixture.basis),
                    jnp.asarray(mixture.basis_variances),
                    jnp.asarray(mixture.support_indices),
                    jnp.asarray(mixture.support_mask),
                    jnp.asarray(
                        np.pad(mixture.noise_variance, (0, extra), constant_values=1.0)
                    ),
                    jnp.asarray(np.pad(mixture.background_mean, (0, extra))),
                    jnp.ones(mixture.n_components, dtype=bool),
                    all_full_support=False,
                    tail_df=tail_df,
                    is_channel=(
                        jnp.arange(n_channels) < mixture.n_channels if masked else None
                    ),
                )
            )

    own = log_density(masked=False)
    assert own.dtype == np.float64
    assert np.all(np.isfinite(own))
    np.testing.assert_array_equal(log_density(), own)
    np.testing.assert_allclose(log_density(3), own, **FLOAT64_RELATIVE)


def test_local_support_electrodes_of_similar_shape_share_compiled_e_steps():
    """Two electrodes on local supports whose channel counts differ within a
    power of two form one batch with the larger's channels: the training
    E-step compiles once for both, and their validation spikes go through
    one call. Each electrode's responsibilities and log likelihood are those
    of a call on its own unpadded arrays, up to float32 rounding of the sums
    over the channels."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_columns,
        _batch_log_rates,
        _batch_parameters,
        _batch_signature,
        _e_step_batch,
        _electrode_e_step,
        _electrode_inputs,
        _electrode_log_likelihoods,
        _spike_batch,
    )
    from non_local_detector.likelihoods.common.padding import padded_tile_count
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(5)
    n_cells, n_spikes = 17, 250
    cases = [
        _small_probe_mixture(n_mark_components=9),
        _small_probe_mixture(n_channels=10, n_mark_components=10),
    ]
    mixtures = [mixture for _, mixture in cases]
    assert [
        (m.n_channels, m.local_width, m.basis_rank, m.all_full_support)
        for m in mixtures
    ] == [(12, 8, 3, False), (10, 8, 3, False)]
    assert _batch_signature(mixtures[0]) == _batch_signature(mixtures[1])

    # The first electrode has one padding component.
    n_components = [m.n_components for m in mixtures]
    n_padded = padded_tile_count(max(n_components))
    assert (n_components, n_padded) == ([9, 10], 10)
    first_column = np.cumsum((0, *n_components[:-1]))
    rates = jnp.asarray(
        rng.uniform(0.5, 30.0, (n_cells, sum(n_components))), jnp.float32
    )
    columns = _batch_columns(first_column, n_components, n_padded)
    electrodes = []
    for marks, mixture in cases:
        left_share = rng.uniform(0.0, 1.0, n_spikes)
        electrodes.append(
            (
                mixture.whiten_marks(marks)[:n_spikes],
                rng.integers(n_cells, size=n_spikes),
                rng.integers(n_cells, size=n_spikes),
                left_share,
                1.0 - left_share,
                rng.normal(-25.0, 5.0, n_spikes),
            )
        )

    _electrode_e_step.clear_cache()
    with _float64_context():
        parameters = _batch_parameters(mixtures, n_padded, 12)
        assert parameters.noise_variance.shape == (2, 12)
        np.testing.assert_array_equal(
            parameters.is_channel, np.arange(12) < np.array([[12], [10]])
        )
        electrode_parameters, log_rates = _electrode_inputs(parameters, rates, columns)
        shared = [
            jax.device_get(
                _electrode_e_step(
                    _spike_batch([values], 12)[0],
                    electrode_parameters[e],
                    log_rates[e],
                    all_full_support=False,
                    full_rank=False,
                    tail_df=None,
                )
            )
            for e, values in enumerate(electrodes)
        ]
        assert _electrode_e_step._cache_size() == 1
        validation, layout = _spike_batch(electrodes, 12)
        block_ll, block_unscorable = jax.device_get(
            _e_step_batch(
                validation,
                parameters,
                _batch_log_rates(rates, columns),
                all_full_support=False,
                full_rank=False,
                tail_df=None,
                most_blocks=1,
            )
        )
    assert block_unscorable.sum() == 0
    batch_ll = _electrode_log_likelihoods(block_ll, layout)

    for e, (mixture, values) in enumerate(zip(mixtures, electrodes, strict=True)):
        whitened, cells_left, cells_right, left_share, right_share, log_bg = values
        n_comp = mixture.n_components
        own_l, own_r, own_ll, own_unscorable = _one_electrode_e_step(
            mixture,
            np.asarray(log_rates[e])[:, :n_comp],
            whitened,
            (cells_left, cells_right),
            (left_share, right_share),
            log_bg,
        )
        assert own_unscorable == 0
        ll, n_unscorable, resp_l, resp_r = shared[e]
        assert n_unscorable == 0
        for resp, own in ((resp_l, own_l), (resp_r, own_r)):
            resp = resp.reshape(-1, n_padded)[:n_spikes]
            np.testing.assert_array_equal(resp[:, n_comp:], 0.0)
            np.testing.assert_allclose(resp[:, :n_comp], own, **FLOAT32_ROUNDING)
        np.testing.assert_allclose(
            np.sum(ll, dtype=np.float64), own_ll, **FLOAT32_RELATIVE
        )
        np.testing.assert_allclose(batch_ll[e], own_ll, **FLOAT32_RELATIVE)


@pytest.mark.parametrize(
    ("covariance_rank", "tail_df"),
    [(None, None), (3, None), (None, 8.0)],
    ids=["full rank", "factor rank", "heavy tails"],
)
def test_full_support_electrodes_of_different_channel_counts_share_compiled_e_steps(
    covariance_rank, tail_df
):
    """Two electrodes whose components span their 7 and 8 channels form one
    batch of 8 channels, the first's eighth a padding channel and slot: the
    training E-step compiles once for both, and their validation spikes go
    through one call. Each electrode's responsibilities and log likelihood
    are those of a call on its own unpadded arrays, up to float32 rounding
    of the sums over the channels, in each density form: the single-product
    form for full-rank components, the Woodbury form for factor-rank and
    heavy-tailed ones."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_columns,
        _batch_log_rates,
        _batch_parameters,
        _batch_signature,
        _e_step_batch,
        _electrode_e_step,
        _electrode_inputs,
        _electrode_log_likelihoods,
        _full_rank_on_supports,
        _orthonormal_bases,
        _spike_batch,
    )
    from non_local_detector.likelihoods.common.padding import padded_tile_count
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(6)
    n_cells, n_spikes = 17, 240
    cases = [
        _small_probe_mixture(
            use_geometry=False,
            covariance_rank=covariance_rank,
            tail_df=tail_df,
            n_channels=n_channels,
            n_mark_components=5,
        )
        for n_channels in (7, 8)
    ]
    mixtures = [mixture for _, mixture in cases]
    rank = 3 if covariance_rank == 3 else None
    assert [
        (m.n_channels, m.local_width, m.basis_rank, m.all_full_support)
        for m in mixtures
    ] == [(7, 7, rank or 7, True), (8, 8, rank or 8, True)]
    assert _batch_signature(mixtures[0]) == _batch_signature(mixtures[1])
    full_rank = _full_rank_on_supports(mixtures[0])
    assert full_rank == (covariance_rank is None and tail_df is None)

    n_components = [m.n_components for m in mixtures]
    n_padded = padded_tile_count(max(n_components))
    first_column = np.cumsum((0, *n_components[:-1]))
    rates = jnp.asarray(
        rng.uniform(0.5, 30.0, (n_cells, sum(n_components))), jnp.float32
    )
    columns = _batch_columns(first_column, n_components, n_padded)
    electrodes = []
    for marks, mixture in cases:
        left_share = rng.uniform(0.0, 1.0, n_spikes)
        electrodes.append(
            (
                mixture.whiten_marks(marks)[:n_spikes],
                rng.integers(n_cells, size=n_spikes),
                rng.integers(n_cells, size=n_spikes),
                left_share,
                1.0 - left_share,
                rng.normal(-25.0, 5.0, n_spikes),
            )
        )

    _electrode_e_step.clear_cache()
    with _float64_context():
        parameters = _batch_parameters(mixtures, n_padded, 8)
        assert parameters.means.shape == (2, n_padded, 8)
        assert parameters.basis.shape == (2, n_padded, 8, rank or 8)
        np.testing.assert_array_equal(
            parameters.is_channel, np.arange(8) < np.array([[7], [8]])
        )
        # The first electrode's eighth slot is padding, on the padding channel.
        np.testing.assert_array_equal(
            parameters.support_mask[0, : n_components[0], 7], False
        )
        np.testing.assert_array_equal(
            parameters.support_indices[0, : n_components[0], 7], 7
        )
        orthonormal = np.asarray(
            _orthonormal_bases(parameters.basis, parameters.support_mask)
        )
        assert np.all(orthonormal) if full_rank else True
        electrode_parameters, log_rates = _electrode_inputs(parameters, rates, columns)
        shared = [
            jax.device_get(
                _electrode_e_step(
                    _spike_batch([values], 8)[0],
                    electrode_parameters[e],
                    log_rates[e],
                    all_full_support=True,
                    full_rank=full_rank,
                    tail_df=tail_df,
                )
            )
            for e, values in enumerate(electrodes)
        ]
        assert _electrode_e_step._cache_size() == 1
        validation, layout = _spike_batch(electrodes, 8)
        block_ll, block_unscorable = jax.device_get(
            _e_step_batch(
                validation,
                parameters,
                _batch_log_rates(rates, columns),
                all_full_support=True,
                full_rank=full_rank,
                tail_df=tail_df,
                most_blocks=1,
            )
        )
    assert block_unscorable.sum() == 0
    batch_ll = _electrode_log_likelihoods(block_ll, layout)

    for e, (mixture, values) in enumerate(zip(mixtures, electrodes, strict=True)):
        whitened, cells_left, cells_right, left_share, right_share, log_bg = values
        n_comp = mixture.n_components
        own_l, own_r, own_ll, own_unscorable = _one_electrode_e_step(
            mixture,
            np.asarray(log_rates[e])[:, :n_comp],
            whitened,
            (cells_left, cells_right),
            (left_share, right_share),
            log_bg,
            full_rank=full_rank,
        )
        assert own_unscorable == 0
        ll, n_unscorable, resp_l, resp_r = shared[e]
        assert n_unscorable == 0
        for resp, own in ((resp_l, own_l), (resp_r, own_r)):
            resp = resp.reshape(-1, n_padded)[:n_spikes]
            np.testing.assert_array_equal(resp[:, n_comp:], 0.0)
            np.testing.assert_allclose(
                resp[:, :n_comp], own, **SHARED_E_STEP_RESPONSIBILITY_TOLERANCE
            )
        np.testing.assert_allclose(
            np.sum(ll, dtype=np.float64), own_ll, **FLOAT32_RELATIVE
        )
        np.testing.assert_allclose(batch_ll[e], own_ll, **FLOAT32_RELATIVE)


@pytest.mark.parametrize("mark_scale", [1.0, 0.02], ids=["far marks", "near zero"])
def test_local_support_e_step_by_projection_matches_the_woodbury_e_step(mark_scale):
    """Electrodes whose components are of full rank on local supports are
    scored by the single-product densities, and get the responsibilities and
    log likelihoods of the Woodbury densities on their own unpadded arrays up
    to float32 rounding: two electrodes of 12 and 10 channels in one batch
    (two padding channels and one padding component), in each electrode's
    training call and in one validation call over both, where each block
    takes its electrode's form. The background intensity is low enough that
    the components take the spikes, except one with an infinite value, which
    gets no responsibility either way. ``mark_scale`` 0.02 puts the marks near zero,
    where a padding component (mean 0, identity covariance) would take
    responsibility if it were scored."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_columns,
        _batch_log_rates,
        _batch_parameters,
        _batch_signature,
        _e_step_batch,
        _electrode_e_step,
        _electrode_inputs,
        _electrode_log_likelihoods,
        _full_rank_on_supports,
        _orthonormal_bases,
        _spike_batch,
    )
    from non_local_detector.likelihoods.common.padding import padded_tile_count
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(5)
    n_cells, n_spikes = 17, 250
    cases = [
        _small_probe_mixture(
            covariance_rank=None, n_mark_components=9, mark_scale=mark_scale
        ),
        _small_probe_mixture(
            covariance_rank=None,
            n_channels=10,
            n_mark_components=10,
            mark_scale=mark_scale,
        ),
    ]
    mixtures = [mixture for _, mixture in cases]
    assert [
        (m.n_channels, m.local_width, m.basis_rank, m.all_full_support)
        for m in mixtures
    ] == [(12, 8, 8, False), (10, 8, 8, False)]
    assert _batch_signature(mixtures[0]) == _batch_signature(mixtures[1])
    assert all(_full_rank_on_supports(m) for m in mixtures)

    n_components = [m.n_components for m in mixtures]
    n_padded = padded_tile_count(max(n_components))
    assert (n_components, n_padded) == ([9, 10], 10)
    first_column = np.cumsum((0, *n_components[:-1]))
    rates = jnp.asarray(
        rng.uniform(0.5, 30.0, (n_cells, sum(n_components))), jnp.float32
    )
    columns = _batch_columns(first_column, n_components, n_padded)
    electrodes = []
    for marks, mixture in cases:
        left_share = rng.uniform(0.0, 1.0, n_spikes)
        whitened = mixture.whiten_marks(marks)[:n_spikes].copy()
        whitened[3, 2] = np.inf
        electrodes.append(
            (
                whitened,
                rng.integers(n_cells, size=n_spikes),
                rng.integers(n_cells, size=n_spikes),
                left_share,
                1.0 - left_share,
                rng.normal(-300.0, 5.0, n_spikes),
            )
        )

    _electrode_e_step.clear_cache()
    with _float64_context():
        parameters = _batch_parameters(mixtures, n_padded, 12)
        np.testing.assert_array_equal(
            _orthonormal_bases(parameters.basis, parameters.support_mask), True
        )
        electrode_parameters, log_rates = _electrode_inputs(parameters, rates, columns)
        shared = [
            jax.device_get(
                _electrode_e_step(
                    _spike_batch([values], 12)[0],
                    electrode_parameters[e],
                    log_rates[e],
                    all_full_support=False,
                    full_rank=True,
                    tail_df=None,
                )
            )
            for e, values in enumerate(electrodes)
        ]
        assert _electrode_e_step._cache_size() == 1
        validation, layout = _spike_batch(electrodes, 12)
        batch_ll = []
        for full_rank in (True, False):
            block_ll, block_unscorable = jax.device_get(
                _e_step_batch(
                    validation,
                    parameters,
                    _batch_log_rates(rates, columns),
                    all_full_support=False,
                    full_rank=full_rank,
                    tail_df=None,
                    most_blocks=1,
                )
            )
            assert block_unscorable.sum() == 0
            batch_ll.append(_electrode_log_likelihoods(block_ll, layout))

    for e, (mixture, values) in enumerate(zip(mixtures, electrodes, strict=True)):
        whitened, cells_left, cells_right, left_share, right_share, log_bg = values
        n_comp = mixture.n_components
        own_l, own_r, own_ll, own_unscorable = _one_electrode_e_step(
            mixture,
            np.asarray(log_rates[e])[:, :n_comp],
            whitened,
            (cells_left, cells_right),
            (left_share, right_share),
            log_bg,
            full_rank=False,
        )
        assert own_unscorable == 0
        np.testing.assert_array_equal(own_l[3], 0.0)
        # The components, not the background, take nearly every other spike.
        assert np.median(own_l.sum(axis=1)) > 0.99
        ll, n_unscorable, resp_l, resp_r = shared[e]
        assert n_unscorable == 0
        for resp, own in ((resp_l, own_l), (resp_r, own_r)):
            resp = resp.reshape(-1, n_padded)[:n_spikes]
            np.testing.assert_array_equal(resp[:, n_comp:], 0.0)
            np.testing.assert_array_equal(resp[3], 0.0)
            np.testing.assert_allclose(
                resp[:, :n_comp], own, **SHARED_E_STEP_RESPONSIBILITY_TOLERANCE
            )
        np.testing.assert_allclose(
            np.sum(ll, dtype=np.float64), own_ll, **FLOAT32_RELATIVE
        )
        for by_form in batch_ll:
            np.testing.assert_allclose(by_form[e], own_ll, **FLOAT32_RELATIVE)


@pytest.mark.parametrize(
    ("use_geometry", "shapes"),
    [(True, ((12, 9), (10, 4))), (False, ((8, 5), (7, 3)))],
    ids=["local supports", "full supports"],
)
def test_device_position_free_statistics_share_a_kernel_across_mixture_shapes(
    monkeypatch, use_geometry, shapes
):
    """Mixtures whose channel counts round up to the same power of two share
    one compiled device kernel, given one padded component count, whatever
    their own (the dispatch is forced each way), and each one's counts and
    masses equal the host's: on local supports, or with components that
    span every channel, the narrower one's spanning the kernel's padding
    channel in a padding slot."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    cases = [
        _small_probe_mixture(
            use_geometry=use_geometry,
            covariance_rank=3 if use_geometry else None,
            n_channels=n_channels,
            n_mark_components=n_components,
        )
        for n_channels, n_components in shapes
    ]
    assert [
        (mixture.n_channels, mixture.n_components, mixture.all_full_support)
        for _, mixture in cases
    ] == [(*shape, not use_geometry) for shape in shapes]
    log_rate = np.log(12.0)
    kernel = cpm._position_free_statistics_block
    kernel.clear_cache()
    n_padded = max(mixture.n_components for _, mixture in cases)
    for marks, mixture in cases:
        whitened = mixture.whiten_marks(marks)[:500]
        log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(whitened))
        spikes = _position_free_events(len(whitened))
        monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
        host = cpm._position_free_statistics(
            mixture, whitened, log_rate, log_background, *spikes, n_padded
        )
        monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
        device = cpm._position_free_statistics(
            mixture, whitened, log_rate, log_background, *spikes, n_padded
        )
        _assert_statistics_match(device, host)
    assert kernel._cache_size() == 1


@pytest.fixture
def rate_map_counts(monkeypatch):
    """The event counts every probe-mixture rate-map fit is given, in call order."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    counts = []
    fit = cpm.fit_prepared_rate_maps

    def recording_fit(prepared, cell_event_counts, **kwargs):
        counts.append(np.asarray(cell_event_counts, dtype=np.float64))
        return fit(prepared, cell_event_counts, **kwargs)

    monkeypatch.setattr(cpm, "fit_prepared_rate_maps", recording_fit)
    return counts


def _assert_same_rate_map_inputs(padded, own):
    """Two fits hand their rate-map fits the same counts, call by call, to
    float32 rounding: within 16 float32 roundings of each call's largest
    count. The counts are float32 sums of the spikes' responsibilities,
    which padding computes over more channels and sums in another order,
    whatever the rate-map solver does. Measured: at most 1.2e-7 of the
    call's largest count (1 rounding) on a CPU, 3.8e-7 (3.2) on A100s, where
    it depends on each process's matrix algorithms."""
    assert len(padded) == len(own)
    for call, (padded_counts, own_counts) in enumerate(zip(padded, own, strict=True)):
        assert padded_counts.shape == own_counts.shape
        np.testing.assert_allclose(
            padded_counts,
            own_counts,
            rtol=0,
            atol=16 * float(np.finfo(np.float32).eps) * np.abs(own_counts).max(),
            err_msg=f"rate-map fit {call}",
        )


@pytest.mark.parametrize(
    ("second_shank_channels", "em_validation_blocks"),
    [(10, 0), (10, 2), (14, 2)],
    ids=["no validation", "inner validation", "inner validation, narrower first"],
)
@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host M-step", "device M-step"]
)
def test_fit_of_shanks_in_one_padded_batch_matches_the_fit_of_separate_batches(
    device_statistics,
    second_shank_channels,
    em_validation_blocks,
    monkeypatch,
    em_runs,
    rate_maps_solved_to_optimum,
    rate_map_counts,
):
    """A 12-contact shank and one of 10 or 14 contacts, each component on 8
    contacts, form one batch with the narrower shank's channels padded.
    After five EM iterations the fit is the one in which each shank has a
    batch of its own and nothing is padded, to within float32 rounding of
    each array's largest value: with the host mark M-step on the
    responsibilities, and with the E-step's device sums and the device mark
    M-step (forced on the CPU), whose mixtures the host reads back without
    the padding channels. With inner
    validation, a validation run scores both shanks' held-out spikes in one
    batch of the wider shank's channels, whichever shank comes first, and
    the validation log likelihoods match too, like the training ones to
    float32 rounding. The rate maps are compared at their optima
    (``rate_maps_solved_to_optimum``), and the counts they are fitted to
    are compared directly."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm, "_default_device_is_accelerator", lambda: device_statistics
    )
    options = {
        "small_shank": (second_shank_channels, 4),
        "em_validation_blocks": em_validation_blocks,
    }
    shared = _fit_local_support_probe(mixed=True, **options)
    n_shared_fits = len(rate_map_counts)
    run = em_runs[-1]
    assert run._device_statistics == device_statistics
    assert run._device_mark_m_step == device_statistics
    assert len(run.batches) == 1
    assert run.batches[0].n_channels == max(12, second_shank_channels)
    # Both shanks are scored by the single-product densities, also after the
    # M-steps: falling back to the Woodbury form would only cost speed.
    assert run._on_device().full_rank_scoring == [(True, True)]
    assert [m.n_channels for m in shared["mark_mixtures"]] == [
        12,
        second_shank_channels,
    ]
    assert [m.all_full_support for m in shared["mark_mixtures"]] == [False, False]
    # An inner-validation run scores both shanks' held-out spikes in one batch.
    assert any(
        batch.validation is not None and len(batch.fit_indices) == 2
        for em_run in em_runs
        for batch in em_run.batches
    ) == bool(em_validation_blocks)

    signature = cpm._batch_signature
    monkeypatch.setattr(
        cpm,
        "_batch_signature",
        lambda mixture, **kwargs: (*signature(mixture, **kwargs), mixture.n_channels),
    )
    separate = _fit_local_support_probe(mixed=True, **options)
    assert len(em_runs[-1].batches) == 2
    _assert_same_rate_map_inputs(
        rate_map_counts[:n_shared_fits], rate_map_counts[n_shared_fits:]
    )

    validation_trace = shared["em_diagnostics"]["validation_log_likelihood"]
    assert bool(validation_trace) == bool(em_validation_blocks)
    # The single-product densities sum over the batch's channels in float32,
    # and padding channels change how that sum rounds. On a GPU the padded
    # and unpadded products round differently, by a few float32 roundings
    # that five EM iterations carry into the mixtures and rate maps.
    _assert_same_fit(shared, separate, float32_rounding=True)


def _own_rate_map_counts(monkeypatch):
    """Undo the padding of the EM runs' rate maps: each run has its own count."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    fit_initial_mixtures = cpm._fit_initial_mixtures

    def unpadded(runs):
        fit_initial_mixtures(runs)
        for run in runs:
            run.n_padded_maps = sum(fit.mixture.n_components for fit in run.initial)

    monkeypatch.setattr(cpm, "_fit_initial_mixtures", unpadded)


@pytest.mark.parametrize(
    ("device_statistics", "one_batch"),
    [(False, False), (True, True), (True, False)],
    ids=["host statistics", "device statistics", "device statistics, split batches"],
)
def test_runs_of_different_component_totals_share_the_compiled_fit(
    device_statistics, one_batch, monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU) the compiled calls listed below,
    which take the rate maps or one electrode's mixture, are each compiled
    once for all EM runs and electrodes. The runs' rate maps, one per component, are
    padded to one count: here the inner-validation run without the first
    electrode's last cluster fits 13 components and the others 14, all
    padded to 14 (``n_padded_maps``). The electrodes' 9, 3 and 2 components
    are padded to the 12 requested in the starting statistics and in the
    final check of the marks, also where the E-step's batches split by component
    count (without the device statistics, or past the memory budget of one
    batch). A run of its own count would compile each rate-map call
    again."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods import sorted_spikes_glm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    if not device_statistics:
        monkeypatch.setattr(
            cpm._EMRun, "_device_sums_apply", lambda self, mixture: False
        )
    elif not one_batch:
        # One byte under the counts of 3 electrodes, 204 cells and 12 components.
        monkeypatch.setattr(cpm, "_CELL_ARRAY_BYTES", 3 * 204 * 12 * 8 - 1)
    kernels = [
        sorted_spikes_glm._newton_solve,
        cpm._expected_count,
        cpm._position_free_statistics_block,
        cpm._best_component_distance_block,
    ]
    if one_batch:  # these also take the shape of each batch
        kernels += [
            cpm._device_count_matrix,
            cpm._padded_batch_inputs,
            cpm._batch_log_rates,
        ]
    for kernel in kernels:
        kernel.clear_cache()
    _fit_separated_clusters((9, 3, 2), n_mark_components=12, em_validation_blocks=2)
    runs = list(dict.fromkeys(em_runs))
    assert all(run._device_statistics == device_statistics for run in runs)
    assert {len(run.batches) for run in runs} == {1 if one_batch else 3}
    # The case: the runs' own totals differ.
    assert sorted(len(run.coefficients) for run in runs) == [13, 14, 14]
    assert {run.cell_rates.shape[1] for run in runs} == {14}
    assert {run.n_padded_components for run in runs} == {12}
    assert {kernel.__name__: kernel._cache_size() for kernel in kernels} == {
        kernel.__name__: 1 for kernel in kernels
    }


@pytest.mark.parametrize(
    ("em_acceleration", "em_validation_blocks"),
    [(None, 2), ("squarem", 2), (None, 0)],
    ids=["plain", "squarem", "no validation"],
)
def test_refit_with_fewer_rate_maps_compiles_nothing(
    em_acceleration, em_validation_blocks, monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU), a refit whose EM runs fit 12 and
    13 rate maps compiles no program after a fit whose runs have 13 and 14:
    every run's maps are padded to 14 in every call that takes them, those
    at SQUAREM's extrapolated parameters included. Without validation runs,
    the first fit's one run has 14 maps, so no padding, and the refit's 13."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    # A program that an earlier test compiled would otherwise not be counted.
    jax.clear_caches()

    def fit(n_clusters):
        em_runs.clear()
        with count_compilations() as compiled:
            model = _fit_separated_clusters(
                n_clusters,
                n_mark_components=12,
                em_validation_blocks=em_validation_blocks,
                n_em_iterations=3,
                em_acceleration=em_acceleration,
            )
        # JAX 0.12 also compiles a trivial program per shape of a host array
        # it uploads, here the fit's returned coefficients.
        programs = [name for name in compiled if name != "jit(stage)"]
        return model, {len(run.coefficients) for run in em_runs}, programs

    # The case: other totals than the first fit's.
    assert fit((9, 3, 2))[1] == ({13, 14} if em_validation_blocks else {14})
    model, n_maps, compiled = fit((9, 2, 2))
    assert n_maps == ({12, 13} if em_validation_blocks else {13})
    if em_acceleration == "squarem":  # a steplength of 1 extrapolates nothing
        assert any(
            steplength > 1.0
            for run in model["em_diagnostics"]["validation_runs"]
            for steplength in run["squarem_steplengths"]
        )
    assert compiled == []


def test_refit_that_keeps_fewer_components_compiles_nothing(monkeypatch, em_runs):
    """On an accelerator (forced on the CPU), a refit whose electrodes keep at most
    7 components compiles no program after a fit that kept 9: the batches of
    both take the 12 requested. (Both have 13 rate maps in all; their padding
    has its own test.)"""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    # A program that an earlier test compiled would otherwise not be counted.
    jax.clear_caches()

    def fit(n_clusters):
        with count_compilations() as compiled:
            _fit_separated_clusters(
                n_clusters, n_mark_components=12, em_validation_blocks=2
            )
        kept = max(mixture.n_components for mixture in em_runs[-1].fitted)
        # As in the test above.
        return kept, [name for name in compiled if name != "jit(stage)"]

    assert fit((9, 2, 2))[0] == 9
    assert fit((7, 3, 3)) == (7, [])


def test_rate_maps_are_not_padded_on_the_cpu(monkeypatch, em_runs):
    """On the CPU every EM run keeps its own number of rate maps, so its
    float32 sums, and with them the fit, are those of the unpadded arrays."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    _fit_separated_clusters((9, 3, 2), n_mark_components=12, em_validation_blocks=2)
    runs = list(dict.fromkeys(em_runs))
    n_maps = [len(run.coefficients) for run in runs]
    assert sorted(n_maps) == [13, 14, 14]
    assert [run.cell_rates.shape[1] for run in runs] == n_maps


def test_padding_rate_maps_have_no_rate_at_extrapolated_parameters(
    monkeypatch, em_runs
):
    """SQUAREM scores the parameter vectors it extrapolates
    (``set_parameters``): there too the padding maps have rate 0 and the
    penalized log likelihood is the unpadded run's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "padded_tile_count", lambda n: -(-n // 8) * 8 + 8)
    _fit_separated_clusters((9, 3, 2), n_mark_components=12)
    run = em_runs[-1]
    n_maps = len(run.coefficients)
    vector = 0.99 * run.parameters()  # a new vector, as an extrapolation gives
    padded = run._e_step_at(vector)
    rates = np.asarray(run.cell_rates)
    assert rates.shape[1] == run.n_padded_maps == 24 > n_maps
    np.testing.assert_array_equal(rates[:, n_maps:], 0.0)

    run.n_padded_maps = n_maps
    own = run._e_step_at(vector.copy())
    assert run.cell_rates.shape[1] == n_maps
    np.testing.assert_allclose(padded, own, **FLOAT32_RELATIVE)


@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host statistics", "device statistics"]
)
def test_padding_rate_maps_change_nothing(
    device_statistics, monkeypatch, em_runs, rate_maps_solved_to_optimum
):
    """The padding maps that give the EM runs one count of rate maps are no
    part of the fit: they have no spikes and rate 0, so the expected
    count and the training and validation log likelihoods are those of the
    maps alone, as are the coefficients, their penalty, the parameter vector
    and the rate caps. Against the fit of unpadded runs, to float32 rounding
    (a sum over more maps rounds differently); the rate maps are compared at
    their optima."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    if not device_statistics:
        monkeypatch.setattr(
            cpm._EMRun, "_device_sums_apply", lambda self, mixture: False
        )
    # Every run padded well past the count they would share.
    monkeypatch.setattr(cpm, "padded_tile_count", lambda n: -(-n // 8) * 8 + 8)

    fit = partial(
        _fit_separated_clusters, (9, 3, 2), n_mark_components=12, em_validation_blocks=2
    )
    padded = fit()
    run = em_runs[-1]
    assert run._device_statistics == device_statistics
    n_maps = sum(m.n_components for m in run.fitted)
    assert run.cell_rates.shape[1] == run.n_padded_maps == 24
    np.testing.assert_array_equal(np.asarray(run.cell_rates)[:, n_maps:], 0.0)
    assert len(run.coefficients) == n_maps == 14
    assert run.parameters().size == n_maps * run.coefficients.shape[1] + sum(
        cpm._mixture_vector_size(mixture) for mixture in run.fitted
    )

    _own_rate_map_counts(monkeypatch)
    own = fit()
    assert em_runs[-1].cell_rates.shape[1] == n_maps
    _assert_same_fit(padded, own, float32_rounding=True)
    for key in ("n_iterations", "n_map_evaluations", "squarem_fallbacks"):
        assert padded["em_diagnostics"][key] == own["em_diagnostics"][key]
    np.testing.assert_allclose(
        np.log(np.concatenate(padded["rate_caps"])),
        np.log(np.concatenate(own["rate_caps"])),
        rtol=0.0,
        atol=SHARED_FIT_LOG_RATE_MAP_ATOL,
    )


def test_one_electrode_kernels_pad_to_the_tiles_where_they_exceed_the_request(
    monkeypatch, em_runs
):
    """Each tile starts a component of its own, so a tiled shank can have
    more components than requested: the device kernels of one electrode at a
    time (forced on the CPU) then pad to the tiles of the shank with the
    most, here 6 with one component requested."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    fitted = _fit_tiled_probes()
    assert [mixture.n_components for mixture in fitted["mark_mixtures"]] == [6, 4]
    assert em_runs[-1].n_padded_components == 6


def test_reml_prior_is_selected_without_the_padding_maps(monkeypatch, em_runs):
    """The smoothness prior is selected on the counts of the run's own rate
    maps, one row per component, without the zero rows that pad every run's
    maps to one count on an accelerator (forced on the CPU)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "padded_tile_count", lambda n: n + 5)
    selected_on = []

    def no_prior(prepared, environment, counts, log_rate_prior_std):
        selected_on.append(counts)

    monkeypatch.setattr(cpm.rate_map_prior, "select_log_rate_prior", no_prior)
    _fit_separated_clusters(
        (9, 3, 2),
        n_mark_components=12,
        em_validation_blocks=2,
        log_rate_smoothness_length="reml",
    )
    runs = list(dict.fromkeys(em_runs))
    assert [run.n_padded_maps for run in runs] == [19] * 3
    assert [len(counts) for counts in selected_on] == [
        len(run.coefficients) for run in runs
    ]
    assert all(np.all(counts.sum(axis=1) > 0.0) for counts in selected_on)


def test_refit_on_another_fold_shares_the_compiled_device_statistics_e_step(
    monkeypatch,
):
    """Fits of one recording with different held-out spans (folds) fit its
    electrodes different component counts, so the electrodes' padded
    component counts group them differently. A batch of the device-statistics
    E-step takes every component count, padded to its largest, so the
    second fit has the first's batches and compiles no E-step of its own."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    recordings = [
        _make_dense_probe_recording(
            n_channels=4, n_units=n_units, duration=30.0, seed=seed
        )
        for n_units, seed in ((3, 5), (5, 6), (2, 7))
    ]
    time = recordings[0]["position_time"]
    edges = np.linspace(time[0], time[-1], 4)

    def fit(fold):
        weights = np.ones(len(time))
        weights[(time >= edges[fold]) & (time < edges[fold + 1])] = 0.0
        return fit_clusterless_probe_mixture_encoding_model(
            time,
            recordings[0]["position"],
            [rec["spike_times"][0] for rec in recordings],
            [rec["spike_waveform_features"][0] for rec in recordings],
            recordings[0]["environment"],
            weights=weights,
            noise_covariances=[np.eye(4) * 25.0] * len(recordings),
            **{**_FIVE_EM_ITERATIONS, "n_mark_components": 6, "n_em_iterations": 1},
        )

    first = fit(0)
    compiled = cpm._batch_e_step_statistics._cache_size()
    second = fit(1)
    counts = [
        [mixture.n_components for mixture in fitted["mark_mixtures"]]
        for fitted in (first, second)
    ]
    # The case: batches of one padded component count (each count here is
    # its own) would hold different numbers of electrodes in the two fits.
    assert sorted(counts[0]) != sorted(counts[1])
    assert compiled > 0
    assert cpm._batch_e_step_statistics._cache_size() == compiled


def _fit_separated_clusters(n_clusters, **options):
    """Fit electrodes of ``n_clusters`` well-separated 4-channel clusters each.

    The first electrode's last cluster fires only in the first 10 s of the
    30 s, so an inner-validation run that holds that span out fits it one
    component fewer than the others: here 8 against 9.
    """
    base = _make_dense_probe_recording(n_channels=4, n_units=8, duration=30.0, seed=4)
    spike_times = base["spike_times"][0]
    rng = np.random.default_rng(0)
    marks = []
    for electrode, n in enumerate(n_clusters):
        centers = rng.uniform(40.0, 400.0, (n, 4))
        cluster = rng.integers(n, size=len(spike_times))
        if electrode == 0:
            cluster[(cluster == n - 1) & (spike_times > 10.0)] = 0
        marks.append(centers[cluster] + rng.normal(0.0, 5.0, (len(spike_times), 4)))
    return fit_clusterless_probe_mixture_encoding_model(
        base["position_time"],
        base["position"],
        [spike_times] * len(n_clusters),
        marks,
        base["environment"],
        noise_covariances=[np.eye(4) * 25.0] * len(n_clusters),
        **{**_FIVE_EM_ITERATIONS, "n_em_iterations": 1, **options},
    )


def _fit_tiled_probes(**options):
    """Fit a 32-contact and a 24-contact shank, tiled by 45 um neighborhoods.

    With one component requested, each active tile still starts one, so the
    shanks fit more than requested: 6 and 4 components here, in one batch
    signature (local supports of 10 of up to 32 channels).
    """
    recordings = [
        _make_dense_probe_recording(
            n_channels=n_channels, n_units=n_units, duration=30.0, seed=seed
        )
        for n_channels, n_units, seed in ((32, 8, 2), (24, 6, 3))
    ]
    return fit_clusterless_probe_mixture_encoding_model(
        recordings[0]["position_time"],
        recordings[0]["position"],
        [rec["spike_times"][0] for rec in recordings],
        [rec["spike_waveform_features"][0] for rec in recordings],
        recordings[0]["environment"],
        contact_positions=[rec["contact_positions"][0] for rec in recordings],
        noise_covariances=[np.eye(n) * 25.0 for n in (32, 24)],
        covariance_rank=None,
        neighborhood_radius=45.0,
        max_local_channels=None,
        **{
            **_FIVE_EM_ITERATIONS,
            "n_mark_components": 1,
            "n_em_iterations": 1,
            **options,
        },
    )


def test_device_statistics_batch_pads_to_the_requested_component_count(
    monkeypatch, em_runs
):
    """Every run's device-statistics batch takes the requested component count,
    not the largest that its fits kept: here 12, while the inner-validation
    runs keep 8 or 9 components on the first electrode, which would pad to 8
    and 10. The runs share one compiled E-step."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    started = {}
    start_batches = cpm._EMRun._start_batches

    def recording_start_batches(self, *args, **kwargs):
        started[id(self)] = max(mixture.n_components for mixture in self.fitted)
        return start_batches(self, *args, **kwargs)

    monkeypatch.setattr(cpm._EMRun, "_start_batches", recording_start_batches)
    cpm._batch_e_step_statistics.clear_cache()
    _fit_separated_clusters((9, 3, 2), n_mark_components=12, em_validation_blocks=2)
    runs = list(dict.fromkeys(em_runs))
    assert all(run._device_statistics for run in runs)
    # The case: the runs' own largest counts pad to different tile counts.
    assert sorted(started.values()) == [8, 9, 9]
    assert {batch.columns.shape for run in runs for batch in run.batches} == {(3, 12)}
    assert cpm._batch_e_step_statistics._cache_size() == 1


def test_electrode_padding_never_splits_a_batch(monkeypatch):
    """Nine electrodes, which pad to ten, share one batch where their own
    position-cell counts are exactly at the budget, and split by component count
    one byte under it."""
    import types

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    _, mixture = _small_probe_mixture(n_mark_components=3, covariance_rank=None)
    fits = [
        types.SimpleNamespace(marks_whitened=np.zeros((5, 12)), mixture=mixture)
    ] * 9
    run = types.SimpleNamespace(
        initial=fits,
        prepared=types.SimpleNamespace(n_position_cells=100),
        _init_kwargs={"n_mark_components": 8},
    )
    joined, split = (
        cpm._batch_signature(mixture, by_components=by_components)
        for by_components in (False, True)
    )
    own_bytes = 9 * 100 * 8 * np.dtype(np.float64).itemsize
    for budget, shared in ((own_bytes, True), (own_bytes - 1, False)):
        monkeypatch.setattr(cpm, "_CELL_ARRAY_BYTES", budget)
        shapes = cpm._shared_batch_shapes([run])
        assert (joined in shapes) == shared
        assert split in shapes
        assert {shape.n_electrodes for shape in shapes.values()} == {10}


def test_fits_of_nine_and_ten_electrodes_share_the_training_e_step(monkeypatch):
    """A batch of 9 electrodes takes 10, so a refit in which one more or one less
    electrode has spikes finds the training E-step compiled. (The validation
    E-step and the device M-step take the batch's own electrodes and compile
    again.)"""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    cpm._batch_e_step_statistics.clear_cache()
    for n_electrodes in (9, 10):
        _fit_full_support_electrodes(
            (4,) * n_electrodes,
            measured_noise=True,
            covariance_rank=None,
            spike_counts=(200,) * n_electrodes,
            n_em_iterations=1,
        )
        assert cpm._batch_e_step_statistics._cache_size() == 1


@pytest.mark.parametrize("over_budget", [False, True], ids=["at", "over"])
@pytest.mark.parametrize(
    ("case", "fitted", "n_components", "shared", "split"),
    [
        pytest.param(
            "clusters",
            [9, 3, 2],
            12,
            [((0, 1, 2), (3, 12))],
            [((0,), (1, 10)), ((1,), (1, 3)), ((2,), (1, 2))],
            id="11 requested",
        ),
        pytest.param(
            "tiles",
            [6, 4],
            6,
            [((0, 1), (2, 6))],
            [((0,), (1, 6)), ((1,), (1, 4))],
            id="tiles fit more than requested",
        ),
    ],
)
def test_device_statistics_batch_takes_every_component_count_within_the_cell_array_budget(
    case, fitted, n_components, shared, split, over_budget, monkeypatch
):
    """A device-statistics batch takes every component count only while its
    float64 position-cell counts, (electrodes, cells, components), fit
    within ``_CELL_ARRAY_BYTES``: one electrode of many components would pad
    every other electrode's counts to them. The components are the
    requested count rounded up to a tile count, or the largest fitted where
    tiles fit more than requested. At exactly the budget the electrodes
    share one batch of them, and one byte under it they split into one batch per
    padded component count, each of its own padded count: three electrodes
    of 9, 3 and 2 components at 11 requested (counted as 12), and two tiled
    shanks of 6 and 4 components at one requested (counted as 6). The fit
    stops once the run has laid out its batches."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    n_cells = 204
    shared_bytes = len(fitted) * n_cells * n_components * np.dtype(np.float64).itemsize
    monkeypatch.setattr(cpm, "_CELL_ARRAY_BYTES", shared_bytes - over_budget)
    started = []
    start_batches = cpm._EMRun._start_batches

    class BatchesStarted(Exception):
        pass

    def stop_after_start_batches(self, *args, **kwargs):
        start_batches(self, *args, **kwargs)
        started.append(self)
        raise BatchesStarted

    monkeypatch.setattr(cpm._EMRun, "_start_batches", stop_after_start_batches)
    fit = (
        partial(_fit_separated_clusters, (9, 3, 2), n_mark_components=11)
        if case == "clusters"
        else _fit_tiled_probes
    )
    with pytest.raises(BatchesStarted):
        fit()
    (run,) = started
    assert run._device_statistics
    assert run.prepared.n_position_cells == n_cells
    assert [mixture.n_components for mixture in run.fitted] == fitted
    batches = [(batch.fit_indices, batch.columns.shape) for batch in run.batches]
    assert sorted(batches) == (split if over_budget else shared)


@pytest.mark.parametrize(
    "case",
    [
        "electrodes of a batch apart",
        "a signature missing from a validation run",
        "component counts in one batch",
        "component counts over the budget",
    ],
)
def test_device_statistics_fit_matches_the_host_fit_across_batch_layouts(
    case, monkeypatch, em_runs
):
    """The device-statistics fit (forced on the CPU) is the host-M-step fit
    to within float32 rounding (the batched E-step scores components on every
    channel by the channel-pair products) whatever its batches: a batch whose electrodes
    are not neighbours in the fit (8, 4 and 7 channels: the first and last
    share a batch), a batch signature that an inner-validation run does not
    fit (the 4-channel electrode's 250 spikes all fall in one validation
    fold), and electrodes of 9, 3 and 2 components sharing one batch with
    inner validation, or split over the per-cell budget."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    if case == "component counts over the budget":
        monkeypatch.setattr(cpm, "_CELL_ARRAY_BYTES", 3 * 204 * 12 * 8 - 1)

    def fit():
        if case == "electrodes of a batch apart":
            return _fit_full_support_electrodes(
                (8, 4, 7), measured_noise=True, covariance_rank=None
            )
        if case == "a signature missing from a validation run":
            return _fit_full_support_electrodes(
                (8, 4),
                measured_noise=True,
                covariance_rank=None,
                spike_counts=(None, 250),
                em_validation_blocks=2,
            )
        return _fit_separated_clusters(
            (9, 3, 2), n_mark_components=12, n_em_iterations=2, em_validation_blocks=2
        )

    fits = {}
    for device in (False, True):
        monkeypatch.setattr(
            cpm, "_default_device_is_accelerator", lambda device=device: device
        )
        first_run = len(em_runs)
        fits[device] = fit()
        runs = list(dict.fromkeys(em_runs[first_run:]))
        assert all(run._device_statistics == device for run in runs)
    batches = [[batch.fit_indices for batch in run.batches] for run in runs]
    expected = {
        "electrodes of a batch apart": [[(0, 2), (1,)]],
        "a signature missing from a validation run": [[(0,)], [(0,), (1,)]],
        "component counts in one batch": [[(0, 1, 2)]],
        "component counts over the budget": [[(0,), (1,), (2,)]],
    }[case]
    # Each run's batches; the runs of the cases with validation differ only
    # where an electrode is missing from one.
    assert {tuple(sorted(run_batches)) for run_batches in batches} == {
        tuple(run_batches) for run_batches in expected
    }
    _assert_same_fit(fits[True], fits[False], float32_rounding=True)


def _fit_full_support_electrodes(
    channels, *, measured_noise, covariance_rank, spike_counts=None, **options
):
    """Fit Gaussian components spanning every channel of electrodes of ``channels``.

    One simulated shank per entry, without contact positions, so every
    component spans its electrode's channels; with ``measured_noise``, the
    marks are whitened by a measured noise covariance. ``spike_counts``
    keeps each electrode's first spikes only, all where None.
    """
    recordings = [
        _make_dense_probe_recording(
            n_channels=n_channels, n_units=4, duration=30.0, seed=4
        )
        for n_channels in channels
    ]
    kept = [slice(n) for n in spike_counts or [None] * len(channels)]
    settings = {
        "noise_covariances": [
            np.eye(n) * 25.0 if measured_noise else None for n in channels
        ],
        "covariance_rank": covariance_rank,
        **_FIVE_EM_ITERATIONS,
        **options,
    }
    with warnings.catch_warnings():
        # Unmeasured noise on more than 4 channels is the point of one case.
        warnings.simplefilter("ignore", ParameterWarning)
        return fit_clusterless_probe_mixture_encoding_model(
            recordings[0]["position_time"],
            recordings[0]["position"],
            [rec["spike_times"][0][k] for rec, k in zip(recordings, kept, strict=True)],
            [
                rec["spike_waveform_features"][0][k]
                for rec, k in zip(recordings, kept, strict=True)
            ],
            recordings[0]["environment"],
            **settings,
        )


@pytest.mark.parametrize("n_em_iterations", [0, 2])
def test_numpy_integer_options_fit_as_python_integers(n_em_iterations):
    """The options that count something accept NumPy integers, as a parameter
    grid holds them."""
    options = {
        "n_mark_components": 4,
        "mark_fit_max_spikes": 500,
        "mark_max_iter": 20,
        "covariance_rank": 2,
        "max_local_channels": 8,
        "n_em_iterations": n_em_iterations,
        "em_glm_steps": 3,
        "em_patience": 2,
        "em_validation_blocks": 2,
        "em_validation_runs": 1,
    }
    rec = _make_dense_probe_recording(n_channels=12, n_units=4, duration=12.0, seed=2)

    def fit(options):
        with warnings.catch_warnings():
            # The noise is not measured, on more than 4 channels.
            warnings.simplefilter("ignore", ParameterWarning)
            return fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                rec["spike_waveform_features"],
                rec["environment"],
                contact_positions=rec["contact_positions"],
                disable_progress_bar=True,
                **options,
            )

    expected = fit(options)
    actual = fit({name: np.int64(value) for name, value in options.items()})
    np.testing.assert_array_equal(
        actual["rate_coefficients"][0], expected["rate_coefficients"][0]
    )
    np.testing.assert_array_equal(
        actual["mark_mixtures"][0].means, expected["mark_mixtures"][0].means
    )


@pytest.mark.parametrize(
    "em_validation_blocks", [0, 2], ids=["no validation", "inner validation"]
)
@pytest.mark.parametrize(
    ("measured_noise", "covariance_rank"),
    [(True, None), (False, None), (False, 2)],
    ids=["measured noise", "fitted noise", "two factors"],
)
@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host M-step", "device sums"]
)
def test_fit_of_full_support_electrodes_of_different_channel_counts_matches_each_alone(
    device_statistics,
    measured_noise,
    covariance_rank,
    em_validation_blocks,
    monkeypatch,
    em_runs,
    rate_maps_solved_to_optimum,
    rate_map_counts,
):
    """Electrodes of 8 and 7 channels whose components span every channel
    form one batch of 8 channels, the narrower one's components spanning the
    padding channel in a padding slot. After five EM iterations the fit is
    the one in which nothing is padded, each electrode in a batch of its
    own channels, to within float32 rounding of each array's largest value:
    with the host mark M-step on the responsibilities, and with the
    E-step's device sums (forced on the CPU) and, for full covariances, the
    device mark M-step, whose mixtures the host reads back on each
    electrode's own channels; two factors are fitted on the host from the
    device sums, without the padding slot's. The variance floor binds at 1
    with measured noise and at ``mark_reg_covar`` without. With inner
    validation, both electrodes' held-out spikes are scored in one batch,
    and the validation log likelihoods match too.

    The rate maps are compared at their optima
    (``rate_maps_solved_to_optimum``): with the default gradient tolerance
    a map can stop up to 2.8e-4 in log rate short of its optimum on an
    A100, whichever side of the tolerance float32 rounding puts it, which
    is more than the padding moves it. The counts they are fitted to are
    compared directly."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm, "_default_device_is_accelerator", lambda: device_statistics
    )
    options = {
        "measured_noise": measured_noise,
        "covariance_rank": covariance_rank,
        "em_validation_blocks": em_validation_blocks,
    }
    full_rank = covariance_rank is None
    shared = _fit_full_support_electrodes((8, 7), **options)
    n_shared_fits = len(rate_map_counts)
    run = em_runs[-1]
    assert run._device_statistics == device_statistics
    assert run._device_mark_m_step == (device_statistics and full_rank)
    assert len(run.batches) == 1
    assert run.batches[0].n_channels == 8
    assert run._on_device().full_rank_scoring == [(full_rank, full_rank)]
    assert [m.n_channels for m in shared["mark_mixtures"]] == [8, 7]
    assert [m.all_full_support for m in shared["mark_mixtures"]] == [True, True]
    assert [m.local_width for m in shared["mark_mixtures"]] == [8, 7]
    assert any(
        batch.validation is not None and len(batch.fit_indices) == 2
        for em_run in em_runs
        for batch in em_run.batches
    ) == bool(em_validation_blocks)

    monkeypatch.setattr(
        cpm, "_shared_channel_count", lambda mixture: mixture.n_channels
    )
    separate = _fit_full_support_electrodes((8, 7), **options)
    assert [batch.n_channels for batch in em_runs[-1].batches] == [8, 7]
    _assert_same_rate_map_inputs(
        rate_map_counts[:n_shared_fits], rate_map_counts[n_shared_fits:]
    )

    validation_trace = shared["em_diagnostics"]["validation_log_likelihood"]
    assert bool(validation_trace) == bool(em_validation_blocks)
    _assert_same_fit(shared, separate, float32_rounding=True)


# The initial fit of the far constant marks' component stops at max_iter.
@pytest.mark.filterwarnings("ignore:The mark mixture fit did not converge")
@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host M-step", "device M-step"]
)
def test_mark_m_step_keeps_components_normalized_when_a_scatter_rounds_indefinite(
    device_statistics, monkeypatch, em_runs
):
    """Electrodes of 3 and 4 channels, in one batch of 4 channels, each with
    four clusters of 100 spikes of one constant mark (-3e7, -2e7, 2e7 or
    3e7 on every channel) beside five clusters near 0, fit without measured
    noise (``mark_reg_covar`` 2). Taken in one pass about the spikes'
    weighted mean, a constant component's scatter rounds to an indefinite
    matrix (eigenvalues down to about -1 on the CPU) in place of zero;
    four such components make it likely that one of the 3-channel
    electrode's rounds below what the padding slot was shifted to (it did
    with JAX 0.9.0 and 0.12.1 on one CPU). Whatever the rounding, every
    component's basis must be orthonormal on its support, one column per
    channel, so the Gaussian the E-step evaluates, with precision
    ``I - Q Q^T + Q diag(1 / lam) Q^T`` in noise units and log normalizer
    ``-sum(log lam) / 2`` there, integrates to 1: with the host mark M-step
    and with the device one (forced on the CPU), which once kept the
    3-channel electrode's padding slot in place of the direction of its
    most negative eigenvalue (column norms 1, 1, 0; integral 0.7071)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm, "_default_device_is_accelerator", lambda: device_statistics
    )
    n_far, far_marks = 100, np.array([-3e7, -2e7, 2e7, 3e7])
    recordings = [
        _make_dense_probe_recording(n_channels=n, n_units=4, duration=30.0, seed=4)
        for n in (3, 4)
    ]
    times, marks = [], []
    for seed, rec in enumerate(recordings):
        spike_times = rec["spike_times"][0]
        n_spikes, n_channels = rec["spike_waveform_features"][0].shape
        rng = np.random.default_rng(seed)
        centers = rng.uniform(-300.0, 300.0, (5, n_channels))
        near = centers[np.arange(n_spikes) % 5] + 5.0 * rng.normal(
            size=(n_spikes, n_channels)
        )
        all_times = np.concatenate(
            [
                spike_times,
                np.linspace(spike_times[0], spike_times[-1], n_far * len(far_marks)),
            ]
        )
        order = np.argsort(all_times, kind="stable")
        times.append(all_times[order])
        marks.append(
            np.concatenate(
                [near, np.repeat(far_marks, n_far)[:, None] * np.ones(n_channels)]
            )[order]
        )
    model = fit_clusterless_probe_mixture_encoding_model(
        recordings[0]["position_time"],
        recordings[0]["position"],
        times,
        marks,
        recordings[0]["environment"],
        noise_covariances=None,
        mark_reg_covar=2.0,
        n_mark_components=8,
        n_em_iterations=5,
        em_validation_blocks=0,
        disable_progress_bar=True,
    )
    run = em_runs[-1]
    assert run._device_mark_m_step == device_statistics
    assert [batch.n_channels for batch in run.batches] == [4]

    for mixture in model["mark_mixtures"]:
        assert mixture.all_full_support
        assert mixture.basis.shape[-1] == mixture.n_channels
        for k in range(mixture.n_components):
            basis = mixture.basis[k][mixture.support_mask[k]]
            np.testing.assert_allclose(
                np.linalg.norm(basis, axis=0), 1.0, **FLOAT64_ROUNDING
            )
            precision = (
                np.eye(len(basis))
                - basis @ basis.T
                + (basis / mixture.basis_variances[k]) @ basis.T
            )
            log_integral = -0.5 * (
                np.linalg.slogdet(precision)[1]
                + np.sum(np.log(mixture.basis_variances[k]))
            )
            np.testing.assert_allclose(log_integral, 0.0, **LOG_DETERMINANT_TOLERANCE)


def test_training_e_steps_of_electrodes_of_different_sizes_share_one_compiled_call(
    monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU) with the host mark M-step on the
    responsibilities, electrodes whose spikes fill different numbers of
    E-step blocks (here blocks of 64 spikes: 4 to 16 on the device in the
    runs) are scored in the runs' largest count, so every training E-step
    of the fit, the inner-validation runs' included, is one compiled call
    per electrode; the spikes stay on the device in their own blocks. The
    blocks past an electrode's own are not scored, so the fit is the one
    with each electrode's own block count, exactly."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm._EMRun, "_device_sums_apply", lambda self, mixture: False)
    options = {
        "measured_noise": True,
        "covariance_rank": None,
        "spike_counts": (None, 250),
        "em_validation_blocks": 2,
    }
    cpm._electrode_e_step.clear_cache()
    shared = _fit_full_support_electrodes((8, 7), **options)
    assert cpm._electrode_e_step._cache_size() == 1
    assert {em_run.training_blocks for em_run in em_runs} == {16}
    own_counts = {
        spikes.marks.shape[0] for em_run in em_runs for spikes in em_run._spikes
    }
    assert own_counts == {4, 8, 16}

    # Each electrode in its own block count, as before they were shared.
    monkeypatch.setattr(cpm, "_blocks_padded_to", lambda spikes, n_blocks: spikes)
    cpm._electrode_e_step.clear_cache()
    own = _fit_full_support_electrodes((8, 7), **options)
    assert cpm._electrode_e_step._cache_size() > 1

    _assert_same_fit(shared, own)


@pytest.mark.parametrize(
    ("channels", "first_electrode_blocks"),
    [((8, 7), (10, 20)), ((7, 8), (11, 21))],
    ids=["widest electrode in every run", "widest electrode held out"],
)
def test_device_statistics_e_steps_of_every_run_share_one_compiled_call(
    channels, first_electrode_blocks, monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU) with the M-step's statistics on
    the device, each training E-step is one call over the batch, and every
    run's batch of one signature takes the runs' most electrodes and blocks
    and their widest electrode's channels (``batch_shapes``), so every
    training E-step of the fit, the inner-validation runs' included, is one
    compiled call. Here (blocks of 32 spikes) the second electrode's 250
    spikes all fall in one validation fold, so one validation run fits the
    first electrode alone, and the others both, the second in 8 blocks (the
    first's blocks: 10, 10 and 20 of 8 channels, 11, 11 and 21 of 7): on
    their own the runs would take 1 or 2 electrodes and 16 or 32 blocks,
    and where the second electrode is the wider, 7 or 8 channels. The
    padding blocks are not scored, so the fit is the one in which each
    run's batch has its own blocks, exactly. (Padding electrodes are not
    scored either, but on JAX 0.12.1's CPU a batch of one electrode
    compiles to other roundings than the same electrode padded to two.)"""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 32)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    options = {
        "measured_noise": True,
        "covariance_rank": None,
        "spike_counts": (None, 250),
        "em_validation_blocks": 2,
    }
    cpm._batch_e_step_statistics.clear_cache()
    shared = _fit_full_support_electrodes(channels, **options)
    assert cpm._batch_e_step_statistics._cache_size() == 1
    runs = list(dict.fromkeys(em_runs))
    assert all(run._device_statistics for run in runs)
    assert sorted(
        tuple(layout.n_blocks) for run in runs for layout in run._layouts
    ) == [
        (first_electrode_blocks[0],),
        (first_electrode_blocks[0], 8),
        (first_electrode_blocks[1], 8),
    ]
    assert {
        (spikes.marks.shape, spikes.pivot.shape)
        for run in runs
        for spikes, _ in run._training_batches
    } == {((32, 32, 8), (2, 8))}

    # Each run's batch of its own blocks.
    statistics_batch = cpm._device_statistics_batch

    def own_shape(electrodes, events, sample_cells, n_cells, shape, *rest):
        layout = cpm._batch_layout([len(values[0]) for values in electrodes])
        own = shape._replace(n_blocks=sum(layout.n_blocks), block=layout.block)
        return statistics_batch(electrodes, events, sample_cells, n_cells, own, *rest)

    monkeypatch.setattr(cpm, "_device_statistics_batch", own_shape)
    cpm._batch_e_step_statistics.clear_cache()
    own = _fit_full_support_electrodes(channels, **options)
    assert cpm._batch_e_step_statistics._cache_size() > 1
    _assert_same_fit(shared, own)


@pytest.mark.parametrize(
    ("n_blocks", "n_total"),
    [(1, 1), (3, 4), (9, 16), (16, 16), (17, 32), (33, 48)],
)
def test_device_statistics_batch_pads_few_blocks_to_a_power_of_two(
    n_blocks, n_total, patch_and_retrace
):
    """A batch of fewer than 16 filled blocks (``_E_STEP_CHUNK``) holds the
    next power of two of them, not 16: the E-step scores a chunk of up to
    16 blocks at once, so one filled block in 16 would take 16 blocks'
    workspace. Larger batches take 16 times a quarter-octave count (33
    blocks take 48, where a power of two would be 64). Every chunk the
    E-step takes (a power of two up to 16) divides both."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    block, n_cells = 8, 5
    patch_and_retrace(cpm, "_E_STEP_BLOCK", block)
    electrodes, mixtures = _batch_electrodes(
        np.random.default_rng(0), (n_blocks * block,), n_cells
    )
    spikes, count_layout, *_ = _statistics_batch(
        electrodes, mixtures, n_components=4, n_cells=n_cells
    )
    assert spikes.marks.shape == (n_total, block, 6)
    assert count_layout.order.shape == (n_total, 2 * block)
    assert int(spikes.n_filled) == n_blocks


@pytest.mark.parametrize(
    ("n_electrodes", "n_blocks"), [(1, 4), (2, 3)], ids=["electrodes", "blocks"]
)
def test_device_statistics_batch_rejects_more_than_its_shape(
    n_electrodes, n_blocks, patch_and_retrace
):
    """A batch whose electrodes, or their blocks, are more than its shape's
    is refused: here two electrodes of 16 spikes in blocks of 8 rows, four
    blocks, against a shape of one electrode or of three blocks."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    patch_and_retrace(cpm, "_E_STEP_BLOCK", 8)
    electrodes, mixtures = _batch_electrodes(np.random.default_rng(0), (16, 16), 5)
    with pytest.raises(ValueError, match="do not fit a batch"):
        _statistics_batch(
            electrodes,
            mixtures,
            n_components=4,
            n_cells=5,
            n_electrodes=n_electrodes,
            n_blocks=n_blocks,
        )


def test_default_device_is_accelerator_follows_jax_default_device():
    """The probe mixture's route follows ``jax.default_device``: the CPU
    under the CPU device, wherever the test runs, and an accelerator under
    each accelerator device the host has. It is read from the
    configuration, not from a new array (no transfer): the initial fits ask
    it from worker threads before they take their turn on the accelerator,
    where device work from another thread invalidates a CUDA graph
    capture."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    devices = [jax.devices("cpu")[0], *jax.devices()]
    with jax.transfer_guard("disallow"):
        cpm._default_device_is_accelerator()
        for device in devices:
            with jax.default_device(device):
                assert cpm._default_device_is_accelerator() == (
                    device.platform != "cpu"
                )


@pytest.mark.parametrize(
    ("backend", "accelerator"),
    [("cpu", True), ("gpu", False)],
    ids=["accelerator device, CPU backend", "CPU device, GPU backend"],
)
def test_initial_fits_and_stationarity_check_follow_the_default_device(
    backend, accelerator, monkeypatch, use_backend
):
    """The initial mark fits run at most ``_ACCELERATOR_INITIAL_FITS`` at
    once, and the mark-stationarity check takes its distances on the device,
    where the fit's arrays go to an accelerator
    (``_default_device_is_accelerator``, replaced here so the check runs on
    any host), whatever the default backend."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    use_backend(backend)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: accelerator)
    workers, distances = [], []
    map_in_threads = cpm._map_in_threads

    def recorded_map(function, *iterables, max_workers=None):
        workers.append(max_workers)
        return map_in_threads(function, *iterables, max_workers=max_workers)

    check = cpm.warn_on_transient_mark_blocks

    def recorded_check(*args, distance, **kwargs):
        # The device distance comes with its padded component count bound.
        distances.append(getattr(distance, "func", distance))
        return check(*args, distance=distance, **kwargs)

    monkeypatch.setattr(cpm, "_map_in_threads", recorded_map)
    monkeypatch.setattr(cpm, "warn_on_transient_mark_blocks", recorded_check)
    _fit_full_support_electrodes(
        (4,), measured_noise=True, covariance_rank=None, n_em_iterations=1
    )
    assert (cpm._ACCELERATOR_INITIAL_FITS in workers) == accelerator
    assert distances == [
        cpm._best_component_distance_device
        if accelerator
        else cpm._best_component_distance
    ]


def test_device_statistics_runs_share_the_block_rows_of_their_largest_electrode(
    monkeypatch, em_runs
):
    """Every run's batch of one signature takes the rows per E-step block of
    the runs' largest electrode of it (``batch_shapes``), and its block count
    in those rows, so the runs share one compiled call also where their own
    largest electrodes round to different rows: here the inner-validation
    runs' largest electrodes (330 and 332 spikes) would take blocks of 512
    rows, and the full run's (662) blocks of 1,024."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    cpm._batch_e_step_statistics.clear_cache()
    _fit_full_support_electrodes(
        (8, 7),
        measured_noise=True,
        covariance_rank=None,
        em_validation_blocks=2,
        n_em_iterations=1,
    )
    runs = list(dict.fromkeys(em_runs))
    assert all(run._device_statistics for run in runs)
    layouts = [layout for run in runs for layout in run._layouts]
    assert sorted(cpm._batch_block(layout.n_spikes) for layout in layouts) == [
        512,
        512,
        1024,
    ]
    assert {layout.block for layout in layouts} == {1024}
    assert {
        spikes.marks.shape for run in runs for spikes, _ in run._training_batches
    } == {(2, 1024, 8)}
    assert cpm._batch_e_step_statistics._cache_size() == 1


def test_device_statistics_batch_of_mixed_density_forms_takes_the_woodbury_densities(
    monkeypatch, em_runs
):
    """A batch whose electrodes would be scored by different density forms
    (``_full_rank_scoring`` patched: the first by the full-rank densities,
    the second by the Woodbury ones) takes the Woodbury densities for every
    block of the device-statistics E-step, and its fit is the host-M-step
    fit, which scores each electrode by its own form, to within float32
    rounding: the two forms are the same densities, rounded differently."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm._EMRun,
        "_full_rank_scoring",
        lambda self, orthonormal: [(True, False) for _ in self.batches],
    )
    options = {"measured_noise": True, "covariance_rank": None}
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = _fit_full_support_electrodes((8, 7), **options)
    assert not em_runs[-1]._device_statistics

    full_rank = []
    e_step = cpm._batch_e_step_statistics

    def recorded(*args, **kwargs):
        full_rank.append(kwargs["full_rank"])
        return e_step(*args, **kwargs)

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_batch_e_step_statistics", recorded)
    device = _fit_full_support_electrodes((8, 7), **options)
    run = em_runs[-1]
    assert run._device_statistics
    assert [len(batch.fit_indices) for batch in run.batches] == [2]
    assert full_rank
    assert not any(full_rank)
    _assert_same_fit(device, host, float32_rounding=True)


def test_cpu_training_e_steps_score_each_electrode_in_its_own_blocks(
    monkeypatch, em_runs
):
    """On the CPU, where each E-step's responsibilities come back to the
    host, an electrode is scored in its own E-step blocks (here blocks of
    64 spikes: 4 to 16 in the runs), not padded to the runs' largest count:
    its outputs would otherwise be allocated at that count on every
    E-step. (The fit is the padded one exactly: the host M-step case of
    ``test_training_e_steps_of_electrodes_of_different_sizes_share_one_compiled_call``,
    whose unpadded fit takes the same path as this one.)"""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    e_step = cpm._electrode_e_step
    blocks = []

    def recording_e_step(spikes, *args, **kwargs):
        output = e_step(spikes, *args, **kwargs)
        blocks.append((spikes.marks.shape[0], *(side.shape[0] for side in output[2:4])))
        return output

    monkeypatch.setattr(cpm, "_electrode_e_step", recording_e_step)
    options = {
        "measured_noise": True,
        "covariance_rank": None,
        "spike_counts": (None, 250),
        "em_validation_blocks": 2,
    }
    # The route follows the default device, so make it the CPU wherever the
    # test runs.
    with jax.default_device(jax.devices("cpu")[0]):
        _fit_full_support_electrodes((8, 7), **options)
    assert not any(em_run._device_statistics for em_run in em_runs)
    assert {em_run.training_blocks for em_run in em_runs} == {16}
    own_counts = {
        spikes.marks.shape[0] for em_run in em_runs for spikes in em_run._spikes
    }
    assert own_counts == {4, 8, 16}
    # Every call's spikes and both sides' responsibilities in its own blocks.
    assert set(blocks) == {(n, n, n) for n in own_counts}


class TestNestedLimitAndJointEM:
    """Exact nested limit against mark GLM, EM monotonicity, and overlapping units."""

    def test_iter0_full_rank_no_geometry_matches_clusterless_mark_glm(self):
        env, time, pos, spikes, marks = _make_overlapping_marks_recording(seed=1)
        ref = fit_mark_references(marks, kernel_scale=1.0)
        mark_glm = fit_clusterless_mark_glm_encoding_model(
            time,
            pos,
            spikes,
            marks,
            env,
            n_mark_components=8,
            mark_reg_covar=1.0,
            disable_progress_bar=True,
        )
        probe_mix = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            spikes,
            marks,
            env,
            n_mark_components=8,
            mark_reg_covar=1.0,
            covariance_rank=None,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        edges = time_edges_from_centers(time[:500])
        for is_local in (False, True):
            ll_glm = np.asarray(
                predict_clusterless_mark_glm_log_likelihood(
                    time[:500],
                    pos[:500],
                    spikes,
                    marks,
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=is_local,
                    **mark_glm,
                )
            )
            ll_probe = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    time[:500],
                    pos[:500],
                    spikes,
                    marks,
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=is_local,
                    **probe_mix,
                )
            )
            np.testing.assert_allclose(ll_probe, ll_glm, **FLOAT32_ROUNDING)

    @pytest.mark.parametrize("use_geometry", [False, True])
    @pytest.mark.parametrize("use_noise_cov", [False, True])
    def test_generalized_em_objective_is_monotone(self, use_geometry, use_noise_cov):
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        contact_positions = rec["contact_positions"] if use_geometry else None
        noise_covariances = [np.eye(12) * 25.0] if use_noise_cov else None
        model = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=contact_positions,
            noise_covariances=noise_covariances,
            n_mark_components=6,
            covariance_rank=3,
            max_local_channels=8,
            n_em_iterations=8,
            em_validation_blocks=0,
            em_tol=-np.inf,
            disable_progress_bar=True,
        )
        trace = model["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) >= 2
        diffs = np.diff(trace)
        assert np.all(diffs >= -1e-4), f"Non-monotone EM trace: {trace}"

    def test_em_objective_is_monotone_on_local_supports_with_background_share(self):
        """Full-rank components on local supports, with measured noise, so the
        background ``beta q(m)`` takes a large share of the spikes at the first
        E-step and the silent-channel background mean must leave it out."""
        model = _fit_local_support_probe()
        assert not model["mark_mixtures"][0].all_full_support
        trace = model["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) == 6
        assert np.all(np.diff(trace) >= -1e-4), f"Non-monotone EM trace: {trace}"

    @pytest.mark.parametrize("rate_map_basis", ["spline", "eigenmodes"])
    def test_em_with_smoothness_prior_is_monotone_and_penalized(
        self, rate_map_basis, em_runs
    ):
        """The warm-started EM refits take the smoothness prior, and the EM
        objective subtracts it, so generalized EM stays monotone.

        The objective's penalty is measured, not recomputed: at the fit's final
        coefficients, doubling the penalty matrix lowers the recorded objective
        by exactly one more ``sum_k beta_k^T P beta_k`` per spike weight. An
        objective that left the prior out, or used the ridge instead, would not
        move.
        """
        from dataclasses import replace

        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )

        def fit(**kwargs):
            return fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                rec["spike_waveform_features"],
                rec["environment"],
                n_mark_components=6,
                covariance_rank=3,
                max_local_channels=8,
                n_em_iterations=8,
                em_validation_blocks=0,
                em_tol=-np.inf,
                rate_map_basis=rate_map_basis,
                disable_progress_bar=True,
                **kwargs,
            )

        ridge = fit()
        smooth = fit(log_rate_smoothness_length=30.0)

        trace = smooth["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) == 9
        assert np.all(np.diff(trace) >= -1e-4), f"Non-monotone EM trace: {trace}"

        run = em_runs[-1]
        penalty_matrix = run.prepared.penalty_matrix
        assert penalty_matrix is not None
        beta = np.asarray(run.coefficients, dtype=np.float64)
        quadratic_form = float(np.einsum("kp,pq,kq->", beta, penalty_matrix, beta))
        assert quadratic_form > 0.0
        run.evaluate()
        objective = run.train_log_likelihood[-1]
        run.prepared = replace(run.prepared, penalty_matrix=2.0 * penalty_matrix)
        # evaluate reuses the E-step done at these parameters, whose objective
        # holds the old penalty: rerun it.
        run._e_step()
        run.evaluate()
        drop = objective - run.train_log_likelihood[-1]
        np.testing.assert_allclose(
            drop, quadratic_form / max(run.total_spike_weight, 1.0), **FLOAT64_RELATIVE
        )

        smooth_coef = np.asarray(smooth["rate_coefficients"][0])
        ridge_coef = np.asarray(ridge["rate_coefficients"][0])
        assert (
            smooth_coef.shape != ridge_coef.shape
            or np.max(np.abs(smooth_coef - ridge_coef)) > 1e-2
        )

    @pytest.mark.parametrize("device_statistics", [False, True])
    def test_early_stop_ends_on_an_e_step_at_the_converged_rate_maps(
        self, device_statistics, em_runs, monkeypatch
    ):
        """When the training gain stops EM before its last iteration (no
        inner validation), the rate maps are solved to full GLM convergence
        and the E-step is redone at them: the trace's last entry is the
        returned model's objective, with one entry per iteration, and the
        component masses that decide pruning come from that E-step. With the
        M-step statistics on the host or on the device (either forced, whatever
        the device)."""
        from non_local_detector.likelihoods import clusterless_probe_mixture

        monkeypatch.setattr(
            clusterless_probe_mixture,
            "_default_device_is_accelerator",
            lambda: device_statistics,
        )
        env, time, position, spike_times, marks = _make_overlapping_marks_recording()
        model = fit_clusterless_probe_mixture_encoding_model(
            time,
            position,
            spike_times,
            marks,
            env,
            n_mark_components=2,
            covariance_rank=None,
            n_em_iterations=5,
            em_validation_blocks=0,
            em_tol=np.inf,  # any gain is below it: stop after the first iteration
            em_glm_steps=1,
            disable_progress_bar=True,
        )
        diagnostics = model["em_diagnostics"]
        assert diagnostics["n_iterations"] == 1
        trace = diagnostics["train_log_likelihood"]
        assert len(trace) == 2
        assert len(diagnostics["train_seconds"]) == 2

        run = em_runs[-1]
        assert run._device_statistics == device_statistics
        # The host keeps the whitened marks only for its own mark M-step.
        assert len(run._marks_whitened) == (0 if device_statistics else 1)
        masses = run.component_mass(0)
        run._e_step()
        objective = run._penalized_log_likelihood() / run.total_spike_weight
        assert trace[-1] == objective
        np.testing.assert_array_equal(masses, run.component_mass(0))
        # Solving the rate maps cannot lower the generalized-EM objective.
        assert trace[-1] >= trace[0]

    def test_validation_runs_are_released_before_the_full_run_starts(self, monkeypatch):
        """The inner validation runs are gone (with their spikes on the host
        and the device) when the full-data run's spikes are set up, so the
        full-data run does not add to the validation runs' memory."""
        import weakref

        from non_local_detector.likelihoods import clusterless_probe_mixture

        validation_runs = []
        alive_at_full_start = []
        start = clusterless_probe_mixture._EMRun.start

        def recording_start(run, *args):
            if run._validation is None:
                alive_at_full_start.append(
                    sum(reference() is not None for reference in validation_runs)
                )
            else:
                validation_runs.append(weakref.ref(run))
            start(run, *args)

        monkeypatch.setattr(clusterless_probe_mixture._EMRun, "start", recording_start)
        env, time, position, spike_times, marks = _make_overlapping_marks_recording()
        model = fit_clusterless_probe_mixture_encoding_model(
            time,
            position,
            spike_times,
            marks,
            env,
            n_mark_components=2,
            n_em_iterations=2,
            em_validation_blocks=2,
            disable_progress_bar=True,
        )
        assert len(validation_runs) == 2
        assert alive_at_full_start == [0]
        assert len(model["em_diagnostics"]["validation_runs"]) == 2

    @pytest.mark.parametrize("rate_map_basis", ["spline", "eigenmodes"])
    def test_em_with_reml_prior_selects_once_and_stays_monotone(
        self, rate_map_basis, monkeypatch, em_runs
    ):
        """``log_rate_smoothness_length="reml"`` selects the prior once, on the
        iteration-0 rate maps, and keeps it through EM: the EM objective is
        then fixed, so it stays monotone, and every refit uses the selected
        penalty."""
        from non_local_detector.likelihoods import rate_map_prior

        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        selections = []
        select = rate_map_prior.select_log_rate_prior

        def recorded(*args, **kwargs):
            selections.append(select(*args, **kwargs))
            return selections[-1]

        monkeypatch.setattr(rate_map_prior, "select_log_rate_prior", recorded)
        model = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            n_mark_components=6,
            covariance_rank=3,
            max_local_channels=8,
            n_em_iterations=8,
            em_validation_blocks=0,
            em_tol=-np.inf,
            rate_map_basis=rate_map_basis,
            log_rate_smoothness_length="reml",
            disable_progress_bar=True,
        )
        (selection,) = selections
        trace = model["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) == 9
        assert np.all(np.diff(trace) >= -1e-4), f"Non-monotone EM trace: {trace}"
        assert model["em_diagnostics"]["log_rate_prior_selection"] == {
            "log_rate_smoothness_length": selection.log_rate_smoothness_length,
            "log_rate_smoothness_std": selection.log_rate_smoothness_std,
            "reml_objective": selection.reml_objective,
        }
        # The fixed ridge at the default SD plus the selected Whittle-Matern term.
        prepared = em_runs[-1].prepared
        expected = rate_map_prior.rate_map_penalty_matrix(
            prepared.emission_design_info,
            rec["environment"],
            np.asarray(prepared.emission_predict_matrix),
            selection.log_rate_smoothness_length,
            2.0,
            selection.log_rate_smoothness_std,
        )
        np.testing.assert_allclose(
            prepared.penalty_matrix, expected, **FLOAT64_RELATIVE
        )

    @pytest.mark.parametrize(
        ("use_noise_cov", "smoothness_length"),
        [(False, None), (True, None), (False, 30.0)],
    )
    def test_squarem_is_monotone_and_reaches_plain_em_objective(
        self, use_noise_cov, smoothness_length
    ):
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        common = {
            "contact_positions": rec["contact_positions"],
            "noise_covariances": [np.eye(12) * 25.0] if use_noise_cov else None,
            "n_mark_components": 6,
            "covariance_rank": 3,
            "max_local_channels": 8,
            "n_em_iterations": 20,
            "em_validation_blocks": 0,
            "em_tol": -np.inf,
            "log_rate_smoothness_length": smoothness_length,
            "disable_progress_bar": True,
        }
        data = (
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
        )
        plain = fit_clusterless_probe_mixture_encoding_model(*data, **common)
        accelerated = fit_clusterless_probe_mixture_encoding_model(
            *data, **common, em_acceleration="squarem"
        )
        trace = accelerated["em_diagnostics"]["train_log_likelihood"]
        assert np.all(np.diff(trace) >= -1e-4), f"Non-monotone SQUAREM trace: {trace}"
        assert (
            trace[-1]
            >= plain["em_diagnostics"]["train_log_likelihood"][-1] - EM_OBJECTIVE_ATOL
        )
        # Cycles stop at 20 map evaluations (a cycle uses at most 3), plus
        # the final full-convergence step.
        assert 20 <= accelerated["em_diagnostics"]["n_map_evaluations"] <= 23

    def test_em_validation_runs_limits_inner_validation_fits(self):
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        model = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            n_mark_components=6,
            n_em_iterations=4,
            em_validation_blocks=4,
            em_validation_runs=1,
            disable_progress_bar=True,
        )
        diagnostics = model["em_diagnostics"]
        assert len(diagnostics["validation_runs"]) == 1
        assert len(diagnostics["validation_log_likelihood"]) == len(
            diagnostics["validation_runs"][0]["validation_log_likelihood"]
        )

    def test_parameter_vector_round_trip_preserves_mark_densities(self):
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        model = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            n_mark_components=6,
            covariance_rank=3,
            max_local_channels=8,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mixture = model["mark_mixtures"][0]
        rebuilt = _vector_to_mixture(
            _mixture_to_vector(mixture),
            mixture,
            covariance_rank=3,
            mark_reg_covar=DEFAULT_GMM_REG_COVAR,
        )
        marks = rec["spike_waveform_features"][0][:500]
        np.testing.assert_allclose(
            rebuilt.log_component_density(marks),
            mixture.log_component_density(marks),
            **FLOAT64_ROUNDING,
        )
        np.testing.assert_allclose(rebuilt.weights, mixture.weights, **FLOAT64_RELATIVE)

    def test_joint_em_improves_held_out_likelihood_for_overlapping_marks(self):
        env, time, pos, spikes, marks = _make_overlapping_marks_recording(seed=5)
        split = len(time) // 2
        t_cut = time[split]
        tr_spikes = [s[s < t_cut] for s in spikes]
        tr_marks = [m[s < t_cut] for s, m in zip(spikes, marks, strict=True)]
        te_spikes = [s[s >= t_cut] for s in spikes]
        te_marks = [m[s >= t_cut] for s, m in zip(spikes, marks, strict=True)]
        ref = fit_mark_references(tr_marks, kernel_scale=1.0)
        te_edges = time_edges_from_centers(time[split:])

        fit_iter0 = fit_clusterless_probe_mixture_encoding_model(
            time[:split],
            pos[:split],
            tr_spikes,
            tr_marks,
            env,
            n_mark_components=2,
            covariance_rank=None,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        fit_joint = fit_clusterless_probe_mixture_encoding_model(
            time[:split],
            pos[:split],
            tr_spikes,
            tr_marks,
            env,
            n_mark_components=2,
            covariance_rank=None,
            n_em_iterations=25,
            em_validation_blocks=2,
            em_patience=5,
            disable_progress_bar=True,
        )
        ll0 = float(
            np.sum(
                predict_clusterless_probe_mixture_log_likelihood(
                    time[split:],
                    pos[split:],
                    te_spikes,
                    te_marks,
                    time_edges=te_edges,
                    mark_reference=ref,
                    is_local=True,
                    **fit_iter0,
                )
            )
        )
        ll_joint = float(
            np.sum(
                predict_clusterless_probe_mixture_log_likelihood(
                    time[split:],
                    pos[split:],
                    te_spikes,
                    te_marks,
                    time_edges=te_edges,
                    mark_reference=ref,
                    is_local=True,
                    **fit_joint,
                )
            )
        )
        assert fit_joint["em_diagnostics"]["n_iterations"] > 0
        assert ll_joint > ll0 + 10.0

    def test_joint_em_keeps_the_best_validated_iteration(self):
        """With spare components the held-out likelihood peaks and then falls:
        the fit runs to the peak, not to where the validation runs stopped."""
        env, time, pos, spikes, marks = _make_overlapping_marks_recording(seed=3)
        diagnostics = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            spikes,
            marks,
            env,
            n_mark_components=8,
            n_em_iterations=60,
            em_validation_blocks=4,
            em_patience=5,
            disable_progress_bar=True,
        )["em_diagnostics"]
        validation = diagnostics["validation_log_likelihood"]
        best = int(np.argmax(validation))
        assert 0 < best < len(validation) - 1
        assert diagnostics["n_iterations"] == best


class TestDenseProbeAndCandidatePruning:
    """High-channel probe decoding, local support bounds, and top-k candidate LUT."""

    def test_dense_32ch_shank_decodes_and_candidate_lut_matches_all_k(self):
        rec = _make_dense_probe_recording(
            n_channels=32, n_units=8, duration=20.0, seed=9
        )
        time = rec["position_time"]
        pos = rec["position"]
        split = int(0.75 * len(time))
        t_cut = time[split]
        tr_spikes = [s[s < t_cut] for s in rec["spike_times"]]
        tr_marks = [
            m[s < t_cut]
            for s, m in zip(
                rec["spike_times"], rec["spike_waveform_features"], strict=True
            )
        ]
        te_spikes = [s[s >= t_cut] for s in rec["spike_times"]]
        te_marks = [
            m[s >= t_cut]
            for s, m in zip(
                rec["spike_times"], rec["spike_waveform_features"], strict=True
            )
        ]

        decoder = ClusterlessDecoder(
            environments=rec["environment"],
            sampling_frequency=100.0,
            clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params={
                "contact_positions": rec["contact_positions"],
                "max_local_channels": 10,
                "covariance_rank": 3,
                "n_mark_components": 8,
                "n_em_iterations": 5,
                "em_validation_blocks": 0,
                "disable_progress_bar": True,
            },
        ).fit(time[:split], pos[:split], tr_spikes, tr_marks)

        (enc,) = decoder.encoding_model_.values()
        mixture = enc["mark_mixtures"][0]
        assert mixture is not None
        assert mixture.support_indices.shape[1] <= 10
        assert mixture.n_components >= 4

        te_edges = time_edges_from_centers(time[split:])
        res_all = decoder.predict(
            te_spikes,
            te_marks,
            time_edges=te_edges,
            position=pos[split:],
            position_time=time[split:],
        )
        post = res_all.acausal_posterior.values
        bin_centers = rec["environment"].place_bin_centers_[
            rec["environment"].is_track_interior_flat_
        ][:, 0]
        map_pos = bin_centers[np.argmax(post, axis=1)]
        rmse = float(np.sqrt(np.mean((map_pos - pos[split:, 0]) ** 2)))
        assert rmse < POSITION_RMSE_CM

        # Candidate LUT with k_cand >= K must match all-K to float32 rounding.
        ll_all = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_spikes,
                te_marks,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=False,
                **enc,
            )
        )
        ll_full_lut = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_spikes,
                te_marks,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=False,
                **{**enc, "max_candidate_components": mixture.n_components + 4},
            )
        )
        np.testing.assert_allclose(ll_full_lut, ll_all, **FLOAT32_ROUNDING)

        # Local path with k_cand >= K also matches all-K.
        ll_loc_all = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_spikes,
                te_marks,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=True,
                **enc,
            )
        )
        ll_loc_lut = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_spikes,
                te_marks,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=True,
                **{**enc, "max_candidate_components": mixture.n_components + 4},
            )
        )
        np.testing.assert_allclose(ll_loc_lut, ll_loc_all, **FLOAT32_ROUNDING)

        # Pruned LUT (k_cand < K) produces finite, accurate non-local and local scores.
        k_small = max(2, mixture.n_components // 2)
        ll_pruned = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[split:],
                pos[split:],
                te_spikes,
                te_marks,
                time_edges=te_edges,
                mark_reference=decoder.mark_reference_,
                is_local=False,
                **{**enc, "max_candidate_components": k_small},
            )
        )
        assert np.all(np.isfinite(ll_pruned))
        assert ll_pruned.shape == ll_all.shape

    def test_multitile_respects_n_mark_components_budget(self):
        """Multi-tile initialization budgets n_mark_components across the whole shank."""
        rec = _make_dense_probe_recording(
            n_channels=64, n_units=12, duration=15.0, seed=21
        )
        enc = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=10,
            covariance_rank=4,
            n_mark_components=24,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mixture = enc["mark_mixtures"][0]
        assert mixture is not None
        assert 12 <= mixture.n_components <= 24

    def test_zca_whitened_noise_variance_is_unit_regardless_of_mark_reg_covar(self):
        """With ZCA noise_covariances, whitened noise_variance is 1.0 independent of mark_reg_covar."""
        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=12.0, seed=22
        )
        pos_c = rec["contact_positions"][0]
        dist = np.sqrt(np.sum((pos_c[:, None, :] - pos_c[None, :, :]) ** 2, axis=-1))
        noise_cov = 20.0 * np.exp(-dist / 40.0) + 5.0 * np.eye(16)

        # The mark model is the same in whitened units whatever mark_reg_covar is.
        # Joint EM also weighs each spike against its background beta q(m), whose
        # reference bandwidth is sqrt(mark_reg_covar) in raw units, as at
        # prediction; so the exact comparison is of fits without joint EM.
        fits = {}
        for reg in (0.01, 25.0):
            for n_em in (0, 2):
                fits[reg, n_em] = fit_clusterless_probe_mixture_encoding_model(
                    rec["position_time"],
                    rec["position"],
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    rec["environment"],
                    contact_positions=rec["contact_positions"],
                    noise_covariances=[noise_cov],
                    max_local_channels=8,
                    covariance_rank=3,
                    n_mark_components=8,
                    mark_reg_covar=reg,
                    n_em_iterations=n_em,
                    em_validation_blocks=0,
                    disable_progress_bar=True,
                )
                mix = fits[reg, n_em]["mark_mixtures"][0]
                assert mix is not None
                np.testing.assert_allclose(
                    mix.noise_variance, np.ones(16), **FLOAT64_ROUNDING
                )

        mix_small = fits[0.01, 2]["mark_mixtures"][0]
        no_em_small = fits[0.01, 0]["mark_mixtures"][0]
        no_em_large = fits[25.0, 0]["mark_mixtures"][0]
        assert mix_small is not None
        assert no_em_small is not None
        assert no_em_large is not None
        probe_marks = rec["spike_waveform_features"][0][:50]
        np.testing.assert_allclose(
            no_em_small.log_component_density(probe_marks),
            no_em_large.log_component_density(probe_marks),
            **FLOAT64_ROUNDING,
        )

        # Simultaneous raw-unit rescaling m -> s*m, noise_cov -> s^2*noise_cov
        # must shift log_component_density by exact -C * log(s). The float64
        # initial fit is invariant to rounding; joint EM runs its E-step in
        # float32, so after EM the shift holds to float32 rounding carried into
        # the mark M-step (measured up to 2e-6 relative on x86).
        scale = 10.0

        def fit_mixture(marks_scale: float, n_em_iterations: int):
            fit = fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                [m * marks_scale for m in rec["spike_waveform_features"]],
                rec["environment"],
                contact_positions=rec["contact_positions"],
                noise_covariances=[noise_cov * (marks_scale**2)],
                max_local_channels=8,
                covariance_rank=3,
                n_mark_components=8,
                mark_reg_covar=0.01,
                n_em_iterations=n_em_iterations,
                em_validation_blocks=0,
                disable_progress_bar=True,
            )
            mixture = fit["mark_mixtures"][0]
            assert mixture is not None
            return mixture

        unscaled_no_em = fit_mixture(1.0, 0)
        for mix_unscaled, n_em_iterations, bound in (
            (unscaled_no_em, 0, FLOAT64_ROUNDING),
            (mix_small, 2, UNIT_RESCALING_AFTER_EM),
        ):
            mix_scaled = fit_mixture(scale, n_em_iterations)
            np.testing.assert_allclose(
                mix_scaled.noise_variance, np.ones(16), **FLOAT64_ROUNDING
            )
            np.testing.assert_allclose(
                mix_scaled.log_component_density(probe_marks * scale)
                + 16.0 * np.log(scale),
                mix_unscaled.log_component_density(probe_marks),
                **bound,
            )


class TestEdgeCasesAndInvariants:
    """Zero-rate, single-spike, row_slice, binary weights, and mark integral."""

    def test_registered_in_clusterless_algorithms(self):
        assert "clusterless_probe_mixture" in _CLUSTERLESS_ALGORITHMS

    def test_zero_rate_and_single_spike_electrodes(self):
        time = np.arange(200) * 0.01
        pos = np.linspace(0.0, 40.0, 200)[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        spikes = [np.array([]), np.array([0.5])]
        marks = [np.zeros((0, 3)), np.array([[10.0, -5.0, 2.0]])]
        with pytest.warns(DataQualityWarning, match="no effective encoding spikes"):
            enc = fit_clusterless_probe_mixture_encoding_model(
                time,
                pos,
                spikes,
                marks,
                env,
                n_em_iterations=3,
                em_validation_blocks=0,
                disable_progress_bar=True,
            )
        assert enc["mark_mixtures"][0] is None
        assert enc["mark_mixtures"][1] is not None
        assert enc["mark_mixtures"][1].n_components == 1
        ref = fit_mark_references(marks, kernel_scale=1.0)
        edges = time_edges_from_centers(time[:50])
        ll = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time[:50],
                pos[:50],
                [np.array([0.1]), np.array([0.2])],
                [np.array([[1.0, 2.0, 3.0]]), np.array([[1e38, 0.0, 0.0]])],
                time_edges=edges,
                mark_reference=ref,
                **enc,
            )
        )
        assert np.all(np.isfinite(ll))

    @pytest.mark.parametrize("accelerator", [False, True], ids=["CPU", "accelerator"])
    @pytest.mark.parametrize("last_spike", [0.0, 2.0], ids=["no run", "one run"])
    def test_runs_without_spikes_fit_no_electrode(
        self, last_spike, accelerator, monkeypatch
    ):
        """EM runs without a spike to fit, all of them or the inner-validation
        run that holds out the only spikes (the first 2 of 10 s), fit no
        electrode, on the CPU and on an accelerator (forced on the CPU)."""
        monkeypatch.setattr(
            clusterless_probe_mixture,
            "_default_device_is_accelerator",
            lambda: accelerator,
        )
        rec = _make_dense_probe_recording(n_channels=4, n_units=2, duration=10.0)
        kept = rec["spike_times"][0] < last_spike
        fits = last_spike > 0.0
        assert np.any(kept) == fits
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            enc = fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                [rec["spike_times"][0][kept]],
                [rec["spike_waveform_features"][0][kept]],
                rec["environment"],
                noise_covariances=[np.eye(4) * 25.0],
                n_em_iterations=1,
                em_validation_blocks=2,
                disable_progress_bar=True,
            )
        no_spikes = [w for w in caught if "no effective encoding" in str(w.message)]
        (mixture,) = enc["mark_mixtures"]
        assert (mixture is not None) == fits
        assert len(no_spikes) == (not fits)
        assert np.all(np.isfinite(enc["summed_ground_process_intensity"]))
        assert np.any(enc["summed_ground_process_intensity"]) == fits

    def test_mark_integral_recovers_ground_process_intensity(self):
        """1-D mark integral of lambda(x, m) equals summed_ground_process_intensity."""
        rng = np.random.default_rng(12)
        time = np.arange(500) * 0.01
        pos = (20.0 + 18.0 * np.sin(2 * np.pi * time / 2.5))[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        spike_t = np.sort(rng.uniform(time[0], time[-1], 200))
        spike_m = rng.normal(5.0, 2.0, size=(200, 1))
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            [spike_t],
            [spike_m],
            env,
            n_mark_components=4,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        grid = np.linspace(-25.0, 35.0, 1200)[:, None]
        dm = float(grid[1, 0] - grid[0, 0])
        mixture = enc["mark_mixtures"][0]
        assert mixture is not None
        log_dens = mixture.log_component_density(grid)  # (n_grid, K)
        rates = np.exp(enc["log_rate_maps"][0])  # (n_bins, K)
        # Integrate sum_k lambda_k(x) N(m; mu_k, sigma_k^2) over m
        integrated = (np.exp(log_dens).sum(axis=0) * dm) @ rates.T
        np.testing.assert_allclose(
            integrated,
            enc["summed_ground_process_intensity"],
            rtol=MARK_GRID_QUADRATURE_RTOL,
            atol=MARK_GRID_QUADRATURE_ATOL,
        )

    def test_row_slice_matches_full_decode_for_all_k_and_candidates(self):
        rec = _make_dense_probe_recording(
            n_channels=24, n_units=6, duration=15.0, seed=13
        )
        time, pos = rec["position_time"], rec["position"]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=8,
            covariance_rank=3,
            n_mark_components=6,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)
        edges = time_edges_from_centers(time[:300])
        sl = slice(40, 120)
        for is_local in (False, True):
            for max_cand in (None, 4):
                kwargs = {**enc, "max_candidate_components": max_cand}
                full = np.asarray(
                    predict_clusterless_probe_mixture_log_likelihood(
                        time,
                        pos,
                        rec["spike_times"],
                        rec["spike_waveform_features"],
                        time_edges=edges,
                        mark_reference=ref,
                        is_local=is_local,
                        **kwargs,
                    )
                )
                sliced = np.asarray(
                    predict_clusterless_probe_mixture_log_likelihood(
                        time,
                        pos,
                        rec["spike_times"],
                        rec["spike_waveform_features"],
                        time_edges=edges,
                        mark_reference=ref,
                        is_local=is_local,
                        row_slice=sl,
                        **kwargs,
                    )
                )
                np.testing.assert_allclose(sliced, full[sl], **FLOAT32_ROUNDING)

    def test_binary_weights_match_hard_subset_fit(self):
        rec = _make_dense_probe_recording(
            n_channels=10, n_units=3, duration=12.0, seed=14
        )
        time, pos = rec["position_time"], rec["position"]
        cut = len(time) // 2
        weights = np.where(np.arange(len(time)) < cut, 1.0, 0.0)
        sub_t = time[:cut]
        sub_p = pos[:cut]
        # Keep spikes strictly inside the half-open subset window so weights match.
        t_hi = time[cut - 1]
        spikes = [s[s <= t_hi - 0.02] for s in rec["spike_times"]]
        marks = [
            m[s <= t_hi - 0.02]
            for s, m in zip(
                rec["spike_times"], rec["spike_waveform_features"], strict=True
            )
        ]
        common = {
            "n_mark_components": 4,
            "covariance_rank": 2,
            "n_em_iterations": 2,
            "em_validation_blocks": 0,
            "disable_progress_bar": True,
        }
        fit_w = fit_clusterless_probe_mixture_encoding_model(
            time, pos, spikes, marks, rec["environment"], weights=weights, **common
        )
        fit_sub = fit_clusterless_probe_mixture_encoding_model(
            sub_t, sub_p, spikes, marks, rec["environment"], **common
        )
        np.testing.assert_allclose(
            fit_w["mean_rates"], fit_sub["mean_rates"], **FLOAT32_ROUNDING
        )
        np.testing.assert_allclose(
            fit_w["summed_ground_process_intensity"],
            fit_sub["summed_ground_process_intensity"],
            **WEIGHTED_SUBSET_INTENSITY_TOLERANCE,
        )

    def test_nld_save_load_round_trip_with_probe_geometry_and_noise(self, tmp_path):
        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=12.0, seed=15
        )
        pos_c = rec["contact_positions"][0]
        noise = np.eye(16) * 20.0 + 1.5
        geom = ProbeGeometry(contact_positions=pos_c, noise_covariance=noise)
        detector = ClusterlessDecoder(
            environments=rec["environment"],
            sampling_frequency=100.0,
            clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params={
                "contact_positions": geom,
                "max_local_channels": 8,
                "covariance_rank": 3,
                "n_mark_components": 6,
                "n_em_iterations": 2,
                "em_validation_blocks": 0,
                "disable_progress_bar": True,
            },
        ).fit(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
        )
        path = tmp_path / "probe_mixture.nld"
        detector.save_model(path)
        loaded = ClusterlessDecoder.load_model(path)
        edges = time_edges_from_centers(rec["position_time"][:200])
        res_orig = detector.predict(
            rec["spike_times"],
            rec["spike_waveform_features"],
            time_edges=edges,
            position=rec["position"][:200],
            position_time=rec["position_time"][:200],
        )
        res_loaded = loaded.predict(
            rec["spike_times"],
            rec["spike_waveform_features"],
            time_edges=edges,
            position=rec["position"][:200],
            position_time=rec["position_time"][:200],
        )
        np.testing.assert_array_equal(
            res_loaded.acausal_posterior.values, res_orig.acausal_posterior.values
        )

    def test_nld_round_trip_keeps_multi_shank_order(self, tmp_path):
        """A multi-shank ProbeGeometry with string ids saves and reloads its
        shank_order, so the reloaded detector maps the same shanks."""
        rec = _make_dense_probe_recording(n_channels=8, n_units=2, duration=8.0)
        marks = rec["spike_waveform_features"][0]
        positions = rec["contact_positions"][0]
        # Electrode 0 is shank "10" (contacts 4-7), electrode 1 shank "2".
        geom = ProbeGeometry(
            contact_positions=positions,
            shank_ids=np.repeat(["2", "10"], 4),
            shank_order=["10", "2"],
        )
        spikes = rec["spike_times"] * 2
        features = [marks[:, 4:], marks[:, :4]]
        detector = ClusterlessDecoder(
            environments=rec["environment"],
            sampling_frequency=100.0,
            clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params={
                "contact_positions": geom,
                "n_mark_components": 2,
                "n_em_iterations": 0,
                "disable_progress_bar": True,
            },
        ).fit(rec["position_time"], rec["position"], spikes, features)
        mixtures = detector.encoding_model_[("", 0)]["mark_mixtures"]
        np.testing.assert_array_equal(mixtures[0].contact_positions, positions[4:])
        np.testing.assert_array_equal(mixtures[1].contact_positions, positions[:4])

        path = tmp_path / "probe_mixture_shanks.nld"
        detector.save_model(path)
        loaded = ClusterlessDecoder.load_model(path)
        loaded_geom = loaded.clusterless_algorithm_params["contact_positions"]
        assert loaded_geom.shank_order.tolist() == ["10", "2"]
        assert loaded_geom.shank_ids.tolist() == geom.shank_ids.tolist()

    def test_no_jax_recompilation_across_varying_spike_counts(self):
        """Repeated decode chunks with varying spike counts share compiled kernels."""
        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=12.0, seed=16
        )
        time, pos = rec["position_time"], rec["position"]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=8,
            covariance_rank=3,
            n_mark_components=6,
            n_em_iterations=2,
            em_validation_blocks=0,
            spike_block_size=64,
            disable_progress_bar=True,
        )
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)
        # Warm up on a fixed bin-count window with 64-spike padded block.
        edges0 = time_edges_from_centers(time[:100])
        predict_clusterless_probe_mixture_log_likelihood(
            None,
            None,
            rec["spike_times"],
            rec["spike_waveform_features"],
            time_edges=edges0,
            mark_reference=ref,
            **enc,
        )
        before = cpm._add_probe_intensities._cache_size()
        # Different windows with different spike counts (still <= 64 padded block).
        for start in (100, 200, 300, 400):
            edges = time_edges_from_centers(time[start : start + 100])
            ll = predict_clusterless_probe_mixture_log_likelihood(
                None,
                None,
                rec["spike_times"],
                rec["spike_waveform_features"],
                time_edges=edges,
                mark_reference=ref,
                **enc,
            )
            assert np.all(np.isfinite(np.asarray(ll)))
        # At most one extra bucket size if spike count crosses a power-of-2 bucket;
        # identical padded sizes must reuse the cached executable.
        after = cpm._add_probe_intensities._cache_size()
        assert after - before <= 2

    def test_local_support_unit_change_shifts_by_exact_jacobian(self):
        """With C_loc < C, diagonal affine mark rescaling shifts LL by -n*log|det A|."""
        from non_local_detector.likelihoods.mark_reference import MarkReference

        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=12.0, seed=17
        )
        time, pos = rec["position_time"], rec["position"]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=8,
            covariance_rank=3,
            n_mark_components=6,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        assert not mix.all_full_support
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)
        rng = np.random.default_rng(18)
        scale = rng.uniform(0.3, 3.0, size=16)
        offset = rng.normal(0.0, 20.0, size=16)
        sup, mask = mix.support_indices, mix.support_mask
        mix_t = ProbeMarkMixture(
            weights=mix.weights,
            means=np.where(mask, mix.means * scale[sup] + offset[sup], 0.0),
            basis=mix.basis,
            basis_variances=mix.basis_variances,
            support_indices=sup,
            support_mask=mask,
            noise_variance=mix.noise_variance * (scale**2),
            background_mean=mix.background_mean * scale + offset,
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=mix.contact_positions,
            component_peak_channels=mix.component_peak_channels,
        )
        ref_t = [
            None
            if r is None
            else MarkReference(r.location * scale + offset, r.scale * np.abs(scale))
            for r in ref
        ]
        edges = time_edges_from_centers(time[:250])
        marks_t = [m * scale + offset for m in rec["spike_waveform_features"]]
        counts = np.histogram(rec["spike_times"][0], edges)[0]
        log_jac = float(np.sum(np.log(np.abs(scale))))
        for max_cand in (None, 6):
            ll_orig = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    None,
                    None,
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=ref,
                    **{**enc, "max_candidate_components": max_cand},
                )
            )
            ll_t = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    None,
                    None,
                    rec["spike_times"],
                    marks_t,
                    time_edges=edges,
                    mark_reference=ref_t,
                    **{
                        **enc,
                        "mark_mixtures": [mix_t],
                        "max_candidate_components": max_cand,
                    },
                )
            )
            np.testing.assert_allclose(
                ll_t + counts[:, None] * log_jac, ll_orig, **UNIT_CHANGE_TOLERANCE
            )


class TestReviewRegressions:
    """Targeted regression tests for PR #271 review findings."""

    def test_full_covariance_preserves_channel_order_with_geometry(self):
        """Comment 1 (P1): geometry channel ordering matches full-cov means & basis."""
        rng = np.random.default_rng(101)
        time = np.arange(200) * 0.01
        pos = np.linspace(0.0, 50.0, 200)[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        sp_t = [np.sort(rng.uniform(0.05, 1.95, 100))]
        # Centered at [0, 50] so peak contact is channel 1 -> support_indices=[1, 0].
        sp_m = [np.array([0.0, 50.0]) + rng.normal(0.0, 1.0, size=(100, 2))]
        coords = np.array([[0.0, 0.0], [0.0, 20.0]])

        fit_no_geom = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            sp_t,
            sp_m,
            env,
            n_mark_components=1,
            covariance_rank=None,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        fit_geom = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            sp_t,
            sp_m,
            env,
            contact_positions=[coords],
            n_mark_components=1,
            covariance_rank=None,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix_no = fit_no_geom["mark_mixtures"][0]
        mix_g = fit_geom["mark_mixtures"][0]
        assert mix_no is not None
        assert mix_g is not None
        probe = np.array([[0.0, 50.0], [50.0, 0.0]])
        ld_no = mix_no.log_component_density(probe)
        ld_g = mix_g.log_component_density(probe)
        np.testing.assert_allclose(ld_g, ld_no, **FLOAT64_ROUNDING)
        assert ld_g[0, 0] > ld_g[1, 0] + 1000.0

    def test_e_step_includes_the_background_like_prediction(self):
        """The E-step scores a spike as prediction does, signal plus background.

        A spike no component explains goes to the background and is scored at
        the background intensity; a mark whose density overflows float32 is
        scored at its background instead of adding nothing to the likelihood;
        a spike with no finite intensity at all is counted as unscorable.
        """
        mix = ProbeMarkMixture(
            weights=np.array([1.0]),
            means=np.zeros((1, 2)),
            basis=np.zeros((1, 2, 2)),
            basis_variances=np.ones((1, 2)),
            support_indices=np.array([[0, 1]], dtype=np.int32),
            support_mask=np.ones((1, 2), dtype=bool),
            noise_variance=np.ones(2),
            background_mean=np.zeros(2),
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([0], dtype=np.int32),
        )
        log_rate = np.log(10.0)
        cell_log_rates = jnp.asarray([[log_rate]], jnp.float32)
        marks = np.array([[0.5, -0.5], [10.0, 10.0], [1e20, 0.0]])
        log_background = np.array([-50.0, -40.0, -45.0])
        n = len(marks)
        zeros = np.zeros(n, dtype=np.int64)
        resp_l, _, ll, n_unscorable = _one_electrode_e_step(
            mix,
            cell_log_rates,
            marks,
            (zeros, zeros),
            (np.ones(n), np.zeros(n)),
            log_background,
        )
        assert n_unscorable == 0
        resp = resp_l[:, 0]

        log_signal = log_rate - np.log(2.0 * np.pi) - 0.5 * np.sum(marks[:2] ** 2, 1)
        expected = (
            np.logaddexp(log_signal, log_background[:2]).sum() + log_background[2]
        )
        np.testing.assert_allclose(ll, expected, **FLOAT32_ROUNDING)
        assert resp[0] == approx(1.0, FLOAT32_ROUNDING)
        assert resp[1] < NEGLIGIBLE_RESPONSIBILITY
        assert resp[2] == 0.0

        zero = np.zeros(1, dtype=np.int64)
        *_, n_unscorable = _one_electrode_e_step(
            mix,
            cell_log_rates,
            marks[2:],
            (zero, zero),
            (np.ones(1), np.zeros(1)),
            np.full(1, -np.inf),
        )
        assert n_unscorable == 1

    @pytest.mark.parametrize(
        "device_statistics",
        [False, True],
        ids=["per-electrode training E-step", "device statistics"],
    )
    def test_em_refuses_unscorable_training_and_validation_spikes(
        self, em_runs, monkeypatch, device_statistics
    ):
        """EM raises on a training spike, and on a validation spike, that has
        no finite intensity (its mark's signal density underflows and its
        background intensity is zero) instead of leaving the spike out of the
        log likelihood, whether the training E-step runs per electrode or
        per batch with the M-step's statistics on the device."""
        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        monkeypatch.setattr(
            cpm, "_default_device_is_accelerator", lambda: device_statistics
        )
        env, time, position, spike_times, marks = _make_overlapping_marks_recording()
        fit_clusterless_probe_mixture_encoding_model(
            time,
            position,
            spike_times,
            marks,
            env,
            n_mark_components=2,
            n_em_iterations=1,
            em_validation_blocks=2,
            disable_progress_bar=True,
        )
        run = next(run for run in em_runs if run._val_data is not None)
        assert run._device_statistics == device_statistics

        def with_unscorable_spike(spikes):
            share = np.asarray(spikes.left_share + spikes.right_share)
            index = np.unravel_index(np.argmax(share > 0), share.shape)
            return spikes._replace(
                marks=spikes.marks.at[index].set(1e20),
                log_background=spikes.log_background.at[index].set(-np.inf),
            )

        training = run._training_batches if device_statistics else run._spikes
        train_spikes = training[0]
        if device_statistics:
            # The batch's marks are the float64 marks of the M-step's sums.
            spikes, count_layout = train_spikes
            with cpm._float64_context():
                training[0] = (with_unscorable_spike(spikes), count_layout)
        else:
            training[0] = with_unscorable_spike(train_spikes)
        run._e_step()
        with pytest.raises(ValidationError, match="not finite"):
            run.evaluate()

        training[0] = train_spikes
        batch = run.batches[0]
        validation_spikes, validation_layout = batch.validation
        run.batches[0] = batch._replace(
            validation=(with_unscorable_spike(validation_spikes), validation_layout)
        )
        run._e_step()
        with pytest.raises(ValidationError, match="not finite"):
            run.evaluate()

    def test_em_uses_consistent_split_event_positions_for_midpoint_spike(self):
        """Comment 2 (P1): midpoint spike between opposing fields splits symmetrically."""
        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _ElectrodeEvents,
            _soft_counts_and_mass,
        )

        # Two components with identical mark density at m=[0, 0].
        mix = ProbeMarkMixture(
            weights=np.array([0.5, 0.5]),
            means=np.zeros((2, 2)),
            basis=np.zeros((2, 2, 2)),
            basis_variances=np.ones((2, 2)),
            support_indices=np.array([[0, 1], [0, 1]], dtype=np.int32),
            support_mask=np.ones((2, 2), dtype=bool),
            noise_variance=np.ones(2),
            background_mean=np.zeros(2),
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([0, 0], dtype=np.int32),
        )
        # Midpoint spike: its left sample's cell (0) strongly favors comp 0, its
        # right sample's cell (1) favors comp 1.
        cell_log_rates = jnp.asarray(np.log([[20.0, 0.1], [0.1, 20.0]]), jnp.float32)
        resp_l, resp_r, _, _ = _one_electrode_e_step(
            mix,
            cell_log_rates,
            np.zeros((1, 2)),
            (np.array([0]), np.array([1])),
            (np.array([0.5]), np.array([0.5])),
            np.full(1, -np.inf),
        )
        # Left endpoint favors comp 0, right endpoint favors comp 1 symmetrically.
        assert resp_l[0, 0] > 0.99
        assert resp_r[0, 1] > 0.99
        np.testing.assert_allclose(resp_l[0, 0], resp_r[0, 1], **FLOAT32_ROUNDING)
        ev = _ElectrodeEvents(
            left=np.array([0], dtype=np.int64),
            right=np.array([1], dtype=np.int64),
            left_share=np.array([0.5]),
            right_share=np.array([0.5]),
            total_weight=np.array([1.0]),
        )
        counts, _ = _soft_counts_and_mass(
            ev, (resp_l, resp_r), np.array([0, 1], dtype=np.int64), 2
        )
        # Comp 0 gets ~0.5 at cell 0, Comp 1 gets ~0.5 at cell 1.
        assert counts[0, 0] > 0.49
        assert counts[1, 1] > 0.49
        np.testing.assert_allclose(counts[0, 0], counts[1, 1], **FLOAT32_ROUNDING)

    def test_single_effective_spike_full_covariance_runs_em_without_error(self):
        """Comment 3 (P2): single-spike 2-ch full-cov electrode succeeds through EM."""
        time = np.arange(100) * 0.01
        pos = np.linspace(0.0, 30.0, 100)[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            [np.array([0.5])],
            [np.array([[10.0, -5.0]])],
            env,
            covariance_rank=None,
            n_em_iterations=3,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        assert mix.basis.shape == (1, 2, 2)

    def test_full_covariance_em_monotone_when_floor_does_not_bind(self):
        """Comment 4 (P2): full-rank variance floor clamps rather than shifting all eigs."""
        rng = np.random.default_rng(104)
        time = np.arange(200) * 0.01
        pos = np.linspace(0.0, 50.0, 200)[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        sp_t = [np.sort(rng.uniform(0.05, 1.95, 20))]
        # Eigenvalues well above floor=1.0 (std=3 -> var~9).
        sp_m = [rng.normal(0.0, 3.0, size=(20, 2))]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            sp_t,
            sp_m,
            env,
            n_mark_components=1,
            covariance_rank=None,
            mark_reg_covar=1.0,
            n_em_iterations=5,
            em_validation_blocks=0,
            em_tol=-np.inf,
            disable_progress_bar=True,
        )
        trace = enc["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) >= 2
        assert np.all(np.diff(trace) >= -1e-6), f"Non-monotone trace: {trace}"

    def test_full_rank_init_enforces_measured_noise_floor(self):
        """Comment 5 (P2): full-rank iter=0 with noise_covariances enforces unit floor."""
        time = np.arange(100) * 0.01
        pos = np.linspace(0.0, 30.0, 100)[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)
        sp_t = [np.linspace(0.1, 0.9, 5)]
        sp_m = [np.tile(np.array([5.0, -3.0]), (5, 1))]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            sp_t,
            sp_m,
            env,
            noise_covariances=[np.eye(2)],
            n_mark_components=1,
            covariance_rank=None,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        assert np.all(mix.basis_variances >= 1.0 - 1e-12)

    def test_multitile_peak_selection_invariant_to_constant_channel_offset(self):
        """Comment 6 (P2): constant DC offset on silent contact 0 cannot hijack peaks."""
        rng = np.random.default_rng(106)
        n_ch = 16
        coords = _make_two_column_probe(n_ch, pitch=20.0)
        dist = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1))
        time = np.arange(1000) * 0.01
        pos = (50.0 + 40.0 * np.sin(2.0 * np.pi * time / 5.0))[:, None]
        env = Environment(place_bin_size=5.0).fit_place_grid(pos)

        t_parts, m_parts = [], []
        for peak_c, pf in ((2, 25.0), (13, 75.0)):
            rate = 0.2 + 25.0 * np.exp(-0.5 * ((pos[:, 0] - pf) / 8.0) ** 2)
            cnt = rng.poisson(rate * 0.01)
            st = np.clip(np.repeat(time, cnt), time[0], time[-1])
            template = 80.0 * np.exp(-0.5 * (dist[peak_c] / 30.0) ** 2)
            gain = 1.0 + rng.normal(0.0, 0.08, size=(len(st), 1))
            marks = gain * template[None, :] + rng.normal(
                0.0, 4.0, size=(len(st), n_ch)
            )
            t_parts.append(st)
            m_parts.append(marks)
        all_t = np.concatenate(t_parts)
        all_m = np.concatenate(m_parts, axis=0)
        order = np.argsort(all_t)
        all_t = all_t[order]
        all_m = all_m[order]
        # Add large DC offset strictly to silent contact 0.
        all_m[:, 0] += 500.0

        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            [all_t],
            [all_m],
            env,
            contact_positions=[coords],
            max_local_channels=6,
            covariance_rank=3,
            n_mark_components=4,
            n_em_iterations=0,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        peaks = set(mix.component_peak_channels.tolist())
        assert 0 not in peaks, f"Offset contact 0 hijacked peaks: {peaks}"
        assert any(p in {1, 2, 3} for p in peaks), (
            f"Missed unit near contact 2: {peaks}"
        )
        assert any(p in {12, 13, 14} for p in peaks), (
            f"Missed unit near contact 13: {peaks}"
        )

    def test_off_support_evidence_preserved_in_float32_at_large_local_amplitude(self):
        """Comment 7 (P2): large local amplitude cannot cancel off-support d2 in f32."""
        import jax.numpy as jnp

        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _e_step_block,
            _woodbury_candidate_log_density,
            _woodbury_log_density,
        )

        feats = jnp.asarray([[10000.0, 0.0], [10000.0, 2.0]], dtype=jnp.float32)
        means = jnp.asarray([[10000.0]], dtype=jnp.float32)
        basis = jnp.zeros((1, 1, 1), dtype=jnp.float32)
        basis_var = jnp.ones((1, 1), dtype=jnp.float32)
        sup_idx = jnp.asarray([[0]], dtype=jnp.int32)
        sup_mask = jnp.asarray([[True]])
        noise_var = jnp.ones(2, dtype=jnp.float32)
        bg_mean = jnp.zeros(2, dtype=jnp.float32)
        is_comp = jnp.asarray([True])

        ld_exact = np.asarray(
            _woodbury_log_density(
                feats,
                means,
                basis,
                basis_var,
                sup_idx,
                sup_mask,
                noise_var,
                bg_mean,
                is_comp,
                all_full_support=False,
            )
        )
        np.testing.assert_allclose(
            ld_exact[0, 0] - ld_exact[1, 0], 2.0, **FLOAT32_ROUNDING
        )

        ld_cand = np.asarray(
            _woodbury_candidate_log_density(
                feats,
                jnp.zeros((2, 1), dtype=jnp.int32),
                jnp.ones((2, 1), dtype=bool),
                means,
                basis,
                basis_var,
                sup_idx,
                sup_mask,
                noise_var,
                bg_mean,
                is_comp,
                all_full_support=False,
            )
        )
        np.testing.assert_allclose(
            ld_cand[0, 0] - ld_cand[1, 0], 2.0, **FLOAT32_ROUNDING
        )

        _, _, ll_0, _ = _e_step_block(
            feats[:1],
            means,
            basis,
            basis_var,
            sup_idx,
            sup_mask,
            noise_var,
            bg_mean,
            is_comp,
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.ones(1, dtype=jnp.float32),
            jnp.zeros(1, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.full(1, -jnp.inf, dtype=jnp.float32),
            all_full_support=False,
        )
        _, _, ll_1, _ = _e_step_block(
            feats[1:],
            means,
            basis,
            basis_var,
            sup_idx,
            sup_mask,
            noise_var,
            bg_mean,
            is_comp,
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.zeros((1, 1), dtype=jnp.float32),
            jnp.ones(1, dtype=jnp.float32),
            jnp.zeros(1, dtype=jnp.float32),
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.full(1, -jnp.inf, dtype=jnp.float32),
            all_full_support=False,
        )
        np.testing.assert_allclose(float(ll_0) - float(ll_1), 2.0, **FLOAT32_ROUNDING)

    @pytest.mark.parametrize(
        ("n_samples", "n_blocks"), [(8, 4), (9, 4), (4, 4), (2, 2), (1000, 3)]
    )
    def test_validation_blocks_split_uniform_exposure_evenly(self, n_samples, n_blocks):
        """Samples of equal exposure are split into ``n_blocks`` contiguous
        blocks whose sizes differ by at most one sample: a sample belongs to
        the block that holds the midpoint of its exposure, so the first block
        is not a sample short and the last a sample long, and as many samples
        as blocks still give every block one."""
        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _contiguous_exposure_blocks,
        )

        masks = _contiguous_exposure_blocks(np.ones(n_samples), n_blocks)
        assert len(masks) == n_blocks
        sizes = [int(mask.sum()) for mask in masks]
        assert min(sizes) >= 1
        assert max(sizes) - min(sizes) <= 1
        np.testing.assert_array_equal(np.sum(masks, axis=0), 1)
        firsts = [int(np.flatnonzero(mask)[0]) for mask in masks]
        assert firsts == sorted(firsts)
        for mask in masks:
            assert np.all(np.diff(np.flatnonzero(mask)) == 1)

    def test_validation_blocks_are_never_empty_under_unequal_exposure(self):
        """One sample holding most of the exposure cannot leave a block empty
        (its exposure spans several blocks' shares), and samples without
        exposure belong to no block. With fewer exposed samples than blocks
        there is no split."""
        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _contiguous_exposure_blocks,
        )

        exposure = np.array([1.0, 0.0, 1.0, 100.0, 0.0, 1.0, 1.0])
        masks = _contiguous_exposure_blocks(exposure, 4)
        assert len(masks) == 4
        assert all(mask.any() for mask in masks)
        np.testing.assert_array_equal(np.sum(masks, axis=0), exposure > 0)
        # In order along the samples, the dominant sample alone in its block.
        assert [np.flatnonzero(mask).tolist() for mask in masks] == [
            [0, 2],
            [3],
            [5],
            [6],
        ]
        assert _contiguous_exposure_blocks(exposure, 6) == []

    def test_validation_folds_assign_boundary_spikes_to_single_owner(self):
        """Comment 8 (P2): a midpoint fold-boundary spike cannot enter both train & val."""
        from non_local_detector.encoding_time import prepare_encoding_support
        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _collect_electrode_events,
            _contiguous_exposure_blocks,
        )

        time = np.arange(20) * 0.1
        pos = np.linspace(0.0, 20.0, 20)[:, None]
        support, weights_arr, exposure_weights, _ = prepare_encoding_support(
            time, pos, None
        )
        support_pos = np.full(len(time), -1, dtype=np.int64)
        support_pos[support.indices] = np.arange(len(support.indices), dtype=np.int64)
        masks = _contiguous_exposure_blocks(exposure_weights, 2)
        assert len(masks) == 2
        # Place a spike at exact midpoint between last sample of block 0 and first of block 1.
        last0 = int(np.flatnonzero(masks[0])[-1])
        first1 = int(np.flatnonzero(masks[1])[0])
        mid_t = np.array([0.5 * (time[last0] + time[first1])])
        mid_m = np.array([[42.0, -7.0]])

        tr_raw = _collect_electrode_events(
            support,
            weights_arr,
            support_pos,
            mid_t,
            mid_m,
            allowed_samples=~masks[1],
        )
        va_raw = _collect_electrode_events(
            support,
            weights_arr,
            support_pos,
            mid_t,
            mid_m,
            allowed_samples=masks[1],
        )
        # Strictly one of train or validation owns the boundary spike, with full weight 1.0.
        assert (tr_raw is None) ^ (va_raw is None)
        owned = tr_raw if tr_raw is not None else va_raw
        assert owned is not None
        np.testing.assert_allclose(owned[3] + owned[4], 1.0, **FLOAT64_ROUNDING)

    def test_local_predict_blocks_spikes_by_spike_block_size(self, monkeypatch):
        """Comment 9 (P2): local predict processes spikes in spike_block_size chunks."""
        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=15.0, seed=109
        )
        time, pos = rec["position_time"], rec["position"]
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            pos,
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=8,
            covariance_rank=3,
            n_mark_components=8,
            n_em_iterations=2,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)
        edges = time_edges_from_centers(time[:400])

        seen_batch_sizes: list[int] = []
        seen_blocks: list[int] = []
        orig_local = cpm._add_probe_local_terms

        def _spy_local(ll, blocks, *args, **kwargs):
            seen_batch_sizes.append(int(blocks.marks.shape[1]))
            seen_blocks.append(int(blocks.first_block[-1]))
            return orig_local(ll, blocks, *args, **kwargs)

        monkeypatch.setattr(cpm, "_add_probe_local_terms", _spy_local)
        for max_cand in (None, 4):
            ll_small = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    time[:400],
                    pos[:400],
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=True,
                    **{
                        **enc,
                        "spike_block_size": 32,
                        "max_candidate_components": max_cand,
                    },
                )
            )
            if max_cand is None:
                assert sum(seen_blocks) >= 2
                assert max(seen_batch_sizes) <= 32
            ll_large = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    time[:400],
                    pos[:400],
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=True,
                    **{
                        **enc,
                        "spike_block_size": 1000,
                        "max_candidate_components": max_cand,
                    },
                )
            )
            np.testing.assert_allclose(ll_small, ll_large, **FLOAT32_ROUNDING)


class TestHeavyTailedProbeMixture:
    """Tests for factored heavy-tailed ``tail_df`` support in ProbeMarkMixture."""

    @pytest.mark.parametrize(
        "bad_df", [0.0, -5.0, 2.5, 3.0, float("inf"), float("nan"), True, "6"]
    )
    def test_tail_df_validation_rejects_invalid_values(self, bad_df):
        rec = _make_dense_probe_recording(
            n_channels=8, n_units=2, duration=6.0, seed=201
        )
        with pytest.raises(ValidationError, match="tail_df"):
            fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                rec["spike_waveform_features"],
                rec["environment"],
                tail_df=bad_df,
                n_mark_components=2,
                n_em_iterations=0,
                disable_progress_bar=True,
            )

    def test_tail_df_density_normalization_and_host_device_parity(self):
        """Factored GSM-t x 1D-t integrates to 1 and matches JAX kernels."""
        import jax.numpy as jnp
        from scipy.integrate import quad

        from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

        # 1. Exact 1-D normalization check (1 local channel, 0 off-support).
        mix_1d = ProbeMarkMixture(
            weights=np.array([1.0]),
            means=np.array([[2.5]]),
            basis=np.array([[[1.0]]]),
            basis_variances=np.array([[3.2]]),
            support_indices=np.array([[0]], dtype=np.int32),
            support_mask=np.array([[True]]),
            noise_variance=np.array([1.7]),
            background_mean=np.array([0.0]),
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([0], dtype=np.int32),
            tail_df=6.0,
        )
        integral_1d, _ = quad(
            lambda x: float(
                np.exp(mix_1d.log_component_density(np.array([[x]]))[0, 0])
            ),
            -200.0,
            200.0,
            limit=200,
        )
        np.testing.assert_allclose(
            integral_1d, 1.0, rtol=ADAPTIVE_QUADRATURE_TOL, atol=ADAPTIVE_QUADRATURE_TOL
        )

        # 2. Exact 2-D factored normalization (1 local channel + 1 off-support 1D-t).
        mix_2d = ProbeMarkMixture(
            weights=np.array([1.0]),
            means=np.array([[-1.5]]),
            basis=np.array([[[1.0]]]),
            basis_variances=np.array([[2.4]]),
            support_indices=np.array([[0]], dtype=np.int32),
            support_mask=np.array([[True]]),
            noise_variance=np.array([1.3, 2.1]),
            background_mean=np.array([0.0, 0.7]),
            noise_whitener=None,
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([0], dtype=np.int32),
            tail_df=5.0,
        )
        # Factored 2-D density p(x0, x1) = p_loc(x0) * p_off(x1): check product of 1-D integrals.
        grid = np.linspace(-80.0, 80.0, 4001)
        dx = float(grid[1] - grid[0])
        pts_x0 = np.column_stack([grid, np.full_like(grid, 0.7)])
        pts_x1 = np.column_stack([np.full_like(grid, -1.5), grid])
        p00 = float(np.exp(mix_2d.log_component_density(np.array([[-1.5, 0.7]]))[0, 0]))
        int_x0 = float(np.sum(np.exp(mix_2d.log_component_density(pts_x0)[:, 0])) * dx)
        int_x1 = float(np.sum(np.exp(mix_2d.log_component_density(pts_x1)[:, 0])) * dx)
        np.testing.assert_allclose(
            int_x0 * int_x1 / p00,
            1.0,
            rtol=TAIL_GRID_QUADRATURE_TOL,
            atol=TAIL_GRID_QUADRATURE_TOL,
        )

        # 3. Host float64 vs JAX all-K and candidate kernels (both all_full and local).
        rec = _make_dense_probe_recording(
            n_channels=16, n_units=4, duration=10.0, seed=202
        )
        for use_geom in (False, True):
            enc = fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                rec["spike_waveform_features"],
                rec["environment"],
                contact_positions=rec["contact_positions"] if use_geom else None,
                max_local_channels=8 if use_geom else None,
                covariance_rank=3,
                n_mark_components=6,
                tail_df=6.0,
                n_em_iterations=2,
                em_validation_blocks=0,
                disable_progress_bar=True,
            )
            mix = enc["mark_mixtures"][0]
            assert mix is not None
            assert mix.tail_df == 6.0
            probe = rec["spike_waveform_features"][0][:40]
            host_ld = mix.log_component_density(probe)
            y = jnp.asarray(mix.whiten_marks(probe), dtype=jnp.float32)
            k = mix.n_components
            jax_ld = np.asarray(
                cpm._woodbury_log_density(
                    y,
                    jnp.asarray(mix.means, dtype=jnp.float32),
                    jnp.asarray(mix.basis, dtype=jnp.float32),
                    jnp.asarray(mix.basis_variances, dtype=jnp.float32),
                    jnp.asarray(mix.support_indices, dtype=jnp.int32),
                    jnp.asarray(mix.support_mask),
                    jnp.asarray(mix.noise_variance, dtype=jnp.float32),
                    jnp.asarray(mix.background_mean, dtype=jnp.float32),
                    jnp.ones((k,), dtype=bool),
                    log_det_whitener=mix.log_det_whitener,
                    all_full_support=mix.all_full_support,
                    tail_df=mix.tail_df,
                )
            )
            np.testing.assert_allclose(jax_ld, host_ld, **FLOAT32_ROUNDING)

            cand_idx = jnp.broadcast_to(
                jnp.arange(k, dtype=jnp.int32)[None, :], (len(probe), k)
            )
            cand_msk = jnp.ones((len(probe), k), dtype=bool)
            cand_ld = np.asarray(
                cpm._woodbury_candidate_log_density(
                    y,
                    cand_idx,
                    cand_msk,
                    jnp.asarray(mix.means, dtype=jnp.float32),
                    jnp.asarray(mix.basis, dtype=jnp.float32),
                    jnp.asarray(mix.basis_variances, dtype=jnp.float32),
                    jnp.asarray(mix.support_indices, dtype=jnp.int32),
                    jnp.asarray(mix.support_mask),
                    jnp.asarray(mix.noise_variance, dtype=jnp.float32),
                    jnp.asarray(mix.background_mean, dtype=jnp.float32),
                    jnp.ones((k,), dtype=bool),
                    log_det_whitener=mix.log_det_whitener,
                    all_full_support=mix.all_full_support,
                    tail_df=mix.tail_df,
                )
            )
            np.testing.assert_allclose(cand_ld, host_ld, **FLOAT32_ROUNDING)

    @pytest.mark.parametrize(
        ("use_geom", "use_noise", "rank"),
        [
            (False, False, None),
            (False, False, 2),
            (True, False, 3),
            (True, True, 3),
        ],
    )
    def test_tail_df_em_is_monotone_across_configurations(
        self, use_geom, use_noise, rank
    ):
        """ECM EM with ``tail_df=6.0`` never decreases penalized train LL.

        A twentieth of the spikes carry six times the noise of the rest, so the
        spikes' expected scales differ."""
        n_ch = 12 if use_geom else 4
        rec = _make_dense_probe_recording(
            n_channels=n_ch, n_units=3, duration=12.0, seed=203
        )
        rng = np.random.default_rng(0)
        spike_marks = rec["spike_waveform_features"][0]
        is_noisy = rng.random(len(spike_marks)) < 0.05
        spike_marks = spike_marks + is_noisy[:, None] * rng.normal(
            0.0, 30.0, spike_marks.shape
        )
        noise = [np.eye(n_ch) * 20.0 + 1.0] if use_noise else None
        enc = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            [spike_marks],
            rec["environment"],
            contact_positions=rec["contact_positions"] if use_geom else None,
            noise_covariances=noise,
            max_local_channels=6 if use_geom else None,
            covariance_rank=rank,
            n_mark_components=5,
            tail_df=6.0,
            n_em_iterations=5,
            em_validation_blocks=0,
            em_tol=-1.0,
            disable_progress_bar=True,
        )
        trace = enc["em_diagnostics"]["train_log_likelihood"]
        assert len(trace) >= 3
        assert np.all(np.diff(trace) >= -1e-4), (
            f"Non-monotone tail_df EM trace: {trace}"
        )

    @pytest.mark.parametrize("use_geom", [False, True])
    def test_tail_df_preserves_no_spike_tail_dominance_on_every_ray(self, use_geom):
        """Extreme artifacts on 1 channel, S_k only, or all channels fall back to No-Spike."""
        from non_local_detector.likelihoods.common import LOG_RATE_EPS_HZ

        n_ch = 16 if use_geom else 4
        rec = _make_dense_probe_recording(
            n_channels=n_ch, n_units=3, duration=10.0, seed=204
        )
        enc = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"] if use_geom else None,
            max_local_channels=6 if use_geom else None,
            covariance_rank=3 if use_geom else None,
            n_mark_components=4,
            tail_df=4.0,
            n_em_iterations=2,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)[0]
        assert ref is not None
        scale = np.std(rec["spike_waveform_features"][0], axis=0) + 1.0
        max_log_rate = float(np.max(enc["log_rate_maps"][0]))

        # Build 3 extreme 80-sigma artifact rays: 1-ch, local-support-only, all-ch.
        one_ch = np.zeros((1, n_ch))
        one_ch[0, 0] = 80.0 * scale[0]
        local_only = np.zeros((1, n_ch))
        sup0 = mix.support_indices[0, mix.support_mask[0]]
        local_only[0, sup0] = 80.0 * scale[sup0]
        all_ch = (80.0 * scale)[None, :]

        artifacts = np.vstack([one_ch, local_only, all_ch])
        comp_ll = mix.log_component_density(artifacts) + max_log_rate
        sig_ll = np.asarray([float(np.logaddexp.reduce(row)) for row in comp_ll])
        bg_ll = LOG_RATE_EPS_HZ + ref.log_density(artifacts)
        assert np.all(sig_ll < bg_ll), (
            f"Artifact beat No-Spike: sig={sig_ll}, bg={bg_ll}"
        )

    def test_tail_df_large_df_approaches_gaussian(self):
        """As tail_df -> inf, log_component_density converges to exact Gaussian."""
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=3, duration=10.0, seed=205
        )
        enc = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            contact_positions=rec["contact_positions"],
            max_local_channels=6,
            covariance_rank=3,
            n_mark_components=4,
            tail_df=None,
            n_em_iterations=1,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mix_g = enc["mark_mixtures"][0]
        assert mix_g is not None
        mix_big_df = ProbeMarkMixture(
            weights=mix_g.weights,
            means=mix_g.means,
            basis=mix_g.basis,
            basis_variances=mix_g.basis_variances,
            support_indices=mix_g.support_indices,
            support_mask=mix_g.support_mask,
            noise_variance=mix_g.noise_variance,
            background_mean=mix_g.background_mean,
            noise_whitener=mix_g.noise_whitener,
            log_det_whitener=mix_g.log_det_whitener,
            contact_positions=mix_g.contact_positions,
            component_peak_channels=mix_g.component_peak_channels,
            tail_df=1e5,
        )
        probe = rec["spike_waveform_features"][0][:30]
        np.testing.assert_allclose(
            mix_big_df.log_component_density(probe),
            mix_g.log_component_density(probe),
            rtol=LARGE_DF_RTOL,
            atol=LARGE_DF_ATOL,
        )

    def test_tail_df_nld_roundtrip_and_candidate_parity(self, tmp_path):
        """tail_df persists cleanly through .nld and candidate LUT matches all-K."""
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=3, duration=12.0, seed=206
        )
        geom = ProbeGeometry(contact_positions=rec["contact_positions"][0])
        detector = ClusterlessDecoder(
            environments=rec["environment"],
            sampling_frequency=100.0,
            clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params={
                "contact_positions": geom,
                "max_local_channels": 6,
                "covariance_rank": 3,
                "n_mark_components": 6,
                "tail_df": 6.0,
                "n_em_iterations": 2,
                "em_validation_blocks": 0,
                "disable_progress_bar": True,
            },
        ).fit(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
        )
        enc = detector.encoding_model_[("", 0)]
        mix = enc["mark_mixtures"][0]
        assert mix is not None
        assert mix.tail_df == 6.0

        path = tmp_path / "probe_mixture_tail_df.nld"
        detector.save_model(path)
        loaded = ClusterlessDecoder.load_model(path)
        loaded_mix = loaded.encoding_model_[("", 0)]["mark_mixtures"][0]
        assert loaded_mix is not None
        assert loaded_mix.tail_df == 6.0

        edges = time_edges_from_centers(rec["position_time"][:200])
        res_orig = detector.predict(
            rec["spike_times"],
            rec["spike_waveform_features"],
            time_edges=edges,
            position=rec["position"][:200],
            position_time=rec["position_time"][:200],
        )
        res_loaded = loaded.predict(
            rec["spike_times"],
            rec["spike_waveform_features"],
            time_edges=edges,
            position=rec["position"][:200],
            position_time=rec["position_time"][:200],
        )
        np.testing.assert_array_equal(
            res_loaded.acausal_posterior.values, res_orig.acausal_posterior.values
        )

        # Also verify max_candidate_components >= K matches all-K for both local & non-local.
        ref = fit_mark_references(rec["spike_waveform_features"], kernel_scale=1.0)
        for is_local in (False, True):
            ll_all = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    rec["position_time"][:200] if is_local else None,
                    rec["position"][:200] if is_local else None,
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=is_local,
                    **enc,
                )
            )
            ll_cand = np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    rec["position_time"][:200] if is_local else None,
                    rec["position"][:200] if is_local else None,
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=ref,
                    is_local=is_local,
                    **{**enc, "max_candidate_components": mix.n_components},
                )
            )
            np.testing.assert_allclose(ll_cand, ll_all, **FLOAT32_ROUNDING)


class TestCandidateComponents:
    """``max_candidate_components`` is an approximation tied to contact geometry."""

    def test_max_candidate_components_requires_contact_positions_at_fit(self):
        env, time, position, spikes, marks = _make_overlapping_marks_recording()
        with pytest.raises(ValidationError, match="requires contact_positions"):
            fit_clusterless_probe_mixture_encoding_model(
                time,
                position,
                spikes,
                marks,
                env,
                max_candidate_components=1,
                n_mark_components=2,
                n_em_iterations=0,
                disable_progress_bar=True,
            )

    def test_invalid_max_candidate_components_is_rejected_at_fit(self):
        rec = _make_dense_probe_recording(n_channels=8, n_units=2, duration=6.0)
        with pytest.raises(
            ValidationError,
            match="max_candidate_components must be None or a positive integer",
        ):
            fit_clusterless_probe_mixture_encoding_model(
                rec["position_time"],
                rec["position"],
                rec["spike_times"],
                rec["spike_waveform_features"],
                rec["environment"],
                contact_positions=rec["contact_positions"],
                max_candidate_components=0,
                disable_progress_bar=True,
            )

    def test_candidate_lookup_refuses_a_mixture_without_contact_positions(self):
        """Without geometry there is no peak-contact table to restrict candidates."""
        env, time, position, spikes, marks = _make_overlapping_marks_recording()
        enc = fit_clusterless_probe_mixture_encoding_model(
            time,
            position,
            spikes,
            marks,
            env,
            n_mark_components=2,
            n_em_iterations=0,
            disable_progress_bar=True,
        )
        ref = fit_mark_references(marks, kernel_scale=1.0)
        with pytest.raises(ValidationError, match="requires contact_positions"):
            predict_clusterless_probe_mixture_log_likelihood(
                None,
                None,
                spikes,
                marks,
                time_edges=time_edges_from_centers(time[:100]),
                mark_reference=ref,
                **{**enc, "max_candidate_components": 1},
            )

    def test_max_candidate_components_changed_after_fit_waits_for_refit(self):
        """It changes results, so it is a model parameter: a detector keeps the
        fitted value until the next fit instead of passing the new one to predict."""
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=3, duration=12.0, seed=206
        )
        params = {
            "contact_positions": rec["contact_positions"],
            "max_local_channels": 6,
            "covariance_rank": 3,
            "n_mark_components": 6,
            "n_em_iterations": 0,
            "disable_progress_bar": True,
        }
        decoder = ClusterlessDecoder(
            environments=rec["environment"],
            sampling_frequency=100.0,
            clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params=params,
        ).fit(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
        )
        (enc,) = decoder.encoding_model_.values()
        assert enc["mark_mixtures"][0].n_components > 1
        edges = time_edges_from_centers(rec["position_time"][:200])

        def log_likelihood():
            return decoder.predict(
                rec["spike_times"],
                rec["spike_waveform_features"],
                time_edges=edges,
                return_outputs="log_likelihood",
            ).log_likelihood

        before = log_likelihood()
        decoder.clusterless_algorithm_params = {
            **params,
            "max_candidate_components": 1,
        }
        np.testing.assert_array_equal(log_likelihood(), before)
        assert (
            "max_candidate_components"
            not in _CLUSTERLESS_ALGORITHMS[
                "clusterless_probe_mixture"
            ].execution_settings
        )


class TestMeasuredNoiseWarning:
    """Many-channel electrodes fit without measured noise get one warning."""

    def _fit(self, rec, **params):
        return fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            **{
                "n_mark_components": 2,
                "n_em_iterations": 0,
                "disable_progress_bar": True,
                **params,
            },
        )

    def test_one_warning_per_fit_names_every_many_channel_electrode(self):
        rec = _make_dense_probe_recording(n_channels=8, n_units=2, duration=6.0)
        rec["spike_times"] = rec["spike_times"] * 2
        rec["spike_waveform_features"] = rec["spike_waveform_features"] * 2
        with pytest.warns(ParameterWarning, match="noise_covariances") as record:
            # Inner validation builds several fits; the warning is per call.
            self._fit(rec, n_em_iterations=1, em_validation_blocks=2)
        messages = [
            str(w.message) for w in record if issubclass(w.category, ParameterWarning)
        ]
        assert len(messages) == 1
        assert "electrodes [0, 1]" in messages[0]

    def test_no_warning_with_measured_noise_or_on_tetrodes(self):
        rec = _make_dense_probe_recording(n_channels=8, n_units=2, duration=6.0)
        with warnings.catch_warnings():
            # Overrides this module's filter for the warning.
            warnings.simplefilter("error", ParameterWarning)
            self._fit(rec, noise_covariances=[25.0 * np.eye(8)])
            rec["spike_waveform_features"] = [rec["spike_waveform_features"][0][:, :4]]
            self._fit(rec)


def _contact_distances(contact_positions: np.ndarray) -> np.ndarray:
    """Euclidean distances between contacts, shape (n_contacts, n_contacts)."""
    diff = contact_positions[:, None, :] - contact_positions[None, :, :]
    return np.sqrt(np.sum(diff**2, axis=-1))


def _spatial_noise_covariance(contact_positions: np.ndarray) -> np.ndarray:
    """Noise correlated between near contacts, decaying with distance (40 um)."""
    n_contacts = len(contact_positions)
    return 20.0 * np.exp(-_contact_distances(contact_positions) / 40.0) + 5.0 * (
        np.eye(n_contacts)
    )


def _copy_contact(covariance: np.ndarray, source: int, copy: int) -> np.ndarray:
    """Make contact ``copy`` carry contact ``source``'s signal plus unit noise."""
    mixing = np.eye(len(covariance))
    mixing[copy] = 0.0
    mixing[copy, source] = 1.0
    return mixing @ covariance @ mixing.T + np.eye(len(covariance))


class TestFindCopiedContacts:
    """Far-apart contacts with the same noise, after removing the uniform mode."""

    positions = _make_two_column_probe(32, pitch=20.0)

    def test_flags_only_the_planted_far_pair(self):
        distances = _contact_distances(self.positions)
        assert distances[3, 28] > COPIED_CONTACT_MIN_DISTANCE_UM
        covariance = _copy_contact(_spatial_noise_covariance(self.positions), 3, 28)

        pairs, correlations, pair_distances = find_copied_contacts(
            covariance, self.positions
        )

        np.testing.assert_array_equal(pairs, [[3, 28]])
        assert correlations.shape == (1,)
        assert correlations[0] > COPY_CORRELATION_MIN
        np.testing.assert_allclose(
            pair_distances, [distances[3, 28]], **FLOAT64_ROUNDING
        )

    def test_shared_reference_alone_flags_nothing_and_does_not_hide_a_copy(self):
        clean = _spatial_noise_covariance(self.positions)
        shared_reference = 100.0 * np.ones((32, 32))
        far = _contact_distances(self.positions) > COPIED_CONTACT_MIN_DISTANCE_UM
        raw_sd = np.sqrt(np.diag(clean + shared_reference))
        raw_correlation = (clean + shared_reference) / np.outer(raw_sd, raw_sd)
        # Without removing the uniform mode, every far pair would be flagged.
        assert np.all(raw_correlation[far] > COPIED_CONTACT_MIN_CORRELATION)

        pairs, correlations, distances = find_copied_contacts(
            clean + shared_reference, self.positions
        )
        assert pairs.shape == (0, 2)
        assert correlations.shape == (0,)
        assert distances.shape == (0,)

        copied = _copy_contact(clean, 3, 28) + shared_reference
        pairs, _, _ = find_copied_contacts(copied, self.positions)
        np.testing.assert_array_equal(pairs, [[3, 28]])

    def test_near_neighbours_with_high_correlation_are_not_flagged(self, monkeypatch):
        distances = _contact_distances(self.positions)
        assert distances[3, 5] <= COPIED_CONTACT_MIN_DISTANCE_UM
        covariance = _copy_contact(_spatial_noise_covariance(self.positions), 3, 5)

        pairs, correlations, _ = find_copied_contacts(covariance, self.positions)

        assert pairs.shape == (0, 2)
        assert correlations.shape == (0,)
        # Their correlation is above the threshold: only the distance spares them.
        monkeypatch.setattr(probe_geometry, "COPIED_CONTACT_MIN_DISTANCE_UM", 0.0)
        pairs, _, _ = find_copied_contacts(covariance, self.positions)
        assert [3, 5] in pairs.tolist()

    def test_zero_residual_variance_flags_nothing(self):
        # A purely uniform covariance has no residual after removing the
        # uniform mode; the correlations are undefined and must not be flagged.
        pairs, correlations, distances = find_copied_contacts(
            np.ones((32, 32)), self.positions
        )
        assert pairs.shape == (0, 2)
        assert correlations.shape == (0,)
        assert distances.shape == (0,)

    @pytest.mark.parametrize("n_contacts", [8, 32])
    @pytest.mark.parametrize("shared_reference", [0.0, 4.0, 1000.0])
    @pytest.mark.parametrize("average_referenced", [False, True])
    def test_a_noisy_contact_does_not_make_independent_contacts_look_copied(
        self, n_contacts, shared_reference, average_referenced
    ):
        # Every contact is independent of every other apart from the shared
        # reference; contact 0 has 100 times the noise SD of the rest. A plain
        # shank average would be mostly contact 0's noise, and subtracting it
        # would put that noise on every other contact.
        positions = _make_two_column_probe(n_contacts, pitch=60.0)
        variance = np.ones(n_contacts)
        variance[0] = 1e4
        covariance = np.diag(variance) + shared_reference
        if average_referenced:
            # The recording was already referenced to the plain shank average.
            centering = np.eye(n_contacts) - 1.0 / n_contacts
            covariance = centering @ covariance @ centering

        pairs, _, _ = find_copied_contacts(covariance, positions)

        assert pairs.shape == (0, 2)

    def test_a_noisy_contact_does_not_hide_or_add_to_a_planted_copy(self):
        covariance = _spatial_noise_covariance(self.positions) + 100.0
        covariance[10, 10] += 1e4 * covariance[10, 10]
        covariance = _copy_contact(covariance, 3, 28)

        pairs, correlations, _ = find_copied_contacts(covariance, self.positions)

        np.testing.assert_array_equal(pairs, [[3, 28]])
        assert correlations[0] > COPY_CORRELATION_MIN


class TestCopiedContactWarning:
    """The probe mixture fit warns once per fit about copied contacts."""

    def _fit(self, rec, noise_covariances, **params):
        return fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            **{
                "contact_positions": rec["contact_positions"],
                "noise_covariances": noise_covariances,
                "n_mark_components": 2,
                "n_em_iterations": 0,
                "disable_progress_bar": True,
                **params,
            },
        )

    def _two_electrode_recording(self):
        rec = _make_dense_probe_recording(n_channels=16, n_units=2, duration=6.0)
        positions = rec["contact_positions"][0]
        assert _contact_distances(positions)[0, 15] > COPIED_CONTACT_MIN_DISTANCE_UM
        rec["spike_times"] = rec["spike_times"] * 2
        rec["spike_waveform_features"] = rec["spike_waveform_features"] * 2
        rec["contact_positions"] = [positions, positions]
        clean = _spatial_noise_covariance(positions)
        return rec, clean, _copy_contact(clean, 0, 15)

    def test_one_warning_per_fit_names_the_electrode_and_pair(self):
        rec, clean, copied = self._two_electrode_recording()
        with pytest.warns(DataQualityWarning, match="same signal") as record:
            # Inner validation builds several fits; the warning is per call.
            self._fit(rec, [clean, copied], n_em_iterations=1, em_validation_blocks=2)
        messages = [
            str(w.message) for w in record if issubclass(w.category, DataQualityWarning)
        ]
        assert len(messages) == 1
        assert "electrode 1: contacts 0 and 15" in messages[0]
        assert "electrode 0" not in messages[0]
        assert "real far-field structure" in messages[0]

    def test_no_warning_for_clean_covariances(self):
        rec, clean, _ = self._two_electrode_recording()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DataQualityWarning)
            self._fit(rec, [clean, clean])

    def test_no_warning_without_contact_positions(self):
        rec, _, copied = self._two_electrode_recording()
        with warnings.catch_warnings():
            warnings.simplefilter("error", DataQualityWarning)
            self._fit(rec, [copied, copied], contact_positions=None)

    def test_fit_and_prediction_are_identical_with_the_check(self, monkeypatch):
        rec, _, copied = self._two_electrode_recording()
        params = {"n_em_iterations": 2, "em_validation_blocks": 0}
        with pytest.warns(DataQualityWarning, match="same signal"):
            checked = self._fit(rec, [copied, copied], **params)

        def no_copies(noise_covariance, contact_positions):
            return np.empty((0, 2), dtype=np.int64), np.empty(0), np.empty(0)

        monkeypatch.setattr(
            clusterless_probe_mixture, "find_copied_contacts", no_copies
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", DataQualityWarning)
            unchecked = self._fit(rec, [copied, copied], **params)

        for mix_checked, mix_unchecked in zip(
            checked["mark_mixtures"], unchecked["mark_mixtures"], strict=True
        ):
            assert mix_checked is not None
            assert mix_unchecked is not None
            for field in dataclasses.fields(ProbeMarkMixture):
                np.testing.assert_array_equal(
                    getattr(mix_checked, field.name),
                    getattr(mix_unchecked, field.name),
                    err_msg=field.name,
                )
        for name in ("log_rate_maps", "rate_coefficients"):
            for a, b in zip(checked[name], unchecked[name], strict=True):
                np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(
            checked["summed_ground_process_intensity"],
            unchecked["summed_ground_process_intensity"],
        )
        np.testing.assert_array_equal(
            checked["em_diagnostics"]["train_log_likelihood"],
            unchecked["em_diagnostics"]["train_log_likelihood"],
        )

        time = rec["position_time"]
        edges = time_edges_from_centers(time)
        reference = fit_mark_references(
            rec["spike_waveform_features"], kernel_scale=1.0
        )
        log_likelihoods = [
            np.asarray(
                predict_clusterless_probe_mixture_log_likelihood(
                    time,
                    rec["position"],
                    rec["spike_times"],
                    rec["spike_waveform_features"],
                    time_edges=edges,
                    mark_reference=reference,
                    is_local=False,
                    **model,
                )
            )
            for model in (checked, unchecked)
        ]
        assert np.all(np.isfinite(log_likelihoods[0]))
        np.testing.assert_array_equal(log_likelihoods[0], log_likelihoods[1])


def test_em_log_likelihood_is_finite_where_a_rate_overflows_without_exposure():
    """Two exposed positions with very different rates, under a prior too weak to
    limit the slope between them, make the rate at a third, of zero weight,
    overflow. It adds nothing to the expected count, so every iteration's log
    likelihood is finite, and EM stops once it no longer rises."""
    env = Environment(environment_name="", place_bin_size=2.0)
    env.fit_place_grid(np.linspace(0, 60, 61)[:, None], infer_track_interior=False)
    position = np.repeat([20.0, 21.0, 45.0], 200)[:, None]
    spike_times = np.concatenate(
        [np.linspace(0.05, 1.9, 2), np.linspace(2.05, 3.9, 200)]
    )
    model = fit_clusterless_probe_mixture_encoding_model(
        np.arange(len(position)) * 0.01,
        position,
        [spike_times],
        [np.random.default_rng(0).normal(size=(len(spike_times), 4))],
        env,
        weights=np.repeat([1.0, 1.0, 0.0], 200),
        n_mark_components=1,
        log_rate_prior_std=1000.0,
        em_validation_blocks=0,
        emission_knot_spacing=15.0,
        disable_progress_bar=True,
    )
    trace = model["em_diagnostics"]["train_log_likelihood"]
    assert np.all(np.isfinite(trace))
    assert len(trace) < 10  # of 100 iterations
