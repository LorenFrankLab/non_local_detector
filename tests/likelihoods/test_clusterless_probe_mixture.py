"""Tests for ``clusterless_probe_mixture`` and ``ProbeGeometry``."""

from __future__ import annotations

import dataclasses
import warnings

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
from tests.likelihoods.conftest import (
    EXACT,
    FLOAT32_ROUNDING,
    capture_variational_fits,
    tolerance,
    variational_fit_argument,
)

# The simulated shanks here (8-32 channels) are mostly fit without measured
# noise. The warning that asks for it is tested in TestMeasuredNoiseWarning and
# is incidental everywhere else.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Clusterless probe mixture. electrodes .* no noise_covariances:UserWarning"
)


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
    import jax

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


def _stacked_statistics(sums):
    """``_BatchStatistics`` of electrodes' ``(mass, first, scatter)`` float64 sums.

    Call inside ``_float64_context()``. The position-cell counts, which the
    mark M-step does not use, are empty.
    """
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _BatchStatistics,
    )

    mass, first, scatter = (
        jnp.stack([jnp.asarray(part, dtype=jnp.float64) for part in parts])
        for parts in zip(*sums, strict=True)
    )
    return _BatchStatistics(
        cell_counts=jnp.zeros((len(sums), 0, mass.shape[1]), jnp.float64),
        mass=mass,
        first=first,
        scatter=scatter,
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
        np.testing.assert_allclose(cov_list[0], noise[:6, :6])
        np.testing.assert_allclose(cov_list[1], noise[6:, 6:])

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
            assert eigvals[-1] / eigvals[0] == pytest.approx(2.0)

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

        np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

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
        assert np.all(np.isfinite(f32))
        np.testing.assert_allclose(f32, exact, rtol=1e-5, atol=1e-3)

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
            np.testing.assert_allclose(means[k], expected_mean, rtol=1e-12)
            np.testing.assert_allclose(
                covariances[k], expected_cov, rtol=1e-9, atol=1e-9
            )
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
            np.testing.assert_allclose(blocked, single, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "stretch", [1.0, 3e3], ids=["unit scale", "one direction times 3e3"]
)
@pytest.mark.parametrize("whitened", [True, False])
def test_device_full_support_mark_m_step_matches_the_host_m_step(whitened, stretch):
    """From the same float64 sums (``_support_block_scatter``), the device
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
    import jax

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
            _stacked_statistics([sums]),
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
    assert np.max(np.abs(gram - np.eye(n_ch))) <= 1e-12
    assert bool(orthonormal[0])


@pytest.mark.parametrize(
    "second_channels", [5, 4], ids=["same channels", "one channel fewer"]
)
def test_device_mark_m_step_of_a_padded_batch_matches_each_electrode(second_channels):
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
    import jax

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
            _stacked_statistics([sums for _, _, sums in electrodes]),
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
            _stacked_statistics(sums),
            _batch_parameters(mixtures, len(n_valid), n_channels),
            jnp.ones(len(mixtures), dtype=jnp.float64),
            all_full_support=False,
        )
    assert np.all(np.asarray(orthonormal))
    # Each basis is the identity on its support to float64 rounding.
    basis = np.where(np.asarray(updated.support_mask)[..., None], updated.basis, 0.0)
    gram = np.einsum("ekcr,ekcs->ekrs", basis, basis)[..., :6, :6]
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(6), gram.shape), atol=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e6], ids=["unit scale", "marks times 1e6"])
def test_device_local_support_mark_m_step_matches_the_host_m_step(scale):
    """From the same float64 sums (``_support_block_scatter``), the device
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
    import jax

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
            _stacked_statistics([sums for _, _, sums in electrodes]),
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
    E-step's passes (the first electrode in one, the other two in another),
    with each electrode's float64 position-cell counts, masses and mark sums,
    added up over the passes. The batches end in empty blocks (six filled
    of eight, three of four for the last electrode on its own, and in the
    passes one and five of eight), which are skipped, and padding
    components get nothing. The second electrode's bases are not
    orthonormal, so it is scored by the Woodbury densities while the others
    use the full-rank ones, also in the passes except that the second pass
    scores the third electrode by the Woodbury densities too."""
    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_BLOCK,
        _batch_columns,
        _batch_e_step_inputs,
        _batch_log_rates,
        _batch_parameters,
        _BatchStatistics,
        _count_layout,
        _e_step_batch,
        _e_step_block,
        _e_step_blocks,
        _electrode_e_step,
        _electrode_inputs,
        _electrode_log_likelihoods,
        _ElectrodeEvents,
        _full_rank_projection,
        _orthonormal_bases,
        _pass_e_step,
        _soft_counts_and_mass,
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
                jnp.asarray(orthonormal),
                all_full_support=True,
                full_rank_eligible=True,
                tail_df=None,
            )
        )
        electrode_parameters, electrode_log_rates = _electrode_inputs(
            parameters, rates, columns
        )

        # The device-statistics E-step, in two passes of full blocks.
        statistics = _BatchStatistics(
            cell_counts=jnp.zeros((3, n_cells, n_padded), jnp.float64),
            mass=jnp.zeros((3, n_padded), jnp.float64),
            first=jnp.zeros((3, n_padded, n_ch), jnp.float64),
            scatter=jnp.zeros((3, n_padded, n_ch, n_ch), jnp.float64),
        )
        pass_ll = np.zeros(3)
        for positions, full_rank in (((0,), True), ((1, 2), False)):
            pass_spikes, pass_layout = _spike_batch(
                [v if e in positions else None for e, v in enumerate(electrodes)],
                n_ch,
                block=_E_STEP_BLOCK,
                n_blocks=8,
                float32_marks=False,
            )
            assert int(pass_spikes.n_filled) == sum(
                _e_step_blocks([n_spikes[e] for e in positions], _E_STEP_BLOCK)[1]
            )
            counts = _count_layout(
                [(events[e], electrodes[e][0]) for e in positions],
                sample_cells,
                n_cells,
                _E_STEP_BLOCK,
                8,
                n_ch,
            )
            ll, n_unscorable, statistics = _pass_e_step(
                pass_spikes,
                counts,
                _batch_e_step_inputs(
                    _batch_log_rates(rates, columns),
                    pass_spikes.pivot,
                    parameters,
                    all_full_support=True,
                    full_rank=full_rank,
                    n_electrodes=len(columns),
                )[0],
                statistics,
                all_full_support=True,
                full_rank=full_rank,
                tail_df=None,
            )
            ll = np.asarray(ll)
            assert int(n_unscorable) == 0
            np.testing.assert_array_equal(ll[int(pass_spikes.n_filled) :], 0.0)
            for e in positions:
                pass_ll[e] = _electrode_log_likelihoods(ll, pass_layout)[e]
        statistics = jax.device_get(statistics)
    assert block_unscorable.sum() == 0
    np.testing.assert_array_equal(block_ll[6:], 0.0)

    for e, (mixture, values, ev) in enumerate(
        zip(mixtures, electrodes, events, strict=True)
    ):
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
            np.sum(block_ll[blocks], dtype=np.float64), float(ref_ll), rtol=1e-6
        )

        np.testing.assert_allclose(pass_ll[e], float(ref_ll), **FLOAT32_ROUNDING)

        # The training E-step on the host: one call per electrode, on its own
        # spikes.
        own_spikes, own_layout = _spike_batch([values], n_ch)
        n_filled = own_layout.n_blocks[0]
        assert own_spikes.marks.shape[0] == (4 if e == 2 else n_filled)
        with _float64_context():
            own_ll, own_unscorable, resp_l, resp_r = jax.device_get(
                _electrode_e_step(
                    own_spikes,
                    electrode_parameters[e],
                    electrode_log_rates[e],
                    all_full_support=True,
                    full_rank=orthonormal[e],
                    tail_df=None,
                )
            )
        assert own_unscorable == 0
        # Skipped blocks and padding components get nothing.
        np.testing.assert_array_equal(own_ll[n_filled:], 0.0)
        np.testing.assert_array_equal(resp_l[n_filled:], 0.0)
        np.testing.assert_array_equal(resp_l[..., n_comp:], 0.0)
        np.testing.assert_array_equal(resp_r[..., n_comp:], 0.0)
        got_l = resp_l.reshape(-1, n_padded)[: n_spikes[e], :n_comp]
        got_r = resp_r.reshape(-1, n_padded)[: n_spikes[e], :n_comp]
        np.testing.assert_allclose(got_l, ref_l, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(got_r, ref_r, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(
            np.sum(own_ll, dtype=np.float64), float(ref_ll), rtol=1e-6
        )

        # The device statistics: nothing for padding components, and the
        # counts, masses and mark sums against float64 sums of the host
        # call's responsibilities, which another compiled call (and another
        # density form, for the third electrode) may round differently in
        # float32.
        cell_counts = statistics.cell_counts[e]
        component_mass = statistics.mass[e]
        first = statistics.first[e]
        scatter = statistics.scatter[e]
        np.testing.assert_array_equal(cell_counts[:, n_comp:], 0.0)
        np.testing.assert_array_equal(component_mass[n_comp:], 0.0)
        np.testing.assert_array_equal(first[n_comp:], 0.0)
        np.testing.assert_array_equal(scatter[n_comp:], 0.0)
        expected_counts, _ = _soft_counts_and_mass(
            ev, (got_l, got_r), sample_cells, n_cells
        )
        np.testing.assert_allclose(
            cell_counts[:, :n_comp], expected_counts, **FLOAT32_ROUNDING
        )
        gamma = left_share[:, None] * got_l + right_share[:, None] * got_r
        mass = gamma.sum(axis=0)
        means, covariances = _weighted_full_support_moments(marks, gamma, mass)
        np.testing.assert_allclose(component_mass[:n_comp], mass, rtol=1e-5)
        np.testing.assert_allclose(
            first[:n_comp] / component_mass[:n_comp, None], means, rtol=0, atol=1e-5
        )
        support = mixture.support_indices
        np.testing.assert_allclose(
            scatter[:n_comp] / component_mass[:n_comp, None, None],
            covariances[
                np.arange(n_comp)[:, None, None],
                support[..., None],
                support[:, None, :],
            ],
            rtol=0,
            atol=1e-5,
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


@pytest.mark.parametrize("n_spikes", [300, 9000])
def test_device_cell_counts_match_the_host_counts(n_spikes):
    """The device E-step's float64 position-cell counts and component masses,
    added block by block to each block's electrode, are the host's sums up to
    float64 rounding: spikes outside the support and zero-share sides add
    nothing, and neither do the padded E-step rows, whose responsibilities
    are not zero. Two electrodes share a pass of 4096-spike blocks: the
    first, of 300 spikes (one short block) or 9000 (three blocks), the
    second of 5000 (two blocks), then an empty block; a third electrode is
    outside the pass and gets nothing."""
    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_BLOCK,
        _add_counts,
        _block_counts,
        _count_layout,
        _e_step_blocks,
        _ElectrodeEvents,
        _soft_counts_and_mass,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(17)
    n_samples, n_cells, n_comp, block = 2000, 37, 5, _E_STEP_BLOCK
    spike_counts = (n_spikes, 5000)

    def electrode(n):
        left = np.sort(rng.integers(-1, n_samples - 1, size=n))
        right = np.where(left >= 0, left + 1, -1)
        right[rng.uniform(size=n) < 0.05] = -1  # right sample outside the support
        left_share = rng.uniform(0.0, 1.0, n)
        left_share[rng.uniform(size=n) < 0.1] = 0.0
        right_share = rng.uniform(0.0, 1.0, n)
        responsibilities = tuple(
            (rng.dirichlet(np.ones(n_comp), size=n) * 0.9).astype(np.float32)
            for _ in range(2)
        )
        events = _ElectrodeEvents(
            left=left,
            right=right,
            left_share=left_share,
            right_share=right_share,
            total_weight=left_share + right_share,
        )
        return events, responsibilities

    sample_cells = rng.integers(n_cells, size=n_samples)
    electrodes = [electrode(n) for n in spike_counts]
    _, own_blocks = _e_step_blocks(spike_counts, block)
    n_blocks = sum(own_blocks) + 1
    # The empty block's electrode is the first's, as in a pass.
    block_electrode = np.repeat([0, 1, 0], [*own_blocks, 1])

    def padded(side):
        return jnp.asarray(
            np.concatenate(
                [
                    np.pad(
                        resp[side],
                        ((0, n_own * block - len(resp[side])), (0, 0)),
                        constant_values=0.5,
                    )
                    for (_, resp), n_own in zip(electrodes, own_blocks, strict=True)
                ]
                + [np.full((block, n_comp), 0.5, np.float32)]
            ).reshape(n_blocks, block, n_comp)
        )

    with _float64_context():
        layout = _count_layout(
            [(events, np.zeros((len(events.left), 1))) for events, _ in electrodes],
            sample_cells,
            n_cells,
            block,
            n_blocks,
            1,
        )
        assert layout.order.shape == (n_blocks, 2 * block)
        # The scatter is told its rows are distinct: each block's must be.
        for rows in np.asarray(layout.run_cell):
            assert np.unique(rows).size == rows.size
        sums = (
            jnp.zeros((3 * n_cells + 2 * block, n_comp), jnp.float64),
            jnp.zeros((3, n_comp), jnp.float64),
        )

        @jax.jit
        def add(sums, resp_left, resp_right, layout, index, electrode):
            block_counts = _block_counts(resp_left, resp_right, layout, index)
            return _add_counts(sums, block_counts, layout, index, electrode)

        blocks_l, blocks_r = padded(0), padded(1)
        for index in range(n_blocks):
            sums = add(
                sums,
                blocks_l[index],
                blocks_r[index],
                layout,
                index,
                block_electrode[index],
            )
        counts = np.asarray(sums[0][: 3 * n_cells]).reshape(3, n_cells, n_comp)
        mass = np.asarray(sums[1])
    assert counts.dtype == np.float64
    for e, (events, resp) in enumerate(electrodes):
        expected, expected_mass = _soft_counts_and_mass(
            events, resp, sample_cells, n_cells
        )
        np.testing.assert_allclose(counts[e], expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(
            expected_mass,
            events.left_share @ resp[0] + events.right_share @ resp[1],
        )
        np.testing.assert_allclose(mass[e], expected_mass, rtol=1e-12)
    np.testing.assert_array_equal(counts[2], 0.0)
    np.testing.assert_array_equal(mass[2], 0.0)


def test_cell_count_matrix_joins_device_counts_on_the_device():
    """Every electrode's position-cell counts, without its padding components,
    joined one row per rate map in electrode order: device counts give the
    host counts' float64 matrix, joined on their device without a read-back.
    On the device the electrodes' counts are stacked per batch, here the
    first and third electrodes in one batch and the second in another of a
    different padded width."""
    import types

    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _BatchStatistics,
        _ElectrodeStatistics,
        _EMRun,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(23)
    n_cells = 11
    n_components = (5, 8, 3)
    host_counts = [rng.uniform(0.0, 3.0, (n_cells, n)) for n in (6, 8, 6)]
    for counts, n in zip(host_counts, n_components, strict=True):
        counts[:, n:] = -1.0  # the padding; zero from an E-step, -1 to be seen
    run = types.SimpleNamespace(
        _templates=[types.SimpleNamespace(n_components=n) for n in n_components],
        fitted_indices=[0, 1, 2],
        _batch_positions=[(0, 0), (1, 0), (0, 1)],
    )

    expected = np.concatenate(
        [c[:, :n].T for c, n in zip(host_counts, n_components, strict=True)]
    )
    host = _EMRun._cell_count_matrix(
        run,
        [
            _ElectrodeStatistics(cell_counts=c, mass=None, responsibilities=None)
            for c in host_counts
        ],
    )
    with _float64_context():
        device_statistics = [
            _BatchStatistics(
                cell_counts=jnp.asarray(np.stack(counts)),
                mass=None,
                first=None,
                scatter=None,
            )
            for counts in ([host_counts[0], host_counts[2]], [host_counts[1]])
        ]
    with jax.transfer_guard_device_to_host("disallow"):
        device = _EMRun._cell_count_matrix(run, device_statistics)

    assert isinstance(host, np.ndarray)
    np.testing.assert_array_equal(host, expected)
    assert isinstance(device, jax.Array)
    assert device.dtype == jnp.float64
    assert device.devices() == device_statistics[0].cell_counts.devices()
    np.testing.assert_array_equal(np.asarray(device), expected)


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
        np.testing.assert_allclose(d, h, rtol=1e-9, atol=1e-300)


@pytest.mark.parametrize(
    ("n_mark_components", "mark_scale", "n_padding_components"),
    [(6, 1.0, 0), (9, 0.02, 1)],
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
    each with a component count the kernel takes as it is and with one it
    pads. The padded case scales the marks to whitened norms of about 2 to 6,
    near enough to 0 that a padding component (mean 0, identity covariance)
    would take responsibility if it were not masked."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.common.padding import padded_tile_count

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
    assert (
        padded_tile_count(mixture.n_components) - mixture.n_components
        == n_padding_components
    )
    whitened = mixture.whiten_marks(marks)
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(marks))
    spikes = _position_free_events(len(marks))
    # The reference is the host's NumPy path.
    host = cpm._position_free_statistics(
        mixture, whitened, np.log(12.0), log_background, *spikes, on_accelerator=False
    )
    device = cpm._position_free_statistics_device(
        mixture, whitened, np.log(12.0), log_background, *spikes
    )
    _assert_statistics_match(device, host)


@pytest.mark.parametrize(
    ("block", "spike_counts"),
    [
        pytest.param(None, (130, 171, 213, 256), id="one-padded-block"),
        pytest.param(64, (130, 250), id="several-blocks"),
    ],
)
def test_device_position_free_statistics_share_kernels_across_spike_counts(
    block, spike_counts, monkeypatch
):
    """Electrodes with different spike counts share one compiled device kernel
    (the dispatch is forced each way, so this holds on a CPU and on an
    accelerator): spike counts in one padded size below a block, and spike
    counts of several blocks, which go through block by block. The padding
    rows leave the counts and masses equal to the host's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    if block is not None:
        monkeypatch.setattr(cpm, "_POSITION_FREE_BLOCK", block)

    marks, mixture = _small_probe_mixture()
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(marks))
    log_rate = np.log(12.0)
    assert len(marks) >= max(spike_counts)
    whitened = [mixture.whiten_marks(marks[:n]) for n in spike_counts]
    spikes = [_position_free_events(n) for n in spike_counts]

    def statistics(on_accelerator):
        return [
            cpm._position_free_statistics(
                mixture,
                w,
                log_rate,
                log_background[: len(w)],
                *events,
                on_accelerator=on_accelerator,
            )
            for w, events in zip(whitened, spikes, strict=True)
        ]

    # The reference is the host's NumPy path.
    host = statistics(False)
    kernel = cpm._position_free_statistics_block
    kernel.clear_cache()
    device = statistics(True)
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
    host = cpm._position_free_statistics(
        mixture, whitened, np.log(12.0), log_background, *spikes, on_accelerator=False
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
        mixture, whitened, np.log(12.0), log_background, *spikes
    )
    assert calls == [kernel_used] * 5
    _assert_statistics_match(device, host)


def test_device_position_free_statistics_take_fewer_rows_with_many_cells(
    monkeypatch,
):
    """Blocks hold fewer rows where the one-hot spread of many position cells
    would exceed ``_POSITION_FREE_SPREAD_BYTES``; the sums are the host's."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    marks, mixture = _small_probe_mixture()
    whitened = mixture.whiten_marks(marks)[:300]
    log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(whitened))
    spikes = _position_free_events(len(whitened))
    n_cells = spikes[2]
    host = cpm._position_free_statistics(
        mixture, whitened, np.log(12.0), log_background, *spikes, on_accelerator=False
    )
    monkeypatch.setattr(cpm, "_POSITION_FREE_SPREAD_BYTES", 16 * n_cells * 64)
    rows = []
    kernel = cpm._position_free_statistics_block

    def spy(marks, *args, **kwargs):
        rows.append(len(marks))
        return kernel(marks, *args, **kwargs)

    monkeypatch.setattr(cpm, "_position_free_statistics_block", spy)
    device = cpm._position_free_statistics_device(
        mixture, whitened, np.log(12.0), log_background, *spikes
    )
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

    e_step = cpm._pass_e_step

    def recorded(*args, **kwargs):
        calls.append(kwargs["full_rank"])
        return e_step(*args, **kwargs)

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_electrode_e_step", None)
    monkeypatch.setattr(cpm, "_pass_e_step", recorded)
    device = fit()
    # One pass (the electrode's) per E-step (iteration 0 and five more),
    # each computing the M-step's statistics with the full-rank densities.
    assert len(marks) == 1
    assert calls == [True] * 6
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        device["log_rate_maps"][0], host["log_rate_maps"][0], rtol=0, atol=1e-3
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
    assert woodbury_error < 1e-2
    assert np.max(np.abs(full_rank - exact)) <= 1.5 * woodbury_error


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
    np.testing.assert_allclose(woodbury, exact, rtol=0, atol=1e-9)
    np.testing.assert_allclose(projected, exact, rtol=0, atol=1e-9)

    projected, woodbury = densities(jnp.float32)
    woodbury_error = np.max(np.abs(woodbury - exact))
    assert woodbury_error < 1e-2
    assert np.max(np.abs(projected - exact)) <= 1.5 * woodbury_error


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
    np.testing.assert_allclose(projected, woodbury, rtol=1e-6)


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


def test_silent_channel_update_maximizes_expected_complete_data_likelihood():
    """The background mean and the noise variance of a channel no component
    covers maximize the expected complete-data log likelihood when part of each
    spike belongs to the background ``beta q(m)``, which does not depend on
    them: only the component responsibilities of components that leave a
    channel off their support weigh that channel's marks."""
    from dataclasses import replace

    from scipy.optimize import minimize

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _log_component_density_whitened,
        _mark_m_step,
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

    def negative_expected_log_likelihood(params: np.ndarray) -> float:
        candidate = replace(
            previous,
            background_mean=params[:n_ch],
            noise_variance=np.concatenate(
                [previous.noise_variance[:4], np.exp(params[n_ch:])]
            ),
        )
        log_density = _log_component_density_whitened(candidate, marks)
        return -float(np.sum(gamma * log_density) / np.sum(gamma))

    best = minimize(
        negative_expected_log_likelihood,
        np.zeros(n_ch + 1),
        method="BFGS",
    )
    assert best.success, best.message
    # The numerical maximizer is accurate to ~1e-5 (gradient tolerance).
    np.testing.assert_allclose(
        updated.background_mean, best.x[:n_ch], rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(
        updated.noise_variance[4], np.exp(best.x[n_ch]), rtol=1e-4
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
        _covariances_of_factors(q, lam, noise), expected, rtol=0, atol=1e-12
    )
    gram = np.einsum("ncr,ncs->nrs", q[:, :, :n_factors], q[:, :, :n_factors])
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(n_factors), gram.shape), rtol=0, atol=1e-12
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
            rtol=0,
            atol=1e-10,
            err_msg=f"component {k}",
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
            rtol=0,
            atol=1e-9,
            err_msg=f"component {k}",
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
        gram, np.broadcast_to(np.eye(mixture.basis_rank), gram.shape), atol=1e-12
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
    import jax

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
            **tolerance(True),
            err_msg=name,
        )
    # A factor's direction is arbitrary where the component's variances equal
    # the noise's (on an A100 one component's factors differ), so the factors
    # are compared through the component densities they give at the marks.
    # Measured max relative difference: 2e-15 on a CPU, 1e-15 on an A100.
    np.testing.assert_allclose(
        shared_count.log_component_density(marks),
        own_count.log_component_density(marks),
        **tolerance(True),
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


def _support_sums_from_responsibilities(
    marks,
    left_share,
    right_share,
    resp_left,
    resp_right,
    mixture,
    n_components,
    block,
    n_channels=None,
):
    """The mark M-step's device sums of one electrode from given responsibilities.

    The spikes are laid out in E-step blocks of ``block`` rows (a power-of-two
    number of blocks, the last ones empty), ``resp_left`` and ``resp_right``,
    shape (n_spikes, n_mixture_components), as float32 blocks with
    ``n_components`` columns, and the supports padded to ``n_components``
    components and ``n_channels`` channels (by default the mixture's own) by
    ``_batch_parameters``, the marks with zero channels up to ``n_channels``
    (by default their own). Returns the float64 mass, the weighted mark
    sums (as ``_pass_e_step`` adds them, a block at a time) and
    ``_support_block_scatter``'s sums, on the host.
    """
    from functools import partial

    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _float64_context,
        _support_block_scatter,
    )

    n_spikes = len(marks)
    n_filled = -(-n_spikes // block)
    n_blocks = 1 << (n_filled - 1).bit_length()

    def blocked(values, dtype, width=None):
        tail = () if values.ndim == 1 else (width or values.shape[1],)
        padded = np.zeros((n_blocks * block, *tail), dtype)
        padded[tuple(map(slice, values.shape))] = values
        return jnp.asarray(padded.reshape(n_blocks, block, *tail))

    mass = np.zeros(n_components)
    mass[: mixture.n_components] = left_share @ resp_left.astype(
        np.float64
    ) + right_share @ resp_right.astype(np.float64)

    # The E-step's share-weighted float64 responsibilities.
    gamma = left_share[:, None] * resp_left.astype(np.float64) + right_share[
        :, None
    ] * resp_right.astype(np.float64)

    with _float64_context():
        parameters = _batch_parameters(
            [mixture], n_components, n_channels or mixture.n_channels
        )
        marks_channels = n_channels or marks.shape[1]
        width = parameters.support_mask.shape[2]
        blocked_marks = blocked(marks, np.float64, n_channels)
        blocked_gamma = blocked(gamma, np.float64, n_components)
        first = jnp.zeros((1, n_components, marks_channels), jnp.float64)
        for b in range(n_filled):
            first = first + jnp.einsum(
                "bk,bc->kc",
                blocked_gamma[b],
                blocked_marks[b],
                precision=jax.lax.Precision.HIGHEST,
            )
        scatter = jax.device_get(
            jax.jit(
                partial(
                    _support_block_scatter,
                    all_full_support=mixture.all_full_support,
                )
            )(
                blocked_marks,
                blocked_gamma,
                jnp.zeros(n_blocks, jnp.int32),
                parameters.support_indices,
                parameters.support_mask,
                jnp.asarray(mass[None], dtype=jnp.float64),
                first,
                jnp.zeros((1, *parameters.support_mask.shape[1:], width), jnp.float64),
                jnp.asarray(n_filled, dtype=jnp.int32),
            )
        )
    return mass, np.asarray(first[0]), scatter[0]


def _scatter_test_mixture(support_indices, support_mask):
    """A Gaussian mixture on the given supports (only its supports matter)."""
    n_comp, c_loc = support_indices.shape
    n_ch = int(support_indices.max()) + 1
    return ProbeMarkMixture(
        weights=np.full(n_comp, 1.0 / n_comp),
        means=np.zeros((n_comp, c_loc)),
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


def _two_pass_reference(marks, gamma, mixture, width):
    """NumPy float64 sums of ``_support_block_scatter``, scatter by two passes.

    Each component's weighted scatter on its support about its own weighted
    mean, ``sum_i gamma_ik (y_iS - mu_kS)(y_iS - mu_kS)^T``, with ``width``
    support slots (zero past the mixture's own and on its padding slots).
    Also returns each component's weighted second moment about the spikes'
    weighted mean on its support (the one-pass form's error scale) and about
    its own mean (the two-pass form's), shape (n_components,).
    """
    mass = gamma.sum(axis=0)
    first = gamma.T @ marks
    pivot = first.sum(axis=0) / mass.sum()
    n_comp = mixture.n_components
    scatter = np.zeros((n_comp, width, width))
    about_pivot = np.zeros(n_comp)
    about_mean = np.zeros(n_comp)
    for k in range(n_comp):
        mask = mixture.support_mask[k]
        channels = mixture.support_indices[k]
        deviation = (marks[:, channels] - first[k, channels] / mass[k]) * mask
        c_loc = len(channels)
        scatter[k, :c_loc, :c_loc] = (gamma[:, k : k + 1] * deviation).T @ deviation
        about_mean[k] = gamma[:, k] @ np.sum(deviation**2, axis=1)
        about_pivot[k] = gamma[:, k] @ np.sum(
            ((marks[:, channels] - pivot[channels]) * mask) ** 2, axis=1
        )
    return first, scatter, about_pivot, about_mean


def _scatter_inputs(rng, n_spikes, centers, spread, n_comp):
    """Marks around ``centers`` and float32 responsibilities of ``n_comp``
    components, shared with a background; a seventh of the spikes have a
    zero right share and a ninth both shares zero."""
    labels = rng.integers(len(centers), size=n_spikes)
    marks = centers[labels] + spread * rng.normal(size=(n_spikes, centers.shape[1]))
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
    return marks, left_share, right_share, resp_left, resp_right, gamma


@pytest.mark.parametrize(
    ("n_blocks", "n_filled"),
    [
        pytest.param(64, 19, id="partial last chunk"),
        pytest.param(64, 32, id="whole chunks"),
        pytest.param(64, 0, id="no filled block"),
        pytest.param(4, 3, id="fewer blocks than a chunk"),
    ],
)
def test_chunk_loop_adds_the_filled_blocks_in_order(n_blocks, n_filled):
    """The chunked loop gives a loop over the blocks: each filled block's
    values added in block order (an order-sensitive sum here), its outputs
    at its index, the blocks of chunks past the last filled one never run
    (zero outputs), and the last chunk's blocks past the filled ones run
    (the E-step's are empty and add nothing)."""
    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_CHUNK,
        _filled_chunk_loop,
    )

    chunk = min(_E_STEP_CHUNK, n_blocks)
    values = jnp.asarray(np.random.default_rng(0).normal(size=n_blocks))

    @jax.jit
    def run(n_filled):
        return _filled_chunk_loop(
            lambda b: ((b + 1, values[b]), values[b]),
            lambda total, value, b: 2.0 * total + value,
            n_blocks,
            n_filled,
            jnp.asarray(0.0, values.dtype),
            chunk,
        )

    (index, outputs), total = run(jnp.asarray(n_filled, jnp.int32))
    n_run = -(-n_filled // chunk) * chunk
    expected = 0.0
    for b in range(n_run):
        expected = 2.0 * expected + float(values[b])
    np.testing.assert_allclose(float(total), expected, **FLOAT32_ROUNDING)
    np.testing.assert_array_equal(
        np.asarray(index), np.r_[np.arange(1, n_run + 1), np.zeros(n_blocks - n_run)]
    )
    np.testing.assert_array_equal(
        np.asarray(outputs),
        np.r_[np.asarray(values)[:n_run], np.zeros(n_blocks - n_run)],
    )


@pytest.mark.parametrize(
    ("n_blocks", "n_channels", "expected"),
    [
        pytest.param(128, 32, 16, id="32 channels: the most blocks"),
        pytest.param(4, 32, 4, id="fewer blocks than a chunk"),
        pytest.param(128, 96, 4, id="96 channels: a power of two in the budget"),
        pytest.param(128, 384, 1, id="384 channels: one block"),
    ],
)
def test_chunk_keeps_its_workspace_in_the_budget(n_blocks, n_channels, expected):
    """A pass's loops run as many blocks at once as keep the chunk's
    workspace (here 4,096 spikes x 64 components x the channels per block)
    within the budget, at most 16 and at least one, a power of two that
    divides the pass's blocks."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_CHUNK_ELEMENTS,
        _e_step_chunk,
    )

    block_elements = 4096 * 64 * n_channels
    chunk = _e_step_chunk(n_blocks, block_elements)
    assert chunk == expected
    assert n_blocks % chunk == 0
    assert chunk == 1 or chunk * block_elements <= _E_STEP_CHUNK_ELEMENTS


@pytest.mark.parametrize(
    ("n_blocks", "block", "n_channels", "c_loc"),
    [
        pytest.param(16, 256, 384, 192, id="256 spikes, 192 of 384 channels"),
        pytest.param(16, 128, 512, 512, id="128 spikes, 512 channels"),
        pytest.param(16, 4096, 64, 16, id="4096 spikes, 16 of 64 channels"),
        pytest.param(128, 4096, 384, 384, id="4096 spikes, 384 channels"),
    ],
)
def test_two_pass_scatter_keeps_its_workspace_in_the_budget(
    n_blocks, block, n_channels, c_loc
):
    """XLA's temporary memory for a pass's two-pass scatter sums (64
    components on supports of ``c_loc`` slots) stays within the chunk budget
    (``_E_STEP_CHUNK_ELEMENTS`` float64 elements, or one block's workspace
    where that is more) and the loops' carried sums. A block's workspace
    is its marks on the supports, their deviations from the means and the
    weighted deviations, ``(block, K, c_loc)`` each, and the chunks'
    products, ``(splits, K, c_loc, c_loc)``. The carried float64 scatter
    sums, ``(K, c_loc, c_loc)`` per electrode, are held at most four times:
    the loop's carry in and out, a chunk's update and the scatter-add's
    result."""
    from functools import partial

    import jax
    import jax.numpy as jnp

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_CHUNK_ELEMENTS,
        _scatter_splits,
        _support_block_scatter,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    n_components = 64
    with _float64_context():
        compiled = (
            jax.jit(partial(_support_block_scatter, all_full_support=False))
            .lower(
                jax.ShapeDtypeStruct((n_blocks, block, n_channels), jnp.float64),
                jax.ShapeDtypeStruct((n_blocks, block, n_components), jnp.float64),
                jax.ShapeDtypeStruct((n_blocks,), jnp.int32),
                jax.ShapeDtypeStruct((1, n_components, c_loc), jnp.int32),
                jax.ShapeDtypeStruct((1, n_components, c_loc), jnp.bool_),
                jax.ShapeDtypeStruct((1, n_components), jnp.float64),
                jax.ShapeDtypeStruct((1, n_components, n_channels), jnp.float64),
                jax.ShapeDtypeStruct((1, n_components, c_loc, c_loc), jnp.float64),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
            .compile()
        )
    workspace = (
        3 * block * n_components * c_loc
        + _scatter_splits(block, c_loc) * n_components * c_loc**2
    )
    carried = 4 * n_components * c_loc**2
    bound = 8 * (max(_E_STEP_CHUNK_ELEMENTS, workspace) + carried)
    assert compiled.memory_analysis().temp_size_in_bytes <= bound


@pytest.mark.parametrize(
    ("n_blocks", "n_channels"),
    [
        pytest.param(16, 62, id="62 channels, 16 blocks"),
        pytest.param(64, 62, id="62 channels, 64 blocks"),
        pytest.param(16, 32, id="32 channels, 16 blocks"),
    ],
)
def test_one_pass_scatter_keeps_its_workspace_in_the_budget(n_blocks, n_channels):
    """XLA's temporary memory for a pass's one-pass scatter sums (64
    components spanning every channel of 4,096-spike blocks) stays within
    the chunk budget (``_E_STEP_CHUNK_ELEMENTS`` float64 elements, or one
    block's workspace where that is more), a chunk's sums and the loops'
    carried sums. A block's workspace is its marks and responsibilities,
    and the deviations and their channel-pair products, held twice: on
    their own and concatenated for the one matrix product. A chunk's sums, ``(K, channels + pairs)`` per
    block of at most 16, and the carried sums, ``(K, channels + pairs)``
    per electrode, are held at most four times each; the scatter about the
    means, ``(K, channels, channels)``, twice."""
    from functools import partial

    import jax
    import jax.numpy as jnp

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_CHUNK_ELEMENTS,
        _one_pass_scatter_fits,
        _support_block_scatter,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    block, n_components = 4096, 64
    assert _one_pass_scatter_fits(n_channels, n_components)
    with _float64_context():
        compiled = (
            jax.jit(partial(_support_block_scatter, all_full_support=True))
            .lower(
                jax.ShapeDtypeStruct((n_blocks, block, n_channels), jnp.float64),
                jax.ShapeDtypeStruct((n_blocks, block, n_components), jnp.float64),
                jax.ShapeDtypeStruct((n_blocks,), jnp.int32),
                jax.ShapeDtypeStruct((1, n_components, n_channels), jnp.int32),
                jax.ShapeDtypeStruct((1, n_components, n_channels), jnp.bool_),
                jax.ShapeDtypeStruct((1, n_components), jnp.float64),
                jax.ShapeDtypeStruct((1, n_components, n_channels), jnp.float64),
                jax.ShapeDtypeStruct(
                    (1, n_components, n_channels, n_channels), jnp.float64
                ),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
            .compile()
        )
    n_pairs = n_channels * (n_channels + 1) // 2
    workspace = block * (n_channels + n_components + 2 * (n_channels + n_pairs))
    sums = n_components * (n_channels + n_pairs)
    bound = 8 * (
        max(_E_STEP_CHUNK_ELEMENTS, workspace)
        + 4 * 16 * sums
        + 4 * sums
        + 2 * n_components * n_channels**2
    )
    assert compiled.memory_analysis().temp_size_in_bytes <= bound


@pytest.mark.parametrize(
    ("rank", "full_rank"),
    [
        pytest.param(32, False, id="Woodbury, rank 32"),
        pytest.param(64, False, id="Woodbury, full rank"),
        pytest.param(64, True, id="full-rank densities"),
    ],
)
def test_pass_scoring_keeps_its_workspace_in_the_budget(rank, full_rank):
    """On an accelerator, XLA's temporary memory for a pass of sixteen
    4,096-spike blocks (64 components on 64 channels) stays within the
    chunk budget (``_E_STEP_CHUNK_ELEMENTS`` float64 elements) and the
    responsibilities the pass keeps for its scatter sums,
    ``(n_blocks, block, K)`` float64: its scoring loop runs as many blocks
    at once as the scoring's temporaries (``_scoring_block_elements``)
    allow, whether it scores by the Woodbury or the full-rank densities.
    Twice the chunk would exceed it (on an A100: chunks of 8, 8 and 4
    blocks take 836, 568 and 576 MiB, twice those 1,604, 1,096 and
    1,080 MiB, against 1,056). Passes run on an accelerator only, so the
    count is an accelerator's, which the CPU's compiled memory does not
    follow: skipped on the CPU."""
    import jax
    import jax.numpy as jnp

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    if jax.default_backend() == "cpu":
        pytest.skip("the scoring workspace count is an accelerator's")
    n_channels, n_components, block, n_blocks, n_spikes = 64, 64, 4096, 16, 100
    rng = np.random.default_rng(0)
    mixture = ProbeMarkMixture(
        weights=np.full(n_components, 1 / n_components),
        means=rng.normal(size=(n_components, n_channels)),
        basis=np.stack(
            [
                np.linalg.qr(rng.normal(size=(n_channels, n_channels)))[0][:, :rank]
                for _ in range(n_components)
            ]
        ),
        basis_variances=np.ones((n_components, rank)),
        support_indices=np.tile(
            np.arange(n_channels, dtype=np.int32), (n_components, 1)
        ),
        support_mask=np.ones((n_components, n_channels), dtype=bool),
        noise_variance=np.ones(n_channels),
        background_mean=np.zeros(n_channels),
        noise_whitener=np.eye(n_channels),
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(n_components, dtype=np.int32),
    )
    marks = rng.normal(size=(n_spikes, n_channels))
    cells = rng.integers(17, size=n_spikes)
    share = np.full(n_spikes, 0.5)
    medians = cpm._median_marks([marks])
    with _float64_context():
        terms, statistics = cpm._batch_e_step_inputs(
            cpm._batch_log_rates(
                jnp.ones((17, n_components), jnp.float32),
                cpm._batch_columns(np.array([0]), [n_components], n_components),
            ),
            jnp.asarray(cpm._median_pivots(medians, n_channels), jnp.float32),
            cpm._batch_parameters([mixture], n_components, n_channels),
            all_full_support=True,
            full_rank=full_rank,
            n_electrodes=1,
        )
        spikes, _ = cpm._spike_batch(
            [(marks, cells, cells, share, share, np.full(n_spikes, -12.0))],
            n_channels,
            medians,
            block=block,
            n_blocks=n_blocks,
            float32_marks=False,
        )
        counts = cpm._count_layout(
            [
                (
                    cpm._ElectrodeEvents(
                        np.arange(n_spikes),
                        np.arange(n_spikes) + 1,
                        share,
                        share,
                        np.ones(n_spikes),
                    ),
                    marks,
                )
            ],
            np.arange(n_spikes + 1) % 17,
            17,
            block,
            n_blocks,
            n_channels,
        )
        compiled = cpm._pass_e_step.lower(
            spikes,
            counts,
            terms if full_rank else terms._replace(projections=None),
            statistics,
            all_full_support=True,
            full_rank=full_rank,
            tail_df=None,
        ).compile()
    responsibilities = n_blocks * block * n_components
    bound = 8 * (cpm._E_STEP_CHUNK_ELEMENTS + responsibilities)
    assert compiled.memory_analysis().temp_size_in_bytes <= bound


def test_chunk_loop_refuses_blocks_that_are_not_whole_chunks():
    """A block count that is not a whole number of chunks would clamp the
    last chunk to the last block and add it again."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _E_STEP_CHUNK,
        _filled_chunk_loop,
    )

    with pytest.raises(ValueError, match="whole number of chunks"):
        _filled_chunk_loop(
            lambda b: ((), b),
            lambda total, value, b: total + value,
            _E_STEP_CHUNK + 1,
            jnp.asarray(1, jnp.int32),
            jnp.asarray(0, jnp.int32),
            _E_STEP_CHUNK,
        )


@pytest.mark.parametrize(
    ("supports", "n_spikes", "block", "n_channels"),
    [
        pytest.param("full", 700, 128, None, id="full support, ragged blocks"),
        pytest.param("full", 700, 128, 8, id="full support, permuted, padded channels"),
        pytest.param("local", 700, 128, None, id="local supports, ragged blocks"),
        pytest.param("local", 13, 4, None, id="local supports, blocks of 4 spikes"),
    ],
)
def test_support_block_scatter_matches_a_two_pass_reference(
    supports, n_spikes, block, n_channels
):
    """``_support_block_scatter``'s float64 sums are a NumPy two-pass
    computation's of the same share-weighted float32 responsibilities:
    full-support components in one pass about the spikes' weighted mean
    (in their own support order, also padded to more channels), components
    on local supports (one with a padding slot) in two passes. The spikes
    fill blocks raggedly (the last filled one partly, then empty blocks up
    to a power of two), some have zero shares, and the padding components
    get no mass. Each component's scatter entries agree to 1e-12 of its weighted second moment on
    its support about the spikes' weighted mean (one pass) or its own mean
    (two passes), the scale of the rounding of each form."""
    rng = np.random.default_rng(5)
    n_ch, n_comp = 6, 4
    if supports == "local":
        support_indices = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 0], [1, 2, 3]])
        support_mask = np.array(
            [[True] * 3, [True] * 3, [True, True, False], [True] * 3]
        )
    else:
        support_indices = np.array([rng.permutation(n_ch) for _ in range(n_comp)])
        support_mask = np.ones((n_comp, n_ch), dtype=bool)
    mixture = _scatter_test_mixture(support_indices, support_mask)
    assert mixture.all_full_support == (supports == "full")
    centers = rng.normal(300.0, 20.0, (n_comp, n_ch))
    marks, left_share, right_share, resp_left, resp_right, gamma = _scatter_inputs(
        rng, n_spikes, centers, 3.0, n_comp
    )

    _, _, scatter = _support_sums_from_responsibilities(
        marks,
        left_share,
        right_share,
        resp_left,
        resp_right,
        mixture,
        n_components=6,
        block=block,
        n_channels=n_channels,
    )

    width = scatter.shape[1]
    _, scatter_ref, about_pivot, about_mean = _two_pass_reference(
        marks, gamma, mixture, width
    )
    scale = about_pivot if supports == "full" else about_mean
    for k in range(n_comp):
        np.testing.assert_allclose(
            scatter[k], scatter_ref[k], rtol=0, atol=1e-12 * scale[k], err_msg=str(k)
        )
    np.testing.assert_array_equal(scatter[n_comp:], 0.0)
    # Padding slots, the local one and those past the mixture's channels.
    np.testing.assert_array_equal(
        scatter[:n_comp][
            ~np.pad(support_mask, ((0, 0), (0, width - support_mask.shape[1])))
        ],
        0.0,
    )


def test_wide_full_support_scatter_takes_two_passes(monkeypatch):
    """The one-pass scatter holds every spike's channel-pair products, so
    full-support electrodes with many channels next to their components
    take two passes, which hold every component's deviations instead: RS58's
    shanks (32 channels, 64 components) one pass, 384 channels with 64
    components or 512 with 8 two. A full-support electrode of 6 channels
    and 2 components takes two passes, whose scatter is the two-pass
    reference's and the one-pass form's to float64 rounding."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    assert cpm._one_pass_scatter_fits(32, 64)
    assert not cpm._one_pass_scatter_fits(384, 64)
    assert not cpm._one_pass_scatter_fits(512, 8)

    rng = np.random.default_rng(6)
    n_ch, n_comp = 6, 2
    support_indices = np.array([rng.permutation(n_ch) for _ in range(n_comp)])
    mixture = _scatter_test_mixture(
        support_indices, np.ones((n_comp, n_ch), dtype=bool)
    )
    assert mixture.all_full_support
    centers = rng.normal(300.0, 20.0, (n_comp, n_ch))
    marks, left_share, right_share, resp_left, resp_right, gamma = _scatter_inputs(
        rng, 700, centers, 3.0, n_comp
    )

    def scatter_sums():
        return _support_sums_from_responsibilities(
            marks,
            left_share,
            right_share,
            resp_left,
            resp_right,
            mixture,
            n_components=n_comp,
            block=128,
        )

    fits = cpm._one_pass_scatter_fits
    one_pass_taken = []

    def recording_fits(*shape):
        one_pass_taken.append(fits(*shape))
        return one_pass_taken[-1]

    monkeypatch.setattr(cpm, "_one_pass_scatter_fits", recording_fits)
    _, first, two_pass = scatter_sums()
    assert one_pass_taken == [False]
    monkeypatch.setattr(cpm, "_one_pass_scatter_fits", lambda *shape: True)
    _, _, one_pass = scatter_sums()

    first_ref, scatter_ref, _, _ = _two_pass_reference(marks, gamma, mixture, n_ch)
    np.testing.assert_allclose(first, first_ref, **tolerance(True))
    np.testing.assert_allclose(two_pass, scatter_ref, **tolerance(True))
    np.testing.assert_allclose(two_pass, one_pass, **tolerance(True))


def test_two_pass_scatter_splits_short_blocks_of_wide_supports_less(monkeypatch):
    """Two-pass scatter products are split over at most 8 chunks of a
    block's spikes, but only as far as the chunks' products, ``(splits, K,
    c_loc, c_loc)``, fit in the block's deviations, ``(block, K, c_loc)``:
    blocks of 4,096 spikes keep 8 chunks on supports of 32 to 384 slots,
    and blocks of 128 spikes of 512 slots, 512 of 384 or 1,024 of 384 take
    1, 1 and 2. Blocks of 8 to 64 spikes of a 6-channel full-support
    electrode with 2 components (1, 2, 4 and 8 chunks) give the two-pass
    reference's scatter to float64 rounding."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    assert [
        cpm._scatter_splits(block, c_loc)
        for block, c_loc in [
            (4096, 32),
            (4096, 384),
            (128, 512),
            (512, 384),
            (1024, 384),
        ]
    ] == [8, 8, 1, 1, 2]

    rng = np.random.default_rng(6)
    n_ch, n_comp = 6, 2
    support_indices = np.array([rng.permutation(n_ch) for _ in range(n_comp)])
    mixture = _scatter_test_mixture(
        support_indices, np.ones((n_comp, n_ch), dtype=bool)
    )
    centers = rng.normal(300.0, 20.0, (n_comp, n_ch))
    marks, left_share, right_share, resp_left, resp_right, gamma = _scatter_inputs(
        rng, 100, centers, 3.0, n_comp
    )
    first_ref, scatter_ref, _, _ = _two_pass_reference(marks, gamma, mixture, n_ch)
    splits = cpm._scatter_splits
    taken = []

    def recording_splits(block, c_loc):
        taken.append(splits(block, c_loc))
        return taken[-1]

    monkeypatch.setattr(cpm, "_scatter_splits", recording_splits)
    for block in (8, 16, 32, 64):
        _, first, scatter = _support_sums_from_responsibilities(
            marks,
            left_share,
            right_share,
            resp_left,
            resp_right,
            mixture,
            n_components=n_comp,
            block=block,
        )
        np.testing.assert_allclose(first, first_ref, **tolerance(True))
        np.testing.assert_allclose(scatter, scatter_ref, **tolerance(True))
    assert taken == [1, 2, 4, 8]


def test_one_pass_scatter_far_from_the_pivot_stays_within_its_rounding_scale():
    """The full-support one-pass scatter cancels digits for a component far
    from the spikes' weighted mean ``p`` relative to its own spread: each
    entry rounds by about ``eps (1 + |mu_k - p|^2 / sigma_k^2)`` times the
    component's scatter about its own mean (``sigma_k^2``: that scatter's
    trace over its mass), as the host M-step's one-pass moments
    (``_weighted_full_support_moments``), which it equals to that scale.
    Here a tight component (SD 1e-3, 10 spikes) lies 1e3 from the other
    1,990, so the bound is about 1e12 times its scatter's epsilon, yet still
    a small fraction of the scatter itself: its entries must be within 64
    times the bound, which a zero scatter is not. The component near the
    pivot keeps its own scatter to float64 rounding. Two padding components make the
    batch narrow enough for the one pass."""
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
    gamma = left_share[:, None] * resp

    assert _one_pass_scatter_fits(n_ch, 4)
    mass, _, scatter = _support_sums_from_responsibilities(
        marks, left_share, right_share, resp, resp, mixture, n_components=4, block=256
    )

    first_ref, scatter_ref, _, about_mean = _two_pass_reference(
        marks, gamma, mixture, n_ch
    )
    pivot = first_ref.sum(axis=0) / mass.sum()
    offset = first_ref / mass[:n_comp, None] - pivot
    spread = about_mean / mass[:n_comp]
    # Not a named bound: the one-pass forms round the far component's scatter
    # by 2e-4 to 4e-4 of its largest entry here (measured on a CPU, device
    # and host), which tolerance(True) would refuse, while FLOAT32_ROUNDING's
    # atol (1e-5) exceeds its entries (about 6e-6), so a zero scatter would
    # pass it. The documented bound, with a margin of 64, is about 5% of it.
    bound = (
        64
        * np.finfo(np.float64).eps
        * (1.0 + np.sum(offset**2, axis=1) / spread)
        * about_mean
    )
    # The far component's bound is about 1e12 times its scatter's epsilon,
    # but under a tenth of its largest entry: a zero scatter fails it.
    assert bound[1] > 1e11 * np.finfo(np.float64).eps * about_mean[1]
    assert bound[1] < 0.1 * np.abs(scatter_ref[1]).max()
    for k in range(n_comp):
        np.testing.assert_allclose(scatter[k], scatter_ref[k], rtol=0, atol=bound[k])
    np.testing.assert_allclose(scatter[0], scatter_ref[0], **tolerance(True))
    _, host_covariances = _weighted_full_support_moments(marks, gamma, mass[:n_comp])
    for k in range(n_comp):
        np.testing.assert_allclose(
            scatter[k], mass[k] * host_covariances[k], rtol=0, atol=bound[k]
        )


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
            rtol=1e-10,
            atol=1e-12 + of_largest * np.max(np.abs(want)),
            err_msg=name,
        )


def _assert_same_fit(actual, expected, *, float32_rounding=False):
    """Two probe-mixture fits' EM traces, mark mixtures and rate maps agree.

    The traces and rate maps exactly and the mixtures to float64 rounding
    (``_assert_mixtures_match``); with ``float32_rounding``, to float32
    rounding (``FLOAT32_ROUNDING``: relative for the traces, absolute for
    the log rate maps), and each mixture array to 8 float32 roundings of its
    largest value.
    """
    traces, rate_maps, of_largest = EXACT, EXACT, 0.0
    if float32_rounding:
        traces = {"rtol": FLOAT32_ROUNDING["rtol"]}
        rate_maps = {"rtol": 0.0, "atol": FLOAT32_ROUNDING["atol"]}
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
    supports, covariance_rank, whitened
):
    """The mark M-step from the E-step's device sums (each component's mass,
    its weighted mark sums over all channels, and its scatter on its own
    channels about its new mean, all float64) is the host M-step's from the
    same float32 responsibilities, to float64 rounding. Components on local
    supports (one with a padded slot) with silent channels and a background
    share, with a noise whitener; or on all channels, where without a
    whitener the noise variance is fitted from the same sums. A component
    without mass keeps its parameters; spikes span several E-step blocks,
    the last ones empty; and the device's padding components are ignored."""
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
):
    """With Gaussian components whose mark M-step needs only sums over the
    spikes, the E-step on an accelerator (forced on the CPU) returns the
    M-step's sums and the M-step runs from them: the responsibilities are
    not read back, the host keeps no whitened marks, and after five EM
    iterations the fit is the host fit to within one float32 rounding step of
    each array's largest value and 1e-9 relative in the
    training log likelihood (float32 rounding on a GPU). The two routes score the spikes in different
    compiled programs, whose float32 responsibilities can differ in the last
    bit; from the same responsibilities the sums give the host M-step to
    float64 rounding (the tests above). Full-covariance components on local
    supports with measured noise, on full supports with or without it, and
    runs that mix the two (also with measured noise on the local shank
    only, whose batch keeps its noise variance and a floor of 1 while the
    full-support batch resets it and floors at ``mark_reg_covar``) take the
    device mark M-step from the float64 sums; low-rank components, which span all channels, with or without
    measured noise, take the host M-step from them."""
    import jax

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    # The reference takes the host M-step also where the spikes are on an
    # accelerator.
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
    host = _fit_local_support_probe(mixed, **options)
    assert not em_runs[-1]._device_statistics
    assert [m.all_full_support for m in host["mark_mixtures"]] == full_support

    calls = []
    e_step = cpm._pass_e_step

    def recorded(spikes, layout, *args, **kwargs):
        calls.append(layout.marks.dtype == "float64")
        return e_step(spikes, layout, *args, **kwargs)

    def refuse(*args, **kwargs):
        msg = "a host mark M-step ran"
        raise AssertionError(msg)

    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_electrode_e_step", None)
    monkeypatch.setattr(cpm, "_pass_e_step", recorded)
    monkeypatch.setattr(cpm, "_mark_m_step", refuse)
    if device_m_step:
        monkeypatch.setattr(cpm, "_mark_update", refuse)
    device = _fit_local_support_probe(mixed, **options)

    run = em_runs[-1]
    assert run._device_statistics
    assert run._device_mark_m_step == device_m_step
    assert run._marks_whitened == []
    # One pass per batch (here one per electrode, whose shanks differ) and
    # E-step (iteration 0 and five more), each with the float64 marks of the
    # M-step's sums.
    assert len(run.batches) == 1 + mixed
    assert calls == [True] * (6 * (1 + mixed))
    # On a GPU the batched scoring's float32 responsibilities round
    # differently from the host's per-electrode scoring, and EM amplifies
    # it: the bound is float32 rounding (about 8 float32 eps), like the
    # checks below. The CPU keeps 1e-9.
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        **({"rtol": 1e-9} if jax.default_backend() == "cpu" else FLOAT32_ROUNDING),
    )
    for from_device, from_host in zip(
        device["mark_mixtures"], host["mark_mixtures"], strict=True
    ):
        _assert_mixtures_match(
            from_device,
            from_host,
            of_largest=float(np.finfo(np.float32).eps),
        )
    for from_device, from_host in zip(
        device["log_rate_maps"], host["log_rate_maps"], strict=True
    ):
        np.testing.assert_allclose(from_device, from_host, rtol=0, atol=1e-9)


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
    np.testing.assert_allclose(got.basis_variances, expected.basis_variances, rtol=1e-6)
    np.testing.assert_allclose(
        device["em_diagnostics"]["train_log_likelihood"],
        host["em_diagnostics"]["train_log_likelihood"],
        rtol=1e-6,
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
    np.testing.assert_allclose(log_density(3), own, rtol=1e-12)


def test_local_support_electrodes_of_similar_shape_share_compiled_e_steps():
    """Two electrodes on local supports whose channel counts differ within a
    power of two form one batch with the larger's channels: the training
    E-step compiles once for both, and their validation spikes go through
    one call. Each electrode's responsibilities and log likelihood are those
    of a call on its own unpadded arrays, up to float32 rounding of the sums
    over the channels."""
    import jax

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
                np.array([False, False]),
                all_full_support=False,
                full_rank_eligible=False,
                tail_df=None,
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
            np.testing.assert_allclose(resp[:, :n_comp], own, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(np.sum(ll, dtype=np.float64), own_ll, rtol=1e-6)
        np.testing.assert_allclose(batch_ll[e], own_ll, rtol=1e-6)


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
    import jax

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
                np.array([full_rank, full_rank]),
                all_full_support=True,
                full_rank_eligible=full_rank,
                tail_df=tail_df,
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
            np.testing.assert_allclose(resp[:, :n_comp], own, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(np.sum(ll, dtype=np.float64), own_ll, rtol=1e-6)
        np.testing.assert_allclose(batch_ll[e], own_ll, rtol=1e-6)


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
    import jax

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
        for forms in ([True, True], [True, False]):
            block_ll, block_unscorable = jax.device_get(
                _e_step_batch(
                    validation,
                    parameters,
                    _batch_log_rates(rates, columns),
                    np.array(forms),
                    all_full_support=False,
                    full_rank_eligible=True,
                    tail_df=None,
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
            np.testing.assert_allclose(resp[:, :n_comp], own, rtol=1e-4, atol=1e-6)
        np.testing.assert_allclose(np.sum(ll, dtype=np.float64), own_ll, rtol=1e-6)
        for by_form in batch_ll:
            np.testing.assert_allclose(by_form[e], own_ll, rtol=1e-6)


@pytest.mark.parametrize(
    ("use_geometry", "shapes"),
    [(True, ((12, 9), (10, 10))), (False, ((8, 5), (7, 5)))],
    ids=["local supports", "full supports"],
)
def test_device_position_free_statistics_share_a_kernel_across_mixture_shapes(
    monkeypatch, use_geometry, shapes
):
    """Mixtures whose channel counts round up to the same power of two and
    whose component counts pad to the same size share one compiled device
    kernel (the dispatch is forced each way), and each one's counts and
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
    for marks, mixture in cases:
        whitened = mixture.whiten_marks(marks)[:500]
        log_background = np.random.default_rng(0).normal(-25.0, 5.0, len(whitened))
        spikes = _position_free_events(len(whitened))
        host = cpm._position_free_statistics(
            mixture, whitened, log_rate, log_background, *spikes, on_accelerator=False
        )
        device = cpm._position_free_statistics(
            mixture, whitened, log_rate, log_background, *spikes, on_accelerator=True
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
        lambda mixture: (*signature(mixture), mixture.n_channels),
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
                np.linalg.norm(basis, axis=0), 1.0, **tolerance(True)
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
            np.testing.assert_allclose(log_integral, 0.0, **tolerance(True))


# Two electrodes of 8 and 7 channels, all of the first's spikes and 250 of
# the second's, with inner validation: in 64-spike blocks, 4 to 16 blocks in
# the runs.
_UNEQUAL_ELECTRODES = {
    "measured_noise": True,
    "covariance_rank": None,
    "spike_counts": (None, 250),
    "em_validation_blocks": 2,
}


@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host M-step", "device M-step"]
)
def test_training_e_steps_of_electrodes_of_different_sizes_share_one_compiled_call(
    device_statistics, monkeypatch, em_runs
):
    """On an accelerator (forced on the CPU), electrodes whose spikes fill
    different numbers of E-step blocks (here blocks of 64 spikes: 4 to 16
    in the runs) share compiled training E-step calls across the fit, the
    inner-validation runs' included. With the M-step's statistics on the
    host, each electrode's spikes are uploaded once in the runs' largest
    count, so every call is one compiled call; the blocks past an
    electrode's own are not scored, so the fit is the one with each
    electrode's own block count, exactly. With the statistics on the
    device, the electrodes of a batch go in one pass of their filled blocks
    rounded up to a power of two where that holds no more blocks than their
    own passes (the full run's 10 and 4 blocks: one pass of 16; an
    inner-validation run's 5 and 4: passes of 8 and 4), so the calls
    compile once per pass size: here three times, as the other
    inner-validation run, which has no training spikes of the second
    electrode and fits the first only, in a batch of one electrode and a
    pass of 8 blocks, has its terms of both electrodes' count. The fit is
    the one with each electrode in a pass of
    its own, exactly. No electrode is split (``_E_STEP_PASS_SPLIT`` of 1),
    which would otherwise give the passes of the smallest size."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_SPLIT", 1)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    if not device_statistics:
        monkeypatch.setattr(
            cpm._EMRun, "_device_sums_apply", lambda self, mixture: False
        )
    e_step = cpm._pass_e_step if device_statistics else cpm._electrode_e_step
    e_step.clear_cache()
    shared = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
    if device_statistics:
        assert {len(em_run.fitted_indices) for em_run in em_runs} == {1, 2}
        assert e_step._cache_size() == 3
        # Both electrodes' blocks in one pass of 16 in the full run; in
        # passes of their own of 8 and 4 where that would hold more.
        passes = [p for em_run in em_runs for b in em_run._passes for p in b]
        assert {(len(p.positions), *p.counts.marks.shape[:2]) for p in passes} == {
            (1, 4, 64),
            (1, 8, 64),
            (2, 16, 64),
        }
        # Each pass, spikes and count layout alike, has its filled blocks
        # rounded up to a power of two; its marks are the layout's float64
        # ones only.
        for p in passes:
            filled = int(p.spikes.n_filled)
            assert p.counts.marks.shape[0] == 1 << (filled - 1).bit_length()
            assert p.spikes.cells_left.shape[0] == p.counts.marks.shape[0]
            assert p.spikes.marks is None
        assert {p.positions for b in em_runs[-1]._passes for p in b} == {(0, 1)}
        # Each electrode in a pass of its own, of the size of the pass it
        # shared, so the loops run as many blocks at once: in the same
        # blocks, though those passes hold more rows than the electrodes'
        # own uploads, and with no pass padded to another's size.
        monkeypatch.setattr(cpm, "_own_upload_rows", lambda n_spikes: 1 << 20)
        monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
        pack = cpm._pack_passes
        monkeypatch.setattr(
            cpm,
            "_pack_passes",
            lambda n_blocks, capacity: [
                ((p,), size)
                for positions, size in pack(n_blocks, capacity)
                for p in positions
            ],
        )
        n_runs = len(em_runs)
        own = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
        assert {
            (p.positions, *p.counts.marks.shape[:2])
            for b in em_runs[-1]._passes
            for p in b
        } == {((0,), 16, 64), ((1,), 16, 64)}
        assert {
            p.counts.marks.shape[:2]
            for em_run in em_runs[n_runs:]
            for b in em_run._passes
            for p in b
        } == {p.counts.marks.shape[:2] for p in passes}
    else:
        assert e_step._cache_size() == 1
        assert {
            shape.training_blocks
            for em_run in em_runs
            for shape in em_run.e_step_shapes.values()
        } == {16}
        # Uploaded once in the shared count, each filling its own blocks.
        spikes = [spikes for em_run in em_runs for spikes in em_run._spikes]
        assert {s.marks.shape[0] for s in spikes} == {16}
        assert {int(s.n_filled) for s in spikes} == {4, 5, 10}
        # Each electrode in its own block count, as on the CPU.
        monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: False)
        e_step.clear_cache()
        own = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
        assert e_step._cache_size() > 1

    _assert_same_fit(shared, own)


@pytest.mark.parametrize(
    "forced", [False, True], ids=["default device", "accelerator paths forced"]
)
def test_initial_fits_move_data_to_a_device_only_in_their_accelerator_turns(
    forced, monkeypatch
):
    """The initialization's threads take turns on an accelerator
    (``_accelerator_turn``), so that their device work does not run
    concurrently. Outside their turns they move nothing to a device: the
    fit runs with each thread's initial fit under
    ``jax.transfer_guard("disallow")``, transfers allowed in its turns. The
    device decision is the caller's (checking it creates an array). With
    the accelerator paths forced on any host, the threads' device
    statistics run in their turns."""
    import contextlib

    import jax

    from non_local_detector.likelihoods import clusterless_mark_glm as cmg
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    turn = cmg._accelerator_turn

    @contextlib.contextmanager
    def allowed_turn():
        with turn(), jax.transfer_guard("allow"):
            yield

    monkeypatch.setattr(cmg, "_accelerator_turn", allowed_turn)
    monkeypatch.setattr(cpm, "_accelerator_turn", allowed_turn)
    fit_initial_mixture = cpm._EMRun.fit_initial_mixture

    def guarded(*args, **kwargs):
        with jax.transfer_guard("disallow"):
            return fit_initial_mixture(*args, **kwargs)

    monkeypatch.setattr(cpm._EMRun, "fit_initial_mixture", guarded)
    if forced:
        monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    fitted = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
    assert all(np.all(np.isfinite(log_rates)) for log_rates in fitted["log_rate_maps"])


@pytest.mark.parametrize("padding_bytes", [0, 10_000, 1 << 20])
def test_host_statistics_padding_takes_at_most_the_padding_bytes(
    padding_bytes, monkeypatch, em_runs
):
    """On an accelerator with host statistics (heavy tails), each run's
    electrodes stay uploaded for the run, so their blocks past their own
    (rounded up to a power of two), padding to the signature's shared count,
    hold at most ``_E_STEP_PADDING_BYTES`` in all, measured from the
    arrays: here one large electrode and three of one block each (blocks of
    64 spikes), which would each be padded to the large one's count. A large
    enough limit still pads them."""
    import jax

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", padding_bytes)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    _fit_full_support_electrodes(
        (8, 8, 8, 8),
        measured_noise=True,
        covariance_rank=None,
        spike_counts=(None, 40, 40, 40),
        em_validation_blocks=2,
        tail_df=5.0,
    )
    assert em_runs
    padded = []
    for em_run in em_runs:
        assert not em_run._device_statistics
        padding = 0
        for spikes in em_run._spikes:
            n_blocks = spikes.marks.shape[0]
            own = 1 << (int(spikes.n_filled) - 1).bit_length()
            block_bytes = (
                sum(
                    leaf.nbytes
                    for leaf in jax.tree.leaves(spikes)
                    if leaf.shape[:1] == (n_blocks,)
                )
                // n_blocks
            )
            padding += (n_blocks - own) * block_bytes
            padded.append(n_blocks > own)
        assert padding <= padding_bytes
    assert any(padded) or padding_bytes < 1 << 20


def test_cpu_training_e_steps_score_each_electrode_in_its_own_blocks(
    monkeypatch, em_runs
):
    """On the CPU, where each E-step's responsibilities come back to the
    host, an electrode is scored in its own E-step blocks (here blocks of
    64 spikes: 4 to 16 in the runs), not padded to the runs' largest count:
    its outputs would otherwise be allocated at that count on every
    E-step. Under ``jax.default_device`` of the CPU, on any host, the runs
    keep the host statistics and their spikes on the CPU, and the
    initialization takes its host paths. (The fit is the
    padded one exactly: the host M-step case of
    ``test_training_e_steps_of_electrodes_of_different_sizes_share_one_compiled_call``,
    whose unpadded fit takes the same path as this one.)"""
    import jax

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    e_step = cpm._electrode_e_step
    blocks = []

    def recording_e_step(spikes, *args, **kwargs):
        output = e_step(spikes, *args, **kwargs)
        blocks.append((spikes.marks.shape[0], *(side.shape[0] for side in output[2:4])))
        return output

    monkeypatch.setattr(cpm, "_electrode_e_step", recording_e_step)
    on_device = []
    for name in (
        "_position_free_statistics_device",
        "_best_component_distance_device",
    ):
        monkeypatch.setattr(
            cpm,
            name,
            lambda *args, name=name, **kwargs: on_device.append(name),
        )
    with jax.default_device(jax.devices("cpu")[0]):
        _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
    assert em_runs
    assert not any(em_run._device_statistics for em_run in em_runs)
    assert {
        device.platform
        for em_run in em_runs
        for spikes in em_run._spikes
        for device in spikes.marks.devices()
    } == {"cpu"}
    assert not on_device
    assert {
        shape.training_blocks
        for em_run in em_runs
        for shape in em_run.e_step_shapes.values()
    } == {16}
    own_counts = {
        spikes.marks.shape[0] for em_run in em_runs for spikes in em_run._spikes
    }
    assert own_counts == {4, 8, 16}
    # Every call's spikes and both sides' responsibilities in its own blocks.
    assert set(blocks) == {(n, n, n) for n in own_counts}


@pytest.mark.parametrize(
    "device_statistics", [False, True], ids=["host M-step", "device M-step"]
)
def test_small_electrodes_are_not_padded_to_a_large_or_wider_one(
    device_statistics, monkeypatch, em_runs
):
    """A small electrode does not pay for a large one: with blocks of 64
    spikes and at most 4 blocks shared, an electrode of more blocks (up to 16
    in the runs) has calls of its own block count rounded up to a power of
    two, or passes of at most the pass capacity (4 blocks here: every run
    splits it into passes of 4, the full run's 10 blocks into three, so
    that the runs share their calls), while 250-spike electrodes, of
    its batch and of a wider one, are scored in 4 blocks, their own: every
    call has at most the cap's blocks or its filled ones rounded up to a
    power of two."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    # No padding to share a larger pass's compiled call.
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
    monkeypatch.setattr(
        cpm, "_default_device_is_accelerator", lambda: device_statistics
    )
    shapes = []
    name = "_pass_e_step" if device_statistics else "_electrode_e_step"
    e_step = getattr(cpm, name)

    def recorded(spikes, *args, **kwargs):
        # A pass's marks are in its count layout.
        marks = args[0].marks if device_statistics else spikes.marks
        shapes.append((*marks.shape, int(spikes.n_filled)))
        return e_step(spikes, *args, **kwargs)

    monkeypatch.setattr(cpm, name, recorded)
    fitted = _fit_full_support_electrodes(
        (8, 7, 16),
        measured_noise=True,
        covariance_rank=None,
        spike_counts=(None, 250, 250),
        em_validation_blocks=2,
    )
    assert {n_blocks for n_blocks, *_ in shapes} >= (
        {4} if device_statistics else {4, 16}
    )
    assert max(n_blocks for n_blocks, *_ in shapes) == (4 if device_statistics else 16)
    for n_blocks, block, _, n_filled in shapes:
        assert block == 64
        if n_filled > 4:
            assert n_blocks == 1 << (n_filled - 1).bit_length()
        else:
            assert n_blocks == 4
    # Both 250-spike electrodes, of either batch, in calls of 4 blocks.
    assert {(4, 8), (4, 16)} <= {(n, channels) for n, _, channels, _ in shapes}
    assert all(np.all(np.isfinite(log_rates)) for log_rates in fitted["log_rate_maps"])


@pytest.mark.parametrize("padding_bytes", [65_536, 81_920, 102_400, 1 << 20])
def test_a_pass_is_padded_by_at_most_the_padding_bytes(
    padding_bytes, monkeypatch, em_runs
):
    """Every pass's blocks past its own (its filled blocks rounded up to a
    power of two) hold at most ``_E_STEP_PADDING_BYTES`` of its uploaded
    inputs, its spikes and count layout, measured from the arrays: here 4
    components, whose responsibilities are a small part of a block, with
    blocks of 64 spikes and at most 4 blocks shared, so the 250-spike
    electrode's pass is padded to a larger one's only where that fits."""
    import jax

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", padding_bytes)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES, n_mark_components=4)
    padded = []
    for em_run in em_runs:
        for p in (p for b in em_run._passes for p in b):
            n_blocks = p.counts.marks.shape[0]
            own = 1 << (int(p.spikes.n_filled) - 1).bit_length()
            block_bytes = (
                sum(
                    leaf.nbytes
                    for leaf in jax.tree.leaves((p.spikes, p.counts))
                    if leaf.shape[:1] == (n_blocks,)
                )
                // n_blocks
            )
            assert (n_blocks - own) * block_bytes <= padding_bytes
            padded.append(n_blocks > own)
    # Not vacuous: a large enough limit pads the small passes.
    assert any(padded) or padding_bytes < 1 << 20


def test_a_pass_block_bytes_hold_a_block_of_its_compiled_call(monkeypatch):
    """``_block_bytes`` of a pass holds what each of its blocks adds to the
    compiled ``_pass_e_step``, measured from XLA's memory analysis: the
    inputs and the temporary memory of 32 blocks less those of 16 (both
    scored 16 blocks at a time), per block. The call keeps the pass's
    responsibilities for every block, so they are a part of its padding."""
    import jax
    import numpy as np

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    block = 64
    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", block)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    pass_e_step = cpm._pass_e_step
    calls = []

    def recorded(spikes, layout, terms, statistics, **kwargs):
        calls.append(
            (
                jax.tree.map(
                    lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
                    (terms, statistics),
                ),
                kwargs,
                layout.marks.shape[2],
            )
        )
        return pass_e_step(spikes, layout, terms, statistics, **kwargs)

    monkeypatch.setattr(cpm, "_pass_e_step", recorded)
    _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
    (terms, statistics), kwargs, n_channels = calls[0]
    n_cells, n_components = terms.log_rates.shape[1:]
    empty = np.zeros(0)

    def inputs(n_blocks):
        spikes, _ = cpm._spike_batch(
            [None],
            n_channels,
            [None],
            block=block,
            n_blocks=n_blocks,
            float32_marks=False,
        )
        events = cpm._ElectrodeEvents(
            empty.astype(np.int64), empty.astype(np.int64), empty, empty, empty
        )
        layout = cpm._count_layout(
            [(events, np.zeros((0, n_channels)))],
            empty.astype(np.int64),
            n_cells,
            block,
            n_blocks,
            n_channels,
        )
        return spikes, layout

    def call_bytes(n_blocks):
        with _float64_context():
            spikes, layout = jax.eval_shape(lambda: inputs(n_blocks))
            memory = (
                pass_e_step.lower(spikes, layout, terms, statistics, **kwargs)
                .compile()
                .memory_analysis()
            )
        return memory.argument_size_in_bytes + memory.temp_size_in_bytes

    assert cpm._e_step_chunk(16, block * n_components * n_channels) == 16
    per_block = (call_bytes(32) - call_bytes(16)) / 16
    assert per_block <= cpm._block_bytes(block, n_channels, n_components=n_components)


def test_a_batchs_small_pass_shares_its_large_passs_compiled_call(monkeypatch, em_runs):
    """With blocks of 64 spikes and at most 4 blocks shared, the first
    electrode's training spikes (more than 4 blocks) take a pass of their
    own beside the 250-spike electrode's. The small pass's blocks past its
    own take little memory, so in the runs that fit both electrodes it is
    padded to the large pass's size and shares its compiled call. Without
    that padding (``_E_STEP_PADDING_BYTES`` of 0) the passes keep their own
    sizes and compile more; the fit is the same, to float32 rounding (the
    padded pass scores its blocks in larger chunks, which XLA may round
    differently). No pass is split (``_E_STEP_PASS_SPLIT`` of 1), which
    would otherwise make the passes of one size without the padding. (The
    electrodes' own uploads are taken as large, so each run may pad: these
    electrodes' passes are their own, which leave no rows for padding.)"""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_SPLIT", 1)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    monkeypatch.setattr(cpm, "_own_upload_rows", lambda n_spikes: 1 << 20)

    def fit():
        em_runs.clear()
        cpm._pass_e_step.clear_cache()
        fitted = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
        sizes = {
            (p.counts.marks.shape[0], int(p.spikes.n_filled) <= 4)
            for em_run in em_runs
            if len(em_run.fitted_indices) == 2
            for b in em_run._passes
            for p in b
        }
        return fitted, sizes, cpm._pass_e_step._cache_size()

    shared, shared_sizes, shared_compiles = fit()
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
    own, own_sizes, own_compiles = fit()
    # Both electrodes' passes, the small one's (at most 4 blocks) included,
    # of one size: the large one's.
    assert len({size for size, _ in shared_sizes}) == 1
    assert (4, True) in own_sizes
    assert {size for size, _ in own_sizes} > {size for size, _ in shared_sizes}
    assert shared_compiles < own_compiles
    _assert_same_fit(shared, own, float32_rounding=True)


def test_passes_pack_small_electrodes_together_in_their_own_blocks():
    """Electrodes of 1, 128 and 1 blocks with passes of at most 128: the
    large one fills a pass, and the two small ones share one of 2 blocks,
    their own, not each a pass of 128. An electrode past the cap keeps a
    pass of its own blocks rounded up to a power of two. An electrode joins
    a pass only where its rounding then holds no more blocks than the
    electrodes' own passes would: 64 and 2 blocks take passes of 64 and 2,
    not one of 128; of 19, 16, 16 and 15 blocks, the two of 16 share a pass
    of 32 and the others keep their own, 80 blocks, not 128 in one pass."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _pack_passes,
    )

    assert _pack_passes([1, 128, 1], 128) == [((1,), 128), ((0, 2), 2)]
    assert _pack_passes([3, 200, 70, 70, 5], 128) == [
        ((1,), 256),
        ((0, 2, 4), 128),
        ((3,), 128),
    ]
    assert _pack_passes([16, 16], 128) == [((0, 1), 32)]
    assert _pack_passes([64, 2], 128) == [((0,), 64), ((1,), 2)]
    assert _pack_passes([16, 16, 15, 19], 128) == [((3,), 32), ((0, 1), 32), ((2,), 16)]


def test_passes_hold_no_more_blocks_than_the_electrodes_own():
    """Over random electrodes and capacities, each run's passes hold no
    more blocks than its electrodes would each in a pass of their own blocks
    rounded up to a power of two, split or not."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _pack_passes,
        _run_passes,
    )
    from non_local_detector.likelihoods.common.padding import padded_repair_count

    rng = np.random.default_rng(2)
    for _ in range(2000):
        n_blocks = [
            int(n) for n in np.exp(rng.uniform(0.0, np.log(600.0), rng.integers(1, 12)))
        ]
        own = sum(padded_repair_count(n) for n in n_blocks)
        assert sum(size for _, size in _pack_passes(n_blocks, 128)) <= own
        capacity = int(2 ** rng.integers(0, 8))
        assert sum(size for _, size in _run_passes(n_blocks, capacity)) <= own


def test_run_passes_split_electrodes_past_the_capacity():
    """A run's passes keep ``_pack_passes``'s where none is past the
    capacity. Otherwise each electrode past it is split into as many
    pieces of the capacity as it fills, each a pass of its own, and the
    rest (16 of 80 blocks at 64; 6 of 70 at 32), which takes a pass of the
    capacity with the electrodes that fit beside it (80 blocks: 128 blocks;
    3, 70, 20 and 5: 4 blocks for the 3 that do not fit, 100 against 128
    unsplit), unless those passes hold more blocks than unsplit and the
    rests packed with the other electrodes hold fewer (17 and 9 at 8: 26
    blocks against 40 in rests' passes of 8 and 32 unsplit; 31, 23 and 10
    at 16: 72 against 80, and 64 unsplit, which ``_e_step_shapes`` keeps
    where the batch's passes would hold more split)."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _run_passes,
    )

    assert _run_passes([1, 128, 1], 128) == [
        (((1, 0, 128),), 128),
        (((0, 0, 1), (2, 0, 1)), 2),
    ]
    assert _run_passes([80], 64) == [(((0, 0, 64),), 64), (((0, 64, 16),), 64)]
    assert _run_passes([3, 70, 20, 5], 32) == [
        (((1, 0, 32),), 32),
        (((1, 32, 32),), 32),
        (((1, 64, 6), (2, 0, 20), (3, 0, 5)), 32),
        (((0, 0, 3),), 4),
    ]
    assert _run_passes([17, 9], 8) == [
        (((0, 0, 8),), 8),
        (((0, 8, 8),), 8),
        (((1, 0, 8),), 8),
        (((0, 16, 1), (1, 8, 1)), 2),
    ]
    assert _run_passes([31, 23, 10], 16) == [
        (((0, 0, 16),), 16),
        (((1, 0, 16),), 16),
        (((0, 16, 15),), 16),
        (((2, 0, 10),), 16),
        (((1, 16, 7),), 8),
    ]


def test_run_passes_cover_each_electrodes_blocks_in_order():
    """Over random runs and capacities, every electrode's blocks are in its
    pieces once, in order, and no pass holds more blocks than its count,
    nor, where an electrode is split, more than the capacity."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _run_passes,
    )

    rng = np.random.default_rng(0)
    for _ in range(2000):
        n_blocks = [
            int(n) for n in np.exp(rng.uniform(0.0, np.log(600.0), rng.integers(1, 10)))
        ]
        capacity = int(2 ** rng.integers(0, 8))
        passes = _run_passes(n_blocks, capacity)
        pieces: dict[int, list[tuple[int, int]]] = {}
        for pass_pieces, size in passes:
            assert sum(count for _, _, count in pass_pieces) <= size
            for position, first, count in pass_pieces:
                pieces.setdefault(position, []).append((first, count))
        if any(len(p) > 1 for p in pieces.values()):
            assert max(size for _, size in passes) <= capacity
        for position, count in enumerate(n_blocks):
            first = 0
            for start, n in pieces[position]:
                assert start == first
                first += n
            assert first == count


def _batch_layouts(monkeypatch, runs_counts, n_channels, n_components):
    """Each run's pass sizes, padded as ``_EMRun._batch_passes`` pads them,
    split as ``_e_step_shapes`` decides and unsplit (``_pack_passes`` with
    ``_E_STEP_PASS_BLOCKS``, padded as ``_held_blocks`` pads them), the
    batch's pass capacity, rows per block, and each run's rows of its
    electrodes' own uploads, for runs of one batch of electrodes with
    ``runs_counts`` spikes."""
    from types import SimpleNamespace

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm, "_batch_signature", lambda mixture: (mixture.n_components,)
    )
    shape = cpm._e_step_shapes(
        [
            [
                SimpleNamespace(
                    marks_whitened=np.empty((int(n), 0)),
                    mixture=SimpleNamespace(
                        n_channels=n_channels, n_components=n_components
                    ),
                )
                for n in counts
            ]
            for counts in runs_counts
        ]
    )[(n_components,)]
    own = [
        list(cpm._e_step_blocks([int(n) for n in counts], shape.block)[1])
        for counts in runs_counts
    ]
    key = n_channels
    block_bytes = cpm._block_bytes(shape.block, n_channels, n_components=n_components)
    split = [
        [
            shape.pass_padding[key][filled]
            for _, filled in cpm._run_passes(o, shape.pass_capacity[key])
        ]
        for o in own
    ]
    own_rows = [
        sum(cpm._own_upload_rows(int(n)) for n in counts) for counts in runs_counts
    ]
    unsplit_sizes = [
        [size for _, size in cpm._pack_passes(o, cpm._E_STEP_PASS_BLOCKS)] for o in own
    ]
    _, padded, _ = cpm._held_blocks(
        own,
        max(n for run in unsplit_sizes for n in run),
        shape.block,
        block_bytes,
        own_rows,
        cpm._E_STEP_PADDING_BYTES,
    )
    unsplit = [[padded[n] for n in run] for run in unsplit_sizes]
    return split, unsplit, shape.pass_capacity[key], shape.block, own_rows


def test_validation_runs_split_alike_and_pad_no_more_blocks(monkeypatch):
    """gio053's runs (fold 2: four inner-validation runs and the full run of
    ten 32-channel electrodes, 64 components, in blocks of 4,096 spikes)
    split their electrodes into passes of 32 blocks, all of them, with the
    rests in passes of 16 where padding them to 32 would take more than the
    run saves: their passes, padded to share their compiled calls, hold
    1,584 blocks against 1,600 unsplit, and 2,164 in the electrodes' own
    uploads. The validation runs' passes are on the device together."""
    runs = [
        [73946, 111820, 154318, 152211, 147193, 168030, 258261, 49226, 22861, 7064],
        [75283, 108567, 149068, 147655, 143879, 169887, 252649, 49965, 22646, 6859],
        [75636, 106740, 146110, 147155, 142243, 169972, 249746, 48989, 21747, 6916],
        [75684, 107693, 146790, 147690, 142592, 171116, 249942, 49019, 21666, 6950],
        [100183, 144940, 198762, 198237, 191969, 226335, 336866, 65733, 29640, 9263],
    ]
    split, unsplit, capacity, block, own_rows = _batch_layouts(
        monkeypatch, runs, 32, 64
    )
    assert capacity == 32
    assert {n for run in split for n in run} == {16, 32}
    assert sum(map(sum, split)) == 1584
    assert sum(map(sum, unsplit)) == 1600
    assert sum(own_rows) == 2164 * block


def test_a_batchs_runs_split_only_where_that_pads_no_more_blocks(monkeypatch):
    """Over random batches (validation runs of about three quarters of the
    spikes, jittered per electrode, and the full run; runs of very
    different sizes; a huge electrode beside small ones), the runs' passes,
    padded to share their compiled calls, hold no more blocks in all than
    unsplit, and each run's no more rows than its electrodes would each
    uploaded on its own (``_own_upload_rows``), as the electrode E-step
    takes them."""
    rng = np.random.default_rng(1)
    for scenario in range(200):
        n_electrodes = int(rng.integers(1, 12))
        base = np.exp(rng.uniform(np.log(50), np.log(3e6), n_electrodes)).astype(int)
        if scenario % 3 == 0:
            runs = [
                np.maximum(
                    (base * 0.75 * rng.uniform(0.95, 1.05, n_electrodes)).astype(int),
                    1,
                )
                for _ in range(4)
            ] + [base]
        elif scenario % 3 == 1:
            runs = [
                np.maximum((base * f).astype(int), 1) for f in rng.uniform(0.01, 1, 4)
            ]
        else:
            base[0] = int(rng.integers(500_000, 5_000_000))
            base[1:] = rng.integers(10, 20_000, n_electrodes - 1)
            runs = [base, np.maximum((base * 0.75).astype(int), 1)]
        split, unsplit, _, block, own_rows = _batch_layouts(
            monkeypatch,
            runs,
            int(rng.choice([4, 32, 128, 384])),
            int(rng.choice([8, 64])),
        )
        assert sum(map(sum, split)) <= sum(map(sum, unsplit))
        for sizes, rows in zip(split, own_rows, strict=True):
            assert sum(sizes) * block <= rows


def test_runs_keep_electrodes_whole_where_splitting_would_hold_more_blocks(
    monkeypatch,
):
    """Runs of six 128-channel electrodes of 16, 32, 38, 29, 31 and 37
    blocks of 4,096 spikes and twice of 12, 24, 29, 22, 23 and 28 (64
    components): their unsplit passes of 128, 64 and 32 blocks would make
    passes of at most 32 the batch's capacity, but split there the runs'
    passes would hold 544 blocks against 512 unsplit, so no electrode is
    split (``_held_blocks``)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    own = [[16, 32, 38, 29, 31, 37], [12, 24, 29, 22, 23, 28], [12, 24, 29, 22, 23, 28]]
    runs = [[n * cpm._E_STEP_BLOCK for n in blocks] for blocks in own]
    split, unsplit, capacity, block, own_rows = _batch_layouts(
        monkeypatch, runs, 128, 64
    )
    assert block == cpm._E_STEP_BLOCK
    assert unsplit == [[128, 64], [64, 64, 32], [64, 64, 32]]
    assert capacity == 128
    assert split == unsplit

    def held(capacity):
        return cpm._held_blocks(
            own,
            capacity,
            block,
            cpm._block_bytes(block, 128, n_components=64),
            own_rows,
            cpm._E_STEP_PADDING_BYTES,
        )[0]

    assert held(32) == 544
    assert held(128) == 512


def test_validation_runs_pad_no_pass_past_the_electrodes_own(monkeypatch):
    """Four 32-channel electrodes of 61,536, 61,534, 59,668 and 77,039
    spikes (64 components, blocks of 4,096) and four inner-validation runs
    of three quarters of them: the full run's 66 blocks do not take one
    pass of 128 (the electrodes' own passes hold 80), nor are the
    validation runs' passes padded to it; every run's passes hold no more
    rows than its electrodes' own uploads."""
    full = [61536, 61534, 59668, 77039]
    runs = [[n * 3 // 4 for n in full]] * 4 + [full]
    split, _, _, block, own_rows = _batch_layouts(monkeypatch, runs, 32, 64)
    assert sum(split[-1]) <= 80
    for sizes, rows in zip(split, own_rows, strict=True):
        assert sum(sizes) * block <= rows


def test_splitting_electrodes_adds_no_padded_blocks(monkeypatch):
    """A run of electrodes of 1, 127, 1, 1, 17, 1 and 66 blocks of 4,096
    spikes on 128 channels, beside a run of three quarters of them, which
    caps its passes at 64 blocks: the full run splits the 127- and
    66-block electrodes, and the rests of 63 and 2 blocks take passes of 64
    with the small electrodes beside them, so its passes, padded as they
    upload (``_EStepShape.pass_padding``), hold no more blocks than unsplit, two
    passes of 128 (with the small electrodes in a pass of their own, the
    split made five passes of 64)."""
    from types import SimpleNamespace

    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(
        cpm, "_batch_signature", lambda mixture: (mixture.n_components,)
    )
    full = [1, 127, 1, 1, 17, 1, 66]
    runs = [[4096 * n for n in full], [4096 * n * 3 // 4 for n in full]]
    shape = cpm._e_step_shapes(
        [
            [
                SimpleNamespace(
                    marks_whitened=np.empty((n, 0)),
                    mixture=SimpleNamespace(n_channels=128, n_components=8),
                )
                for n in counts
            ]
            for counts in runs
        ]
    )[(8,)]
    key = 128
    assert shape.block == 4096
    assert shape.pass_capacity[key] == 64
    padded = [
        shape.pass_padding[key][filled]
        for _, filled in cpm._run_passes(full, shape.pass_capacity[key])
    ]
    assert sum(padded) <= 2 * 128


def _split_pass_statistics(marks, mixture, pieces, *, n_blocks, seed=0, n_electrodes=1):
    """One electrode's ``_pass_e_step`` statistics over its blocks' pieces.

    ``marks`` (n_spikes, n_channels) are scored by ``mixture`` with 17
    position cells of random rates; each piece ``(first_block, n_blocks)``
    of 64-spike blocks is one pass of ``n_blocks`` blocks, its statistics
    added to the earlier pieces' as a split electrode's are
    (``_run_passes``), its terms and statistics of ``n_electrodes``
    (``_batch_e_step_inputs``). Returns the float64 statistics and the
    summed log likelihood.
    """
    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_columns,
        _batch_e_step_inputs,
        _batch_log_rates,
        _batch_parameters,
        _count_layout,
        _ElectrodeEvents,
        _median_marks,
        _median_pivots,
        _pass_e_step,
        _spike_batch,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(seed)
    n_spikes, n_channels = marks.shape
    n_components, n_cells, block = mixture.n_components, 17, 64
    sample_cells = rng.integers(n_cells, size=400)
    left = rng.integers(-1, 399, size=n_spikes)
    right = np.where(left >= 0, left + 1, -1)
    left_share = rng.uniform(0.0, 1.0, n_spikes)
    electrode = (
        marks,
        sample_cells[np.maximum(left, 0)],
        sample_cells[np.maximum(right, 0)],
        left_share,
        1.0 - left_share,
        rng.normal(-12.0, 2.0, n_spikes),
    )
    events = _ElectrodeEvents(
        left, right, left_share, 1.0 - left_share, np.ones(n_spikes)
    )
    medians = _median_marks([marks])
    with _float64_context():
        terms, statistics = _batch_e_step_inputs(
            _batch_log_rates(
                jnp.asarray(
                    rng.uniform(0.5, 30.0, (n_cells, n_components)), jnp.float32
                ),
                _batch_columns(np.array([0]), [n_components], n_components),
            ),
            jnp.asarray(_median_pivots(medians, n_channels), jnp.float32),
            _batch_parameters([mixture], n_components, n_channels),
            all_full_support=True,
            full_rank=False,
            n_electrodes=n_electrodes,
        )
        log_likelihood = 0.0
        for first, count in pieces:
            rows = slice(first * block, (first + count) * block)
            spikes, _ = _spike_batch(
                [tuple(values[rows] for values in electrode)],
                n_channels,
                medians,
                block=block,
                n_blocks=n_blocks,
                float32_marks=False,
            )
            counts = _count_layout(
                [(_ElectrodeEvents(*(v[rows] for v in events)), marks[rows])],
                sample_cells,
                n_cells,
                block,
                n_blocks,
                n_channels,
            )
            values, _, statistics = _pass_e_step(
                spikes,
                counts,
                terms._replace(projections=None),
                statistics,
                all_full_support=True,
                full_rank=False,
                tail_df=None,
            )
            log_likelihood += float(np.sum(np.asarray(values, np.float64)))
        return jax.device_get(statistics), log_likelihood


@pytest.mark.parametrize("one_pass", [True, False], ids=["one-pass", "two-pass"])
@pytest.mark.parametrize(
    "case", ["means shift between pieces", "a component stops firing"]
)
def test_a_split_electrodes_statistics_match_its_whole_pass(
    case, one_pass, monkeypatch
):
    """An electrode scored in three consecutive pieces, one pass each with
    the statistics carried (as ``_run_passes`` splits one), sums to the
    same float64 statistics as in one pass, to float64 rounding (the
    scatter of each piece about its own means, merged about all of them),
    and to the same float32 log likelihood, to float32 rounding.
    In one case the spikes' means shift by 6 standard deviations between
    the halves; in the other a component's spikes are all in the first
    piece and its tiny responsibilities in the later ones (below 1e-20 of
    its mass) must still be the pieces' own, not lost to the rounding of
    the running sums, or its means and scatter there are those of mark sums
    without mass. Both scatter paths (``_one_pass_scatter_fits``)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_one_pass_scatter_fits", lambda c, k: one_pass)
    cpm._pass_e_step.clear_cache()
    rng = np.random.default_rng(1)
    n_spikes, n_channels = 10 * 64 - 7, 2
    means = np.array([[0.0, 0.0], [0.0, 16.0]])
    if case == "means shift between pieces":
        labels = rng.integers(2, size=n_spikes)
        marks = means[labels] + rng.normal(0.0, 1.0, (n_spikes, n_channels))
        marks[: n_spikes // 2] += 6.0
    else:
        # The first component's spikes, in the first 3 blocks only, are 0 on
        # the first channel, so the first channel's mark sum before the
        # later pieces is 0 and theirs (marks of 3) remain in any sum.
        labels = np.where(
            np.arange(n_spikes) < 3 * 64, rng.integers(2, size=n_spikes), 1
        )
        marks = means[labels] + rng.normal(0.0, 1.0, (n_spikes, n_channels))
        marks[labels == 0, 0] = 0.0
        marks[labels == 1, 0] = 3.0
    mixture = ProbeMarkMixture(
        weights=np.full(2, 0.5),
        means=means,
        basis=np.stack([np.eye(n_channels)] * 2),
        basis_variances=np.ones((2, n_channels)),
        support_indices=np.tile(np.arange(n_channels, dtype=np.int32), (2, 1)),
        support_mask=np.ones((2, n_channels), dtype=bool),
        noise_variance=np.ones(n_channels),
        background_mean=np.zeros(n_channels),
        noise_whitener=np.eye(n_channels),
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(2, dtype=np.int32),
    )
    whole, whole_ll = _split_pass_statistics(marks, mixture, [(0, 10)], n_blocks=16)
    split, split_ll = _split_pass_statistics(
        marks, mixture, [(0, 3), (3, 4), (7, 3)], n_blocks=4
    )
    if case == "a component stops firing":
        # The later pieces alone: the first component's mass there is
        # positive and below the rounding of its mass in the first piece.
        later, _ = _split_pass_statistics(marks, mixture, [(3, 4), (7, 3)], n_blocks=4)
        assert 0.0 < later.mass[0, 0] < 1e-20 * whole.mass[0, 0]
    cpm._pass_e_step.clear_cache()
    for name in ("cell_counts", "mass", "first", "scatter"):
        np.testing.assert_allclose(
            getattr(split, name), getattr(whole, name), **tolerance(True), err_msg=name
        )
    # Each block's log likelihood is a float32 sum over its spikes, which
    # JAX 0.12.1 rounds differently in chunks of another size.
    np.testing.assert_allclose(split_ll, whole_ll, **FLOAT32_ROUNDING)


def test_passes_padded_past_the_batchs_electrodes_score_them_alike():
    """A batch's terms and statistics of more electrodes than its own, the
    copies of its last that its runs' passes of one signature share
    compiled calls with (``_batch_e_step_inputs``), give its electrode the
    same statistics and log likelihood as its own, bitwise; the copies'
    statistics stay zero, and the device M-step takes the electrode's
    own."""
    import jax

    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _batch_parameters,
        _device_m_step_batch,
    )
    from non_local_detector.likelihoods.sorted_spikes_glm import _float64_context

    rng = np.random.default_rng(2)
    n_spikes, n_channels = 5 * 64 - 9, 2
    means = np.array([[0.0, 0.0], [0.0, 16.0]])
    marks = means[rng.integers(2, size=n_spikes)] + rng.normal(
        0.0, 1.0, (n_spikes, n_channels)
    )
    mixture = ProbeMarkMixture(
        weights=np.full(2, 0.5),
        means=means,
        basis=np.stack([np.eye(n_channels)] * 2),
        basis_variances=np.ones((2, n_channels)),
        support_indices=np.tile(np.arange(n_channels, dtype=np.int32), (2, 1)),
        support_mask=np.ones((2, n_channels), dtype=bool),
        noise_variance=np.ones(n_channels),
        background_mean=np.zeros(n_channels),
        noise_whitener=np.eye(n_channels),
        log_det_whitener=0.0,
        contact_positions=None,
        component_peak_channels=np.zeros(2, dtype=np.int32),
    )
    pieces = [(0, 2), (2, 3)]
    own, own_ll = _split_pass_statistics(marks, mixture, pieces, n_blocks=4)
    padded, padded_ll = _split_pass_statistics(
        marks, mixture, pieces, n_blocks=4, n_electrodes=3
    )
    assert padded_ll == own_ll
    for name in ("cell_counts", "mass", "first", "scatter"):
        values = getattr(padded, name)
        assert values.shape[0] == 3
        np.testing.assert_array_equal(values[:1], getattr(own, name), err_msg=name)
        np.testing.assert_array_equal(values[1:], 0.0, err_msg=name)
    with _float64_context():
        parameters = _batch_parameters([mixture], 2, n_channels)
        floor = jnp.asarray([1e-6], dtype=jnp.float64)
        from_own, from_padded = jax.device_get(
            [
                _device_m_step_batch(
                    jax.tree.map(jnp.asarray, statistics),
                    parameters,
                    floor,
                    all_full_support=True,
                )
                for statistics in (own, padded)
            ]
        )
    for got, expected in zip(
        jax.tree.leaves(from_padded), jax.tree.leaves(from_own), strict=True
    ):
        np.testing.assert_array_equal(got, expected)


def test_a_split_electrode_keeps_a_unit_that_stops_firing(monkeypatch):
    """Ten well-separated units on 4 channels, one of them firing only in
    the first 30% of the recording, near 0 on the first channel. With
    blocks of 64 spikes, at most 4 blocks shared and no padding, the full
    run splits the 3,000-spike electrode across passes, where that unit's
    component has a large mass in the first and tiny ones in the later. The
    fit keeps all its components and matches the unsplit fit
    (``_E_STEP_PASS_SPLIT`` of 1) to float32 rounding."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    recording = _make_dense_probe_recording(
        n_channels=4, n_units=4, duration=30.0, seed=4
    )
    rng = np.random.default_rng(0)
    start, stop = recording["position_time"][0], recording["position_time"][-1]
    means = rng.uniform(-40.0, 40.0, (10, 4))
    means[0, 0] = 0.05
    electrodes = []
    for n_spikes, early in ((3000, True), (300, False)):
        times = np.sort(rng.uniform(start, stop, n_spikes))
        labels = rng.integers(10, size=n_spikes)
        if early:
            late = (times > start + 0.3 * (stop - start)) & (labels == 0)
            labels[late] = rng.integers(1, 10, size=int(np.sum(late)))
        electrodes.append((times, means[labels] + rng.normal(0.0, 2.0, (n_spikes, 4))))

    def fit():
        cpm._pass_e_step.clear_cache()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ParameterWarning)
            return fit_clusterless_probe_mixture_encoding_model(
                recording["position_time"],
                recording["position"],
                [times for times, _ in electrodes],
                [marks for _, marks in electrodes],
                recording["environment"],
                noise_covariances=[np.eye(4) * 4.0] * 2,
                covariance_rank=None,
                n_em_iterations=2,
                em_validation_blocks=2,
                em_tol=-np.inf,
                disable_progress_bar=True,
            )

    split = fit()
    monkeypatch.setattr(cpm, "_E_STEP_PASS_SPLIT", 1)
    whole = fit()
    assert [m.n_components for m in split["mark_mixtures"]] == [10, 10]
    _assert_same_fit(split, whole, float32_rounding=True)


def test_a_run_splits_an_electrode_to_share_the_other_runs_passes(monkeypatch, em_runs):
    """With blocks of 64 spikes, at most 4 blocks shared and no padding to
    share a larger pass's call, the first electrode's training spikes take
    a pass of 8 blocks in the validation runs and of 16 in the full run,
    beside the 250-spike electrode's of 4. Every run splits them into
    passes of 4 (5 blocks in pieces of 4 and 1, 10 in pieces of 4, 4 and
    2, each rest in a pass of 4, which holds no more blocks than the
    unsplit pass of 8 or 16), so the passes of all the runs share one
    compiled call, those of the runs that fit the first electrode alone
    too; a split electrode's statistics add up across its passes (the scatter about the
    means of all its spikes). Without the split (``_E_STEP_PASS_SPLIT`` of
    1) the fit is the same, to float32 rounding (the electrode's log
    likelihood and sums are added in another order, and its blocks scored
    in other chunks), and compiles a call for each of the 3 pass sizes."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)

    def fit():
        em_runs.clear()
        cpm._pass_e_step.clear_cache()
        fitted = _fit_full_support_electrodes((8, 7), **_UNEQUAL_ELECTRODES)
        # The passes holding the first electrode, in each run's batch, of
        # the runs that fit both electrodes.
        both = [
            batch
            for em_run in em_runs
            if len(em_run.fitted_indices) == 2
            for batch in em_run._passes
        ]
        passes = [sum(0 in p.positions for p in batch) for batch in both]
        sizes = {p.counts.marks.shape[0] for batch in both for p in batch}
        return fitted, passes, sizes, cpm._pass_e_step._cache_size()

    split, split_passes, split_sizes, split_compiles = fit()
    monkeypatch.setattr(cpm, "_E_STEP_PASS_SPLIT", 1)
    whole, whole_passes, whole_sizes, whole_compiles = fit()
    assert max(split_passes) == 3
    assert max(whole_passes) == 1
    assert split_sizes == {4}
    assert whole_sizes == {4, 8, 16}
    assert (split_compiles, whole_compiles) == (1, 3)
    _assert_same_fit(split, whole, float32_rounding=True)


@pytest.mark.parametrize("one_pass", [True, False], ids=["one-pass", "two-pass"])
def test_a_split_electrodes_fit_matches_unsplit_on_both_scatter_paths(
    one_pass, monkeypatch
):
    """A fit whose electrodes are split across passes (blocks of 64 spikes,
    at most 4 blocks shared, no padding) matches the unsplit fit
    (``_E_STEP_PASS_SPLIT`` of 1) to float32 rounding, with its scatter
    sums taken about a pivot (``_one_pass_scatter_fits``: 2 channels) or
    about the components' means (8 and 7 channels)."""
    from non_local_detector.likelihoods import clusterless_probe_mixture as cpm

    monkeypatch.setattr(cpm, "_E_STEP_BLOCK", 64)
    monkeypatch.setattr(cpm, "_E_STEP_PASS_BLOCKS", 4)
    monkeypatch.setattr(cpm, "_E_STEP_PADDING_BYTES", 0)
    monkeypatch.setattr(cpm, "_default_device_is_accelerator", lambda: True)
    scatter_paths = set()
    fits = cpm._one_pass_scatter_fits

    def recorded(n_channels, n_components):
        scatter_paths.add(fits(n_channels, n_components))
        return fits(n_channels, n_components)

    monkeypatch.setattr(cpm, "_one_pass_scatter_fits", recorded)

    def fit():
        cpm._pass_e_step.clear_cache()
        return _fit_full_support_electrodes(
            (2, 2) if one_pass else (8, 7), **_UNEQUAL_ELECTRODES
        )

    split = fit()
    monkeypatch.setattr(cpm, "_E_STEP_PASS_SPLIT", 1)
    whole = fit()
    assert scatter_paths == {one_pass}
    _assert_same_fit(split, whole, float32_rounding=True)


def test_passes_share_a_larger_sizes_call_within_the_runs_and_total_budgets():
    """Cheapest first, every pass of a size is padded to the next larger
    size of the passes, while each run's padding stays within its budget
    and all of it within the total: of passes of 2, 64 and 128 blocks of 1
    MiB with 70 MiB, the 2 takes 64 (62 MiB), and the two of 64 do not then
    take 128 (128 MiB more); a run with 100 MiB keeps its pass of 2 beside
    one of 128 (126 MiB), so the other run's does too; four runs' passes of
    64 take 128 only with 256 MiB in all."""
    from non_local_detector.likelihoods.clusterless_probe_mixture import (
        _padded_pass_sizes,
    )

    mib = 1 << 20
    unbounded = 1 << 50
    assert _padded_pass_sizes([[2, 64, 128]], [unbounded], 70 * mib, mib) == (
        {2: 64, 64: 64, 128: 128},
        8 * mib,
    )
    assert _padded_pass_sizes(
        [[2, 128], [2, 128]], [200 * mib, 100 * mib], unbounded, mib
    ) == ({2: 2, 128: 128}, unbounded)
    runs = [[64, 128]] * 4
    assert _padded_pass_sizes(runs, [unbounded] * 4, 255 * mib, mib)[0] == {
        64: 64,
        128: 128,
    }
    assert _padded_pass_sizes(runs, [unbounded] * 4, 256 * mib, mib) == (
        {64: 128, 128: 128},
        0,
    )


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
            np.testing.assert_allclose(ll_probe, ll_glm, rtol=1e-4, atol=1e-3)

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
            drop, quadratic_form / max(run.total_spike_weight, 1.0), rtol=1e-6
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
        np.testing.assert_allclose(prepared.penalty_matrix, expected, rtol=1e-12)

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
        assert trace[-1] >= plain["em_diagnostics"]["train_log_likelihood"][-1] - 1e-4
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
            rtol=1e-10,
            atol=1e-8,
        )
        np.testing.assert_allclose(rebuilt.weights, mixture.weights, rtol=1e-12)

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
        assert rmse < 15.0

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
        np.testing.assert_allclose(ll_full_lut, ll_all, rtol=1e-5, atol=1e-4)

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
        np.testing.assert_allclose(ll_loc_lut, ll_loc_all, rtol=1e-5, atol=1e-4)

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
                np.testing.assert_allclose(mix.noise_variance, np.ones(16), atol=1e-12)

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
            rtol=1e-10,
            atol=1e-10,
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
        for mix_unscaled, n_em_iterations, rtol in (
            (unscaled_no_em, 0, 1e-10),
            (mix_small, 2, 1e-5),
        ):
            mix_scaled = fit_mixture(scale, n_em_iterations)
            np.testing.assert_allclose(
                mix_scaled.noise_variance, np.ones(16), atol=1e-12
            )
            np.testing.assert_allclose(
                mix_scaled.log_component_density(probe_marks * scale)
                + 16.0 * np.log(scale),
                mix_unscaled.log_component_density(probe_marks),
                rtol=rtol,
                atol=1e-10,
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
            integrated, enc["summed_ground_process_intensity"], rtol=1e-4, atol=1e-5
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
                np.testing.assert_allclose(sliced, full[sl], rtol=1e-5, atol=1e-4)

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
            fit_w["mean_rates"], fit_sub["mean_rates"], rtol=1e-4
        )
        np.testing.assert_allclose(
            fit_w["summed_ground_process_intensity"],
            fit_sub["summed_ground_process_intensity"],
            rtol=1e-3,
            atol=1e-3,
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
                ll_t + counts[:, None] * log_jac, ll_orig, rtol=1e-4, atol=1e-3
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
        np.testing.assert_allclose(ld_g, ld_no, rtol=1e-10, atol=1e-10)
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
        np.testing.assert_allclose(ll, expected, rtol=1e-5)
        assert resp[0] == pytest.approx(1.0, abs=1e-6)
        assert resp[1] < 1e-20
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
        "device_statistics", [False, True], ids=["host M-step", "device M-step"]
    )
    def test_em_refuses_unscorable_training_and_validation_spikes(
        self, device_statistics, monkeypatch, em_runs
    ):
        """EM raises on a training spike, and on a validation spike, that has
        no finite intensity (its mark's signal density underflows and its
        background intensity is zero) instead of leaving the spike out of the
        log likelihood; with the M-step's statistics on the device too, whose
        training spikes are in passes (``_EStepPass``)."""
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

        def with_unscorable_spike(spikes, marks):
            """The first positive-share spike's marks huge, its background -inf."""
            share = np.asarray(spikes.left_share + spikes.right_share)
            index = np.unravel_index(np.argmax(share > 0), share.shape)
            return (
                spikes._replace(
                    log_background=spikes.log_background.at[index].set(-np.inf)
                ),
                marks.at[index].set(1e20),
            )

        assert run._device_statistics == device_statistics
        if device_statistics:
            from non_local_detector.likelihoods.sorted_spikes_glm import (
                _float64_context,
            )

            # A pass's marks are in its count layout, in float64.
            passes = run._passes[0]
            with _float64_context():
                spikes, marks = with_unscorable_spike(
                    passes[0].spikes, passes[0].counts.marks
                )
            run._passes[0] = (
                passes[0]._replace(
                    spikes=spikes, counts=passes[0].counts._replace(marks=marks)
                ),
                *passes[1:],
            )
        else:
            train_spikes = run._spikes[0]
            spikes, marks = with_unscorable_spike(train_spikes, train_spikes.marks)
            run._spikes[0] = spikes._replace(marks=marks)
        run._e_step()
        with pytest.raises(ValidationError, match="not finite"):
            run.evaluate()

        if device_statistics:
            run._passes[0] = passes
        else:
            run._spikes[0] = train_spikes
        batch = run.batches[0]
        validation_spikes, validation_layout = batch.validation
        spikes, marks = with_unscorable_spike(
            validation_spikes, validation_spikes.marks
        )
        run.batches[0] = batch._replace(
            validation=(spikes._replace(marks=marks), validation_layout)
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
        np.testing.assert_allclose(resp_l[0, 0], resp_r[0, 1], atol=1e-5)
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
        np.testing.assert_allclose(counts[0, 0], counts[1, 1], atol=1e-5)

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
        np.testing.assert_allclose(ld_exact[0, 0] - ld_exact[1, 0], 2.0, atol=1e-4)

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
        np.testing.assert_allclose(ld_cand[0, 0] - ld_cand[1, 0], 2.0, atol=1e-4)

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
        np.testing.assert_allclose(float(ll_0) - float(ll_1), 2.0, atol=1e-4)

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
        np.testing.assert_allclose(owned[3] + owned[4], 1.0, atol=1e-12)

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
            np.testing.assert_allclose(ll_small, ll_large, rtol=1e-5, atol=1e-4)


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
        np.testing.assert_allclose(integral_1d, 1.0, rtol=1e-7, atol=1e-7)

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
        np.testing.assert_allclose(int_x0 * int_x1 / p00, 1.0, rtol=1e-4, atol=1e-4)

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
            np.testing.assert_allclose(jax_ld, host_ld, rtol=1e-4, atol=1e-3)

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
            np.testing.assert_allclose(cand_ld, host_ld, rtol=1e-4, atol=1e-3)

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
        """ECM EM with ``tail_df=6.0`` never decreases penalized train LL."""
        n_ch = 12 if use_geom else 4
        rec = _make_dense_probe_recording(
            n_channels=n_ch, n_units=3, duration=12.0, seed=203
        )
        noise = [np.eye(n_ch) * 20.0 + 1.0] if use_noise else None
        enc = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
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
            rtol=1e-2,
            atol=5e-2,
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
            np.testing.assert_allclose(ll_cand, ll_all, rtol=1e-5, atol=1e-4)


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
        assert correlations[0] > 0.9
        np.testing.assert_allclose(pair_distances, [distances[3, 28]])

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
        assert correlations[0] > 0.9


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
