"""Per-electrode component selection of ``clusterless_probe_mixture``.

``adaptive_components=True`` prunes components under a sparse Dirichlet prior
on the component weights and merges components whose means the recording noise
cannot tell apart.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import (
    ClusterlessDecoder,
    Environment,
    time_edges_from_centers,
)
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    ProbeMarkMixture,
    _full_channel_means,
    _merge_close_components,
    _merged_rate_coefficients,
    _prune_components,
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.likelihoods.probe_geometry import compute_zca_whitener
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_prepared_rate_maps,
    glm_rates,
    prepare_rate_map_basis,
)

NOISE_SD = 5.0  # µV, isotropic on every channel


def _clustered_recording(
    cluster_means: list[np.ndarray], *, duration: float = 60.0, seed: int = 0
):
    """Tetrode-like electrodes whose marks are noise-width Gaussian clusters.

    Each cluster is a unit with its own place field on a 100 cm track; its
    marks are its mean amplitude plus isotropic recording noise of
    ``NOISE_SD`` on every channel, so the true count of mark clusters per
    electrode is ``len(cluster_means[e])``.
    """
    rng = np.random.default_rng(seed)
    fs = 50.0
    time = np.arange(int(duration * fs)) / fs
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    spike_times, spike_marks = [], []
    for means in cluster_means:
        n_clusters, n_channels = means.shape
        fields = np.linspace(15.0, 85.0, n_clusters)
        rates = 2.0 + 20.0 * np.exp(
            -0.5 * ((position[:, :1] - fields[None, :]) / 10.0) ** 2
        )
        times_e, marks_e = [], []
        for c in range(n_clusters):
            counts = rng.poisson(rates[:, c] / fs)
            t = np.repeat(time, counts) + rng.uniform(-0.5 / fs, 0.5 / fs, counts.sum())
            times_e.append(np.clip(t, time[0], time[-1]))
            marks_e.append(
                means[c] + rng.normal(0.0, NOISE_SD, size=(counts.sum(), n_channels))
            )
        t_all = np.concatenate(times_e)
        order = np.argsort(t_all)
        spike_times.append(t_all[order])
        spike_marks.append(np.concatenate(marks_e)[order])
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    return env, time, position, spike_times, spike_marks


def _two_and_four_cluster_means() -> list[np.ndarray]:
    """Electrode 0 has 2 clusters and electrode 1 has 4, all >= 10 noise SDs apart."""
    amp = 80.0
    return [
        np.array([[amp, 20.0, 10.0, 0.0], [10.0, 0.0, amp, 30.0]]),
        np.array(
            [
                [amp, 0.0, 0.0, 0.0],
                [0.0, amp, 0.0, 0.0],
                [0.0, 0.0, amp, 0.0],
                [30.0, 30.0, 30.0, amp],
            ]
        ),
    ]


def _two_column_probe(n_contacts: int, pitch: float = 20.0) -> np.ndarray:
    """Staggered two-column contact positions in µm, shape (n_contacts, 2)."""
    rows = np.arange(n_contacts) // 2
    x = (np.arange(n_contacts) % 2) * pitch + (rows % 2) * (0.5 * pitch)
    return np.column_stack([x, rows * pitch]).astype(np.float64)


def _dense_shanks_recording(units_per_shank: list[int], *, n_contacts: int = 32):
    """Dense two-column shanks; each unit's marks are its footprint plus noise.

    Unit ``u`` of a shank sits beside the shank at a depth spread along it,
    with a Gaussian amplitude footprint (100 µV peak, 40 µm SD) and isotropic
    ``NOISE_SD`` recording noise, so each shank's true number of mark
    clusters is its number of units. Footprints span several probe tiles, so
    the tiled initialization starts with duplicated components.

    Returns
    -------
    data : tuple
        ``(environment, time, position, spike_times, spike_marks)``.
    contact_positions : list of np.ndarray, each shape (n_contacts, 2)
    templates : list of np.ndarray, each shape (n_units, n_contacts)
    """
    rng = np.random.default_rng(0)
    fs = 50.0
    time = np.arange(int(60.0 * fs)) / fs
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    contacts = _two_column_probe(n_contacts)
    spike_times, spike_marks, templates = [], [], []
    for n_units in units_per_shank:
        depth = np.linspace(
            contacts[:, 1].min() + 20.0, contacts[:, 1].max() - 20.0, n_units
        )
        units = np.column_stack([np.full(n_units, 10.0), depth])
        d2 = np.sum((units[:, None, :] - contacts[None, :, :]) ** 2, axis=-1)
        template = 100.0 * np.exp(-0.5 * d2 / 40.0**2)
        fields = np.linspace(10.0, 90.0, n_units)
        rates = 2.0 + 20.0 * np.exp(
            -0.5 * ((position[:, :1] - fields[None, :]) / 8.0) ** 2
        )
        times_s, marks_s = [], []
        for u in range(n_units):
            counts = rng.poisson(rates[:, u] / fs)
            t = np.repeat(time, counts) + rng.uniform(-0.5 / fs, 0.5 / fs, counts.sum())
            times_s.append(np.clip(t, time[0], time[-1]))
            marks_s.append(
                template[u] + rng.normal(0.0, NOISE_SD, (counts.sum(), n_contacts))
            )
        t_all = np.concatenate(times_s)
        order = np.argsort(t_all)
        spike_times.append(t_all[order])
        spike_marks.append(np.concatenate(marks_s)[order])
        templates.append(template)
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    data = (env, time, position, spike_times, spike_marks)
    return data, [contacts] * len(units_per_shank), templates


def _fit(env, time, position, spike_times, spike_marks, **kwargs):
    params = {
        "noise_covariances": [np.eye(m.shape[1]) * NOISE_SD**2 for m in spike_marks],
        "n_mark_components": 12,
        "n_em_iterations": 10,
        "em_validation_blocks": 0,
        "disable_progress_bar": True,
    }
    params.update(kwargs)
    return fit_clusterless_probe_mixture_encoding_model(
        time, position, spike_times, spike_marks, env, **params
    )


def _full_support_mixture(
    means_whitened: np.ndarray,
    covariances_whitened: np.ndarray,
    noise_covariance: np.ndarray,
    weights: np.ndarray,
) -> ProbeMarkMixture:
    """A full-support, full-covariance mixture with a measured-noise whitener."""
    n_comp, n_ch = means_whitened.shape
    whitener, log_det = compute_zca_whitener(noise_covariance)
    basis = np.zeros((n_comp, n_ch, n_ch))
    basis_var = np.ones((n_comp, n_ch))
    for k in range(n_comp):
        lam, vec = np.linalg.eigh(covariances_whitened[k])
        order = np.argsort(lam)[::-1]
        basis[k] = vec[:, order]
        basis_var[k] = lam[order]
    return ProbeMarkMixture(
        weights=weights / weights.sum(),
        means=means_whitened.copy(),
        basis=basis,
        basis_variances=basis_var,
        support_indices=np.tile(np.arange(n_ch, dtype=np.int32), (n_comp, 1)),
        support_mask=np.ones((n_comp, n_ch), dtype=bool),
        noise_variance=np.ones(n_ch),
        background_mean=np.zeros(n_ch),
        noise_whitener=whitener,
        log_det_whitener=log_det,
        contact_positions=None,
        component_peak_channels=np.argmax(np.abs(means_whitened), axis=1).astype(
            np.int32
        ),
    )


def _component_covariance(mixture: ProbeMarkMixture, k: int) -> np.ndarray:
    """Whitened covariance of full-support component ``k`` (channel order)."""
    q = mixture.basis[k]
    lam = mixture.basis_variances[k]
    std = np.eye(len(q)) - q @ q.T + (q * lam[None, :]) @ q.T
    d = np.sqrt(mixture.noise_variance[mixture.support_indices[k]])
    cov_support = d[:, None] * std * d[None, :]
    order = np.argsort(mixture.support_indices[k])
    return cov_support[np.ix_(order, order)]


@pytest.mark.integration
def test_recovers_the_number_of_units_per_shank_from_a_larger_start():
    units = [3, 6]
    data, contacts, templates = _dense_shanks_recording(units)
    common = {"contact_positions": contacts, "n_mark_components": 24}
    fixed = _fit(*data, **common)
    # Fixed K keeps the tiled initialization's duplicates.
    assert all(
        m.n_components > n for m, n in zip(fixed["mark_mixtures"], units, strict=True)
    )

    model = _fit(*data, adaptive_components=True, **common)
    mixtures = model["mark_mixtures"]
    assert [m.n_components for m in mixtures] == units
    adaptive = model["em_diagnostics"]["adaptive_components"]
    assert adaptive["n_components"] == units
    assert all(
        n > u for n, u in zip(adaptive["n_initial_components"], units, strict=True)
    )
    assert [len(slots) for slots in adaptive["component_slots"]] == units
    for mixture, template in zip(mixtures, templates, strict=True):
        means = _full_channel_means(mixture) * NOISE_SD  # whitened -> µV
        distance = np.linalg.norm(means[:, None, :] - template[None], axis=-1)
        unit = np.argmin(distance, axis=1)
        assert sorted(unit) == list(range(len(template)))  # one component per unit
        for k in range(mixture.n_components):
            support = mixture.support_indices[k, mixture.support_mask[k]]
            error = np.abs(means[k, support] - template[unit[k], support])
            assert np.max(error) < 0.5 * NOISE_SD
    for log_rates, coefficients, mixture in zip(
        model["log_rate_maps"], model["rate_coefficients"], mixtures, strict=True
    ):
        assert log_rates.shape[1] == mixture.n_components
        assert coefficients.shape[0] == mixture.n_components
        assert np.all(np.isfinite(log_rates))
    for merges in adaptive["merges"]:
        for merge in merges:
            assert merge["separation_noise_sd"] < 2.0
            # Isotropic noise: mark-unit separation is noise SDs times NOISE_SD.
            np.testing.assert_allclose(
                merge["separation_mark_units"],
                merge["separation_noise_sd"] * NOISE_SD,
                rtol=1e-6,
            )


@pytest.mark.unit
def test_merges_components_closer_than_the_noise_threshold_only():
    noise_sd = np.array([2.0, 3.0, 4.0, 5.0])  # µV per channel
    noise_cov = np.diag(noise_sd**2)
    means = np.array(
        [
            [10.0, 0.0, 0.0, 0.0],
            [11.5, 0.0, 0.0, 0.0],  # 1.5 noise SDs from component 0
            [10.0, 4.0, 0.0, 0.0],  # 4 noise SDs from component 0
        ]
    )
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(3):
        a = rng.normal(size=(4, 4)) * 0.3
        covs.append(np.eye(4) + a @ a.T)
    covs = np.stack(covs)
    mass = np.array([300.0, 100.0, 200.0])
    mixture = _full_support_mixture(means, covs, noise_cov, mass)
    merged, alive, destination, records = _merge_close_components(
        mixture,
        mass,
        np.ones(3, dtype=bool),
        merge_noise_sd=2.0,
        covariance_rank=None,
        mark_reg_covar=1.0,
    )
    np.testing.assert_array_equal(alive, [True, False, True])
    np.testing.assert_array_equal(destination, [0, 0, 2])
    assert len(records) == 1
    record = records[0]
    assert (record["kept"], record["absorbed"]) == (0, 1)
    np.testing.assert_allclose(record["separation_noise_sd"], 1.5)
    # 1.5 noise SDs on a channel whose noise SD is 2 µV is 3 µV.
    np.testing.assert_allclose(record["separation_mark_units"], 3.0)
    assert (record["spikes_kept"], record["spikes_absorbed"]) == (300.0, 100.0)

    # Moment-matched Gaussian merge of the two mark densities.
    share = mass[:2] / mass[:2].sum()
    mean = share @ means[:2]
    cov = sum(
        share[i] * (covs[i] + np.outer(means[i] - mean, means[i] - mean))
        for i in range(2)
    )
    order = np.argsort(merged.support_indices[0])
    np.testing.assert_allclose(merged.means[0][order], mean, atol=1e-12)
    np.testing.assert_allclose(_component_covariance(merged, 0), cov, atol=1e-10)
    # Components that were not merged are untouched.
    np.testing.assert_array_equal(merged.means[2], mixture.means[2])
    np.testing.assert_array_equal(merged.basis[2], mixture.basis[2])


@pytest.mark.unit
def test_merge_threshold_zero_merges_nothing():
    means = np.array([[10.0, 0.0], [10.1, 0.0]])
    mixture = _full_support_mixture(
        means, np.stack([np.eye(2)] * 2), np.eye(2), np.ones(2)
    )
    _, alive, destination, records = _merge_close_components(
        mixture,
        np.array([5.0, 5.0]),
        np.ones(2, dtype=bool),
        merge_noise_sd=0.0,
        covariance_rank=None,
        mark_reg_covar=1.0,
    )
    assert alive.all()
    assert records == []
    np.testing.assert_array_equal(destination, [0, 1])


@pytest.mark.unit
def test_merge_conserves_the_summed_expected_count():
    rng = np.random.default_rng(1)
    time = np.arange(3000) / 50.0
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    interior = jnp.asarray(env.place_bin_centers_[env.is_track_interior_flat_])
    exposure = np.full(len(time), 1.0 / 50.0)
    prepared = prepare_rate_map_basis(
        env,
        env.place_bin_edges_,
        interior,
        env.decoding_position(position),
        exposure,
        emission_knot_spacing=10.0,
    )
    cells = prepared.sample_cells
    counts = np.zeros((2, prepared.n_position_cells))
    for row, field in enumerate((30.0, 70.0)):
        rate = 1.0 + 15.0 * np.exp(-0.5 * ((position[:, 0] - field) / 8.0) ** 2)
        np.add.at(counts[row], cells, rng.poisson(rate / 50.0))
    coef, _ = fit_prepared_rate_maps(prepared, counts)
    coef = np.asarray(coef)

    def expected_counts(c: np.ndarray) -> np.ndarray:
        rates = np.asarray(glm_rates(prepared.emission_design_matrix, c), np.float64)
        return rates.T @ np.asarray(prepared.cell_exposure, np.float64)

    before = expected_counts(coef)
    merged = _merged_rate_coefficients(
        coef, before, np.array([0, 0]), rate_floor=RATE_EPS_HZ
    )
    after = expected_counts(merged)
    np.testing.assert_allclose(after[0], before.sum(), rtol=1e-5)
    assert after[1] < 1e-6  # the absorbed slot sits at the rate floor
    # Refitting the merged map to the summed counts keeps the total.
    refit, _ = fit_prepared_rate_maps(
        prepared,
        np.stack([counts.sum(axis=0), np.zeros_like(counts[0])]),
        initial_coefficients=merged,
    )
    np.testing.assert_allclose(
        expected_counts(np.asarray(refit))[0], before.sum(), rtol=1e-4
    )


@pytest.mark.unit
def test_pruning_reassigns_responsibility_like_an_e_step_without_the_component():
    rng = np.random.default_rng(2)
    n = 50
    resp = rng.dirichlet(np.ones(4), size=n) * 0.9  # 10% background
    resp[:, 2] *= 0.01  # component 2 barely used
    shares = np.full(n, 0.5)
    alive = np.ones(4, dtype=bool)
    new_alive, (resp_l, resp_r), pruned = _prune_components(
        (resp, resp),
        shares,
        shares,
        alive,
        concentration=np.full(4, -1.0),  # each component must keep > 2 spikes
        min_spikes=1.0,
    )
    np.testing.assert_array_equal(new_alive, [True, True, False, True])
    assert [p["component"] for p in pruned] == [2]
    expected = resp / (1.0 - resp[:, 2:3])
    expected[:, 2] = 0.0
    np.testing.assert_allclose(resp_l, expected, rtol=1e-6)
    np.testing.assert_allclose(resp_r, expected, rtol=1e-6)


@pytest.mark.unit
def test_pruning_keeps_the_strongest_component():
    resp = np.array([[0.3, 0.3], [0.1, 0.3]])
    shares = np.ones(2)
    alive, _, pruned = _prune_components(
        (resp, resp),
        shares,
        shares,
        np.ones(2, dtype=bool),
        concentration=np.full(2, -100.0),
        min_spikes=1.0,
    )
    np.testing.assert_array_equal(alive, [False, True])
    assert len(pruned) == 1


@pytest.mark.integration
def test_defaults_do_not_select_components():
    data = _clustered_recording(_two_and_four_cluster_means(), duration=20.0)
    default = _fit(*data, n_em_iterations=3)
    off = _fit(
        *data,
        n_em_iterations=3,
        adaptive_components=False,
        component_weight_concentration=-50.0,
        component_merge_noise_sd=10.0,
        min_component_spikes=100.0,
    )
    assert "adaptive_components" not in default["em_diagnostics"]
    for a, b in zip(default["mark_mixtures"], off["mark_mixtures"], strict=True):
        np.testing.assert_array_equal(a.means, b.means)
        np.testing.assert_array_equal(a.basis_variances, b.basis_variances)
    for a, b in zip(
        default["rate_coefficients"], off["rate_coefficients"], strict=True
    ):
        np.testing.assert_array_equal(a, b)


@pytest.mark.integration
def test_electrode_with_few_spikes_keeps_a_finite_component():
    env, time, position, spike_times, spike_marks = _clustered_recording(
        _two_and_four_cluster_means()[:1], duration=20.0
    )
    rng = np.random.default_rng(5)
    few_times = np.sort(rng.uniform(time[0], time[-1], 3))
    few_marks = np.array([60.0, 0.0, 0.0, 0.0]) + rng.normal(0, NOISE_SD, (3, 4))
    spike_times = [*spike_times, few_times]
    spike_marks = [*spike_marks, few_marks]
    model = _fit(
        env, time, position, spike_times, spike_marks, adaptive_components=True
    )
    assert model["mark_mixtures"][1].n_components >= 1
    assert model["em_diagnostics"]["adaptive_components"]["n_components"][1] >= 1
    assert np.all(np.isfinite(model["log_rate_maps"][1]))
    t = time[:200]
    ll = predict_clusterless_probe_mixture_log_likelihood(
        t,
        position[:200],
        spike_times,
        spike_marks,
        time_edges=time_edges_from_centers(t),
        mark_reference=fit_mark_references(spike_marks, kernel_scale=1.0),
        is_local=False,
        **model,
    )
    assert np.all(np.isfinite(np.asarray(ll)))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("component_weight_concentration", np.inf),
        ("component_merge_noise_sd", -1.0),
        ("min_component_spikes", 0.0),
    ],
)
def test_invalid_adaptive_parameters_are_rejected(name, value):
    data = _clustered_recording(_two_and_four_cluster_means()[:1], duration=4.0)
    with pytest.raises(ValidationError, match=name):
        _fit(*data, adaptive_components=True, **{name: value})


@pytest.mark.integration
def test_detector_fit_with_inner_validation_saves_and_reloads(tmp_path):
    (env, time, position, spike_times, spike_marks), contacts, _ = (
        _dense_shanks_recording([3])
    )
    detector = ClusterlessDecoder(
        environments=env,
        sampling_frequency=50.0,
        clusterless_algorithm="clusterless_probe_mixture",
        clusterless_algorithm_params={
            "contact_positions": contacts,
            "noise_covariances": [np.eye(32) * NOISE_SD**2],
            "n_mark_components": 16,
            "n_em_iterations": 4,
            "adaptive_components": True,
            "disable_progress_bar": True,
        },
    ).fit(time, position, spike_times, spike_marks)
    encoding = detector.encoding_model_[("", 0)]
    adaptive = encoding["em_diagnostics"]["adaptive_components"]
    assert adaptive["n_components"] == [encoding["mark_mixtures"][0].n_components]
    assert adaptive["n_components"][0] < adaptive["n_initial_components"][0]

    path = tmp_path / "adaptive.nld"
    detector.save_model(path)
    loaded = ClusterlessDecoder.load_model(path)
    assert (
        loaded.encoding_model_[("", 0)]["em_diagnostics"] == encoding["em_diagnostics"]
    )
    edges = time_edges_from_centers(time[:200])
    original, reloaded = (
        model.predict(
            spike_times,
            spike_marks,
            time_edges=edges,
            position=position[:200],
            position_time=time[:200],
        )
        for model in (detector, loaded)
    )
    np.testing.assert_array_equal(
        reloaded.acausal_posterior.values, original.acausal_posterior.values
    )


@pytest.mark.integration
def test_fitted_rate_maps_match_the_spike_count_after_the_prior_selects():
    """The prior selects components but does not shrink the final rate maps."""
    data, contacts, _ = _dense_shanks_recording([3, 6])
    env, _, position, spike_times, _ = data
    model = _fit(
        *data,
        contact_positions=contacts,
        n_mark_components=24,
        adaptive_components=True,
        component_weight_concentration=-200.0,  # shrinks each map by 201 spikes
    )
    occupancy = np.histogram(position[:, 0], bins=env.place_bin_edges_.ravel())[0]
    occupancy = occupancy[env.is_track_interior_flat_] / 50.0  # seconds
    expected = sum(
        np.exp(log_rates).sum(axis=1) @ occupancy
        for log_rates in model["log_rate_maps"]
    )
    n_spikes = sum(len(times) for times in spike_times)
    # Shrunk maps would fall short by 9 * 201 spikes (about 20%).
    np.testing.assert_allclose(expected, n_spikes, rtol=0.02)
