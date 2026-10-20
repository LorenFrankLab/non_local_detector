"""Clusterless mixture density network: lambda(x, m) = Lambda(x) sum_k pi_k(x) N(m; mu_k, S_k).

With position-independent means this is the mark GLM's intensity,
sum_k lambda_k(x) N(m; mu_k, S_k) with log-linear lambda_k, fitted jointly by
EM instead of marks first and rate maps second.
"""

import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _CLUSTERLESS_MARK_REFERENCE_SCALES,
)
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_mdn import (
    fit_clusterless_mdn_encoding_model,
    predict_clusterless_mdn_log_likelihood,
)
from non_local_detector.tests.likelihoods.conftest import training_mark_references

DT = 0.002


def _simulate(rng, time, position, units, n_features=4, mark_std=4.0):
    """One electrode: spike times and marks of units (mark_mean, rate_function)."""
    times, marks = [], []
    for mark_mean, rate in units:
        is_spike = rng.random(time.size) < rate(position) * DT
        spike_times = time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum())
        times.append(spike_times)
        marks.append(
            mark_mean + mark_std * rng.standard_normal((is_spike.sum(), n_features))
        )
    times = np.concatenate(times)
    order = np.argsort(times)
    return times[order], np.concatenate(marks)[order]


def _field(center, width=6.0, peak=20.0, baseline=0.3):
    def rate(position):
        return baseline + peak * np.exp(-0.5 * ((position[:, 0] - center) / width) ** 2)

    return rate


@pytest.fixture(scope="module")
def overlapping_units():
    """Two units whose marks overlap (1 SD apart per feature) with distinct fields."""
    rng = np.random.default_rng(1)
    time = np.arange(0.0, 450.0, DT)
    position = (50.0 + 48.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    units = [(np.full(4, 100.0), _field(25.0)), (np.full(4, 104.0), _field(75.0))]
    spike_times, marks = _simulate(rng, time, position, units)
    environment = Environment(place_bin_size=2.0).fit_place_grid(position)
    is_training = time < 300.0
    return {
        "time": time,
        "position": position,
        "spike_times": [spike_times],
        "features": [marks],
        "environment": environment,
        "is_training": is_training,
        "mark_reference": training_mark_references(time, [spike_times], [marks], 1.0),
    }


def _fit(data, fit, **params):
    return fit(
        data["time"],
        data["position"],
        data["spike_times"],
        data["features"],
        data["environment"],
        weights=data["is_training"].astype(float),
        n_mark_components=4,
        disable_progress_bar=True,
        **params,
    )


def _held_out_local_log_likelihood(data, encoding):
    """Local (animal's position) log likelihood summed over the held-out window."""
    time = data["time"]
    held = ~data["is_training"]
    time_edges = np.arange(time[held][0], time[held][-1], 0.02)
    selected = [
        (t >= time_edges[0]) & (t < time_edges[-1]) for t in data["spike_times"]
    ]
    return float(
        np.sum(
            predict_clusterless_mdn_log_likelihood(
                time,
                data["position"],
                [t[s] for t, s in zip(data["spike_times"], selected, strict=True)],
                [f[s] for f, s in zip(data["features"], selected, strict=True)],
                time_edges=time_edges,
                is_local=True,
                mark_reference=data["mark_reference"],
                **encoding,
            )
        )
    )


@pytest.mark.unit
def test_registered_with_the_mark_glm_reference_scale():
    fit, predict = _CLUSTERLESS_ALGORITHMS["clusterless_mdn"]
    assert fit is fit_clusterless_mdn_encoding_model
    assert predict is predict_clusterless_mdn_log_likelihood
    scale = _CLUSTERLESS_MARK_REFERENCE_SCALES["clusterless_mdn"]
    assert scale(mark_reg_covar=4.0) == pytest.approx(2.0)


@pytest.mark.unit
def test_without_em_iterations_it_is_the_mark_glm(overlapping_units):
    mark_glm = _fit(overlapping_units, fit_clusterless_mark_glm_encoding_model)
    mdn = _fit(overlapping_units, fit_clusterless_mdn_encoding_model, n_em_iterations=0)
    for key in ("rate_coefficients", "log_rate_maps"):
        for a, b in zip(mark_glm[key], mdn[key], strict=True):
            np.testing.assert_array_equal(a, b)
    a, b = mark_glm["mark_mixtures"][0], mdn["mark_mixtures"][0]
    np.testing.assert_array_equal(a.means, b.means)
    np.testing.assert_array_equal(a.precisions_cholesky, b.precisions_cholesky)
    np.testing.assert_array_equal(
        mark_glm["summed_ground_process_intensity"],
        mdn["summed_ground_process_intensity"],
    )


@pytest.mark.unit
def test_em_raises_the_marked_log_likelihood(overlapping_units):
    mdn = _fit(
        overlapping_units,
        fit_clusterless_mdn_encoding_model,
        n_em_iterations=8,
        em_validation_blocks=0,
    )
    trace = np.asarray(mdn["em_diagnostics"]["log_likelihood"])
    assert len(trace) >= 3
    assert np.all(np.isfinite(trace))
    # Monotone up to the rate maps' position-cell approximation.
    assert np.all(np.diff(trace) > -1e-3)
    assert trace[-1] > trace[0] + 0.01


@pytest.mark.unit
def test_validation_blocks_choose_the_number_of_iterations(overlapping_units):
    """The iterations run on all the data are the inner fits' best, chosen with
    early stopping."""
    mdn = _fit(
        overlapping_units,
        fit_clusterless_mdn_encoding_model,
        n_em_iterations=30,
        em_patience=3,
    )
    diagnostics = mdn["em_diagnostics"]
    pooled = np.asarray(diagnostics["validation_log_likelihood"])
    assert np.all(np.isfinite(pooled))
    best = int(np.argmax(pooled))
    assert diagnostics["n_iterations"] == best
    # Stopped `patience` iterations after the best, unless at the cap.
    assert len(pooled) == min(best + 3, 30) + 1
    assert len(diagnostics["log_likelihood"]) == (best + 1 if best else 0)


@pytest.mark.unit
def test_training_blocks_are_the_folds_around_a_held_out_block():
    from types import SimpleNamespace

    from non_local_detector.likelihoods.clusterless_mdn import _training_blocks

    n = 1000
    fold = np.arange(n) * 5 // n
    exposure = np.where(fold == 2, 0.0, 0.002)
    blocks = _training_blocks(SimpleNamespace(indices=np.arange(n)), exposure, 4)
    for block, expected_fold in zip(blocks, (0, 1, 3, 4), strict=True):
        np.testing.assert_array_equal(
            np.unique(fold[block & (exposure > 0)]), [expected_fold]
        )
        assert np.sum(exposure[block]) == pytest.approx(0.2 * n * 0.002)


@pytest.mark.unit
def test_joint_fit_separates_overlapping_marks_by_position(overlapping_units):
    """Position-aware responsibilities beat the mark GLM's on held-out spikes."""
    mark_glm = _fit(overlapping_units, fit_clusterless_mark_glm_encoding_model)
    mdn = _fit(overlapping_units, fit_clusterless_mdn_encoding_model)
    gain = _held_out_local_log_likelihood(
        overlapping_units, mdn
    ) - _held_out_local_log_likelihood(overlapping_units, mark_glm)
    n_held_spikes = np.sum(overlapping_units["spike_times"][0] >= 300.0)
    assert gain / n_held_spikes > 0.02


@pytest.mark.unit
def test_intensity_integrates_over_marks_to_the_ground_intensity():
    """sum_m lambda(x, m) dm equals the expected-count rate at every bin."""
    rng = np.random.default_rng(2)
    time = np.arange(0.0, 200.0, DT)
    position = (50.0 + 48.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    units = [(np.array([10.0]), _field(25.0)), (np.array([14.0]), _field(70.0))]
    spike_times, marks = _simulate(
        rng, time, position, units, n_features=1, mark_std=2.0
    )
    environment = Environment(place_bin_size=2.0).fit_place_grid(position)
    mdn = fit_clusterless_mdn_encoding_model(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        n_mark_components=3,
        disable_progress_bar=True,
    )
    grid = np.linspace(-20.0, 45.0, 4001)[:, None]
    log_density = mdn["mark_mixtures"][0].log_component_density(grid)
    log_rates = np.asarray(mdn["log_rate_maps"][0], float)
    intensity = np.exp(logsumexp(log_density[:, None, :] + log_rates[None], axis=2))
    np.testing.assert_allclose(
        np.trapezoid(intensity, grid[:, 0], axis=0),
        mdn["summed_ground_process_intensity"],
        rtol=1e-4,
    )


@pytest.mark.unit
def test_flat_version_has_no_spatial_structure(overlapping_units):
    flat = _fit(
        overlapping_units, fit_clusterless_mdn_encoding_model, log_rate_prior_std=1e-3
    )
    log_rates = np.asarray(flat["log_rate_maps"][0])
    assert np.max(np.ptp(log_rates, axis=0)) < 0.01


@pytest.mark.unit
@pytest.mark.parametrize("is_local", [False, True])
def test_electrode_without_encoding_spikes_is_background_only(
    overlapping_units, is_local
):
    data = {
        **overlapping_units,
        "spike_times": [overlapping_units["spike_times"][0], np.zeros(0)],
        "features": [overlapping_units["features"][0], np.zeros((0, 4))],
        "mark_reference": [*overlapping_units["mark_reference"], None],
    }
    with pytest.warns(UserWarning, match="no effective encoding spikes"):
        mdn = _fit(data, fit_clusterless_mdn_encoding_model, n_em_iterations=2)
    assert mdn["mark_mixtures"][1] is None
    time_edges = np.arange(300.0, 302.0, 0.02)
    result = predict_clusterless_mdn_log_likelihood(
        data["time"],
        data["position"],
        [t[(t >= 300.0) & (t < 302.0)] for t in data["spike_times"]],
        [
            f[(t >= 300.0) & (t < 302.0)]
            for t, f in zip(data["spike_times"], data["features"], strict=True)
        ],
        time_edges=time_edges,
        is_local=is_local,
        mark_reference=data["mark_reference"],
        **mdn,
    )
    assert np.all(np.isfinite(np.asarray(result)))


@pytest.mark.unit
def test_predict_is_the_mark_glm_predict(overlapping_units):
    mdn = _fit(overlapping_units, fit_clusterless_mdn_encoding_model, n_em_iterations=2)
    time_edges = np.arange(300.0, 305.0, 0.02)
    spikes = [t[(t >= 300.0) & (t < 305.0)] for t in overlapping_units["spike_times"]]
    marks = [
        f[(t >= 300.0) & (t < 305.0)]
        for t, f in zip(
            overlapping_units["spike_times"], overlapping_units["features"], strict=True
        )
    ]
    for is_local in (False, True):
        args = (overlapping_units["time"], overlapping_units["position"], spikes, marks)
        kwargs = {
            "time_edges": time_edges,
            "is_local": is_local,
            "mark_reference": overlapping_units["mark_reference"],
        }
        mark_glm_keys = {k: v for k, v in mdn.items() if k != "em_diagnostics"}
        np.testing.assert_array_equal(
            predict_clusterless_mdn_log_likelihood(*args, **kwargs, **mdn),
            predict_clusterless_mark_glm_log_likelihood(
                *args, **kwargs, **mark_glm_keys
            ),
        )


@pytest.mark.unit
def test_unknown_fit_parameter_raises(overlapping_units):
    with pytest.raises(ValidationError, match="n_em_iteration"):
        _fit(overlapping_units, fit_clusterless_mdn_encoding_model, n_em_iteration=3)


@pytest.mark.integration
def test_detector_decodes_and_refits_with_posterior_weights():
    from non_local_detector.models import NonLocalClusterlessDetector
    from non_local_detector.simulate.clusterless_simulation import (
        make_simulated_run_data,
    )
    from non_local_detector.time_edges import time_edges_from_centers

    sim = make_simulated_run_data(
        n_tetrodes=2, place_field_means=np.arange(0, 80, 20), n_runs=3, seed=42
    )
    detector = NonLocalClusterlessDetector(
        clusterless_algorithm="clusterless_mdn",
        clusterless_algorithm_params={"n_em_iterations": 3},
    )
    results = detector.estimate_parameters(
        position_time=sim.position_time,
        position=sim.position,
        spike_times=sim.spike_times,
        spike_waveform_features=sim.spike_waveform_features,
        time_edges=time_edges_from_centers(sim.position_time),
        max_iter=2,
        estimate_encoding_model=True,
    )
    assert np.all(np.isfinite(np.asarray(results.attrs["marginal_log_likelihoods"])))
    assert np.all(np.isfinite(results.acausal_state_probabilities.values))


@pytest.mark.unit
def test_track_graph_fit_counts_exposure_in_interior_bins():
    """On a track graph the expected count bins the 2-D tracking into its linear
    bins: every second of exposure lands in an interior bin."""
    import networkx as nx

    from non_local_detector.likelihoods.clusterless_mdn import _interior_bin_exposure

    nodes = {0: (0.0, 0.0), 1: (40.0, 0.0), 2: (70.0, 30.0), 3: (70.0, -30.0)}
    edges = [(0, 1), (1, 2), (1, 3)]
    graph = nx.Graph()
    for node, pos in nodes.items():
        graph.add_node(node, pos=pos)
    for edge_id, (u, v) in enumerate(edges):
        graph.add_edge(
            u,
            v,
            distance=float(np.linalg.norm(np.subtract(nodes[u], nodes[v]))),
            edge_id=edge_id,
        )
    environment = Environment(
        place_bin_size=1.0, track_graph=graph, edge_order=edges, edge_spacing=10.0
    ).fit_place_grid()
    sequence = (0, 1, 2, 1, 3, 1, 0)
    legs = [
        np.linspace(nodes[a], nodes[b], 1500)
        for a, b in zip(sequence[:-1], sequence[1:], strict=True)
    ]
    position = np.tile(np.concatenate(legs), (4, 1))
    time = np.arange(len(position)) * DT
    exposure = np.full(len(position), DT)
    linear = environment._linear_position(position)[:, None]
    np.testing.assert_allclose(
        _interior_bin_exposure(environment, linear, exposure).sum(), exposure.sum()
    )
    rng = np.random.default_rng(5)
    rate = 0.5 + 20.0 * np.exp(
        -0.5 * np.sum((position - np.array(nodes[2])) ** 2, axis=1) / 16.0
    )
    is_spike = rng.random(len(time)) < rate * DT
    spike_times = time[is_spike]
    marks = 80.0 + 4.0 * rng.standard_normal((is_spike.sum(), 4))
    mdn = fit_clusterless_mdn_encoding_model(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        n_mark_components=2,
        n_em_iterations=3,
        em_validation_blocks=0,
        disable_progress_bar=True,
    )
    trace = np.asarray(mdn["em_diagnostics"]["log_likelihood"])
    assert np.all(np.isfinite(trace)) and np.all(np.diff(trace) > -1e-3)


@pytest.mark.unit
def test_fixed_iteration_count_for_the_matched_flat(overlapping_units):
    """Without validation and with em_tol=-inf, exactly n_em_iterations run,
    so a flat refit can keep the spatial fit's chosen count."""
    mdn = _fit(
        overlapping_units,
        fit_clusterless_mdn_encoding_model,
        n_em_iterations=4,
        em_validation_blocks=0,
        em_tol=-np.inf,
        log_rate_prior_std=1e-3,
    )
    assert mdn["em_diagnostics"]["n_iterations"] == 4
    assert len(mdn["em_diagnostics"]["log_likelihood"]) == 5
