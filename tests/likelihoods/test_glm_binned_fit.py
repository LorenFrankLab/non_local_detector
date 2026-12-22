"""Sorted-spikes GLM fit on spatially binned sufficient statistics.

The Poisson log likelihood depends on position only through the basis, so the
fit sums spike counts and exposure within small spatial cells and evaluates the
basis at each cell's exposure-weighted mean position, instead of at every time
sample. These tests check the aggregation and that the binned fit is as close to
the true rates as the per-sample fit.
"""

import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_poisson_regressions,
    fit_sorted_spikes_glm_encoding_model,
    log_rate_prior_l2_penalty,
    make_spline_predict_matrix,
    make_track_graph_basis,
    prepare_rate_map_basis,
)
from tests.conftest import EXACT, FLOAT32_RELATIVE, FLOAT64_ROUNDING

# Model-level tolerances (not rounding).
# Binning the positions approximates the per-sample fit: the binned fit may be
# this much further from the true field, in nats per spike.
KL_PER_SPIKE_SLACK = 2e-3
# Dropping columns without support refits a different (smaller) model; its
# rates stay this close to the full model's.
COLUMN_PRUNING_MEDIAN_RTOL = 1e-3
COLUMN_PRUNING_IN_FIELD_RTOL = 2e-4
# Statistical recovery of a simulated field's shape and peak location
# (position units).
FIELD_CONTRAST_MIN = 5.0
PEAK_LOCATION_ATOL = 0.1


def test_aggregation_preserves_totals_and_weights_positions():
    rng = np.random.default_rng(0)
    # Tight clusters of samples, so each occupied cell holds many of them.
    clusters = rng.uniform(1.0, 9.0, size=(20, 2))
    position = clusters[rng.integers(0, 20, 1000)] + rng.uniform(
        -0.01, 0.01, size=(1000, 2)
    )
    exposure = rng.uniform(0.0, 2.0, size=1000)
    env = Environment(
        place_bin_size=1.0, position_range=((0, 10), (0, 10))
    ).fit_place_grid(position, infer_track_interior=False)
    centers = env.place_bin_centers_[env.is_track_interior_.ravel()]
    knot_spacing = 2.5
    prepared = prepare_rate_map_basis(
        env,
        env.place_bin_edges_,
        centers,
        position,
        exposure,
        emission_knot_spacing=knot_spacing,
    )
    cell = prepared.sample_cells
    np.testing.assert_allclose(
        prepared.cell_exposure.sum(), exposure.sum(), **FLOAT64_ROUNDING
    )
    assert prepared.emission_design_matrix.shape[0] == prepared.cell_exposure.size
    # Cells are square and at most 1/16 of the knot spacing wide.
    for index in np.unique(cell):
        assert np.all(np.ptp(position[cell == index], axis=0) < knot_spacing / 16)
    # Each cell's basis row is evaluated at the exposure-weighted mean of its
    # samples.
    first = cell == cell[0]
    assert first.sum() > 10
    expected = np.average(position[first], axis=0, weights=exposure[first])
    np.testing.assert_allclose(
        np.asarray(prepared.emission_design_matrix)[cell[0]],
        np.asarray(
            make_spline_predict_matrix(prepared.emission_design_info, expected[None])
        )[0],
        **FLOAT32_RELATIVE,
    )


def test_aggregation_never_mixes_regions():
    """Samples on different track-graph edges never share a cell, even at the
    same offset along their edges."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(20.0, 0.0))
    graph.add_node(2, pos=(20.0, 20.0))
    graph.add_edge(0, 1, distance=20.0, edge_id=0)
    graph.add_edge(1, 2, distance=20.0, edge_id=1)
    env = Environment(
        place_bin_size=1.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    ).fit_place_grid()
    basis = make_track_graph_basis(env, knot_spacing=10.0)
    # Two samples on each edge, all at offsets in one 0.625 cm cell (1/16 of
    # the 10 cm knot interval).
    offset = np.array([5.10, 5.11, 5.105, 5.115])
    edge = np.array([0, 0, 1, 1])
    linear = (basis.edge_starts[edge] + offset)[:, None]
    prepared = prepare_rate_map_basis(
        env,
        env.place_bin_edges_,
        env.place_bin_centers_[env.is_track_interior_flat_],
        linear,
        np.ones(4),
        emission_knot_spacing=10.0,
    )
    cell = prepared.sample_cells
    assert prepared.n_position_cells == 2
    assert cell[0] == cell[1]
    assert cell[2] == cell[3]
    assert cell[0] != cell[2]


@pytest.mark.slow
def test_binned_fit_is_as_close_to_the_truth_as_the_per_sample_fit():
    rng = np.random.default_rng(0)
    dt, n_time, span = 0.002, 75_000, 78.0
    walk = np.cumsum(rng.normal(0.0, 0.25, (n_time, 2)), axis=0)
    position = 1.0 + np.abs((walk % (2 * span)) - span)
    time = np.arange(n_time) * dt
    env = Environment(
        place_bin_size=3.5, position_range=((0, 80), (0, 80))
    ).fit_place_grid(position, infer_track_interior=True)
    centers = rng.uniform(5.0, 75.0, (12, 2))

    def rate(points):
        return np.stack(
            [
                0.3 + 15.0 * np.exp(-0.5 * np.sum((points - c) ** 2, 1) / 6.0**2)
                for c in centers
            ]
        )

    sample_counts = (rng.random((len(centers), n_time)) < rate(position) * dt).astype(
        float
    )
    spike_times = [time[c > 0] for c in sample_counts]
    enc = fit_sorted_spikes_glm_encoding_model(
        time,
        position,
        spike_times,
        env,
        disable_progress_bar=True,
    )
    interior = env.is_track_interior_.ravel()
    bin_centers = env.place_bin_centers_[interior]
    predict = np.asarray(
        make_spline_predict_matrix(enc["emission_design_info"], bin_centers)
    )
    reference = np.asarray(
        fit_poisson_regressions(
            np.asarray(
                make_spline_predict_matrix(enc["emission_design_info"], position)
            ),
            sample_counts,
            np.full(n_time, dt),
            l2_penalty=log_rate_prior_l2_penalty(predict),
        )
    )
    occupancy = (
        np.histogram2d(
            position[:, 0], position[:, 1], bins=[env.edges_[0], env.edges_[1]]
        )[0].ravel()[interior]
        * dt
    )
    truth = rate(bin_centers).T

    def kl_per_spike(fitted):
        return np.sum(
            occupancy[:, None] * (truth * np.log(truth / fitted) - truth + fitted)
        ) / (sample_counts.sum())

    binned = np.asarray(enc["place_fields"]).T[interior]
    per_sample = np.exp(predict @ reference.T)
    assert kl_per_spike(binned) < kl_per_spike(per_sample) + KL_PER_SPIKE_SLACK


def _plus_maze(seed=0, n_laps=6):
    """Laps from the center out each arm of a plus-shaped maze in a 200 cm box
    (about a fifth of the box) and back, with lateral jitter, and place cells
    along the arms."""
    rng = np.random.default_rng(seed)
    center = np.array([100.0, 100.0])
    ends = [
        np.array([100.0, 0.0]),
        np.array([100.0, 200.0]),
        np.array([0.0, 100.0]),
        np.array([200.0, 100.0]),
    ]
    legs = []
    for _ in range(n_laps):
        for end in ends:
            out = np.linspace(center, end, 6000)
            legs += [out, out[::-1]]
    position = np.concatenate(legs)
    along_x = np.abs(position[:, 1] - 100.0) < 1e-9
    jitter = rng.uniform(-4.0, 4.0, len(position))
    position[:, 1] += np.where(along_x, jitter, 0.0)
    position[:, 0] += np.where(along_x, 0.0, jitter)
    n_time = len(position)
    time = np.arange(n_time) * 0.002
    env = Environment(place_bin_size=3.5).fit_place_grid(position)
    centers = np.array([[100, 20], [100, 180], [20, 100], [180, 100], [100, 100]])
    rate = np.stack(
        [
            0.3 + 15.0 * np.exp(-0.5 * np.sum((position - c) ** 2, 1) / 6.0**2)
            for c in centers
        ]
    )
    spike_times = [time[rng.random(n_time) < r * 0.002] for r in rate]
    return env, time, position, spike_times


def test_2d_basis_drops_columns_without_support_on_the_environment(monkeypatch):
    """Tensor-spline columns that are negligible on every interior bin are dropped:
    the fit has fewer coefficients and the same place fields as with every column."""
    from non_local_detector.likelihoods import sorted_spikes_glm

    env, time, position, spike_times = _plus_maze()
    args = (
        time,
        position,
        spike_times,
        env,
    )
    enc = fit_sorted_spikes_glm_encoding_model(*args, disable_progress_bar=True)
    monkeypatch.setattr(sorted_spikes_glm, "_GLM_COLUMN_SUPPORT_TOL", -1.0)
    every_column = fit_sorted_spikes_glm_encoding_model(
        *args, disable_progress_bar=True
    )

    interior = env.is_track_interior_.ravel()
    bin_centers = env.place_bin_centers_[interior]
    design = enc["emission_design_info"]
    full_predict = np.asarray(
        make_spline_predict_matrix(design.design_info, bin_centers)
    )
    assert np.asarray(enc["coefficients"]).shape[1] < 0.7 * full_predict.shape[1]
    assert np.asarray(every_column["coefficients"]).shape[1] == full_predict.shape[1]
    # The pruned basis selects columns of the same host evaluation: bit-identical.
    np.testing.assert_allclose(
        np.asarray(make_spline_predict_matrix(design, bin_centers)),
        full_predict[:, design.columns],
        **EXACT,
    )
    fitted = np.asarray(enc["place_fields"]).T[interior]
    full = np.asarray(every_column["place_fields"]).T[interior]
    assert np.median(np.abs(fitted - full) / full) < COLUMN_PRUNING_MEDIAN_RTOL


def _open_field_fit(bin_size, box, field_center, field_std, n_time):
    """A random walk in a ``box``-wide square with one Gaussian place field."""
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(0.0, box / 400.0, (n_time, 2)), axis=0)
    position = np.abs((walk % (2 * box)) - box)
    time = np.arange(n_time) * 0.002
    env = Environment(
        place_bin_size=bin_size, position_range=((0, box), (0, box))
    ).fit_place_grid(position)
    distance = np.linalg.norm(position - np.asarray(field_center), axis=1)
    rate = 0.3 + 20.0 * np.exp(-0.5 * (distance / field_std) ** 2)
    spikes = [time[rng.random(n_time) < rate * 0.002]]
    args = (
        time,
        position,
        spikes,
        env,
    )
    return args, position, distance


def test_2d_column_support_includes_positions_between_bin_centers(monkeypatch):
    """With knots closer together than the bins, a column can be negligible at
    every bin center and still carry the field between them, where the fit and
    the local likelihood evaluate it. Such columns are kept: the fitted rates at
    the animal's positions match the fit with every column."""
    from non_local_detector.likelihoods import sorted_spikes_glm

    args, position, distance = _open_field_fit(
        bin_size=5.0,
        box=20.0,
        field_center=(11.3, 8.7),
        field_std=1.5,
        n_time=50_000,
    )

    def local_rates(enc):
        design = np.asarray(
            make_spline_predict_matrix(enc["emission_design_info"], position)
        )
        return np.exp(design @ np.asarray(enc["coefficients"])[0])

    pruned = local_rates(
        fit_sorted_spikes_glm_encoding_model(
            *args, emission_knot_spacing=1.0, disable_progress_bar=True
        )
    )
    monkeypatch.setattr(sorted_spikes_glm, "_GLM_COLUMN_SUPPORT_TOL", -1.0)
    every_column = local_rates(
        fit_sorted_spikes_glm_encoding_model(
            *args, emission_knot_spacing=1.0, disable_progress_bar=True
        )
    )
    # The walk reaches the field by chance: this seed spends 2,023 of 50,000
    # samples within 1 cm of it; seed 2 never does, and fails the next line.
    in_field = distance < 1.0
    assert every_column[in_field].mean() > 10.0
    # Measured max rel diff 3.7e-5; checking support only at bin centers drops
    # in-field columns and gives a max rel diff of 0.85.
    np.testing.assert_allclose(
        pruned[in_field], every_column[in_field], rtol=COLUMN_PRUNING_IN_FIELD_RTOL
    )


def test_fit_cells_are_narrower_than_the_actual_knot_intervals():
    """The fit's position cells follow the spline's actual knots. In a range
    narrower than the requested knot spacing the spline still has knots inside
    it; cells as wide as the requested spacing would merge the whole range into
    one cell and flatten the field."""
    rng = np.random.default_rng(0)
    n_time = 50_000
    position = rng.uniform(0.0, 0.4, n_time)[:, None]
    time = np.arange(n_time) * 0.002
    env = Environment(place_bin_size=0.01, position_range=((0.0, 0.4),)).fit_place_grid(
        position
    )
    rate = 0.3 + 20.0 * np.exp(-0.5 * ((position[:, 0] - 0.1) / 0.08) ** 2)
    spikes = [time[rng.random(n_time) < rate * 0.002]]
    enc = fit_sorted_spikes_glm_encoding_model(
        time,
        position,
        spikes,
        env,
        disable_progress_bar=True,
    )
    interior = env.is_track_interior_.ravel()
    field = np.asarray(enc["place_fields"])[0][interior]
    centers = env.place_bin_centers_.ravel()[interior]
    assert field.max() / field.min() > FIELD_CONTRAST_MIN
    assert abs(centers[np.argmax(field)] - 0.1) < PEAK_LOCATION_ATOL
