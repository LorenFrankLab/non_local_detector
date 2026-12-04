"""Tests for the graph-Laplacian eigenmode rate-map basis.

The eigenmode basis replaces the tensor-product spline in 2-D GLM rate maps
(``rate_map_basis="eigenmodes"``): its smoothing follows the environment's
interior-bin graph, so a field does not reach across a wall the animal never
crossed.
"""

import pickle

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gamma

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import rate_map_prior, sorted_spikes_glm
from non_local_detector.likelihoods.clusterless_flow_mixture import (
    fit_clusterless_flow_mixture_encoding_model,
    predict_clusterless_flow_mixture_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.diffusion import build_laplacian, environment_graph
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.likelihoods.sorted_spikes_glm import (
    EigenmodeBasis,
    TensorSplineBasis,
    make_spline_predict_matrix,
)
from non_local_detector.time_edges import time_edges_from_centers

DT = 0.1
BASELINE = 0.5
# A field against the west face of the wall (x in 16-24, y > 10), and the point
# just across it: 10 cm away in a straight line but ~50 cm through the arena.
FIELD_CENTER = np.array([15.0, 30.0])
MIRROR = np.array([25.0, 30.0])
# Spline columns about twice this wide span the 8 cm wall.
KNOT_SPACING = 10.0


def _field_rate(position):
    distance2 = np.sum((position - FIELD_CENTER) ** 2, axis=1)
    return BASELINE + 30.0 * np.exp(-0.5 * distance2 / 3.0**2)


@pytest.fixture(scope="module")
def u_arena():
    """A 40 x 40 cm arena split by an 8 cm wall (x in 16-24, y > 10).

    Positions are independent uniform draws off the wall, one per 100 ms
    sample, so the two arms meet only below y = 10. The wall is four 2 cm bins
    wide: the interior inference closes gaps up to two bins.
    """
    rng = np.random.default_rng(0)
    points = rng.uniform([0.0, 0.0], [40.0, 40.0], size=(120_000, 2))
    in_wall = (points[:, 0] > 16.0) & (points[:, 0] < 24.0) & (points[:, 1] > 10.0)
    position = points[~in_wall]
    environment = Environment(place_bin_size=2.0).fit_place_grid(
        position, infer_track_interior=True
    )
    centers = environment.place_bin_centers_[environment.is_track_interior_.ravel()]
    in_wall_bin = (np.abs(centers[:, 0] - 20.0) < 4.0) & (centers[:, 1] > 12.0)
    assert not np.any(in_wall_bin), "the wall must not be interior"
    counts = rng.poisson(_field_rate(position) * DT)
    return {
        "environment": environment,
        "position": position,
        "counts": counts[np.newaxis].astype(float),
        "time": np.arange(len(position)) * DT,
        "rng_seed": 1,
    }


def _interior_centers(environment):
    return jnp.asarray(
        environment.place_bin_centers_[environment.is_track_interior_.ravel()]
    )


def _fit(u_arena, rate_map_basis, **kwargs):
    environment = u_arena["environment"]
    return sorted_spikes_glm.fit_rate_maps(
        environment,
        environment.place_bin_edges_,
        _interior_centers(environment),
        u_arena["position"],
        u_arena["counts"],
        np.full(len(u_arena["position"]), DT),
        emission_knot_spacing=KNOT_SPACING,
        rate_map_basis=rate_map_basis,
        **kwargs,
    )


def _rate_at(environment, rates, point):
    centers = np.asarray(_interior_centers(environment))
    return float(
        np.asarray(rates)[np.argmin(np.linalg.norm(centers - point, axis=1)), 0]
    )


def test_eigenmode_rate_map_does_not_leak_across_a_wall(u_arena):
    """Across the wall from the field the eigenmode map keeps the true rate,
    while the tensor spline, which only sees straight-line distance, carries
    the field over (measured: true 0.62 Hz, eigenmodes 0.66, spline 2.2)."""
    environment = u_arena["environment"]
    _, _, spline_rates = _fit(u_arena, "spline")
    _, _, eigen_rates = _fit(u_arena, "eigenmodes")
    true_mirror = float(_field_rate(MIRROR[np.newaxis])[0])

    spline_mirror = _rate_at(environment, spline_rates, MIRROR)
    eigen_mirror = _rate_at(environment, eigen_rates, MIRROR)
    eigen_peak = _rate_at(environment, eigen_rates, FIELD_CENTER)

    assert abs(np.log(eigen_mirror / true_mirror)) < np.log(1.3)
    assert spline_mirror > 2.0 * true_mirror
    # The field itself is still recovered (true peak 30.5 Hz).
    assert 20.0 < eigen_peak < 45.0


def test_default_mode_count_matches_the_spline_columns(u_arena):
    """With the same knot spacing, the eigenmode basis has as many columns as
    the supported tensor-spline basis, so only the basis changes."""
    spline_basis, spline_coef, _ = _fit(u_arena, "spline")
    eigen_basis, eigen_coef, _ = _fit(u_arena, "eigenmodes")
    assert isinstance(spline_basis, TensorSplineBasis)
    assert isinstance(eigen_basis, EigenmodeBasis)
    assert eigen_coef.shape == spline_coef.shape


def test_explicit_mode_count(u_arena):
    basis, coefficients, _ = _fit(u_arena, "eigenmodes", n_rate_map_modes=12)
    assert basis.modes.shape[1] == 12
    assert coefficients.shape == (1, 12)


def test_design_is_intercept_plus_modes_at_bin_centers(u_arena):
    basis, _, _ = _fit(u_arena, "eigenmodes")
    centers = np.asarray(_interior_centers(u_arena["environment"]))
    design = np.asarray(make_spline_predict_matrix(basis, centers))
    np.testing.assert_allclose(design, basis.modes, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(basis.modes[:, 0], 1.0)
    # The other columns are non-constant: none is a multiple of the intercept.
    assert np.all(np.ptp(basis.modes[:, 1:], axis=0) > 0)


def test_design_interpolates_only_between_connected_bins(u_arena):
    """Between two connected interior centers the design is their average;
    between centers on either side of the wall it is the nearer center's row,
    so nothing mixes across the wall; a NaN position gives a NaN row."""
    environment = u_arena["environment"]
    basis, _, _ = _fit(u_arena, "eigenmodes")
    centers = environment.place_bin_centers_[environment.is_track_interior_.ravel()]

    def row_of(point):
        return basis.modes[np.argmin(np.linalg.norm(centers - point, axis=1))]

    left = centers[np.argmin(np.linalg.norm(centers - [10.0, 30.0], axis=1))]
    # The interior centers left of the wall at the same height, west to east.
    row = centers[(centers[:, 1] == left[1]) & (centers[:, 0] < 16.0)]
    row = row[np.argsort(row[:, 0])]
    right_neighbor = row[np.flatnonzero(row[:, 0] == left[0])[0] + 1]
    midpoint = 0.5 * (left + right_neighbor)
    wall_side = row[-1]
    just_off = wall_side + np.array([0.4, 0.0])

    design = np.asarray(
        make_spline_predict_matrix(
            basis, np.stack([midpoint, just_off, [np.nan, np.nan]])
        )
    )
    np.testing.assert_allclose(
        design[0], 0.5 * (row_of(left) + row_of(right_neighbor)), atol=1e-6
    )
    np.testing.assert_allclose(design[1], row_of(wall_side), atol=1e-6)
    assert np.all(np.isnan(design[2]))


def test_prepared_basis_matches_fit_rate_maps(u_arena):
    """The probe mixture's cached basis fits the same maps as fit_rate_maps."""
    environment = u_arena["environment"]
    exposure = np.full(len(u_arena["position"]), DT)
    basis_ref, coef_ref, rates_ref = _fit(u_arena, "eigenmodes")
    prepared = sorted_spikes_glm.prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        _interior_centers(environment),
        u_arena["position"],
        exposure,
        emission_knot_spacing=KNOT_SPACING,
        rate_map_basis="eigenmodes",
    )
    cell_counts = np.bincount(
        prepared.sample_cells,
        weights=u_arena["counts"][0],
        minlength=prepared.n_position_cells,
    )[np.newaxis]
    coef, rates = sorted_spikes_glm.fit_prepared_rate_maps(prepared, cell_counts)
    assert isinstance(prepared.emission_design_info, EigenmodeBasis)
    np.testing.assert_array_equal(prepared.emission_design_info.modes, basis_ref.modes)
    np.testing.assert_array_equal(np.asarray(coef), np.asarray(coef_ref))
    np.testing.assert_array_equal(np.asarray(rates), np.asarray(rates_ref))


def test_basis_survives_pickling(u_arena):
    basis, _, _ = _fit(u_arena, "eigenmodes")
    points = u_arena["position"][:500]
    restored = pickle.loads(pickle.dumps(basis))
    np.testing.assert_array_equal(
        np.asarray(make_spline_predict_matrix(restored, points)),
        np.asarray(make_spline_predict_matrix(basis, points)),
    )


def test_unknown_basis_name_raises(u_arena):
    with pytest.raises(ValidationError, match="rate_map_basis"):
        _fit(u_arena, "fourier")


def _track_graph_environment():
    """A 50 cm linear track graph environment and positions along it."""
    import networkx as nx

    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(50.0, 0.0))
    graph.add_edge(0, 1, distance=50.0, edge_id=0)
    environment = Environment(
        place_bin_size=2.0, track_graph=graph, edge_order=[(0, 1)], edge_spacing=0.0
    )
    position = np.linspace(0.0, 50.0, 200)[:, np.newaxis]
    return environment.fit_place_grid(position), position


def test_default_basis_is_eigenmodes_in_2d_and_spline_otherwise(u_arena):
    assert (
        sorted_spikes_glm.default_rate_map_basis(None, u_arena["environment"])
        == "eigenmodes"
    )
    track, _ = _track_graph_environment()
    assert sorted_spikes_glm.default_rate_map_basis(None, track) == "spline"
    line = Environment(place_bin_size=2.0).fit_place_grid(
        np.linspace(0.0, 50.0, 200)[:, np.newaxis]
    )
    assert sorted_spikes_glm.default_rate_map_basis(None, line) == "spline"
    assert (
        sorted_spikes_glm.default_rate_map_basis("spline", u_arena["environment"])
        == "spline"
    )


def test_track_graph_environment_raises():
    """A track graph's branch splines already follow its topology."""
    environment, position = _track_graph_environment()
    with pytest.raises(ValidationError, match="track graph"):
        sorted_spikes_glm.fit_rate_maps(
            environment,
            environment.place_bin_edges_,
            _interior_centers(environment),
            position,
            np.ones((1, len(position))),
            np.full(len(position), DT),
            emission_knot_spacing=KNOT_SPACING,
            rate_map_basis="eigenmodes",
        )


def _clusterless_recording(u_arena):
    """One electrode, one unit with the wall-side field, spikes at sample times."""
    rng = np.random.default_rng(u_arena["rng_seed"])
    time = u_arena["time"]
    spike_times = np.repeat(time, u_arena["counts"][0].astype(int))
    marks = 80.0 + 4.0 * rng.standard_normal((len(spike_times), 4))
    return time, [spike_times], [marks]


@pytest.mark.integration
def test_mark_glm_defaults_to_eigenmodes_and_keeps_the_field_on_its_side(u_arena):
    environment = u_arena["environment"]
    time, spike_times, marks = _clusterless_recording(u_arena)
    position = u_arena["position"]
    encoding = fit_clusterless_mark_glm_encoding_model(
        time,
        position,
        spike_times,
        marks,
        environment,
        n_mark_components=2,
        emission_knot_spacing=KNOT_SPACING,
        disable_progress_bar=True,
    )
    assert isinstance(encoding["emission_design_info"], EigenmodeBasis)
    rates = np.exp(np.asarray(encoding["log_rate_maps"][0])).sum(axis=1)
    centers = np.asarray(_interior_centers(environment))
    mirror = rates[np.argmin(np.linalg.norm(centers - MIRROR, axis=1))]
    assert abs(np.log(mirror / float(_field_rate(MIRROR[np.newaxis])[0]))) < np.log(1.3)

    edges = time_edges_from_centers(time[:2000])
    for is_local in (False, True):
        log_likelihood = np.asarray(
            predict_clusterless_mark_glm_log_likelihood(
                time,
                position,
                spike_times,
                marks,
                time_edges=edges,
                mark_reference=fit_mark_references(marks, kernel_scale=1.0),
                is_local=is_local,
                **encoding,
            )
        )
        assert np.all(np.isfinite(log_likelihood))


@pytest.mark.integration
def test_probe_mixture_defaults_to_eigenmodes_and_predicts(u_arena):
    environment = u_arena["environment"]
    time, spike_times, marks = _clusterless_recording(u_arena)
    position = u_arena["position"]
    encoding = fit_clusterless_probe_mixture_encoding_model(
        time,
        position,
        spike_times,
        marks,
        environment,
        n_mark_components=2,
        covariance_rank=None,
        n_em_iterations=2,
        em_validation_blocks=0,
        emission_knot_spacing=KNOT_SPACING,
        disable_progress_bar=True,
    )
    assert isinstance(encoding["emission_design_info"], EigenmodeBasis)
    edges = time_edges_from_centers(time[:2000])
    for is_local in (False, True):
        log_likelihood = np.asarray(
            predict_clusterless_probe_mixture_log_likelihood(
                time,
                position,
                spike_times,
                marks,
                time_edges=edges,
                mark_reference=fit_mark_references(marks, kernel_scale=1.0),
                is_local=is_local,
                **encoding,
            )
        )
        assert np.all(np.isfinite(log_likelihood))


# Small flow settings: the basis, not the flow, is under test.
_FLOW_PARAMS = {
    "n_mark_components": 2,
    "n_flow_layers": 2,
    "n_em_iterations": 2,
    "flow_steps_per_em": 5,
    "em_validation_blocks": 0,
    "emission_knot_spacing": KNOT_SPACING,
    "disable_progress_bar": True,
}


@pytest.mark.integration
def test_flow_mixture_defaults_to_eigenmodes_and_keeps_the_field_on_its_side(u_arena):
    environment = u_arena["environment"]
    time, spike_times, marks = _clusterless_recording(u_arena)
    position = u_arena["position"]
    encoding = fit_clusterless_flow_mixture_encoding_model(
        time, position, spike_times, marks, environment, **_FLOW_PARAMS
    )
    assert isinstance(encoding["emission_design_info"], EigenmodeBasis)
    rates = np.exp(np.asarray(encoding["log_rate_maps"][0])).sum(axis=1)
    centers = np.asarray(_interior_centers(environment))
    mirror = rates[np.argmin(np.linalg.norm(centers - MIRROR, axis=1))]
    assert abs(np.log(mirror / float(_field_rate(MIRROR[np.newaxis])[0]))) < np.log(1.3)

    edges = time_edges_from_centers(time[:2000])
    for is_local in (False, True):
        log_likelihood = np.asarray(
            predict_clusterless_flow_mixture_log_likelihood(
                time,
                position,
                spike_times,
                marks,
                time_edges=edges,
                mark_reference=fit_mark_references(marks, kernel_scale=1.0),
                is_local=is_local,
                **encoding,
            )
        )
        assert np.all(np.isfinite(log_likelihood))


@pytest.mark.integration
def test_flow_mixture_rate_map_basis_options(u_arena):
    """An explicit spline basis and an explicit eigenmode count are honoured."""
    environment = u_arena["environment"]
    time, spike_times, marks = _clusterless_recording(u_arena)
    position = u_arena["position"]
    spline = fit_clusterless_flow_mixture_encoding_model(
        time,
        position,
        spike_times,
        marks,
        environment,
        rate_map_basis="spline",
        **_FLOW_PARAMS,
    )
    assert isinstance(spline["emission_design_info"], TensorSplineBasis)
    modes = fit_clusterless_flow_mixture_encoding_model(
        time,
        position,
        spike_times,
        marks,
        environment,
        rate_map_basis="eigenmodes",
        n_rate_map_modes=12,
        **_FLOW_PARAMS,
    )
    assert modes["emission_design_info"].modes.shape[1] == 12


def test_flow_mixture_eigenmodes_on_a_track_graph_raise():
    environment, position = _track_graph_environment()
    time = np.arange(len(position)) * DT
    with pytest.raises(ValidationError, match="track graph"):
        fit_clusterless_flow_mixture_encoding_model(
            time,
            position,
            [time[::10]],
            [np.ones((len(time[::10]), 4))],
            environment,
            rate_map_basis="eigenmodes",
            **_FLOW_PARAMS,
        )


def _two_width_grid():
    """A 2-D grid of 2 cm then 1 cm wide columns, so bin areas are unequal."""
    x_edges = np.r_[np.arange(0.0, 20.0 + 1e-9, 2.0), np.arange(21.0, 30.0 + 1e-9)]
    y_edges = np.arange(0.0, 20.0 + 1e-9, 2.0)
    return Environment().fit_place_grid_from_edges([x_edges, y_edges])


def _two_room_grid():
    """Two rooms with no interior bin between them: two connected components."""
    edges = [np.arange(0.0, 40.0 + 1e-9, 2.0), np.arange(0.0, 20.0 + 1e-9, 2.0)]
    is_interior = np.ones((20, 10), dtype=bool)
    is_interior[9:11] = False
    return Environment().fit_place_grid_from_edges(edges, is_interior)


def _single_row_grid():
    """A 2-D grid one bin tall: the prior is 1-D along the varying axis."""
    return Environment().fit_place_grid_from_edges(
        [np.arange(0.0, 40.0 + 1e-9, 2.0), np.array([0.0, 3.0])]
    )


def _finite_volume_prior(environment, values, length, sigma=2.0):
    """The Whittle-Matern quadratic form on the interior-bin graph.

    ``c_d (l^-d f^T M f + 2 l^(2-d) f^T K f + l^(4-d) f^T K M^-1 K f)`` for
    columns ``f`` of ``values`` at the interior bins, with ``K = D - C`` the
    graph's conductance Laplacian and ``M`` the bin volumes over the varying
    axes.
    """
    graph, node_order, volumes = environment_graph(environment)
    laplacian = build_laplacian(graph)  # M^-1/2 K M^-1/2
    centers = environment.place_bin_centers_[environment.is_track_interior_flat_]
    varying = np.ptp(centers, axis=0) > 0
    n_dims = int(varying.sum())
    # A bin's volume over the varying axes: drop its widths along the others.
    indices = np.unravel_index(node_order, environment.centers_shape_)
    effective = np.asarray(volumes, dtype=float).copy()
    for axis in np.flatnonzero(~varying):
        effective /= np.diff(environment.edges_[axis])[indices[axis]]
    weighted = np.sqrt(effective)[:, np.newaxis] * values
    applied = laplacian @ weighted
    constant = gamma(2.0 - n_dims / 2.0) / (
        2.0 * (4.0 * np.pi) ** (n_dims / 2.0) * sigma**2
    )
    return constant * (
        length ** (-n_dims) * weighted.T @ weighted
        + 2.0 * length ** (2 - n_dims) * weighted.T @ applied
        + length ** (4 - n_dims) * applied.T @ applied
    )


@pytest.mark.unit
@pytest.mark.parametrize("log_rate_smoothness_length", [3.0, 15.0])
@pytest.mark.parametrize(
    "grid", ["wall_arena", "two_widths", "two_rooms", "single_row"]
)
def test_eigenmode_smoothness_penalty_is_the_dense_prior_on_the_modes(
    u_arena, grid, log_rate_smoothness_length
):
    """On the eigenmodes the Whittle-Matern prior's quadratic form is diagonal.

    The finite-volume form of the prior on the interior-bin graph, evaluated
    through the modes (their values at the bin centers), equals the diagonal
    penalty to float64 rounding: the Laplacian maps the span of the retained
    eigenvectors to itself, so truncating the basis loses nothing. The wall
    arena keeps 30 of its interior bins' modes (a truncated eigensolve); the
    two-width grid has unequal bin areas, the two-room grid two null modes,
    and the one-row grid a single varying dimension.
    """
    environment = {
        "wall_arena": lambda: u_arena["environment"],
        "two_widths": _two_width_grid,
        "two_rooms": _two_room_grid,
        "single_row": _single_row_grid,
    }[grid]()
    basis = sorted_spikes_glm.make_eigenmode_basis(environment, 30)
    diagonal = rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty(
        basis, log_rate_smoothness_length
    )
    dense = _finite_volume_prior(
        environment, basis.modes[:, 1:], log_rate_smoothness_length
    )

    assert diagonal.shape == (basis.modes.shape[1],)
    assert diagonal[0] == 0.0
    np.testing.assert_allclose(
        dense, np.diag(diagonal[1:]), rtol=0, atol=1e-10 * float(np.max(diagonal))
    )


@pytest.mark.unit
def test_eigenmode_smoothness_penalty_leaves_the_intercept_free(u_arena):
    """The intercept is unpenalized; every mode is penalized, rougher modes
    (larger eigenvalues) more."""
    basis = sorted_spikes_glm.make_eigenmode_basis(u_arena["environment"], 30)
    diagonal = rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty(basis, 10.0)
    assert diagonal[0] == 0.0
    assert np.all(diagonal[1:] > 0.0)
    assert np.all(np.diff(diagonal[1:]) >= 0.0)


@pytest.mark.unit
def test_eigenmode_smoothness_penalty_rejects_a_bad_length(u_arena):
    basis = sorted_spikes_glm.make_eigenmode_basis(u_arena["environment"], 10)
    with pytest.raises(ValidationError, match="log_rate_smoothness_length"):
        rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty(basis, -1.0)


def test_smoothness_prior_reaches_eigenmode_fit_and_prepared_basis(u_arena):
    """fit_rate_maps and the cached basis both fit eigenmode maps under the
    diagonal smoothness prior, identically, and it changes the fit."""
    environment = u_arena["environment"]
    _, coef_ridge, _ = _fit(u_arena, "eigenmodes")
    basis, coef_ref, rates_ref = _fit(
        u_arena, "eigenmodes", log_rate_smoothness_length=10.0
    )
    prepared = sorted_spikes_glm.prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        _interior_centers(environment),
        u_arena["position"],
        np.full(len(u_arena["position"]), DT),
        emission_knot_spacing=KNOT_SPACING,
        rate_map_basis="eigenmodes",
        log_rate_smoothness_length=10.0,
    )
    expected = np.diag(
        rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty(basis, 10.0)
    )
    expected[1:, 1:] += sorted_spikes_glm.log_rate_prior_l2_penalty(
        np.asarray(prepared.emission_predict_matrix)
    ) * np.eye(len(expected) - 1)
    np.testing.assert_array_equal(prepared.penalty_matrix, expected)
    cell_counts = np.bincount(
        prepared.sample_cells,
        weights=u_arena["counts"][0],
        minlength=prepared.n_position_cells,
    )[np.newaxis]
    coef, rates = sorted_spikes_glm.fit_prepared_rate_maps(prepared, cell_counts)
    np.testing.assert_array_equal(np.asarray(coef), np.asarray(coef_ref))
    np.testing.assert_array_equal(np.asarray(rates), np.asarray(rates_ref))
    assert np.max(np.abs(np.asarray(coef_ref) - np.asarray(coef_ridge))) > 1e-3


@pytest.mark.integration
def test_mark_glm_smoothness_prior_on_default_eigenmodes(u_arena):
    """The mark GLM's default 2-D basis takes the smoothness prior."""
    time, spike_times, marks = _clusterless_recording(u_arena)

    def fit(**kwargs):
        return fit_clusterless_mark_glm_encoding_model(
            time,
            u_arena["position"],
            spike_times,
            marks,
            u_arena["environment"],
            n_mark_components=2,
            emission_knot_spacing=KNOT_SPACING,
            disable_progress_bar=True,
            **kwargs,
        )

    ridge = fit()
    smooth = fit(log_rate_smoothness_length=10.0)
    assert isinstance(smooth["emission_design_info"], EigenmodeBasis)
    assert np.all(np.isfinite(smooth["log_rate_maps"][0]))
    ridge_coef = np.asarray(ridge["rate_coefficients"][0])
    smooth_coef = np.asarray(smooth["rate_coefficients"][0])
    assert np.max(np.abs(smooth_coef - ridge_coef)) > 1e-2
