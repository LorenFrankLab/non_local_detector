"""Tests for the Whittle-Matern smoothness prior on GLM log-rate maps.

The spline-basis penalty integrates the prior's quadratic form over the
environment's interior with the spline's exact derivatives, so it should match
closed forms and brute-force quadrature, give the prior's variance in the bulk,
not depend on the place-bin size, and penalize every coefficient direction even
when the knots are finer than the bins.
"""

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
from patsy import build_design_matrices
from scipy.special import gamma, kv

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import rate_map_prior
from non_local_detector.likelihoods.sorted_spikes_glm import (
    TensorSplineBasis,
    fit_sorted_spikes_glm_encoding_model,
    make_spline_predict_matrix,
    make_track_graph_basis,
)

SIGMA = 2.0


def _constant(n_dims, sigma=SIGMA):
    """The Whittle-Matern (alpha = 2) constant, restated for the tests."""
    return gamma(2.0 - n_dims / 2.0) / (
        2.0 * (4.0 * np.pi) ** (n_dims / 2.0) * sigma**2
    )


def _grid(extent, bin_size, n_dims=1):
    edges = [np.arange(0.0, extent + 1e-9, bin_size)] * n_dims
    return Environment().fit_place_grid_from_edges(
        edges, compute_all_pairs_distances=False
    )


def _spline_basis(environment, knot_spacing):
    """The tensor spline ``fit_rate_maps`` builds: bin centers plus extent."""
    centers = environment.place_bin_centers_[environment.is_track_interior_flat_]
    edges = environment.place_bin_edges_
    varying = np.ptp(centers, axis=0) > 0
    bounds = np.tile(centers[0], (2, 1))
    bounds[:, varying] = np.vstack((edges.min(axis=0), edges.max(axis=0)))[:, varying]
    return TensorSplineBasis(np.vstack([centers, bounds]), edges, knot_spacing)


def _design(basis, position):
    """The tensor spline's design in float64 (the fit's predict matrix is float32)."""
    data = {f"x{i}": position[:, i] for i in range(position.shape[1])}
    design = np.asarray(
        build_design_matrices([basis.design_info], data)[0], dtype=np.float64
    )
    return design if basis.columns is None else design[:, basis.columns]


def _penalty_of(function, basis, environment, points, length):
    """Penalty of ``function``'s least-squares fit in the basis at ``points``."""
    coefficients = np.linalg.lstsq(
        _design(basis, points), function(points), rcond=None
    )[0]
    penalty = rate_map_prior.log_rate_prior_smoothness_penalty(
        environment, basis, length, SIGMA
    )
    return float(coefficients @ penalty @ coefficients)


@pytest.mark.unit
@pytest.mark.parametrize("n_dims", [1, 2])
def test_linear_function_penalty_matches_closed_form(n_dims):
    """For f = x / L on [0, L]^d the spline part is f - 1/2 (the columns are
    centered on symmetric positions), so the penalty is
    c_d (l^-d int (f - 1/2)^2 + 2 l^(2-d) int |grad f|^2), with no Laplacian
    term: L^d / 12 and L^(d-2) for the two integrals."""
    extent, length = (100.0, 20.0) if n_dims == 1 else (60.0, 20.0)
    environment = _grid(extent, 5.0, n_dims)
    basis = _spline_basis(environment, 7.07)
    points = np.random.default_rng(0).uniform(0.0, extent, (400, n_dims))
    coefficients = np.linalg.lstsq(
        _design(basis, points), points[:, 0] / extent, rcond=None
    )[0]
    penalty = rate_map_prior.log_rate_prior_smoothness_penalty(
        environment, basis, length, SIGMA
    )
    measured = coefficients @ penalty @ coefficients
    expected = _constant(n_dims) * (
        length ** (-n_dims) * extent**n_dims / 12.0
        + 2.0 * length ** (2 - n_dims) * extent ** (n_dims - 2)
    )
    np.testing.assert_allclose(measured, expected, rtol=1e-8)


@pytest.mark.unit
def test_penalty_matches_brute_force_quadrature_1d():
    """Against finite-difference derivatives and the trapezoid rule on a
    0.0005 cm grid (accurate to about 1e-7 here), the 1-D tensor-spline
    penalty agrees to 1e-6 of its largest entry."""
    environment = _grid(100.0, 5.0)
    basis = _spline_basis(environment, 7.07)
    length = 20.0
    penalty = rate_map_prior.log_rate_prior_smoothness_penalty(
        environment, basis, length, SIGMA
    )
    x = np.linspace(0.0, 100.0, 200_001)[:, np.newaxis]
    step = x[1, 0] - x[0, 0]
    values = _design(basis, x)[:, 1:]
    first = np.gradient(values, step, axis=0, edge_order=2)
    second = np.gradient(first, step, axis=0, edge_order=2)
    weights = np.full(len(x), step)
    weights[[0, -1]] = step / 2.0
    brute = _constant(1) * (
        length**-1 * (values * weights[:, None]).T @ values
        + 2.0 * length * (first * weights[:, None]).T @ first
        + length**3 * (second * weights[:, None]).T @ second
    )
    np.testing.assert_allclose(
        penalty[1:, 1:], brute, rtol=0, atol=1e-6 * np.max(np.abs(brute))
    )
    np.testing.assert_array_equal(penalty[0], 0.0)
    np.testing.assert_array_equal(penalty[:, 0], 0.0)


def _corner_track(bin_size):
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(40.0, 0.0))
    graph.add_node(2, pos=(40.0, 30.0))
    graph.add_node(3, pos=(70.0, 30.0))
    graph.add_node(4, pos=(40.0, 60.0))
    graph.add_edge(0, 1, distance=40.0, edge_id=0)
    graph.add_edge(1, 2, distance=30.0, edge_id=1)
    graph.add_edge(2, 3, distance=30.0, edge_id=2)
    graph.add_edge(2, 4, distance=30.0, edge_id=3)
    return Environment(
        place_bin_size=bin_size,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2), (2, 3), (2, 4)],
        edge_spacing=[0.0, 5.0, 5.0],
    ).fit_place_grid()


@pytest.mark.unit
def test_track_graph_penalty_sums_each_edge_brute_force():
    """On a track graph the penalty integrates along every edge (a junction
    shares the value, not the derivatives, of the branches meeting there)."""
    environment = _corner_track(1.0)
    basis = make_track_graph_basis(environment, knot_spacing=6.0)
    length = 15.0
    penalty = rate_map_prior.log_rate_prior_smoothness_penalty(
        environment, basis, length, SIGMA
    )
    brute = np.zeros_like(penalty[1:, 1:])
    for edge, (start, edge_length) in enumerate(
        zip(basis.edge_starts, basis.edge_lengths, strict=True)
    ):
        offset = np.linspace(0.0, edge_length, 60_001)
        step = offset[1] - offset[0]
        values = basis.design_matrix(start + offset, edge=np.full(offset.size, edge))
        values = values[:, 1:]
        first = np.gradient(values, step, axis=0, edge_order=2)
        second = np.gradient(first, step, axis=0, edge_order=2)
        weights = np.full(offset.size, step)
        weights[[0, -1]] = step / 2.0
        brute += _constant(1) * (
            length**-1 * (values * weights[:, None]).T @ values
            + 2.0 * length * (first * weights[:, None]).T @ first
            + length**3 * (second * weights[:, None]).T @ second
        )
    np.testing.assert_allclose(
        penalty[1:, 1:], brute, rtol=0, atol=1e-5 * np.max(np.abs(brute))
    )


_FUNCTIONS_1D = {
    "slope at both ends": lambda x: x[:, 0] / 100.0,
    "flat at both ends": lambda x: np.cos(np.pi * x[:, 0] / 100.0),
    "bump at a wall": lambda x: np.exp(-((x[:, 0] - 2.0) ** 2) / 50.0),
}


@pytest.mark.unit
@pytest.mark.parametrize("name", list(_FUNCTIONS_1D))
def test_penalty_does_not_depend_on_bin_size_1d(name):
    """The penalty of a fixed function changes by less than 1e-3 between
    5 cm and 0.25 cm bins, including functions with slope at the walls
    (only the columns' centering on the bin centers moves it)."""
    function = _FUNCTIONS_1D[name]
    points = np.linspace(0.0, 100.0, 2001)[:, np.newaxis]
    penalties = []
    for bin_size in [5.0, 2.0, 1.0, 0.5, 0.25]:
        environment = _grid(100.0, bin_size)
        basis = _spline_basis(environment, 7.07)
        penalties.append(_penalty_of(function, basis, environment, points, 20.0))
    np.testing.assert_allclose(penalties, penalties[0], rtol=1e-3)


@pytest.mark.unit
@pytest.mark.parametrize(
    "function",
    [
        lambda x: x[:, 0] / 60.0,
        lambda x: np.exp(-((x[:, 0] - 2.0) ** 2 + (x[:, 1] - 30.0) ** 2) / 50.0),
    ],
    ids=["slope at the walls", "bump at a wall"],
)
def test_penalty_does_not_depend_on_bin_size_2d(function):
    grid = np.linspace(0.0, 60.0, 61)
    points = np.column_stack([axis.ravel() for axis in np.meshgrid(grid, grid)])
    penalties = []
    for bin_size in [5.0, 1.0, 0.25]:
        environment = _grid(60.0, bin_size, n_dims=2)
        basis = _spline_basis(environment, 7.07)
        penalties.append(_penalty_of(function, basis, environment, points, 20.0))
    np.testing.assert_allclose(penalties, penalties[0], rtol=1e-3)


@pytest.mark.unit
def test_track_graph_penalty_does_not_depend_on_bin_size():
    penalties = [
        rate_map_prior.log_rate_prior_smoothness_penalty(
            environment, make_track_graph_basis(environment, knot_spacing=6.0), 15.0
        )
        for environment in (_corner_track(2.0), _corner_track(0.25))
    ]
    np.testing.assert_allclose(penalties[1], penalties[0], rtol=1e-12, atol=0)


def _matern_correlation(distance, nu, length):
    scaled = distance / length
    return 2.0 ** (1.0 - nu) / gamma(nu) * scaled**nu * kv(nu, scaled)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("n_dims", "extent", "knot_spacing", "length", "x", "y", "rtol"),
    [
        (1, 400.0, 2.5, 10.0, [170.0], [230.0], 0.01),
        (2, 100.0, 4.0, 8.0, [26.0, 50.0], [74.0, 50.0], 0.03),
    ],
    ids=["1-D", "2-D"],
)
def test_prior_variance_in_the_bulk(n_dims, extent, knot_spacing, length, x, y, rtol):
    """Away from the walls the prior is the Whittle-Matern field with marginal
    SD ``log_rate_prior_std``: the variance of ``f(x) - f(y)`` is
    ``2 sigma^2 (1 - rho(|x - y|))`` with ``rho`` the Matern correlation of
    smoothness ``nu = 2 - d/2`` and range parameter ``l``. An increment, not
    ``f(x)`` itself: the centered spline part has no prior on its mean, which
    the intercept carries. Points 6 l apart, at least 3 l from every wall;
    knots at l/4 (1-D) and l/2 (2-D)."""
    environment = _grid(extent, 4.0 if n_dims == 1 else 2.0, n_dims)
    basis = _spline_basis(environment, knot_spacing)
    penalty = rate_map_prior.log_rate_prior_smoothness_penalty(
        environment, basis, length, SIGMA
    )
    covariance = np.linalg.inv(2.0 * penalty[1:, 1:])
    difference = (_design(basis, np.array([x])) - _design(basis, np.array([y])))[0, 1:]
    distance = float(np.linalg.norm(np.subtract(x, y)))
    expected = (
        2.0
        * SIGMA**2
        * (1.0 - _matern_correlation(distance, 2.0 - n_dims / 2.0, length))
    )
    np.testing.assert_allclose(
        difference @ covariance @ difference, expected, rtol=rtol
    )


def _fine_knot_recording():
    """30 s of 25 cm/s sweeps over a 100 cm track and one 8 cm wide field."""
    rng = np.random.default_rng(1)
    time = np.arange(0.0, 30.0, 0.002)
    position = 50.0 - 50.0 * np.cos(2.0 * np.pi * time / 4.0)

    def rate(x):
        return 1.0 + 15.0 * np.exp(-0.5 * ((x - 50.0) / 8.0) ** 2)

    spike_times = [time[rng.random(time.size) < rate(position) * 0.002]]
    return time, position[:, np.newaxis], spike_times, rate


@pytest.mark.integration
def test_knots_finer_than_bins_stay_bounded():
    """With 1.5 cm knots and 5 cm bins (67 coefficients, 20 bins) the prior
    still reaches the spline between bin centers: coefficients stay as small
    as the ridge's, and the log-rate between centers stays finite and near the
    true field."""
    time, position, spike_times, rate = _fine_knot_recording()
    environment = Environment(
        place_bin_size=5.0, position_range=((0.0, 100.0),)
    ).fit_place_grid(position, infer_track_interior=False)
    x = np.linspace(0.5, 99.5, 991)[:, np.newaxis]

    def fit(**kwargs):
        encoding = fit_sorted_spikes_glm_encoding_model(
            time,
            position,
            spike_times,
            environment,
            emission_knot_spacing=1.5,
            disable_progress_bar=True,
            **kwargs,
        )
        coefficients = np.asarray(encoding["coefficients"], dtype=np.float64)
        design = np.asarray(
            make_spline_predict_matrix(encoding["emission_design_info"], x),
            dtype=np.float64,
        )
        return coefficients, design @ coefficients[0]

    ridge_coefficients, _ = fit()
    true_log_rate = np.log(rate(x[:, 0]))
    for length in (20.0, 80.0):
        coefficients, log_rate = fit(log_rate_smoothness_length=length)
        assert coefficients.shape[1] == 67
        assert np.max(np.abs(coefficients[0, 1:])) < 1.5 * np.max(
            np.abs(ridge_coefficients[0, 1:])
        )
        assert np.all(np.isfinite(log_rate))
        error = np.abs(log_rate - true_log_rate)
        assert np.median(error) < 0.5
        assert np.max(error) < 2.0


@pytest.mark.integration
def test_field_at_a_track_end_does_not_depend_on_bin_size():
    """A field peaked just past a track end fits the same rates with 4 cm and
    0.25 cm bins under the prior."""
    rng = np.random.default_rng(0)
    time = np.arange(0.0, 60.0, 0.002)
    position = (50.0 - 50.0 * np.cos(2.0 * np.pi * time / 4.0))[:, np.newaxis]
    rate = 0.5 + 20.0 * np.exp(-0.5 * ((position[:, 0] + 3.0) / 5.0) ** 2)
    spike_times = [time[rng.random(time.size) < rate * 0.002]]
    rates = []
    for bin_size in (4.0, 0.25):
        environment = Environment(
            place_bin_size=bin_size, position_range=((0.0, 100.0),)
        ).fit_place_grid(position, infer_track_interior=False)
        encoding = fit_sorted_spikes_glm_encoding_model(
            time,
            position,
            spike_times,
            environment,
            emission_knot_spacing=7.07,
            log_rate_smoothness_length=20.0,
            disable_progress_bar=True,
        )
        design = np.asarray(
            make_spline_predict_matrix(
                encoding["emission_design_info"], np.array([[0.5], [5.0]])
            ),
            dtype=np.float64,
        )
        rates.append(
            np.exp(design @ np.asarray(encoding["coefficients"], np.float64)[0])
        )
    np.testing.assert_allclose(rates[1], rates[0], rtol=1e-3)


@pytest.mark.unit
def test_penalty_is_unit_invariant():
    """Rescaling positions and the length scale together leaves the penalty
    unchanged (cm against m)."""
    centimeters = _grid(60.0, 5.0, n_dims=2)
    meters = Environment().fit_place_grid_from_edges(
        [np.arange(0.0, 0.6 + 1e-9, 0.05)] * 2, compute_all_pairs_distances=False
    )
    penalty_cm = rate_map_prior.log_rate_prior_smoothness_penalty(
        centimeters, _spline_basis(centimeters, 7.07), 20.0, SIGMA
    )
    penalty_m = rate_map_prior.log_rate_prior_smoothness_penalty(
        meters, _spline_basis(meters, 0.0707), 0.2, SIGMA
    )
    np.testing.assert_allclose(
        penalty_m, penalty_cm, rtol=0, atol=1e-9 * np.max(np.abs(penalty_cm))
    )


@pytest.mark.unit
def test_penalty_ignores_bins_outside_the_interior():
    """The integral covers only interior bins: removing half of the arena
    from the interior removes its part of the penalty."""
    edges = [np.arange(0.0, 40.0 + 1e-9, 2.0)] * 2
    is_interior = np.ones((20, 20), dtype=bool)
    full = Environment().fit_place_grid_from_edges(
        edges, is_interior, compute_all_pairs_distances=False
    )
    is_interior[:, 10:] = False
    half = Environment().fit_place_grid_from_edges(
        edges, is_interior, compute_all_pairs_distances=False
    )
    basis = _spline_basis(full, 7.07)
    p_full = rate_map_prior.log_rate_prior_smoothness_penalty(full, basis, 10.0)
    p_half = rate_map_prior.log_rate_prior_smoothness_penalty(half, basis, 10.0)
    # The half-region penalty is at most the full-region one (a smaller
    # integration region) and strictly smaller in some direction.
    gap = np.linalg.eigvalsh(p_full[1:, 1:] - p_half[1:, 1:])
    assert gap.min() > -1e-9 * np.max(np.abs(p_full))
    assert gap.max() > 0.1 * np.max(np.abs(p_full))


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [5, 5.0, np.float32(5.0), np.int64(5), np.array(5.0), jnp.asarray(5.0)],
    ids=["int", "float", "np.float32", "np.int64", "0-d ndarray", "0-d jax"],
)
def test_smoothness_length_accepts_real_scalars(value):
    assert rate_map_prior.validate_smoothness_length(value) == 5.0


@pytest.mark.unit
@pytest.mark.parametrize(
    "value",
    [True, np.array(True), "5", np.array([5.0]), 0.0, -1.0, np.inf, np.nan],
    ids=["bool", "0-d bool", "str", "1-d array", "zero", "negative", "inf", "nan"],
)
def test_smoothness_length_rejects_everything_else(value):
    with pytest.raises(ValidationError, match="log_rate_smoothness_length"):
        rate_map_prior.validate_smoothness_length(value)
