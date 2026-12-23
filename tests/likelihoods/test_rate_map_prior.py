"""Tests for the Whittle-Matern smoothness prior on GLM log-rate maps.

The spline-basis penalty integrates the prior's quadratic form over the
environment's interior with the spline's exact derivatives, so it should match
closed forms and brute-force quadrature, give the prior's variance in the bulk,
not depend on the place-bin size, and penalize every coefficient direction even
when the knots are finer than the bins.
"""

import dataclasses
from functools import partial

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
from patsy import build_design_matrices
from scipy.special import gamma, kv

from non_local_detector.environment import Environment
from non_local_detector.exceptions import NumericalWarning, ValidationError
from non_local_detector.likelihoods import rate_map_prior, sorted_spikes_glm
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.sorted_spikes_glm import (
    TensorSplineBasis,
    fit_sorted_spikes_glm_encoding_model,
    make_spline_predict_matrix,
    make_track_graph_basis,
)
from tests.conftest import FLOAT64_RELATIVE, FLOAT64_ROUNDING

# The penalty of a linear function matches its closed form to 1.4e-11 relative
# (6e4 eps), where the fit's conditioning (cond about 7) explains 3e-15: the
# rounding is in log_rate_prior_smoothness_penalty, whose terms scale with
# powers of the smoothness length and cancel.
CLOSED_FORM_PENALTY_RTOL = 1e-8
# The penalty in meters against centimeters, on its largest entry: 0.57 of
# FLOAT64_ROUNDING.
UNIT_PENALTY_PEAK_FRACTION = {"rtol": 0.0, "atol": 1e-9}

# A field fitted beside a silent neuron against the one fitted alone: float32
# solves in batches of two sizes, 4.8e-7 measured on the CPU, 0.48 of
# FLOAT32_RELATIVE.
BATCH_SIZE_RATE_RTOL = 1e-5

SIGMA = 2.0

# Model-level tolerances (not rounding).
# Brute-force quadrature (and finite differences on a track graph) only
# approximate the penalty integrals: bounds as fractions of the largest entry.
QUADRATURE_1D_FRACTION = 1e-6
TRACK_GRAPH_QUADRATURE_FRACTION = 1e-5
# Centering columns on bin centers moves the penalty, and the binned fit,
# slightly with the bin size (discretization, by design).
PENALTY_BIN_SIZE_RTOL = 1e-3
FIT_BIN_SIZE_RTOL = 1e-3
# A finite spline basis approximates the continuous Whittle-Matern field.
MATERN_1D_RTOL = 0.01
MATERN_2D_RTOL = 0.03
# Regularized fits with knots finer than bins: coefficients stay within this
# ratio of the ridge fit's, and the log rate recovers the simulated field.
COEFFICIENT_BOUND_RATIO = 1.5
LOG_RATE_MEDIAN_ERROR_MAX = 0.5
LOG_RATE_ERROR_MAX = 2.0
# REML recovers the simulated smoothness length and SD within this ratio.
REML_RECOVERY_RATIO = 1.25
# In unvisited bins the REML fit stays within this ratio of the ridge fit.
UNVISITED_RATE_RATIO = 1.25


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
    """The tensor spline ``prepare_rate_map_basis`` builds: bin centers plus extent."""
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
    np.testing.assert_allclose(measured, expected, rtol=CLOSED_FORM_PENALTY_RTOL)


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
        penalty[1:, 1:],
        brute,
        rtol=0,
        atol=QUADRATURE_1D_FRACTION * np.max(np.abs(brute)),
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
        penalty[1:, 1:],
        brute,
        rtol=0,
        atol=TRACK_GRAPH_QUADRATURE_FRACTION * np.max(np.abs(brute)),
    )


_FUNCTIONS_1D = {
    "slope at both ends": lambda x: x[:, 0] / 100.0,
    "flat at both ends": lambda x: np.cos(np.pi * x[:, 0] / 100.0),
    "bump at a wall": lambda x: np.exp(-((x[:, 0] - 2.0) ** 2) / 50.0),
}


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
    np.testing.assert_allclose(penalties, penalties[0], rtol=PENALTY_BIN_SIZE_RTOL)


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
    np.testing.assert_allclose(penalties, penalties[0], rtol=PENALTY_BIN_SIZE_RTOL)


def test_track_graph_penalty_does_not_depend_on_bin_size():
    penalties = [
        rate_map_prior.log_rate_prior_smoothness_penalty(
            environment, make_track_graph_basis(environment, knot_spacing=6.0), 15.0
        )
        for environment in (_corner_track(2.0), _corner_track(0.25))
    ]
    np.testing.assert_allclose(penalties[1], penalties[0], **FLOAT64_RELATIVE)


def _matern_correlation(distance, nu, length):
    scaled = distance / length
    return 2.0 ** (1.0 - nu) / gamma(nu) * scaled**nu * kv(nu, scaled)


@pytest.mark.parametrize(
    ("n_dims", "extent", "knot_spacing", "length", "x", "y", "rtol"),
    [
        (1, 400.0, 2.5, 10.0, [170.0], [230.0], MATERN_1D_RTOL),
        (2, 100.0, 4.0, 8.0, [26.0, 50.0], [74.0, 50.0], MATERN_2D_RTOL),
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
        assert np.max(np.abs(coefficients[0, 1:])) < COEFFICIENT_BOUND_RATIO * np.max(
            np.abs(ridge_coefficients[0, 1:])
        )
        assert np.all(np.isfinite(log_rate))
        error = np.abs(log_rate - true_log_rate)
        assert np.median(error) < LOG_RATE_MEDIAN_ERROR_MAX
        assert np.max(error) < LOG_RATE_ERROR_MAX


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
    np.testing.assert_allclose(rates[1], rates[0], rtol=FIT_BIN_SIZE_RTOL)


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
    peak = np.max(np.abs(penalty_cm))
    np.testing.assert_allclose(
        penalty_m / peak, penalty_cm / peak, **UNIT_PENALTY_PEAK_FRACTION
    )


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
    assert gap.min() > -(
        FLOAT64_ROUNDING["atol"] + FLOAT64_ROUNDING["rtol"] * np.max(np.abs(p_full))
    )
    assert gap.max() > 0.1 * np.max(np.abs(p_full))


@pytest.mark.parametrize(
    "value",
    [5, 5.0, np.float32(5.0), np.int64(5), np.array(5.0), jnp.asarray(5.0)],
    ids=["int", "float", "np.float32", "np.int64", "0-d ndarray", "0-d jax"],
)
def test_smoothness_length_accepts_real_scalars(value):
    assert rate_map_prior.validate_smoothness_length(value) == 5.0


@pytest.mark.parametrize(
    "value",
    [True, np.array(True), "5", np.array([5.0]), 0.0, -1.0, np.inf, np.nan],
    ids=["bool", "0-d bool", "str", "1-d array", "zero", "negative", "inf", "nan"],
)
def test_smoothness_length_rejects_everything_else(value):
    with pytest.raises(ValidationError, match="log_rate_smoothness_length"):
        rate_map_prior.validate_smoothness_length(value)


# --- Selecting the prior by restricted maximum likelihood ---------------------


def _prepared_cells(environment, position, counts, dt, knot_spacing, **kwargs):
    """The cached basis and the counts summed into its position cells."""
    centers = environment.place_bin_centers_[environment.is_track_interior_flat_]
    prepared = sorted_spikes_glm.prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        jnp.asarray(centers),
        position,
        np.full(len(position), dt),
        emission_knot_spacing=knot_spacing,
        **kwargs,
    )
    cell_counts = np.stack(
        [
            np.bincount(
                prepared.sample_cells, weights=row, minlength=prepared.n_position_cells
            )
            for row in counts
        ]
    )
    return prepared, cell_counts


def _matern_fields(grid, n_fields, length, sigma, rng):
    """Draws of a Matern field of smoothness 2 - d/2 at ``grid``."""
    n_dims = grid.shape[1]
    distance = np.linalg.norm(grid[:, None] - grid[None], axis=-1)
    covariance = sigma**2 * _matern_correlation(
        np.maximum(distance, 1e-12), 2.0 - n_dims / 2.0, length
    )
    covariance[distance == 0] = sigma**2
    factor = np.linalg.cholesky(covariance + 1e-8 * np.eye(len(grid)))
    return factor @ rng.standard_normal((len(grid), n_fields))


def test_reml_recovers_the_smoothness_of_matern_fields():
    """Ten cells whose log-rates are independent draws of a 1-D Matern field
    (l = 10 cm, sigma = 1) over a 200 cm track, sampled for 600 s: with the
    ridge made negligible (``log_rate_prior_std = 32``), REML picks both
    Whittle-Matern parameters within 25%. (At the default ridge the fields'
    amplitude is shared with the ridge, and REML picks a longer length and
    larger SD for the Whittle-Matern term.)"""
    rng = np.random.default_rng(0)
    dt = 0.02
    n_samples = 30_000
    sweep = 100.0 - 100.0 * np.cos(2.0 * np.pi * np.arange(n_samples) * dt / 8.0)
    position = np.clip(sweep + rng.normal(0.0, 0.5, n_samples), 0.0, 200.0)[:, None]
    environment = _grid(200.0, 2.0)
    grid = environment.place_bin_centers_[environment.is_track_interior_flat_]
    fields = _matern_fields(grid, 10, 10.0, 1.0, rng)  # (n_bins, n_cells)
    nearest = np.argmin(np.abs(position - grid[:, 0]), axis=1)
    counts = rng.poisson(3.0 * np.exp(fields[nearest].T) * dt).astype(float)
    prepared, cell_counts = _prepared_cells(environment, position, counts, dt, 2.5)

    selection = rate_map_prior.select_log_rate_prior(
        prepared, environment, cell_counts, log_rate_prior_std=32.0
    )
    assert abs(np.log(selection.log_rate_smoothness_length / 10.0)) < np.log(
        REML_RECOVERY_RATIO
    )
    assert abs(np.log(selection.log_rate_smoothness_std / 1.0)) < np.log(
        REML_RECOVERY_RATIO
    )
    assert np.isfinite(selection.reml_objective)


def _box_trajectory(time):
    """A Lissajous path over a 50 cm box that leaves most bins unvisited."""
    return np.column_stack(
        [
            25.0 + 23.0 * np.sin(0.13 * time) * np.cos(0.05 * time),
            25.0 + 23.0 * np.cos(0.11 * time) * np.sin(0.06 * time),
        ]
    )


def _box_fit(environment, position, counts, prepared, cell_counts, **prior):
    """Coefficients of each cell with the ridge alone or the given prior."""
    if "log_rate_smoothness_length" not in prior:
        penalty = None
    else:
        penalty = rate_map_prior.rate_map_penalty_matrix(
            prepared.emission_design_info,
            environment,
            np.asarray(prepared.emission_predict_matrix),
            prior["log_rate_smoothness_length"],
            prior.get("log_rate_prior_std", sorted_spikes_glm.GLM_LOG_RATE_PRIOR_STD),
            prior.get("log_rate_smoothness_std"),
        )
    return np.asarray(
        sorted_spikes_glm.fit_poisson_regressions(
            prepared.emission_design_matrix,
            cell_counts,
            prepared.cell_exposure,
            l2_penalty=prepared.l2_penalty,
            penalty_matrix=penalty,
            rate_floor=RATE_EPS_HZ,
        ),
        dtype=np.float64,
    )


def _unvisited_peak(fit, length=None, smoothness_std=None):
    """Highest fitted rate in the unvisited bins: the ridge alone without a
    length, else the default ridge plus the smoothness prior."""
    environment, position, counts, prepared, cell_counts, unvisited = fit
    prior = (
        {}
        if length is None
        else {
            "log_rate_smoothness_length": length,
            "log_rate_smoothness_std": smoothness_std,
        }
    )
    coefficients = _box_fit(
        environment, position, counts, prepared, cell_counts, **prior
    )
    predict = np.asarray(prepared.emission_predict_matrix, dtype=np.float64)
    return float(np.exp(predict @ coefficients[0])[unvisited].max())


@pytest.mark.parametrize("rate_map_basis", ["spline", "eigenmodes"])
def test_unvisited_bins_stay_near_the_ridge_fit(rate_map_basis):
    """One 9 cm, 10 Hz field in a 50 cm box sampled for 60 s along a path that
    misses the field's center, over ten spike draws. With the ridge in the
    prior, the REML fit's peak in the unvisited bins stays within 1.5 times
    the true rate there in every draw, and on the median within 1.25 times
    the ridge fit's (or the truth's, if higher): unvisited bins return toward
    the baseline instead of carrying the field further."""
    time = np.arange(3000) * 0.02
    position = _box_trajectory(time)
    environment = Environment(place_bin_size=5.0).fit_place_grid(
        position, infer_track_interior=False
    )
    occupancy = np.histogramdd(position, bins=environment.edges_)[0].ravel()[
        environment.is_track_interior_flat_
    ]
    unvisited = occupancy == 0
    grid = environment.place_bin_centers_[environment.is_track_interior_flat_]

    def rate(points):
        return 10.0 * np.exp(-np.sum((points - 25.0) ** 2, axis=1) / (2 * 9.0**2)) + 0.3

    true_peak = float(rate(grid[unvisited]).max())
    peaks = []
    for seed in range(10):
        counts = np.random.default_rng(seed).poisson(rate(position) * 0.02)
        counts = counts[np.newaxis].astype(float)
        prepared, cell_counts = _prepared_cells(
            environment, position, counts, 0.02, 7.07, rate_map_basis=rate_map_basis
        )
        fit = (environment, position, counts, prepared, cell_counts, unvisited)
        selection = rate_map_prior.select_log_rate_prior(
            prepared, environment, cell_counts
        )
        peaks.append(
            [
                _unvisited_peak(
                    fit,
                    selection.log_rate_smoothness_length,
                    selection.log_rate_smoothness_std,
                ),
                _unvisited_peak(fit),
            ]
        )
    reml, ridge = np.asarray(peaks).T
    assert np.all(reml < 1.5 * true_peak)
    assert np.median(reml) < UNVISITED_RATE_RATIO * max(
        float(np.median(ridge)), true_peak
    )


def test_reml_predicts_held_out_spikes_better_than_fixed_choices():
    """Ten cells with 9 cm fields in the sparsely sampled 50 cm box: the REML
    choice predicts a second 60 s of the path at least as well as the ridge and
    a fixed 20 cm, sigma = 2 prior."""
    rng = np.random.default_rng(5)
    time = np.arange(3000) * 0.02
    position = _box_trajectory(time)
    environment = Environment(place_bin_size=5.0).fit_place_grid(
        position, infer_track_interior=False
    )
    centers = rng.uniform(8.0, 42.0, (10, 2))

    def rate(points):
        distance2 = np.sum((points[:, None] - centers[None]) ** 2, axis=-1)
        return 10.0 * np.exp(-distance2 / (2 * 9.0**2)) + 0.3

    counts = rng.poisson(rate(position) * 0.02).T.astype(float)
    held_out_position = _box_trajectory(time + 7.3)
    held_out_counts = rng.poisson(rate(held_out_position) * 0.02).T
    prepared, cell_counts = _prepared_cells(environment, position, counts, 0.02, 7.07)
    held_out_design = np.asarray(
        make_spline_predict_matrix(prepared.emission_design_info, held_out_position),
        dtype=np.float64,
    )

    def held_out_log_likelihood(**prior):
        coefficients = _box_fit(
            environment, position, counts, prepared, cell_counts, **prior
        )
        rates = np.exp(coefficients @ held_out_design.T)
        return float(np.sum(held_out_counts * np.log(rates) - 0.02 * rates))

    selection = rate_map_prior.select_log_rate_prior(prepared, environment, cell_counts)
    reml = held_out_log_likelihood(
        log_rate_smoothness_length=selection.log_rate_smoothness_length,
        log_rate_smoothness_std=selection.log_rate_smoothness_std,
    )
    assert reml >= held_out_log_likelihood()
    assert reml >= held_out_log_likelihood(
        log_rate_smoothness_length=20.0, log_rate_prior_std=2.0
    )


@pytest.fixture
def recorded_selections(monkeypatch):
    """The selections ``select_log_rate_prior`` returns during the test, in order."""
    selections = []
    select = rate_map_prior.select_log_rate_prior

    def recorded(*args, **kwargs):
        selections.append(select(*args, **kwargs))
        return selections[-1]

    monkeypatch.setattr(rate_map_prior, "select_log_rate_prior", recorded)
    return selections


@pytest.mark.parametrize("model", ["sorted_spikes_glm", "clusterless_mark_glm"])
def test_reml_fit_is_the_fit_at_the_selected_values(model, recorded_selections):
    """``log_rate_smoothness_length="reml"`` fits exactly what passing the
    selected length and SD does."""
    from non_local_detector.likelihoods.clusterless_mark_glm import (
        fit_clusterless_mark_glm_encoding_model,
    )

    time, position, spike_times, _ = _fine_knot_recording()
    environment = Environment(
        place_bin_size=2.5, position_range=((0.0, 100.0),)
    ).fit_place_grid(position, infer_track_interior=False)

    def fit(**prior):
        if model == "sorted_spikes_glm":
            encoding = fit_sorted_spikes_glm_encoding_model(
                time,
                position,
                spike_times,
                environment,
                emission_knot_spacing=5.0,
                disable_progress_bar=True,
                **prior,
            )
            return [np.asarray(encoding["coefficients"])]
        marks = [np.random.default_rng(2).normal(60.0, 5.0, (len(spike_times[0]), 4))]
        encoding = fit_clusterless_mark_glm_encoding_model(
            time,
            position,
            spike_times,
            marks,
            environment,
            n_mark_components=2,
            emission_knot_spacing=5.0,
            disable_progress_bar=True,
            **prior,
        )
        return [np.asarray(c) for c in encoding["rate_coefficients"] if c is not None]

    reml = fit(log_rate_smoothness_length="reml")
    (selection,) = recorded_selections
    explicit = fit(
        log_rate_smoothness_length=selection.log_rate_smoothness_length,
        log_rate_smoothness_std=selection.log_rate_smoothness_std,
    )
    for a, b in zip(reml, explicit, strict=True):
        np.testing.assert_array_equal(a, b)


def test_reml_ignores_a_map_at_the_rate_floor():
    """A map with no more events than the floor rate expects has no curvature
    and says nothing about the prior: the selection is the one without it."""
    time, position, spike_times, _ = _fine_knot_recording()
    environment = _grid(100.0, 2.5)
    dt = float(np.median(np.diff(time)))
    counts = np.histogram(spike_times[0], np.append(time, time[-1] + dt))[0]
    prepared, cell_counts = _prepared_cells(
        environment, position, counts[np.newaxis].astype(float), dt, 5.0
    )
    fractions = np.array([[0.0], [0.1], [0.99]])
    mass = fractions * RATE_EPS_HZ * np.sum(prepared.cell_exposure)
    empty = mass * cell_counts / cell_counts.sum()
    without = rate_map_prior.select_log_rate_prior(prepared, environment, cell_counts)
    beside = rate_map_prior.select_log_rate_prior(
        prepared, environment, np.concatenate([cell_counts, empty])
    )
    assert beside == without


def _three_cells():
    """Three position cells visited for 2 ms each."""
    position = np.array([[10.0], [50.0], [90.0]])
    environment = _grid(100.0, 20.0)
    prepared, _ = _prepared_cells(environment, position, np.zeros((1, 3)), 0.002, 50.0)
    assert prepared.n_position_cells == 3
    return prepared, environment


def test_reml_ignores_a_map_the_fit_rounds_to_the_rate_floor():
    """The fit's precision decides whether a map is at the floor: its float32 rate
    is the floor here, though the map's events can add up to more than the floor
    rate expects."""
    prepared, environment = _three_cells()
    fractions = np.array([[1.0], [1.0 + 1e-9], [1.0 - 1e-9]])
    at_floor = fractions * RATE_EPS_HZ * np.asarray(prepared.cell_exposure)
    fitted = np.array([[0.0, 2.0, 1.0]])
    select = partial(rate_map_prior.select_log_rate_prior, prepared, environment)
    assert select(at_floor) is None
    assert select(np.concatenate([fitted, at_floor])) == select(fitted)


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_reml_refuses_non_finite_input(invalid):
    """A map with an invalid count is an error, not a map without events."""
    prepared, environment = _three_cells()
    counts = np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 0.0]])
    bad = np.array([0.0, 0.0, invalid])
    bad_exposure = dataclasses.replace(
        prepared, cell_exposure=prepared.cell_exposure + bad
    )
    with pytest.raises(ValidationError, match="cell_event_counts"):
        rate_map_prior.select_log_rate_prior(prepared, environment, counts + bad)
    with pytest.raises(ValidationError, match="cell_exposure"):
        rate_map_prior.select_log_rate_prior(bad_exposure, environment, counts)


def test_reml_fit_with_a_silent_neuron():
    """A silent neuron does not stop a ``"reml"`` fit. With nothing but silent
    neurons there is no prior to select, and the fit is the default prior's."""
    time, position, spike_times, _ = _fine_knot_recording()
    environment = _grid(100.0, 2.5)

    def place_fields(trains, smoothness):
        encoding = fit_sorted_spikes_glm_encoding_model(
            time,
            position,
            trains,
            environment,
            emission_knot_spacing=5.0,
            log_rate_smoothness_length=smoothness,
            disable_progress_bar=True,
        )
        return np.asarray(encoding["place_fields"])

    silent = np.zeros(0)
    alone = place_fields(spike_times, "reml")
    beside = place_fields([spike_times[0], silent], "reml")
    np.testing.assert_allclose(beside[0], alone[0], rtol=BATCH_SIZE_RATE_RTOL)
    np.testing.assert_array_equal(beside[1], np.float32(RATE_EPS_HZ))
    np.testing.assert_array_equal(
        place_fields([silent], "reml"), place_fields([silent], None)
    )


def test_reml_search_that_does_not_converge_warns(monkeypatch, recorded_selections):
    """A smoothness search stopped by its iteration cap warns once that it did
    not converge, naming the point it reached, and the fit is the fit at that
    point."""
    time, position, spike_times, _ = _fine_knot_recording()
    environment = Environment(
        place_bin_size=2.5, position_range=((0.0, 100.0),)
    ).fit_place_grid(position, infer_track_interior=False)
    monkeypatch.setattr(rate_map_prior, "_REML_MAX_ITER", 1)

    def fit(**prior):
        encoding = fit_sorted_spikes_glm_encoding_model(
            time,
            position,
            spike_times,
            environment,
            emission_knot_spacing=5.0,
            disable_progress_bar=True,
            **prior,
        )
        return np.asarray(encoding["coefficients"])

    with pytest.warns(NumericalWarning, match="did not converge") as record:
        reml = fit(log_rate_smoothness_length="reml")
    (message,) = [
        str(w.message) for w in record if "did not converge" in str(w.message)
    ]
    (selection,) = recorded_selections
    length = selection.log_rate_smoothness_length
    std = selection.log_rate_smoothness_std
    assert f"log_rate_smoothness_length={length:.4g}," in message
    assert f"log_rate_smoothness_std={std:.4g}." in message
    np.testing.assert_array_equal(
        reml, fit(log_rate_smoothness_length=length, log_rate_smoothness_std=std)
    )


@pytest.mark.filterwarnings("ignore:.*no effective encoding spikes")
@pytest.mark.parametrize("model", ["sorted_spikes_glm", "clusterless_mark_glm"])
def test_reml_fit_without_a_rate_map_selects_no_prior(model):
    """With no rate map to fit there is no prior to select, so ``"reml"``
    returns the empty model that the default prior returns."""
    from non_local_detector.likelihoods.clusterless_mark_glm import (
        fit_clusterless_mark_glm_encoding_model,
    )

    environment = _grid(100.0, 5.0)
    time = np.arange(200) * 0.02
    position = np.linspace(0.0, 100.0, 200)[:, np.newaxis]
    n_bins = int(environment.is_track_interior_flat_.sum())

    for smoothness in (None, "reml"):
        if model == "sorted_spikes_glm":
            encoding = fit_sorted_spikes_glm_encoding_model(
                time,
                position,
                [],
                environment,
                log_rate_smoothness_length=smoothness,
                disable_progress_bar=True,
            )
            assert np.shape(encoding["place_fields"]) == (0, n_bins)
        else:
            encoding = fit_clusterless_mark_glm_encoding_model(
                time,
                position,
                [np.zeros(0), np.zeros(0)],
                [np.zeros((0, 4)), np.zeros((0, 4))],
                environment,
                log_rate_smoothness_length=smoothness,
                disable_progress_bar=True,
            )
            assert encoding["rate_coefficients"] == [None, None]
            np.testing.assert_array_equal(
                encoding["summed_ground_process_intensity"], np.zeros(n_bins)
            )


def test_reml_option_is_checked():
    environment = _grid(100.0, 5.0)
    position = np.linspace(0.0, 100.0, 200)[:, np.newaxis]
    with pytest.raises(ValidationError, match="cannot both be set"):
        fit_sorted_spikes_glm_encoding_model(
            np.arange(200) * 0.02,
            position,
            [np.array([0.5, 1.0])],
            environment,
            l2_penalty=1.0,
            log_rate_smoothness_length="reml",
            disable_progress_bar=True,
        )
    with pytest.raises(ValidationError, match="log_rate_smoothness_length"):
        fit_sorted_spikes_glm_encoding_model(
            np.arange(200) * 0.02,
            position,
            [np.array([0.5, 1.0])],
            environment,
            log_rate_smoothness_length="REML",
            disable_progress_bar=True,
        )
    for length, std in [(None, 1.0), ("reml", 1.0), (10.0, 0.0), (10.0, np.nan)]:
        with pytest.raises(ValidationError, match="log_rate_smoothness_std"):
            fit_sorted_spikes_glm_encoding_model(
                np.arange(200) * 0.02,
                position,
                [np.array([0.5, 1.0])],
                environment,
                log_rate_smoothness_length=length,
                log_rate_smoothness_std=std,
                disable_progress_bar=True,
            )


@pytest.mark.parametrize("basis_kind", ["spline", "eigenmodes"])
def test_penalty_is_the_ridge_plus_the_smoothness_prior(basis_kind):
    """The fits' penalty is the ridge they use without the smoothness prior,
    on every non-intercept coefficient, plus the Whittle-Matern term at its
    own SD: dense on a spline basis, still diagonal on the eigenmodes."""
    environment = _grid(60.0, 2.0, n_dims=2)
    if basis_kind == "spline":
        basis = _spline_basis(environment, 7.07)
        predict = _design(
            basis, environment.place_bin_centers_[environment.is_track_interior_flat_]
        )
        smoothness = rate_map_prior.log_rate_prior_smoothness_penalty(
            environment, basis, 12.0, 0.7
        )
    else:
        basis = sorted_spikes_glm.make_eigenmode_basis(environment, 30)
        predict = basis.modes
        smoothness = np.diag(
            rate_map_prior.log_rate_prior_eigenmode_smoothness_penalty(basis, 12.0, 0.7)
        )
    penalty = rate_map_prior.rate_map_penalty_matrix(
        basis, environment, predict, 12.0, 2.0, 0.7
    )
    ridge = sorted_spikes_glm.log_rate_prior_l2_penalty(predict, 2.0)
    expected = smoothness.copy()
    expected[1:, 1:] += ridge * np.eye(len(expected) - 1)
    np.testing.assert_allclose(penalty, expected, **FLOAT64_RELATIVE)
    # REML scores candidates with the penalty the fits then use.
    terms = rate_map_prior._prior_terms(basis, environment, predict, 2.0)
    np.testing.assert_allclose(
        terms.penalty(12.0, 0.7),
        penalty,
        rtol=0,
        atol=FLOAT64_ROUNDING["rtol"] * penalty.max(),
    )
    np.testing.assert_array_equal(penalty[0], 0.0)
    np.testing.assert_array_equal(penalty[:, 0], 0.0)
    if basis_kind == "eigenmodes":
        np.testing.assert_array_equal(penalty, np.diag(np.diag(penalty)))
