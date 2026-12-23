"""Tests for the sorted-spikes graph-diffusion likelihood.

``sorted_spikes_diffusion`` is a model-level drop-in for ``sorted_spikes_kde``:
same encoding-dict contract and Poisson log-likelihood, but place fields are
smoothed on the environment's manifold graph (heat kernel) instead of with a
Gaussian KDE. These tests pin the encoding-dict shapes, KDE equivalence on a
wall-less field, weighted-fit parity and the Poisson likelihood values.
"""

import warnings

import jax
import networkx as nx
import numpy as np
import pytest
from scipy.ndimage import binary_erosion

from non_local_detector import time_edges_from_centers
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods import _SORTED_SPIKES_ALGORITHMS
from non_local_detector.likelihoods.common import RATE_EPS_HZ, get_position_at_time
from non_local_detector.likelihoods.diffusion import (
    _EIGENBASIS_KEY,
    _LAPLACIAN_KEY,
    cached_heat_kernel_eigenbasis,
    connected_component_labels,
    diffuse,
    environment_graph,
    heat_kernel_rank,
)
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    _local_place_field_rates,
    fit_sorted_spikes_diffusion_encoding_model,
    pixellate_interior_fields,
    predict_sorted_spikes_diffusion_log_likelihood,
)
from non_local_detector.likelihoods.sorted_spikes_kde import (
    fit_sorted_spikes_kde_encoding_model,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    exact_on_cpu,
)
from tests.likelihoods._sorted_spikes_helpers import (
    binned_spike_counts_reference,
    make_linear_track_env,
    make_two_room_env,
    make_two_width_env,
    poisson_log_likelihood_reference,
    simulate_place_data,
    simulate_sparse_uniform_tracking,
)
from tests.likelihoods.conftest import REGROUPED_FLOAT32

# The float32 rate floor against the float64 constant RATE_EPS_HZ: 4e-9
# relative measured.
RATE_FLOOR_FLOAT32 = {"rtol": 1e-7, "atol": 0.0}

# Heat-kernel rank truncation approximates the full-rank place fields:
# median and largest relative error over each field's substantial bins.
TRUNCATION_MEDIAN_REL_ERROR_MAX = 1e-5
TRUNCATION_MAX_REL_ERROR_MAX = 1e-3
# Diffusion and KDE are different smoothers: median relative error of the
# place fields' cores.
DIFFUSION_KDE_MEDIAN_REL_ERROR_MAX = 0.05
# Statistical recovery of simulated place-field peaks: within 2 cm for 1 cm
# fields, within 5 cm (and 15-25 Hz for a 20 Hz cell) for a 10 cm field.
FIELD_PEAK_ERROR_CM = 2.0
WIDE_FIELD_PEAK_ERROR_CM = 5.0
WIDE_FIELD_PEAK_RATE_RANGE_HZ = (15.0, 25.0)
# Poisson noise of the simulated rates: raw pixellated rate within 20% of
# 20 Hz, fitted rate under sparse tracking within 15% of 10 Hz.
RAW_RATE_RTOL = 0.2
SPARSE_TRACKING_RATE_RTOL = 0.15
# Rate leaked across a barrier: diffusion keeps it below 1%, KDE leaks more
# than 5% (which makes the fixture discriminating).
DIFFUSION_BARRIER_LEAK_MAX = 0.01
KDE_BARRIER_LEAK_MIN = 0.05
# Occupancy bias at a reflecting boundary: diffusion stays near the flat
# truth, KDE dips far below it, and diffusion's is under 0.3 of KDE's.
DIFFUSION_EDGE_BIAS_MAX = 0.1
KDE_EDGE_BIAS_MIN = 0.2
EDGE_BIAS_RATIO_MAX = 0.3
# Decoding accuracy on simulated data: MAP position vs true position.
DECODING_CORRELATION_MIN = 0.9
# A 2000 cm bandwidth spreads occupancy only approximately uniformly over a
# finite track: narrow- to wide-bin density ratio near 1.
OCCUPANCY_DENSITY_RATIO_ATOL = 0.01


@pytest.fixture(scope="module")
def three_neuron_diffusion(env_2d):
    """Three place cells fit with ``position_std=6.0``; tests must not mutate it.

    Returns ``(time, position, spike_times, encoding)``.
    """
    time, position, spike_times = simulate_place_data(env_2d, n_neurons=3)
    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env_2d,
        position_std=6.0,
    )
    return time, position, spike_times, encoding


def place_field_core_median_rel_errors(env, std, diff_pf, kde_pf):
    """Per-neuron median |diffusion - KDE| / KDE at the field's core.

    "Core" = interior bins eroded by ``round(std / bin_size)`` (past the smoother's
    reach, where the reflecting-vs-edge-biased boundary treatments differ) AND above
    0.4 * peak (where the field is well estimated). Shared by the drop-in and
    weighted-parity tests so both use the same honest, boundary-aware methodology.
    """
    erode = round(std / env.place_bin_size)
    core = binary_erosion(
        env.is_track_interior_.reshape(env.centers_shape_), iterations=erode
    ).ravel()
    medians = []
    for neuron in range(diff_pf.shape[0]):
        peak = kde_pf[neuron].max()
        substantial = core & (kde_pf[neuron] > 0.4 * peak)
        rel_err = (
            np.abs(diff_pf[neuron, substantial] - kde_pf[neuron, substantial])
            / kde_pf[neuron, substantial]
        )
        medians.append(float(np.median(rel_err)))
    return medians


def test_fit_returns_full_grid_place_fields(env_2d, three_neuron_diffusion):
    """place_fields are FULL-GRID with zeros off-track."""
    env = env_2d
    _time, _position, _spike_times, encoding = three_neuron_diffusion

    n_total = env.place_bin_centers_.shape[0]
    is_interior = env.is_track_interior_.ravel()
    place_fields = np.asarray(encoding["place_fields"])
    assert place_fields.shape == (3, n_total)
    assert np.all(np.isfinite(place_fields))
    # Interior bins carry positive rate; non-interior (padding) bins are exactly 0.
    assert np.all(place_fields[:, ~is_interior] == 0.0)
    assert np.all(place_fields[:, is_interior] > 0.0)

    no_spike = np.asarray(encoding["no_spike_part_log_likelihood"])
    assert no_spike.shape == (n_total,)
    np.testing.assert_allclose(no_spike, place_fields.sum(axis=0), **FLOAT32_RELATIVE)

    # node_order / bin_sizes are carried per the shared contract.
    n_interior = int(is_interior.sum())
    np.testing.assert_array_equal(encoding["node_order"], np.where(is_interior)[0])
    assert np.asarray(encoding["bin_sizes"]).shape == (n_interior,)
    assert encoding["local_interpolation"] == "linear"


def test_fit_rejects_invalid_local_interpolation(env_2d):
    """The interpolation mode is validated at fit time before it enters the dict."""
    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=1)

    with pytest.raises(ValidationError):
        fit_sorted_spikes_diffusion_encoding_model(
            position_time=time,
            position=position,
            spike_times=spike_times,
            environment=env,
            local_interpolation="cubic",
        )


def test_fit_coerces_scalar_position_std_and_rejects_per_dim(env_2d):
    """position_std keys the bandwidth-aware rank cache, so a JAX/NumPy scalar or array
    (both unhashable as dict keys) must be coerced to a plain float; a per-dimension
    bandwidth is rejected since the graph heat kernel is isotropic in graph distance."""
    import jax.numpy as jnp

    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=2)
    common = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "environment": env,
    }
    # Scalar-shaped inputs (unhashable as dict keys before coercion) are accepted.
    for position_std in (jnp.array(6.0), jnp.array([6.0]), np.array(6.0), 6.0):
        encoding = fit_sorted_spikes_diffusion_encoding_model(
            **common, position_std=position_std
        )
        assert np.all(np.isfinite(np.asarray(encoding["place_fields"])))
    # A per-dimension bandwidth is rejected (unlike the KDE likelihood).
    with pytest.raises(ValidationError):
        fit_sorted_spikes_diffusion_encoding_model(
            **common, position_std=np.array([6.0, 7.0])
        )


def test_fit_requires_a_positive_integer_rank(env_2d):
    """NumPy integers are accepted; a float rank is refused before the
    eigensolver, where it can crash the process."""
    time, position, spike_times = simulate_place_data(env_2d, n_neurons=2)
    common = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "environment": env_2d,
        "position_std": 6.0,
    }
    for bad_rank in (21.0, True, 0, -1):
        with pytest.raises(ValidationError, match="rank must be"):
            fit_sorted_spikes_diffusion_encoding_model(**common, rank=bad_rank)
    # SciPy would size its workspace, rank * (rank + 8), in an int8.
    fit_sorted_spikes_diffusion_encoding_model(**common, rank=np.int8(20))


def test_fit_truncated_rank_full_grid_and_predict(env_2d):
    """A truncated-rank fit still yields finite full-grid place fields and a valid
    posterior (exercises pixellate -> truncated diffuse -> to_density through the fit)."""
    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=3)
    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=6.0,
        rank=20,
    )
    is_interior = env.is_track_interior_.ravel()
    n_total = env.place_bin_centers_.shape[0]
    place_fields = np.asarray(encoding["place_fields"])
    assert place_fields.shape == (3, n_total)
    assert np.all(np.isfinite(place_fields))
    assert np.all(place_fields[:, ~is_interior] == 0.0)
    assert np.all(place_fields[:, is_interior] > 0.0)
    ll = np.asarray(
        predict_sorted_spikes_diffusion_log_likelihood(
            time,
            position,
            spike_times,
            time_edges=time[:100],
            is_local=False,
            **encoding,
        )
    )
    assert np.all(np.isfinite(ll))


def test_fit_auto_truncation_is_near_lossless_and_reduces_rank():
    """Default ``rank=None`` auto-truncates by heat-kernel decay: on a fine grid it
    resolves a rank well below n_interior, yet the place fields match the exact
    full-rank fit to ~1e-4 (near-lossless)."""
    rng_env = np.random.default_rng(3)
    env = Environment(
        environment_name="fine",
        place_bin_size=2.0,
        position_range=((0.0, 50.0), (0.0, 50.0)),
    ).fit_place_grid(
        rng_env.uniform(1.0, 49.0, size=(6000, 2)), infer_track_interior=True
    )
    time, position, spike_times = simulate_place_data(env, n_neurons=3, seed=2)
    std = 8.0
    n_interior = int(env.is_track_interior_.sum())

    common = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "environment": env,
        "position_std": std,
    }
    auto = fit_sorted_spikes_diffusion_encoding_model(**common)  # rank=None -> auto
    full = fit_sorted_spikes_diffusion_encoding_model(**common, rank=n_interior)

    # The default fit truncated, and used exactly the resolved rank.
    resolved = heat_kernel_rank(env.get_cached(_LAPLACIAN_KEY), std)
    assert resolved is not None
    assert resolved < n_interior
    assert resolved in env.get_cached(_EIGENBASIS_KEY)

    # Compare where the field is substantial: at EPS-floor bins the rate is ~0 and the
    # relative error is meaningless (dividing by ~EPS), so restrict to bins above
    # 10% of each neuron's peak -- the region the smoother actually estimates.
    interior = env.is_track_interior_.ravel()
    auto_pf = np.asarray(auto["place_fields"])
    full_pf = np.asarray(full["place_fields"])
    rels = []
    for neuron in range(auto_pf.shape[0]):
        substantial = interior & (full_pf[neuron] > 0.1 * full_pf[neuron].max())
        rels.append(
            np.abs(auto_pf[neuron, substantial] - full_pf[neuron, substantial])
            / full_pf[neuron, substantial]
        )
    rel = np.concatenate(rels)
    assert np.median(rel) < TRUNCATION_MEDIAN_REL_ERROR_MAX
    assert np.max(rel) < TRUNCATION_MAX_REL_ERROR_MAX


def test_fit_silent_cell_and_zero_neurons(env_2d):
    """A silent cell (empty spike train) yields a finite EPS-floored field; zero
    neurons yields an empty full-grid place_fields without crashing."""
    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=2)
    n_total = env.place_bin_centers_.shape[0]
    is_interior = env.is_track_interior_.ravel()

    with_silent = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=[spike_times[0], np.array([])],  # one firing, one silent
        environment=env,
        position_std=6.0,
    )
    place_fields = np.asarray(with_silent["place_fields"])
    assert place_fields.shape == (2, n_total)
    assert np.all(np.isfinite(place_fields))
    # The silent cell has mean_rate 0, so its interior field floors uniformly to EPS.
    np.testing.assert_allclose(
        place_fields[1, is_interior], RATE_EPS_HZ, **RATE_FLOOR_FLOAT32
    )

    empty = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=[],
        environment=env,
        position_std=6.0,
    )
    assert np.asarray(empty["place_fields"]).shape == (0, n_total)
    assert np.asarray(empty["no_spike_part_log_likelihood"]).shape == (n_total,)


# synthetic tracking jumps are incidental to this test.
@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")
def test_kde_dropin_equivalence_on_wall_less_field():
    """On a wall-less open field with matched bandwidth, diffusion place fields track
    KDE place fields at interior bins away from the boundary (pins units/scale)."""
    rng = np.random.default_rng(7)
    # Finer grid keeps pixellation error small relative to the bandwidth.
    env = Environment(
        environment_name="of_fine",
        place_bin_size=2.5,
        position_range=((0.0, 50.0), (0.0, 50.0)),
    ).fit_place_grid(rng.uniform(1.0, 49.0, size=(6000, 2)), infer_track_interior=True)
    time, position, spike_times = simulate_place_data(
        env, n_neurons=3, n_time=12000, seed=8
    )
    std = 8.0

    diffusion = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=std,
    )
    kde = fit_sorted_spikes_kde_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=std,
    )
    medians = place_field_core_median_rel_errors(
        env,
        std,
        np.asarray(diffusion["place_fields"]),
        np.asarray(kde["place_fields"]),
    )
    assert max(medians) < DIFFUSION_KDE_MEDIAN_REL_ERROR_MAX


# synthetic tracking jumps are incidental to this test.
@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")
def test_nonuniform_weights_parity_with_kde(env_2d):
    """Non-uniform (posterior-like) weights: diffusion mean_rates match KDE's, and the
    weighted place fields track KDE's weighted result (spike fields are weighted by
    the interpolated weights, not unweighted counts)."""
    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=3, n_time=6000)
    rng = np.random.default_rng(5)
    weights = rng.uniform(0.1, 1.0, size=time.shape[0])
    std = 8.0

    diffusion = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        weights=weights,
        position_std=std,
    )
    kde = fit_sorted_spikes_kde_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        weights=weights,
        position_std=std,
    )
    # mean_rates are smoother-independent (weighted spike sum / weight sum).
    np.testing.assert_allclose(
        np.asarray(diffusion["mean_rates"]),
        np.asarray(kde["mean_rates"]),
        **FLOAT64_RELATIVE,
    )
    # The weighted place fields must also track KDE's weighted result: this is the
    # load-bearing check that spike fields are weighted by weights_at_spike_times,
    # not unweighted counts (mean_rates alone can't catch a spatial-weighting bug,
    # since it depends only on the weighted spike sum, not the pixellation).
    medians = place_field_core_median_rel_errors(
        env,
        std,
        np.asarray(diffusion["place_fields"]),
        np.asarray(kde["place_fields"]),
    )
    assert max(medians) < DIFFUSION_KDE_MEDIAN_REL_ERROR_MAX


def simulate_linear_track_data(place_centers=(2.0, 8.0), seed: int = 3):
    """Back-and-forth trajectory on ``make_linear_track_env`` with place cells.

    Returns ``(time, position, spike_times)``; x spans [0.2, 10.3] with y = 0.
    """
    rng = np.random.default_rng(seed)
    n_time, sampling_frequency = 4000, 100
    time = np.arange(n_time) / sampling_frequency
    x = 0.2 + np.abs((np.cumsum(rng.normal(0.0, 0.3, n_time)) % (2 * 10.1)) - 10.1)
    position = np.column_stack([x, np.zeros_like(x)])
    dt = 1.0 / sampling_frequency
    spike_times = [
        time[rng.random(n_time) < 40.0 * np.exp(-((x - c) ** 2) / (2 * 1.0**2)) * dt]
        for c in place_centers
    ]
    return time, position, spike_times


def test_linearized_track_graph_fit_and_predict():
    """Exercise the linearized (track_graph) branch through the likelihood: fields are
    full-grid, place at the right linear location, and predict runs finite."""
    env = make_linear_track_env(edge_spacing=0.0)
    place_centers = [2.0, 8.0]  # place-cell x-locations on the track
    time, position, spike_times = simulate_linear_track_data(place_centers)

    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=2.0,
    )
    is_interior = env.is_track_interior_.ravel()
    n_total = env.place_bin_centers_.shape[0]
    place_fields = np.asarray(encoding["place_fields"])
    assert place_fields.shape == (2, n_total)
    assert np.all(np.isfinite(place_fields))
    assert np.all(place_fields[:, ~is_interior] == 0.0)

    # Each field peaks near its place cell's linear position (linear ≈ x here).
    linear_centers = env.place_bin_centers_.ravel()
    for center, field in zip(place_centers, place_fields, strict=True):
        assert abs(linear_centers[np.argmax(field)] - center) < FIELD_PEAK_ERROR_CM

    decode_time_edges = time_edges_from_centers(time[:100])
    nonlocal_ll = predict_sorted_spikes_diffusion_log_likelihood(
        time,
        position,
        spike_times,
        time_edges=decode_time_edges,
        is_local=False,
        **encoding,
    )
    assert nonlocal_ll.shape == (100, int(is_interior.sum()))
    assert np.all(np.isfinite(nonlocal_ll))
    local_ll = predict_sorted_spikes_diffusion_log_likelihood(
        time,
        position,
        spike_times,
        time_edges=decode_time_edges,
        is_local=True,
        **encoding,
    )
    assert local_ll.shape == (100, 1)
    assert np.all(np.isfinite(local_ll))


def _fit_linear_track_with_smoothed_fields(position_std: float = 2.0):
    """Fit on unequal-volume bins and smooth the raw counts/exposure independently.

    Returns ``(encoding, smoothed_exposure, smoothed_counts, node_order)`` with
    ``smoothed_exposure`` in seconds, shape (n_interior,), and ``smoothed_counts``
    shape (n_interior, n_neurons), both in ``node_order``.
    """
    env = make_linear_track_env(edge_spacing=0.0)
    time, position, spike_times = simulate_linear_track_data()
    graph, node_order, bin_sizes = environment_graph(env)
    # The 5.5-unit edge holds six 0.917-wide bins next to 1.0-wide bins.
    assert np.ptp(bin_sizes) > 0.05

    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=position_std,
    )
    exposure, spike_counts, _ = pixellate_interior_fields(
        time, position, spike_times, env, node_order, np.ones_like(time)
    )
    eigvals, eigvecs = cached_heat_kernel_eigenbasis(env, position_std)
    smoothed = diffuse(
        eigvals,
        eigvecs,
        position_std,
        np.column_stack([exposure, *spike_counts]),
        component_labels=connected_component_labels(graph),
        bin_sizes=bin_sizes,
    )
    return encoding, smoothed[:, 0], smoothed[:, 1:], node_order


def test_rate_is_smoothed_count_over_smoothed_exposure_on_unequal_bins():
    """rate_i = smoothed spike count_i / smoothed exposure seconds_i (Hz).

    Bin volumes cancel from a count/time ratio, so unequal track-graph bin widths
    must not rescale a neuron's fitted rate.
    """
    encoding, exposure, counts, node_order = _fit_linear_track_with_smoothed_fields()
    assert np.all(exposure > 0.0)

    expected = np.clip(counts / exposure[:, np.newaxis], RATE_EPS_HZ, None)
    fitted = np.asarray(encoding["place_fields"])[:, node_order].T

    np.testing.assert_allclose(fitted, expected, **FLOAT32_RELATIVE)


def test_exposure_weighted_mean_rate_equals_mean_rate_on_unequal_bins():
    """Σ_i exposure_i · rate_i / Σ_i exposure_i equals each neuron's mean rate.

    Units-free check: the fitted field predicts the observed spike total over the
    encoding exposure, independent of bin volumes.
    """
    encoding, exposure, _, node_order = _fit_linear_track_with_smoothed_fields()
    fitted = np.asarray(encoding["place_fields"], dtype=float)[:, node_order]

    weighted_mean = fitted @ exposure / exposure.sum()

    np.testing.assert_allclose(
        weighted_mean, encoding["mean_rates"], **FLOAT32_ROUNDING
    )


def test_pixellated_spikes_share_the_exposure_rule_under_sparse_tracking():
    """Spike mass lands only where exposure does, in proportion to it.

    Exposure sits at each tracking sample's bin, so spikes must be split between
    the bins of their bracketing samples (the encoding support's event rule), not
    placed at the interpolated position: bins with no sample have no exposure and
    must get no spikes, and a uniform neuron's raw rate is uniform.
    """
    time, position, spike_times, env = simulate_sparse_uniform_tracking(rate=20.0)
    _, node_order, _ = environment_graph(env)
    exposure, (counts,), (mean_rate,) = pixellate_interior_fields(
        time,
        position,
        spike_times,
        env,
        node_order,
        np.ones_like(time),
        disable_progress_bar=True,
    )
    unexposed = exposure == 0.0
    assert unexposed.sum() >= 15  # the odd bins (and the never-visited last bin)
    np.testing.assert_array_equal(counts[unexposed], 0.0)
    np.testing.assert_allclose(counts.sum(), len(spike_times[0]), **FLOAT64_ROUNDING)
    np.testing.assert_allclose(
        mean_rate, counts.sum() / exposure.sum(), **FLOAT64_ROUNDING
    )
    raw_rate = counts[~unexposed] / exposure[~unexposed]
    assert np.max(np.abs(raw_rate / 20.0 - 1.0)) < RAW_RATE_RTOL


def test_uniform_rate_is_recovered_under_sparse_tracking():
    """A 10 Hz neuron tracked 2 bins per sample fits ~10 Hz in every bin."""
    time, position, spike_times, env = simulate_sparse_uniform_tracking()
    encoding = fit_sorted_spikes_diffusion_encoding_model(
        time, position, spike_times, env, position_std=2.5, disable_progress_bar=True
    )
    place_field = np.asarray(encoding["place_fields"])[0]
    assert np.max(np.abs(place_field / 10.0 - 1.0)) < SPARSE_TRACKING_RATE_RTOL


def test_local_no_spikes_equals_negative_local_rate_sum(env_2d):
    """With no decoding spikes, the local LL is -sum_k place_field_k at the animal's bin."""
    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=3)
    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        position_std=6.0,
        local_interpolation="nearest",
    )
    decode_time = time[:20]
    empty_spikes = [np.array([]), np.array([]), np.array([])]
    ll_local = np.asarray(
        predict_sorted_spikes_diffusion_log_likelihood(
            time,
            position,
            empty_spikes,
            time_edges=time_edges_from_centers(decode_time),
            is_local=True,
            **encoding,
        )
    )
    interpolated = get_position_at_time(time, position, decode_time, env)
    bin_inds = env.get_bin_ind(interpolated)
    place_fields = np.asarray(encoding["place_fields"])
    expected = -(decode_time[1] - decode_time[0]) * np.clip(
        place_fields[:, bin_inds], RATE_EPS_HZ, None
    ).sum(axis=0)
    np.testing.assert_allclose(ll_local, expected[:, None], **FLOAT32_ROUNDING)


def test_local_linear_interpolation_evaluates_point_rate_in_1d():
    """Linear local mode evaluates the full-grid rate map at the continuous position."""
    position_for_fit = np.linspace(0.1, 3.9, 100)[:, np.newaxis]
    env = Environment(
        environment_name="line",
        place_bin_size=1.0,
        position_range=((0.0, 4.0),),
    ).fit_place_grid(position_for_fit, infer_track_interior=False)
    is_interior = env.is_track_interior_.ravel()
    node_order = np.where(is_interior)[0]
    centers = env.place_bin_centers_.ravel()
    place_fields = centers[np.newaxis, :]
    no_spike = place_fields.sum(axis=0)
    time = np.array([0.0, 1.0])
    position = np.array([[1.75], [1.75]])

    ll_local = np.asarray(
        predict_sorted_spikes_diffusion_log_likelihood(
            time,
            position,
            [np.array([])],
            time_edges=time,
            environment=env,
            occupancy=np.ones(node_order.shape[0]),
            mean_rates=[0.0],
            place_fields=place_fields,
            no_spike_part_log_likelihood=no_spike,
            is_track_interior=is_interior,
            node_order=node_order,
            bin_sizes=np.ones(node_order.shape[0]),
            local_interpolation="linear",
            disable_progress_bar=True,
            is_local=True,
        )
    )

    np.testing.assert_allclose(ll_local, -1.75, **FLOAT32_ROUNDING)


def test_local_linear_interpolation_evaluates_point_rate_in_2d():
    """Linear local mode bilinearly interpolates the full-grid rate map in 2D.

    Pins the N-D value path (grid reshape + per-dim axis ordering), which the 1D
    value test and the 2D fallback test do not cover: a rate map that is a pure
    x-ramp interpolates exactly to the position's x (bilinear is exact for a linear
    field), a value strictly between bin centers -- so it also proves interpolation
    was used, not the nearest-bin fallback.
    """
    rng = np.random.default_rng(0)
    env = Environment(
        environment_name="of_linear",
        place_bin_size=1.0,
        position_range=((0.0, 10.0), (0.0, 10.0)),
    ).fit_place_grid(rng.uniform(1.0, 9.0, size=(6000, 2)), infer_track_interior=True)
    is_interior = env.is_track_interior_.ravel()
    node_order = np.where(is_interior)[0]
    # Rate map = x-coordinate of each bin center (globally linear in x).
    place_fields = env.place_bin_centers_[:, 0][np.newaxis, :].astype(float)
    no_spike = place_fields.sum(axis=0)
    time = np.array([0.0, 1.0])
    # A central interior point strictly between bin centers (nearest center x is 4.5).
    x0 = 4.3
    position = np.array([[x0, 5.1], [x0, 5.1]])

    ll_local = np.asarray(
        predict_sorted_spikes_diffusion_log_likelihood(
            time,
            position,
            [np.array([])],
            time_edges=time,
            environment=env,
            occupancy=np.ones(node_order.shape[0]),
            mean_rates=[0.0],
            place_fields=place_fields,
            no_spike_part_log_likelihood=no_spike,
            is_track_interior=is_interior,
            node_order=node_order,
            bin_sizes=np.ones(node_order.shape[0]),
            local_interpolation="linear",
            disable_progress_bar=True,
            is_local=True,
        )
    )

    # No spikes -> local LL = -local_rate; the x-ramp interpolates exactly to x0.
    np.testing.assert_allclose(ll_local, -x0, **FLOAT32_ROUNDING)


def _local_log_likelihood(env, position, place_fields, local_interpolation):
    """Local no-spike log likelihood of a one-neuron ``place_fields`` map.

    With no spikes the local LL is ``-dt * rate``; ``dt = 1`` here, so it is
    ``-rate`` at each row of ``position``, shape (2, n_position_dims).
    """
    is_interior = env.is_track_interior_.ravel()
    node_order = np.where(is_interior)[0]
    time = np.array([0.0, 1.0])
    return np.asarray(
        predict_sorted_spikes_diffusion_log_likelihood(
            time_edges=time_edges_from_centers(time),
            position_time=time,
            position=position,
            spike_times=[np.array([])],
            environment=env,
            occupancy=np.ones(node_order.shape[0]),
            mean_rates=[0.0],
            place_fields=place_fields,
            no_spike_part_log_likelihood=place_fields.sum(axis=0),
            is_track_interior=is_interior,
            node_order=node_order,
            bin_sizes=np.ones(node_order.shape[0]),
            local_interpolation=local_interpolation,
            disable_progress_bar=True,
            is_local=True,
        )
    )


# off-grid positions are the test input.
@pytest.mark.filterwarnings(
    "ignore:\\d+ position\\(s\\) snapped to the nearest interior bin:UserWarning"
)
def test_local_linear_interpolation_falls_back_to_nearest_off_grid(env_2d):
    """A position outside the grid has no interpolation stencil, so linear local
    mode falls back to the nearest-bin local likelihood."""
    env = env_2d
    place_fields = np.arange(env.place_bin_centers_.shape[0], dtype=float)[
        np.newaxis, :
    ]
    position = np.array([[-10.0, -10.0], [-10.0, -10.0]])

    np.testing.assert_allclose(
        _local_log_likelihood(env, position, place_fields, "linear"),
        _local_log_likelihood(env, position, place_fields, "nearest"),
        **FLOAT32_ROUNDING,
    )


def test_local_linear_interpolation_falls_back_to_nearest_across_a_wall():
    """An in-grid position whose stencil includes a non-interior bin (the gap between
    two rooms) falls back to the nearest bin instead of blending in that bin's rate.

    At x = 15.6 the stencil spans the left room's last column (x = 15) and the
    first gap column (x = 17). Multilinear interpolation is finite there but would
    mix in the gap's zero rate; the safe-stencil mask must reject it.
    """
    env, _ = make_two_room_env()
    is_interior = env.is_track_interior_.ravel()
    # A real fit's layout: distinct positive rates on interior bins, 0 off-track.
    place_fields = np.where(
        is_interior, 1.0 + np.arange(is_interior.size, dtype=float), 0.0
    )[np.newaxis, :]
    position = np.array([[15.6, 19.0], [15.6, 19.0]])
    centers = env.place_bin_centers_
    nearest_bin = env.get_bin_ind(position[:1])[0]
    assert is_interior[nearest_bin]
    assert np.allclose(centers[nearest_bin], [15.0, 19.0], **FLOAT64_ROUNDING)
    gap_bin = np.flatnonzero(
        np.all(np.isclose(centers, [17.0, 19.0], **FLOAT64_ROUNDING), axis=1)
    )[0]
    assert not is_interior[gap_bin]

    linear_ll = _local_log_likelihood(env, position, place_fields, "linear")
    nearest_ll = _local_log_likelihood(env, position, place_fields, "nearest")

    np.testing.assert_allclose(linear_ll, nearest_ll, **FLOAT32_ROUNDING)
    # Interpolating would have given 0.7 * rate(x=15): a different value.
    blended = 0.7 * place_fields[0, nearest_bin] + 0.3 * place_fields[0, gap_bin]
    assert not np.isclose(blended, -nearest_ll[0, 0])


# synthetic tracking jumps are incidental to this test.
@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")
def test_no_rate_leak_across_impassable_barrier():
    """A cell that fires only in the left room has ~zero estimated rate in the right
    room: the diffusion smoother cannot cross the disconnected graph, whereas the
    Euclidean KDE leaks the field across the physical gap.

    This is the estimator-level counterpart to the engine's component-isolation tests
    (test_diffusion.py) -- it proves the full fit -> pixellate -> diffuse -> to_density
    path respects an impassable barrier, not just the raw eigenbasis.
    """
    env, position = make_two_room_env()
    graph, _, _ = environment_graph(env)
    assert nx.number_connected_components(graph) == 2  # a genuine barrier

    sampling_frequency = 100
    time = np.arange(position.shape[0]) / sampling_frequency
    # A left-room place cell: Gaussian tuning hard-masked to zero in the right room, so
    # there are exactly zero right-room spikes (seed-robust: no stray tail spikes).
    center = np.array([10.0, 20.0])
    rng = np.random.default_rng(2)
    rate = 50.0 * np.exp(-((position - center) ** 2).sum(axis=1) / (2 * 4.0**2))
    rate[position[:, 0] > 16.0] = 0.0
    spike_times = [time[rng.random(position.shape[0]) < rate / sampling_frequency]]

    common = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "environment": env,
        "position_std": 6.0,
    }
    diffusion_pf = np.asarray(
        fit_sorted_spikes_diffusion_encoding_model(**common)["place_fields"]
    )[0]
    kde_pf = np.asarray(fit_sorted_spikes_kde_encoding_model(**common)["place_fields"])[
        0
    ]

    interior = env.is_track_interior_.ravel()
    right_room = interior & (env.place_bin_centers_[:, 0] > 20.0)
    diffusion_leak = diffusion_pf[right_room].max() / diffusion_pf.max()
    kde_leak = kde_pf[right_room].max() / kde_pf.max()

    # Diffusion assigns ~no rate across the barrier (right room has no spikes and the
    # component is isolated, so it floors to EPS); KDE leaks a substantial fraction.
    assert diffusion_leak < DIFFUSION_BARRIER_LEAK_MAX
    assert kde_leak > KDE_BARRIER_LEAK_MIN
    assert kde_leak > 10 * diffusion_leak


@pytest.mark.parametrize("full_rank", [False, True])
def test_unvisited_interior_bins_get_floor_rate(full_rank):
    """Interior bins far from every encoding sample get the floor rate.

    The animal only covers [0, 100] of a [0, 200] interior track. Far from the data,
    the diffused occupancy and spike fields are both numerical noise, so their ratio
    is not a rate estimate and must not be reported as one.
    """
    rng = np.random.default_rng(0)
    dt = 0.002
    time = np.arange(20_000) * dt
    position = np.clip(
        50 + 50 * np.sin(2 * np.pi * time / 4.0) + rng.normal(0, 0.5, time.size),
        0,
        100,
    )
    env = Environment(place_bin_size=1.0, infer_track_interior=False)
    env.fit_place_grid(np.linspace(0, 200, 1000)[:, np.newaxis])
    # One field mid-track and one at the edge of the visited range.
    spike_times = [
        time[
            rng.random(time.size)
            < 20.0 * np.exp(-((position - center) ** 2) / (2 * 10.0**2)) * dt
        ]
        for center in (50.0, 90.0)
    ]
    interior = env.is_track_interior_.ravel()

    model = fit_sorted_spikes_diffusion_encoding_model(
        time,
        position[:, np.newaxis],
        spike_times,
        env,
        position_std=3.0,
        rank=int(interior.sum()) if full_rank else None,
        disable_progress_bar=True,
    )

    place_fields = np.asarray(model["place_fields"])[:, interior]
    bin_centers = env.place_bin_centers_[interior, 0]
    # 30 cm (10 position_std) past the last visited position.
    unvisited = bin_centers > 130.0
    assert np.all(place_fields[:, unvisited] == RATE_EPS_HZ)
    # The visited mid-track field is unaffected: it still peaks near 20 Hz at 50.
    assert (
        abs(bin_centers[np.argmax(place_fields[0])] - 50.0) < WIDE_FIELD_PEAK_ERROR_CM
    )
    low, high = WIDE_FIELD_PEAK_RATE_RANGE_HZ
    assert low < place_fields[0].max() < high


def test_truncated_rank_conserves_per_component_occupancy_mass():
    """A truncated-rank fit on a disconnected environment must not shift occupancy
    mass between components: heat conserves each component's mass at any rank, so the
    per-component occupancy density mass is rank-independent. This exercises the
    estimator's wiring of per-component labels into ``diffuse`` -- with a single
    global renormalization, clipped truncation lobes would bleed mass across rooms.
    """
    rng = np.random.default_rng(0)
    # Two rooms with NON-uniform (clustered) occupancy so the occupancy field has
    # structure -> truncation lobes (a uniform field is the null mode and never lobes).
    left = rng.normal([9.0, 20.0], [2.5, 6.0], size=(9000, 2)).clip([2, 2], [16, 38])
    right = rng.normal([31.0, 20.0], [2.5, 6.0], size=(9000, 2)).clip([24, 2], [38, 38])
    position = np.vstack([left, right])
    rng.shuffle(position)
    env = Environment(
        environment_name="two_rooms_nonuniform",
        place_bin_size=2.0,
        position_range=((0.0, 40.0), (0.0, 40.0)),
    ).fit_place_grid(position, infer_track_interior=True)
    graph, _, _ = environment_graph(env)
    assert nx.number_connected_components(graph) == 2
    labels = connected_component_labels(graph)  # interior / node_order order
    time = np.arange(position.shape[0]) / 100.0

    def per_component_occupancy_mass(rank):
        encoding = fit_sorted_spikes_diffusion_encoding_model(
            position_time=time,
            position=position,
            spike_times=[np.array([])],  # occupancy is spike-independent
            environment=env,
            position_std=6.0,
            rank=rank,
        )
        integrand = np.asarray(encoding["bin_sizes"]) * np.asarray(
            encoding["occupancy"]
        )
        return np.array([integrand[labels == c].sum() for c in (0, 1)])

    full = per_component_occupancy_mass(None)
    truncated = per_component_occupancy_mass(8)
    np.testing.assert_allclose(truncated, full, **FLOAT64_ROUNDING)


# synthetic tracking jumps are incidental to this test.
@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")
def test_less_edge_bias_than_kde():
    """The reflecting (Neumann) graph boundary preserves a flat density to the edge,
    whereas the Euclidean KDE loses kernel mass past the wall.

    On full-grid uniform coverage the true occupancy density is flat everywhere, so any
    dip at the boundary is pure estimator edge bias. Diffusion's boundary ring stays
    near the flat truth; KDE's dips far below it. (The place-*field* ratio cancels this
    bias -- spike and occupancy densities drop together -- so the effect is measured on
    the occupancy density directly, where it does not cancel.)
    """
    rng = np.random.default_rng(11)
    # Full-grid uniform coverage: every interior bin (incl. the boundary ring) is fully
    # and uniformly sampled, so the true occupancy density is genuinely flat.
    position = rng.uniform([0.0, 0.0], [50.0, 50.0], size=(60000, 2))
    env = Environment(
        environment_name="of_full",
        place_bin_size=2.0,
        position_range=((0.0, 50.0), (0.0, 50.0)),
    ).fit_place_grid(position, infer_track_interior=True)
    sampling_frequency = 200
    time = np.arange(position.shape[0]) / sampling_frequency
    spike_times = [time[:50]]  # occupancy is spike-independent; a token cell
    std = 6.0

    common = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "environment": env,
        "position_std": std,
    }
    diffusion_occ = np.asarray(
        fit_sorted_spikes_diffusion_encoding_model(**common)["occupancy"]
    )
    kde_occ = np.asarray(fit_sorted_spikes_kde_encoding_model(**common)["occupancy"])

    interior = env.is_track_interior_.ravel()
    centers = env.place_bin_centers_[interior]  # occupancy is interior-order
    x, y = centers[:, 0], centers[:, 1]
    xs = np.unique(x)
    lo, hi = xs[0], xs[-1]
    boundary = (
        (np.abs(x - lo) < 1e-6)
        | (np.abs(x - hi) < 1e-6)
        | (np.abs(y - lo) < 1e-6)
        | (np.abs(y - hi) < 1e-6)
    )

    def boundary_bias(occ):
        normalized = occ / occ[~boundary].mean()  # deep interior -> ~1
        return abs(normalized[boundary].mean() - 1.0)

    diffusion_bias = boundary_bias(diffusion_occ)
    kde_bias = boundary_bias(kde_occ)

    # Diffusion's reflecting boundary keeps the boundary ring near the flat truth; KDE's
    # boundary ring dips far below it (~40% mass loss at the wall).
    assert diffusion_bias < DIFFUSION_EDGE_BIAS_MAX
    assert kde_bias > KDE_EDGE_BIAS_MIN
    assert diffusion_bias < EDGE_BIAS_RATIO_MAX * kde_bias


# ----------------------------------------------------------------------------
# population validation (shared by sorted_spikes_diffusion and sorted_spikes_mrf)
# ----------------------------------------------------------------------------


def _fit_population(env, algorithm, n_neurons):
    """Fit a registered diffusion-family model on ``n_neurons`` place cells.

    Returns ``(predict, encoding, time, position, spike_times)``.
    """
    time, position, spike_times = simulate_place_data(env, n_neurons=n_neurons)
    fit = _SORTED_SPIKES_ALGORITHMS[algorithm].fit
    predict = _SORTED_SPIKES_ALGORITHMS[algorithm].predict
    fit_params = {"position_std": 6.0} if algorithm == "sorted_spikes_diffusion" else {}
    encoding = fit(
        position_time=time,
        position=position,
        spike_times=spike_times,
        environment=env,
        **fit_params,
    )
    return predict, encoding, time, position, spike_times


@pytest.fixture(scope="module", params=["sorted_spikes_diffusion", "sorted_spikes_mrf"])
def one_neuron_fit(env_2d, request):
    """A registered diffusion-family model fit on a single neuron."""
    return _fit_population(env_2d, request.param, n_neurons=1)


@pytest.mark.parametrize("is_local", [True, False])
@pytest.mark.parametrize("n_decode_neurons", [0, 2])
def test_predict_rejects_population_mismatch(
    one_neuron_fit, is_local, n_decode_neurons
):
    """A spike-train count that differs from the fitted population raises a
    package error on both paths. The local path used to broadcast the one-neuron
    rates and return finite likelihoods for the wrong population."""
    predict, encoding, time, position, spike_times = one_neuron_fit
    decode_spike_times = (spike_times * 2)[:n_decode_neurons]

    with pytest.raises(ValidationError, match="neuron population lengths"):
        predict(
            time,
            position,
            decode_spike_times,
            is_local=is_local,
            **encoding,
            time_edges=time[:200],
        )


# default rank cap is incidental here.
@pytest.mark.filterwarnings("ignore:MRF basis auto-capped:UserWarning")
@pytest.mark.parametrize("algorithm", ["sorted_spikes_diffusion", "sorted_spikes_mrf"])
def test_detectors_reject_population_mismatch(env_2d, algorithm):
    """The public decoder and non-local detector raise the package error."""
    from non_local_detector.models import (
        NonLocalSortedSpikesDetector,
        SortedSpikesDecoder,
    )

    env = env_2d
    time, position, spike_times = simulate_place_data(env, n_neurons=2)
    for detector_cls in (SortedSpikesDecoder, NonLocalSortedSpikesDetector):
        detector = detector_cls(
            sorted_spikes_algorithm=algorithm,
            sampling_frequency=100,  # simulate_place_data default rate
        ).fit(position_time=time, position=position, spike_times=spike_times)
        with pytest.raises(ValidationError, match="neuron population lengths"):
            detector.predict(
                # Spikes inside the decode window, so only the population is wrong.
                spike_times=[times[times < time[200]] for times in spike_times[:1]],
                time_edges=time_edges_from_centers(time[:200]),
                position=position[:200],
                position_time=time[:200],
            )


@pytest.fixture(scope="module", params=["sorted_spikes_diffusion", "sorted_spikes_mrf"])
def three_neuron_fit(env_2d, request):
    """A registered diffusion-family model fit on three neurons."""
    return _fit_population(env_2d, request.param, n_neurons=3)


def test_invariants_place_fields_and_likelihood(env_2d, three_neuron_fit):
    """Place fields are non-negative and finite, and the non-local likelihood is the
    Poisson log likelihood of each bin's spike counts under those place fields."""
    env = env_2d
    predict, encoding, time, position, spike_times = three_neuron_fit
    place_fields = np.asarray(encoding["place_fields"])
    assert np.all(place_fields >= 0.0)
    assert np.all(np.isfinite(place_fields))

    edges = time_edges_from_centers(time[:1000])
    ll = np.asarray(
        predict(
            time,
            position,
            spike_times,
            time_edges=edges,
            is_local=False,
            **encoding,
        )
    )
    expected = poisson_log_likelihood_reference(
        place_fields[:, env.is_track_interior_.ravel()], spike_times, edges
    )
    # The window holds spikes, so the count term is exercised, not just -dt * rate.
    assert binned_spike_counts_reference(spike_times, edges).sum() > 20
    np.testing.assert_allclose(ll, expected, **FLOAT32_ROUNDING)


@pytest.mark.parametrize(
    ("algorithm", "algorithm_params"),
    [
        ("sorted_spikes_diffusion", {"position_std": 6.0}),
        ("sorted_spikes_mrf", {"rank": 40}),
    ],
    ids=["sorted_spikes_diffusion", "sorted_spikes_mrf"],
)
def test_end_to_end_sorted_spikes_decoder(algorithm, algorithm_params):
    """A full SortedSpikesDecoder run decodes a valid posterior (sums to 1, finite)
    and recovers the trajectory."""
    from non_local_detector.models import SortedSpikesDecoder
    from non_local_detector.simulate.sorted_spikes_simulation import (
        make_simulated_data,
    )

    (
        _speed,
        position,
        spike_times,
        time,
        _event_times,
        sampling_frequency,
        is_event,
        _place_fields,
    ) = make_simulated_data(n_neurons=15)

    decoder = SortedSpikesDecoder(
        sampling_frequency=sampling_frequency,
        sorted_spikes_algorithm=algorithm,
        sorted_spikes_algorithm_params=algorithm_params,
    ).fit(
        position_time=time,
        position=position,
        spike_times=spike_times,
        is_training=~is_event,
    )
    results = decoder.predict(
        spike_times=spike_times,
        time_edges=time_edges_from_centers(time),
        position=position,
        position_time=time,
    )

    posterior = results.acausal_posterior
    assert posterior.shape[0] == len(time)
    assert np.all(np.isfinite(posterior.values))
    np.testing.assert_allclose(
        posterior.sum("state_bins").values, 1.0, **FLOAT32_ROUNDING
    )

    # Trajectory recovery: the MAP-decoded position tracks the true position.
    bin_position = np.asarray(posterior["position"].values)
    decoded_position = bin_position[np.asarray(posterior.values).argmax(axis=1)]
    corr = np.corrcoef(decoded_position, np.asarray(position).ravel())[0, 1]
    assert corr > DECODING_CORRELATION_MIN


@pytest.mark.parametrize("rows", [None, slice(37, 901), slice(100, 100)])
def test_local_count_blocks_match_unblocked(three_neuron_fit, rows, monkeypatch):
    """Local spike counts are built in bounded row blocks, bitwise identically
    to one block."""
    import non_local_detector.likelihoods.common.poisson as poisson
    import non_local_detector.likelihoods.sorted_spikes_diffusion as diffusion

    predict, encoding, time, position, spike_times = three_neuron_fit
    arguments = {
        **encoding,
        "is_local": True,
        "time_edges": time[:1001],
        "row_slice": rows,
    }
    unblocked = predict(time, position, spike_times, **arguments)
    original = diffusion.spike_counts_matrix
    block_rows = []

    def spy(*args, **kwargs):
        counts = original(*args, **kwargs)
        block_rows.append(counts.shape[0])
        return counts

    monkeypatch.setattr(diffusion, "spike_counts_matrix", spy)
    # Three neurons of int64 counts: a 128-row block budget.
    monkeypatch.setattr(poisson, "COUNT_BLOCK_BYTES", 128 * 3 * 8)
    blocked = predict(time, position, spike_times, **arguments)
    np.testing.assert_allclose(blocked, unblocked, **exact_on_cpu(FLOAT32_ROUNDING))
    start, stop, _ = (slice(None) if rows is None else rows).indices(1000)
    assert sum(block_rows) == stop - start
    assert max(block_rows, default=0) <= 128
    if stop - start > 128:
        assert len(block_rows) > 1


@pytest.mark.parametrize("rows", [None, slice(37, 901)])
def test_local_rows_do_not_depend_on_count_block_size(
    three_neuron_fit, rows, monkeypatch
):
    """On a GPU, a local row's log likelihood is bitwise the same whatever
    count block holds it.

    Summing each row's neuron terms with a plain array reduction let XLA's GPU
    autotuner choose, per block shape, between kernels that add in different
    orders, so some block sizes differed from the unblocked rows. The choice
    varies between processes: on an A100 most, but not all, fresh processes
    showed it. The CPU keeps the plain reduction and passes either way at this
    size. It is not independent of the block in general: on JAX 0.12.1, 2,000
    rows of three neurons differ between block sizes by float32 rounding.
    """
    import non_local_detector.likelihoods.common.poisson as poisson

    predict, encoding, time, position, spike_times = three_neuron_fit
    arguments = {
        **encoding,
        "is_local": True,
        "time_edges": time[:1001],
        "row_slice": rows,
    }
    unblocked = predict(time, position, spike_times, **arguments)
    for block_rows in range(64, 513, 64):
        # Three neurons of int64 counts per row.
        monkeypatch.setattr(poisson, "COUNT_BLOCK_BYTES", block_rows * 3 * 8)
        blocked = predict(time, position, spike_times, **arguments)
        np.testing.assert_array_equal(
            blocked, unblocked, err_msg=f"{block_rows}-row blocks"
        )


@pytest.mark.parametrize("wrap", ["eval_shape", "jit"])
def test_local_prediction_can_be_traced(three_neuron_fit, wrap, reduction_path):
    """The Local likelihood can be shape-evaluated and compiled as part of a
    caller's traced function, where its arrays have no device to ask for."""
    predict, encoding, time, position, spike_times = three_neuron_fit

    def local():
        return predict(
            time,
            position,
            spike_times,
            is_local=True,
            time_edges=time[:201],
            **encoding,
        )

    eager = local()
    if wrap == "eval_shape":
        traced = jax.eval_shape(local)
        assert (traced.shape, traced.dtype) == (eager.shape, eager.dtype)
    else:
        np.testing.assert_allclose(jax.jit(local)(), eager, **REGROUPED_FLOAT32)


@pytest.mark.parametrize("disable_jit", [False, True])
@pytest.mark.parametrize("algorithm", ["sorted_spikes_diffusion", "sorted_spikes_mrf"])
def test_local_likelihood_of_no_neurons_is_zero(
    env_2d, algorithm, disable_jit, reduction_path
):
    """An empty population has a Local log likelihood of zero in every bin, also
    with JIT disabled, where a scan over no neurons raises."""
    predict, encoding, time, position, spike_times = _fit_population(
        env_2d, algorithm, n_neurons=0
    )
    with jax.disable_jit(disable_jit):
        local = predict(
            time,
            position,
            spike_times,
            is_local=True,
            time_edges=time[:101],
            **encoding,
        )
    np.testing.assert_array_equal(local, np.zeros((100, 1)))


@pytest.mark.parametrize("local_interpolation", ["linear", "nearest"])
def test_local_likelihood_is_nan_where_position_is_missing(
    three_neuron_fit, local_interpolation
):
    """A decoding bin whose interpolated position is NaN has no Local rate, so
    its Local log likelihood is NaN, as for the sorted KDE and GLM; every other
    bin is the same as with the gap filled in."""
    predict, encoding, time, position, spike_times = three_neuron_fit
    arguments = {
        **encoding,
        "local_interpolation": local_interpolation,
        "is_local": True,
        "time_edges": time[:1001],
    }
    with_gap = position.copy()
    with_gap[300:400] = np.nan
    ll_gap = np.asarray(predict(time, with_gap, spike_times, **arguments))
    ll_full = np.asarray(predict(time, position, spike_times, **arguments))

    centers = 0.5 * (time[:1000] + time[1:1001])
    is_missing = ~np.all(
        np.isfinite(
            get_position_at_time(time, with_gap, centers, encoding["environment"])
        ),
        axis=1,
    )
    assert is_missing.sum() >= 99
    np.testing.assert_array_equal(np.isnan(ll_gap[:, 0]), is_missing)
    np.testing.assert_array_equal(ll_gap[~is_missing], ll_full[~is_missing])


@pytest.fixture(scope="module")
def grid_away_from_origin():
    """A 2D open field far from coordinate 0, with positions on its track.

    Returns ``(environment, positions)``.
    """
    rng = np.random.default_rng(0)
    environment = Environment(
        place_bin_size=5.0, position_range=((100.0, 150.0), (100.0, 150.0))
    ).fit_place_grid(
        rng.uniform(101.0, 149.0, size=(4000, 2)), infer_track_interior=True
    )
    return environment, rng.uniform(105.0, 145.0, size=(50, 2))


def _local_rates(environment, positions, place_fields, local_interpolation):
    """Local rates of full-grid ``place_fields`` at ``positions``, shape
    (n_rows, n_neurons)."""
    return np.asarray(
        _local_place_field_rates(
            environment,
            positions,
            place_fields,
            environment.is_track_interior_.ravel(),
            None,
            local_interpolation,
        )
    )


@pytest.mark.parametrize("local_interpolation", ["linear", "nearest"])
@pytest.mark.parametrize("missing_value", [np.nan, np.inf])
@pytest.mark.parametrize("missing_rows", [slice(10, 20), slice(None)])
def test_local_rates_do_not_look_up_missing_positions(
    grid_away_from_origin, local_interpolation, missing_value, missing_rows
):
    """A row without a finite position is not looked up on the grid: its rates
    are NaN and nothing warns, where a placeholder coordinate would be far off
    the track. Rows with a position get the rates they get on their own."""
    environment, positions = grid_away_from_origin
    place_fields = np.random.default_rng(1).uniform(
        1.0, 20.0, size=(3, environment.is_track_interior_.size)
    )
    with_gap = positions.copy()
    with_gap[missing_rows, 0] = missing_value
    has_position = np.all(np.isfinite(with_gap), axis=1)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rates = _local_rates(environment, with_gap, place_fields, local_interpolation)

    assert rates.shape == (positions.shape[0], 3)
    assert np.all(np.isnan(rates[~has_position]))
    np.testing.assert_array_equal(
        rates[has_position],
        _local_rates(
            environment, positions[has_position], place_fields, local_interpolation
        ),
    )


@pytest.mark.parametrize("local_interpolation", ["linear", "nearest"])
def test_local_rates_accept_integer_valued_place_fields(
    grid_away_from_origin, local_interpolation
):
    """Place fields stored as integers give the rates of the same fields stored
    as floats, NaN for a row without a position included."""
    environment, positions = grid_away_from_origin
    place_fields = np.random.default_rng(1).integers(
        1, 20, size=(3, environment.is_track_interior_.size)
    )
    with_gap = positions.copy()
    with_gap[10:20] = np.nan
    np.testing.assert_array_equal(
        _local_rates(environment, with_gap, place_fields, local_interpolation),
        _local_rates(
            environment, with_gap, place_fields.astype(float), local_interpolation
        ),
    )


def test_occupancy_spreads_to_uniform_density_across_unequal_bins():
    """With a bandwidth far wider than the track, the fitted occupancy density
    is the same over 2.0 cm and 1.05 cm bins, wherever the animal was."""
    env = make_two_width_env()
    time = np.linspace(0.0, 10.0, 1001)
    position = np.linspace(10.0, 50.0, time.size)[:, None]  # wide bins only

    encoding = fit_sorted_spikes_diffusion_encoding_model(
        position_time=time,
        position=position,
        spike_times=[time[::50]],
        environment=env,
        position_std=2000.0,
    )

    _, _, bin_sizes = environment_graph(env)
    narrow = bin_sizes < 1.5
    occupancy = encoding["occupancy"]
    np.testing.assert_allclose(
        occupancy[narrow].mean() / occupancy[~narrow].mean(),
        1.0,
        atol=OCCUPANCY_DENSITY_RATIO_ATOL,
    )
