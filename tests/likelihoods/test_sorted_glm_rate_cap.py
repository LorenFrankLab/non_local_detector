"""The sorted-spikes GLM caps each neuron's rate at its training maximum.

A neuron's log-rate map is a spline expansion; at positions the fit never saw
(an unvisited region inside the environment) it can extrapolate far above any
rate the data supported. The fit stores, per neuron, the largest fitted rate
over its training positions, and every rate the model reports (the bin-center
place fields and the Local state's rates at the animal's position) is clamped
to it.
"""

import networkx as nx
import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
    glm_rates,
    make_spline_predict_matrix,
    predict_sorted_spikes_glm_log_likelihood,
)
from tests.conftest import FLOAT32_ROUNDING
from tests.likelihoods.test_mixture_rate_cap import _in_hole, _walk_around_a_hole

# Local and non-local capped rates are different float32 paths: 1.9e-6 at
# magnitudes up to 26 (0.32 of FLOAT32_ROUNDING here, and 0.85 for the dwell
# rows past the visited end on the A100, too close to it for that default).
CAPPED_RATE_PATH_TOLERANCE = {"rtol": 1e-5, "atol": 1e-3}

DT = 0.004
PEAKS = (60.0, 4.0, 0.0)  # rise toward the unvisited square; the last is silent

# Model-level tolerances (not rounding).
# A cap is a fit cell's largest rate: the trajectory's log rates may exceed
# it by one fit cell's variation.
CAP_WITHIN_CELL_ATOL = 0.1
# The uncapped log rate past the visited end exceeds the cap by this much,
# so the cap binds (fixture premise).
CAP_BINDING_MARGIN_MIN = 1.0
# A weight of 1e-6 inside the square changes the fit, and its caps, slightly.
WEIGHT_PERTURBATION_RTOL = 0.02
# Local and Non-Local take the uncapped rates from separate float32 evaluations
# of the spline at the same positions; exp() and a 20-sample dwell carry their
# rounding to ~10 ulp of |ll| ~ 5700 on the GPU, past half of FLOAT32_ROUNDING.
UNCAPPED_LOCAL_NONLOCAL_FLOAT32 = {"rtol": 1e-5, "atol": 1e-3}


def _fit(time, position, spike_times, environment):
    return fit_sorted_spikes_glm_encoding_model(
        time,
        position,
        spike_times,
        environment,
        log_rate_prior_std=10.0,
        disable_progress_bar=True,
    )


@pytest.fixture(scope="module")
def hole_fit():
    """Three neurons in a 60 cm box with an unvisited central square: two whose
    rates rise steeply toward the square (one of them sparse) and one with no
    spikes.

    A weak log-rate prior lets the basis carry that rise into the square, far
    above any rate on the trajectory.
    """
    rng = np.random.default_rng(2)
    time = np.arange(0.0, 120.0, DT)
    position = _walk_around_a_hole(rng, time.size)
    hole = np.array([18.0, 42.0])
    outside = np.maximum(np.maximum(hole[0] - position, position - hole[1]), 0.0)
    ramp = np.exp(-np.linalg.norm(outside, axis=1) / 3.0)
    spike_times = []
    for peak in PEAKS:
        if peak == 0.0:
            spike_times.append(np.zeros(0))
            continue
        is_spike = rng.random(time.size) < (0.2 + peak * ramp) * DT
        spike_times.append(
            time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum())
        )
    environment = Environment(
        place_bin_size=3.0, position_range=((0, 60), (0, 60))
    ).fit_place_grid(position, infer_track_interior=False)
    encoding = _fit(time, position, spike_times, environment)
    is_interior = environment.is_track_interior_flat_
    centers = environment.place_bin_centers_[is_interior]
    uncapped_log_rates = np.log(
        np.asarray(
            glm_rates(
                make_spline_predict_matrix(encoding["emission_design_info"], centers),
                np.asarray(encoding["coefficients"]),
            )
        )
    )
    return {
        "environment": environment,
        "time": time,
        "position": position,
        "spike_times": spike_times,
        "encoding": encoding,
        "is_interior": is_interior,
        "centers": centers,
        "uncapped_log_rates": uncapped_log_rates,  # (n_interior_bins, n_neurons)
    }


def _without_caps(hole_fit, interior_log_rates: np.ndarray) -> dict:
    """The encoding as a fit that stored no caps, with these interior rates."""
    encoding = hole_fit["encoding"]
    old = {key: value for key, value in encoding.items() if key != "rate_caps"}
    place_fields = np.zeros_like(np.asarray(encoding["place_fields"]))
    place_fields[:, hole_fit["is_interior"]] = np.exp(interior_log_rates).T
    old["place_fields"] = place_fields
    old["no_spike_part_log_likelihood"] = place_fields.sum(axis=0)
    return old


def _dwell(centers, columns, n_spikes_per_dwell=(3, 1, 0)):
    """The animal sits at the given bin centers for whole decoding bins.

    Returns position_time, position, time_edges (only even rows are dwells)
    and spike_times (a few spikes per neuron per dwell).
    """
    rng = np.random.default_rng(1)
    samples_per_dwell = 20
    position = np.repeat(centers[columns], samples_per_dwell, axis=0)
    position_time = 500.0 + np.arange(len(position)) * DT
    dwell_start = position_time[::samples_per_dwell]
    time_edges = np.empty(2 * len(columns))
    time_edges[0::2] = dwell_start + 2 * DT
    time_edges[1::2] = dwell_start + (samples_per_dwell - 3) * DT
    spike_times = [
        np.sort(
            np.concatenate(
                [
                    rng.uniform(lo, hi, n)
                    for lo, hi in zip(time_edges[0::2], time_edges[1::2], strict=True)
                ]
            )
        )
        for n in n_spikes_per_dwell
    ]
    return position_time, position, time_edges, spike_times


def _predict(encoding, position_time, position, time_edges, spike_times):
    return [
        np.asarray(
            predict_sorted_spikes_glm_log_likelihood(
                position_time,
                position,
                spike_times,
                time_edges=time_edges,
                is_local=is_local,
                **encoding,
            )
        )
        for is_local in (False, True)
    ]


def test_cap_binds_in_the_unvisited_region_only(hole_fit):
    encoding = hole_fit["encoding"]
    caps = np.log(np.asarray(encoding["rate_caps"]))
    uncapped = hole_fit["uncapped_log_rates"]
    hole = _in_hole(hole_fit["centers"])
    assert caps.shape == (len(PEAKS),)

    # The basis extrapolates into the unvisited square, beyond 10x the cap.
    assert np.max(uncapped[hole] - caps) > np.log(10.0)

    # The stored place fields are clamped at the cap: they reach it inside the
    # square and are the fitted rates, bit for bit, wherever it does not bind.
    stored = np.log(np.asarray(encoding["place_fields"])[:, hole_fit["is_interior"]].T)
    binds = uncapped > caps
    np.testing.assert_allclose(
        stored[binds], np.broadcast_to(caps, stored.shape)[binds], **FLOAT32_ROUNDING
    )
    np.testing.assert_array_equal(stored[~binds], uncapped[~binds])
    np.testing.assert_array_equal(
        np.asarray(encoding["no_spike_part_log_likelihood"]),
        np.asarray(encoding["place_fields"]).sum(axis=0),
    )

    # On the training trajectory the cap binds only by the rate's variation
    # within one fit cell (1/16 of the knot spacing), which the cap's fit-cell
    # means average over, against more than log(10) inside the square.
    trajectory = np.log(
        np.asarray(
            glm_rates(
                make_spline_predict_matrix(
                    encoding["emission_design_info"], hole_fit["position"]
                ),
                np.asarray(encoding["coefficients"]),
            )
        )
    )
    assert np.max(trajectory - caps) < CAP_WITHIN_CELL_ATOL


def test_each_neuron_gets_its_own_cap(hole_fit):
    """Each cap is that neuron's largest rate on the training trajectory, to
    within one fit cell's variation, including the neuron without spikes."""
    encoding = hole_fit["encoding"]
    caps = np.log(np.asarray(encoding["rate_caps"]))
    trajectory = np.log(
        np.asarray(
            glm_rates(
                make_spline_predict_matrix(
                    encoding["emission_design_info"], hole_fit["position"]
                ),
                np.asarray(encoding["coefficients"]),
            )
        )
    )
    np.testing.assert_allclose(
        caps, trajectory.max(axis=0), rtol=0, atol=CAP_WITHIN_CELL_ATOL
    )
    # The dense neuron's cap is the highest; the silent one's the lowest.
    assert caps[0] > caps[1] > caps[2]
    assert np.all(
        np.asarray(encoding["place_fields"])[:, hole_fit["is_interior"]]
        <= np.exp(caps)[:, None] * (1 + 1e-6)
    )


def test_local_state_uses_the_capped_rates(hole_fit):
    """Dwelling at a bin center, the Local likelihood equals that bin's non-local
    one, also where the cap binds."""
    binding_columns = np.argsort(
        np.max(
            hole_fit["uncapped_log_rates"] - np.log(hole_fit["encoding"]["rate_caps"]),
            axis=1,
        )
    )[-4:]
    visited_columns = np.flatnonzero(~_in_hole(hole_fit["centers"]))[:4]
    columns = np.concatenate([binding_columns, visited_columns])
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], columns
    )
    nonlocal_ll, local_ll = _predict(
        hole_fit["encoding"], position_time, position, time_edges, spike_times
    )
    dwell_rows = np.arange(0, len(time_edges) - 1, 2)
    np.testing.assert_allclose(
        local_ll[dwell_rows, 0],
        nonlocal_ll[dwell_rows, columns],
        **CAPPED_RATE_PATH_TOLERANCE,
    )


def test_caps_that_bind_nowhere_change_no_prediction(hole_fit):
    encoding = hole_fit["encoding"]
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], np.arange(0, len(hole_fit["centers"]), 25)
    )
    unbound = dict(
        encoding,
        rate_caps=np.full_like(np.asarray(encoding["rate_caps"]), np.inf),
    )
    without = {key: value for key, value in encoding.items() if key != "rate_caps"}
    for capped, uncapped in zip(
        _predict(unbound, position_time, position, time_edges, spike_times),
        _predict(without, position_time, position, time_edges, spike_times),
        strict=True,
    ):
        np.testing.assert_array_equal(capped, uncapped)


def test_model_without_caps_is_not_clamped(hole_fit):
    """An encoding model fit before caps were stored decodes with its unclamped
    rates, at the Local state too."""
    uncapped = hole_fit["uncapped_log_rates"]
    old = _without_caps(hole_fit, uncapped)
    column = int(
        np.argmax(np.max(uncapped - np.log(hole_fit["encoding"]["rate_caps"]), axis=1))
    )
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], np.array([column])
    )
    nonlocal_ll, local_ll = _predict(
        old, position_time, position, time_edges, spike_times
    )
    np.testing.assert_allclose(
        local_ll[0, 0], nonlocal_ll[0, column], **UNCAPPED_LOCAL_NONLOCAL_FLOAT32
    )
    capped_nonlocal, _ = _predict(
        hole_fit["encoding"], position_time, position, time_edges, spike_times
    )
    # The extrapolated rate's expected count makes the unclamped bin far less likely.
    assert nonlocal_ll[0, column] < capped_nonlocal[0, column] - 1.0


def test_cap_binds_past_the_visited_end_of_a_track():
    """On a track graph's branch splines, a rate rising toward the end of the
    visited stretch is clamped beyond it, and the Local state reads the clamped
    rate there."""
    rng = np.random.default_rng(0)
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(0.0, 100.0))
    graph.add_edge(0, 1, distance=100.0, edge_id=0)
    environment = Environment(
        place_bin_size=2.0, track_graph=graph, edge_order=[(0, 1)], edge_spacing=0.0
    ).fit_place_grid()
    time = np.arange(0.0, 120.0, DT)
    phase = (time / 8.0) % 1.0
    along = 1.0 + 59.0 * np.where(phase < 0.5, 2 * phase, 2 - 2 * phase)
    position = np.column_stack([np.zeros_like(along), along])  # 1 to 60 cm only
    rate = 0.2 + 60.0 * np.exp(-(60.0 - along) / 5.0)
    spike_times = [time[rng.random(time.size) < rate * DT]]
    encoding = _fit(time, position, spike_times, environment)

    is_interior = environment.is_track_interior_flat_
    linear_centers = environment.place_bin_centers_[is_interior]
    uncapped = np.log(
        np.asarray(
            glm_rates(
                make_spline_predict_matrix(
                    encoding["emission_design_info"], linear_centers
                ),
                np.asarray(encoding["coefficients"]),
            )
        )
    )[:, 0]
    cap = float(np.log(encoding["rate_caps"][0]))
    binds = uncapped > cap
    assert np.max(uncapped - cap) > CAP_BINDING_MARGIN_MIN
    assert np.all(linear_centers[binds, 0] > 60.0)
    stored = np.log(np.asarray(encoding["place_fields"])[0, is_interior])
    np.testing.assert_allclose(stored[binds], cap, **FLOAT32_ROUNDING)
    np.testing.assert_array_equal(stored[~binds], uncapped[~binds])

    # The track runs along y from the origin, so linear position is y.
    centers = np.column_stack([np.zeros(len(linear_centers)), linear_centers[:, 0]])
    columns = np.concatenate([np.flatnonzero(binds), [5, 20]])
    position_time, dwell_position, time_edges, dwell_spikes = _dwell(
        centers, columns, n_spikes_per_dwell=(3,)
    )
    nonlocal_ll, local_ll = _predict(
        encoding, position_time, dwell_position, time_edges, dwell_spikes
    )
    dwell_rows = np.arange(0, len(time_edges) - 1, 2)
    np.testing.assert_allclose(
        local_ll[dwell_rows, 0],
        nonlocal_ll[dwell_rows, columns],
        **CAPPED_RATE_PATH_TOLERANCE,
    )


def test_near_zero_weight_does_not_make_a_training_position(hole_fit):
    """Positions the fit saw only at near-zero weight, as a posterior-weighted
    refit gives them, do not raise the caps: they stay those of the fit that
    never saw them."""
    n_walk, n_inside = hole_fit["time"].size, 2500
    rng = np.random.default_rng(3)
    time = np.concatenate(
        [hole_fit["time"], hole_fit["time"][-1] + DT * np.arange(1, n_inside + 1)]
    )
    inside = rng.uniform(18.5, 41.5, size=(n_inside, 2))  # no spike in there
    assert np.all(_in_hole(inside))
    position = np.concatenate([hole_fit["position"], inside])
    caps = [
        np.asarray(
            fit_sorted_spikes_glm_encoding_model(
                time,
                position,
                hole_fit["spike_times"],
                hole_fit["environment"],
                weights=np.where(np.arange(time.size) < n_walk, 1.0, weight_inside),
                log_rate_prior_std=10.0,
                disable_progress_bar=True,
            )["rate_caps"]
        )
        for weight_inside in (0.0, 1e-6)
    ]
    # The fits differ by the little exposure inside the square.
    np.testing.assert_allclose(caps[1], caps[0], rtol=WEIGHT_PERTURBATION_RTOL)


@pytest.mark.parametrize(
    "caps",
    [
        np.array([50.0]),
        np.float32(50.0),
        np.full((len(PEAKS), 1), 50.0),
        np.full(4, 50.0),
    ],
    ids=["one cap", "scalar", "column", "one too many"],
)
@pytest.mark.parametrize("is_local", [False, True])
def test_caps_must_be_one_per_neuron(hole_fit, caps, is_local):
    """Caps of another shape would broadcast over the neurons at the Local
    state, clamping each at a cap that is not its own."""
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], np.array([0, 25])
    )
    with pytest.raises(ValidationError, match="rate_caps"):
        predict_sorted_spikes_glm_log_likelihood(
            position_time,
            position,
            spike_times,
            time_edges=time_edges,
            is_local=is_local,
            **dict(hole_fit["encoding"], rate_caps=caps),
        )
