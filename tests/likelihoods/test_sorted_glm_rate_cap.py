"""The sorted-spikes GLM caps each neuron's rate at its training maximum.

A neuron's log-rate map is a spline expansion; at positions the fit never saw
(an unvisited region inside the environment) it can extrapolate far above any
rate the data supported. The fit stores, per neuron, the largest fitted log
rate over the position cells with training exposure, and every rate the model
reports (the bin-center place fields and the Local state's rates at the
animal's position) is clamped to it.
"""

import networkx as nx
import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
    glm_rates,
    make_spline_predict_matrix,
    predict_sorted_spikes_glm_log_likelihood,
)
from tests.likelihoods.test_mixture_rate_cap import _in_hole, _walk_around_a_hole

pytestmark = pytest.mark.integration

DT = 0.004
PEAKS = (60.0, 4.0, 0.0)  # rise toward the unvisited square; the last is silent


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
    old = {key: value for key, value in encoding.items() if key != "log_rate_caps"}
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
    caps = np.asarray(encoding["log_rate_caps"])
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
        stored[binds], np.broadcast_to(caps, stored.shape)[binds], rtol=0, atol=1e-5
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
    assert np.max(trajectory - caps) < 0.1


def test_each_neuron_gets_its_own_cap(hole_fit):
    """Each cap is that neuron's largest rate on the training trajectory, to
    within one fit cell's variation, including the neuron without spikes."""
    encoding = hole_fit["encoding"]
    caps = np.asarray(encoding["log_rate_caps"])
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
    np.testing.assert_allclose(caps, trajectory.max(axis=0), rtol=0, atol=0.1)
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
            hole_fit["uncapped_log_rates"] - hole_fit["encoding"]["log_rate_caps"],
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
        local_ll[dwell_rows, 0], nonlocal_ll[dwell_rows, columns], rtol=1e-5, atol=1e-3
    )


def test_caps_that_bind_nowhere_change_no_prediction(hole_fit):
    encoding = hole_fit["encoding"]
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], np.arange(0, len(hole_fit["centers"]), 25)
    )
    unbound = dict(
        encoding,
        log_rate_caps=np.full_like(np.asarray(encoding["log_rate_caps"]), np.inf),
    )
    without = {key: value for key, value in encoding.items() if key != "log_rate_caps"}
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
        np.argmax(np.max(uncapped - hole_fit["encoding"]["log_rate_caps"], axis=1))
    )
    position_time, position, time_edges, spike_times = _dwell(
        hole_fit["centers"], np.array([column])
    )
    nonlocal_ll, local_ll = _predict(
        old, position_time, position, time_edges, spike_times
    )
    np.testing.assert_allclose(
        local_ll[0, 0], nonlocal_ll[0, column], rtol=1e-5, atol=1e-3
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
    cap = float(encoding["log_rate_caps"][0])
    binds = uncapped > cap
    assert np.max(uncapped - cap) > 1.0
    assert np.all(linear_centers[binds, 0] > 60.0)
    stored = np.log(np.asarray(encoding["place_fields"])[0, is_interior])
    np.testing.assert_allclose(stored[binds], cap, rtol=0, atol=1e-5)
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
        local_ll[dwell_rows, 0], nonlocal_ll[dwell_rows, columns], rtol=1e-5, atol=1e-3
    )
