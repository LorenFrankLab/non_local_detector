"""Encoding on a track graph from 2-D tracking equals encoding on linear position.

With a track graph, the KDE and GMM fits linearize 2-D positions (the
occupancy samples and the positions at spike times) onto the graph. That must
give the same model as fitting the already-linearized position on a plain
1-D grid with the same bins: same place fields or ground-process intensity,
occupancy, and non-local log likelihood.

The track is an L (40 cm then 30 cm, no gap between edges), so the second
edge's linear position is not either 2-D coordinate. Spikes fall on tracking
samples, so the position at each spike is exact for both inputs, and the
linear input is the graph's own linearization of the samples, so the KDE
fits agree bit for bit.
"""

from itertools import pairwise

import networkx as nx
import numpy as np
import pytest
from track_linearization import make_track_graph

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _SORTED_SPIKES_ALGORITHMS,
)
from non_local_detector.likelihoods.sorted_spikes_glm import prepare_rate_map_basis
from tests.conftest import EXACT, FLOAT64_ROUNDING
from tests.likelihoods.conftest import REGROUPED_FLOAT32, training_mark_references

# Place fields (up to 26 Hz) and Local log likelihoods fitted with and without
# gaps between the arms. The MRF chooses its smoothing by an optimization, which
# stops a little differently for every gap: 0.018 Hz and 8e-4 measured.
GAP_FIELD_ATOL_HZ = 0.05
GAP_LOG_LIKELIHOOD_ATOL = 0.05

FS = 500.0
SPEED = 20.0
LEG_X, LEG_Y = 40.0, 30.0
TRACK = LEG_X + LEG_Y
FIELD_CENTERS = np.array([10.0, 35.0, 45.0, 62.0])  # linear cm, both legs
FIT_PARAMS = {
    "sorted_spikes_kde": {"position_std": 4.0},
    "clusterless_kde": {"position_std": 4.0, "waveform_std": 10.0},
    "clusterless_gmm": {"gmm_components_occupancy": 8, "gmm_components_joint": 16},
}


def _corner_track_environment():
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(LEG_X, 0.0))
    graph.add_node(2, pos=(LEG_X, LEG_Y))
    graph.add_edge(0, 1, distance=LEG_X, edge_id=0)
    graph.add_edge(1, 2, distance=LEG_Y, edge_id=1)
    return Environment(
        place_bin_size=2.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    ).fit_place_grid()


@pytest.fixture(scope="module")
def corner_track():
    """Back-and-forth runs on the L; 2-D and linear positions of each sample."""
    rng = np.random.default_rng(0)
    time = np.arange(0.0, 40.0, 1 / FS)
    phase = (time * SPEED) % (2 * TRACK)
    linear = np.where(phase < TRACK, phase, 2 * TRACK - phase)
    xy = np.where(
        (linear < LEG_X)[:, None],
        np.c_[linear, np.zeros_like(linear)],
        np.c_[np.full_like(linear, LEG_X), linear - LEG_X],
    )
    rates = 0.5 + 30.0 * np.exp(-0.5 * ((linear[:, None] - FIELD_CENTERS) / 4.0) ** 2)
    # One spike per sample at most, placed on the sample time.
    spike_times = [time[rng.random(time.size) < rate / FS] for rate in rates.T]
    marks = [
        rng.normal(30.0 * cell, 5.0, (times.size, 2))
        for cell, times in enumerate(spike_times)
    ]
    # Two electrodes of two cells each.
    electrode_times, electrode_marks = [], []
    for cells in ((0, 2), (1, 3)):
        times = np.concatenate([spike_times[c] for c in cells])
        order = np.argsort(times, kind="stable")
        electrode_times.append(times[order])
        electrode_marks.append(np.concatenate([marks[c] for c in cells])[order])

    graph_environment = _corner_track_environment()
    linear_environment = Environment(
        place_bin_size=2.0, position_range=((0.0, TRACK),)
    ).fit_place_grid(linear[:, None], infer_track_interior=False)
    np.testing.assert_array_equal(
        graph_environment.place_bin_centers_, linear_environment.place_bin_centers_
    )
    linearized = graph_environment._linear_position(xy)
    np.testing.assert_allclose(linearized, linear, **FLOAT64_ROUNDING)
    return {
        "time": time,
        "xy": xy,
        "linear": linearized[:, None],
        "spike_times": spike_times,
        "electrode_times": electrode_times,
        "electrode_marks": electrode_marks,
        "graph_environment": graph_environment,
        "linear_environment": linear_environment,
        "time_edges": np.arange(0.0, time[-1], 0.02),
    }


def _fit_and_predict(algorithm, data, environment, position):
    """Fit on ``position`` with ``environment``; non-local log likelihood too."""
    params = FIT_PARAMS[algorithm]
    if algorithm in _SORTED_SPIKES_ALGORITHMS:
        record = _SORTED_SPIKES_ALGORITHMS[algorithm]
        fit, predict = record.fit, record.predict
        spikes = (data["spike_times"],)
        encoding = fit(
            data["time"],
            position,
            *spikes,
            environment,
            disable_progress_bar=True,
            **params,
        )
        extra = {}
    else:
        record = _CLUSTERLESS_ALGORITHMS[algorithm]
        fit, predict = record.fit, record.predict
        spikes = (data["electrode_times"], data["electrode_marks"])
        encoding = fit(
            data["time"],
            position,
            *spikes,
            environment,
            disable_progress_bar=True,
            **params,
        )
        extra = {
            "mark_reference": training_mark_references(
                data["time"],
                *spikes,
                record.mark_reference_scale(**params),
                position=position,
            )
        }
    log_likelihood = predict(
        position_time=data["time"],
        position=position,
        spike_times=spikes[0],
        **({"spike_waveform_features": spikes[1]} if len(spikes) > 1 else {}),
        time_edges=data["time_edges"],
        is_local=False,
        **{**encoding, **extra, "disable_progress_bar": True},
    )
    return encoding, np.asarray(log_likelihood)


# EM iterations amplify the inputs' rounding past the float32 bound, and EM can
# take another path on another platform (about 70 times the measured gap).
GMM_EM_PATH_TOLERANCE = {"rtol": 5e-4, "atol": 0.0}


@pytest.mark.parametrize(
    ("algorithm", "fitted_key", "occupancy_key"),
    [
        ("sorted_spikes_kde", "place_fields", "occupancy"),
        ("clusterless_kde", "summed_ground_process_intensity", "occupancy"),
        ("clusterless_gmm", "summed_ground_process_intensity", "log_occupancy"),
    ],
)
def test_two_dimensional_fit_on_graph_equals_linear_fit(
    algorithm, fitted_key, occupancy_key, corner_track
):
    from_xy, xy_log_likelihood = _fit_and_predict(
        algorithm, corner_track, corner_track["graph_environment"], corner_track["xy"]
    )
    from_linear, linear_log_likelihood = _fit_and_predict(
        algorithm,
        corner_track,
        corner_track["linear_environment"],
        corner_track["linear"],
    )
    # The KDE fits are bit-identical. The GMM fits are not: the two inputs gave
    # log likelihoods and ground-process intensities up to 7.2e-6 apart
    # (relative) and log occupancies 1.5e-6 apart (measured; refitting the same
    # input is bit-identical, as the GMM seed is fixed). A linearization error
    # moves these quantities by O(1).
    tolerance = GMM_EM_PATH_TOLERANCE if algorithm == "clusterless_gmm" else EXACT
    np.testing.assert_allclose(
        np.asarray(from_xy[occupancy_key]),
        np.asarray(from_linear[occupancy_key]),
        **tolerance,
    )
    np.testing.assert_allclose(
        np.asarray(from_xy[fitted_key]),
        np.asarray(from_linear[fitted_key]),
        **tolerance,
    )
    np.testing.assert_allclose(xy_log_likelihood, linear_log_likelihood, **tolerance)
    # Non-trivial: the reference varies along the track.
    fitted = np.asarray(from_linear[fitted_key])
    assert np.ptp(fitted) > 0.5 * fitted.mean()


def _fits_without_and_with_a_gap(algorithm, nodes, edge_order):
    """Interior place fields and Local log likelihood of one cell, for a layout
    without gaps and one with 15 cm gaps.

    Node 1 is the junction of three arms. The animal waits just past the wells,
    where its samples project onto the very ends of the arms, and the cell
    fires at well 2.
    """
    nodes = np.asarray(nodes, dtype=float)
    graph = nx.Graph()
    for node, place in enumerate(nodes):
        graph.add_node(node, pos=tuple(place))
    for edge_id, (a, b) in enumerate(edge_order):
        length = float(np.linalg.norm(nodes[a] - nodes[b]))
        graph.add_edge(a, b, distance=length, edge_id=edge_id)

    rng = np.random.default_rng(0)
    junction, arms = nodes[1], nodes[[0, 2, 3]] - nodes[1]
    lengths = np.linalg.norm(arms, axis=1, keepdims=True)
    wait_0, wait_2, wait_3 = junction + arms * (1.0 + 1.5 / lengths)
    stops = [wait_0, junction, wait_2, wait_2, junction, wait_3, wait_3, junction]
    lap = np.concatenate([np.linspace(a, b, 300) for a, b in pairwise(stops)])
    position = np.tile(lap, (6, 1)) + rng.normal(0.0, 0.4, (6 * len(lap), 2))
    time = np.arange(len(position)) * 0.01
    distance_to_well = np.linalg.norm(position - nodes[2], axis=1)
    rate = 25.0 * np.exp(-0.5 * (distance_to_well / 8.0) ** 2)
    spikes = time[rng.random(time.size) < rate * 0.01]

    likelihood = _SORTED_SPIKES_ALGORITHMS[algorithm]
    results = []
    for edge_spacing in (0.0, 15.0):
        environment = Environment(
            place_bin_size=2.0,
            track_graph=graph,
            edge_order=edge_order,
            edge_spacing=edge_spacing,
        ).fit_place_grid()
        encoding = likelihood.fit(
            time, position, [spikes], environment, disable_progress_bar=True
        )
        local = likelihood.predict(
            position_time=time,
            position=position,
            spike_times=[spikes],
            time_edges=np.arange(0.0, 20.0, 0.02),
            is_local=True,
            **{**encoding, "disable_progress_bar": True},
        )
        is_interior = environment.is_track_interior_flat_
        results.append(
            (np.asarray(encoding["place_fields"])[0, is_interior], np.asarray(local))
        )
    return results


@pytest.mark.parametrize(
    "edge_order",
    [[(0, 1), (1, 2), (1, 3)], [(0, 1), (1, 2), (3, 1)]],
    ids=["well before junction", "well before well"],
)
@pytest.mark.parametrize(
    "algorithm", ["sorted_spikes_diffusion", "sorted_spikes_mrf", "sorted_spikes_glm"]
)
def test_place_fields_do_not_need_a_gap_between_arms(algorithm, edge_order):
    """These fits smooth along the track, so a gap between arms that are only
    neighbors in the 1-D layout does not change their place fields, nor the
    rate a Local likelihood reads at the end of an arm."""
    nodes = [(0.0, 0.0), (40.0, 0.0), (70.0, 30.0), (70.0, -30.0)]
    (field, local), (gap_field, gap_local) = _fits_without_and_with_a_gap(
        algorithm, nodes, edge_order
    )
    assert gap_field.max() > 15.0
    np.testing.assert_allclose(field, gap_field, atol=GAP_FIELD_ATOL_HZ)
    np.testing.assert_allclose(local, gap_local, atol=GAP_LOG_LIKELIHOOD_ATOL)


def test_glm_place_fields_do_not_need_a_gap_where_arms_end_on_a_fitting_cell():
    """On this T track the arm length is a whole number of the GLM's fitting
    cells, so a sample kept just short of the arm's end, to be binned on that
    arm, must still fall in the cell that starts at the end."""
    nodes = [(0.0, 0.0), (50.0, 0.0), (100.0, 0.0), (50.0, 50.0)]
    (field, _), (gap_field, _) = _fits_without_and_with_a_gap(
        "sorted_spikes_glm", nodes, [(0, 1), (1, 2), (1, 3)]
    )
    np.testing.assert_allclose(field, gap_field, **REGROUPED_FLOAT32)


@pytest.mark.parametrize("node_type", [np.float32, np.float64])
@pytest.mark.parametrize("edge_spacing", [0.0, 7.3, 15.0])
@pytest.mark.parametrize("stem", [(50.0, 0.0), (30.0, 55.0), (55.0, 30.0)])
def test_glm_fitting_cells_do_not_depend_on_where_the_layout_puts_an_arm(
    stem, edge_spacing, node_type
):
    """Samples at the wells of two 30 cm arms, a whole number of fitting cells
    long, start a cell of their own. Subtracting the arm's linear start from
    the well's can round to just under 30."""
    junction = np.array(stem)
    wells = junction + 30.0 * np.eye(2)
    edge_order = [(0, 1), (1, 2), (1, 3)]
    environment = Environment(
        place_bin_size=2.0,
        track_graph=make_track_graph(
            np.array([(0.0, 0.0), stem, *wells], node_type), edge_order
        ),
        edge_order=edge_order,
        edge_spacing=edge_spacing,
    ).fit_place_grid()
    just_before = wells - 0.01 * (wells - junction) / 30.0
    points = np.concatenate([wells, just_before])

    prepared = prepare_rate_map_basis(
        environment,
        environment.place_bin_edges_,
        environment.place_bin_centers_[environment.is_track_interior_flat_],
        environment.decoding_position(points),
        np.ones(len(points)),
        emission_knot_spacing=7.0,
    )

    assert len(np.unique(prepared.sample_cells)) == 4
