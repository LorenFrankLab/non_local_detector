"""Environment.decoding_position maps points into the place grid's coordinates."""

import networkx as nx
import numpy as np
import pytest
from track_linearization import get_linearized_position

from non_local_detector.continuous_state_transitions import (
    EmpiricalMovement,
    TransitionContext,
)
from non_local_detector.environment import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common import (
    get_position_at_electrode_spike_times,
    get_position_at_time,
)


@pytest.fixture
def track_environment():
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(10.0, 0.0))
    graph.add_node(2, pos=(10.0, 8.0))
    graph.add_edge(0, 1, distance=10.0, edge_id=0)
    graph.add_edge(1, 2, distance=8.0, edge_id=1)
    return Environment(
        place_bin_size=1.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=2.0,
    ).fit_place_grid()


@pytest.fixture
def points():
    along = np.linspace(0.0, 18.0, 50)
    return np.where(
        along[:, None] < 10.0,
        np.column_stack([along, np.zeros_like(along)]),
        np.column_stack([np.full_like(along, 10.0), along - 10.0]),
    )


def test_track_graph_linearizes_multi_dimensional_points(track_environment, points):
    expected = get_linearized_position(
        points,
        track_environment.track_graph,
        edge_order=track_environment.edge_order,
        edge_spacing=track_environment.edge_spacing,
    ).linear_position.to_numpy()

    result = track_environment.decoding_position(points)

    assert result.shape == (len(points), 1)
    np.testing.assert_array_equal(result[:, 0], expected)


@pytest.mark.parametrize("shape", [(50, 1), (50,)])
def test_track_graph_returns_already_linear_points_unchanged(track_environment, shape):
    linear = np.linspace(0.0, 20.0, 50).reshape(shape)

    assert track_environment.decoding_position(linear) is linear


def test_track_graph_empty_points_give_one_column(track_environment):
    result = track_environment.decoding_position(np.empty((0, 2)))

    assert result.shape == (0, 1)
    assert result.dtype == np.float64


@pytest.mark.parametrize("n_points", [0, 50])
def test_without_track_graph_points_are_unchanged(points, n_points):
    environment = Environment(place_bin_size=2.0).fit_place_grid(points)
    sample = points[:n_points]

    assert environment.decoding_position(sample) is sample


# Callers that read position in the grid's coordinates follow the same rule: on
# a track graph, one-column position is already linear.


def test_position_at_time_keeps_prelinearized_track_position(track_environment, points):
    """Interpolating linear position at its own sample times returns it as is."""
    time = np.arange(len(points)) / 50.0
    linear = track_environment.decoding_position(points)

    result = get_position_at_time(time, linear, time, track_environment)

    np.testing.assert_allclose(result, linear, rtol=0, atol=1e-12)


def test_empirical_movement_prelinearized_matches_raw_track_position(
    track_environment, points
):
    raw = EmpiricalMovement().make_state_transition(
        (track_environment,), TransitionContext(position=points)
    )
    prelinearized = EmpiricalMovement().make_state_transition(
        (track_environment,),
        TransitionContext(position=track_environment.decoding_position(points)),
    )

    np.testing.assert_array_equal(prelinearized, raw)


def test_empirical_movement_without_samples_is_refused_as_on_an_open_field(
    track_environment, points
):
    """No samples in the selection reach the check, whatever the grid."""
    open_field = Environment(place_bin_size=2.0).fit_place_grid(points)
    context = TransitionContext(
        position=points, encoding_group_labels=np.zeros(len(points))
    )

    for environment in (track_environment, open_field):
        with pytest.raises(ValidationError, match="no two consecutive"):
            EmpiricalMovement(encoding_group=1).make_state_transition(
                (environment,), context
            )


_ELECTRODE_SPIKE_TIMES = {
    # Spikes before, inside and after the tracking, an electrode without
    # spikes, and float32 next to float64 spike times.
    "mixed": [
        np.array([-0.05, 0.13, 0.41, 0.77, 1.02]),
        np.empty(0),
        np.array([0.2, 0.5, 0.95], dtype=np.float32),
        np.array([0.1]),
    ],
    "one electrode": [np.array([0.13, 0.41, 0.77])],
    "no spikes": [np.empty(0), np.empty(0, dtype=np.float32)],
}


@pytest.mark.parametrize("on_track_graph", [True, False])
@pytest.mark.parametrize("electrodes", list(_ELECTRODE_SPIKE_TIMES))
def test_position_at_electrode_spike_times_matches_each_electrode(
    track_environment, points, on_track_graph, electrodes
):
    """One interpolation for every electrode equals one call per electrode."""
    environment = (
        track_environment
        if on_track_graph
        else Environment(place_bin_size=2.0).fit_place_grid(points)
    )
    time = np.arange(len(points)) / 50.0
    electrode_spike_times = _ELECTRODE_SPIKE_TIMES[electrodes]

    result = get_position_at_electrode_spike_times(
        time, points, electrode_spike_times, environment
    )

    assert len(result) == len(electrode_spike_times)
    for positions, spike_times in zip(result, electrode_spike_times, strict=True):
        expected = get_position_at_time(time, points, spike_times, environment)
        assert positions.shape == expected.shape
        assert positions.dtype == expected.dtype
        np.testing.assert_array_equal(positions, expected)


def test_position_at_electrode_spike_times_without_electrodes(
    track_environment, points
):
    time = np.arange(len(points)) / 50.0

    assert (
        get_position_at_electrode_spike_times(time, points, [], track_environment) == []
    )
