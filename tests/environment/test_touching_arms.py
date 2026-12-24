"""Arms that touch in the 1-D layout must meet on the track.

Consecutive edges of ``edge_order`` without a gap share a linear position. If
the first ends at another node than the next starts at (a well and a junction,
say), two places have the same coordinate and no likelihood can tell samples
there apart, so a new grid is refused.
"""

import warnings
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest
from track_linearization import make_track_graph

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ConfigurationError, ParameterWarning

NODES = [(0.0, 0.0), (40.0, 0.0), (70.0, 30.0), (70.0, -30.0)]
EDGES = [(0, 1), (1, 2), (1, 3)]
PLACE_BIN_SIZE = 4.0
# A sample's distance to the bin it falls in, against the nearest bin's: near
# the junction two bins can be almost as near. Up to 3.7% farther measured.
NEAREST_BIN_DISTANCE_RTOL = 0.1


def _environment(edge_order, edge_spacing, node_type=float, scale=1):
    track_graph = make_track_graph(scale * np.array(NODES, node_type), EDGES)
    # Only the part of the track that ``edge_order`` lays out.
    track_graph = nx.Graph(track_graph.edge_subgraph(edge_order))
    return Environment(
        environment_name="track",
        track_graph=track_graph,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
        place_bin_size=PLACE_BIN_SIZE,
    )


def _fit_without_warnings(environment):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return environment.fit_place_grid()


@pytest.mark.parametrize(
    ("edge_order", "edge_spacing"),
    [
        ([(0, 1), (1, 2)], 0.0),
        ([(2, 1), (1, 0)], 0.0),
        ([(2, 1), (1, 3)], 0.0),
        ([(0, 1), (2, 1)], 15.0),
        ([(1, 2), (1, 3)], 15.0),
        ([(0, 1), (1, 2), (1, 3)], [0.0, 15.0]),
        ([(0, 1), (1, 2), (1, 3)], np.array([0.0, PLACE_BIN_SIZE])),
        ([(0, 1)], 0.0),
    ],
    ids=str,
)
def test_edges_that_meet_or_have_a_gap_are_accepted(edge_order, edge_spacing):
    assert _fit_without_warnings(_environment(edge_order, edge_spacing)).place_grid_


@pytest.mark.parametrize(
    ("edge_order", "edge_spacing", "touching"),
    [
        # Both share a junction, but not at the ends that touch.
        ([(0, 1), (2, 1)], 0.0, "(0, 1) and (2, 1)"),
        ([(1, 2), (1, 3)], 0.0, "(1, 2) and (1, 3)"),
        ([(0, 1), (1, 2), (1, 3)], [15.0, 0.0], "(1, 2) and (1, 3)"),
        (np.array([(1, 2), (1, 3)]), (0,), "(1, 2) and (1, 3)"),
    ],
    ids=str,
)
def test_touching_edges_that_do_not_meet_are_refused(
    edge_order, edge_spacing, touching
):
    environment = _environment([tuple(edge) for edge in edge_order], edge_spacing)
    environment.edge_order = edge_order

    with pytest.raises(ConfigurationError) as error:
        environment.fit_place_grid()

    message = str(error.value)
    assert touching in message
    assert "'track'" in message
    assert "edge_spacing" in message


def test_the_suggested_spacing_has_a_gap_only_where_it_is_needed():
    """Gaps already given stay, unless they are too small to be one."""
    for given, suggested in ((0.0, "0.0"), (3.0, "3.0"), (1e-9, "0.0")):
        environment = _environment([(0, 1), (1, 2), (1, 3)], [given, 0.0])
        with pytest.raises(ConfigurationError) as error:
            environment.fit_place_grid()
        assert f"edge_spacing=[{suggested}, gap]" in str(error.value)


@pytest.mark.parametrize("node_type", [np.float32, np.float64])
@pytest.mark.parametrize("edge_spacing", [1e-12, 1e-9, 1e-8, 1.1e-8, 1e-7])
def test_a_gap_that_rounding_or_merged_bin_edges_would_close_is_none(
    edge_spacing, node_type
):
    """Bin edges within 1e-8 are merged, and float32 positions along the track
    are further apart than any of these gaps."""
    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        _environment(
            [(0, 1), (1, 2), (1, 3)], [0.0, edge_spacing], node_type
        ).fit_place_grid()


def test_a_gap_below_the_resolution_of_the_layout_is_none():
    """Float32 positions 1000 along the track are 6e-5 apart, so the end of one
    edge and the start of the next are equal."""
    edge_order = [(0, 1), (1, 2), (1, 3)]
    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        _environment(edge_order, [0.0, 1e-5], np.float32, scale=25).fit_place_grid()
    with pytest.warns(ParameterWarning, match="narrower"):
        _environment(edge_order, [0.0, 1e-5], np.float64, scale=25).fit_place_grid()


def test_a_refused_layout_leaves_the_fitted_grid():
    environment = _environment([(0, 1), (1, 2), (1, 3)], [0.0, 15.0]).fit_place_grid()
    grid = environment.place_grid_

    environment.edge_spacing = 0.0
    with pytest.raises(ConfigurationError, match="edge_spacing"):
        environment.fit_place_grid()

    environment.edge_spacing = [0.0, 15.0]
    assert environment.place_grid_ is grid


@pytest.mark.parametrize("gap", [0.1, 0.9 * PLACE_BIN_SIZE])
def test_a_gap_narrower_than_a_bin_warns(gap):
    with pytest.warns(ParameterWarning, match=r"\(1, 2\) and \(1, 3\).*narrower"):
        _environment([(0, 1), (1, 2), (1, 3)], [0.0, gap]).fit_place_grid()


def test_a_narrow_gap_between_edges_that_meet_does_not_warn():
    _fit_without_warnings(_environment([(0, 1), (1, 2), (1, 3)], [1.5, 15.0]))


@pytest.mark.parametrize("gap", [PLACE_BIN_SIZE, 15.0])
@pytest.mark.parametrize(
    "edge_order",
    [
        [(0, 1), (1, 2), (1, 3)],
        [(0, 1), (2, 1), (1, 3)],
        [(1, 0), (1, 2), (3, 1)],
        [(3, 1), (0, 1), (2, 1)],
    ],
    ids=str,
)
def test_samples_at_the_ends_of_an_arm_are_binned_there(edge_order, gap):
    """With a gap wherever neighbors do not meet, a sample at a well (or
    projected onto it from beyond) or at the junction is binned at the nearest
    place on the track."""
    edge_spacing = [
        0.0 if edge[1] == following[0] else gap
        for edge, following in pairwise(edge_order)
    ]
    environment = _fit_without_warnings(_environment(edge_order, edge_spacing))
    nodes = np.asarray(NODES)
    beyond_wells = nodes[[0, 2, 3]] + [[-2.0, 0.0], [1.5, 1.5], [1.5, -1.5]]
    points = np.concatenate([nodes, beyond_wells])

    bins = environment.get_bin_ind(environment.decoding_position(points))

    centers = environment.place_bin_centers_nodes_df_[["x_position", "y_position"]]
    distance = np.linalg.norm(points[:, None] - centers.to_numpy()[None], axis=-1)
    np.testing.assert_allclose(
        distance[np.arange(len(points)), bins],
        np.nanmin(distance, axis=1),
        rtol=NEAREST_BIN_DISTANCE_RTOL,
    )
