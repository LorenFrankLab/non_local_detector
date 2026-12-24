"""Arms that touch in the 1-D layout must meet on the track.

Consecutive edges of ``edge_order`` without a gap share a linear position. If
the first ends at another node than the next starts at (a well and a junction,
say), two places have the same coordinate and no likelihood can tell samples
there apart, so a new grid is refused.
"""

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
    track_graph = nx.Graph(track_graph.edge_subgraph(map(tuple, edge_order)))
    return Environment(
        environment_name="track",
        track_graph=track_graph,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
        place_bin_size=PLACE_BIN_SIZE,
    )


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
    """And give no warning: warnings are errors in this suite."""
    assert _environment(edge_order, edge_spacing).fit_place_grid().place_grid_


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
    environment = _environment(edge_order, edge_spacing)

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
@pytest.mark.parametrize("edge_spacing", [1e-8, 0.009 * PLACE_BIN_SIZE])
def test_a_gap_that_rounding_or_merged_bin_edges_would_close_is_none(
    edge_spacing, node_type
):
    """A gap under 1% of a bin."""
    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        _environment(
            [(0, 1), (1, 2), (1, 3)], [0.0, edge_spacing], node_type
        ).fit_place_grid()


def test_a_gap_closed_by_the_rounding_of_a_stored_length_is_none():
    """The end of the first edge is where decoding projects a sample onto it, in
    float64. Its stored float32 length is 3.7e-6 less than the distance between
    its nodes, more than the gap, so both wells had one position and one bin."""
    nodes = np.array([(0, 0), (26.8, 4.6), (0, 28)], dtype=np.float32)
    edges = [(0, 1), (2, 0)]
    environment = Environment(
        track_graph=make_track_graph(nodes, edges),
        edge_order=edges,
        edge_spacing=2e-6,
        place_bin_size=PLACE_BIN_SIZE,
    )

    with pytest.raises(ConfigurationError, match=r"\(0, 1\) and \(2, 0\)"):
        environment.fit_place_grid()


def test_a_gap_closed_by_a_length_stored_too_short_is_none():
    """The edge of 40 is stored as 36, so the next starts at its end despite the
    gap of 4."""
    environment = _environment([(1, 0), (1, 2), (1, 3)], [4.0, 15.0])
    environment.track_graph.edges[1, 0]["distance"] = 36.0

    with pytest.raises(ConfigurationError, match=r"\(1, 0\) and \(1, 2\)") as error:
        environment.fit_place_grid()
    assert "'distance'" in str(error.value)


@pytest.mark.filterwarnings(
    "ignore:Environment 'track'. edges:non_local_detector.exceptions.ParameterWarning"
)
@pytest.mark.parametrize("node_type", [np.float32, np.float64])
def test_accepted_gaps_keep_the_wells_apart(node_type):
    """Random pairs of arms with gaps around the narrowest accepted one: the
    grid has one bin off the track, between them, and where the second arm's bins are no narrower, a sample at the
    end of the first is binned on the first."""
    rng = np.random.default_rng(0)
    n_accepted = n_refused = 0
    for _ in range(300):
        # At least 90 degrees apart, so a sample beyond one well is not nearest
        # to the other arm.
        angle = rng.uniform(0, 2 * np.pi) + np.array([0, rng.uniform(0.5, 1.5) * np.pi])
        length = 10 ** rng.uniform(1, 3) * rng.uniform(0.3, 1, 2)
        nodes = np.zeros((3, 2), node_type)
        nodes[1:] = (length * [np.cos(angle), np.sin(angle)]).T
        edges = [(0, 1), (0, 2)]
        track_graph = make_track_graph(nodes, edges)
        edge_order = [edges[0], edges[1][:: rng.choice([1, -1])]]
        lengths = [track_graph.edges[edge]["distance"] for edge in edges]
        place_bin_size = float(max(lengths)) / 10
        environment = Environment(
            environment_name="track",
            track_graph=track_graph,
            edge_order=edge_order,
            edge_spacing=place_bin_size * rng.uniform(0.0, 0.03),
            place_bin_size=place_bin_size,
        )
        try:
            environment.fit_place_grid()
        except ConfigurationError:
            n_refused += 1
            continue
        n_accepted += 1
        # From beyond the end of the first arm: clipped to it.
        beyond = (2 * nodes[1].astype(float) - nodes[0])[None]
        bin_ind = environment.get_bin_ind(environment.decoding_position(beyond))
        centers = environment.place_bin_centers_nodes_df_
        interior = environment.is_track_interior_
        assert (~interior).sum() == 1
        np.testing.assert_array_equal(centers.edge_id >= 0, interior)
        width = {
            edge_id: length / (centers.edge_id == edge_id).sum()
            for edge_id, length in enumerate(lengths)
        }
        if width[1] >= width[0]:
            assert centers.edge_id.to_numpy()[bin_ind] == 0
    assert n_accepted > 50
    assert n_refused > 50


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
    _environment([(0, 1), (1, 2), (1, 3)], [1.5, 15.0]).fit_place_grid()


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
    environment = _environment(edge_order, edge_spacing).fit_place_grid()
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
