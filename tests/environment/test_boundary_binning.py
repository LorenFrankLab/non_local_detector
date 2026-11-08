"""Positions at the edges of the grid land in the bin that contains them.

Reward wells sit at walls and track ends, so many samples fall exactly on the
outermost bin edge (clipped tracking, or projection onto a track end). These
tests pin down where such samples are binned and counted.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.exceptions import ParameterWarning

pytestmark = pytest.mark.unit


def _t_maze(right_arm_from_well: bool, *, quiet: bool = True) -> Environment:
    """Fit a T-maze of a 50 cm stem and two 30 cm arms with 2 cm bins.

    The stem runs from node 0 to the junction (node 1); the left arm ends at
    the well at node 2 and the right arm at the well at node 3. With zero
    edge spacing the left arm covers linear positions 50-80 and the right arm
    80-110, so the end of the left arm and the start of the right arm share
    linear position 80 although the two points are 60 cm apart. When
    ``right_arm_from_well`` the right arm is laid out from its well, so both
    wells are at linear position 80. ``quiet`` silences the warning about
    that zero spacing.
    """
    graph = nx.Graph()
    for node, pos in enumerate([(0.0, 0.0), (0.0, 50.0), (-30.0, 50.0), (30.0, 50.0)]):
        graph.add_node(node, pos=pos)
    for edge_id, (u, v) in enumerate([(0, 1), (1, 2), (1, 3)]):
        distance = float(
            np.linalg.norm(np.subtract(graph.nodes[u]["pos"], graph.nodes[v]["pos"]))
        )
        graph.add_edge(u, v, distance=distance, edge_id=edge_id)
    right_arm = (3, 1) if right_arm_from_well else (1, 3)
    environment = Environment(
        place_bin_size=2.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2), right_arm],
        edge_spacing=0.0,
    )
    with warnings.catch_warnings():
        if quiet:
            warnings.simplefilter("ignore", ParameterWarning)
        return environment.fit_place_grid()


@pytest.mark.parametrize("right_arm_from_well", [False, True])
def test_well_positions_bin_onto_their_own_arm(right_arm_from_well):
    """Tracking at or past a well bins to the well's own arm.

    Positions past a well project onto the arm's end node, at the linear
    position where the next arm in ``edge_order`` starts. They must land in
    the arm's terminal bin, not in the next arm's first bin 60 cm away.
    """
    env = _t_maze(right_arm_from_well)
    past = np.linspace(0.0, 5.0, 11)
    left_well = np.column_stack([-30.0 - past, np.full_like(past, 50.0)])
    right_well = np.column_stack([30.0 + past, np.full_like(past, 50.0)])

    left_bins = env.get_bin_ind(env.decoding_position(left_well))
    right_bins = env.get_bin_ind(env.decoding_position(right_well))

    centers = env.place_bin_centers_[:, 0]
    # Left arm bins are centered at 51, ..., 79; right arm bins at 81, ..., 109.
    np.testing.assert_array_equal(centers[left_bins], 79.0)
    expected_right = 81.0 if right_arm_from_well else 109.0
    np.testing.assert_array_equal(centers[right_bins], expected_right)


@pytest.mark.parametrize("n_dims", [1, 2])
def test_samples_on_bin_edges_bin_to_the_right_except_at_the_maximum(n_dims):
    """A sample on an interior edge goes to the bin it starts; the maximum
    goes to the last bin, as ``np.histogram`` counts them."""
    edges = np.arange(0.0, 101.0, 10.0)
    if n_dims == 1:
        position = edges[:, np.newaxis]
    else:
        position = np.column_stack([edges, np.linspace(0.0, 20.0, edges.size)])
    env = Environment(place_bin_size=10.0, infer_track_interior=False).fit_place_grid(
        position
    )

    bins = env.get_bin_ind(position)

    expected_x_bin = np.minimum(np.searchsorted(edges, edges, side="right") - 1, 9)
    x_centers = env.place_bin_centers_[bins, 0]
    np.testing.assert_array_equal(x_centers, edges[expected_x_bin] + 5.0)


def test_max_wall_samples_count_toward_the_interior_like_min_wall_samples():
    """Clipped tracking at both walls makes both outermost columns interior.

    Samples exactly at the maximum wall are binned into the last column by
    ``get_bin_ind``; the occupancy that infers the interior must count them
    there too, as it does samples at the minimum wall.
    """
    rng = np.random.default_rng(0)
    bulk = np.column_stack(
        [rng.uniform(10.0, 90.0, 4000), rng.uniform(0.0, 50.0, 4000)]
    )
    wall_y = rng.uniform(0.0, 50.0, 200)
    at_min = np.column_stack([np.zeros(200), wall_y])
    at_max = np.column_stack([np.full(200, 100.0), wall_y])
    env = Environment(place_bin_size=10.0).fit_place_grid(
        np.concatenate([bulk, at_min, at_max])
    )

    interior = env.is_track_interior_
    real = interior[1:-1, 1:-1]
    assert real[0].all(), "min-wall column should be interior"
    assert real[-1].all(), "max-wall column should be interior"
    np.testing.assert_array_equal(real, real[::-1])


def test_dilated_interior_excludes_padding_bins_on_both_sides():
    """Dilation does not extend the interior into the padding bins of get_grid."""
    rng = np.random.default_rng(1)
    position = rng.uniform([0.0, 0.0], [100.0, 50.0], size=(5000, 2))
    env = Environment(place_bin_size=10.0, dilate=True).fit_place_grid(position)

    interior = env.is_track_interior_
    for axis in range(2):
        assert not interior.take(0, axis=axis).any()
        assert not interior.take(-1, axis=axis).any()
    assert interior[1:-1, 1:-1].all()


def test_zero_spacing_between_edges_that_do_not_meet_warns():
    """The end of the left arm and the start of the right arm share linear
    position 80 although they are 60 cm apart on the track."""
    with pytest.warns(ParameterWarning, match=r"\(1, 2\) and \(1, 3\)"):
        _t_maze(right_arm_from_well=False, quiet=False)


@pytest.mark.parametrize(
    ("edge_order", "edge_spacing"),
    [
        ([(0, 1), (1, 2)], 0.0),  # consecutive edges meet at node 1
        ([(0, 1), (2, 3)], 10.0),  # disjoint edges, separated by a gap
    ],
)
def test_zero_spacing_warning_needs_disjoint_ends(edge_order, edge_spacing):
    graph = nx.Graph()
    for node in sorted({node for edge in edge_order for node in edge}):
        graph.add_node(node, pos=(10.0 * node, 0.0))
    for edge_id, (u, v) in enumerate(edge_order):
        graph.add_edge(u, v, distance=10.0, edge_id=edge_id)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ParameterWarning)
        Environment(
            place_bin_size=2.0,
            track_graph=graph,
            edge_order=edge_order,
            edge_spacing=edge_spacing,
        ).fit_place_grid()
