"""Positions at the edges of the grid land in the bin that contains them.

Reward wells sit at walls and track ends, so many samples fall exactly on the
outermost bin edge (clipped tracking, or projection onto a track end). These
tests pin down where such samples are binned and counted.
"""

import numpy as np
import pytest
from track_linearization import get_linearized_position, make_track_graph

from non_local_detector.analysis.distance2D import get_2D_distance
from non_local_detector.environment import (
    Environment,
    get_track_interior,
    make_nD_track_graph_from_environment,
)
from non_local_detector.exceptions import ParameterWarning, ValidationError
from non_local_detector.likelihoods.sorted_spikes_glm import make_track_graph_basis
from tests.conftest import FLOAT64_ROUNDING

# For tracks stored with edge distances that are not those between their nodes.
inexact_edge_lengths = pytest.mark.filterwarnings(
    "ignore:The stored 'distance' of the track graph's edges differs:"
    "non_local_detector.exceptions.ParameterWarning"
)
# A sample's distance to the bin it falls in, against the nearest bin's: near
# the junction two bins can be almost as near. Up to 3.7% farther measured.
NEAREST_BIN_DISTANCE_RTOL = 0.1
# Centers of the bins at the wells of a 50 cm arm, against those of 2 cm bins:
# the arm's 26 bins of 1.92 cm put them 0.04 cm off.
WELL_BIN_CENTER_ATOL_CM = 0.1


@pytest.mark.parametrize("n_dims", [1, 2])
def test_samples_on_bin_edges_bin_to_the_right_except_at_the_maximum(n_dims):
    """A sample on an interior edge goes to the bin it starts; the maximum
    goes to the last bin, as ``np.histogram`` counts them."""
    edges = np.arange(0.0, 101.0, 10.0)
    if n_dims == 1:
        position = edges[:, np.newaxis]
    else:
        position = np.column_stack([edges, np.linspace(0.0, 20.0, edges.size)])
    # Every bin interior, so no sample is snapped: the bins are the raw rule's.
    env = Environment(place_bin_size=10.0).fit_place_grid(
        position, infer_track_interior=False
    )

    bins = env.get_bin_ind(position)

    expected_x_bin = np.minimum(np.searchsorted(edges, edges, side="right") - 1, 9)
    x_centers = env.place_bin_centers_[bins, 0]
    np.testing.assert_array_equal(x_centers, edges[expected_x_bin] + 5.0)


def test_track_graph_positions_on_bin_edges_bin_to_the_right_except_at_the_end():
    """A linear position on a bin edge goes to the bin it starts, including
    the edge before the last bin; the track's end goes to the last bin."""
    track_graph = make_track_graph([(0, 0), (10, 0), (20, 0)], [(0, 1), (1, 2)])
    env = Environment(
        track_graph=track_graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
        place_bin_size=2.0,
    ).fit_place_grid()
    edges = env.edges_[0]

    bins = env.get_bin_ind(edges[:, np.newaxis])

    n_bins = edges.size - 1
    np.testing.assert_array_equal(
        bins, np.minimum(np.searchsorted(edges, edges, side="right") - 1, n_bins - 1)
    )


Y_TRACK_NODES = [(0.0, 0.0), (40.0, 0.0), (70.0, 30.0), (70.0, -30.0)]
Y_TRACK_LAYOUTS = {
    "well before junction": [(0, 1), (1, 2), (1, 3)],
    "well before well": [(0, 1), (1, 2), (3, 1)],
    "junction before well": [(1, 0), (2, 1), (3, 1)],
    "every pair of ends apart": [(1, 0), (1, 2), (1, 3)],
    "not in the graph's order": [(3, 1), (1, 0), (2, 1)],
}


def _y_track(edge_order, edge_spacing, graph_edges=((0, 1), (1, 2), (1, 3))):
    return Environment(
        track_graph=make_track_graph(
            Y_TRACK_NODES[: len(graph_edges) + 1], list(graph_edges)
        ),
        edge_order=edge_order,
        edge_spacing=edge_spacing,
        place_bin_size=4.0,
    ).fit_place_grid()


@pytest.mark.parametrize("edge_spacing", [0.0, 15.0, [0.0, 15.0], [15.0, 0.0]])
@pytest.mark.parametrize(
    "graph_edges",
    [((0, 1), (1, 2), (1, 3)), ((1, 0), (2, 1), (3, 1))],
    ids=["edges outward", "edges inward"],
)
@pytest.mark.parametrize(
    "edge_order", Y_TRACK_LAYOUTS.values(), ids=list(Y_TRACK_LAYOUTS)
)
def test_samples_at_the_ends_of_an_arm_stay_on_that_arm(
    edge_order, graph_edges, edge_spacing
):
    """A sample at a well, or at the junction end of an arm, is binned at the
    nearest place on the track, whichever arm follows in the 1-D layout and
    with or without a gap between them."""
    env = _y_track(edge_order, edge_spacing, graph_edges)
    nodes = np.asarray(Y_TRACK_NODES)
    beyond_wells = nodes[[0, 2, 3]] + [[-2.0, 0.0], [1.5, 1.5], [1.5, -1.5]]
    points = np.concatenate([nodes, beyond_wells])

    bins = env.get_bin_ind(env.decoding_position(points))

    centers = env.place_bin_centers_nodes_df_.loc[:, ["x_position", "y_position"]]
    distance = np.linalg.norm(points[:, None] - centers.to_numpy()[None], axis=-1)
    np.testing.assert_allclose(
        distance[np.arange(len(points)), bins],
        np.nanmin(distance, axis=1),
        rtol=NEAREST_BIN_DISTANCE_RTOL,
    )


@inexact_edge_lengths
@pytest.mark.parametrize("node_type", [np.float32, np.float64])
@pytest.mark.parametrize(
    "rounded",
    [
        np.float32,
        lambda length: round(float(length), 1),
        lambda length: 0.9 * length,
        lambda length: 1.1 * length,
    ],
    ids=["f4", "0.1", "short", "long"],
)
@pytest.mark.parametrize(
    "edge_order", Y_TRACK_LAYOUTS.values(), ids=list(Y_TRACK_LAYOUTS)
)
def test_arm_ends_stay_on_their_arm_with_rounded_edge_lengths(
    edge_order, rounded, node_type
):
    """A stored edge length is often rounded from the distance between its
    nodes, so that the bins of an edge end short of or past the start of the
    next. Without a gap the two are still one bin edge."""
    nodes = np.asarray(Y_TRACK_NODES, dtype=node_type) + node_type(0.1)
    track_graph = make_track_graph(nodes, [(0, 1), (1, 2), (1, 3)])
    for *_, data in track_graph.edges(data=True):
        data["distance"] = rounded(data["distance"])
    env = Environment(
        track_graph=track_graph,
        edge_order=edge_order,
        edge_spacing=0.0,
        place_bin_size=4.0,
    ).fit_place_grid()

    centers = env.place_bin_centers_nodes_df_.loc[:, ["x_position", "y_position"]]
    assert len(centers) == len(env.place_bin_centers_) == 2 * 11 + 10
    assert np.diff(env.edges_[0]).min() > 3.5
    points = nodes.astype(float)
    bins = env.get_bin_ind(env.decoding_position(points))
    distance = np.linalg.norm(points - centers.to_numpy()[bins], axis=1)
    assert distance.max() < 2.5


@inexact_edge_lengths
def test_an_edge_stored_shorter_than_its_gap_does_not_overlap_the_next():
    """The second edge is 40 long and stored as 30: laid out by that, the third
    would start 5 after it, inside it."""
    nodes = [(0.0, 0.0), (40.0, 0.0), (80.0, 0.0), (40.0, 40.0)]
    edges = [(0, 1), (1, 2), (1, 3)]
    track_graph = make_track_graph(nodes, edges)
    track_graph.edges[1, 2]["distance"] = 30.0
    env = Environment(
        track_graph=track_graph, edge_order=edges, edge_spacing=5.0, place_bin_size=4.0
    ).fit_place_grid()

    exact = Environment(
        track_graph=make_track_graph(nodes, edges),
        edge_order=edges,
        edge_spacing=5.0,
        place_bin_size=4.0,
    ).fit_place_grid()
    np.testing.assert_array_equal(env.edges_[0], exact.edges_[0])
    np.testing.assert_array_equal(env.is_track_interior_, exact.is_track_interior_)
    np.testing.assert_array_equal(
        env.decoding_position(np.asarray(nodes)),
        exact.decoding_position(np.asarray(nodes)),
    )


@pytest.mark.parametrize("node_type", [np.float32, np.float64])
@pytest.mark.parametrize(
    "edge_spacing", [0.0, [0.0, 1e-8], [0.0, 1.1e-8], 1e-6, 0.01, 0.5, 3.0], ids=str
)
def test_wells_stay_on_arms_of_unequal_bins_whatever_the_gap(edge_spacing, node_type):
    """The third arm's bins are narrower, so from inside a narrow gap its first
    bin center is nearer than the last one of the arm before."""
    nodes = np.array([(0, 0), (20, 0), (40, 0), (20, 21)], node_type)
    edges = [(0, 1), (1, 2), (1, 3)]
    env = Environment(
        track_graph=make_track_graph(nodes, edges),
        edge_order=edges,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    ).fit_place_grid()

    centers = env.place_bin_centers_nodes_df_.loc[:, ["x_position", "y_position"]]
    linear = env.decoding_position(nodes.astype(float))
    distance = np.linalg.norm(
        nodes - centers.to_numpy()[env.get_bin_ind(linear)], axis=1
    )
    assert distance.max() <= 1.0 + FLOAT64_ROUNDING["atol"]
    # The spline rate maps read the same arms.
    np.testing.assert_array_equal(
        make_track_graph_basis(env).edge_index(linear)[[0, 2, 3]], [0, 1, 2]
    )


@inexact_edge_lengths
@pytest.mark.parametrize("dtype", [float, np.float32])
@pytest.mark.parametrize("distance", [20.0, 20.01, 19.5])
@pytest.mark.parametrize(
    "edge_spacing",
    [1e-9, 1e-8, [0.0, 1e-9], [1e-9, 0.0], [1e-9, 15.0], [0.0, 1e-7], 0.5, 15.0],
    ids=str,
)
def test_the_gap_bins_are_those_between_bin_edges_that_were_not_merged(
    edge_spacing, distance, dtype
):
    """A gap too narrow for a bin of its own is none, and a stored distance may
    be short by the gap after it (19.5 with 0.5). Neither may cost the track a
    bin, nor put a well on another arm in the grid or the spline rate maps."""
    nodes = [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0), (20.0, 20.0)]
    edges = [(0, 1), (1, 2), (1, 3)]
    track_graph = make_track_graph(nodes, edges)
    for edge in edges:
        track_graph.edges[edge]["distance"] = dtype(distance)
    env = Environment(
        track_graph=track_graph,
        edge_order=edges,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    ).fit_place_grid()

    assert env.is_track_interior_.sum() == 3 * 10
    assert len(env.place_bin_centers_nodes_df_) == len(env.place_bin_centers_)
    centers = env.place_bin_centers_nodes_df_.loc[:, ["x_position", "y_position"]]
    bins = env.get_bin_ind(env.decoding_position(np.asarray(nodes)))
    distance_to_bin = np.linalg.norm(nodes - centers.to_numpy()[bins], axis=1)
    np.testing.assert_allclose(distance_to_bin, 1.0, **FLOAT64_ROUNDING)
    basis = make_track_graph_basis(env)
    edge = basis.edge_index(env.decoding_position(np.asarray(nodes)))
    np.testing.assert_array_equal(edge[[0, 2, 3]], [0, 1, 2])


@pytest.mark.parametrize("edge_spacing", [0.0, 15.0, [0.0, 15.0]])
def test_float32_edges_have_as_many_bins_with_and_without_gaps(edge_spacing):
    """These edges are 30 long in float32, and slightly longer when their node
    positions are converted to float64."""
    nodes = np.array([(0, 0), (30, 0), (60, 0), (30, 30)], np.float32) + np.float32(0.2)
    edges = [(0, 1), (1, 2), (1, 3)]
    assert np.linalg.norm(np.diff(nodes[:2].astype(float), axis=0)) > 30.0
    env = Environment(
        track_graph=make_track_graph(nodes, edges),
        edge_order=edges,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    ).fit_place_grid()

    assert env.is_track_interior_.sum() == 3 * 15


@pytest.mark.parametrize("edge_spacing", [0.0, 15.0])
@pytest.mark.parametrize(("x", "tilt"), [(100.0, 1e-4), (1000.0, 5e-3)])
def test_the_wells_of_a_nearly_vertical_arm_are_binned_apart(x, tilt, edge_spacing):
    """The grid's boundary between two arms is their shared linear position,
    also where an arm leans too little to count as sloped. Bins drawn straight
    down such an arm put the boundary ``tilt**2 / 50`` (50 is its length) past
    it, which binned both wells on one arm or added a bin of that width."""
    nodes = [(x - 50.0, 50.0), (x, 50.0), (x, 100.0), (x + tilt, 0.0)]
    edges = [(0, 1), (1, 2), (3, 1)]
    env = Environment(
        track_graph=make_track_graph(nodes, edges),
        edge_order=edges,
        edge_spacing=edge_spacing,
        place_bin_size=2.0,
    ).fit_place_grid()

    centers = env.place_bin_centers_nodes_df_.y_position.to_numpy()
    wells = env.get_bin_ind(env.decoding_position(np.asarray(nodes[2:])))
    np.testing.assert_allclose(
        centers[wells], [99.0, 1.0], atol=WELL_BIN_CENTER_ATOL_CM
    )
    assert np.diff(env.edges_[0]).min() > 1.0


@pytest.mark.parametrize(
    ("edge_order", "edge_spacing"),
    [
        ([(0, 1), (1, 2), (1, 3)], 15.0),
        ([(0, 1), (1, 2), (3, 1)], 15.0),
        ([(0, 1), (1, 2), (1, 3)], [0.0, 15.0]),
        ([(0, 1), (1, 2)], 0.0),
    ],
    ids=[
        "gaps",
        "gap before a well",
        "gap where the edges do not meet",
        "edges that meet",
    ],
)
def test_decoding_position_is_the_linearized_position_unless_arms_touch(
    edge_order, edge_spacing
):
    """Only the ends of edges that touch in the layout but not on the track
    are moved."""
    env = _y_track(edge_order, edge_spacing, graph_edges=edge_order)
    points = np.concatenate(
        [Y_TRACK_NODES, np.random.default_rng(0).uniform(-40.0, 80.0, (200, 2))]
    )

    np.testing.assert_array_equal(
        env.decoding_position(points)[:, 0],
        get_linearized_position(
            points, env.track_graph, edge_order=edge_order, edge_spacing=edge_spacing
        ).linear_position,
    )


def test_arm_ends_are_kept_apart_whatever_the_edge_ids():
    """Each sample is matched to its edge by the graph's own ``edge_id``."""
    edge_order = [(0, 1), (1, 2), (1, 3)]
    points = np.asarray([*Y_TRACK_NODES, (71.5, 31.5), (71.5, -31.5)])
    linear_position = []
    for edge_ids in [(0, 1, 2), (2, 0, 1)]:
        track_graph = make_track_graph(Y_TRACK_NODES, edge_order)
        for edge, edge_id in zip(edge_order, edge_ids, strict=True):
            track_graph.edges[edge]["edge_id"] = edge_id
        env = Environment(
            track_graph=track_graph,
            edge_order=edge_order,
            edge_spacing=0.0,
            place_bin_size=4.0,
        ).fit_place_grid()
        linear_position.append(env.decoding_position(points))
    np.testing.assert_array_equal(*linear_position)


def test_a_missing_position_stays_missing_where_arms_touch():
    """The linearization gives missing positions the first edge, here one whose
    end touches another arm."""
    env = _y_track([(1, 0), (1, 2), (1, 3)], 0.0)
    points = np.array([[np.nan, np.nan], Y_TRACK_NODES[2], [np.nan, 1.0]])
    np.testing.assert_array_equal(
        np.isnan(env.decoding_position(points)[:, 0]), [True, False, True]
    )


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


@pytest.mark.parametrize("bins", [10, [10, 5]])
def test_track_interior_refuses_bin_counts_in_2d(bins):
    """In 2-D the first and last bin of every dimension are taken to be
    padding, which a grid built from bin counts does not have."""
    position = np.random.default_rng(2).uniform([0.0, 0.0], [100.0, 50.0], (500, 2))

    with pytest.raises(ValidationError, match="bin edges"):
        get_track_interior(position, bins)


def test_track_interior_accepts_bin_counts_in_1d():
    """A 1-D grid is not padded, so a bin count gives every occupied bin."""
    position = np.linspace(0.0, 100.0, 1000)[:, np.newaxis]

    assert get_track_interior(position, 10).all()


def test_samples_outside_the_position_range_do_not_count_toward_the_interior():
    """A 1-D grid is not padded, so its first and last bins are real bins.

    Before snapping, samples beyond a ``position_range`` narrower than the
    data are assigned to those bins, but they are not occupancy of them: the
    interior counts the samples inside the range only, as ``np.histogram``
    does.
    """
    in_range = [1.5, 2.5, 3.5]
    outside = [-3.0, -0.5, 5.5, 9.0]
    position = np.array(in_range + outside)[:, np.newaxis]
    env = Environment(place_bin_size=1.0, position_range=((0.0, 5.0),)).fit_place_grid(
        position
    )

    (edges,) = env.edges_
    np.testing.assert_array_equal(edges, np.arange(6.0))
    np.testing.assert_array_equal(
        env.is_track_interior_, np.histogram(position, bins=edges)[0] > 0
    )
    np.testing.assert_array_equal(
        env.is_track_interior_, [False, True, True, True, False]
    )


def test_graph_distance_bins_wall_positions_like_the_environment():
    """``get_2D_distance`` along the bin graph puts positions on the walls and
    on interior edges in the bins ``Environment.get_bin_ind`` assigns."""
    rng = np.random.default_rng(3)
    position = rng.uniform([0.0, 0.0], [100.0, 50.0], (5000, 2))
    env = Environment(place_bin_size=10.0).fit_place_grid(position)
    track_graph = make_nD_track_graph_from_environment(env)
    # The walls (data minimum and maximum) and an interior edge of each axis.
    (x_min, x_edge, x_max), (y_min, y_edge, y_max) = (
        edges[[1, 4, -2]] for edges in env.edges_
    )
    y_mid, x_mid = 25.0, 55.0
    on_edges = np.array(
        [
            [x_min, y_mid],
            [x_max, y_mid],
            [x_mid, y_min],
            [x_mid, y_max],
            [x_edge, y_edge],
            [x_max, y_max],
        ]
    )
    centers = env.place_bin_centers_[env.get_bin_ind(on_edges)]

    distance = get_2D_distance(on_edges, centers, track_graph, env.edges_)

    np.testing.assert_array_equal(distance, 0.0)


@inexact_edge_lengths
@pytest.mark.parametrize("node_type", [np.float32, np.float64])
@pytest.mark.parametrize("seed", range(20))
def test_every_sample_is_binned_on_an_arm_it_lies_on(seed, node_type):
    """On random trees with inexact stored distances and gaps of every size, in
    the grid and in the spline rate maps."""
    rng = np.random.default_rng(seed)
    nodes = rng.uniform(-100.0, 100.0, (6, 2)).astype(node_type)
    edges = [(int(rng.integers(0, node)), node) for node in range(1, len(nodes))]
    edge_order = [edges[i][:: rng.choice([-1, 1])] for i in rng.permutation(5)]
    track_graph = make_track_graph(nodes, edges)
    for *_, data in track_graph.edges(data=True):
        data["distance"] = rng.choice([1.0, 0.9, 1.1]) * data["distance"]
    env = Environment(
        track_graph=track_graph,
        edge_order=edge_order,
        edge_spacing=rng.choice([0.0, 1e-9, 1e-8, 1.1e-8, 1e-6, 0.3, 15.0], 4),
        place_bin_size=float(rng.choice([2.0, 7.0])),
    ).fit_place_grid()

    ends = nodes.astype(float)[np.array(edge_order)]
    start, vector = ends[:, 0], np.diff(ends, axis=1)[:, 0]
    between = start + rng.uniform(0.0, 1.0, (20, 1, 1)) * vector
    points = np.concatenate([ends.reshape(-1, 2), between.reshape(-1, 2)])
    fraction = np.sum((points[:, None] - start) * vector, axis=-1)
    fraction = np.clip(fraction / np.sum(vector**2, axis=-1), 0.0, 1.0)
    distance = np.linalg.norm(
        points[:, None] - start - fraction[..., None] * vector, axis=-1
    )
    linear = env.decoding_position(points)
    edge_ids = [track_graph.edges[edge]["edge_id"] for edge in edge_order]
    bin_edge_id = env.place_bin_centers_nodes_df_.edge_id.to_numpy()
    in_grid = np.array(
        [edge_ids.index(i) for i in bin_edge_id[env.get_bin_ind(linear)]]
    )
    in_basis = make_track_graph_basis(env).edge_index(linear)
    # The points were made on the edges, to the rounding of these coordinates.
    for edge in (in_grid, in_basis):
        assert distance[np.arange(len(points)), edge].max() < 1e-9


def test_inexact_edge_lengths_that_move_positions_are_reported():
    """Positions linearized elsewhere by the stored lengths would miss their
    bins. Those of float32 lengths differ by rounding only."""
    nodes = np.array(Y_TRACK_NODES) + 0.1
    for round_length, is_reported in [
        (lambda length: 0.9 * length, True),
        (np.float32, False),
    ]:
        track_graph = make_track_graph(nodes, [(0, 1), (1, 2), (1, 3)])
        for *_, data in track_graph.edges(data=True):
            data["distance"] = round_length(data["distance"])
        env = Environment(
            track_graph=track_graph,
            edge_order=[(0, 1), (1, 2), (1, 3)],
            edge_spacing=15.0,
            place_bin_size=4.0,
        )
        if is_reported:
            # A tenth of the 40 and 42.4 long edges before the last one.
            with pytest.warns(ParameterWarning, match="by up to 8.24"):
                env.fit_place_grid()
        else:
            env.fit_place_grid()
