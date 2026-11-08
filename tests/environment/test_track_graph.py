import networkx as nx
import numpy as np
import pytest

from non_local_detector.environment import (
    Environment,
    _all_pairs_distances,
    find_environment_by_name,
    make_track_graph_with_bin_centers_edges,
)
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
    mark_reference_scale,
    predict_clusterless_kde_log_likelihood,
)
from non_local_detector.likelihoods.common import get_position_at_time
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.likelihoods.sorted_spikes_kde import (
    fit_sorted_spikes_kde_encoding_model,
    predict_sorted_spikes_kde_log_likelihood,
)
from tests.models._helpers import make_two_arm_track

pytestmark = pytest.mark.unit


def make_line_graph(length=10.0, direction=(1.0, 0.0)):
    """Straight track from the origin along the unit vector ``direction``."""
    g = nx.Graph()
    g.add_node(0, pos=(0.0, 0.0))
    g.add_node(1, pos=tuple(float(length) * np.asarray(direction)))
    g.add_edge(0, 1, distance=length)
    # Assign stable edge ids expected by environment utilities
    for eid, e in enumerate(g.edges):
        g.edges[e]["edge_id"] = eid
    edge_order = [(0, 1)]
    edge_spacing = 0.0
    return g, edge_order, edge_spacing


def make_env_graph(place_bin_size=1.0, direction=(1.0, 0.0)):
    g, edge_order, edge_spacing = make_line_graph(10.0, direction)
    env = Environment(
        environment_name="line-graph",
        place_bin_size=place_bin_size,
        track_graph=g,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
    )
    return env.fit_place_grid()


def test_fit_place_grid_with_track_graph_produces_centers_and_edges():
    env = make_env_graph(place_bin_size=1.0)
    assert env.place_bin_centers_ is not None
    assert env.place_bin_edges_ is not None
    # 1D linearized bins: centers are (n, 1)
    assert env.place_bin_centers_.ndim == 2
    assert env.place_bin_centers_.shape[1] == 1
    # Centers monotonic in 1D
    centers = env.place_bin_centers_.squeeze()
    assert np.all(np.diff(centers) > 0)


def test_get_position_at_time_linearizes_2d_positions_on_graph():
    env = make_env_graph(place_bin_size=1.0)
    # 2D positions along the x-axis from 0..10
    t = np.linspace(0.0, 10.0, 11)
    pos = np.stack([t, np.zeros_like(t)], axis=1)
    spikes = np.array([0.0, 2.5, 7.5, 10.0])
    lin = get_position_at_time(t, pos, spikes, env)
    # On a straight line with start at x=0, linear position equals x coordinate
    assert lin.shape == (spikes.shape[0], 1)
    assert np.allclose(lin.squeeze(), spikes, rtol=1e-6, atol=1e-6)


def test_sorted_kde_encoding_uses_linearized_positions_when_graph_and_2d():
    # A diagonal track, so the linear position differs from either coordinate.
    env = make_env_graph(place_bin_size=1.0, direction=(0.6, 0.8))
    t = np.linspace(0.0, 10.0, 101)
    pos = t[:, None] * np.array([0.6, 0.8])  # 2D positions on the track
    spikes = [np.array([2.0, 5.0]), np.array([8.0])]
    enc = fit_sorted_spikes_kde_encoding_model(
        position_time=t,
        position=pos,
        spike_times=spikes,
        environment=env,
        weights=np.ones_like(t),
        position_std=np.sqrt(1.0),
        block_size=16,
        disable_progress_bar=True,
    )
    # Linear position is the distance travelled along the track, t.
    np.testing.assert_allclose(enc["marginal_models"][0].samples_, [[2.0], [5.0]])
    np.testing.assert_allclose(enc["marginal_models"][1].samples_, [[8.0]])
    np.testing.assert_allclose(enc["occupancy_model"].samples_, t[:, None], atol=1e-6)
    # Non-local prediction shape sanity
    time_edges = np.linspace(0.0, 10.0, 6)
    ll = predict_sorted_spikes_kde_log_likelihood(
        time_edges=time_edges,
        position_time=t,
        position=pos,
        spike_times=spikes,
        **enc,
        is_local=False,
    )
    assert ll.shape[0] == time_edges.shape[0] - 1
    assert ll.ndim == 2


def test_clusterless_kde_encoding_uses_linearized_positions_when_graph_and_2d():
    # A diagonal track, so the linear position differs from either coordinate.
    env = make_env_graph(place_bin_size=1.0, direction=(0.6, 0.8))
    t = np.linspace(0.0, 10.0, 101)
    pos = t[:, None] * np.array([0.6, 0.8])  # 2D positions on the track
    enc_spike_times = [np.array([2.0, 5.0])]
    enc_feats = [np.array([[0.0, 0.0], [1.0, -1.0]], dtype=float)]
    encoding = fit_clusterless_kde_encoding_model(
        position_time=t,
        position=pos,
        spike_times=enc_spike_times,
        spike_waveform_features=enc_feats,
        environment=env,
        weights=np.ones_like(t),
        position_std=np.sqrt(1.0),
        waveform_std=1.0,
        block_size=8,
        disable_progress_bar=True,
    )
    # Linear position is the distance travelled along the track, t.
    np.testing.assert_allclose(encoding["encoding_positions"][0], [[2.0], [5.0]])
    np.testing.assert_allclose(
        encoding["occupancy_model"].samples_, t[:, None], atol=1e-6
    )
    # Non-local predictor shape sanity
    time_edges = np.linspace(0.0, 10.0, 6)
    ll = predict_clusterless_kde_log_likelihood(
        time_edges=time_edges,
        position_time=t,
        position=pos,
        spike_times=[np.array([2.1])],
        spike_waveform_features=[np.array([[0.1, 0.0]], dtype=float)],
        **encoding,
        mark_reference=fit_mark_references(
            enc_feats, mark_reference_scale(waveform_std=encoding["waveform_std"])
        ),
        is_local=False,
    )
    assert ll.shape[0] == time_edges.shape[0] - 1
    assert ll.ndim == 2


# =============================================================================
# make_nD_track_graph_from_environment (N-D array path)
# =============================================================================


def test_nd_track_graph_handles_interior_on_grid_boundary():
    """N-D track graph builds correctly when interior bins touch the boundary.

    Regression: ``make_nD_track_graph_from_environment`` removed out-of-bounds
    neighbor indices *per dimension independently*. At any node on the grid
    boundary in a subset of dimensions (e.g. an edge, but not corner, node of an
    all-interior grid) the per-axis index arrays ended up different lengths and
    raised ``IndexError: shape mismatch``. This fits an all-interior 2-D grid —
    where every border node triggers the old bug — and checks the graph is the
    full king-move (8-connectivity) adjacency.
    """
    # infer_track_interior=False -> every grid bin is interior, so border nodes
    # sit on the boundary and previously crashed graph construction.
    env = Environment(position_range=[(0, 3), (0, 3)], place_bin_size=1.0)
    pos = np.array([[0.01, 0.01], [2.99, 2.99]])
    env = env.fit_place_grid(position=pos, infer_track_interior=False)

    shape = env.centers_shape_
    assert len(shape) == 2
    assert int(env.is_track_interior_.sum()) == int(np.prod(shape))  # all interior

    g = env.track_graphDD
    assert g.number_of_nodes() == int(np.prod(shape))

    # Independent oracle: brute-force king-move adjacency (all 3**ndim - 1
    # neighbors that stay inside the grid), computed a different way than the
    # meshgrid-based implementation.
    import itertools

    offsets = [o for o in itertools.product((-1, 0, 1), repeat=len(shape)) if any(o)]
    expected = set()
    for idx in np.ndindex(*shape):
        nid = int(np.ravel_multi_index(idx, shape))
        for off in offsets:
            nb = tuple(i + o for i, o in zip(idx, off, strict=False))
            if all(0 <= c < s for c, s in zip(nb, shape, strict=False)):
                mid = int(np.ravel_multi_index(nb, shape))
                expected.add((min(nid, mid), max(nid, mid)))
    got = {(int(min(u, v)), int(max(u, v))) for u, v in g.edges()}
    assert got == expected

    # Spot-check degrees and edge geometry.
    corner = 0  # (0, 0)
    center = int(np.ravel_multi_index(tuple(s // 2 for s in shape), shape))
    assert g.degree(corner) == 2 ** len(shape) - 1  # 3 orthogonal/diagonal neighbors
    assert g.degree(center) == 3 ** len(shape) - 1  # 8 neighbors, fully interior
    # Diagonal edge is sqrt(2) longer than an orthogonal edge (spacing-independent).
    diag = int(np.ravel_multi_index((1, 1), shape))
    d_orth = g.edges[(0, 1)]["distance"]
    d_diag = g.edges[(0, diag)]["distance"]
    assert d_orth > 0
    assert np.isclose(d_diag / d_orth, np.sqrt(2.0))


# =============================================================================
# get_distances_to_interior_bins
# =============================================================================


def test_get_distances_to_interior_bins_shape_1d_graph():
    """1D track graph path returns (n_positions, n_interior_bins)."""
    env = make_env_graph(place_bin_size=1.0)
    positions = np.array([[2.5], [5.0], [7.5]])

    distances = env.get_distances_to_interior_bins(positions)

    n_interior = int(env.is_track_interior_.sum())
    assert distances.shape == (3, n_interior)
    assert np.all(np.isfinite(distances))
    assert np.all(distances >= 0)
    # Zero distance at the bin holding each position: [2, 3), [5, 6), [7, 8).
    np.testing.assert_array_equal(np.argmin(distances, axis=1), [2, 5, 7])
    np.testing.assert_array_equal(distances.min(axis=1), 0.0)


def test_get_distances_to_interior_bins_1d_graph_values():
    """1D track graph distances are correct for a known linear track.

    On a straight line with `place_bin_size=1.0` and track length 10,
    interior bins are centered at 0.5, 1.5, ..., 9.5. Position 2.5 is the
    centre of bin [2, 3), so its distance to bin 5.5 is exactly 3.0.
    """
    env = make_env_graph(place_bin_size=1.0)
    positions = np.array([[2.5]])

    distances = env.get_distances_to_interior_bins(positions)

    # Distance from animal at 2.5 to every interior bin center
    interior_centers = env.place_bin_centers_[env.is_track_interior_.ravel()].ravel()
    expected = np.abs(interior_centers - 2.5)
    np.testing.assert_allclose(distances[0], expected, rtol=0, atol=1e-12)


def test_get_distances_to_interior_bins_caches_matrix():
    """First call on a 1D track graph caches the bin-distance matrix."""
    env = make_env_graph(place_bin_size=1.0)
    assert env.get_cached("bin_distance_matrix") is None

    env.get_distances_to_interior_bins(np.array([[5.0]]))

    assert env.get_cached("bin_distance_matrix") is not None
    n_total_bins = env.place_bin_centers_.shape[0]
    assert env.get_cached("bin_distance_matrix").shape == (n_total_bins, n_total_bins)


def test_fit_place_grid_invalidates_distance_cache():
    """Re-calling fit_place_grid removes the cached distance matrix."""
    env = make_env_graph(place_bin_size=1.0)
    env.get_distances_to_interior_bins(np.array([[5.0]]))
    assert env.get_cached("bin_distance_matrix") is not None

    env.fit_place_grid()

    assert env.get_cached("bin_distance_matrix") is None, (
        "fit_place_grid should invalidate the distance matrix cache"
    )


def test_get_distances_to_interior_bins_nd_array_path():
    """1D open-field (no track_graph) uses the N-D array distance path.

    When no ``track_graph`` is provided but position data is given,
    ``fit_place_grid`` builds an internal N-D track graph and computes
    ``distance_between_nodes_`` as a dense numpy array. This is the
    most common path for user-facing decoders without a track graph.
    """
    env = Environment(place_bin_size=1.0)
    position_1d = np.linspace(0, 10, 20)[:, np.newaxis]
    env = env.fit_place_grid(position_1d)

    # Sanity: this is the N-D array path, not 1D dict or Euclidean
    assert env.track_graph is None
    assert isinstance(env.distance_between_nodes_, np.ndarray)

    # Query at a known interior position
    distances = env.get_distances_to_interior_bins(np.array([[5.0]]))
    n_interior = int(env.is_track_interior_.sum())
    assert distances.shape == (1, n_interior)
    assert np.all(distances >= 0)

    # Distance from animal to its own bin should be 0
    assert distances.min() == 0.0


def test_get_distances_to_interior_bins_gap_position_snaps_to_nearest_interior():
    """Gap-position inputs snap to nearest interior bin via get_bin_ind.

    A two-segment track with ``edge_spacing > 0`` creates gap bins
    between the segments in the linearized grid. Positions that would
    otherwise land in a gap bin (mid-gap or on an arm-boundary edge)
    are snapped to the nearest interior bin by get_bin_ind, so the
    distance lookup row is computed from that snapped interior bin.
    Distances to unreachable interior bins on disconnected arms remain
    as +inf (graph disconnection), but no NaN row is produced.
    """
    env = make_two_arm_track()

    is_interior = env.is_track_interior_.ravel()
    gap_bins = np.where(~is_interior)[0]
    assert len(gap_bins) > 0
    gap_center = env.place_bin_centers_[gap_bins[0]]

    distances = env.get_distances_to_interior_bins(gap_center[np.newaxis])
    # No NaN rows: get_bin_ind snaps to nearest interior before lookup.
    assert not np.any(np.isnan(distances[0])), (
        "Gap-position input must snap to nearest interior bin, not "
        f"produce NaN distances. Got: {distances[0]}"
    )
    # At least one distance is zero (from the snapped bin to itself).
    assert np.any(distances[0] == 0.0), (
        f"Expected a zero self-distance from the snapped bin. Got: {distances[0]}"
    )


def test_place_bin_size_tuple_rejected():
    """Track-graph environments must reject tuple ``place_bin_size``.

    The linearized track-graph path supports a single bin size along the
    manifold. Passing a tuple should raise a clear ``ValidationError``
    instead of crashing later inside ``np.linspace`` in
    ``make_track_graph_with_bin_centers_edges``.
    """
    g, edge_order, edge_spacing = make_line_graph(10.0)
    env = Environment(
        environment_name="line-graph",
        place_bin_size=(2.0, 2.0),
        track_graph=g,
        edge_order=edge_order,
        edge_spacing=edge_spacing,
    )
    with pytest.raises(ValidationError, match="scalar"):
        env.fit_place_grid()


# =============================================================================
# Equality, hashing, and lookup helper
# =============================================================================


def test_environment_is_hashable():
    """Environment uses identity-based equality and hashing, consistently.

    Both ``__eq__`` and ``__hash__`` are inherited from ``object`` (the
    dataclass is declared ``eq=False``) because the post-fit numpy / graph
    attributes are not value-comparable and have no meaningful value-hash.
    Identity semantics keep Python's ``a == b implies hash(a) == hash(b)``
    invariant intact, so instances are safe as set members / dict keys.
    """
    env_a = Environment(environment_name="track1", place_bin_size=2.0)

    # hash() succeeds
    hash(env_a)

    # The same instance dedupes in a set
    assert len({env_a, env_a}) == 1

    # Self-equality (identity)
    assert env_a == env_a

    # Two distinct instances with identical spec fields are NOT equal
    # (identity equality), and the eq/hash invariant holds: unequal
    # instances do not collapse in a set.
    env_a_copy = Environment(environment_name="track1", place_bin_size=2.0)
    assert env_a != env_a_copy
    assert len({env_a, env_a_copy}) == 2

    # An environment never equals its name.
    assert env_a != "track1"


def test_environment_value_eq_does_not_raise_on_fitted_arrays():
    """Comparing two fitted Environments returns False instead of raising.

    A dataclass value-``__eq__`` would call ``bool()`` on the multi-element
    numpy array fields (e.g. ``is_track_interior_``), raising
    ``ValueError: truth value of an array ... is ambiguous``. Identity
    equality sidesteps that entirely.
    """
    env_a = Environment(
        environment_name="track1",
        is_track_interior=np.array([True, False, True]),
    )
    env_b = Environment(
        environment_name="track1",
        is_track_interior=np.array([True, False, True]),
    )

    # Does not raise; distinct instances are unequal under identity equality.
    assert (env_a == env_b) is False


def test_find_environment_by_name():
    """find_environment_by_name returns the matching env or raises ValidationError."""
    env_a = Environment(environment_name="track1", place_bin_size=2.0)
    env_b = Environment(environment_name="track2", place_bin_size=2.0)
    envs = (env_a, env_b)

    assert find_environment_by_name(envs, "track1") is env_a
    assert find_environment_by_name(envs, "track2") is env_b

    with pytest.raises(
        ValidationError, match=r"'missing'[\s\S]*\['track1', 'track2'\]"
    ):
        find_environment_by_name(envs, "missing")


def _graphs_for_all_pairs_distances():
    track = nx.Graph()
    for node, pos in {0: (0.0, 0.0), 1: (0.0, 20.0), 2: (-15.0, 35.0)}.items():
        track.add_node(node, pos=pos)
    track.add_edge(0, 1, distance=20.0, edge_id=0)
    track.add_edge(1, 2, distance=float(np.hypot(15.0, 15.0)), edge_id=1)
    # A square loop has equal-length paths both ways around.
    loop = nx.cycle_graph(4)
    for node, pos in enumerate([(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]):
        loop.nodes[node]["pos"] = pos
    nx.set_edge_attributes(loop, 5.0, "distance")
    # Zero-distance and missing-distance edges, string nodes, two components
    # and an isolated node.
    mixed = nx.Graph()
    mixed.add_edge("a", "b", distance=0.0)
    mixed.add_edge("b", "c", distance=1.5)
    mixed.add_edge("c", "d")
    mixed.add_edge("x", "y", distance=2.0)
    mixed.add_node("lonely")
    directed = nx.DiGraph()
    directed.add_edge(0, 1, distance=1.0)
    directed.add_edge(1, 2, distance=2.0)
    directed.add_edge(2, 0, distance=0.5)
    # Parallel edges: the shortest one counts, as in NetworkX.
    multi = nx.MultiGraph()
    multi.add_edge(0, 1, distance=3.0)
    multi.add_edge(1, 0, distance=1.0)
    multi.add_edge(0, 1, distance=2.0)
    multi.add_edge(1, 2, distance=0.5)
    multi_directed = nx.MultiDiGraph()
    multi_directed.add_edge(0, 1, distance=3.0)
    multi_directed.add_edge(0, 1, distance=1.0)
    multi_directed.add_edge(1, 0, distance=0.25)
    return {
        "track with bin nodes": make_track_graph_with_bin_centers_edges(track, 1.0),
        "loop with bin nodes": make_track_graph_with_bin_centers_edges(loop, 0.7),
        "mixed": mixed,
        "directed": directed,
        "multigraph": multi,
        "directed multigraph": multi_directed,
        "empty": nx.Graph(),
    }


@pytest.mark.parametrize("name", list(_graphs_for_all_pairs_distances()))
def test_all_pairs_distances_match_networkx_dijkstra(name):
    """The SciPy all-pairs distances of a track grid are those of NetworkX's
    Dijkstra, bit for bit, with unreachable pairs absent."""
    graph = _graphs_for_all_pairs_distances()[name]
    expected = dict(nx.all_pairs_dijkstra_path_length(graph, weight="distance"))

    actual = _all_pairs_distances(graph)

    assert actual.keys() == expected.keys()
    for node, distances in expected.items():
        assert actual[node] == distances


def test_all_pairs_distances_in_row_blocks_match_networkx(monkeypatch):
    """Rows solved a few sources at a time (a ragged last block) give the same
    distances as one solve."""
    from non_local_detector import environment

    track = nx.Graph()
    for node, pos in {0: (0.0, 0.0), 1: (0.0, 20.0), 2: (-15.0, 35.0)}.items():
        track.add_node(node, pos=pos)
    track.add_edge(0, 1, distance=20.0, edge_id=0)
    track.add_edge(1, 2, distance=float(np.hypot(15.0, 15.0)), edge_id=1)
    graph = make_track_graph_with_bin_centers_edges(track, 1.0)
    expected = dict(nx.all_pairs_dijkstra_path_length(graph, weight="distance"))
    # Three source rows per block.
    monkeypatch.setattr(environment, "_DISTANCE_BLOCK_ENTRIES", 3 * len(graph))

    actual = _all_pairs_distances(graph)

    assert len(graph) % 3 != 0
    assert actual.keys() == expected.keys()
    for node, distances in expected.items():
        assert actual[node] == distances


def test_get_manifold_distances_reads_a_flat_array_as_linear_positions():
    """On a 1-D grid, a flat array holds one linear position per pair."""
    env = make_env_graph(place_bin_size=1.0)
    flat = env.get_manifold_distances(np.array([1.5, 2.5]), np.array([5.5, 9.5]))
    column = env.get_manifold_distances(
        np.array([[1.5], [2.5]]), np.array([[5.5], [9.5]])
    )
    np.testing.assert_allclose(flat, [4.0, 7.0])
    np.testing.assert_allclose(column, [4.0, 7.0])


def test_get_manifold_distances_rejects_positions_of_other_dimensions():
    """2-D tracking on a track graph must be linearized first."""
    env = make_env_graph(place_bin_size=1.0)
    with pytest.raises(ValidationError, match="decoding_position"):
        env.get_manifold_distances(np.array([[1.0, 0.0]]), np.array([[5.0, 0.0]]))
