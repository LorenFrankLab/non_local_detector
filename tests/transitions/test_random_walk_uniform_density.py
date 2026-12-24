"""A zero-mean ``RandomWalk`` keeps a uniform density uniform.

With a flat likelihood the movement prior alone must not move probability
off walls, track ends or holes, or onto junctions: rows sum to one and
``sum_i w_i T_ij = w_j`` for bin volumes ``w`` (bin widths on a track graph,
equal on a grid), so a uniform density is stationary.
"""

import pickle
from itertools import pairwise

import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
from scipy.stats import norm

from non_local_detector import transition_operators
from non_local_detector.continuous_state_transitions import (
    Identity,
    RandomWalk,
    Uniform,
)
from non_local_detector.environment import Environment
from non_local_detector.transition_operators import (
    GaussianGridBlock,
    LazyDenseTransition,
    build_transition_operator,
)
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    set_place_grid,
    uniform_density_scaling,
)
from tests.models._detector_reference import (
    balanced_kernel,
    joint_transition,
    row_normalized_random_walk,
    uniform_block,
    uniform_density_random_walk,
)

MOVEMENT_VAR = 6.0  # RandomWalk's default


def line(length=100.0):
    """0 to ``length`` cm in 2 cm bins, every bin on the track."""
    return Environment(place_bin_size=2.0).fit_place_grid(
        np.linspace(0.0, length, 1001)[:, None], infer_track_interior=False
    )


def field_with_hole():
    """100 x 100 cm open field in 4 cm bins with a 20 x 20 cm interior obstacle."""
    xy = np.stack(
        np.meshgrid(np.linspace(0, 100, 101), np.linspace(0, 100, 101)), -1
    ).reshape(-1, 2)
    kwargs = {"place_bin_size": 4.0}
    shape = Environment(**kwargs).fit_place_grid(xy, infer_track_interior=False)
    mask = np.ones(shape.centers_shape_, dtype=bool)
    mask[10:15, 8:13] = False
    return Environment(**kwargs, is_track_interior=mask).fit_place_grid(
        xy, infer_track_interior=False
    )


def track(positions, edges, edge_spacing=0.0):
    graph = nx.Graph()
    for node, position in positions.items():
        graph.add_node(node, pos=position)
    for edge_id, (node1, node2) in enumerate(edges):
        length = np.linalg.norm(np.subtract(positions[node1], positions[node2]))
        graph.add_edge(node1, node2, distance=float(length), edge_id=edge_id)
    return Environment(
        place_bin_size=2.0,
        track_graph=graph,
        edge_order=edges,
        edge_spacing=edge_spacing,
    ).fit_place_grid()


def y_track():
    """Y track whose arms have bins 2.0, 1.92 and 1.89 cm wide."""
    return track(
        {0: (0.0, 0.0), 1: (0.0, 50.0), 2: (-15.0, 70.0), 3: (20.0, 70.0)},
        [(0, 1), (1, 2), (1, 3)],
        edge_spacing=[0.0, 2.0],
    )


def bin_widths(environment):
    widths = np.diff(environment.edges_[0])
    return np.where(environment.is_track_interior_flat_, widths, 0.0)


def assert_uniform_density_is_stationary(transition, volumes):
    """Rows sum to one and ``volumes @ transition == volumes`` to the scaling's
    stopping tolerance."""
    interior = volumes > 0
    np.testing.assert_allclose(
        transition[interior].sum(axis=1), 1.0, **uniform_density_scaling()
    )
    np.testing.assert_array_equal(transition[~interior], 0.0)
    np.testing.assert_array_equal(transition[:, ~interior], 0.0)
    np.testing.assert_allclose(
        volumes @ transition / volumes.max(),
        volumes / volumes.max(),
        **uniform_density_scaling(),
    )


def test_uniform_stays_uniform_on_a_line():
    env = line()
    transition = RandomWalk().make_state_transition([env])
    n_bins = transition.shape[0]

    probability = np.full(n_bins, 1 / n_bins)
    n_steps = 50
    for _ in range(n_steps):
        probability = probability @ transition

    np.testing.assert_allclose(
        probability * n_bins, 1.0, **uniform_density_scaling(n_steps)
    )
    assert_uniform_density_is_stationary(transition, np.ones(n_bins))


def test_uniform_stays_uniform_in_a_field_with_a_hole():
    """Including the corners, wall midpoints and the bins around the hole."""
    env = field_with_hole()
    interior = env.is_track_interior_flat_
    transition = RandomWalk().make_state_transition([env])

    probability = interior / interior.sum()
    n_steps = 50
    for _ in range(n_steps):
        probability = probability @ transition

    np.testing.assert_allclose(
        probability[interior] * interior.sum(),
        1.0,
        **uniform_density_scaling(n_steps),
    )
    assert_uniform_density_is_stationary(transition, interior.astype(float))


def test_uniform_density_stays_uniform_on_a_track_graph_with_unequal_bins():
    """Stationary mass is proportional to bin width at the arm ends and at
    the junction, as everywhere else."""
    env = y_track()
    widths = bin_widths(env)
    assert len(np.unique(np.round(widths[widths > 0], 4))) == 3
    transition = RandomWalk().make_state_transition([env])

    probability = widths / widths.sum()
    n_steps = 50
    for _ in range(n_steps):
        probability = probability @ transition

    interior = widths > 0
    np.testing.assert_allclose(
        probability[interior] / (widths / widths.sum())[interior],
        1.0,
        **uniform_density_scaling(n_steps),
    )
    assert_uniform_density_is_stationary(transition, widths)


# Both sides are float64. The package scales until every row sums to one
# within 1e-12 and the reference balances to 1e-14, so entries agree to about
# 1e-12; a different scaling (truncating and normalizing rows) moves boundary
# entries by 1e-2.
REFERENCE_ATOL = 1e-10
# Rows far from a wall: the boundary correction decays below 1e-10 beyond
# 13 standard deviations.
BOUNDARY_DECAY_ATOL = 1e-10
# The walk at a wall against the Gaussian reflected at it: a different
# boundary model, close by design.
REFLECTION_ATOL = 0.01
# The steady-state edge posterior under the walk and under reflection.
REFLECTION_EDGE_POSTERIOR_ATOL = 0.02


def test_zero_mean_walk_in_a_field_with_a_hole_is_the_balanced_gaussian():
    """``diag(d) K diag(d)`` with unit row sums, ``K`` the Gaussian density of
    the step between the centres of bins on the track, found by Sinkhorn
    balancing instead of the package's fixed-point scaling."""
    env = field_with_hole()
    interior = env.is_track_interior_flat_
    centers = env.place_bin_centers_[interior]
    step = centers[None, :, :] - centers[:, None, :]
    kernel = np.prod(norm.pdf(step, scale=np.sqrt(MOVEMENT_VAR)), axis=-1)
    expected = np.zeros((interior.size, interior.size))
    expected[np.ix_(interior, interior)] = balanced_kernel(
        kernel, np.ones(interior.sum())
    )

    transition = RandomWalk().make_state_transition([env])

    np.testing.assert_allclose(transition, expected, rtol=0, atol=REFERENCE_ATOL)


def _track_distances(env: Environment) -> np.ndarray:
    """Shortest distances along the track between interior bin centres, from the graph.

    Each bin centre is placed on its edge at its Euclidean distance from the
    edge's first node; a graph of the nodes and centres joined in order along
    each edge gives the distances by Dijkstra.
    """
    centers = env.place_bin_centers_nodes_df_[env.is_track_interior_flat_]
    graph = nx.Graph()
    for node1, node2, data in env.track_graph.edges(data=True):
        start = np.asarray(env.track_graph.nodes[node1]["pos"])
        on_edge = centers[centers.edge_id == data["edge_id"]]
        offsets = np.linalg.norm(
            on_edge[["x_position", "y_position"]].to_numpy() - start, axis=1
        )
        points = [node1, *[("bin", index) for index in on_edge.index], node2]
        positions = [0.0, *offsets, data["distance"]]
        order = np.argsort(positions, kind="stable")
        for a, b in pairwise(order):
            graph.add_edge(points[a], points[b], length=positions[b] - positions[a])
    lengths = dict(nx.all_pairs_dijkstra_path_length(graph, weight="length"))
    bins = [("bin", index) for index in centers.index]
    return np.array([[lengths[a][b] for b in bins] for a in bins])


def test_zero_mean_walk_on_a_track_graph_is_the_volume_balanced_gaussian():
    """``T = diag(d) K diag(w d)`` with unit row sums, ``K`` the Gaussian
    density of the distance along the track and ``w`` each bin's width (its
    edge's length over its number of bins), by Sinkhorn balancing."""
    env = y_track()
    interior = env.is_track_interior_flat_
    edge_id = env.place_bin_centers_nodes_df_.edge_id.to_numpy()[interior]
    edge_length = {
        data["edge_id"]: data["distance"]
        for _, _, data in env.track_graph.edges(data=True)
    }
    widths = np.array([edge_length[edge] / np.sum(edge_id == edge) for edge in edge_id])
    kernel = norm.pdf(_track_distances(env), scale=np.sqrt(MOVEMENT_VAR))

    transition = RandomWalk().make_state_transition([env])

    np.testing.assert_allclose(
        transition[np.ix_(interior, interior)],
        balanced_kernel(kernel, widths),
        rtol=0,
        atol=REFERENCE_ATOL,
    )


def test_disconnected_tracks_keep_their_mass():
    env = track(
        {0: (0.0, 0.0), 1: (30.0, 0.0), 2: (0.0, 20.0), 3: (17.0, 20.0)},
        [(0, 1), (2, 3)],
        edge_spacing=4.0,
    )
    edge = np.asarray(env.place_bin_centers_nodes_df_.edge_id)
    transition = RandomWalk().make_state_transition([env])

    for region, other in ((edge == 0, edge == 1), (edge == 1, edge == 0)):
        np.testing.assert_allclose(
            transition[region].sum(axis=1), 1.0, **uniform_density_scaling()
        )
        np.testing.assert_array_equal(transition[np.ix_(region, other)], 0.0)
    assert_uniform_density_is_stationary(transition, bin_widths(env))


def test_rows_far_from_the_walls_are_the_normalized_gaussian():
    """Only the boundary treatment changes: far from the walls each row is the
    Gaussian density at the bin centers divided by its sum. The boundary
    correction decays like exp(-sqrt(pi) x / sd), so it is below 1e-10 from
    13 movement standard deviations on."""
    env = line(200.0)
    centers = env.place_bin_centers_[:, 0]
    sd = np.sqrt(MOVEMENT_VAR)
    kernel = norm.pdf(centers[None, :], loc=centers[:, None], scale=sd)
    row_normalized = kernel / kernel.sum(axis=1, keepdims=True)
    distance_to_wall = np.minimum(centers - 0.0, 200.0 - centers)
    far = distance_to_wall > 13 * sd
    assert far.sum() >= 30

    transition = RandomWalk().make_state_transition([env])

    np.testing.assert_allclose(
        transition[far], row_normalized[far], rtol=0, atol=BOUNDARY_DECAY_ATOL
    )


def reflected_walk(centers, length):
    """The Gaussian reflected at both walls of [0, length], at the bin centers."""
    reflected = np.zeros((len(centers), len(centers)))
    for image in range(-3, 4):
        for sign in (1, -1):
            reflected += norm.pdf(
                sign * centers[None, :] + 2 * image * length,
                loc=centers[:, None],
                scale=np.sqrt(MOVEMENT_VAR),
            )
    return reflected / reflected.sum(axis=1, keepdims=True)


def test_close_to_image_reflection_on_a_line():
    """At a wall the walk is close to reflecting the Gaussian at the wall."""
    env = line()
    reflected = reflected_walk(env.place_bin_centers_[:, 0], 100.0)

    transition = RandomWalk().make_state_transition([env])

    assert np.max(np.abs(transition - reflected)) <= REFLECTION_ATOL


def test_steady_state_filter_at_a_wall_is_close_to_reflection():
    """A likelihood centred on the wall (sd 4 cm) keeps about as much
    posterior in the edge bin as the reflected walk does (0.553; truncating
    and normalizing rows kept 0.472)."""
    env = line()
    centers = env.place_bin_centers_[:, 0]
    likelihood = norm.pdf(centers, loc=0.0, scale=4.0)

    def steady_edge_posterior(transition):
        posterior = np.full(len(centers), 1 / len(centers))
        for _ in range(2000):
            posterior = likelihood * (posterior @ transition)
            posterior /= posterior.sum()
        return posterior[0]

    walk = steady_edge_posterior(RandomWalk().make_state_transition([env]))
    reflected = steady_edge_posterior(reflected_walk(centers, 100.0))

    assert abs(walk - reflected) <= REFLECTION_EDGE_POSTERIOR_ATOL


@pytest.mark.parametrize(
    "transition",
    [
        RandomWalk(),
        RandomWalk(use_manifold_distance=True),
    ],
)
def test_uniform_density_on_a_grid_with_graph_distance(transition):
    """The graph-distance walk on a grid also keeps a uniform density."""
    env = field_with_hole()
    matrix = transition.make_state_transition([env])

    assert_uniform_density_is_stationary(
        matrix, env.is_track_interior_flat_.astype(float)
    )


def test_structured_block_is_zero_where_the_dense_density_underflows():
    """A 3-D grid with a variance so large that the float64 density of every
    step underflows has an all-zero dense walk; the structured block is zero
    too."""
    shape = (3, 3, 3)
    axes = [np.arange(n, dtype=float) for n in shape]
    mesh = np.meshgrid(*axes, indexing="ij")
    env = set_place_grid(
        Environment(),
        place_bin_centers=np.stack([x.ravel() for x in mesh], axis=1),
        centers_shape=shape,
        is_track_interior=np.ones(shape, dtype=bool),
    )
    transition = RandomWalk(movement_var=1e250)
    dense = transition.make_state_transition([env])

    operator = build_transition_operator([[transition]], [env], (27,))

    np.testing.assert_array_equal(dense, 0.0)
    np.testing.assert_array_equal(np.asarray(LazyDenseTransition(operator)), dense)


@pytest.mark.parametrize("make_environment", [line, field_with_hole])
def test_structured_block_matches_the_dense_walk(make_environment):
    """Forward, backward and pair products of the separable block equal the
    dense walk's in float32, to 1e-6 relative."""
    env = make_environment()
    n_bins = len(env.place_bin_centers_)
    dense = RandomWalk().make_state_transition([env])
    operator = build_transition_operator([[RandomWalk()]], [env], (n_bins,))
    assert isinstance(operator.blocks[0][0], GaussianGridBlock)
    rng = np.random.default_rng(0)
    probability = rng.random(n_bins)
    probability /= probability.sum()
    values = rng.random(n_bins)
    matrix = jnp.asarray(dense, dtype=jnp.float32)
    p32 = jnp.asarray(probability, dtype=jnp.float32)
    v32 = jnp.asarray(values, dtype=jnp.float32)

    np.testing.assert_allclose(operator.forward(p32), p32 @ matrix, **FLOAT32_RELATIVE)
    np.testing.assert_allclose(operator.backward(v32), matrix @ v32, **FLOAT32_RELATIVE)
    np.testing.assert_allclose(
        operator.pair_products(p32, v32), [[p32 @ (matrix @ v32)]], **FLOAT32_RELATIVE
    )
    np.testing.assert_allclose(
        np.asarray(LazyDenseTransition(operator)), dense, **FLOAT64_ROUNDING
    )


def small_field_with_hole():
    """24 x 20 cm field in 2 cm bins with a 4 x 4 cm interior obstacle and a
    masked corner bin."""
    xy = np.stack(
        np.meshgrid(np.linspace(0, 20, 41), np.linspace(0, 16, 33)), -1
    ).reshape(-1, 2)
    kwargs = {"place_bin_size": 2.0}
    shape = Environment(**kwargs).fit_place_grid(xy, infer_track_interior=False)
    mask = np.ones(shape.centers_shape_, dtype=bool)
    mask[5:7, 4:6] = False
    mask[0, 0] = False
    return Environment(**kwargs, is_track_interior=mask).fit_place_grid(
        xy, infer_track_interior=False
    )


# Three states on the field: a zero-mean walk with a diagonal covariance, a
# walk with a mean step, and a uniform state. Every off-diagonal pair differs,
# so a transposed weight or block changes the products.
FIELD_DISCRETE = np.array([[0.80, 0.15, 0.05], [0.10, 0.70, 0.20], [0.30, 0.04, 0.66]])
# Another matrix for one step's products, as covariate transitions pass them.
FIELD_STEP_DISCRETE = np.array(
    [[0.50, 0.30, 0.20], [0.25, 0.60, 0.15], [0.05, 0.45, 0.50]]
)
FIELD_VARIANCE = np.array([4.0, 9.0])
FIELD_MEAN = 1.0


# Float32 products of positive terms: each output sums positive float32 terms,
# so it is float32-accurate to a few eps relative. A transposed block or weight
# moves outputs by 1e-2 or more.
def test_fused_operator_on_a_grid_with_a_hole_matches_the_block_reference(
    monkeypatch,
):
    """Forward, backward and pair products of the fused three-state operator,
    with its Gaussian blocks kept separable, against ``np.block`` of the
    discrete weights times each block built from its definition: the
    zero-mean walk by Sinkhorn balancing, the mean-step walk row-normalized,
    identity and uniform blocks over the bins on the track, all zero on the
    hole and the masked corner."""
    monkeypatch.setattr(transition_operators, "_DENSE_GAUSSIAN_BLOCK_BYTES", 0)
    env = small_field_with_hole()
    interior = env.is_track_interior_flat_
    n_bins = interior.size
    transitions = [
        [RandomWalk(movement_var=np.diag(FIELD_VARIANCE)), Identity(), Uniform()],
        [Uniform(), RandomWalk(movement_mean=FIELD_MEAN), Uniform()],
        [Uniform(), Identity(), Uniform()],
    ]
    operator = (
        build_transition_operator(transitions, [env], (n_bins,) * 3)
        .bind_discrete(FIELD_DISCRETE)
        .fused()
    )
    assert sum(isinstance(block, GaussianGridBlock) for block in operator.blocks) == 2

    centers = env.place_bin_centers_[interior]
    n_interior = interior.sum()

    def on_grid(block):
        padded = np.zeros((n_bins, n_bins))
        padded[np.ix_(interior, interior)] = block
        return padded

    uniform = on_grid(uniform_block(n_interior, n_interior))
    identity = on_grid(np.eye(n_interior))
    blocks = [
        [
            on_grid(uniform_density_random_walk(FIELD_VARIANCE, centers)),
            identity,
            uniform,
        ],
        [
            uniform,
            on_grid(row_normalized_random_walk(FIELD_MEAN, MOVEMENT_VAR, centers)),
            uniform,
        ],
        [uniform, identity, uniform],
    ]
    rng = np.random.default_rng(2)
    on_track = np.tile(interior, 3)
    probability = rng.random(3 * n_bins) * on_track
    probability /= probability.sum()
    values = rng.random(3 * n_bins) * on_track
    p32 = jnp.asarray(probability, dtype=jnp.float32)
    v32 = jnp.asarray(values, dtype=jnp.float32)
    starts = np.arange(4) * n_bins

    for discrete, override in (
        (FIELD_DISCRETE, None),
        (FIELD_STEP_DISCRETE, FIELD_STEP_DISCRETE),
    ):
        expected = joint_transition(discrete, blocks)
        weights = None if override is None else jnp.asarray(override, jnp.float32)
        np.testing.assert_allclose(
            operator.forward(p32, weights),
            probability @ expected,
            **FLOAT32_RELATIVE,
        )
        np.testing.assert_allclose(
            operator.backward(v32, weights), expected @ values, **FLOAT32_RELATIVE
        )
        pairs = np.array(
            [
                [
                    probability[starts[a] : starts[a + 1]]
                    @ expected[starts[a] : starts[a + 1], starts[b] : starts[b + 1]]
                    @ values[starts[b] : starts[b + 1]]
                    for b in range(3)
                ]
                for a in range(3)
            ]
        )
        np.testing.assert_allclose(
            operator.pair_products(p32, v32, weights), pairs, **FLOAT32_RELATIVE
        )


def test_structured_block_pickled_in_the_earlier_layout_applies_its_matrix():
    """A block pickled before it stored ``column_scale`` holds ``factors``,
    ``mask`` and the row sums ``row_normalization``, and still applies the
    truncated, row-normalized matrix ``diag(mask / row_normalization) K
    diag(mask)`` it was built with."""
    env = field_with_hole()
    n_bins = len(env.place_bin_centers_)
    block = build_transition_operator([[RandomWalk()]], [env], (n_bins,)).blocks[0][0]
    mask = env.is_track_interior_flat_
    factors = tuple(np.asarray(factor) for factor in block.factors)
    kernel = np.kron(*factors) * mask[None, :]
    kernel[~mask] = 0.0
    row_sums = kernel.sum(axis=1)
    earlier_state = {"factors": factors, "mask": mask, "row_normalization": row_sums}

    class EarlierBlock:
        """Pickles as a ``GaussianGridBlock`` with the earlier fields."""

        def __reduce_ex__(self, protocol):
            return (object.__new__, (GaussianGridBlock,), earlier_state)

    restored = pickle.loads(pickle.dumps(EarlierBlock()))
    assert type(restored) is GaussianGridBlock
    earlier = np.divide(
        kernel,
        row_sums[:, None],
        out=np.zeros_like(kernel),
        where=mask[:, None],
    )
    rng = np.random.default_rng(1)
    p32 = jnp.asarray(rng.random(n_bins) / n_bins, dtype=jnp.float32)
    v32 = jnp.asarray(rng.random(n_bins), dtype=jnp.float32)
    matrix = jnp.asarray(earlier, dtype=jnp.float32)

    np.testing.assert_allclose(restored.forward(p32), p32 @ matrix, **FLOAT32_RELATIVE)
    np.testing.assert_allclose(restored.backward(v32), matrix @ v32, **FLOAT32_RELATIVE)
    np.testing.assert_allclose(
        restored.entries(np.arange(n_bins)[:, None], np.arange(n_bins)[None, :]),
        earlier,
        **FLOAT64_RELATIVE,
    )
