"""Random-forest estimate of a discrete conditional distribution, in JAX.

Estimates ``p(class | features)``, for example the position bin of a spike given
its waveform mark, with a random forest grown level by level on histogram-binned
features so every level is one compiled, fixed-shape kernel:

- **Binning.** Each feature is cut at its quantiles into ``n_feature_bins``
  bins; a split sends a sample right when its bin index exceeds the split bin.
- **Growth.** Every tree has a fixed depth. At each level, each node draws
  ``features_per_split`` candidate features, histograms the weighted class
  counts of its samples per feature bin, and takes the split that most
  increases the Dirichlet-smoothed multinomial log likelihood of its two
  children, provided each child keeps at least ``min_leaf_weight``. A node with
  no improving split sends every sample left, so it stays a leaf.
- **Bootstrap.** Each tree weights the samples by independent Poisson(1)
  draws times the given weights.
- **Leaves** store ``(counts + prior_strength * prior) / (weight + prior_strength)``,
  the posterior-mean class distribution under a Dirichlet prior centred on the
  training class frequencies (with half a pseudo-count per class), so no class
  ever has probability zero, even one absent from training.
- **Prediction** averages the trees' leaf distributions.

The forest is an adaptive nearest-neighbour estimator: a leaf collects samples
that agree on the features that separate the classes, and ignores the rest.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from non_local_detector.exceptions import ValidationError


class MarkForest(NamedTuple):
    """A fitted random forest over binned features.

    Trees are stored in heap order: internal node ``i`` has children ``2i + 1``
    (left) and ``2i + 2`` (right), and leaf ``j`` is heap node
    ``2**depth - 1 + j``.

    Attributes
    ----------
    feature_edges : jax.Array, shape (n_features, n_feature_bins - 1)
        Bin edges per feature; a value's bin is the number of edges below it.
    split_feature : jax.Array, shape (n_trees, 2**depth - 1)
        Feature each internal node splits on.
    split_bin : jax.Array, shape (n_trees, 2**depth - 1)
        A sample goes right when its bin of ``split_feature`` exceeds this;
        ``n_feature_bins - 1`` means the node does not split.
    leaf_probability : jax.Array, shape (n_trees, 2**depth, n_classes)
        Smoothed class distribution of each leaf.
    leaf_weight : jax.Array, shape (n_trees, 2**depth)
        Bootstrap-weighted training weight that reached each leaf.
    """

    feature_edges: jax.Array
    split_feature: jax.Array
    split_bin: jax.Array
    leaf_probability: jax.Array
    leaf_weight: jax.Array


def _bin_features(features: jax.Array, edges: jax.Array) -> jax.Array:
    """Bin index ``(n_samples, n_features)`` of each feature value (edges below it)."""
    return jax.vmap(lambda e, x: jnp.searchsorted(e, x, side="left"), in_axes=(0, 1))(
        edges, features
    ).T.astype(jnp.int32)


def _smoothed_log_likelihood(
    counts: jax.Array, pseudo_counts: jax.Array, prior_strength: float
) -> jax.Array:
    """Dirichlet-smoothed multinomial log likelihood of class counts (last axis)."""
    smoothed = counts + pseudo_counts
    total = jnp.sum(counts, axis=-1, keepdims=True) + prior_strength
    # 0 * log(0) = 0: a class absent from a node contributes nothing.
    return jnp.sum(
        jnp.where(counts > 0, counts * jnp.log(smoothed / total), 0.0), axis=-1
    )


@partial(
    jax.jit,
    static_argnames=("n_nodes", "n_classes", "n_feature_bins", "features_per_split"),
)
def _grow_level(
    key: jax.Array,
    binned: jax.Array,
    labels: jax.Array,
    weights: jax.Array,
    node: jax.Array,
    pseudo_counts: jax.Array,
    prior_strength: float,
    min_leaf_weight: float,
    *,
    n_nodes: int,
    n_classes: int,
    n_feature_bins: int,
    features_per_split: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Choose each node's split at one tree level and route the samples.

    Parameters
    ----------
    key : jax.Array
        Random key for the candidate features.
    binned : jax.Array, shape (n_samples, n_features)
        Binned features.
    labels : jax.Array, shape (n_samples,)
        Class of each sample.
    weights : jax.Array, shape (n_samples,)
        Bootstrap-weighted sample weights.
    node : jax.Array, shape (n_samples,)
        Each sample's node at this level, in ``[0, n_nodes)``.
    pseudo_counts : jax.Array, shape (n_classes,)
        ``prior_strength * prior``.
    prior_strength, min_leaf_weight : float
        Dirichlet prior weight and the minimum child weight of a split.
    n_nodes : int
        Nodes at this level, ``2**level``.
    n_classes : int
        Number of classes.
    n_feature_bins : int
        Bins per feature.
    features_per_split : int
        Candidate features drawn per node.

    Returns
    -------
    split_feature, split_bin : jax.Array, each shape (n_nodes,)
    next_node : jax.Array, shape (n_samples,)
        Each sample's node at the next level, in ``[0, 2 * n_nodes)``.
    """
    n_features = binned.shape[1]
    order = jnp.argsort(jax.random.uniform(key, (n_nodes, n_features)), axis=1)
    candidates = order[:, :features_per_split]  # (n_nodes, features_per_split)

    sample_candidates = candidates[node]  # (n_samples, features_per_split)
    sample_bins = jnp.take_along_axis(binned, sample_candidates, axis=1)
    slot = node[:, None] * features_per_split + jnp.arange(features_per_split)[None, :]
    flat = (slot * n_feature_bins + sample_bins) * n_classes + labels[:, None]
    hist = jax.ops.segment_sum(
        jnp.broadcast_to(weights[:, None], flat.shape).ravel(),
        flat.ravel(),
        num_segments=n_nodes * features_per_split * n_feature_bins * n_classes,
    ).reshape(n_nodes, features_per_split, n_feature_bins, n_classes)

    left = jnp.cumsum(hist, axis=2)  # samples with bin <= threshold
    total = left[:, :, -1:, :]
    right = total - left
    score = _smoothed_log_likelihood(
        left, pseudo_counts, prior_strength
    ) + _smoothed_log_likelihood(right, pseudo_counts, prior_strength)
    valid = (jnp.sum(left, axis=-1) >= min_leaf_weight) & (
        jnp.sum(right, axis=-1) >= min_leaf_weight
    )
    score = jnp.where(valid, score, -jnp.inf).reshape(n_nodes, -1)
    best = jnp.argmax(score, axis=1)
    best_score = jnp.take_along_axis(score, best[:, None], axis=1)[:, 0]
    parent_score = _smoothed_log_likelihood(
        total[:, 0, 0, :], pseudo_counts, prior_strength
    )
    splits = jnp.isfinite(best_score) & (best_score > parent_score)

    best_candidate, best_bin = jnp.divmod(best, n_feature_bins)
    split_feature = jnp.where(
        splits,
        jnp.take_along_axis(candidates, best_candidate[:, None], axis=1)[:, 0],
        0,
    ).astype(jnp.int32)
    split_bin = jnp.where(splits, best_bin, n_feature_bins - 1).astype(jnp.int32)

    goes_right = (
        jnp.take_along_axis(binned, split_feature[node][:, None], axis=1)[:, 0]
        > split_bin[node]
    )
    return split_feature, split_bin, 2 * node + goes_right.astype(jnp.int32)


@partial(jax.jit, static_argnames=("n_leaves", "n_classes"))
def _leaf_distributions(
    labels: jax.Array,
    weights: jax.Array,
    node: jax.Array,
    pseudo_counts: jax.Array,
    prior_strength: float,
    *,
    n_leaves: int,
    n_classes: int,
) -> tuple[jax.Array, jax.Array]:
    """Smoothed class distribution ``(n_leaves, n_classes)`` and weight of each leaf."""
    counts = jax.ops.segment_sum(
        weights, node * n_classes + labels, num_segments=n_leaves * n_classes
    ).reshape(n_leaves, n_classes)
    weight = jnp.sum(counts, axis=1)
    probability = (counts + pseudo_counts[None, :]) / (weight[:, None] + prior_strength)
    return probability, weight


def fit_mark_forest(
    features: ArrayLike,
    labels: ArrayLike,
    n_classes: int,
    *,
    weights: ArrayLike | None = None,
    n_trees: int = 64,
    depth: int = 10,
    n_feature_bins: int = 32,
    features_per_split: int | None = None,
    min_leaf_weight: float = 50.0,
    prior_strength: float = 1.0,
    key: jax.Array | int = 0,
) -> MarkForest:
    """Fit a random forest estimate of ``p(class | features)``.

    Parameters
    ----------
    features : array_like, shape (n_samples, n_features)
        Training features, e.g. noise-whitened spike marks.
    labels : array_like of int, shape (n_samples,)
        Class of each sample in ``[0, n_classes)``, e.g. its position bin.
    n_classes : int
        Number of classes.
    weights : array_like, shape (n_samples,), optional
        Non-negative sample weights, by default all 1.
    n_trees : int, optional
        Number of trees, by default 64.
    depth : int, optional
        Depth of every tree, so at most ``2**depth`` leaves, by default 10.
    n_feature_bins : int, optional
        Quantile bins per feature (at most 256), by default 32.
    features_per_split : int or None, optional
        Candidate features drawn per node, by default ``ceil(sqrt(n_features))``.
    min_leaf_weight : float, optional
        Minimum bootstrap-weighted weight of each child of a split, by default 50.
    prior_strength : float, optional
        Weight of the Dirichlet prior (centred on the weighted training class
        frequencies plus half a pseudo-count per class) in each leaf's
        distribution, by default 1.
    key : jax.Array or int, optional
        Random key or seed, by default 0.

    Returns
    -------
    forest : MarkForest
    """
    features = jnp.asarray(features, dtype=jnp.float32)
    labels_np = np.asarray(labels)
    if features.ndim != 2 or labels_np.shape != (features.shape[0],):
        msg = "features must be (n_samples, n_features) and labels (n_samples,)"
        raise ValidationError(
            msg,
            expected="features (n_samples, n_features), labels (n_samples,)",
            got=f"features {features.shape}, labels {labels_np.shape}",
        )
    if labels_np.size and (labels_np.min() < 0 or labels_np.max() >= n_classes):
        msg = "labels must lie in [0, n_classes)"
        raise ValidationError(
            msg,
            expected=f"integers in [0, {n_classes})",
            got=f"range [{labels_np.min()}, {labels_np.max()}]",
        )
    if not 2 <= n_feature_bins <= 256:
        msg = "n_feature_bins must be between 2 and 256"
        raise ValidationError(
            msg, expected="2 <= n_feature_bins <= 256", got=str(n_feature_bins)
        )
    n_samples, n_features = features.shape
    labels_j = jnp.asarray(labels_np, dtype=jnp.int32)
    base_weights = (
        jnp.ones((n_samples,), dtype=jnp.float32)
        if weights is None
        else jnp.asarray(weights, dtype=jnp.float32)
    )
    n_try = (
        int(np.ceil(np.sqrt(n_features)))
        if features_per_split is None
        else int(features_per_split)
    )
    n_try = min(max(n_try, 1), n_features)
    key = jax.random.PRNGKey(key) if isinstance(key, int) else key

    quantiles = jnp.linspace(0.0, 1.0, n_feature_bins + 1)[1:-1]
    edges = jnp.quantile(
        features, quantiles, axis=0
    ).T  # (n_features, n_feature_bins - 1)
    binned = _bin_features(features, edges)

    # Half a pseudo-count per class keeps a class absent from training at a small
    # positive probability.
    class_weight = (
        jax.ops.segment_sum(base_weights, labels_j, num_segments=n_classes) + 0.5
    )
    prior = class_weight / jnp.sum(class_weight)
    pseudo_counts = prior_strength * prior

    split_features, split_bins, leaf_probs, leaf_weights = [], [], [], []
    for tree_key in jax.random.split(key, n_trees):
        boot_key, *level_keys = jax.random.split(tree_key, depth + 1)
        tree_weights = base_weights * jax.random.poisson(
            boot_key, 1.0, (n_samples,)
        ).astype(jnp.float32)
        node = jnp.zeros((n_samples,), dtype=jnp.int32)
        tree_features, tree_bins = [], []
        for level, level_key in enumerate(level_keys):
            feature, bin_, node = _grow_level(
                level_key,
                binned,
                labels_j,
                tree_weights,
                node,
                pseudo_counts,
                prior_strength,
                min_leaf_weight,
                n_nodes=2**level,
                n_classes=n_classes,
                n_feature_bins=n_feature_bins,
                features_per_split=n_try,
            )
            tree_features.append(feature)
            tree_bins.append(bin_)
        probability, weight = _leaf_distributions(
            labels_j,
            tree_weights,
            node,
            pseudo_counts,
            prior_strength,
            n_leaves=2**depth,
            n_classes=n_classes,
        )
        split_features.append(jnp.concatenate(tree_features))
        split_bins.append(jnp.concatenate(tree_bins))
        leaf_probs.append(probability)
        leaf_weights.append(weight)

    return MarkForest(
        feature_edges=edges,
        split_feature=jnp.stack(split_features),
        split_bin=jnp.stack(split_bins),
        leaf_probability=jnp.stack(leaf_probs),
        leaf_weight=jnp.stack(leaf_weights),
    )


@partial(jax.jit, static_argnames=("depth",))
def _predict_block(forest: MarkForest, binned: jax.Array, *, depth: int) -> jax.Array:
    """Mean leaf distribution ``(n_samples, n_classes)`` over trees for binned features."""
    n_samples = binned.shape[0]
    rows = jnp.arange(n_samples)

    def one_tree(
        total: jax.Array, tree: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, None]:
        split_feature, split_bin, leaf_probability = tree

        def descend(level: int, node: jax.Array) -> jax.Array:
            heap = (2**level - 1) + node
            feature = split_feature[heap]
            goes_right = binned[rows, feature] > split_bin[heap]
            return 2 * node + goes_right.astype(jnp.int32)

        leaf = node = jnp.zeros((n_samples,), dtype=jnp.int32)
        for level in range(depth):
            leaf = node = descend(level, node)
        return total + leaf_probability[leaf], None

    n_classes = forest.leaf_probability.shape[-1]
    total, _ = jax.lax.scan(
        one_tree,
        jnp.zeros((n_samples, n_classes), dtype=forest.leaf_probability.dtype),
        (forest.split_feature, forest.split_bin, forest.leaf_probability),
    )
    return total / forest.split_feature.shape[0]


def predict_mark_forest(
    forest: MarkForest, features: ArrayLike, *, block_size: int = 16_384
) -> jax.Array:
    """Predicted class distribution of each sample.

    Parameters
    ----------
    forest : MarkForest
        From :func:`fit_mark_forest`.
    features : array_like, shape (n_samples, n_features)
        Features in the units used to fit.
    block_size : int, optional
        Samples per compiled block, by default 16,384. Every block is padded to
        this size, so the kernel compiles once.

    Returns
    -------
    probability : jax.Array, shape (n_samples, n_classes)
        Mean over trees of each sample's leaf distribution; rows sum to 1.
    """
    features = jnp.asarray(features, dtype=jnp.float32)
    depth = int(np.log2(forest.leaf_probability.shape[1]))
    binned = _bin_features(features, forest.feature_edges)
    n_samples = binned.shape[0]
    blocks = []
    for start in range(0, n_samples, block_size):
        block = binned[start : start + block_size]
        n_cur = block.shape[0]
        if n_cur < block_size:
            block = jnp.pad(block, ((0, block_size - n_cur), (0, 0)))
        blocks.append(_predict_block(forest, block, depth=depth)[:n_cur])
    if not blocks:
        return jnp.zeros((0, forest.leaf_probability.shape[-1]), dtype=jnp.float32)
    return jnp.concatenate(blocks)
