"""Tests for the JAX random-forest conditional distribution estimator (mark -> position bin)."""

import jax
import numpy as np
import pytest

from non_local_detector.likelihoods.mark_forest import (
    fit_mark_forest,
    predict_mark_forest,
)

N_CLASSES = 4


def _threshold_data(n: int, seed: int, signal: float = 0.9):
    """Class = floor(4 * x0) with probability ``signal``, else uniform; x1 is irrelevant."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n, 2))
    true_class = np.minimum((x[:, 0] * N_CLASSES).astype(int), N_CLASSES - 1)
    noise = rng.uniform(size=n) > signal
    labels = np.where(noise, rng.integers(0, N_CLASSES, size=n), true_class)
    return x, labels, true_class


def _log_loss(prob: np.ndarray, labels: np.ndarray) -> float:
    return float(-np.mean(np.log(prob[np.arange(len(labels)), labels])))


@pytest.fixture(scope="module")
def informative_fit():
    x, labels, _ = _threshold_data(20_000, seed=0)
    return fit_mark_forest(
        x, labels, N_CLASSES, n_trees=16, depth=6, min_leaf_weight=50.0, key=0
    )


@pytest.mark.unit
def test_probabilities_are_positive_and_normalized(informative_fit):
    x, _, _ = _threshold_data(1_000, seed=1)
    prob = np.asarray(predict_mark_forest(informative_fit, x))
    assert prob.shape == (1_000, N_CLASSES)
    assert np.all(prob > 0.0)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=1e-5)


@pytest.mark.unit
def test_recovers_known_conditional_and_ignores_irrelevant_feature(informative_fit):
    x, _, true_class = _threshold_data(5_000, seed=2)
    # Stay away from the class boundaries, where the binned thresholds are inexact.
    interior = np.abs(x[:, 0] * N_CLASSES - np.round(x[:, 0] * N_CLASSES)) > 0.05
    prob = np.asarray(predict_mark_forest(informative_fit, x))
    expected = 0.9 + 0.1 / N_CLASSES
    p_true = prob[np.arange(len(x)), true_class][interior]
    assert abs(np.median(p_true) - expected) < 0.03

    shuffled = x.copy()
    shuffled[:, 1] = np.random.default_rng(3).permutation(shuffled[:, 1])
    prob_shuffled = np.asarray(predict_mark_forest(informative_fit, shuffled))
    assert np.mean(np.abs(prob_shuffled - prob)) < 0.02


@pytest.mark.unit
def test_pure_noise_labels_stay_calibrated():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(20_000, 5))
    labels = rng.integers(0, N_CLASSES, size=20_000)
    forest = fit_mark_forest(
        x, labels, N_CLASSES, n_trees=16, depth=8, min_leaf_weight=100.0, key=1
    )
    x_test = rng.normal(size=(5_000, 5))
    labels_test = rng.integers(0, N_CLASSES, size=5_000)
    prob = np.asarray(predict_mark_forest(forest, x_test))
    prior_loss = np.log(N_CLASSES)
    assert _log_loss(prob, labels_test) < prior_loss + 0.01


@pytest.mark.unit
def test_held_out_log_loss_beats_prior_on_informative_data(informative_fit):
    x, labels, _ = _threshold_data(5_000, seed=5)
    prob = np.asarray(predict_mark_forest(informative_fit, x))
    assert _log_loss(prob, labels) < np.log(N_CLASSES) - 0.8


@pytest.mark.unit
def test_same_key_gives_identical_forest():
    x, labels, _ = _threshold_data(5_000, seed=6)
    a = fit_mark_forest(x, labels, N_CLASSES, n_trees=4, depth=5, key=7)
    b = fit_mark_forest(x, labels, N_CLASSES, n_trees=4, depth=5, key=7)
    for leaf_a, leaf_b in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf_a), np.asarray(leaf_b))


@pytest.mark.unit
def test_reachable_leaves_respect_min_leaf_weight():
    x, labels, _ = _threshold_data(10_000, seed=8)
    forest = fit_mark_forest(
        x, labels, N_CLASSES, n_trees=4, depth=8, min_leaf_weight=80.0, key=9
    )
    counts = np.asarray(forest.leaf_weight)
    reached = counts > 0
    assert np.all(counts[reached] >= 80.0 - 1e-3)


def _mark_like_data(
    n: int, seed: int, n_units: int = 8, n_dims: int = 10, n_classes: int = 20
):
    """Overlapping Gaussian 'units' in mark space, each with a Gaussian place field over class bins."""
    rng = np.random.default_rng(seed)
    means = np.random.default_rng(100).normal(scale=1.5, size=(n_units, n_dims))
    centers = np.random.default_rng(101).uniform(0, n_classes, size=n_units)
    field = (
        np.exp(-0.5 * ((np.arange(n_classes)[None, :] - centers[:, None]) / 2.5) ** 2)
        + 0.05
    )
    field /= field.sum(axis=1, keepdims=True)
    unit = rng.integers(0, n_units, size=n)
    x = means[unit] + rng.normal(size=(n, n_dims))
    cumulative = np.cumsum(field[unit], axis=1)
    labels = np.minimum(
        (rng.uniform(size=(n, 1)) > cumulative).sum(axis=1), n_classes - 1
    )
    return x, labels


@pytest.mark.unit
def test_matches_sklearn_random_forest_on_mark_like_data():
    """Same calibration and probabilities as sklearn's forest at matched settings.

    Measured on this problem (64 trees, depth 10): log loss 2.4951-2.5099 vs
    sklearn 2.4983-2.5102 at its best prior mixing, mean |difference| in
    probability 0.004-0.005.
    """
    from sklearn.ensemble import RandomForestClassifier

    n_classes = 20
    x, labels = _mark_like_data(20_000, seed=0)
    x_test, labels_test = _mark_like_data(5_000, seed=1)
    prior = np.bincount(labels, minlength=n_classes) / len(labels)

    forest = fit_mark_forest(
        x, labels, n_classes, n_trees=32, depth=10, min_leaf_weight=100.0, key=0
    )
    prob = np.asarray(predict_mark_forest(forest, x_test))
    reference = RandomForestClassifier(
        n_estimators=32,
        max_depth=10,
        min_samples_leaf=50,
        max_features="sqrt",
        random_state=0,
    ).fit(x, labels)
    raw = reference.predict_proba(x_test)
    reference_loss, mix = min(
        (_log_loss((1 - eps) * raw + eps * prior, labels_test), eps)
        for eps in (1e-3, 3e-3, 1e-2, 3e-2)
    )
    reference_prob = (1 - mix) * raw + mix * prior

    assert _log_loss(prob, labels_test) < reference_loss + 0.01
    assert np.mean(np.abs(prob - reference_prob)) < 0.01


@pytest.mark.unit
def test_class_absent_from_training_still_splits_and_keeps_positive_probability():
    """A class with no training samples must not stop splitting or get probability zero."""
    x, labels, _ = _threshold_data(10_000, seed=11)
    n_classes = N_CLASSES + 1  # class 4 never occurs
    forest = fit_mark_forest(
        x, labels, n_classes, n_trees=4, depth=4, min_leaf_weight=50.0, key=12
    )
    assert np.any(np.asarray(forest.split_bin) < 31)  # some node split
    prob = np.asarray(predict_mark_forest(forest, x[:500]))
    assert np.all(np.isfinite(prob))
    assert np.all(prob[:, N_CLASSES] > 0.0)
    np.testing.assert_allclose(prob.sum(axis=1), 1.0, rtol=1e-5)


@pytest.mark.unit
def test_rejects_labels_outside_classes():
    x, labels, _ = _threshold_data(100, seed=10)
    with pytest.raises(ValueError, match="labels"):
        fit_mark_forest(x, labels + N_CLASSES, N_CLASSES, n_trees=1, depth=2)
