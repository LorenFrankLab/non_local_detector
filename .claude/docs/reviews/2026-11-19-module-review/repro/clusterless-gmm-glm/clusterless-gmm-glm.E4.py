# Finding clusterless-gmm-glm.E4
#
# Claim: MarkMixture.responsibilities / log_component_density (the NumPy float64
# density that splits each training spike between rate maps) is never called by
# a test, and every fixture puts mark clusters 10-20 standard deviations apart,
# so responsibilities are one-hot there: dropping the mixture weights or the
# log-determinant, or transposing the precision factor, changes no asserted
# value.
#
# The finding itself is settled by reading the tests. This script measures two
# things without touching src/ or running tests:
#  [1] on the mark mixtures of the suite's own fixtures (simulation code copied
#      from the test file), how far each of three wrong implementations moves
#      the responsibilities;
#  [2] on overlapping, correlated components with unequal weights, that the
#      current implementation equals a SciPy reference and that each wrong
#      implementation does not (the direct test the suite lacks).
# Run from the repository root (a few seconds):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E4.py
#
# Observed output is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

import non_local_detector
from non_local_detector.likelihoods.clusterless_mark_glm import (
    MarkMixture,
    fit_mark_mixture,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__


def responsibilities(mixture, marks, *, weights=True, log_det=True, transpose=False):
    """MarkMixture.responsibilities with optional deliberate errors."""
    factors = mixture.precisions_cholesky
    if transpose:
        factors = np.swapaxes(factors, 1, 2)
    standardized = np.einsum("nkd,kde->nke", marks[:, None] - mixture.means[None], factors)
    log_density = -0.5 * marks.shape[1] * np.log(2 * np.pi) - 0.5 * np.sum(
        standardized**2, axis=2
    )
    if log_det:
        log_density = log_density + np.sum(
            np.log(np.diagonal(mixture.precisions_cholesky, axis1=1, axis2=2)), axis=1
        )
    if weights:
        log_density = log_density + np.log(mixture.weights)[None]
    return np.exp(log_density - logsumexp(log_density, axis=1, keepdims=True))


WRONG = {
    "mixture weights dropped": {"weights": False},
    "log-determinant dropped": {"log_det": False},
    "precision factor transposed": {"transpose": True},
}

# The two fixtures' simulations, copied from tests/likelihoods/test_clusterless_mark_glm.py
# (track_1d, and test_2d_rate_maps_match_a_sorted_fit_with_the_true_units).
DT, MARK_STD = 0.002, 4.0


def _spikes(rng, time, rate):
    is_spike = rng.random(time.size) < rate * DT
    return np.sort(time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum()))


def _simulate(rng, time, position, units):
    n_electrodes = 1 + max(unit[0] for unit in units)
    times = [[] for _ in range(n_electrodes)]
    marks = [[] for _ in range(n_electrodes)]
    for electrode, mark_mean, rate in units:
        spike_times = _spikes(rng, time, rate(position))
        times[electrode].append(spike_times)
        marks[electrode].append(
            mark_mean + MARK_STD * rng.standard_normal((spike_times.size, 4))
        )
    features = []
    for electrode_times, electrode_marks in zip(times, marks, strict=True):
        order = np.argsort(np.concatenate(electrode_times))
        features.append(np.concatenate(electrode_marks)[order])
    return features


def _gaussian_field(center, width=5.0, peak=15.0, baseline=0.5):
    center = np.atleast_1d(np.asarray(center, float))

    def rate(position):
        position = position.reshape(len(position), -1)
        distance2 = np.sum((position - center) ** 2, axis=1)
        return baseline + peak * np.exp(-0.5 * distance2 / width**2)

    return rate


def track_1d_marks():
    rng = np.random.default_rng(0)
    time = np.arange(0.0, 300.0, DT)
    position = (50.0 + 48.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    means = [np.full(4, value) for value in (60.0, 100.0, 140.0)]
    units = [
        (0, means[0], _gaussian_field(20.0)),
        (0, means[1], _gaussian_field(50.0)),
        (0, means[2], _gaussian_field(80.0)),
        (1, means[0], _gaussian_field(35.0)),
        (1, means[1], _gaussian_field(65.0)),
        (1, means[2], _gaussian_field(10.0, peak=8.0)),
    ]
    return _simulate(rng, time, position, units)


def arena_2d_marks():
    rng = np.random.default_rng(6)
    time = np.arange(0.0, 400.0, DT)
    walk = np.cumsum(rng.normal(0.0, 0.25, (time.size, 2)), axis=0)
    position = 1.0 + np.abs((walk % 156.0) - 78.0)
    means = [np.full(4, 60.0), np.full(4, 120.0)]
    units = [
        (0, means[0], _gaussian_field([25.0, 30.0], 7.0)),
        (0, means[1], _gaussian_field([55.0, 50.0], 7.0)),
    ]
    return _simulate(rng, time, position, units)


print("\n[1] The mark mixtures of the suite's own fixtures (default fit settings)")
for label, electrodes in (
    ("track_1d (unit marks 60/100/140, sd 4)", track_1d_marks()),
    ("2-D arena test (unit marks 60/120, sd 4)", arena_2d_marks()),
):
    for electrode, marks in enumerate(electrodes):
        mixture = fit_mark_mixture(marks, np.ones(len(marks)))
        package = mixture.responsibilities(marks)
        assert np.allclose(package, responsibilities(mixture, marks), rtol=0, atol=1e-13)
        moved = {
            name: np.abs(responsibilities(mixture, marks, **error) - package).max()
            for name, error in WRONG.items()
        }
        print(
            f"  {label}, electrode {electrode}: {len(marks)} spikes, "
            f"{mixture.n_components} components; largest distance of a "
            f"responsibility from 0 or 1: {np.minimum(package, 1 - package).max():.1e}"
        )
        print(
            "    largest change in any responsibility: "
            + "; ".join(f"{name} {value:.1e}" for name, value in moved.items())
        )

print("\n[2] Two overlapping, correlated components with weights 0.85 / 0.15")
covariances = np.array([[[4.0, 3.0], [3.0, 5.0]], [[9.0, -4.0], [-4.0, 6.0]]])
means = np.array([[0.0, 0.0], [2.0, 1.0]])
weights = np.array([0.85, 0.15])
# scikit-learn's convention: (m - mu) @ L is standard normal, L = inv(chol(S)).T
factors = np.stack([np.linalg.inv(np.linalg.cholesky(c)).T for c in covariances])
mixture = MarkMixture(weights=weights, means=means, precisions_cholesky=factors)
marks = np.random.default_rng(0).normal(0.0, 3.0, (500, 2))
log_joint = np.stack(
    [
        np.log(w) + multivariate_normal(m, c).logpdf(marks)
        for w, m, c in zip(weights, means, covariances, strict=True)
    ],
    axis=1,
)
reference = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
print(
    f"  package against SciPy: max |difference| "
    f"{np.abs(mixture.responsibilities(marks) - reference).max():.1e}"
)
for name, error in WRONG.items():
    changed = np.abs(responsibilities(mixture, marks, **error) - reference).max()
    print(f"  {name}: max |difference| {changed:.2f}")

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
#
# [1] The mark mixtures of the suite's own fixtures (default fit settings)
#   track_1d (unit marks 60/100/140, sd 4), electrode 0: 1869 spikes, 3 components; largest distance of a responsibility from 0 or 1: 2.4e-28
#     largest change in any responsibility: mixture weights dropped 3.6e-29; log-determinant dropped 7.9e-29; precision factor transposed 1.8e-28
#   track_1d (unit marks 60/100/140, sd 4), electrode 1: 1680 spikes, 3 components; largest distance of a responsibility from 0 or 1: 5.2e-27
#     largest change in any responsibility: mixture weights dropped 4.5e-29; log-determinant dropped 1.4e-27; precision factor transposed 4.8e-27
#   2-D arena test (unit marks 60/120, sd 4), electrode 0: 872 spikes, 2 components; largest distance of a responsibility from 0 or 1: 1.2e-52
#     largest change in any responsibility: mixture weights dropped 4.2e-53; log-determinant dropped 3.0e-56; precision factor transposed 1.2e-52
#
# [2] Two overlapping, correlated components with weights 0.85 / 0.15
#   package against SciPy: max |difference| 2.9e-15
#   mixture weights dropped: max |difference| 0.41
#   log-determinant dropped: max |difference| 0.15
#   precision factor transposed: max |difference| 0.86
