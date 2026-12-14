# Finding clusterless-gmm-glm.E6
#
# Claim: MarkMixture.log_component_density (clusterless_mark_glm.py:167-177)
# builds (n_spikes, n_components, n_features) float64 arrays for every
# positive-weight encoding spike of an electrode (not the 20,000-spike
# subsample), where a loop over components needs (n_spikes, n_features).
#
# This script measures peak host allocation (tracemalloc) at a small size. It
# times nothing.
# Run from the repository root (a few seconds, about 300 MB):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E6.py
#
# Result: CONFIRMED. Observed output is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import tracemalloc

import numpy as np
from scipy.special import logsumexp

import non_local_detector
from non_local_detector.likelihoods.clusterless_mark_glm import MarkMixture

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

MB = 1024**2
rng = np.random.default_rng(0)
n_spikes, n_components, n_features = 20_000, 32, 16
means = rng.normal(0.0, 20.0, (n_components, n_features))
factors = np.stack(
    [
        np.linalg.inv(np.linalg.cholesky(a @ a.T + n_features * np.eye(n_features))).T
        for a in rng.normal(size=(n_components, n_features, n_features))
    ]
)
mixture = MarkMixture(
    weights=rng.dirichlet(np.ones(n_components)), means=means, precisions_cholesky=factors
)
marks = means[rng.integers(n_components, size=n_spikes)] + rng.normal(
    0.0, 3.0, (n_spikes, n_features)
)


def per_component(mixture, marks):
    """Same responsibilities, holding one (n_spikes, n_features) block at a time."""
    log_joint = np.empty((len(marks), mixture.n_components))
    for k in range(mixture.n_components):
        standardized = (marks - mixture.means[k]) @ mixture.precisions_cholesky[k]
        log_joint[:, k] = (
            np.sum(np.log(np.diag(mixture.precisions_cholesky[k])))
            - 0.5 * marks.shape[1] * np.log(2 * np.pi)
            - 0.5 * np.sum(standardized**2, axis=1)
            + np.log(mixture.weights[k])
        )
    return np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))


def peak(function):
    tracemalloc.start()
    result = function(mixture, marks)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak_bytes


package, package_peak = peak(lambda mixture, marks: mixture.responsibilities(marks))
looped, looped_peak = peak(per_component)
one_array = n_spikes * n_components * n_features * 8
print(
    f"\n{n_spikes} spikes, {n_components} components, {n_features} features: one "
    f"(n_spikes, n_components, n_features) float64 array is {one_array / MB:.0f} MB"
)
print(
    f"  MarkMixture.responsibilities peak allocation: {package_peak / MB:.0f} MB "
    f"({package_peak / one_array:.2f} such arrays)"
)
print(
    f"  per-component loop peak allocation:           {looped_peak / MB:.0f} MB; "
    f"max |difference| in responsibilities {np.abs(package - looped).max():.1e}"
)
for spikes, components, features in ((500_000, 32, 31), (1_000_000, 32, 4), (100_000, 16, 4)):
    print(
        f"  extrapolated peak at {spikes} spikes, {components} components, {features} "
        f"features: {package_peak / one_array * spikes * components * features * 8 / 1024**3:.1f} GB"
    )

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
#
# 20000 spikes, 32 components, 16 features: one (n_spikes, n_components, n_features) float64 array is 78 MB
#   MarkMixture.responsibilities peak allocation: 161 MB (2.06 such arrays)
#   per-component loop peak allocation:           33 MB; max |difference| in responsibilities 4.7e-31
#   extrapolated peak at 500000 spikes, 32 components, 31 features: 7.6 GB
#   extrapolated peak at 1000000 spikes, 32 components, 4 features: 2.0 GB
#   extrapolated peak at 100000 spikes, 16 components, 4 features: 0.1 GB
