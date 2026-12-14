# Finding clusterless-gmm-glm.E3
#
# Claim: the full-covariance M-step (gmm._estimate_gaussian_covariances_full),
# which every clusterless GMM fit uses, is never compared with an independently
# computed covariance in the test suite (the two reference tests parametrize
# diag, spherical and tied only).
#
# The finding itself is settled by reading the tests. This script is the
# reference comparison the suite lacks: it shows the estimator is correct today
# and that this input separates it from two wrong implementations, so it can
# be turned into the missing test.
# Run from the repository root (a few seconds):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E3.py
#
# Observed output is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector.likelihoods.gmm import _estimate_gaussian_parameters

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

rng = np.random.default_rng(0)
n_samples, n_features, n_components, reg_covar = 600, 3, 3, 0.01
for offset in (0.0, 1e3):
    mixing = rng.normal(size=(n_components, n_features, n_features))
    labels = rng.integers(n_components, size=n_samples)
    X = (
        offset * (labels[:, None] - 1)
        + np.einsum("nd,nde->ne", rng.normal(size=(n_samples, n_features)), mixing[labels])
    ).astype(np.float32)
    # Soft responsibilities and unequal sample weights.
    resp = rng.dirichlet(np.full(n_components, 0.3), size=n_samples)
    resp = (0.2 * resp + 0.8 * np.eye(n_components)[labels]).astype(np.float32)
    sample_weight = rng.uniform(0.2, 3.0, n_samples).astype(np.float32)

    nk, means, covariances = _estimate_gaussian_parameters(
        jnp.asarray(X), jnp.asarray(resp), reg_covar, "full", jnp.asarray(sample_weight)
    )
    covariances = np.asarray(covariances, np.float64)

    # float64 NumPy reference, written from the definition.
    X64 = X.astype(np.float64)
    r = resp.astype(np.float64) * sample_weight.astype(np.float64)[:, None]
    reference = np.empty((n_components, n_features, n_features))
    for k in range(n_components):
        mean = r[:, k] @ X64 / r[:, k].sum()
        centered = X64 - mean
        reference[k] = (centered * r[:, k, None]).T @ centered / r[:, k].sum()
        reference[k] += reg_covar * np.eye(n_features)

    scale = np.abs(reference).max()
    off_diagonal = reference - np.einsum("kd,de->kde", np.einsum("kdd->kd", reference), np.eye(n_features))
    unweighted = np.empty_like(reference)
    for k in range(n_components):
        rk = resp[:, k].astype(np.float64)
        centered = X64 - rk @ X64 / rk.sum()
        unweighted[k] = (centered * rk[:, None]).T @ centered / rk.sum() + reg_covar * np.eye(n_features)
    print(
        f"component offset {offset:g}: max |package - float64 reference| / max |reference| = "
        f"{np.abs(covariances - reference).max() / scale:.2e}\n"
        f"    a diagonal-only estimator would differ by {np.abs(off_diagonal).max() / scale:.2e}; "
        f"one ignoring sample_weight by {np.abs(unweighted - reference).max() / scale:.2e}"
    )

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# component offset 0: max |package - float64 reference| / max |reference| = 3.84e-07
#     a diagonal-only estimator would differ by 3.21e-01; one ignoring sample_weight by 2.26e-02
# component offset 1000: max |package - float64 reference| / max |reference| = 6.38e-07
#     a diagonal-only estimator would differ by 1.00e+00; one ignoring sample_weight by 7.91e-02
