"""The non-local GMM kernel's joint density at every (spike, bin) pair.

``_gmm_score_bins_by_marks`` evaluates the joint (position, mark) mixture on the
Cartesian product of spikes and bins without forming the pairs, from a
position part per bin and a mark part per spike of each component's whitened
residual. These tests compare it with an independent float64 evaluation on the
formed pairs, for every covariance type, with position-mark correlations,
ill-conditioned covariances, marks far in the tails, one and many components
and more than 32 whitened dimensions; check that non-finite inputs give the
values the formed-pair scoring gives; and check that a spike's terms do not
depend on the other spikes in its block.
"""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector.likelihoods.clusterless_gmm import (
    _add_gmm_intensities,
    _gmm_score,
    _gmm_score_bins_by_marks,
    _StackedGMMs,
)
from non_local_detector.likelihoods.common import spike_blocks
from non_local_detector.likelihoods.gmm import estimate_log_gaussian_prob
from tests.conftest import FLOAT32_ROUNDING, precision_mode, tolerance

# Float32 whitened residuals of non-finite and formed marks: 1.1e-5 at
# magnitudes up to 50 (0.33 of FLOAT32_ROUNDING here, too close to it for that
# default).
FLOAT32_DENSITY = {"rtol": 1e-5, "atol": 1e-4}

# float32 rounding of the whitened residuals, as in the per-electrode bound of
# the padded-kernel tests; the ill-conditioned cases differ by 1.5e-6 relative
# (1.4e-4 at log densities of -50 to -93), beyond FLOAT32_ROUNDING.
FLOAT32_DENSITY = {"rtol": 1e-5, "atol": 1e-4}

COVARIANCE_TYPES = ["full", "tied", "diag", "spherical"]

# (n_position_dims, n_features, n_components, condition_number, tail_distance)
CASES = {
    "1d_4_marks_64_components": (1, 4, 64, None, None),
    "2d_32_marks_9_components": (2, 32, 9, None, None),
    "1d_one_component": (1, 4, 1, None, None),
    "ill_conditioned": (1, 4, 16, 1e8, None),
    "marks_in_the_tails": (2, 16, 16, None, 2500.0),
}


def _mixture(rng, n_position_dims, n_features, n_components, covariance_type, cond):
    """Means, precision Cholesky factors and weights of a joint mixture.

    Positions in cm, marks in uV. Full and tied covariances are randomly
    rotated, so positions and marks are correlated; ``cond`` spreads the
    eigenvalues (variances) over ``[1, cond]``. The factors are formed in
    float64 and rounded, so the rounded factor is the model under test.
    """
    n_dims = n_position_dims + n_features
    means = np.concatenate(
        [
            rng.uniform(0, 200, (n_components, n_position_dims)),
            rng.uniform(50, 300, (n_components, n_features)),
        ],
        axis=1,
    )

    def variances():
        if cond is not None:
            return np.geomspace(1.0, cond, n_dims)[rng.permutation(n_dims)]
        return (
            np.concatenate(
                [rng.uniform(5, 20, n_position_dims), rng.uniform(10, 40, n_features)]
            )
            ** 2
        )

    def precision_cholesky():
        rotation, _ = np.linalg.qr(rng.normal(size=(n_dims, n_dims)))
        covariance = (rotation * variances()) @ rotation.T
        return np.linalg.inv(np.linalg.cholesky(covariance)).T

    if covariance_type == "full":
        factors = np.stack([precision_cholesky() for _ in range(n_components)])
    elif covariance_type == "tied":
        factors = precision_cholesky()
    elif covariance_type == "diag":
        factors = 1 / np.sqrt(np.stack([variances() for _ in range(n_components)]))
    else:
        factors = 1 / np.sqrt(rng.uniform(25, 1600, n_components))
    weights = rng.dirichlet(np.ones(n_components))
    return means, factors, weights


def _reference_log_density(bins, marks, means, factors, weights, covariance_type):
    """Float64 log density of each formed ``[bin, mark]`` pair, (n_marks, n_bins)."""
    n_components, n_dims = means.shape
    points = np.concatenate(
        [
            np.tile(bins, (len(marks), 1)),
            np.repeat(marks, len(bins), axis=0),
        ],
        axis=1,
    )
    if covariance_type == "full":
        upper = factors
    elif covariance_type == "tied":
        upper = np.broadcast_to(factors, (n_components, n_dims, n_dims))
    elif covariance_type == "diag":
        upper = np.stack([np.diag(f) for f in factors])
    else:
        upper = np.stack([np.eye(n_dims) * f for f in factors])
    per_component = [
        np.log(weights[k])
        + np.sum(np.log(np.diag(upper[k])))
        - 0.5 * n_dims * np.log(2 * np.pi)
        - 0.5 * np.sum(((points - means[k]) @ upper[k]) ** 2, axis=1)
        for k in range(n_components)
    ]
    return logsumexp(per_component, axis=0).reshape(len(marks), len(bins))


def _inputs(case, covariance_type, dtype, seed=0):
    n_position_dims, n_features, n_components, cond, tail = CASES[case]
    rng = np.random.default_rng(seed)
    means, factors, weights = _mixture(
        rng, n_position_dims, n_features, n_components, covariance_type, cond
    )
    if n_position_dims == 1:
        bins = np.linspace(0, 200, 60)[:, None]
    else:
        grid = np.linspace(0, 200, 8)
        bins = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    component = rng.integers(0, n_components, 40)
    marks = means[component, n_position_dims:] + rng.normal(0, 20, (40, n_features))
    if tail is not None:
        direction = rng.normal(size=marks.shape)
        marks += tail * direction / np.linalg.norm(direction, axis=1, keepdims=True)
    # The model under test is the one rounded to the working dtype.
    model = [np.asarray(a, dtype) for a in (means, factors, weights)]
    return bins.astype(dtype), marks.astype(dtype), model


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
@pytest.mark.parametrize("case", list(CASES))
def test_density_matches_float64_reference_on_formed_pairs(case, covariance_type, x64):
    dtype = np.float64 if x64 else np.float32
    bins, marks, model = _inputs(case, covariance_type, dtype)
    expected = _reference_log_density(
        *(np.asarray(a, np.float64) for a in (bins, marks, *model)), covariance_type
    )
    with precision_mode(x64):
        actual = np.asarray(
            _gmm_score_bins_by_marks(
                jnp.asarray(bins),
                jnp.asarray(marks),
                tuple(jnp.asarray(a) for a in model),
                covariance_type,
            )
        )
    assert actual.shape == (len(marks), len(bins))
    assert actual.dtype == dtype
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, **tolerance(x64, FLOAT32_DENSITY))


@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
def test_non_finite_marks_score_as_on_formed_pairs(covariance_type):
    """A NaN mark gives NaN; an overflowing distance gives ``-inf``; a
    zero-weight component adds nothing."""
    bins, marks, (means, factors, weights) = _inputs(
        "1d_4_marks_64_components", covariance_type, np.float32
    )
    marks[0, 1] = np.nan
    marks[1] = 1e25
    weights[3] = 0.0
    parameters = tuple(jnp.asarray(a) for a in (means, factors, weights))
    actual = np.asarray(
        _gmm_score_bins_by_marks(
            jnp.asarray(bins), jnp.asarray(marks), parameters, covariance_type
        )
    )
    points = jnp.concatenate(
        [
            jnp.tile(jnp.asarray(bins), (len(marks), 1)),
            jnp.repeat(jnp.asarray(marks), len(bins), axis=0),
        ],
        axis=1,
    )
    formed = np.asarray(_gmm_score(points, parameters, covariance_type)).reshape(
        actual.shape
    )
    assert np.all(np.isnan(actual[0]))
    assert np.all(np.isnan(formed[0]))
    assert np.all(np.isneginf(actual[1]))
    assert np.all(np.isneginf(formed[1]))
    assert np.all(np.isfinite(actual[2:]))
    np.testing.assert_allclose(actual[2:], formed[2:], **FLOAT32_DENSITY)


@pytest.mark.parametrize("covariance_type", ["full", "diag"])
def test_spike_terms_do_not_depend_on_the_spike_block(covariance_type):
    """Each spike's terms are the same, to rounding, for every spike block size."""
    bins, marks, model = _inputs(
        "2d_32_marks_9_components", covariance_type, np.float32
    )
    rng = np.random.default_rng(1)
    n_spikes = len(marks)
    # Far below the place terms, so the terms compared are the densities.
    log_background = rng.normal(-1000, 5, n_spikes).astype(np.float32)
    log_occupancy = jnp.asarray(rng.normal(-5, 1, len(bins)).astype(np.float32))

    def spike_terms(block_rows):
        blocks, _ = spike_blocks(
            [(0, marks, log_background, np.arange(n_spikes))],
            n_spikes,
            [marks.shape[1]],
            block_rows,
            pad_with_last=False,
        )
        return np.asarray(
            _add_gmm_intensities(
                jnp.zeros((n_spikes, len(bins)), jnp.float32),
                blocks,
                jnp.asarray(bins),
                _StackedGMMs(
                    *(jnp.asarray(a)[None] for a in model),
                    jnp.asarray([model[0].shape[1]], jnp.float32),
                ),
                jnp.log(jnp.asarray([5.0], jnp.float32)),
                log_occupancy,
                covariance_type=covariance_type,
                indices_are_sorted=True,
            )
        )

    one_block = spike_terms(1000)
    assert np.all(np.isfinite(one_block))
    assert np.all(one_block > log_background[:, None] + 100)
    # Each block size and count is its own compiled program, so the last bits
    # can differ; a spike that read another spike's row would be off by nats.
    for block_rows in (16, 7, 1):
        np.testing.assert_allclose(
            spike_terms(block_rows),
            one_block,
            **FLOAT32_ROUNDING,
            err_msg=f"block_rows={block_rows}",
        )


def _padded(model, covariance_type, n_features, n_components):
    """``model`` with ``n_features`` zero-mean, unit-precision features and
    ``n_components`` zero-weight copies of its first component appended."""
    means, factors, weights = (np.asarray(a) for a in model)
    width = means.shape[1] + n_features
    if covariance_type in ("full", "tied"):
        padded = np.broadcast_to(
            np.eye(width, dtype=factors.dtype), (*factors.shape[:-2], width, width)
        ).copy()
        padded[..., : width - n_features, : width - n_features] = factors
        factors = padded
    elif covariance_type == "diag":
        factors = np.pad(factors, ((0, 0), (0, n_features)), constant_values=1)
    if covariance_type != "tied":
        factors = np.concatenate([factors, np.repeat(factors[:1], n_components, 0)])
    means = np.pad(means, ((0, 0), (0, n_features)))
    means = np.concatenate([means, np.repeat(means[:1], n_components, 0)])
    return means, factors, np.pad(weights, (0, n_components))


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("covariance_type", COVARIANCE_TYPES)
def test_padded_features_and_components_change_no_density(covariance_type, x64):
    """Zero-padded marks under padded features and zero-weight components score
    as the unpadded mixture: the normalizer and log-determinant count only the
    mixture's own dimensions."""
    dtype = np.float64 if x64 else np.float32
    bins, marks, model = _inputs("1d_4_marks_64_components", covariance_type, dtype)
    n_dims = model[0].shape[1]
    padded = _padded(model, covariance_type, 3, 5)
    padded_marks = np.pad(marks, ((0, 0), (0, 3)))
    points = np.concatenate([np.repeat(bins[:1], len(marks), 0), marks], axis=1)
    padded_points = np.pad(points, ((0, 0), (0, 3)))
    with precision_mode(x64):
        own = tuple(jnp.asarray(a) for a in model)
        padded = tuple(jnp.asarray(a) for a in padded)
        n_dims = jnp.asarray(n_dims, dtype)
        np.testing.assert_allclose(
            _gmm_score_bins_by_marks(
                jnp.asarray(bins),
                jnp.asarray(padded_marks),
                padded,
                covariance_type,
                n_dims,
            ),
            _gmm_score_bins_by_marks(
                jnp.asarray(bins), jnp.asarray(marks), own, covariance_type
            ),
            **tolerance(x64, FLOAT32_ROUNDING),
        )
        means, precisions_chol, weights = padded
        np.testing.assert_allclose(
            logsumexp(
                estimate_log_gaussian_prob(
                    jnp.asarray(padded_points),
                    means,
                    precisions_chol,
                    covariance_type,
                    n_dims,
                )
                + jnp.log(weights),
                axis=1,
            ),
            _gmm_score(jnp.asarray(points), own, covariance_type),
            **tolerance(x64, FLOAT32_ROUNDING),
        )
