"""Unit tests for the JAX ``GaussianMixtureModel`` EM implementation.

These cover behavioral guarantees beyond the EM convergence diagnostics in
``test_gmm_convergence.py``: stale-state handling on refit, partial
user-init behavior, multi-restart initialization, input validation, and
singular-covariance error reporting.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common import host_floating, padded_sample_count
from non_local_detector.likelihoods.gmm import (
    GaussianMixtureModel,
    _em_fit_checked,
    _em_fit_while_loop,
    _em_inputs,
    _estimate_gaussian_covariances_tied,
    _estimate_gaussian_parameters,
    _zero_weight_padded,
    as_floating,
    compute_precision_cholesky,
)
from tests.conftest import precision_mode
from tests.likelihoods.conftest import count_compilations


@pytest.fixture
def key():
    return jax.random.PRNGKey(0)


def _three_clusters(seed: int = 42, n: int = 200, scale: float = 0.4) -> jax.Array:
    """Three well-separated 2-D Gaussian clusters."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(
        np.vstack(
            [
                rng.normal([0.0, 0.0], scale, (n, 2)),
                rng.normal([6.0, 6.0], scale, (n, 2)),
                rng.normal([0.0, 7.0], scale, (n, 2)),
            ]
        ).astype(np.float64)
    )


def _two_clusters(seed: int = 1, n: int = 80, scale: float = 0.3) -> jax.Array:
    """Two well-separated 2-D Gaussian clusters."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(
        np.vstack(
            [
                rng.normal([0.0, 0.0], scale, (n, 2)),
                rng.normal([6.0, 6.0], scale, (n, 2)),
            ]
        ).astype(np.float64)
    )


# ---------------------------------------------------------------------
# Refit must not retain stale state
# ---------------------------------------------------------------------
def test_refit_after_total_failure_does_not_retain_stale_fit(key):
    """A refit whose every restart fails must raise, not silently keep the
    previous fit's parameters.

    Regression: ``fit`` reset only ``converged_``/``n_iter_`` but not
    ``weights_``/``means_``/``covariances_``. After a successful fit, a second
    fit that fully fails left the stale (now-misleading) parameters in place,
    the ``weights_ is None`` guard never fired, and the model reported
    ``converged_=False, n_iter_=0`` while still holding the old fit.
    """
    good = _two_clusters()
    # Identical points -> singular empirical covariance with reg_covar=0, so
    # every EM restart yields a NaN lower bound and no restart wins.
    degenerate = jnp.ones((60, 2), dtype=good.dtype)

    model = GaussianMixtureModel(n_components=2, reg_covar=0.0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(good, key)
    assert model.weights_ is not None  # first fit succeeded

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="GMM fitting failed"):
            model.fit(degenerate, key)
    # The failed refit must not leave the previous fit's parameters in place.
    assert model.weights_ is None


# ---------------------------------------------------------------------
# Partial user init must not collapse to a degenerate solution
# ---------------------------------------------------------------------
def test_partial_user_init_only_weights_does_not_collapse(key):
    """Providing only ``weights_init`` must not collapse every component onto
    the global mean.

    Regression: any user init sent the model down a branch that filled the
    *missing* means with ``n_components`` copies of the global mean and
    identical covariances. EM cannot break that symmetry, so it converged
    instantly to a 1-component solution. Missing pieces should instead come
    from the responsibility-based init (sklearn parity).
    """
    X = _three_clusters()
    true_centers = np.array([[0.0, 0.0], [6.0, 6.0], [0.0, 7.0]])

    model = GaussianMixtureModel(
        n_components=3,
        covariance_type="full",
        weights_init=jnp.asarray([0.2, 0.3, 0.5]),
        random_state=0,
        max_iter=100,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, key)
    means = np.asarray(model.means_)

    # The bug produced three identical rows (all == global mean).
    assert not np.allclose(means, means[0], atol=1e-2), (
        f"Components collapsed to identical means:\n{means}"
    )
    # Each true cluster center should be recovered by some fitted mean.
    for c in true_centers:
        assert np.min(np.linalg.norm(means - c, axis=1)) < 1.0, (
            f"No fitted mean near true center {c}; means=\n{means}"
        )


def test_partial_user_init_only_means_are_respected(key):
    """User-provided ``means_init`` must be used verbatim as the initial means
    while the missing weights/covariances come from the resp-based init."""
    X = _three_clusters()
    means_init = jnp.asarray([[0.0, 0.0], [6.0, 6.0], [0.0, 7.0]])
    model = GaussianMixtureModel(
        n_components=3, covariance_type="full", means_init=means_init, random_state=0
    )
    params = model._initialize_parameters(X, key, em_inputs=_em_inputs(X, None))
    init_weights, init_means, init_cov = params
    # Provided means used as-is at initialization.
    assert np.allclose(np.asarray(init_means), np.asarray(means_init))
    # Missing weights default to the resp-based estimate (a valid simplex).
    assert np.isclose(float(np.asarray(init_weights).sum()), 1.0, atol=1e-6)
    # Missing covariances come from the resp-based init (real cluster spread,
    # scale ~0.4**2), not the old tiled-identity default.
    assert init_cov.shape == (3, 2, 2)
    identity_stack = np.broadcast_to(np.eye(2), (3, 2, 2))
    assert not np.allclose(np.asarray(init_cov), identity_stack, atol=1e-2), (
        "Missing covariances were filled with identity instead of the "
        "responsibility-based cluster covariances"
    )


# ---------------------------------------------------------------------
# KMeans n_init restarts must actually differ
# ---------------------------------------------------------------------
def test_kmeans_restarts_differ_across_inits(key):
    """With ``init_params='kmeans'`` and a fixed ``random_state``, restarts
    beyond the first must use distinct KMeans seeds.

    Regression: ``_initialize_kmeans_resp`` ignored the per-restart key and
    seeded every KMeans with ``self.random_state``, so all ``n_init`` restarts
    produced byte-identical responsibilities and ``n_init`` did nothing for the
    default ``kmeans`` init.
    """
    X = _three_clusters()
    model = GaussianMixtureModel(
        n_components=3, init_params="kmeans", n_init=5, random_state=0
    )
    init_keys = jax.random.split(key, model.n_init)
    resps = [
        np.asarray(model._initialize_kmeans_resp(X, init_keys[i], init_index=i))
        for i in range(model.n_init)
    ]
    assert any(
        not np.array_equal(resps[0], resps[i]) for i in range(1, model.n_init)
    ), "All kmeans restarts produced identical responsibilities"


def test_kmeans_first_restart_preserves_random_state(key):
    """The primary restart (index 0) with a set ``random_state`` must keep
    using that seed directly, so single-init fits stay byte-identical to a
    direct ``KMeans(random_state=...)``."""
    from sklearn.cluster import KMeans

    X = _three_clusters()
    model = GaussianMixtureModel(
        n_components=3, init_params="kmeans", n_init=5, random_state=0
    )
    init_keys = jax.random.split(key, model.n_init)
    resp0 = np.asarray(model._initialize_kmeans_resp(X, init_keys[0], init_index=0))

    km = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=0).fit(
        np.asarray(X)
    )
    ref = np.zeros((X.shape[0], 3), dtype=resp0.dtype)
    ref[np.arange(X.shape[0]), km.labels_] = 1.0
    assert np.array_equal(resp0, ref)


# ---------------------------------------------------------------------
# Validate init arrays and fit inputs
# ---------------------------------------------------------------------
def test_weights_init_wrong_length_raises():
    """``weights_init`` whose length != n_components is rejected at
    construction with a ``ValidationError`` (not a deep broadcasting error)."""
    with pytest.raises(ValidationError, match="weights_init has the wrong shape"):
        GaussianMixtureModel(n_components=3, weights_init=jnp.asarray([0.5, 0.5]))


def test_weights_init_not_summing_to_one_raises():
    """``weights_init`` must sum to 1."""
    with pytest.raises(
        ValidationError, match="weights_init must be a valid probability"
    ):
        GaussianMixtureModel(n_components=3, weights_init=jnp.asarray([0.2, 0.2, 0.2]))


def test_weights_init_negative_entry_raises():
    """A negative ``weights_init`` entry that still sums to 1 must be rejected
    at construction.

    Otherwise ``jnp.log(weights)`` produces NaN deep in EM, which ``fit`` would
    misreport as a singular covariance (wrong remedy for the user).
    """
    with pytest.raises(
        ValidationError, match="weights_init must be finite and nonnegative"
    ):
        GaussianMixtureModel(n_components=2, weights_init=jnp.asarray([-0.2, 1.2]))


def test_nonfinite_X_raises_validation_error(key):
    """Non-finite ``X`` is rejected with a clear ``ValidationError`` rather than
    an opaque sklearn KMeans error or a misleading singular-covariance error."""
    X = np.array(_two_clusters())  # writable copy
    X[0, 0] = np.nan
    model = GaussianMixtureModel(n_components=2, random_state=0)
    with pytest.raises(ValidationError, match="X contains non-finite values"):
        model.fit(jnp.asarray(X), key)


@pytest.mark.parametrize("weighted", [False, True])
def test_masked_X_raises_validation_error(key, weighted):
    """A NumPy masked ``X`` is rejected: converting it would drop the mask and
    fit the masked values, here a far-off sentinel."""
    X = np.array(_two_clusters())
    mask = np.zeros(X.shape, dtype=bool)
    mask[:5] = True
    X[mask] = -9999.0
    model = GaussianMixtureModel(n_components=2, random_state=0)
    with pytest.raises(ValidationError, match="numpy masked arrays are not supported"):
        model.fit(
            np.ma.masked_array(X, mask=mask),
            key,
            sample_weight=np.ones(len(X)) if weighted else None,
        )


@pytest.mark.parametrize("as_list", [False, True], ids=["ndarray", "list"])
def test_fit_and_as_floating_convert_large_int64_alike(as_list):
    """With 64-bit mode off, ``as_floating`` gives int64 values beyond int32
    the float values ``fit`` converts them to on the host, instead of
    wrapping them to int32 on upload (2**33 would become 0)."""
    marks = np.arange(6, dtype=np.int64).reshape(3, 2) * 1024 + 2**33
    expected = marks.astype(np.float32)
    marks_input = marks.tolist() if as_list else marks
    with precision_mode(False):
        np.testing.assert_array_equal(host_floating(marks_input), expected)
        converted = as_floating(marks_input)
        assert converted.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(converted), expected)


def test_means_init_wrong_n_components_raises():
    """``means_init`` with the wrong leading dimension is rejected at
    construction."""
    with pytest.raises(ValidationError, match="means_init has the wrong shape"):
        GaussianMixtureModel(n_components=3, means_init=jnp.zeros((2, 4)))


def test_means_init_wrong_n_features_raises(key):
    """``means_init`` whose feature dimension disagrees with X is rejected at
    fit time."""
    X = _three_clusters()  # 2 features
    model = GaussianMixtureModel(n_components=3, means_init=jnp.zeros((3, 5)))
    with pytest.raises(ValidationError, match="means_init feature dimension"):
        model.fit(X, key)


def test_sample_weight_wrong_length_raises(key):
    """``sample_weight`` whose length != n_samples is rejected."""
    X = _two_clusters()
    model = GaussianMixtureModel(n_components=2, random_state=0)
    with pytest.raises(ValidationError, match="sample_weight has the wrong length"):
        model.fit(X, key, sample_weight=jnp.ones(X.shape[0] - 1))


def test_covariances_init_wrong_shape_raises(key):
    """``covariances_init`` inconsistent with ``covariance_type`` is rejected
    at fit time (full expects (n_components, n_features, n_features))."""
    X = _three_clusters()  # 2 features
    model = GaussianMixtureModel(
        n_components=3, covariance_type="full", covariances_init=jnp.zeros((3, 5, 5))
    )
    with pytest.raises(ValidationError, match="covariances_init shape is inconsistent"):
        model.fit(X, key)


# ---------------------------------------------------------------------
# Singular-covariance failures get an actionable error
# ---------------------------------------------------------------------
def test_singular_covariance_raises_actionable_error(key):
    """When every restart collapses to a singular covariance (NaN lower
    bound), ``fit`` raises a ``RuntimeError`` that names the cause and the
    ``reg_covar`` remedy instead of a bare ``"Fitting failed."``.
    """
    degenerate = jnp.ones((60, 2), dtype=jnp.float32)
    model = GaussianMixtureModel(n_components=2, reg_covar=0.0, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(RuntimeError, match="reg_covar"):
            model.fit(degenerate, key)


def test_discarded_restarts_are_reported(key):
    """Restarts whose covariance turns singular are dropped with a warning.

    Five duplicated points let some KMeans restarts collapse a component onto
    them with ``reg_covar=0``; the others fit the two clusters.
    """
    rng = np.random.default_rng(0)
    X = jnp.asarray(
        np.vstack(
            [
                np.zeros((5, 2)),
                rng.normal([4.0, 4.0], 1.0, (100, 2)),
                rng.normal([-4.0, 4.0], 1.0, (100, 2)),
            ]
        ).astype(np.float32)
    )
    model = GaussianMixtureModel(
        n_components=3,
        reg_covar=0.0,
        n_init=8,
        kmeans_init="random",
        random_state=0,
    )
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        model.fit(X, key)
    reports = [
        str(w.message) for w in record if "restarts were discarded" in str(w.message)
    ]
    assert len(reports) == 1
    n_discarded = int(reports[0].split(" of ")[0])
    assert 0 < n_discarded < model.n_init
    assert "reg_covar" in reports[0]
    assert np.all(np.isfinite(np.asarray(model.means_)))


# ---------------------------------------------------------------------
# Tied covariance parameterization
# ---------------------------------------------------------------------
def test_tied_covariance_fractional_weights_divide_by_sum_w():
    """The tied covariance divides the scatter by the total weight, not by 1.0.

    With fractional sample weights whose total is < 1, dividing by ``max(sum_w, 1.0)``
    would bias the covariance down by ``1 / sum_w``; the fit floors at ``eps`` instead.
    """
    rng = np.random.default_rng(0)
    n_samples, n_features, n_components = 60, 2, 2
    X = jnp.asarray(rng.standard_normal((n_samples, n_features)))
    resp = jnp.asarray(rng.random((n_samples, n_components)))
    resp = resp / resp.sum() * 0.5  # total weight sum_w == 0.5 (fractional)
    nk = resp.sum(axis=0)
    # The centered-scatter identity needs actual weighted means. GPU default
    # matmul precision can round these enough to invalidate the NumPy reference.
    means = jnp.matmul(resp.T, X, precision=jax.lax.Precision.HIGHEST) / nk[:, None]

    cov = _estimate_gaussian_covariances_tied(resp, X, nk, means, reg_covar=0.0)

    Xn, respn, nkn, meansn = (np.asarray(a) for a in (X, resp, nk, means))
    w = respn.sum(axis=1)
    scatter = Xn.T @ (Xn * w[:, None]) - (nkn * meansn.T) @ meansn
    expected = scatter / w.sum()  # divide by sum_w == 0.5
    assert np.allclose(np.asarray(cov), expected, rtol=1e-5, atol=1e-6)
    # Dividing by `max(sum_w, 1.0)` instead would halve it.
    assert not np.allclose(np.asarray(cov), scatter / 1.0, rtol=1e-2)


def test_tied_score_samples_matches_analytic_gaussian():
    """A tied GMM's score_samples equals ``logsumexp_k[log w_k + log N(x|mu_k, Sigma)]``.

    Exercises the ``tied`` branch of ``estimate_log_gaussian_prob`` (the shared-
    covariance Mahalanobis reduction), which no other test covered.
    """
    rng = np.random.default_rng(1)
    n_components, n_features, n_samples = 3, 2, 40
    means = rng.standard_normal((n_components, n_features))
    a = rng.standard_normal((n_features, n_features))
    cov = a @ a.T + np.eye(n_features)  # a shared SPD covariance
    weights = rng.random(n_components)
    weights = weights / weights.sum()
    X = rng.standard_normal((n_samples, n_features))

    gmm = GaussianMixtureModel(n_components=n_components, covariance_type="tied")
    gmm.weights_ = jnp.asarray(weights)
    gmm.means_ = jnp.asarray(means)
    gmm.covariances_ = jnp.asarray(cov)
    gmm.precisions_chol_ = compute_precision_cholesky(jnp.asarray(cov), "tied")

    actual = np.asarray(gmm.score_samples(jnp.asarray(X)))

    inv = np.linalg.inv(cov)
    _, logdet = np.linalg.slogdet(cov)

    def log_mvn(x, mu):
        diff = x - mu
        maha = np.einsum("nd,de,ne->n", diff, inv, diff)
        return -0.5 * (n_features * np.log(2 * np.pi) + logdet + maha)

    comp = np.stack(
        [np.log(weights[k]) + log_mvn(X, means[k]) for k in range(n_components)],
        axis=1,
    )
    expected = logsumexp(comp, axis=1)
    assert np.allclose(actual, expected, rtol=1e-4, atol=1e-4)


def test_gmm_diag_variance_floor_warns(key):
    """A diag/spherical variance clamped to the 1e-10 floor warns (not silent).

    Two tight clusters whose within-cluster spread (~1e-7) gives a variance below
    the 1e-10 floor; with reg_covar=0 the precision is clamped rather than raised
    (unlike full/tied, which surface a singular covariance as an error). The clamp
    used to be silent.
    """
    model = GaussianMixtureModel(
        n_components=2,
        covariance_type="spherical",
        reg_covar=0.0,
        random_state=0,
    )
    X = jnp.array([[0.0], [1e-7], [2e-7], [10.0], [10.0 + 1e-7], [10.0 + 2e-7]])
    with pytest.warns(UserWarning, match="variance hit the 1e-10 floor"):
        model.fit(X, key)


# ---------------------------------------------------------------------
# Weighted refits share compiled kernels


def test_weighted_refits_with_nearby_kept_counts_share_compiled_kernels(key):
    """EM weights change which rows a weighted fit keeps. Refits whose kept
    counts pad to the same size reuse the compiled estimate and EM loop."""
    X = _three_clusters(n=100)
    first = np.ones(X.shape[0])
    first[:30] = 0.0
    second = np.ones(X.shape[0])
    second[:10] = 0.0
    assert padded_sample_count(270) == padded_sample_count(290)
    kernels = (_estimate_gaussian_parameters, _em_fit_checked)
    for kernel in kernels:
        kernel.clear_cache()
    for weights in (first, second):
        GaussianMixtureModel(n_components=3, random_state=0).fit(
            X, key, sample_weight=weights
        )
    assert [kernel._cache_size() for kernel in kernels] == [1, 1]


@pytest.mark.parametrize("init_params", ["kmeans", "random"])
def test_padded_weighted_fit_matches_em_on_the_kept_rows(key, init_params):
    """Padding the kept rows with zero-weight copies leaves the fit unchanged."""
    X = np.asarray(_three_clusters(n=100), np.float32)
    weights = np.random.default_rng(5).uniform(0.2, 1.0, X.shape[0])
    weights[::7] = 0.0
    model = GaussianMixtureModel(
        n_components=3, random_state=0, init_params=init_params
    ).fit(jnp.asarray(X), key, sample_weight=weights)

    kept = weights > 0
    rescaled = weights[kept] / weights[kept].max()
    rescaled *= kept.sum() / rescaled.sum()
    sample_weight = jnp.asarray(rescaled, jnp.float32)
    X_kept = jnp.asarray(X[kept])
    init_key = jax.random.split(key, 1)[0]
    resp = (
        model._initialize_kmeans_resp(X_kept, init_key, 0, sample_weight=sample_weight)
        if init_params == "kmeans"
        else model._initialize_random(X_kept, init_key)
    )
    nk, means, covariances = _estimate_gaussian_parameters(
        X_kept, resp, model.reg_covar, "full", sample_weight
    )
    (weights_, means_, covariances_), lower_bound, _, _ = _em_fit_while_loop(
        X_kept,
        (nk / nk.sum(), means, covariances),
        model.tol,
        model.max_iter,
        model.reg_covar,
        "full",
        sample_weight,
    )
    for actual, expected in (
        (model.weights_, weights_),
        (model.means_, means_),
        (model.covariances_, covariances_),
        (model.lower_bound_, lower_bound),
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def _partly_weighted(n_rows: int) -> np.ndarray:
    """Positive weights of varied size, with every seventh row zero."""
    weights = np.random.default_rng(5).uniform(0.2, 1.0, n_rows)
    weights[::7] = 0.0
    return weights


@pytest.mark.parametrize("covariance_type", ["full", "tied", "diag", "spherical"])
def test_fit_padded_to_a_larger_shared_size_matches_its_own_size(
    key, x64, covariance_type
):
    """Padding a weighted fit to a size shared with larger fits adds only
    zero-weight rows: the fit, its iterations and its convergence match."""
    X = np.asarray(_three_clusters(n=100))
    weights = _partly_weighted(X.shape[0])
    n_kept = int(np.count_nonzero(weights))
    shared_size = padded_sample_count(4 * n_kept)
    assert shared_size > padded_sample_count(n_kept)
    fits = [
        GaussianMixtureModel(
            n_components=3, covariance_type=covariance_type, random_state=0
        ).fit(X, key, sample_weight=weights, min_padded_samples=min_padded_samples)
        for min_padded_samples in (0, shared_size)
    ]
    own, shared = fits
    assert (shared.n_iter_, shared.converged_) == (own.n_iter_, own.converged_)
    for attribute in ("weights_", "means_", "covariances_", "precisions_chol_"):
        np.testing.assert_allclose(
            getattr(shared, attribute), getattr(own, attribute), rtol=1e-10, atol=1e-10
        )
    np.testing.assert_allclose(shared.lower_bound_, own.lower_bound_, rtol=1e-10)


@pytest.mark.parametrize("below_padded_size", [0, 1])
def test_weighted_fits_padded_to_one_size_share_compiled_kernels(
    key, below_padded_size
):
    """Fits of different sizes, whose kept counts pad to different sizes on
    their own, share the compiled estimate and EM when given one
    ``min_padded_samples``, even one that is not itself a padded size, and
    compile nothing else for their sizes."""
    X = np.asarray(_three_clusters(n=100))
    half = X[::2]
    assert padded_sample_count(len(X)) != padded_sample_count(len(half))
    min_padded_samples = padded_sample_count(len(X)) - below_padded_size
    assert min_padded_samples >= len(X)
    kernels = (_estimate_gaussian_parameters, _em_fit_checked)
    for kernel in kernels:
        kernel.clear_cache()

    def fit(samples):
        GaussianMixtureModel(n_components=3, random_state=0).fit(
            samples,
            key,
            sample_weight=np.ones(len(samples)),
            min_padded_samples=min_padded_samples,
        )

    fit(X)
    with count_compilations() as compiled:
        fit(half)
    assert compiled == []
    assert [kernel._cache_size() for kernel in kernels] == [1, 1]


@pytest.mark.parametrize("n_samples", [10, 150, 300])
@pytest.mark.parametrize("min_padded_samples", [0, 17, 299, 300, 301, 1000])
def test_zero_weight_padding_rounds_min_padded_samples_up_to_a_padded_size(
    n_samples, min_padded_samples
):
    """The padded size depends only on the larger of the row count and
    ``min_padded_samples``, and is always one of the padded sizes."""
    sample_weight, rows = _zero_weight_padded(
        np.ones(n_samples),
        np.arange(n_samples)[:, None],
        min_padded_samples=min_padded_samples,
    )
    expected = padded_sample_count(max(n_samples, min_padded_samples))
    assert sample_weight.shape == (expected,)
    assert rows.shape == (expected, 1)
    np.testing.assert_array_equal(np.asarray(sample_weight)[n_samples:], 0.0)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "min_padded_samples", [-1, 1.5, 300.0, True, np.True_, "300", None]
)
def test_fit_rejects_a_min_padded_samples_that_is_not_a_nonnegative_integer(
    key, weighted, min_padded_samples
):
    X = np.asarray(_two_clusters())
    with pytest.raises(
        ValidationError, match="min_padded_samples must be a nonnegative integer"
    ):
        GaussianMixtureModel(n_components=2, random_state=0).fit(
            X,
            key,
            sample_weight=np.ones(len(X)) if weighted else None,
            min_padded_samples=min_padded_samples,
        )


def test_fit_accepts_a_numpy_integer_min_padded_samples(key):
    X = np.asarray(_two_clusters())
    weights = np.ones(len(X))
    fits = [
        GaussianMixtureModel(n_components=2, random_state=0).fit(
            X, key, sample_weight=weights, min_padded_samples=min_padded_samples
        )
        for min_padded_samples in (500, np.int64(500))
    ]
    np.testing.assert_array_equal(fits[0].means_, fits[1].means_)


def test_unweighted_fit_of_a_new_shape_compiles_only_its_estimate_and_em(key):
    """An unweighted fit of a new sample count compiles its initial estimate
    and EM and nothing else: its inputs are converted and checked on the
    host, with no eager device conversion, ``isfinite`` or reduction."""
    X = np.asarray(_three_clusters(n=100))
    jax.clear_caches()
    GaussianMixtureModel(n_components=3, random_state=0).fit(X, key)
    with count_compilations() as compiled:
        GaussianMixtureModel(n_components=3, random_state=0).fit(X[:-7], key)
    assert sorted(compiled) == [
        "jit(_em_fit_checked)",
        "jit(_estimate_gaussian_parameters)",
    ]
