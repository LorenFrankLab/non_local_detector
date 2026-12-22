"""Per-sample weights must flow through the clusterless encoding fits.

These guard the EM M-step, which re-fits the encoding model with the Local-state
posterior as ``weights`` (models/base.py). If the fit ignores ``weights`` the
posterior-weighted refit is silently uniform.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
    predict_clusterless_gmm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_gmm import (
    mark_reference_scale as gmm_mark_reference_scale,
)
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
    mark_reference_scale,
    predict_clusterless_kde_log_likelihood,
)
from tests.conftest import FLOAT32_ROUNDING, precision_mode
from tests.likelihoods.conftest import training_mark_references

# Constant weights rescale the GMM fit: the log likelihoods move by up to
# 3.8e-5 at magnitudes up to 75 on the A100 (1.08x FLOAT32_ROUNDING; 7.3e-7
# relative on CPU), through the mixture's float32 log-sum-exp over
# components, which the test cannot see.
CONSTANT_WEIGHT_TOLERANCE = {"rtol": 1e-6, "atol": 1e-5}
# A binary-weighted KDE fit against the fit of the weighted subset, two
# programs that group the float32 sums differently: 4.9e-7 relative on CPU,
# 2.3e-6 under XLA's CPU fast math; the bound before the named bounds.
BINARY_WEIGHT_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}

# Fitted occupancy share left of the midpoint with uniform weights, against the
# ideal half: kernel smoothing and the track's ends move it.
OCCUPANCY_SHARE_ATOL = 0.05
# Weighted left share: the ideal is 0.86, and 0.5 if the weights were ignored.
OCCUPANCY_SHARE_MIN = 0.7
# Smallest fitted component weight: a guard-level phantom component sits far below.
MIN_COMPONENT_WEIGHT = 1e-3
# Sample mean of 200 positions drawn from N(5, 0.3): sampling noise, not rounding.
GMM_MEAN_POSITION_ATOL = 0.1


def _mark_reference(encoding, t_pos, spike_times, feats, weights=None):
    """Mark references from the training spikes, as a detector fits them."""
    return training_mark_references(
        t_pos,
        spike_times,
        feats,
        mark_reference_scale(waveform_std=encoding["waveform_std"]),
        weights,
    )


def _predict_nonlocal(
    encoding, mark_reference, t_pos, pos, dec_spike_times, dec_feats, t_edges
):
    return np.asarray(
        predict_clusterless_kde_log_likelihood(
            time_edges=t_edges,
            position_time=t_pos,
            position=pos,
            spike_times=dec_spike_times,
            spike_waveform_features=dec_feats,
            **encoding,
            mark_reference=mark_reference,
            is_local=False,
        )
    )


def _fit(env, t_pos, pos, spike_times, feats, weights=None):
    return fit_clusterless_kde_encoding_model(
        position_time=t_pos,
        position=pos,
        spike_times=spike_times,
        spike_waveform_features=feats,
        environment=env,
        weights=weights,
        position_std=np.sqrt(1.0),
        waveform_std=1.0,
        block_size=16,
        disable_progress_bar=True,
    )


def test_weights_shift_the_clusterless_kde_occupancy(simple_1d_environment):
    """Up-weighting the left half of the track moves the occupancy there.

    The binary-subset test below cannot see an occupancy that treats every
    nonzero weight as 1. With the left half weighted 3 and the right 0.5, the
    weighted time is 6/7 (0.86) left; the fitted occupancy puts 0.80 there,
    against 0.50 unweighted (and 0.50 if weights are ignored or binarized).
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 101)
    pos = jnp.linspace(0.0, 10.0, 101)[:, None]
    spikes = [jnp.array([2.0, 5.0, 7.5])]
    feats = [jnp.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]], dtype=float)]

    uniform = _fit(env, t_pos, pos, spikes, feats, weights=None)
    w = np.where(np.asarray(t_pos) < 5.0, 3.0, 0.5)
    weighted = _fit(env, t_pos, pos, spikes, feats, weights=w)
    centers = np.asarray(env.place_bin_centers_)[env.is_track_interior_.ravel(), 0]

    def left_share(encoding):
        occupancy = np.asarray(encoding["occupancy"])
        return occupancy[centers < 5.0].sum() / occupancy.sum()

    assert left_share(uniform) == pytest.approx(0.5, abs=OCCUPANCY_SHARE_ATOL)
    assert left_share(weighted) > OCCUPANCY_SHARE_MIN


def test_binary_weights_match_subset_fit_clusterless_kde(simple_1d_environment):
    """Binary weights (1 on a position block, 0 elsewhere) reproduce a subset fit.

    Weight-1 covers position times in [3, 7]; encoding spikes at 4/5/6 fall inside
    (weight 1) and spikes at 1/9 fall outside (weight 0). The full weighted fit must
    give the same decode likelihood as fitting on only the in-block data.
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 101)  # dt = 0.1
    pos = jnp.linspace(0.0, 10.0, 101)[:, None]

    all_spike_times = jnp.array([1.0, 4.0, 5.0, 6.0, 9.0])
    all_feats = jnp.array(
        [[2.0, 2.0], [0.0, 0.0], [1.0, -1.0], [0.5, 0.5], [-2.0, -2.0]], dtype=float
    )
    in_block = np.array([False, True, True, True, False])

    # Binary weights: 1.0 on position samples with 3.0 <= t <= 7.0, else 0.0.
    t_np = np.asarray(t_pos)
    weights = np.where((t_np >= 3.0) & (t_np <= 7.0), 1.0, 0.0)
    block = (t_np >= 3.0) & (t_np <= 7.0)

    weighted = _fit(env, t_pos, pos, [all_spike_times], [all_feats], weights=weights)
    subset = _fit(
        env,
        t_pos[block],
        pos[block],
        [all_spike_times[in_block]],
        [all_feats[in_block]],
        weights=None,
    )

    t_edges = jnp.linspace(0.0, 10.0, 6)
    dec_spike_times = [jnp.array([4.2, 5.6])]
    dec_feats = [jnp.array([[0.1, 0.05], [0.9, -0.8]], dtype=float)]

    ll_weighted = _predict_nonlocal(
        weighted,
        _mark_reference(weighted, t_pos, [all_spike_times], [all_feats], weights),
        t_pos,
        pos,
        dec_spike_times,
        dec_feats,
        t_edges,
    )
    ll_subset = _predict_nonlocal(
        subset,
        _mark_reference(
            subset, t_pos[block], [all_spike_times[in_block]], [all_feats[in_block]]
        ),
        t_pos[block],
        pos[block],
        dec_spike_times,
        dec_feats,
        t_edges,
    )

    assert np.allclose(ll_weighted, ll_subset, **BINARY_WEIGHT_TOLERANCE), (
        f"binary-weighted fit != subset fit; max|diff|="
        f"{np.abs(ll_weighted - ll_subset).max():.3e}"
    )


def test_weights_shift_the_clusterless_gmm_occupancy(simple_1d_environment):
    """Up-weighting the left half of the track moves GMM occupancy there.

    The animal spends equal time in each half. With the left half weighted 3 and
    the right 0.5, the weighted time is 6/7 (0.86) left; the fitted occupancy
    puts 0.79 there, against 0.50 unweighted (and 0.50 if weights are ignored).
    Unlike the KDE, the GMM's EM / k-means init is not exactly reproducible under
    weight-0 points, so there is no binary-subset check.
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 201)
    pos = jnp.linspace(0.0, 10.0, 201)[:, None]
    spikes = [jnp.array([2.0, 3.0, 5.0, 6.0, 7.5])]
    feats = [
        jnp.array(
            [[0.0, 0.0], [0.2, 0.1], [1.0, -1.0], [-0.3, 0.4], [0.5, 0.5]], dtype=float
        )
    ]
    kw = {
        "spike_times": spikes,
        "spike_waveform_features": feats,
        "environment": env,
        "gmm_components_occupancy": 4,
        "gmm_components_joint": 2,
        "gmm_random_state": 0,
        "disable_progress_bar": True,
    }
    uniform = fit_clusterless_gmm_encoding_model(
        position_time=t_pos, position=pos, weights=None, **kw
    )
    w = np.where(np.asarray(t_pos) < 5.0, 3.0, 0.5)
    weighted = fit_clusterless_gmm_encoding_model(
        position_time=t_pos, position=pos, weights=w, **kw
    )
    centers = np.asarray(uniform["interior_place_bin_centers"])[:, 0]

    def left_share(encoding):
        occupancy = np.exp(np.asarray(encoding["log_occupancy"]))
        return occupancy[centers < 5.0].sum() / occupancy.sum()

    assert left_share(uniform) == pytest.approx(0.5, abs=OCCUPANCY_SHARE_ATOL)
    assert left_share(weighted) > OCCUPANCY_SHARE_MIN


@pytest.mark.parametrize("is_local", [False, True])
def test_constant_weights_predict_like_unweighted_clusterless_gmm(
    simple_1d_environment, is_local
):
    """Weights all equal to c are a change of exposure units, not of the model.

    The mean rate (weighted spikes over weighted exposure), the occupancy and
    joint mixtures (normalized sample weights) and the mark reference are all
    invariant to a common scale, so the predicted log likelihood must match
    ``weights=None`` to float32 rounding.
    """
    rng = np.random.default_rng(0)
    t_pos = np.linspace(0.0, 20.0, 2001)
    pos = (5.0 + 4.5 * np.sin(2 * np.pi * t_pos / 4.0))[:, None]
    # Two units on one electrode, with fields at 2 and 8 and separate marks.
    rate = np.stack(
        [15.0 * np.exp(-0.5 * ((pos[:, 0] - c) / 1.0) ** 2) for c in (2.0, 8.0)]
    )
    dt = t_pos[1] - t_pos[0]
    unit_times = [
        t_pos[rng.random(t_pos.size) < r * dt] + rng.uniform(-dt / 2, dt / 2)
        for r in rate
    ]
    times = np.concatenate(unit_times)
    marks = np.concatenate(
        [rng.normal(3.0 * u, 0.5, (t.size, 2)) for u, t in enumerate(unit_times)]
    )
    order = np.argsort(times)
    spikes, feats = [times[order]], [marks[order]]
    t_edges = np.linspace(0.0, 20.0, 41)

    def predict(weights):
        encoding = _fit_gmm(simple_1d_environment, t_pos, pos, spikes, feats, weights)
        return np.asarray(
            predict_clusterless_gmm_log_likelihood(
                time_edges=t_edges,
                position_time=t_pos,
                position=pos,
                spike_times=spikes,
                spike_waveform_features=feats,
                is_local=is_local,
                mark_reference=training_mark_references(
                    t_pos,
                    spikes,
                    feats,
                    gmm_mark_reference_scale(),
                    weights,
                    pos,
                ),
                **{**encoding, "disable_progress_bar": True},
            )
        )

    unweighted = predict(None)
    constant = predict(np.full(t_pos.size, 2.5))
    assert np.ptp(unweighted) > 1.0  # the likelihood is informative
    np.testing.assert_allclose(constant, unweighted, **CONSTANT_WEIGHT_TOLERANCE)


@pytest.mark.parametrize("bad_feature", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("spike_weight", [0.0, 1.0])
def test_gmm_nonfinite_features_are_ignored_only_at_zero_weight(
    simple_1d_environment, bad_feature, spike_weight
):
    """Excluded spikes match a physical subset; invalid included spikes raise."""
    t_pos = np.arange(11, dtype=float)
    pos = t_pos[:, None]
    spikes = np.arange(1, 10, dtype=float)
    features = np.column_stack((np.sin(spikes), np.cos(spikes)))
    features[4, 0] = bad_feature
    weights = np.ones(len(t_pos))
    weights[5] = spike_weight

    def fit(spike_times, waveform_features):
        return fit_clusterless_gmm_encoding_model(
            position_time=t_pos,
            position=pos,
            spike_times=[spike_times],
            spike_waveform_features=[waveform_features],
            environment=simple_1d_environment,
            weights=weights,
            gmm_components_occupancy=1,
            gmm_components_joint=1,
            gmm_random_state=0,
            disable_progress_bar=True,
        )

    if spike_weight > 0:
        with pytest.raises(ValidationError, match="non-finite"):
            fit(spikes, features)
        return

    keep = spikes != 5.0
    expected = fit(spikes[keep], features[keep])
    actual = fit(spikes, features)
    for key in ("log_occupancy", "mean_rates", "summed_ground_process_intensity"):
        np.testing.assert_allclose(actual[key], expected[key], **FLOAT32_ROUNDING)
    for key in ("gpi_models", "joint_models"):
        for attribute in ("weights_", "means_", "covariances_"):
            np.testing.assert_allclose(
                getattr(actual[key][0], attribute),
                getattr(expected[key][0], attribute),
                **FLOAT32_ROUNDING,
            )


def _fit_gmm(env, t_pos, pos, spikes, feats, weights):
    return fit_clusterless_gmm_encoding_model(
        position_time=t_pos,
        position=pos,
        spike_times=spikes,
        spike_waveform_features=feats,
        environment=env,
        weights=weights,
        gmm_components_occupancy=4,
        gmm_components_joint=2,
        gmm_random_state=0,
        disable_progress_bar=True,
    )


# zero-rate electrode: observed spikes are scored by the background by design.
@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
def test_all_zero_weights_are_finite_clusterless_gmm(simple_1d_environment):
    """All-zero weights must warn and produce a finite zero-rate model, not crash.

    ``GaussianMixtureModel.fit`` rejects an all-zero ``sample_weight`` (it
    leaves no effective training data). A fully-masked encoding group (e.g. a
    state the EM posterior never assigns) must not surface that as an error:
    the wrapper warns, the occupancy deliberately degrades to an unweighted
    fit, and the electrode is marked zero-rate (mean rate 0, no fitted
    density).
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 201)
    pos = jnp.linspace(0.0, 10.0, 201)[:, None]
    spikes = [jnp.array([2.0, 3.0, 5.0, 6.0, 7.5])]
    feats = [
        jnp.array(
            [[0.0, 0.0], [0.2, 0.1], [1.0, -1.0], [-0.3, 0.4], [0.5, 0.5]], dtype=float
        )
    ]

    with pytest.warns(UserWarning, match="sum to 0"):
        enc = _fit_gmm(env, t_pos, pos, spikes, feats, weights=np.zeros(201))

    assert np.all(np.isfinite(np.asarray(enc["log_occupancy"])))
    assert np.all(np.isfinite(np.asarray(enc["mean_rates"])))
    assert np.all(np.asarray(enc["mean_rates"]) == 0)
    assert np.all(np.isfinite(np.asarray(enc["summed_ground_process_intensity"])))


# zero-rate electrode: observed spikes are scored by the background by design.
@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
def test_per_electrode_zero_weights_are_finite_clusterless_gmm(simple_1d_environment):
    """An electrode whose spikes all fall in the zero-weight region must not crash.

    Global weight is positive (left half weighted, right half 0), so there is no
    global warning, but the second electrode's spikes all fall in the zero-weight
    right half -> its per-spike weights are all 0. That all-zero per-electrode
    ``sample_weight`` previously crashed the GPI / joint GMM fit; the electrode is
    now marked zero-rate (mean rate 0, None GPI/joint sentinels) instead.
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 201)
    pos = jnp.linspace(0.0, 10.0, 201)[:, None]
    # Left electrode fires in the weighted half; right electrode fires in the zero half.
    spikes = [jnp.array([1.0, 2.0, 3.0, 4.0]), jnp.array([6.0, 7.0, 8.0, 9.0])]
    feats = [
        jnp.array([[0.0, 0.0], [0.2, 0.1], [-0.1, 0.3], [0.4, -0.2]], dtype=float),
        jnp.array([[1.0, -1.0], [0.9, -0.8], [1.1, -1.2], [0.8, -0.9]], dtype=float),
    ]
    w = np.where(np.asarray(t_pos) < 5.0, 1.0, 0.0)

    enc = _fit_gmm(env, t_pos, pos, spikes, feats, weights=w)

    mean_rates = np.asarray(enc["mean_rates"])
    assert np.all(np.isfinite(mean_rates))
    assert np.all(np.isfinite(np.asarray(enc["log_occupancy"])))
    assert np.all(np.isfinite(np.asarray(enc["summed_ground_process_intensity"])))
    # The zero-weight electrode is zero-rate; the weighted one has a positive rate.
    assert mean_rates[1] == 0.0
    assert mean_rates[0] > mean_rates[1]


# eps of the dtype the GMM fits in (float32 by default, float64 under x64): a
# weight 1e-3 of the 10 * eps count guard is representable but below it.
_FIT_EPS = float(np.finfo(jax.dtypes.canonicalize_dtype(np.float64)).eps)


@pytest.mark.parametrize("vanishing_weight", [1e-60, 1e-2 * _FIT_EPS])
def test_vanishing_spike_weight_does_not_create_a_phantom_component(
    simple_1d_environment, vanishing_weight
):
    """A spike weight below the GMM's empty-component guard must not reserve a
    component.

    Counting it as an effective spike reserved a mixture component whose count
    is dominated by the ``10 * eps`` guard, leaving a phantom component near
    the origin. The fit must instead match the one that drops the spike
    outright.
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 101)
    pos = jnp.linspace(0.0, 10.0, 101)[:, None]
    spikes = [jnp.array([2.0, 4.0, 6.0, 9.0])]
    feats = [
        jnp.array(
            [[0.0, 0.0], [0.2, 0.1], [1.0, -1.0], [-0.3, 0.4]],
            dtype=float,
        )
    ]

    def fit(last_weight):
        weights = np.where(np.asarray(t_pos) < 8.0, 1.0, last_weight)
        with pytest.warns(UserWarning, match="joint components 4->3"):
            return fit_clusterless_gmm_encoding_model(
                position_time=t_pos,
                position=pos,
                spike_times=spikes,
                spike_waveform_features=feats,
                environment=env,
                weights=weights,
                gmm_components_occupancy=4,
                gmm_components_joint=4,
                gmm_random_state=0,
                disable_progress_bar=True,
            )

    vanishing = fit(vanishing_weight)
    dropped = fit(0.0)

    joint = vanishing["joint_models"][0]
    assert np.min(np.asarray(joint.weights_)) > MIN_COMPONENT_WEIGHT
    assert vanishing["gmm_effective_components"]["joint"] == [3]
    for key in ("gpi_models", "joint_models"):
        for attribute in ("weights_", "means_", "covariances_"):
            np.testing.assert_allclose(
                getattr(vanishing[key][0], attribute),
                getattr(dropped[key][0], attribute),
                **FLOAT32_ROUNDING,
            )


def test_gmm_component_counts_use_the_fitted_array_dtype(simple_1d_environment):
    """Component counts must be sized with the dtype of the arrays actually fit.

    With x64 enabled, float32 positions still yield float64 GPI and joint
    arrays, whose zero-weight cutoff (10 * float64 eps) keeps a 1e-9 spike
    weight that the float32 cutoff (~1.2e-6) would drop. Counting with the
    position dtype would reduce both fits to 3 components although the GMM
    fits all 4 spikes.
    """
    t_pos = np.linspace(0.0, 10.0, 101)
    spikes = [np.array([2.0, 4.0, 6.0, 9.0])]
    feats = [np.array([[0.0, 0.0], [0.2, 0.1], [1.0, -1.0], [-0.3, 0.4]])]
    weights = np.where(t_pos < 8.0, 1.0, 1e-9)
    with precision_mode(True), warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # no "reduced" warning
        encoding = fit_clusterless_gmm_encoding_model(
            position_time=t_pos,
            position=t_pos.astype(np.float32)[:, None],
            spike_times=spikes,
            spike_waveform_features=feats,
            environment=simple_1d_environment,
            weights=weights,
            gmm_components_occupancy=2,
            gmm_components_joint=4,
            gmm_random_state=0,
            disable_progress_bar=True,
        )
    assert encoding["joint_models"][0].means_.dtype == np.float64
    assert encoding["gmm_effective_components"]["gpi"] == [4]
    assert encoding["gmm_effective_components"]["joint"] == [4]


def test_gmm_excluded_sample_positions_do_not_move_the_fit(simple_1d_environment):
    """Positions of zero-weight samples must not enter the GMM fit.

    Every other tracking sample has weight 0, so every spike lies between an
    included sample (near 5) and an excluded one. Each spike sits on its
    included sample, so moving the excluded samples from 5 to 9 leaves the
    fit unchanged. Interpolating spike positions across the excluded samples
    moved the joint mean position to 6.2.
    """
    rng = np.random.default_rng(0)
    n_samples = 400
    t_pos = np.arange(n_samples, dtype=float)
    weights = (np.arange(n_samples) % 2 == 0).astype(float)
    included = rng.normal(5.0, 0.3, n_samples)
    spikes = [np.sort(rng.uniform(0.0, n_samples - 1.0, 300))]
    feats = [rng.normal(0.0, 1.0, (300, 2))]

    def fit(excluded_position):
        position = np.where(weights > 0, included, excluded_position)[:, None]
        return fit_clusterless_gmm_encoding_model(
            position_time=t_pos,
            position=position,
            spike_times=spikes,
            spike_waveform_features=feats,
            environment=simple_1d_environment,
            weights=weights,
            gmm_components_occupancy=1,
            gmm_components_joint=1,
            gmm_random_state=0,
            disable_progress_bar=True,
        )

    near, far = fit(5.0), fit(9.0)
    assert float(far["joint_models"][0].means_[0, 0]) == pytest.approx(
        5.0, abs=GMM_MEAN_POSITION_ATOL
    )
    for key in ("log_occupancy", "mean_rates", "summed_ground_process_intensity"):
        np.testing.assert_array_equal(far[key], near[key])
    for key in ("gpi_models", "joint_models"):
        for attribute in ("weights_", "means_", "covariances_"):
            np.testing.assert_array_equal(
                getattr(far[key][0], attribute), getattr(near[key][0], attribute)
            )


# all-zero weights give zero exposure by design.
@pytest.mark.filterwarnings(
    "ignore:Clusterless KDE encoding has zero training exposure:UserWarning"
)
def test_all_zero_weights_are_finite_clusterless_kde(simple_1d_environment):
    """All-zero weights: the KDE fit stays finite with zero mean rate (no NaN/crash)."""
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 101)
    pos = jnp.linspace(0.0, 10.0, 101)[:, None]
    spikes = [jnp.array([2.0, 5.0, 7.5])]
    feats = [jnp.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]], dtype=float)]

    enc = _fit(env, t_pos, pos, spikes, feats, weights=np.zeros(101))

    assert np.all(np.isfinite(np.asarray(enc["occupancy"])))
    assert np.all(np.isfinite(np.asarray(enc["mean_rates"])))
    assert np.all(np.asarray(enc["mean_rates"]) == 0)
    assert np.all(np.isfinite(np.asarray(enc["summed_ground_process_intensity"])))


def test_none_weights_match_uniform_clusterless_gmm(simple_1d_environment):
    """``weights=None`` (unweighted path) matches explicit uniform weights.

    ``None`` takes the historical byte-identical unweighted GMM path; explicit
    all-ones weights go through the weighted EM, which differs only by a float32
    reduction-order (both express "every sample counts equally"). They must agree
    to floating-point tolerance -- a large gap would mean ``None`` no longer
    reproduces the pre-weights fit.
    """
    env = simple_1d_environment
    t_pos = jnp.linspace(0.0, 10.0, 201)
    pos = jnp.linspace(0.0, 10.0, 201)[:, None]
    spikes = [jnp.array([2.0, 3.0, 5.0, 6.0, 7.5])]
    feats = [
        jnp.array(
            [[0.0, 0.0], [0.2, 0.1], [1.0, -1.0], [-0.3, 0.4], [0.5, 0.5]], dtype=float
        )
    ]

    none_enc = _fit_gmm(env, t_pos, pos, spikes, feats, weights=None)
    ones_enc = _fit_gmm(env, t_pos, pos, spikes, feats, weights=np.ones(201))

    assert np.allclose(
        np.asarray(none_enc["log_occupancy"]),
        np.asarray(ones_enc["log_occupancy"]),
        **FLOAT32_ROUNDING,
    )
