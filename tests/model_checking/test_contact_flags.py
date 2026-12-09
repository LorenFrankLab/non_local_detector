"""Flagging contacts whose readings no longer match the fitted mark mixture."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kstest

from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_mark_glm import (
    MarkMixture,
    fit_clusterless_mark_glm_encoding_model,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    fit_clusterless_probe_mixture_encoding_model,
)
from non_local_detector.model_checking import (
    flag_contacts,
    mask_flagged_contacts,
)
from non_local_detector.model_checking.contact_flags import predictive_scores
from tests.likelihoods.test_contact_marginalisation import (
    N_CONTACTS,
    simulate_shank,
)

TARGET = 2


def test_predictive_scores_are_standard_normal_under_the_mixture() -> None:
    rng = np.random.default_rng(1)
    n_contacts, n_samples = 4, 20_000
    means = rng.normal(0.0, 30.0, (3, n_contacts))
    factors = rng.normal(0.0, 1.0, (3, n_contacts, n_contacts))
    covariances = factors @ np.swapaxes(factors, 1, 2) + 4.0 * np.eye(n_contacts)
    weights = np.array([0.5, 0.3, 0.2])
    component = rng.choice(3, n_samples, p=weights)
    marks = means[component] + np.einsum(
        "nij,nj->ni",
        np.linalg.cholesky(covariances)[component],
        rng.standard_normal((n_samples, n_contacts)),
    )
    scores = predictive_scores(np.log(weights), means, covariances, marks)
    for contact in range(n_contacts):
        assert kstest(scores[:, contact], "norm").pvalue > 1e-3
    # Conditioning on a subset still gives standard normal scores.
    observed = np.array([True, False, True, True])
    subset = predictive_scores(
        np.log(weights), means, covariances, marks, observed=observed
    )
    assert np.all(np.isnan(subset[:, 1]))
    assert kstest(subset[:, 0], "norm").pvalue > 1e-3


def test_flags_a_shifted_reading_whose_spread_is_within_tolerance() -> None:
    """A reading offset by 0.6 predictive SDs keeps median|z| near 1.2 but moves the median."""
    rng = np.random.default_rng(3)
    n_contacts, n_spikes = 4, 40_000
    factor = rng.normal(0.0, 1.0, (n_contacts, n_contacts))
    covariance = factor @ factor.T + 4.0 * np.eye(n_contacts)
    mixture = MarkMixture(
        weights=np.ones(1),
        means=np.zeros((1, n_contacts)),
        precisions_cholesky=np.linalg.inv(np.linalg.cholesky(covariance)).T[None],
    )
    times = np.sort(rng.uniform(0.0, 200.0, n_spikes))
    marks = rng.multivariate_normal(np.zeros(n_contacts), covariance, n_spikes)
    predictive_sd = 1.0 / np.sqrt(np.linalg.inv(covariance)[0, 0])
    encoding = {"mark_mixtures": [mixture]}

    clean = flag_contacts(encoding, 0, times, marks)
    assert not clean["flagged"].any()

    marks[:, 0] += 0.6 * predictive_sd
    shifted = flag_contacts(encoding, 0, times, marks)
    target = shifted["contact"] == 0
    assert shifted.loc[target, "score_scale"].max() < 1.5
    assert shifted.loc[target, "flagged"].all()
    assert not shifted.loc[~target, "flagged"].any()
    np.testing.assert_allclose(shifted.loc[target, "score_median"], 0.6, atol=0.1)


@pytest.fixture(scope="module")
def recording() -> dict:
    data = simulate_shank(seed=4, duration=240.0)
    cut = data["time"][data["time"].size // 2]
    train = data["spike_times"][0] < cut
    is_test = data["time"] >= cut
    encoding = fit_clusterless_mark_glm_encoding_model(
        data["time"][~is_test],
        data["position"][~is_test],
        [data["spike_times"][0][train]],
        [data["marks"][0][train]],
        data["environment"],
        n_mark_components=8,
        disable_progress_bar=True,
    )
    noise_sd = float(np.sqrt(data["noise_cov"][TARGET, TARGET]))
    return {
        "encoding": encoding,
        "times": data["spike_times"][0][~train],
        "marks": data["marks"][0][~train],
        "noise_sd": noise_sd,
        "data": data,
        "is_test": is_test,
        "train": train,
    }


def _corrupt(recording: dict, kind: str) -> np.ndarray:
    rng = np.random.default_rng(7)
    marks = recording["marks"].copy()
    sd = recording["noise_sd"]
    if kind == "noisy4x":
        marks[:, TARGET] += rng.normal(0.0, np.sqrt(15.0) * sd, marks.shape[0])
    elif kind == "dead":
        marks[:, TARGET] = 0.1 * sd * rng.standard_normal(marks.shape[0])
    return marks


@pytest.mark.parametrize("kind", ["clean", "noisy4x", "dead"])
def test_flags_the_corrupted_contact_and_no_other(recording: dict, kind: str) -> None:
    flags = flag_contacts(
        recording["encoding"],
        0,
        recording["times"],
        _corrupt(recording, kind),
    )
    tested = flags.loc[flags["n_spikes"] >= 30]
    assert tested["window_start"].nunique() >= 10
    target = tested.loc[tested["contact"] == TARGET, "flagged"]
    others = tested.loc[tested["contact"] != TARGET, "flagged"]
    if kind == "clean":
        assert not target.any()
    else:
        assert target.all()
    assert others.mean() <= 0.01


def test_flags_a_probe_mixture_contact(recording: dict) -> None:
    data = recording["data"]
    encoding = fit_clusterless_probe_mixture_encoding_model(
        data["time"][~recording["is_test"]],
        data["position"][~recording["is_test"]],
        [data["spike_times"][0][recording["train"]]],
        [data["marks"][0][recording["train"]]],
        data["environment"],
        noise_covariances=[data["noise_cov"]],
        n_mark_components=8,
        n_em_iterations=2,
        em_validation_blocks=0,
        disable_progress_bar=True,
    )
    flags = flag_contacts(
        encoding, 0, recording["times"], _corrupt(recording, "noisy4x")
    )
    tested = flags.loc[flags["n_spikes"] >= 30]
    assert tested.loc[tested["contact"] == TARGET, "flagged"].all()
    assert tested.loc[tested["contact"] != TARGET, "flagged"].mean() <= 0.01


def test_mask_flagged_contacts_keeps_every_spike() -> None:
    times = np.array([0.5, 1.5, 2.5, 3.5])
    marks = np.arange(12.0).reshape(4, 3)
    flags = pd.DataFrame(
        {
            "window_start": [0.0, 2.0, 2.0],
            "window_stop": [2.0, 4.0, 4.0],
            "contact": [1, 0, 2],
            "flagged": [True, False, True],
        }
    )
    masked = mask_flagged_contacts(times, marks, flags)
    expected = marks.copy()
    expected[[0, 1], 1] = np.nan
    expected[[2, 3], 2] = np.nan
    np.testing.assert_array_equal(masked, expected)
    assert masked.shape == marks.shape


def test_refuses_models_without_a_gaussian_mark_mixture() -> None:
    with pytest.raises(ValidationError, match="Gaussian mark mixture"):
        flag_contacts(
            {"mark_mixtures": [None]},
            0,
            np.zeros(1),
            np.zeros((1, N_CONTACTS)),
        )
