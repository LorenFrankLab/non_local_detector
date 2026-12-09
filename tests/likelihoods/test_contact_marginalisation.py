"""Exact marginalisation of unobserved (NaN) mark features at predict time.

A NaN waveform feature marks a reading as unobserved: supported clusterless
likelihoods integrate it out of each spike's mark density exactly, so the
spike is scored on its observed features under the fitted model.
"""

import dataclasses

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from non_local_detector import Environment
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
    predict_clusterless_gmm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.mark_marginals import (
    marginal_mark_mixture,
    marginal_probe_mixture,
    mark_mixture_gaussians,
    probe_mixture_gaussians,
)
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    fit_mark_references,
    mark_reference_log_likelihood,
)
from non_local_detector.time_edges import time_edges_from_centers

DT = 0.002
N_CONTACTS = 6


def simulate_shank(seed: int = 0, duration: float = 120.0) -> dict:
    """One shank with common-mode noise and four units with local footprints."""
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, duration, DT)
    position = (50.0 + 45.0 * np.sin(2 * np.pi * time / 20.0))[:, None]
    depth = 25.0 * np.arange(N_CONTACTS)
    unit_depth = np.array([20.0, 50.0, 90.0, 120.0])
    peak = np.array([-150.0, -110.0, -130.0, -90.0])
    templates = peak[:, None] / (
        1.0 + ((depth[None] - unit_depth[:, None]) / 30.0) ** 2
    )
    common = np.full((N_CONTACTS, N_CONTACTS), 40.0)
    noise_cov = common + np.diag(np.full(N_CONTACTS, 60.0))
    noise_chol = np.linalg.cholesky(noise_cov)
    place = np.array([15.0, 40.0, 65.0, 85.0])
    times, marks = [], []
    for unit in range(4):
        rate = 0.5 + 20.0 * np.exp(-0.5 * ((position[:, 0] - place[unit]) / 8.0) ** 2)
        is_spike = rng.random(time.size) < rate * DT
        t = time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum())
        gain = 1.0 + 0.1 * rng.standard_normal((t.size, 1))
        m = (
            gain * templates[unit]
            + rng.standard_normal((t.size, N_CONTACTS)) @ noise_chol.T
        )
        times.append(t)
        marks.append(m)
    t = np.concatenate(times)
    order = np.argsort(t)
    environment = Environment(place_bin_size=5.0).fit_place_grid(position)
    return {
        "time": time,
        "position": position,
        "spike_times": [t[order]],
        "marks": [np.concatenate(marks)[order]],
        "environment": environment,
        "noise_cov": noise_cov,
        "depth": depth,
    }


@pytest.fixture(scope="module")
def shank() -> dict:
    return simulate_shank()


def _split(data: dict, fraction: float = 0.75) -> tuple:
    cut = data["time"][int(fraction * data["time"].size)]
    train = data["spike_times"][0] < cut
    test = ~train
    return (
        [data["spike_times"][0][train]],
        [data["marks"][0][train]],
        [data["spike_times"][0][test]],
        [data["marks"][0][test]],
        data["time"] >= cut,
    )


@pytest.fixture(scope="module")
def probe_model(shank: dict) -> dict:
    train_t, train_m, test_t, test_m, is_test = _split(shank)
    encoding = fit_clusterless_probe_mixture_encoding_model(
        shank["time"][~is_test],
        shank["position"][~is_test],
        train_t,
        train_m,
        shank["environment"],
        noise_covariances=[shank["noise_cov"]],
        n_mark_components=8,
        n_em_iterations=3,
        em_validation_blocks=0,
        disable_progress_bar=True,
    )
    references = fit_mark_references(train_m, kernel_scale=1.0)
    return {
        "encoding": encoding,
        "references": references,
        "test_t": test_t,
        "test_m": test_m,
        "test_time": shank["time"][is_test],
        "test_position": shank["position"][is_test],
    }


@pytest.fixture(scope="module")
def mark_glm_model(shank: dict) -> dict:
    train_t, train_m, test_t, test_m, is_test = _split(shank)
    encoding = fit_clusterless_mark_glm_encoding_model(
        shank["time"][~is_test],
        shank["position"][~is_test],
        train_t,
        train_m,
        shank["environment"],
        n_mark_components=8,
        disable_progress_bar=True,
    )
    references = fit_mark_references(train_m, kernel_scale=1.0)
    return {
        "encoding": encoding,
        "references": references,
        "test_t": test_t,
        "test_m": test_m,
        "test_time": shank["time"][is_test],
        "test_position": shank["position"][is_test],
    }


def _scipy_marginal(means, covariances, marks, observed):
    return np.stack(
        [
            multivariate_normal(mean[observed], cov[np.ix_(observed, observed)]).logpdf(
                marks[:, observed]
            )
            for mean, cov in zip(means, covariances, strict=True)
        ],
        axis=1,
    )


class TestMarginalMixtures:
    def test_probe_mixture_gaussians_reproduce_the_component_density(
        self, probe_model: dict
    ) -> None:
        mixture = probe_model["encoding"]["mark_mixtures"][0]
        marks = probe_model["test_m"][0][:200]
        means, covariances = probe_mixture_gaussians(mixture)
        expected = _scipy_marginal(means, covariances, marks, np.ones(N_CONTACTS, bool))
        np.testing.assert_allclose(
            mixture.log_component_density(marks), expected, rtol=1e-8, atol=1e-8
        )

    @pytest.mark.parametrize("dropped", [[0], [2], [1, 4], [0, 1, 2, 3, 4]])
    def test_marginal_probe_mixture_is_the_exact_gaussian_marginal(
        self, probe_model: dict, dropped: list[int]
    ) -> None:
        mixture = probe_model["encoding"]["mark_mixtures"][0]
        marks = probe_model["test_m"][0][:200]
        observed = np.ones(N_CONTACTS, bool)
        observed[dropped] = False
        means, covariances = probe_mixture_gaussians(mixture)
        marginal = marginal_probe_mixture(mixture, observed)
        np.testing.assert_allclose(
            marginal.log_component_density(marks[:, observed]),
            _scipy_marginal(means, covariances, marks, observed),
            rtol=1e-8,
            atol=1e-8,
        )
        np.testing.assert_array_equal(marginal.weights, mixture.weights)

    def test_marginal_probe_mixture_with_local_low_rank_supports(
        self, shank: dict
    ) -> None:
        train_t, train_m, _, test_m, is_test = _split(shank)
        encoding = fit_clusterless_probe_mixture_encoding_model(
            shank["time"][~is_test],
            shank["position"][~is_test],
            train_t,
            train_m,
            shank["environment"],
            contact_positions=[np.column_stack([np.zeros(N_CONTACTS), shank["depth"]])],
            noise_covariances=[shank["noise_cov"]],
            max_local_channels=3,
            covariance_rank=2,
            n_mark_components=6,
            n_em_iterations=1,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mixture = encoding["mark_mixtures"][0]
        assert not mixture.all_full_support
        observed = np.array([True, True, False, True, False, True])
        means, covariances = probe_mixture_gaussians(mixture)
        marks = test_m[0][:100]
        np.testing.assert_allclose(
            mixture.log_component_density(marks),
            _scipy_marginal(means, covariances, marks, np.ones(N_CONTACTS, bool)),
            rtol=1e-8,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            marginal_probe_mixture(mixture, observed).log_component_density(
                marks[:, observed]
            ),
            _scipy_marginal(means, covariances, marks, observed),
            rtol=1e-8,
            atol=1e-8,
        )

    @pytest.mark.filterwarnings("ignore:Clusterless probe mixture. electrodes")
    def test_marginal_probe_mixture_without_whitener(self, shank: dict) -> None:
        train_t, train_m, _, test_m, is_test = _split(shank)
        encoding = fit_clusterless_probe_mixture_encoding_model(
            shank["time"][~is_test],
            shank["position"][~is_test],
            train_t,
            train_m,
            shank["environment"],
            n_mark_components=4,
            n_em_iterations=1,
            em_validation_blocks=0,
            disable_progress_bar=True,
        )
        mixture = encoding["mark_mixtures"][0]
        assert mixture.noise_whitener is None
        observed = np.array([True, False, True, True, False, True])
        means, covariances = probe_mixture_gaussians(mixture)
        np.testing.assert_allclose(
            marginal_probe_mixture(mixture, observed).log_component_density(
                test_m[0][:100, observed]
            ),
            _scipy_marginal(means, covariances, test_m[0][:100], observed),
            rtol=1e-8,
            atol=1e-8,
        )

    def test_marginal_probe_mixture_refuses_heavy_tails_on_local_supports(
        self, probe_model: dict
    ) -> None:
        mixture = probe_model["encoding"]["mark_mixtures"][0]
        support_mask = mixture.support_mask.copy()
        support_mask[:, -1] = False
        local = dataclasses.replace(mixture, tail_df=5.0, support_mask=support_mask)
        with pytest.raises(ValidationError, match="tail_df"):
            marginal_probe_mixture(local, np.array([False] + [True] * 5))

    def test_marginal_probe_mixture_keeps_full_support_heavy_tails(
        self, probe_model: dict
    ) -> None:
        mixture = dataclasses.replace(
            probe_model["encoding"]["mark_mixtures"][0], tail_df=5.0
        )
        assert mixture.all_full_support
        observed = np.array([True, True, False, True, True, True])
        marginal = marginal_probe_mixture(mixture, observed)
        assert marginal.tail_df == 5.0
        # Each component is a scale mixture of the Gaussian: its marginal is
        # the same scale mixture of the Gaussian's marginal.
        from non_local_detector.likelihoods.clusterless_probe_mixture import (
            _tail_scale_quadrature,
        )

        log_w, scales = _tail_scale_quadrature(5.0)
        means, covariances = probe_mixture_gaussians(mixture)
        marks = probe_model["test_m"][0][:100]
        per_scale = np.stack(
            [
                lw + _scipy_marginal(means, covariances / s, marks, observed)
                for lw, s in zip(log_w, scales, strict=True)
            ]
        )
        expected = np.logaddexp.reduce(per_scale, axis=0)
        np.testing.assert_allclose(
            marginal.log_component_density(marks[:, observed]),
            expected,
            rtol=1e-8,
            atol=1e-8,
        )

    @pytest.mark.parametrize("dropped", [[0], [3, 5]])
    def test_marginal_mark_mixture_is_the_exact_gaussian_marginal(
        self, mark_glm_model: dict, dropped: list[int]
    ) -> None:
        mixture = mark_glm_model["encoding"]["mark_mixtures"][0]
        marks = mark_glm_model["test_m"][0][:200]
        observed = np.ones(N_CONTACTS, bool)
        observed[dropped] = False
        means, covariances = mark_mixture_gaussians(mixture)
        np.testing.assert_allclose(
            marginal_mark_mixture(mixture, observed).log_component_density(
                marks[:, observed]
            ),
            _scipy_marginal(means, covariances, marks, observed),
            rtol=1e-8,
            atol=1e-8,
        )


class TestMarkReferenceUnobserved:
    def test_nan_features_are_integrated_out(self) -> None:
        reference = MarkReference(
            location=np.array([1.0, -2.0, 3.0]), scale=np.array([2.0, 1.0, 4.0])
        )
        marks = np.array([[0.5, np.nan, 2.0], [np.nan, np.nan, -1.0], [1.0, 2.0, 3.0]])
        observed_first = MarkReference(
            location=np.array([1.0, 3.0]), scale=np.array([2.0, 4.0])
        )
        only_last = MarkReference(location=np.array([3.0]), scale=np.array([4.0]))
        log_density = reference.log_density(marks)
        np.testing.assert_allclose(
            log_density[0], observed_first.log_density(marks[:1, [0, 2]])[0]
        )
        np.testing.assert_allclose(
            log_density[1], only_last.log_density(marks[1:2, [2]])[0]
        )
        np.testing.assert_array_equal(
            log_density[2], reference.log_density(marks[2:])[0]
        )

    def test_no_spike_reference_likelihood_accepts_unobserved_features(
        self, probe_model: dict
    ) -> None:
        marks = probe_model["test_m"][0].copy()
        marks[::3, 1] = np.nan
        time_edges = time_edges_from_centers(probe_model["test_time"])
        ll = mark_reference_log_likelihood(
            probe_model["references"], probe_model["test_t"], [marks], time_edges
        )
        assert np.all(np.isfinite(np.asarray(ll)))


def _predict(predict, model: dict, marks, *, is_local: bool, **overrides):
    encoding = {**model["encoding"], **overrides}
    references = overrides.pop("mark_reference", model["references"])
    encoding.pop("mark_reference", None)
    spike_times = overrides.pop("spike_times", model["test_t"])
    return np.asarray(
        predict(
            model["test_time"],
            model["test_position"],
            spike_times,
            marks,
            time_edges=time_edges_from_centers(model["test_time"]),
            mark_reference=references,
            is_local=is_local,
            **{k: v for k, v in encoding.items() if k != "spike_times"},
        )
    )


PREDICTORS = {
    "probe": (predict_clusterless_probe_mixture_log_likelihood, marginal_probe_mixture),
    "mark_glm": (predict_clusterless_mark_glm_log_likelihood, marginal_mark_mixture),
}


@pytest.fixture(params=["probe", "mark_glm"])
def algorithm(request, probe_model: dict, mark_glm_model: dict) -> tuple:
    model = probe_model if request.param == "probe" else mark_glm_model
    predict, marginal = PREDICTORS[request.param]
    return model, predict, marginal


def _marginal_reference(
    reference: MarkReference, observed: np.ndarray
) -> MarkReference:
    return MarkReference(
        location=reference.location[observed],
        scale=reference.scale[observed],
        degrees_of_freedom=reference.degrees_of_freedom,
    )


class TestPredictWithUnobservedFeatures:
    @pytest.mark.parametrize("is_local", [False, True])
    def test_one_contact_unobserved_everywhere_matches_the_marginal_model(
        self, algorithm: tuple, is_local: bool
    ) -> None:
        model, predict, marginal = algorithm
        observed = np.array([True, True, False, True, True, True])
        marks = model["test_m"][0].copy()
        marks[:, ~observed] = np.nan
        with_nan = _predict(predict, model, [marks], is_local=is_local)
        mixture = model["encoding"]["mark_mixtures"][0]
        explicit = _predict(
            predict,
            model,
            [model["test_m"][0][:, observed]],
            is_local=is_local,
            mark_mixtures=[marginal(mixture, observed)],
            mark_dimensions=[int(observed.sum())],
            mark_reference=[_marginal_reference(model["references"][0], observed)],
        )
        np.testing.assert_allclose(with_nan, explicit, rtol=1e-6, atol=1e-4)

    @pytest.mark.parametrize("is_local", [False, True])
    def test_mixed_patterns_score_each_spike_on_its_own_observed_features(
        self, algorithm: tuple, is_local: bool
    ) -> None:
        model, predict, _ = algorithm
        marks = model["test_m"][0].copy()
        times = model["test_t"][0]
        n = times.size
        part_a = np.arange(n) % 3 == 0
        part_b = np.arange(n) % 3 == 1
        marks[part_a, 1] = np.nan
        marks[part_b, 4] = np.nan
        marks[part_b, 0] = np.nan
        everything = _predict(predict, model, [marks], is_local=is_local)
        # Spike terms add over spikes: score each pattern's spikes alone and
        # remove the duplicated spike-free terms.
        pieces = [
            _predict(
                predict,
                model,
                [marks[rows]],
                is_local=is_local,
                spike_times=[times[rows]],
            )
            for rows in (part_a, part_b, ~(part_a | part_b))
        ]
        empty = _predict(
            predict,
            model,
            [marks[:0]],
            is_local=is_local,
            spike_times=[times[:0]],
        )
        np.testing.assert_allclose(
            everything, sum(pieces) - 2 * empty, rtol=1e-5, atol=2e-3
        )

    def test_fully_observed_marks_are_unchanged(self, algorithm: tuple) -> None:
        model, predict, _ = algorithm
        first = _predict(predict, model, model["test_m"], is_local=False)
        marks = model["test_m"][0].copy()
        marks[0, 0] = np.nan
        _predict(predict, model, [marks], is_local=False)
        second = _predict(predict, model, model["test_m"], is_local=False)
        np.testing.assert_array_equal(first, second)

    def test_a_spike_with_no_observed_feature_is_refused(
        self, algorithm: tuple
    ) -> None:
        model, predict, _ = algorithm
        marks = model["test_m"][0].copy()
        marks[5] = np.nan
        with pytest.raises(ValidationError, match="no observed"):
            _predict(predict, model, [marks], is_local=False)

    def test_infinite_features_are_still_refused(self, algorithm: tuple) -> None:
        model, predict, _ = algorithm
        marks = model["test_m"][0].copy()
        marks[5, 2] = np.inf
        with pytest.raises(ValidationError, match="non-finite"):
            _predict(predict, model, [marks], is_local=False)


def test_algorithms_without_exact_marginals_refuse_nan_features(shank: dict) -> None:
    train_t, train_m, test_t, test_m, is_test = _split(shank)
    encoding = fit_clusterless_gmm_encoding_model(
        shank["time"][~is_test],
        shank["position"][~is_test],
        train_t,
        train_m,
        shank["environment"],
        gmm_components_occupancy=4,
        gmm_components_joint=4,
        disable_progress_bar=True,
    )
    marks = test_m[0].copy()
    marks[:, 1] = np.nan
    with pytest.raises(ValidationError, match="non-finite"):
        predict_clusterless_gmm_log_likelihood(
            shank["time"][is_test],
            shank["position"][is_test],
            test_t,
            [marks],
            time_edges=time_edges_from_centers(shank["time"][is_test]),
            mark_reference=fit_mark_references(train_m, kernel_scale=1.0),
            **encoding,
        )
