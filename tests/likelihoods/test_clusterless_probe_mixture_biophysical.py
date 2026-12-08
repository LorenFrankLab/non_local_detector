"""Biophysical component covariance of ``clusterless_probe_mixture``.

Units are simulated as a waveform template times a contact footprint, scaled
by a per-spike gain, shifted by a sub-sample jitter, plus noise correlated
across contacts and samples. The marks are a linear projection of each clip
(as PCA features are), so the structured covariance ``I + s^2 a a^T + tau^2 d
d^T`` (whitened) is the true within-unit covariance to first order in the
jitter.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import logsumexp

from non_local_detector import ClusterlessDecoder, Environment, time_edges_from_centers
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    BiophysicalCovariance,
    ProbeMarkMixture,
    _biophysical_objective,
    _BiophysicalSettings,
    _fit_biophysical_components,
    _fit_biophysical_covariance,
    _initialize_probe_mixture,
    _log_component_density_whitened,
    _mark_m_step,
    _with_biophysical_covariance,
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
    waveform_feature_time_derivative,
)
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from tests.likelihoods.test_clusterless_probe_mixture import (
    _make_dense_probe_recording,
)

_FS = 30_000.0  # Hz
_N_CONTACTS = 4
_N_SAMPLES = 24
_N_UNITS = 3
_N_FEATURES = 10


def _waveform(t: np.ndarray, width: float) -> np.ndarray:
    """Trough then slower peak, in units of the trough depth; ``t`` in seconds."""
    trough = -np.exp(-0.5 * ((t - 0.3e-3) / width) ** 2)
    peak = 0.35 * np.exp(-0.5 * ((t - 0.55e-3) / (2.0 * width)) ** 2)
    return trough + peak


class _Probe:
    """Units, noise and the linear clip-to-feature map of one simulated shank."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.t = np.arange(_N_SAMPLES) / _FS
        self.widths = rng.uniform(70e-6, 110e-6, size=_N_UNITS)
        self.footprints = rng.uniform(40.0, 140.0, size=(_N_UNITS, _N_CONTACTS))
        self.footprints[np.arange(_N_UNITS), np.arange(_N_UNITS)] = 160.0
        # Noise: 10 uV, correlated across contacts (0.3) and samples (AR 0.5).
        contact_corr = 0.3 + 0.7 * np.eye(_N_CONTACTS)
        lags = np.abs(np.subtract.outer(np.arange(_N_SAMPLES), np.arange(_N_SAMPLES)))
        clip_cov = 100.0 * np.kron(contact_corr, 0.5**lags)
        self.clip_chol = np.linalg.cholesky(clip_cov)
        # Feature map: orthonormal rows spanning each template, its time
        # derivative and random directions (as PCA components would).
        templates = np.stack([self.clip(u, 1.0, 0.0).ravel() for u in range(_N_UNITS)])
        derivs = np.stack(
            [
                (self.clip(u, 1.0, -1e-6) - self.clip(u, 1.0, 1e-6)).ravel() / 2e-6
                for u in range(_N_UNITS)
            ]
        )
        spanning = np.concatenate(
            [
                templates,
                derivs,
                rng.normal(size=(_N_FEATURES - 2 * _N_UNITS, templates.shape[1])),
            ]
        )
        q, _ = np.linalg.qr(spanning.T)
        self.feature_map = q.T.reshape(_N_FEATURES, _N_CONTACTS, _N_SAMPLES)
        flat = q.T
        self.noise_covariance = flat @ clip_cov @ flat.T

    def clip(self, unit: int, gain: float, shift: float) -> np.ndarray:
        """Clip ``(n_contacts, n_samples)`` of ``unit`` delayed by ``shift`` seconds."""
        wave = _waveform(self.t - shift, self.widths[unit])
        return gain * self.footprints[unit][:, None] * wave[None, :]

    def marks(
        self,
        n_per_unit: int,
        rng: np.random.Generator,
        gain_cv: float,
        jitter_std: float,
    ) -> np.ndarray:
        """Marks ``(n_units * n_per_unit, n_features)``, grouped by unit."""
        flat = self.feature_map.reshape(_N_FEATURES, -1)
        out = []
        for unit in range(_N_UNITS):
            gains = 1.0 + gain_cv * rng.normal(size=n_per_unit)
            shifts = jitter_std * rng.normal(size=n_per_unit)
            clips = np.stack(
                [
                    self.clip(unit, g, s).ravel()
                    for g, s in zip(gains, shifts, strict=True)
                ]
            )
            noise = rng.normal(size=clips.shape) @ self.clip_chol.T
            out.append((clips + noise) @ flat.T)
        return np.concatenate(out)


@pytest.fixture(scope="module")
def probe() -> _Probe:
    return _Probe(seed=0)


def _recording(marks: np.ndarray, seed: int):
    """Uniformly timed spikes on a 1-D track for ``marks``."""
    rng = np.random.default_rng(seed)
    fs = 50.0
    time = np.arange(int(60.0 * fs)) / fs
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    spike_times = np.sort(rng.uniform(time[0], time[-1], size=len(marks)))
    order = rng.permutation(len(marks))
    env = Environment(place_bin_size=5.0).fit_place_grid(position)
    return env, time, position, [spike_times], [marks[order]]


def _fit(probe: _Probe, marks: np.ndarray, *, structured: bool, **kwargs):
    env, time, position, spike_times, spike_marks = _recording(marks, seed=1)
    params = {
        "noise_covariances": [probe.noise_covariance],
        "n_mark_components": _N_UNITS,
        "n_em_iterations": 5,
        "em_validation_blocks": 0,
        "em_tol": -np.inf,
        "disable_progress_bar": True,
    }
    if structured:
        params.update(
            covariance_structure="biophysical",
            covariance_rank=0,
            mark_time_derivatives=[
                waveform_feature_time_derivative(probe.feature_map, _FS)
            ],
        )
    params.update(kwargs)
    return fit_clusterless_probe_mixture_encoding_model(
        time, position, spike_times, spike_marks, env, **params
    )


def _mark_log_density(mixture: ProbeMarkMixture, marks: np.ndarray) -> np.ndarray:
    """Position-free mark log density ``log sum_k w_k p_k(m)`` per spike."""
    return logsumexp(
        mixture.log_component_density(marks) + np.log(mixture.weights)[None, :],
        axis=1,
    )


def _covariances(mixture: ProbeMarkMixture) -> np.ndarray:
    """Whitened component covariances ``(n_components, n_channels, n_channels)``."""
    n_ch = mixture.n_channels
    out = np.empty((mixture.n_components, n_ch, n_ch))
    for k in range(mixture.n_components):
        q = mixture.basis[k]
        out[k] = np.eye(n_ch) + (q * (mixture.basis_variances[k] - 1.0)) @ q.T
    return out


@pytest.mark.unit
class TestTimeDerivative:
    def test_operator_maps_template_features_to_derivative_features(self, probe):
        operator = waveform_feature_time_derivative(probe.feature_map, _FS)
        flat = probe.feature_map.reshape(_N_FEATURES, -1)
        for unit in range(_N_UNITS):
            features = flat @ probe.clip(unit, 1.0, 0.0).ravel()
            exact = (
                flat
                @ (probe.clip(unit, 1.0, -1e-7) - probe.clip(unit, 1.0, 1e-7)).ravel()
                / 2e-7
            )
            np.testing.assert_allclose(
                features @ operator, exact, rtol=0, atol=0.02 * np.abs(exact).max()
            )

    def test_rejects_non_3d_feature_map(self):
        with pytest.raises(ValidationError, match="feature_map"):
            waveform_feature_time_derivative(np.ones((3, 4)), _FS)


@pytest.mark.unit
class TestStructuredMStep:
    """The covariance M-step for fixed directions, on exact moments."""

    @staticmethod
    def _problem(seed: int, free_rank: int):
        rng = np.random.default_rng(seed)
        m = 8
        directions = rng.normal(size=(m, 2)) * np.array([6.0, 3.0e4])
        stds = np.array([0.3, 25e-6])
        free = rng.normal(size=(m, free_rank))
        cov = np.eye(m) + (directions * stds**2) @ directions.T + free @ free.T
        return cov, directions, stds

    def test_gradient_matches_finite_differences(self):
        cov, directions, _ = self._problem(0, free_rank=1)
        cov = cov + 0.3 * np.eye(len(cov))
        centre = np.log([0.2, 15e-6])
        for free_rank in (0, 2):

            def value(x, free_rank=free_rank):
                return _biophysical_objective(
                    x, cov, 50.0, directions, free_rank, centre, 1.0
                )[0]

            def grad(x, free_rank=free_rank):
                return _biophysical_objective(
                    x, cov, 50.0, directions, free_rank, centre, 1.0
                )[1]

            x = np.log([0.25, 20e-6])
            assert check_grad(value, grad, x, epsilon=1e-6) < 1e-4 * (
                1.0 + np.abs(grad(x)).max()
            )

    @pytest.mark.parametrize("free_rank", [0, 1])
    def test_recovers_gain_and_jitter_from_exact_covariance(self, free_rank):
        cov, directions, stds = self._problem(1, free_rank)
        sigma, fitted, _ = _fit_biophysical_covariance(
            cov,
            1e7,
            directions,
            free_rank,
            np.log([0.2, 15e-6]),
            1.0,
            np.log([0.2, 15e-6]),
        )
        np.testing.assert_allclose(fitted, stds, rtol=1e-3)
        np.testing.assert_allclose(sigma, cov, rtol=1e-4, atol=1e-6)

    def test_prior_dominates_without_spikes(self):
        cov, directions, _ = self._problem(2, free_rank=0)
        _, fitted, _ = _fit_biophysical_covariance(
            cov, 1e-6, directions, 0, np.log([0.2, 15e-6]), 1.0, np.log([0.5, 5e-6])
        )
        np.testing.assert_allclose(fitted, [0.2, 15e-6], rtol=1e-3)

    def test_covariance_is_at_least_noise(self):
        cov, directions, _ = self._problem(3, free_rank=0)
        # A sample covariance below noise in some directions.
        shrunk = 0.5 * cov
        sigma, _, _ = _fit_biophysical_covariance(
            shrunk,
            100.0,
            directions,
            2,
            np.log([0.2, 15e-6]),
            1.0,
            np.log([0.2, 15e-6]),
        )
        assert np.linalg.eigvalsh(sigma - np.eye(len(sigma))).min() > -1e-9

    def test_component_keeps_a_previous_covariance_that_scores_better(self):
        """The mean has rotated away from the gain direction the spikes still
        vary along: the refit along the new mean fits worse, so the M-step
        keeps the previous covariance and gain."""
        m = 6
        old_mean = 10.0 * np.eye(m)[0]
        new_mean = 10.0 * np.eye(m)[1]
        previous_cov = np.eye(m) + 0.3**2 * np.outer(old_mean, old_mean)
        vals, vecs = np.linalg.eigh(previous_cov)
        order = np.argsort(vals)[::-1][:1]
        mixture = ProbeMarkMixture(
            weights=np.ones(1),
            means=new_mean[None, :],
            basis=vecs[:, order][None],
            basis_variances=vals[order][None],
            support_indices=np.arange(m, dtype=np.int32)[None, :],
            support_mask=np.ones((1, m), dtype=bool),
            noise_variance=np.ones(m),
            background_mean=np.zeros(m),
            noise_whitener=np.eye(m),
            log_det_whitener=0.0,
            contact_positions=None,
            component_peak_channels=np.array([1], dtype=np.int32),
            biophysical=BiophysicalCovariance(
                gain_cv=np.array([0.3]),
                jitter_std=None,
                zero_waveform_marks=np.zeros(m),
                time_derivative=None,
                free_rank=0,
                gain_cv_prior=0.2,
                jitter_std_prior=15e-6,
                prior_log_std=1.0,
            ),
        )
        kept = _fit_biophysical_components(
            mixture, [previous_cov], np.array([100.0]), keep_better_previous=True
        )
        refit = _fit_biophysical_components(
            mixture, [previous_cov], np.array([100.0]), keep_better_previous=False
        )
        np.testing.assert_array_equal(kept.basis, mixture.basis)
        np.testing.assert_array_equal(kept.basis_variances, mixture.basis_variances)
        np.testing.assert_array_equal(kept.biophysical.gain_cv, [0.3])
        # The refit puts its gain variance along the new mean instead.
        assert abs(refit.basis[0, 1, 0]) > 0.99


@pytest.mark.integration
class TestBiophysicalFit:
    def test_recovers_gain_cv_and_jitter_std(self, probe):
        marks = probe.marks(
            3000, np.random.default_rng(2), gain_cv=0.3, jitter_std=25e-6
        )
        model = _fit(probe, marks, structured=True)
        mixture = model["mark_mixtures"][0]
        bio = mixture.biophysical
        assert isinstance(bio, BiophysicalCovariance)
        assert mixture.n_components == _N_UNITS
        np.testing.assert_allclose(bio.gain_cv, 0.3, rtol=0.15)
        assert bio.jitter_std is not None
        np.testing.assert_allclose(bio.jitter_std, 25e-6, rtol=0.15)

    def test_gain_only_without_time_derivatives(self, probe):
        marks = probe.marks(
            1000, np.random.default_rng(3), gain_cv=0.3, jitter_std=25e-6
        )
        model = _fit(probe, marks, structured=True, mark_time_derivatives=None)
        bio = model["mark_mixtures"][0].biophysical
        assert bio.jitter_std is None
        assert model["mark_mixtures"][0].basis_rank == 1

    def test_invariants(self, probe):
        marks = probe.marks(
            300, np.random.default_rng(4), gain_cv=0.25, jitter_std=20e-6
        )
        model = _fit(probe, marks, structured=True, covariance_rank=2)
        mixture = model["mark_mixtures"][0]
        assert mixture.basis_rank == 4
        np.testing.assert_allclose(mixture.weights.sum(), 1.0, atol=1e-12)
        assert np.all(mixture.basis_variances >= 1.0)
        covs = _covariances(mixture)
        # Positive definite and at least the measured noise (I when whitened).
        for cov in covs:
            assert np.linalg.eigvalsh(cov - np.eye(len(cov))).min() > -1e-9
        # The stored basis is orthonormal.
        np.testing.assert_allclose(
            np.einsum("kab,kac->kbc", mixture.basis, mixture.basis),
            np.broadcast_to(np.eye(4), (mixture.n_components, 4, 4)),
            atol=1e-10,
        )
        assert np.all(np.isfinite(mixture.log_component_density(marks)))
        trace = np.asarray(model["em_diagnostics"]["train_log_likelihood"])
        assert np.all(np.isfinite(trace))

    @pytest.mark.parametrize("free_rank", [0, 1])
    def test_generalized_em_objective_is_monotone(self, free_rank):
        """Amplitude marks (gain only) with more components than units, so the
        gain directions move with the means between iterations.

        Full support only: on local supports the silent-channel background
        update can lower the objective in either covariance structure.
        """
        rec = _make_dense_probe_recording(
            n_channels=12, n_units=4, duration=12.0, seed=2
        )
        model = fit_clusterless_probe_mixture_encoding_model(
            rec["position_time"],
            rec["position"],
            rec["spike_times"],
            rec["spike_waveform_features"],
            rec["environment"],
            noise_covariances=[np.eye(12) * 25.0],
            covariance_structure="biophysical",
            covariance_rank=free_rank,
            n_mark_components=6,
            max_local_channels=8,
            n_em_iterations=8,
            em_validation_blocks=0,
            em_tol=-np.inf,
            disable_progress_bar=True,
        )
        trace = model["em_diagnostics"]["train_log_likelihood"]
        assert np.all(np.diff(trace) >= -1e-4), trace

    def test_mark_m_step_never_lowers_any_components_objective(self, probe):
        """With few spikes the means move between iterations and the gain and
        jitter directions with them; each component's expected complete-data
        log posterior must still not fall (generalized EM)."""
        marks = probe.marks(
            25, np.random.default_rng(11), gain_cv=0.25, jitter_std=20e-6
        )
        weights = np.ones(len(marks))
        init = _initialize_probe_mixture(
            marks,
            weights,
            contact_positions=None,
            noise_covariance=probe.noise_covariance,
            neighborhood_radius=None,
            max_local_channels=None,
            covariance_rank=None,
            n_mark_components=_N_UNITS,
            mark_weight_concentration=None,
            mark_reg_covar=1.0,
            mark_fit_max_spikes=20_000,
            mark_max_iter=500,
            mark_tol=1e-4,
            mark_random_state=0,
        )
        settings = _BiophysicalSettings(
            zero_waveform_marks=[None],
            time_derivatives=[waveform_feature_time_derivative(probe.feature_map, _FS)],
            free_rank=0,
            gain_cv_prior=0.2,
            jitter_std_prior=15e-6,
            prior_log_std=1.0,
        )
        mixture = _with_biophysical_covariance(init, settings, 0, len(marks))
        whitened = mixture.whiten_marks(marks)

        def objective(mix, resp):
            bio = mix.biophysical
            log_prior = -0.5 * np.sum(
                (np.log(bio.stds()) - bio.log_prior_centre()[None, :]) ** 2, axis=1
            )
            return (
                np.sum(resp * _log_component_density_whitened(mix, whitened), axis=0)
                + log_prior
            )

        for _ in range(10):
            log_joint = _log_component_density_whitened(mixture, whitened) + np.log(
                mixture.weights
            )
            resp = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
            updated = _mark_m_step(
                whitened, weights, resp, mixture, covariance_rank=0, mark_reg_covar=1.0
            )
            assert np.all(objective(updated, resp) >= objective(mixture, resp) - 1e-8)
            mixture = updated

    def test_beats_full_covariance_with_few_spikes_and_ties_with_many(self, probe):
        held_out = probe.marks(
            2000, np.random.default_rng(10), gain_cv=0.25, jitter_std=20e-6
        )
        gains = {}
        for n_per_unit in (25, 2000):
            marks = probe.marks(
                n_per_unit, np.random.default_rng(11), gain_cv=0.25, jitter_std=20e-6
            )
            scores = {}
            for structured in (False, True):
                mixture = _fit(probe, marks, structured=structured)["mark_mixtures"][0]
                scores[structured] = float(
                    np.mean(_mark_log_density(mixture, held_out))
                )
            gains[n_per_unit] = scores[True] - scores[False]
        assert gains[25] > 1.0, gains
        assert abs(gains[2000]) < 0.05, gains


@pytest.mark.unit
class TestDefaultsAndValidation:
    def test_default_fit_has_no_biophysical_structure(self, probe):
        marks = probe.marks(
            200, np.random.default_rng(5), gain_cv=0.2, jitter_std=15e-6
        )
        model = _fit(probe, marks, structured=False)
        assert model["mark_mixtures"][0].biophysical is None

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"covariance_structure": "biophysical"}, "covariance_rank"),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "noise_covariances": None,
                },
                "noise_covariances",
            ),
            ({"covariance_structure": "gaussian"}, "covariance_structure"),
            ({"covariance_rank": 0}, "covariance_rank"),
            (
                {"mark_time_derivatives": [np.eye(_N_FEATURES)]},
                "covariance_structure",
            ),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "mark_time_derivatives": [np.eye(3)],
                },
                "mark_time_derivatives",
            ),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "zero_waveform_marks": [np.zeros(3)],
                },
                "zero_waveform_marks",
            ),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "gain_cv_prior": 0.0,
                },
                "gain_cv_prior",
            ),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "jitter_std_prior": -1.0,
                },
                "jitter_std_prior",
            ),
            (
                {
                    "covariance_structure": "biophysical",
                    "covariance_rank": 0,
                    "biophysical_prior_log_std": np.inf,
                },
                "biophysical_prior_log_std",
            ),
        ],
    )
    def test_invalid_options_are_refused(self, probe, kwargs, match):
        marks = probe.marks(20, np.random.default_rng(6), gain_cv=0.2, jitter_std=15e-6)
        env, time, position, spike_times, spike_marks = _recording(marks, seed=1)
        params = {
            "noise_covariances": [probe.noise_covariance],
            "disable_progress_bar": True,
            **kwargs,
        }
        with pytest.raises(ValidationError, match=match):
            fit_clusterless_probe_mixture_encoding_model(
                time, position, spike_times, spike_marks, env, **params
            )


@pytest.mark.integration
def test_nld_round_trip_and_pruning_keep_the_structure(probe, tmp_path):
    marks = probe.marks(150, np.random.default_rng(7), gain_cv=0.2, jitter_std=15e-6)
    env, time, position, spike_times, spike_marks = _recording(marks, seed=1)
    detector = ClusterlessDecoder(
        environments=env,
        sampling_frequency=50.0,
        clusterless_algorithm="clusterless_probe_mixture",
        clusterless_algorithm_params={
            "noise_covariances": [probe.noise_covariance],
            "covariance_structure": "biophysical",
            "covariance_rank": 1,
            "mark_time_derivatives": [
                waveform_feature_time_derivative(probe.feature_map, _FS)
            ],
            # More components than units, so some are pruned.
            "n_mark_components": 8,
            "n_em_iterations": 2,
            "em_validation_blocks": 0,
            "disable_progress_bar": True,
        },
    ).fit(time, position, spike_times, spike_marks)
    mixture = detector.encoding_model_[("", 0)]["mark_mixtures"][0]
    assert len(mixture.biophysical.gain_cv) == mixture.n_components
    assert len(mixture.biophysical.jitter_std) == mixture.n_components
    path = tmp_path / "biophysical.nld"
    detector.save_model(path)
    loaded = ClusterlessDecoder.load_model(path)
    loaded_mixture = loaded.encoding_model_[("", 0)]["mark_mixtures"][0]
    for field in dataclasses.fields(BiophysicalCovariance):
        np.testing.assert_array_equal(
            getattr(loaded_mixture.biophysical, field.name),
            getattr(mixture.biophysical, field.name),
        )
    edges = time_edges_from_centers(time[:200])
    reference = fit_mark_references(spike_marks, kernel_scale=1.0)
    for model in (detector, loaded):
        encoding = model.encoding_model_[("", 0)]
        ll = predict_clusterless_probe_mixture_log_likelihood(
            time[:200],
            position[:200],
            spike_times,
            spike_marks,
            time_edges=edges,
            mark_reference=reference,
            is_local=False,
            **encoding,
        )
        assert np.all(np.isfinite(np.asarray(ll)))
