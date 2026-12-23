"""Diffusion detectors saved by main 11d9b3de, before the finite-volume operator.

``tests/compat_data/main-11d9b3de`` holds ``NonLocal*Detector``s fitted by that
main, the last whose graph diffusion coupled every pair of arm end bins at a
junction with ``1 / distance**2`` and ignored bin widths, on a T-maze with
unequal bins (``generate_diffusion_track_artifacts.py``), each as a plain
pickle (as ``save_model`` wrote models up to 0.6.9) and as that main's saved
model file. Sorted-spikes diffusion and MRF models decode from their stored
place fields, so the pickles must decode as main did. A clusterless diffusion
model decodes by rebuilding the heat kernel from its environment, which would
mix the earlier operator's fitted occupancy with the new kernel, so decoding
it asks for a refit; fitting it again gives the new operator's model. The
saved model files also hold main's ``RandomWalk`` block, which a load now
rebuilds with a uniform stationary density, so each of them asks for a refit.
"""

import pickle
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from sklearn.base import clone
from track_linearization import get_linearized_position

from non_local_detector import time_edges_from_centers
from non_local_detector.exceptions import CompatibilityWarning, ValidationError
from non_local_detector.likelihoods.common import environment_grid_fingerprint
from non_local_detector.likelihoods.diffusion import DIFFUSION_OPERATOR
from non_local_detector.models.base import ClusterlessDetector, SortedSpikesDetector
from tests.conftest import (
    FLOAT32_ROUNDING,
    em_stops_at_max_iter,
    exact_on_cpu,
)

ARTIFACTS = Path(__file__).parents[1] / "compat_data" / "main-11d9b3de"
SORTED = ("nonlocal_sorted_spikes_diffusion_tmaze", "nonlocal_sorted_spikes_mrf_tmaze")
CLUSTERLESS = "nonlocal_clusterless_diffusion_tmaze"
# A float32 posterior decoded now against the one main pickled: 0.36 of
# FLOAT32_ROUNDING on the A100.
PICKLED_POSTERIOR_FLOAT32 = {"rtol": 1e-6, "atol": 2e-6}


@pytest.fixture(scope="module")
def recording():
    return pickle.loads((ARTIFACTS / "diffusion_tmaze_inputs.pkl").read_bytes())


def _load(name, form, detector_class):
    return detector_class.load_model(ARTIFACTS / f"{name}_{form}.pkl")


def _window(times, low, high):
    return [t[(t >= low) & (t < high)] for t in times]


def _window_features(times, features, low, high):
    return [f[(t >= low) & (t < high)] for t, f in zip(times, features, strict=True)]


def _decode(detector, recording, clusterless=False):
    """Decode the samples after the training ones, as main did."""
    n_train = recording["n_train"]
    decode_time = recording["time"][n_train:]
    time_edges = time_edges_from_centers(decode_time)
    low, high = decode_time[0], time_edges[-1] + 1e-9
    spikes = (
        (
            _window(recording["electrode_spike_times"], low, high),
            _window_features(
                recording["electrode_spike_times"],
                recording["electrode_features"],
                low,
                high,
            ),
        )
        if clusterless
        else (_window(recording["spike_times"], low, high),)
    )
    return detector.predict(
        *spikes,
        time_edges=time_edges,
        position_time=decode_time,
        position=recording["position"][n_train:],
    ).acausal_posterior.values


def _training_data(recording):
    n_train = recording["n_train"]
    time = recording["time"]
    end = time[n_train]
    return (
        time[:n_train],
        recording["position"][:n_train],
        _window(recording["electrode_spike_times"], 0.0, end),
        _window_features(
            recording["electrode_spike_times"],
            recording["electrode_features"],
            0.0,
            end,
        ),
    )


@pytest.mark.parametrize("name", SORTED)
def test_sorted_diffusion_detector_pickled_by_main_decodes_as_main_did(name, recording):
    """A sorted-spikes diffusion or MRF detector pickled by 11d9b3de decodes,
    Local state included, to 11d9b3de's own posterior."""
    detector = _load(name, "pickle", SortedSpikesDetector)

    with pytest.warns(CompatibilityWarning, match="end of an arm on the next arm"):
        posterior = _decode(detector, recording)

    reference = pickle.loads(
        (ARTIFACTS / "diffusion_tmaze_reference.pkl").read_bytes()
    )[name]
    np.testing.assert_allclose(posterior, reference, **PICKLED_POSTERIOR_FLOAT32)


@pytest.mark.parametrize("form", ["pickle", "model"])
def test_grid_saved_by_main_counts_samples_as_main_did(form, recording):
    """The maze's two arms touch in the layout but not on the track. A detector
    fitted by 11d9b3de counted the samples at the end of one on the other, so
    its place fields are read that way too, whether it was pickled or saved,
    now and after it is pickled again."""
    detector = _load(SORTED[0], form, SortedSpikesDetector)
    (environment,) = detector.environments_
    position = np.array([*recording["position"], (-31.0, 53.0), (-32.0, 53.0)])
    as_main = get_linearized_position(
        position,
        environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=0.0,
    ).linear_position

    with pytest.warns(CompatibilityWarning, match="end of an arm on the next arm"):
        linear_position = environment.decoding_position(position)

    np.testing.assert_array_equal(linear_position[:, 0], as_main)
    # The warning is given once.
    environment.decoding_position(position[:10])
    with pytest.warns(CompatibilityWarning, match="end of an arm on the next arm"):
        again = pickle.loads(pickle.dumps(environment)).decoding_position(position)
    np.testing.assert_array_equal(again, linear_position)


def test_refitting_only_the_environment_of_a_saved_detector_is_refused(recording):
    """The refitted grid has the same bins, but no longer counts samples as the
    saved place fields did."""
    detector = _load(SORTED[0], "pickle", SortedSpikesDetector)
    (environment,) = detector.environments_
    (encoding_model,) = detector.encoding_model_.values()
    encoding_model["environment_grid"] = environment_grid_fingerprint(environment)
    environment.fit_place_grid()

    with pytest.raises(ValidationError, match="different environment grid"):
        _decode(detector, recording)


def test_failed_encoding_refit_keeps_a_saved_detector_as_it_was(recording, monkeypatch):
    detector = _load(SORTED[0], "pickle", SortedSpikesDetector)
    (environment,) = detector.environments_
    n_train = recording["n_train"]
    end = recording["time"][n_train]

    algorithm = Mock(fit=Mock(side_effect=RuntimeError("no fit")))
    monkeypatch.setattr(detector, "_sorted_spikes_algorithm", lambda: algorithm)
    grid = environment.place_grid_
    with pytest.raises(RuntimeError, match="no fit"):
        detector.fit_encoding_model(
            recording["time"][:n_train],
            recording["position"][:n_train],
            _window(recording["spike_times"], 0.0, end),
        )
    assert environment.place_grid_ is grid


def test_failed_mark_reference_keeps_a_saved_detector_as_it_was(recording, monkeypatch):
    """The mark reference is fitted after the encoding models, which are not
    kept if it fails."""
    detector = _load(CLUSTERLESS, "pickle", ClusterlessDetector)
    (environment,) = detector.environments_
    grid, encoding_model = environment.place_grid_, detector.encoding_model_

    monkeypatch.setattr(
        detector, "_fit_mark_reference", Mock(side_effect=RuntimeError("no reference"))
    )
    with pytest.raises(RuntimeError, match="no reference"):
        detector.fit_encoding_model(*_training_data(recording))
    assert environment.place_grid_ is grid
    assert detector.encoding_model_ is encoding_model


def test_encoding_refit_on_a_saved_grid_with_other_bins_is_refused(recording):
    """A grid saved when edges were laid out by a float32 distance can have a
    bin edge where no arm ends, on which a well would be binned on the next
    arm. The transitions belong to its bins, so only ``fit`` replaces it."""
    detector = _load(SORTED[0], "pickle", SortedSpikesDetector)
    (environment,) = detector.environments_
    edges = environment.edges_[0].copy()
    edges[len(edges) // 2 :] -= 4e-6
    environment = environment._replace_place_grid(edges=(edges,))
    detector.environments_ = (environment,)
    grid, encoding_model = environment.place_grid_, detector.encoding_model_
    n_train = recording["n_train"]
    training_data = (
        recording["time"][:n_train],
        recording["position"][:n_train],
        _window(recording["spike_times"], 0.0, recording["time"][n_train]),
    )

    with pytest.raises(ValidationError, match="other position bins") as error:
        detector.fit_encoding_model(*training_data)
    assert "fit()" in str(error.value)
    assert environment.place_grid_ is grid
    assert detector.encoding_model_ is encoding_model

    detector.fit(*training_data)
    assert detector.environments_[0].place_grid_.has_measured_layout


def test_saved_model_file_keeps_touching_arms_apart(recording, tmp_path):
    """A detector fitted now decodes the same after saving and loading, with
    samples at the end of an arm on that arm and no warning."""
    n_train = recording["n_train"]
    detector = clone(_load(SORTED[0], "pickle", SortedSpikesDetector)).fit(
        recording["time"][:n_train],
        recording["position"][:n_train],
        _window(recording["spike_times"], 0.0, recording["time"][n_train]),
    )
    detector.save_model(tmp_path / "model.nld")
    loaded = SortedSpikesDetector.load_model(tmp_path / "model.nld")

    well = np.array([(-31.0, 53.0)])
    np.testing.assert_array_equal(
        loaded.environments_[0].decoding_position(well),
        detector.environments_[0].decoding_position(well),
    )
    assert loaded.environments_[0].decoding_position(well) < 84.0
    np.testing.assert_array_equal(
        _decode(loaded, recording), _decode(detector, recording)
    )


@pytest.mark.parametrize("name", [*SORTED, CLUSTERLESS])
def test_model_file_saved_by_main_asks_for_a_refit_of_its_random_walk(name, recording):
    """A model file saved by 11d9b3de loads for inspection, and decoding it
    asks for a refit: its rebuilt RandomWalk block (Non-Local Continuous)
    no longer matches the saved fingerprint."""
    clusterless = name == CLUSTERLESS
    detector = _load(
        name, "model", ClusterlessDetector if clusterless else SortedSpikesDetector
    )

    with pytest.raises(
        ValidationError, match="continuous transition from state 2 to 2"
    ) as error:
        _decode(detector, recording, clusterless=clusterless)
    assert "refit the model" in str(error.value)


def test_clusterless_diffusion_detector_pickled_by_main_asks_for_a_refit(recording):
    """A clusterless diffusion detector pickled by 11d9b3de loads, records no
    diffusion operator, and decoding it asks for a refit."""
    detector = _load(CLUSTERLESS, "pickle", ClusterlessDetector)
    for encoding_model in detector.encoding_model_.values():
        assert "diffusion_operator" not in encoding_model

    with pytest.raises(ValidationError, match="diffusion operator") as error:
        _decode(detector, recording, clusterless=True)
    assert "Refit the model" in str(error.value)


def test_refitting_the_encoding_of_a_main_clusterless_detector_uses_the_new_operator(
    recording,
):
    """``fit_encoding_model`` on the detector fitted by 11d9b3de, whose
    environment still caches the earlier operator, gives the encoding model a
    fresh fit gives, with the operator recorded, and it decodes. Its
    transitions, which ``fit_encoding_model`` leaves alone, are still the
    ones 11d9b3de built, so its posterior is not a fresh fit's."""
    detector = _load(CLUSTERLESS, "pickle", ClusterlessDetector)
    fresh = clone(detector).fit(*_training_data(recording))

    detector.fit_encoding_model(*_training_data(recording))

    for key, encoding_model in detector.encoding_model_.items():
        assert encoding_model["diffusion_operator"] == DIFFUSION_OPERATOR
        expected = fresh.encoding_model_[key]
        for array in ("occupancy", "summed_ground_process_intensity", "bin_sizes"):
            np.testing.assert_array_equal(encoding_model[array], expected[array])
    posterior = _decode(detector, recording, clusterless=True)
    interior = ~np.isnan(posterior).all(axis=0)
    assert np.isfinite(posterior[:, interior]).all()
    np.testing.assert_allclose(
        posterior[:, interior].sum(axis=1), 1.0, **FLOAT32_ROUNDING
    )


@em_stops_at_max_iter
@pytest.mark.parametrize("estimate_encoding_model", [False, True])
def test_estimating_parameters_of_a_main_clusterless_detector_refits_it_first(
    estimate_encoding_model, recording
):
    """``estimate_parameters`` fits the detector, encoding included, before
    any E-step, so on the detector fitted by 11d9b3de it runs as on a fresh
    detector: the earlier operator's statistics are never decoded."""
    detector = _load(CLUSTERLESS, "pickle", ClusterlessDetector)
    fresh = clone(detector)
    time, position, spike_times, features = _training_data(recording)
    options = {
        "time_edges": time_edges_from_centers(time),
        "max_iter": 1,
        "estimate_encoding_model": estimate_encoding_model,
    }

    results = detector.estimate_parameters(
        time, position, spike_times, features, **options
    )
    fresh_results = fresh.estimate_parameters(
        time, position, spike_times, features, **options
    )

    for encoding_model in detector.encoding_model_.values():
        assert encoding_model["diffusion_operator"] == DIFFUSION_OPERATOR
    np.testing.assert_allclose(
        results.acausal_posterior.values,
        fresh_results.acausal_posterior.values,
        **exact_on_cpu(FLOAT32_ROUNDING),
    )
