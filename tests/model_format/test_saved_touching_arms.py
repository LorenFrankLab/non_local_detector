"""Models fitted before arms that touch in the 1-D layout were refused.

``tests/compat_data/main-9e25c50f`` holds such a model, which main 9e25c50f
wrote (see ``generate_touching_arms_model.py``). It decodes as it was fitted,
with a warning, but takes no new encoding model on that layout.
"""

import pickle

import numpy as np
import pytest

from non_local_detector.exceptions import CompatibilityWarning, ConfigurationError
from non_local_detector.models.base import SortedSpikesDetector
from tests.compat_data.generate_touching_arms_model import TIME_EDGES, detector
from tests.conftest import FLOAT32_ROUNDING
from tests.models.test_stored_artifact_compatibility import COMPAT_DATA

FILES = COMPAT_DATA / "main-9e25c50f"


@pytest.fixture(scope="module")
def saved():
    with np.load(FILES / "recording.npz") as recording:
        return dict(recording)


@pytest.fixture
def model():
    # Loading does not warn: warnings are errors here.
    return SortedSpikesDetector.load_model(FILES / "touching_arms.nld")


def _recording(saved):
    return (
        saved["time"],
        saved["position"],
        [saved[f"spikes_{cell}"] for cell in range(4)],
    )


def _decode(model, saved):
    time, position, spike_times = _recording(saved)
    return model.predict(
        spike_times, time_edges=TIME_EDGES, position=position, position_time=time
    ).acausal_posterior.values


def _as_loaded(model, path):
    return model


def _pickled(model, path):
    return pickle.loads(pickle.dumps(model))


def _saved_again(model, path):
    model.save_model(path / "again.nld")
    return SortedSpikesDetector.load_model(path / "again.nld")


@pytest.mark.parametrize("form", [_as_loaded, _pickled, _saved_again])
def test_a_saved_model_decodes_as_when_saved_and_warns_once(
    form, model, saved, tmp_path
):
    model = form(model, tmp_path)

    with pytest.warns(CompatibilityWarning, match=r"\(1, 2\) and \(1, 3\)"):
        posterior = _decode(model, saved)

    np.testing.assert_allclose(posterior, saved["posterior"], **FLOAT32_ROUNDING)
    # Not a second time: warnings are errors here.
    _decode(model, saved)
    # But again in another process.
    with pytest.warns(CompatibilityWarning, match="saved by a version"):
        _decode(_pickled(model, tmp_path), saved)


def test_an_encoding_refit_of_a_saved_model_is_refused(model, saved):
    grid, encoding_model = model.environments_[0].place_grid_, model.encoding_model_

    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        model.fit_encoding_model(*_recording(saved))

    assert model.environments_[0].place_grid_ is grid
    assert model.encoding_model_ is encoding_model


@pytest.mark.parametrize("method", ["fit", "estimate_parameters"])
def test_a_refit_of_a_saved_model_is_refused_and_leaves_it(method, model, saved):
    time, position, spike_times = _recording(saved)
    arguments = {} if method == "fit" else {"time_edges": TIME_EDGES}

    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        getattr(model, method)(time, position, spike_times, **arguments)

    with pytest.warns(CompatibilityWarning, match="touch"):
        posterior = _decode(model, saved)
    np.testing.assert_allclose(posterior, saved["posterior"], **FLOAT32_ROUNDING)


def test_a_new_fit_with_a_gap_decodes_without_a_warning(saved):
    model = detector([0.0, 15.0]).fit(*_recording(saved))
    assert np.isfinite(_decode(model, saved)).any()
