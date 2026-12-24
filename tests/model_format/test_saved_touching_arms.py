"""Models fitted before arms that touch in the 1-D layout were refused.

``tests/compat_data/main-9e25c50f`` holds such a model, which main 9e25c50f
wrote (see ``generate_touching_arms_model.py``). It decodes as it was fitted,
with a warning, but takes no new encoding model on that layout. Its transitions
were built on the layout too, so it takes no corrected environment either: only
``fit`` replaces them.
"""

import pickle
import warnings

import numpy as np
import pytest
from track_linearization import make_track_graph

import non_local_detector as nld
from non_local_detector import environment as environment_module
from non_local_detector.exceptions import ConfigurationError, ParameterWarning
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

    with pytest.warns(ParameterWarning, match=r"\(1, 2\) and \(1, 3\)"):
        posterior = _decode(model, saved)

    np.testing.assert_allclose(posterior, saved["posterior"], **FLOAT32_ROUNDING)
    # Not a second time: warnings are errors here.
    _decode(model, saved)
    # But again in another process.
    with pytest.warns(ParameterWarning, match="saved by a version"):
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

    with pytest.warns(ParameterWarning, match="touch"):
        posterior = _decode(model, saved)
    np.testing.assert_allclose(posterior, saved["posterior"], **FLOAT32_ROUNDING)


def test_the_warning_is_not_spent_when_it_is_raised_as_an_error(model, saved):
    for _ in range(2):  # warnings are errors here
        with pytest.raises(ParameterWarning, match="saved by a version"):
            _decode(model, saved)


def test_the_warning_is_shown_by_default(model, saved):
    """Also where decoding is called from an imported module, unlike a
    ``DeprecationWarning``."""
    with warnings.catch_warnings(record=True) as record:
        warnings.resetwarnings()
        warnings.simplefilter("ignore", DeprecationWarning)
        _decode(model, saved)
    assert [warning.category for warning in record] == [ParameterWarning]


@pytest.fixture
def straight_track(monkeypatch, saved):
    """A model of an earlier version whose bins stay the same when the direction
    of its second edge is corrected, so no array shape or grid hash changes."""
    time, position, spike_times = _recording(saved)
    on_track = np.column_stack([position[:, 0], np.zeros(len(position))])
    model = nld.ContFragSortedSpikesClassifier(
        environments=nld.Environment(
            track_graph=make_track_graph(
                [(0.0, 0.0), (20.0, 0.0), (40.0, 0.0)], [(0, 1), (1, 2)]
            ),
            edge_order=[(0, 1), (2, 1)],
            place_bin_size=2.0,
        ),
        continuous_transition_types=[
            [nld.EmpiricalMovement(), nld.Uniform()],
            [nld.Uniform(), nld.Uniform()],
        ],
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=100.0,
    )
    with monkeypatch.context() as earlier_version:
        earlier_version.setattr(
            environment_module, "_disconnected_neighbors", lambda configuration: []
        )
        model.fit(time, on_track, spike_times)
    return model, {**saved, "position": on_track}


@pytest.mark.parametrize("form", [_as_loaded, _pickled, _saved_again])
def test_correcting_only_the_environment_is_refused(form, straight_track, tmp_path):
    """Decoding would read the saved transitions and rates as if they were of the
    corrected layout, and a new encoding model would replace only the rates."""
    model, recording = straight_track
    environment = model.environments_[0]
    edges = environment.edges_[0]
    environment.edge_order = [(0, 1), (1, 2)]
    environment.fit_place_grid()
    np.testing.assert_array_equal(environment.edges_[0], edges)
    model = form(model, tmp_path)
    encoding_model = model.encoding_model_

    with pytest.raises(ConfigurationError, match=r"\(0, 1\) and \(2, 1\)") as error:
        _decode(model, recording)
    assert "fit()" in str(error.value)
    with pytest.raises(ConfigurationError, match=r"\(0, 1\) and \(2, 1\)"):
        model.fit_encoding_model(*_recording(recording))
    assert model.encoding_model_ is encoding_model

    model.environments[0].edge_order = [(0, 1), (1, 2)]
    model.fit(*_recording(recording))
    assert np.isfinite(_decode(model, recording)).any()


def test_adding_a_gap_to_only_the_environment_is_refused(model, saved):
    model.environments_[0].edge_spacing = [0.0, 15.0]
    model.environments_[0].fit_place_grid()

    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        _decode(model, saved)
    with pytest.raises(ConfigurationError, match=r"\(1, 2\) and \(1, 3\)"):
        model.fit_encoding_model(*_recording(saved))


def test_a_new_fit_with_a_gap_decodes_without_a_warning(saved):
    model = detector([0.0, 15.0]).fit(*_recording(saved))
    assert np.isfinite(_decode(model, saved)).any()
