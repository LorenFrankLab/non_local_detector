"""Model files saved when a track's edges were laid out by their stored distances.

``tests/compat_data/main-9e25c50f`` holds files that main 9e25c50f wrote
(``generate_track_layout_files.py`` describes the four layouts). A new grid of
those tracks counts samples in other bins, or has other bins. The saved models
belong to the bins they were fitted on, so those are the bins a load gives
them, and only a refit of the whole detector replaces them.
"""

import pickle
from dataclasses import dataclass

import numpy as np
import pytest
from track_linearization import make_track_graph

import non_local_detector as nld
from non_local_detector.exceptions import ValidationError
from non_local_detector.models.base import SortedSpikesDetector
from tests.compat_data.generate_track_layout_files import (
    LAYOUTS,
    T_EDGES,
    T_NODES,
    TIME_EDGES,
    environment,
)
from tests.compat_data.generate_track_layout_files import detector as new_detector
from tests.conftest import FLOAT32_ROUNDING
from tests.models.test_stored_artifact_compatibility import COMPAT_DATA

FILES = COMPAT_DATA / "main-9e25c50f"
TRANSITIONS = ("uniform", "empirical")
# Bins of the saved grid and of a new one, None where that is refused.
N_BINS = {"exact": (30, 30), "long": (31, 30), "steep": (77, 76), "overlap": (32, None)}


def _recording(layout):
    track = "steep" if layout == "steep" else "t"
    with np.load(FILES / "inputs.npz") as inputs:
        spike_times = [inputs[f"{track}_spikes_{cell}"] for cell in range(4)]
        return inputs[f"{track}_time"], inputs[f"{track}_position"], spike_times


def _decode(model, layout):
    time, position, spike_times = _recording(layout)
    return model.predict(
        spike_times, time_edges=TIME_EDGES, position=position, position_time=time
    ).acausal_posterior.values


def _load(layout, transition):
    return SortedSpikesDetector.load_model(FILES / f"{layout}_{transition}.nld")


@pytest.mark.parametrize("transition", TRANSITIONS)
@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_saved_layout_keeps_its_bins_and_decodes_as_when_saved(
    layout, transition, tmp_path
):
    """Also after it is saved again by this version."""
    model = _load(layout, transition)
    model.save_model(tmp_path / "again.nld")
    again = SortedSpikesDetector.load_model(tmp_path / "again.nld")

    with np.load(FILES / "reference.npz") as reference:
        expected = reference[f"{layout}_{transition}"]
    assert len(model.environments_[0].place_bin_centers_) == N_BINS[layout][0]
    decoded = _decode(model, layout)
    np.testing.assert_allclose(decoded, expected, **FLOAT32_ROUNDING)
    np.testing.assert_array_equal(
        again.environments_[0].edges_[0], model.environments_[0].edges_[0]
    )
    np.testing.assert_allclose(_decode(again, layout), decoded, **FLOAT32_ROUNDING)


@pytest.mark.parametrize("layout", ["long", "steep"])
def test_an_encoding_refit_of_a_saved_layout_with_other_bins_is_refused(layout):
    model = _load(layout, "uniform")
    grid, encoding_model = model.environments_[0].place_grid_, model.encoding_model_

    with pytest.raises(ValidationError, match="other position bins") as error:
        model.fit_encoding_model(*_recording(layout))

    assert "fit()" in str(error.value)
    assert model.environments_[0].place_grid_ is grid
    assert model.encoding_model_ is encoding_model
    assert np.isfinite(_decode(model, layout)).any()
    model.fit(*_recording(layout))
    assert len(model.environments_[0].place_bin_centers_) == N_BINS[layout][1]


@pytest.mark.parametrize("pickled", [False, True], ids=["file", "pickle"])
def test_an_encoding_refit_does_not_keep_transitions_of_the_old_samples(pickled):
    """The saved empirical movement counted samples at the end of an arm on the
    next one, where the refitted encoding models no longer do."""
    model = _load("exact", "empirical")
    if pickled:
        model = pickle.loads(pickle.dumps(model))
    grid, encoding_model = model.environments_[0].place_grid_, model.encoding_model_

    with pytest.raises(ValidationError, match="EmpiricalMovement transition") as error:
        model.fit_encoding_model(*_recording("exact"))

    assert "fit()" in str(error.value)
    assert model.environments_[0].place_grid_ is grid
    assert model.encoding_model_ is encoding_model

    old = np.asarray(model.state_space_.continuous_transitions)
    model.fit(*_recording("exact"))
    refitted = np.asarray(model.state_space_.continuous_transitions)
    fresh = new_detector("exact", nld.EmpiricalMovement()).fit(*_recording("exact"))
    np.testing.assert_array_equal(
        refitted, np.asarray(fresh.state_space_.continuous_transitions)
    )
    # Non-trivial: the samples the arms' ends moved change the transitions.
    assert np.abs(refitted - old).max() > 0.1


def test_an_encoding_refit_keeps_transitions_that_read_no_samples():
    model = _load("exact", "uniform")
    model.fit_encoding_model(*_recording("exact"))

    fresh = new_detector("exact", nld.Uniform()).fit(*_recording("exact"))
    np.testing.assert_allclose(
        _decode(model, "exact"), _decode(fresh, "exact"), **FLOAT32_ROUNDING
    )


@dataclass
class _LabTransition:
    """A transition type that was never registered, so may read the fit data."""

    environment_name: str = ""

    def make_state_transition(self, environments, context=None):
        return nld.Uniform(self.environment_name).make_state_transition(
            environments, context
        )


@pytest.mark.parametrize(
    ("transition", "is_refused"),
    [
        (nld.EmpiricalMovement("arms"), True),
        (_LabTransition("arms"), True),
        (nld.EmpiricalMovement("line"), False),
        (nld.Uniform("arms"), False),
    ],
    ids=["empirical", "unregistered", "in another environment", "uniform"],
)
def test_only_transitions_that_counted_the_old_samples_need_a_full_fit(
    transition, is_refused
):
    """Of two environments, only the one whose arms touch counts samples anew."""
    arms = environment("exact")
    arms.environment_name = "arms"
    line = nld.Environment(
        environment_name="line",
        track_graph=make_track_graph(T_NODES[:3], T_EDGES[:2]),
        edge_order=T_EDGES[:2],
        edge_spacing=0.0,
        place_bin_size=2.0,
    )
    names = ("arms", "line")
    model = nld.ContFragSortedSpikesClassifier(
        environments=[arms, line],
        observation_models=[nld.ObservationModel(name) for name in names],
        continuous_transition_types=[
            [
                transition
                if source == target == transition.environment_name
                else nld.Uniform(source, target)
                for target in names
            ]
            for source in names
        ],
        sorted_spikes_algorithm="sorted_spikes_kde",
        sampling_frequency=100.0,
    )
    time, position, spike_times = _recording("exact")
    labels = np.where(time < time[-1] / 2, "arms", "line")
    model.fit(time, position, spike_times, environment_labels=labels)
    # As a detector pickled before edges were measured holds them.
    model.environments_ = tuple(
        fitted._with_grid_before_measured_layouts() for fitted in model.environments_
    )

    if is_refused:
        with pytest.raises(ValidationError, match="transition in environment 'arms'"):
            model.fit_encoding_model(
                time, position, spike_times, environment_labels=labels
            )
    else:
        model.fit_encoding_model(time, position, spike_times, environment_labels=labels)
    assert model.environments_[0].place_grid_.has_measured_layout != is_refused
