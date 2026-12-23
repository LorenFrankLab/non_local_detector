"""Model files saved when a track's edges were laid out by their stored distances.

``tests/compat_data/main-9e25c50f`` holds files that main 9e25c50f wrote
(``generate_track_layout_files.py`` describes the four layouts). A new grid of
those tracks counts samples in other bins, or has other bins. The saved models
belong to the bins they were fitted on, so those are the bins a load gives
them, and only a refit of the whole detector replaces them.
"""

import numpy as np
import pytest

from non_local_detector.exceptions import ValidationError
from non_local_detector.models.base import SortedSpikesDetector
from tests.compat_data.generate_track_layout_files import (
    LAYOUTS,
    TIME_EDGES,
)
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
