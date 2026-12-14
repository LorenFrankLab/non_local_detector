# Claim (model-format-storage.B2): for an environment without a track graph,
# `_environment_state` (model_format/_detector.py:640-646) puts the grid's
# `infer_track_interior` into state.json raw, not through the encoder, so a
# detector built with `infer_track_interior=np.True_` fits and decodes but
# `save_model` raises a bare `TypeError` from `json.dumps`.
#
# Run from the repository root: uv run python <this file>
#
# Observed output: at the bottom of this file.
import tempfile
from pathlib import Path

import numpy as np

import non_local_detector as nld
from non_local_detector.simulate.sorted_spikes_simulation import (
    SAMPLING_FREQUENCY,
    make_simulated_data,
)

print("package:", nld.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in nld.__file__

_, position, spike_times, time, _, _, _, _ = make_simulated_data(seed=0, n_neurons=3)
n = 2_000
time, position = time[:n], position[:n]
spike_times = [st[st <= time[-1]] for st in spike_times]

for flag in (True, np.True_, np.bool_(False)):
    detector = nld.SortedSpikesDecoder(
        infer_track_interior=flag,
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=SAMPLING_FREQUENCY,
    ).fit(time, position, spike_times)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nld"
        try:
            detector.save_model(path)
        except Exception as error:  # noqa: BLE001 -- the reproduction reports it
            print(
                f"infer_track_interior={flag!r} ({type(flag).__name__}): save_model "
                f"RAISED {type(error).__name__}: {error}; file written: {path.exists()}; "
                f"leftovers: {[p.name for p in Path(folder).iterdir()]}"
            )
        else:
            loaded = type(detector).load_model(path)
            print(
                f"infer_track_interior={flag!r} ({type(flag).__name__}): saved and "
                f"loaded; loaded.infer_track_interior={loaded.infer_track_interior!r}"
            )

# Observed (main at 23369aa3, 2026-11-19):
# infer_track_interior=True (bool): saved and loaded; loaded.infer_track_interior=True
# infer_track_interior=np.True_ (bool): save_model RAISED TypeError: Object of type bool is not JSON serializable; file written: False; leftovers: []
# infer_track_interior=np.False_ (bool): save_model RAISED TypeError: Object of type bool is not JSON serializable; file written: False; leftovers: []
