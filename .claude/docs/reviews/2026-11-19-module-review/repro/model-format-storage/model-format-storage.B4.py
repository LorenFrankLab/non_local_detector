# Claim (model-format-storage.B4): `_data_blocks` (model_format/_detector.py:482)
# skips every fit-data block with one row or one column as "built from the
# one-bin rule". The rule (`transition_operators._one_bin_block`) covers only
# blocks where exactly one side has one bin; a 1x1 block is built by the
# transition's own `make_state_transition`. An `EmpiricalMovement` block
# between two one-bin states is therefore neither stored nor rebuildable, and
# `save_model` fails.
#
# Run from the repository root: uv run python <this file>
#
# Observed output: at the bottom of this file.
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import non_local_detector as nld
from non_local_detector import Environment
from non_local_detector.model_format import register_type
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


@dataclass
class OccupancyTransition:
    """A custom fit-data transition: every row is the position occupancy."""

    environment_name: str = ""

    def make_state_transition(self, environments, context=None):
        if context is None or context.position is None:
            msg = "OccupancyTransition needs the animal's position"
            raise ValueError(msg)
        # np.histogram, not Environment.get_bin_ind, which raises IndexError
        # on a one-bin grid (the built-in EmpiricalMovement fails there).
        counts, _ = np.histogram(context.position[:, 0], environments[0].edges_[0])
        counts = counts.astype(float)
        return np.tile(counts / counts.sum(), (counts.size, 1))


register_type(
    OccupancyTransition, "reviewlab.OccupancyTransition", block_needs_fit_data=True
)

for transition in (nld.Identity(), nld.EmpiricalMovement(), OccupancyTransition()):
    detector = nld.SortedSpikesDecoder(
        environments=Environment(place_bin_size=100.0, position_range=((0.0, 30.0),)),
        continuous_transition_types=[[transition]],
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=SAMPLING_FREQUENCY,
    )
    try:
        detector.fit(time, position, spike_times)
    except Exception as error:  # noqa: BLE001 -- the reproduction reports it
        print(f"{type(transition).__name__}: fit RAISED {type(error).__name__}: {error}")
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(f"   raised in: {frame.name} ({Path(frame.filename).name}:{frame.lineno})")
        continue
    print(
        f"{type(transition).__name__}: fitted; grid shape "
        f"{detector.environments_[0].place_bin_centers_.shape}; continuous transition "
        f"{np.asarray(detector.continuous_state_transitions_).tolist()}"
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.nld"
        try:
            detector.save_model(path)
        except Exception as error:  # noqa: BLE001 -- the reproduction reports it
            print(
                f"{type(transition).__name__}: save_model RAISED "
                f"{type(error).__name__}: {str(error).splitlines()[0]}"
            )
            frames = traceback.extract_tb(error.__traceback__)
            print("   raised in:", frames[-1].name)
            print("   via:", " > ".join(f.name for f in frames[-9:]))
        else:
            type(detector).load_model(path)
            print(f"{type(transition).__name__}: saved and loaded")

# Control: the same custom transition on the default many-bin grid saves, with
# its block stored.
detector = nld.SortedSpikesDecoder(
    continuous_transition_types=[[OccupancyTransition()]],
    sorted_spikes_algorithm="sorted_spikes_kde",
    sorted_spikes_algorithm_params={"disable_progress_bar": True},
    sampling_frequency=SAMPLING_FREQUENCY,
).fit(time, position, spike_times)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "model.nld"
    detector.save_model(path)
    loaded = type(detector).load_model(path)
    print(
        "OccupancyTransition, many-bin grid: saved and loaded; stored blocks",
        loaded._rebuild_check_.stored_blocks,
    )

# Observed (main at 23369aa3, 2026-11-19):
# Identity: fitted; grid shape (1, 1); continuous transition [[1.0]]
# Identity: saved and loaded
# EmpiricalMovement: fit RAISED IndexError: index -1 is out of bounds for axis 0 with size 0
#    raised in: get_bin_ind (environment.py:1703)
# OccupancyTransition: fitted; grid shape (1, 1); continuous transition [[1.0]]
# OccupancyTransition: save_model RAISED ValueError: OccupancyTransition needs the animal's position
#    raised in: make_state_transition
#    via: <module> > save_model > save_detector > detector_documents > _blocks_a_load_would_change > _rebuilt_state_space > continuous_state_transitions > _make_transition_block > make_state_transition
# OccupancyTransition, many-bin grid: saved and loaded; stored blocks ((0, 0),)
#
# So the reviewer's scenario (the built-in EmpiricalMovement on a one-bin
# grid) never reaches save_model: the fit itself fails in
# Environment.get_bin_ind. The save_model defect is reached only by a
# registered custom transition with block_needs_fit_data=True.
