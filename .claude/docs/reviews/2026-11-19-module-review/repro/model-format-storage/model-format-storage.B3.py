# Claim (model-format-storage.B3): `IncrementalResultWriter` builds the store
# in a `tempfile.mkdtemp` directory (result_store.py:69-71) and publishes it by
# rename, so the completed `result_path` directory is mode 0700 whatever the
# umask, unlike `save_model` and `save_results` files, which follow the umask.
#
# Run from the repository root: uv run python <this file>
#
# Observed output: at the bottom of this file.
import os
import stat
import tempfile
from pathlib import Path

import numpy as np

import non_local_detector as nld
from non_local_detector import time_edges_from_centers
from non_local_detector.result_store import IncrementalResultWriter
from non_local_detector.simulate.sorted_spikes_simulation import (
    SAMPLING_FREQUENCY,
    make_simulated_data,
)

print("package:", nld.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in nld.__file__


def mode(path):
    return oct(stat.S_IMODE(os.stat(path).st_mode))


for umask in (0o022, 0o002):
    previous = os.umask(umask)
    try:
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # Reference: what the umask gives an ordinary directory and file.
            (folder / "plain_dir").mkdir()
            (folder / "plain_file").write_text("x")
            writer = IncrementalResultWriter(
                folder / "store",
                {"x": (("time",), (4,), np.float32)},
                {"time": (("time",), np.arange(4.0))},
            )
            writer.write("x", 0, np.zeros(4, np.float32))
            store = writer.complete()
            print(
                f"umask {oct(umask)}: plain mkdir {mode(folder / 'plain_dir')}, "
                f"plain file {mode(folder / 'plain_file')} | result store directory "
                f"{mode(store)}, manifest.json {mode(store / 'manifest.json')}"
            )
    finally:
        os.umask(previous)

# Through the detector: predict(result_path=...) and save_model for comparison.
_, position, spike_times, time, _, _, _, _ = make_simulated_data(seed=0, n_neurons=3)
n = 2_000
time, position = time[:n], position[:n]
spike_times = [st[st <= time[-1]] for st in spike_times]
detector = nld.NonLocalSortedSpikesDetector(
    sorted_spikes_algorithm="sorted_spikes_kde",
    sorted_spikes_algorithm_params={"disable_progress_bar": True},
    sampling_frequency=SAMPLING_FREQUENCY,
).fit(time, position, spike_times)
previous = os.umask(0o002)
try:
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        detector.save_model(folder / "model.nld")
        detector.predict(
            time_edges=time_edges_from_centers(time[:300]),
            position_time=time,
            position=position,
            spike_times=spike_times,
            inference_mode="checkpointed",
            chunk_size=100,
            result_path=folder / "decode",
        )
        print(
            f"umask 0o2, detector: save_model file {mode(folder / 'model.nld')} | "
            f"predict(result_path=...) directory {mode(folder / 'decode')}"
        )
finally:
    os.umask(previous)

# Observed (main at 23369aa3, 2026-11-19, macOS):
# umask 0o22: plain mkdir 0o755, plain file 0o644 | result store directory 0o700, manifest.json 0o644
# umask 0o2: plain mkdir 0o775, plain file 0o664 | result store directory 0o700, manifest.json 0o664
# umask 0o2, detector: save_model file 0o664 | predict(result_path=...) directory 0o700
