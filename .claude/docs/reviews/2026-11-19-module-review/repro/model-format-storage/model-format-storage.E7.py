# Claim (model-format-storage.E7): no test decodes a valid `$item` node (an
# alias of one element of a `$ragged` list), and no saved model emits one, so
# `Decoder._item`'s success path (model_format/_codec.py:555) may never run.
#
# This script (1) shows that the path works at codec level, and (2) saves a
# fresh fit of every registered algorithm and counts the `$item` and `$ragged`
# nodes in its state.json and config.json. The same files also answer two
# neighbouring findings:
#   E2: `stored_transition_blocks` of a fresh fit (dense and structured);
#   E6: how many array members of 4096 bytes or less are deflated.
#
# Run from the repository root: uv run python <this file>
#
# Observed output: at the bottom of this file.
import io
import json
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np

import non_local_detector as nld
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _SORTED_SPIKES_ALGORITHMS,
)
from non_local_detector.model_format._codec import ArrayWriter, Decoder, Encoder
from non_local_detector.simulate import clusterless_simulation, sorted_spikes_simulation
from non_local_detector.simulate.clusterless_simulation import make_simulated_run_data
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", nld.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in nld.__file__

# ---- (1) codec level: a list written as $ragged, then one item referenced again
x, y = np.arange(3.0), np.arange(5.0)
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w") as archive:
    node = Encoder(ArrayWriter(archive)).encode({"a": [x, y], "b": x}, "value")
print("node for 'a':", list(node["a"]), "| node for 'b':", node["b"])
with zipfile.ZipFile(buffer) as archive:
    decoded = Decoder(
        lambda member: np.load(io.BytesIO(archive.read(member)), allow_pickle=False)
    ).decode(node)
print(
    "decoded b equals x:",
    np.array_equal(decoded["b"], x),
    "| decoded b is decoded a[0]:",
    decoded["b"] is decoded["a"][0],
)


# ---- (2) fresh fits of every algorithm (the recordings of tests/model_format)
def tags(path):
    with zipfile.ZipFile(path) as archive:
        state_text = archive.read("state.json").decode()
        text = state_text + archive.read("config.json").decode()
        small = [
            info
            for info in archive.infolist()
            if info.filename.endswith(".npy") and info.file_size <= 4096
        ]
    deflated = sum(info.compress_type == zipfile.ZIP_DEFLATED for info in small)
    return (
        f"$item {text.count('\"$item\"')}, $ragged {text.count('\"$ragged\"')}, "
        f"stored_transition_blocks {json.loads(state_text)['stored_transition_blocks']}, "
        f"array members <= 4096 bytes deflated {deflated} of {len(small)}"
    )


def algorithm_params(algorithm):
    params = {"disable_progress_bar": True}
    if algorithm == "sorted_spikes_mrf":
        params["penalty"] = 1.0
    if algorithm == "clusterless_gmm":
        params.update(gmm_components_occupancy=4, gmm_components_joint=4)
    return params


_, position, spike_times, time, _, _, _, _ = make_simulated_data(seed=0, n_neurons=3)
n = 2_000
sorted_recording = (
    time[:n],
    position[:n],
    {"spike_times": [st[st <= time[n - 1]] for st in spike_times]},
)
sim = make_simulated_run_data(
    n_tetrodes=2, place_field_means=np.arange(0, 80, 20), n_runs=1, seed=0
)
clusterless_recording = (
    sim.position_time,
    sim.position,
    {
        "spike_times": sim.spike_times,
        "spike_waveform_features": sim.spike_waveform_features,
    },
)

cases = [
    (nld.NonLocalSortedSpikesDetector, "sorted_spikes", name, "dense")
    for name in sorted(_SORTED_SPIKES_ALGORITHMS)
]
cases += [
    (nld.NonLocalClusterlessDetector, "clusterless", name, "dense")
    for name in sorted(_CLUSTERLESS_ALGORITHMS)
]
cases += [
    (nld.NonLocalSortedSpikesDetector, "sorted_spikes", "sorted_spikes_kde", "structured"),
    (nld.NonLocalClusterlessDetector, "clusterless", "clusterless_kde", "structured"),
]
with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for cls, key, algorithm, representation in cases:
        is_clusterless = key == "clusterless"
        time, position, spikes = (
            clusterless_recording if is_clusterless else sorted_recording
        )
        rate = (
            clusterless_simulation.SAMPLING_FREQUENCY
            if is_clusterless
            else sorted_spikes_simulation.SAMPLING_FREQUENCY
        )
        detector = cls(
            **{
                f"{key}_algorithm": algorithm,
                f"{key}_algorithm_params": algorithm_params(algorithm),
                "sampling_frequency": rate,
            }
        )
        try:
            detector.fit(
                time, position, **spikes, transition_representation=representation
            )
            path = Path(folder) / f"{algorithm}-{representation}.nld"
            detector.save_model(path)
        except Exception as error:  # noqa: BLE001 -- the reproduction reports it
            print(f"{algorithm} ({representation}): {type(error).__name__}: {error}")
            continue
        print(f"{algorithm} ({representation}): {tags(path)}")

# Observed (main at 23369aa3, 2026-11-19):
# node for 'a': ['$ragged', 'ref', 'jax'] | node for 'b': {'$item': 0, 'index': 0}
# decoded b equals x: True | decoded b is decoded a[0]: True
# sorted_spikes_diffusion (dense): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 21 of 21
# sorted_spikes_glm (dense): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 21 of 21
# sorted_spikes_kde (dense): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 25 of 25
# sorted_spikes_mrf (dense): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 23 of 23
# clusterless_diffusion (dense): $item 0, $ragged 3, stored_transition_blocks [], array members <= 4096 bytes deflated 25 of 25
# clusterless_gmm (dense): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 40 of 40
# clusterless_kde (dense): $item 0, $ragged 2, stored_transition_blocks [], array members <= 4096 bytes deflated 27 of 27
# clusterless_mark_glm (dense): $item 0, $ragged 2, stored_transition_blocks [], array members <= 4096 bytes deflated 34 of 34
# sorted_spikes_kde (structured): $item 0, $ragged 0, stored_transition_blocks [], array members <= 4096 bytes deflated 25 of 25
# clusterless_kde (structured): $item 0, $ragged 2, stored_transition_blocks [], array members <= 4096 bytes deflated 27 of 27
