# Finding clusterless-gmm-glm.E2
#
# Claim: with bin_tile_size set, non-local GMM scoring is a Python loop that
# calls two shape-specialised jitted functions (gmm.estimate_log_prob_resp and
# clusterless_gmm._accumulate_log_likelihood_block) on unpadded shapes, so each
# electrode's (and each chunk's) final spike block compiles anew, where the
# untiled kernel pads spikes and compiles once.
#
# This script counts compiled executables (jit cache entries). It times nothing.
# Run from the repository root (about 20 s):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.E2.py
#
# Result: CONFIRMED through NonLocalClusterlessDetector.predict. Observed output
# is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import warnings

import numpy as np

import non_local_detector
from non_local_detector import Environment, NonLocalClusterlessDetector
from non_local_detector.likelihoods import clusterless_gmm, gmm

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

DT = 0.002
rng = np.random.default_rng(1)
time = np.arange(0.0, 40.0, DT)
position = (75 + 75 * np.sin(2 * np.pi * time / 20))[:, None]
amplitudes = (60.0, 90.0, 120.0)
spike_times, marks = [], []
for center, amplitude in zip((40.0, 120.0, 80.0), amplitudes, strict=True):
    rate = 15 * np.exp(-0.5 * ((position[:, 0] - center) / 10) ** 2) + 0.25
    spiking = rng.random(time.size) < rate * DT
    spike_times.append(time[spiking])
    marks.append(amplitude + rng.normal(0, 5, (int(spiking.sum()), 4)))


def fit(bin_tile_size):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return NonLocalClusterlessDetector(
            environments=Environment(place_bin_size=3.0, position_range=((0.0, 150.0),)),
            infer_track_interior=False,
            sampling_frequency=1 / DT,
            clusterless_algorithm="clusterless_gmm",
            clusterless_algorithm_params={
                "disable_progress_bar": True,
                "gmm_components_occupancy": 4,
                "gmm_components_joint": 4,
                "spike_block_size": 16,
                "bin_tile_size": bin_tile_size,
            },
        ).fit(time, position, spike_times, marks)


def decode(detector, counts, seed):
    """One 1 s decode with ``counts`` spikes on the three electrodes."""
    rng = np.random.default_rng(seed)
    decode_time = np.arange(0.0, 1.0, DT)
    detector.predict(
        [np.sort(rng.uniform(0.0, 0.99, n)) for n in counts],
        [a + rng.normal(0, 5, (n, 4)) for n, a in zip(counts, amplitudes, strict=True)],
        time_edges=detector.calculate_time_edges((decode_time[0], decode_time[-1])),
        position_time=decode_time,
        position=np.full((decode_time.size, 1), 75.0),
    )


KERNELS = {
    "gmm.estimate_log_prob_resp": gmm.estimate_log_prob_resp,
    "_accumulate_log_likelihood_block (tiled)": clusterless_gmm._accumulate_log_likelihood_block,
    "_add_electrode_gmm_intensities (untiled)": clusterless_gmm._add_electrode_gmm_intensities,
}


def sizes():
    return {name: kernel._cache_size() for name, kernel in KERNELS.items()}


# Spike counts per electrode for four successive decodes ("chunks"). With
# spike_block_size=16 the final blocks hold 9/15/5, 3/7/11, 13/1/6, 9/15/5 spikes.
CHUNKS = [(41, 47, 53), (35, 39, 43), (45, 33, 38), (41, 47, 53)]

for label, bin_tile_size in (("untiled (bin_tile_size=None)", None), ("tiled (bin_tile_size=20 of 50 bins)", 20)):
    detector = fit(bin_tile_size)
    print(f"\n{label}: new executables per decode")
    for number, counts in enumerate(CHUNKS):
        before = sizes()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decode(detector, counts, seed=number)
        after = sizes()
        print(
            f"  decode {number}, spikes per electrode {counts}: "
            + ", ".join(f"{name} +{after[name] - before[name]}" for name in KERNELS)
        )

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
#
# untiled (bin_tile_size=None): new executables per decode
#   decode 0, spikes per electrode (41, 47, 53): gmm.estimate_log_prob_resp +1, _accumulate_log_likelihood_block (tiled) +0, _add_electrode_gmm_intensities (untiled) +2
#   decode 1, spikes per electrode (35, 39, 43): gmm.estimate_log_prob_resp +0, _accumulate_log_likelihood_block (tiled) +0, _add_electrode_gmm_intensities (untiled) +0
#   decode 2, spikes per electrode (45, 33, 38): gmm.estimate_log_prob_resp +0, _accumulate_log_likelihood_block (tiled) +0, _add_electrode_gmm_intensities (untiled) +0
#   decode 3, spikes per electrode (41, 47, 53): gmm.estimate_log_prob_resp +0, _accumulate_log_likelihood_block (tiled) +0, _add_electrode_gmm_intensities (untiled) +0
#
# tiled (bin_tile_size=20 of 50 bins): new executables per decode
#   decode 0, spikes per electrode (41, 47, 53): gmm.estimate_log_prob_resp +8, _accumulate_log_likelihood_block (tiled) +8, _add_electrode_gmm_intensities (untiled) +0
#   decode 1, spikes per electrode (35, 39, 43): gmm.estimate_log_prob_resp +6, _accumulate_log_likelihood_block (tiled) +6, _add_electrode_gmm_intensities (untiled) +0
#   decode 2, spikes per electrode (45, 33, 38): gmm.estimate_log_prob_resp +5, _accumulate_log_likelihood_block (tiled) +6, _add_electrode_gmm_intensities (untiled) +0
#   decode 3, spikes per electrode (41, 47, 53): gmm.estimate_log_prob_resp +0, _accumulate_log_likelihood_block (tiled) +0, _add_electrode_gmm_intensities (untiled) +0
