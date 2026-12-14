"""Checks of three externally reported findings on the worktree source.

1. Two identical waveform columns under default settings (mark GLM, probe mixture).
2. Probe mixture: per-group fit-time background reference vs the detector's
   shared reference at predict.
3. Clusterless GMM: encoding spike positions interpolate across zero-weight
   tracking samples.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np

import non_local_detector
from non_local_detector import (
    ClusterlessDecoder,
    ContFragClusterlessClassifier,
    Environment,
    ObservationModel,
)
from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS
from non_local_detector.likelihoods import clusterless_probe_mixture as probe

print("source:", non_local_detector.__file__)
warnings.simplefilter("ignore")
which = sys.argv[1]


def session(seed=0, n=3000, n_spikes=600, n_features=4):
    rng = np.random.default_rng(seed)
    time = np.arange(n) / 100.0
    position = (50.0 + 45.0 * np.sin(2.0 * np.pi * time / 10.0))[:, None]
    spike_times = np.sort(rng.uniform(time[0], time[-1], n_spikes))
    unit = rng.integers(0, 3, n_spikes)
    centers = rng.uniform(40.0, 120.0, size=(3, n_features))
    marks = centers[unit] + rng.normal(0.0, 8.0, size=(n_spikes, n_features))
    return time, position, spike_times, marks


if which == "duplicate":
    time, position, spike_times, marks = session()
    marks_dup = marks.copy()
    marks_dup[:, 3] = marks_dup[:, 2]
    for algorithm in (
        "clusterless_mark_glm",
        "clusterless_probe_mixture",
        "clusterless_gmm",
        "clusterless_kde",
    ):
        for label, features in (("distinct columns", marks), ("two identical columns", marks_dup)):
            try:
                ClusterlessDecoder(
                    environments=Environment(place_bin_size=5.0),
                    clusterless_algorithm=algorithm,
                    clusterless_algorithm_params={"disable_progress_bar": True},
                ).fit(time, position, [spike_times], [features])
                print(f"{algorithm}, {label}: fit OK")
            except Exception as error:  # noqa: BLE001 -- report whatever is raised
                print(
                    f"{algorithm}, {label}: RAISED {type(error).__module__}."
                    f"{type(error).__name__}: {str(error)[:200]!r}"
                )

elif which == "reference":
    time, position, spike_times, marks = session(n_features=2)
    groups = (time > time[len(time) // 2]).astype(int)
    late = spike_times > time[len(time) // 2]
    # Group 0's marks are centred near 0, group 1's near 100.
    marks = np.random.default_rng(1).normal(0.0, 5.0, size=marks.shape)
    marks[late] += 100.0
    fitted = []
    original = probe.fit_mark_references

    def spy(features, scale, weights):
        out = original(features, scale, weights)
        fitted.append(np.round(np.asarray(out[0].location), 2))
        return out

    probe.fit_mark_references = spy
    detector = ContFragClusterlessClassifier(
        observation_models=[
            ObservationModel(encoding_group=0),
            ObservationModel(encoding_group=1),
        ],
        environments=Environment(place_bin_size=5.0),
        clusterless_algorithm="clusterless_probe_mixture",
        clusterless_algorithm_params={
            "n_mark_components": 2,
            "n_em_iterations": 2,
            "em_validation_blocks": 0,
            "disable_progress_bar": True,
        },
    ).fit(time, position, [spike_times], [marks], encoding_group_labels=groups)
    print("reference centres fit inside the probe-mixture EM, one per call:", fitted)
    print(
        "detector.mark_reference_ centre used at predict:",
        np.round(np.asarray(detector.mark_reference_[0].location), 2),
    )

elif which == "gmm":
    record = _CLUSTERLESS_ALGORITHMS["clusterless_gmm"]
    rng = np.random.default_rng(0)
    n = 2000
    time = np.arange(n, dtype=float)
    weights = (np.arange(n) % 2 == 0).astype(float)  # every other sample excluded
    included = rng.normal(5.0, 0.3, n)
    spike_times = np.sort(rng.uniform(0.0, n - 1.0, 1500))
    marks = rng.normal(0.0, 1.0, size=(1500, 2))
    for excluded_value in (5.0, 9.0):
        position = np.where(weights > 0, included, excluded_value)[:, None]
        environment = Environment(
            place_bin_size=1.0, position_range=((0.0, 12.0),)
        ).fit_place_grid(position, infer_track_interior=False)
        model = record.fit(
            time,
            position,
            [spike_times],
            [marks],
            environment,
            weights=weights,
            gmm_components_occupancy=1,
            gmm_components_joint=1,
            disable_progress_bar=True,
        )
        joint = model["joint_models"][0]
        occupancy = model["occupancy_model"]
        print(
            f"excluded samples at {excluded_value}: joint GMM mean position = "
            f"{float(np.asarray(joint.means_)[0, 0]):.3f}, occupancy GMM mean = "
            f"{float(np.asarray(occupancy.means_)[0, 0]):.3f}, mean rate = "
            f"{float(np.asarray(model['mean_rates'])[0]):.4f} Hz"
        )
