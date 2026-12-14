# Finding clusterless-gmm-glm.B2
#
# Claim: a NaN waveform feature on a weighted training spike makes the
# clusterless GMM fit raise "X contains non-finite values" (from
# GaussianMixtureModel.fit), naming neither the electrode nor
# spike_waveform_features, while the KDE, diffusion and mark-GLM fits say
# "spike_waveform_features must contain only finite values". Reachable through
# a detector's fit.
#
# Run from the repository root (a few seconds):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B2.py
#
# Result: CONFIRMED through NonLocalClusterlessDetector.fit. Observed output is
# pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import warnings

import numpy as np

import non_local_detector
from non_local_detector import Environment, NonLocalClusterlessDetector

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

DT = 0.002
rng = np.random.default_rng(1)
time = np.arange(0.0, 40.0, DT)
position = (75 + 75 * np.sin(2 * np.pi * time / 20))[:, None]
spike_times, marks = [], []
for center, amplitude in ((40.0, 60.0), (120.0, 90.0), (80.0, 120.0)):
    rate = 15 * np.exp(-0.5 * ((position[:, 0] - center) / 10) ** 2) + 0.25
    spiking = rng.random(time.size) < rate * DT
    spike_times.append(time[spiking])
    marks.append(amplitude + rng.normal(0, 5, (int(spiking.sum()), 4)))
marks[2][7, 1] = np.nan  # one training spike of electrode 2 has a NaN amplitude

for algorithm in (
    "clusterless_gmm",
    "clusterless_kde",
    "clusterless_mark_glm",
    "clusterless_diffusion",
):
    detector = NonLocalClusterlessDetector(
        environments=Environment(place_bin_size=3.0, position_range=((0.0, 150.0),)),
        infer_track_interior=False,
        sampling_frequency=1 / DT,
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={"disable_progress_bar": True}
        if algorithm == "clusterless_gmm"
        else None,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            detector.fit(time, position, spike_times, marks)
        print(f"\n{algorithm}: fit did not raise")
    except Exception as error:  # noqa: BLE001 -- the message is what is under test
        text = str(error)
        print(f"\n{algorithm}: {type(error).__name__}")
        print("   ", text.replace("\n", "\n    "))
        print(
            f"    names an electrode: {'electrode' in text.lower()}; "
            f"names spike_waveform_features: {'spike_waveform_features' in text}"
        )

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
#
# clusterless_gmm: ValidationError
#     X contains non-finite values
#
#     Expected: all entries of X with positive weight are finite
#     Got: X has NaN or Inf entries
#
#     Hint: Remove or impute NaN/Inf samples before fitting
#
#     Example:
#         X = X[np.all(np.isfinite(X), axis=1)]
#     names an electrode: False; names spike_waveform_features: False
#
# clusterless_kde: ValidationError
#     spike_waveform_features must contain only finite values
#     names an electrode: False; names spike_waveform_features: True
#
# clusterless_mark_glm: ValidationError
#     spike_waveform_features must contain only finite values
#     names an electrode: False; names spike_waveform_features: True
#
# clusterless_diffusion: ValidationError
#     spike_waveform_features must contain only finite values
#     names an electrode: False; names spike_waveform_features: True
