"""clusterless-kde-diffusion.B2: diffusion fit pairs unmatched features by row.

Claim
-----
fit_clusterless_diffusion_encoding_model selects waveform features by the
integer positions of the supported spikes and never compares row counts, so a
features array longer than spike_times is accepted and spike i is paired with
feature row i. The GMM and mark-GLM fits raise a ValidationError naming the
electrode; the KDE fit raises NumPy's IndexError. Detectors validate the
pairing before any fit, so only direct calls are affected.

Setup
-----
One electrode, 1,000 spikes with features whose first column is the spike's
own index; 100 of them (every tenth) are then removed from spike_times only,
leaving 900 times against the (1000, 2) feature array.

Observed (2026-11-19, main at 23369aa3, macOS arm64)
----------------------------------------------------
diffusion direct fit: returned a model, no exception, no warning.
  stored encoding marks: 966 entries (a spike whose bracketing samples lie
  in two bins is stored twice), their index column drawn from rows 0..899
  only (the last 100 feature rows are never read); 895 of the 900 kept spikes
  are paired with another spike's features (all after the first removed one).
KDE direct fit: IndexError "boolean index did not match indexed array along
  axis 0; size of axis is 1000 but size of corresponding boolean axis is 900".
GMM direct fit: ValidationError "spike times and waveform features disagree
  for electrode 0".
ClusterlessDecoder(clusterless_algorithm="clusterless_diffusion").fit:
  ValidationError "spike times and waveform features disagree for electrode 0".
Features shorter than the times (800 rows): diffusion direct fit raises
  IndexError "index 800 is out of bounds for axis 0 with size 800".

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B2.py
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import ClusterlessDecoder, Environment
from non_local_detector.likelihoods.clusterless_diffusion import (
    fit_clusterless_diffusion_encoding_model,
)
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
)
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)

rng = np.random.default_rng(0)
time = np.arange(0.0, 40.0, 1 / 100)
position = (50 + 45 * np.sin(2 * np.pi * time / 10))[:, None]
environment = Environment(
    place_bin_size=2.0, position_range=[(0.0, 100.0)]
).fit_place_grid(position, infer_track_interior=False)

all_times = np.sort(rng.uniform(0.5, 39.5, 1000))
features = np.column_stack([np.arange(1000.0), rng.normal(100, 20, 1000)])
kept = np.ones(1000, dtype=bool)
kept[5::10] = False  # the caller filtered the times but not the features
spike_times = all_times[kept]
print("spike_times:", spike_times.shape, "features:", features.shape)


def attempt(label, call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
        except Exception as error:  # noqa: BLE001 -- report whatever is raised
            print(f"{label}: raised {type(error).__name__}: {str(error)[:150]}")
            return None
    print(f"{label}: returned, warnings = {[str(w.message)[:80] for w in caught]}")
    return result


model = attempt(
    "diffusion direct fit",
    lambda: fit_clusterless_diffusion_encoding_model(
        time,
        position,
        [spike_times],
        [features],
        environment,
        disable_progress_bar=True,
    ),
)
if model is not None:
    stored = np.asarray(model["encoding_marks"][0])[:, 0].astype(int)
    print(
        "  stored encoding entries:",
        stored.size,
        "| feature rows read: min",
        stored.min(),
        "max",
        stored.max(),
    )
    # Spike i (of the 900 kept) truly owns feature row np.flatnonzero(kept)[i];
    # the fit gave it row i.
    true_rows = np.flatnonzero(kept)
    print(
        "  kept spikes paired with another spike's features:",
        int(np.sum(true_rows != np.arange(900))),
        "of 900",
    )

attempt(
    "KDE direct fit",
    lambda: fit_clusterless_kde_encoding_model(
        time, position, [spike_times], [features], environment,
        disable_progress_bar=True,
    ),
)
attempt(
    "GMM direct fit",
    lambda: fit_clusterless_gmm_encoding_model(
        time, position, [spike_times], [features], environment,
        disable_progress_bar=True,
    ),
)
attempt(
    "diffusion direct fit, features shorter (800 rows)",
    lambda: fit_clusterless_diffusion_encoding_model(
        time, position, [spike_times], [features[:800]], environment,
        disable_progress_bar=True,
    ),
)
attempt(
    "ClusterlessDecoder(clusterless_diffusion).fit",
    lambda: ClusterlessDecoder(
        environments=Environment(place_bin_size=2.0, position_range=[(0.0, 100.0)]),
        clusterless_algorithm="clusterless_diffusion",
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(time, position, [spike_times], [features]),
)
