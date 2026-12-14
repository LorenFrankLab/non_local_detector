"""clusterless-kde-diffusion.B1: KDE intensity past a spatial mask edge.

Claim
-----
With sample weights that step 1 -> 0 between consecutive tracking samples
(is_training, encoding group, environment label, EM weight), the clusterless
KDE fit keeps a spike in that interval at weight (1 - f) at its interpolated
position, up to one tracking step past the last weighted sample, while the
occupancy of that interval sits on the weighted sample. Past the edge the
fitted ground-process intensity then grows roughly like
exp(step * distance / position_std**2) instead of staying at the edge rate.

Setup
-----
0-200 cm linear arena, 2 cm bins, triangle run at 100 cm/s for 80 s, one
electrode firing at a position-independent 200 Hz (regular spike train, so the
true intensity is 200 Hz everywhere), position_std = sqrt(12.5),
weights = (position < 100). Tracking at 30 Hz (3.33 cm steps, below the
sparse-tracking warning at position_std = 3.54 cm) and at 500 Hz (0.2 cm).

References
----------
1. float64 NumPy evaluation of the same estimator (weighted Gaussian KDE of the
   interpolated spike positions over the weighted occupancy KDE): shows the
   package computes what its formula says, i.e. this is the estimator, not a
   float32 artifact.
2. The true rate, 200 Hz at every position.
3. An unweighted KDE fit of a run that turns round at 96.67 cm (the same
   weighted samples, no mask edge).
4. clusterless_diffusion on the same masked data (bins each spike with its
   weighted bracketing sample; zero intensity where occupancy is unresolved).
5. ClusterlessDecoder.fit(is_training=position < 100): the public path.

Observed (2026-11-19, main at 23369aa3, macOS arm64, float32)
-------------------------------------------------------------
fitted ground-process intensity / true rate (200 Hz), at bin centres:

  bin (cm)   KDE 30 Hz   float64 ref   KDE 500 Hz   turn-round   diffusion 30 Hz
      91       0.99286      0.99286      1.0000       1.0141        0.99995
      95       0.97832      0.97832      1.0001       1.0195        1.0001
      97       0.98379      0.98379      1.0002       0.99374       1.0002
      99       1.0135       1.0135       1.0006       0.93968       1.0002
     101       1.0796       1.0796       1.0012       0.86304       1.0002
     105       1.3744       1.3744       1.0034       0.68914       1.0003
     111       2.5923       2.5923       1.0092       0.48225       1.0003
     121      12.496       12.496        1.0252       0.30132       0 (unresolved)
     131      86.804       86.804        1.0492       0.21592       0
     151     6951.8       6951.7         1.1201       0.13702       0
     199     7.2489e8     7.2486e8       1.4107       0.072157      0

max |package / float64 reference - 1| over all 100 bins: 5.9e-05, so the
package evaluates its estimator correctly; the estimator is what grows.
Inside the trained half the error is about 2% (bins 95 and 97).
The turn-round run (no mask) decays like 1 / distance past its last sample; it
does not grow. No warning is raised at 30 Hz (largest step 3.33 cm is below
position_std 3.54 cm).

Through ClusterlessDecoder.fit(is_training=position[:, 0] < 100) at 30 Hz the
stored summed_ground_process_intensity matches the float64 estimator on the
detector's own grid to 5.9e-05 (it infers 77 interior bins from these exactly
repeating 30 Hz samples), with no warning: 1.08x at 101 cm, 2.59x at 111,
12.5x at 121, 86.8x at 131, 6952x at 151 and 7.2e8x at 199.

Decode consequence (detector's model): the non-local expected-count term of one
spike-free 2 ms bin is -0.397 nats at 91 cm, -1.04 at 111 cm, -5.0 at 121 cm,
-34.7 at 131 cm, -2.8e3 at 151 cm and -2.9e8 at 199 cm; the true value is -0.4
at every position.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B1.py
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import ClusterlessDecoder, Environment
from non_local_detector.likelihoods.clusterless_diffusion import (
    fit_clusterless_diffusion_encoding_model,
)
from non_local_detector.likelihoods.clusterless_kde import (
    fit_clusterless_kde_encoding_model,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)

SIGMA = float(np.sqrt(12.5))
RATE = 200.0  # Hz, position independent
DURATION = 80.0  # s
SPEED = 100.0  # cm / s
EDGE = 100.0  # cm
REPORT = (91.0, 95.0, 97.0, 99.0, 101.0, 105.0, 111.0, 121.0, 131.0, 151.0, 199.0)


def triangle(t: np.ndarray, top: float = 200.0) -> np.ndarray:
    """Back-and-forth run between 0 and ``top`` at SPEED."""
    phase = np.mod(SPEED * t, 2 * top)
    return np.where(phase <= top, phase, 2 * top - phase)


def make_run(sampling_rate: float, top: float = 200.0):
    n = round(DURATION * sampling_rate)
    time = np.arange(n) / sampling_rate
    position = triangle(time, top)[:, None]
    # Regular 200 Hz train, offset so no spike sits on a tracking sample.
    spike_times = np.arange(0.00123, time[-1], 1.0 / RATE)
    features = np.zeros((spike_times.size, 2))
    return time, position, spike_times, features


def make_environment(position: np.ndarray) -> Environment:
    return Environment(
        place_bin_size=2.0, position_range=[(0.0, 200.0)]
    ).fit_place_grid(np.array([[0.0], [200.0]]), infer_track_interior=False)


def float64_reference(time, position, spike_times, weights, centers):
    """Weighted KDE ratio in float64, written out from the definitions."""
    dt = time[1] - time[0]
    exposure = np.full(time.size, dt)  # uniform samples, half-cell endpoints
    occupancy_weights = weights * exposure
    kernel = lambda x, samples: np.exp(  # noqa: E731
        -0.5 * ((x[:, None] - samples[None, :]) / SIGMA) ** 2
    ) / (SIGMA * np.sqrt(2 * np.pi))
    occupancy = kernel(centers, position[:, 0]) @ occupancy_weights
    occupancy /= occupancy_weights.sum()
    inside = (spike_times >= time[0] - dt / 2) & (spike_times <= time[-1] + dt / 2)
    spikes = spike_times[inside]
    spike_weights = np.interp(spikes, time, weights)
    spike_positions = np.interp(spikes, time, position[:, 0])
    ground = kernel(centers, spike_positions) @ spike_weights / spike_weights.sum()
    mean_rate = spike_weights.sum() / occupancy_weights.sum()
    return mean_rate * ground / occupancy


def at(centers, values, where):
    return np.array([values[np.argmin(np.abs(centers - x))] for x in where])


results = {}
for sampling_rate in (30.0, 500.0):
    time, position, spike_times, features = make_run(sampling_rate)
    environment = make_environment(position)
    centers = np.asarray(environment.place_bin_centers_)[:, 0]
    weights = (position[:, 0] < EDGE).astype(float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = fit_clusterless_kde_encoding_model(
            time,
            position,
            [spike_times],
            [features],
            environment,
            weights,
            position_std=SIGMA,
            disable_progress_bar=True,
        )
    print(
        f"\n{sampling_rate:.0f} Hz tracking: step "
        f"{np.abs(np.diff(position[:, 0])).max():.3f} cm, warnings: "
        f"{[str(w.message)[:60] for w in caught]}"
    )
    results[sampling_rate] = np.asarray(model["summed_ground_process_intensity"])
    if sampling_rate == 30.0:
        reference = float64_reference(time, position, spike_times, weights, centers)
        kept = (time, position, spike_times, features, environment, weights)

time, position, spike_times, features, environment, weights = kept

# Reference 3: unweighted fit of a run that turns round at 96.67 cm.
turn_time, turn_position, turn_spikes, turn_features = make_run(30.0, top=290 / 3)
turn_model = fit_clusterless_kde_encoding_model(
    turn_time,
    turn_position,
    [turn_spikes],
    [turn_features],
    environment,
    position_std=SIGMA,
    disable_progress_bar=True,
)
turn = np.asarray(turn_model["summed_ground_process_intensity"])

# Reference 4: clusterless_diffusion on the same masked data.
diffusion_model = fit_clusterless_diffusion_encoding_model(
    time,
    position,
    [spike_times],
    [features],
    environment,
    weights,
    position_std=SIGMA,
    disable_progress_bar=True,
)
diffusion = np.asarray(diffusion_model["summed_ground_process_intensity"])

print("\nfitted ground-process intensity / true rate (200 Hz):")
print(
    f"{'bin':>6} {'KDE 30Hz':>11} {'float64 ref':>11} {'KDE 500Hz':>11} "
    f"{'turn-round':>11} {'diffusion':>11}"
)
columns = [
    at(centers, values, REPORT) / RATE
    for values in (results[30.0], reference, results[500.0], turn, diffusion)
]
for row, x in enumerate(REPORT):
    print(f"{x:6.0f} " + " ".join(f"{column[row]:11.5g}" for column in columns))
print(
    "max |package / float64 reference - 1| over all bins:",
    float(np.max(np.abs(results[30.0] / reference - 1))),
)

# Reference 5: the public detector path.
detector = ClusterlessDecoder(
    environments=Environment(place_bin_size=2.0, position_range=[(0.0, 200.0)]),
    clusterless_algorithm="clusterless_kde",
    clusterless_algorithm_params={
        "position_std": SIGMA,
        "waveform_std": 24.0,
        "block_size": 10_000,
        "disable_progress_bar": True,
    },
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    detector.fit(
        time,
        position,
        [spike_times],
        [features],
        is_training=position[:, 0] < EDGE,
    )
print("\ndetector.fit warnings:", sorted({type(w.message).__name__ for w in caught}))
(detector_model,) = detector.encoding_model_.values()
detector_intensity = np.asarray(detector_model["summed_ground_process_intensity"])
detector_centers = np.asarray(detector_model["environment"].place_bin_centers_)[
    np.asarray(detector_model["environment"].is_track_interior_).ravel(), 0
]
# The detector fits its own grid (interior inferred from the positions), so
# compare at its bin centres against the float64 estimator evaluated there.
detector_reference = float64_reference(
    time, position, spike_times, weights, detector_centers
)
print("detector grid: first centres", detector_centers[:3], "n =", detector_centers.size)
print(
    "detector.fit(is_training=position < 100) intensity / 200 Hz at",
    REPORT,
    ":",
    np.array2string(
        at(detector_centers, detector_intensity, REPORT) / RATE, precision=5
    ),
)
print(
    "max |detector model / float64 reference - 1| over the detector's bins:",
    float(np.max(np.abs(detector_intensity / detector_reference - 1))),
)
print(
    "expected-count term of one spike-free 2 ms bin (nats), detector model:",
    np.array2string(
        -0.002 * at(detector_centers, detector_intensity, REPORT), precision=4
    ),
    "(true: -0.4 everywhere)",
)
