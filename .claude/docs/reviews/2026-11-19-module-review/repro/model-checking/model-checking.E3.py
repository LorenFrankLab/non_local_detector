"""model-checking.E3 (tests): the missing exact check of IRCM's u, as a script.

Claim: no test compares ircm_transform's rescaled intervals u for a fitted
KDE or diffusion model with a reference value; they are only tested
statistically (KS p > 1e-3 on ~2,500 simulated spikes, and rejection of a
doubled rate), so a ground intensity wrong by a constant few percent passes.

This script is the comparison such a test would make. It does not show a
defect in src: it shows the values are right today, and how far u moves for
a 5% error in the ground intensity (what the statistical tests would have to
detect).

Reference: float64 brute-force KDE ratio (KDE), or the fit's stored
summed_ground_process_intensity read at each sample's bin (diffusion, one
electrode); integrated between spikes as a piecewise-linear function of time
with numpy.trapezoid; u = 1 - exp(-integral).

Observed (main at 23369aa3), ``uv run python <this file>``:

  encoding: 6000 samples, 618 spikes; 120 test spikes on a 30 s trajectory
  clusterless_kde:       max |u - reference| = 1.0e-06  (float32 KDE vs float64)
      with the ground intensity scaled by 1.05: max |u - reference| = 0.0179
  clusterless_diffusion: max |u - reference| = 2.0e-08
      with the ground intensity scaled by 1.05: max |u - reference| = 0.0179
  KS band for p > 1e-3 at 2,500 spikes: 0.0390
"""

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import fit_clusterless_kde_encoding_model
from non_local_detector.likelihoods.clusterless_diffusion import (
    fit_clusterless_diffusion_encoding_model,
)
from non_local_detector.model_checking import _clusterless_models
from non_local_detector.model_checking.clusterless import ircm_transform

POSITION_STD, WAVEFORM_STD, FREQUENCY = 5.0, 1.0, 100.0
rng = np.random.default_rng(7)


def trajectory(duration: float, phase: float) -> tuple[np.ndarray, np.ndarray]:
    time = np.arange(0.0, duration, 1.0 / FREQUENCY)
    return time, (50.0 + 45.0 * np.sin(2 * np.pi * time / 20.0 + phase))[:, None]


time, position = trajectory(60.0, 0.0)
environment = Environment(place_bin_size=2.5).fit_place_grid(
    position, infer_track_interior=False
)
spike_times, marks = [], []
for center, mark_mean in ((30.0, (0.0, 0.0)), (70.0, (3.0, 2.0))):
    rate = 25.0 * np.exp(-0.5 * ((position[:, 0] - center) / 8.0) ** 2) + 1.0
    is_spike = rng.uniform(size=time.size) < rate / FREQUENCY
    times = time[is_spike] + rng.uniform(0, 1.0 / FREQUENCY, is_spike.sum())
    spike_times.append(times)
    marks.append(rng.normal(mark_mean, 0.7, (times.size, 2)))
order = np.argsort(np.concatenate(spike_times))
spike_times = np.concatenate(spike_times)[order]
marks = np.concatenate(marks)[order]
keep = spike_times <= time[-1]
spike_times, marks = spike_times[keep], marks[keep]
print("encoding: samples", time.size, "spikes", spike_times.size)

fits = {
    "clusterless_kde": fit_clusterless_kde_encoding_model,
    "clusterless_diffusion": fit_clusterless_diffusion_encoding_model,
}
models = {
    name: fit(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        position_std=POSITION_STD,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )
    for name, fit in fits.items()
}


def kde_density(points: np.ndarray, samples, weights) -> np.ndarray:
    samples = np.asarray(samples, np.float64)
    weights = np.asarray(weights, np.float64)
    out = np.empty(len(points))
    for first in range(0, len(points), 500):
        d = points[first : first + 500, None, 0] - samples[None, :, 0]
        kernel = np.exp(-0.5 * (d / POSITION_STD) ** 2) / (np.sqrt(2 * np.pi) * POSITION_STD)
        out[first : first + 500] = kernel @ (weights / weights.sum())
    return out


def reference_ground(name: str, model: dict, positions: np.ndarray) -> np.ndarray:
    if name == "clusterless_kde":
        occupancy, gpi = model["occupancy_model"], model["gpi_models"][0]
        return (
            float(model["mean_rates"][0])
            * kde_density(positions, gpi.samples_, gpi.weights_)
            / kde_density(positions, occupancy.samples_, occupancy.weights_)
        )
    node_order = np.asarray(model["node_order"])
    full_to_local = np.full(len(environment.place_bin_centers_), -1)
    full_to_local[node_order] = np.arange(node_order.size)
    bins = full_to_local[environment.get_bin_ind(positions)]
    return np.asarray(model["summed_ground_process_intensity"], np.float64)[bins]


def reference_u(test_time, ground, test_spikes) -> np.ndarray:
    starts = np.concatenate(([test_time[0]], test_spikes[:-1]))
    integrals = []
    for a, b in zip(starts, test_spikes, strict=True):
        inside = test_time[(test_time > a) & (test_time < b)]
        knots = np.concatenate(([a], inside, [b]))
        integrals.append(np.trapezoid(np.interp(knots, test_time, ground), knots))
    return -np.expm1(-np.array(integrals))


test_time, test_position = trajectory(30.0, 1.3)
test_spikes = np.sort(rng.uniform(test_time[0], test_time[-1], 120))
test_marks = rng.normal(1.5, 1.5, (120, 2))

for name, model in models.items():
    u, _ = ircm_transform(model, 0, test_time, test_position, test_spikes, test_marks)
    expected = reference_u(test_time, reference_ground(name, model, test_position), test_spikes)
    print(f"{name}: max |u - reference| = {np.abs(u - expected).max():.3g} (n = {u.size})")

    # What a 5% error in the ground intensity does to u.
    cls = _clusterless_models.KDEElectrode if name == "clusterless_kde" else _clusterless_models.DiffusionElectrode
    original = cls.ground_intensity
    cls.ground_intensity = lambda self, positions, _f=original: 1.05 * _f(self, positions)
    try:
        u_wrong, _ = ircm_transform(model, 0, test_time, test_position, test_spikes, test_marks)
    finally:
        cls.ground_intensity = original
    print(f"    ground intensity x 1.05: max |u - reference| = {np.abs(u_wrong - expected).max():.3g}")

print("KS band for p > 1e-3 at 2,500 spikes:", np.sqrt(-0.5 * np.log(1e-3 / 2)) / np.sqrt(2500))
