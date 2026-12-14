"""Check simulator rate definitions against the distributions they claim."""

import numpy as np
from scipy.stats import multivariate_normal

from non_local_detector.simulate import simulate
from non_local_detector.simulate._common import simulate_place_field_firing_rate
from non_local_detector.simulate.sorted_spikes_simulation import create_place_field
from non_local_detector.simulate.clusterless_simulation import make_simulated_run_data

# 1. Peak rate normalised by the trajectory max, not the field peak.
position = np.linspace(0.0, 100.0, 10_001)[:, None]
for mean in [50.0, 105.0, 120.0]:
    rate = simulate_place_field_firing_rate([mean], position, max_rate=15.0, variance=12.5)
    truth = 15.0 * np.exp(-0.5 * (position[:, 0] - mean) ** 2 / 12.5)
    print(
        f"field mean {mean:6.1f}: simulated rate at x=100 = {rate[-1]:8.4f} Hz, "
        f"claimed Gaussian with peak 15 Hz at mean gives {truth[-1]:.3e} Hz"
    )
rate = create_place_field(120.0, position[:, 0])
print("create_place_field(mean=120) rate at x=100:", rate[-1], "(claimed ~", 0.001 + 20 * np.exp(-0.5 * 400 / 12.5), ")")

# Same field, two trajectories: different rate maps at the same location.
pos_a = np.linspace(0, 100, 1001)[:, None]
pos_b = np.linspace(0, 60, 601)[:, None]
ra = simulate_place_field_firing_rate([70.0], pos_a)
rb = simulate_place_field_firing_rate([70.0], pos_b)
print("rate at x=60 for field at 70: trajectory 0-100 ->", ra[600], " trajectory 0-60 ->", rb[-1])

# 2. Multiunit: counts truncated to one spike per sample and cross-neuron collisions.
rng = np.random.default_rng(0)
fs = 1000
n_time = 2_000_000
pos = np.full((n_time, 1), 0.0)
means = np.array([[0.0], [0.0]])  # two neurons with fields at the animal's position
marks = simulate.simulate_multiunit_with_place_fields(
    means, pos, max_rate=100.0, sampling_frequency=fs, rng=rng
)
n_spikes = np.count_nonzero(~np.isnan(marks[:, 0]))
claimed = 2 * 100.0 * n_time / fs
print(
    f"multiunit spikes {n_spikes} vs claimed Poisson mean {claimed:.0f}: "
    f"ratio {n_spikes / claimed:.4f}; expected under truncation+overwrite "
    f"{(1 - np.exp(-0.2)) / 0.2:.4f}"
)
# Mark labels: fraction of spikes from neuron 0 (mark center 0) vs 1 (center 5)
lab = marks[~np.isnan(marks[:, 0]), 0] > 2.5
print("fraction of kept spikes from neuron 1 (overwrites):", lab.mean(), "(should be 0.5)")

# 3. Default run simulation: rate shortfall
sim = make_simulated_run_data()
n_obs = sum(len(s) for s in sim.spike_times)
p = sim.position[:, 0]
from non_local_detector.simulate.clusterless_simulation import PLACE_FIELD_MEANS
lam = np.zeros_like(p)
lam_trunc = np.zeros_like(p)
for tet in PLACE_FIELD_MEANS.reshape(5, -1):
    lam_tet = sum(
        simulate_place_field_firing_rate([m], sim.position, max_rate=100.0, variance=12.5) / 1000
        for m in tet
    )
    lam += lam_tet
    lam_trunc += 1 - np.exp(-lam_tet)
print(
    f"default make_simulated_run_data: spikes {n_obs}, Poisson expectation {lam.sum():.0f}, "
    f"truncated expectation {lam_trunc.sum():.0f}, ratio obs/Poisson {n_obs / lam.sum():.4f}"
)
