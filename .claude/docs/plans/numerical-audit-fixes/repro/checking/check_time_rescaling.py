"""Time-rescaling on data simulated from the model: KS should sit inside the band."""

import numpy as np

from non_local_detector.model_checking.sorted_spikes import TimeRescaling, uniform_rescaled_ISIs

rng = np.random.default_rng(0)
dt = 0.002
n = 500_000
t_edges = np.arange(n + 1) * dt
centers = t_edges[:-1] + dt / 2
rate = 5 + 20 * (1 + np.sin(2 * np.pi * centers / 3.0))  # Hz, 5..45

# Continuous-time spikes by thinning, then binned
lam_max = rate.max()
cand = np.sort(rng.uniform(0, t_edges[-1], rng.poisson(lam_max * t_edges[-1])))
r_c = 5 + 20 * (1 + np.sin(2 * np.pi * cand / 3.0))
spk = cand[rng.uniform(size=cand.size) < r_c / lam_max]
counts = np.histogram(spk, t_edges)[0]
is_spike = counts > 0
print("spikes", spk.size, "bins with >1 spike", np.count_nonzero(counts > 1))

for label, kw in [
    ("expected_counts", dict(conditional_intensity=rate * dt)),
    ("Hz + time_edges", dict(conditional_intensity=rate, rate_units="Hz", time_edges=t_edges)),
    ("Hz + time", dict(conditional_intensity=rate, rate_units="Hz", time=centers)),
]:
    tr = TimeRescaling(is_spike=is_spike, **kw)
    u = tr.uniform_rescaled_ISIs()
    ks = tr.ks_statistic()
    band = 1.36 / np.sqrt(u.size)
    print(f"{label:16s}: n={u.size} KS={ks:.4f} band={band:.4f} mean(u)={u.mean():.4f}")

# Exact continuous-time rescaling as a reference
Lam = lambda s: 45 * s - 20 * 3.0 / (2 * np.pi) * (np.cos(2 * np.pi * s / 3.0) - 1)
z = np.diff(np.concatenate([[0.0], Lam(spk)]))
u = np.sort(1 - np.exp(-z))
k = (np.arange(u.size) + 0.5) / u.size
print("exact continuous rescaling KS (midpoint version):", np.abs(u - k).max())

# Wiener adjustment: short trials
n_tr, L = 2000, 50  # 100 ms trials
r = np.full(n_tr * L, 10.0)
trial = np.repeat(np.arange(n_tr), L)
is_sp = rng.uniform(size=r.size) < 1 - np.exp(-r * dt)
for adj in (False, True):
    tr = TimeRescaling(r * dt, is_sp, trial, adjust_for_short_trials=adj)
    print(f"short trials adjust={adj}: KS={tr.ks_statistic():.4f} band={1.36/np.sqrt(tr.n_spikes):.4f}")
