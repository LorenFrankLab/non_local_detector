"""Separate discrete-time bias from multi-spike collapse in TimeRescaling.

Data are generated *from the model* in each case, so a correct goodness-of-fit
transform should give KS inside the 95% band ~95% of the time.
"""

import numpy as np

from non_local_detector.model_checking.sorted_spikes import TimeRescaling

rng = np.random.default_rng(0)
dt = 0.002
n = 500_000
centers = (np.arange(n) + 0.5) * dt


def report(label, intensity, is_spike, **kw):
    tr = TimeRescaling(intensity, is_spike, **kw)
    u = tr.uniform_rescaled_ISIs()
    print(
        f"{label:58s} n={u.size:6d} KS={tr.ks_statistic():.4f} "
        f"band={1.36 / np.sqrt(u.size):.4f} mean(u)={u.mean():.4f}"
    )


for peak in (10.0, 40.0):
    rate = 0.5 * peak * (1 + np.sin(2 * np.pi * centers / 3.0)) + 1.0  # Hz
    lam = rate * dt  # Poisson mean per bin
    counts = rng.poisson(lam)
    report(f"peak {peak:4.0f} Hz Poisson counts, expected_counts=lam", lam, counts > 0)
    report(f"peak {peak:4.0f} Hz Poisson counts, Hz+time_edges", rate, counts > 0,
           rate_units="Hz", time_edges=np.arange(n + 1) * dt)
    # Bernoulli data with per-bin spike probability p = 1-exp(-lam): exactly what
    # a binned decoder's per-bin model says; still discrete.
    p = 1 - np.exp(-lam)
    b = rng.uniform(size=n) < p
    report(f"peak {peak:4.0f} Hz Bernoulli(p=1-exp(-lam)), expected_counts=lam", lam, b)
    # Haslinger-Pipa-Brown (2010) discrete-time correction for comparison
    idx = np.flatnonzero(b)
    q = -np.log(1 - p)  # = lam
    cs = np.concatenate([[0.0], np.cumsum(q)])
    xi = []
    prev = -1
    for k in idx:
        tau = cs[k] - cs[prev + 1]  # sum of q over bins strictly between
        r = rng.uniform()
        delta = -np.log(1 - r * (1 - np.exp(-q[k])))
        xi.append(tau + delta)
        prev = k
    u = np.sort(1 - np.exp(-np.asarray(xi)))
    ks = np.abs(u - (np.arange(u.size) + 0.5) / u.size).max()
    print(f"{'   discrete-time corrected (Haslinger 2010) for same data':58s} n={u.size:6d} KS={ks:.4f}")
