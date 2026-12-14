"""Shared simulated clusterless / sorted data for perfa_ benchmarks."""

import numpy as np

FS = 500.0


def trajectory(dims: int, duration: float, rng: np.random.Generator, size: float):
    t = np.arange(0, duration, 1 / FS)
    if dims == 1:
        speed = 20.0  # cm/s, back and forth
        phase = (t * speed) % (2 * size)
        pos = np.where(phase < size, phase, 2 * size - phase)[:, None]
    else:
        # smoothed random walk reflected in a size x size box
        v = rng.normal(0, 1, (t.size, 2))
        kernel = np.exp(-0.5 * (np.arange(-500, 501) / 150) ** 2)
        v = np.stack([np.convolve(v[:, i], kernel, mode="same") for i in range(2)], 1)
        v *= 20.0 / np.sqrt(np.mean(np.sum(v**2, 1)))
        pos = np.cumsum(v / FS, axis=0) + size / 2
        pos = np.abs(pos) % (2 * size)
        pos = np.where(pos > size, 2 * size - pos, pos)
    return t, pos


def place_cells(n_cells, dims, size, rng):
    return rng.uniform(0, size, (n_cells, dims))


def spikes_from_rates(t, rate, rng):
    """Poisson spikes from per-sample rates (Hz), jittered within the sample."""
    counts = rng.poisson(rate / FS)
    idx = np.repeat(np.arange(t.size), counts)
    return np.sort(t[idx] + rng.uniform(-0.5, 0.5, idx.size) / FS)


def clusterless(dims, n_electrodes, cells_per_electrode, n_features, duration, seed=0, size=None):
    rng = np.random.default_rng(seed)
    size = size or (200.0 if dims == 1 else 100.0)
    t, pos = trajectory(dims, duration, rng, size)
    spike_times, features = [], []
    for _ in range(n_electrodes):
        centers = place_cells(cells_per_electrode, dims, size, rng)
        marks = rng.uniform(60, 250, (cells_per_electrode, n_features))
        times_e, feats_e = [], []
        for c in range(cells_per_electrode):
            d2 = np.sum((pos - centers[c]) ** 2, 1)
            rate = 0.5 + 12.0 * np.exp(-0.5 * d2 / 10.0**2)
            st = spikes_from_rates(t, rate, rng)
            times_e.append(st)
            feats_e.append(marks[c] + rng.normal(0, 12, (st.size, n_features)))
        # background (multi-unit noise) spikes
        st = spikes_from_rates(t, np.full(t.size, 3.0), rng)
        times_e.append(st)
        feats_e.append(rng.uniform(40, 120, (st.size, n_features)))
        st = np.concatenate(times_e)
        order = np.argsort(st, kind="stable")
        spike_times.append(st[order])
        features.append(np.concatenate(feats_e)[order].astype(np.float32))
    return t, pos, spike_times, features


def sorted_spikes(dims, n_cells, duration, seed=0, size=None):
    rng = np.random.default_rng(seed)
    size = size or (200.0 if dims == 1 else 100.0)
    t, pos = trajectory(dims, duration, rng, size)
    centers = place_cells(n_cells, dims, size, rng)
    spike_times = []
    for c in range(n_cells):
        d2 = np.sum((pos - centers[c]) ** 2, 1)
        rate = 0.5 + 15.0 * np.exp(-0.5 * d2 / 10.0**2)
        spike_times.append(spikes_from_rates(t, rate, rng))
    return t, pos, spike_times
