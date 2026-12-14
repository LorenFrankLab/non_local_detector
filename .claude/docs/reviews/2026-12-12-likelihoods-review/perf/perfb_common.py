"""Shared synthetic data and timing helpers for the perf_b investigation."""

import importlib.util
import statistics
import sys
import time

import numpy as np

import non_local_detector

assert "/perf_b/" in non_local_detector.__file__, non_local_detector.__file__

from non_local_detector.environment import Environment  # noqa: E402

SCRATCH = "/private/tmp/claude-501/s/733994116693/scratchpad"


def load_original(module_name, filename):
    """Import a saved copy of an unpatched module under another name."""
    spec = importlib.util.spec_from_file_location(module_name, f"{SCRATCH}/{filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def random_walk(n, n_dims, extent, rng, step=0.6):
    """Reflecting random walk in [0, extent]^n_dims, shape (n, n_dims)."""
    steps = rng.normal(0, step, (n, n_dims))
    pos = np.cumsum(steps, axis=0) % (2 * extent)
    return np.where(pos > extent, 2 * extent - pos, pos)


def make_environment(position, bin_size, extent):
    return Environment(
        place_bin_size=bin_size,
        position_range=tuple((0.0, extent) for _ in range(position.shape[1])),
    ).fit_place_grid(position, infer_track_interior=False)


def clusterless_data(
    n_electrodes,
    n_enc,
    n_dims,
    extent,
    bin_size,
    dec_rate_hz,
    dec_seconds,
    n_features=4,
    seed=0,
    sampling_frequency=500.0,
):
    """Encoding and decoding clusterless spikes with place-tuned units.

    Each electrode has 5 units with distinct mean marks and place fields.
    """
    rng = np.random.default_rng(seed)
    enc_seconds = max(60.0, n_enc / 50.0)
    n_pos = int(enc_seconds * sampling_frequency)
    position_time = np.arange(n_pos) / sampling_frequency
    position = random_walk(n_pos, n_dims, extent, rng, step=extent / 40)
    environment = make_environment(position, bin_size, extent)

    def spikes(n, t0, t1, electrode_rng, means, centers):
        times = np.sort(electrode_rng.uniform(t0, t1, n))
        unit = electrode_rng.integers(0, means.shape[0], n)
        marks = means[unit] + electrode_rng.normal(0, 15.0, (n, n_features))
        return times, marks.astype(np.float32)

    enc_times, enc_marks, dec_times, dec_marks = [], [], [], []
    for _ in range(n_electrodes):
        means = rng.uniform(40, 200, (5, n_features))
        centers = rng.uniform(0, extent, (5, n_dims))
        t, m = spikes(n_enc, 0.0, enc_seconds, rng, means, centers)
        enc_times.append(t)
        enc_marks.append(m)
        n_dec = rng.poisson(dec_rate_hz * dec_seconds)
        t, m = spikes(n_dec, enc_seconds, enc_seconds + dec_seconds, rng, means, centers)
        dec_times.append(t)
        dec_marks.append(m)
    n_dec_pos = int(dec_seconds * sampling_frequency) + 2
    dec_position_time = enc_seconds + np.arange(n_dec_pos) / sampling_frequency
    dec_position = random_walk(n_dec_pos, n_dims, extent, rng, step=extent / 40)
    time_edges = enc_seconds + np.arange(int(dec_seconds * sampling_frequency) + 1) / (
        sampling_frequency
    )
    return dict(
        position_time=position_time,
        position=position,
        environment=environment,
        enc_times=enc_times,
        enc_marks=enc_marks,
        dec_times=dec_times,
        dec_marks=dec_marks,
        dec_position_time=dec_position_time,
        dec_position=dec_position,
        time_edges=time_edges,
    )


def row_chunks(n_rows, chunk_rows):
    return [slice(a, min(a + chunk_rows, n_rows)) for a in range(0, n_rows, chunk_rows)]


def interleave(funcs, n_repeats, label=""):
    """Run each of ``funcs`` (name -> callable) alternately; return times by name."""
    times = {name: [] for name in funcs}
    for _ in range(n_repeats):
        for name, func in funcs.items():
            t0 = time.perf_counter()
            func()
            times[name].append(time.perf_counter() - t0)
    for name, values in times.items():
        print(
            f"{label} {name}: median {statistics.median(values):.4f} s "
            f"range [{min(values):.4f}, {max(values):.4f}] n={len(values)}",
            flush=True,
        )
    return times


def compare(a, b, label):
    a, b = np.asarray(a), np.asarray(b)
    same_nan = np.array_equal(np.isnan(a), np.isnan(b))
    finite = np.isfinite(a) & np.isfinite(b)
    abs_diff = np.max(np.abs(a[finite] - b[finite])) if finite.any() else 0.0
    rel = np.max(
        np.abs(a[finite] - b[finite]) / np.maximum(np.abs(a[finite]), 1e-30)
    ) if finite.any() else 0.0
    same_inf = np.array_equal(np.isinf(a) & (a > 0), np.isinf(b) & (b > 0)) and np.array_equal(
        np.isinf(a) & (a < 0), np.isinf(b) & (b < 0)
    )
    bit = np.array_equal(a.view(np.uint8), b.view(np.uint8)) if a.dtype == b.dtype and a.shape == b.shape else False
    print(
        f"{label}: shape {a.shape} bit-identical={bit} max_abs={abs_diff:.3g} "
        f"max_rel={rel:.3g} nan_match={same_nan} inf_match={same_inf}",
        flush=True,
    )
    return bit
