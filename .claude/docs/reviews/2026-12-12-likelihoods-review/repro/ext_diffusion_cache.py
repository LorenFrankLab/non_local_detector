"""Does a clusterless diffusion likelihood depend on what the environment's
eigenbasis cache held when the model was fit?

Square 8x8 grid (degenerate Laplacian eigenvalues). Direct fit/predict calls.
"""

from __future__ import annotations

import warnings

import numpy as np

import non_local_detector
from non_local_detector import Environment, time_edges_from_centers
from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS
from non_local_detector.likelihoods.diffusion import cached_eigenbasis
from non_local_detector.likelihoods.mark_reference import fit_mark_references

print("source:", non_local_detector.__file__)
warnings.simplefilter("ignore")
record = _CLUSTERLESS_ALGORITHMS["clusterless_diffusion"]


def make(side: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 4000
    time = np.arange(n) / 100.0
    # A reflected random walk that covers the whole square.
    steps = rng.normal(0.0, 0.25, size=(n, 2))
    position = np.abs(np.cumsum(steps, axis=0) + side / 2.0) % (2 * side)
    position = np.where(position > side, 2 * side - position, position)
    environment = Environment(
        place_bin_size=1.0,
        position_range=((0.0, float(side)), (0.0, float(side))),
    ).fit_place_grid(position, infer_track_interior=False)
    spike_times = np.sort(rng.uniform(time[0], time[-1], 400))
    marks = rng.normal(0.0, 20.0, size=(400, 2))
    return time, position, environment, spike_times, marks


def one_spike_ll(model, environment, time, position, marks, reference):
    edges = time_edges_from_centers(time[:3])
    out = record.predict(
        time[:3],
        position[:3],
        [np.array([time[1]])],
        [marks[:1]],
        **{**model, "environment": environment},
        mark_reference=reference,
        is_local=False,
        time_edges=edges,
    )
    return np.asarray(out, dtype=np.float64)


def scenario(label, side, rank, *, precache_full, position_std=1.5):
    time, position, environment, spike_times, marks = make(side)
    reference = fit_mark_references([marks], 24.0, [np.ones(len(marks))])
    if precache_full:
        cached_eigenbasis(environment, None)
    model = record.fit(
        time,
        position,
        [spike_times],
        [marks],
        environment,
        heat_kernel_rank=rank,
        position_std=position_std,
        disable_progress_bar=True,
    )
    n_bins = int(np.sum(environment.is_track_interior_))
    assert environment.is_track_interior_.all()
    before = one_spike_ll(model, environment, time, position, marks, reference)
    environment.clear_cache()
    after = one_spike_ll(model, environment, time, position, marks, reference)
    diff = np.abs(after - before)
    print(
        f"{label}: side={side} n_bins={n_bins} requested rank={rank} "
        f"resolved_rank={model['resolved_rank']} full basis cached before fit="
        f"{precache_full}: max |ll after cache clear - ll before| = "
        f"{diff.max():.6g} nats (row of the spike: {diff[1].max():.6g})"
    )


for rank in (2, 5, 16):
    scenario("explicit rank, full basis cached first", 8, rank, precache_full=True)
for rank in (2, 5, 16):
    scenario("explicit rank, fresh cache", 8, rank, precache_full=False)
# Ranks that keep whole eigenspaces of the 8x8 square: 1, 3, 4, 6.
for rank in (3, 4, 6):
    scenario("explicit rank on a gap, full cached first", 8, rank, precache_full=True)
scenario("default rank", 8, None, precache_full=False)
scenario("default rank, full cached first", 8, None, precache_full=True)
scenario("default rank, larger grid", 40, None, precache_full=False, position_std=4.0)
scenario(
    "default rank, larger grid, full cached first",
    40,
    None,
    precache_full=True,
    position_std=4.0,
)
