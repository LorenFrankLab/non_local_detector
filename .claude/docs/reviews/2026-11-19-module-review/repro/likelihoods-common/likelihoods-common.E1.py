"""likelihoods-common.E1 -- sorted KDE block_size is 100 once any params dict is given.

Claim
-----
The registry gives ``sorted_spikes_kde`` ``default_params={"block_size": 10_000}``
(likelihoods/__init__.py:313), ``fit_sorted_spikes_kde_encoding_model`` itself
defaults to ``block_size=100`` (sorted_spikes_kde.py:338), and
``_resolve_fit_params`` REPLACES the defaults with a user dict
(likelihoods/__init__.py:427). A detector given
``sorted_spikes_algorithm_params={"position_std": ...}`` therefore stores
``block_size=100`` in every fitted ``KDEModel``; it is not an execution setting,
so it cannot be changed without refitting.

This script shows the stored value through the detector's public ``fit`` and
counts (integer arithmetic only, nothing evaluated, nothing timed) how many
sequential KDE steps each block size gives at a realistic size. The size of the
slowdown is NOT measured here.

Run from the repository root:

    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E1.py

Observed (main at 23369aa3, 2026-11-19, macOS arm64 CPU):

    params=None                          -> occupancy block_size 10000, marginal block sizes {10000}
    params={'position_std': 3.5355...}   -> occupancy block_size 100, marginal block sizes {100}
    fit, 10,000 interior bins, 16+ neurons per batch, 4,096 padded spikes per neuron:
      block_size 10000: 16 models x 625 rows per step -> 16 sequential steps per batch
      block_size   100: 16 models x 6 rows per step -> 1667 sequential steps per batch
    fit, occupancy at 10,000 bins against 1e6 position samples:
      block_size 10000: 67 rows per step -> 150 steps (kernel byte budget binds)
      block_size   100: 67 rows per step -> 150 steps (kernel byte budget binds)
    local predict, 300 neurons (13952-row count blocks), 4,096 spikes per neuron:
      block_size 10000: 2 KDE blocks per neuron per count block (unrolled)
      block_size   100: 140 KDE blocks per neuron per count block (lax.map loop)

So the two detectors fit different block sizes from the same data, and the
difference reaches the per-neuron marginal KDEs (fit and Local-state predict);
the occupancy pass against a long position timeline is bounded by the 256 MiB
kernel budget either way.

Expected after a fix (for example the fit defaulting to 10,000 as the clusterless
KDE fit does): both detectors store the same block size; the assertion at the
bottom then passes.

To measure the effect at small size: time ``detector.fit`` and a Local-state
``predict`` for both parameter sets with about 32 neurons, 1,000 position bins
and 20,000 time bins, after one warm-up call each (compile time excluded), on
CPU and on a GPU host.
"""

import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.common.kernel_density import (
    _UNROLLED_KDE_BLOCKS,
    _batched_kde_rows,
    _kde_block_rows,
)
from non_local_detector.likelihoods.common.poisson import _count_block_rows
from non_local_detector.models import SortedSpikesDecoder
from non_local_detector.simulate import clusterless_simulation
from non_local_detector.simulate.clusterless_simulation import make_simulated_run_data

print("non_local_detector.__file__ =", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

sim = make_simulated_run_data(
    n_tetrodes=3, place_field_means=np.arange(0, 90, 15), n_runs=1, seed=0
)

stored = {}
for params in (None, {"position_std": float(np.sqrt(12.5))}):
    detector = SortedSpikesDecoder(
        environments=[Environment(place_bin_size=5.0)],
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params=params,
        sampling_frequency=clusterless_simulation.SAMPLING_FREQUENCY,
    )
    detector.fit(sim.position_time, sim.position, sim.spike_times)
    encoding = next(iter(detector.encoding_model_.values()))
    occupancy_block = encoding["occupancy_model"].block_size
    marginal_blocks = {model.block_size for model in encoding["marginal_models"]}
    stored[repr(params)] = occupancy_block
    print(
        f"params={params!r:38} -> occupancy block_size {occupancy_block}, "
        f"marginal block sizes {marginal_blocks}"
    )

# Step counts at a realistic size, from the package's own block-size helpers.
# Only shapes and dtypes are read, so the arrays are never filled or evaluated.
std = np.ones(1, np.float32)
bins = np.empty((10_000, 1), np.float32)
spikes = np.empty((4_096, 1), np.float32)
spike_weights = np.empty(4_096, np.float32)
print("fit, 10,000 interior bins, 16+ neurons per batch, 4,096 padded spikes per neuron:")
for block_size in (10_000, 100):
    batch, rows = _batched_kde_rows(block_size, 300, bins, spikes, std, spike_weights)
    rows = min(rows, bins.shape[0])
    print(
        f"  block_size {block_size:5d}: {batch} models x {rows} rows per step -> "
        f"{-(-bins.shape[0] // rows)} sequential steps per batch"
    )

positions = np.lib.stride_tricks.as_strided(
    np.zeros(1, np.float32), shape=(1_000_000, 1), strides=(0, 0)
)
position_weights = np.lib.stride_tricks.as_strided(
    np.zeros(1, np.float32), shape=(1_000_000,), strides=(0,)
)
print("fit, occupancy at 10,000 bins against 1e6 position samples:")
for block_size in (10_000, 100):
    rows = _kde_block_rows(block_size, bins, positions, std, position_weights)
    note = "kernel byte budget binds" if rows < block_size else "block_size binds"
    print(
        f"  block_size {block_size:5d}: {rows} rows per step -> "
        f"{-(-bins.shape[0] // rows)} steps ({note})"
    )

count_rows = _count_block_rows(300)
points = np.lib.stride_tricks.as_strided(
    np.zeros(1, np.float32), shape=(count_rows, 1), strides=(0, 0)
)
print(
    f"local predict, 300 neurons ({count_rows}-row count blocks), "
    "4,096 spikes per neuron:"
)
for block_size in (10_000, 100):
    rows = _kde_block_rows(block_size, points, spikes, std, spike_weights)
    n_blocks = -(-count_rows // rows)
    form = "unrolled" if n_blocks <= _UNROLLED_KDE_BLOCKS else "lax.map loop"
    print(
        f"  block_size {block_size:5d}: {n_blocks} KDE blocks per neuron per "
        f"count block ({form})"
    )

# The check a fix has to pass: an unrelated option does not change block_size.
assert len(set(stored.values())) == 1, f"block_size depends on the params dict: {stored}"
