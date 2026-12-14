# likelihoods-sorted.E8
#
# Claim (a hypothesis in the review): fit_poisson_regressions evaluates loss,
# gradient and Hessian for every cell after each Newton step, although only the
# cells still active take another step, so the Hessian work is n_cells times
# the slowest cell's step count instead of the sum of the cells' step counts.
#
# This script measures no time. It counts, on a small simulated 1-D fit, how
# many cells are active at each Newton pass (the batch size of the host solve)
# against how many cells each compiled Hessian evaluation covers (always all).
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E8.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import warnings

import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import sorted_spikes_glm

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
warnings.simplefilter("ignore")


def count(label, time, position, spike_times, env):
    hessian_calls = []
    value_calls = []
    solve_batches = []
    original_sums = sorted_spikes_glm._poisson_regression_sums
    original_solve = np.linalg.solve

    def spy_sums(design, counts, exposure, coefficients, rate_floor, **kwargs):
        (hessian_calls if kwargs["derivatives"] else value_calls).append(
            coefficients.shape[0]
        )
        return original_sums(design, counts, exposure, coefficients, rate_floor, **kwargs)

    def spy_solve(a, b, *args, **kwargs):
        if np.ndim(a) == 3:
            solve_batches.append(np.shape(a)[0])
        return original_solve(a, b, *args, **kwargs)

    sorted_spikes_glm._poisson_regression_sums = spy_sums
    np.linalg.solve = spy_solve
    try:
        model = sorted_spikes_glm.fit_sorted_spikes_glm_encoding_model(
            time, position, spike_times, env, disable_progress_bar=True
        )
    finally:
        sorted_spikes_glm._poisson_regression_sums = original_sums
        np.linalg.solve = original_solve

    n_cells = len(spike_times)
    evaluated = sum(hessian_calls)
    # The first evaluation serves every cell; each later one is needed only by
    # the cells that take the next step (the next solve's batch).
    needed = n_cells + sum(solve_batches[1:])
    print(
        f"{label}: {n_cells} cells, {np.asarray(model['coefficients']).shape[1]} "
        f"coefficients; Hessian evaluations {len(hessian_calls)}, each over "
        f"{set(hessian_calls)} cells; active cells per Newton pass {solve_batches}"
    )
    print(
        f"  cell-Hessians evaluated {evaluated}, needed by a later step {needed} "
        f"({1 - needed / evaluated:.0%} for cells already stopped); "
        f"value-only line-search evaluations {len(value_calls)} (all cells each)"
    )


rng = np.random.default_rng(0)
dt = 0.002
time = np.arange(20_000) * dt
position = 100 + 100 * np.sin(2 * np.pi * time / 8.0)
n_cells = 30
centers = rng.uniform(0, 200, n_cells)
peaks = np.exp(rng.uniform(np.log(0.3), np.log(40.0), n_cells))  # 0.3 to 40 Hz
spike_times = [
    time[rng.random(time.size) < peak * np.exp(-((position - c) ** 2) / 200.0) * dt]
    for c, peak in zip(centers, peaks, strict=True)
]
print("spikes per cell:", sorted(len(s) for s in spike_times))
env = Environment(place_bin_size=2.0)
env.fit_place_grid(position[:, None])
count("1-D track, 200 cm", time, position[:, None], spike_times, env)

# 2-D open field, 60 x 60 cm, a random walk; cells with 2-D Gaussian fields.
steps = rng.normal(0, 0.6, (time.size, 2))
position_2d = np.empty_like(steps)
current = np.array([30.0, 30.0])
for index, step in enumerate(steps):
    current = np.clip(current + step, 0.0, 60.0)
    position_2d[index] = current
centers_2d = rng.uniform(5, 55, (n_cells, 2))
spike_times_2d = [
    time[
        rng.random(time.size)
        < peak * np.exp(-np.sum((position_2d - c) ** 2, axis=1) / 128.0) * dt
    ]
    for c, peak in zip(centers_2d, peaks, strict=True)
]
print("spikes per cell (2-D):", sorted(len(s) for s in spike_times_2d))
env_2d = Environment(place_bin_size=3.0)
env_2d.fit_place_grid(position_2d)
count("2-D open field, 60 x 60 cm", time, position_2d, spike_times_2d, env_2d)

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# spikes per cell: [1, 1, 2, 2, 2, 3, 3, 4, 6, 6, 8, 9, 9, 10, 12, 14, 14, 14, 15, 21, 22, 25, 60, 78, 82, 91, 96, 98, 101, 114]
# 1-D track, 200 cm: 30 cells, 29 coefficients; Hessian evaluations 10, each over {30} cells; active cells per Newton pass [30, 30, 30, 30, 23, 11, 7, 3, 1]
#   cell-Hessians evaluated 300, needed by a later step 165 (45% for cells already stopped); value-only line-search evaluations 83 (all cells each)
# spikes per cell (2-D): [0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5, 6, 7, 9, 9, 14, 17, 23, 26, 27, 31, 32, 35, 162, 216]
# 2-D open field, 60 x 60 cm: 30 cells, 92 coefficients; Hessian evaluations 10, each over {30} cells; active cells per Newton pass [27, 27, 27, 26, 16, 6, 2, 1, 1]
#   cell-Hessians evaluated 300, needed by a later step 136 (55% for cells already stopped); value-only line-search evaluations 36 (all cells each)
