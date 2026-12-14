# C: One KDE log-density implementation

Branch: `refactor/kde-one-density-path`

## Goal
`likelihoods/common/kernel_density.py` has two true-log-density implementations:

- **Single-model path:** `kde_log_density`, then `true_kde_log_density`, then `_compiled_scaled_kde_log_density`, then `_repair_in_log_space` (with `_compiled_log_space_kde_log_density`, `_sorted_sample_keys` and `_nearest_sample_log_kernel`).
- **Tiled multi-model path:** `kde_log_density_rows` / `kde_log_densities`, then `_group_log_densities` and `_tiled_kde_log_densities`, with its own scaled pass, keys and log-space repair.

Route the single-model path through the tiled one, and delete the code that leaves unused. The earlier estimate was about 250 lines removed.

## Measured facts
- On 2026-11-29 the occupancy KDE (140k samples, 233k points, 1-D, float32) took 3.7 s on the tiled path against 4.1 s on the single path, on CPU.
- Values differed by up to 5.8e-5 absolute in log density. That size of difference is accepted for this item, provided golden and compatibility tests pass unchanged.

## Fixed constraints
- **Traced callers.** Some callers run inside `jit`, for example `log_space_kde_log_density` ("traced callers use it directly"). Check every caller of every function you remove or change, including the clusterless KDE, sorted KDE, GMM, model checking and `KDEModel.predict_log`.
  - Callers that need a traced function keep one.
  - Callers outside jit go through the tiled path.
- **Custom subclasses.** `kde_log_density` keeps custom KDE subclasses on their own `predict_log`; keep that behaviour.
- **Compiles.** The number of compiled programs per fit or decode must not grow. Check with `jax_log_compiles` or the kernels' `_cache_size()` on a chunked sorted and a chunked clusterless decode.
- **Memory.** Peak workspace must not grow. Check `memory_analysis().temp_size_in_bytes`, or the existing workspace tests, at the occupancy and Local shapes.

## Validation
- Compare old and new outputs, against a detached main worktree, on:
  - sorted KDE detector predict, 1-D and 2-D, with occupancy-tail rows;
  - clusterless KDE detector predict, 1-D and 2-D;
  - a direct `kde_log_density` with integer samples, zero weights, empty models, and points far from the samples.

  Report max abs and max rel per output, and the state probabilities.
- Run the KDE test files under `tests/likelihoods/` (`test_kde_*`, `test_sorted_spikes_kde.py`, `test_clusterless_kde*.py`, `test_sorted_kde_local_compiles.py`), golden regression and stored-artifact compatibility.
- Time the occupancy-at-rows evaluation before and after: at least 3 alternating processes, median.
