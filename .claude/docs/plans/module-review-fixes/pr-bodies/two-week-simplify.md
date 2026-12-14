These are cleanups found by a review of the last two weeks of `src/` changes on main (23369aa3..f8900c55), covering reuse, simplification, efficiency and altitude. Results are unchanged: each change was checked against the previous function on small inputs (`np.array_equal`, same shapes and dtypes), and the golden regression and stored-artifact tests pass unchanged.

## Changes

- **Shared helpers:**
  - `padded_repair_count` and `_bucketed_size` were the same next-power-of-two function; one is left.
  - `power_of_two_below` moves to `likelihoods/common/padding.py`, and the clusterless KDE and the two inline copies in clusterless diffusion use it.
- **One warning helper:** `warn_ignored_argument` in `_warnings.py` replaces the two copies that warned about `precomputed_distance` and `estimate_initial_conditions`. The messages, `CompatibilityWarning` and the caller attribution are unchanged.
- **One rule, one predicate:**
  - **Intercept:** `_starts_with_intercept` serves both the smoothness check and the covariate-transition check.
  - **Multi-bin Local:** `_is_block_into_multi_bin_local` serves the fit-time refusal, the save-time refusal and the initial conditions. Both refusals keep their own messages.
- **Small removals:** the `_RATE_FLOOR_HZ` alias of `RATE_EPS_HZ`, and the single-use `clip_eta` closure.
- **Device budget:**
  - EM reads the device memory limit from the default device, as the checkpointed driver does, instead of `jax.local_devices()[0]`.
  - `checkpointed_forward_backward(device_cache_bytes=None)` now means `default_device_cache_bytes` for one chunk of rows, so the detectors no longer compute it before calling. Explicit values, including 0, and `replay_cache_bytes=0` behave as before.
  - Development API change: a direct caller that leaves the argument out now gets the device budget on a GPU instead of 0. On CPU it is still 0. The CHANGELOG line is updated.
- **Distance lookups:**
  - `_sorted_neighbors` reads each distinct start bin's neighbours once, instead of once per (start, target) pair, and gathers them back.
  - `_paired_distances` uses a private `LazyGraphDistances._paired_entries`, built on the table's own `_entries`, instead of a third copy of its batching loop.
- **`get_track_interior`:** valid edge arrays are used as the edges directly, instead of a `histogramdd` call made only to get the edges. Bin counts and malformed edges still go through `histogramdd`.

## Not in this PR

Each of these needs a measurement, a numerical check or a design decision, so each would be a PR of its own:

- the two KDE log-density implementations (single-model and tiled);
- the two clusterless non-local paths (batched, and per-electrode for `enc_tile_size` or `use_streaming`);
- host round-trips in the clusterless Local path and the KDE log-space repair;
- the encoding tiles, rebuilt for every decode;
- building, rather than checking, the multi-bin Local rule;
- the GMM's spike placement at mask edges.

One cleanup was dropped because it wasn't exact: merging `_sorted_sample_keys` with `_sorted_model_keys`. Their handling of integer samples differs.

## Tests

- Targeted tests for each change pass.
- `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass.
- ruff, ruff format and mypy are clean.
- Two tests now patch or spy on the new location of code that moved: `default_device_cache_bytes`, and `_rows_for` in place of `cross_distances`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
