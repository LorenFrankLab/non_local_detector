# D: One clusterless KDE non-local driver

Branch: `refactor/clusterless-kde-one-nonlocal-path`

## Goal
The clusterless KDE non-local likelihood (`likelihoods/clusterless_kde.py`) has two drivers:

- **Batched:** the default path, from the 3b compile work. It runs one scan over electrodes with 256-row encoding tiles, `_EncodingTiles`, `_SpikeBlocks` and `_add_log_mark_intensities`.
- **Per-electrode:** used when `enc_tile_size` or `use_streaming` is set. It runs `_estimate_with_enc_chunking`, `estimate_log_joint_mark_intensity`, `log_kde_distance_streaming`, `block_estimate_log_joint_mark_intensity`, and a `collected` side channel.

Make the batched driver serve both. Delete the per-electrode driver and everything only it uses. The earlier estimate was about 600 lines removed.

## Fixed constraints
- `enc_tile_size`, `pos_tile_size` and `use_streaming` are public fit and execution parameters. They are reachable through `clusterless_algorithm_params` and stored in fitted models, including Spyglass parameter rows. Keep accepting them, and keep their purpose of bounding memory. Either:
  - map them onto the batched driver's tiling (encoding-tile grouping and position tiles); or
  - if one no longer has any effect, keep accepting it and make its docstring say so. Don't make it raise. Old stored models must load and predict.
- Peak memory with `use_streaming=True` or a small `enc_tile_size` must stay bounded as before. Measure workspace (`memory_analysis().temp_size_in_bytes`, or the existing tests in `tests/likelihoods/test_clusterless_kde_batched_workspace.py` and `test_clusterless_kde_streaming.py`) on main and on the branch, at a shape where streaming mattered: many encoding samples and many bins. Report the numbers.
- Compiles per decode must not grow (see `test_clusterless_kde_electrode_compiles.py`).

## Validation
- Compare log likelihoods and state probabilities with main for:
  - default settings;
  - `enc_tile_size`;
  - `pos_tile_size`;
  - `use_streaming`;
  - 1-D and 2-D;
  - electrodes with different feature counts;
  - an empty electrode;
  - non-uniform weights.

  Rounding-level differences are accepted.
- Run `tests/likelihoods/test_clusterless_kde*.py`, `test_clusterless_mark_background.py`, `test_clusterless_weights.py`, golden regression and stored-artifact compatibility.
