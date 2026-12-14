**Stacked on #294** (one KDE log-density path). Until #294 merges, this PR's diff shows only its own changes. Merge #294 first.

The clusterless KDE non-local likelihood had two drivers:

- the batched pass, which ran by default;
- a per-electrode reduction (`block_estimate_log_joint_mark_intensity`, then `estimate_log_joint_mark_intensity`, `log_kde_distance_streaming` and helpers), which ran whenever `enc_tile_size` or `use_streaming` was set.

The batched pass now serves every setting, and the per-electrode driver is deleted: `src` +235 / −933 before review fixes.

## Changes

- **`enc_tile_size`** caps the encoding samples one matrix product reads, rounded down to a power of two of 256-sample tiles. For example, 768 reads 512. Block rows are sized before the cap, so a smaller value never holds more.
- **`use_streaming=True`** makes each matrix product form its tiles' position kernels when it reads them, `pos_tile_size` bins at a time. It no longer holds the widest electrode's position factors.
- **`pos_tile_size`** works as it already did.
- **Stored models:** all three settings are accepted, validated and stored as before, so fitted and saved models, including Spyglass parameter rows, decode without a refit.
- **Removed (development):**
  - in `likelihoods.clusterless_kde`: `estimate_log_joint_mark_intensity`, `block_estimate_log_joint_mark_intensity`, `log_kde_distance_streaming` and their private helpers;
  - in `likelihoods.common`: `padded_samples`.

  The removed estimator was differentiable in the decoding marks; nothing in `src` used that.
- **Scripts:** benchmarks that called the removed functions were ported to the batched pass, or had the comparison of the removed path dropped: `qualify_long_encoding.py`, `benchmark_chunk_likelihood_memory.py`, `benchmark_kde_buckets.py`, `benchmark_likelihood_kernels.py`. Profiling scripts that only measured the removed function, or already failed at import, were deleted, and `scripts/README_PROFILING.md` was updated.

## Results

**Numerics.** The default and `pos_tile_size` alone are bitwise unchanged. With `enc_tile_size` or `use_streaming`:

| Output | Max change |
|---|---|
| Log likelihood | 9.2e-5 (2.7e-6 relative) |
| Detector state probabilities | 4.1e-5 |

No bin's most likely state changed. That is the gap that already existed between the two drivers. Every setting now has the default pass's float32 accuracy; on two fixtures, which old setting was closer to float64 depended on the recording.

**Memory** (compile-time workspace, CPU):

| Case | Before | After |
|---|---|---|
| 300k encoding samples × 2,500 bins, streamed | 194 MiB | 119 MiB |
| Same, `enc_tile_size` without streaming | 6.3 GiB | 2.9 GiB |
| 20k samples × 40,000 bins, streamed with `pos_tile_size=1000` | 1,546 MiB | 104 MiB |
| Small 1-D streamed electrode | 32 MiB | 44 MiB |

The small-case increase is fixed and well within the 256 MiB budget.

**Compiles:** a 40-electrode, 12-chunk decode with the opt-in settings compiles 6 marked kernels, against 72.

## Tests

- The per-electrode estimator tests (oracle exactness, deep tails, repair, NaN and zero weights, empty tiles, mark offsets, position tiles, dtypes) now run against the batched pass, parametrized over default, `enc_tile_size`, `pos_tile_size` and streamed.
- Tests of only the deleted driver's internals were removed.
- A streamed workspace test and a streamed compile case were added.
- Passing: 925 tests, including golden regression and stored-artifact compatibility (both unchanged), and the benchmark-script and public-API tests.
- ruff, ruff format and mypy are clean.
- Independently reviewed.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
