Replies to the review summaries (the inline comments are answered in their threads). The fixes are in 405417fe, 2db3cbf7, b1b5ea79, fe730e8e and b9844e6d.

1. **1-D key dtype (`+inf`):** fixed, see the P1 thread.
2. **`prepared_kde_log_densities` cache key:** the memo name now includes the models' block sizes, matching `prepared_kde_log_density`. A new test, which fails on edf0198c, mutates `block_size` in place and checks that the result is recomputed.
3. **`std` group key:** the key now includes `std`'s dtype as well as its bytes. A test covers your float32 1.0 / int32 1065353216 collision, which on edf0198c gave the first model's bandwidth to both.
4. **Workspace test and CHANGELOG:**
   - The test now uses the production repair shape; see the P3 thread.
   - In the CHANGELOG:
     - the points padding now describes the 16-point repair blocks, since the power-of-two gather is gone;
     - a model with 0 samples is now described as evaluating 256 zero-weight rows;
     - the padding bounds of both passes are stated: up to 25% for the scaled pass's tiles, 2x for the repair's pairs, and fewer pairs than one step per chunk, plus one step;
     - the repair's index memory is stated.
   - Also, the repair's per-pair index arrays (int64, up to about 2 GiB in an extreme 2-D case) are replaced by two int32 values per block, about 2 MiB for 262,144 blocks.
   - A new check raises a clear error rather than letting int32 item indices wrap above 2^31 pairs.
5. **Non-blocking notes, left as they are:**
   - **Many tiny models:** with `widest_tiles == 1`, the scaled pass still runs one model per step, because that keeps its workspace within a single-model pass. Worth profiling if a large, low-rate recording shows it.
   - **The 32 MiB cache budget** in `prepared_kde_log_densities` also stays. A recording whose combined encoding samples exceed it just isn't cached across repeated `compute_local_log_likelihood` calls on the same `SpikeTimeOrder`.
6. **Separate, on main, not changed here:** `_sorted_sample_keys` (used by `kde_log_density`) maps zero-weight samples to `inf` and casts the keys to the samples' dtype. With integer samples, that cast is undefined and NumPy warns `invalid value encountered in cast`.
   - With int16, int32 and int64 samples and one zero-weight sample, densities matched the float path to every printed digit.
   - An extra key can only raise the scale, so the log-space repair catches it. The cost is a spurious warning and possibly extra repairs, not wrong densities, as far as I found.

The PR description's real-data section is updated to fe730e8e on j1620210710 02_r1 (A100):

| first call | main | this PR |
|---|---|---|
| sorted fit | 60–61 s | 10.7–12.8 s |
| clusterless fit | 22.6–24 s | 7.5–8.7 s |
| clusterless decode | 149.5–150.6 s | 114.5–118 s |

Steady state and peak memory are unchanged, and results are within GPU run-to-run noise.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
