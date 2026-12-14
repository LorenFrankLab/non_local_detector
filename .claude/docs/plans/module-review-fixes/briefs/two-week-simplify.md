# Cleanup of the last two weeks of main (exact refactors only)

## Goal

Apply the small cleanups a four-angle review (reuse, simplification, efficiency, altitude) found in
`git diff 23369aa3 origin/main -- src/`. Every item must leave behaviour and numbers unchanged:
same results bit for bit, same exceptions and warning categories (message wording may merge where
two messages state the same rule; keep both messages' information). If an item turns out not to be
exactly equivalent, or needs more than its stated scope, **skip it and report why**. Don't force it.

## Items

Line numbers are approximate (origin/main f8900c55 or later).

1. **Power-of-two helpers.**
   - `likelihoods/common/padding.py:42` `padded_repair_count` is the same function as
     `likelihoods/common/reductions.py:212` `_bucketed_size`. Keep one; update callers.
   - Move `clusterless_kde.py:~1528` `_power_of_two_below` into `padding.py`. Use it where
     `clusterless_diffusion.py:~277` and `~749` inline `1 << (raw.bit_length() - 1)`, but only
     where the input range makes that exactly equal (check `raw >= 1`).
2. **One ignored-argument warner.** `analysis/distance2D.py:~60` `_warn_precomputed_distance`
   and `models/base.py:~351` `_warn_estimate_initial_conditions` are the same shape. Replace both
   with one helper in `_warnings.py`, next to `user_stacklevel`. Keep the category
   (`CompatibilityWarning`), the stacklevel behaviour and each message's content.
3. **One intercept rule.** `discrete_state_transitions.py:~578-590`, inside
   `_check_smoothness_design`, and `_require_transition_intercept` (~1059) both check
   `design_info.column_names[0] != "Intercept"`. Have the smoothness check call the new helper.
   Keep the exception type. Check which tests match the message text.
4. **One multi-bin Local predicate.** `model_format/_detector.py:~542-565`
   (`_refuse_stored_blocks_into_multi_bin_local`) and
   `continuous_state_transitions.py:~1394-1445` (`_multi_bin_local_transition`) each spell out
   "block into a multi-bin Local state" (`to.is_local and not from.is_no_spike` with
   `local_position_std is not None`, plus near-copy hint text). `models/_state_space.py:~412`
   spells `obs.is_local and local_position_std is not None`. Write one predicate, plus the shared
   hint text if natural, and use it everywhere. Keep both refusals; only their test is shared.
5. **Trivial indirections.**
   - `sorted_spikes_kde.py:~138-148` `_RATE_FLOOR_HZ = RATE_EPS_HZ`: use `RATE_EPS_HZ`.
   - `sorted_spikes_mrf.py:~324` `clip_eta`: nested and called once (~467). Inline it.
6. **`_encoding_tiles` builds tiles twice.** `clusterless_kde.py:~1450-1500` calls
   `_sample_tiles` once for positions and once for marks with the same weights, and discards the
   second call's weights and electrode outputs. Make one pass, for example over
   `np.concatenate([positions, marks], axis=1)`, then slice the columns. The output must be
   identical arrays.
7. **One sorted-keys helper.** `common/kernel_density.py:~1376` `_sorted_model_keys` repeats
   `~1291` `_sorted_sample_keys` (`where(w > 0, s[:, 0], inf)`, then sort). Keep one
   implementation.
8. **One device-memory probe.** `models/_em.py:~137` `_device_memory_limit` reads
   `jax.local_devices()[0].memory_stats()`. `checkpointed_inference.py:~248` reads the default
   device (`_default_device()`). Make `_em` use the same device (call `_default_device()`, or hoist
   one `_device_bytes_limit()` into `checkpointed_inference`). Keep the CPU and no-stats behaviour.
9. **Device budget default inside the driver.** `models/_checkpointed.py:~55`
   `_device_cache_bytes`, and `_DRIVER_DTYPE` if it exists only for that, compute
   `default_device_cache_bytes(...)` at both call sites (~319, ~506) before calling
   `checkpointed_forward_backward`. Give `checkpointed_forward_backward` `device_cache_bytes=None`
   meaning "that default", computed from what it already knows (chunk rows, n_bins, dtype), and
   delete the wrapper. Today the public default is 0. Check every caller, including tests that
   pass 0 or a value, and keep their behaviour: an explicit value stays explicit, and
   `replay_cache_bytes=0` still keeps nothing. If the semantics of the old default 0 can't be kept
   for direct callers without a new sentinel dance, skip this item.
10. **`_sorted_neighbors` per distinct start bin.** `analysis/distance2D.py:~282` loops in Python
    over every distinct (start, target) pair. Compute the per-start-node work once per distinct
    start (`np.unique(..., return_inverse=True)`) and gather. The output must be identical.
11. **`get_track_interior` histogram.** `environment.py:~2455` calls `np.histogramdd` only to get
    the edges, then bins again. When `bins` is already a sequence of edge arrays, use them directly;
    otherwise get the edges without counting (`np.histogram_bin_edges` per dimension, as
    `histogramdd` would compute them). The edges must be identical: test int and edge-array bins,
    1-D and 2-D.
12. **`_paired_distances` reuses the lazy table's gather.** `analysis/distance2D.py:~178` repeats
    the batching loop of `graph_distances.py:~199` `LazyGraphDistances._entries` (and
    `cross_distances`). Use `_entries` (passing `max_bytes` so its output budget doesn't refuse)
    or add a small paired-gather method on `LazyGraphDistances`. The output must be identical.

## Out of scope

Don't touch `transition_operators.py`; an open PR changes it. The bigger findings go to their own
PRs and are not part of this work.

## Constraints

- Never modify `tests/golden_data/` or `tests/compat_data/`, and never loosen a tolerance.
- **Remove code a refactor orphans**, in the same commit. Keep no code only because a test reads
  it; change the test.
- **Machine.** Run one pytest process at a time, targeted tests only (the files covering each
  item), never the full suite. The machine is shared and has crashed under parallel JAX jobs.
  Once at the end, also run `tests/test_golden_regression.py` and
  `tests/models/test_stored_artifact_compatibility.py`.
- **Checks.** `uv run --no-sync ruff check src/ tests/`,
  `uv run --no-sync ruff format --check src/ tests/` and `uv run --no-sync mypy` must pass.
- **Environment.** Use `uv run`. In the fresh worktree, run `uv sync` first, then check that
  `non_local_detector.__file__` points into the worktree.
- **Exactness evidence.** Where an item touches numerics or array outputs (6, 7, 10, 11, 12, and
  1 where diffusion changes), show equality on small inputs, before against after
  (`np.array_equal`), in the report.

## Branch and commits

Create a worktree off `origin/main` (fetch first) on branch `refactor/two-week-simplify`.
- Commit each item on its own, conventional style (`refactor:` / `perf:`), ending with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Local commits are approved. Do not push.
- Read your own `git diff` before each commit.

## Report

Write the full report to `two-week-simplify-report.md` in the worktree root, untracked. Include:
- for each item: done or skipped (and why), the commit, and the exactness evidence;
- the tests you ran and their results.

Return only: status, worktree path and branch, commits, a one-line test summary, the report path,
and concerns.
