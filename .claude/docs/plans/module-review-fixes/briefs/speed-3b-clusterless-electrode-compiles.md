# Speed 3b: clusterless KDE decode kernels compile a few times, not once per electrode

## Goal

The clusterless KDE decode's per-electrode kernels should compile a small, bounded
number of times per decode, whatever the number of electrodes and their spike and
encoding-sample counts. On real data, compiling them is most of what a user waits for
on a first clusterless decode.

## Evidence (A100, j1620210710 epoch 02_r1, 709,321 bins, 22 tetrodes)

Measured on main eb8583ec with part a's branch (now merged, #270):

- First clusterless decode: 114.5–118 s, with 130 XLA compiles and about 90 s of
  compiling.
- The same decode repeated in the same process: about 24 s.

From the profile (main 1b0fdcb3, before part a):
- `_add_electrode_log_mark_intensities` (non-local path) compiled 17 times, 36.3 s.
- `_add_electrode_local_terms` (Local path) compiled 17 times, 22.1 s.

Profiling harness: `.claude/docs/plans/module-review-fixes/scratch/speed-wave/first_call_profile.py`.
It needs real data on breeze, but its compile-counting method (JAX monitoring events plus
the compile log) works on simulated data on CPU too.

Code, `src/non_local_detector/likelihoods/clusterless_kde.py` on main ccb6e343:
- `_add_electrode_log_mark_intensities` (~l. 1159): jit with static
  `block_size`, `pos_tile_size`, `indices_are_sorted`. Called once per electrode from
  `add_electrode` (~l. 2001).
- `_add_electrode_local_terms` (~l. 1278): jit with static `block_size`,
  `indices_are_sorted`. Called once per electrode (~l. 2349).
- Both already pad an electrode's spikes (`padded_spike_count`, `_pad_with_last_row`,
  `pad_rows`) and encoding samples (`padded_samples`). But each electrode's padded
  sizes, its `block_size=min(block_size, n_padded)`, and `indices_are_sorted` still
  vary across electrodes. That is the likely cause. Confirm it before changing code.
- Other paths in the same function (`use_streaming`, `enc_tile_size`) may share the
  problem. Measure which path is the default, cover that one, and report on the others.

The model to follow is part a, merged in #270, in
`src/non_local_detector/likelihoods/common/kernel_density.py`:
- every model's samples are cut into fixed 256-sample tiles;
- one compiled pass covers all models, with fixed-order per-model sums
  (`deterministic_row_sum`);
- memory is bounded by `_KDE_BLOCK_KERNEL_BYTES`;
- padding waste is bounded and stated in the CHANGELOG.

Read its CHANGELOG entry and `tests/likelihoods/test_kde_density_compiles.py`. Reuse its
helpers where they fit rather than writing parallel ones.

## Done when

1. **Compile test.** It fails on main and passes on the branch. With simulated
   electrodes of varied spike counts, encoding-sample counts and, where supported,
   feature counts, these kernels' compile count does not grow with the number of
   electrodes (e.g. 8 vs 40 electrodes give the same small count). It also stays
   bounded across several decode chunks. Count compiles, don't time them.
2. **Results.** They match main within float rounding. Report the max absolute and
   relative differences of the log likelihoods and the decoded state probabilities on
   CPU, for decodes with the Local state and without it, and in 1-D and 2-D. Golden
   regression passes unchanged.
3. **Steady state.** The repeat-call decode time on CPU is not noticeably worse.
   Padding waste is bounded and stated, both in the worst case and on your simulated
   case.
4. **Memory.** Peak workspace stays within the existing memory budget. Measure it with
   `memory_analysis().temp_size_in_bytes` and compare against main on a many-electrode
   case and a few-electrodes-with-many-spikes case. Add a workspace test of the kind
   #270 added, one that fails on a 4x-looser sizing.
5. **CHANGELOG.** An entry under `[Unreleased]` in the file's style: a `### heading`,
   then bullets starting `**Changed:**`. Give the compile counts before and after, and
   the padding bounds.

## Fixed constraints (and why)

- Public signatures and the results schema don't change.
- Never modify `tests/golden_data/` or `tests/compat_data/`, and never loosen
  tolerances. If a golden test fails, stop and report.
- Electrodes must never mix: each electrode's marks are compared only with its own
  encoding marks, and each electrode keeps its own mean rate, bandwidths and background.
  A batched design must make this impossible to get wrong, and the tests must check it.
- Machine limits: run one pytest or JAX process at a time, with small simulated sizes and
  targeted tests only. Never run the ~20-minute full suite. The machine is shared and
  often loaded.
- Use `uv run`. In a fresh worktree, run `uv sync`, then check that
  `non_local_detector.__file__` points into the worktree.

## Validation to run

- The new compile and workspace tests.
- Existing clusterless KDE tests (targeted selection), `tests/likelihoods/test_kde_density_compiles.py`,
  `tests/likelihoods/test_clusterless_kde_padding.py`, `tests/test_golden_regression.py`.
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/`,
  `uv run --no-sync mypy`.

The orchestrator will measure first-call and steady-state times on GPU with real data
afterwards.

## Branch and commits

Branch `perf/clusterless-electrode-compiles` off `origin/main`. Fetch first; main is
ccb6e343 or later. Local commits are approved; do not push. Commit the test first, then
the fix, then the docs.

## Report

Write the full report as `speed-3b-clusterless-electrode-compiles-report.md` in your
worktree root, untracked, and give its absolute path. Include:
- the confirmed cause;
- the design;
- compile counts before and after;
- numerical differences;
- CPU steady-state times;
- workspace numbers;
- padding bounds;
- the commands you ran and their results;
- anything you could not verify.

Return only: status, worktree path and branch, commits, a one-line test summary, the
report path, and concerns.
