# Speed 3c: the sorted-spikes KDE Local likelihood compiles once, and quickly

## Goal

The Local-state likelihood of `sorted_spikes_kde` should compile a small, bounded number
of times per decode, whatever the number of units and their spike counts, and each
compile should be short. On real data, its compiles are now the largest part of a first
sorted decode.

## Evidence (A100, j1620210710 epoch 02_r1, 182 sorted units, 709,321 bins)

Measured with main's sorted code as of ccb6e343 (#270 merged), `block_size=300`, three
processes:
- first decode 67.1–69.1 s; repeat decode 26.1–26.2 s; peak device 5.34 GiB;
- in the first decode, `_local_kde_log_likelihood` compiled **2 times, 27.05 s in total**,
  out of 36.6 s of XLA compiling and 59 compiles. Next were `_filter_impl` (2.8 s) and
  `_smoother_impl` (2.2 s), each compiled once, and `_poisson_nonlocal_log_likelihood`,
  compiled twice (1.9 s).

Profiling harness: `.claude/docs/plans/module-review-fixes/scratch/speed-wave/first_call_profile.py`.
It needs real data on breeze, but its compile-counting method (JAX monitoring events plus
the compile log) works on simulated data on CPU too.

Code, `src/non_local_detector/likelihoods/sorted_spikes_kde.py` on main:
- `_kde_leaf_groups` (~l. 118) groups neurons by (`padded_sample_count`, `block_size`).
  Each group's samples are stacked and padded to the group's size.
- `_local_kde_log_likelihood` (~l. 186): jit with static `block_sizes`. It builds one
  `lax.map` per group, and every group has its own `traced_block_kde` and, when there are
  tail rows, its own `log_space_kde_log_density`. With many sample-count groups the graph
  is large; that is the likely cause of a 13.5 s compile. The likely cause of the second
  compile is a static or shape key that changes between row chunks: `tail_rows` None or
  not, the padded tail size from `padded_index`, or a ragged last chunk. Confirm both
  causes before changing code.
- Called per row chunk from `predict_sorted_spikes_kde_log_likelihood` (~l. 684-708).

The model to follow is #270, in `src/non_local_detector/likelihoods/common/kernel_density.py`:
`kde_log_densities` / `prepared_kde_log_densities` evaluate many models in one tiled pass
over 256-sample tiles, with fixed-order per-model sums (`deterministic_row_sum`), the
log-space repair at each model's own flagged points, and memory bounded by
`_KDE_BLOCK_KERNEL_BYTES`. It already serves `sorted_spikes_kde`'s place fields at fit.
#276 (`clusterless_kde`, not yet merged) applied the same design to the clusterless decode.
Read its CHANGELOG entry and its review history at
`.claude/docs/plans/module-review-fixes/handoff/speed-3b-review.md` for what reviewers
caught there.

Reuse #270's helpers rather than writing parallel ones. If the Local likelihood can be
written as "evaluate every unit's marginal density at the rows' positions with
`prepared_kde_log_densities` (or the same tiled pass), then add the Poisson terms in neuron
order", prefer that, and delete what it replaces.

## Done when

1. **Compile test.** It fails on main and passes on the branch. With simulated units of
   varied spike counts, the Local likelihood kernel's compile count does not grow with
   the number of units (e.g. 8 vs 40 units give the same small count). It also stays
   bounded across several decode chunks, including chunks with and without occupancy-tail
   rows and a ragged last chunk. Count compiles, don't time them.
2. **Compile time.** Report the Local kernel's compile time on CPU for a many-unit case,
   main vs branch, with the case sized so main's compile is several seconds.
3. **Results.** They match main within float rounding. Report max absolute and relative
   differences of the Local log likelihood and of decoded state probabilities on CPU,
   in 1-D and 2-D, with and without occupancy-tail rows. NaN patterns (missing position,
   NaN occupancy) must be identical. Golden regression passes unchanged.
4. **Steady state.** Repeat-call decode time on CPU is not noticeably worse, measured as
   alternating runs (median of 5), on a many-unit case and on a few-units-with-many-spikes
   case. Padding waste is bounded in compute, not just in rows, and stated in the worst
   case and on your simulated case.
5. **Memory.** Peak workspace stays within the existing budget. Measure it with
   `memory_analysis().temp_size_in_bytes` against main on a many-unit case and a large
   place-grid case. Add a workspace test that fails on a 4x-looser sizing.
6. **CHANGELOG.** An entry under `[Unreleased]` in the file's style (`### heading`, then
   bullets starting `**Changed:**`), with compile counts and times before and after and
   the padding bounds.

## Fixed constraints (and why)

- Public signatures and the results schema don't change.
- Never modify `tests/golden_data/` or `tests/compat_data/`, and never loosen tolerances.
  If a golden test fails, stop and report.
- Units must never mix: each unit's spike counts are scored only against its own place
  field and mean rate. Test it with a recording built so that mixing would show.
- Sizing must depend only on the current chunk and the fitted model, never on which
  chunks were decoded before (reproducibility: #276's review rejected two rules that
  carried sizes across chunks).
- Every buffer the pass holds counts toward the memory budget, including the per-group
  and per-tile ones, on large place grids too.
- Code that only the replaced path used is deleted in the same change, and there is one
  implementation of each reduction, not two.
- Machine limits: run one pytest or JAX process at a time, with small simulated sizes and
  targeted tests only. Never run the ~20-minute full suite. The machine is shared and
  often loaded.
- Use `uv run`. In a fresh worktree, run `uv sync`, then check that
  `non_local_detector.__file__` points into the worktree.

## Validation to run

- The new compile, isolation and workspace tests.
- Existing sorted-spikes KDE tests (targeted selection), `tests/likelihoods/test_kde_density_compiles.py`,
  `tests/test_golden_regression.py`.
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/`,
  `uv run --no-sync mypy`.

The orchestrator will measure first-call and steady-state times on GPU with real data
afterwards.

## Branch and commits

Branch `perf/sorted-local-kde-compiles` off `origin/main`. Fetch first; main is ccb6e343 or
later. #276 is not merged; don't build on it. Local commits are approved; do not push.
Commit the test first, then the fix, then the docs.

## Report

Write the full report as `speed-3c-sorted-local-kde-compiles-report.md` in your worktree
root, untracked, and give its absolute path. Include:
- the confirmed causes, both of the compile count and of the compile time;
- the design;
- compile counts and times before and after;
- numerical differences;
- CPU steady-state times;
- workspace numbers;
- padding bounds;
- the commands you ran and their results;
- anything you could not verify.

Return only: status, worktree path and branch, commits, a one-line test summary, the
report path, and concerns.
