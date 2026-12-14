# Speed 3a: KDE density kernels compile a few times, not once per unit or electrode

## Goal

The KDE density kernels in `src/non_local_detector/likelihoods/common/kernel_density.py`
should compile a small, bounded number of times per fit or decode, independent of how
many neurons or electrodes there are and of their spike counts. Today they compile once
per distinct shape, and on real data compilation is most of the time a user waits on a
first fit or decode.

## Evidence (main 1b0fdcb3, measured by the orchestrator on an A100, j1620210710 epoch 02_r1, 709,321 bins)

A fresh process with JAX compile logging, first call vs a repeat call in the same process:

| | first call | of which compiling | repeat call |
|---|---|---|---|
| sorted KDE fit (182 units, block_size 300) | 59.8 s | 50.6 s, 76 XLA compiles | 7.9 s |
| clusterless KDE fit (22 tetrodes) | 21.4 s | 16.8 s, 33 compiles | 4.3 s |
| clusterless KDE predict | 132.1 s | 106.1 s, 167 compiles | 23.7 s |

The kernels this task owns:

- `_compiled_batched_scaled_kde_log_density` (`kernel_density.py`, called from
  `kde_log_densities`, ~l. 985): 45 compiles, 40.1 s in the sorted fit; 16 compiles,
  12.5 s in the clusterless fit.
- `_compiled_scaled_kde_log_density` (called from `kde_log_density`, ~l. 871): 33
  compiles, 27.0 s in the clusterless predict (the Local path's per-electrode
  occupancy / ground-process densities; review finding clusterless-kde-diffusion.E2 and
  E4 in `.claude/docs/reviews/2026-11-19-module-review/clusterless-kde-diffusion.md`).
  Also see likelihoods-common.E2 in `likelihoods-common.md` (zero-padded rows flagged
  for log-space repair, with a recompile per flagged count) and check whether
  `_repair_in_log_space` / `padded_index` still compiles per count.

The code already pads sample counts to four sizes per octave (`padded_sample_count`)
and groups models by `(padded count, block_size, std, dtypes)`. A likely cause of the
45 compiles is that each group's stack has a different number of models
(`samples` shape `(len(members), n_padded, n_dims)`) and a different static
`batch_size`; also `points` shapes per call. Confirm the cause before changing code.

Out of scope here (later parts): `_add_electrode_log_mark_intensities` and
`_add_electrode_local_terms` in `clusterless_kde.py` (17 compiles each), and the sorted
`_local_kde_log_likelihood` (2 compiles, 13 s each). Don't change them, except where a
shared helper they call is the thing being fixed.

## Done when

1. A test fails on main and passes on the branch: with simulated data whose units or
   electrodes have many different spike counts, the number of compiles of the KDE
   density kernels does not grow with the number of units/electrodes (e.g. 8 vs 40
   units with varied counts give the same, small count). Count compiles with JAX's
   monitoring events or `jax_log_compiles` (see existing compile-count tests in
   `tests/`, e.g. grep for `log_compiles` or `_cache_size`), not by timing.
2. Results match main within float rounding: report the max absolute and relative
   difference of fitted place fields / log likelihoods and of decoded state
   probabilities on CPU for sorted KDE and clusterless KDE simulated decodes.
   Bitwise equality is welcome but not required; ~1 float32 ulp-level changes are
   acceptable (maintainer accepts float-rounding differences when they buy a real
   improvement). Golden regression tests must pass with their existing tolerances.
3. Steady-state (second-call) fit and decode time on CPU does not get noticeably
   worse (padding adds wasted rows/models; keep the waste bounded, state the worst
   case, e.g. "at most 2x rows per padded stack", and report CPU steady-state times
   on main vs branch for one simulated case).
4. CHANGELOG entry under `[Unreleased]`, in the file's style (a `### heading` and
   bullets starting `**Changed:**`), with the compile counts before and after on your
   simulated case.

## Fixed constraints (and why)

- No changes to public signatures or results schema.
- Never modify `tests/golden_data/` or `tests/compat_data/`; never loosen tolerances. If
  a golden test fails, stop and report the numbers.
- Peak memory must not grow materially: padded stacks multiply kernel work. The block
  budget `_KDE_BLOCK_KERNEL_BYTES` and `_batched_kde_rows` exist to bound memory; keep
  that bound.
- Machine limits: one pytest/JAX process at a time, small simulated sizes, targeted
  tests only (never the ~20-minute full suite). `uv run`; in a fresh worktree run
  `uv sync` and check `non_local_detector.__file__` points into the worktree.

## Suggested approach (not binding)

Pad the model dimension of each stack to a few fixed sizes (e.g. a multiple of the
batch size, or the same four-per-octave rule), with zero-weight padding models whose
rows are dropped; make `batch_size` depend only on the padded shape; and check whether
`points` passed per call can be padded to bucketed lengths too. For the single-model
path used per electrode at predict time, check whether those calls can go through the
batched path (several electrodes at once) or share bucketed point counts.

## Validation to run

- New compile-count test; existing tests touching `kernel_density.py`,
  `sorted_spikes_kde.py`, `clusterless_kde.py` (targeted selections),
  `tests/test_golden_regression.py`.
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/`,
  `uv run --no-sync mypy`.

The orchestrator will measure first-call and steady-state times on GPU with real data
afterwards.

## Branch and commits

Branch `perf/kde-density-compile-buckets` off `origin/main` (fetch first). Local commits
approved; do not push. Test first, then fix, then docs.

## Report

Write the full report to your scratchpad or worktree as
`speed-3a-kde-density-compiles-report.md` and give its absolute path (the orchestrator
copies it). Include: the confirmed cause, what changed, compile counts before/after,
the numerical differences, CPU steady-state times, commands and results, and anything
not verified. Return only: status, worktree path and branch, commits, a one-line test
summary, the report path, and concerns.
