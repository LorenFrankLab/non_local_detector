# Speed 4: structured EM keeps its likelihood rows, and replay rows stay on the device

## Goal

Make each structured-EM E-step after the first cheaper, without changing any result:

- **Likelihood reuse.** When the encoding model is not re-estimated, the likelihood rows
  are the same in every E-step. Evaluate them in the first E-step only and feed later
  E-steps from the kept rows.
- **Replay rows on the device.** Within one E-step, the driver copies every chunk's
  filtered rows to the host in the forward pass and back in the backward pass. Keep them
  on the device when they fit.

## Evidence (main 95479de3, A100, real data)

The data is j1620210710 epoch 02_r1, 709,321 bins, in 2-D at 2 cm. `"auto"` picks
structured EM here: 3,298 interior state bins, 35 chunks of 20,348 rows. The encoding
model was fixed and `max_iter=3`.

| | sorted KDE (182 units, `block_size=300`) | clusterless KDE |
|---|---|---|
| whole EM | 280.9 s | 353.3 s |
| E-steps | 80.4, 51.6, 51.6, 65.7 s | 138.9, 57.7, 57.5, 72.0 s |
| likelihood per E-step | 15.6, 10.4, 10.1, 10.3 s | 69.7, 15.9, 16.0, 15.9 s |

Breakdown of a steady E-step, with synchronized timers (each about 5 s longer than unsynchronized):

| phase | sorted | clusterless |
|---|---|---|
| forward filter | 19.8 s | 19.9 s |
| backward smoother | 23.2 s | 23.3 s |
| likelihood | 8.0 s | 14.2 s |
| filtered rows to host, 9.36 GB | 4.2 s | 4.1 s |
| the same rows back to the device | 1.5 s | 1.6 s |
| checkpoint npz writes and reads, other | 0.4 s | 0.4 s |

- Every chunk's likelihood is evaluated once per E-step. The filtered rows fit the 16 GiB
  default replay cache, so the backward pass does not re-evaluate it.
- Peak device memory was 1.3 GiB of 80 GB. Peak host RSS was 64 GB.
- The profiling harness is `.claude/docs/plans/module-review-fixes/scratch/speed-wave/em_profile.py`.
  It records each E-step's wall time, likelihood time and calls, and the driver's
  `likelihood_evaluations`. `--driver-timers` adds the breakdown above.

The review finding is models-support.E1 in
`.claude/docs/reviews/2026-11-19-module-review/models-support.md` (l. 53-67). It cites
the code below with line numbers on an older main; check them on current main.

## Code on main

- `src/non_local_detector/models/_em.py`:
  - `_em_e_step` (~l. 1296-1365): the checkpointed branch sets `log_likelihood = None`, so
    `state.run_log_likelihoods` stays None.
  - `_EMState.run_log_likelihoods` (~l. 601, 619) holds dense EM's reused rows.
  - The encoding M-step clears it (~l. 1446).
  - The final E-step calls `_checkpointed_e_step` again (~l. 1739).
  - `_choose_em_representation` (~l. 776-830) warns that structured EM "recomputes the
    likelihood on every E-step". `_run_em`'s docstring (~l. 938-940) says the same.
- `src/non_local_detector/models/_checkpointed.py`: `_checkpointed_e_step` (~l. 227-290)
  builds a new likelihood callback for every E-step.
- `src/non_local_detector/checkpointed_inference.py`: `checkpointed_forward_backward`
  (~l. 395).
  - The replay cache (~l. 945-1070) keeps each chunk's filtered rows on the host, as
    NumPy arrays, while `replay_cache_bytes` allows. Otherwise it keeps likelihood rows,
    when an output needs the likelihood or the predictive rows.
  - The backward pass re-runs the forward chunk for any chunk without cached filtered rows.
  - Per-chunk checksums verify that the likelihood callback is deterministic.
  - `default_replay_cache_bytes` is at ~l. 195.
- Checkpointed `predict` (`_predict_checkpointed`, `_checkpointed.py` ~l. 292) uses the
  same driver and replay cache. Keeping rows on the device changes it too.

## Done when

1. **Evaluation counts.** With `estimate_encoding_model=False` and rows that fit, structured
   EM evaluates each chunk's likelihood in the first E-step only, counted by the driver's
   `likelihood_evaluations` or an equivalent counter. With `estimate_encoding_model=True`,
   it re-evaluates after every encoding refit, as today. Tests cover both cases, and the
   fixed-encoding test fails on main.
2. **Identical results.** On CPU, against main, these are bitwise identical:
   - acausal state probabilities, marginal log likelihood, EM objectives and fitted
     transition parameters, for structured EM with stationary transitions ("counts") and
     with covariate transitions ("responses");
   - checkpointed `predict` outputs, including `log_likelihood` and the predictive outputs.

   All of these are checked for both a 1-D grid environment (no track graph) and a 2-D
   grid, on simulated data. If something cannot be bitwise identical, stop and report why
   before relaxing anything.
3. **Fallbacks.** Kept rows go on the device when they fit a device budget, on the host
   when they fit the host budget instead, and otherwise are recomputed as today. The
   filtered replay rows follow the same order. Tests force each branch by shrinking the
   budgets, and each branch gives the same results.
4. **Memory.** Report the extra device and host memory per E-step in the worst case and on
   the real-data shapes above (two sets of 9.36 GB rows). Every kept array counts against
   its budget. On a device, use only memory the backend reports free, minus headroom for
   the filter and smoother's workspace. On CPU, where device and host memory are the
   same, nothing is counted twice.
5. **Docs.**
   - Update the `_choose_em_representation` warning and docstring, `_run_em`'s docstring,
     and any user-facing docs that say structured EM recomputes the likelihood every E-step.
   - Add a CHANGELOG entry under `[Unreleased]` in the file's style (`### heading`, then
     bullets starting `**Changed:**`), with before and after numbers.
   - Leave older CHANGELOG entries as they are.

## Fixed constraints (and why)

- **No result changes.** The same rows feed the same kernels, so outputs must stay bitwise
  identical. Never modify `tests/golden_data/` or `tests/compat_data/`, and never loosen
  a tolerance.
- **The likelihood is kept only while the encoding model is unchanged.** An encoding
  refit must discard it, as it discards dense EM's rows. The determinism checksum must
  still verify every chunk the backward pass replays from a re-evaluated callback.
- **No new public parameter without asking.** `replay_cache_bytes` is public and documented
  as host bytes. If it should also govern device memory, or a new option is needed, stop
  and say so.
- **No speculative machinery.** No per-field migrations and no guard tests for names. One
  ordered rule decides where rows live, applied to both the likelihood rows and the
  filtered rows.
- **Scope.** Dense EM with `n_chunks > 1` also re-evaluates its likelihood (`_predict`
  disables caching there). It is out of scope; mention it in the report.
- **Machine limits.** Run one pytest or JAX process at a time, with small simulated sizes
  and targeted tests only. Never run the ~20-minute full suite. The machine is shared and
  often loaded.
- **Environment.** Use `uv run`. In a fresh worktree, run `uv sync`, then check that
  `non_local_detector.__file__` points into the worktree.

## Validation to run

- The new tests, plus `tests/models/test_checkpointed_em.py` and the checkpointed-inference
  tests (targeted selection), `tests/models/test_stored_artifact_compatibility.py` and
  `tests/test_golden_regression.py`.
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/` and
  `uv run --no-sync mypy`.

Afterwards the orchestrator will measure on GPU with real data: structured EM in 2-D for
sorted and clusterless KDE, and checkpointed predict in 1-D and 2-D.

## Branch and commits

Make branch `perf/structured-em-row-reuse` off `origin/main`, fetching first; main is
95479de3 or later. Local commits are approved; do not push. Commit the tests first, then
the change, then the docs.

## Report

Write the full report as `speed-4-structured-em-row-reuse-report.md` in your worktree root,
untracked, and give its absolute path. Include:

- the design: where rows live and the budget rule;
- evaluation counts before and after;
- the bitwise-equality checks and their cases;
- memory numbers;
- CPU EM times on a simulated 2-D case, main against branch, alternating, median of 3;
- the commands you ran and their results;
- anything you could not verify.

Return only: status, worktree path and branch, commits, a one-line test summary, the
report path, and concerns.
