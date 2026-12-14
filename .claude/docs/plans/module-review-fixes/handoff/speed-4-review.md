# Review: speed-4 structured EM row reuse (perf/structured-em-row-reuse)

Reviewed: commits b1949f0e (tests), 1bfc5a22 (perf), 0df6a75a (docs) on base 95479de3,
in worktree `.claude/worktrees/agent-a54b077b12c17b206`, against
`briefs/speed-4-structured-em-row-reuse.md`.

## Verdicts

- **Spec compliance: PARTIAL. One item needs a maintainer decision before merge.**
  Evaluation counts, bitwise equality, the single placement rule, encoding-refit
  handling, the checksum, CHANGELOG and the docstring/warning updates all meet the
  spec. One thing does not. The brief says: "If [`replay_cache_bytes`] should also govern
  device memory, or a new option is needed, stop and say so." The implementer did not
  stop. They added device placement that no user option controls and listed it
  afterwards as concern 1 (I1). Also, the user-facing docs that promise flat device
  memory were left in place, and they are now wrong (I3).
- **Code quality: GOOD, approve once the Important items are fixed.** The driver change
  is small and readable. It deletes the replaced path (`planned`, `cached_likelihoods`,
  `cache`). Tests force every placement branch, and I confirmed the fixed-encoding test
  fails on main. The weaknesses are in the GPU budget heuristic, which nothing tests and
  which was never run on a GPU (I2, M1, M2).

Findings: 0 Critical, 3 Important, 7 Minor.

## What I verified

- **The new tests pass on the branch.** I ran a targeted selection in one process:
  `tests/models/test_checkpointed_em.py` and `tests/core/test_checkpointed_inference.py`
  with `-k "kept or fixed_likelihood or row_placement or replay_cache"` gave 42 passed.
  `tests/models/test_checkpointed_prediction.py` and `tests/core/test_checkpointed_inference.py`
  with `-k "placement or replay_cache or kept"` gave 27 passed.
- **The fixed-encoding test fails on main.** I exported 95479de3's `src` with `git archive`
  and put it first on `PYTHONPATH` (checked `__file__`).
  `test_structured_em_evaluates_a_fixed_likelihood_once` gave 2 failed and 2 passed.
  The failures were `[6, 6, 6, 6] == [6, 0, 0, 0]` for both dims, and the
  `estimate_encoding_model=True` cases passed. This matches the report.
- **Bitwise against main, with missing rows (my own check, not covered by the
  implementer's script).**
  - Setup: structured EM with `estimate_encoding_model=False`, `return_outputs="all"`,
    `store_log_likelihood=True`, and `is_missing` set on rows 40-46, 123 and 290-299.
  - Cases: sorted and clusterless, 1-D grid and 2-D grid, with the default replay cache
    and with `replay_cache_bytes=0`. All 8 cases were run under the branch and under
    main's `src`.
  - Result: 112 arrays (data vars, the three EM trace attrs, fitted transitions, initial
    conditions, `n_iter_`, `log_likelihood_`), all equal by `tobytes()`.
  - This confirms that applying `_prepare_chunk` a second time to kept, already-prepared
    rows (`checkpointed_inference.py:1113`) is idempotent, with neutralised missing rows
    included.
  - Script:
    `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/review_missing_check.py`.
- **CPU device budget is 0 on the JAX versions CI uses.**
  `jax.local_devices()[0].memory_stats()` is `None` on CPU under JAX 0.9.0 (the project
  venv) and under 0.12.1 (CI's floating version, in a scratch `uv run --with`). So on CPU
  nothing is counted twice.
- **Kept device rows are never donated.** `_forward_chunk`, `_backward_chunk` and
  `_prepare_chunk` are jitted without `donate_argnums`, so a kept device row is never
  invalidated by being passed back in.
- **The likelihood callback is the same in every E-step.** Its inputs do not change
  between E-steps when the encoding model is fixed. The M-step updates only the
  transitions, coefficients, smoothness and `transition_time_bin_width_`, and the last is
  used only to validate the edges (`_decode_time_edges`). The final `result_path` predict
  passes the same `chunk_size`, `is_missing`, edges and callback builder as the in-loop
  E-steps (`_em.py:1733-1749`, `_checkpointed.py:458-484`).
- **Lint and format are clean:** `ruff check src/ tests/` and `ruff format --check src/ tests/`.
  I did not rerun mypy or the golden and compat tests; the report says they pass.

## Important

### I1. On a GPU, device placement has no user control, and `replay_cache_bytes=0` no longer turns caching off (spec: "stop and say so")

**Where:**
- `src/non_local_detector/models/_checkpointed.py:296`
- `src/non_local_detector/models/_checkpointed.py:480-482`
- `src/non_local_detector/checkpointed_inference.py:220-250`

**What happens.** Both detector entry points always pass
`device_cache_bytes=default_device_cache_bytes(...)`. On a GPU host:
- `predict(inference_mode="checkpointed", replay_cache_bytes=0)` still keeps every
  chunk's rows on the device, up to free memory minus the reserve.
- So does `estimate_parameters(..., replay_cache_bytes=0)`.

The only cap left is `XLA_PYTHON_CLIENT_MEM_FRACTION`, which caps the whole process.

**Failure scenario.** A user who set `replay_cache_bytes=0` to get main's minimal
footprint decodes a 1-hour 2-D recording on an A100. Device memory goes from about
2.4 GB to about 20-40 GB, and nothing they can pass to the detector stops it.

**Spec.** The brief made exactly this decision the maintainer's: "If it should also
govern device memory, or a new option is needed, stop and say so." The two older tests
that count evaluations under `replay_cache_bytes=0`
(`test_checkpointed_em_replay_cache_does_not_change_results`,
`test_checkpointed_prediction_replay_cache`) had to monkeypatch the device budget to 0 to
stay correct on GPU hosts. That shows the documented meaning of `replay_cache_bytes=0`
changed for GPU users.

**Needed.** A maintainer decision before merge. Options:
- (a) `replay_cache_bytes=0` also disables device placement.
- (b) A new option.
- (c) Accept as is and document that it uses device memory.

### I2. The device budget trusts the allocator's own limit, so it ignores other processes on a shared GPU

**Where:** `src/non_local_detector/checkpointed_inference.py:240-249`

**What happens.** The function computes `free = bytes_limit - bytes_in_use` from this
process's XLA allocator stats.
- With preallocation on (the default), `bytes_limit` is a pool already reserved, so
  using it is safe.
- With `XLA_PYTHON_CLIENT_PREALLOCATE=false`, which `docs/hardware_settings.md:39-41`
  recommends "so other jobs can share it", `bytes_limit` is still about
  `MEM_FRACTION x total` (about 60 GB on an 80 GB A100). This is set when the client
  starts and does not see other processes' allocations.

This is a hypothesis about XLA's BFC allocator, based on how it sizes its limit. Verify it
on breeze by comparing `memory_stats()` with `nvidia-smi` while another job holds memory.

**Failure scenario.** On a shared breeze card, another job holds 40 GB. Our structured EM
computes a budget of about 60 - 1.3 - 15 = 43 GB. It places 18.7 GB of rows plus its
workspace, so the card's total goes over 80 GB. Then this run or the other job OOMs, and
before this change neither did.

The same applies to a plain checkpointed `predict`, whose documented purpose is bounded
device memory. The reserve does not help, because it is a fraction of `bytes_limit`, not
of physical free memory.

**Needed.**
- Fold this into the I1 decision. For example, cap the budget with the backend's
  physical free memory where it is available, or keep device placement opt-in.
- At minimum, document the interaction with `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
  include it in the orchestrator's GPU run.

### I3. User-facing docs still promise device memory that does not grow with recording length

**Where:**
- `docs/hardware_settings.md:56-57` ("Device memory then depends on `chunk_size` and the
  grid, not on recording length", for checkpointed predict)
- `docs/hardware_settings.md:125-126`, plus the table at :130 (structured EM "Device
  memory 2.4 GB")
- `docs/performance_prediction.md:205-206` ("its device memory does not grow with
  recording length (2.4 GB for 23.6 min ...)")

**What happens.** On a GPU, kept rows now go on the device up to free memory minus the
reserve, so device memory grows with recording length. The report's own estimate for the
real case is about 20 GB, against 1.3 GiB before. The docs commit edited the paragraphs
next to these lines but left these statements.

**Failure scenario.** A user sizes a job from these pages, for example on a 24 GB card
shared with a notebook, expecting about 2.4 GB of device use.

**Needed.** Reword these lines to say what is flat (the workspace) and what may grow (the
kept rows, up to the budget). Do not touch the historical measurement record in
`docs/performance_artifacts/em/real-track/README.md`.

## Minor

- **M1. Nothing tests `default_device_cache_bytes` or the cross-pass device accounting.**
  (`checkpointed_inference.py:220-250`; tests `test_checkpointed_em.py:671-676`,
  `test_checkpointed_prediction.py:107-112`)
  - Every test monkeypatches the function to a constant, so the `memory_stats()`
    arithmetic (the reserve, `free`, the `None` and missing-key paths) runs only on real
    hardware.
  - The constant gives each pass a fresh full device budget. So "store rows already on
    the device are excluded via `bytes_in_use`" is never exercised. On CPU it cannot be
    exercised.
  - A unit test that monkeypatches `jax.local_devices` to return a fake device with
    given stats would cover the arithmetic cheaply.
- **M2. Stats come from `jax.local_devices()[0]`, not from the device the rows land on.**
  (`checkpointed_inference.py:240`) Under `with jax.default_device(jax.devices("cpu")[0])`
  on a GPU host, or with another default GPU, the budget is read from GPU 0. "Device"
  rows then land in host RAM (or on the other GPU) and are not charged against
  `replay_cache_bytes`, so host use can exceed its documented bound by the GPU budget.
  Use the default device (`jax.config.jax_default_device` or `jnp.zeros(()).devices()`).
- **M3. The CHANGELOG states computed real-data figures as results.** (`CHANGELOG.md:12`
  and the "Memory" bullet) "140 chunk evaluations before and 35 after" and
  "18.7 GB on an A100 (1.3 GiB peak before)" are arithmetic; nothing was run on a GPU.
  Mark them as computed, or replace them with the orchestrator's GPU measurements.
- **M4. The chunk-bytes expression is written twice.** (`_checkpointed.py:279-281` and
  `:480-482`) `min(chunk_size, len(centers)) * count_nonzero(interior) * 4` appears in
  both entry points, and the `4` restates the `dtype=np.float32` passed beside it. A
  helper, or computing it inside the driver from `n_bins` and `dtype`, would keep them in
  step.
- **M5. With only host memory, the first E-step evaluates more than on main.** Each
  chunk's likelihood rows are placed before its filtered rows (`checkpointed_inference.py:1118-1122`).
  At the real shapes on the 16 GiB host default, the first E-step costs 38 evaluations
  against main's 35, and the last 3 chunks keep neither array in any E-step (6 each). The
  total over the run is still far lower (56 against 140), so this is acceptable. Noting it
  because one EM iteration plus the final E-step is a plausible use.
- **M6. If the final E-step raises, the store is not released.** (`_em.py:1061-1062`)
  `state.kept_likelihoods = None` runs only on success. If the final E-step raises, the
  store is held by the traceback's frames. In IPython, `sys.last_traceback` can then pin
  up to the whole device budget (tens of GB) until the next exception. A `try/finally`
  around the final E-step, or clearing in the caller, avoids it.
- **M7. Weak assertion and misattributed number.**
  - `test_checkpointed_em.py:747`: `all(count < 12 for count in evaluations)` barely
    constrains the later passes of the "mixed" EM case. They are deterministic, so exact
    counts could be asserted.
  - `_em.py:796-797`: the "about 9x slower" figure was measured when structured EM always
    re-evaluated. The docstring now attaches it to the narrower refit-or-no-budget
    condition; say it was measured before this change, or drop it.

## Not verified by me

- Any GPU behaviour: the budget arithmetic, peak device memory, the reserve's adequacy for
  clusterless KDE workspace, and I2's allocator semantics.
- The full suite, mypy, `test_golden_regression.py` and
  `test_stored_artifact_compatibility.py`; the report says they pass.
- The implementer's 944-array comparison and the CPU timings. I checked an independent
  112-array subset with missing rows.
