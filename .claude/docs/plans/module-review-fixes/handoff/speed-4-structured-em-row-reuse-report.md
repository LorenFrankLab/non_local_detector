# Speed 4: structured EM keeps its likelihood rows, and replay rows stay on the device

Branch `perf/structured-em-row-reuse`, off `origin/main` 95479de3. Worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a54b077b12c17b206`.
Not pushed.

| commit | what |
|---|---|
| b1949f0e | test: evaluation counts; bitwise placement equality for EM (1-D, 2-D, counts, responses) and checkpointed predict (1-D, 2-D, compact, spatial); driver placement and store tests |
| 1bfc5a22 | perf: driver `device_cache_bytes` + `kept_likelihoods`; `default_device_cache_bytes`; EM keeps a store when the encoding model is fixed; two older replay tests pin the device budget to 0 |
| 0df6a75a | docs: warning and docstrings (`_choose_em_representation`, `_run_em`, `estimate_parameters` x2, `predict` x2), `hardware_settings.md`, `performance_prediction.md`, `result_layout.md`, CHANGELOG |

## Design

**Where rows live, one rule for both kinds.** `_RowBudget.place(nbytes)` in
`checkpointed_inference.py` puts an array on the device if it fits the device
budget, otherwise in host memory (NumPy) if it fits the host budget, otherwise
keeps nothing, so the rows are recomputed when needed. It is applied, in chunk
order, to each chunk's likelihood rows first and then to its filtered rows. That
covers:
- the filtered replay rows, kept when no output needs the likelihood or predictive rows (as before);
- the pass-local likelihood rows, kept when an output needs them (as before);
- the caller's cross-pass likelihood store (`kept_likelihoods`, new).

**Budgets.**
- **Host:** `replay_cache_bytes`, unchanged and still documented as host bytes. The host rows the store already holds are subtracted at the start of each pass, so the kept host rows never exceed it.
- **Device:** a new driver keyword, `device_cache_bytes` (default 0). The detectors pass `default_device_cache_bytes(chunk_bytes)` at the start of each pass. That is `bytes_limit - bytes_in_use` of `jax.local_devices()[0]`, less a reserve of `max(8 * chunk_bytes, 0.25 * bytes_limit)`.
  - Store rows already on the device are included in `bytes_in_use`, so they are not charged again.
  - On CPU, `memory_stats()` is None, so the device budget is 0 and the host budget alone counts: nothing is counted twice.
  - Reserve: 8 chunks is about 1.6 times the measured A100 peak, 1.3 GiB for 268 MB chunks. The quarter of the limit covers likelihood and allocator workspace that the driver cannot see. Neither value was tuned on a GPU.
- The driver's default stays 0, so the driver called on its own (and its existing tests) keeps nothing on the device. Only `_checkpointed_e_step` and `_predict_checkpointed` opt in.

**Kept likelihood store.**
- A plain `dict[int, array]` keyed by chunk start, holding the prepared likelihood values only. It lives in `_EMState.kept_likelihoods`, is created only when the run is structured and `estimate_encoding_model=False`, and is passed to every in-loop E-step, the final E-step and the `result_path` final predict. It is dropped right after the final E-step.
- For a chunk taken from the store, the forward pass re-runs `_prepare_chunk` on the kept values to get the degenerate and NaN masks and the checksum, so only the values count against the budgets. This is idempotent on prepared values, and costs 0.04 s per 20,348 × 3,298 chunk on CPU.
- The backward pass replays a chunk from its kept filtered rows, else from kept likelihood rows (the store is read, the pass-local dict popped), else re-evaluates it and checks its checksum, as before.

**Encoding refits.** With `estimate_encoding_model=True` no store is made, so a refit has nothing to discard and every E-step evaluates the likelihood, as today. I did not wire a "clear on refit" into `_em_update_encoding_model`: it would be dead code.

**New diagnostics.**
- `replay_cache_device_bytes`: device bytes newly kept in a pass.
- `replay_cache_bytes`: now host bytes only, newly kept in a pass.
- Both are listed in `docs/result_layout.md`.

## Evaluation counts (driver `likelihood_evaluations`, per E-step: 3 in-loop + final)

| case | main | branch |
|---|---|---|
| Fixed encoding, 300 bins, 6 chunks, rows fit (test, 1-D and 2-D) | 6, 6, 6, 6 | 6, 0, 0, 0 |
| `estimate_encoding_model=True`, same | 6, 6, 6, 6 | 6, 6, 6, 6 |
| Budgets 0 (recompute) | 12 x 4 | 12 x 4 |
| Simulated 2-D bench, 15 chunks (CPU) | 15 x 4 | 15, 0, 0, 0 |
| Real shapes (709,321 bins, 35 chunks), rows fit on device (computed) | 35 x 4 = 140 | 35, 0, 0, 0 |
| Real shapes, host only with the 16 GiB default (CPU; computed) | 35 x 4 | 38, 6, 6, 6 (3 chunks fit neither set) |

The fixed-encoding test (`test_structured_em_evaluates_a_fixed_likelihood_once[False-*]`)
fails on main with `[6, 6, 6, 6] == [6, 0, 0, 0]`.

## Bitwise equality

**Against main.** I exported `origin/main` `src` with `git archive` into the
scratchpad and ran the same script under both trees. Script:
`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/compare_reuse.py`.
It compares `tobytes()` of every array.

- 28 cases, each for 1-D grid (no track graph, 20 bins) and 2-D grid (10 x 10 bins):
  - sorted and clusterless:
    - EM counts with a fixed encoding model, default outputs;
    - the same with `return_outputs="all"` plus `store_log_likelihood`;
    - checkpointed predict, spatial with `return_outputs="all"`, which includes `log_likelihood`, `predictive_posterior` and the predictive and causal outputs;
    - checkpointed predict, compact with `filter` and `predictive`;
  - EM responses (covariate `1 + speed`) with a fixed encoding model;
  - EM counts with encoding refits;
  - EM counts with a fixed encoding model and `result_path`.
- Saved: every data var, the `marginal_log_likelihoods`, `em_objectives` and `em_previous_objectives` attrs, `discrete_state_transitions_`, `discrete_transition_coefficients_`, `log_likelihood_` and `n_iter_`.
- Branch modes compared with main's default:
  - `default`: host on CPU;
  - `zero`: `replay_cache_bytes=0`;
  - `device`: device budget forced large, host 0;
  - `mixed`: small device and host budgets, so all three placements occur.
- Result: **944 arrays, ALL BITWISE EQUAL**. Main's own `zero` mode against its default is also equal (sanity check of the comparison).

**In the test suite** (each kept-row case is compared with the recompute case,
`assert_array_equal`):
- `test_structured_em_row_placement_does_not_change_results`: dims 1 and 2 x counts and responses x recompute, device, host and mixed. It checks the placement diagnostics per pass and compares data vars, traces, transitions, coefficients and the stored log likelihood.
- `test_checkpointed_prediction_row_placement_does_not_change_results`: sorted and clusterless x dims 1 and 2 x compact and spatial-all. It runs device, host, mixed and recompute, with exact evaluation and byte counts.
- Driver tests:
  - `test_kept_rows_go_on_the_device_then_in_host_memory` (8 cases);
  - `test_kept_likelihoods_are_reused_by_later_calls`, where the store's host rows are charged against the next call's budget;
  - `test_kept_likelihoods_do_not_skip_the_replay_check`, where a re-evaluated chunk with a changed callback still raises.

## Memory

**Worst case per E-step (fixed encoding).** At most two sets of `n_time x n_interior x 4` bytes: the store's likelihood rows, which persist across E-steps, and the pass's filtered rows.
- **Device:** extra device memory is bounded by `default_device_cache_bytes`, the free memory less the reserve. Before, it was zero.
- **Host:** the total of kept host rows is bounded by `replay_cache_bytes`, the same bound the filtered rows alone had before. So host memory does not grow beyond the old bound, and it shrinks when rows go to the device.
- **CPU:** the device budget is 0, so all kept rows count once against the host budget.

**Real-data shapes** (3,298 bins x 709,321 rows: 9.36 GB per set; computed, not measured):
- **A100:** `bytes_limit` is about 60 GB at the default 75% preallocation. The reserve is max(2.1 GB, about 15 GB), which leaves a budget of about 43 GB, so both sets (18.7 GB) fit.
  - Device peak goes from 1.3 GiB to about 20 GB.
  - Host loses the 9.36 GB of filtered rows: peak RSS should drop by about 9.4 GB from 64 GB.
  - The 4.2 s copy to the host and the 1.5 s copy back per E-step disappear.
- **Host only:** 16 GiB holds both sets for 32 of 35 chunks; host use stays at most 16 GiB, as before.

**Measured, CPU simulated case** (60,000 x 732: 176 MB per set):
- Kept host bytes per pass: 351 MB in the first E-step and 176 MB later, against 176 MB per pass on main. The store holds the other 176 MB.
- Peak RSS was 0.1 GB *lower* than main: clusterless 2.29 against 2.39 GB, sorted 1.87 against 1.98 GB. This is probably the transient likelihood memory that is no longer allocated in later E-steps. I did not investigate further.

## CPU EM times

Simulated 2-D case: 100 x 100 cm arena at 4 cm, 732 interior state bins, 60,000 bins at 500 Hz, `chunk_size=4000` (15 chunks), 3 iterations, `estimate_encoding_model=False`, structured. Main and branch alternated, 3 runs each, medians; load average 4 to 11 on a shared Mac.

| | main | branch |
|---|---|---|
| clusterless KDE (8 electrodes), `estimate_parameters` total (fit + EM) | 20.2 s (19.1, 20.2, 20.2) | 13.1 s (12.8, 13.1, 13.2) |
| clusterless, sum of E-steps | 19.7 s | 12.6 s |
| clusterless, first / steady in-loop / final E-step | 7.16 / 4.04 / 4.38 s | 7.32 / 1.64 / 1.94 s |
| sorted KDE, total | 17.3 s (17.3, 17.3, 17.7) | 11.1 s (11.1, 11.2, 11.1) |
| sorted, sum of E-steps | 16.6 s | 10.4 s |
| sorted, first / steady / final | 4.99 / 3.77 / 4.16 s | 5.04 / 1.68 / 1.97 s |

The marginal log likelihoods were identical between main and branch. Scripts:
- benchmark: `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/bench_em.py`
- driver: `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/run_bench.sh`
- results (JSON and `load.log`): `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/bench/`

## Commands run

- `uv sync`; `non_local_detector.__file__` pointed into the worktree.
- New tests on unchanged source: the fixed-encoding cases failed as expected, 2 failed and 2 passed.
- `uv run --no-sync pytest tests/models/test_checkpointed_em.py tests/models/test_checkpointed_prediction.py tests/core/test_checkpointed_inference.py tests/core/test_row_slice_callback.py tests/core/test_driver_input_validation.py tests/core/test_evidence_accumulation.py tests/core/test_transition_operator_protocol.py tests/core/test_state_marginal_precision.py tests/models/test_stored_artifact_compatibility.py tests/test_golden_regression.py tests/test_public_api.py` on final HEAD: **880 passed, 20 skipped**. An earlier run without `test_public_api` gave 821 passed.
- `uv run --no-sync ruff check src/ tests/`: clean. `ruff format --check src/ tests/`: clean. `uv run --no-sync mypy`: no issues, 93 files. An earlier name clash, `budget` used both as a validation loop variable and as the `_RowBudget`, was fixed in the perf commit.
- `uvx numpydoc lint` on the driver: only repo house-style codes remain on the new public function.
- The main-against-branch comparison was run twice (after the change and on final HEAD): bitwise equal both times.

## Not verified

- **Nothing was run on a GPU.** The device branch was exercised only on CPU, with `default_device_cache_bytes` monkeypatched; those are CPU jax arrays. The real `memory_stats()` arithmetic, the reserve and GPU peak memory are untested.
- The real-data memory and evaluation figures above are arithmetic, not measurements.
- The full test suite was not run.

## Concerns

1. **`replay_cache_bytes=0` no longer turns caching off on a GPU.** Device placement in `predict(inference_mode="checkpointed")` and structured EM is governed only by the device's free memory less the reserve, and there is no user-facing switch. The brief forbids a new public option without asking.
   - On CPU nothing changes.
   - Two older tests count replay evaluations with `replay_cache_bytes=0`: `test_checkpointed_em_replay_cache_does_not_change_results` and `test_checkpointed_prediction_replay_cache`. They would have failed on a GPU host, so I pinned the device budget to 0 in both.
   - If users need an off switch or a cap, that is a public-API decision.
2. **The reserve is a judgment call.** `max(8 chunks, 25% of bytes_limit)`: a clusterless likelihood whose workspace exceeds it could OOM where main did not. It needs the GPU run to confirm.
3. **The driver signature grew two keywords** (`device_cache_bytes`, `kept_likelihoods`). `checkpointed_inference` is listed in `docs/internal_modules.txt`, so I treated them as internal rather than public API.
4. **Missed reuse with refits on.** With `estimate_encoding_model=True`, no store is kept even when the mass/ESS guard skips a refit, so that rare case does not reuse rows.
5. **`max_chunk_rows` can be 0.** The diagnostic stays 0 in a pass that evaluates nothing, such as the final E-step's attrs with `result_path`.
6. **Out of scope:** dense EM with `n_chunks > 1` still evaluates the likelihood every E-step, because `_predict` disables caching there.
