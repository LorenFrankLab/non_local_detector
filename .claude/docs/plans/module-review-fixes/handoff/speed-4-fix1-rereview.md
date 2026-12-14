# Re-review: speed-4 fix round 1 (0df6a75a..c030c83f)

Scope: findings I1-I3 and M1-M7 of `handoff/speed-4-review.md`, under the maintainer's
rulings for I1, I2, M3 and M5. I read the fix diff (`handoff/speed-4-fix1-package.diff`),
the "Fix round 1" section of the implementer's report, and the surrounding code at
HEAD c030c83f in worktree `.claude/worktrees/agent-a54b077b12c17b206`. Line numbers
below are at HEAD.

## Verdicts

| Finding | Verdict | One line |
| --- | --- | --- |
| I1 | ADDRESSED | One gate in the driver zeroes the device budget when `replay_cache_bytes` is 0. Every detector path goes through it. Docs match the ruling. |
| I2 | ADDRESSED | Budget unchanged, as ruled. The shared-GPU limitation and the `replay_cache_bytes=0` workaround are documented in code and user docs. |
| I3 | ADDRESSED | Every cited line is fixed. One uncited sibling is still stale: the summary table at `hardware_settings.md:28` (Minor, below). |
| M1 | ADDRESSED | The fake-stats test covers each arithmetic branch. Cross-pass accounting can't run on CPU, and the report says so. |
| M2 | ADDRESSED | The code is right. Its test cannot tell the new lookup from the old one on a single-CPU-device host (Minor, below). |
| M3 | ADDRESSED | The CHANGELOG uses the measured A100 numbers from the ruling, and the computed GPU figures are gone. |
| M4 | ADDRESSED | `_device_cache_bytes` and `_DRIVER_DTYPE` are shared by both entry points. |
| M5 | ADDRESSED | Documented, as the ruling allows, in the driver docstring, `hardware_settings.md` and the CHANGELOG. |
| M6 | NOT ADDRESSED | The `try/finally` drops only `state`'s reference. When the error comes from the driver, the traceback's driver and E-step frames still hold the same dict. |
| M7 | ADDRESSED | Exact counts `[9, 5, 4, 2]` are asserted, and the 9x figure is now said to be from before this change. |

New Critical or Important breakage in the fix diff: **none found.**

## Evidence per finding

### I1: ADDRESSED

- **The gate.** `checkpointed_inference.py:1060-1062` builds
  `_RowBudget(device=int(device_cache_bytes) if replay_cache_bytes else 0, ...)`.
  The host budget is `max(replay_cache_bytes - kept host rows, 0)` = 0. `_RowBudget.place`
  (`:271-279`) is the only placement path, and its only call sites are `:1132` (likelihood
  rows) and `:1135` (filtered rows). So with `replay_cache_bytes=0` nothing is kept on the
  device or the host. This holds for EM's `kept_likelihoods` store as well: new chunks go
  into it only through `place`.
- **Every detector path reaches the gate with a resolved integer.** `device_cache_bytes`
  is computed in only two places, `_checkpointed.py:319-321` (`_checkpointed_e_step`) and
  `:506-508` (`_predict_checkpointed`). Both pass `replay_cache_bytes` straight through.
  - Checkpointed predict: `base.py:2234` → `_predict_checkpointed`, which turns None
    into the default at `_checkpointed.py:368-369`. A user's 0 stays 0.
  - EM: the budget is resolved once at `_em.py:1167-1168` and stored in settings
    (`:1262`).
  - In-loop E-steps: `_em.py:1348`. Final E-step: `:1781`. The `result_path` final
    E-step goes through `_predict_checkpointed`: `:1754`.
  - Since None is resolved before the gate, the default never reads as 0 and never
    turns the device off.
- **Docstrings match the ruling.**
  - The driver: `:544-549` and `:651-657`.
  - `_predict_checkpointed`: `_checkpointed.py:348-350`.
  - `_run_em`: `_em.py:960-973`.
  - The detectors' `predict` and `estimate_parameters` on both classes:
    `base.py:3670-3683`, `:3980-3994`, `:4699-4712`, `:4920-4934`.
  - Each says that a positive value caps host memory only and 0 keeps no rows on the
    device either. No new public parameter.
- **User docs match the ruling.** `hardware_settings.md:150-152` and
  `performance_prediction.md:126-127`.
- **The new tests fail without the fix.** I exported 0df6a75a's `src` to the scratchpad,
  put it first on `PYTHONPATH` (confirmed through `__file__`), and ran the HEAD tests
  against it:
  - `test_kept_rows_go_on_the_device_then_in_host_memory[{False,True}-4-0-kept1-8]`
    failed: rows were kept on the device.
  - `test_structured_em_row_placement_does_not_change_results[recompute-counts-1]`
    failed with `assert [6, 0, 0, 0] == [12, 12, 12, 12]`.
  - `test_checkpointed_prediction_row_placement_does_not_change_results[compact-1-sorted]`
    failed with `assert 5 == 10`, on the `(100, 0)` reference.
  - The other parametrizations of the driver test passed on the old src, as expected.
- **The older tests no longer pin the device budget, and stay valid on a GPU.**
  `test_checkpointed_em_replay_cache_does_not_change_results` and
  `test_checkpointed_prediction_replay_cache` compare `replay_cache_bytes=0`, which now
  keeps nothing anywhere, with the default budget, which keeps every chunk on either side.
  So their counts (`4*12` / `4*6`, and `2n` / `n`) hold on any host.

### I2: ADDRESSED

- **The budget is unchanged.** It is `bytes_limit - bytes_in_use - reserve`
  (`checkpointed_inference.py:248-257`). It does not query the driver.
- **The limitation is documented:**
  - in the `default_device_cache_bytes` docstring (`:228-236`);
  - in all five `replay_cache_bytes` docstrings listed under I1;
  - in `hardware_settings.md:161-166`, which names `XLA_PYTHON_CLIENT_PREALLOCATE=false`;
  - in `performance_prediction.md:133-136`;
  - in the CHANGELOG (`CHANGELOG.md:13`).
- Each one names `replay_cache_bytes=0` as the way to avoid it. Lowering
  `XLA_PYTHON_CLIENT_MEM_FRACTION` is offered as a second way. That is correct as far as it
  goes, because the fraction sets `bytes_limit`.

### I3: ADDRESSED (with one uncited sibling still stale)

Each cited site is reworded so that the workspace is flat and the kept rows grow:
- `hardware_settings.md:56-60` (decoding paragraph);
- `:116` (the table now says "bounded device workspace");
- `:146-149` (the structured EM paragraph, with its table labelled "measured before kept
  rows went on the device");
- `performance_prediction.md:212-216`.

Also, `hardware_settings.md:68-72` now notes that the earlier decode peaks predate kept
rows, and gives the measured 9.5 GiB / 2.1 GB. The historical
`performance_artifacts/em/real-track/README.md` is untouched.

The sibling the fix missed is the Summary table at `hardware_settings.md:28`, which still
says "Decoding memory, 1–2 cm | About 1.5 GB of device memory" for the A100 without a
caveat (see Minor below).

### M1: ADDRESSED

`test_device_budget_is_free_memory_less_a_workspace_reserve`
(`tests/core/test_checkpointed_inference.py:293-303`) has six cases. I checked the expected
values by hand:
- `None`, `{}`, and a missing `bytes_limit` give 0.
- `limit 1000, in use 100, chunk 10`: the reserve is max(80, 250) = 250, so 650.
- `chunk 50`: the reserve is max(400, 250) = 400, so 500.
- `in use 900`: the result clamps to 0.

The test patches `_default_device`, so it exercises the real `memory_stats()` arithmetic.
Cross-pass exclusion through `bytes_in_use` is still untestable on CPU, and the report says
so.

### M2: ADDRESSED in code; the test is weak

- **The code.** `_default_device()` (`checkpointed_inference.py:220-222`) returns
  `next(iter(jnp.zeros(()).devices()))`. That follows both the `jax.default_device(...)`
  context and the `jax_default_device` config. It is also where kept rows land: the
  likelihood callback and `_forward_chunk` run on uncommitted inputs, so their outputs go to
  the default device. With `jax.default_device(cpu)` on a GPU host, CPU `memory_stats()`
  is None, so the device budget is 0 and rows go through the host budget. That is the M2
  scenario, now fixed. If no default is set, the lookup gives the same device as
  `local_devices()[0]` did.
- **The test.** `test_device_budget_reads_the_device_new_arrays_go_to` (`:306-311`) does
  not tell the new lookup from the old one on this host. `jax.devices("cpu")` is
  `[CpuDevice(id=0)]` (JAX 0.9.0 in the project venv), so `jax.local_devices()[0]` would
  also equal `cpu`. On the old src it fails only because `_default_device` does not exist
  yet. See Minor below.

### M3: ADDRESSED

`CHANGELOG.md:14` carries every number in the ruling:
- sorted EM 289.0 → 256.5 s, clusterless EM 378.4 → 330.3 s;
- peak device memory about 18.3 GiB, against 1.3 GiB;
- 2-D predict repeat 50.5 → 48.2 s, host RSS 10.6 → 2.1 GB, device memory 1.0 → 9.5 GiB;
- 1-D predict unchanged;
- no MAP-state changes.

The computed "18.7 GB" and "140 → 35" figures are gone. The "35, 0, 0, 0 chunks" count is
given as the maintainer's measurement in the report.

One nit: `CHANGELOG.md:16`, and the matching `hardware_settings.md:158-160`, still give
"38 evaluations in the first E-step and 6 in each later one" for host-only memory at the
real shapes. That figure is computed, not measured, and it is not marked as computed. It is
a deterministic consequence of the placement rule, so the risk is low.

### M4: ADDRESSED

`_checkpointed.py:52-74` defines `_DRIVER_DTYPE` and `_device_cache_bytes(chunk_size,
n_rows, n_bins)`. Its itemsize comes from `_DRIVER_DTYPE`. Both entry points use it
(`:319-321` and `:506-508`) and pass `dtype=_DRIVER_DTYPE` (`:316` and `:498`).
`_predict_checkpointed` has already resolved `chunk_size=None` (`:387-390`) by the time it
calls the helper.

### M5: ADDRESSED (documented, per the ruling)

The driver docstring (`checkpointed_inference.py:545-547`), `hardware_settings.md:152-155`
and `CHANGELOG.md:16` each state that each chunk's likelihood rows are placed before its
filtered rows, so the last chunks keep neither.

### M6: NOT ADDRESSED

`_em.py:1066-1071` wraps the final E-step in `try/finally` and sets
`state.kept_likelihoods = None`. That drops only the reference held by `state`.

When the exception comes from the driver or from the likelihood callback, the traceback
still holds frames that reference the same dict object:
- `checkpointed_forward_backward`, through its `kept_likelihoods` parameter and its
  `likelihood_rows` local (`checkpointed_inference.py:1053-1056`);
- `_checkpointed_e_step` or `_predict_checkpointed`, through their `kept_likelihoods`
  parameter.

The driver is the likely place for the final E-step to fail: a NaN `DataError`, a checksum
mismatch, or an OOM.

I confirmed the Python semantics with a minimal reproduction of the same frame chain
(`scratchpad/m6_demo.py`). After the `finally`, the innermost traceback frame's
`kept_likelihoods` still holds the non-empty store. So `sys.last_traceback` in IPython still
pins every kept row.

**Fix.** Empty the dict instead of dropping the attribute, for example
`if state.kept_likelihoods is not None: state.kept_likelihoods.clear()` in the `finally`.
Then the frames hold an empty dict. Severity stays Minor.

### M7: ADDRESSED

- `tests/models/test_checkpointed_em.py:746` asserts `evaluations == [9, 5, 4, 2]`, and the
  comment explains why. This case passes on the old src too. It is a stronger assertion, not
  a regression test.
- `_em.py:796-798` now says the 9x figure was measured "when every E-step evaluated it ...
  than dense EM".

## Checks the coordinator asked for

1. **Does `replay_cache_bytes=0` reach every placement site, checkpointed predict included?**
   Yes. See I1: there is one gate at `checkpointed_inference.py:1062` and one placement
   function. Both detector entry points and all three EM E-step call sites reach the gate
   with a resolved integer.
2. **Is the default-device lookup right when the default device is not `local_devices()[0]`?**
   Yes, in the code. `jnp.zeros(()).devices()` follows `jax.default_device` and
   `jax_default_device`, and it matches where the uncommitted kept rows are placed. The
   test does not show it (see M2).
3. **Would the new tests fail without the fix?**
   - The `replay_cache_bytes=0` cases do. All three, driver, EM `recompute` and the predict
     reference, fail on 0df6a75a's src, with the failure messages above.
   - The fake-stats and default-device tests fail on the old src only through
     `AttributeError` on `_default_device`. For the default-device test, that is the only
     reason (see M2).
   - Nothing tests the M6 `finally`.
4. **Do the tiny positive host-budget fixtures still exercise the paths they claim to?**
   Yes. Each "device only" case gets a positive host budget that is smaller than any chunk,
   the one-row last chunk included, so the device is on and the host holds nothing:
   - Driver: `int(0.1 * 64)` = 6 bytes. A full chunk is 64 bytes and the one-row last chunk
     16.
   - EM: `int(0.01 * chunk_bytes)` = 84 bytes in 1-D and 200 bytes in 2-D. Chunks are 8,400
     and 20,000 bytes, with 6 full chunks and no partial one.
   - Predict: `int(0.01 * chunk_bytes)` = `0.8 * n_interior` bytes, against
     `80 * n_interior` per chunk.

   Each case also asserts host bytes == 0 alongside the device bytes. The driver test
   asserts `(3.25, 0)`, EM asserts `other == [0] * 4`, and predict asserts `(5, 0)`. If a
   fixture rounded to 0, the gate would turn the device off and these assertions would fail.
   So the passing runs also show that the budgets are positive.

## New Minor items in the fix diff

- `docs/hardware_settings.md:28`. The Summary row "Decoding memory, 1–2 cm | About 1.5 GB of
  device memory" (A100) is now stale with the default budget, and it is the first figure a
  reader sees. The measured 23.6 min 2-D decode peaked at 9.5 GiB. Add a "without kept rows
  (`replay_cache_bytes=0`)" qualifier, as the EM row at `:30` has.
- `tests/core/test_checkpointed_inference.py:306-311`. The default-device test cannot catch
  a return to `jax.local_devices()[0]` on a host with one CPU device. A discriminating
  version needs two CPU devices, for example in a subprocess with
  `XLA_FLAGS=--xla_force_host_platform_device_count=2`, entering
  `jax.default_device(jax.devices("cpu")[1])`.
- The `CHANGELOG.md:17` development bullet says `device_cache_bytes` defaults to 0. It
  doesn't say that the driver now ignores `device_cache_bytes` when `replay_cache_bytes` is
  0, which changes that development API. The driver docstring does say it.
- Mixed units: `hardware_settings.md:30` and `:156-157` give the "before" device memory as
  2.4 GB in one place and 1.3 GiB in another, from different runs. They read as
  inconsistent unless the reader notices that the runs differ.

## Out of scope (not in the fix diff)

- An exception in an in-loop E-step or M-step also pins the store, through `state` in
  `_run_em`'s frame. The M6 `try/finally` covers only the final E-step.
- The `_checkpointed_e_step` docstring for `replay_cache_bytes` (`_checkpointed.py:282-284`)
  says nothing about 0 turning the device off. It is private, and the driver documents the
  rule.
- `_em.py:1163-1166` still passes `np.float32` to `default_chunk_size` rather than
  `_DRIVER_DTYPE`. The value is the same.
- Cross-pass device accounting, and this round's device switch on a real GPU, remain
  unverified on hardware, as the report says.

## Not verified by me

- GPU behaviour of this round.
- The implementer's 944-array bitwise comparison and the 889-test run.

I ran only the targeted pre-fix checks described under I1, plus the M6 Python-semantics
reproduction.
