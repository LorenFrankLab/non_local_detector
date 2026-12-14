# Handoff: kde-padding-row-flags (finding likelihoods-common.E2)

Branch `perf/kde-padding-row-flags` in `.claude/worktrees/mrf-kde-perf`, based on `main` at 23369aa3. HEAD 67acb28b. Not pushed.

## Commits

1. `b67f6363` Leave clusterless KDE Local padding rows out of the log-space occupancy repair
   - `true_kde_log_density` gets a keyword-only `n_valid: int | None = None`. Rows from `n_valid` on are padding: their flags are cleared before `_repair_in_log_space`, so they keep their scaled-pass values and are never recomputed in log space. The default (None) keeps the old behaviour for every other caller (`kde_log_density`).
   - `compute_local_log_likelihood` (clusterless_kde.py) passes `n_valid=position_at_spike_time.shape[0]`. The `_add_electrode_local_terms` docstring now says padding rows of `log_occupancy_at_spikes` hold unrepaired values, possibly `-inf`.
   - New test helper `count_compilations()` in `tests/likelihoods/conftest.py`, plus two tests in `tests/likelihoods/test_clusterless_kde_padding.py`. CHANGELOG entry under "One-off fixes".
2. `67acb28b` Write KDE log-space repairs back through the padded index
   - `_repair_in_log_space` scatters through the same padded index it already gathered with (`padded_index`, four sizes per octave). The padding's targets are set to `values.shape[0]` (out of range) and dropped with `mode="drop"`. The old code sliced `exact[: index.size]` and scattered through the unpadded index, which gave a new shape for every flagged count.
   - One test in `tests/likelihoods/test_kde_tail_density_ratios.py`. The CHANGELOG sentence is extended.

## Why this approach (and not edge padding)

The review suggested padding the spike positions with the last real row. I masked the flags instead, for two reasons:
- Edge padding still flags every padding row when the last real spike is itself far from all occupancy, which can happen.
- It cannot pad an electrode with no decoding spikes in a chunk (no last row). Those stay 16 zero rows, all flagged in a shifted arena.

The mask holds in every case and changes only the occupancy call. Padding rows that are now unrepaired can be `-inf`. That is safe: `local_kde_log_ratio` maps a `-inf` occupancy to a `-inf` ratio, `logaddexp` with the background keeps the spike term finite, and the row ids of padding rows are dropped by the row sum.

For the write-back I used out-of-range dropped targets, not the edge-repeated index that `padded_index`'s docstring suggests. Repeating the index would write the last row's value several times from duplicate evaluations. Dropping the padding means each real row gets exactly `exact[i]` as before. That holds bit for bit, and it is deterministic on GPU scatter.

## Evidence

Scripts and logs are in `.claude/docs/plans/module-review-fixes/scratch/kde-padding-row-flags/`:
- `e2_repro.py`: the review script with its path assertion pointed at this worktree.
- `measure.py`: the same recording, also recording real-row occupancy densities, Local log likelihoods and state probabilities to npz.
- `compare.py`: bit-for-bit comparison of the npz files.
- `repair_counts.py`: compile counts for real-row repairs.

The recording is the review's: 6,000 bins, 4 electrodes with 360 spikes each, `n_chunks=10`, JAX 0.9.0, macOS arm64 CPU.

| | before (main) | after |
| --- | --- | --- |
| shifted arena [105,195]^2: padding rows repaired | 736 of 2,080 (37 calls, 20 distinct counts) | 0 |
| shifted arena: real rows repaired | 0 | 0 |
| XLA compilations in `predict`, fresh process, origin arena | 75 | 75 |
| XLA compilations in `predict`, fresh process, shifted arena | 239 | 75 |
| shifted after origin in one process | 164 | 0 |
| review repro, n_chunks=7 shifted after origin | 78 compilations, 448 padding rows | 0, 0 |
| Local log likelihood, real-row occupancy density, state probabilities (both arenas, all three run modes) | | bit-identical (`compare_before_after.log`) |
| `true_kde_log_density`, 1,024 points, repairing k = 2..40 real far points one count at a time: programs lowered after the first call | 278 (mask only) | 45 (only at new padded sizes 20/24/28/32/40); values bit-identical for every k |

Compilations were counted with `jax_log_compiles` "Finished XLA compilation"; the k-sweep counts lowerings. The review repro's final assertions now pass (`e2_repro_after.log`). No wall time was measured.

## Tests added, and how each was shown to fail

- `test_padding_rows_far_from_the_origin_are_not_repaired` (padding file). It decodes the origin arena, then the arena translated by 105 cm, with identical shapes. It asserts that the Local occupancy passes repair 0 rows, that the translated decode lowers 0 programs, and that the result matches the per-electrode reference.
  - With the src change reverted: `assert [58, 28] == [0, 0]`, which is every padding row (128-70 and 128-100) (`tests_before_fix.log`).
- `test_decoding_spike_far_from_all_occupancy_is_repaired` (padding file). One real spike sits where the decoding position is 130 cm (37 bandwidths) from every occupancy sample. It asserts that the spike is repaired, that only real rows are repaired in each pass, and that its value equals a float64 NumPy logsumexp reference (rtol 1e-6; value < -500).
  - Reverted: it failed because padding rows 71..127 were repaired.
  - With the wrong change of masking every row (`n_valid=0`): `assert 31 in array([])` (`tests_wrong_mask_all.log`).
- `test_repairs_of_different_counts_share_compiled_kernels` (tail-density file). It flags 1, 2, 5, 9 and 16 of 45 points, which all pad to index size 16. After the first call it asserts 0 lowerings, and it checks the values against a float64 NumPy reference.
  - With the mask only (scatter reverted): it failed with 17 lowered programs, the first `jit(scatter)` (`tests_mask_only.log`).
- `count_compilations()` counts the `/jax/core/compile/jaxpr_to_mlir_module_duration` event. That event fires on every in-memory cache miss, whether or not the persistent test cache supplies the executable. The helper first jits a fresh lambda and asserts the event fired, so a rename in a newer JAX fails loudly instead of counting nothing.
- Each test passes alone, together, and with `NLD_TEST_JAX_CACHE=0`. The `git status` checks after each wrong-change run showed no change under `src/` beyond the intended edits.

## Validation run last

- `tests/likelihoods/test_clusterless_kde*.py` (8 files): 106 passed.
- The kernel-density files (`test_kde_*.py`, `test_local_kde_log_stability.py`, `test_log_kde_*.py`, `test_marked_kde_blocks.py`, `test_sorted_spikes_kde.py`): 282 passed.
- `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`: 265 passed, untouched.
- `ruff check src/` and `ruff format --check src/` pass, and so does ruff on the three touched test files.
- Numerical invariants: log likelihoods are finite, state probabilities sum to 1, and real-row values are bit-identical.

## Not done / concerns

- Compile counts were measured only on JAX 0.9.0. The tests assert zero new lowerings for calls whose shapes all repeat, which should hold on any version. JAX 0.12's per-shape `jnp.asarray` staging is also keyed by shape. The lowering event name has not been checked on 0.12; the helper's self-check would fail if it changed.
- Out of scope, as the brief says: E6 (the host re-sort of 1-D keys), capping padding with `fine=True`, and the per-electrode Local compile (`clusterless-kde-diffusion.E2`).

## Unrelated observations

- In a wide arena whose data fill only part of it, the occupancy/GPI passes at place-bin centres far from data are legitimately repaired in log space during fit and predict (seen while writing the tests). These are real points, not padding. They are now cheaper to compile across counts after commit 2, but each one still costs a pass over every sample.

## Fix round

Base 67acb28b, new HEAD f3ee910d (one commit: "Count test compilations with one listener registered for the session"). Logs are in `scratch/kde-padding-row-flags/fix_round_*.log`.

### Blocking: `count_compilations` calls `unregister_event_duration_listener`, which JAX 0.6.2 lacks. Fixed.

- Static check of the unpacked wheels in the uv cache: `jax/monitoring.py` exports `unregister_event_duration_listener` only in 0.8.2 and later (0.6.2, 0.7.1 and 0.8.0 do not; 0.8.2, 0.9.x, 0.10.x, 0.11.2 and 0.12.0 do). The lowering event string is in `_src/dispatch.py` on every one of them.
- Reproduced in a scratch venv: Python 3.11 arm64, `uv pip install --resolution lowest-direct -e .`, then `--group test`. Python 3.10 and 3.11 with the floor's scipy 1.15.0 fail on import on this macOS (`_spropack` dlopen: "zero-fill section type"; this is the known macOS 27 wheel problem), so scipy alone was raised to 1.16.3. JAX and jaxlib stayed at 0.6.2. Before (`fix_round_jax062_before.log`): `2 failed`, both `AttributeError: module 'jax.monitoring' has no attribute 'unregister_event_duration_listener'`.
- Fix, as the reviewer suggested: one module-level listener registered at import with `register_event_duration_secs_listener`. The context manager sets and clears a module-level list that the listener appends to. There is no unregister call and no private API. The self-check that a fresh jit lowers is unchanged.
- After, JAX 0.6.2 (`fix_round_jax062_after.log`): the three new tests, `3 passed`.
- The helper can still fail on 0.6.2: with the scatter write-back temporarily reverted to `values.at[index].set(exact[: index.size])`, `test_repairs_of_different_counts_share_compiled_kernels` failed with `Left contains 26 more items, first extra item: 'jit(dynamic_slice)'`. The file was then restored, and `git diff --stat -- src/` was empty.

### Cannot-verify commands

1. JAX 0.6.2: see above. Before the fix: AttributeError, as predicted. After: 3 passed.
2. JAX 0.12.0, which stages a compile per shape in `jnp.asarray`: in an arm64 Python 3.12 scratch venv (`-e .` plus `jax==0.12.0`, package path checked to be this worktree), `pytest tests/likelihoods/test_clusterless_kde_padding.py tests/likelihoods/test_kde_tail_density_ratios.py -k 'padding_rows_far or far_from_all_occupancy or different_counts_share' -p no:cacheprovider` gave `3 passed, 62 deselected` (`fix_round_jax012.log`). The zero-lowering assertions hold on 0.12. I used a scratch venv rather than `uv run --with`, so the project environment was not touched.
3. Order independence, project env, JAX 0.9.0 (`fix_round_order.log`): the shared-kernels test then the padding file gave `27 passed`, and the reverse order also gave `27 passed`.

### Minor: CHANGELOG label `**Fixed (performance):**` and a blank line. Declined.

This round's fix does not touch `CHANGELOG.md`, and the fix-round rule allows a minor fix only as a one-line change in code already being touched. The label reads as deliberate: it follows the `Fixed (changes results)` pattern, and the brief asked for "a performance fix". The counts in the entry match the logs. If the maintainer wants it changed, the fix is to use `**Fixed:**` and to drop the blank line after the entry, so that the "One-off fixes" list stays tight.

### Validation

- The clusterless KDE and kernel-density test files listed under "Validation run last", in the project env: `388 passed` (`fix_round_validation.log`), the same 106 + 282 as before.
- `ruff check src/ tests/likelihoods/conftest.py` and `ruff format --check` on the same paths pass.
- No `src/` change in this round, so golden regression and stored-artifact compatibility were not rerun. Neither file imports `tests.likelihoods.conftest`.
