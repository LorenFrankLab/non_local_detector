# Handoff: PR #345 and the dense stationary counts follow-up

## Goal

1. Land PR #345, `perf(core): covariate transition statistics from the smoother's backward product` (branch `perf/covariate-pair-statistics`).
2. Then open a stacked PR (branch `perf/stationary-counts-from-smoother`, base `perf/covariate-pair-statistics`). Eric asked for it with: "dense stationary EM's count estimator, which has the same sum defect, and the shared product for the dense stationary path with statistics … do this in a new pr".

## Current state

### PR #345

- The fixes, the description rewrite and the /simplify cleanup were all pushed earlier today; the GitHub head is `eac99896`.
- GitHub reports the PR as CONFLICTING with main (main at `9eaf0c42`, after #350, #343 and #340), so **no CI has run on it**.
- A local merge, `3f86f322` "Merge main into perf/covariate-pair-statistics", resolves the conflict. Only CHANGELOG.md conflicted, resolved by keeping both: this branch's section first, then main's two probe-mixture sections.
- Checked after the merge: `tests/core` plus golden regression (not slow), 848 passed and 1 skipped; ruff check and format clean.
- **Pushed 2026-12-15 with Eric's approval.** GitHub head `3f86f322`; the PR is MERGEABLE and CI started (run 49648269194).

### Stationary counts follow-up

- WIP commit `e06904bc` on `perf/stationary-counts-from-smoother`, parent `eac99896`. Local only, not on GitHub.
- It is a prototype of "option (b)": the dense stationary E-step takes the smoother's per-row transition statistics (`transition_responses=True`, as covariate EM does) and sums them into counts with `_stationary_counts_from_responses` in `models/_em.py`. It no longer keeps the causal and predictive posteriors and no longer calls `estimate_discrete_transition_counts_from_factorized_posteriors`.
- `_StationaryTransition.backward_and_pairs` in `core.py` shares one product (`T @ (one_hot*values).T`, summed for the backward vector).
- Nothing is uncommitted. The worktree is on the Mac only; the same source tree is on breeze as `/cumulus/edeno/pr345_review/statproto`.

## Measurements so far

Real recording: `/cumulus/edeno/nld-cov-em-compare/data/j16_02_r1_sorted.pkl`, sorted spikes, 709,321 rows, 514 state bins, dense, 6 iterations, A100.

| Version | JAX | Steady E-step | Peak device memory |
|---|---|---|---|
| #345 head (estimator) | 0.9.0 | 18.3–19.6 s | 6.61 GiB |
| (b), shared product | 0.9.0 | 22.27–22.30 s | 4.10 GiB |
| (b), separate products | 0.9.0 | 19.78–19.94 s | 4.08 GiB |
| #345 head (estimator) | 0.12.1 | 20.16–20.32 s | 6.80 GiB |
| (b), shared product | 0.12.1 | 22.17–23.55 s | 4.23 GiB |
| (b), separate products | 0.12.1 | 20.41–21.41 s | 4.21 GiB |

- The separate-products rows were measured while breeze's load was 10–20, so they are noisy.
- In every run the most probable state is identical in every bin. State probabilities differ by up to 3.3e-6 and transitions by up to 6.2e-8, which is the size of the difference between two runs of the head.
- Count totals: the estimator gives 709,319.83–709,320.14, and (b) gives 709,320.007–709,320.07. The expected total is 709,320.

Smoother with statistics, by product form (µs per bin; `scripts/time_shared_forms.py`):

| Device | JAX | Bins | Separate | Shared | Stacked |
|---|---|---|---|---|---|
| A100 | 0.9.0 | 514 | 12.3 | 14.3 | 14.9 |
| A100 | 0.9.0 | 2,452 | 36.5 | 57.4 | 57.6 |
| A100 | 0.12.1 | 514 | 11.5 | 13.1 | 13.9 |
| A100 | 0.12.1 | 2,452 | 26.5 | 46.9 | 47.5 |
| x86 CPU | 0.9.0 | 514 | 153 | 118 | 129 |
| x86 CPU | 0.9.0 | 2,452 | 792 | 597 | 774 |
| x86 CPU | 0.12.1 | 514 | 182 | 53 | 76 |
| x86 CPU | 0.12.1 | 2,452 | 766 | 547 | 721 |
| Mac CPU | 0.9.0 | 514 | 50–52 | 29–31 | 40–41 |
| Mac CPU | 0.9.0 | 2,452 | 374–450 | 269–321 | 361–365 |

- "Stacked" is one product with the ratio as a fifth column.
- Each x86 row is a single process run at load 17; compare forms within a row, not across rows.

Why the forms differ, from the compiled HLO (`scripts/hlo_forms.py`, output in `/cumulus/edeno/pr345_review/hlo_gpu_0.9.0/` and `hlo_gpu_0.12.1/`):

- **GPU:** XLA unrolls the scan eight steps at a time.
  - **Separate:** only the backward matrix-vector product feeds the carry, so the pair products come off the sequential chain. They are batched into one cuBLAS call, output (2452, 32), per eight steps.
  - **Shared:** the per-target product feeds the carry, so it stays one narrow (2452, 4) cuBLAS call per step: sixteen sequential calls in the module.
- **CPU:**
  - **Separate:** three passes over T per step (the smoother's recomputed prediction, the backward, the per-target product).
  - **Shared:** two passes.
- **So the form should follow the device** (accelerator: separate; CPU: shared), the same kind of branch as `_state_pair_sums`.

Parts of the E-step on the A100 (µs per bin, 514 bins, JAX 0.9.0):

| Part | Time |
|---|---|
| Plain smoother | 10.0 |
| Smoother with statistics, separate products | 12.4 |
| Filter keeping predicted rows | 12.9 |
| Filter alone | 12.7 |
| Estimator | 0.18 |

So (b) is inherently a little slower on the GPU, because its statistics are computed inside the scan, while the estimator does one batched contraction afterwards. It is also 38% lighter on device memory.

## Running job

**breeze, tmux `pr345_cpuem`:** dense stationary EM on the x86 CPU (cores 80–83, nice 19), 3 iterations, JAX 0.12.1 then 0.9.0, the #345 head (`simp`) against (b) with the shared product (`statproto`).

- **Output:** `/cumulus/edeno/pr345_review/cpu_em/`: `cpu_<jax>_<tree>.log` and `.npz`, plus `progress.log`.
- **Runner:** `/cumulus/edeno/pr345_review/run_cpu_em.sh`.
- **Finished when** `cpu_em/ALL_DONE` exists, or the tmux session is gone.
- **When it finishes, check** that each log has a `SUMMARY` line with no traceback. Compare `e_step_seconds` (ignore the first iteration, which compiles), the base against new for each JAX version, and the count totals.
- **This answers:** is (b) slower on CPU on real data? The component timings predicted about +24% at 514 bins (Mac: the head's filter, smoother and estimator total 36.7 µs/bin, (b) 45.5 µs/bin), and no change at 2,452.

All the other breeze runs are finished: `statem/`, `statsep_em/`, `components/`, `forms/`, `forms2/`.

## Next steps, in order

1. Get Eric's decision on (b) versus fixing the estimator (below).
2. **If (b):**
   - Make `_StationaryTransition.backward_and_pairs` follow the device: separate products on an accelerator, shared on CPU.
   - Write failing tests first (scientific-tdd): the dense stationary EM counts sum to n_time − 1 on the three-bin subnormal case and on the large-jump case (`tests/core/test_smoother_statistics_sum.py` has both inputs); a declared state without bins gets zero counts.
   - Delete the estimator and its helpers in `discrete_state_transitions.py`: `estimate_discrete_transition_counts_from_factorized_posteriors`, `_stationary_counts`, `_stationary_counts_block`, `_blocked_contraction`, `_aggregate_xi_by_state_jax`, `_safe_ratio_jax`, `_PAIR_SUM_BLOCK_BYTES`, `_CONTRACTION_SUB_ROWS`, the `_validate_*` shape helpers, `_n_states_from_state_ind` and `_host_or_device`. Keep `_log2_max_ratio`, which `core.py` also uses.
   - Delete the `interior_state_ind` and `interior_continuous_transition` EM settings in `models/_em.py`.
   - Rewrite the tests that use them: `tests/_transition_statistics.py` (`expanded_counts`), `tests/core/test_host_outputs.py:109`, and `tests/transitions/test_discrete_transitions_estimation.py` (about 21 references).
   - Revisit `_DENSE_EM_WORKING_ARRAYS = 8`, add a CHANGELOG entry, run golden regression and numerical validation, check on CPU and A100 under JAX 0.9.0 and 0.12.1, and redo the real-recording EM timing.
3. **If the estimator is fixed instead:**
   - The counts need each row divided by its own total.
   - The smoother's normaliser does not carry over cleanly: the smoother recomputes its own prediction, and on a non-finite pass it reruns with scaled ratios.
   - A self-contained fix costs one more batched product over rows inside the estimator, and must respect its per-column overflow scaling.
4. Separately, the stationary shared product could also speed up checkpointed EM on CPU; measure it there.

## Decisions waiting on Eric

1. (Done: Eric approved pushing `3f86f322`; it is pushed.) Read #345's CI results, including each red job's FAILED list.
2. **Smoother counts (b), or fix the estimator?**
   - (b): GPU E-step about 1–8% slower on the real recording, 38% less device memory, statistics that sum to one by construction, one statistics path for every EM variant, and the estimator code deleted.
   - Fix the estimator: keeps the current speed and memory, but makes the estimator more complex.
   - The CPU cost of (b) is pending `pr345_cpuem`.
3. **Tolerance sign-off for #345's tests** (still open): sums at atol 1e-6 and 1e-5, rtol 1e-6 against float64.
4. #345 needs an Ubuntu CI job before merging, because it changes numeric results.

## Gotchas

- **jit trace cache:** `jax.jit(f)` called again on the same function object reuses that function's trace. Monkeypatching a method and re-wrapping `core._smoother_scan` times the first form every time. Define a new function per form (as `time_shared_forms.py` now does). For that reason, the `smoother_product` column in `components/components.jsonl` is invalid.
- **Breeze A100 noise:** runs at load above 15 vary by up to ±7% in E-step time. The first `statem` run on GPU 6 gave 19.81 s against 18.3 s for the later two. Keep more than one process per tree.
- **Known failing test:** the A100 has one known failing exact float32 test, which fails on main too.
