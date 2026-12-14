# Batch F report: one outputs set in place of `keep_causal` / `keep_predictive`

Status: DONE_WITH_CONCERNS (one scope call, explained under "Scope decision", needs your agreement)
Branch: `refactor/predict-outputs-set`, from origin/main 8f709198
Commit: `0b83898e` refactor: pass one outputs set instead of keep_* posterior flags

(The harness refused the shared-checkout report path, so this report is in the worktree at the same relative path. It is untracked and not committed.)

## What changed and why

The `keep_causal_posterior` / `keep_predictive_posterior` booleans were passed down through four layers: `predict` → `_posteriors_to_keep` → `_predict` → `chunked_filter_smoother[_covariate_dependent]` → `_chunked_filter_smoother`, and EM's E-steps. Each layer now passes one keyword-only `outputs: Collection[str]` instead.

- `core.py`: a new module constant `_OPTIONAL_POSTERIORS = frozenset({"causal_posterior", "predictive_posterior"})`. `chunked_filter_smoother`, `chunked_filter_smoother_covariate_dependent` and `_chunked_filter_smoother` take `outputs` (default `_OPTIONAL_POSTERIORS`, meaning both posteriors and so every output). The two drivers check only whether each optional posterior's name is in the set and ignore any other name, so callers can hand over the full `_driver_outputs` set. `_chunked_filter_smoother` turns the set into two local booleans at its top; the release logic below is unchanged. The covariate driver used to pass `keep_predictive and not transition_responses`; it now passes `set(outputs) - {"predictive_posterior"}` when `transition_responses` is set.
- `models/base.py`: `_predict(..., outputs=_OPTIONAL_POSTERIORS)` keeps the "every output by default" rule for direct callers. `predict` passes `_driver_outputs(requested_outputs, spatial=True)`, the same set the checkpointed path and `_PosteriorOutputs.requested_results` already use.
- `models/_em.py`: the final E-step passes `_driver_outputs(requested_outputs, spatial=True)`. The in-loop E-step passes `_OPTIONAL_POSTERIORS if counts else ()`.
- `models/_checkpointed.py`: removed `_posteriors_to_keep`, which converted that set back into two flags. It has no callers left.
- `tests/core/test_host_outputs.py`: the "posteriors not kept are None" test is parametrized over `outputs` sets (`{"predictive_posterior"}`, `{"causal_posterior"}`, `set()`) instead of keep_* dicts. It has the same ids and the same assertions.
- `CHANGELOG.md`: rewrote the existing `[Unreleased]` bullet under "Less device memory for posteriors you did not request" (#233). It had documented the keep_* kwargs, which no longer exist, and now documents `outputs`. I added no new entry: the kwargs were never released, and `core` is listed in `docs/internal_modules.txt` (its `__all__` is only `row_slice_aware`).

Public API is unchanged: `predict` / `estimate_parameters` still take `return_outputs`. No public signature changed (`core` is internal).

## Scope decision (the concern)

The brief's mention counts (core.py about 27, checkpointed_inference.py 3) include the `keep_predictive` static argument of the scan kernel `_filter_scan`, which sits next to `keep_rows` and `keep_increments`. That flag is also the only thing behind all 3 checkpointed_inference.py mentions. I **left the scan-kernel flags as they are**, because:

- they are jit static arguments of the shared filter scan body, which chooses which per-row arrays the scan emits. That is a different layer from the posterior-retention plumbing;
- the checkpointed driver, which the brief gives as the model, already works this way: an outputs set at the driver API, from which the kernel flags are derived (`keep_predictive=bool(outputs & {...})`);
- converting only `keep_predictive` to a set while `keep_rows` and `keep_increments` stay booleans would leave the kernel half-converted. Converting all three changes the kernel's output-structure contract and its jit cache keys. Neither is needed to remove the threaded booleans.

After the change, `keep_predictive` remains in `core.py` (the `_filter_scan` definition and its two `_filter_impl` / covariate-impl callers) and in checkpointed_inference.py (3), plus the two local booleans inside `_chunked_filter_smoother`. If you want the kernel converted too, it is a separate, mechanical follow-up.

## Tests

- Targeted set: `tests/core/test_host_outputs.py tests/models/test_return_outputs.py tests/models/test_checkpointed_em.py tests/models/test_checkpointed_prediction.py tests/core/test_hmm_algorithms.py tests/integration/test_chunk_boundary_edge_cases.py tests/models/test_chunk_likelihood_preparation.py tests/transitions/test_discrete_transitions_estimation.py tests/core/test_row_slice_callback.py`: **433 passed, 2 skipped** (215 s). This set includes the #233 device-memory test `test_unrequested_posteriors_are_not_held` (n_chunks 1 and 2), which counts live posterior rows on the device during predict, and the updated "posteriors not kept are None" test (24 cases).
- `tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py`: **265 passed**.
- `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` are all clean.

## Numerical comparison (bitwise against origin/main)

Script: scratchpad `outputs_compare.py`, run once on the branch and once on a detached origin/main worktree with `PYTHONPATH=<main>/src`, after confirming main's `core.py` was the one imported. Data: `make_simulated_data(seed=0, n_neurons=3)`, first 1,500 samples, `NonLocalSortedSpikesDetector` with sorted KDE, CPU float32. Cases:
- `predict` for every `return_outputs` value: None, "all", and all 15 non-empty subsets of {filter, predictive, predictive_posterior, log_likelihood}. Each with stationary and covariate (`DiscreteNonStationaryDiagonal`, formula "1 + speed") transitions, and with `n_chunks` 1 and 3. That is 68 runs, comparing every data variable and the marginal log-likelihood attributes.
- direct `_predict` with its defaults (n_chunks 2), stationary and covariate. Every `_PosteriorOutputs` field is compared, including the causal and predictive posteriors, which are still returned by default.
- `estimate_parameters` (dense, max_iter 3, n_chunks 2) with return_outputs None, "all", ["filter"] and ["predictive_posterior", "log_likelihood"], stationary (counts) and covariate (responses). Results, discrete transitions and initial conditions are compared.

Result: 78 cases, 462 arrays, **0 differ**. Max abs and max rel difference are 0 for every output: bitwise identical, with matching shape and dtype, and None in the same places.

## Lines

72 added, 100 removed (net −28) across 6 files: core.py +47/−47, _checkpointed.py −17, _em.py +3/−7, base.py +14/−15, test_host_outputs.py +7/−13, CHANGELOG +1/−1.

## Skipped / unrelated

- Scan-kernel `keep_rows` / `keep_predictive` / `keep_increments` were left in place; see "Scope decision".
- I noticed nothing unrelated worth flagging.
