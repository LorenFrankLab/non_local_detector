# Speed 2 handoff: don't build or hold unrequested posteriors (#233)

Status: DONE_WITH_CONCERNS (concerns at the end)

- Worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-af79c24d7a36cdc17`
- Branch: `perf/skip-unrequested-posteriors` off `origin/main` 1b0fdcb3 (not pushed)
- Commits:
  - `0a7e2a90` test: unrequested posteriors are not held through the smoother
  - `e9d274f0` perf: don't build or hold posteriors the caller did not request
  - `a801d27b` docs: CHANGELOG for posteriors not held unless requested

(The worktree isolation guard refused writes to the main checkout, so this file is in the session scratchpad. Copy it to
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/docs/plans/module-review-fixes/handoff/speed-2-unrequested-posteriors.md`.)

## What each caller needs, and what changed

| Caller | Reads | Flags passed now |
|---|---|---|
| `_predict_spikes` (`models/base.py`, the dense `predict` path) | `acausal_posterior`, state probabilities, then `requested_results(requested_outputs)` | `_posteriors_to_keep(requested_outputs)`: causal only with `"filter"`, predictive only with `"predictive_posterior"` (`"all"` gives both) |
| EM in-loop E-step (`_em.py::_em_e_step`, dense) | stationary `"counts"`: causal, predictive and acausal posteriors (`estimate_discrete_transition_counts_from_factorized_posteriors`); covariate `"responses"` or no transition estimate: only state probabilities, marginal LL, log likelihoods, `transition_responses` | `keep_* = (transition_statistics == "counts")` |
| EM final E-step (`_em.py::_em_final_e_step`, dense) | `_em_results` reads `acausal_posterior`, `acausal_state_probabilities`, `requested_results(settings.requested_outputs)`; `estimate_parameters` reads `marginal_log_likelihood`, `degenerate_indices`, `log_likelihood` | `_posteriors_to_keep(requested_outputs)` |
| Checkpointed predict / structured EM / final E-step with `result_path` | own driver (`_checkpointed_e_step`, `_predict_checkpointed`), which already takes `outputs` | unchanged |
| Model checking | does not call `_predict` or the dense drivers (grep of `src/`) | unchanged |

`requested_results` reads `causal_posterior` and `predictive_posterior` only when `_driver_outputs` lists them, so passing None for unrequested ones is safe. The new helper `_posteriors_to_keep` (in `models/_checkpointed.py`, next to `_driver_outputs`) derives the flags from that same function, so the two can't disagree.

Core (`src/non_local_detector/core.py`):
- `_chunked_filter_smoother` takes required `keep_causal_posterior` and `keep_predictive_posterior` (the old `keep_predictive_posterior=True` default is gone; only the two drivers call it).
- If the causal posterior is not kept, the filtered chunks are not concatenated. The backward loop `pop()`s each chunk and hands it to the smoother, which donates `filtered_probs` and consumes it. So every filtered chunk is released during the backward pass, before the acausal concatenation. If it is kept, nothing changes: concatenate, then pass a slice copy. `initial` for the last chunk is now `filtered_probs[-1]` rather than `causal_posterior_jax[-1]`. It is the same row and the result is bitwise identical.
- `chunked_filter_smoother` and `chunked_filter_smoother_covariate_dependent` take keyword-only `keep_causal_posterior=True` and `keep_predictive_posterior=True`, so direct callers see no change. In the covariate driver, `transition_responses=True` still drops the predictive posterior, as before. `FilterSmootherResult.causal_posterior` is typed `... | None`, and the docstrings say when it is None.
- `_predict` takes the two flags (default True) and passes them to both drivers.

## Test that fails on main

`tests/models/test_return_outputs.py::test_unrequested_posteriors_are_not_held[1|2]` wraps `core._state_marginals`. That is called once per filtered chunk, once per predicted chunk, and once per smoothed chunk. At each call it counts the rows of live `jax.live_arrays()` (not deleted) shaped `(n_time or chunk_len, n_state_bins)`, minus what was live before the call. It compares default `predict` with `return_outputs=["filter", "predictive_posterior"]`. It doesn't use `"all"`, because `"all"` also caches the log likelihoods on the device, which would muddle the comparison. It asserts:
- the last reading (the backward pass's final chunk, just before the acausal concatenation) is at least 2·n_time rows lower;
- the peak is at least n_time rows lower;
- the acausal posterior, state probabilities and marginal LL are bitwise equal.

On main (test commit `0a7e2a90` with main's src): `assert 6000 <= (6000 - 2*2000)` (n_chunks=1) and `assert 7000 <= (7000 - 2*2000)` (n_chunks=2). Both fail.

`tests/core/test_host_outputs.py::test_posteriors_not_kept_are_none_and_the_rest_unchanged` has 24 cases: {no-causal, no-predictive, neither} × {stationary, covariate} × n_chunks {1, 3} × host_outputs {True, False}. A posterior that isn't kept comes back None, and every other field is bitwise equal to the default call. On main these fail with a TypeError (unknown keyword).

Readings on the branch, in posteriors (rows / n_time), from the 2,000-bin sorted KDE decode, 32 interior state bins, log likelihoods not cached (`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/rows_probe.py`):

| n_chunks | default (branch) peak / last | filter+predictive_posterior (= main default) peak / last |
|---|---|---|
| 1 | 2.0 / 1.0 | 3.0 / 3.0 |
| 2 | 1.5 / 1.0 | 3.5 / 3.5 |
| 4 | 1.25 / 1.0 | 3.25 / 3.25 |

On main, default `predict` gave exactly the requested-path readings (`[2,2,3]` and `[1,1,2,2,3,3.5]` posteriors). With the log likelihoods cached, every reading has one more posterior-sized array (the cached LL) in both modes.

## Bitwise comparison with main (item 4)

`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/bitwise_outputs.py` was recorded on main's src, before the src change, to `scratchpad/main.pkl`, and on the branch to `scratchpad/branch.pkl`. It was compared with `scratchpad/compare.py` using `np.array_equal`, NaN-aware, plus a dtype and shape check. Cases:
- Sorted KDE NonLocal, stationary: predict × return_outputs {None, filter, predictive, predictive_posterior, all, [filter, predictive_posterior]} × n_chunks {1, 3}.
- Sorted KDE NonLocal with `DiscreteNonStationaryDiagonal("1 + speed")`, nonzero speed coefficients: the same grid, on the covariate driver.
- Clusterless KDE NonLocal (2 tetrodes, 11,666 bins), stationary: {None, filter, all} × n_chunks {1, 2}.
- EM stationary (counts): max_iter=3 × {None, all} × n_chunks {1, 2} × transition_representation {dense, auto}.
- EM covariate (responses): max_iter=2, dense, {None, all} × n_chunks {1, 2}.
- EM with `estimate_encoding_model=True`, max_iter=2.

Each case recorded every data variable, the numeric attrs (marginal LLs, EM objective traces), and for EM the fitted `discrete_state_transitions_`, `initial_conditions_` and coefficients.

Result: 43 cases, 290 arrays, 0 differ.

## Commands and results

- `uv sync`; `non_local_detector.__file__` points into the worktree.
- `uv run --no-sync pytest tests/core/ tests/test_golden_regression.py -q`: 710 passed, 1 skipped (2:08). Golden regression unchanged.
- `uv run --no-sync pytest` on `tests/models/test_return_outputs.py`, `test_result_schema.py`, `test_checkpointed_prediction.py`, `test_checkpointed_em.py`, `test_em_predict_consistency.py`, `test_em_monotonicity.py`, `test_em_diagnostics.py`, `test_em_transition_recovery.py`, `test_predict_covariate_transitions.py`, `test_chunk_likelihood_preparation.py`, `test_decode_leaves_detector_unchanged.py`, `test_stored_log_likelihood_invalidation.py`, `test_encoding_update_local_observations.py`, plus `tests/integration/test_chunk_boundary_edge_cases.py` and `tests/test_posterior_properties.py`: 411 passed, 4 skipped (5:44).
- `uv run --no-sync ruff check src/ tests/`, `ruff format --check src/ tests/`, `mypy` (strict): all clean.
- The full suite was not run, per the machine limits.

## Concerns / not verified

1. **The unchunked peak is still two posteriors.** `_filter_impl`'s scan stacks the predicted rows as an output, so with `n_chunks=1` the filter itself returns full (n_time, n_state_bins) filtered and predicted arrays at once. The predictive rows are dropped right after their state probabilities, but that transient sets the peak (2.0 vs 3.0 above). Removing it means computing the predictive state marginals inside the filter scan, which changes `_filter_impl` and very likely the float32 bits of `predictive_state_probabilities`. I left that out of this item. It matters on GPU for the #233 case only if the forward transient, not the backward hold, is what OOMs.
2. **Measured on CPU only, with live-array counts.** CPU gives no allocator peak, and these counts don't include XLA scratch. GPU timing and memory checks are the orchestrator's next step. On GPU the donation of the popped chunk depends on XLA reusing the buffer for the smoother's output. If it can't, JAX warns and the `del filtered_probs` still frees the chunk after the call, so memory is no worse than main's slice copy.
3. Setting `keep_predictive_posterior=True` together with `transition_responses=True` in the covariate driver still gives None for the predictive posterior. That keeps the old behaviour, and the docstring says so. It is not an error.
4. The handoff could not be written to the main checkout (isolation guard); it is in the scratchpad, which a reboot clears.
