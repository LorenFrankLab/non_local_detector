Closes #233.

`predict` and `estimate_parameters` built the full (n_time, n_state_bins) filtered and predictive posteriors on the device and held them through the backward pass, even when `return_outputs` did not ask for them; `return_outputs` only chose which reached the results. Now each chunk's predicted rows are released once their state probabilities are taken, and each chunk's filtered rows once the smoother has used them, unless they were requested.

## Changes

- `chunked_filter_smoother` and `chunked_filter_smoother_covariate_dependent` take keyword-only `keep_causal_posterior` and `keep_predictive_posterior` (default True, so direct callers see no change). False returns None for that posterior and does not hold it.
- `predict` and the final EM E-step derive the flags from `return_outputs`. EM's in-loop E-steps keep the posteriors only for stationary transition estimates, the one case that reads them.
- `_predict` takes the same two flags, also defaulting to True. A caller that runs `_predict` repeatedly with precomputed log likelihoods, as in #233, should pass `keep_causal_posterior=False, keep_predictive_posterior=False`.

## Real-data check

j1620210710 epoch 02_r1 (709,321 bins, 514 state bins), breeze A100 GPU 0. Three separate processes per version, alternating main and branch, each fitting and decoding twice. No other process was on the GPU.

| | Peak device memory, main → branch | Decode, first call (s), main → branch | Decode, second call (s) |
|---|---|---|---|
| Sorted KDE (182 units, block_size 300) | 8.01 → 5.34 GiB | 66.5–67.5 → 63.6–66.0 | about 25 for both |
| Clusterless KDE (22 tetrodes) | 8.01 → 5.35 GiB | 149.8–152.5 → 147.8–151.4 | 24–25 for both |

The saving is 2.67 GiB, two posterior-sized arrays. Decode time is unchanged within run-to-run noise.

The branch differs from main by at most 1.2e-5 in state probabilities, and main's own reruns differ by up to 1.0e-5. The most likely position differs in 0–6 bins either way. That is GPU run-to-run noise.

## Tests

- `test_unrequested_posteriors_are_not_held` counts live posterior-sized arrays with `jax.live_arrays()`. It fails on main and passes here.
- At the peak of a CPU decode, the arrays held go from 3, 3.5 and 3.25 posteriors to 2, 1.5 and 1.25, for `n_chunks` 1, 2 and 4.
- Unchunked, the filter's own output (filtered and predicted rows together) still sets the peak. Changing that would likely change float32 results, so this PR leaves it.
- CPU bitwise comparison with main: 43 cases and 290 arrays, none differ.
  - Sorted KDE with stationary and covariate-dependent transitions.
  - Clusterless KDE.
  - `n_chunks` 1, 2 and 3.
  - Every kind of `return_outputs`.
  - EM with transition counts, transition responses and encoding refit.
- `tests/core` plus golden regression: 710 passed. A targeted selection of model, EM and checkpointed tests: 411 passed.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
