Structured EM recomputed the likelihood in every E-step, even when the encoding model is fixed and the rows can't change. It also copied every chunk's filtered rows to the host in the forward pass and back in the backward pass. This PR keeps both sets of rows, on the device when they fit:

- **Likelihood reuse:** with `estimate_encoding_model=False` (the default), each chunk's likelihood is evaluated in the first E-step only. Later E-steps, the final one included, read the kept rows. An encoding refit discards them, as it discards dense EM's rows.
- **One placement rule for all kept rows:** structured EM's likelihood rows, and the replay rows of every E-step and of `predict(inference_mode="checkpointed")`, go on the device while JAX reports free memory beyond a workspace reserve. The reserve is eight chunks of rows or a quarter of the device limit, whichever is larger. Rows that don't fit go to host memory within `replay_cache_bytes`; anything left over is recomputed, as before. On CPU, rows stay in host memory.
- **`replay_cache_bytes`:** a positive value caps host memory only. `replay_cache_bytes=0` keeps no rows anywhere, device included.

The review finding is models-support.E1 in the 2026-11-19 module review.

## Real data

j1620210710 epoch 02_r1, 709,321 bins, 2-D at 2 cm, run on an A100. `"auto"` picks structured EM here: 3,298 interior state bins in 35 chunks of 20,348 rows. The encoding model was fixed and `max_iter=3`. Main 95479de3 and this branch ran in three alternating processes each; the CPU load average had a median of 5.5.

| EM | main | this PR | this PR, host memory only |
|---|---|---|---|
| sorted KDE (182 units, `block_size=300`) | 276.3, 289.0, 308.9 s | 252.6, 256.5, 267.9 s | 285.1, 284.7 s |
| clusterless KDE | 367.4, 378.4, 378.5 s | 315.7, 330.3, 332.4 s | 353.7, 350.3 s |
| likelihood evaluations per E-step | 35, 35, 35, 35 | 35, 0, 0, 0 | — |
| peak device memory | 1.3 GiB | 18.3 GiB | 1.5 GiB |

- **Speed:** the median EM time is 11% lower for sorted and 13% lower for clusterless.
- **Where the gain comes from:** with host memory only, the two row sets (2 × 9.36 GB) don't both fit the 16 GiB default. The likelihood rows are placed first and push some filtered rows out, so most of the gain needs the device.
- **E-step times:** in an instrumented run of this branch, the E-steps after the first took 48 s (sorted) and 47 s (clusterless). On main, a separate earlier instrumented run took 52 s and 58 s.
- **Accuracy:** state probabilities differ from main by at most 3.1e-6 (sorted) and 1.3e-5 (clusterless). Main against itself differs by up to 3.0e-6 and 6.4e-6. No bin changes its most likely state.

| checkpointed predict, sorted KDE, second call | main | this PR | this PR, `replay_cache_bytes=0` |
|---|---|---|---|
| 1-D | 44.1, 40.3 s | 46.1, 40.3 s | — |
| 2-D | 50.3, 50.7 s | 48.5, 47.8 s | 73.6 s (likelihood evaluated twice) |
| 2-D peak device memory | 1.0 GiB | 9.5 GiB | 1.3 GiB |
| 2-D host RSS | 10.6 GB | 2.1 GB | 1.7 GB |

The 2-D predict state probabilities differ from main by at most 3.2e-6, with no changes of most likely state.

## Shared GPUs

JAX's memory stats don't see memory other processes hold. On breeze, with another process holding about 40 GB of an A100, a new process still reported a 59.44 GB limit and 0 bytes in use, with preallocation on or off. So on a shared GPU this branch can place rows where there is no room. The docs and the `replay_cache_bytes` docstrings say so, and name `replay_cache_bytes=0` or `XLA_PYTHON_CLIENT_MEM_FRACTION` as the way to avoid it.

## Tests

- **Counts:** structured EM with a fixed encoding model evaluates each chunk's likelihood once; with encoding refits, it re-evaluates after every refit.
- **Placement:** budgets shrink to force each placement: device, host, split and recomputed, plus `replay_cache_bytes=0`. Fake memory stats cover the device budget's arithmetic, a two-CPU-device subprocess checks that the budget reads the default device, and a test makes the final E-step raise and checks the kept rows are released.
- **CPU results vs main:** 944 arrays are bitwise equal to main, over 28 cases on a simulated 1-D grid and a 2-D grid, sorted and clusterless. They include state probabilities, marginal log likelihood, EM objectives and fitted transitions, with stationary ("counts") and covariate ("responses") transitions, and the checkpointed predict outputs.
- **Golden regression and stored-artifact compatibility tests:** pass unchanged.

## Not in this PR

Dense EM with `n_chunks > 1` still re-evaluates the likelihood every E-step.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
