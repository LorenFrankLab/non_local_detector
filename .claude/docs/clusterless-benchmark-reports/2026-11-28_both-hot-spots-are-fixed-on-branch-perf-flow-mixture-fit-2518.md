# both-hot-spots-are-fixed-on-branch-perf-flow-mixture-fit-2518

Agent report recovered from the session transcript (agent `a25186e6f0e7a82bf`). 1 message(s), 2026-11-28 13:36 to 2026-11-28 13:36 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-28 13:36 UTC)**

## Summary

Both hot spots are fixed on branch `perf/flow-mixture-fit-speed` in the worktree `/Users/edeno/Documents/GitHub/nld-flow-speed`, which branches from `1a908bf6`. There are two local commits; nothing is pushed and no PR is open. On a realistic synthetic electrode the fit takes **84 s instead of 125–130 s on CPU (about 1.5x)**. The EM iteration choice is unchanged and the predicted log likelihoods are bit-identical to the PR head.

Change 2 is not the shared initialization you suggested. The code shows that reusing one initialization would leak validation spikes, so I did something else that gives exactly the same result (details below).

### Commits
- `f9fe32a0` perf: evaluate the flow mixture's host latent density with matrix products
- `c7c626d2` perf: fit the flow mixture's initial mixtures concurrently

### Change 1: E-step / scoring density
`_latent_woodbury_log_density_f64` now computes the Mahalanobis term as `|delta|^2 + sum p^2 (1/lam - 1)`, using `|delta|^2 = |z|^2 - 2 z·mu + |mu|^2` and `p = z_std @ B_flat - mu_std·B`. Each 1024-spike block is two BLAS matrix products. It stays float64, keeps the same blocks and outputs, and is exact algebra because the stored basis comes from `eigh` and is orthonormal.

**Equivalence against `1a908bf6`.** Run on three datasets: a small 3-electrode rank-4 set, a small 2-electrode full-covariance set, and the realistic electrode.

| Quantity | Result |
|---|---|
| Chosen EM iterations | identical: [9,7,8], [1,1], [15] |
| Predicted LL, local and non-local | bit-identical on all three datasets |
| Rate coefficients and log rate maps | bit-identical |
| Component log densities | max abs 3.8e-11 nats, rel 2.7e-14 (full covariance: rel 3.7e-13) |
| Fitted mixture parameters | max rel 7e-12 (basis), 1e-14 otherwise |
| Train LL trace | max rel 4e-16 |
| Validation LL trace (realistic) | ≤1e-9 abs through iteration 28; 2.3e-4 nats (rel 1e-10) at iterations 29–30 |

The late validation-trace difference has the pattern of float32 flow-optimizer divergence (an ulp flip), but I did not trace it to a specific step. It does not affect the choice: the best iteration leads the runner-up by 0.95 nats.

**Cancellation, quantified.** I compared both forms against a 60-digit Decimal reference on 40 density calls recorded during the real fit.
- Realistic inputs: worst error 3.2e-12 nats with the new form, 1.8e-12 with the old one.
- Stress case, full-rank components at a 1e-6 noise floor with centred data (|z_std| about 2e4, lam about 1e6): error 1.7e-7 nats.
- Unrealistic case, data offset far from the origin (|z_std| about 5e5): up to 1.5e-4 nats. Layer 0 centres the marks, so this should not occur in practice.

**Alternative if you'd rather avoid the expansion:** compute `|delta|^2` directly and keep the matrix products for the projections. Per call that is 7x faster instead of 27x (rank 4, 26.7k spikes), roughly 2–3 s more per electrode fit on CPU.

### Change 2: initialization
- **What the code does:** every fold's initialization uses only that fold's training spikes. Each fold also fits its own Layer 0 standardization (so the coordinates differ between folds) and uses its own seed (`base_seed*1009 + electrode*37 + fold_idx`).
- **Why the shared fit doesn't work:** reusing the full-data initialization would leak validation spikes into each fold. With blocked folds the training sets have no spikes in common, so no single leak-free initialization exists either.
- **What I did instead:** the 5 fits per electrode are independent, so they now run concurrently in threads (NumPy releases the GIL). This required splitting the fold setup out of `_build_fold_state` into `_fold_training_spikes`, `_initial_mixture` and a new `_FoldTrainingSpikes` NamedTuple. Seeds and the order of random draws are unchanged.
- **Result:** the fit is bit-identical (all 24 compared quantities). The phase takes 10.4 s instead of 18.7–19.5 s (1.8x).
- **Thread limits:** only the NumPy/scikit-learn fit runs in the worker threads; JAX work stays on the calling thread, so scoped JAX settings still apply. A caller's `sklearn.config_context` would not carry into the threads, and on many-core nodes the threads could compete with BLAS's own threads.
- **Faster options that change results (your call):** a smaller initialization subsample than `max_spikes=20000`, lower `max_iter`/looser `tol`, or a cheaper k-means-style start that FA-EM then refines. All are leak-free. On real data a GMM fit takes about 18 s per call versus 3.7 s on my synthetic data, so the real gain from threading is unmeasured.

### Timing
Realistic synthetic electrode: 22,663 spikes, D=31, K=32, rank 4, default settings except `em_patience=30` so all 30 inner-validation iterations run, as in the RS58 profile. 15 iterations were chosen. CPU, two alternating runs each:

| Phase | Before | After |
|---|---|---|
| Fit wall time | 125.1 / 129.7 s | 83.7 / 83.7 s |
| Latent density (3611 block calls) | 36.8 / 38.0 s | 2.2 / 2.2 s |
| E-step and scoring passes (276 calls) | 40.2 / 41.5 s | 5.1 / 5.0 s |
| Initial mixtures (5 fits), wall time | 18.7 / 19.5 s | 10.4 / 10.4 s |
| Flow optimizer steps | 28.7 / 30.1 s | 30.3 / 30.3 s |
| Flow evaluation | 27.2 / 27.8 s | 28.3 / 28.7 s |
| Mark M-step | 5.7 / 5.9 s | 5.7 / 5.4 s |

Flow steps and evaluation, now the largest phases, run on CPU here; on GPU they were about 18 s in your RS58 profile.

### Checks
- `tests/likelihoods/test_clusterless_flow_mixture.py`: 25 passed.
- `tests/test_golden_regression.py`: 4 passed.
- `tests/likelihoods/test_algorithm_contract.py -k flow`: 12 passed.
- `ruff check`, `ruff format --check` and strict `mypy` are clean.

### Files
Changed: `/Users/edeno/Documents/GitHub/nld-flow-speed/src/non_local_detector/likelihoods/clusterless_flow_mixture.py`

Scripts (scratchpad; it can be wiped on reboot):
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/flow_fit_harness.py` (fit with per-phase timers)
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/compare_fits.py` (equivalence comparison)
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/density_accuracy.py` (60-digit error check)
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/woodbury_forms.py` (benchmark of the density forms)
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/gmm_threads.py` (threaded GMM test)
- `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/alt_timing.sh` (alternating before/after timing)
