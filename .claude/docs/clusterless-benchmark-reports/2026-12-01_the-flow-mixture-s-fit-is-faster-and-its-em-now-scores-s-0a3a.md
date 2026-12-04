# the-flow-mixture-s-fit-is-faster-and-its-em-now-scores-s-0a3a

Agent report recovered from the session transcript (agent `a0a3a227a7269bb0d`). 1 message(s), 2026-12-01 14:17 to 2026-12-01 14:17 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 14:17 UTC)**

## Summary

The flow mixture's fit is faster and its EM now scores spikes with the background. The work is in 6 local commits on `feat/clusterless-flow-mixture`, which is now 8 ahead of origin. Nothing is pushed. ruff check, ruff format --check and strict mypy are clean. The targeted tests pass: 751 across the flow mixture file (now 30 tests), `test_algorithm_contract.py`, `test_eigenmode_rate_basis.py` and `tests/model_format`. GPU speed is not measured yet; that is for your run.

## Commits (worktree `/Users/edeno/Documents/GitHub/non_local_detector/.worktrees/clusterless-flow-mixture`)
1. `dab34eec` **perf: initial mixtures fitted on one thread pool.** Every electrode's and fold's initial fits now share one pool (`_map_in_threads` from the probe mixture, with single-threaded BLAS). Before, each electrode had its own pool and ran without a BLAS limit. Fold construction moved to a module-level `_fold_training_spikes`.
2. `cab15c92` **perf: E-step on the device.**
   - Each fold uploads its standardized marks and position cells once, in padded float32 blocks of up to 4096 spikes.
   - One jitted kernel per block (`_e_step_block_jax`) runs the flow, scores the latent mixture with the same Woodbury density prediction uses, and returns `z`, both sides' responsibilities and the log intensities.
   - Every block is dispatched before any result is read. Log intensities are summed in float64 on the host, and Layer 0's log Jacobian is added there in float64.
   - This covers every E-step: training, validation scores, the training score and the final polish.
   - Removed `_e_step_latent_split`, `_evaluate_flow_batched` and `_evaluate_flow_block_jax`.
3. `3a7b6635` **perf: device full-covariance M-step on accelerators only.** It reuses the probe mixture's `_full_moments_device` on `z / sqrt(min_latent_var)`. Eigenvalues are clamped at 1, components without responsibility mass are kept, and block counts are padded to a power of two. It runs only when the spikes are on an accelerator and the covariance is full. On CPU it was slower than the host M-step (0.15–0.16 s vs 0.14–0.20 s per step at 50k × 30, K=64), so CPU and low-rank fits keep the float64 host M-step.
4. `71ed8cbf` **fix: background in EM** (its own commit and test).
5. `9ebc0380` **perf: soft cell counts as one sparse product per side**, replacing a per-component bincount loop. 5–8 ms instead of 37–42 ms per call; counts within 4.4e-16 relative. On the GPU host this phase took 13.8 s.
6. `b2ad8c2c` CHANGELOG bullets in #272's flow entry.

## Equivalence
- **Unit tests against float64 references:**
  - Device E-step, nonlinear local flow with whitening, 4996 spikes over 2 blocks: `z` 7.5e-6 (scale 5.7), responsibilities 4.7e-6, log intensities 1.8e-5 (6.7e-7 relative).
  - Device M-step at 50k × 30, K=64: means 1.3e-6 (scale 11.7), covariances 1.9e-6. In the unit test the variance floor binds along one direction, and the component without responsibility mass is bitwise unchanged.
  - Pooled initial fits are bitwise equal to each fit run alone.
- **Whole simulated fits against the original code:**
  - Pooled initial fits: bitwise identical on all 4 configurations.
  - After the device E-step (and with the device M-step forced on CPU): training traces within 6.7e-8 relative. The run used for the CHANGELOG (3 × 30 channels × 43–50k spikes, K=64, measured noise, local flow, 3 EM iterations, 4 validation folds) had validation traces within 9.1e-7, the same chosen iterations, final means within 6.3e-6 and log rate maps within 2.8e-5.
  - Each E-step's own float32 error is at most about 0.04 nats per fold side (≤1.3e-5 per spike). Larger end-of-trace differences (one validation value 2.9 nats, 9e-7 relative) come from the EM path drifting apart as rounding differences accumulate over iterations.
  - Repeat fits are identical.
- **Invariants:** weights sum to 1, `basis_variances` ≥ 1, the basis is orthonormal to 3e-15, rate maps and traces are finite.
- `test_golden_regression.py` does not cover this model, so I did not run it.

## CPU timing
18-core arm64, alternating runs, 3 each, with load average 10–11 from other jobs. Fit on the realistic-shape simulation:
- Before: 95.2, 104.3, 116.2 s.
- After: 75.2, 95.1, 91.7 s.

By phase:
- Flow evaluation plus host E-step went from 51–60 s to 40–45 s for the fused device E-step.
- Cell counts went from 2.3 s to 0.4 s.
- The pooled initial fits take 20–33 s of wall time and are sensitive to machine load.

The main gains should show on GPU, where the host E-step and M-step were 142 s and 114 s of the 366 s fit.

## Background term
Prediction does add `LOG_RATE_EPS_HZ + log q(m)` (from the detector's `mark_reference`). The flow EM used it only in its validation score. It now uses it everywhere in the fit:
- in the E-step (responsibilities sum to the signal's share, a non-finite signal counts as none, and a spike with no finite intensity raises `ValidationError`);
- in the training score;
- in the iteration-0 position-free responsibilities (mean rate × density against the background, as the probe mixture does);
- in the joint flow loss.

The reference is `fit_mark_reference` on each fold's training marks at `mark_reference_scale`; it replaces `_fold_mark_reference`, which used the same formula. On simulated data with no outlier spikes the effect is at rounding level (≤6.3e-8 relative), with the same chosen iterations.

## Needs a decision or GPU measurement
- **Background in the joint flow loss.** The task named only the E-step; I added it to the flow loss too so the flow step maximizes the same objective, which means a spike the background explains gives the flow no gradient. The `"marginal"` objective stays the pure mark density with no background. Say if you want the flow-loss part dropped.
- **GPU run.** Please check fit time, peak device memory, and that the device M-step path triggers (`on_accelerator` uses the spikes' `.devices()`, as the probe mixture does). The branch is self-contained.
- **Host memory.** Every electrode's fold spikes (marks plus standardized marks, float64) are now held at once for the pooled initial fits. I estimate about 2.5 GB for full RS58; not measured.
- **New dependency between likelihood modules.** The flow module now imports two private helpers, `_map_in_threads` and `_full_moments_device`, from `clusterless_probe_mixture`.

Scratch scripts and outputs (simulator, fit runner, comparisons, alternating log) are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/`; the timing log is `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/out/alternate.log`.
