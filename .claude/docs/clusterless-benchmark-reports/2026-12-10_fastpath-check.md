# Full-rank E-step fast path usage (2026-12-10)

## Fast path after EM iteration 0 (PR #317, origin/main a5281710 / cefc2b51)

**Short answer:** yes, on GPU the fast path is effectively dead after iteration 0. The float32 device eigh in the M-step returns bases that miss the 1e-6 orthonormality check on every electrode. Every E-step after the first device M-step uses the Woodbury form. SQUAREM is a partial exception: its extrapolated points are rebuilt with a float64 eigh, so those E-steps do take the fast path.

I changed no package or repo code. I instrumented by monkeypatching, on a `git archive` snapshot of origin/main. The runs were on breeze, using GPU 3 through `gpulock_breeze`, in tmux `fastpath_check`, with the venv `clusterless_high_d/.venv` (JAX 0.7.2). There were three runs: a smoke run, the default fit and the new-defaults fit. They used about 17 GPU-minutes in total, and the lock has been released.

**The check** is in `_e_step_electrode`. The fast path runs only when `all_full_support`, `tail_df is None`, `basis_rank == n_channels` and `np.allclose(einsum("kcr,kcs->krs", B, B), I, rtol=0, atol=1e-6)` all hold. One component over the limit sends the whole electrode to Woodbury. My copy of the gate agreed with the path actually compiled into `_e_step_blocks` on every call: 0 mismatches in 9,999 calls (default fit) and 1,628 calls (new defaults).

### 1. Which path runs, per iteration and electrode
- **Iteration 0:** fast on all 11 electrodes, in every run (full run, each validation run, and the held-out validation E-steps). These bases come from a float64 eigh and are off by at most 3.8e-15.
- **Default fit (plain EM, 100 iterations, 4 validation runs):** after the first device M-step, every E-step is Woodbury. That is 9,900 of 9,999 calls (5,500 training, 4,400 held-out validation); only the 99 iteration-0 calls were fast.
- **New defaults (SQUAREM, 1 validation run, 60 iterations; stopped at 21 cycles):**
  - E-steps after a device M-step are Woodbury: 1,166 calls.
  - E-steps at SQUAREM-extrapolated points are fast: 429 calls. These mixtures come from `_vector_to_mixture`, which uses a float64 eigh.
  - So about 30% of training E-steps are fast. All held-out validation E-steps after iteration 0 are slow, because `evaluate` runs after a device M-step.
- **CPU-only fits:** the host M-step uses a float64 eigh, so the fast path should pass there. I inferred this from the code and did not run it.

### 2. How far from orthonormal the bases are
Per component, max |BᵀB − I|, over all components and calls:

| Basis source | Median | p99 | Max | Components > 1e-6 |
|---|---|---|---|---|
| Device float32 M-step (both fits) | 2.2e-6 | 3.2e-6 | 4.7e-6 | 99.8% |
| Float64 eigh (initial or SQUAREM vector) | 1.7e-15 | 3e-15 | 5e-15 | 0 |

Every electrode in every device M-step has many components over 1e-6: 702–704 of the 704 components per E-step.

### 3. Where the error comes from, and what can be achieved
The source is the batched float32 `jnp.linalg.eigh` on the GPU, inside `_full_moments_device`:
- The marks are already whitened and `noise_variance` is 1, so no whitening step is involved.
- `_mark_m_step_from_moments` only casts to float64 and permutes, so it adds no error.
- On this JAX version the GPU eigh lowers to cuSOLVER `syevd_ffi` with the default algorithm flag.
- The error barely depends on eigenvalue gaps (correlation 0.3–0.47; median 2.2e-6 for every gap range).

I measured the alternatives on the same float32 covariances (max over kept components):

| Method | Median | Max | Passes 1e-6 |
|---|---|---|---|
| Device float32 eigh (current) | 2.2e-6 | 4.7e-6 | no |
| CPU JAX float32 eigh | 7.7e-7 | 2.1e-6 | 18% of components fail |
| Host LAPACK float32 eigh | 4.5e-8 | 8.4e-8 | yes |
| float64 eigh | 1.8e-15 | 4.8e-15 | yes |
| QR re-orthonormalization, float64 | 6.7e-16 | 1.9e-15 | yes |
| Polar re-orthonormalization, float64 | 1.8e-15 | 5.8e-15 | yes |
| QR on device, float32 | 3.6e-7 | 1.4e-6 | 0.1% of components fail |
| One Newton–Schulz step on device, float32: B(3I − BᵀB)/2 | 1.5e-7 | 3.6e-7 | yes |

Re-orthonormalizing moves each basis entry by at most 2e-6.

### 4. Time at stake (RS58 pca16 fold 0, probe_l10, K=64, A100)
- **Controlled timing** on the final mixtures, same parameters, median of 5 runs, summed over 11 electrodes:
  - Density kernel: Woodbury 327 ms against fast 108 ms (3.0×). Per electrode, Woodbury takes 13–44 ms and the fast form 6–13 ms.
  - Whole `_e_step_electrode` call: 369 ms against 141 ms.
- **Inside the real fit,** the full run's training E-step took 0.109 s at iteration 0 (fast) and a median of 0.388 s in later iterations (Woodbury).
- **Default fit:** 527 s in total, of which EM was 399 s validation plus 81 s full run. Woodbury E-step calls took 239 s of wall time. Running the fast path every iteration would save about 159 s, or 30% of the fit.
- **New-defaults fit:** 139.5 s in total. Woodbury calls took 36.6 s, and the projected saving is about 24 s, or 17% of the fit.
- Both projections scale the measured wall time of each Woodbury call by that electrode's fast/Woodbury ratio. They are estimates; the fast path was not run end to end.

### 5. Would forcing the fast path change results?
I compared on the final fitted mixtures of each fit, with 100k sampled spikes per electrode. The reference is Woodbury in float64 with QR-orthonormalized bases. "Relevant" means components within 20 nats of the spike's best component. Default-fit numbers are shown; the new-defaults fit gives the same picture.

| Variant | Max error, relevant | Max error, all | Max relative error |
|---|---|---|---|
| Fast float64, QR basis | 1.7e-13 | 1.1e-11 | — |
| Fast float32, QR basis | 1.7e-4 | 6.8e-3 | 8.6e-7 |
| Woodbury float32, stored basis (current EM) | 5.0e-4 | 4.3e-2 | 3.7e-6 |
| Fast float32, stored basis (looser tolerance) | 5.3e-4 | 4.4e-2 | 3.7e-6 |
| Woodbury float64, stored basis | 4.9e-4 | 4.1e-2 | 3.5e-6 |

The last row matters most. Woodbury in float64 has the same error as the current float32 EM, so today's error comes from the bases not being orthonormal, not from float32 arithmetic. With re-orthonormalized bases the forced fast path is about 3–8× closer to the exact model than the current EM densities.

At the E-step level (float32; Woodbury with stored bases against fast with QR bases):
- Responsibilities differ by at most 2.6e-5 (mean 3e-8).
- Total weighted log-likelihood rises by +27 nats out of 2.65e7. That is about 1e-6 relative, or about 1e-5 nats per spike. Going by the density comparison, the basis cleanup accounts for most of it.

### Options
None of these is applied; changing the tolerance or the path choice needs your approval.

- **A. Re-orthonormalize in float64 on the host, in `_mark_m_step_from_moments`** (QR with sign fix, or polar).
  - Speed: fast path every iteration, saving about 30% of the default fit and 17% under the new defaults.
  - Numerics: bases move ≤2e-6, densities get closer to the exact model, E-step log-likelihood changes about 1e-6 relative.
  - No tolerance change. This only affects GPU runs, since the host M-step is already float64. The host cost (64 QRs of 16×16 per electrode) was not measured.
- **B. One float32 Newton–Schulz step on the device after eigh.**
  - Error falls to ≤3.6e-7, a 3× margin under 1e-6, and everything stays on the device.
  - Smaller margin than A, and not tested on other datasets or channel counts.
- **C. Loosen the tolerance to about 1e-5.** This needs your approval.
  - The worst case seen, 4.7e-6, would pass with about 2× margin, giving the same speed as A.
  - Densities stay at about 5e-4–1e-3 nats from the exact model, the same as Woodbury today, so there is no gain in accuracy.
- **D. Float64 eigh on the device.** Error about 1e-15, but its cost on the A100 was not measured.

Not recommended: device float32 QR (still fails 0.1% of components) and CPU JAX float32 eigh (fails 18%).

### Files
Everything is in `/cumulus/edeno/lowocc/benchmark/priors/fastpath_check/` on breeze:
- `fastpath_check.py`: the instrumentation, the controlled timing and the density comparison.
- `summarize.py`: builds the tables. Run it with the venv python, because the saved npz needs numpy 2.
- `out/default_summary.txt` and `out/newdef_summary.txt`: the summary tables.
- `out/{smoke,default,newdef}/fastpath.json` and `estep_errs.npz`: raw records per call and per component.
- `out/*.log`, `runner.sh`, `runner.log`, `jobs_*.txt`: logs and the job runner.
- `pkg/src`: the origin/main snapshot.

Local copies of the two scripts are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/`.
