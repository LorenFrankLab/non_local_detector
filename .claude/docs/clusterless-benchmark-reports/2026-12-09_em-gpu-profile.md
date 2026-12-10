# GPU busy fraction during probe-mixture EM (2026-12-09)

## GPU busy time during the probe-mixture EM fit (RS58 pca16, fold 0, probe_l10, K=64, head3 snapshot)

I did one profiled fit plus a short smoke run on breeze GPU 3. Together they used about 11 GPU-minutes. I took the 8th of 8 lock slots and released it, and the tmux session `em_gpu_profile` has ended. The profiled fit took 506.5 s, against 515 s for the reference fit without tracing. I made no package, repo or branch changes.

**Tracing barely changed timings.** Traced validation iterations took 0.83–0.95 s, against an untraced median of 0.86 s. Traced full-run iterations took the same time as untraced ones. So the trace numbers below are representative.

### (a) Busy fraction (measured from the xprof trace)
- **Validation phase:** the GPU is busy 61% of the time. Each run iteration takes 896 ms, of which 546 ms is device work and 350 ms is idle. These 100 outer iterations, each covering 4 runs, take 343 s of the fit.
- **Full run:** busy 71%. Each iteration takes 757 ms, of which 535 ms is device work. These take 76 s.
- **Whole EM loop:** busy about 63%.
- **Initialization:** busy 18%. `_start_runs` takes 37 s.
- **Whole fit:** busy about 53%.

### Disagreement with the brief
Your brief puts the E-step at about 110 ms and the Hessian at about 36 ms. The trace's kernel times are larger:
- E-step blocks: 278–308 ms per run iteration. In the validation phase this includes the validation spikes. Most of it is matrix multiplies: about 2,060 per iteration at 94 µs each, 195 ms in total.
- Moments: 108–126 ms.
- Hessian: 70 ms.
- Newton directions: 32 ms.

### Kernel counts
- About 30,000 kernels per run iteration, median 2.6 µs, 76% under 10 µs.
- The small kernels add up to only about 67 ms of device time.
- Launch gaps are small: 22 ms per iteration between kernels of the same module, and 19 ms in gaps under 5 µs.

### (b) Where the 350 ms of idle per validation iteration goes
**By host phase (measured):**
- Validation-spike E-step, one call per shank: 83 ms.
- Mark M-step from moments, done on the host: 74 ms. A second window measured 37 ms, so host timing is noisy here.
- GLM orchestration: about 87 ms. That is 40 ms in `_fit_rate_maps`, 30 ms in `fit_prepared_rate_maps`, and 17 ms in the regression and data-change sums.
- Training E-step, one call per shank: 39 ms.
- `_e_step`'s own host code: 34 ms. This is `np.log` of the cell rates, the expected count, and slicing out each shank's log rates.
- `evaluate`'s own host code: 28 ms.
- Moments: 4 ms.

**By cause (from the window traced with the Python tracer; gaps of 20 µs or more, 327 ms):**
- JAX dispatch, eager ops and uploads: 105 ms. Each shank call makes 8 eager `jnp.asarray` uploads, plus eager slicing.
- Host waiting on device-to-host results: 78 ms. Each shank call reads back two results (the log-likelihood blocks and the unscorable count); the moments, cell counts and GLM loss are also read back.
- Package Python code: 76 ms.
- NumPy host work: 69 ms. This includes a host `einsum` orthonormality check, about 20 ms per iteration.

**Transfers are not the cost (measured).** Per run iteration, 95 MB goes to the device and 115 MB comes back, in about 390 copies. Copy time is about 9 ms, roughly 1%. The cost is the forced syncs, not bandwidth.

**Compilation is a one-time cost (measured).** None happened inside any steady-state window. Total compile time is 19 s per fit, mostly in the first evaluate and in initialization.

**The turn-taking lock is never taken during EM (measured).** EM loops over the shanks one at a time in plain Python, with no thread pool. The cost of going shank by shank comes from the host syncs at the end of each shank call, not from the lock.

**The lock does cost something at initialization (measured unless noted):**
- It is held for 11 s, and the GPU is idle for 9 s of that.
- Threads wait 15.3 s in total.
- For 6.5 s, a thread is waiting while the GPU sits idle.
- Inferred cost: about 4 s per fit. The thread-pool phase takes 13.4 s; without the lock it would take about 9.3 s.
- Most of initialization is not the lock. `EMRun.start` runs serially for 24 s on the host: uploads 7 s, iteration-0 GLM fits 9.7 s, soft cell counts 3 s.

### (c) Speed-up estimates (all inferred from the measured device-time floor)
- **Ceiling (fused loop):** if every idle gap disappeared, the validation phase would speed up about 1.6× and the full run about 1.4×. The EM loop would drop from 419 s to about 262 s, and the fit from 506 s to about 350 s (about 1.45×). Going further means cutting device compute itself, which is mostly the E-step matrix multiplies, the Hessian and the moments.
- **Batching shanks only** (one device call per phase, Python loop and host GLM kept): this removes about 120–140 ms per iteration of per-shank dispatch and sync. About 1.15–1.2× on EM, or about 60 s per fit.
- **Batching plus keeping arrays on the device** (no per-shank readbacks, log-likelihood summed on device, log rates and the M-step eigenvalue sort done on device, GLM still driven from Python): host work would then overlap device work. The remaining idle is mainly the GLM Newton loop's host round trips, about 90 ms per iteration. About 1.35–1.4× on EM, or about 100–130 s per fit.
- **Fully fused loop:** this would add only about 0.1–0.2× on top of the previous option. It would mean moving the GLM Newton loop, validation, early stopping and the iteration loop into `lax` loops.

### Recommendation
Don't build the fully fused loop. Batch the shanks, and as part of that keep each iteration's state on the device: drop the per-shank readbacks, and move the M-step eigenvalue sort and the log-rate preparation onto the device. That captures most of the available gain, about 1.35–1.4× on EM, while leaving the GLM Newton steps and the validation logic in Python. The lock is a separate, small problem: about 4 s at initialization only.

I skipped the optional CPU-only comparison; the trace was enough to answer the questions.

Everything is in `/cumulus/edeno/lowocc/benchmark/priors/em_gpu_profile/`:
- Figure: `out/prof1/em_gpu_busy.png` (device time by module, idle by host phase, one-iteration timeline)
- Traces: `out/prof1/xprof_init/`, `out/prof1/xprof_val/` (8 run iterations), `out/prof1/xprof_val_py/` (4 run iterations, Python tracer on), `out/prof1/xprof_full/` (3 iterations)
- Analysis outputs: `out/prof1/busy_*.json` / `.txt`, `out/prof1/pyattr_val_py.txt`, `out/prof1/kstats_val.txt`, `out/prof1/kernels_*.txt`, `out/prof1/lock_init.txt`
- Run record (step timings, lock events, compile events): `out/prof1/profile_em.json`
- Scripts: `profile_em.py` (traces plus annotations, no added syncs), `busy.py`, `pyattr.py`, `kstats.py`, `lockinit.py`, `figure.py`, `runner.sh`, `jobs.txt`
