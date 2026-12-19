# Clusterless mixtures vs the KDE: first-time fit and predict speed (2026-12-18)

## Goal
Eric asked for the clusterless mixture models (GMM, mark GLM, probe mixture) to be comparable to or faster than the KDE versions. He then narrowed it to the first-time fit and asked for three PRs, one per agent.

## Baseline: main bf7fbbf5, A100 80GB, JAX 0.9.0
These numbers come from the benchmark record's own case code, run from a private copy (`scripts/mixture_speed/`, see Harness), with one repetition and preallocation off.
- **Tetrodes:** wilbur, 12 electrodes, 1-D track.
- **Probe:** RS58, a 31-contact polymer probe; no contact geometry, so every sort group is a full-support electrode.

`rs58/clusterless_kde` is a case added here (`cases_rs58_kde.patch`) so the KDE can be compared on the probe recording.

| case | fit | likelihood, first call (compile) | likelihood, warm |
|---|---|---|---|
| spine/clusterless_kde (tetrodes) | 4.3 s | 20.4 s (14.6 s) | 1.84 s |
| spine/clusterless_gmm | 26.1 s (18.6 s compile, 102 compiles) | 20.4 s (15.1 s) | 0.55 s |
| spine/clusterless_mark_glm | 13.2 s (9.3 s, 17) | 18.9 s (13.3 s) | 1.34 s |
| rs58/clusterless_kde | 5.0 s | 51.6 s (26.3 s) | 18.9 s |
| spine/clusterless_probe_mixture (RS58) | 224 s (123 s, 158) | 27–34 s (15 s) | 15 s |

**Prediction already matches or beats the KDE;** the filter and smoother cost the same for every model. **The gap is the fit.**

The persistent compilation cache (`JAX_COMPILATION_CACHE_DIR`) takes a second RS58 probe fit from 232 s to 109 s. So the probe fit is about 123 s of compilation plus about 109 s of execution.

## Root causes
All are measured with `jax_log_compiles`; the "Compiling jit(f) with global shapes" lines give each compile's argument shapes (`fit_explain.py`).

**1. One compile per distinct per-electrode shape.**
- **Probe fit.**
  - RS58's sort groups have 5 channel counts (26, 28, 30, 31, 32), and the electrodes have 4 padded block counts (4, 8, 16, 32 blocks of 4096).
  - Compiles: `_electrode_e_step` 11× (62 s), `_fit_variational_mixture` 5× (19.6 s, one per feature count), `_e_step_batch` 6× (14.7 s), and `_device_m_step_batch`, `_position_free_responsibilities_block` and `_orthonormal_bases` about 5× each.
  - The fit's first ~146 s are almost all compilation.
  - The 5 EM runs (4 validation folds plus the full run) mostly share compiles; the shapes come from the electrodes.
- **Predict (all mixtures).**
  - The tetrodes' 12 electrodes give 9 padded spike counts (2,000 to 64,000; `padded_spike_count(..., fine=True)`), and one electrode has 3 features.
  - So the GMM's `_add_electrode_gmm_spike_terms` and `_add_electrode_gmm_intensities` compile 9× each (10.7 s), and the mark GLM's `_add_electrode_local_terms` and `_add_electrode_intensities` 9× each (8.9 s).
  - The probe mixture's kernels compile 10× each (11.3 s).
  - The KDE puts all electrodes' blocks through one batched pass (`padded_block_count`, a per-block electrode index), so `_add_log_mark_intensities` compiles once.
- **GMM fit.** `_em_fit_while_loop` compiles 10× (9.6 s) and `_estimate_gaussian_parameters` 10× (3.7 s). The causes: the four-sizes-per-octave sample padding (640 to 40,960 rows), D = 5 or 4, and the position GMM (262,144 × 1, K = 32). Eager ops (`concatenate`, `isfinite`, `_reduce_all`, `convert_element_type`) also run on unpadded shapes.
- **Mark GLM fit.** `_fit_variational_mixture` compiles twice, for 4 features and 3, at 3.7 s each.

**2. The probe E-step program is large** (`jaxpr_estep.py`).
- `_electrode_e_step` is 1,624 jaxpr equations (including sub-jaxprs) and 4,199 lines of optimized HLO, with 118 fusions and 6 while loops; it takes 6.8 s to compile.
- About 45% of the equations come from one call, `jax.lax.associative_scan` in `_add_block_counts` (`clusterless_probe_mixture.py:3505-3511`). It unrolls into about 26 levels of slice, pad, concatenate and select over each block's 8,192 entries.

**3. Smaller costs in the probe fit** (py-spy, `pyspy_pm.txt` in the outputs folder):
- `_newton_directions_float64` compiles 21× (3.8 s), because the GPU solve chunk shrinks by powers of two as cells converge (`sorted_spikes_glm.py`, `newton_directions`).
- `warn_on_transient_mark_blocks` runs on the host, 6.5 s per fit.
- Main-thread wall time splits as: E-steps 128 s (65 s of it compilation), validation E-steps 24 s (17 s compile), rate-map fits 16 s (8 s compile).
- Worker threads spend about 20% of their samples in scikit-learn k-means++ (`_kmeans_plusplus`, `_euclidean_distances`) for the initial mixtures. That runs alongside the main thread.

## The reviews, checked (two external reviews of the three mixtures, 2026-12-18)
**Confirmed and significant:**
- compilation dominating cold time;
- per-electrode spike padding in predict. The KDE's batched pass is the better fix than the review's per-electrode `fori_loop` with block-count padding, because it compiles once;
- channel and feature padding (review 2, item 2.5);
- the Newton chunk shrinking (2.4.2).

**Confirmed, but not exercised by these recordings or not on the GPU:**
- Host-side spline design (review 1, item 1; `make_spline_predict_matrix` builds `TensorSplineBasis` designs with eager JAX on unpadded shapes). It only matters without a track graph, for example in 2-D open fields; both recordings use track graphs.
- The eager `data_hessian[cells]` gather (CPU only).
- The host M-step's sparse responsibilities (CPU only).
- The GMM tiled path (only with `bin_tile_size`).

**Deprioritized:** rewriting the warm kernels (GMM conditional factorization, full-rank projection in prediction). Warm prediction already beats the KDE.

## Agents (started 2026-12-18 about 07:50; each opens its own PR, none merges)
| item | branch | GPU | status at 08:40 |
|---|---|---|---|
| 1. Probe fit: shared channel width, padded variational mixture (masked D terms), shared block-count shape | `perf/probe-mixture-shared-channel-width` | 1 | **PR #361, CI green, not merged** (head ed43c34c). First fit 234–243 → 119–132 s; compiles 158 (168 s) → 92 (28 s); fit device peak 1.60 → 1.77 GB; mark GLM first fit 15.6–16.0 → 12.4–12.9 s. RS58 fit within main's own GPU repeat-fit spread; same 97 iterations; position error 3.913 cm both. Trade-off kept by Eric (2026-12-18): commit 3 (shared block count) saves 20–25 s of compile per process but adds ~4 s to each later fit in the same process (dynamic block loop syncs with the host each step). Still per shape: `_newton_directions_float64` 21×. Outputs: `/cumulus/edeno/nld-review-2026-12-18/pmch/` |
| 2. Predict: one batched pass over all electrodes (GMM, mark GLM, probe) | `perf/mixture-batched-electrode-pass` | 3 | **PR #360, CI green, not merged.** First likelihood: GMM 22.7 → 11.0 s, mark GLM 21.2 → 9.9 s, probe 31.3 → 18.1 s (KDE 23.7 s). Warm: probe 8.1 → 5.1 s; GMM 0.7 → 0.95 s and mark GLM 1.6 → 1.8 s slower, because the pass loops to a device-side block count (a host-synced while loop; the KDE has the same; a static bound would compute up to 4× padding). float64 bitwise for GMM/mark GLM; float32 ≤ 2.6e-7 relative. Found: GPU likelihoods vary run to run on main (GEMM autotuning on a shared GPU; 96.8% bitwise); `--xla_gpu_autotune_level=0` makes them reproducible. Outputs: `/cumulus/edeno/nld-review-2026-12-18/mixbatched/` |
| 3. GMM fit: shared EM kernels | `perf/gmm-fit-shared-kernels` | 6 | **PR #359, CI green, not merged.** Encoding fit 26.6–26.9 → 14.4–14.7 s; compile 18.5 → 7.3 s (102 → 32 programs). CPU bit-identical to main; GPU same EM iterations, covariances within 1.0e-4 of scale; held-out LL and position error unchanged. Remaining ~7 s not compile: KMeans 2.2 s, linearization 2–3 s, EM 1.5 s. Follow-ups not done: feature-dimension padding (~1.7 s), initial estimate inside the EM program (~1.2 s), KMeans overlapped with EM (~1.5 s). Found: main's float32 GPU GMM fit is not deterministic between identical runs (one EM iteration on one electrode, 2.5 nats) |

### Status at 2026-12-19 05:30
- **#359 merged** (merge b0303e3b, head aede57e8). It also added `common/padding.shared_sample_count`, `common/validation.host_floating` and `validate_nonnegative_int`, and masked-array rejection in `as_array`.
- **#360**, head 76343580, CI green, **not merged.**
  - **Review fixes** (496c5000 → e837113d):
    - A wider electrode with no encoding spikes corrupted GMM likelihoods. Reproduced: 9.37 nats untiled vs tiled, or a ValueError. Now fixed.
    - NumPy-integer block sizes and an empty KDE batch no longer fail.
    - Rate chunks are trimmed.
    - Passes are bounded: `spike_block_passes` caps each pass at `PASS_SPIKES = 2**18` spikes and pads every pass to one power-of-four block count. At 1.08M spikes the device peak is back to main's, except probe non-local at 0.163 GB vs 0.146.
  - **/simplify** (→ 76343580):
    - `shared_block_rows(..., block_cost=)` adds a fixed cost per block: 4096 on an accelerator, 256 on the CPU, 0 for the KDE. This fixed a 64-tetrode warm regression.
    - The probe mixture's local rates are now formed inside the pass.
    - The fix for a KDE int64 mark wrap is also on main.
  - **64 tetrodes, about 440 spikes each, warm non-local median ms (main → 76343580):**

    | model | A100 | CPU |
    |---|---|---|
    | GMM | 84–226 → 47–60 | 765–908 → 588–1535 |
    | mark GLM | 78–129 → 47–55 | 34–44 → 71–79 |
    | probe | 103–164 → 36–41 | 40–49 → 58–75 |

  - **Open, Eric to decide:**
    - On the CPU with many small electrodes, mark GLM and the probe mixture are about 1.7× main (concurrency across electrodes is lost).
    - Small row chunks on the CPU re-stack parameters on every call.
    - The KDE has no bounded passes yet.
- **#361**, head 4e3c05ca, **not merged.**
  - **Padding policy: the cap is kept.** 8b34c530 gave the mark GLM #359's policy (pad to the largest fit) and was reverted after measurement (3eaeecbd, 4e3c05ca). With the cap, every fit pads to 20,480 rows and one compile is shared across folds and processes; the new policy compiled more.
    - Mark GLM first fit, cap vs the new policy: 28.2 vs 33.7 s (tetrodes, 5 folds), 23.1 vs 34.8 s (4 sessions in one process).
    - The GMM keeps #359's rule. A shared GMM cap of about 40,960 rows was not tried.
  - **Test fixture** `rate_maps_solved_to_optimum` (`tests/likelihoods/conftest.py`) replaces the earlier tolerance of 0. It sets `GLM_GRADIENT_TOL` to 1e-9, checks that the patch takes effect, and adds a solver-independent check of the counts handed to each rate-map fit, bounded at 16 float32 roundings. Measured: 1.2e-7 on CPU, up to 3.8e-7 on the A100.
- **#362** (`perf/probe-mixture-estep-scatter`), head 719dec8a, stacked on #361, **not merged.**
  - E-step scatter: full support in one pass about the weighted mean; local supports split-K over 8 chunks.
  - The stationarity check runs on the device.
  - RS58 warm fit 101.9/103.2 → 66.8/66.6 s; first fit 124.9/125.3 → 88.9/91.0 s.
  - gio053, 20% subset, local supports, K = 640: warm fit 231 → 206 s; peak +71 MB.
- **#357** (division fix; see `a100-float32-division-drift.md`), head 0805b1e3, **not merged.** Eric said "keep" for this head.

## Whole gio053 session: main vs main + #357 + #360 + #362 (2026-12-19)
Agent run; everything is in `/cumulus/edeno/nld-review-2026-12-18/epoch053/` (`REPORT.md`).
- **Trees.**
  - main: b0303e3b.
  - combined: 93b30a88, local branch `scratch/combined-epoch053`, never pushed (#362 contains #361). Only CHANGELOG.md conflicted. All 34 CPU test files pass on combined.
- **Data.** gio053 Neuropixels, 10 streams, 4.0M marks.
  - Position and marks exist only for 0–727 s of the 7,794 s epoch, so "whole session" is 363,540 bins of 2 ms.
  - One `predict` per run over all bins, scored on fold k's held-out running bins.
  - 5 folds × 4 models × 2 trees, fit and predict in separate fresh processes, no compile cache.
  - All 40 timed runs on zephyr A100s 4, 5, 8 and 9, with no other processes on their GPU.
  - Breeze runs were discarded: its /cumulus was very slow and inflated compiles to 42–117 s.

**Time, median over folds (s):**

| model | tree | fit | likelihood | filter+smoother | predict | fit+predict | fit+predict vs KDE |
|---|---|---|---|---|---|---|---|
| KDE | main | 6.3 | 76.0 | 15.0 | 91.3 | 97.6 | 1 |
| KDE | comb | 6.0 | 79.2 | 18.8 | 99.3 | 105.3 | 1 |
| probe mixture | main | 262.2 | 8.4 | 16.4 | 26.1 | 288.4 | 2.92 |
| probe mixture | comb | 138.5 | 5.8 | 18.7 | 24.8 | 163.2 | 1.59 |
| GMM | main | 56.7 | 19.2 | 16.1 | 35.6 | 92.4 | 0.90 |
| GMM | comb | 55.8 | 8.7 | 19.3 | 28.2 | 83.7 | 0.80 |
| mark GLM | main | 17.2 | 10.9 | 15.7 | 26.7 | 44.5 | 0.44 |
| mark GLM | comb | 12.7 | 7.5 | 19.2 | 27.5 | 40.6 | 0.39 |

- **Mixture predict is 3.5–4× faster than the KDE on both trees.** About 70% of its device time is the filter and smoother; the likelihoods take 0.4–3.7 s of device time, against 44 s for the KDE.
- **Combined's filter+smoother is about 3.5 s slower for every model**, KDE included. Nearly all of it is compile (+2.5 to 3.6 s, #357's division); the run is 0.1–0.4 s slower. So the KDE is 0.98× end to end.
- **The probe fit's extra cost over the KDE** (about 132 s) is paid back after about two sessions of this length decoded per fit.
- **Compile share of first-call fit+predict on combined:** probe 21%, KDE 27%, GMM 36%, mark GLM 52%.
- **Memory:**
  - Predict device peak: KDE 2.26 GB, each mixture 1.25 GB.
  - Probe fit device peak: 4.57 GB on main, 5.08 GB on combined.
  - KDE predict host peak: 9.6 GB on main, 4.7 GB on combined.
- **Accuracy, median error over folds, identical on both trees to 0.1 cm:**
  - probe mixture 22.1 cm;
  - mark GLM 31.3 cm;
  - KDE 36.3 cm;
  - GMM 114.8 cm, near chance (118–168 cm) with package defaults on whitened 32-channel marks; untuned.
- **Main vs combined MAP differences** are within same-tree process-to-process drift (GPU GEMM autotuning):
  - probe mixture: up to 1.8e-4 of bins;
  - mark GLM: up to 3e-5;
  - GMM: up to 7e-4. The GMM fit is the least reproducible: up to 7.7e-3 of bins between two processes of one tree.
- **Where the remaining fit time goes:**
  - **Combined probe fit:** 138 s wall, about 20 s compile, 19 s device (E-step 14.5 s, down from 77 s). The top device op is now a concatenate fusion in the E-step loop (7.5 s).
  - **py-spy** (ranking only):
    - probe: 34% at the `_electrode_e_step` call site (dispatch or argument transfer), 15% rate-map regressions, 10% compile, 8% a per-electrode `np.median` in `_spike_batch`;
    - GMM: 47% scikit-learn KMeans initialization on the CPU, 26% compile.

## Probe fit after compile work: where the ~100 s goes (PR #361 head 84a6c9ed, warm cache, A100)
Warm fit 99.8 s: initial mark mixtures 14.2 s; validation EM (4 folds × 97 iterations, lockstep) 60.7 s, of which training E-step 46.0 s; full-data EM (97 iterations) 16.7 s; `warn_on_transient_mark_blocks` 6.2 s; the rest about 2 s. No run stopped early (held-out LL rose every iteration; all stopped on `em_tol`).

GPU trace: two-thirds of E-step device time is the second-moment scatter in `_support_block_moments` (an fp64 batched GEMM, one 128×64 tile per component, 25% occupancy, plus materialised (4096, 64, 32) fp64 deviation arrays). The device is busy 57–64% of an iteration; idle time is host-driven while loops and the host Newton loop.

Measured what-ifs (monkeypatched in scripts, library unchanged):
| change | warm fit | output |
|---|---|---|
| none | 99.8 s | — |
| scatter split-K (8 chunks) | 76.7 s | same iterations; 1e-15 per block |
| scatter one pass about the weighted mean | 69.2 s | same iterations; 2e-13 per block; LL trace within 3e-6 nats/spike |
| `em_validation_runs=1` (+ one-pass) | 44.0 s (31.7 s) | 83 iterations; scientific choice |
| `em_validation_blocks=0` (+ one-pass) | 30.5 s (21.4 s) | 92 iterations; final training LL −103.19461 vs −103.19415 |
| `n_em_iterations=30` | 52.9 s | gives up 0.018 nats/spike held-out (97.5% of the gain kept) |
| SQUAREM | 136 s | slower; ends at a slightly better held-out LL |
| transient check on the device (standalone) | −6 s expected | matches the host to 7e-15 |

Not measured: batching the initial variational fits into one device call per shape (estimated 9 → 1–2 s); KMeans contention from 55 threads (inferred, not verified). A second fit in one process crashed once after OpenBLAS's "precompiled NUM_THREADS exceeded" (55 threads per `_map_in_threads` call, OpenBLAS MAX_THREADS=64); seen once, mechanism unconfirmed.

Outputs and scripts: `/cumulus/edeno/nld-review-2026-12-18/pmprof/`.

## Not started (candidates)
- (from the gio053 session) the probe fit's host side: the per-electrode `_electrode_e_step` dispatch, the per-electrode `np.median` in `_spike_batch`, and the E-step loop's concatenate fusion;
- (from the gio053 session) the GMM fit's KMeans initialization on the CPU, and the GMM's near-chance defaults on whitened Neuropixels marks;
- (from the gio053 session) the extra smoother compile from #357's division, which every model pays (about 2.5–3.6 s per process);
- a shared GMM sample cap of about 40,960 rows;
- a minimum Newton chunk size;
- a smaller-program segmented scan in `_add_block_counts`;
- moving `warn_on_transient_mark_blocks` off the critical path;
- profiling the probe fit's remaining ~109 s of execution (the 5 EM runs; `em_validation_runs`);
- documenting `JAX_COMPILATION_CACHE_DIR` for repeat fits.

## Harness (`scripts/mixture_speed/`)
- **Needs a copy of the record's `benchmarks/` package** (from `/cumulus/edeno/nld-benchmark-record/tools/benchmarks`), with `cases_rs58_kde.patch` applied. A copy is at `/cumulus/edeno/nld-review-2026-12-18/rec/benchmarks`.
- **Run from that `rec` folder** with `PYTHONPATH=<rec>:<tree>/src`. Set `OPENBLAS_NUM_THREADS=32` on zephyr, or direct scripts abort with a core dump.
- **Scripts:**
  - `run_set.sh <tree> <tag> <gpu> <case>...`: instrumented cases via `prof_case.py` (which adds per-function compile events, `compiles.json`). Set `NLD_REC_ROOT` and `PY`.
  - `summ.py <dirs>`: stage table and top compiles.
  - `fit_explain.py <log> <case>`: compile shapes; set `PREDICT=1` to include predict.
  - `fit_only.py <case>`.
  - `warm.py <case> <json>`: fit, then three predicts with stage times.
  - `jaxpr_estep.py`: jaxpr and HLO size of the first `_electrode_e_step`, with source lines.
  - `cache_run.sh`: the persistent-cache measurement.
- **Outputs** (main's baseline, compile logs, the py-spy profile): `/cumulus/edeno/nld-review-2026-12-18/rec/out/`.
