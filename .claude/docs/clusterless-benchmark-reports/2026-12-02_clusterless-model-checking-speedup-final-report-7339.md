# clusterless-model-checking-speedup-final-report-7339

Agent report recovered from the session transcript (agent `a7339707530fcfc34`). 2 message(s), 2026-12-02 21:05 to 2026-12-02 23:27 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 2 (2026-12-02 21:05 UTC)**

## Clusterless model-checking speedup: final report

**Outcome:** targets 1, 2, 4 and 5 are done, and target 3 is done cleanly. Per your mid-task message, JAX on the GPU is the primary path. Results are the same: no KS decision changed at α = 0.05 on the baseline set.

- **Branch:** `perf/clusterless-model-checking-speed`, stacked on #303 (`21c6b3ad`). Head is `8ffc83921`, with 14 local commits.
- **Worktree:** `/cumulus/edeno/nld-gofopt` on breeze (uv venv with the `gpu` extra; `__file__` checked to point at the worktree's src).
- Nothing was pushed, and main and #303's branch are untouched.
- My GPU lock (`gpulock_breeze/7`) is released, and the temporary worktrees are removed.

### Commits (oldest first)
1. `079c3f009` perf: sequential mixture CDFs as compiled float64 JAX passes (target 1)
2. `c2a3b80e1` perf: KDE MDCI bin kernels on the device, built once (target 5)
3. `421e37668` perf(likelihoods): eigenmode design from an explicit interpolation stencil (target 2)
4. `b718de8b0` perf: mark-mixture rate maps gathered from grid-bin values (target 2)
5. `7ff052a56` perf: chi-square counts only the occupied sub-cubes (target 4)
6. `7118c3bd8` perf: multivariate KS counts its empirical CDF on the device (target 3)
7. `8e7004738` docs: where the IRCM and MDCI computations run
8. `7556f3c00` to `599540fbf`: reviewer fixes (chi-square NumPy-int overflow, array log-weight length check, power-of-two blocks, full-covariance block budget, independent eigenmode reference)
9. `f40021b25` fix: KDE intensity at off-track positions, as the local likelihood does
10. `8ffc83921` docs: CHANGELOG entry, with the numbers

Commits 1 and 2 were each checked on their own (111 tests, ruff, strict mypy). At the tip: 338 targeted tests pass, and ruff, ruff format and strict mypy are clean.

### What changed, per target
- **Target 1, the KDE Rosenblatt CDF.**
  - `GaussianMixtureConditionalCDF.transform` is now one jitted float64 `lax.scan` over features per block of rows, on JAX's default device, inside the repo's scoped `_float64_jax()`. It no longer depends on the global x64 flag.
  - The position density is computed on the device. Full covariances use a zero-padded gain. The last block is padded with copies of a real row and the padding is discarded.
  - Blocks are powers of two, to bound recompiles.
  - `component_log_weights` now also accepts a `(n_components,)` array (an API addition).
- **Target 2, the eigenmode ground intensity.**
  - `EigenmodeBasis.design_matrix` is rebuilt on `interpolation_stencil()` + `grid_values()` + `combine_stencil`. It is bitwise equal to the old interpn version on real trajectories, off-arena points, every bin center and NaN rows.
  - The mark GLM and probe mixture `_log_rates` gather `grid_values @ coef.T`, built once per electrode, through the stencil. No (n_positions × n_columns) design is formed.
  - I did not add cross-shank sharing: the gather costs under 1 s per shank, so a hidden cache isn't worth it.
- **Target 3, the multivariate KS.** The dominance counts are a jitted float64 `lax.map` over row blocks. The product, the maximum and the RNG draw order are unchanged, so the statistic and p-value are bitwise identical. No null cache was needed.
- **Target 4, the chi-square.** It counts occupied cells with `np.unique` plus the empty-cell term in closed form. The statistic is bitwise equal on every baseline sample, and 2**32 cells take about 2–5 ms. A NumPy-int bin count is now cast to a Python int (`operator.index`), so it can't wrap around.
- **Target 5, KDE MDCI memory.**
  - The (n_bins × n_train) position kernel is built once per electrode on the device, with `compute_log_mark_kernel_gemm`.
  - `_log_matmul_exp` is JAX: a shifted GEMM plus an exact log-sum-exp repair in padded power-of-two blocks.
  - The time-integrated weights are one jitted log-sum-exp.

### Equivalence (final run, 8 shanks: rs58 31-D KDE / mark GLM / probe and j16 4-D KDE / mark GLM, 1,000 held-out spikes each)
- **CPU vs the NumPy baseline:**
  - KDE IRCM and MDCI, and mixture MDCI: max |Δ| ≤ 1.4e-14.
  - Mixture IRCM: Δu ≤ 1.2e-8 and Δv ≤ 1.9e-8. The baseline's eigenmode design went through `jnp.asarray` under JAX's default 32-bit mode, so it was rounded to float32; the stencil gather stays float64.
  - KS p-values move by at most 3.2e-6 relative. The chi-square and multivariate KS statistics and p-values are identical on all 16 joint samples. KS decisions changed: 0.
- **GPU vs the CPU baseline:**
  - IRCM `u` moves by up to 1.0e-5 (rs58 KDE), and KDE MDCI by up to 8.4e-8.
  - Both come from the KDE position densities (`kde_log_density`), unchanged code that follows JAX's 64-bit mode as decoding does.
  - The largest KS p change is 1.5% relative, and no decision changes.
  - I kept those densities in the working precision: forcing them to float64 slowed CPU rs58 KDE IRCM from 35 s to 80 s.
- **Float32 kernels on the GPU (`GOF_FLOAT32`, an experiment only):** `v` moves by up to 5.2e-6 against float64, with no decision changes and no speedup. Float64 stays the default.

### Speed and memory
Setup: breeze, cores 88–95, median of 3 alternating runs (base / branch CPU / branch GPU on an A100), 1,000 spikes. The load was shared: `timing_watch.py` ran on 88–95 throughout, and the host load was 13–20.

| shank | base | branch CPU | branch GPU |
|---|---|---|---|
| KDE IRCM rs58 | 65.9 s | 37.7 s | 9.4 s |
| KDE IRCM j16 thr60 | 109.7 s | 54.4 s | 11.2 s |
| KDE MDCI rs58 | 29.7 s | 12.8 s | 7.2 s |
| KDE MDCI j16 thr60 | 65.0 s | 21.6 s | 8.8 s |
| KDE MDCI j16 thr60, peak memory | 11.9 GB RSS | 6.1 GB RSS | 5.0 GB on the device |
| Mixture IRCM | 2.4–6.1 s | 0.9–1.2 s | 1.6–2.4 s |
| Mixture IRCM, peak RSS | 1.6–3.7 GB | 0.9–1.3 GB | |
| Mixture MDCI | 0.2–0.5 s | 0.9–1.0 s | 1.8–2.6 s |
| `multivariate_ks_test` | 12–17 s | 0.5–2.1 s | 0.13–0.66 s |

- Mixture MDCI is slower in these short runs only because of per-process JAX start-up and compilation. On the uncapped j16 mark GLM MDCI, alternated in the same conditions, base took 8.3 s and the branch 6.9 s.
- Uncapped on the GPU (single runs): j16 thr60 KDE takes 13.2 s for IRCM and 18.7 s for MDCI, against about 3,780 s and 1,810 s extrapolated in TIMING.md. rs58 KDE takes 9.3 s and 8.1 s, against 333 s and 203 s.
- Within that j16 IRCM, the mark CDF for 41,757 queries × 172,704 components takes 2.3 s once compiled. The rest is one-time initialization and compilation.

### Projected fold-0 pilot pass
This covers 72 fits: IRCM + MDCI + multivariate KS for every shank and model, serial, including export and load.

| version | uncapped | capped at 5,000 |
|---|---|---|
| before (TIMING.md) | ~1,000 h | ~89 h |
| branch, CPU (8 cores) | ~218 h | ~22 h |
| branch, 1 A100 | ~5.7 h | ~3.3 h |

- On the GPU, 1.4 h of each figure is export and load, and the KDE part is 2.1 h uncapped.
- The GPU per-shank constants include start-up and compilation per process, so they are an upper bound.
- The scripts are `gofopt/project_new.py` and `gofopt/analyze_timing.py`. Outputs and logs are in `/cumulus/edeno/lowocc/benchmark/gofopt/`.

### Reuse of the KDE likelihood (your mid-task question)
- **Reused:**
  - `compute_log_mark_kernel_gemm`, jitted, replaces model checking's own NumPy Gaussian kernel.
  - `snap_off_track_positions`, so the KDE IRCM now evaluates positions as the local likelihood does (`compute_local_log_likelihood` / `prepare_kde_local_inputs`). That's commit `f40021b25`. On real data it moved 0 trajectory samples and 2 of 41,757 spikes.
  - The ground term already uses the same `kde_log_density` family as the local path's no-spike term.
- **Gap:** the likelihood computes the full joint sum over mark features. The Rosenblatt CDF needs per-feature prefix weights and ndtr-weighted sums, which the likelihood never forms, so the new scan kernel is needed.
- **Why I didn't stream over the likelihood's encoding tiles:** it would only lower memory. The CDF already costs 2.3 s at 172k components and uses 0.6 GB on the device.
- **Why MDCI doesn't call `_add_log_mark_intensities`:** it accumulates per-row decoder sums with the background and rate reference folded in. Getting per-spike (bins × marks) out of it would mean driving private block and tile structures in the decoder's dtype. Instead, the same shifted-GEMM-plus-exact-repair technique is implemented in `_log_matmul_exp`.

### Independent review
A scientific-code-change-audit reviewer approved with reservations. It independently found the CDF within 5.7e-14 of the old code, x64 on/off identical, the eigenmode design bitwise equal, and the multivariate KS bitwise equal and 9–70× faster.
- **Fixed:**
  - the chi-square NumPy-int overflow (silent wrong output);
  - the shape check on the array log weights, with a zero-weight test;
  - per-row-count recompiles;
  - the full-covariance block size (GMM MDCI, 1.2 GB temp);
  - an independent test reference for the eigenmode design;
  - the CHANGELOG.

  An in-scan residual didn't help: XLA hoists it out of the loop, which I measured with `memory_analysis`.
- **Left as notes:**
  - On GPUs with 8–12 GB, the KDE MDCI device footprint (≈5 GB at j16 thr60) could exceed memory.
  - Diffusion re-uploads `log_heat` per batch.

### Open questions and notes
- **Multivariate KS degenerates at ≥ ~10 dims:** at 31-D it gives statistic 1/n and p = 1 on all three rs58 models. A different joint test is a separate design decision.
- **Chi-square is uninformative at high dims:** once no two points share a cell the statistic is exactly M − n, so p ≈ 0.50 whatever the points (0.504 at 32-D); a few collisions drive p toward 0. The Notes now say so. Should it warn or refuse?
- **Big pilot shanks on the GPU:** sfa03 thr60 has up to 579k encoding spikes. The MDCI position kernel scales with n_bins × n_train, and I have not tested that size.
- **Pilot script compatibility:** if `gof_pilot.py` moves to this branch, its `GroundOnlyRateMaps` needs `self._grid_log_rates = None`. The pilot's fork pool for the mark CDF is no longer needed.
- **Pre-existing, unrelated GPU failure:** `test_component_gaussians_are_the_fitted_mark_densities[probe, probe_whitened]` fails on the GPU at #303 too, from float32 probe densities against float64 Gaussians (abs diff 4e-4).

---

**Message 2 of 2 (2026-12-02 23:27 UTC)**

Both approved items are done and committed on `perf/clusterless-model-checking-speed`, in the /cumulus/edeno/nld-gofopt worktree on breeze. The head is 5fcd0ef33 and the tree is clean. Nothing was pushed and no PR was opened. 8ffc83921 is unmoved, and the pilot's snapshot at /cumulus/edeno/nld-gofopt-pilot (8ffc83921) is untouched. I removed only my own temporary worktree, /cumulus/edeno/nld-gofopt-prev.

**Result:**
- **Item 1:** clusterless model checking now gets its intensities from the likelihood modules' own functions, which run predict's kernels. Predict's outputs are bit-for-bit unchanged.
- **Background:** included when `mark_reference` is passed. It changes 1 of 1000 real spikes noticeably, and no test decision.
- **Item 2:** `pearson_chi_squared_test` now warns when there is less than one expected point per sub-cube, with a test.
- **Final checks:**
  - ruff check, ruff format --check and strict mypy pass.
  - 1011 passed and 0 failed on CPU cores 88–95 (16.9 min). That covers tests/model_checking/, every test_clusterless_* file, the test_gmm* files, test_kde_gmm_equivalence, test_eigenmode_rate_basis and test_diffusion.

**Commits since 8ffc83921, one decision each:**
- 6f0865a8c: a Student-t background component in the sequential CDFs (`conditional_marks.py`).
- 01e478596: per-electrode intensity functions on predict's own kernels (KDE, GMM, mark GLM, probe mixture), plus `own_rows` in `likelihoods/common/padding.py`.
- 8a80d4a22: model checking uses those functions and includes the background (`_clusterless_models.py`, `clusterless.py`, tests).
- ab0d23413: the chi-square warning.
- 300b9f524: clusterless diffusion's per-electrode intensity functions.
- 9b848a592: model checking uses the diffusion functions.
- 3fe971ef0: docstring Notes on which functions and precisions the transforms use.
- 5fcd0ef33: CHANGELOG entry.

**What was factored out of each likelihood:**
- **Shared technique:** `own_rows(n_spikes, n_padded)`. It calls predict's row-accumulating kernels with a zero total and one row per spike, so each row comes back as that spike's term. Padding goes to a dropped row.
- **`clusterless_mark_glm`:**
  - Predict was restructured onto private helpers: `_padded_electrode`, `_expected_rate`, `_local_log_rates`, `_scaled_bin_rates`.
  - New `_electrode_model` and public `electrode_ground_intensity`, `electrode_component_log_rates`, `electrode_spike_log_intensities(encoding_model, electrode, marks, log_background, positions=None)`. The last uses predict's `_add_electrode_local_terms` and `_add_electrode_intensities`.
- **`clusterless_probe_mixture`:** the same pattern. Private `_probe_paddings`, `_padded_probe_electrode`, `_expected_rate`, `_local_log_rates`, `_scaled_bin_rates`; the same three public functions on whitened marks.
- **`clusterless_kde`:**
  - Predict itself is untouched.
  - New `_electrode_samples`, `electrode_ground_intensity` (`prepared_kde_log_density(ies)`), and `electrode_spike_log_intensities`.
  - The spike function reuses `_encoding_tiles`, `_local_sizes`/`_nonlocal_sizes`, `_spike_blocks`, `_add_local_terms` and `_add_log_mark_intensities`.
- **`clusterless_gmm`:** new `_electrode_models`, `electrode_log_occupancy`, `electrode_ground_intensity` (`_add_gmm_expected_counts`) and `electrode_spike_log_intensities` (`_add_electrode_gmm_spike_terms` / `_add_electrode_gmm_intensities`).
- **`clusterless_diffusion`:**
  - Predict was restructured onto `_DiffusionSetup` / `_diffusion_setup` (basis, memoized dense kernel and bounds) and `_add_electrode_spikes(...)`. The fit and model checking share `_ground_at_bins`.
  - New `_electrode_model`, `_interior_bins_of`, `electrode_ground_intensity` and `electrode_spike_log_intensities`.
- **Model checking keeps only:** the sequential conditional mark CDFs (now with a background term), the CDF of q(m), and MDCI's time-integrated component masses.

**Predict unchanged:**
- Local and non-local predict were run under 8ffc83921 and under the new code.
- Bitwise equal on the real rs58 mark GLM, rs58 probe mixture and j16 thr60 mark GLM exports (shank 0, 60 s, 2 ms bins), and on simulated KDE, GMM and diffusion fits.
- Harness: /cumulus/edeno/lowocc/benchmark/gofopt/predict_check.py; outputs in predict_check/{prev,new}.npz.
- An existing test also compares the mixtures' shared functions against predict's spike terms.

**Adapter code deleted from `model_checking/_clusterless_models.py`:**
- `_log_rates` and the eigenmode grid gather.
- `_log_matmul_exp`, `_shifted_log_matmul_exp`, `_log_matmul_exp_entries`.
- The GMM's own `_score`, `_place_log_occupancy` copy and `_log_ground`.
- The KDE's own matmul for λ at the bins.
- Diffusion's per-source mark reduction.
- `_BATCH` and `_RATE_BLOCK`.
- The test of `_log_matmul_exp`.
- Every adapter now takes `(model, electrode, mark_reference=None)` and shares a `_Background` mixin.

**Background (intended behaviour change, in docstrings and the CHANGELOG):**
- `ircm_transform` and `mdci_transform` gained an optional keyword, `mark_reference` (the detector's `mark_reference_[electrode]`). It is additive, so the public API doesn't break.
- With it the checked intensity is the decoder's λ(x,m) + β q(m), with β = 5e-13 Hz. A GMM's unresolved positions are then scored instead of refused.
- Without it the background is left out, as before.
- Effect on real data (sh_bg vs sh_nobg, 1000 held-out spikes per shank, 8 shanks):
  - KDE: up to 6e-12.
  - J16 mark GLM: up to 3e-13.
  - RS58 probe mixture: `v` up to 2.4e-5.
  - RS58 mark GLM: one spike of 1000 has marks far from every component. Its `v` moves 0.30 (IRCM) and 0.31 (MDCI), its MDCI `u` moves 1.6e-3, and the shank's smallest per-coordinate KS p-value changes by 14% relative.
  - No KS decision at α = 0.05 changes; chi-square and multivariate KS are identical.

**Equivalence table** (largest absolute change; "restructure only" is the new code without the background vs the pre-change `final_cpu` outputs):

| Algorithm | Restructure only, IRCM | Restructure only, MDCI | Background effect | Decisions changed |
|---|---|---|---|---|
| KDE | u 1.2e-7, v 0 | u 1.7e-7, v ≤1e-14 | ≤6e-12 | 0 |
| Mark GLM | ≤1.8e-13 | u 1.2e-8, v ≤1e-14 | J16 ≤3e-13; RS58 one spike v 0.31, u 1.6e-3 | 0 |
| Probe mixture | u 1.7e-7, v 6e-7 | u 8.8e-7 | v ≤2.4e-5 | 0 |

Against the original base, the worst change overall is u 1.6e-3 and v 0.31, both on that one spike, with 0 decisions changed. The KDE and probe differences come from the decoder's own precision: JAX's default precision for the KDE, float32 kernels for the probe. GMM and diffusion are covered by simulated-fit tests; the real exports have only KDE, mark GLM and probe.

**Chi-square warning:**
- When fewer than one point is expected per sub-cube, it emits a `DataQualityWarning`. It explains that the statistic is nearly fixed (M − n once no two points share a sub-cube) and the test has no power.
- It does not refuse. The Notes are updated and a test was added.

**Costs (CPU, 8 cores, single runs on a shared host):**
- Mark GLM and probe mixture IRCM: 2.9–5.9 s, up from 0.9–1.2 s at 8ffc83921. Peak RSS is up to 2.5 GB, because rates at positions now come from predict's design-matrix path instead of the eigenmode gather.
- KDE MDCI with the reference: 18–41 s, up from 6.7–21.6 s.
- KDE MDCI without the reference: 129–321 s. Predict's kernel repairs every spike exactly when there's no background floor.
- No GPU measurement this round: all 8 lock slots were in use.

**Where sharing wasn't possible, and why:**
1. **Sequential mark CDFs and MDCI's time-integrated masses:** decoding never computes them, so they stay in model checking.
2. **Diffusion per-electrode ground:** predict stores only the summed ground, so it is recomputed with the fit's `_diffuse_fields` + `_ground_at_bins`. That runs in working precision to match the fit-stored values.
3. **KDE ground:** uses the same prepared-density functions one electrode at a time, where predict batches all electrodes.
4. **Probe mixture intensities:** float32, because that is the decoder's kernel precision. Its mark CDFs stay in raw mark units, because the product-of-Student-t background is not a product in whitened coordinates.
5. **`max_candidate_components`:** model checking ignores it. That approximation's intensity doesn't integrate to the ground intensity, so it defines no marked point process to test.

**For your decision:**
- Should `mark_reference` stay optional? With None it behaves as before, with no background. Making it required would be an API break, so I didn't.
- A possible follow-up would bring the mixture IRCM speed back: make predict use the eigenmode gather. That would change predict's outputs by float32 rounding.

**Notes for the pilot (still on 8ffc83921):**
- To get the decoder's intensity on the new head, pass `mark_reference`.
- The exports lack `block_size` and `log_occupancy`, so the new code falls back to defaults for them.
- `GroundOnlyRateMaps` in gof_pilot uses `_log_rates`, which this branch removes.

**Still open from earlier rounds:**
- Multivariate KS degenerates at roughly 10 or more dimensions.
- The probe component-density test was already failing on GPU before this branch.

The harness, logs and outputs (sh_nobg, sh_bg, predict_check, final_checks.log) are in /cumulus/edeno/lowocc/benchmark/gofopt/.
