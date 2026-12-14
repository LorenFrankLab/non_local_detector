# Clusterless likelihoods: KDE and diffusion: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `likelihoods/clusterless_kde.py`, `likelihoods/clusterless_diffusion.py`, `likelihoods/clusterless_spikes.py` under `src/non_local_detector/`.

How this was checked. The two behaviour findings (B1, B2) were reproduced with scripts; B1 is compared with a float64 NumPy evaluation of the same estimator, with the true rate, with an unmasked run and with `clusterless_diffusion`, and then through `ClusterlessDecoder.fit`. The eight engineering findings were checked by reading the code, its callers and the tests. Each also has a short script, because the deciding fact was a runtime value: what XLA compiles (E1, E5, E6), how many kernels compile (E2), how many kernel evaluations run (E4), whether two constructions give the same bits (E3), which path a setting selects (E7), and how many spikes one existing test flags (E8). Those scripts compile, count and compare. Nothing was timed, so every performance effect below is unmeasured, and each performance section says how to measure it at small size. All runs: macOS arm64, XLA:CPU, JAX 0.9.0, float32. Nothing was checked on a GPU.

Already known? None of the ten is recorded in `CHANGELOG.md` [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in the open issues (31, 81, 139, 180, 181, 231, 232, 233) and PRs (105, 106, 229, 230). Three near misses are named where they apply: the audit plan's phase 4 states that the KDE is bounded in unvisited bins, which B1 contradicts for one configuration; `docs/hardware_settings.md` says first-call compilation grows with the number of distinct electrode sizes, of which E2 is one concrete source; and the host re-sort mentioned inside E2 is `likelihoods-common.E6` in the neighbouring report.

Result: 8 confirmed, 1 partly confirmed, 1 refuted, 0 unverified. Four are medium (B1 correctness; E4, E2, E3 performance), five are low, and E1 is refuted.

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/`. Each is run from the repository root with `uv run python <script>` and states its observed output at the top.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| clusterless-kde-diffusion.B1 | correctness | confirmed | medium | [likelihoods/clusterless_kde.py:1702](src/non_local_detector/likelihoods/clusterless_kde.py#L1702) | With a spatial mask crossed at 3.3 cm per tracking sample, the fitted KDE intensity past the mask edge is 2.6x the true rate at 11 cm, 87x at 31 cm and 6,950x at 51 cm; no warning. |
| clusterless-kde-diffusion.E4 | performance | confirmed (counts; time unmeasured) | medium | [likelihoods/clusterless_kde.py:2280](src/non_local_detector/likelihoods/clusterless_kde.py#L2280) | The KDE Local path makes about 95 position-only kernel evaluations (occupancy at every bin and spike, each electrode's ground process at every bin) for each evaluation of the marked kernel, and they grow with the square of the recording length. |
| clusterless-kde-diffusion.E2 | performance | confirmed (mechanism; time unmeasured) | medium | [likelihoods/clusterless_kde.py:2287](src/non_local_detector/likelihoods/clusterless_kde.py#L2287) | The KDE Local path compiles one ground-process density kernel per electrode per row count; one batched kernel gives the same values to 9.5e-7. |
| clusterless-kde-diffusion.E3 | performance | confirmed (mechanism; time unmeasured) | medium | [likelihoods/clusterless_diffusion.py:635](src/non_local_detector/likelihoods/clusterless_diffusion.py#L635) | Above 8,192 bins at the default budget, diffusion kernel columns are rebuilt for every spike block (about 39 times the flops of the product they feed at 10,000 bins); half of every build is a matmul with a one-hot matrix that a row gather reproduces bit for bit. |
| clusterless-kde-diffusion.B2 | contracts | confirmed | low | [likelihoods/clusterless_diffusion.py:491](src/non_local_detector/likelihoods/clusterless_diffusion.py#L491) | A direct diffusion fit accepts 1,000 feature rows for 900 spike times and pairs them by row; 895 of 900 spikes get another spike's features. Detectors refuse the input. |
| clusterless-kde-diffusion.E5 | maintainability | confirmed | low | [likelihoods/clusterless_kde.py:1065](src/non_local_detector/likelihoods/clusterless_kde.py#L1065) | The estimator's workspace bound is tested without `log_occupancy`, which production always passes; with it the workspace grows by one copy of the position kernel (33.7 and 49.0 MiB against the test's 32 MiB bound). |
| clusterless-kde-diffusion.E7 | docs | confirmed | low | [likelihoods/clusterless_kde.py:1573](src/non_local_detector/likelihoods/clusterless_kde.py#L1573) | The `enc_tile_size` docstrings and the published reduction page describe a workspace bound, a path selection, a `LOG_EPS` floor and a per-call gate that the code does not have. |
| clusterless-kde-diffusion.E8 | tests | confirmed | low | [tests/likelihoods/test_clusterless_kde_padding.py:317](tests/likelihoods/test_clusterless_kde_padding.py#L317) | `test_high_dimensional_marks_use_the_logsumexp_path` flags 0 of 352 spikes for the exact logsumexp repair; the source has no feature-count branch. |
| clusterless-kde-diffusion.E6 | maintainability | partly confirmed | low | [likelihoods/clusterless_kde.py:338](src/non_local_detector/likelihoods/clusterless_kde.py#L338) | Three implementations of the position log kernel give identical bits; the claimed stacked intermediate of the vmap form does not exist (0.0 MiB workspace), so the streaming form's docstring is wrong about memory. |
| clusterless-kde-diffusion.E1 | performance | refuted | none | [likelihoods/clusterless_diffusion.py:1272](src/non_local_detector/likelihoods/clusterless_diffusion.py#L1272) | XLA folds the per-block `total + scatter_add(zeros, ...)` into an in-place scatter on the running total; the compiled workspace is 84.1 MiB at 8, 20,000 and 200,000 rows. |

## Confirmed and partly confirmed findings

### clusterless-kde-diffusion.B1 (medium, confirmed): KDE intensity grows without bound past a mask edge crossed between tracking samples

**What is wrong.** The KDE fit builds occupancy from the tracking samples with positive weight, each at its own position with its whole interpolation exposure (`clusterless_kde.py:1654-1660`). It places each encoding spike at its interpolated position between its two bracketing samples, using every finite sample, and gives it the linearly interpolated weight (`:1691-1710`). Where the weight steps from 1 to 0 between consecutive samples, a spike a fraction `f` of the way across keeps weight `1 - f` at a position up to one tracking step past the last weighted sample, while that interval's exposure sits on the weighted sample. Past the edge, the spike density is then centred farther out than the occupancy density, and their ratio grows like `exp(step * distance / position_std**2)`. `clusterless_diffusion` bins each spike's weight share with its weighted sample (`clusterless_diffusion.py:495-507`) and zeroes bins whose occupancy is unresolved, so it does not show this.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B1.py`. 0-200 cm arena, 2 cm bins, triangle run at 100 cm/s for 80 s, one electrode with a regular 200 Hz train (true intensity 200 Hz everywhere), `position_std = sqrt(12.5)`, `weights = position < 100`. Fitted `summed_ground_process_intensity` divided by the true rate:

| bin (cm) | KDE, 30 Hz tracking | float64 NumPy, same estimator | KDE, 500 Hz tracking | unmasked run turning at 96.7 cm | `clusterless_diffusion`, 30 Hz |
| --- | --- | --- | --- | --- | --- |
| 91 | 0.9929 | 0.9929 | 1.0000 | 1.014 | 1.0000 |
| 95 | 0.9783 | 0.9783 | 1.0001 | 1.020 | 1.0001 |
| 99 | 1.0135 | 1.0135 | 1.0006 | 0.940 | 1.0002 |
| 101 | 1.080 | 1.080 | 1.0012 | 0.863 | 1.0002 |
| 105 | 1.374 | 1.374 | 1.0034 | 0.689 | 1.0003 |
| 111 | 2.592 | 2.592 | 1.0092 | 0.482 | 1.0003 |
| 121 | 12.50 | 12.50 | 1.025 | 0.301 | 0 (unresolved) |
| 131 | 86.80 | 86.80 | 1.049 | 0.216 | 0 |
| 151 | 6,952 | 6,952 | 1.120 | 0.137 | 0 |
| 199 | 7.25e8 | 7.25e8 | 1.411 | 0.072 | 0 |

- The package matches the float64 evaluation of its own formula to 5.9e-5 over all 100 bins, so this is the estimator and not float32.
- Without a mask (the run that turns round at 96.7 cm) the extrapolated intensity decays like 1/distance and never grows.
- At 30 Hz the largest step is 3.33 cm, below `position_std` = 3.54 cm, so `warn_if_tracking_is_sparse` is silent. Its docstring's error estimate (5e-9 at step = sigma) is for uniform motion away from any edge.
- The reviewer's hand estimates (2.6x, 12x, 85x, 7,000x) are right. At 500 Hz tracking the excess is 4.9% at 31 cm past the edge, 12% at 51 cm and 41% at 99 cm, so "within about 10%" holds at 31 cm and not at 51 cm.
- Inside the trained half the error is at most 2.2% (bin 95).

**Reach.** Public detector path: `ClusterlessDecoder(...).fit(time, position, spikes, features, is_training=position[:, 0] < 100)` stores the same intensities (they match the float64 estimator on the detector's own grid to 5.9e-5) and raises no warning. For that model the non-local expected-count term of one spike-free 2 ms bin is -0.397 nats at 91 cm, -1.04 at 111, -5.0 at 121, -34.7 at 131, -2.8e3 at 151 and -2.9e8 at 199, where the true value is -0.4 everywhere. The marked intensity uses the same encoding positions, weights and occupancy (`:1989-2013`), so it carries the same factor; that was not measured separately.

It needs both of: a mask whose edge is crossed while the animal moves and that leaves bins with no weighted occupancy beyond it (training or an encoding group defined by position or arm), and a tracking step that is a sizeable fraction of `position_std` (video-rate tracking at running speed). A speed-threshold mask has steps of about 0.13 cm at its edges (4 cm/s at 30 Hz), for which the growth factor `exp(step * distance / position_std**2)` is 1.11 at 10 cm; the measured factors above run well below that form (2.6 where it gives 29). That case was computed, not run. The affected bins are ones the user did not train on, so any value there is an extrapolation; what changes is that they are excluded by a penalty of thousands of nats per bin instead of extrapolating at about the edge rate.

The audit plan's phase 4 says the KDE is "already bounded" in unvisited bins. That holds without a mask edge and not with one. The sorted KDE fit builds occupancy and spike positions the same way (`sorted_spikes_kde.py:418`, `:452`); it is outside this unit and was not checked.

**Existing tests.** None covers it. `tests/likelihoods/test_clusterless_weights.py::test_binary_weights_match_subset_fit_clusterless_kde` keeps its encoding spikes (t = 4, 5, 6) well inside the weighted block with steps of 0.1 position units. `tests/models/test_canonical_event_ownership.py` and `tests/models/test_encoding_exposure_mask.py` check event weights at mask transitions, not intensities past a spatial edge. `tests/likelihoods/test_sparse_tracking_warning.py` covers steps larger than `position_std` only.

**Direction of a fix.** Give occupancy and spikes one placement rule at a weight transition (for example each spike's weight share at its weighted bracketing sample, as `clusterless_diffusion` does), or apply an unresolved-occupancy rule to the KDE as the GMM now has. Either changes fitted intensities near every mask edge, so it needs the numerical-validation pass.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B1.py`

### clusterless-kde-diffusion.E4 (medium, counts confirmed, time unmeasured): the KDE Local path is dominated by position-only densities at every bin

**What is wrong.** Per chunk, `compute_local_log_likelihood` evaluates three position-only KDEs exactly: the occupancy model at every row (`prepare_kde_local_inputs`, `clusterless_kde.py:2180`), the occupancy model at every decode spike of every electrode (`:2280-2286`), and each electrode's ground-process model at every row (`:2287`). Each is a dense points-by-samples kernel (`common/kernel_density.py:1162-1171`). The occupancy model keeps one sample per position sample with positive weight (`:1654-1660`), and EM refits it from the decode bins, so when a recording is decoded against a model fitted on it the first term is T x T. The non-local path reads the same densities from the bin grid, fitted once.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E4.py` wraps the three density calls and the marked kernel and adds up points x samples (padded sizes, as the kernels evaluate them). 8 electrodes at 20 Hz, tracking at the 500 Hz decode rate, Local prediction over the fitted recording:

| T bins | occupancy at rows | occupancy at spikes | ground process at rows | marked kernel | position-only / marked |
| --- | --- | --- | --- | --- | --- |
| 5,000 | 2.50e7 | 1.04e7 | 8.00e6 | 4.59e5 | 95 |
| 10,000 | 1.00e8 | 4.14e7 | 3.20e7 | 1.84e6 | 95 |

Doubling the recording multiplies every term by 4. At the finding's sizes (T = 709,000, S = 530,000, 22 electrodes) the same formulas give 5.0e11 + 3.8e11 + 3.8e11 against 1.3e10. A position-only evaluation is cheaper than a marked one (one or two dimensions against position plus marks), so the time ratio is smaller than the count ratio; it was not measured.

**How hot.** Every Local likelihood evaluation: once per chunk per pass, so once per predict and once or twice per EM iteration (structured EM evaluates each uncached chunk twice). `memo_kde` only reuses a chunk's densities within one prediction.

**Reach.** Public detector path, any detector with a Local state and `clusterless_kde`. The T x T term needs position sampled near the decode rate (the maintainer's j16 epoch has 709,321 position samples) or EM with encoding refits; with 30 Hz tracking the ground-process term (T x encoding spikes) is the largest.

**Existing tests.** `tests/likelihoods/test_clusterless_kde_streaming.py::test_local_terms_keep_compiled_workspace_bounded_without_tiling` bounds the marked kernel's workspace. Nothing counts or times the Local path's density evaluations against recording length: `compute_local_log_likelihood` and `prepare_kde_local_inputs` appear in three test files (`test_kde_density_preparation.py`, `test_local_kde_log_stability.py`, `test_clusterless_gmm_log_intensity.py`), which check values, caching and block sizes; no file under `benchmarks/` or `scripts/` passes `is_local=True`; and `tests/likelihoods` has no timing call.

**Direction of a fix.** This is exact work, not redundant work, so removing it is a design choice: merging repeated occupancy samples is exact to rounding (issue 231 reports 40.6% of j16's samples on six points), while evaluating the position-only densities on a fine grid and interpolating is an approximation that needs a stated tolerance.

**How to measure at small size.** Time the warm Local predict of the script at 5,000 and 10,000 bins: about 4x means these terms set the time.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E4.py`

### clusterless-kde-diffusion.E2 (medium, mechanism confirmed, time unmeasured): one compiled ground-process density kernel per electrode per row count

**What is wrong.** `clusterless_kde.py:2287` evaluates each electrode's ground-process model with `prepared_kde_log_density` -> `kde_log_density` -> `_compiled_scaled_kde_log_density` (`common/kernel_density.py:815`, `:864`, `:1209`). That jit is specialised on `model.samples_.shape`, the electrode's own unpadded encoding-spike count, and on the number of rows. The marked kernel beside it pads both, and the fit evaluates the same models with `kde_log_densities` (`:1717-1722`), commented "instead of a compiled kernel for every electrode's sample count".

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E2.py`. Six electrodes with 200 to 210 encoding spikes (one padded size), jit cache entries after clearing:

| step | `_add_electrode_local_terms` | `_compiled_scaled_kde_log_density` |
| --- | --- | --- |
| Local predict, 1,000 rows | 1 | 8 (6 ground-process models, occupancy at rows, occupancy at spikes) |
| second Local predict, 600 rows | 2 | 15 (6 more, plus occupancy at rows) |

`kde_log_densities(gpi_models, points)` on the same six models and 1,000 points leaves one entry in `_compiled_batched_scaled_kde_log_density`, and its log densities differ from the per-model ones by at most 9.5e-7.

**How hot.** Compilation only: electrodes x distinct row counts per process. Dense predict with `n_chunks > 1`, predictions of different lengths and streaming with varying chunk lengths add row counts; checkpointed prediction and structured EM use one (the CHANGELOG entry on `min(chunk_size, n_time)` rows). Compile seconds were not measured here. The project's own figures put a likelihood compile on an A100 at about 1.4 to 2 s (CHANGELOG: "51 (103 s)", "58 compilations, 81 s"), and `docs/hardware_settings.md` reports a first 30 s prediction with 128 electrodes of spread rates at 131 s against 5.6 s once compiled; those are consistent with this kernel being a large share, not proof of it.

**Reach.** Public detector path, any detector with a Local state and `clusterless_kde`. Values are unaffected.

**Existing tests.** `tests/likelihoods/test_clusterless_kde_padding.py::test_electrodes_with_nearby_sizes_share_compiled_kernels` counts only `_add_electrode_log_mark_intensities` and `_add_electrode_local_terms`, so it passes ([1, 1]) while the density kernel compiles per electrode. `tests/likelihoods/test_kde_density_preparation.py` checks block sizes and caching, not compile counts. Draft PR 106 adds a streaming compile-count test for fixed-length chunks, which this does not break (the count depends on row count, not spike count).

**Direction of a fix.** Evaluate the electrodes' ground-process densities for a chunk with the batched, padded helper the fit already uses, before the electrode loop, and extend the kernel-sharing test to count the density kernel. The 1-D host re-sort of each model's samples on every call is the neighbouring report's `likelihoods-common.E6`.

**How to measure at small size.** Time the first and second Local predict of 32 electrodes with distinct encoding counts, then with equal counts.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E2.py`

### clusterless-kde-diffusion.E3 (medium, mechanism confirmed, time unmeasured): streamed diffusion kernel columns are rebuilt per spike block, half of each build through a one-hot matmul

**What is wrong.** Two separate things.

1. `_kernel_columns` (`clusterless_diffusion.py:629-637`) builds an `(n_bins, n_sources)` one-hot matrix and passes it to `heat_kernel_apply`, whose first step is `eigvecs.T @ fields` at HIGHEST precision (`diffusion.py:636`). For a one-hot that product is the basis rows of the sources. This applies to every kernel build: the fit (`_diffuse_fields`), the dense kernel once per prediction, and when streaming the gate bounds once per prediction and every streamed tile.
2. When the dense kernel does not fit half of `memory_budget` (`_dense_kernel_fits`, `:695`), `kernel` is `None` and `_log_marked_field.add_tile` (`:1092-1098`), the body of the tile loop inside `add_block` (`:1242-1280`), the body of the block loop, calls `columns_of(start)` = `_kernel_columns` (`:962-975`). Every tile of columns is therefore rebuilt from the basis for every spike block of every electrode and chunk. The tile index is the inner loop's variable, so XLA cannot hoist the build out of the block loop.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E3.py`.

- `_dense_kernel_fits(8192, 536870912)` is True and `(8193, ...)` is False.
- Columns built from `eigvecs[sources].T` (no one-hot, no first matmul) are bitwise equal to `_kernel_columns` on a connected 2-D grid (484 bins, rank 484) and on a two-room grid (320 bins, 2 components).
- On 2 cm bins in 2-D at the default `position_std`, the auto-selected rank is the full basis (484 of 484): the cutoff eigenvalue 2.21 is above the grid Laplacian's largest, 2. A 10,000-bin grid therefore has rank 10,000.
- For 10,000 bins, rank 10,000, 24,576 padded encoding samples and 8,192 sources, `_effective_block` gives 512 spikes at the default budget. A rebuild costs 2 x n_bins x rank x n_sources flops and the product it feeds n_bins x n_sources x block, a ratio of 2 x rank / block = 39.1. Half of the rebuild is the one-hot matmul.

**How hot.** Item 2 runs per spike block per electrode per chunk, but only above 8,192 bins at the default 512 MiB (or above `sqrt(memory_budget / 8)` bins in general). Item 1 runs in every build; on the dense path that is once per prediction (2 x n_bins^2 x rank flops, half avoidable).

**Reach.** Public detector path with `clusterless_algorithm="clusterless_diffusion"` (opt-in, in no release) on a grid of more than 8,192 interior bins, in practice 2-D arenas. Raising `memory_budget` above `8 * n_bins**2` avoids item 2; the docstring names the switch (`:361-365`) but not its cost.

**Existing tests.** `tests/likelihoods/test_clusterless_diffusion_padding.py::test_a_smaller_memory_budget_only_changes_the_tiling` and `tests/likelihoods/test_clusterless_diffusion.py::test_scorer_workspace_does_not_grow_with_the_square_of_the_bins` check the streamed path's values and workspace. Nothing counts column builds or times the two modes.

**Direction of a fix.** Read the projected coefficients by gathering the sources' basis rows (bitwise equal here, including the per-component mass). For the streamed path, either keep an electrode's source columns across its blocks when they fit the budget or state the cost of the switch in the docstring.

**How to measure at small size.** On a grid of about 2,000 bins, time the second non-local predict with `memory_budget` just above and just below `8 * n_bins**2`.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E3.py`

### clusterless-kde-diffusion.B2 (low, confirmed): a direct diffusion fit pairs unmatched features with spike times by row

**What is wrong.** `fit_clusterless_diffusion_encoding_model` takes `spike_index` from `support.event_basis(electrode_spike_times)` and indexes the features with it (`clusterless_diffusion.py:489-491`). Nothing compares the two row counts, so a features array longer than the spike times is accepted and spike `i` gets feature row `i`. The GMM and mark-GLM fits call `validate_spike_feature_pair` (`clusterless_gmm.py:881`, `clusterless_mark_glm.py:586`).

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B2.py`, 900 spike times (every tenth of 1,000 removed) against the unfiltered (1000, 2) features, whose first column is the row index:

| call | result |
| --- | --- |
| `fit_clusterless_diffusion_encoding_model` | returns, no warning; 966 stored entries read feature rows 0 to 899 only; 895 of 900 spikes carry another spike's features |
| `fit_clusterless_kde_encoding_model` | `IndexError: boolean index did not match indexed array along axis 0; size of axis is 1000 but size of corresponding boolean axis is 900` |
| `fit_clusterless_gmm_encoding_model` | `ValidationError: spike times and waveform features disagree for electrode 0` |
| diffusion fit with 800 feature rows | `IndexError: index 800 is out of bounds for axis 0 with size 800` |
| `ClusterlessDecoder(clusterless_algorithm="clusterless_diffusion").fit` | `ValidationError: spike times and waveform features disagree for electrode 0` |

**Reach.** Direct calls of the fit function only. Detectors validate the pairing before any fit.

**Existing tests.** `tests/likelihoods/test_clusterless_diffusion.py::test_validation_fit` covers rank, budget, block size, bandwidths and non-finite features, not a row-count mismatch. A grep of `tests/` for `disagree` and `validate_spike_feature` finds the GMM check and the predict-side checks only.

**Direction of a fix.** Call `validate_spike_feature_pair` per electrode in the diffusion fit, and in the KDE fit so its error names the electrode.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B2.py`

### clusterless-kde-diffusion.E5 (low, confirmed): the estimator's workspace bound is tested in a mode production never uses

**What is wrong.** Production reaches `estimate_log_joint_mark_intensity` only through `block_estimate_log_joint_mark_intensity` at `clusterless_kde.py:2031-2051`, always with `log_occupancy` (`:1974` fills a missing one) and with a weights array (`padded_samples` returns ones for `None`). The default kernel calls `_score_spikes` directly (`:1242`). So the `log_occupancy=None` mode and the `encoding_weights=None` branch of `_encoding_log_weights` (`:446-449`) are reached only from tests, benchmarks and scripts. With `log_occupancy` and without streaming, `:1070` forms `log_position_distance - normalizer[None, :]`, a full `(n_encoding, n_bins)` array, on every block call. The docstring (`:969-972`) says peak memory is independent of the encoding count.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E5.py` repeats the lowering of `tests/likelihoods/test_log_kde_batch_invariance.py::test_large_encoding_sets_keep_compiled_kernel_workspace_bounded` (512 spikes, 512 bins) and reads `temp_size_in_bytes`:

| encoding rows | position kernel | workspace as the test lowers it | workspace with `log_occupancy` |
| --- | --- | --- | --- |
| 8,192 | 16.0 MiB | 17.7 MiB | 33.7 MiB |
| 16,000 | 31.2 MiB | 17.7 MiB | 49.0 MiB |
| 64,000 | 125.0 MiB | 17.9 MiB | 142.9 MiB |

The production mode adds exactly one copy of the position kernel and exceeds the test's 32 MiB bound at both of the test's sizes.

Callers searched: `src`, `tests`, `docs`, `benchmarks`, `scripts` and the local Spyglass checkout for `estimate_log_joint_mark_intensity` and `log_occupancy=`. No `src` module outside `clusterless_kde.py` calls it, it is not in `__all__`, and Spyglass does not import it. `tests/likelihoods/test_kde_tail_density_ratios.py:220` is the one estimator-level test that passes `log_occupancy`.

**Reach.** The extra copy is on the detector path only with `enc_tile_size` set and `use_streaming=False`, where the caller already holds the position kernel, so the peak roughly doubles. The default path normalizes once per electrode and streaming never forms the kernel. The rest is test coverage.

**Existing tests.** The oracle tests of the reduction (`test_log_kde_batch_invariance.py`, `test_kde_streaming_tiles.py`, `test_clusterless_kde_position_tiling.py`, `test_marked_kde_blocks.py`, `test_streaming_integration.py`) call the estimator without `log_occupancy`. The production mode is covered end to end by predict-level tests such as `test_clusterless_kde_padding.py`.

**Direction of a fix.** Run the reduction oracles and the workspace test with `log_occupancy`, and decide whether the `None` defaults are a kept low-level API or dead. Subtract the normalizer once per electrode or per tile instead of per block call.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E5.py`

### clusterless-kde-diffusion.E7 (low, confirmed): `enc_tile_size` docstrings and the published reduction page describe behaviour the code does not have

**What is wrong.**

- Fit docstring (`clusterless_kde.py:1573-1576`): "bounding the workspace by the tile rather than the encoding count. By default None (one tile of up to 2048 samples)". `None` reduces every sample in consecutive tiles of up to 2,048 rows (`:612-614`), and without `use_streaming` the full `(n_encoding, n_bins)` kernel is built whatever the tile (`:1217`, `:2025`).
- Predict docstring (`:1839-1842`): "a smaller value lowers peak memory further and selects the block-wise path". Any non-None value, including one above 2,048, leaves the compiled default kernel (`:1995`).
- `docs/likelihood_kde_reductions.md` (published, `mkdocs.yml:151`): its formula and Contract section say the result is floored at `LOG_EPS`, and its Gate paragraph says "One scalar condition per call" selects the path and describes a per-tile rescaling for extreme normalizations. The code returns `logaddexp(log_joint, log_background)` with no floor (`:926`), gates per spike (`:666-674`) and repairs flagged spikes with a direct logsumexp (`:801-855`). The page itself says to revisit this "if the flat floor is replaced by a unit-consistent background density", which has happened.

**Evidence.** Read line by line, and `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E7.py`:

- With `use_streaming=False` and one electrode of 3,000 encoding spikes: `enc_tile_size=None` runs the compiled default kernel; 1024 and 4096 both run the block-wise path; in all three `log_kde_distance` receives all 3,072 padded samples. The three results agree to 7.6e-6.
- With marks 20 bandwidths from every encoding mark and `log_background = -inf` the estimator returns -201.554 to -200.939, equal to a float64 brute-force intensity, against `LOG_EPS` = -34.539. With `log_background = -200` it returns -199.808 to -199.670.

**Reach.** Readers of the fit and predict docstrings and of the published page. A user who sets `enc_tile_size` alone to save memory gets no saving and a slower path; results are unchanged. `docs/hardware_settings.md` gives the right advice (`enc_tile_size` with `use_streaming=True`).

**Existing tests.** Prose. `tests/likelihoods/test_kde_streaming_tiles.py::test_position_kernels_are_bounded_by_tiles_not_full_encoding` shows that only streaming avoids the full kernel.

**Direction of a fix.** Say in both docstrings that any `enc_tile_size` selects the block-wise path and that only `use_streaming` avoids the full kernel; rewrite the page's formula, Contract and Gate sections for the background term and the per-spike gate.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E7.py`

### clusterless-kde-diffusion.E8 (low, confirmed): a test named for a logsumexp branch it never reaches

**What is wrong.** `tests/likelihoods/test_clusterless_kde_padding.py::test_high_dimensional_marks_use_the_logsumexp_path` says "Above eight waveform dimensions the kernels take the logsumexp branch." Neither `clusterless_kde.py` nor `common/marks.py` branches on the feature count (the one use of `n_features` outside docstrings, `clusterless_kde.py:644`, sizes the mark kernel's peak). The exact logsumexp runs per spike when the gate at `:666-674` flags it.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E8.py` wraps `clusterless_kde._repair_flagged_in_groups`, the only entry to the repair, with a `jax.debug.callback` and runs that one test by node id: 1 passed; the repair entry ran for 22 blocks of 16 spikes (the compiled default kernel and the test's per-electrode reference) and was asked to repair 0 of 352 spikes. A wrong implementation of the repair therefore passes this test.

**Not established.** The finding also says that no test flags a spike inside the compiled default kernel (`_add_electrode_log_mark_intensities`). No test is written to do so: `rg` over `tests/` for `_add_electrode_log_mark_intensities`, `needs_exact`, `_repair_flagged` and "exact repair" finds the compile-count test and the estimator-level repair tests in `test_log_kde_batch_invariance.py` only. Whether one of the 12 test files that call `predict_clusterless_kde_log_likelihood` flags a spike by accident needs this wrapper run over those files, which this review did not do.

**Reach.** Tests only.

**Direction of a fix.** Rename and redescribe the test as a high-dimensional parity check, and add one predict-level case built to flag spikes in the default kernel, asserting the flagged count as well as the values.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E8.py`

### clusterless-kde-diffusion.E6 (low, partly confirmed): three implementations of the position log kernel; the memory hazard is not there

**What is right.** `log_kde_distance` (`clusterless_kde.py:281-334`, vmap over dimensions), `log_kde_distance_streaming` (`:337-424`, `fori_loop`) and `common/kernel_density._log_kernel_matrix` (`:98-128`, trace-time loop) are the same function. Callers: the vmap form at `clusterless_kde.py:1052`, `:1217`, `:2025`; the loop form at `:651`, `:712`; `_log_kernel_matrix` in the Local path and the fits. The first two clamp the bandwidth at `EPS`; the third does not.

**What is wrong in the finding.**

- The memory part. The reviewer left unverified whether the vmap form holds an `(n_dims, n_samples, n_eval)` intermediate. It does not on XLA:CPU: compiled for 2,000 points x 20,000 samples x 2 dimensions (152.6 MiB output) all three have a 0.0 MiB workspace. XLA fuses the stack into the sum.
- "common/kernel_density.py:98-128 does neither" (clamp, or accumulate in the default float type). It does accumulate into `jnp.zeros((n_samples, n_eval))` (`:121`), as the streaming form does.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E6.py`: on 300 points x 500 samples in 1, 2 and 3 dimensions the three agree bit for bit (max |difference| 0, values up to 3.8e3). With a zero bandwidth the first two return finite clamped values and `_log_kernel_matrix` returns NaN; fits validate bandwidths, so production never passes one.

**Consequence.** The duplication is real and harmless today. What the result does show is that `log_kde_distance_streaming`'s docstring is wrong on XLA:CPU ("reducing peak memory from O(D x n_samp x n_eval) to O(n_samp x n_eval)", "10x memory reduction"). Not checked on a GPU.

**Reach.** Internal.

**Existing tests.** `tests/likelihoods/test_clusterless_kde_optimization.py::test_log_kde_distance_matches_scipy` checks the vmap form; `tests/likelihoods/test_kde_streaming_tiles.py` compares streamed and precomputed kernels through the estimator. None compares the three or their workspace.

**Direction of a fix.** One helper for the log position kernel, and correct or drop the streaming docstring's memory claims after checking the same lowering on a GPU.

**Reproduction.** `.claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E6.py`

## Refuted and unverified findings

### Refuted

**clusterless-kde-diffusion.E1: each diffusion spike block scatters into a fresh full (n_rows, n_bins) array.** The source does say that (`clusterless_diffusion.py:1272-1277`), and the traced StableHLO has, in the block loop's body, a zero broadcast of the output's shape, a scatter into it and an add to the running total. XLA does not run it that way. Its algebraic simplifier rewrites `x + scatter_add(zeros, ids, u)` to `scatter_add(x, ids, u)`: the optimized module's loop body has one output-shaped instruction, a scatter whose operand is the loop carry, and no output-shaped broadcast, add or copy.

`uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E1.py` compiles the production kernel as `test_dense_scorer_stays_within_its_memory_budget` does (512 bins, 4,096 encoding samples, 4 blocks of 1,024 spikes) for three output heights:

| n_rows | output | `temp_size_in_bytes` |
| --- | --- | --- |
| 8 | 0.0 MiB | 84.1 MiB |
| 20,000 | 39.1 MiB | 84.1 MiB |
| 200,000 | 390.6 MiB | 84.1 MiB |

The reviewer predicted a workspace growing with the output (over 1.6 GB at their shape). It does not grow, and at 200,000 rows it is a fifth of the output, so no output-sized temporary exists; a scatter that was not in place would need one. Forcing the off-CPU reduction (`deterministic_segment_sum`, then `total + ...`) and compiling with XLA:CPU gives the same: 84.2 MiB at all three heights. The finding's scenario also overstates the block count: the package's helpers give an effective block of 2,048 and 264 blocks for 22 electrodes, not 1,024 and about 530.

Limits of this refutation: XLA:CPU with JAX 0.9.0. Not checked on a GPU or on JAX 0.12, which CI installs; lowering the kernel with the same shapes there would settle both. The reviewer's side remark stands: the two workspace tests lower with an 8-row total, so they would not notice if a future XLA stopped folding this.

### Unverified

None. One sub-claim of E8 (whether any other test flags a spike in the default kernel by accident) is not established; see E8.

## Reviewers' coverage, sound-code notes and additional items

Copied from the two reviews so the record is complete. Neither reviewer ran code.

### Behaviour reviewer

**Coverage.** Read in full: `likelihoods/clusterless_kde.py`, `clusterless_diffusion.py`, `clusterless_spikes.py`. Followed calls and read: `common/{numerics, reductions, marks, padding, position, weights, validation}.py` in full, most of `common/kernel_density.py` and `spike_rows.py`, `log_bin_duration_evidence`, `mark_reference.py`, `encoding_time.py` (`EncodingSupport`, `prepare_encoding_support`), `diffusion.py` (`build_laplacian`, `heat_kernel_apply`, device basis, `resolved_occupancy`), `Environment.get_bin_ind`, detector likelihood/row/mask code, the registry. Skimmed: test names, CHANGELOG [Unreleased], plan overview and phase 3, git log/diffs. Not reached: `time_edges.py`, `model_format`, diffusion graph construction and rank selection. No code was run.

**Checked and found sound.** KDE scaled-GEMM: shift keeps n_enc-term sum below 1/(2 tiny); window formula and exact-repair gate match a per-term loss bound of tiny*exp(shift); overlapping final encoding/position tiles masked; zero-weight padding drops out. KDE units: mean_rate*0.002 with LOG_EPS and log(dt/0.002) equals Hz form; local and non-local use the same weights, bandwidths and expected-count term. Diffusion: kernel columns are unit-mass mass-kernel columns on unequal bins; occupancy, ground and marked fields share H; dropped-source gate and log-space repair; dense/streamed source layouts and kernel_gain indexing; boundary spikes binned with their samples. No -1 bin indices reach bincount or gathers. Phase 3 changes are complete in this unit.

**Additional one-line items** (not verified here unless a note follows):

- `clusterless_diffusion.py:817` `log_intensity_scale` forms `weight_total * bin_sizes` in float32; a positive total encoding weight below about 1e-38/bin_size underflows to 0, giving a +inf scale and inf/NaN intensities (degenerate EM weights only; ends in a NaN `DataError` rather than a silent result).
- `clusterless_diffusion.py:1516` the local path raises on any NaN in position for direct callers, including rows outside `row_slice`, while the KDE local path keeps NaN rows visible; detectors replace NaN rows first, so only direct calls differ.
- `clusterless_kde.py:1945-1970` predict with `is_local=True` silently ignores `enc_tile_size`, `pos_tile_size` and `use_streaming`; the docstring does not say so. *Read while checking E7: the Local call passes none of the three; agrees.*
- `clusterless_diffusion.py:365-369` docstring says kernel values near 4e-7 of the column's peak, but `FIELD_RESOLUTION` cuts at 1e-6. *Read: `FIELD_RESOLUTION = max(float32 eps, 1e-6)` = 1e-6 (`diffusion.py:72`, `:79`); agrees.*
- `clusterless_diffusion.py:892-894` the stable re-sort for models stored before bin-sorting cannot be reached by a stored model, because every such model lacks `diffusion_operator` and is refused at line 1430; only a test exercises it. *Checked against history: the fit has sorted by bin since `5a4047d8` (2026-10-07) and the operator marker dates from `559775f4` (2026-11-09), so the claim holds; `tests/likelihoods/test_clusterless_diffusion.py::test_encoding_spikes_are_bin_sorted_and_legacy_unsorted_models_still_predict` is the test.*

### Engineering reviewer

**Coverage.** Read in full: `clusterless_kde.py`, `clusterless_diffusion.py`, `clusterless_spikes.py`; `common/marks.py`, `padding.py`, `reductions.py`, `spike_rows.py`, `numerics.py`; most of `common/kernel_density.py`. Read parts of `diffusion.py` (rank choice, `heat_kernel_apply`, device basis) and `models/base.py` (likelihood dispatch, predict defaults). Tests read in full: `test_clusterless_kde{,_optimization,_padding,_position_tiling,_gemm,_streaming}.py`, `test_kde_streaming_tiles.py`, `test_streaming_integration.py`, `test_kde_density_preparation.py`; partly: `test_log_kde_batch_invariance.py`, `test_kde_tail_density_ratios.py`, `test_clusterless_diffusion.py` (about 40%), `test_clusterless_diffusion_padding.py`, `test_clusterless_mark_background.py`. Names only: the remaining `tests/likelihoods` files. Not reached: `tests/models`, `model_checking` callers, benchmarks, scripts, notebooks. Nothing was run.

**Checked and found sound.** Static jit arguments are hashable and stable (ints, bools, a float `position_std`). Encoding samples, decode spikes and sources are padded to bucketed sizes, and padded device copies, electrode layouts, the dense kernel and its bounds are memoised once per prediction. No host sync inside the compiled kernels; running totals are donated. Overlapping final tiles are masked consistently in the linear and exact reductions. Every private helper in the three files has a production caller (rg over src, tests, docs, notebooks, scripts, benchmarks). KDE reduction tests use an independent float64 reference across tilings, streaming, gradients, NaN and repair; diffusion has hand-computed absolute likelihoods, unequal bin volumes and an exact-repair oracle. Documented defaults match signatures.

Two of these need a qualifier after this verification: "padded to bucketed sizes" does not hold for the ground-process models of the KDE Local path (E2), and "KDE reduction tests use an independent float64 reference" holds for a mode production does not use (E5).

**Additional one-line items** (not verified here unless a note follows):

- performance: `clusterless_kde.py:2001` pads decode marks and backgrounds by repeating the last spike (`_pad_with_last_row`, docstring still says "keeps block maxima"); if that spike is flagged for exact repair every padding row is repaired too. Zero padding with `pad_rows`, as the local and diffusion kernels use, removes the helper and the hazard.
- performance: `clusterless_diffusion.py:1631` recomputes `log_intensity_scale` eagerly per electrode per chunk although it equals the unit scale plus the `rate_offset` already computed at line 1614; line 1634 also gathers `kernel_gain[sources]` and `kernel_floor[sources]` eagerly on every call instead of once with the memoised layout.
- performance: the dense diffusion kernel and its bounds are memoised on the per-prediction `SpikeTimeOrder` (`clusterless_diffusion.py:1474-1505`), so each EM iteration or predict call rebuilds them (about 2*n_bins^2*rank flops); the device basis next to them is cached on the environment. *Related to E3 item 1: half of that build is the one-hot matmul. Whether a `SpikeTimeOrder` outlives one EM iteration was not checked.*
- performance: `clusterless_kde.py:2249` pads local decode spikes to a power of two (up to 2x) before the occupancy KDE at spike positions, the path's largest per-spike cost; `padded_spike_count(fine=True)` exists for such kernels. *The E4 counts include this padding (occupancy at spikes: 1.04e7 for 1,600 spikes x 5,000 samples).*
- maintainability: `clusterless_diffusion.py:183-209` and `233-256` re-implement the finite, positive and shape checks of `common.validate_bandwidth`, which the KDE fit uses, and lack its float32 overflow/underflow check.
- maintainability: `clusterless_kde.py:598-610` re-validates streaming inputs that the only streaming caller already validated at 1032-1045; unreachable from production.
- tests: `tests/likelihoods/test_clusterless_diffusion.py::test_agreement_with_kde_simple_geometry` asserts median Spearman > 0.6 where its docstring records about 1.000, so a wrong bandwidth or normaliser would still pass it.
- tests: duplicates: `test_clusterless_kde_position_tiling.py::test_log_space_no_tiling_vs_tiling` is a subset of `::test_various_tile_sizes`, and `test_clusterless_kde_gemm.py::test_gemm_vs_loop_mark_kernel` of `::test_gemm_various_feature_dimensions`; both compare the implementation with itself.
- tests: `tests/likelihoods/test_clusterless_diffusion.py::test_fit_densities_are_finite_and_nonnegative` asserts only finiteness and sign, which clipping at EPS and at zero guarantees.
- docs: `tests/likelihoods/test_clusterless_diffusion.py::test_geometry_no_barrier_leak` docstring still says the density "floors there (LOG_EPS)"; the background now explains the spike.
