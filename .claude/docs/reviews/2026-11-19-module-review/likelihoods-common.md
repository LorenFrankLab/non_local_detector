# Likelihood registry and shared likelihood machinery: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `likelihoods/__init__.py`, `likelihoods/common/` (11 files), `likelihoods/encoding_model.py`, `likelihoods/mark_reference.py`, `likelihoods/no_spike.py` under `src/non_local_detector/`.

How this was checked. The behaviour finding (B1) was reproduced with a script against a SciPy reference. The eight engineering findings were checked by reading the code, its callers and the tests. For three of them (E1, E2, E5) a short script was also run, because the deciding fact was a runtime value (which block size a detector stores, which rows are flagged and what compiles, how far a closed form is from the function); those scripts count and compare, they do not time anything. Every performance effect size below is therefore unmeasured, and each performance section says how to measure it at small size. Scripts were run one at a time from the repository root with `uv run python <script>`; the package was confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py` (JAX 0.9.0, SciPy 1.17.0, macOS arm64 CPU, float32).

Already known? None of the nine is recorded in `CHANGELOG.md` [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in the open issues (31, 81, 139, 180, 181, 231, 232, 233) and PRs (105, 106, 229, 230). Two near misses are named where they apply: the CHANGELOG fixed the clusterless counterpart of E1, and open PR 106 asserts a property that E2 breaks.

Result: 8 confirmed, 1 partly confirmed, 0 refuted, 0 unverified. Two are medium (E1, E2, both performance on the detector path); the rest are low. No finding changes a decoded value.

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/`.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| likelihoods-common.E1 | performance | confirmed (mechanism; effect unmeasured) | medium | [likelihoods/__init__.py:313](src/non_local_detector/likelihoods/__init__.py#L313) | A detector given any `sorted_spikes_algorithm_params` dict without `block_size` stores `block_size=100` in every fitted KDE model (10,000 with `None`); it cannot be changed without refitting. |
| likelihoods-common.E2 | performance | confirmed (mechanism; effect unmeasured) | medium | [common/kernel_density.py:902](src/non_local_detector/likelihoods/common/kernel_density.py#L902) | In the clusterless KDE Local path, zero-padded spike rows are re-evaluated in log space when the arena is more than about 12 bandwidths from the coordinate origin, and each distinct flagged count compiles about eight small kernels. |
| likelihoods-common.B1 | contracts | confirmed | low | [common/kernel_density.py:710](src/non_local_detector/likelihoods/common/kernel_density.py#L710) | A rejected refit of a fitted `KDEModel` leaves the new samples paired with the old weights; direct `KDEModel` users only. |
| likelihoods-common.E3 | maintainability | partly confirmed | low | [common/kernel_density.py:418](src/non_local_detector/likelihoods/common/kernel_density.py#L418) | The eager KDE entry points and custom-subclass branches have no caller in `src`; the added statement that the production evaluator has no independent reference is wrong. |
| likelihoods-common.E4 | maintainability | confirmed | low | [common/spike_rows.py:124](src/non_local_detector/likelihoods/common/spike_rows.py#L124) | `memo_kde` returns a cached value only when a chunk is recomputed in the replay or two Local groups share an environment, and at 1e6 2-D samples its 32 MiB budget cannot hold one chunk's two entries. |
| likelihoods-common.E5 | maintainability | confirmed | low | [no_spike.py:153](src/non_local_detector/likelihoods/no_spike.py#L153) | The No-Spike likelihood builds a per-neuron count matrix and a neuron scan where each bin's total count gives the same value to float32 rounding; `_time_bin_sizes` duplicates `rows.durations()` bitwise. |
| likelihoods-common.E6 | performance | confirmed (mechanism; effect unmeasured) | low | [common/kernel_density.py:821](src/non_local_detector/likelihoods/common/kernel_density.py#L821) | On 1-D position, every `kde_log_density` call re-sorts the model's samples on the host and uploads the keys: once per chunk for occupancy and once per electrode per chunk. |
| likelihoods-common.E7 | performance | confirmed (mechanism; effect unmeasured) | low | [common/position.py:50](src/non_local_detector/likelihoods/common/position.py#L50) | `get_position_at_time` passes the whole position timeline to `interpn`, which checks it twice per call; four clusterless Local paths call it per electrode per chunk. |
| likelihoods-common.E8 | performance | confirmed (mechanism; effect unmeasured) | low | [mark_reference.py:367](src/non_local_detector/likelihoods/mark_reference.py#L367) | The No-Spike mark term rounds host float64 densities to float32, moves them and their row ids to the device and reduces there, once per electrode per chunk. |

## Confirmed and partly confirmed findings

### likelihoods-common.E1 (medium, mechanism confirmed, effect unmeasured): sorted KDE `block_size` is 100 once any params dict is given

What is wrong. The registry holds `default_params={"block_size": 10_000}` for `sorted_spikes_kde` ([likelihoods/__init__.py:313](src/non_local_detector/likelihoods/__init__.py#L313)), the fit itself defaults to `block_size: int = 100` ([sorted_spikes_kde.py:338](src/non_local_detector/likelihoods/sorted_spikes_kde.py#L338)), and `_resolve_fit_params` replaces the defaults with a user dict: `resolved = dict(record.default_params if params is None else params)` ([likelihoods/__init__.py:427](src/non_local_detector/likelihoods/__init__.py#L427)). So tuning an unrelated option, as `docs/tutorials/06_choosing_and_checking_models.py:361` does with `{"position_std": 20.0}`, silently fits with 100. The value is stored in each `KDEModel` (`sorted_spikes_kde.py:422, 451`) and read back at predict (`_kde_leaf_groups`, line 147); it is not in `execution_settings`, so it cannot be changed after the fit.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E1.py`, through `SortedSpikesDecoder.fit` on the test suite's small simulation:

```
params=None                                   -> occupancy block_size 10000, marginal block sizes {10000}
params={'position_std': 3.5355339059327378}   -> occupancy block_size 100, marginal block sizes {100}
```

The same script evaluates the package's own block-size helpers on shapes only (nothing is computed or timed) to count sequential steps at a realistic size:

| path | block_size 10,000 | block_size 100 |
| --- | --- | --- |
| fit, marginal densities at 10,000 interior bins, 4,096 padded spikes per neuron (`_batched_kde_rows`) | 16 models x 625 rows: 16 steps per batch | 16 models x 6 rows: 1,667 steps per batch |
| fit, occupancy at 10,000 bins against 1e6 position samples (`_kde_block_rows`) | 67 rows: 150 steps | 67 rows: 150 steps |
| Local predict, 300 neurons (13,952-row count blocks), 4,096 spikes per neuron (`traced_block_kde`) | 2 blocks per neuron, unrolled | 140 blocks per neuron, `lax.map` loop |

So the reviewer's step counts hold for the per-neuron marginal KDEs at fit and in the Local likelihood. The occupancy pass against a long position timeline is not affected: the 256 MiB kernel budget binds either way. How much slower the 100-row path is for sorted KDE is not measured. The only measurement is the clusterless one in the CHANGELOG (line 547: 2.8x and 3.5x on an A100 for two datasets and 4x on CPU, between 100 and 10,000), where the same mismatch was fixed by moving the fit's default to 10,000.

Reach. Public detector path: any sorted-spikes detector with `sorted_spikes_algorithm="sorted_spikes_kde"` (the default) and a params dict that omits `block_size`. It is not a regression: v0.6.9 had the same pair (detector default dict with 10,000, fit default 100, user dict replacing the default), so stored Spyglass parameter rows behave as they always did. The local Spyglass checkout (17159e194) does not set `block_size` itself.

Known? The replace-not-merge rule is documented (CHANGELOG line 368: "A user dictionary still replaces the defaults rather than merging with them") and pinned by `tests/models/test_algorithm_default_params.py::test_user_params_replace_the_defaults`. Its consequence for sorted KDE's block size is not recorded anywhere, and the fit docstring still says "by default 100" (`sorted_spikes_kde.py:361-362`).

Tests. `test_default_table_is_pinned` pins the registry value and `test_default_position_bandwidth` compares registry and fit signature for `position_std` only. No test compares them for `block_size`, so none fails today.

Direction of a fix. Give the fit the detectors' value as its own default, as the clusterless KDE fit already has; the registry entry then has nothing left to say (which is the reviewers' one-line item about `default_params` existing for one entry). Merging defaults under a user dict is the alternative, but it reverses a documented and tested rule.

To measure at small size: time `detector.fit` and a Local-state `predict` for both parameter sets with about 32 neurons, 1,000 position bins and 20,000 time bins, after one warm-up call each, on CPU and on a GPU host.

Reproduction: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E1.py` (its final assertion fails until both detectors store the same block size).

### likelihoods-common.E2 (medium, mechanism confirmed, effect unmeasured): zero-padded spike rows are repaired in log space, and each flagged count compiles

What is wrong. `compute_local_log_likelihood` pads each electrode's decode-spike positions with zero rows to a power of two (`padded_spike_count` without `fine`, then `pad_rows`, [clusterless_kde.py:2249-2266](src/non_local_detector/likelihoods/clusterless_kde.py#L2249)) and evaluates the occupancy density at all of them with `true_kde_log_density` and no `keys` (line 2280), so every point is scaled by the kernel's peak. A zero row far from every occupancy sample has a scaled sum below the flag threshold `n * tiny / (4 * eps)` ([kernel_density.py:1181-1184](src/non_local_detector/likelihoods/common/kernel_density.py#L1181)). `_repair_in_log_space` then re-evaluates each flagged row against every occupancy sample and writes the results back with `values.at[index].set(exact[: index.size])` ([kernel_density.py:896-902](src/non_local_detector/likelihoods/common/kernel_density.py#L896)). The kernel is evaluated on the padded index, but the slice and the scatter use the unpadded count, so each distinct count is a new shape. Padding rows carry the dropped row id (`spike_row_ids(selection, n_padded)`), so the repaired values are never used.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E2.py`.

One call, 2,000 samples uniform in [100, 200]^2, bandwidth 3.5, 600 real points padded to 1,024:

```
A  zero-padded: flagged real rows 0/600, flagged padding rows 424/424
A  edge-padded: flagged real rows 0/600, flagged padding rows 0/424
A  a row farther than 12.1 bandwidths (42 cm at 3.5 cm) from every one of 2,000 equal-weight samples is always flagged
```

The 12.1-bandwidth bound does not depend on the sample count (the threshold and the largest possible sum both scale with it).

Through `NonLocalClusterlessDetector.fit` and `predict(n_chunks=10)` on one small 2-D recording (6,000 bins, 4 electrodes, 360 spikes each, 164 interior bins), decoded twice: with the arena at [0, 90]^2, and translated to [105, 195]^2 with nothing else changed. The origin decode runs first, so every kernel the two share is already compiled:

| | arena [0, 90]^2 | arena [105, 195]^2 |
| --- | --- | --- |
| Local occupancy calls (electrode x chunk) | 40 | 40 |
| calls that repaired rows | 0 | 37 |
| padding rows repaired in log space | 0 | 736 of 2,080 padded spike rows (35%) |
| real rows repaired | 0 | 0 |
| distinct flagged counts | 0 | 20 |
| XLA compilations during `predict` | 74 (first decode, everything) | 164, all new |
| state probabilities sum to 1 | yes | yes |

The 164 compilations of the translated decode are `broadcast_in_dim` 26, `add` 24, `select_n` 24, `_broadcast_arrays` 21, `scatter` 20, `dynamic_slice` 19, `_squeeze` 19, `gather` 6 and `log_space_kde_log_density` 5: about eight small kernels per distinct flagged count, more than the slice and scatter the reviewer named. Changing only the chunking (`n_chunks=7`, new padding counts) compiled 78 more kernels in the translated arena after the origin arena had compiled everything a new chunking needs; it repaired 448 padding rows over 21 distinct counts.

What is not measured: the time of the extra log-space pass and of the compilations at realistic size. The repaired share is the padding share of a power-of-two size, 0-50% of the rows of each call, and each repaired row costs a pass over every occupancy sample. The number of compilations is bounded by the number of distinct (padded size, flagged count) pairs seen in a process, not by the number of chunks.

Reach. Public detector path: any clusterless KDE detector with a Local state whose visited positions all lie more than about 12 position bandwidths (42 cm at the default 3.54 cm) from the coordinate origin. That is ordinary for 2-D arenas in camera coordinates. Linear tracks, whose linearized position starts at 0, are not affected, and neither is the sorted KDE Local path, which pads nothing and scatters through `padded_index` inside its jitted kernel (`sorted_spikes_kde.py:270`).

Known? No. Open PR 106 (`perf/streaming-recompiles`) states that after one warm-up chunk, fixed-length chunks with varying spike counts "compile nothing more" for `clusterless_kde`; the translated arena above is a case where that does not hold.

Tests. None covers it. `tests/likelihoods/test_clusterless_kde_padding.py` (lines 369-513) counts `_cache_size()` of two jitted kernels, not eager compilations, and its track is a circle of radius 10 cm centred at (15, 15): 11.2 cm, about 3.2 bandwidths, from the origin, so no padding row is flagged. `test_true_log_density_matches_log_space_evaluation_in_and_beyond_tails` checks repaired values only.

Direction of a fix. Pad the spike positions with a row that is not flagged (the last real row, as `_scaled_kde_log_density` already does for its own block padding), or keep padding rows out of the flags; and write repairs back through the padded index so the scatter has few shapes. The reviewers' related one-line item (`fine=True` padding caps the padding at 25%) reduces the same cost.

To measure at small size: time the second (warm) `predict` of each arena in the script with 32 electrodes, 20,000 bins and `n_chunks=20`, and separately the first `predict` after changing `n_chunks`, on CPU and on a GPU.

Reproduction: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E2.py` (its final assertions fail until the translated arena repairs no padding row and compiles nothing new).

### likelihoods-common.B1 (low, confirmed): a rejected refit leaves a half-fitted `KDEModel`

What is wrong. `KDEModel.fit` assigns `self.samples_ = samples` (line 710) before `validate_weights(weights, samples.shape[0])` (line 714) can raise; `self.weights_` is assigned only afterwards (line 715). After a `ValidationError` on an already fitted model, the new samples are paired with the previous weights, and `predict` uses the pair as is.

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.B1.py`:

```
first fit   : predict(3.0) = 0.004432   reference N(3|0,1) = 0.004432
refit raised: ValidationError
after failed refit: samples_ = [0.0, 1.0, 2.0, 3.0] (the rejected call's)
                    weights_ = [0.0, 0.0, 0.0, 1.0] (the first fit's)
predict(3.0) after failure = 0.398942   (first fit gave 0.004432; x90.0)
different sample count: samples_.shape (6, 1), weights_.shape (4,), predict raises TypeError
```

The first value matches SciPy's `norm.pdf(3)`; after the failed refit the density at 3 is the kernel peak, 90 times larger.

Reach. Low-level API only. The four `KDEModel(...)` constructions in `src` (`sorted_spikes_kde.py:422, 451`, `clusterless_kde.py:1658, 1712`) each fit a fresh instance and let the error propagate, so no detector keeps such a model. Only a direct user who catches the error and keeps the object is affected.

Tests. `tests/likelihoods/test_kde_common.py::test_kde_model_fit_rejects_invalid_weights` (line 226) checks that a fresh model raises; nothing inspects a model after the failure.

Direction of a fix. Validate the weights before assigning `samples_`.

Reproduction: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.B1.py`.

### likelihoods-common.E3 (low, partly confirmed): eager KDE entry points have no production caller; one supporting statement is wrong

What holds. Searched `src`, `tests`, `docs`, `notebooks`, `scripts`, `benchmarks`, `research` and the local Spyglass checkout (17159e194, which imports only detector classes, `Environment`, transitions, initial conditions, `ObservationModel`, `analysis` and `figurl`):

- `KDEModel.predict` and `predict_log`: the only call in `src` is `model.predict_log(...)` at `kernel_density.py:824`, inside the branch for a `KDEModel` subclass. Other uses are tests (`test_kde_common.py`, `test_local_poisson_accumulation.py` and a few single calls elsewhere) and notebooks under `notebooks/02_likelihood_models/` (four of them use `KDEModel`, `block_kde` or `kde`); nothing in `docs/`.
- `gaussian_pdf` (`kernel_density.py:75`): used only by `scripts/profile_log_kde_optimization.py:22, 31` and re-exported in `common/__init__.py`; no test. (`simulate/sorted_spikes_simulation.py` has its own function of the same name.)
- `_compiled_block_kde`, `_compiled_block_log_kde`: called only from the many-block branches of `block_kde` and `block_log_kde` (lines 223, 610). A trace never reaches them: `_traced_blocks` calls the blocked form only when there are at most 8 blocks (lines 341-342), and `block_kde` recomputes the same block size. So they run only for eager calls, which come from `KDEModel.predict`/`predict_log` and tests.
- `type(model) is not KDEModel` branches of `kde_log_density` and `kde_log_densities`: the only subclass anywhere is in `tests/likelihoods/test_kde_density_preparation.py:104`. Old pickles name `non_local_detector.likelihoods.common.KDEModel`, which resolves to the class itself, so they do not take the branch.
- `predict_log=` and `policy=` of `prepared_kde_log_density` and `prepare_kde_local_inputs`: the only occurrence is the pass-through at `kernel_density.py:1391`.

What is wrong in the finding. It says the only SciPy reference for the Gaussian KDE checks `KDEModel.predict`/`predict_log`, "while the production evaluator `kde_log_density` is compared with its sibling". `tests/likelihoods/test_kde_nonlocal_profiles.py::test_sorted_kde_nonlocal_profile_matches_gaussian_reference` compares fitted place fields, which the fit builds with `kde_log_density` and `kde_log_densities` (`sorted_spikes_kde.py:426, 467`), with a float64 SciPy reference computed from the encoding positions. The production evaluator does have an independent reference, through the fit.

Reach. Low-level API only. `KDEModel`, its two methods and `gaussian_pdf` are exported names, so removing them is a public-API decision; the private names and the two unused parameters are not.

Direction. If the eager paths go, `local_kde_reference` in `tests/likelihoods/test_local_poisson_accumulation.py:189` needs a reference that is not `model.predict` (SciPy, as `test_kde_nonlocal_profiles.py` does).

### likelihoods-common.E4 (low, confirmed): the prediction-scoped KDE cache rarely returns anything

What is wrong. `SpikeTimeOrder.memo_kde` ([spike_rows.py:124-150](src/non_local_detector/likelihoods/common/spike_rows.py#L124)) is an LRU of at most 32 MiB and 256 entries. Its two users key by the chunk: positions by `kde_local_position:{row_start}:{row_stop}` and the ids of `(position_time, position, environment, time_grid)` (`kernel_density.py:1377-1379`), densities by the ids of `(model, samples_, weights_, std, points)` (line 1318). Deciding lines:

- One prediction evaluates each (environment, encoding group, is_local) once per row request (`computed_likelihoods` in `models/base.py:1906-1967`), and each prediction has its own `SpikeTimeOrder` (`models/base.py:1777`). A key is requested again only when (a) the checkpointed replay recomputes a chunk that did not fit the replay cache, which defaults to 16 GiB (`checkpointed_inference.py:78, 470-476`), or (b) two Local likelihood groups share one environment, where the second group can reuse the first's position entry (by reading; not run). Ordinary four-state detectors have neither on recordings whose likelihood fits 16 GiB.
- Each entry is charged the `nbytes` of its sources as well as its value (lines 137-140). With 1e6 2-D float64 position samples the position entry costs 8 + 16 = 24 MB plus the chunk, and the occupancy-density entry 8 + 4 = 12 MB (float32 samples and weights) plus the chunk: 36 MB together against 33.6 MB, so storing the density evicts the position entry. A replayed chunk then recomputes its positions, which are a new array, so its density key misses too. Above 1.4e6 samples the position entry alone exceeds the budget and is never stored.

So at the sizes where the replay recomputes chunks, the cache holds at most one of a chunk's two entries. The reviewer's description is accurate; (b) is a second hit path the finding did not name, in an uncommon configuration.

Reach. Internal only; results are unaffected.

Tests. `tests/likelihoods/test_kde_density_preparation.py` repeats one request on one `SpikeTimeOrder` with 5-sample inputs (the first test also replaces `model.weights_` between calls) and checks the byte budget with a patched 64- or 128-byte limit. None runs a chunked decode.

Direction. Decide whether the replay case is worth the LRU, the byte accounting and three tests; if it is, key and charge entries so that a chunk's two entries can coexist (do not charge arrays the caller already holds).

To check at small size: wrap `SpikeTimeOrder.memo_kde` to count calls whose key is already present during a chunked `predict` (expect 0 with the default replay cache), then repeat with `replay_cache_bytes=0` and `_KDE_PREPARATION_BYTES` scaled down to the small data.

### likelihoods-common.E5 (low, confirmed): No-Spike builds per-neuron counts where totals suffice

What is wrong. With one rate for every neuron the value is `N_bin * log(rate * dt) - n_neurons * rate * dt`. `predict_no_spike_log_likelihood` ([no_spike.py:153-178](src/non_local_detector/likelihoods/no_spike.py#L153)) builds an `(n_rows, n_neurons)` int64 matrix per count block with `spike_counts_matrix`, moves it to the device and runs `poisson_row_log_likelihood`, a `lax.scan` over neurons on expected counts broadcast to `(n_rows, n_neurons)` (`common/poisson.py:269-286`). For 300 neurons, `_count_block_rows` gives 13,952 rows per block: a 33 MB host matrix, a 17 MB device copy and a 17 MB broadcast per block, 72 blocks per 1e6 bins. `_time_bin_sizes` (lines 147-150), filled by `no_spike_time_bin_sizes` in `models/base.py:1778-1782`, repeats `rows.durations()`, which is `np.diff` of the requested edges (`time_edges.py:276`).

Evidence. `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E5.py` (20,000 jittered 2 ms bins, 32 neurons, 200-4,000 spikes each; reference in float64 NumPy with totals from `np.histogram`):

```
rate 1e-10 Hz: function vs float64 closed form max |diff| 3.8e-05 on values up to 321.6 (relative 1.2e-07); float32 closed form vs function max |diff| 3.1e-05, bitwise equal rows 18359/20000
rate 0.001 Hz: function vs float64 closed form max |diff| 5.7e-05 on values up to 144.3 (relative 3.9e-07); float32 closed form vs function max |diff| 5.3e-05, bitwise equal rows 2454/20000
rate 0 Hz: rows with spikes are -inf in both: True ; rows without spikes equal 0 in both: True
_time_bin_sizes=np.diff(edges) gives a bitwise identical result: True
rows.durations() equals np.diff(edges)[start:stop] bitwise: True
```

The current function is correct to float32 rounding against the float64 closed form. A float32 closed form is as close but not bitwise equal, so the simplification changes values by up to about 4e-7 of the row value.

Reach. Internal; every detector with a No-Spike state runs it once per chunk. The cost is unmeasured and small beside the position-bin likelihood.

Tests. `tests/likelihoods/test_local_poisson_accumulation.py::test_large_no_spike_request_keeps_bounded_neuron_workspace` asserts exact equality with a per-neuron reference, and `tests/likelihoods/test_prepared_decode_grid.py::test_prepared_no_spike_requests_do_not_scan_the_recording` runs both duration paths against one expected array. Both would need a tolerance or a new reference if the arithmetic changes; the golden regression would need checking, with numbers, before that.

Direction. Removing `_time_bin_sizes`, `no_spike_time_bin_sizes` and the detector's `share_no_spike_bin_sizes` plumbing is value-neutral. Replacing the count matrix and scan with one total count per bin is the part that moves float32 rounding.

Reproduction: `.claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E5.py`.

### likelihoods-common.E6 (low, mechanism confirmed, effect unmeasured): 1-D sample keys are re-sorted on every `kde_log_density` call

What is wrong. `kde_log_density` passes `_sorted_sample_keys(points, model.samples_, model.weights_)` on every call ([kernel_density.py:821](src/non_local_detector/likelihoods/common/kernel_density.py#L821)); for 1-D points that is `np.where`, `np.sort` over all samples and `jnp.asarray` of the result (lines 1041-1043). The keys depend only on the fitted model. Callers during decoding: `prepare_kde_local_inputs` once per chunk for the occupancy model (sorted and clusterless KDE Local paths), and `prepared_kde_log_density(electrode_gpi_model, ...)` once per electrode per chunk (`clusterless_kde.py:2287`). The memo key includes the chunk's points, so nothing is shared across chunks, and a new prediction (each EM iteration) starts again. The sort is the only per-call host work; `np.asarray` of the device samples is cached on the array after its first use.

How hot: `n_chunks * (1 + n_electrodes)` sorts per clusterless KDE decode on a track graph, `n_chunks` for sorted KDE. The share of decode time is unmeasured; the sort is O(n log n) on the host against an occupancy pass of `n_rows * n_samples` kernel evaluations, so it can only matter on a GPU with a long position timeline.

Reach. Internal, on the detector path for 1-D (track-graph) decoding with a Local state. Not handled elsewhere: `kde_log_densities` builds keys once per group, but that is the fit.

Tests. `test_one_dimensional_pass_scales_distant_tails_without_log_space` checks the values the keys give; nothing counts how often they are built.

Direction. Build the keys once per model per prediction (the existing `SpikeTimeOrder.memo`, keyed by the model's leaves) or at fit.

To measure at small size: wrap `kernel_density._sorted_sample_keys` with a counter during a 1-D clusterless KDE Local decode over k chunks (expect `k * (1 + n_electrodes)`), and time one call on the occupancy samples against one chunk's occupancy pass.

### likelihoods-common.E7 (low, mechanism confirmed, effect unmeasured): `get_position_at_time` checks the whole timeline on every call

What is wrong. Without `encoding_support`, `get_position_at_time` calls `scipy.interpolate.interpn((time,), position, spike_times, ...)` with the full arrays ([position.py:50-52](src/non_local_detector/likelihoods/common/position.py#L50)). In the installed SciPy 1.17.0, `interpn` runs `_check_points(points)` (`_rgi.py:770`) and then builds a `RegularGridInterpolator`, whose constructor runs it again (`_rgi.py:314`). `_check_points` does `np.asarray(p, dtype=float)` and `np.all(p[1:] > p[:-1])` over every sample (`_rgi.py:26-27`): per call, two comparison passes over the timeline, each with a boolean temporary of one byte per sample, to interpolate one electrode's spikes in one chunk.

How hot: once per electrode per chunk in the Local path of all four clusterless algorithms (`clusterless_kde.py:2231`, `clusterless_gmm.py:1495`, `clusterless_diffusion.py:1603`, `clusterless_mark_glm.py:1167`), so `n_electrodes * n_chunks` scans of the position timeline per decode. The per-chunk call in `prepare_kde_local_inputs` is memoized and is not part of this. Time per call is unmeasured.

Reach. Internal, on the detector path for any clusterless detector with a Local state.

Tests. `tests/likelihoods/test_row_slice_edge_cases.py::test_fixed_row_request_does_not_allocate_per_position_sample` bounds host memory growth per position sample, not time, and the reviewer notes its allowance admits the one-byte-per-sample temporaries.

Direction. Interpolate on the slice of the timeline that covers the request, as `select_spikes_in_rows` already restricts `np.digitize` to the request's interior edges for the same reason.

To measure at small size: time `get_position_at_time(time, position, time[:10] + 1e-4)` for 1e4 and 2e4 samples (expect time proportional to the sample count), and count calls per decode by wrapping the function in one clusterless module.

### likelihoods-common.E8 (low, mechanism confirmed, effect unmeasured): the No-Spike mark term goes to the device once per electrode

What is wrong. `mark_reference_log_likelihood` gets each electrode's log densities from `MarkReference.log_density`, which works in NumPy float64 on the host (`mark_reference.py:119-138`), then calls `sum_spikes_into_rows(log_density, selection)` and adds the result to a device total ([mark_reference.py:364-367](src/non_local_detector/likelihoods/mark_reference.py#L364)). `sum_spikes_into_rows` pads the host values, converts them to a float32 device array and passes host row ids to `deterministic_row_sum` (`spike_rows.py:385-391`), which moves the ids to the device and reduces there: `jax.ops.segment_sum` on CPU, a padded segmented scan elsewhere (`reductions.py:252-281`). That is two host-to-device transfers, one dispatched reduction and one device add per electrode per chunk, for values and row indices that are all on the host. The float64 densities are rounded to float32 before they are summed.

How hot: `mark_reference_log_likelihood` is called once per row request by `_no_spike_mark_log_likelihood` (`models/base.py:3428-3442`) for every clusterless detector with a No-Spike state, so `n_electrodes * n_chunks` round trips per decode. Time is unmeasured and small beside the per-electrode mark likelihood.

Reach. Internal, on the detector path.

Tests. `tests/models/test_no_spike_mark_reference.py` checks the term against a SciPy Student-t reference at `rtol=1e-5` and that chunked requests agree; both would hold with a host sum (the values would move by float32 rounding, since the sum would be rounded once instead of per spike).

Direction. Accumulate each electrode's row sums on the host in float64 and move one array per chunk to the device.

To measure at small size: time `mark_reference_log_likelihood` for 32 electrodes and 20 row slices of a 20,000-bin grid against the same sums with `np.bincount(selection.bin_ind, weights=log_density, minlength=n_rows)`, after a warm-up call.

## Refuted and unverified findings

None of the nine is refuted or unverified.

One statement inside a confirmed finding is wrong: E3's claim that `kde_log_density` is tested only against its sibling (see E3; `test_kde_nonlocal_profiles.py` gives it a float64 SciPy reference through the fit).

## Additional one-line items that were looked at

These were read while checking the findings; none was run and none looked serious enough to verify further.

- `spike_counts_matrix` returns float64 `np.zeros((n_rows, 0))` for an empty population and int64 otherwise: true as written (`spike_rows.py:645-646`).
- The `poisson.py:77-78` comment "Every block has this shape" is stale: true, blocks have `_emission_block_rows(n_bins)` rows, a multiple of 64.
- The fit docstring at `sorted_spikes_kde.py:361` gives the default as 100 while detectors use 10,000: true, and it is E1.
- `log_kde` documents its `LOG_EPS` floor for a KDE without mass (`kernel_density.py:507-509`); `block_log_kde`'s docstring does not: true.
- Outside this unit, sorted KDE Local kernel: `jax.lax.map(..., batch_size=16)` at `sorted_spikes_kde.py:294-299` maps `traced_block_kde`, whose block rows come from one neuron's samples (`_traced_blocks`), so 16 neurons each take the 256 MiB kernel budget. By reading, the workspace can reach 16 x 256 MiB whenever a neuron has more than about 6,700 encoding spikes at `block_size=10,000`. Not run (it needs about 4 GB, the limit set for this review). It belongs to whoever verifies the sorted KDE unit.
- Outside this unit, `clusterless_kde.py:2249` pads decode spikes to a power of two: true, and it sets the size of E2's waste.

## Reviewers' notes, copied for the record

### Behaviour reviewer

Coverage: Read in full (all under src/non_local_detector/likelihoods/): __init__.py, encoding_model.py, mark_reference.py, no_spike.py and all 11 files of common/ (kernel_density.py in three slices). Followed calls into time_edges.py, models/base.py (likelihood dispatch, mark-reference fit, execution settings), models/_persistence.py, models/_input_validation.py (_missing_bins, off-grid and unit warnings), model_format codecs, clusterless_spikes.py, Environment.get_bin_ind, v0.6.9 sources, CHANGELOG [Unreleased], audit overview and phase 9. Skimmed: test names and a few test bodies. Not reached: EncodingSupport internals, algorithm fit/predict bodies. Nothing was executed.

Checked and found sound: Checked by reading and hand-tracing; no correctness defect found. Spike ownership in select_spikes_in_rows (left-closed bins, closed final edge, NaN/unsorted mask path, chunk tiling, one-bin grids). _poisson_nonlocal_log_likelihood block count, lead and edge/interior blocks; matrix and xlogy paths agree. Segmented scan and unique-index scatter (traced examples). Student-t reference normaliser and weighted location/scale; No-Spike and background units, including electrodes without a reference. Gaussian and mark-kernel normalisers; log_kde offset; scaled-pass flag threshold; 1-D nearest-key scale with inf padding. snap_off_track_positions edge ties. Legacy encoding-key upgrade order; v0.6.9 parameter rows pass _resolve_fit_params; execution-setting names match encoding keys. kde() default GPU precision is unchanged, as recorded in audit phase 9 item E.

Additional one-line items (not verified here unless listed above):

- log_kde and block_log_kde return the finite floor LOG_EPS (about -34.5) for a KDE with no samples or no positive weight, while block_kde returns 0 density. Every in-package consumer (KDEModel.predict_log, log_space_kde_log_density) overrides it to -inf, so only direct callers see it; block_log_kde's docstring does not mention the floor.
- interpolate_weights_at_spike_times without encoding_support uses np.interp, which gives spikes outside the position timeline the end weights rather than 0 (the docstring states the assumption). No src caller takes this branch: both _group_spike_mask calls in models/base.py pass the support, so it is reached only by direct calls and tests.
- select_spikes_in_rows (and so get_spikecount_per_time_bin, predict_no_spike_log_likelihood and mark_reference_log_likelihood called directly) silently drops NaN spike times along with out-of-range ones; only the out-of-range case is documented. Detectors raise DataError on NaN spike times first, so this is direct-call only.
- LikelihoodAlgorithm is a frozen dataclass with eq=True but stores default_params as a MappingProxyType, so hash(record) raises TypeError. Nothing in src hashes a record.

### Engineering reviewer

Coverage: Read in full: likelihoods/__init__.py, encoding_model.py, mark_reference.py, no_spike.py and all 11 files of likelihoods/common/. Tests read in full: test_kde_common.py, test_kde_tail_density_ratios.py, test_kde_density_preparation.py, test_common_package.py, test_padding_helpers.py; in part: test_algorithm_contract.py, test_row_slice_edge_cases.py, test_local_poisson_accumulation.py, test_clusterless_kde_padding.py, tests/models/test_no_spike_mark_reference.py, test_algorithm_selection.py, test_algorithm_default_params.py. Followed callers into clusterless_kde.py, sorted_spikes_kde.py, models/base.py, time_edges.py. Only listed: test_deterministic_spike_reduction.py, test_sorted_nonlocal_accumulation.py, test_log_kde_batch_invariance.py. Not reached: GMM, diffusion and mark-GLM use of the helpers. Nothing was run; every cost figure is an estimate.

Checked and found sound: _poisson_nonlocal_log_likelihood takes `lead` as a traced value and sizes blocks from n_rows alone, so chunks do not recompile. select_spikes_in_rows digitizes only the request's interior edges. _kde_block_rows and _batched_kde_rows bound kernel workspaces by dtype-aware bytes. Padding sizes match their docstrings. The submodule layering stated in common/__init__.py matches the imports. No plan or phase references in names or docstrings. Tests have independent references for the Student-t mark reference, weighted log_kde, Poisson emissions and segment sums (both reduction paths); real old-main pickles in tests/compat_data cover legacy encoding-key detection. The kde() default-precision product is already recorded in audit phase 9 item E.

Additional one-line items (not verified here unless listed above):

- repair_flagged (common/marks.py:38) repeats the cond/fori_loop control flow of _repair_flagged_in_groups (clusterless_kde.py:113); it is the group_size=1 case with a different callback signature.
- common/__init__.py lists 44 underscore names in __all__; 20 have no importer in src, tests, docs or scripts (e.g. _EMISSION_BLOCK_ROWS, _UNROLLED_KDE_BLOCKS, _kde_log_scale, _relative_weights, _traced_blocks).
- _PREDICT_KEYWORDS, _CLUSTERLESS_PREDICT_KEYWORDS and _ENCODING_MODEL_KEYS (likelihoods/__init__.py:287-297) are read only by tests/likelihoods/test_algorithm_contract.py; the detector hard-codes the same keywords in models/base.py:1949-1962.
- LikelihoodAlgorithm.default_params, its MappingProxyType wrapper and __getstate__/__setstate__ exist for one entry (sorted KDE block_size); making 10,000 the fit's own default would let all of it go.
- Docs: fit_mark_references (mark_reference.py:232-236) omits the mark GLM's sqrt(mark_reg_covar) scale; the poisson.py:77-78 comment 'Every block has this shape' is stale since blocks are _emission_block_rows(n_bins) rows; compute_log_mark_kernel_gemm keeps a name for a method it no longer uses.
- Docs: prepared_kde_log_density, prepare_kde_local_inputs, poisson_row_log_likelihood and log_space_kde_log_density are exported without Parameters/Returns sections; the fit docstring at sorted_spikes_kde.py:361 says block_size defaults to 100 while detectors use 10,000.
- validate_bandwidth's float32-representability branch (common/validation.py:88-97) has no test.
- spike_counts_matrix returns float64 np.zeros((n_rows, 0)) for an empty population but int64 otherwise (common/spike_rows.py:646).
- Outside this unit: sorted_spikes_kde.py:292-296 vmaps traced_block_kde over 16 neurons, each with its own 256 MiB kernel budget, so the local kernel's workspace can reach about 4 GiB; kde_log_densities divides the budget by the batch (_batched_kde_rows), this path does not.
- Outside this unit: clusterless_kde.py:2249 pads decode spikes to a power of two (up to 2x) although each padded row costs a pass over every occupancy sample; padded_spike_count(..., fine=True) caps padding at 25%.
