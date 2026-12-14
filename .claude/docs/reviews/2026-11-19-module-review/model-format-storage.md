# Saved-model format and result store: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `src/non_local_detector/model_format/` (six files) and `src/non_local_detector/result_store.py`.

How this was checked. The four behaviour findings were each reproduced with a script run from the repository root with `uv run python <script>` (package confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`; NumPy 2.4.1), through a detector's public `fit` / `save_model` / `load_model` / `predict`. The eight engineering findings were checked by reading the code and the tests; one small script (E7) also saved a fresh fit of every registered algorithm to see what the files hold, which bears on E2, E6 and E7. No test was run. Nothing under `src/` or `tests/` was changed.

Result: 11 confirmed, 1 partly confirmed (B4), 0 refuted, 0 unverified. Two are medium (B1, E1); the rest are low. None is recorded in `CHANGELOG.md` under [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in an open issue or PR. B1 is the same defect as `environment-time.B3` in this review (found from the environment side).

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/`.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| model-format-storage.B1 | correctness | confirmed | medium | [_detector.py:679](src/non_local_detector/model_format/_detector.py#L679) | A detector fitted on float32 position (no track graph, no `position_range`, NumPy 2) holds a float32 grid; `load_model` rebuilds it in float64, the dtype test discards the stored grid, and `predict` raises "Encoding model was fit on a different environment grid". |
| model-format-storage.E1 | tests | confirmed | medium | [test_frozen_files.py:26](tests/model_format/test_frozen_files.py#L26) | Only two stored `.nld` files (both KDE) are decoded against a stored reference. No file written by an earlier commit holds a GLM, GMM, mark-GLM, covariate transition or stored transition block; four more old files (KDE, diffusion, MRF) are loaded but their decode is refused. |
| model-format-storage.B3 | contracts | confirmed | low | [result_store.py:69](src/non_local_detector/result_store.py#L69) | A completed result store directory is mode 0700 whatever the umask (0755 / 0775 expected); `save_model` files follow the umask. |
| model-format-storage.B2 | contracts | confirmed | low | [_detector.py:641](src/non_local_detector/model_format/_detector.py#L641) | `infer_track_interior=np.True_` fits, then `save_model` raises `TypeError: Object of type bool is not JSON serializable`. |
| model-format-storage.B4 | contracts | partly confirmed | low | [_detector.py:482](src/non_local_detector/model_format/_detector.py#L482) | A 1x1 fit-data block is neither stored nor rebuildable, so `save_model` fails, but only for a user-registered `block_needs_fit_data` transition. The built-in `EmpiricalMovement` never gets there: its fit on a one-bin grid raises `IndexError` first. |
| model-format-storage.E2 | tests | confirmed | low | [_detector.py:542](src/non_local_detector/model_format/_detector.py#L542) | No test asserts that a fresh fit saves an empty `stored_transition_blocks`. It does today (ten fresh fits: all eight algorithms dense, the two KDE ones also structured), and a `_same_block` that always returned False would pass every test. |
| model-format-storage.E3 | tests | confirmed | low | [_detector.py:393](src/non_local_detector/model_format/_detector.py#L393) | The covariate-design branch of the rebuild check (presence and values) is never run with a mismatch. |
| model-format-storage.E5 | performance | confirmed (mechanism; effect unmeasured) | low | [_codec.py:341](src/non_local_detector/model_format/_codec.py#L341) | A list of arrays is written from one `np.concatenate` copy that the encoder keeps alive until the save ends; once per save. |
| model-format-storage.E4 | performance | confirmed (mechanism; effect unmeasured) | low | [_detector.py:917](src/non_local_detector/model_format/_detector.py#L917) | Every `save_model` builds a second complete continuous transition and compares it block by block through `np.ix_` copies; once per save. |
| model-format-storage.E6 | docs | confirmed | low | [_container.py:214](src/non_local_detector/model_format/_container.py#L214) | Every array member is deflated whatever its size; the module docstring says members of 4096 bytes or less are stored. |
| model-format-storage.E7 | tests | confirmed | low | [_codec.py:555](src/non_local_detector/model_format/_codec.py#L555) | No test decodes a valid `$item` node, and no built-in model writes one, so the success path never runs in the suite. It works when called directly. |
| model-format-storage.E8 | tests | confirmed | low | [test_refusals.py:308](tests/model_format/test_refusals.py#L308) | `test_an_unchanged_rebuild_is_checked_once` decodes once and checks a flag; it passes if every decode repeats the check. |

## Confirmed findings

### model-format-storage.B1 (medium, confirmed): a model fitted on float32 position cannot decode after `save_model` / `load_model`

**What is wrong.** `get_grid` hands position to `np.histogramdd` in its own dtype ([environment.py:2186](src/non_local_detector/environment.py#L2186)); on NumPy 2 the edges, and so the centres, are float32. A load rebuilds the grid with `fit_place_grid_from_edges`, which casts the stored edges to float64 ([environment.py:1294](src/non_local_detector/environment.py#L1294)) and recomputes the centres in float64. `_with_stored_grid` exists to put the stored arrays back when the rebuild is within tolerance, but `_same_within_tolerance` returns False on `rebuilt.dtype != saved.dtype` ([_detector.py:679](src/non_local_detector/model_format/_detector.py#L679)), so the float64 rebuild is kept. Its centres are not the float32 centres cast to float64, and the encoding model's exact grid hash (`environment_grid_fingerprint`, which hashes the arrays as `<f8`) no longer matches.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B1.py`, `SortedSpikesDecoder` with `sorted_spikes_kde` on 2,000 simulated samples, position shifted by 0.37:

| position dtype | fitted edges / centres | loaded edges / centres | centres equal | `loaded.predict` |
| --- | --- | --- | --- | --- |
| float64 | float64 / float64 | float64 / float64 | yes | decodes; posterior differs from the original by 0.0 |
| float32 | float32 / float32 | float64 / float64 | no, max difference 9.54e-7 | `ValidationError: Encoding model was fit on a different environment grid` |

`NonLocalSortedSpikesDetector` fails the same way. At the `Environment` level (fit, then rebuild from the fitted edges, compare the hash): 1-D float32 and 2-D float32 differ; 1-D float64, 1-D int64, and 1-D float32 with `position_range` match (with a range the edges come from Python floats and are float64).

The load itself raises nothing and warns nothing. The error at decode blames a refit by another detector or "a saved model loaded on another platform or version", neither of which happened.

**Reach.** Public detector path: `fit` on float32 position, an environment without a track graph and without `position_range`, then `save_model`, `load_model`, `predict`. The original detector and a pickle of it are unaffected. NumPy 1.x was not run; by reading, its `linspace` promotes float32 scalar endpoints to float64, so the lowest-dependency job is probably unaffected, which also means CI on NumPy 1.26 would not show it.

**Existing tests.** None fits on float32 position. `tests/model_format/test_cross_platform_grid.py` covers a rebuild a few ulp off in the same dtype.

**Fix direction.** Make the fitted grid float64 whatever the position dtype (cast where the grid is built), or let the load keep the stored arrays when they match in value across dtypes. Add a float32 fit to the round-trip tests. One fix serves this and `environment-time.B3`.

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B1.py`

### model-format-storage.E1 (medium, confirmed): most stored model kinds are only ever read by the code that wrote them

**What is wrong.** Stored saved-model zips must keep loading across versions. The only test that reads a file written by an earlier commit and decodes it against a stored posterior is `test_a_frozen_file_loads_and_decodes_as_when_saved`, over two files ([test_frozen_files.py:26](tests/model_format/test_frozen_files.py#L26)).

**Evidence.** Six zip-format model files are checked in. Read with `unzip -p <file> config.json state.json`:

| file | algorithm | discrete transition | stored blocks | codec tags present | tested how |
| --- | --- | --- | --- | --- | --- |
| `format_v1/nonlocal_sorted_1d.nld` | sorted_spikes_kde | DiscreteStationaryCustom | 0 | `$graph`, `$scalar`, `$tuple`, `$environment` | load and decode against reference |
| `format_v1/nonlocal_clusterless_2d.nld` | clusterless_kde | DiscreteStationaryCustom | 0 | `$ragged`, `$fill`, `$tuple`, `$environment` | load and decode against reference |
| `main-11d9b3de/contfrag_clusterless_2d_structured_model.pkl` | clusterless_kde | DiscreteStationaryDiagonal | 0 | `$ragged` | load; decode refused |
| `main-11d9b3de/nonlocal_clusterless_diffusion_tmaze_model.pkl` | clusterless_diffusion | DiscreteStationaryCustom | 0 | `$ragged`, `$fill`, `$graph` | load; decode refused |
| `main-11d9b3de/nonlocal_sorted_spikes_diffusion_tmaze_model.pkl` | sorted_spikes_diffusion | DiscreteStationaryCustom | 0 | `$graph` | load; decode refused |
| `main-11d9b3de/nonlocal_sorted_spikes_mrf_tmaze_model.pkl` | sorted_spikes_mrf | DiscreteStationaryCustom | 0 | `$graph` | load; decode refused |

No file holds `sorted_spikes_glm`, `clusterless_gmm` or `clusterless_mark_glm` state (`TensorSplineBasis`, `GaussianMixtureModel`, `MarkMixture`), a covariate transition (`$dataframe`, `$categorical`, `$series`: zero in all six), a stored transition block, a `$dict` or a `$item`. The reviewer's statement is slightly too strong in one respect: the diffusion and MRF encodings are read from old files, though only as far as loading.

A wrong change that still passes: rename a field of `MarkMixture` in the dataclass and in `_builtins.py` together. `test_builtin_types_store_every_dataclass_field` checks only that the two agree, and the round-trip tests write and read with the same code.

**Reach and context.** The format is unreleased, so no such files exist outside the repository yet. `CHANGELOG.md` ("Format version 1 is frozen ... a sorted-spikes and a clusterless `.nld` file") and `CONTRIBUTING.md` ("one small file per detector family") state the two-file set as the policy, so this is a decision to revisit, not an oversight. It is cheapest before the release: after it, format-1 files must come from the released version and may not be regenerated.

**Fix direction.** Before the release, add format-1 files for the kinds that store something the two KDE files do not (GLM, GMM, mark GLM, a covariate transition, an `EmpiricalMovement` block), each with its decode.

### model-format-storage.B3 (low, confirmed): a published result store is mode 0700 whatever the umask

**What is wrong.** The store is built in a `tempfile.mkdtemp` directory ([result_store.py:69](src/non_local_detector/result_store.py#L69)), which the standard library creates owner-only, and published by renaming it ([result_store.py:219](src/non_local_detector/result_store.py#L219)). Nothing sets the mode afterwards.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B3.py`:

| umask | plain `mkdir` | result store directory | `manifest.json` inside |
| --- | --- | --- | --- |
| 022 | 0755 | 0700 | 0644 |
| 002 | 0775 | 0700 | 0664 |

Through a detector under umask 002: the `save_model` file is 0664; the directory from `predict(inference_mode="checkpointed", chunk_size=100, result_path=...)` is 0700.

**Reach.** Public detector path (checkpointed `predict` and EM with `result_path`). Another user in the same group cannot list or open the store until the owner runs `chmod`. Nothing is lost or wrong for the owner.

**Existing tests.** None reads a mode (`st_mode`, `chmod`, `umask` do not appear in `tests/core/test_result_store.py` or `test_checkpointed_inference.py`).

**Fix direction.** Give the directory the umask's mode before or at publish (create it with `os.mkdir` under a unique name, or `chmod` to `0o777 & ~umask`).

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B3.py`

### model-format-storage.B2 (low, confirmed): `save_model` raises a bare `TypeError` when `infer_track_interior` is a NumPy bool

**What is wrong.** For an environment without a track graph, `_environment_state` writes `grid.infer_track_interior` into the state document as it is ([_detector.py:641](src/non_local_detector/model_format/_detector.py#L641)); every other value there goes through the encoder or is a Python value (`max_dense_bytes` is cast with `int` in `LazyGraphDistances`). `json.dumps` has no handler for `np.bool_`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B2.py`: with `infer_track_interior=True` the model saves and loads. With `np.True_` or `np.False_` the fit succeeds and `save_model` raises `TypeError: Object of type bool is not JSON serializable`. No file and no `.partial` file is left.

**Reach.** Public detector path, for a detector built with a NumPy bool (for example a flag computed with `mask.any()`), on an environment without a track graph. The fit is not lost; the message does not say which value is at fault. Not checked: whether a Spyglass parameter row can deliver a NumPy bool here (DataJoint is not installed in this environment).

**Existing tests.** None. `tests/model_format/test_codec.py` round-trips `np.bool_` through the encoder alone.

**Fix direction.** Pass the value through the encoder like its neighbours, or store `bool(...)` (None must stay None).

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B2.py`

### model-format-storage.B4 (low, partly confirmed): a 1x1 fit-data block is not stored, but the built-in transition cannot reach it

**What is real.** `_data_blocks` skips a fit-data block when either side has one bin ([_detector.py:482](src/non_local_detector/model_format/_detector.py#L482)), as "built from the one-bin rule". `_one_bin_block` returns None unless exactly one side has one bin ([transition_operators.py:1748](src/non_local_detector/transition_operators.py#L1748)), so a 1x1 block is built by the transition's own `make_state_transition`. At save, the rebuild calls it with `_RebuildContext()`, which has no position.

**What is not.** The reviewer's scenario, `EmpiricalMovement` on a one-bin grid, never reaches `save_model`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B4.py`, `SortedSpikesDecoder` on `Environment(place_bin_size=100.0, position_range=((0.0, 30.0),))` (one bin):

| transition | fit | `save_model` |
| --- | --- | --- |
| `Identity()` | ok | ok, loads |
| `EmpiricalMovement()` | `IndexError: index -1 is out of bounds for axis 0 with size 0` in `Environment.get_bin_ind` ([environment.py:1703](src/non_local_detector/environment.py#L1703)) | not reached |
| registered custom transition, `block_needs_fit_data=True` | ok | `ValueError` from its own `make_state_transition`, raised in `_blocks_a_load_would_change` |

The same custom transition on the default many-bin grid saves and loads with stored blocks `((0, 0),)`.

**Reach.** A user-registered transition that reads the fit data, on a state space where both states of a block have one bin. No built-in configuration.

**Existing tests.** `test_one_bin_environment` uses `Identity` and `Uniform`; no test registers a type with `block_needs_fit_data=True`.

**Fix direction.** Skip a fit-data block only when exactly one side has one bin, matching `_one_bin_block`, here and in the same test at [_detector.py:531-532](src/non_local_detector/model_format/_detector.py#L531). The `IndexError` from `get_bin_ind` on a one-bin 1-D grid is a separate defect outside this unit (see Notes).

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.B4.py`

### model-format-storage.E2 (low, confirmed): no test that a fresh fit stores no transition blocks

**What is wrong.** `_blocks_a_load_would_change` stores, densely, every block that `_same_block` says differs from a rebuild ([_detector.py:542](src/non_local_detector/model_format/_detector.py#L542)). The two assertions on stored blocks in the tests (`tests/model_format/test_scenarios.py:187` and `:227`) are both for `EmpiricalMovement`. The round-trip helper excludes `_rebuild_check_` from its comparison (`tests/model_format/_compare.py:26`), and a stored block decodes to the same posterior as a rebuilt one.

**A wrong implementation that passes.** `_same_block` returning False always: every block of every model is then written to the file, and a large structured model fails to save with "too large to store", while the small test models round-trip unchanged.

**Current behaviour is correct.** The E7 script saved a fresh `NonLocal*Detector` fit of each of the eight algorithms with the dense transition, and the two KDE algorithms with `transition_representation="structured"`: `stored_transition_blocks` was `[]` in all ten files.

**Sub-claim not established.** That the mixed-representation branch ([_detector.py:574-583](src/non_local_detector/model_format/_detector.py#L574)) has no test: by reading, none of the checked-in pickles gives a held and a rebuilt state space of different representation, but this was not confirmed with a coverage run. If that branch does return False the block is stored, which is the safe direction.

**Fix direction.** Assert `loaded._rebuild_check_.stored_blocks == ()` in the round-trip test for each algorithm and representation.

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.E7.py` (prints `stored_transition_blocks` per file).

### model-format-storage.E3 (low, confirmed): the covariate-design fingerprint check has no test

**What is wrong.** `_RebuildCheck.mismatches` compares three structures. `tests/model_format/test_refusals.py` perturbs the first two (`RandomWalk.make_state_transition`, `environment.get_centers`, `_euclidean_random_walk`). The third, the rebuilt patsy design of a covariate transition ([_detector.py:393-405](src/non_local_detector/model_format/_detector.py#L393)), is never given a mismatch: the strings "covariate design" and "(presence)" appear nowhere under `tests/`, and no test patches a discrete transition's `make_state_transition` or `_column_summary`.

**A wrong implementation that passes.** Delete lines 393-405. The covariate round-trip tests compare the reloaded design with the fitted one on the same machine, which holds with or without the check.

**Reach.** A model with a covariate-dependent discrete transition whose design is rebuilt differently after a patsy or NumPy change would decode with the changed design instead of asking for a refit.

**Fix direction.** One more case in `test_a_changed_rebuild_refuses_to_decode_but_still_loads`: a saved covariate model, loaded with the design scaled by a factor outside the tolerance.

### model-format-storage.E5 (low, confirmed mechanism, effect unmeasured): a list of arrays is copied whole on save and the copy is kept

**What is wrong.** `Encoder._list` writes a list of same-shaped arrays as one member from `np.concatenate(arrays)` ([_codec.py:341](src/non_local_detector/model_format/_codec.py#L341)). `_array` registers its argument with `_new_ref`, which appends it to `self._alive` ([_codec.py:214-218](src/non_local_detector/model_format/_codec.py#L214)). In `detector_documents` the encoder is a local that lives to the end of the function, past the transition rebuild at line 917. `ArrayWriter`'s docstring says "saving holds no second copy".

**How often.** Once per `save_model`, for each list of two or more distinct arrays of one dtype and trailing shape. In the checked-in clusterless KDE file these are `encoding_spike_waveform_features` and `encoding_positions` (the per-electrode marks and positions). The E7 script found 2 `$ragged` nodes in the clusterless KDE and mark-GLM files, 3 in the clusterless diffusion file, and none in the GMM and sorted-spikes files.

**Size.** Not measured. The extra memory is the size of the lists themselves: marks are stored float64, so 1e6 encoding spikes with 4 marks is 32 MB of marks copied once. To measure at small size: under `tracemalloc`, encode `[a, b]` with two distinct 4 MB float64 arrays through `Encoder(ArrayWriter(zipfile.ZipFile(io.BytesIO(), "w")))` and compare the peak with encoding `a` alone.

**Existing tests.** `tests/model_format/test_memory.py` sets one plain array as `log_likelihood_` on a sorted-spikes model; it never encodes a list.

**Fix direction.** Stream the items into the one member instead of concatenating, or at least do not keep the concatenated copy in `_alive` (it is created inside `_list`, so no caller holds its id).

### model-format-storage.E4 (low, confirmed mechanism, effect unmeasured): every save rebuilds the whole continuous transition

**What is wrong.** `detector_documents` calls `_blocks_a_load_would_change` unconditionally ([_detector.py:917](src/non_local_detector/model_format/_detector.py#L917)), which builds a second complete state space with `continuous_state_transitions` ([_detector.py:516](src/non_local_detector/model_format/_detector.py#L516); for the dense representation an `np.zeros((n, n))` float64 matrix plus every block's constructor) and then compares each block through `np.ix_` fancy-index copies of the held and the rebuilt block ([_detector.py:558-562](src/non_local_detector/model_format/_detector.py#L558)). `_transition_fingerprints` copies each block once more ([_detector.py:309](src/non_local_detector/model_format/_detector.py#L309)). For a detector fitted by the running version the comparison finds nothing (see E2).

**How often.** Once per `save_model`; `save_detector` is the only caller. No cache or flag skips it, and nothing on the detector says which version built its transitions, which is why the comparison is unconditional.

**Size.** Not measured. The transient cost is one more transition (n_state_bins squared times 8 bytes when dense) plus two block copies at a time; negligible for 1-D models and for structured operators, about the size of the transition for a large dense 2-D model. To measure at small size: fit `NonLocalSortedSpikesDetector` on a 2-D field of about 2,500 bins (dense), take the `tracemalloc` peak of `save_model`, and again with `_blocks_a_load_would_change` patched to return `{}`.

**Existing tests.** `test_memory.py` measures a save whose transition is tiny.

**Fix direction.** Read contiguous state blocks as slices, not `np.ix_`; whether to skip the rebuild for a detector known to be fitted by the running version is a design choice.

### model-format-storage.E6 (low, confirmed): every array member is deflated; the docstring says small ones are stored

**What is wrong.** `write_array_member` passes `array.nbytes + _NPY_HEADER_BYTES` (64 KiB) as the size ([_container.py:214](src/non_local_detector/model_format/_container.py#L214)), and `_member_info` deflates when the size exceeds `DEFLATE_THRESHOLD` (4096), so the stored branch is never taken for an array. The module docstring ([_container.py:7-8](src/non_local_detector/model_format/_container.py#L7)) says "Arrays over `DEFLATE_THRESHOLD` bytes are compressed ...; smaller members are stored". `docs/saving_models.md:56` says only that members over 4 KB are deflated, which is true but incomplete.

**Evidence.** `unzip -lv tests/compat_data/format_v1/nonlocal_clusterless_2d.nld`: all 33 array members, 136 to 3,200 bytes, have method `Defl:N`. In the ten files of the E7 script every array member of 4096 bytes or less was deflated (21 of 21 up to 40 of 40 per file).

**Reach.** None on reading: both methods load. The cost is a zlib stream per tiny array. Changing the writer changes the bytes of new files, not their readability.

**Existing tests.** None reads a member's compression method.

**Fix direction.** Either pass the real member size so the threshold applies, or drop the threshold for arrays and correct the docstring.

### model-format-storage.E7 (low, confirmed): no test decodes a valid `$item` node

**What is wrong.** `$item` (a reference to one element of a `$ragged` list) is tested only as a dangling reference (`tests/model_format/test_corrupt_files.py:69`). None of the six checked-in model files holds one.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.E7.py`: encoding `{"a": [x, y], "b": x}` gives `{"$item": 0, "index": 0}` for "b", and decoding returns the same object as `a[0]`, so the path works. A fresh fit of each of the eight algorithms (plus two structured fits) wrote 0 `$item` nodes in every file. So the round-trip tests do not reach `Decoder._item` either: its success path does not run anywhere in the suite, and no built-in model currently writes the tag.

**Reach.** A user-registered type, or a future change of key order in an encoding model, could write one.

**Fix direction.** A four-line codec test like the script's first part; or, since no built-in model writes the tag and the format is unreleased, decide whether the encoder should write it at all.

**Repro.** `.claude/docs/reviews/2026-11-19-module-review/repro/model-format-storage/model-format-storage.E7.py`

### model-format-storage.E8 (low, confirmed): the "checked once" test cannot detect repeated checking

**What is wrong.** `test_an_unchanged_rebuild_is_checked_once` ([test_refusals.py:308-316](tests/model_format/test_refusals.py#L308)) decodes once and asserts `check.verified` and that the check object is unchanged. Nothing counts calls and there is no second decode; `_structure_fingerprints` and `mismatches` are not referenced anywhere else under `tests/`.

**A wrong implementation that passes.** Remove the early return at [_detector.py:416-417](src/non_local_detector/model_format/_detector.py#L416). Every decode and every save of a loaded model would then recompute the fingerprints (a copy and two products per transition block), with the same results.

**Fix direction.** Decode twice with `_structure_fingerprints` wrapped to count calls, and assert one.

## Refuted and unverified

Refuted: none in whole. The failure scenario of B4 as written (the built-in `EmpiricalMovement` on a one-bin grid failing in `save_model`) does not happen; see B4.

Unverified: none. Parts left open, each stated in its section:

- B1 on NumPy 1.x: read, not run. A run in the lowest-dependency environment settles it.
- B2 through Spyglass: needs a check of whether a DataJoint parameter row returns `np.bool_` for a stored bool.
- E2, mixed-representation branch coverage: a coverage run of `tests/model_format` and `tests/models/test_stored_artifact_compatibility.py` settles it.
- E4 and E5 effect sizes: the small `tracemalloc` measurements described in their sections.

## Reviewers' record

### Behaviour reviewer

Coverage: Read in full: all six files of `src/non_local_detector/model_format/` and `result_store.py`. Followed calls into `models/_persistence.py` (full), `models/_state_space.py`, the fit, EM, checkpointed and results code that sets or reads saved state (parts of models/base.py, `_em.py`, `_checkpointed.py`, `_results.py`, `_input_validation.py`), environment.py grid fitting, `transition_operators.py`, `discrete_state_transitions.py`, likelihoods encoding-model registry and grid hash, and the installed NumPy histogramdd/linspace and stdlib tempfile sources. Skimmed `tests/model_format` and `docs/saving_models.md`. Not reached: `_formula_grammar.py`, `tests/core/test_result_store.py`, `test_stored_artifact_compatibility.py`. Nothing was executed.

Checked and found sound: Codec: every tag round-trips; config and state use separate encoder/decoder pairs and the same order, so `$item` references resolve. `$graph` rebuild preserves node order and `graph.edges` order and orientation. Container: name sanitising matches the loader's unsafe-name rules, streamed sha256 and CRC read-to-end, atomic `.partial` replace. Covariate rebuild matches the M-step's float64 formula, including frozen rows. Dense-EM-after-auto rebuild is consistent between save and load. Fingerprint weights detect adjacent-bin mass moves, and no NaN enters fingerprints. Optional TypedDict keys keep v1 files loadable. Result store: overlap check, chunk grouping for unordered and duplicate rows, padded scatter and read budgets.

Additional one-line items (not verified here, except where noted):

- `model_format/_container.py:214-217`: `write_array_member` passes nbytes + 64 KiB to `_member_info`, so every array member is deflated; the module docstring and `docs/saving_models.md` say members of 4 KB or less are stored uncompressed. [Same as E6, confirmed there; `docs/saving_models.md` itself does not say small members are stored.]
- `model_format/_detector.py:1398` (`data_errors`): any built-in KeyError/TypeError/ValueError raised by the rebuild code itself (constructors, grid, transitions; e.g. a dependency version change) is reported as 'The file is corrupt or was edited'. [Read: `_build_detector` runs wholly inside `data_errors("rebuild")`; the original error is named in the message and chained.]
- `model_format/_registry.py:160-163`: the unread-names warning always says a newer version wrote the file and to upgrade, including when the installed version has removed the name and the file is older.
- `model_format/_codec.py:555` with `_registry.readable_names`: names are dropped undecoded, so if a future writer's ignored key holds a `$ragged` list, `$item` references to it from kept keys fail as DataError 'corrupt'.
- `model_format/_codec.py:405-408` and 629-632: a covariate DataFrame's index name is not stored, so it is lost on reload (no effect on the rebuilt design).
- `model_format/__init__.py:155-161`: `read_model_summary`'s plain decoder still returns arrays saved from JAX as jax.Array, allocating on the default device.
- `result_store.py:69-71`: a killed run leaves a hidden `.<name>-xxxx` temporary directory beside `result_path`; nothing removes it later.

### Engineering reviewer

Coverage: Read in full: all six files of `src/non_local_detector/model_format/` and `result_store.py`. Tests read in full: `tests/model_format` `test_codec`, `_compare`, conftest, `test_memory`, `test_round_trip`, `test_refusals`, `test_convert_model`, `test_scenarios`, `test_cross_platform_grid`, `test_summary`, `test_frozen_files`, `test_corrupt_files`, and `tests/core/test_result_store.py`. Read in part: `test_registration`, `test_stored_artifact_compatibility`, `test_diffusion_stored_artifacts`, `generate_saved_model_files.py`. Reached by search only: `test_read_schema`, the formula tests, `test_encoding_model_format`, `test_reader_without_package`. Followed calls into `models/_state_space.py`, `_persistence.py`, `continuous_state_transitions.py` and `checkpointed_inference.py`. Not reached: `_formula_grammar.py`, `models/_em.py`. No code was run; the checked-in .nld fixtures were inspected with unzip.

Checked and found sound: `StoredModel.read_array` reads through the hashing stream in NumPy's 256 KiB pieces, so a load holds about one copy; `write_array_member` streams views; `new_model_file` replaces atomically and cleans up. The reader's schema tables cannot drift from the writer unnoticed: an unread name warns, and warnings are errors in the test configuration. `_RebuildCheck.verify` caches its result, and it and `changed_layout_parameters` run once per public decode on small inputs. Result store: reads are grouped by chunk with a slice fast path, the byte budget is checked before allocation, each mmap is closed, and tests compare random outer selections with dense arrays. The unit has no jitted code; float64 JAX is used only for fingerprints.

Additional one-line items (not verified here, except where noted):

- `_container.py:160-169` `_npy_header` falls back to a .npy 2.0 header only when the header exceeds 65535 bytes, and the reader's limit (`expected + 64 KiB`, line 309) then refuses that member; unreachable in practice, so the try/except can go.
- `result_store.py:228-232` `IncrementalResultWriter.__enter__`/`__exit__` are used only by tests; production (`checkpointed_inference.py:842`, 1201) calls `abort()` in a finally.
- `_codec.py:294-298` tests `np.all(array == 1)` on every float array of 64 or more elements, allocating a full boolean temporary (a quarter of a float32 array's bytes, e.g. a stored `log_likelihood_`); checking one element first avoids it.
- `_detector.py:764-771` the "changed after construction" refusal in `_fitted_attributes` has no test, and no test registers a user type with `block_needs_fit_data=True`. [The second half is confirmed: `block_needs_fit_data` appears nowhere under `tests/`; see B4.]
- `model_format/__init__.py:112-113` `read_model_summary` says `edges` is returned without a track graph; `_summary` (line 168) returns it always.
- `result_store.py:377` "This loader does not enable global gradients" and line 445 "No eager global posterior" describe nothing these functions do; leftover wording.
- `_container.py:39` `_TIMESTAMP` is justified by byte-identical repeat saves, which no test checks.
- $item is the only node that needs another node decoded first: if a newer version writes the ragged list under a key this version ignores, a later $item raises DataError despite the documented ignore-with-a-warning behaviour.
- `result_store.py:351` `open_result_store` opens, mmaps and closes every chunk file to check its header; with thousands of chunks on a network filesystem that makes each open slow (hypothesis), and reading the header alone would do.
- `_detector.py:834` `detector_documents` docstring says it returns the arrays too; it returns three documents and writes arrays through the writer.
- For the likelihoods unit: clusterless KDE files store encoding positions twice, as float32 `gpi_models[i].samples_` and float64 `encoding_positions` (seen in the `format_v1` fixture's member list).

## Notes

- Outside this unit, seen while checking B4: `EmpiricalMovement` on a one-bin 1-D grid without a track graph fails at fit with `IndexError: index -1 is out of bounds for axis 0 with size 0` in `Environment.get_bin_ind` ([environment.py:1703](src/non_local_detector/environment.py#L1703)), which strips the first and last edge of every dimension and is left with none. `Identity` and `Uniform` fit on the same grid. The B4 script shows it.
- B1 and `environment-time.B3` are one defect; fix once.
