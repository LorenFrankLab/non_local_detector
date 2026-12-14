# Environment, track graphs, bin and time-edge handling, encoding time: verified review findings (main at 23369aa3, 2026-11-19)

Unit: `environment.py`, `graph_distances.py`, `_position_dims.py`, `time_edges.py`, `encoding_time.py` under `src/non_local_detector/`.

How this was checked. Each of the eight behaviour findings was reproduced with a script run from the repository root with `uv run python <script>` (package confirmed at `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`; NumPy 2.4.1, networkx 3.6.1, track_linearization 2.4.0), against a closed form, a plain NumPy/SciPy reference or the same input in the form that works, and then through a detector's `fit`/`predict` where a detector can reach it. One existing test was run by node id for B4. The eight engineering findings were checked by reading the code, its callers and the tests; nothing was timed, so every performance effect size below is unmeasured. None of the sixteen is recorded in `CHANGELOG.md` [Unreleased], in `.claude/docs/plans/numerical-audit-fixes/`, or in an open issue or PR (PR 229 and the local branches `fix/spatial-boundary-bins` and `fix/spatial-input-validation` were read; overlaps are noted per finding).

Result: 12 confirmed, 4 partly confirmed (B4, E2, E4, E8), 0 refuted, 0 unverified. Three medium correctness/contract defects (B1, B2, B3) and one medium test gap (E3); the rest are low. Four reviewer severities were lowered from medium to low on evidence: B4 (decoding with the affected pickles is refused, so only inspection is wrong), E1 (negligible with one tracking segment, the common case; effect unmeasured), E2 (the cited workload is infeasible for another reason first) and E4 (the function does run on two segments in an existing test, and its helper is value-tested).

Reproduction scripts: `.claude/docs/reviews/2026-11-19-module-review/repro/environment-time/`.

## Summary

| id | aspect | verdict | severity | location | statement |
| --- | --- | --- | --- | --- | --- |
| environment-time.B1 | correctness | confirmed | medium | [environment.py:2537](src/non_local_detector/environment.py#L2537) | Track-graph nodes with integer labels other than 0..N-1 collide with the bin nodes the fit adds: the grid loses bins and bin-to-bin distances are wrong. A detector with a `RandomWalk` block raises a shape `ValueError` at fit; one with only `Uniform` transitions decodes on the wrong grid. |
| environment-time.B3 | correctness | confirmed | medium | [environment.py:1294](src/non_local_detector/environment.py#L1294) | float32 position gives a float32 grid; `save_model` then `load_model` rebuilds it in float64 with different centre bits and `predict` raises "Encoding model was fit on a different environment grid". |
| environment-time.B2 | contracts | confirmed | medium | [environment.py:1025](src/non_local_detector/environment.py#L1025) | `edge_order` as the documented "tuple of 2-tuples", and an ndarray or list-of-lists `position_range`, raise `ValidationError`; a v0.6.9-style parameter row holding them cannot be rebuilt. Whether such rows exist is unknown. |
| environment-time.E3 | tests | confirmed | medium | [environment.py:2268](src/non_local_detector/environment.py#L2268) | No test fits with `fill_holes=True`, `dilate=True` or a positive `bin_count_threshold` and reads the mask; no test pins a 2-D grid's bin count or edges for an extent that is not a multiple of the bin size. |
| environment-time.B4 | correctness | partly confirmed | low | [environment.py:1707](src/non_local_detector/environment.py#L1707) | On a 2-D environment pickled by 0.5.0-0.5.10, `get_bin_ind` and `is_track_interior_flat_` do not address the stored (x-fastest) bins: 0 of 8 interior bins round-trip. Decoding is not affected (those detectors are refused at predict); inspection is, including `analysis.get_2D_distance`. |
| environment-time.B5 | contracts | confirmed | low | [environment.py:2454](src/non_local_detector/environment.py#L2454) | An edge `distance` attribute that differs from the node separation gives a sliver bin with no bin-centre row (or decreasing bin edges); a detector fit raises a shape `ValueError`. |
| environment-time.B6 | contracts | confirmed | low | [environment.py:2453](src/non_local_detector/environment.py#L2453) | `edge_spacing` as a NumPy integer, float32, 0-d array or tuple skips validation; a swallowed `IndexError` overlays the arms silently at the `Environment` level. A detector fit raises `TypeError` from track_linearization first. |
| environment-time.B7 | contracts | confirmed | low | [environment.py:2465](src/non_local_detector/environment.py#L2465) | An `edge_order` that omits a graph edge passes validation and fails in the fit with `KeyError: np.int64(2)`, also through a detector fit. |
| environment-time.B8 | contracts | confirmed | low | [environment.py:2263](src/non_local_detector/environment.py#L2263) | On a 1-D grid without a track graph `fill_holes` and `dilate` do nothing and an unvisited bin leaves the state space; the docstring says they are ignored only with a track graph. |
| environment-time.E1 | performance | confirmed (mechanism; effect unmeasured) | low | [encoding_time.py:247](src/non_local_detector/encoding_time.py#L247) | Five `EncodingSupport` methods build a full-length mask (and `event_counts` two full-length bincounts) per segment, once per neuron or electrode per fit. Negligible with one segment; linear in the number of NaN gaps or declared intervals. |
| environment-time.E2 | performance | partly confirmed | low | [environment.py:1727](src/non_local_detector/environment.py#L1727) | Snapping broadcasts `(n_snap, n_interior, n_dim)` in float64, twice. Real, but in the cited local-kernel workload the caller's own `(n_time, n_interior)` float64 output is as large or larger; the sorted-diffusion Local path is the one where the snap dominates. |
| environment-time.E4 | tests | partly confirmed | low | [encoding_time.py:376](src/non_local_detector/encoding_time.py#L376) | `event_basis` has no direct test and no test checks its `left`/`right`/`fraction` or input-order alignment across segments. It is run with two segments by an all-backends test, which checks owned-spike counts only. |
| environment-time.E5 | performance | confirmed (mechanism; effect unmeasured) | low | [environment.py:266](src/non_local_detector/environment.py#L266) | A default (dense) detector fit computes and keeps the all-pairs bin distances of every Cartesian environment; no reader in `src` uses them unless a non-default option is on. |
| environment-time.E6 | maintainability | confirmed | low | [environment.py:1960](src/non_local_detector/environment.py#L1960) | `get_direction`, `get_manifold_distances` and `is_track_boundary_` have no caller in `src`; `get_direction` has no test. |
| environment-time.E7 | docs | confirmed | low | [environment.py:482](src/non_local_detector/environment.py#L482) | Four docstring statements and one error hint disagree with the code (count threshold is strict, graph nodes are all bins, `place_bin_edges_` shape, 1-D morphology, `edge_spacing` hint). |
| environment-time.E8 | tests | partly confirmed | low | [test_track_graph.py:54](tests/environment/test_track_graph.py#L54) | Three tests assert only shape, range or sign. The fourth has a dead guard (nothing calls `nx.shortest_path_length`) but its equality assertions can fail. |

## Confirmed and partly confirmed findings

### environment-time.B1 (medium, confirmed): integer node labels other than 0..N-1 corrupt the track-graph grid

**What is wrong.** `make_track_graph_with_bin_centers_edges` numbers the bin-edge and bin-centre nodes it adds as `n_nodes + np.arange(...)` ([environment.py:2512](src/non_local_detector/environment.py#L2512), [2537](src/non_local_detector/environment.py#L2537), and again after each edge at 2561). That is collision-free only when the original nodes are labelled `0..N-1`. With other integer labels a new id equals an original label: the original node's `pos` is overwritten (2551), a zero-distance edge joins nodes that are far apart (2543-2548), and `get_track_grid` then classes the collided bin node as an "original" node and drops it from the bin edges ([2777](src/non_local_detector/environment.py#L2777)). `_validate_track_graph` does not look at labels. String labels do not collide.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B1.py`. Straight 10 cm edge, 2 cm bins, spacing 0; reference is the closed form (centres 1, 3, 5, 7, 9; distance between the bins of x=1 and x=9 is 8) and the same track labelled 0, 1.

| labels | `place_bin_centers_` | bins / bin-centre rows | note |
| --- | --- | --- | --- |
| (0, 1) | 1, 3, 5, 7, 9 | 5 / 5 | graph distance 8.0, as expected |
| ('a', 'b') | 1, 3, 5, 7, 9 | 5 / 5 | same |
| (1, 2) | 3, 5, 7, 9 | 4 / 5 | node 2 moved from (10, 0) to (0, 0); distance between the bins holding x=1 and x=9 is 4.0, Euclidean 6.0 |
| (0, 2) | 3, 5, 7, 9 | 4 / 5 | same corruption |
| (5, 9) | 1, 3, 5, 7, 9 | 5 / 3 | two bin nodes taken for original nodes; `get_distances_to_interior_bins` raises `IndexError` |

`environment-time.B1_scan.py` builds five tracks (2- and 3-node lines, L, Y, W) with spacing 0 and 15 and four labellings, and compares the grid and the interior bin-to-bin distance matrix with the 0..N-1 reference. 1-based labels corrupt every track (1 to 5 bins fewer; W track with spacing 15: 60 bins instead of 65). A skipped label (0, 1, 3, ...) corrupts every track with three or more nodes. Labels offset by 100 are correct on the small tracks and corrupt on the W track, which adds more than 100 nodes. Labels offset by 1000 are correct everywhere tried.

**Reach.** Public detector path, in two forms (`environment-time.B1_detector.py`):

- Default `SortedSpikesDecoder` (a `RandomWalk` block), labels (1, 2): `fit` raises `ValueError: could not broadcast input array from shape (5,) into shape (4,)` from `_random_walk_on_track_graph`. In every corrupted case of the scan the bin count differs from the bin-centre row count, so any detector with a track-graph random walk fails this way, with no mention of the graph.
- `SortedSpikesDecoder(continuous_transition_types=[[Uniform()]])`, labels (1, 2): `fit` and `predict` run with no error or warning; the posterior has 4 position bins (centres 3, 5, 7, 9) instead of 5, so the first 2 cm of track is not in the state space.

Graphs from `track_linearization.make_track_graph` (and those Spyglass rebuilds with it in `_convert_env_dict`) are labelled 0..N-1 and are not affected. Hand-built graphs with 1-based, well-id or post-`remove_node` labels are.

**Existing tests.** None: every graph under `tests/environment/` is labelled 0..N-1 (`test_track_graph.py`, `test_edge_id_order.py`, `test_multi_edge_track_graph.py`); string labels appear only in the `_all_pairs_distances` test, which bypasses this function.

**Fix direction.** Give the added nodes ids that cannot equal an existing label (or relabel the copy's original nodes to 0..N-1 first and map back), and add a test with 1-based labels compared against the 0-based grid. Rejecting such labels in `_validate_track_graph` would also be consistent, but turns a valid graph into an error.

**Scripts.** `repro/environment-time/environment-time.B1.py`, `environment-time.B1_scan.py`, `environment-time.B1_detector.py`.

### environment-time.B3 (medium, confirmed): a model fitted on float32 position cannot decode after `save_model` / `load_model`

**What is wrong.** `get_grid` passes position to `np.histogramdd` in its own dtype ([environment.py:2186](src/non_local_detector/environment.py#L2186)); on NumPy 2 the returned edges are float32, and `get_centers` ([120](src/non_local_detector/environment.py#L120)) rounds the centres to float32. `fit_place_grid_from_edges`, which a saved model uses to rebuild the grid, casts the edges to float64 ([1294](src/non_local_detector/environment.py#L1294)) and computes the centres in float64. `_same_within_tolerance` in `model_format/_detector.py` returns False on the dtype mismatch, so the stored arrays are not restored, and `environment_grid_fingerprint` hashes centres that differ in their last bits.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B3.py` (2-D path, 4,000 samples, 10 cm bins, 4 cells). Reference: the same samples cast to float64.

| position dtype | fitted edges / centres dtype | rebuilt from `edges_` | centres that differ | fingerprint equal |
| --- | --- | --- | --- | --- |
| float32 | float32 / float32 | float64 / float64 | 38 of 96 values, max 1.91e-6 | False |
| float64 | float64 / float64 | float64 / float64 | 0 of 96 | True |

Detector round trip (`SortedSpikesDecoder.fit`, `predict`, `save_model`, `load_model`, `predict`):

- float32 position: `loaded.predict` raises `ValidationError: Encoding model was fit on a different environment grid; its per-bin occupancy and rates no longer match the environment's bins.` Its hint names a refit by another detector or "a saved model loaded on another platform or version".
- float64 position: the loaded model decodes; maximum posterior difference from the fitted detector is 0.

Checked on NumPy 2.4.1 only. Under NumPy 1.26 (the lowest CI job) `linspace` promotes to float64, so the edges are probably float64 there; not run.

**Reach.** Public detector path: `fit` on float32 position without `position_range`, no track graph, then the saved-model file. The fit and decode before saving are unaffected, and so is a pickle (not run, by reading: unpickling does not rebuild the grid).

**Existing tests.** None with float32 position: `tests/environment/test_fit_place_grid_from_edges.py` and `tests/model_format/` fit on float64 only.

**Fix direction.** Make the fitted grid's dtype independent of the position dtype (cast to float64 where the grid is built), or have the rebuild keep the stored dtype. Add a float32 fit to the saved-model round-trip test.

**Script.** `repro/environment-time/environment-time.B3.py`.

### environment-time.B2 (medium, confirmed): `Environment` rejects container types its docstring and v0.6.9 documented

**What is wrong.** The class docstring says `edge_order : tuple of 2-tuples` ([environment.py:462](src/non_local_detector/environment.py#L462)), as v0.6.9 did (annotation `Optional[tuple]`, no validation; `git show v0.6.9:src/non_local_detector/environment.py`). `__post_init__` requires a `list` ([1025-1033](src/non_local_detector/environment.py#L1025)), rejects an ndarray `position_range` (1098; v0.6.9 annotated it `Optional[np.ndarray]`) and a list of lists (1109). A tuple `edge_spacing` (v0.6.9: "tuples of len n_edges-1") is not validated at all (1063-1088 has no else branch) and reaches track_linearization, which refuses it. The checks date from da79fd4d (2025-10-15), after v0.6.9 (2024-11-21) and in no release; the CHANGELOG does not mention them.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B2.py`:

| input | result on main |
| --- | --- |
| `edge_order=((0, 1), (1, 2))` | `ValidationError: edge_order must be a list of tuples` |
| `edge_order=[(0, 1), (1, 2)]` | ok |
| `position_range=np.array([[0., 100.], [0., 100.]])` | `ValidationError: position_range must be a sequence` |
| `position_range=[[0., 100.], [0., 100.]]` | `ValidationError: position_range[0] must be a 2-tuple` |
| `position_range` of `np.float32` pairs | `ValidationError: position_range[0] must contain numeric values` (the local branch `fix/spatial-input-validation` fixes this one) |
| `edge_spacing=(15.0,)` | constructs; `fit_place_grid` gives the right grid (0..10, 25..35); `decoding_position` raises `TypeError: edge_spacing has invalid type: tuple` |
| v0.6.9-style `vars()` row with tuple `edge_order`, `Environment(**row)` | `ValidationError` (the same row with `list(edge_order)` constructs) |
| pickled environment holding a tuple `edge_order` | unpickles; `Environment(**env.get_params())`, which a detector `fit` runs, raises `ValidationError` |

**Reach.** `Environment` construction, hence every detector, and the Spyglass parameter-row round trip (`Environment(**row)` in `dj_decoder_conversion._convert_env_dict`). A DataJoint blob returns a tuple as a tuple, a list as a list and an array as an array (checked in `datajoint/blob.py`), so a row keeps whatever container the user passed. Whether stored rows with a tuple `edge_order` or an array `position_range` exist is not known; the Spyglass tutorial passes a list of tuples and an int. The errors are immediate and clear for someone constructing an environment now; the cost falls on stored rows, which cannot be edited as easily. Pickled environments load, since `__setstate__` does not validate.

**Existing tests.** `tests/environment/test_environment_validation.py` asserts the rejections (lines 272-277 reject a list-of-lists `position_range`). The compat fixtures (`tests/compat_data/generate_compat_artifacts.py:435`) store `edge_order` only as a list of tuples with scalar spacing and no `position_range`, so no stored-row test covers the other documented types.

**Fix direction.** Make the docstring and the validation agree. Either accept any sequence of 2-sequences for `edge_order` and any `(n_dims, 2)` array-like for `position_range` (normalising on construction), or keep the restriction, correct the docstring and record it as **Breaking** in the CHANGELOG. Validate a non-list `edge_spacing` instead of passing it through (see B6).

**Script.** `repro/environment-time/environment-time.B2.py`. Overlaps B6 on unvalidated `edge_spacing` types.

### environment-time.E3 (medium, confirmed): the interior-inference options and N-D grid construction are not tested by value

**What is wrong.** On main no test fits an environment with `fill_holes=True`, `dilate=True` or a positive `bin_count_threshold` and then reads `is_track_interior_`. A search of the whole `tests/` tree for the three names finds only `tests/environment/test_environment_params.py:22-24, 63` (a `get_params` round trip), `tests/environment/test_place_grid.py:134-136` (a changed setting invalidates the fit), the negative-threshold validation test, and JSON reprs in `tests/models/data/`. `get_n_bins`, `get_grid` and `get_track_interior` are named in no test. Shape assertions on 2-D grids either derive the expectation from the grid itself (`test_cartesian_grid_mask.py:32`, `test_fit_place_grid_from_edges.py:25`) or read a stored model (`tests/models/test_stored_artifact_compatibility.py:825`).

**A wrong implementation that passes.** Making `binary_fill_holes` at [environment.py:2269](src/non_local_detector/environment.py#L2269) a no-op, or ignoring a positive `bin_count_threshold` at 2261, changes which bins every likelihood and transition treats as track for users of those options, and nothing in `tests/` reads a mask fitted with them. (Not run: the suite is out of bounds for this review.)

**What does exist.** `tests/environment/test_get_bin_ind_snap.py::test_snaps_2d_environment_with_interior_hole` pins one `binary_closing` result and the bin centres of a 5 x 5 `position_range` grid exactly. The golden-regression tests would notice a change in the default 2-D grid. PR 229 adds `tests/environment/test_boundary_binning.py`, which covers edge ties and the padding bins under `dilate=True`, but nothing for `fill_holes`, the threshold, or a grid whose extent is not a multiple of the bin size.

**Reach.** Not applicable (tests). The options are off by default.

**Fix direction.** One small test per option on a hand-built occupancy with a literal expected mask (a ring with a hole for `fill_holes`, a one-bin growth for `dilate`, a bin with exactly `threshold` samples for the strict inequality), plus a 2-D grid with a non-multiple extent asserting `centers_shape_` and the first and last edges.

### environment-time.B4 (low, partly confirmed): on a pre-0.5.11 open-field pickle, bin indices and the flat mask do not address the stored bins

**What is wrong.** Releases 0.5.0-0.5.10 stored a 2-D grid's `place_bin_centers_` x-fastest (`np.meshgrid` "xy") with `is_track_interior_` shaped `(n_x, n_y)`, and flattened the mask with `ravel(order="F")` throughout (`git grep 'ravel(order="F")' v0.5.0`). Commit 87018a44 rebuilt the bin graph of such a pickle in the stored order. `get_bin_ind` still ravels a C-order index over `(n_x, n_y)` ([environment.py:1707](src/non_local_detector/environment.py#L1707), 1715) and `is_track_interior_flat_` C-ravels the mask ([977](src/non_local_detector/environment.py#L977)), so neither addresses the stored centres or the rebuilt graph's nodes.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B4.py`, on the legacy state the existing test builds (L-shaped field, 7 x 5 grid, 10 cm bins); reference is the stored centres themselves and the L the grid was fitted on.

- F-ravel mask (what those releases used): 8 bins, 7 of their centres in the L (the eighth is added by `binary_closing`).
- `is_track_interior_flat_`: 8 bins, 3 of whose stored centres are in the L; the other 5 include (55, -5), (-5, 5) and (45, 25).
- `get_bin_ind(stored centre k) == k` for 0 of the 8 interior bins. Stored bin 12, centre (45, 5), returns 26, whose stored centre is (45, 25), off the track.
- `get_distances_to_interior_bins` at the centre of stored bin 8 returns `[0, inf, inf, inf, inf, inf, inf, inf]`.
- `analysis.get_2D_distance(p1, p2, env.track_graphDD, env.edges_)`, the call behind Spyglass's ahead-behind distance, for three on-track pairs: 48.22, 29.97, 19.96 cm on a freshly fitted grid; `inf, inf, inf` on the legacy grid.
- The real fixture `tests/compat_data/v0.5.0/nonlocal_clusterless_2d_model.pkl` is x-fastest (True) on a 4 x 4 grid whose mask is symmetric (C-ravel equals F-ravel), so it cannot show any of this, as the 87018a44 message says.

**What is not true in the claim.** The failure scenario ends with "when such a detector decodes, the Local kernel marks the wrong bin". A detector pickled by any release up to 0.6.9 is refused at `predict` ("legacy or unknown time contract"); `uv run pytest "tests/models/test_stored_artifact_compatibility.py::test_decoding_with_a_detector_fitted_before_hz_rates_asks_for_a_refit[v0.5.0-nonlocal_clusterless_2d]"` passes. So no decode runs on such a grid. (If it did, `likelihoods/clusterless_kde.py:1972-1973` would also pair the C-ravel mask with the stored centres.)

**Reach.** Low-level and inspection only: `Environment.get_bin_ind`, `is_track_interior_flat_`, `get_distances_to_interior_bins`, `get_manifold_distances`, and analysis functions that look bins up by C-order index, on a 2-D environment unpickled from 0.5.0-0.5.10 (released 2023-08-29 to 2023-10-04; the commit message says 0.2 onwards) whose grid is not symmetric, which includes any non-square arena. Severity lowered from medium for that reason: the release window is five weeks in 2023 and decoding is refused.

**Existing tests.** `tests/environment/test_place_grid.py::test_legacy_open_field_with_x_fastest_centers_gets_its_own_bin_graph` checks the graph only. `tests/models/test_stored_artifact_compatibility.py::test_environment_pickled_with_fitted_fields_unpickles_into_a_place_grid` (line 444) asserts only the shape of `get_bin_ind`'s result, on centres selected with `is_track_interior_flat_`.

**Fix direction.** Bring the whole legacy grid to one order at unpickle rather than the graph alone: either reorder the stored centres (and anything else stored per bin on the environment) to C order when the x-fastest layout is detected, or keep the stored order and make the index and flat mask follow it. Extend the existing legacy test to assert `get_bin_ind(centre k) == k` on its asymmetric grid.

**Script.** `repro/environment-time/environment-time.B4.py`.

### environment-time.B5 (low, confirmed): an edge `distance` that disagrees with the node positions breaks the grid

**What is wrong.** `_calculate_linear_position` advances each edge's start by the edge's `distance` attribute ([environment.py:2454](src/non_local_detector/environment.py#L2454)) while the bins along an edge are placed from the Euclidean distance between node `pos` values (2523-2535). Nothing checks that the two agree.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B5.py`. Nodes (0, 0), (9.8, 0), (9.8, 10); spacing 0; 2 cm bins.

| edge `distance` | `edges_[0]` | bins / interior / centre rows | `get_distances_to_interior_bins` |
| --- | --- | --- | --- |
| node separation (9.8, 10) | 0, 1.96, ..., 9.8, 11.8, ..., 19.8 | 10 / 10 / 10 | shape (1, 10) |
| 10.0 on both | ..., 7.84, 9.8, 10.0, 12.0, ..., 20.0 | 11 / 11 / 10 | `IndexError` (index 10, size 10) |
| 9.0 on both | ..., 7.84, 9.8, 9.0, 11.0, ..., 19.0 (not increasing) | 11 / 11 / 10 | `IndexError` |

**Reach.** Public detector path, loudly: `SortedSpikesDecoder.fit` on either bad graph raises `ValueError: could not broadcast input array from shape (10,) into shape (11,)`. Only hand-built graphs are affected; `make_track_graph` sets `distance` from the node positions. The local branch's `_check_track_graph_geometry` checks zero-length edges and 2-D positions, not this.

**Existing tests.** None: every hand-built graph under `tests/environment` computes `distance` from the positions.

**Fix direction.** Compare each edge's `distance` with its node separation at validation and raise a `ValidationError` naming the edge, or derive both from the node positions.

**Script.** `repro/environment-time/environment-time.B5.py`.

### environment-time.B6 (low, confirmed): unvalidated `edge_spacing` types and a swallowed `IndexError`

**What is wrong.** `_validate_track_graph` validates `edge_spacing` only for a Python `int`/`float` or a `list` ([environment.py:1063-1088](src/non_local_detector/environment.py#L1063)). `_calculate_linear_position` expands a scalar only for `(int, float)` (2442) and then reads `edge_spacing[ind]` inside `contextlib.suppress(IndexError)` ([2453-2454](src/non_local_detector/environment.py#L2453)), which was meant for the last edge but also hides "invalid index to scalar variable" and a too-short sequence. The offset then never advances.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B6.py`. Two 10 cm edges, 2 cm bins; reference `edge_spacing=15` gives edges 0..10 and 25..35.

| `edge_spacing` | `edges_[0]` | increasing | error or warning |
| --- | --- | --- | --- |
| `15`, `np.float64(15)`, `(15.0,)` | 0..10, 25..35 | True | none |
| `np.int64(15)`, `np.float32(15)`, `np.array(15.0)` | 0..10, 0..10 (arms overlaid) | False | none |
| `()` | 0..10, 0..10 | False | none |
| `(-5.0,)` | 0..10, 5..15 | False | none |
| `[15.0, 15.0]` | | | `ValidationError` (lists are validated) |

**Reach.** Direct `Environment` use only. `SortedSpikesDecoder.fit` with `np.int64(15)` raises `TypeError: edge_spacing has invalid type: int64` from track_linearization, because the detector linearizes position before fitting the grid.

**Existing tests.** `test_environment_validation.py` covers a negative scalar and a wrong-length list only.

**Fix direction.** Validate any real scalar or sequence the same way (the local branch already does this for `position_range` endpoints with `numbers.Real`), and replace the `suppress(IndexError)` with an explicit stop at the last edge.

**Script.** `repro/environment-time/environment-time.B6.py`.

### environment-time.B7 (low, confirmed): an `edge_order` that omits a graph edge fails with a bare `KeyError`

**What is wrong.** `_validate_track_graph` checks that each `edge_order` entry is a graph edge ([environment.py:1036-1060](src/non_local_detector/environment.py#L1036)), not that every graph edge is listed. Bins are built for every graph edge (2514), and the start-position lookup keyed by `edge_id` (2458-2467) has no entry for the omitted one.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B7.py`. Y graph with edges (0,1), (1,2), (1,3) and `edge_order=[(0,1), (1,2)]`: construction succeeds; `fit_place_grid()` raises `KeyError: np.int64(2)` at `environment.py:2465`; `SortedSpikesDecoder.fit` with position on the two listed arms raises the same error at the same line. With all three edges listed the fit gives 15 bins.

**Reach.** Public detector path, as an uninformative error on a plausible mistake (leaving out an arm the animal never enters).

**Existing tests.** `test_environment_validation.py` tests an edge in `edge_order` that is not in the graph, not the reverse.

**Fix direction.** Check at validation that `edge_order` covers every graph edge once and raise a `ValidationError` naming the missing edges.

**Script.** `repro/environment-time/environment-time.B7.py`.

### environment-time.B8 (low, confirmed): `fill_holes` and `dilate` are silently ignored on a 1-D grid

**What is wrong.** In `get_track_interior` the closing, `fill_holes` and `dilate` all sit under `if n_position_dims > 1` ([environment.py:2263](src/non_local_detector/environment.py#L2263)). For 1-D position without a track graph every unvisited bin is non-interior and the two options change nothing. The class docstring ([478-481](src/non_local_detector/environment.py#L478)) says they are ignored only when a `track_graph` is given.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B8.py`. Position in [0, 9.9] and [12.1, 30], 2 cm bins:

- `fill_holes=False, dilate=False`: mask `1 1 1 1 1 0 1 1 1 1 1 1 1 1 1` (14 of 15 interior).
- `fill_holes=True, dilate=True`: the same mask.
- `scipy.ndimage.binary_fill_holes` and `binary_closing` on that 1-D mask: all 15 interior.
- The interior bins form 2 connected components in `track_graphDD`.
- 2-D analogue (same gap in x, y uniform): with both options off, `binary_closing` makes the gap column interior in 3 of its 5 real rows.
- `SortedSpikesDecoder.fit` on the 1-D position with `Environment(fill_holes=True, dilate=True)`: the fitted mask has the hole and the state space has 14 bins.

**Reach.** Public detector path for 1-D position without a track graph (default `infer_track_interior=True`). Whether a 1-D open field should close gaps is a design choice; the defect is the silent no-op and the docstring.

**Existing tests.** `tests/environment/test_1d_open_field.py` uses dense position where every bin is occupied.

**Fix direction.** Either apply the same morphology in 1-D or say in the docstring (and E7) that the options apply to grids with more than one dimension.

**Script.** `repro/environment-time/environment-time.B8.py`. E7's fourth item is the documentation side of this.

### environment-time.E1 (low, confirmed mechanism, effect unmeasured): `EncodingSupport` scans all spikes or samples once per segment

**What the code does.** `contains` ([encoding_time.py:247-248](src/non_local_detector/encoding_time.py#L247)) and `interpolate` (273-274) compare every time with each segment's bounds; `_segment_events` (316-318) builds a full-length ownership mask per segment; `event_basis` (369-372) keeps every segment's mask alive in `parts`; `event_counts` (404-411) calls `np.bincount(..., minlength=n_samples)` twice per segment and adds each result to `counts`. Every NaN run in position and every declared interval starts a segment (190-211). So one call costs about `n_segments x (n_spikes + n_samples)`, and `event_basis` holds `n_segments x n_spikes` bytes of masks. This module has no JAX code, so there is no tracing or caching to consider.

**How hot.** Once per neuron or electrode per encoding fit, and again in each EM encoding refit: `sorted_spikes_kde.py:444-445` (`contains`, `interpolate`), `sorted_spikes_glm.py:1628` and `sorted_spikes_diffusion.py:358` (`event_counts`), `clusterless_mark_glm.py:593` and `clusterless_diffusion.py:489` (`event_basis`), `clusterless_kde.py:1682` and `clusterless_gmm.py:884` (`contains`), `common/position.py:54` and `common/weights.py:45` (`interpolate`), `models/base.py:285` (`contains`). The path is as hot as claimed. Nothing caches or pre-assigns spikes to segments.

**Size of the effect.** Unmeasured. With one segment the cost is negligible, which is the common case. The reviewer's figures (1,000 NaN dropouts in 1e6 samples: seconds per neuron in `event_counts`, about 1 GB of masks for a 1e6-spike electrode in `event_basis`) follow from the counts above but were not timed. Severity is low rather than medium because it needs hundreds of segments to matter; it would be medium for recordings with that many tracking dropouts at 500 Hz position sampling.

**How to measure at small size.** `EncodingSupport(np.arange(200_000.), position[:, None])` with every 100th position NaN (about 2,000 segments); compare `support.event_counts(spikes, np.ones(200_000))` and `support.contains(spikes)` for 1e5 sorted spikes against the same calls with no NaN, and take `tracemalloc` peak around `support.event_basis(spikes)` (expect about `n_segments x n_spikes` bytes, 200 MB).

**Existing tests.** `tests/test_encoding_time.py` uses at most three segments and checks values only.

**Fix direction.** Segments are sorted and disjoint, so one `np.searchsorted` of the times against the segment bounds assigns each time to a segment in a single pass; the per-segment work can then run on index ranges.

### environment-time.E2 (low, partly confirmed): `get_bin_ind` snaps through a dense `(n_snap, n_interior, n_dim)` array

**What the code does.** Every sample that lands in a non-interior bin is broadcast against every interior bin centre in float64 and passed to `np.linalg.norm` ([environment.py:1727-1730](src/non_local_detector/environment.py#L1727)); `min` and `argmin` follow (1731-1732). Peak is about `(2 x n_dim + 1) x 8 x n_snap x n_interior` bytes: the difference array, its square inside `norm`, and the result. `likelihoods/common/position.py:127-128` solves the same nearest-interior-centre problem with `scipy.spatial.cKDTree`, so the package has two implementations of it.

**Where the claim is too strong.** The failure scenario is the Local kernel with 1e6 decode bins, 5,000 interior bins and `n_chunks=1`, where 2e5 snapped rows would need 16 GB. In that scenario `get_distances_to_interior_bins` returns a float64 `(n_positions, n_interior)` array regardless (its docstring says so, 1890-1896): 1e6 x 5e3 x 8 B = 40 GB, before the kernel is formed. For the callers that go through `get_distances_to_interior_bins` (`models/base.py:857`, 971) or build an `(n_time, n_interior)` comparison (`base.py:957-959`), the snap temporary is at most `2 x n_dim + 1` times the caller's own output when every row snaps, and usually a fraction of it. Chunking bounds both.

**Where it does dominate.** `sorted_spikes_diffusion._local_place_field_rates` ([sorted_spikes_diffusion.py:235-236](src/non_local_detector/likelihoods/sorted_spikes_diffusion.py#L235)) replaces NaN positions with 0 and calls `get_bin_ind` on a whole chunk, and its own output is only `(n_time, n_neurons)`. In a 2-D arena whose origin is off the track every NaN row snaps (the additional-items script shows the far snap and its warning), so there the snap array is the largest allocation. `EmpiricalMovement` (`continuous_state_transitions.py:1178`) and `interior_bin_indices` call it at fit on positions that mostly already lie in interior bins.

**Size of the effect.** Unmeasured. To measure at small size: fit `Environment(place_bin_size=2.0)` on about 20,000 uniform positions in [0, 100]^2 (2,500 interior bins), then `tracemalloc` around `env.get_bin_ind(np.full((5000, 2), 500.0))`; expect about 5000 x 2500 x 5 x 8 B = 500 MB, linear in the number of off-track rows, against a few MB for `snap_off_track_positions` on the same input.

**Existing tests.** `tests/environment/test_get_bin_ind_snap.py` snaps one to three positions per call.

**Fix direction.** Use one nearest-interior-centre helper (the KD-tree one) in both places.

### environment-time.E4 (low, partly confirmed): `event_basis` has no test of its values across segments

**What is true.** No test calls `event_basis` (`grep -rn event_basis tests` is empty). The one test that pins values it produces, `tests/likelihoods/test_clusterless_mark_glm.py::test_soft_counts_split_each_spike_by_its_sample_shares`, compares mark-GLM soft counts with `event_counts` (which shares `_segment_events`) on `track_1d`, a single segment. `tests/models/test_canonical_event_ownership.py:296-308` passes many intervals but empty spike arrays.

**What the claim misses.** `tests/likelihoods/test_encoding_seconds.py::test_all_backends_fit_the_same_declared_support[missing]` and `[disconnected]` fit every backend, the clusterless mark GLM and clusterless diffusion among them, on two segments with five spikes, so `event_basis` does run with more than one segment. Those tests assert the exposure, the mean rate (the number of owned spikes) and finiteness. `_segment_events` is also checked by value for a second segment through `event_counts` in `tests/test_encoding_time.py::test_adjacent_tracking_segments_keep_their_own_endpoint_basis`.

**A wrong implementation that passes.** Dropping `[order]` at [encoding_time.py:379](src/non_local_detector/encoding_time.py#L379), so `left`, `right` and `fraction` stay in per-segment order while `spike_index` is sorted. Every multi-segment test passes spike times in increasing order, for which the concatenation is already sorted and the reorder is the identity. Nothing requires spike times to be sorted at fit, so unsorted input with a NaN gap would pair marks with other spikes' position samples. Returning wrong `left`/`right` within a later segment would also pass the two all-backends cases, since their weights are all one and only counts are asserted.

**Reach.** Not applicable (tests). Severity lowered from medium: the function's own logic is six lines, its helper is value-tested through `event_counts`, and the misalignment needs unsorted spike times.

**Fix direction.** A direct test on a support with a NaN gap and spike times given out of order, asserting `spike_index`, `left`, `right` and `fraction` literally (the reviewer's example: times 0..5 with position NaN at sample 2 and spikes at 4.5, 0.25, 2.0, 3.0).

### environment-time.E5 (low, confirmed mechanism, effect unmeasured): default dense fits compute all-pairs bin distances that no default path reads

**What the code does.** `fit_place_grid` defaults to `compute_all_pairs_distances=True`; a detector `fit` passes `transition_representation == "dense"` ([models/base.py:1524](src/non_local_detector/models/base.py#L1524)), and "dense" is the default of `fit` (base.py:1475). `_graph_distances` then runs `LazyGraphDistances.from_graph(track_graph).to_dense(max_bytes=8 * n_nodes**2)` ([environment.py:262-268](src/non_local_detector/environment.py#L262)), one Dijkstra row per grid bin, padding and exterior bins included, and the `(n_bins, n_bins)` float64 matrix stays on the fitted environment, in its deep copies and in a pickle. A saved model records `all_pairs_distances` and recomputes it on load (`model_format/_detector.py:657`).

**Who reads it.** In `src`, on a grid without a track graph: `RandomWalk` with `use_manifold_distance=True` (default False, `continuous_state_transitions.py:813-822`), `get_distances_to_interior_bins` (only with `local_position_std` or a positive `non_local_position_penalty`, both off by default), `get_manifold_distances` and `get_direction` (no callers, see E6), and the structured-transition path, which uses the lazy view. Spyglass (`src/spyglass` at 17159e194) reads `track_graphDD`, not the distances. With default detector settings nothing reads the matrix.

**Size of the effect.** Once per fit and per saved-model load, per Cartesian environment. Not timed here. The CHANGELOG records 7.4 s for a 100 x 100 bin grid; the matrix for that grid with padding is 10,404^2 x 8 B = 866 MB. A 50 x 50 arena (2,704 bins with padding) holds 58 MB. To measure: fit `Environment(place_bin_size=2.0)` on uniform positions in [0, 100]^2 with the flag True and False and compare wall time, `env.distance_between_nodes_.nbytes` and `len(pickle.dumps(env))`.

**Constraint on a fix.** `distance_between_nodes_` is a public attribute and `tests/environment/test_track_graph.py:291` asserts it is an ndarray by default, so deferring it changes a public type. `tests/environment/test_lazy_graph_distances.py` already shows the lazy view gives identical results for both distance methods.

### environment-time.E6 (low, confirmed): three public members of `Environment` have no caller in `src`

**Searched.** `grep -rn -E "get_direction\b|get_manifold_distances|is_track_boundary|get_track_boundary"` over `src`, `tests`, `docs`, `notebooks`, `scripts`, `benchmarks`, `research`, `README.md`, `CHANGELOG.md`, `CONTRIBUTING.md`, `mkdocs.yml`, and over `src` and `notebooks` of the local Spyglass checkout (17159e194). No `getattr` or registry lookup names them; `_LEGACY_FITTED_ATTRIBUTES` maps `is_track_boundary_` so that old pickles load.

**Result.**

- `get_direction` ([environment.py:1960](src/non_local_detector/environment.py#L1960)): no caller and no test anywhere. It runs `nx.closeness_centrality` over all bins (2013) although `distance_between_nodes_` already holds the distances, and its documented `ValueError` is never raised.
- `get_manifold_distances`: called only by `tests/environment/test_place_grid.py:208-209` and `test_lazy_graph_distances.py:156-157`, each comparing two environments with each other, never with an expected value. `analysis.distance2D.get_2D_distance` does the same job with its own bin lookup and a NetworkX all-pairs search on each call (`distance2D.py:301`). The local branch `fix/spatial-input-validation` already says of this method "Nothing in the package calls it".
- `is_track_boundary_` (`get_track_boundary`): computed on every fit of a grid with more than one dimension ([1442-1450](src/non_local_detector/environment.py#L1442)); read only by `tests/environment/test_fit_place_grid_from_edges.py:30-35` and listed in two attribute-name tables in tests. Spyglass does not read it. Old pickles carry the attribute.

All three are public names on a class in `__all__`, so removal is an API decision; under the maintainer's rule (code used only by tests counts as dead) they qualify.

### environment-time.E7 (low, confirmed): docstrings that disagree with the code

Compared line by line:

1. `bin_count_threshold` ([environment.py:482-484](src/non_local_detector/environment.py#L482)): "Minimum number of samples in a bin to be considered part of the track interior". The code is `bin_counts > bin_count_threshold` (2261), strictly more, as `get_track_interior`'s own docstring (2250-2252) and the v0.6.9 class docstring say. A bin with exactly `threshold` samples is dropped.
2. Module docstring ([17-21](src/non_local_detector/environment.py#L17)): `track_graphDD` nodes "represent the centers of *interior* bins" and distances are "between all pairs of interior bins". `_make_nD_track_graph` adds a node for every bin with an `is_track_interior` flag (2937-2946) and the matrix covers all bins in flat grid order; `tests/environment/test_track_graph.py:181` asserts one node per grid bin.
3. `place_bin_edges_` shape ([498](src/non_local_detector/environment.py#L498), and `PlaceGrid` at 287): "(n_bins + 1, n_dims) or (n_total_bins + n_edges, n_dims)". `_grid_from_edges` (2216-2217) returns the flattened meshgrid of the edges, `prod(n_bins_d + 1)` rows; the second form matches no grid type.
4. `fill_holes` and `dilate` (478-481): "Ignored if `track_graph` is provided"; they are also ignored for 1-D position (2263). See B8.
5. The hint at [1021](src/non_local_detector/environment.py#L1021) says `edge_spacing` is needed "to define bin size along edges"; it is the gap between consecutive edges.

The local commit b12802f4 ("Correct spatial docstrings to what the code does") leaves all five as they are.

### environment-time.E8 (low, partly confirmed): environment tests that assert only shape, range or a dead guard

Read at the cited lines:

1. `tests/environment/test_track_graph.py:54-63`, `test_fit_place_grid_with_track_graph_produces_centers_and_edges`: not-None, `ndim == 2`, one column, increasing centres. A grid with the wrong number of bins or shifted centres passes. Confirmed.
2. `tests/environment/test_get_bin_ind_snap.py:80-100`, `test_all_interior_env_preserves_raw_binning`: asserts only `0 <= b[0] < n_bins` for position 5.0. Any valid bin passes, so it does not test "preserves raw binning". Confirmed. (5.0 is on a bin edge of that grid but not the last interior edge, which is the one the audit found mis-binned.)
3. `tests/environment/test_track_graph.py:278-300`, `test_get_distances_to_interior_bins_nd_array_path`: shape, non-negative, minimum 0. Wrong off-diagonal distances pass. Confirmed.
4. `tests/environment/test_lazy_graph_distances.py:121-158`, `test_deferred_environment_matches_topology_and_queries`: the monkeypatched `nx.shortest_path_length` guard cannot fire, since neither `environment.py` nor `graph_distances.py` calls it. The rest of the test can fail: it asserts the lazy type and exact equality of the lazy and eager distance matrix and of both query methods. Only the guard is dead, not the test.

Stronger siblings exist for part of this (`test_edge_id_order.py:151-197` pins track-grid bin counts and linearization; `test_lazy_graph_distances.py:165-196` pins the dense matrix against NetworkX; PR 229 adds exact edge binning).

## Refuted and unverified

No finding is refuted outright and none is left unverified. Parts of findings that did not hold:

- **B4, decode consequence.** "When such a detector decodes, the Local kernel marks the wrong bin" does not happen: detectors pickled up to 0.6.9 are refused at `predict` (existing test run and passing). The Local kernel also needs `local_position_std`, which those detectors do not have.
- **B1, numbers.** The reviewer's "graph distance between the centres at 1 and 9 is 2, not 8" describes the augmented graph's nodes; through the public lookup the bins holding x=1 and x=9 are 4.0 apart against 6.0 Euclidean, because the bin-to-node table is also shifted by one. The defect is as described.
- **E2, failure scenario.** The 16 GB snap is real arithmetic, but the same call already returns 40 GB of distances in that scenario.
- **E4, "one segment only".** Two all-backends cases run `event_basis` on two segments; they do not check its values.
- **E8, fourth test.** It can fail; only its guard is dead.

Not checked beyond reading: B3 on NumPy 1.26 (expected not to occur there); B3 on a pickled detector (expected unaffected); the timing and memory figures in E1, E2 and E5.

## Reviewers' record

### Behaviour reviewer

**Coverage.** Read in full: src/non_local_detector/environment.py (3047 lines), `graph_distances.py`, `_position_dims.py`, `time_edges.py`, `encoding_time.py`; the audit plan overview and phase 2; the diffs of fix/bin-edges-and-dilation, fix/spatial-boundary-bins and fix/spatial-input-validation (to avoid re-reporting). Skimmed for reachability: models/base.py (environment fitting, Local kernel), likelihoods/common/position.py and validation.py, model_format/_detector.py, track_linearization 2.4.0, NumPy histogramdd/linspace, v0.5.0 and v0.6.9 environment.py, Spyglass `dj_decoder_conversion.py`, environment tests. Not reached: tests/test_time_edges.py, tests/test_encoding_time.py, spike binning in likelihoods/common/spike_rows.py. Nothing was run.

**Checked and found sound (by reading only).** time_edges: precision check before the monotonic check, uniformity tolerance, `time_edges_from_centers` half-cells, `calculate_time_edges` rounding and trim. EncodingSupport: hat-basis exposure sums to each segment's duration, NaN splitting at midpoints, shared-boundary spike ownership, endpoint holding in `_segment_events` and interpolate. LazyGraphDistances: `__getitem__` shapes for scalar, slice, array and `np.ix_` keys, budgets, row cache, pickling. `_all_pairs_distances` keeps zero-length edges. `get_track_grid` on 0..N-1 graphs: gap bins, zero-spacing duplicate edges, bin table alignment. N-D `get_bin_ind` at the upper wall. PlaceGrid pickle and deepcopy, fit atomicity, stale-configuration detection, no mutation of the caller's graph or mask.

**Additional one-line items** (the verifier's quick check, where one was made, is in brackets; script `repro/environment-time/environment-time.additional-items.py`):

- environment.py:1816, 1903, 2001: `get_manifold_distances`, `get_distances_to_interior_bins` and `get_direction` raise RuntimeError 'has not been fitted yet' (also when only the configuration changed), while `get_bin_ind` and the fitted properties raise NotFittedError. [Read: true, the three methods test `_is_fitted` and raise `RuntimeError`.]
- environment.py:1695: on a 1-D or track-graph grid `get_bin_ind` puts a NaN sample in the last bin with no warning (N-D grids warn); in-package callers mask NaN first. [Run: true, NaN gives bin 9 of 10, no warning.]
- environment.py:2990: a grid with no interior bin (bin_count_threshold above every count, or an all-False mask) fails with np.concatenate 'need at least one array to concatenate'. [Run: true.]
- environment.py:558: the Environment.infer_track_interior field is never read by a fit; `Environment(infer_track_interior=False)` given to a detector is overridden by the detector's own default True (stated in the class docstring, easy to miss). [Not checked.]
- environment.py:2458: duplicate `edge_id` values pass validation and collapse two edges onto one start offset. [Run: validation passes, but `fit_place_grid` then raises `IndexError: boolean index did not match indexed array` in `get_track_grid`; loud, not silent.]
- environment.py:599: `place_bin_size` given as a list raises a raw TypeError from `ensure_positive_scalar` instead of a ValidationError. [Run: true, "'>' not supported between instances of 'list' and 'float'".]
- `encoding_time.py`:150-158: a precision DataError on float32 `position_time` is re-raised as 'Irregular `position_time` requires explicit continuous tracking intervals'; following its hint skips the check. [Run: true at t = 5000 s, 500 Hz, all samples distinct; the precision message survives only as `__cause__`, and with `valid_position_intervals` the support builds.]
- environment.py:2019: `get_direction`'s `stop_speed_threshold` is compared with distance per sample (np.gradient without spacing), not per second; the docstring gives no unit. [Read: true; the method has no caller, see E6.]

### Engineering reviewer

**Coverage.** Read in full: environment.py, `graph_distances.py`, `_position_dims.py`, `time_edges.py`, `encoding_time.py`. Tests read in full: `test_encoding_time.py`, `test_time_edges.py`, `test_position_dims.py`, tests/environment/test_place_grid.py, `test_track_graph.py`, `test_lazy_graph_distances.py`, `test_multi_edge_track_graph.py`, `test_linear_position_cache.py`; partly: `test_get_bin_ind_snap.py`, `test_edge_id_order.py`; other environment tests by name only. Followed callers in models/base.py, `continuous_state_transitions.py`, likelihoods/common/position.py, `sorted_spikes_kde`/glm fits, analysis/distance2D.py, and the three open environment-fix branches. Not reached: `figurl_2D` and `model_format` users in detail. No code was run; all performance numbers are estimates.

**Checked and found sound.** The unit has no JAX code (jax is imported only for typing), so no jit or retrace concerns. `_all_pairs_distances` and LazyGraphDistances (selection, budgets, row cache, pickling) are tested against independent NetworkX results. Track-graph grids: `test_edge_id_order.py` pins interior bin counts and that each bin center linearizes to its own bin, on four tracks and three edge-id conventions. Time-edge validation runs once per public call and is reused by identity; its tests cover epoch origins, float32 and trimming. The per-access configuration check in `place_grid_` is a few cheap comparisons. `_replace_place_grid` gives the copy its own cache dict, as documented. The linear-position cache matches its docstring. No plan or phase references in names or docstrings.

**Additional one-line items** (verifier's quick check in brackets):

- performance (low): `_make_nD_track_graph` (environment.py:2951-2997) builds the bin graph with a per-bin np.meshgrid loop and a per-edge np.linalg.norm loop, roughly 2 s per 1e4 bins at every fit and saved-model load; analysis.distance2D.make_2D_track_graph_from_environment rebuilds the graph the environment already holds as `track_graphDD`. [Read: both loops are there; not timed. On a pre-0.5.11 pickle the rebuilt graph also differs from `track_graphDD`, see B4.]
- maintainability (low): track-graph distances are solved as dense SciPy blocks, converted to a dict of dicts over all augmented-graph nodes (environment.py:2691-2699), then turned back into bin-by-bin arrays by nested Python loops in two places (environment.py:1926-1935 and `continuous_state_transitions._random_walk_on_track_graph`); `get_manifold_distances` loops per pair (1848-1859). [Read: true.]
- performance (low): `get_distances_to_interior_bins` returns a float64 (n_positions, n_interior) host array (environment.py:1939-1958) that models/base.py casts to float32 on device; at `n_chunks=1` that is 8 x n_time x n_interior bytes plus a host-to-device copy, where a float32 gather would halve it. [Read: true; this is the allocation that bounds E2's scenario.]
- performance (low): `EncodingSupport.__init__` validates uniform spacing twice (encoding_time.py:151 and 172) and scans all samples once per tracking interval (142, 186). [Read: true.]
- maintainability (low): `make_track_graph_with_bin_centers_edges` uses scipy interp1d plus a vertical-edge special case (environment.py:2527-2534) where np.linspace(pos1, pos2, n_bins) gives both coordinates. [Not checked.]
- docs (low): `get_direction`'s docstring lists a ValueError that is never raised (environment.py:1998-1999); a stale '# need to check' comment at 2431; `get_n_bins` and `get_grid` default `bin_size` 2.5 while Environment defaults to 2.0. [Read: true.]
- behaviour, for the other reviewer, not verified by running: callers replace NaN positions with 0 before `get_bin_ind` (models/base.py:856, 956; `sorted_spikes_diffusion.py`:235); in a 2-D arena whose origin is off the track those rows snap far and can raise the tracking-glitch DataQualityWarning for rows that are masked afterwards. [Run at the Environment level: true. For an arena at [50, 100] x [60, 110], `get_bin_ind` of three zeroed rows warns "3 position(s) snapped ... max finite snap distance 79.516 vs threshold 4.000". Not run through a detector.]
- behaviour, for the other reviewer, not verified by running: `vars(Environment())` now contains `_place_grid` and `_cache`, which the constructor wrapper (environment.py:2057, 2087) does not drop, so Spyglass's `vars(env)` then `Environment(**row)` round trip (dj_decoder_conversion.py:185 in the local checkout) would raise TypeError for rows written with this version; this may already be tracked under the Spyglass pin. [Run: true, `TypeError: Environment.__init__() got an unexpected keyword argument '_cache'`. Already recorded: CHANGELOG [Unreleased] says to store `get_params()` "instead of `vars(environment)`, which now also holds the cache", and the compat tests use the `get_params` row format for current versions.]
- tests, outside this unit: tests/properties/ contains no test files although CLAUDE.md refers to property tests. [Checked: the folder holds only `__pycache__`.]
