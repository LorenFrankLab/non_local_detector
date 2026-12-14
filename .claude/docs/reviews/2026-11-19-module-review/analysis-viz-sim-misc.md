# Analysis, visualization, simulators and top-level helpers: verified review findings (main at 23369aa3, 2026-11-19)

Sixteen findings from two reviewers who read the code without running it. Twelve are confirmed and four are partly confirmed; none is refuted as a whole, but several contain a claim that is wrong (listed under "Refuted claims"). Eight are medium and eight are low. Two pairs are the same defect (E4 with B2, E5 with B7).

None of this unit runs inside a detector's `fit` or `predict`. Every finding is reached by calling an analysis, visualization or simulator function directly; Spyglass calls the analysis functions and the two figurl views.

Nothing here is recorded in CHANGELOG `[Unreleased]`, in `.claude/docs/plans/numerical-audit-fixes/` (phase 8 covers this unit), or in an open issue or PR (8 open issues and 4 open PRs checked on 2026-11-19).

Reproduction scripts are in [repro/analysis-viz-sim-misc/](repro/analysis-viz-sim-misc/). Each runs from the repository root with `uv run python <script>`, finished well inside the 2-minute limit, and starts with the output observed on 2026-11-19 (macOS arm64, Python 3.13, matplotlib 3.10.8, xarray 2026.1.0, track_linearization 2.4.0). A script that shows a defect exits with code 1. `non_local_detector.__file__` was `/Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py`.

## Summary

| id | aspect | verdict | severity | location | statement |
|---|---|---|---|---|---|
| analysis-viz-sim-misc.B2 | correctness | confirmed | medium | [src/non_local_detector/simulate/sorted_spikes_simulation.py:602](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L602) | `make_simulated_data` returns six event rows instead of five for 29 of seeds 0..199 (14.5%); later events land on the wrong pause or in a running period. |
| analysis-viz-sim-misc.E4 | tests | confirmed (same defect as B2) | medium | [src/non_local_detector/simulate/sorted_spikes_simulation.py:601](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L601) | No test asserts the number or placement of the simulated events; the suite uses seeds 0 and 1, which are unaffected. |
| analysis-viz-sim-misc.B3 | contracts | confirmed | medium | [src/non_local_detector/visualization/movie.py:109](../../../../src/non_local_detector/visualization/movie.py#L109) | A movie whose `time_slice` starts before row 250 fails with a zero-size `max`, or renders an empty firing-rate panel; `slice(None, n)` raises `TypeError`. |
| analysis-viz-sim-misc.B1 | correctness | confirmed | medium | [src/non_local_detector/visualization/movie.py:275](../../../../src/non_local_detector/visualization/movie.py#L275) | The first frame of each of the last three worker chunks shows the posterior of frame 0 under its own time, position and MAP dot. |
| analysis-viz-sim-misc.E3 | tests | confirmed | medium | [tests/visualization/test_figurl_1D_states.py:66](../../../../tests/visualization/test_figurl_1D_states.py#L66) | No test checks the values, positions and frame bounds the figurl views send to sortingview. The encodings are correct today (checked here). |
| analysis-viz-sim-misc.E6 | tests | partly confirmed | medium | [tests/test_analysis_distance_1d.py:64](../../../../tests/test_analysis_distance_1d.py#L64) | Five of seven `get_trajectory_data` tests run a branch no `Environment` reaches, and the signed distance is tested on a straight chain only. One test the reviewer missed does run the real path. The real path is correct on a Y maze (checked here). |
| analysis-viz-sim-misc.E1 | performance | confirmed (effect unmeasured) | medium | [src/non_local_detector/visualization/figurl_2D.py:258](../../../../src/non_local_detector/visualization/figurl_2D.py#L258) | The figurl encoders stack a (time x bin) MultiIndex over every element to find the non-zero ones; in 1-D over the whole recording at once. |
| analysis-viz-sim-misc.E2 | performance | confirmed (effect unmeasured) | medium | [src/non_local_detector/analysis/distance2D.py:315](../../../../src/non_local_detector/analysis/distance2D.py#L315) | On a track graph, `get_ahead_behind_distance2D` runs two networkx searches per time point by default, or two all-pairs searches per call. |
| analysis-viz-sim-misc.B7 | contracts | confirmed | low | [src/non_local_detector/visualization/_parallel_video_writer.py:88](../../../../src/non_local_detector/visualization/_parallel_video_writer.py#L88) | Importing `visualization.movie` switches the process-wide matplotlib backend to Agg. |
| analysis-viz-sim-misc.E5 | maintainability | partly confirmed (same defect as B7) | low | [src/non_local_detector/visualization/_parallel_video_writer.py:88](../../../../src/non_local_detector/visualization/_parallel_video_writer.py#L88) | The backend switch is real; open figures are not closed on any supported matplotlib. |
| analysis-viz-sim-misc.B4 | contracts | confirmed | low | [src/non_local_detector/analysis/distance2D.py:92](../../../../src/non_local_detector/analysis/distance2D.py#L92) | With a track graph, a NaN position is measured from the last grid bin: 61.5 cm where NaN is correct, and 0 between two NaN positions. |
| analysis-viz-sim-misc.B5 | contracts | confirmed | low | [src/non_local_detector/analysis/distance1D.py:490](../../../../src/non_local_detector/analysis/distance1D.py#L490) | `get_ahead_behind_distance` pairs inputs of different lengths row by row and returns the shorter length. |
| analysis-viz-sim-misc.B6 | contracts | partly confirmed | low | [src/non_local_detector/analysis/distance1D.py:421](../../../../src/non_local_detector/analysis/distance1D.py#L421) | A float NaN segment id is cast to edge 0 on arm64. The input is rarer than claimed: track_linearization returns 0, not NaN, for a NaN position. |
| analysis-viz-sim-misc.B8 | contracts | confirmed | low | [src/non_local_detector/simulate/simulate.py:88](../../../../src/non_local_detector/simulate/simulate.py#L88) | Both pause simulators insert no pause with their default `sampling_frequency=1`. |
| analysis-viz-sim-misc.E7 | maintainability | partly confirmed | low | [src/non_local_detector/simulate/sorted_spikes_simulation.py:227](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L227) | Seven of the eight named groups have no caller outside tests; `ensure_monotonic_increasing` is used on the predict input path. |
| analysis-viz-sim-misc.E8 | docs | confirmed | low | [src/non_local_detector/visualization/figurl_2D.py:574](../../../../src/non_local_detector/visualization/figurl_2D.py#L574) | The 2-D figurl marks `spike_times` and `speed` optional and documents the wrong position time base and posterior layout. |

## Confirmed findings

### analysis-viz-sim-misc.B2 and E4: `make_simulated_data` misplaces events for one seed in seven (medium)

**What is wrong.** [sorted_spikes_simulation.py:601-603](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L601) finds the pauses with `np.isclose(linear_distance, track_height, atol=1e-5)` on a trajectory that already carries N(0, 1e-4) noise (line 580). With numpy's default `rtol` the band is 1e-5 + 1e-5 x 170 = 1.71e-3. Two samples next to each pause are within noise of that band, so the mask can go True, False, True at a pause boundary. That adds a one- or two-sample "pause" to `pause_ind`; `reshape(-1, 2)` still works, and every later event is written one row later.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B2.py`. The reference is the noise-free trajectory with an exact `== track_height` test, which gives five pauses (5.0-8.0007, 18.0-21.0007, 31.0-34.0007, 44.0-47.0007, 57.0-60.0007 s).

- Distance below the track end: 1.462e-3 at 14 samples from a pause, 1.678e-3 at 15, 1.909e-3 at 16, against the 1.71e-3 band and a noise sd of 1e-4.
- `event_times` has 5 rows for 171 of seeds 0..199 and 6 rows for 29 (14.5%; the reviewers predicted about 12%).
- Seed 0 (correct): events start at 6.5007, 19.5000, 32.5000, 45.5000 and 58.5007 s.
- Seed 7: the fragmented event is at 19.5000 s and the continuous inbound event at 19.5013 s. The inbound event overwrites all but the first two samples of the fragmented one, the no-spike event moves to 32.5 s, and there is a sixth row.
- Seed 9: the no-spike event is at 35.5203-36.0203 s, where the animal is running (position 134.08 cm at its start, not 170), so half a second of running spikes is zeroed and marked as an event.
- With `track_height=100, sampling_frequency=500` (the other configuration used in the repository) 0 of 200 seeds are affected, because only one sample is near the band edge.

**Reach.** Simulator only. `is_event`, `event_times` and the spikes inside the pauses are wrong ground truth for the affected seeds; nothing is raised. Every call site in `tests/`, `docs/` and `notebooks/` uses seed 0 or 1 at the default rate, which are unaffected, so no repository result changes.

**Tests (E4).** Searched `tests/` for `event_times` and `is_event`: ten modules use `is_event` as `~is_training`, and [tests/integration/test_simulation_models.py:102](../../../../tests/integration/test_simulation_models.py#L102) checks decode thresholds on it at seed 0. No test asserts `event_times.shape`, where the events are, or which spikes they hold. [tests/test_simulator_contract.py:525](../../../../tests/test_simulator_contract.py#L525) checks only that the default seed has repeated spike times.

**Direction.** Find the pauses before the noise is added, where the comparison is exact, or return the pause indices from `simulate_linear_distance_with_pauses`. A test over several seeds that asserts five rows, each starting inside a pause, would fail today on seed 7.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B2.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B2.py)

### analysis-viz-sim-misc.B3: a movie that starts within 250 rows of the start fails or loses its firing-rate panel (medium)

**What is wrong.** [movie.py:107-111](../../../../src/non_local_detector/visualization/movie.py#L107) cuts the rate with `iloc[time_slice.start - 250 : time_slice.stop + 250]`. For `start < 250` the start is negative and counts from the end of `position_info`. `start=None` is added to an integer. Lines 100 and 104 apply the same integer slice to `results` and to `position_info` without comparing their rows.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B3.py` captures `frame_data` as the existing test does and renders frame 0 with the real `_render_single_env_frame`.

| case | `rate.size` | rendering frame 0 |
|---|---|---|
| control: 5,000 rows, `slice(250, 750)` | 1000 (correct; the window of frame 0 equals rows 0..500) | line drawn |
| 5,000 rows, `slice(0, 500)` | 0 (750 expected) | `ValueError: zero-size array to reduction operation maximum which has no identity` |
| 5,000 rows, `slice(100, 600)` | 0 (850 expected) | same |
| 1,200 rows, `slice(0, 1000)` | 250, taken from rows 950..1199 | no error; the line has 0 points and the y limit is the maximum of rows 950..1199 |
| `slice(None, 500)` | | `TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'` |
| `results` 500 rows at 500 Hz, `position_info` 1,000 rows at 1 kHz, `slice(250, 500)` | | no error; result time 0.500 s is drawn with the position sampled at 0.250 s |

The reviewer's "shows the wrong firing rate" is slightly off: when the window is not empty it has at most 250 rows, the lookup `rate[frame_idx + 250 + window_ind]` always raises `IndexError`, and line 333 swallows it, so the panel is empty with a y limit from the wrong rows. The `ValueError` is not caught by `except IndexError`; in a real run the worker reports it as "Failed rendering frame 0 ... Check your render_frame_func for errors".

**Reach.** `make_single_environment_movie` called directly, with any slice that starts in the first half second of a 500 Hz table, including "from the start" and "the whole recording".

**Tests.** [tests/visualization/test_movie_parallel_chunk.py:181](../../../../tests/visualization/test_movie_parallel_chunk.py#L181) calls the function once with `slice(0, 2)` on two rows, where the negative start clips to 0, and replaces `create_parallel_video`. The rate window is never checked.

**Direction.** Resolve the slice with `time_slice.indices(n_rows)`, clip the window at 0 and keep the offset of the first row so the per-frame lookup stays centred; check that `results` and `position_info` have the same rows (or align them by time).

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B3.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B3.py)

### analysis-viz-sim-misc.B1: the first frame of each later worker chunk shows frame 0's posterior (medium)

**What is wrong.** [movie.py:271-284](../../../../src/non_local_detector/visualization/movie.py#L271): when `axes["mesh"] is None` the mesh is built from `data["posterior"].isel(time=0)`; only the `else` branch uses `frame_idx`. `create_parallel_video` gives each chunk a fresh figure ([_parallel_video_writer.py:388-391, 485](../../../../src/non_local_detector/visualization/_parallel_video_writer.py#L388)), and the movie fixes `max_workers=4`.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B1.py`. On a fresh figure rendered at `frame_idx=50`, the mesh array equals the posterior of frame 0 (True) and not of frame 50 (False; largest difference 0.0537 against a colour scale maximum of 0.0739), while the title reads `time = 0.10`, which is frame 50. Rendering frame 51 on the same figure gives the posterior of frame 51. For 4,000 frames the chunks are (0, 1000), (1000, 2000), (2000, 3000), (3000, 4000), so frames 1000, 2000 and 3000 are wrong.

**Reach.** Every movie of four or more frames has three such frames, at one quarter, one half and three quarters of its length. That is one 16 ms frame each at the default 62.5 fps, and 3% of the frames of a 100-frame replay movie. The severity is the reviewer's; the extent is three frames per movie.

**Tests.** [tests/visualization/test_movie_parallel_chunk.py:59](../../../../tests/visualization/test_movie_parallel_chunk.py#L59) renders frame 50 on a fresh figure and asserts only the bottom-axis limits. The CHANGELOG entry for those limits (line 793) says the fix mirrors the mesh pattern.

**Direction.** Build the mesh from the frame being rendered. The reproduction script's comparison of `mesh.get_array()` with the frame's posterior is the missing assertion.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B1.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B1.py)

### analysis-viz-sim-misc.E3: no test checks what the figurl views send to sortingview (medium)

**What is wrong.** Searching `tests` for `create_1D_decode_view`, `create_2D_decode_view`, `process_decoded_data`, `discretize_and_trim`, `get_observations_per`, `get_trimmed_bin_center_index`, `extract_slice_data`, `get_positions` and `memo_linearize` gives: two monkeypatches of `create_1D_decode_view` ([test_figurl_1D_states.py:66, 103](../../../../tests/visualization/test_figurl_1D_states.py#L66)), two of `create_2D_decode_view` ([test_figurl_2D_overflow_guard.py:158, 200](../../../../tests/visualization/test_figurl_2D_overflow_guard.py#L158)), one `process_decoded_data` call that expects the uint16 `ValueError` (line 124), two length-mismatch checks that stop before the encoding ([test_figurl_optional_dependency.py:83, 95](../../../../tests/visualization/test_figurl_optional_dependency.py#L83)), and the name lists in `test_public_api.py`. sortingview is only in the `viz` extra, and CI syncs the `test` group. Both decode views are in the Spyglass import list of `tests/test_public_api.py`.

A wrong implementation that passes: `x_count * ix + iy` in `memo_linearize`, or frame bounds shifted by one frame.

**Evidence that the code is right today.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E3.py` loads both modules against a stub sortingview and compares with an independent `np.nonzero` encoding of the uint8 array:

- 2-D, 7 frames on a 4 x 3 grid, some frames empty: values (18 entries), locations and frame bounds all equal the reference.
- 2-D, exactly 100,000 frames on a 2 x 2 grid: equal, and the second, empty slice that `while frames_done <= total_frame_count` ([figurl_2D.py:373](../../../../src/non_local_detector/visualization/figurl_2D.py#L373)) runs raises nothing. The reviewer raised this as a possible failure; it is not one.
- 1-D, 6 frames x 5 bins with a gap between arms: values (10 entries), positions and frame bounds equal the reference.

**Direction.** Turn the script into tests; it needs no sortingview.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E3.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E3.py) (passes; it is the missing check, not a failing one)

### analysis-viz-sim-misc.E6: the 1-D trajectory tests mostly run a branch no Environment reaches (medium, partly confirmed)

**What is right.**

- `_FakeEnv` ([tests/test_analysis_distance_1d.py:64](../../../../tests/test_analysis_distance_1d.py#L64)) exposes `place_bin_center_2D_position_` and `place_bin_center_ind_to_edge_id_`. In `src` only [distance1D.py:108 and 120](../../../../src/non_local_detector/analysis/distance1D.py#L108) read them, inside `try/except AttributeError`; `git grep` at v0.6.9 shows the same, so no stored detector has them either. Five of the seven `TestGetTrajectoryData` tests take that branch. Under the rule that code used only by tests is dead, the branch and those five tests go together.
- `TestGetAheadBehindDistance` uses a straight four-node chain with the animal always on edge (0, 1). Its only cross-edge case is "ahead". A wrong implementation that passes: return +1 whenever the two positions are on different edges.
- [tests/models/test_stored_artifact_compatibility.py:607](../../../../tests/models/test_stored_artifact_compatibility.py#L607) asserts only the shape.

**What is narrower than claimed.** The real path does not run "once, with a shape assertion". [tests/environment/test_edge_id_order.py:319](../../../../tests/environment/test_edge_id_order.py#L319) runs `_get_MAP_estimate_2d_position_edges` on a fitted W-track decoder and compares the decoded edges between two `edge_id` labelings. That catches a labeling error but not one common to both labelings, and it does not look at the 2-D positions. `test_uses_nodes_df_fallback` checks one bin's position and edge on a hand-written node table.

**Evidence that the code is right today.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E6.py`: a fitted `Environment` on a Y maze (three 50 cm arms, 15 cm gaps, 77 bins of which 75 interior), animal 20 cm from the centre, four decoded bins on all three arms, heading toward and away from the centre. Expected values come from the arm geometry, not the node table. Mental positions agree to 3.6e-15 cm, edges match, signed distances agree to 3.6e-15 cm with the right signs, and a no-mass row gives NaN.

**Direction.** Replace the `_FakeEnv` tests with the Y-maze check and remove the two legacy-attribute branches.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E6.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E6.py) (passes; it is the missing check)

### analysis-viz-sim-misc.E1: figurl encoders stack every (time, bin) element to find the non-zero ones (medium, effect unmeasured)

**What is wrong.** [figurl_2D.py:257-262](../../../../src/non_local_detector/visualization/figurl_2D.py#L257) and [figurl_1D.py:91-95](../../../../src/non_local_detector/visualization/figurl_1D.py#L91) multiply the posterior by 255 (a float copy), `stack` it over time and position, and keep the entries above zero with `where(drop=True)`. In 2-D each kept entry then goes through a Python call on a `(time, y, x)` tuple (lines 281-282), and the per-frame counts come from `np.unique` plus `xr.align` (lines 301-305).

**How often it runs.** Once per figurl call: per 100,000-frame chunk in 2-D (`frame_step_size`, line 345), and over the whole recording in one piece in 1-D (`create_1D_decode_view`, line 167). There is no JAX here and no cache.

**Why the mechanism is real.** In the locked xarray (2026.1.0), `PandasMultiIndex.stack` builds the index codes with `np.meshgrid(*split_labels)` and then `[x.ravel().tolist() for x in labels_mesh]`: one int64 array and one Python list per level, each with one entry per (time, bin) element, before pandas stores the codes. The cost is therefore proportional to n_time x n_bins, not to the few non-zero entries. A 2-D chunk of 100,000 frames on a 50 x 50 grid is 2.5e8 elements; a 1-D decode of one hour at 500 Hz on 150 bins is 2.7e8. The reviewer's byte estimates assumed compact codes; with the list conversion the transient is larger than they wrote. Not measured.

**How to measure at small size.** With the stub loader in the E3 script, run `tracemalloc` around `process_decoded_data` on a sparse (2000, 50, 50) posterior and around the `np.nonzero` reference in the same script, which gives the same three arrays. Scale by n_time x n_bins.

**Tests.** None measure cost; see E3 for the output.

**Direction.** `np.nonzero` on the uint8 array per chunk gives values, bin indices (`x_count * iy + ix`) and `np.bincount` frame counts directly, in both views.

### analysis-viz-sim-misc.E2: 2-D graph distance searches per time point (medium, effect unmeasured)

**What is wrong.** `get_ahead_behind_distance2D` defaults to `precomputed_distance=False` ([distance2D.py:407](../../../../src/non_local_detector/analysis/distance2D.py#L407)) and passes it to both helpers. `get_2D_distance` then calls `nx.shortest_path_length` once per time point (lines 313-320), and `get_map_estimate_direction_from_track_graph` calls `nx.shortest_path` once per time point (lines 204-213). With `precomputed_distance=True` each call runs all-pairs `nx.shortest_path_length` into an `(n_nodes, n_nodes)` float table (lines 300-307) and all-pairs `nx.shortest_path`, full paths included, into an `(n_nodes, n_nodes)` int table (lines 158-178). Nothing is cached between calls, and n_nodes counts every grid bin, on the track or not.

**What already exists.** A fitted N-D `Environment` holds graph distances between bins, which `Environment.get_manifold_distances` looks up as `distance_between_nodes_[bin_ind1, bin_ind2]` ([environment.py:1861](../../../../src/non_local_detector/environment.py#L1861)). The first step for the direction is not stored.

**How often it runs.** Once per analysis call, over all n_time decode bins. Callers are direct users of the analysis functions with a track graph and `edges`. Spyglass's 2-D path passes the track graph without `edges` and raises `ValueError` before any search (see the additional items), so it does not reach this code today.

**How to measure at small size.** Fit `Environment(place_bin_size=2.5)` on uniform points in a 100 x 100 square (about 1,600 bins). For 200 random head and MAP pairs, time `get_ahead_behind_distance2D(..., track_graph=env.track_graphDD, edges=env.edges_)` with `precomputed_distance` False and True and `env.get_manifold_distances` on the same pairs, and check the magnitudes agree. The per-point branch scales with n_time; the all-pairs branch with n_nodes squared.

**Tests.** `TestAheadBehindDistance2DTrackGraph` uses 8 to 15 time points on a roughly 12 x 12 grid and compares the two branches with each other.

**Direction.** Look distances up in the environment's table, and get the first step from a predecessor matrix of the same scipy search.

### analysis-viz-sim-misc.B7 and E5: importing the movie module switches the matplotlib backend (low)

**What is wrong.** [_parallel_video_writer.py:88](../../../../src/non_local_detector/visualization/_parallel_video_writer.py#L88) calls `mpl.use("Agg")` at import, and [movie.py:19](../../../../src/non_local_detector/visualization/movie.py#L19) imports that module. The worker sets Agg for itself at line 480, so the module-level call is not needed to render.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B7.py` selects the svg backend and opens a figure:

| after | backend | open figures |
|---|---|---|
| start | svg | [1] |
| `import non_local_detector` | svg | [1] |
| `import non_local_detector.visualization` | svg | [1] |
| `import non_local_detector.visualization.movie` | agg | [1] |

**E5's extra claim is wrong.** The open figure survives. matplotlib removed the close-on-switch in 3.10 (the installed `pyplot.switch_backend` has no `close("all")`), and `pyproject.toml` requires matplotlib >= 3.10. Observed on 3.10.8; 3.10.0 was not run.

**Reach.** Only code that imports `visualization.movie`; the package and `visualization` imports leave the backend alone. In a notebook on the inline backend, later figures are expected to stop displaying until the backend is reset. That was not run.

**Tests.** [tests/test_import_side_effects.py](../../../../tests/test_import_side_effects.py) checks sklearn's configuration after importing the package and `models` only.

**Direction.** Drop the module-level call.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B7.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B7.py)

### analysis-viz-sim-misc.B4: a NaN position is measured from the last grid bin (low)

**What is wrong.** [distance2D.py:92](../../../../src/non_local_detector/analysis/distance2D.py#L92): `np.searchsorted` puts NaN after the last edge, so `get_bin_ind` returns the highest bin in each dimension. The callers at lines 155-156, 201-202, 298-299 and 310-311 use it unchecked.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B4.py`, 50 x 50 cm arena in 5 cm bins (12 x 12 grid with padding), position `[nan, nan]` against `[10, 10]`. The reference is NaN, which the Euclidean branch returns.

| interior | call | result |
|---|---|---|
| all bins (`infer_track_interior=False`) | `get_2D_distance`, either `precomputed_distance` | 61.54 (equal to the graph distance from the corner bin, flat index 143) |
| all bins | NaN to NaN | 0.0 |
| all bins | `get_ahead_behind_distance2D`, NaN head | -61.54 |
| all bins | `get_ahead_behind_distance2D`, NaN MAP | 61.54 |
| inferred (ring-shaped occupancy) | `get_2D_distance` | inf (the corner bin is off the track), and 0.0 for NaN to NaN |
| inferred | `get_ahead_behind_distance2D`, NaN MAP | NaN (inf times a NaN sign) |

**Reach.** Analysis functions called directly with a track graph. `maximum_a_posteriori_estimate` returns NaN rows for time bins with no mass on a position bin, so the package produces NaN MAP positions itself. The Spyglass migration patch masks non-finite rows before the call.

**Tests.** `TestGetBinInd` covers a bin centre and the right edge; no test passes a NaN position to the graph branch.

**Direction.** Return NaN where either position has a non-finite coordinate, before the bin lookup.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B4.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B4.py)

### analysis-viz-sim-misc.B5: `get_ahead_behind_distance` truncates inputs of different lengths (low)

**What is wrong.** [distance1D.py:490-497](../../../../src/non_local_detector/analysis/distance1D.py#L490) zips the five per-time inputs with `strict=False`, and `get_trajectory_data` (lines 417-431) returns the tracking arrays without comparing their length with the posterior's.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B5.py`, on a fitted `Environment` for a straight 100 cm track: a posterior with 5 rows and tracking with 3 rows. `get_trajectory_data` returns lengths 3, 3, 3, 5, 5 and `get_ahead_behind_distance` returns 3 values, `[9, 29, 49]`, with no error. Those three values are the correct distances for the first three decode rows, so the output looks plausible.

**Reach.** Direct calls. Released Spyglass passes `linear_position_info.loc[time_slice]` and the posterior of the same time slice without aligning them (the removed lines 807-824 in `docs/spyglass_migration/spyglass-current-explicit-time-grid.patch`); the migration patch aligns them with `align_tracking_to_results` first.

**Tests.** `TestGetAheadBehindDistance` and `TestGetTrajectoryData` always pass equal lengths.

**Direction.** `strict=True`, or one length check in `get_trajectory_data`.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B5.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B5.py)

### analysis-viz-sim-misc.B6: a NaN segment id is cast to an integer (low, partly confirmed)

**What is right.** [distance1D.py:421](../../../../src/non_local_detector/analysis/distance1D.py#L421) is `np.asarray(track_segment_id).astype(int)`. On this arm64 machine `np.asarray([0.0, nan]).astype(int)` gives `[0, 0]` with `RuntimeWarning: invalid value encountered in cast`. On a fitted L-shaped `Environment`, segment ids `[1, nan, 1]` give edges `[[1, 2], [0, 1], [1, 2]]`, and the NaN row's signed distance is 79.0 where its neighbours are 19.0. x86-64 was not run; there the cast gives INT64_MIN and the next line raises `IndexError`.

**What is narrower.** The finding assumed the linearization emits NaN ids. It does not: `track_linearization.get_linearized_position` (2.4.0, the locked version and the floor) returns `track_segment_id` `[1, 0, 1]` with a NaN linear and projected position for a NaN position row. The object column that `align_tracking_to_results` returns for unsupported rows raises `ValueError: cannot convert float NaN to integer` on every platform. A float column with NaN therefore needs a user-side reindex or merge. The Spyglass migration patch masks non-finite ids first.

**Tests.** `TestGetTrajectoryData` uses integer ids only.

**Direction.** Refuse non-finite ids with a `ValidationError` that names the argument.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B6.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B6.py)

### analysis-viz-sim-misc.B8: the pause simulators insert no pause by default (low)

**What is wrong.** [simulate.py:57-58, 88](../../../../src/non_local_detector/simulate/simulate.py#L57) and [sorted_spikes_simulation.py:365-366, 395](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L365): `n_pause_samples = int(pause * sampling_frequency)` with defaults 0.5 and 1 is 0.

**Evidence.** `uv run python .claude/docs/reviews/2026-11-19-module-review/repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B8.py`, 60 s at 500 Hz:

- `simulate_position_with_pauses(time, 180.0)` equals `simulate_position(time, 180.0)` exactly; the longest run at 180 is 1 sample where the docstring says 0.5 s.
- `sampling_frequency=500` gives 250 samples (0.500 s). `sampling_frequency=250` with the same 500 Hz `time` gives 125 samples (0.250 s), so a mismatch with `time` halves the pause without a message.
- `simulate_linear_distance_with_pauses(time, 170.0)` equals the unpaused sinusoid; with `sampling_frequency=500` the run is 251 samples.

**Reach.** Simulators called with defaults. `make_simulated_data` passes `sampling_frequency` explicitly.

**Tests.** [tests/test_simulate_position_with_pauses.py](../../../../tests/test_simulate_position_with_pauses.py) passes `sampling_frequency` in every call.

**Direction.** Take the sample interval from `time`, or make `sampling_frequency` required. See E7: `simulate_position_with_pauses` has no caller outside its test.

**Reproduction.** [repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B8.py](repro/analysis-viz-sim-misc/analysis-viz-sim-misc.B8.py)

### analysis-viz-sim-misc.E7: code with no caller outside tests (low, partly confirmed)

Searched each name as a whole word in `src`, `tests`, `docs`, `notebooks`, `scripts`, `benchmarks`, `research`, `README.md`, `CHANGELOG.md` and `CONTRIBUTING.md`. None is looked up dynamically, and none is in the Spyglass import list of `tests/test_public_api.py`; the simulate names are in `__all__`, so they appear in the generated API reference.

| name | where it is used | verdict |
|---|---|---|
| `get_firing_rate` | its definition, one test ([tests/test_simulator_contract.py:343](../../../../tests/test_simulator_contract.py#L343)), a CHANGELOG entry | unused |
| `estimate_position_density`, `estimate_position_distance`, and this module's `gaussian_pdf` | only by `get_firing_rate`; scripts and notebooks import `gaussian_pdf` from `likelihoods.common` | unused |
| `simulate_two_state_inhomogenous_poisson` | definition only | unused |
| `simulate_neuron_with_place_field` | only by `simulate_two_state_inhomogenous_poisson`, plus re-exports | unused |
| `simulate_position_with_pauses` | definition, re-export, its own test file, a CHANGELOG entry | unused |
| `figurl_2D.make_track` | definition only | unused |
| `frame_data["position_info"]`, `["position_name"]` | packed at [movie.py:128-129](../../../../src/non_local_detector/visualization/movie.py#L128); `_render_single_env_frame` never reads them. The whole table is pickled once in validation and once per worker chunk. | unused |
| `_validation.ensure_monotonic_increasing` | [models/_input_validation.py:1069](../../../../src/non_local_detector/models/_input_validation.py#L1069) checks `position_time` with it on the predict input path | **in use; this part of the finding is wrong** |

**Direction.** Delete the unused names with their tests. B8 and the additional items on NaN positions in `simulate_neuron_with_place_field` then need no fix for the removed functions.

### analysis-viz-sim-misc.E8: 2-D figurl docstrings and signature (low)

Compared line by line with the code:

- [figurl_2D.py:580, 582](../../../../src/non_local_detector/visualization/figurl_2D.py#L580) default `spike_times` and `speed` to None and the docstring calls both optional. `spike_times=None` raises `ValueError` at lines 664-666, after `create_2D_decode_view` has encoded the whole posterior (lines 623-630). `speed=None` becomes `np.asarray(None, dtype=np.float32)`, a 0-d NaN (run in the additional-items script), passed as `y` against a length-n `t`.
- Lines 589-592 document `position_time` and `position` with shape `(n_time_position, ...)`, "sample times for the position data". Lines 542-549 require `posterior.shape[0] == position.shape[0]` and the error hint says "Pass position sampled at the decoding time bins".
- Lines 524-525 document the `posterior` of `create_2D_decode_view` as `(n_time, n_position_bins)`. `process_decoded_data` reads `posterior.x_position` and `y_position` (lines 146-147) and stacks `["time", "y_position", "x_position"]` (line 258).

**Reach.** Direct callers; both functions are in the Spyglass import list. **Tests.** `test_default_posterior_has_no_false_peak_at_last_bin` omits both arguments but stops at the patched decode view. **Direction.** Make `spike_times` and `speed` required (or handle None before building the view) and correct the three shapes.

## Refuted claims and unverified items

No finding is refuted as a whole. These claims inside confirmed or partly confirmed findings are wrong:

- **E5, "closes every open figure".** Observed `figures=[1]` after the import on matplotlib 3.10.8. matplotlib dropped the close-on-switch in 3.10, which is the package's floor.
- **E7, `ensure_monotonic_increasing` has no production caller.** `models/_input_validation.py:1069` calls it for `position_time` when decoding.
- **E6, the real path "runs on a real object once, with a shape assertion".** `tests/environment/test_edge_id_order.py:319` also runs it, on a W-track decoder, and compares edges.
- **B6, missing tracking gives NaN segment ids.** track_linearization 2.4.0 returns id 0 for a NaN position, and the object column from `align_tracking_to_results` raises a clear `ValueError`.
- **E3, the empty slice at a multiple of 100,000 frames** was offered as a possible unnoticed failure. It works (checked at exactly 100,000 frames).
- **B3, "shows the wrong firing rate".** The panel is empty in that case, with a y limit from the wrong rows.

Not verified:

- **B6 on x86-64** (`IndexError` instead of edge 0). Running the B6 script on a Linux x86-64 machine settles it.
- **B7 in a notebook.** Importing `visualization.movie` in a Jupyter cell on the inline backend and then plotting settles whether figures stop displaying.
- **E1 and E2 effect sizes.** See "How to measure at small size" in each section.
- **matplotlib 3.10.0 exactly** for the figure-closing claim; only 3.10.8 was run.

## Additional one-line items

Run in [repro/analysis-viz-sim-misc/additional-items.py](repro/analysis-viz-sim-misc/additional-items.py) unless marked "read". None is in the CHANGELOG, the audit plan or an open issue, except where noted.

| item | result |
|---|---|
| `static.py:84` `get_multiunit_firing_rate` smooths with zero padding (both reviewers) | Confirmed. Constant 2000 Hz input: 2000.0 in the middle, 1053.2 (52.7%) at the first and last row, within 1% from row 17 (34 ms). Phase 8 fixed this in `get_map_speed` and `get_velocity` only. Shown in the movie and both figurl views. |
| `distance1D.py:50-51, 595-600` a no-mass row distorts its neighbours' speed | Confirmed. True speed 1000 cm/s, row 6 without mass, no smoothing: rows 4..8 are 1000, 1500, NaN, 500, 1000. Default smoothing: 1106.9, 1115.2, NaN, 884.8, 892.9. The `_most_likely_bins` docstring says the borrowed bin "adds no jump". |
| `sorted_spikes_simulation.py:616` `make_simulated_data(n_neurons=1)` | Confirmed: `ValueError: cannot convert float NaN to integer`. `n_neurons=2` works. |
| `simulate.py:194-196` `n_mark_dims=1` | Confirmed: `ValueError: shape mismatch: value array of shape (11,) could not be broadcast to indexing result of shape (11,1)`. `n_mark_dims=2` works. |
| `_validation.py:55` tolerance (both reviewers) | Confirmed. Documented 1e-6; sums of 1 + 5e-6 and 1 + 1e-5 pass, 1 + 1.2e-5 raises (`np.isclose` adds `rtol=1e-5`). Callers: `models/_input_validation.py:2503`, `likelihoods/gmm.py:1028`. |
| `_common.py:147` NaN position in `simulate_neuron_with_place_field` | Confirmed: `ValueError: lam value too large`. Unused function (E7). |
| `clusterless_simulation.py:532-548, 641-654` mixed replays ignore `sampling_frequency` for the continuous segment | Confirmed for `make_hover_continuous_hover_replay`: 197 samples at both 1000 and 2000 Hz, so the duration halves (0.1970 s and 0.0985 s). The other helper was read, not run. |
| `figurl_2D.py:582, 664` `speed=None`, `spike_times=None` | Confirmed; see E8. |
| `time_alignment.py:29` annotation `ArrayLike \| None` | Confirmed: None raises `ValidationError: valid_position_intervals must be ordered, non-overlapping [start, stop] intervals`. |
| `time_alignment.py:87-135` messages do not name the column | Confirmed for a missing column: `Declare existing position, categorical, and circular columns`. |
| `distance2D.py:204-237` sign from the first step of a grid path | Confirmed. Open 100 x 100 cm arena, 5 cm bins, 400 random pairs and headings: 35 have a sign that differs from `cos(heading - true direction)`; 31 of the 336 pairs more than 20 cm apart, with the heading up to 35.9 degrees from perpendicular. |
| `docs/spyglass_migration/spyglass-current-explicit-time-grid.patch` 889-894, 1354-1359 calls `get_ahead_behind_distance2D` with `track_graphDD` and no `edges` | Confirmed (read). The call raises the `ValueError` at `distance2D.py:287-289`. Released Spyglass makes the same call, and v0.6.9 failed there with an `IndexError` (CHANGELOG line 739 records the change of error), so Spyglass's 2-D track-graph ahead/behind path fails before and after the patch. |
| `distance2D.py:56-108` `get_bin_ind` copies `Environment.get_bin_ind` without the snap to interior bins | Confirmed (read). |
| `_parallel_video_writer.py:20, 246` name a `parallel_video_writer` module and an examples file that do not exist; `distance1D.py:390` names `SortedSpikesClassifier` and `ClusterlessClassifier` | Confirmed (read; `src` defines `SortedSpikesDecoder` and `ClusterlessDecoder` only). |
| `figurl_2D.py:134` uses `1 / median` where `figurl_1D` uses `get_sampling_freq` | Confirmed (read). |
| `static.py:72-80` stacks an `(n_time, n_units)` count matrix to sum it; the movie computes the rate over all of `position_info` for a short slice | Mechanism confirmed (read: `np.stack(..., axis=1)` then `.sum(axis=1)`; `movie.py:90-96`). Not measured. |
| `time_alignment.py:163-206` cost n_runs x n_columns x n_bins | Mechanism confirmed (read: full-length comparisons per run and per column run). Not measured. |
| `figurl_1D.py:169-185` results with time gaps drawn compressed | Not verified; it depends on the sortingview front end, which is not installed. |
| `movie.py:275` mesh from frame 0 (engineering reviewer) | Same as B1. |
| `sample_posterior` builds one `rv_histogram` per time bin; the MAP path's transient copies; `static.py:194` meshgrid; duplicated helpers between `figurl_1D` and `figurl_2D`; clusterless replay makers returning NaN-padded arrays | Not checked. |

## Reviewers' notes, as received

### Behaviour reviewer

**Coverage.** Read in full: all 5 files in analysis/, all 7 in visualization/, all 5 in simulate/, plus __init__.py, _validation.py, _warnings.py, exceptions.py, types.py, _jax_typing.py. Read in part to follow calls: environment.py (get_grid, get_track_interior, track-graph grid, _make_nD_track_graph, gaussian_smooth, _calculate_linear_position), models/_results.py, non_local_model._get_conditional_non_local_posterior, _position_dims.py, time_edges_from_centers, spike-count helper, callers of the validation helpers. Tests: read two files and test names only. Not reached: sortingview internals (not installed). Nothing was executed.

**Checked and found sound.** sample_posterior: rv_histogram(density=False) gives per-bin mass; NaN bins and no-mass rows handled. get_spatial_posterior drops position-less bins before unstack; multi-environment sums refused. MAP estimate: NaN and zero rows, dimension order. get_map_speed and get_velocity: difference stencils, units, renormalised smoothing. distance2D bin index matches padded grid and node ids. 1-D ahead/behind node ordering and sign; gap bins never selected. align_tracking_to_results: whole-bin support, NaN run splits, categorical ownership, circular wrap. get_sampling_freq; figurl uint8/uint16 bounds; movie set_array order. Simulators: analytic field peak, single-uniform Bernoulli draw, repeated spike times, sample-centred bins. Validation helpers: callers check finiteness first.

**Additional one-line items.**

- visualization/static.py:84 get_multiunit_firing_rate smooths with zero padding, so the first and last samples read about 53% of the true rate at 500 Hz; the same defect was fixed in get_map_speed and get_velocity only.
- analysis/distance1D.py:50-51 and 595-600: a no-mass row is filled with the next row's bin before central differencing, so the row before reads 1.5x and the row after 0.5x the true speed, contrary to the 'adds no jump' docstring.
- visualization/figurl_2D.py:582 and 664: speed=None and spike_times=None are documented as optional but spike_times=None raises only after the decode view is built, and speed=None becomes a 0-d NaN array.
- visualization/figurl_1D.py:169-185: the decode view is described by start time plus a uniform sampling rate, so results with time gaps would be drawn compressed relative to the other panels (low confidence; sortingview not installed).
- simulate/clusterless_simulation.py:532-548 and 641-654: the mixed replay helpers do not pass sampling_frequency to make_continuous_replay, so a non-default value only relabels the time axis and scales the replay speed.
- simulate/_common.py:147: simulate_neuron_with_place_field raises numpy's ValueError on a NaN position (rng.poisson of NaN), while its siblings document NaN handling.
- simulate/sorted_spikes_simulation.py:616: make_simulated_data(n_neurons=1) fails with 'cannot convert float NaN to integer' (median of an empty diff).
- simulate/simulate.py:194-196: n_mark_dims=1 with more than one spike on a neuron likely fails, because scipy's rvs returns shape (k,) which cannot be assigned to a (k, 1) selection.
- _validation.py:55: ensure_probability_distribution uses np.isclose with its default rtol, so the effective tolerance is tolerance + 1e-5, not the documented 1e-6.
- analysis/time_alignment.py:87-135: the ValidationError messages do not name the offending column or condition (for example 'Declare existing position, categorical, and circular columns').
- analysis/distance2D.py:204-237: with a grid graph the ahead/behind sign comes from the first 8-neighbour step of an arbitrary shortest path (45 degree granularity), so it can be wrong when heading is near perpendicular to the true direction.

### Engineering reviewer

**Coverage.** Read in full: all 24 unit files (analysis x5, visualization x7, simulate x5, __init__, _validation, _warnings, exceptions, types, _jax_typing). Followed into environment.py (get_bin_ind, get_manifold_distances, graph distances, track-grid node frame, gaussian_smooth), spike_rows.get_spikecount_per_time_bin, _get_conditional_non_local_posterior, and the installed xarray stack code. Tests read: test_analysis_distance, test_analysis_distance_1d, test_analysis_time_alignment, all figurl/movie/multiunit tests, test_public_api, most of test_simulator_contract and the sample_posterior tests. Skimmed by name only: test_validation, test_exceptions, test_warning_categories, test_clusterless_simulation_consistency. Read audit overview and phase 8 only. Nothing was executed.

**Checked and found sound.** get_map_speed end samples (insert at 0, append) and the smooth(x)/smooth(ones) renormalisation, also in get_velocity. _most_likely_bins borrowing the next defined row. maximum_a_posteriori_estimate coordinate order (meshgrid ij vs transpose) and NaN handling. get_spatial_posterior dropping NaN-position bins before unstack. sample_posterior: one Generator, NaN bins hold no mass. simulate_multiunit_with_place_fields: one uniform chooses spike and neuron without bias; NaN position gives no spike. Place-field normalisation by the centre value. make_simulated_run_data bins centred on samples. get_sampling_freq matches its docstring. uint16 guard is on the largest index. Multiunit row edges and per-row durations. align_tracking categorical ownership and circular rewrap. No JAX code besides two typed wrappers; no plan or phase names in the unit.

**Additional one-line items.**

- tests/behaviour: movie.py:275 builds the mesh on a worker's first frame from posterior.isel(time=0), not frame_idx, so the first frame of each later chunk shows frame 0's posterior; tests/visualization/test_movie_parallel_chunk.py:59 checks only the ax1 limits.
- performance (hypothesis): static.py:72-80 get_multiunit_firing_rate stacks an (n_time, n_units) int64 count matrix only to sum it (about 2.4 GB for 1e6 rows x 300 units); the movie computes it over the whole recording for a short slice.
- behaviour: static.py:84-88 smooths the multiunit rate with the zero-padded gaussian_smooth, so its first and last samples read low; the same defect was fixed for get_map_speed and get_velocity only.
- performance (hypothesis): posterior.py:305-312 sample_posterior builds one scipy rv_histogram per time bin in a Python loop; tests/test_analysis_posterior.py:128 monkeypatches rv_histogram.rvs, which pins that implementation.
- performance (hypothesis): time_alignment.py:163-206 does full-length comparisons and a boolean .loc assignment per finite run and column, so cost is n_runs x n_columns x n_bins; np.isfinite(values) is recomputed inside the run loop.
- docs: time_alignment.py:29 annotates valid_position_intervals as ArrayLike | None, but None is rejected with a ValidationError.
- maintainability: distance2D.py:56-108 get_bin_ind copies Environment.get_bin_ind without the snap to interior bins, so an off-track head position gives inf/NaN where Environment.get_manifold_distances is finite; TestGetBinInd (tests/test_analysis_distance.py:308) pins 1-based indices from untrimmed edges that no caller passes.
- contracts: docs/spyglass_migration/spyglass-current-explicit-time-grid.patch (lines 889-894, 1354-1359) calls get_ahead_behind_distance2D with track_graphDD and no edges, which distance2D.py:287-289 rejects with ValueError.
- docs: _parallel_video_writer.py:20 imports from `parallel_video_writer` and line 246 points users to parallel_video_writer_examples.py; neither exists. distance1D.py:390 names SortedSpikesClassifier and ClusterlessClassifier, which do not exist.
- maintainability: figurl_1D and figurl_2D duplicate discretize_and_trim, the per-frame counting, COLOR_CYCLE and the three timeseries panels; figurl_2D.py:134 estimates the sampling rate as 1/median while figurl_1D uses the corrected get_sampling_freq.
- maintainability: the clusterless replay makers return NaN-padded (n_time, n_features, n_tetrodes) arrays although the module docstring states the per-electrode list contract; docs/tutorials/04 converts them by hand.
- docs: _validation.ensure_probability_distribution documents tolerance=1e-6, but np.isclose adds the default rtol of 1e-5, so the effective tolerance is 1.1e-5.
- performance (hypothesis): the MAP path (get_position_posterior: isel copy, unstack, nansum; then np.where and nansum in maximum_a_posteriori_estimate) makes about 3-4 transient copies of the spatial posterior.
- performance: static.py:194 builds np.meshgrid(results_time, bin_centers) although pcolormesh accepts 1-D coordinates, and time_slice=None plots the whole recording.

## Verifier's notes outside the numbered findings

Three things outside the numbered findings that the maintainer should see: (1) get_multiunit_firing_rate reads 52.7% of the true rate at its first and last row (zero-padded smoothing; phase 8 fixed only the two speed functions), and it feeds the movie and both figurl views. (2) The Spyglass migration patch still calls get_ahead_behind_distance2D with track_graphDD and no edges, which raises ValueError, so Spyglass's 2-D track-graph ahead/behind path fails before and after the patch. (3) track_linearization 2.4.0 returns segment id 0 with a NaN projected position for a NaN position row; what get_ahead_behind_distance does with that row was not checked.

Method note: E5 is an engineering finding but its verdict rests on a run (the B7 script), so its method is ran_repro. E3 and E6 are settled by reading the tests; their scripts are supporting checks that pass and could become the missing tests.

---

This report is the verifier's own text. The verifier's write to this path was refused by the agent harness, so it returned the report in its result and it was saved here afterwards without changes.
