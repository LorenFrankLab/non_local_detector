Branch perf/analysis-distances-from-environment-table, created from fix/environment-grid-dtype-and-labels (a68d62d5). The worktree is clean.

Commit 46296317 (B4):
- In the track-graph branch of get_2D_distance and get_map_estimate_direction_from_track_graph, rows with a non-finite coordinate in either position stay NaN and are left out before the bin lookup. Finite rows are computed as before.
- The disconnected-graph warning still names the original time index.
- Docstrings updated. New CHANGELOG section "2-D ahead/behind distances" with a Fixed: entry.
- Test: TestAheadBehindDistance2DTrackGraph::test_nan_position_gives_nan[precomputed|nonprecomputed]. Before the fix, np.isnan(array([inf, inf, inf, 0.])) was all False, so it failed; it passes after. It also checks that the finite rows are bit-identical to calling with those rows alone.
- B4 repro (scratch/B4_repro.py): 61.54, 0.0 and inf all became NaN, and the repro now prints PASS.

E2 scratch files: bench_e2.py with bench_baseline.log; prototype_e2.py with prototype_e2.log.
- Baseline (100x100 field, place_bin_size 2.5, 1,764 bins of which 1,600 interior, 200 pairs): precomputed False 0.359 s min of 5, 0.3 MiB traced; True 7.14 s, 25.1 MiB. Both equal env.get_manifold_distances exactly, and the two branches already disagree on 6 signs.
- Prototype: distances D[a,b] from env.distance_between_nodes_, binned with the module's get_bin_ind on env.edges_.
  - Neighbour argmin, argmin_n w(a,n)+D[b,n]: 2.8 ms, 1.9 MiB.
  - Predecessor matrix (dijkstra(return_predecessors) from the distinct MAP bins): 25 ms, 4.7 MiB.
  - Distance difference 0.0 on both. Sign flips vs per-point: 23/200, all ties within 4.3e-14.
  - W track (1,369 bins, 500 pairs): per-point 0.153 s, neighbour 0.8 ms; 20 flips, all ties within 5.7e-14.
- Recommendation: neighbour argmin. It reads only the table and keeps no (n_bins, n_bins) array. Tie rule: the first exact minimum in neighbour (node id) order.

Not done: the E2 implementation, value test, no-search test and Changed: entry, pending the decisions. Unrelated: distance2D.get_bin_ind leaves out Environment's snap to interior bins.

---

The implementer's write to this path was refused by the agent harness, so it returned this note in its result and the orchestrator saved it here unchanged.

---

## Second agent (E2 implementation, after the maintainer's decisions)

Branch head ac0e8067; 46296317 kept. The worktree is clean. Scratch files are in `scratch/analysis-distances-from-environment-table/`.

### Commits

- **bced5aa5 Read 2-D track-graph distances from a distance table, not networkx searches.** This is `distance2D.py`, the tests and CHANGELOG.
  - New keyword-only `environment=None` on `get_2D_distance`, `get_map_estimate_direction_from_track_graph`, `head_direction_similarity` and `get_ahead_behind_distance2D`. In the direction function, `track_graph` and `edges` default to None.
  - One private path, `_graph_distance_and_direction`, serves all four functions:
    - Positions are binned with the module's `get_bin_ind` (the ruling).
    - Distinct (head bin, MAP bin) pairs are looked up once.
    - The distance table D is `environment.distance_between_nodes_` (a dense array or a `LazyGraphDistances`). With `track_graph` + `edges` it is `LazyGraphDistances.from_graph(track_graph, max_cache_bytes=0)`.
    - One paired query `D[b, [a, neighbours(a)...]]` reads one row per distinct MAP bin b. It gives the distance `D[b, a]` and the neighbour costs `w(a, n) + D[b, n]`.
    - The first step is the plain argmin, with neighbours sorted by ascending node id. This is decision 4, and it is stated in the Notes of `get_map_estimate_direction_from_track_graph`.
    - When a == b the step is a itself, so the direction is 0. An unreachable pair gives distance inf and direction NaN.
  - `get_ahead_behind_distance2D` gets both outputs from that one call.
  - `precomputed_distance`: default None everywhere. Any value raises one `FutureWarning` via `user_stacklevel()`, and it is not passed down. It is documented as deprecated.
  - CHANGELOG: a Changed entry with the times, and a Deprecated entry, in the "2-D ahead/behind distances" section.
- **ac0e8067 Pass the fitted environment in the Spyglass patches' 2-D ahead/behind call.** This changes the two `+` lines in each of `spyglass-explicit-time-grid.patch` and `spyglass-current-explicit-time-grid.patch`. They now pass `environment=classifier.environments_[0]`.
  - Hunk line counts are unchanged, and `git apply --stat` parses both patches.
  - Adds the test `test_spyglass_2d_ahead_behind_call_with_a_stored_model` and a "Changed (development)" CHANGELOG line.

### Choices I made that the brief did not spell out

1. **`environments_[0]`, not `environments[0]`, in the patch.** A model fitted by this version keeps only the configuration in `environments`.
   - On the stored `main-11d9b3de` ContFrag 2-D model, `classifier.environments[0].track_graphDD` raises `NotFittedError: Environment has not been fitted`.
   - `environments_[0]` is fitted there. Old pickles get `environments_ = environments` on load (`_persistence.py:223`), which I checked on the v0.6.0, v0.6.9, main-66047901 and main-d5f85823 2-D models.
   - So the old patch line was broken twice: no `edges` gave `ValueError`, and an unfitted environment gave `NotFittedError`.
2. **New `ValueError`s:**
   - `environment` together with `track_graph` or `edges`: "not both".
   - An environment without `track_graphDD` (fitted on a track graph).
   - Neither argument given, in the direction function, which has no Euclidean mode.
   - A `track_graph` without `edges` keeps the old message.
3. **Distances are read as `D[b, a]`**, from the MAP bin's row, so both paths read the same row. Against today they differ by at most 8.8e-16 relative (ulps), not 0. The prototype's `D[a, b]` was bit-identical; mine needs only rows from the MAP bins.
4. **Unreachable pairs** now log one warning with their count. Before, the per-point branch logged one line per time point, with the index the B4 commit preserved.
5. **Deleted `test_precomputed_distance_dict_branch_matches_generator`.** The networkx <3.5 dict branch it covered is gone, because there is no all-pairs `nx.shortest_path` any more.
6. **Edited tests that were parametrized over `precomputed_distance`** (the warning now fails them, since warnings are errors). They are parametrized over `environment` / `track_graph` instead.

### Evidence

Commands: `uv run --no-sync python scratch/.../bench_paths.py before` on 46296317, then `... after` on bced5aa5. Logs are `paths_before.log` and `paths_after.log`. Each time is the fastest of 5 runs on a shared machine.

| case | per point | all pairs | `environment=` | `track_graph` + `edges` |
|---|---|---|---|---|
| open field, 1,764 bins, 200 pairs: time | 0.4895 s | 8.7625 s | 0.0009 s | 0.0634 s |
| open field: traced peak | 0.30 MiB | 25.11 MiB | 0.08 MiB | 5.60 MiB |
| W track, 1,369 bins, 500 pairs: time | 0.2383 s | 0.3379 s | 0.0023 s | 0.0132 s |
| W track: traced peak | 0.16 MiB | 14.79 MiB | 0.28 MiB | 4.44 MiB |

- **Distances:** the largest relative difference against both old paths is 4.67e-16 on the field and 8.84e-16 on the W track. The hard limit is 1e-9.
- **Direction signs:**
  - The field has 23 sign flips against per point and 25 against all pairs. The W track has 20 and 22.
  - For every flip, a brute-force networkx check finds at least 2 tied shortest first steps (within 1e-9). Both the old and the new sign come from one of those steps. The largest tie gap is 2.84e-14.
  - The two old paths already disagree with each other on 6 of 200 (field) and 2 of 500 (W track).
- **Memory:** no (n_bins, n_bins) array is kept. The `track_graph` path's transient is the Dijkstra batch of the distinct MAP rows, bounded by the 8 MiB workspace of `LazyGraphDistances`, with the cache off.

### Tests (tests/test_analysis_distance.py)

New tests:
- `test_matches_brute_force_networkx[environment|deferred_environment|track_graph]`, on a U-shaped arena with 76 of 144 bins on the track. The reference is networkx `single_source_dijkstra_path_length`, with bins found as the nearest node `pos`. It checks the distance (rtol 1e-12) and that the direction is one of the tied first steps; it also checks the similarity and ahead/behind.
- `test_tied_first_steps_take_the_lowest_node_id[3 paths]`: an exact tie, 1 + sqrt2 against sqrt2 + 1, on a 5 × 5 grid of 1 cm bins.
- `test_environment_runs_no_graph_search[all_pairs|deferred]`. Eleven networkx search functions are patched to raise, and scipy `dijkstra` in `graph_distances` is recorded. With the all-pairs table there is no Dijkstra call at all. With the deferred table, only the distinct MAP bins are used as sources.
- `test_track_graph_and_edges_runs_no_networkx_search`: Dijkstra sources, sorted, equal the distinct MAP bins, each exactly once.
- `test_precomputed_distance_warns_and_changes_nothing` (20 cases): exactly one `FutureWarning`, attributed to the test file, and an identical result.
- `test_graph_arguments_are_checked` (4 cases).
- `test_spyglass_2d_ahead_behind_call_with_a_stored_model[main-11d9b3de ContFrag | main-d5f85823 non-local]`.

How each was shown to fail:
- **On the old code:** the final test file on 46296317's `distance2D.py` (`tests_on_old_code.log`) gives 39 failed and 37 passed. The `track_graph` no-search test fails with `AssertionError: networkx graph search`, and the warning tests fail with `assert [] == [<class 'FutureWarning'>]`.
  - The brute-force test and the tie test pass on the old `track_graph` path. The old code was correct, only slow, and networkx happens to pick bin 11 on this tie.
- **Mutations of the new code** (`mutations_summary.log`; the source was restored after each):
  - last minimum instead of first: tie tests fail (3);
  - edge length left out of the cost: tie tests fail (3);
  - rows `D[a, n]` instead of `D[b, n]`: brute force (3), tie (3) and both no-search tests fail;
  - straight-line direction: brute force (3) and tie (3) fail;
  - environment path searching its graph: `no_graph_search[all_pairs]` fails.

Validation (`validation_final.log`): `tests/test_analysis_distance.py`, `tests/environment`, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` give 712 passed. `ruff check src/ tests/`, `ruff format --check src/ tests/` and `mypy` are clean.

### Not done

Nothing from "Done when" is left.

### Concerns

- Ahead/behind signs change at tied pairs (23 of 200, 20 of 500), as the CHANGELOG says. The heading is equally valid either way.
- The `track_graph` path converts the graph with `nx.to_scipy_sparse_array` on every call, about 4 ms at 1,764 bins. The neighbour lists are a Python loop over the distinct head bins.
- The private path uses `np.atleast_2d`, so the direction function now also accepts a single `(2,)` position.

### Unrelated problems noticed (not fixed)

- **Corner MAP for non-local detectors.** The Spyglass posterior `results.acausal_posterior.unstack("state_bins").sum("state")` puts Local and No-Spike mass on the last grid bin.
  - Their state bins have NaN position levels (MultiIndex code -1). Unstacking scatters them to index -1, observed on xarray 2026.1.0 with pandas 3.0.0.
  - On the stored main-d5f85823 and main-66047901 non-local 2-D results, `unstack(...).sel(state="Local")` is 1.0 at the last bin. Every MAP is (33, 33), an off-track corner.
  - So Spyglass's 2-D ahead/behind is NaN (no path) or measured to that corner whenever Local or No-Spike dominate. The 1-D branch uses the same posterior with `_get_MAP_estimate_2d_position_edges`; I did not check it.
- `distance2D.get_bin_ind` does not snap to interior bins. This is already out of scope.

---

## Fix round

Base ac0e8067, head c4612b47, four commits, worktree clean. I checked each finding against the code and with runs. Logs and scripts are in `scratch/analysis-distances-from-environment-table/`, under names starting `fixround_`, plus `legacy_order_check.*`, `bench_paths_fixround.py` and `paths_*fixround.log`.

### Commits

- **bbfaa139** CHANGELOG: an all-pairs table is only read; a deferred one computes MAP rows. Renames the no-search test.
- **b2f8ef73** Read a deferred distance table in workspace-sized blocks, past its dense budget. Adds `_paired_distances`, a test and same-session CHANGELOG times.
- **e40a9110** Code each pair of bins by the grid's bin count, not the graph's node count. Adds a test.
- **c4612b47** Say the NaN fix changes results, and that inf gives NaN only with a graph. CHANGELOG label, plus two Returns docstrings.

### Blocking finding: "search nothing" is false for deferred tables. Fixed (bbfaa139)

- **Confirmed.**
  - `test_environment_runs_no_graph_search[deferred]` asserts that Dijkstra runs from the distinct MAP bins.
  - Detectors fit `compute_all_pairs_distances=transition_representation == "dense"` (models/base.py:1524). The default is `"dense"` (base.py:1475).
  - The implementer's `paths_after.log` timed only `distance table ndarray`.
- **Done.** The Changed entry now says:
  - an all-pairs table (default `"dense"`) is only read;
  - a deferred table (`"structured"` or `"auto"`), like `track_graph` + `edges`, computes one scipy row per distinct MAP bin, never all pairs;
  - the `environment=` times are for an all-pairs table.
- Renamed the test to `test_environment_runs_no_networkx_or_all_pairs_search`. The bced5aa5 commit body is unchanged.

### Cannot-verify commands

1. **ruff and mypy.** Clean at the base and at the head: `All checks passed!`, `347 files already formatted`, `Success: no issues found in 93 source files`.
2. **Validation.**
   - Base: `712 passed in 9.89s` (`fixround_validation_base.log`).
   - Head: `714 passed` (`fixround_validation_final.log`; the package path is this worktree).
3. **Budget on a deferred table.**
   - At the base it raised: `GraphDistanceBudgetError: Selected graph distances requires 1,433,664 bytes, exceeding the 1,000,000-byte graph distance budget. A detector sets this budget from max_dense_transition_bytes: ...`.
   - I treated this as blocking (below).
   - At the head the same command prints `[-40.17307631 -53.52828136 -68.27636527]` (`fixround_budget_check_after.log`).
4. **v0.5.0 bin order.** Prints `False` at the base and at the head. Declined as a defect of this branch:
   - `legacy_order_check.log` shows:
     - `old track_graph == new environment=: True`: the old `track_graph` + `edges` code (46296317) gives the same distances, so this is pre-existing;
     - `C-order bins == nearest-center nodes: [False, False]`;
     - `x-fastest bins == nearest-center nodes: [True, True]`.
   - The cause is the stored x-fastest bin order. CHANGELOG.md:322 already lists it as a known limitation: `get_bin_ind` mis-pairs pre-0.5.11 open fields, and "Use those models for inspection only".
   - Fixing it needs a legacy-order mapping that `Environment.get_bin_ind` also lacks. That is larger than the brief, and the brief's ruling keeps the module's grid rule.
   - **Concern for the maintainer:** the patch now sends Spyglass to `environment=`. For a 2-D detector pickled before 0.5.11, Spyglass's 2-D ahead/behind is therefore silently wrong. Before the patch change, the call raised `ValueError` for every model.
   - Possible options: make the `environment=` path refuse x-fastest grids, or map their bins. That is your decision.

### Lowered table budget refuses the lookup (minor finding 2, shown by command 3). Fixed (b2f8ef73)

- **Change.** `_paired_distances` reads a `LazyGraphDistances` through `cross_distances`. Its output belongs to the caller and is not checked against `max_dense_bytes` (as in `Environment.get_distances_to_interior_bins`).
  - It reads one block of distinct target rows at a time, as many as the table's Dijkstra workspace holds, then picks the paired entries.
  - An all-pairs ndarray is still indexed directly.
- **Test.** `test_deferred_table_budget_does_not_limit_the_lookup`, on the U arena with `max_dense_distance_bytes=1_000` and a 3-row workspace.
  - Before the fix: `GraphDistanceBudgetError: Selected graph distances requires 5,472 bytes, exceeding the 1,000-byte ...` (`fixround_tests_before_fix.log`).
  - It checks:
    - all four functions against the same table with default budgets (bit-identical);
    - the distance against networkx (rtol 1e-12);
    - that each block holds at most 3 rows, with more than 20 blocks in all.
- **Mutations** (`fixround_mutations.log`; the source was restored and checked equal to the scratch copy). Each of these fails this test:
  - one block for all rows;
  - block index without the batch offset;
  - batch membership without its upper bound;
  - paired query back through `__getitem__`.
- **Times** (`paths_before_fixround.log`, `paths_fixround.log`). Before (the old module loaded from scratch) and after were timed in one session, fastest of 5, on the final code.

  | case | per point | all pairs | `environment=`, all-pairs table | `environment=`, deferred table | `track_graph` + `edges` |
  |---|---|---|---|---|---|
  | field, 1,764 bins, 200 points: time | 0.3716 s | 7.2221 s | 0.0004 s | 0.0237 s | 0.0258 s |
  | field: traced peak | 0.30 MiB | 25.11 MiB | 0.08 MiB | 10.27 MiB | 8.12 MiB |
  | W track, 1,369 bins, 500 points: time | 0.1661 s | 0.2761 s | 0.0007 s | 0.0058 s | 0.0055 s |
  | W track: traced peak | 0.16 MiB | 14.79 MiB | 0.28 MiB | 8.37 MiB | 6.38 MiB |

  - The deferred table's row cache was cleared before every call. Its traced peak includes filling that cache.
  - Every new path's output is bit-identical to the implementer's `paths_after.npz`.
  - The distance differences (4.67e-16 and 8.84e-16) and the sign flips (23/25 and 20/22, all ties, largest gap 2.84e-14) are unchanged.
  - The `track_graph` peak went from 5.60 to 8.12 MiB: `cross_distances` copies each block once. It is still bounded by twice the 8 MiB workspace, whatever the number of time points.
  - The CHANGELOG times now use these same-session numbers. In this session the before times were also lower than the implementer's (0.37 s against 0.49 s).

### Minor finding 3: the pair code carried into the start bin. Fixed (e40a9110), differently from the suggestion

- **Confirmed** (`fixround_minor_checks_before.log`). On the 12 × 12 grid with the graph cut to nodes 0-99, bins 13 → 130 returned `44.11247948`, the 14 → 30 distance. The true 13 → 130 distance is 127.18.
  - The old module raised `IndexError: index 130 is out of bounds` on both of its paths.
- **Fix.** One line: the code uses the grid's bin count (`prod(len(edge) + 1)` over the inner edges, the index range of `get_bin_ind`) instead of `len(track_graph)`.
  - This keeps the 1-D `np.unique`. A bin missing from the graph now raises `IndexError` in the table lookup.
  - I did not use the suggested `np.unique(column_stack, axis=0)`: it changes more lines, and the one-line change removes the dependence on the node count just as well.
- **Test.** `test_track_graph_smaller_than_the_grid_raises`.
  - Before: `Failed: DID NOT RAISE <class 'IndexError'>`.
  - The mutation that puts back `len(track_graph)` fails it.

### Minor finding 1: NaN entry label and inf claim. Fixed (c4612b47)

- **Confirmed.** Without a graph, `[inf, 0]` against `[0, 0]` gives `[inf]`. `get_ahead_behind_distance2D` gives `[-inf]` with heading 0 and `[inf]` with heading pi.
- **Done.**
  - The entry is now "**Fixed (changes results):**" and says "as they already did for NaN without a track graph".
  - The `get_2D_distance` and `get_ahead_behind_distance2D` Returns sections limit the non-finite → NaN rule to the graph branch.
  - No code changed.
- This touched two docstrings in `distance2D.py`, which I was already editing. The CHANGELOG line itself is a one-line change.

### Not done, and other notes

- Nothing blocking is left. The pre-0.5.11 bin order is declined and needs your decision (above).
- I used the system `python3` twice for plain text edits of the scratch bench script, not the package. Every package run went through `uv run --no-sync`.
