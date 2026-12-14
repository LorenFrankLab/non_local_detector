# 2-D ahead/behind distances read the environment's distance table instead of searching the graph

Branch `perf/analysis-distances-from-environment-table`. It is checked out in your worktree and starts from `fix/environment-grid-dtype-and-labels` (open PR #235, stacked on #234 and #229), which is your diff base.

An earlier agent did part of this task and stopped for decisions, which the maintainer has now made (below). Its work so far:
- Commit `46296317`, which makes a NaN position give NaN (finding `analysis-viz-sim-misc.B4`). Keep it.
- Measurements and two prototypes, in `scratch/analysis-distances-from-environment-table/` (`bench_e2.py`, `bench_baseline.log`, `prototype_e2.py`, `prototype_e2.log`).
- A handoff note at `handoff/analysis-distances-from-environment-table.md`. Read it first, and add your own section at the end; do not replace it.

The review finding is `analysis-viz-sim-misc.E2`, in `.claude/docs/reviews/2026-11-19-module-review/analysis-viz-sim-misc.md` of the main checkout.

## Goal

`get_ahead_behind_distance2D` (`analysis/distance2D.py`) and its helpers find graph distances and directions with networkx: once per time point by default, or all pairs twice per call with `precomputed_distance=True`, and nothing is cached. A fitted N-D `Environment` already holds the distances between its bins (`distance_between_nodes_`).

The earlier agent measured, on 1,764 bins with 200 pairs:
- **Today:** 0.359 s per point, or 7.14 s all-pairs.
- **Prototype:** 2.8 ms. It reads the environment's table and takes the direction as the neighbour `n` of the head bin `a` that minimises `w(a, n) + D[n, b]`.
- **Results:** distances identical. 23 of 200 direction signs differ, and every one is a tie within 4.3e-14.

## Decisions (maintainer, 2026-11-19)

1. **How the functions reach the table:** a new keyword-only argument, `environment=None`, on each public function in `distance2D.py` that takes `track_graph`. In `get_map_estimate_direction_from_track_graph`, `track_graph` gets the default `None`.
   - With an environment: distances come from `environment.distance_between_nodes_`, and the direction from the neighbour argmin.
   - With only `track_graph` and `edges`, as today: keep it working without networkx searches and without an all-pairs search, by computing distance rows only for the distinct MAP bins. The earlier agent found `LazyGraphDistances.from_graph(track_graph)` in the package for this.
2. **The Spyglass call:** the migration patch in `docs/spyglass_migration/` calls `get_ahead_behind_distance2D` with a track graph and no `edges`. Keep the `ValueError` for that case. Change the patch so it passes `environment=` (or `edges=`) from what Spyglass has at that point. Read the patch to find what is available. If nothing suitable is in scope there, stop with `NEEDS_DECISION`.
3. **`precomputed_distance`:** default `None` in every function that has it. It no longer changes anything. Passing any value raises one `FutureWarning` saying it has no effect and will be removed. Document it as deprecated.
4. **Direction ties:** the first exact minimum, in the order of the head bin's neighbours (plain argmin). State the rule in the docstring.

**Ruling, not the maintainer's:** positions are binned with the module's own grid rule, as today. That keeps results identical. Switching to `Environment.get_bin_ind`, which snaps off-track positions to an interior bin, would change results and is a separate decision.

## Done when

- **Before and after,** on the earlier agent's recipe (`bench_e2.py`) and the W-track case: time with a minimum of 5 repeats, and peak memory. The machine is shared, so the times are indicative.
  - **Paths:** time three. Today's per-point and all-pairs paths form the baseline. The new `environment=` path is the target. The bare `track_graph` + `edges` path is a second target.
- **Results:**
  - Largest distance difference against today. Hard: at most 1e-9 relative.
  - Every direction disagreement shown to be a tie.
- **No graph searches.** A test enforces that a call with `environment=` runs no networkx search and no all-pairs search, for example by making `nx.shortest_path` and `nx.shortest_path_length` raise inside the call. A second test enforces that the bare `track_graph` + `edges` path runs no networkx search.
- **Value test.** Results on a small grid are compared with a brute-force networkx computation written in the test.
- **`precomputed_distance`.** The `FutureWarning` has a test, and passing it changes no result.
- **No extra arrays.** No new (n_bins, n_bins) array is kept beyond what the environment already holds.
- **Spyglass patch.** Updated, and the call it makes is exercised by a test, with the patch's own arguments rebuilt in the test.
- **Validation.** `tests/test_analysis_distance.py`, `tests/environment` and `tests/test_golden_regression.py` pass.
- **CHANGELOG.** "**Changed:**" with the measured times. Add the `environment=` argument and the `precomputed_distance` deprecation to the existing section on these functions.

## Constraints specific to this task

- No argument of a public function is removed or renamed.
- Do not change when or whether the environment computes its table at fit.
- If `LazyGraphDistances` is missing or does not do what the earlier agent described, stop with `NEEDS_DECISION`; do not write a new graph-distance implementation.

## Out of scope

- The directional `RandomWalk` centre.
- The Local kernel's distance array.
- The 1-D distance functions.
- `distance2D.get_bin_ind` not snapping to interior bins.
