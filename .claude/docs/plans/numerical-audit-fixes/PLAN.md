# Numerical Audit Fixes Implementation Plan

**Status (2026-11-11):** Done except as listed. Merged: phase 1 (#224), 3 (#221), 4 (#220), 5 (#227), 6 as documentation only (#219), 7 (#223), 8 (#222), 9 items B–D (#225). Found during the work and merged: smoother ratio overflow on GPU (#226), float32 operator-test tolerance (#228). Phase 2: its two commits from the user's `fix/spatial-boundary-bins`, plus a track-graph test and CHANGELOG entries, are PR #229 (opened 2026-11-11). Not done: phase 9 item A (shelved after real data made the issue-31 collapse worse; local branch `fix/em-refit-weights-and-small-items`); phase 10 (on hold until a release is cut). Phase 9 item E measured on an A100: `kde()` is not run in TF32 (relative error 6e-8 median at 2,000 samples), so no change. Phase 5 deviation: `Uniform` blocks and uniform initial conditions stay equal per bin (width weighting broke multi-bin Local).

Fixes the mathematical and numerical defects found by the 2026-11-09 audit of `src/non_local_detector`: Viterbi precision and impossible-row handling, position binning at one edge, diffusion coupling at track junctions, the clusterless GMM intensity outside the visited range, the random-walk prior at walls and track ends, GLM knot spacing, the sorted-spike time-rescaling test, and a set of small simulator, analysis, visualization and EM items.

## Reading order

For agent invocation, **load only the slice you need**:

1. **Working a specific phase?** Open the matching phase file. Each lists the files to read, the designs it depends on, its goal and constraints, and its validation slice.
2. **Need an algorithm?** [designs.md](designs.md).
3. **Need scope, the saved-model policy, golden-data rules or risks?** [overview.md](overview.md).
4. **Need to see a defect happen?** [repro/](repro/) holds the audit's reproduction scripts, one folder per area. Run with `uv run python <script>` from the repo root.

## Files

- [overview.md](overview.md) — scope, non-goals, saved-model and golden-data policy, risks, open questions.
- [designs.md](designs.md) — the algorithms phases 1, 3, 4, 5 and 7 implement.
- Phases (each ships as a separable PR; no phase depends on another unless it says so):
  - [phase-1-viterbi.md](phase-1-viterbi.md) — re-centre the Viterbi score; contain an impossible row.
  - [phase-2-environment-binning.md](phase-2-environment-binning.md) — `get_bin_ind` edge tie in 1-D; `dilate` padding.
  - [phase-3-diffusion-laplacian.md](phase-3-diffusion-laplacian.md) — junction conductances and unequal bin widths.
  - [phase-4-gmm-unvisited.md](phase-4-gmm-unvisited.md) — zero place intensity where occupancy is unresolved.
  - [phase-5-random-walk-boundaries.md](phase-5-random-walk-boundaries.md) — random walk that keeps a uniform density uniform.
  - [phase-6-glm-knot-spacing.md](phase-6-glm-knot-spacing.md) — knot count off by one without a track graph.
  - [phase-7-model-checking.md](phase-7-model-checking.md) — discrete-time rescaling, autocorrelation lag axis, HPD by density.
  - [phase-8-simulators-analysis-figurl.md](phase-8-simulators-analysis-figurl.md) — simulator rates and spike counts, posterior sampling, speed edges, figurl sampling rate.
  - [phase-9-em-and-small-items.md](phase-9-em-and-small-items.md) — EM refit weights with coarse tracking, small EM and operator items, `kde()` precision on GPU.
  - [phase-10-saved-model-notice.md](phase-10-saved-model-notice.md) — one load-time warning for models saved before these fixes. Goes last.
- [repro/](repro/) — reproduction scripts from the audit.
