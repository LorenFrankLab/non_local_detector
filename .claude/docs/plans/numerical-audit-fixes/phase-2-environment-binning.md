# Phase 2 — Positions on a bin edge land in the right bin; dilation leaves no padding interior

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

**Inputs to read first:**

- [src/non_local_detector/environment.py:1676-1707](../../../../src/non_local_detector/environment.py) — `get_bin_ind`. Line 1679 trims the outer edges; lines 1701-1705 then compare against `edges[i][-1]`, which is now the second-to-last real edge.
- [src/non_local_detector/environment.py:2262-2282](../../../../src/non_local_detector/environment.py) — interior mask clean-up; only index `-1` is cleared per axis after `binary_dilation`.
- [repro/diffusion/binind.py](repro/diffusion/binind.py), [repro/diffusion/dilate.py](repro/diffusion/dilate.py).
- `tests/environment/test_get_bin_ind_snap.py`, `tests/environment/test_place_grid.py`.

## Goal

`get_bin_ind` follows the documented `[edge_i, edge_{i+1})` convention with the last edge closed, for every grid type. `dilate=True` treats the low and high sides of each axis the same.

## Background

N-D grids from `get_grid` carry one padding bin at each end of every axis, so after trimming, the "rightmost edge" shift at line 1703 correctly puts a value on the data's upper edge into the last data bin. 1-D Cartesian and track-graph grids have no padding, so the same shift moves a value on an *interior* edge one bin left: with edges `[0, 2, …, 10]`, 8.0 goes to bin 3 instead of 4. Positions quantised to the bin size (integer centimetres with 2 cm bins) hit this on every sample at that edge.

## Tasks

- Run both reproduction scripts and confirm the outputs quoted above and in the dilation case (10 extra interior bins at x < 0, none past the high wall, for uniform data on [0, 20]² with 2 cm bins).
- Fix `get_bin_ind` so the closed-edge rule applies to the true last edge of each axis and to nothing else. The untrimmed edges are available as `grid.edges`.
- Fix the dilation clean-up so both padding bins on each axis are non-interior afterwards. Check first whether anything relies on the leading padding staying interior for non-dilated grids (it is already non-interior there: `leading pad row interior=0` with `dilate=False`).
- Find every caller of `get_bin_ind` (occupancy binning at fit, local-state position lookup, analysis) and state in the PR which results move. Run `tests/test_golden_regression.py`; follow the golden-data rule in [overview.md](overview.md#golden-regression-data) if it fails.
- CHANGELOG entry: who is affected (1-D and track-graph environments with positions exactly on the second-to-last edge; `dilate=True` users) and by how much on the reproduction.

## Constraints

- Results for positions not exactly on an edge are bit-identical before and after. **Hard.**
- N-D grid behaviour at the data's upper edge is unchanged (`2-D x-bin of interior edge values: [1 2 3 4 5 5]` in the reproduction).
- The gap-bin snap that follows at line 1709 is not changed.

## Deliberately not in this phase

- The out-of-bounds detection that the `get_bin_ind` docstring lists as a follow-up.
- Changing the default of `dilate`.

## Validation slice

| Test | Asserts |
| --- | --- |
| 1-D edge values | Edges `[0, 2, 4, 6, 8, 10]`: values on each edge map to `[0, 1, 2, 3, 4, 4]`, matching `np.histogram` counts `[1, 1, 1, 1, 2]`. **Hard.** Fails before (`[0, 1, 2, 3, 3, 4]`). |
| Track-graph edge values | On the reproduction's track graph, 18.0 maps to bin 9. **Hard.** |
| N-D edge values unchanged | 2-D grid: the reproduction's interior-edge mapping is unchanged. **Hard.** |
| Off-edge positions unchanged | Random positions strictly inside bins, 1-D, track graph and 2-D: identical indices to the pre-fix function (captured as literal expected values from a seeded draw). **Hard.** |
| Dilation symmetric | Uniform data on [0, 20]², `dilate=True`: leading and trailing padding rows and columns are all non-interior, in 2-D and 3-D. **Hard.** |

## Fixtures

Synthetic edges and seeded uniform positions; no real data needed.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored.
- Validation slice tests pass and fail on the pre-fix code.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- The CHANGELOG entry is present.
