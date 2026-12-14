# Phase 3 — Diffusion couples track arms correctly at junctions and respects bin widths

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#junction-conductances-and-bin-volumes)

**Inputs to read first:**

- [src/non_local_detector/likelihoods/diffusion.py:77-124](../../../../src/non_local_detector/likelihoods/diffusion.py) — `build_laplacian`; weight `1/distance²` at line 117.
- [src/non_local_detector/likelihoods/diffusion.py:1075-1125](../../../../src/non_local_detector/likelihoods/diffusion.py) — `_linearized_graph` and `_neighbor_centers`, which produce the pairwise links at junctions and `bin_sizes`.
- The module docstring of `diffusion.py`, which claims the kernel width is independent of bin size. That claim must be true after this phase.
- Every consumer of the Laplacian and of `bin_sizes` (mass-to-density conversion around `diffusion.py:660-664`, `sorted_spikes_diffusion.py`, `clusterless_diffusion.py`).
- [repro/diffusion/junction.py](repro/diffusion/junction.py), [junction2.py](repro/diffusion/junction2.py) (bin-size convergence), [junction_rate.py](repro/diffusion/junction_rate.py) (effect on fitted rates), [unequal.py](repro/diffusion/unequal.py).
- `tests/likelihoods/test_diffusion.py` — existing junction tests check only connectivity and mass conservation.

**Designs referenced:** [Junction conductances and bin volumes](designs.md#junction-conductances-and-bin-volumes).

## Decision recorded 2026-11-09 (supersedes the stored-model constraint below)

The first implementation attempt stopped because clusterless diffusion predict rebuilds the eigenbasis from the environment at decode time (`clusterless_diffusion.py:1430-1432`, via `get_device_basis` → `cached_eigenbasis`), combining it with fit-time occupancy and intensity. With only the junction change monkeypatched in, an old clusterless `.nld` model's posterior moved by up to 1.2e-2; pickles (which carry the cached basis) and sorted diffusion did not move.

The user chose: **new clusterless diffusion encodings record a marker naming the operator they were fitted with; an encoding without the marker raises a "refit" error at decode, whether it came from a pickle or a `.nld` file.** One check, no hybrid of old statistics with a new operator, no old construction kept. New code must also never reuse a cached old-operator entry (`diffusion_eigenbasis`, `diffusion_graph`, `diffusion_laplacian`) restored from an old pickle. Sorted-spikes diffusion decodes from stored place fields and must keep decoding old models unchanged.

Pre-change artifacts for the comparisons (fitted on main `11d9b3de`) are in the session scratchpad under `prechange/`; refit them if that directory is gone.

## Goal

The diffusion operator is the finite-volume heat equation on the track graph: correct at vertices of any degree and for bins of unequal width, and unchanged on uniform paths and uniform N-D grids.

## Tasks

- Run the reproduction scripts and confirm the leak ratios against the exact metric-graph kernel (degree 3: 1.09–1.24; degree 4: 1.14–1.39; degree 2: 0.98–1.01, at 2 cm bins and σ = √12.5). `unequal.py` was not re-run when this plan was written: confirm its numbers (mass in the small-bin region 0.514 against 0.389 exact) before relying on them.
- Independently check the design's conductance derivation before coding it: `junction2.py` already evaluates a `2/(d·h²)` weight and reports ratios of 1.010, 0.993, 1.001, 1.000 as bins shrink.
- Replace the pairwise `1/distance²` construction with the conductance-and-volume form in the design. The old `_neighbor_centers` contraction is removed in this phase if nothing else uses it.
- Capture the current kernel for a uniform 1-D path and a uniform 2-D grid before the change and assert equality after, per the project's `safe-refactoring` practice for the unchanged cases.
- Run `numerical-validation`: mass conservation, non-negative densities after clipping, finite log-likelihoods. Run `tests/test_golden_regression.py` and follow the golden-data rule in [overview.md](overview.md#golden-regression-data).
- Correct the module docstring and `docs/` text that describe the Laplacian weights. CHANGELOG entry with the T-junction rate numbers from `junction_rate.py` (own-arm junction bin 9.31 → about 10.15 Hz; other arms 6.34 → about 5.92 Hz).

## Constraints

- Uniform path and uniform N-D grid kernels match the pre-change kernels to 1e-12 relative in float64. **Hard.** Reason: those cases were verified correct; this phase must not move them.
- The eigendecomposition stays symmetric. Reason: `eigsh` and the rank-truncation logic assume it.
- `FIELD_RESOLUTION` and the rank tolerance are not changed. Reason: convergence criteria need permission.
- The x86-versus-arm two-column tile difference (issue #190) is not addressed here.
- A diffusion encoding model fitted before this change still decodes without error and to the same values. **Hard.** Reason: Spyglass stores pickled detectors ([overview.md](overview.md#spyglass-stored-artifacts-must-keep-decoding)). Establish first whether predict uses only stored arrays or rebuilds the Laplacian or kernel from the environment at decode time (the device cache in `tests/likelihoods/test_diffusion_device_cache.py` is the place to look). If it rebuilds, an old encoding would be combined with the new operator: stop and report before changing anything.

## Deliberately not in this phase

- The `dilate` padding fix (phase 2), although it changes which bins the kernel reflects off.
- Changing how occupancy is thresholded in unvisited bins.

## Validation slice

| Test | Asserts |
| --- | --- |
| Junction leak vs exact kernel | Star graph with d = 3 and d = 4 arms, 2 cm bins, σ = √12.5, sources 1 cm and 7 cm from the vertex: mass on the other arms within 3% of `2(d-1)/d · Φc(a/σ)`. **Hard** at 3%; **target** 1.5%. Fails before (up to 1.39). |
| Bin-size convergence | d = 3, source at 7 cm: ratio to exact within 2% at h = 2, 1, 0.5, 0.25. **Hard.** Fails before (1.236 at h = 2). |
| Degree-2 control | Ratio within 2% of exact, as now. **Hard.** |
| Uniform cases unchanged | Path and 2-D grid kernels equal the captured pre-change kernels to 1e-12. **Hard.** |
| Mass conservation | Column sums of the kernel equal 1 to 1e-10 in float64 on a W-track with unequal arm bin widths. **Hard.** |
| Long-time limit is uniform density | Two adjoining regions with 2.0 and 1.05 cm bins: density ratio between regions within 1% of 1.0 after a long diffusion time. **Hard.** Fails before (1.9×). |
| Zero-length substrate edges | A track graph with `edge_spacing=0` builds a finite, connected operator. **Hard.** |
| Old fitted diffusion model decodes | A sorted-spikes and a clusterless diffusion detector pickled before the change decode after it to their pre-change posteriors within `rtol=1e-6, atol=2e-6`; `tests/models/test_stored_artifact_compatibility.py` passes unedited. **Hard.** |
| Existing diffusion suites | `uv run pytest tests/likelihoods/test_diffusion.py tests/likelihoods/test_clusterless_diffusion.py` pass; any assertion that pinned the old junction weights is rewritten against the exact kernel, not deleted. |

## Fixtures

Star and W-track graphs built in the test module; the exact metric-graph kernel is a closed form in `junction.py`. One real track graph from the existing test fixtures for the end-to-end check.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored.
- Validation slice tests pass and the junction tests fail on the pre-fix code.
- The old contraction code is removed, not left beside the new one.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Docs and CHANGELOG tasks are done.
