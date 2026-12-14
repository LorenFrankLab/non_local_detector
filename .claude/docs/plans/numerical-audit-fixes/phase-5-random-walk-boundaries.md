# Phase 5 — The random-walk prior keeps a uniform density uniform at walls, track ends and junctions

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#random-walk-that-preserves-uniform-density)

**Inputs to read first:**

- [src/non_local_detector/continuous_state_transitions.py:484](../../../../src/non_local_detector/continuous_state_transitions.py) — `RandomWalk`; the dense build ends at lines 617-625 with masking then `_normalize_row_probability` (lines 151-170).
- [src/non_local_detector/continuous_state_transitions.py:200-256](../../../../src/non_local_detector/continuous_state_transitions.py) — `_random_walk_on_track_graph`: Gaussian of graph distance at bin centres, no bin width.
- [src/non_local_detector/transition_operators.py:304](../../../../src/non_local_detector/transition_operators.py) — `GaussianGridBlock` and every method on it (forward, backward, pair products); also how fused and restricted blocks wrap it.
- `Uniform` at `continuous_state_transitions.py:717` and `UniformInitialConditions` in `initial_conditions.py`.
- [repro/transitions/check_boundary_stationary.py](repro/transitions/check_boundary_stationary.py), [check_boundary_filter.py](repro/transitions/check_boundary_filter.py), [check_trackgraph_stationary.py](repro/transitions/check_trackgraph_stationary.py), [symmetric_scaling_vs_reflection.py](repro/transitions/symmetric_scaling_vs_reflection.py).
- `tests/transitions/` and `tests/core/test_transition_operator_protocol.py`.

**Designs referenced:** [Random walk that preserves uniform density](designs.md#random-walk-that-preserves-uniform-density).

## Goal

With a flat likelihood, a uniform-density distribution stays uniform under `RandomWalk` in every geometry. This is the new and only behaviour; the user chose it knowing posteriors near reward wells and junctions change.

## Tasks

- Run the reproduction scripts and confirm: stationary mass 0.675× uniform at a 1-D edge bin, 0.70× at a 2-D corner, and on the Y track 0.66× at arm ends and 1.34× at junction bins (the Y-track numbers were not re-run when this plan was written).
- Implement the scaled transition for the dense build (grid and track graph) and for `GaussianGridBlock`, per the design. The old row-normalised construction is replaced, not kept beside the new one.
- Weight the `Uniform` block and uniform initial conditions by bin width on track graphs so they mean uniform density. With equal bins nothing changes.
- Before/after comparison, reported in the PR:
  - Simulated: the steady-state filter case in `check_boundary_filter.py` (edge-bin posterior 0.472 now; an image-reflecting walk gives 0.549).
  - Real: one epoch with reward wells at track ends (see the project memory on real datasets). Report the change in posterior mass within 10 cm of each well for the non-local states, the fraction of time bins whose most probable state changes, and whether detected non-local events differ. Smoke-test on a short slice first.
- Run `numerical-validation` (stochastic rows, finite values) and `tests/test_golden_regression.py`. The golden data is expected to move. Report the differences per [overview.md](overview.md#golden-regression-data) and ask before regenerating.
- Update the `RandomWalk` and `GaussianGridBlock` docstrings to state the property and how it is achieved, and `docs/getting-started/core-concepts.md` where it describes the random walk. CHANGELOG entry: "Changed (changes results)", with the simulated and real-data numbers, and a note that `.nld` models saved earlier with a `RandomWalk` block must be refit (see [overview.md](overview.md#rollout-strategy)).

## Constraints

- Rows sum to one and `Σ_i w_i T_ij = w_j`, each to 1e-10 in float64 for the dense build. **Hard.**
- Dense and structured operators agree: forward, backward and pair products to 1e-6 relative in float32. **Hard.** Reason: `auto` picks the structured path on long recordings, so a mismatch would make results depend on recording length.
- Rows for bins more than 4 movement standard deviations from any boundary equal the current rows to 1e-10. **Hard.** Reason: only the boundary treatment changes.
- `RandomWalkDirection1/2` and `EmpiricalMovement` are unchanged. Reason: not symmetric kernels; a test already asserts `EmpiricalMovement`'s zero rows.
- No option restoring truncate-and-renormalise.
- Pickled detectors still unpickle and decode with the transitions they hold, dense or structured, to the tolerances in [overview.md](overview.md#spyglass-stored-artifacts-must-keep-decoding). **Hard.** Reason: Spyglass stores these; the user's condition is that no old decode starts failing. A pickled `GaussianGridBlock` in today's field layout must restore and apply today's matrix.
- No constructor argument of `RandomWalk` is added, removed or renamed. Reason: Spyglass rebuilds transitions from stored rows with `Cls(**row)`.
- The scaling iteration has a convergence tolerance and an iteration cap. Choose them from measurement, state them in the PR, and raise rather than return an unconverged matrix.

## Deliberately not in this phase

- The diffusion Laplacian (phase 3), although the idea is related.
- KDE boundary handling in the likelihoods.
- A load-time message for older saved models (phase 10). The existing rebuild check already refuses to decode them.

## Validation slice

| Test | Asserts |
| --- | --- |
| Uniform is stationary, 1-D | 0–100 cm, 2 cm bins, default variance: after 50 steps from uniform, every bin within 1e-8 of uniform. **Hard.** Fails before (edge 0.69). |
| Uniform is stationary, 2-D with a hole | Open field with an interior obstacle: same assertion at corners, wall midpoints and bins bordering the hole. **Hard.** |
| Uniform density is stationary, track graph | Y track with arms of unequal bin width: stationary mass ∝ bin width within 1e-8, at arm ends and junction bins. **Hard.** Fails before (0.66 and 1.34). |
| Bulk rows unchanged | Rows far from boundaries equal captured pre-change rows to 1e-10. **Hard.** |
| Close to image reflection in 1-D | Largest entry difference from the exact reflected kernel ≤ 0.01 on the 50-bin track. **Target** (measured 0.0087). |
| Dense vs structured | Forward, backward and pair products agree to 1e-6 relative on 1-D and masked 2-D grids. **Hard.** |
| Old pickled structured block decodes | A `GaussianGridBlock` restored from a state dict in the pre-change field layout (captured before the change) gives forward, backward and pair products equal to the pre-change outputs to 1e-6 relative, and a structured detector pickled before the change decodes to its pre-change posterior within `rtol=1e-6, atol=2e-6`. **Hard.** |
| Stored-artifact suite | `uv run pytest tests/models/test_stored_artifact_compatibility.py` passes with no expectation edited. **Hard.** |
| Disconnected interior | Two separate interior regions: each region's rows sum to one and no mass crosses. **Hard.** |
| Steady-state filter at a wall | Likelihood sd 4 cm centred on the wall: edge-bin posterior moves from 0.472 toward 0.549; assert within 0.02 of the reflecting value. **Target.** |
| Transition and operator suites | `uv run pytest tests/transitions tests/core/test_transition_operator_protocol.py` pass; assertions that pinned row-normalised values are rewritten against the stated property. |

## Fixtures

Synthetic environments built in the tests: 1-D interval, 2-D field with an obstacle, Y track. The real-data comparison is a reported measurement, not a test.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- The dense and structured constructions are the same matrix.
- The old construction is removed.
- The "Deliberately not in this phase" list is honored.
- Validation slice tests pass and the stationarity tests fail on the pre-fix code.
- Golden data was not regenerated without the user's approval.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Docs and CHANGELOG tasks are done.
