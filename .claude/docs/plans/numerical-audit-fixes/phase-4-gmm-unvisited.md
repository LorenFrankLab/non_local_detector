# Phase 4 — Clusterless GMM gives zero place intensity where occupancy is unresolved

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#gmm-intensity-where-occupancy-is-unresolved)

**Inputs to read first:**

- [src/non_local_detector/likelihoods/clusterless_gmm.py:378-407](../../../../src/non_local_detector/likelihoods/clusterless_gmm.py) — `_ground_process_intensity`; its docstring accepts overflow to `inf`.
- Its uses: fit-time bin intensities at `clusterless_gmm.py:867-872`; the local expected counts and the per-spike joint terms, which form the same `gpi_logp - log_occupancy` difference (search the file for `log_occupancy`).
- [src/non_local_detector/likelihoods/diffusion.py:666-684](../../../../src/non_local_detector/likelihoods/diffusion.py) — `resolved_occupancy`, the rule being matched.
- `docs/likelihood_mark_background.md:146-151` — the documented unvisited-bin rule.
- [repro/parametric/f_gmm_unvisited_bins.py](repro/parametric/f_gmm_unvisited_bins.py), [g_kde_vs_gmm_unvisited.py](repro/parametric/g_kde_vs_gmm_unvisited.py), [h_gmm_local_unvisited.py](repro/parametric/h_gmm_local_unvisited.py).
- `tests/likelihoods/test_clusterless_gmm_overflow.py`, `test_clusterless_gmm_log_intensity.py`.

**Designs referenced:** [GMM intensity where occupancy is unresolved](designs.md#gmm-intensity-where-occupancy-is-unresolved).

## Decision recorded 2026-11-09

The floor is **1e-6 of the maximum occupancy density** (the diffusion constant). On real j16 data as a 2-D grid, two bins visited once for 0.44 s and 0.03 s fall below it and become background-only; their fitted intensities before the fix were 6,608 and 4,255 Hz against a median of 30 Hz. The user accepted that. `model_checking/_clusterless_models.py` (`GMMElectrode`) carries its own copy of the same log-ratio and gets the same rule in this phase so model checking and decoding agree.

## Goal

Decoding with the clusterless GMM at positions the encoding data did not cover gives finite likelihoods determined by the background term, as the diffusion likelihood does, instead of `-inf`.

## Tasks

- Run the three scripts and confirm: with the animal visiting 0–150 cm of a 0–200 cm track, intensity is 4.6e5 Hz at 159 cm, 5.8e20 at 169 cm and `inf` from 179 cm. The non-local `-inf` rows and the local value of about −8.5e30 per bin (`h_gmm_local_unvisited.py`) were not re-run when this plan was written: confirm them.
- Implement the resolved-occupancy rule in all three uses, per the design. Use `scientific-tdd` for the tests and `numerical-validation` for the invariants.
- Measure, on the reproduction and on one real clusterless dataset if available, the smallest occupancy log-density among bins the animal actually occupied relative to the maximum. Report it next to the chosen floor.
- Update the `_ground_process_intensity` docstring (the overflow sentence no longer describes reachable behaviour) and add the GMM to the unvisited-bin paragraph of `docs/likelihood_mark_background.md`.
- CHANGELOG entry: "Fixed (changes results)", affected cases (decoding another epoch, arms not run during encoding, EM refits that drop a region's weight).

## Constraints

- Every interior bin whose occupancy is above the floor keeps its fitted intensity to float32 rounding (relative 1e-6). **Hard.** Reason: the fix is for the tails only.
- An encoding model stored without the new threshold decodes as it was fitted. Reason: stored Spyglass artifacts must keep working; see [overview.md](overview.md#rollout-strategy).
- The statistical limitation that the joint mixture over-rewards scattered spikes is not in scope. Reason: tracked separately.
- No change to the number of components, regularisation, or EM convergence settings.

## Deliberately not in this phase

- A shared-tail occupancy model or a clamp on the log-ratio. The user chose the zero-intensity rule.
- The same question for the mark GLM and KDE: both are already bounded there (about 2.3 Hz and 1 Hz in the reproduction).

## Validation slice

| Test | Asserts |
| --- | --- |
| Unvisited bins are finite | Reproduction setup: non-local log-likelihood is finite at every interior bin and time. **Hard.** Fails before (`-inf` for x ≥ 179). |
| Unvisited bins match the background | At unresolved bins the non-local log-likelihood equals the background-only value the diffusion convention gives for the same spikes, to 1e-5 relative. **Hard.** |
| Local state outside coverage | Animal at 175 cm, no spikes: local log-likelihood per 2 ms bin is within 1e-3 of the background-only expected-count term. **Hard.** Fails before (about −8.5e30). |
| Visited bins unchanged | Intensity at bins above the floor matches the pre-change values to 1e-6 relative (expected values captured before the change from the seeded reproduction). **Hard.** |
| Agreement with KDE in the bulk | At 39 and 119 cm the GMM intensity stays within 5% of the KDE value (15.06 vs 14.69; 15.59 vs 15.52 now). **Target.** |
| Old encoding dict | An encoding model without the stored threshold decodes and gives the pre-change values. **Hard.** |
| Existing GMM suites | `uv run pytest tests/likelihoods -k "gmm"` passes. |

## Fixtures

The reproduction's simulated 1-D data (one electrode, 4-D marks, 600 s at 500 Hz, fixed seed), shortened if it keeps the test under a few seconds while still showing the pre-fix failure.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- All three uses of the log-ratio apply the same rule.
- The "Deliberately not in this phase" list is honored.
- Validation slice tests pass and the unvisited-bin tests fail on the pre-fix code.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Docs and CHANGELOG tasks are done.
