# KDE fits place a spike's weight where its exposure is, at a mask edge

Branch `fix/kde-mask-edge-spike-placement`, from `main`.

Finding `clusterless-kde-diffusion.B1`: section in `.claude/docs/reviews/2026-11-19-module-review/clusterless-kde-diffusion.md` of the main checkout (read all of it; it has the mechanism and a table of numbers); script `repro/clusterless-kde-diffusion/clusterless-kde-diffusion.B1.py`.

## Goal

The clusterless KDE intensity is a spike density divided by an occupancy density. Occupancy is built from the tracking samples with positive weight, each at its own position. Each encoding spike is placed at its interpolated position between its two bracketing samples, with the interpolated weight. Where the weight steps from 1 to 0 between two consecutive samples, a spike part-way across keeps a partial weight at a position up to one tracking step past the last weighted sample, while that interval's exposure sits on the weighted sample. Past the edge the spike density is then centred farther out than the occupancy, and the ratio grows like `exp(step * distance / position_std**2)`.

The review measured, with `weights = position < 100` and 30 Hz tracking, fitted intensity over true rate of 2.59 at 111 cm, 86.8 at 131 cm and 6,952 at 151 cm, identical through `ClusterlessDecoder.fit(is_training=...)`.

Wanted: at a weight transition, spikes and occupancy follow one placement rule, so the intensity past a mask edge does not grow with distance.

## The rule to implement (maintainer's decision)

Put each spike's weight share on its weighted bracketing sample at a weight transition. This is what the clusterless diffusion fit already does (the review cites `clusterless_diffusion.py:495-507`). Not an unresolved-occupancy floor: the KDE's treatment of bins nobody visited is not to change.

## Scope

- The clusterless KDE fit, including the marked intensity, which the review says uses the same positions, weights and occupancy.
- The sorted-spikes KDE fit. The review says it builds occupancy and spike positions the same way (`sorted_spikes_kde.py:418`, `:452`) but did not check it. Check first, with a sorted-spikes version of the reproduction. If it has the defect, fix it the same way. One implementation of the rule, shared by both fits, not two copies.

## Done when

- Reproduction, before and after, same inputs: the table of fitted intensity over true rate at the review's bins. Hard: after the change no bin past the edge exceeds 1.1 times the value at the last bin inside the mask. Target: the package matches a float64 NumPy evaluation of the new rule to 1e-4 relative over all bins (the old code matched its own formula to 5.9e-5).
- Hard: a fit whose weights have no transition (weights omitted, or all equal) is bit-identical to before, for both fits. The rule applies only where bracketing samples have different weights.
- Inside the mask, more than three `position_std` from the edge: report the largest relative change (target at most 1e-5). At the edge itself a change is expected; report it.
- A time-based mask such as a speed threshold: report the largest relative change in fitted intensity on a small simulated run. The review computed, and did not run, that this case is nearly unaffected.
- A test compares the fitted intensity past a mask edge, at video-rate tracking, with a float64 NumPy reference of the rule. It failed before.
- The clusterless and sorted KDE test files, `tests/likelihoods/test_clusterless_weights.py`, `tests/models/test_canonical_event_ownership.py` and `tests/models/test_encoding_exposure_mask.py` pass; `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass untouched. If either protected test moves, stop and report.

## Constraints specific to this task

- `likelihoods/` is on the `numerical-validation` list in `CLAUDE.md`; this changes fitted values, so use that skill and state which invariants you checked.
- Fitted encoding models are stored arrays, so a detector pickled or saved before this change decodes from what it stored. Confirm that nothing on the decode path recomputes spike placement, and say how you checked.
- No option that restores the old placement.
- Real recordings are not available on this machine. Say plainly that the evidence is simulated; a before-and-after on real data is the maintainer's to run.
- CHANGELOG entry: "**Fixed (changes results):**" with the measured before and after and who is affected (a mask whose edge is crossed while the animal moves and that leaves untrained bins beyond it, with tracking steps that are a sizeable fraction of `position_std`).

## Out of scope

- Issue 231 (the place-field KDE smearing reward-well rates into the arm) is a different defect.
- The GMM, GLM, MRF and diffusion fits; a shared exposure component for all encoding fits; the per-electrode compile in the Local path.
