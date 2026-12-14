# KDE fits place a spike once, at the weighted mean of its bracketing samples

Branch `fix/kde-mask-edge-spike-placement`, checked out in your worktree at `ce72ac37`. Continue on it. Your diff base for review is that commit; the branch's base is `main`.

## Read first

- `handoff/kde-mask-edge-spike-placement.md`: how the branch's commit `ce72ac37` places spikes at a weight transition.
- `handoff/compare-kde-placement-rules.md`: a comparison of four rules measured by patching from scripts, including the exposure convention the fits use and the exact lines to change. Its scripts and logs are in `scratch/compare-kde-placement-rules/` and `scratch/kde-placement-rule-comparison/`.

## Goal

**What the branch does now.** At a weight transition, `place_encoding_spikes` (`likelihoods/common/position.py`) splits a spike into two entries:
- one at the left sample's position, with weight `(1 - f) * w_left`;
- one at the right sample's position, with weight `f * w_right`.

That removes the unbounded intensity past a training-mask edge. With soft weights, as in an EM encoding refit, it nearly doubles the number of encoding entries, slows predict by 17 to 30%, and recompiles at every refit.

**Wanted: the maintainer's choice, the rule called BARYCENTRIC in the comparison note.**
- **Where the bracketing weights differ:** one entry per spike, at the weighted mean of the two bracketing sample positions, with weights `(1 - f) * w_left` and `f * w_right`. Its weight is `(1 - f) * w_left + f * w_right`.
- **Where the weights are equal:** the spike keeps its interpolated position, as on main.

The note gives the lines to change: `position.py:61-138`, `clusterless_kde.py:1693-1710` (drop `entry_spike` and `bounded_features[entry_spike]`; revert the docstrings at 1560-1568 and 1814-1822 to one row per spike), and `sorted_spikes_kde.py:448-456`. Check them against the code before relying on them.

## Done when

**Hard: bit-identical to the branch as it is at `ce72ac37` on every fit whose weights are only 0 or 1.** The note found exact equality for:
- 1-D at 30 Hz and 29.7 Hz tracking;
- 2-D;
- a track graph;
- a speed mask;
- a plain detector `fit`.

Reproduce these with a snapshot taken before your change. So the branch's mask-edge numbers stand: 2.59 becomes 0.738 at 111 cm, 6,952 becomes 0.569 at 151 cm, and the peak past the edge is 0.956 of the last bin inside.

**Hard: bit-identical to `main` where no bracketing weights differ.** This is already true on the branch; keep it.

**EM encoding refit, measured on the comparison note's simulation:**
- Hard: 1.00 entries per spike.
- Hard: the same number of compilations as main.
- Report: predict time and peak memory against main and against `ce72ac37`, and the largest posterior difference against main.

**Floor weights 1e-3, 1e-6 and 1e-12 past the edge:** the peak past the edge over the last bin inside stays at most 1.1. The note measured 1.064.

**Tests.**
- `tests/likelihoods/test_kde_mask_edge_placement.py` has a test whose literal expectations are the two-entry split. Change only what the new rule requires: new literal expectations from a float64 NumPy evaluation of the rule, written in the test, and explain the change in the commit.
- Add a test of the helper on 2-D position and on a track-graph environment, where `environment.decoding_position` changes the number of columns. The reviewer noted none exists.
- Show each new or changed test fails against `ce72ac37`'s rule, or under a wrong change you name.

**Docstrings the reviewer found stale. Make each true for the new rule:**
- `_is_group_spike` in `models/base.py` (about line 258);
- `interpolate_weights_at_spike_times` in `likelihoods/common/weights.py` (about line 24), which says it is shared by both KDE fits. If no production code calls it any more, delete it, and move or delete the tests that only test it.
- the module docstring of `model_checking/_clusterless_models.py` (about line 10).

**CHANGELOG.** Update the branch's existing entry. Describe the new rule; keep the measured mask-edge numbers; say what happens with soft weights, the cost under EM refits, and that the evidence is simulated.

**Validation.**
- These pass: the clusterless and sorted KDE test files, `tests/likelihoods/test_clusterless_weights.py`, `tests/models/test_canonical_event_ownership.py`, `tests/models/test_encoding_exposure_mask.py`, the model-checking tests, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`.
- If a protected test moves, stop and report.

## Constraints specific to this task

- `likelihoods/` is on the `numerical-validation` list in `CLAUDE.md`. State which invariants you checked: non-negative intensities, finite log values, weights that sum to the interpolated weight.
- Stored encoding models are arrays, so a detector fitted with `ce72ac37` and pickled keeps decoding from what it stored. No release contains `ce72ac37`, so no compatibility code is needed for its two-entry layout.
- One commit for the rule change and its tests, one for the docstrings and any deleted code, one for the CHANGELOG, unless a split reads better.

## Out of scope

- The far tail settling near 0.57 of the true rate past a hard edge. The note shows this comes from the exposure convention; the exposure-matched rule was not chosen.
- Issue 231.
- The GMM, GLM, MRF and diffusion fits.
