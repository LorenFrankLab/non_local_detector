# Comparison: which spike-placement rule the KDE fits should use at a weight transition

This task changes no source code and makes no commits. Its product is a note the maintainer can decide from. Write scripts only in your scratch folder.

## Background

The KDE encoding fits (clusterless and sorted-spikes) estimate intensity as a spike density divided by an occupancy density. They used to place every encoding spike at its interpolated position with its interpolated weight. Past a training-mask edge crossed between two tracking samples, the spike density was then centred farther out than the occupancy, and the fitted intensity grew without bound: 6,952 times the true rate at 51 cm past the edge.

Branch `fix/kde-mask-edge-spike-placement` (commit `ce72ac37`, checked out in the worktree `mrf-hpd`) fixes this with the helper `place_encoding_spikes` in `likelihoods/common/position.py`. Read its diff and docstring first. Its rule, called GENERAL below: wherever the two bracketing samples have different weights, the spike's weight shares `(1 - f) * w_left` and `f * w_right` go to the two samples' positions, so a spike between two weighted samples of different weight becomes two entries.

## Measured so far

The numbers below are in `scratch/kde-placement-rule-comparison/notes.md`, with the scripts beside it. Reuse them.

**Hard 0/1 mask, 30 Hz tracking.** Fitted intensity over the true rate:

| Bin | OLD | GENERAL |
|---|---|---|
| 111 cm | 2.59 | 0.738 |
| 151 cm | 6,952 | 0.569 |

- Under GENERAL the intensity falls toward about half the true rate far past the edge.
- The reviewer's explanation: the outermost weighted sample holds the exposure of both neighbouring intervals, but its spikes come only from the transition interval.
- The largest error inside the mask, against the true rate, rose from 2.2% to 3.9%.

**Small positive weight past the edge, instead of 0.** Peak past the edge, relative to the last bin inside:

| Floor weight | OLD and ZERO_ONLY | GENERAL |
|---|---|---|
| 1e-3 | 1.5 | ≤1.06 |
| 1e-6 | 3.1 | ≤1.06 |
| 1e-12 | 11.8 | ≤1.06 |

ZERO_ONLY treats an interval as a transition only where exactly one bracketing weight is zero.

**EM encoding refit, where the weights are the Local posterior and never exactly zero.** GENERAL against OLD:
- encoding entries roughly double;
- predict takes 15 to 20% longer;
- predict uses about 575 MiB more memory at small size;
- every refit recompiles;
- posteriors move by at most 2.7e-3.

ZERO_ONLY equals OLD there.

## What to establish

1. **The exposure convention.** Read how both KDE fits build occupancy: how much exposure each tracking sample carries, and over which interval (left-rectangle, centred or trapezoid). From that, derive the spike placement consistent with it at a weight transition. Is GENERAL's `(1 - f) * w_left` consistent? Explain the far-tail value near 0.5 and the 3.9% error inside the mask in terms of the convention, and confirm each explanation with a number.

2. **Candidate rules.** Measure all of these:
   - OLD and GENERAL, as reference points.
   - BARYCENTRIC: one entry per spike, at the weighted mean of the two bracketing sample positions, with weights `(1 - f) * w_left` and `f * w_right`, and the interpolated weight. At a hard 0/1 edge this gives exactly GENERAL's entry; at equal weights it gives exactly OLD's. Check both by running.
   - EXPOSURE-MATCHED: the rule step 1 derives, if it differs from the others. It may keep one entry per spike as well.
   - ZERO_ONLY, for reference.

3. **Measurements for each rule.**
   - **Hard 0/1 edge, at 30 Hz and 29.7 Hz tracking.** The ratio at the review's bins past the edge. The largest error against the true rate inside the mask, and that error within one `position_std` of the edge.
   - **Floor weights 1e-3, 1e-6 and 1e-12.** The peak past the edge over the last bin inside.
   - **EM refit.** Entries per spike, predict time and memory, recompiles, and the posterior difference against OLD.
   - **Speed-threshold mask.** The largest change against OLD.
   - **Hard edge in 2-D (a small open field) and on a track graph.** Check that each rule behaves there as in 1-D; the reviewer noted that nothing tested this.

4. **Recommendation.** One rule, with the numbers that decide it, and what it would take to change the branch to it: which lines, and whether the existing tests on the branch still hold.

## How to run the rules without editing source

- **GENERAL:** the `mrf-hpd` worktree as it is.
- **OLD:** the worktree `mrf-detector`. Its likelihood code is identical to main's; do not change anything there.
- **Other rules:** patch `place_encoding_spikes` from inside your script, in the module that defines it and in every module that imported it by name. Confirm the patch took effect with the identity checks above.
- **Package check:** print `non_local_detector.__file__` before trusting any run.

## Rules

- `.claude/docs/plans/module-review-fixes/constraints.md` applies: `uv run --no-sync` only; one Python process at a time; small sizes; no edits to tracked files; nothing outside your scratch folder and handoff note.
- Simulated data only, and say so.
- Return status `NEEDS_DECISION`, with the recommendation and its deciding numbers in `decision_needed` (about 250 words). The full analysis goes in your handoff note.
