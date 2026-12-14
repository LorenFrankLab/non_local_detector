# Diagnosis: what `estimate_parameters` does to the initial conditions, and the options for fixing it

This task changes no source code and makes no commits. Its product is a note the maintainer can decide from. Work in your worktree on the branch already checked out (`test/reference-values`, which has value tests for the Local kernel and non-local penalty); write scripts only in your scratch folder.

## Inputs

- GitHub issue 232: `gh issue view 232`. It reports that after `estimate_parameters`, `predict` on a window that does not start where the fitted recording started returns state probabilities that are all zero, and gives a cause: with `estimate_initial_conditions=True` (the default) the EM loop replaces the initial conditions with the smoothed posterior at the first time bin, which is concentrated on a few state bins.
- Review finding `models-detectors.B1`: section in `.claude/docs/reviews/2026-11-19-module-review/models-detectors.md` of the main checkout; script `repro/models-detectors/models-detectors.B1.py`. It reports that on current main, after EM, P(Local) at the first bin of a window starting 60 cm away is 0 or 7.5e-18 where it is 0.996 after `fit` alone, staying below 0.5 for 17 to 18 bins; that the first-bin Local evidence rises 35.00 times, which equals the number of bins; and that a one-bin Local control shows no such effect. It reads this as the EM-updated initial conditions breaking the multi-bin Local kernel's compensation for its number of bins (`models/base.py`, about line 984).

## What to establish

1. Reproduce both reports on the current code at small size: one-bin Local and multi-bin Local (`local_position_std` set), `fit` against `estimate_parameters`, `predict` on the fitted recording and on a window that starts elsewhere. Give numbers: P(Local) over the first bins, how many bins are affected, whether anything is all-zero.
2. The mechanism, with evidence from intermediate values, not only outputs. Are the issue and the finding one defect or two? Where exactly does the factor equal to the number of bins come from? What does the smoothed first-bin posterior look like against the configured initial conditions?
3. Who is affected: decoding the same recording that was fitted (the common path), decoding a different window, one-bin against multi-bin Local, each detector class that uses these initial conditions.
4. The options for a fix. At least these three, plus any better one you find:
   - EM estimates only the discrete-state initial probabilities and leaves the within-state continuous initial distribution as configured.
   - EM-estimated initial conditions apply only when decoding starts where the fitted recording started; otherwise the configured ones are used.
   - Keep estimating both, and make the multi-bin Local compensation hold for an estimated initial distribution.

   For each: what it changes for the common path; whether EM's marginal likelihood stays monotone; what a detector pickled or saved after EM by current code would do (stored Spyglass artifacts must keep decoding); how large the code change is; and what it does to the numbers in step 1. Where an option can be tried by patching objects from a script, without editing source, try it and report the measured result.
5. Your recommendation, and what you could not settle.

## Rules

- `.claude/docs/plans/module-review-fixes/constraints.md` applies: `uv run --no-sync` only, one Python process at a time, small sizes, nothing outside your scratch folder and handoff note.
- No source edits, even temporary ones: if you need different behaviour, patch it from your script.
- Return status `NEEDS_DECISION`, with the options and your recommendation in `decision_needed` (about 250 words). The full analysis goes in your handoff note.
