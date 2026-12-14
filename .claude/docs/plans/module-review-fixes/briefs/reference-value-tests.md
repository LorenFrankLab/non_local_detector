# Reference-value tests for seven numerical behaviours the suite does not pin

Branch `test/reference-values`, from `main`. Tests only: this branch changes nothing under `src/`.

Review reports are in `.claude/docs/reviews/2026-11-19-module-review/` of the main checkout. Each finding below has a section in the named report that says exactly why the current tests cannot fail, and most have a script under `repro/<unit>/` whose body is close to the test wanted.

## Goal

A review found seven places where a wrong implementation would pass the whole suite. The code is right today in each (the review checked against independent references). Add one focused test per place that compares the package with an independent reference, and show that each test fails when the code is made wrong.

| # | Finding (report) | Behaviour to pin | Reference | Wrong change that must make it fail |
|---|---|---|---|---|
| 1 | `transitions.E2` (transitions.md) | Which steps `RandomWalk` with a direction allows (inward against outward) | A literal expected mask on a small 1-D track with a known centre, not `transition > 0` of the result | Swap `greater_equal` and `less_equal` |
| 2 | `models-detectors.E2` (models-detectors.md) | Width of the local position kernel and the size of the non-local penalty | `log_kernel[0, j] - log_kernel[0, peak] == -0.5 * (c[j] - c[peak])**2 / sigma**2`; `penalty[0, j] == -A * exp(-0.5 * d**2 / sigma**2)` | Drop the 0.5 in the kernel exponent; use -0.25 in the penalty |
| 3 | `likelihoods-sorted.E2` (likelihoods-sorted.md) | The MRF REML score at a few `log(lambda)` and the selected `lambda` | Float64 NumPy (`float64_reml` in the script). Observed agreement: 1.0e-4 in the score, 4e-4 in `log(lambda)`; the search's `xatol` is 1e-3 | Drop the rank term |
| 4 | `clusterless-gmm-glm.E3` (clusterless-gmm-glm.md) | The full-covariance GMM M-step, which is the default | Float64 reference; add `"full"` to the two parametrized reference tests and add a weighted, soft-responsibility comparison. Observed: 3.8e-7 relative | A diagonal-only estimator |
| 5 | `clusterless-gmm-glm.E4` (clusterless-gmm-glm.md) | `MarkMixture.responsibilities` where components overlap | SciPy. Observed: 2.9e-15 | Drop the weights or the log-determinant |
| 6 | `model-checking.E3` (model-checking.md) | IRCM rescaled intervals from a fitted KDE and from a diffusion ground intensity | Exact comparison as in the script. Observed: 1e-6 (KDE), 2e-8 (diffusion) | Multiply the intensity by 1.05 |
| 7 | `analysis-viz-sim-misc.E3` (analysis-viz-sim-misc.md) | The figurl sparse encodings, 2-D and 1-D | `np.nonzero` on the same array, as in `repro/analysis-viz-sim-misc/analysis-viz-sim-misc.E3.py`. Needs no sortingview | Swap x and y in the 2-D encoding |

## Done when

- Seven tests (or small groups of tests), one commit each, in the test file where that behaviour's other tests live.
- For each: the report records the run that passed on the unchanged code and the run that failed under the wrong change, with the failure message. After the last one, `git status` and `git diff main -- src/` show nothing under `src/`.
- Each tolerance is set from the observed agreement with stated headroom (about ten times the observed difference is a reasonable start), with a comment giving the observed number. It must be tight enough that the wrong change fails. A tolerance loose enough to pass a wrong answer is the defect being fixed.
- Each test runs in a few seconds. If one cannot (the IRCM case is the likely one), mark it `slow` and say how long it takes.
- The test files you touched pass as a whole.

## Constraints specific to this task

- If a reference test fails on the unchanged code, you have found a defect. Do not adjust the reference or the tolerance to make it pass. Leave that test out of your commits and report the numbers.
- The wrong changes are made in your worktree's source temporarily, one at a time, and reverted before you go on. Never commit one.
- Use the existing fixtures and helpers where they fit; do not copy a simulator into a test.
- Keep sizes small. The 2-D figurl script has a case at exactly 100,000 frames to cross a chunk boundary; keep it only if it stays well under the memory limit and a few seconds, otherwise reach the boundary another way (for example a smaller chunk size, if the function takes one) or mark it `slow`.

## Out of scope

- Tests for interior inference in `environment.py` (another task), the simulator's event layout (waits for the simulator fix), new stored `.nld` files (a policy decision), and replacing the 1-D distance tests that use attributes no environment has.
