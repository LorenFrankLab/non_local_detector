# Phase 6 — GLM spline knots are spaced as requested without a track graph

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

**Inputs to read first:**

- [src/non_local_detector/likelihoods/sorted_spikes_glm.py:177-187](../../../../src/non_local_detector/likelihoods/sorted_spikes_glm.py) — `_spline_inner_knots`. Line 181 takes `get_n_bins(...)`, a count of intervals (`ceil(extent / bin_size)`, `environment.py:2106-2128`), and line 182 passes it to `np.linspace` as a count of points, giving one interval too few.
- The track-graph basis in the same file, which uses `n_intervals = ceil(along / knot_spacing)` and so rounds the other way.
- Every caller of `_spline_inner_knots`, including the clusterless mark GLM.
- [repro/parametric/d_knot_spacing.py](repro/parametric/d_knot_spacing.py).
- `tests/likelihoods/test_glm_environment_spline.py`, `test_glm_open_field_basis_pickling.py`.

## Decision recorded 2026-11-09 (supersedes everything below)

**The knot rule is not changed.** The first attempt found that the tensor-spline basis does not store its knots (it recomputes them and checks a fingerprint), so the one-line fix made every stored GLM without a track graph raise on decode, and with the penalty unchanged it lowered held-out log-likelihood in all six simulated runs (1-D: −9 to −24 nats over 300 s; 2-D: −160 to −198).

This phase is now documentation only:
- State in the `_spline_inner_knots` docstring and the user-facing `emission_knot_spacing` parameter docs that the realised spacing is `extent / (ceil(extent / spacing) − 1)`, so it is at least the request, and that the track-graph basis rounds the other way (at most the request).
- Correct the fingerprint-mismatch error at `sorted_spikes_glm.py:370-375`, which always blames a NumPy or patsy version change: it should also name a change in the package's own basis code as a cause.
- No behaviour change, no CHANGELOG "changes results" entry. A test that the error message names the right causes is enough.

## Goal

For a given `emission_knot_spacing`, the realised knot spacing is at most the request, with and without a track graph.

## Background

A pickled or saved GLM stores its knots, so existing fitted models are unaffected until refit. A project memory records that a patsy formula once read `inner_knots` by name and a rename broke it; grep formulas before renaming anything here.

## Tasks

- Run the reproduction and confirm: for a 7.07 cm request the realised spacing is 10.5 cm at a 21 cm extent, 9.33 cm at 28 cm, and 7.14 cm at 50–200 cm.
- Make the knot grid use `n_intervals + 1` points so the spacing is `extent / ceil(extent / knot_spacing)`.
- Measure the effect on a fitted model: on one simulated 1-D open-field dataset and one 2-D dataset, report the change in fitted log-rate (maximum and median absolute) and in held-out log-likelihood. Expect roughly 1% finer spacing at ordinary extents.
- CHANGELOG entry: "Fixed (changes results)", affected models (sorted-spikes GLM and clusterless mark GLM without a track graph), with the measured change.

## Constraints

- The track-graph basis is not changed. Reason: it already rounds to at most the request, and the audit verified it end to end.
- The fallback at lines 184-185 (a single midpoint knot when none fall inside the data range) stays.
- No penalty or smoothing parameter is retuned to compensate.

## Deliberately not in this phase

- Unifying the two bases' knot code.

## Validation slice

| Test | Asserts |
| --- | --- |
| Realised spacing | For extents 14, 15, 21, 28, 50, 100, 200 cm and a 7.07 cm request: spacing between consecutive knots (including the two boundary edges) ≤ 7.07 + 1e-9 and > 7.07 / 2. **Hard.** Fails before at 21 and 28 cm. |
| Same meaning with a track graph | A straight single-edge track graph and a 1-D open field of the same length produce the same number of intervals. **Hard.** |
| 2-D | Each varying dimension satisfies the spacing assertion independently. **Hard.** |
| Stored model decodes | A GLM encoding fitted before the change (its stored knots) predicts identically after. **Hard.** |
| GLM suites | `uv run pytest tests/likelihoods -k "glm"` passes; run the full suite once in the background because patsy name lookups have broken silently before. |

## Fixtures

Synthetic extents; an existing fitted-GLM fixture for the stored-model check.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored.
- Validation slice tests pass and the spacing test fails on the pre-fix code.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- The CHANGELOG entry is present.
