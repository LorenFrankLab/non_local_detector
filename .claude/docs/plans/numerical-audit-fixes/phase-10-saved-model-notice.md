# Phase 10 — One load-time warning for models saved before these fixes

[← back to PLAN.md](PLAN.md) · [overview](overview.md#rollout-strategy)

Do this phase last, after the result-changing phases (2, 3, 4, 5, 6) have merged, so the warning names what actually changed.

**Inputs to read first:**

- [src/non_local_detector/model_format/_detector.py:1345](../../../../src/non_local_detector/model_format/_detector.py) — `load_detector`; the manifest's `package_version` is written at line 802 and read back when the rebuild check is created at line 1337.
- [src/non_local_detector/model_format/_detector.py:345-430](../../../../src/non_local_detector/model_format/_detector.py) — `_RebuildCheck`: already refuses to decode when a rebuilt environment or continuous transition differs from its stored fingerprint.
- `docs/saving_models.md` and `docs/warnings.md`.
- The CHANGELOG entries the earlier phases added.

## Goal

A user who loads a `.nld` model saved before these fixes is told once that its stored encoding was fitted with the earlier numerics and that a refit is needed for corrected results. Nothing else about loading changes.

## Background

The user's decision: warn on load, require a refit, no old-behaviour path, and no per-field migration machinery. Stored encodings (place fields, GLM coefficients, diffusion kernels, GMM parameters) keep decoding as fitted, which is why a warning is needed: nothing else would tell the user. Models with a `RandomWalk` block are already stopped at first decode by the rebuild check after phase 5.

## Tasks

- Confirm with the user which release first contains the fixes ([overview.md](overview.md#open-questions), question 1).
- In `load_detector`, compare the manifest's `package_version` with that release. If it is older or unparseable, emit one warning of the category the package already uses for results-affecting notices. The message names the affected components that are in the changelog (1-D and track-graph position binning, diffusion on track graphs with junctions, clusterless GMM outside encoding coverage, GLM knot spacing without a track graph, random-walk transitions), says stored encodings decode as fitted, and points to the CHANGELOG. One constant holds the version; no per-component table, no format-version bump.
- Verify that an older model with a `RandomWalk` block reaches the existing rebuild-check error at decode and that its message, together with the new warning, tells the user what to do. Reword the hint only if it is misleading.
- Document the warning in `docs/warnings.md` and add a short "models saved before <version>" paragraph to `docs/saving_models.md`.
- Check the Spyglass side: pickled detectors do not pass through `load_detector`. State in the PR that they are unaffected, and add a line to the Spyglass coupling checklist (issue #1618 in the Spyglass repository) only if the user wants one.

## Constraints

- The warning fires once per load, and never for a model saved by the fixed release or later.
- Development version strings (the build backend writes versions such as `0.6.1.dev123+g…`) compare correctly. Use `packaging.version` if it is already a dependency; otherwise ask before adding one.
- Loading still succeeds. Inspection of an older model is unaffected.
- No change to `FORMAT_VERSION`.

## Deliberately not in this phase

- Automatic refitting or migration of stored encodings.
- A warning for pickled detectors.

## Validation slice

| Test | Asserts |
| --- | --- |
| Older model warns once | A real `.nld` file written by an earlier version (use an artifact from `tests/compat_data/` if one exists; otherwise save one and rewrite its manifest version) loads with exactly one warning of the chosen category naming the changelog. **Hard.** |
| Current model is silent | Save and load with the current version: no such warning. **Hard.** |
| Development version of the fixed release | A manifest version that is a dev build after the fix: no warning. **Hard.** |
| Unparseable version | A manifest with `package_version` `"unknown"`: warns, does not raise. **Hard.** |
| Older RandomWalk model | Loads for inspection; decoding raises the existing rebuild error. **Hard.** |
| Model-format suite | `uv run pytest tests/model_format` passes. |

## Fixtures

Per the project's rule on stored artifacts, prefer a file actually written by the older version over a synthesised one.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- One constant, one warning, no migration code.
- The "Deliberately not in this phase" list is honored.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Docs tasks are done.
