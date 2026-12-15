# Phase 2: compare and read

[← back to PLAN.md](PLAN.md) · contracts: [shared-contracts.md](shared-contracts.md)

## Goal

Turn rows into answers: what moved between two points by more than
run-to-run variation, and what the record says right now. The user and any
Claude session read the output of this phase; phase 3 calls it after every
run.

## Done when

- Given the row files of the record, one call returns the flags for a point
  against the previous `main` point and against the reference.
- A report and `LATEST.md` are generated from those flags as text.
- `uv run python benchmarks/record/show.py` prints `LATEST.md` from the
  fetched record branch without a checkout, and with `--case` and
  `--measurement` prints that number's history across points.
- Every rule in [shared-contracts.md](shared-contracts.md) has a test on
  hand-written rows.

## Fixed decisions

| Decision | Reason |
| --- | --- |
| The rules are pure functions of rows. No JAX, no `/cumulus`, no GPU. | They must run on the Mac, in CI and on breeze alike. |
| Comparison is refused, with the differing field named, when rows are not comparable. | Silent comparison across environments is an anti-goal. |
| When the differing field is the environment (`jax`, `x64`, `host`, `device_kind`), the report says which earlier `main` commit to record again under the new environment to bridge the gap. | The design's answer to an environment change is a rerun, not a cross-environment comparison. |
| A flag is information. Nothing exits non-zero because a flag exists. | The record does not block merges. |
| Flags carry a direction, and improvements are reported. | A fix is confirmed the same way a regression is found. |
| Only `"ok"` plain rows enter a comparison; error and contaminated rows are listed. | A failed run must not look like a change. |
| Fewer than two `"ok"` repetitions on either side: not compared, and said so. | One run has no spread. |
| Acknowledging a flag is one line appended to `acknowledged.jsonl`. | Kept light on purpose. |
| `show.py` reads `origin/benchmark-record` through git. If the branch has not been fetched, it says how to fetch it. | It must work from any branch or worktree. |

## Context to read

- [design.md](design.md), "What counts as a regression" and "The record".
- On breeze, `/cumulus/edeno/pr_realdata/scripts/compare.py` (271 lines) and
  `/cumulus/edeno/pr_realdata/RESULTS.md`, "Terms used below": the floor and
  ranges-separate rules as they were applied on 2026-12-13.
- `benchmarks/README.md` for how scripts here are documented.

## Suggested approach

- Group rows by point and by comparability key; compute each measurement's
  range; apply the rules; emit flag records
  (`case`, `measurement`, `direction`, both ranges, both commits, `against_role`).
- Build the report and `LATEST.md` from flag records and the latest rows, so
  the same data feeds both.
- In the report, order: open flags, then what could not be compared and why,
  then the step table for each flagged case (from the instrumented rows of
  both points), then acknowledged flags.
- `LATEST.md`: one table per case group with the current median of each
  headline number and its range.

## Validation

All **hard**, on hand-written rows:

- Timing ranges that separate are flagged `"worse"` or `"better"` the right
  way round; ranges that touch or overlap are not flagged.
- A device-peak change under 128 MiB is not flagged even when the ranges
  separate; a larger one is.
- On CPU rows with identical repetitions, a score change in the last digit is
  flagged.
- A movement row above its floor is flagged; at or below, not.
- A plain row with `invariants_ok == false` is flagged.
- Rows that differ in each one of `case_key`, `method_version`, `host`,
  `device_kind`, `jax`, `x64` are refused, naming that field.
- A point whose every step is inside the noise but which has drifted from the
  reference is flagged against the reference and not against the previous
  point.
- After an acknowledgement, the same change is not flagged at the next point;
  a further change is.
- A case present at one point only is listed as new or missing.
- A case with an error row, or with one `"ok"` repetition, is listed as not
  compared.
- A branch point is compared with `main` but is never used as a baseline.
- `show.py` against a temporary git repository holding a small record branch
  prints the summary and one history; with no such branch it prints the fetch
  hint and exits non-zero.

Evidence:

- The report and `LATEST.md` generated from a made-up record of three points,
  pasted into the PR description for the user to read as they would the real
  thing.
- Ruff, ruff format and strict mypy as CI runs them.

## Out of scope

- Producing rows (phase 1) and movement rows (phase 3).
- Plots or a web page. The rows are plain text; add a chart when someone asks
  for one.
- Statistical tests beyond the two rules. If phase 3 shows the rules flag a
  commit against itself, that goes to the user before anything changes here.
