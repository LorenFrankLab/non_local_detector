# Phase 4: first points and findability

[← back to PLAN.md](PLAN.md) · contracts: [shared-contracts.md](shared-contracts.md)

## Goal

Make the record something people and Claude actually use: give it a
reference point and some history, a way to trace a flag to a merge, a timer,
and a place in the project's instructions where every Claude session will
meet it.

## Done when

- `reference.json` names the first full `main` point.
- `follow_up.py --case <name> --between <sha> <sha>` finds the merge that
  moved one case, running only that case.
- The user has agreed a list of past commits, and those points are in the
  record.
- The timer exists and is off, or on if the user said so.
- `CLAUDE.md`, the numerical-validation skill and `benchmarks/README.md`
  point at the record, and a fresh Claude session can answer "did clusterless
  KDE get slower since the reference?" using only those.

## Fixed decisions

| Decision | Reason |
| --- | --- |
| Which past commits to measure is agreed with the user first, with the cost from phase 3 in front of them. | User decision, 2026-12-15. |
| Only commits the runner can run unchanged qualify. No compatibility code for old APIs. | The method must be the same at every point. |
| The timer stays off until the user switches it on. Weekly, and only when `main` has moved since the last point. | The user found per-merge runs too costly; the cadence is theirs. |
| The follow-up search runs one case on the first-parent merges between two points. Its rows are ordinary rows for that case. | Per-PR attribution without per-PR cost. |
| The `CLAUDE.md` section is short: what the record is, the one read command, when to use it (before claiming a change made something faster, smaller or more accurate; when asked whether something regressed; before opening a performance PR; a point is recorded before a release), and that launching a run follows the GPU rules. | It is loaded into every session. |
| No scores or timings are copied into `CLAUDE.md`, the skill or the README. | They would go stale; `LATEST.md` is the source. |

## Context to read

- [design.md](design.md), "When it runs", "How Claude finds it", "Still to
  agree with the user".
- `CLAUDE.md`, "Numerical Accuracy Standards" and the autonomy boundaries:
  where a new section fits and what it must not contradict.
- `.claude/skills/numerical-validation/SKILL.md`, Steps 4–7.
- `benchmarks/README.md`, the scripts table.
- `git log --first-parent origin/main` for merge points; the CHANGELOG for
  which merges changed speed, memory or values on purpose.

## Suggested approach

- **Seed list.** Run the two simulated cases on each candidate commit first;
  it is cheap and shows which commits the runner can measure. Candidates
  worth proposing: the commit before and after each merge the CHANGELOG
  credits with a speed, memory or numeric change in the last two months, and
  the commits either side of the breaking renames. Give the user the list
  with a cost per point and let them cut it.
- **Follow-up.** Bisect over first-parent merges, using the same rules as
  phase 2 to decide which side a midpoint falls on. Stop when two adjacent
  merges differ.
- **Timer.** A tmux loop or cron entry on breeze that compares
  `git ls-remote origin main` with the last recorded `main` commit and starts
  `queue_runner.sh main` when they differ.
- **Findability.** Write the `CLAUDE.md` section, then test it: give a fresh
  subagent only the repository and the question above.
- Update the `benchmark-record-design` memory note to point at the built
  record, and note in `/cumulus/edeno/pr_realdata/STATUS.md` that its scripts
  were the starting point for `benchmarks/record/`.

## Validation

- **Hard:** on a made-up record where one known midpoint changes a number,
  the follow-up search names that merge and runs the expected number of
  midpoints.
- **Hard:** the timer check starts nothing when `main` has not moved.
- **Hard:** a fresh subagent, given only the repository, finds the record,
  reads `LATEST.md` and answers the question with the right commits.
- **Target:** every seeded point compares cleanly with its neighbours, or
  the flags match what the CHANGELOG says those merges did. A flag the
  CHANGELOG does not explain is a finding to report, not a fault in the
  record.

Evidence for the user:

- The seeded record's `LATEST.md` and the list of flags across the seeded
  points, each with the merge it traces to.

## Out of scope

- More recordings, more hosts, a second environment for newer JAX. Each is a
  new set of cases or rows, added when wanted.
- Charts or a web page.
- Running on every merge.
