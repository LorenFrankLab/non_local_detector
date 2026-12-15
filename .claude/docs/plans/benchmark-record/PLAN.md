# Benchmark record: implementation plan

**Goal:** one consistent record of speed, memory, accuracy and per-step time
for each likelihood algorithm on real recordings, measured the same way at
chosen commits, so a regression introduced by a fix is seen and traced.

**Spec:** [design.md](design.md) (approved 2026-12-15). Read it first. This
plan argues from it and does not repeat its reasons.

**Shape:** a thin layer on scripts that already exist. One process measures
one case at one commit and writes one row. A queue runner on breeze runs the
case list for a commit. A compare step applies the floor and ranges-separate
rules and writes a report. Rows live on their own branch of this repository.

**Stack:** Python 3.10+, the package's existing dependencies plus `psutil`
(already in the test group), bash and tmux on breeze, git.

## Phases

| Phase | Deliverable | Where it lands | Needs |
| --- | --- | --- | --- |
| [1: case runner](phase-1-case-runner.md) | One process → one row, plain or instrumented; the case list; the shared step profiler | PR to `main` | — |
| [2: compare and read](phase-2-compare-and-read.md) | The regression rules, the report, `LATEST.md`, the read command | PR to `main` | the row contract only |
| [3: breeze runner](phase-3-breeze-runner.md) | Queue runner, environment, record branch, one timed full run | PR to `main` plus `/cumulus` | 1 and 2 |
| [4: first points and findability](phase-4-first-points-and-findability.md) | Reference point, follow-up command, seed list, timer, `CLAUDE.md` section | PR to `main` plus the record branch | 3 |

Phases 1 and 2 can be built at the same time: they meet only at
[shared-contracts.md](shared-contracts.md).

## How to work with this plan

- Each phase file gives a goal, what done looks like, the decisions that are
  fixed (with reasons), where to read, a suggested approach, and validation.
  The suggested approach is a suggestion. Deviate when you find something
  better, and record why in the decision log below.
- Fixed decisions come from the user or the approved design. If one turns out
  to be wrong or unworkable, stop and say so; do not work around it.
- Line numbers are from `origin/main` at `639ab7b0` (2026-12-14) and will
  drift. Search for the symbol.
- Read package code from `origin/main` after a fetch; local `main` may be
  stale.
- Thresholds are marked **hard** (a miss is a failure) or **target** (a miss
  is reported to the user, never loosened to pass).
- Three checkpoints need the user before work continues: the cost of one full
  run (end of phase 3), the list of past commits to measure, and switching
  the timer on (both phase 4).

## Constraints that apply to every phase

- Commits and pushes need the user's say-so. The one standing exception is
  pushing the record branch `benchmark-record` from zephyr (user, 2026-12-15).
- Golden regression data and numerical tolerances are not touched.
- No new dependency in the package or its test group. Every script must
  import and print `--help` on Python 3.10.
- No scores or timings in docstrings. Type annotations and NumPy-style
  docstrings on functions; `uv run` for every Python command.
- GPUs are shared. Take one only under the idle rule in
  [shared-contracts.md](shared-contracts.md); never run on the Mac and a GPU
  host from the same unattended job; nothing may depend on the Mac, the ssh
  session or `/tmp`.
- The reserve sessions (Toby 0319, IM-1478, SC101 sort groups 8–19, CH89) are
  never read.
- Do not add rules that make routine changes costly. A new case, a new
  algorithm or a runner fix should need no version bump, no migration and no
  edit to a pinning test.

## Review focus

Conditions the design implies but does not spell out, most likely first. Each
is pinned by a validation item in the phase named.

1. A case fails or is killed part-way: its row says so, the other cases still
   run, and compare reports it as not compared (phases 1, 2, 3).
2. The environment or the case definition changed between two points: compare
   refuses and names what changed, instead of printing a difference (phase 2).
3. A commit compared with itself raises no flag (phase 3). If it does, the
   rule is too tight for three repetitions, and that goes to the user.
4. Another person's job lands on the GPU mid-case: the case is rerun, not
   recorded (phase 3).
5. `main` moves, or the VPN drops, while a run is in progress: the point
   stays pinned to the commit it started with and finishes unattended
   (phase 3).
6. A case that is new, or missing at one point, has nothing to compare with:
   it is listed as such, not flagged and not silently skipped (phase 2).
7. A push fails or zephyr is unreachable: the commit waits on `/cumulus` and
   the next run pushes both (phase 3).

## Decision log

| Date | Decision | Why |
| --- | --- | --- |
| 2026-12-15 | Field names and file layout are fixed in `shared-contracts.md`, although the design left them to the builder. | Phases 1 and 2 are built separately and meet only there. |
| 2026-12-15 | The design's hand-raised "case revision" becomes `case_key`, computed from the case's own fields. | Nobody has to remember to raise it; the user has rejected version bumps that routine changes must maintain. |
| 2026-12-15 | "Output moved" is computed on breeze at run time and stored as its own rows. | The saved arrays stay on `/cumulus`; the rules must still work on the Mac from rows alone. |
| 2026-12-15 | Rows are one file per recorded point, not one growing file. | A point is written once; files never conflict. |
