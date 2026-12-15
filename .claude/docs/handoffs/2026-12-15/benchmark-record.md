# Handoff: benchmark record (phases 3–4) and the old-version comparison

## Goal

Keep a consistent record of speed, memory, accuracy and per-step time for the
package's algorithms across commits, so regressions after fixes show up. The
design and plan are in `.claude/docs/plans/benchmark-record/` on
`docs/clusterless-benchmark-findings`: `design.md`, `PLAN.md`,
`shared-contracts.md` and `phase-*.md`. Phases 3 and 4 run the record on
breeze and make it findable.

## Branches (all on GitHub; nothing uncommitted)

| Branch | Head | PR | Notes |
| --- | --- | --- | --- |
| `feat/benchmark-record-runner` | `2dcc752b` | #348 → main | run_case.py, cases, scores |
| `feat/benchmark-record-compare` | `d98e6baa` | #349 → #348 | rules, report, show |
| `feat/benchmark-record-queue` | `6c40c7d5` | #353 → #349 | queue runner, movement, finish_point, push loop, follow-up search, timer check, CLAUDE.md section, float64 and probe-mixture EM cases |
| `benchmark-record` | (orphan) | never merged | the record itself; README only on GitHub so far |

Backup branches `backup/runner-88254cb5` and `backup/compare-318e067a` are
from before a rebase. Delete them after #348 and #349 merge.

The zephyr session is fixing two problems on `feat/benchmark-record-queue`
and will say when they are pushed:
- the probe-mixture case fails on RS58 with "Irregular position_time
  requires explicit continuous tracking intervals", so it needs
  `valid_position_intervals`;
- `test_caller_supplied_identity_is_used` expects `+00:00` but gets `Z` on
  UTC runners.

## Running jobs

All are on breeze unless noted. The folder is `/cumulus/edeno/nld-benchmark-record/`;
its `README.md` and `STATUS.md` describe the layout.

1. **tmux `nld_record_main_9eaf0c4`:** the first full point, main `9eaf0c42`,
   21 cases, one GPU.
   - Log: `logs/runner_main_9eaf0c4.log`.
   - Finished when `status/FINISHED_main_9eaf0c4` exists, and the log ends
     with "runner main_9eaf0c4 finished".
   - At 13:04 breeze time it was on case 12 of 21 (`chunked/sorted_spikes_kde`).
   - Its `spine/clusterless_probe_mixture` rows are error rows (the bug
     above).
2. **tmux `nld_record_chain` (`chain_seed.sh`):** waits for
   `FINISHED_main_9eaf0c4`, then:
   1. updates `tools/` to `origin/feat/benchmark-record-queue`
      (`git fetch` + `checkout --detach FETCH_HEAD`);
   2. runs the 5 added cases for `9eaf0c42` (run name `main_9eaf0c4_added`):
      `float64/{sorted_spikes,clusterless}_kde`,
      `decoder_float64/{sorted_spikes,clusterless}_kde` and
      `em/clusterless_probe_mixture`;
   3. records past main points `adaf60a9`, `55737bc5`, `67d0cf44` in turn
      (run names `main_<sha8>`).

   Log: `logs/chain_seed.log`, ending with "chain done".

   **Chain timing:** whatever is on `origin/feat/benchmark-record-queue`
   when the main point finishes is what the chain measures with.
   - If the zephyr probe-mixture fix is pushed before then, the added cases
     and the past points pick it up.
   - Main's own `spine/clusterless_probe_mixture` rows will still be the
     failed ones. Rerun that one case for `9eaf0c42` after the chain, under
     a new run name:
     `CASES=spine/clusterless_probe_mixture REF_KIND=main REF_NAME=main bash tools/benchmarks/record/queue_runner.sh 9eaf0c42d8e4ceb5195c2faffb5718625ad0c63e main_9eaf0c4_probe`
     in tmux.
   - Never change `tools/` while any runner is running: bash reads the
     script as it goes, and rows of one point would mix code versions.
3. **tmux `nld_record_chain_after` (`chain_after.sh`):** waits for "chain
   done", writes and commits `record/reference.json` (main `9eaf0c42`),
   then runs `finish_point.py` for main again. Main was finished before its
   previous point existed, so its comparisons need redoing. The result is
   logged in `logs/chain_seed.log` ("main re-finished rc=").
4. **zephyr, tmux `nld_record_push` (`push_loop.sh`):** pushes `record/`'s
   `benchmark-record` branch, and only that branch, every 10 min when it is
   ahead. Log: `logs/push_loop_zephyr.log`. Breeze cannot push.
5. **tmux `nld_oldver_*` (currently `nld_oldver_q2`):** a one-off
   comparison outside the record. It compares `v0.6.9` (`2a22b370`) and the
   continuum-swr pin `2d730c3a` with main, on sorted KDE (j16) and
   clusterless KDE (wilbur), each version in its own environment.
   - It was started by a subagent of the Mac session. The brief is at
     `old-versions/BRIEF.md`: rules, the main self-check against the
     record's rows, and a 2 GPU-hour cap.
   - The subagent may stop when the Mac session ends. Scripts and outputs
     are in `old-versions/`; the report goes to `old-versions/REPORT.md`.
   - If there is no REPORT.md once its tmux sessions are gone, finish it
     from the brief and the scripts there.

Expected wall time: each point takes more than 5 h. The 2-D cases take about
11 min per process (about 45 min per case); spine KDE cases take 11–14 min
per case. The three past points plus the added cases come to roughly a day of
one GPU.

## Next steps, in order

1. When the main point finishes, report to Eric: wall time and GPU-hours per
   case (from `logs/runner_main_9eaf0c4.log`, one line per process), the
   point's report `record/reports/*_9eaf0c4.md`, and `record/LATEST.md`.
2. Same-commit comparison (phase 3 target):
   - Record `9eaf0c42` a second time, as a second point in a scratch record.
     Use a subset if a full rerun is too long, and say so: for example
     `spine/sorted_spikes_kde`, `spine/clusterless_kde`, `cpu/sorted_spikes_kde`.
   - Do it in a scratch `RECORD_ROOT` such as `smoke3/`, relabelling one
     run's rows with a fake commit and an earlier date.
   - Expect no flags on timing, memory, scores or movement. Report any flag,
     with its measurement and size; do not widen a rule.
   - CPU repetitions should agree exactly on scores. If they don't, the
     "any change is flagged" rule for CPU needs Eric's decision.
3. After the probe-mixture fix and the chain: rerun the probe case for main
   (above).
4. After `chain_after`: `git fetch origin benchmark-record`, then
   `uv run python benchmarks/record/show.py` from a checkout of #353. List
   the flags across the seeded points, each with the merge it traces to
   (phase 4 evidence). A flag the CHANGELOG does not explain is a finding to
   report.
5. Findability test (phase 4, hard check): give a fresh subagent only the
   repository. Ask: "did clusterless KDE get slower since the reference?"
   It must find the record through `CLAUDE.md`, read `LATEST.md`, and
   answer with the right commits.
6. When it arrives, read `old-versions/REPORT.md`, check its main self-check,
   and summarize it for Eric.

## Decisions waiting on Eric

- Merging #348 → #349 → #353 (in that order; CI is green on #348 and #349).
- Whether the past points should also get the probe-mixture case rerun
  (points before 11-30 have no probe mixture at all).

Settled today:
- The weekly timer stays off.
- The past points are the three above.
- Old versions get a one-off comparison, not compatibility code.
- Float64 twins: sorted and clusterless KDE, as detectors and decoders.
- `em/clusterless_probe_mixture` is added.

## Gotchas

- Commits before about 2026-11-04 cannot run under today's case code. Their
  detectors have no `environments_` (#165); `v0.6.9` and `2d730c3a` also need
  `seaborn`. Simulated cases run back to `e55cff9f` (2026-11-05), per
  `seedcheck/summary.log`.
- GNU `timeout` gives the case its own process group, so killing a tmux
  session does not kill it. The runner stops its child on exit (`8838a5b6`),
  but only after its current 10 s poll. Check with `pgrep` after stopping
  anything.
- `finish_point.py` rebuilds a point from `raw/<sha>/`, all cases. Rerunning
  a subset under a new run name therefore updates the whole point.
- The runner refuses a run name that has finished; use a new name for every
  rerun.
- On the Mac, `mypy benchmarks/record` reports one error in
  `run_case.py:357` (from #348). CI type-checks only the package, so CI
  doesn't see it.
- Scratch records `smoke1/`, `smoke2/` and `seedcheck/` on breeze can be
  deleted.
