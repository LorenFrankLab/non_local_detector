# Phase 3: the breeze runner

[← back to PLAN.md](PLAN.md) · contracts: [shared-contracts.md](shared-contracts.md)

## Goal

One command, started in tmux on breeze, that records a point: it runs every
case for one commit, writes the rows, compares them, commits to the record
branch and gets it pushed, with nobody connected. This phase ends by telling
the user what a full run costs.

## Done when

- `queue_runner.sh <ref>` records a point for any commit or branch and can be
  killed and restarted without redoing finished cases.
- The record's own environment exists under `/cumulus` and each row states
  its versions.
- The record branch exists on GitHub with a `README.md`, and a run's commit
  reaches it from zephyr.
- One commit has been recorded twice and compared with itself.
- One full run of `main` has been timed, and the user has its cost.

## Fixed decisions

| Decision | Reason |
| --- | --- |
| Breeze is the measuring host. Zephyr pushes, and measures only if the user asks; its rows are never compared with breeze's. | Zephyr hosts the lab database and ran 2.8× slower under load. |
| One GPU, cases in sequence, under the idle rule and the `MAX_GPUS` and `PAUSE` files in the contract. CPU cases: 8 pinned cores, `nice -n 19 ionice -c3`. | Shared machines; the user's jobs have priority. |
| Per case: three plain processes, then one instrumented. | The design's floor needs three; steps need their own process. |
| The ref is resolved to a commit once, at the start; the measured package is a `git archive` tree under `trees/<sha>/`, imported with `PYTHONPATH`. | `main` may move mid-run; no reinstall per commit. |
| The runner code comes from `tools/`, not from the measured tree. | One method across all commits. |
| BLAS threads capped at 4; every exit code recorded (capture it before any other command); results that are missing are rerun on restart. | Fits have died silently on this host. |
| A contaminated case is rerun later, not recorded as `"ok"`. | Its timing is not the package's. |
| The record's environment is its own, built from `main`'s `uv.lock`. The shared environment at `/cumulus/edeno/non_local_detector/.venv` is not modified. | Other work depends on the shared one. |
| The runner pushes only `benchmark-record`. | The user's standing approval covers that branch alone. |
| If the push cannot happen, the commit stays in `record/` and the next run pushes it. | Breeze cannot push; the VPN and zephyr come and go. |
| A killed runner kills its case; hold a queue with claim directories, and address tmux sessions as `tmux -t =NAME`. | Learned on earlier queues. |
| Do not edit a bash script while it runs; write a new file. | Bash resumes at the old byte offset. |

## Context to read

- On breeze: `/cumulus/edeno/pr_realdata/scripts/runner.sh` (145 lines; the
  idle rule, claims, the contamination poll, `.done` markers, the pause
  loop), `gen_queue.py`, `make_summaries.sh`, and `STATUS.md` for how a run
  was recorded for the next reader.
- `/cumulus/edeno/nld-review-2026-11-20/log_load.sh`: a load log to keep
  beside timings.
- `pyproject.toml`: how the GPU build of JAX is selected, for the
  environment.
- `/cumulus/edeno/non_local_detector` sits on an old branch with untracked
  files. Leave it as it is; make a fresh clone for `tools/` and `record/`.
- Checked 2026-12-15: a dry-run push works from zephyr and fails from breeze
  (no credentials). Whether breeze can ssh to zephyr without a password is
  not known.

## Suggested approach

- Adapt `runner.sh`: keep its GPU handling, replace the queue file with a
  loop over `run_case.py --list`.
- After the cases: write `rows/<date>_<sha7>.jsonl` from the per-process
  rows; compute movement rows against the previous `main` point and the
  reference with `movement.py`, reading saved arrays under `raw/`; run
  phase 2 to write the report and `LATEST.md`; commit.
- For the push, try `ssh zephyr git -C <record> push origin benchmark-record`
  from breeze. If breeze cannot reach zephyr unattended, use a small loop on
  zephyr that pushes when the clone is ahead. Either way, log the result.
- Create the branch as an orphan with only the `README.md`.
- Write `README.md` and `STATUS.md` in the `/cumulus` folder: what this is,
  how to start a run, the tmux session name, how to pause.

## Validation

Smoke first, then scale:

1. One simulated case and one real spine case, two repetitions, to a scratch
   record directory. Check the rows, the markers and a restart after a kill.
2. Extrapolate the full run from the measured processes and report it before
   launching.
3. The full case list for one `main` commit.

Behaviour:

- **Hard:** restarting after a kill reruns only the unfinished case.
- **Hard:** a case made to fail gets an error row and the run continues.
- **Hard:** with `PAUSE` present nothing new starts; removing it resumes.
- **Hard:** a run started while `main` moves records the commit it resolved
  at the start.
- **Hard:** with the push step forced to fail, the commit remains in
  `record/` and the next run pushes both.
- **Hard:** the imported package path in every row is under `trees/<sha>/`.
- **Target:** the same commit recorded twice, as two points, raises no flag
  on timing, memory, scores or movement. A flag here means the rules are too
  tight for three repetitions. Report which measurement and by how much; do
  not widen a rule to make it pass.
- **Target:** CPU repetitions agree exactly on scores. If they do not, the
  "any change is flagged" rule for CPU needs the user's decision.

Evidence for the user, at the end of this phase:

- GPU-hours and wall time of one full run, per case.
- The same-commit comparison result.
- The first report and `LATEST.md`.

Then stop for the user's go-ahead before phase 4 measures anything further.

## Out of scope

- Past commits, the timer and the follow-up search (phase 4).
- Using more than one GPU to shorten a run. Ask first if a run is too long.
- Deleting the earlier scripts or results under `/cumulus/edeno/pr_realdata`
  or `/cumulus/edeno/nld-pr-review`.
