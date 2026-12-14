# Rules that bind every task

These apply to every task in this folder. Each rule has its reason; if a rule and your brief conflict, stop and report the conflict.

## Where you work

- Edit code only inside your assigned worktree. Every shell command starts with `cd <your worktree> && `. The main checkout at `/Users/edeno/Documents/GitHub/non_local_detector` and the other worktrees belong to other people and agents working at the same time.
- The only files you write outside your worktree are your handoff note and your scratch files, both at the paths given in your instructions (under `.claude/docs/plans/module-review-fixes/` of the main checkout). Do not put scratch files in the worktree, and do not keep anything you need in `/tmp` (it is wiped on reboot).
- Before trusting any test result, confirm you are testing your own code: `uv run --no-sync python -c "import non_local_detector as n; print(n.__file__)"` must print a path inside your worktree.
- The review's reproduction scripts (under `.claude/docs/reviews/2026-11-19-module-review/repro/` in the main checkout) assert that the package path is the main checkout. Copy a script to your scratch folder and adjust that assertion to your worktree; the point is to run it against your code.

## Python and the machine

- Run Python only as `uv run --no-sync ...`. The environment is already installed from the lockfile. Never run `uv sync`, `uv lock`, `uv add` or `pip`, and never commit a change to `uv.lock`: the local uv is older than CI's and rewrites the lockfile.
- This workstation hard-rebooted on 2026-11-09 when several agents ran large JAX jobs at once. One other agent may be running Python while you are. So: one Python process at a time, in the foreground; each run under 4 GB of memory and under 10 minutes; keep problems small (as a guide at most 20,000 time bins, 1,000 position bins, 32 neurons or electrodes, 20,000 spikes). No runs at "realistic size".
- A long run (a test directory, the whole suite) needs the Bash tool's timeout raised (up to 600000 ms), or split it into pieces that each finish within that; the default timeout kills a run silently partway. Never wait for a process by polling `pgrep -f` or `pkill -f` with its command line: the pattern matches your own waiting shell, so the loop never ends.
- Run targeted tests: the test files for the code you touch, plus the ones your brief names. Do not run the whole suite (about 20 minutes) unless your brief says to, and then exactly once, with its output in a log file under your scratch folder, and with no other Python running while it does.

## Git

- Commit only on your task branch, in your worktree. Local commits on these feature branches are approved. Never push, open a pull request, merge, rebase, or touch another branch. Never `git stash`, `git clean`, `git reset --hard` or `git checkout -- .`.
- Stage files by name; never `git add -A` or `git add .`.
- Small commits, one decision each. Subject: a plain sentence saying what the code now does (look at `git log --oneline -15` for the style). Body: why, with the measured numbers. End the message with the attribution line your session instructions give.
- Before each commit read your own `git diff --staged` and check every claim in the message against it. Two earlier rounds of work in this repo shipped half-done edits that only a reviewer caught.
- Leave the worktree clean when you stop, whatever your status: everything committed or reverted.

## Tests come first

- Bug fix: write a test that fails for the reason the finding describes, see it fail, then fix. Put the failing output you saw in your report.
- Test of behaviour that is already right: prove the test can fail. Temporarily make the wrong change your brief names, see the test fail, revert, and confirm `git status` shows no change under `src/`.
- Compare against an independent reference (a closed form, plain NumPy in float64, a literal expected value), not against another path through the package, unless the claim is that two paths agree.
- Follow the patterns in `tests/` and its `conftest.py` fixtures, and tag tests with the `unit` / `integration` / `property` / `slow` markers.

## Things you must not change

- `tests/golden_data/` and `tests/compat_data/`: never regenerate or edit.
- Numerical tolerances and convergence criteria: never loosen.
- The expectations in `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`.
- If one of those tests fails because of your change, stop and report what moved, by how much, why, and which invariants still hold. The maintainer decides.
- Stored Spyglass artifacts must keep working: detector pickles from releases up to v0.6.9, saved-model zips, result `.nc` files, and parameter rows rebuilt with `Cls(**row)`. So no constructor argument of an environment, transition or detector is removed or renamed, and no field of a class that can sit inside a pickle is renamed, removed or given a new meaning. A new field needs a default that reproduces the old behaviour when absent.

## Scope

- Do what the brief lists and nothing else. No drive-by refactors and no reformatting of lines you did not change (ruff formatting of touched files is fine). Put unrelated problems you notice in your report.
- No handling of cases that cannot occur, no option that restores the old behaviour, no compatibility layer beyond the stored artifacts above.
- If your change leaves code with no caller, delete it in the same change. Code that only tests call counts as having no caller.
- Do not start other agents.

## What ships with the change

- Docstrings in NumPy style with array shapes, kept true to the code you changed. Do not mention plan documents, review finding ids or phase names in code, test names or docstrings.
- A `CHANGELOG.md` entry under `## [Unreleased]`, in the style already there. A fix that changes results starts "**Fixed (changes results):**" and gives the measured before and after and who is affected.
- Before you report, CI's three Code Quality commands pass: `uv run --no-sync ruff check src/ tests/`, `uv run --no-sync ruff format --check src/ tests/`, and `uv run --no-sync mypy` (strict, over the package).
- The project skills named in `CLAUDE.md` apply: `scientific-tdd`, `numerical-validation` for the modules it lists, `safe-refactoring`.

## When to stop instead of guess

Stop and report `BLOCKED` or `NEEDS_DECISION` when: the finding does not reproduce; the fix needs a choice the brief does not make; a protected test moves; or the right fix is larger than the brief describes. A wrong guess costs more than a question.

## Your handoff note

Write it to the path in your instructions. The reviewer reads it next to your diff. It says: what each commit changes; the evidence (commands, and output before and after); tests added and how you showed each can fail; anything in the brief you did not do and why; concerns; unrelated problems noticed.
