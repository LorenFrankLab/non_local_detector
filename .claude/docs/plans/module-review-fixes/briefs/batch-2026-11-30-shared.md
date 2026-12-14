# Shared constraints: 2026-11-30 batch (items A–I)

Every brief in this batch adds to these. Read this file first.

## Workspace
- You are in your own git worktree on a fresh branch from `origin/main`; its name is in your brief. If your worktree's branch has another name, rename it with `git branch -m <name>`.
- Before testing, run `uv sync`, then check that `uv run python -c "import non_local_detector; print(non_local_detector.__file__)"` points into your worktree. A fresh worktree can otherwise import main's source.
- Use `uv run --no-sync` for every Python command.
- The Bash tool runs zsh: an unquoted variable holding several paths becomes one argument. Write paths out literally.

## Fixed constraints
- **Golden data:** never modify or regenerate `tests/golden_data/` or `tests/compat_data/`. If a golden regression test or a stored-artifact compatibility test fails, stop. Report which values changed, by how much, and why.
- **Tolerances:** do not change any numerical tolerance in `src/` or `tests/`. If one blocks you, stop and report.
- **Numerics:**
  - Pure refactors must leave outputs bitwise identical. Check this against `origin/main`, using a detached worktree of main and `PYTHONPATH=<main>/src`.
  - Consolidations, meaning items C, D and E, may change results by float rounding: about 1 float32 ulp, or about 1e-7 relative. Item C may differ by up to the measured 5.8e-5 on low-density points; report the actual numbers.
  - Any larger change: stop and report.
- **Tests:**
  - Run targeted tests only. Never run the whole suite; it takes about 20 minutes and the machine can crash running agents in parallel.
  - Do run `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` whenever you change `src/`.
  - Keep each pytest process under about 6 GB.
  - Use `-p no:randomly -o addopts=""` to get plain output.
- **Lint and types:** `uv run --no-sync ruff check src/ tests/`, `uv run --no-sync ruff format --check src/ tests/` and `uv run --no-sync mypy` must all be clean.
- **Scope:** do only your item. Don't fix unrelated issues; list them in your report.
- **Dead code:** delete code your change leaves without a caller in `src/`. A test that reads it is not a reason to keep it; change the test.
- **No defensive machinery:** add no new guard tests, name-pin tests or validation for impossible cases.
- **CHANGELOG:** a user-visible change gets an entry under `## [Unreleased]`, written in the style of the existing entries. Pure refactors with no user-visible effect get no entry.
- **Docs:** follow numpydoc. Don't name plans, briefs or milestones in code, test names or docstrings.
- **Git:**
  - Commit on your branch in small, self-contained commits. The message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Do not push, open a PR or touch other branches.
  - Never use bare `git stash`.
- **Subagents:** do not dispatch subagents.

## Report
Write your full report to the report path given in your dispatch. It covers:
- what you changed and why;
- commits;
- tests run, with pass counts;
- numerical comparison: inputs, the max abs and max rel difference per output, and whether outputs are bitwise identical;
- line counts removed and added;
- anything you skipped or stopped on, and unrelated issues you noticed.

Return only: status (DONE, DONE_WITH_CONCERNS, BLOCKED), the branch, the commit hashes, a one-line test summary, and concerns.
