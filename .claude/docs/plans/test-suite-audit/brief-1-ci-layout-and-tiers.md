# PR 1: sharded PR CI and a slow tier

Branch: `ci/sharded-pr-tier`, fresh from `origin/main`.

## Goal
Pull-request CI should finish in 10–20 min of wall-clock time. Main and the weekly run keep full coverage. Background and numbers:
- `SYNTHESIS.md` in this folder;
- `findings-rest.md`, section "CI review";
- `test_durations.csv` / `file_durations.csv`.

## Decisions already made (maintainer, 2026-11-30)
- **Pull requests run:**
  - quality;
  - Python 3.13 (locked dependencies);
  - the lowest-supported-dependencies job (Python 3.10).

  Both test configurations are sharded. They run the `-m "not slow"` tier.
- **Pushes to main run** the same sharded jobs, plus the slow tier, coverage, and saving the JAX compilation cache.
- **The weekly schedule and `workflow_dispatch` run** the full matrix: 3.10–3.14 locked, latest dependencies, lowest dependencies and macOS, including the slow tier. macOS is `continue-on-error`.
- **A PR labelled `full-ci`** also runs the slow tier.
- **The `slow` tier holds:**
  - long statistical-recovery tests;
  - compile-count and memory/workspace-budget guards;
  - checks of the benchmark scripts;
  - the multi-device sharded subprocess test.

  The audit's T items are the candidate list:
  - likelihoods T1–T5;
  - models T1–T3;
  - rest T1–T6.

  The optional T items stay on PRs unless they are clearly in a listed category.
- **Must stay on PRs:** the golden regression tests and the fast core EM checks. They are mis-marked `slow` today:
  - `tests/test_golden_regression.py`;
  - the class-level marks in `tests/models/test_em_monotonicity.py`;
  - `test_em_predict_consistency.py:26`.

  Remove those marks. Keep `slow` only on tests in the categories above.
- **Remove the `unit` and `integration` markers everywhere:**
  - the registration in `pyproject.toml`;
  - the auto-`unit` hook in `tests/conftest.py`;
  - every `pytest.mark.unit` / `pytest.mark.integration` and `pytestmark` use;
  - CONTRIBUTING.md.
- **Remove the `property` marker** from CONTRIBUTING.md, `CLAUDE.md` (lines ~26 and ~90) and `.claude/skills/numerical-validation/SKILL.md`. It is unregistered and unused, and Hypothesis is not a dependency. Point the skill's step at what exists: the golden regression tests and the invariant and oracle tests. Keep these edits minimal.

## Done when
1. **Sharding.** The test job runs N shards, with N about 4. Choose N from the durations so that the slowest shard of the PR tier is about 12 min or less on the CSV's runner.
   - Shard by whole files in their collection order. `tests/conftest.py` clears JAX caches at module boundaries, so splitting a module across shards only adds compiles.
   - Use a standard, documented mechanism. `pytest-split` (`--splitting-algorithm duration_based_chunks`, with a committed durations file) is the expected choice. If it conflicts with the conftest's module-boundary logic or the whole-file requirement, a small collection hook driven by a committed durations file is acceptable. Explain the choice.
   - Build the durations file from `test_durations.csv`, dropping ids that no longer exist. Document how to refresh it: a command in CONTRIBUTING.md, run by hand or from the weekly job's artifact. Don't add anything that commits from CI.
   - New tests missing from the file must still run, in some shard.
   - Every collected test must run in exactly one shard. Show this locally with `--collect-only` across all shards: the union equals the full collection and no test appears twice, for both the PR tier and the full tier.
2. **The workflow matches the decisions above:**
   - **Job dependencies:** `build`/`test-package` need only `quality`; `publish` still needs every test job.
   - **The JAX cache:**
     - add a `restore-keys` prefix fallback;
     - put the shard index and tier in the cache key;
     - main saves per shard;
     - log the entry hit rate per job (for example, touch a marker file before pytest, then count new cache files after).
   - **Coverage** runs on main's 3.13 shards, uploading per shard so Codecov merges them.
   - **The `full-ci` label** works, including relabelling an open PR.
   - **Concurrency groups** still cancel superseded PR runs and never cancel main or weekly runs (keep the existing reasoning comment accurate).
3. **`addopts`:** drop `-v`, keep `-ra` and `--tb=short`, and use `--durations=25 --durations-min=2`. Keep `--strict-markers` and `--strict-config`.
4. **Markers:**
   - `slow` is registered with a description of the tier policy.
   - The tier list is marked: about 7.5 min serial moves off PRs, per the synthesis. Report the actual seconds moved.
   - Golden and the fast EM checks are un-marked.
   - `unit`/`integration`/`property` are gone.
5. **Docs:**
   - CONTRIBUTING.md describes the tiers, how to run each locally, the `full-ci` label, and refreshing the durations.
   - Add a CHANGELOG entry only if the repository's convention covers CI and test changes; check past entries.

## Fixed constraints
- **No `src/` changes.** No tolerance changes. Don't modify golden or compat data.
- **Don't change any test's assertions in this PR,** only markers and config. Cost fixes and deletions come in later PRs.
- **Validate the workflow with `actionlint`** (for example, `uvx --from actionlint-py actionlint`, or whatever runs here). If it can't run, say so.
- **Local runs:** collection-only shard checks, plus one real shard smoke run of a small selection to show the plugin or hook works. Don't run the full suite.
- **Lint and types:** ruff, ruff format and mypy are clean.
- **Git:** commit on the branch, with one commit per logical change: markers; sharding plus the durations file; workflow; docs. Don't push.

## Report
Write the report to `handoff/pr1-report.md` inside your worktree; the orchestrator copies it out. Include:
- the shard count and the expected per-shard minutes for the PR tier and the full tier, from the durations;
- the tests whose markers changed, with seconds;
- the actionlint result;
- the collection-partition check;
- anything you couldn't verify without a real CI run.
