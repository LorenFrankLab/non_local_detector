# Test-suite audit: shared brief

## Goal
Get pull-request CI to 10–20 minutes of wall-clock time while following testing best practices. Today the suite takes 54 minutes serially on a 4-core GitHub Ubuntu runner. Eight jobs run the full suite, and a run takes about 84 minutes from start to finish.

This audit only finds and sizes problems. It changes no code. The maintainer decides what to fix from the combined findings.

## What you get
- `test_durations.csv` in this folder: each test's seconds on main's last CI run (Python 3.13, ubuntu-latest, d6dbf6db), sorted slowest first, with its outcome and whether it is marked `slow`.
  - Each time is the gap between consecutive result lines, so it includes setup.
  - The first test of a module also carries that module's module-scoped fixture setup.
  - Treat a single row as approximate and the per-file sums as reliable.
- `file_durations.csv`: per-file totals.
- The suite's config:
  - `pyproject.toml` (`[tool.pytest.ini_options]`, markers);
  - `tests/conftest.py` and any nested `conftest.py` in your area;
  - `.github/workflows/test_package_build.yml`.

Today's markers are `slow` (57 tests, 4.4 min), `integration` and `unit`. CI runs everything, `slow` included. A persistent JAX compilation cache is restored in CI (see `tests/conftest.py` and the workflow).

## What to look for, in your assigned area
For each finding, cite file:line and the test ids. Give the measured seconds from the CSV, and the seconds you estimate the fix saves. Mark each estimate as measured or estimated.

1. **Cost:**
   - expensive objects rebuilt per test that could be module- or session-scoped fixtures, such as a detector fit or simulated data;
   - parametrizations that multiply an expensive test without testing anything new;
   - long recordings or many EM iterations where a smaller case tests the same property;
   - per-test JAX recompilation from needlessly varied shapes.
2. **Redundancy:** tests that check the same behaviour as another test, within your area or against a test elsewhere you can name. Say which one to keep and why.
3. **Tier:** tests that are valuable but long, such as statistical recovery, long-recording or many-chunk tests, that belong in a slower tier run on main and weekly rather than on every PR. Say what each one protects, so the maintainer can judge whether a PR needs it.
4. **Quality** (best practice; Scientific Python dev guide and pytest docs):
   - tests that don't test what their name or docstring claims;
   - trivial tests;
   - tests of private implementation details that pin structure rather than behaviour;
   - tests that guard impossible cases;
   - name-pin tests;
   - order-dependent tests;
   - tests that would pass on a broken implementation;
   - misuse of markers;
   - duplicated helpers that belong in a shared fixture or helper module.

   The maintainer's standing rules apply:
   - code kept only because a test reads it should go, along with the test;
   - no defensive machinery: no guard or name-pin tests, and no validation tests for impossible cases;
   - tests must be non-trivial and must actually test what they claim;
   - never weaken a numerical tolerance as a speed fix.
5. **Organization:** files that mix unrelated concerns, misplaced tests, and the unregistered `property` marker that CLAUDE.md mentions.

Do not propose deleting oracle/reference tests (`tests/models/test_detector_end_to_end_oracle.py`, `_detector_reference.py`, `test_em_reference.py`, `tests/core/test_conditioning_reference.py`, `tests/likelihoods/_kde_reference.py`) or golden or stored-artifact tests. You may propose making them cheaper.

## Rules
- **Read-only:** don't edit, create or delete files anywhere except your findings file. Don't commit.
- **Don't run the test suite.** Other JAX jobs share this machine. You may run `uv run --no-sync pytest --collect-only -q <paths>` and `--fixtures` or `--setup-plan` on a single file. Run at most one short pytest process (under 2 minutes, under 4 GB) if a claim truly needs a measurement, and say so.
- Evidence over conjecture: open a test before you make a claim about it. If you didn't read it, say "not read".

## Output
Write your findings to `findings-<area>.md` in this folder. Use one table per category, with columns: id, file:line / tests, measured s, estimated saving s, proposed change, risk or what is lost. End with a short summary that gives:
- the total measured seconds in your area;
- the total estimated savings, split into "no coverage lost" (dedupe, fixture scope, smaller-but-equivalent cases) and "moved to slow tier";
- the five highest-value changes.

Return only: done or blocked, the findings path, and the three-line summary.
