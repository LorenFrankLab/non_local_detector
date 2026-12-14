# Test-suite audit: synthesis

Sources: `findings-likelihoods.md`, `findings-models.md`, `findings-rest.md`, and the timings in `test_durations.csv` / `file_durations.csv` (main d6dbf6db, Python 3.13, ubuntu-latest).

## Baseline
- **The suite:** 53.6 min serially on one 4-core runner, about 7,900 tests. The same suite takes anywhere from 20.7 to 54 min on different runners in a single run.
- **One PR:** 8 jobs each run the full suite, about 7 runner-hours per push.
- **End-to-end time:** 84–180 min, set mostly by **queueing**. Ubuntu jobs waited up to 63 min for a runner; macOS waited 125–141 min.
- **Where the time goes:** XLA compilation dominates per-test cost. The root conftest clears JAX caches at every module boundary, so each module compiles its programs fresh. The persistent JAX cache is restored in CI (a W49 key, about 256 MB), but how many programs it actually serves is unmeasured.

## Savings by category (serial seconds, estimated unless the findings say measured)

| Area | Total | No coverage lost | Coverage trimmed | Moved to slow tier |
|---|---|---|---|---|
| likelihoods | 1226 | ~172 | — | ~205 |
| models | 1150 | ~85 | — | 160 (+29 optional) |
| rest | 839 | ~90 | ~16 | ~85 (+48 optional) |
| **Total** | **3215 (53.6 min)** | **~347 (5.8 min)** | **~16** | **~450 (7.5 min)** |

Two kinds of test are marked `slow` today but must run on PRs, and they go back into the PR tier:
- the golden regression tests (16 s);
- the fast core EM monotonicity and convergence checks (37 s).

PR-tier serial time after all fixes: about 53.6 − 5.8 − 7.5 + 0.9 ≈ **41 min**.

## Expected PR wall time
These come from whole-file greedy balancing on the CSV. That runner was at the slow end; faster runners give less.

| Shards | Sharding alone | Sharding + slow tier | Sharding + slow tier + cost fixes |
|---|---|---|---|
| 3 | 17.9 | 16.3 | ~14 |
| 4 | 13.4 | 12.3 | ~10.5 |
| 5 | 10.7 | 9.8 | ~8.5 |

Add about 1 min of setup per shard. **The CI layout alone reaches the 10–20 min target. The test fixes add margin and cut runner-hours.**

## Proposed sequence

1. **CI layout** (workflow only; no test changes except marker fixes):
   - **On pull requests:**
     - quality;
     - 3.13 locked × 4 shards;
     - lowest-deps 3.10 × 4 shards.
   - **On pushes to main:** the same jobs plus the slow tier, coverage on the 3.13 shards, and a per-shard JAX cache save.
   - **Weekly and on dispatch:** the full matrix including macOS (continue-on-error) and the slow tier. This run also refreshes the shard durations.
   - **Job dependencies:** `build` and `test-package` need only quality; `publish` needs everything.
   - **pytest options:** drop `-v`, and use `--durations=25 --durations-min=2`.
   - **JAX cache:** add a `restore-keys` fallback, put the shard index in the key, and log the entry hit rate.
2. **Tier and marker policy:**
   - Define `slow`: long statistical-recovery tests, compile-count and memory-budget guards, benchmark-tool checks, the multi-device subprocess.
   - Un-slow golden and the fast EM checks.
   - Mark the tier list.
   - Decide `unit`/`integration`: drop them, or define them by cost.
   - Remove the dead `property` marker from CONTRIBUTING.md, CLAUDE.md and the numerical-validation skill.
   - Optional: a `full-ci` label so a PR can run the slow tier.
3. **Cost fixes with no coverage lost**, one PR per area, each with before/after timings:
   - **likelihoods:** cache and merge the KDE compile tests; drop redundant tiling and `reduction_path` parametrizations.
   - **models:** consolidate checkpointed EM (two chunk sizes, fewer placement cases).
   - **rest:** hoist the jitted scan in the HMM parity test; unify chunk shapes in the chunk-boundary tests.
4. **Quality and redundancy deletions.** One test fails on a broken smoother: the acausal-entropy check. One cannot fail on CPU: the TF32 aggregation check. There are also duplicates, trivial tests, a test-only hook, and an impossible-case guard in `_em.py` together with its test. Several items are maintainer calls (below).
5. **Organization**, as a follow-up: the top-level test files move into subdirectories, likelihoods' `conftest.py` stops being imported as a module, and duplicated simulation and operator fixtures are shared.

## Maintainer decisions
- **PR matrix:** 3.13 plus lowest-deps 3.10 on PRs, with 3.11, 3.12, 3.14, latest-deps and macOS on main and weekly. Version-specific failures would then show up after merge.
- **Slow-tier membership:** the categories in step 2.
- **Name and structure pins:** keep or delete each.
  - the Spyglass import-list pins (`test_public_api.py`);
  - the module-layering tests;
  - the docs-list-every-algorithm test;
  - the default-bandwidth signature pin;
  - the stacklevel source grep.
- **The `unit` and `integration` markers:** drop them, or define them.
- **Coverage-trimming items:** the round-trip class × algorithm matrix becomes pairwise, and the protocol test drops its dtype axis.
