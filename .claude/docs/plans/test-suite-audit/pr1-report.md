# PR 1 report: sharded PR CI and a slow tier

**Status:** DONE_WITH_CONCERNS. The concerns are the things only a real CI run can confirm; they are listed at the end.

- **Branch:** `ci/sharded-pr-tier`, based on origin/main b8b517cc. Not pushed.
- **Worktree:** `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a893852568254c4ef`
- **Commits** (oldest first, one per logical change):

| Commit | Change |
|---|---|
| `e91dd2f3` | markers: define the slow tier; drop `unit` and `integration` |
| `b2541d16` | sharding: the `--shard` hook and `tests/shard_durations.json`; the `addopts` change |
| `348a6fef` | the workflow |
| `4a62a0c2` | docs: CONTRIBUTING, CLAUDE.md, the numerical-validation skill, CHANGELOG |

**Verification:**
- ruff, ruff format and strict mypy are clean.
- actionlint 1.7.12 found 0 errors, with shellcheck installed so the `run:` scripts were checked too. zizmor 1.31.1 reported no findings, and check-jsonschema accepted the workflow.
- Collection-only checks show every collected test in exactly one shard, for both tiers.
- Two small real shard runs passed (details below).

## Shard count and expected minutes

I chose **N = 4**. The times below are summed from `test_durations.csv` (main d6dbf6db, Python 3.13, ubuntu-latest, a runner at the slow end). Add about 1 min of setup per job.

| Tier | Total (serial) | Per job (min) |
|---|---|---|
| PR tier: `-m "not slow" --shard i/4` | 45.2 min | 11.2, 11.4, 11.4, 11.4 |
| Slow job: `-m slow`, one job per configuration | 8.3 min | 8.3 |
| CI full tier (the 4 PR shards plus the slow job) | 53.6 min | the maximum is still 11.4 |
| `--shard i/4` with no `-m` (local use) | 53.6 min | 13.4, 13.4, 13.1, 13.8 |

Other shard counts for the PR tier (slowest shard): N=3 gives 15.3 min, N=5 gives 10.0 min, N=6 gives 7.8 min. Greedy (LPT) balancing would gain only 0.1 min at N=4 (11.3 min), so the shards are contiguous chunks in collection order, which also keep files in the same shard as tests are added.

19 collected tests postdate the CSV (the newest oracle tests and three others). They count at the mean duration (0.35 s in the PR tier). All 7,860 ids in the CSV still exist, so none were dropped.

## Tests whose markers changed (seconds from the CSV)

**Newly `slow`: 266.6 s, 77 tests**

| s | Tests | What | Category |
|---|---|---|---|
| 82.8 | 6 | `likelihoods/test_clusterless_kde_electrode_compiles.py`: everything except `test_a_sparse_chunk_does_not_change_the_next_chunks_block_size` | compile count (T2) |
| 59.0 | 33 | `likelihoods/test_ground_truth_likelihoods.py`, the whole file | statistical recovery (T1) |
| 32.7 | 9 | `likelihoods/test_row_slice_edge_cases.py`: the sharded subprocess test (27.2 s), and the two tracemalloc tests `test_fixed_row_request_does_not_allocate_per_total_spike` and `..._per_position_sample` | multi-device (T3), memory (T4) |
| 32.2 | 11 | `likelihoods/test_sorted_kde_local_compiles.py`: `test_local_kernels_compile_independent_of_unit_count`, `test_local_chunks_share_compiled_kernels`, `test_local_workspace_stays_within_the_kernel_budget` (8 cases), `test_local_kernel_graphs_do_not_grow_with_unit_count` | compile count and workspace (T2) |
| 21.6 | 3 | `likelihoods/test_kde_density_compiles.py`, the tests at lines 68, 86 and 120 of the audit | compile count (T2) |
| 15.2 | 5 | `models/test_prediction_precision_benchmark.py`, the whole file | benchmark script (models T3) |
| 8.6 | 6 | `likelihoods/test_clusterless_kde_batched_workspace.py`, the whole file | workspace budget (T2) |
| 5.3 | 1 | `likelihoods/test_glm_binned_fit.py::test_binned_fit_is_as_close_to_the_truth_as_the_per_sample_fit` | statistical recovery (T5) |
| 3.7 | 1 | `likelihoods/test_clusterless_gmm_padding.py::test_electrodes_with_nearby_spike_counts_share_compiled_kernels` | compile count (T2) |
| 3.2 | 1 | `likelihoods/test_deterministic_spike_reduction.py::test_concrete_off_cpu_calls_share_bucketed_executables` | compile count (T2) |
| 2.4 | 1 | `likelihoods/test_clusterless_diffusion_padding.py::test_electrodes_with_nearby_sizes_share_compiled_kernels` | compile count (T2) |

**No longer `slow`: 53.9 s, 27 tests**

| s | Tests | What |
|---|---|---|
| 35.4 | 22 | `models/test_em_monotonicity.py`: the four class-level marks |
| 15.7 | 4 | `test_golden_regression.py` |
| 2.9 | 1 | `models/test_em_predict_consistency.py:26` |

**Already `slow` and still `slow`: 234.2 s.** These are rest T1–T6 and models T1–T2, all of them in a listed category.

**The slow tier now holds 107 tests and 500.8 s (8.3 min).** Today's CI runs every test on every PR, so all 500.8 s moves off PRs. The synthesis estimated about 450 s, assuming the likelihood compile tests had first been cut to about 100 s by the later cost-fix PR. Today they take 154.5 s, which accounts for most of the gap.

**Candidates left on PRs:**
- `test_glm_binned_fit.py::test_2d_column_support_includes_positions_between_bin_centers` (likelihoods T5, 7.2 s). It checks a code path, column support, against the fit with every column. It is not a statistical-recovery test or any other listed category.
- All optional T items:
  - models T4–T5;
  - rest T7–T10;
  - in particular `test_em_monotonicity::test_well_behaved_em_no_warnings` (6.1 s).

**`unit` and `integration` are removed everywhere:**
- the 756 decorators;
- the 145 `pytestmark` lines plus the list forms;
- the conftest hook and `TEST_CATEGORIES`;
- the registration in `pyproject.toml`.

Lists left holding only `em_stops_at_max_iter` became `pytestmark = em_stops_at_max_iter`. ruff removed 21 `import pytest` lines that became unused.

## Sharding mechanism

**What it is:** a small hook in `tests/conftest.py`, not pytest-split.
- **Why not pytest-split:** its `duration_based_chunks` cuts at test boundaries. In `pytest_split/algorithms.py` (0.11.0), `DurationBasedChunksAlgorithm` advances the group per item, so modules would split across shards, against the whole-file requirement.
- **How it assigns tests:**
  - The hook runs `trylast`, after `-m`/`-k` deselection.
  - It sums each file's seconds from the durations file. An unlisted test counts as the mean of the listed ones.
  - Each file goes to the shard that holds the midpoint of its time on the running total. Every file therefore lands in exactly one shard, in collection order.
  - It reports deselected items through `pytest_deselected`.
- **Bad input:** `--shard 5/4` raises a UsageError (exit code 4).
- **Recording:** `--store-shard-durations PATH` writes setup + call + teardown seconds per test.
- **Durations file:** `tests/shard_durations.json` (684 KB) is keyed by file, then by the rest of the node id.
  - I nested it because the flat form was 990 KiB, just under pre-commit's `check-added-large-files --maxkb=1000`.
  - Shard outputs merge with `jq -S -s 'reduce .[] as $part ({}; . * $part)'`. The merge is deep because a file can have tests in both the slow job and a shard. I checked locally that jq's output is byte-identical to the hook's writer.
- **Refresh:** CONTRIBUTING.md gives the command, run on the artifacts that the weekly or dispatch Python 3.13 jobs upload. Nothing commits from CI.

## Collection-partition check (collection only)

| Selection | Collected | Per shard (1/4–4/4) | Duplicates | Missing | Extra | Files split | Concatenation equals collection order |
|---|---|---|---|---|---|---|---|
| Full (no `-m`) | 7,879 | 1637, 2014, 1304, 2924 | 0 | 0 | 0 | 0 | yes |
| PR (`-m "not slow"`) | 7,772 | 1572, 2370, 980, 2850 | 0 | 0 | 0 | 0 | yes |
| CI full tier (4 PR shards + `-m slow`, 107) | 7,879 | — | 0 | 0 | 0 | — | — |

**Real runs:**
- Three small files as `--shard 1/2` and `2/2`: 9 + 1 tests, with the deselected counts as expected. The new unlisted test in `test_buffer_donation.py` ran.
- On the final tree, the same files plus `test_golden_regression.py` under `-m "not slow" --shard 2/2`: 4 golden tests passed in 8 s, 0.87 GB maximum RSS. This also shows golden is back in the PR tier.
- `--store-shard-durations` wrote the expected JSON in both runs.

## Workflow (`test_package_build.yml`)

**Structure:** one `test` matrix job replaces `test`, `test-lowest` and `test-latest`. `matrix.config` and `matrix.part` come from `fromJSON` expressions on the event.

| Event | Configurations | Parts |
|---|---|---|
| pull request | 3.13 locked, lowest 3.10 | `1/4`–`4/4` |
| PR with `full-ci` | same | the shards plus `slow` |
| push to main or maint/* | same | the shards plus `slow` |
| schedule, dispatch, tags | 3.10–3.14 locked, lowest, latest, macOS (`continue-on-error`) | the shards plus `slow` |

**Job dependencies:** `build` needs `quality`, `test-package` needs `build`, and `publish` needs `test` and `test-package`.

**The `full-ci` label:**
- The PR trigger now has `types: [opened, synchronize, reopened, labeled]`.
- A run started by any other label uses a concurrency group of its own (`run_id`), and every root job's `if` skips it. So it neither cancels nor repeats the PR's run.
- A `full-ci` labelling uses the PR's group, so it cancels the superseded run.
- Main, tag, weekly and dispatch runs keep their own groups. I updated the reasoning comment to match.

**Coverage:** on push to main, from all five Python 3.13 jobs (the shards and the slow job). Each uploads with `name: <part>`, and Codecov merges them.

**The JAX cache:**
- **Key:** `jax-<deps>-<python>-<OS>-<arch>-<tier+shard>-<week>-<hash>`. The tier+shard part is `not-slow-1of4` … or `slow`.
- **Fallback:** `restore-keys` is the same key without the hash.
- **Saving:** main (push, schedule or dispatch on main) saves each part when its exact key missed.
- **Hit-rate logging:**
  - Before pytest, the job resets restored entries' access times to 1970 and touches a marker file.
  - Afterwards it counts entries restored, read (access time after the marker) and added (modified after the marker).
  - It logs the entry hit rate, read / (read + added), together with the matched key, to the log and to the step summary.
  - I simulated this logic locally on APFS with bash 3.2, and it counted correctly.

**Durations artifacts:** the weekly and dispatch 3.13 jobs upload `shard-durations-<part>`, kept for 30 days.

**`addopts`:** `-ra --tb=short --strict-config --strict-markers --durations=25 --durations-min=2`, with `-v` dropped.

## Decisions that depart from or interpret the brief

1. **Main runs the PR shards plus a separate `-m slow` job, not the full suite re-sharded.** This keeps main's per-shard cache entries identical to what PR shards restore. Otherwise, with the tier in the key, PR-tier keys would never be saved. It also makes "the full-ci label adds the slow tier" one extra job. CI's full tier is still exactly the full collection (checked above).
2. **The `restore-keys` fallback stays within the ISO week.** A cross-week prefix plus saving on an exact-key miss would carry the previous week's entries into every new save, so the cache would grow without bound and keep programs for deleted tests. The weekly run on Monday 07:23 UTC saves a fresh entry for each part, so PRs miss only between Monday 00:00 UTC and that run, or until the first main push of the week. The fallback covers runs whose installed packages differ, for example a PR that changes `uv.lock`.
3. **Only the two PR configurations use the JAX cache.** The weekly-only configurations (3.10–3.12 and 3.14 locked, latest, macOS) now compile cold. Before, they restored entries that main pushes saved. Saving 30 more parts each week (6 configurations × 5 parts) would mostly fill the 10 GB repository cache. Job timeout is 60 min.
4. **Pushes to `maint/*`** run the same jobs as main, but don't save the cache or upload coverage. **Tags** run the full matrix, as before, so `publish` is gated on everything.
5. **Coverage no longer runs on PRs**, as the brief says. Codecov will have no PR uploads, so its PR comments and status, if enabled, will report a missing head.
6. **CHANGELOG entry added.** The repository's convention covers CI and test-suite changes (see "Test suite and CI" and "Test suite audit"). The entry is a new "Sharded pull-request CI and a slow tier" section at the top of Unreleased.

## Not verifiable without a real CI run

- The `fromJSON` matrix expressions, which I checked only by parsing the YAML and the JSON literals, and that the job-level `if` and concurrency behave on `labeled` events.
- The `full-ci` label doesn't exist yet. Create it with `gh label create full-ci --description "Run the slow test tier on this pull request"`. I didn't create it, since that is a remote change.
- The lowest-dependencies configuration now runs `uv run --no-sync pytest` inside setup-uv's activated `.venv`, where it used to run bare `pytest`. The cache-key step already used `uv run --no-sync` in that job, so this should work.
- Access times on the ubuntu runner's filesystem (relatime is the default). If the runner doesn't record them, the log shows 0 entries read; the counts of restored and added entries are still right.
- Restore, fallback and save of the per-shard caches; Codecov merging the five uploads; artifact names and the jq refresh on real artifacts.
- Real shard wall times. Runners vary 2.6× (20.7–54 min for the same suite in one run), and a shard run on a cold cache will be slower.
- That a failing macOS job (`continue-on-error`) doesn't block `publish` on a tag.
- Renamed job names. Branch protection is off on main (`gh api …/protection` returns 404) and the repository has no rulesets, so no required checks need updating.

## Other notes

- Mentions of `property`/hypothesis remain in historical plan documents (`docs/plans/`, `docs/tasks/`, `.claude/docs/plans/`) and in `.claude/commands/freshstart.md`. I left them alone, since they are outside this PR's list.
- `tests/shard_durations.json` ships in the sdist, because the sdist includes `tests/`. It is about 680 KB uncompressed.
- With fewer files than shards, a shard can end up empty and pytest exits with code 5. This can't happen for the suite in CI, but it can locally on a tiny selection.
