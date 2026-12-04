# this-is-case-2-from-your-note-the-cause-is-suite-wide-gr-bcb4

Agent report recovered from the session transcript (agent `abcb4952391eac048`). 1 message(s), 2026-11-29 18:00 to 2026-11-29 18:00 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-29 18:00 UTC)**

## Summary
This is case (2) from your note. The cause is suite-wide growth of JAX's in-memory caches. #272's own code is not the cause, and c7c626d2 (the concurrent initial fits) adds no measurable memory. So I pushed no fix for the hang. I pushed only the main merge, and the Python 3.10 job still fails on it, as it does on main. It should pass once the other session's `fix/test-jax-cache-growth` hook reaches main. I reverted my local copy of that same hook; I never edited `tests/conftest.py` or the workflow.

## Evidence

**CI: the failure is not specific to #272**
- Since about 2026-11-28 20:00 UTC, the JAX 0.6.2 jobs (Python 3.10 and lowest-deps) fail on main itself, and on several branches:
  - f8900c55 lowest: exit 137 (SIGKILL) at 41%.
  - c3c8ab72 lowest: exit 137. c3c8ab72 3.10: exit 143 plus "runner has received a shutdown signal".
  - 4b71e930 (current main), 3.10 and lowest: "shutdown signal" at 86%.
  - 0bd0a7f2, both jobs: hit the 95-minute timeout.
- Before then, 3.10 on main took 50–72 min. At 1a908bf6 the PR's 3.10 job took 67 min. The extra tests in 65c34f2a (the six x64 flow tests now run, plus main's KDE work) are enough to tip it over.

**breeze, CI's 3.10 lock (JAX 0.6.2, NumPy 2.2.6, scikit-learn 1.7.2), 4 cores**
- Nothing in the suite frees compiled programs. By 13% of the suite, pytest held 5.5 GB RSS and 65,027 memory mappings.
- At that point XLA segfaults while compiling `test_clusterless_ragged_chunks_match_unchunked`, because breeze's `vm.max_map_count` is 65,530. This is the crash issue #284 describes. It happens on head, on main and on 1a908bf6, with JAX 0.9 / Python 3.11 too (there it aborts in the same file), and with or without the CPU or memory cap.
  - CI runners evidently allow more mappings, so there the same growth ends in an out-of-memory kill instead.
- `tests/likelihoods` alone (2,276 tests), in one process:

| | Peak RSS | Wall time |
|---|---|---|
| No clearing | 5.64 GB | 37:20 |
| `jax.clear_caches()` + `gc.collect()` at each module boundary | 3.37 GB | 35:48 |

  That hook is the same one as on `fix/test-jax-cache-growth`, and it is not slower.
- Over the first 56% of the suite (141 modules), test modules created about 405,000 mappings in total. `test_clusterless_flow_mixture` made about 10,000 of them (3%). The largest were `test_chunk_boundary_edge_cases` (29k), `model_format/test_round_trip` (18k) and `test_scenarios` (17k).
- Without clearing, the flow module kept 0.55 GB. That is in line with `test_clusterless_diffusion` (0.60 GB) and `test_clusterless_gmm_padding` (0.48 GB).

**c7c626d2 is not the cause**
- I ran the flow tests (49 tests across 4 files) on head and on a copy with `max_workers=1`, two alternating rounds:

| | Peak RSS (round 1, round 2) | Wall time (round 1, round 2) |
|---|---|---|
| Concurrent (head) | 3.32, 3.20 GB | 369, 409 s |
| Serial | 3.30, 3.27 GB | 388, 421 s |

- A stress test of 1,358 rounds of 5 concurrent `fit_mark_mixture` calls showed no hang and flat RSS (about 313 MiB).
- So I kept the speedup.

**One caveat for the other session**
- Even with per-module clearing, `tests/models/test_checkpointed_em.py` on its own reached 63,486 mappings and 3.8 GB on breeze, then segfaulted there.
- On a 16 GB runner that peak is probably fine, but clearing after each test (as their message described, rather than at module boundaries as their branch does now) would be safer for that file.

## Merge
- Commit `c0c7fe8b`: merge of `origin/main` (4b71e930) into `feat/clusterless-flow-mixture`, pushed without force (65c34f2a..c0c7fe8b).
- The only conflict was `CHANGELOG.md`, where both sides added sections at the top of [Unreleased]. I kept both, the flow section first.
- Before pushing: ruff check and format check are clean, and strict mypy is clean. 336 targeted tests pass locally: flow, algorithm contract, row-slice, mark background, stored-artifact and golden.

## CI on c0c7fe8b (run 46283871187)

| Job | Result |
|---|---|
| Code Quality | passed |
| 3.11 / 3.12 / 3.13 (ubuntu) | passed |
| 3.13 (macOS) | passed |
| 3.14 | passed |
| latest dependencies | passed |
| lowest supported dependencies | failed at 87 min: "The hosted runner lost communication with the server … starves it for CPU/Memory" |
| Python 3.10 (ubuntu) | cancelled at the 95-min limit |
| build, test-package, publish | skipped |

The two failures are the same out-of-memory symptom as on main. The next step is to land `fix/test-jax-cache-growth` on main and merge main into #272 again.

## Clean-up
- I removed my breeze worktrees (`nld-py310-hang`, `-main`, `-1a9`, `-serial`); I used CPUs only, no GPUs.
- The logs are in /private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/py310/breeze_logs/:
  - `ab0.*` and `ab1.*`: likelihoods without and with clearing.
  - `cm310.mods`: memory and mapping counts at each module boundary.
  - `h310m2.mem`: the mapping count climbing to the breeze crash.
  - `flow_ab.txt`: the concurrent-vs-serial comparison.
- The local worktree `/Users/edeno/Documents/GitHub/non_local_detector/.worktrees/clusterless-flow-mixture` is clean, at c0c7fe8b.
