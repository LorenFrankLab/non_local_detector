# pr-272-upkeep-merge-the-x64-fix-and-the-docs-are-pushed-d1e4

Agent report recovered from the session transcript (agent `ad1e41c7ff6068dce`). 1 message(s), 2026-11-28 21:03 to 2026-11-28 21:03 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-28 21:03 UTC)**

## PR #272 upkeep: merge, the x64 fix and the docs are pushed, but the Python 3.10 CI job still fails and I couldn't find the cause

The PR branch is now at `65c34f2a` (fast-forward from `c7c626d2`, no force-push). The x64 fix worked: the lowest-dependencies job now passes, and so does every other job except **Test Python 3.10 (ubuntu-latest)**. That job failed on all 3 attempts. GitHub kept no logs for any of them, and my attempts to reproduce it settled nothing.

### Commits
- `74eeb4c4` Merge origin/main into feat/clusterless-flow-mixture
- `5ae78e03` test: toggle x64 with precision_mode so the flow tests run on JAX 0.6
- `0d71b9d6` feat(likelihoods): warn when a multi-channel flow electrode has no noise covariance
- `65c34f2a` docs(likelihoods): note that the flow mixture's 30-iteration EM cap bound RS58 fits

### Merge
- **Conflicts:** only `CHANGELOG.md`. I kept both sides: the PR's flow-mixture section, then main's two new KDE sections.
- **Lockfile:** `uvx uv@0.13.5 lock --check` passes, so no relock was needed.
- **Main's removals:** none of the names main removed (`local_kde_log_ratio` and others) are used by the flow code.
- **Main has moved again:** it is now at `f32d8c9e`, so the PR will need another merge before it can land.

### x64 fix
- **Cause:** `jax.enable_x64` doesn't exist in JAX 0.6.2. That is the floor in `pyproject.toml` and also the newest JAX on Python 3.10.
- **Fix:** the three flow tests that used it now use the repo's own `tests.conftest.precision_mode(True)`, as other tests do.
- **Evidence:**
  - In a local Python 3.10 / JAX 0.6.2 venv built with the CONTRIBUTING recipe, all 26 flow tests pass, and the 6 fail without the fix.
  - On this Mac, NumPy 2.2.0 raises spurious "divide by zero encountered in matmul" warnings even on plain random data. Those warnings have to be ignored for the local run. CI's Linux runner, with the same versions, doesn't raise them.
  - In CI, "Test lowest supported dependencies" now passes.
- **"uv pip freeze listed no packages":** this is not a real error. It is the workflow's own script being printed in the log; that step succeeded. In the old run (46058985454), the only failures in both red jobs were the 6 `AttributeError`s.

### Documentation and the warning
- **`noise_covariances` docstring:** now says it is effectively required for multi-contact shanks. It cites RS58: +4.1 ± 1.4 nats/s over the mark GLM with defaults, against +31.6 ± 3.0 with measured noise and 3.5 cm knots (+17.5 over the mark GLM at the same knots). It also says whitening mainly helps tell components apart by their marks: without it the flow was 5.5 nats/s below the mark GLM on that part.
- **Warning threshold: more than 4 channels.** Tetrodes and stereotrodes don't warn, because the RS58 evidence is from 26–32-contact shanks and doesn't cover them. One `ParameterWarning` per fit names every such electrode that has no noise covariance.
- **New test:** electrodes with 4, 6 and 8 channels give exactly one warning naming `[1, 2]`, and no warning once covariances are passed. I checked the test fails when the warning is disabled.
- **Where else it's documented:** a CHANGELOG sub-bullet and a short note on the flow row of `docs/getting-started/core-concepts.md`.
- **`n_em_iterations` docstring:** notes that inner validation chose all 30 iterations on every RS58 electrode in every fold, so those fits are probably slightly under-converged. It says where each electrode's count is stored (`em_diagnostics["per_electrode"][e]["n_iterations"]`). The default is unchanged.

### Local tests and lint
- **Flow tests:** 83 passed across the flow-related selections in every test file that references the flow mixture.
- **Flow test file and warning categories:** 49 passed in a separate run.
- **Golden regression and warning categories:** 27 passed, golden data untouched.
- **Lint and types:** `ruff check`, `ruff format --check` and strict `mypy` are clean.

### CI on `65c34f2a` (run 46162477269)
- **Passed:** Code Quality, Python 3.11, 3.12, 3.13 (ubuntu and macOS), 3.14, latest dependencies, lowest dependencies, build.
- **Python 3.10 failed 3 times:**
  1. GitHub's message: "The hosted runner lost communication with the server" (about 89 min).
  2. "Run tests" failed after 46 min, then the job hung until the 90-minute timeout.
  3. "Run tests" was still running at the 90-minute timeout.
- **No logs:** GitHub returns "log not found" for all three, so I don't know which test was running.

What I found about the 3.10 failure:
- **It seems specific to this PR.** Over the last 25 runs, the 3.10 job passed on main and on every other branch, in 42–72 minutes. On this PR's earlier head `1a908bf6`, the job ran all its tests in 67 minutes; only the 6 x64 tests failed. The 3.10 lockfile is identical between `1a908bf6` and HEAD.
- **Version difference:** the lowest job also runs Python 3.10 / JAX 0.6.2, and it passes. It uses NumPy 2.2.0 and scikit-learn 1.6.0; the locked 3.10 job uses NumPy 2.2.6, scikit-learn 1.7.2 and SciPy 1.15.3.
- **Main suspect, not confirmed: `c7c626d2`'s `ThreadPoolExecutor`.** On macOS it leaves about 68 more lasting OS threads than `1a908bf6` (159 vs 91), but they don't grow from fit to fit. On Linux (breeze, Python 3.10 locked env), old and new heads were the same: 252 threads and about 715 MiB, flat over 10 fits. So it doesn't leak per fit.
- **My full-suite memory comparison on breeze was inconclusive.** I ran HEAD and main 95479de3, each pinned to 4 cores. Both crashed with a segfault ("LLVM compilation error: Cannot allocate memory") at the same test, about 5 GB RSS each. I think breeze's `vm.max_map_count` limit (65530, Ubuntu 22.04) caused it, so it says nothing about the PR. I removed all the diagnostic worktrees and venvs on breeze afterwards.

### Decision for you
- **Option 1:** push a temporary revert of `c7c626d2` to a test branch, to see whether 3.10 passes without it. It costs one roughly 70-minute CI run. I didn't do this, because reverting a perf commit you approved is your call.
- **Option 2:** rerun the 3.10 job and watch its live log in the browser while it runs, since GitHub isn't keeping logs from the failed attempts.

My worktree `/Users/edeno/Documents/GitHub/nld-pr272-upkeep` is still there, detached at `65c34f2a`.
