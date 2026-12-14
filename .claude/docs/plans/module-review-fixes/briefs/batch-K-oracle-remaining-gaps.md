# K: Close the remaining oracle-test gaps

Branch: `test/oracle-remaining-gaps` (fresh from `origin/main`, which is at d6dbf6db or later)

Read `briefs/batch-2026-11-30-shared.md` first; it binds this task. Its rule that a pure refactor must be bitwise identical doesn't apply here, because this task doesn't touch `src/`.

## Background
#296 added float64 oracle tests that compare whole detectors against an independent reference:
- `tests/models/test_detector_end_to_end_oracle.py`;
- `tests/models/_detector_reference.py`;
- `tests/models/test_em_reference.py`;
- `tests/transitions/test_random_walk_uniform_density.py`;
- `tests/likelihoods/_kde_reference.py` (the clusterless KDE reference).

Every detector test runs in four modes: `dense`, `dense-checkpointed`, `structured` and `structured-checkpointed`. The structured modes monkeypatch `transition_operators._DENSE_GAUSSIAN_BLOCK_BYTES` to 0, so that the separable Gaussian products actually run. Read those files first; they are the pattern to follow.

The report for that work, `handoff/batch-J-report.md` in the main checkout at `/Users/edeno/Documents/GitHub/non_local_detector/.claude/docs/plans/module-review-fixes/`, lists these as still open. Its "Round 2" section explains how the existing tests are built.

## Goal
Give each remaining component a test against an independent float64 calculation. "Independent" means NumPy or SciPy code written from the documented definition, path enumeration, or a closed form. It never means the package's own kernels, transition classes or `state_space_`.

1. **Clusterless layouts:**
   - `NoSpikeContFragClusterlessClassifier`;
   - `MultiEnvironmentClusterlessClassifier`;
   - `ClusterlessDecoder`.

   Use `clusterless_kde`, in all four modes, in the same frame as the sorted versions already in `test_detector_end_to_end_oracle.py`. For MultiEnvironment, follow the documented rule for how clusterless spikes near an environment switch are assigned to an environment's encoding. If the docs and the code disagree, stop and report.
2. **Clusterless encoding refit:** one EM iteration with `clusterless_kde`. Check that the refit encoding model equals the clusterless KDE weighted by the Local state's smoothed posterior, as the docs define it, in the style of `test_em_reference.py::test_encoding_refit_is_the_local_posterior_weighted_kde`. Pay attention to where the weights are evaluated: the spike times or the bins.
3. **Covariate transitions on the checkpointed driver:** a detector `predict` with covariate-dependent discrete transitions, such as `DiscreteNonStationaryCustom` with known coefficients, run in the `dense-checkpointed` and `structured-checkpointed` modes. Compare it against a reference that applies a per-time-bin transition matrix. The chunks must cross covariate changes.
4. **Structured Gaussian blocks on a 2-D grid**, and on a track graph if it's cheap. Check the fused or structured operator's forward and backward products, or a whole small detector, against an `np.block` / Sinkhorn reference built independently. Use a small 2-D environment that has at least one interior hole or masked bin. Force the separable path the same way the existing tests do.
5. **Clusterless diffusion hand reference:** it currently uses the package's own heat kernel. Replace that with an independent construction, such as `scipy.linalg.expm` of a Laplacian you build from the documented definition. If the kernel cannot be rebuilt without copying package code, say so in the report and leave it alone.

## Done when
- Each item has a test, or the report says why it can't have one.
- Each new test fails when you temporarily inject a relevant composition or definition mistake into `src/`, then revert it. Inject at least one mistake per item, and list each mistake and the test that caught it. Confirm that `git status` shows `src/` clean afterwards.
- The new tests pass, and the existing tests in the files you touch still pass.

## Fixed constraints
- **Test-only:** no changes to `src/`. Extend the existing reference helpers rather than writing new ones alongside them. Copying package code into a test does not make an oracle.
- **Tolerances:** reuse the existing sorted and clusterless tolerances in these files, with their stated justification. A new tolerance needs a comment justifying it from float32 rounding. Never loosen one to make a test pass. If the package and the reference disagree beyond rounding, stop and report it as a possible bug, with numbers.
- **Speed:** each test should take under about 2 s cold. Report the total runtime of the touched files, both with `NLD_TEST_JAX_CACHE=0` and with the cache warm.
- **Markers:** follow the existing markers in these files.
- **Memory:** keep each pytest process under about 6 GB. Run only the touched test files, never the full suite.

## Validation
- The touched test files pass.
- These are clean: `uv run --no-sync ruff check src/ tests/`, `uv run --no-sync ruff format --check src/ tests/` and `uv run --no-sync mypy`.
- Report a numbers table like the one in batch-J-report: the max abs Δ log likelihood, the max relative posterior error, the marginal log likelihood relative error, and the share of the tolerance used.

## Report
Write the report to `.claude/docs/plans/module-review-fixes/handoff/batch-K-report.md` inside your worktree; the orchestrator copies it out. Use the shared brief's report contract, plus the injected-mistakes table and the numbers table.
