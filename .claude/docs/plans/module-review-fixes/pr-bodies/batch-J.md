Each detector component has its own test against an independent calculation. No test checked how a detector puts the components together. The existing detector-level tests are:

- golden regression, which compares the package with its own earlier output;
- ground-truth recovery, which is statistical with loose tolerances;
- checkpointed against dense, which compares the package with itself.

This adds `tests/models/test_detector_end_to_end_oracle.py`. It compares `predict` against a float64 NumPy/SciPy calculation on a problem small enough to write out: 6 place bins and 8 decode bins. Test files only.

## What the reference builds itself

The reference never uses the package's kernels, transition classes or fitted `state_space_`. It builds:

- **Likelihoods** from the documented definitions: Gaussian-KDE place fields with Poisson counts; the marked Poisson intensity with its Student-t mark reference (from `tests/likelihoods/_kde_reference.py`); the No-Spike rate; and the Local position kernel.
- **The joint initial distribution and transition matrix** over state bins, from the discrete matrix and the documented continuous blocks: a uniform-density random walk, a row-normalized random walk, and uniform blocks.
- **Posteriors and evidence** by a plain NumPy forward-backward. A separate test checks that forward-backward against `enumerate_reference`, which enumerates every state path.

## Coverage

These detectors are compared on the log likelihood, the smoothed, filtered and predictive posteriors, both state-probability outputs, and the marginal log likelihood:

- `NonLocalSortedSpikesDetector`, with a one-bin Local and with `local_position_std=2`;
- `NonLocalClusterlessDetector` (`clusterless_kde`), with the same two Local settings;
- `ContFragSortedSpikesClassifier`, with an asymmetric random walk.

## Results

| Detector | Log likelihood | Posteriors | Marginal log likelihood |
|---|---|---|---|
| Sorted | within 1.7e-6 nats | within 2e-6 relative | within 2e-8 relative |
| Clusterless | within 1.8e-5 nats | within 1.8e-5 relative | within 4.7e-7 relative |

The clusterless tests allow 5e-5 relative, since the KDE's float32 matrix product is accurate to about 2e-5 nats per bin. The sorted tests use 1e-5 and use under 4% of it.

## Mistakes the tests catch

Each mistake was injected into `src/` and reverted; every one fails at least one test.

| Injected mistake | Fails |
|---|---|
| Local and No-Spike likelihoods swapped | the one-bin-Local tests |
| Non-local bins reversed | all five detector tests |
| Initial conditions on the wrong states | all five detector tests |
| Discrete transitions transposed and renormalized | all five detector tests |
| ContFrag continuous block transposed and renormalized | the ContFrag test |
| Local kernel dropped | the `local_position_std=2` tests |

## Tests

- 6 tests in 3.6 s, marked `integration`.
- ruff, ruff format and mypy are clean.

## Round 2: the gaps the audit found

- **Every inference driver.** Each detector test runs four ways: dense or structured transitions, on the dense or checkpointed driver. The checkpointed runs use 3-bin chunks so replay crosses chunk boundaries. All four agree to about 1e-7.
  - Before this, the structured operator and checkpointed inference were compared only with package code: a dense reference built from the package's own transitions, and the dense driver.
  - The structured tests set the private `_DENSE_GAUSSIAN_BLOCK_BYTES` to 0, so the separable Gaussian code runs on test-sized grids.
- **More layouts:** ContFrag clusterless, NoSpikeContFrag, MultiEnvironment (two environments with different grids) and Decoder.
- **No-mean random walk** on a 2-D grid with a hole and on a Y track, against an independent Sinkhorn balancing with its own Dijkstra track distances: within 6.7e-13 and 2.9e-13 (both float64).
- **MRF likelihood in a detector:** the unpenalized full-rank fit, whose rate per bin is counts over exposure, within 2.0e-6 nats. Penalized fits keep their IRLS/REML reference tests.
- **One EM iteration against float64:** stationary (dense and structured EM) within 1.9e-8 of the closed-form M-step, covariate within 1.1e-6 of a `scipy.optimize` M-step, and encoding-refit place fields within 6.9e-7 relative.
- **Injected mistakes:** each new test fails under at least one. For example: checkpointed replay restarting each chunk from the initial distribution, the walk row-normalized instead of scaled, the track walk with equal volumes, the stationary M-step with transposed counts or no prior, the covariate M-step penalizing the intercept, and the refit weighted by the wrong state.
- 57 tests in total: 20.7 s cold, 8.2 s warm.

Still without a reference: clusterless NoSpikeContFrag, MultiEnvironment and Decoder; clusterless encoding refit; covariate transitions on the checkpointed driver; structured Gaussian blocks on 2-D grids.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
