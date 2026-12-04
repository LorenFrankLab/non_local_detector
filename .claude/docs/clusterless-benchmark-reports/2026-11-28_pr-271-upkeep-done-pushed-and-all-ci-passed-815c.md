# pr-271-upkeep-done-pushed-and-all-ci-passed-815c

Agent report recovered from the session transcript (agent `a815cef721f313d29`). 1 message(s), 2026-11-28 17:38 to 2026-11-28 17:38 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-28 17:38 UTC)**

## PR #271 upkeep: done. Pushed and all CI passed.

Every CI job passed on `dc6eea7f`: Python 3.10–3.14 on ubuntu, 3.13 on macOS, lowest and latest dependencies, Code Quality, docs build and the package tests. Deploy and publish were skipped. The push to `feat/clusterless-probe-mixture` was a fast-forward from `36f6ed02`, and the remote had not moved. Nothing was merged or force-pushed, and `main` was not touched.

I worked in a new detached worktree, `/Users/edeno/Documents/GitHub/nld-pr271-upkeep`, and did not touch `.worktrees/clusterless-probe-mixture`.

### Commits
1. **`46cc10b3` Merge origin/main.** `origin/main` was `95479de3`. The only conflict was in CHANGELOG.md; I kept both sections, the probe-mixture section first. Main had removed `local_kde_log_ratio`, which the probe mixture does not import.
2. **`9be009a3` fix: refuse max_candidate_components without contact positions** (finding a).
   - The fit raises `ValidationError` when the option is set and any electrode has no `contact_positions`.
   - `ProbeMarkMixture.candidate_table` raises for a mixture fit without geometry, which covers direct predict calls. The fallback to the top-K′ components by weight is gone.
   - Two tests failed first (DID NOT RAISE). I removed the no-geometry candidate overrides from the contract test and `test_clusterless_mark_background.py`. The candidate path's unit invariance is still covered by a test that has geometry.
3. **`4fc0f17a` fix: make max_candidate_components a model parameter** (finding b).
   - The repo's contract: execution settings only control how predict runs, and the contract test requires the log likelihood to stay within rtol 1e-5 when they change. This option changes results, so I removed it from the registry's `execution_settings`.
   - The fit still records it. A detector now keeps the fitted value until the next fit; a direct predict call can still pass another value.
   - Its docstrings and the changelog now call it an approximation that is exact only when K′ ≥ K.
   - I renamed `_validate_execution_settings` to `_validate_predict_options`.
   - The failing-first test: on a detector, setting K′=1 after the fit used to move log likelihoods from about −108 to −120; now they stay identical. I added a fit-time test for invalid values, because its entry in `_INVALID_SETTINGS` had to go.
4. **`01a2226c` fix: refuse ill-conditioned noise covariances** (finding c).
   - New rule: condition number at most `MAX_NOISE_CONDITION_NUMBER = 1e6`.
   - The error suggests dropping one channel per referenced group, or adding a ridge of 1e-5 of the largest eigenvalue. Both fixes pass on the test's common-average covariance.
   - The failing-first test reproduces the review's case: a common-average covariance whose smallest eigenvalue is 9.8e-15, which passed before.
5. **`a4871dd1` fix: map ProbeGeometry shanks to electrodes by an explicit shank_order** (finding d).
   - I reproduced the bug: electrodes got shanks [0, 1, 10, 11, 2, …].
   - **Shank-mapping decision:** `ProbeGeometry` has a new field `shank_order`, the shank id of each electrode in `spike_times` order. It is required when `shank_ids` names more than one shank, so nothing is sorted. Ids must be distinct and present; shanks left out are unused.
   - `split_by_shank()` no longer takes an argument and reads the field, so there is one way to set the mapping. `model_format` saves the new field.
   - Tests cover: 12 string-id shanks with contacts interleaved across shanks; refusal with no order, a duplicate id or an unknown id; and a two-shank detector with order ["10", "2"] that fits and round-trips through `.nld`. I checked that the round-trip test fails if the field is not registered.
6. **`ef903730` feat: warn when a many-channel electrode has no measured noise covariance** (finding f).
   - One `ParameterWarning` per fit call, naming every electrode with more than 4 channels and no `noise_covariances`. It is raised before the inner-validation runs, so it does not repeat per fold.
   - **Why more than 4 channels:** on tetrodes every component's full covariance already spans all channels, and on j16 the fit matched the mark GLM (87.3 vs 87.3 nats/s). RS58 lost 4.0 nats/s without measured noise and gained 10.9–20.7 with it.
   - Tests check exactly one warning for a two-electrode fit with validation, and no warning with a covariance or on 4 channels (checked with the warning turned into an error).
   - Other tests in the probe-mixture module filter this one message, with a comment giving the reason.
7. **`dc6eea7f` docs: describe the probe mixture's options as they behave** (finding e, plus the radius evidence).
   - **`covariance_rank`:** I fixed the docstring, not the behavior. An integer ≥ |S_k| keeps the factor-analysis floor Σ_k ≥ Ψ; `None` is an unconstrained full covariance. They agree only when every component spans every channel. Changing the behavior would change default fits: on a single-column probe the default 3×-pitch support has 4 contacts at the ends, so the default rank 4 already reaches |S_k| there.
   - `n_mark_components` is not an upper bound when tiling forces one component per tile.
   - `em_validation_blocks=1`, or too little exposure for 2 blocks, runs all iterations with no early stopping.
   - `tail_df` is marked experimental, with the −7.2 and −2.6 nats/s results; the docstring also says a finite scale mixture has Gaussian far tails.
   - `contact_positions` and `neighborhood_radius` now carry the RS58 evidence: +9.8 nats/s for full support; a 130 µm radius recovered about half of that. No numerical defaults changed.
   - The tutorial's likelihood table has a probe-mixture row, and `likelihood_mark_calibration.md` lists it as unsupported by model checking. `core-concepts.md` and the README already listed it.

### Why 1e6 for the noise conditioning check
- Real single-reference RS58 covariances have condition numbers of 127–874, so 1e6 leaves about 1000× headroom.
- I simulated 31 channels of 8 µV single-reference noise, made it common-average and regularized it to set condition numbers, with 150 µV spikes. Rounding the marks to float32 moved the whitened Gaussian log density per spike by:

| Condition number | Median (nats) | Max (nats) |
|---|---|---|
| 1e3 | 2.0e-6 | 2.4e-5 |
| 1e6 | 4.6e-5 | 6.9e-4 |
| 1e8 | 4.5e-4 | 9.3e-3 |
| 1e14 | 0.56 | 16 |

- At 1e6 the error stays within a few times the float32 kernel's own error (8e-5 nats, from the review). The review's suggested 1e8 already gives worst spikes ten times that.
- The script is `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/cond_sweep.py`.

### Not fixed, and why
These review findings were outside your list: peak routing that uses the baseline median (#5), the inflated shared off-support Ψ with geometry (#6), the `tail_df` quadrature, the duplicated `prepare_rate_map_basis`, and a model-checking adapter. I changed no defaults (radius, EM iterations, knot spacing). There are no regression tests for the pure docstring fixes in commit 7, since a docstring change has no failing test to write.

### Local verification (one pytest process at a time)
- Probe-mixture, contract, golden-regression, mark-background and warning-category tests: 258 passed.
- Every test across `tests/` matching `-k probe`, which includes the model_format probe scenarios: 217 passed.
- The golden regression tests pass unchanged.
- ruff check, ruff format --check, and strict mypy (95 source files) are all clean.
