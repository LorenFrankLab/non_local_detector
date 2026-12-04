# review-of-pr-271-head-36f6ed02-glm-helpers-probe-geometr-075e

Agent report recovered from the session transcript (agent `a075e745f0955342f`). 1 message(s), 2026-11-27 20:11 to 2026-11-27 20:11 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-27 20:11 UTC)**

## Review of PR #271 (head 36f6ed02): GLM helpers, probe_geometry, integration, tests, docs

I covered my assigned scope and stayed out of the mixture math, EM and density kernels. Every number below came from running code unless I mark it "inferred". Scripts are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/agentB/` (I refer to them by file name below). For the main-branch comparison I ran origin/main (ccb6e343) through the PR venv with `PYTHONPATH` pointed at a main checkout. uv.lock is unchanged, and I checked `__file__` for each run. I removed that worktree afterwards, and the PR tree is clean.

### Findings

**1. Important (wrong numbers on plausible input). A singular noise covariance passes validation and wrecks the log likelihood.** Confirmed by running.
- **Where:** `probe_geometry.py:153-161`. `validate_noise_covariance` only requires `min(eigvalsh) > 0.0`, with no tolerance relative to the largest eigenvalue.
- **Scenario:** a covariance estimated from common-average-referenced (CAR) data is exactly singular.
  - Its smallest eigenvalue is 7.1e-15 against a largest of 2.6e1 (condition number 3.7e15), and it is accepted.
  - The whitener `W` then has max |W| = 1.1e6.
  - The same CAR test gives smallest eigenvalue 3.2e-16 and is also accepted.
- **Measured effect** (8 channels, `predict_clusterless_probe_mixture_log_likelihood`):
  - Casting the marks to float32 changes the per-bin LL by up to **21.6 nats**.
  - Adding 1e-6 to every channel changes it by **52.5 nats**.
  - The same data without CAR: both changes are 7.6e-6 nats.
- **Fix:** reject, or floor, eigenvalues below about `C·eps·λmax`.
- **Reproducer:** `car.py`. Small-scale checks are in `geom_edges.py`.

**2. Important (silent wrong whitening). `ProbeGeometry` maps shanks to electrodes in `np.unique` sort order, and nothing documents that.** Confirmed by running.
- **Where:** `probe_geometry.py:265-268` and `resolve_probe_geometry:313-322`.
- **Problem:** electrode `i` gets the `i`-th sorted shank id. The only check is channel count, and that passes whenever shanks have equal channel counts.
- **Scenario:** shank ids "0" to "11" as strings (the usual SpikeInterface annotation). Electrodes 2 and 3 get the noise covariance and positions of shanks "10" and "11". The variances used per electrode come out as `[1, 2, 11, 12, 3, …]`.
- **Impact:** without a noise covariance this is usually harmless, because the relative shank layouts are identical. With noise covariances, every electrode from 2 on gets another shank's whitener.
- **Also:** contacts within a shank keep their global order, and each electrode's feature columns must follow that order. The fit docstring (`clusterless_probe_mixture.py:2382`) says neither thing.

**3. Important, but a maintainer decision (contract). `max_candidate_components` is registered as an execution setting even though it changes results.**
- **Where:** `likelihoods/__init__.py:377-389`.
- **Contract:** CONTRIBUTING says execution settings "only control how predict runs". `test_algorithm_contract.py:553` asserts that changing them leaves the LL equal within rtol 1e-5. The PR's test value of 64 is at least K, so it never prunes.
- **Measured, NonLocalClusterlessDetector without geometry:** setting it to 2 after fitting changes the posterior by up to **1.0**. Setting it to 10000 or more changes it by 3e-7.
- **Measured, 32-channel geometry recording (K=7):** k=1 gives max |dLL| = 81 nats and 92.4% MAP agreement. k=2 or more matches to 3e-5.
- **Consequence:** a user, or a Spyglass parameter row, can change decoded results without refitting, and nothing records it. Either document it as an approximation knob that is excepted from the contract, or make it a fit parameter.
- **Reproducers:** `e2e.py`, `cand.py`.

**4. Nit (test claims more than it checks).** `test_clusterless_probe_mixture.py:~627` (inside `test_dense_32ch_shank_decodes_and_candidate_lut_matches_all_k`). The comment says the pruned lookup table "produces finite, accurate" scores, but the test only asserts finite values and shape.

**5. Nit (test gap).** `test_canonical_event_ownership.py:287` skips the probe mixture and points to "dedicated tests check zero weights against a subset fit". That test (`test_binary_weights_match_hard_subset_fit`, line 866) removes the spikes in the zero-weight half from both fits. So it cannot catch a regression that ignores weights for spikes. The implementation itself is correct: with all 216 spikes and binary weights, `mean_rates` is 16.833334 against 16.833334 for the subset fit, and the summed ground-process intensity differs by exactly 0 (`weights.py`).

**6. Nit (duplicated code; your CLAUDE.md asks for no parallel implementations).** `prepare_rate_map_basis` (`sorted_spikes_glm.py:1712-1870`) re-implements the basis construction in `fit_rate_maps` and the body of `_aggregate_by_position_cell` instead of `fit_rate_maps` calling it. Today the outputs are array-equal, and the PR's test checks that, but the two copies can drift apart.

**7. Nit (persistence).** The `ProbeMarkMixture` codec (`_builtins.py:237`) gives `tail_df` no default. A `.nld` file written by a PR commit before d402f7be would raise `DataError` on load (`_registry.read_fields`). This is inferred from reading. It only affects unmerged files, because the type is not on main.

**8. Nit (docs).**
- The algorithm table in `docs/tutorials/06_choosing_and_checking_models.py:174` and `docs/likelihood_mark_calibration.md:64` ("clusterless_mark_glm is not supported") were not updated.
- The fit docstring calls `n_mark_components` an "upper bound", but there is at least 1 component per tile. With the default radius, a Neuropixels-1.0-like 384-contact shank gives **48 tiles**, so K is at least 48 against the default of 32, at only about 1 component per tile.

**9. Nit (geometry).** When the 16-channel cap falls inside a group of equidistant contacts, ties are broken by contact index (`probe_geometry.py:436`). On a 6×6 grid at 20 µm, contact 14 keeps 16 of the 27 contacts in its radius, so the support leans toward lower-index contacts.

### Verified correct

- **Default behaviour is bit-identical to main** (`bitident.py`). `np.array_equal` is True on all 12 arrays:
  - raw `fit_poisson_regressions` at penalties 1e-7 and 0.1, with a zero-spike cell included;
  - sorted GLM detector coefficients (8×22), posterior (6000×156) and marginal LL;
  - clusterless_mark_glm rate coefficients, log rate maps, mean rates, summed ground-process intensity and posterior (23333×88).
- **The warm-start fix (86bcdbd1) is general, not tuned to its test.**
  - It falls back to the intercept-only cold start only when that is strictly better, so the objective still never increases.
  - When a whole cell sits at the rate floor and has spikes, the cold start is always better, so it always triggers.
  - A cell floored only in one region escapes through the penalty term's Newton step.
  - I could not build a trap: every floored warm start I tried, partial or full, at penalties from 1e-7 to the prior-derived 0.093, ended exactly equal to the cold fit (`warmcold.py`, `trap.py`).
  - Mutation test: with the fix disabled, `test_warm_start_recovers_rate_after_silent_cell_gains_spikes` fails and the other two tests pass.
- **Warm and cold fits reach the same optimum.**
  - From random perturbations with the penalty at 1 or more: max |warm−cold| is 1.1e-5.
  - At penalty 1e-7, coefficients differ by up to 83 but the objective differs by only 4e-3 nats. Those directions are unidentified because the data have zero counts there.
  - In an EM-like run with capped steps, the gap per iteration is up to 7.8 nats at 1 step and 0.8 at 2 steps (expected for this kind of EM). It drops to about 1e-6 once the final iteration solves fully.
- **No recompilation from EM length.** Counting backend compiles during probe-mixture fits: 2 iterations, then 2 again, then 12 iterations gave 36, 0 and 0 compiles. With validation blocks: 57, then 0. `max_steps` is a Python loop, not a static jit argument (`compiles.py`).
- **ZCA whitener** (`geom_edges.py`):
  - `W` is exactly symmetric.
  - |WΣWᵀ − I| is 2e-16, 4e-14, 2e-10 and 2e-4 at condition numbers 1, 1e3, 1e8 and 1e14.
  - It permutes along with the channels (error 6e-16).
  - The same stored whitener is applied to the raw (N, C) marks as `marks @ W` (correct, since `W` is symmetric) in initialization (line 785), the EM E-step (1979), validation (2160) and predict (3309).
- **Neighborhoods:**
  - Positions given as (n, 1) and (n, 2) give identical neighborhoods.
  - A single contact gives radius 0 and a neighborhood of 1.
  - All-coincident contacts, or a pitch median of 0, give radius inf, capped at 16.
  - Duplicate contacts and uneven pitch (isolated contacts get singleton neighborhoods) work.
  - Invalid values of the radius and cap are rejected.
  - Tiles always partition the contacts, and each support contains its tile.
- **End to end** (`e2e.py`, `em.py`), for ClusterlessDecoder and NonLocalClusterlessDetector, each with no geometry, line geometry, two-shank ProbeGeometry with a covariance, and `tail_df=5`:
  - posteriors are finite and sum to 1 within 6e-7;
  - `return_outputs="all"` works;
  - save → load → predict is array-equal on every output, and so is pickle → predict;
  - `estimate_parameters(estimate_encoding_model=True, max_iter=3)` runs, and the marginal LL rises monotonically (−32346 → −32100).
- **Registry contract:** fit, predict, TypedDict, execution settings, `mark_reference_scale`, the model-checking "unsupported" path, test helpers, `_builtins`, README and core-concepts are all present.
- **Tests:**
  - The targeted run (`test_clusterless_probe_mixture`, `test_sorted_spikes_glm`, `test_algorithm_selection`) gave **132 passed in 40 s**.
  - The probe-related tests in the other edited files gave **44 passed** (mark background β·q, algorithm contract, model-checking GOF, open-field persistence, ground truth, canonical event ownership). `test_warning_categories` gave 23 passed.
- **No existing test was weakened:**
  - The `test_algorithm_selection` parametrization now uses `sorted(_PRE_ALGORITHM_ENCODING_KEYS)`, which is exactly the 8 previous algorithms, so their coverage is unchanged.
  - The other edits add parameters or entries. The ground-truth tolerance of 0.75 is a new entry equal to the mark GLM's.
- **CHANGELOG defaults match the code:** 3× pitch, a cap of 16, rank 4, 100 / 4 / 5 for `n_em_iterations` / `em_validation_blocks` / `em_patience`, `tail_df` above 3, and 5 quadrature points.

### Not checked

- Whether the β·q unit-change test holds on the whitened path or with `tail_df`. `_transform_probe_mixture` asserts there is no whitener and omits `tail_df`.
- Spyglass storage of a `ProbeGeometry` inside parameter rows.
- GPU and x86 behaviour.
- Real high-density recordings.
- How often floor-bound cells occur in real probe-mixture EM runs.
