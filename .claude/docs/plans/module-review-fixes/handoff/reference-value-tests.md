# Handoff: reference-value-tests

Branch `test/reference-values` in worktree `.claude/worktrees/mrf-tests`, 8 commits on `main` (23369aa3), HEAD `f13bf8d7`. Tests and CHANGELOG only. `git diff main -- src/` is empty and the worktree is clean.

Package path checked: `.../worktrees/mrf-tests/src/non_local_detector/__init__.py`.

## Reproduction first

I copied the review scripts to `scratch/reference-value-tests/`, pointed their path assertions at the worktree, and ran them before writing any test. All matched the report:
- likelihoods-sorted.E2 `reference`: max abs difference 1.032e-04, minimiser 2.5484 (float64) against 2.5488.
- clusterless-gmm-glm.E3: 3.84e-07 and 6.38e-07 relative.
- clusterless-gmm-glm.E4: 2.9e-15 against SciPy. Dropping the weights moved it by 0.41, dropping the log-determinant by 0.15.
- model-checking.E3: KDE 1e-06, diffusion 2.04e-08, and 0.0179 with the intensity times 1.05.
- analysis-viz-sim-misc.E3: PASS on all three cases.
- transitions.E2 and models-detectors.E2 have no scripts. I measured those directly; numbers are below.

## Commits

Each wrong change was a temporary edit to the worktree's `src`. I applied one at a time, then restored the file from a scratch copy and checked that `git status` showed nothing under `src/`.

| Commit | Test(s) | Passes now, observed | Tolerance | Wrong change, failure |
|---|---|---|---|---|
| 8f025440 | `test_continuous_transitions.py::test_random_walk_direction_allows_the_steps_toward_or_away_from_the_center[inward/outward]` | 5-bin line (centres 1..9 cm, centre bin 2); `transition > 0` equals a literal 5x5 mask | exact | `greater_equal` and `less_equal` swapped: both fail, "Mismatched elements: 16 / 25" |
| 0f5d73fe | `test_local_position_std.py::TestComputeLocalPositionKernel::test_gaussian_kernel_falls_off_as_a_gaussian_of_graph_distance`, `test_non_local_penalty_topology.py::TestNonLocalPenaltyTopology::test_penalty_is_a_gaussian_of_graph_distance` | two-arm track, animal at 27.5, sigma 8: 2.4e-7 for both | atol 3e-6 | 0.5 dropped from the kernel: fails, max abs difference 4.88. -0.25 in the penalty: fails, 2.43. Each run on its own. |
| 0c7bb128 | `test_sorted_spikes_mrf.py::test_reml_objective_and_selected_penalty_match_a_float64_reference` | score at log(lambda) = -4, 2, 6, 10: 3.1e-5 (scores up to 579; 1.0e-4 over the review's -8..20 grid). Selected log(lambda): 4.4e-4 (2.54885 against 2.54840) | score atol 1e-3; log(lambda) atol 5e-3 (the search's xatol is 1e-3) | rank term dropped: fails, scores off by up to 120 (-60.55 against -12.55, ...) |
| afca36e7 | `test_gmm_numerical_hardening.py`: `"full"` added to `test_covariance_updates_are_exact_for_tight_distant_components` and `test_covariance_updates_match_centered_reference`; new `test_weighted_full_covariance_m_step_matches_float64_reference[0.0/1000.0]` | weighted case: 3.8e-7 and 6.6e-7, relative to the largest entry. The existing cases pass at their existing rtol/atol | 5e-6 x max abs reference | diagonal-only `per_component`: all 5 new cases fail (max abs difference 1.4e-3, 2, 2, 2.09, 3.2e5) |
| 20fdde3e | `test_clusterless_mark_glm.py::test_responsibilities_of_overlapping_components_match_scipy` | 2.9e-15. The test also checks there is overlap: 43% of marks have both responsibilities above 0.1 | atol 3e-14 | weights dropped: fails, 0.408. Log-determinant dropped: fails, 0.154 |
| 370c7117 | `test_marked_point_process_gof.py::test_ircm_rescaled_intervals_equal_the_integrated_ground_intensity[kde/diffusion]` (unit, on the module's `fitted` fixture) | KDE 6.8e-6, diffusion 1.4e-8 | KDE atol 7e-5, diffusion 1.5e-7 | `KDEElectrode.ground_intensity` times 1.05: KDE case fails, 0.0179. `DiffusionElectrode.ground_intensity` times 1.05: diffusion case fails, 0.0179 |
| f8122232 | `test_figurl_2D_overflow_guard.py::test_decoded_data_is_the_sparse_encoding_of_the_posterior`, `::test_decoded_data_spans_an_exact_multiple_of_the_frame_chunk` (100,000 frames, 0.06 s); `test_figurl_1D_states.py::test_decode_view_is_the_sparse_encoding_of_the_posterior` | equal to `np.nonzero` | exact | x and y swapped in `memo_linearize`: both 2-D tests fail (13 of 18 and 49,840 of 100,000 entries differ). Extra check: `side="right"` in the 1-D `searchsorted` fails the 1-D test (9 of 9) |
| f13bf8d7 | CHANGELOG entry under Unreleased, "Test suite audit" | | | |

None of the tests is marked `slow`. The new ones run in at most 0.8 s each. The IRCM case also needs the module's existing fits, which take about 1.3 s to set up and are shared with the other tests in that file.

## Validation (last run)

- All 9 touched test files together: 396 passed in 39 s.
- `uv run --no-sync ruff check src/` and `ruff format --check src/` pass, and ruff passes on the touched test files.
- `git diff main -- src/` is empty.

## Choices the reviewer should check

- **REML helper.** The MRF fixture of `test_reml_recovers_smooth_field` is now a helper, `_smooth_field_problem()`, shared with the new test. That test's body and assertions are unchanged.
- **REML reference.** The float64 reference reuses the file's existing `reference_fit_one_neuron` (Newton/IRLS with Cholesky) and adds `slogdet`. The rank is the literal `rank - 1`: a connected path graph has one zero eigenvalue. I did not call `_penalty_rank` here.
- **REML score tolerance.** The 1e-3 score tolerance is ten times the brief's 1.0e-4, which is about 30 times the 3.1e-5 I measured on these four points. I left that headroom for float32 rounding differences on CI (x86, JAX 0.12) against local arm64 (JAX 0.9). The rank-term mutation moves the score by 24 to 120.
- **IRCM KDE number.** On this file's 400 s fit the KDE difference is 6.8e-6, against 1e-6 in the review's script, which used a smaller 60 s fit. The tolerance is set from 6.8e-6. It is float32 KDE against float64.
- **1-D figurl data.** I set one frame of the 1-D posterior to zero on purpose (`probs[2] = 0.0`). With seed 0 no frame was empty, and the frame-bounds check needs an empty frame.
- **1-D figurl stub.** The 1-D stub's `_Recorder` throws away the view's arguments. The new test monkeypatches `DecodedLinearPositionData` on the stub module with a class that keeps them, and leaves the shared helper alone.
- **GMM rng.** In the GMM weighted test each offset starts the rng from seed 0. The script ran the offsets on one rng in sequence, so the offset-1e3 data differ from the script's. That is why the observed number is 6.6e-7 here and 6.4e-7 in the review.

## Not done / concerns

- Nothing in the brief is left undone.
- The tolerances were measured on macOS arm64 CPU only. If CI's float32 rounding differs by more than about 10 times, a test could fail there. If one does, compare the new observed number with the comment before changing anything.
- Unrelated problems noticed: none beyond what the review already lists.

Scratch scripts, with the review scripts adjusted to the worktree: `.claude/docs/plans/module-review-fixes/scratch/reference-value-tests/`. That folder also holds the `*.orig` copies of the source files I used to restore each temporary mutation.
