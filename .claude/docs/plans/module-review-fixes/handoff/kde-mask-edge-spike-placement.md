# Handoff: kde-mask-edge-spike-placement

Branch `fix/kde-mask-edge-spike-placement`, worktree `.claude/worktrees/mrf-hpd`, from main 23369aa3. One commit: ce72ac37.

## What the commit changes

- `likelihoods/common/position.py`: new `place_encoding_spikes(position_time, position, spike_times, weights, environment, encoding_support)`. It returns `(entry_spike, entry_positions, entry_weights)`.
  - It starts from the old placement: positions from `get_position_at_time(..., encoding_support=...)` and weights from `support.interpolate(weights, t, fill_value=0)`.
  - If no spike's bracketing samples (from `support.event_basis`) differ in weight, it returns those arrays unchanged, which is why such fits are bit-identical.
  - Where the weights differ, the spike's own entry gets the left sample's share `(1-f)*w[left]` at `position[left]`; if the left sample has weight 0, it gets the right share at `position[right]`.
  - When both samples are weighted, a second entry gets the right share at `position[right]`. Entries are ordered by spike, stable.
  - The function is exported from `likelihoods/common`.
- `clusterless_kde.py`: the fit uses the helper. Features are expanded with `bounded_features[entry_spike]`, so `encoding_spike_waveform_features`, `encoding_positions` and `encoding_weights` stay row-aligned. The marked intensity at predict and model checking (`KDEElectrode`) read these aligned rows. The unused `interpolate_weights_at_spike_times` import is removed (other modules still use the function). Docstrings are updated.
- `sorted_spikes_kde.py`: the fit uses the same helper. The unused `get_position_at_time` import is removed. The docstring is updated.
- `CHANGELOG.md`: a "**Fixed (changes results):**" entry under Numerical fixes.
- `tests/likelihoods/test_kde_mask_edge_placement.py`: new, each test run for both fits.

## Evidence (all simulated; no real data on this machine)

Scratch: `.claude/docs/plans/module-review-fixes/scratch/kde-mask-edge-spike-placement/`. It holds `evaluate.py` with `before.npz` / `after.npz` / `evaluate_after.log`, `B1.py` (the review repro with its path check pointed at this worktree) with `B1_before.log` / `B1_after.log`, `invariants.py` / `invariants.log`, and the test logs.

Review setup: 0-200 cm, 2 cm bins, 100 cm/s triangle run, 30 Hz tracking, 80 s, regular 200 Hz train, `weights = position < 100`. Fitted intensity / true rate:

| bin | clusterless before | clusterless after | float64 new rule | sorted before | sorted after |
|---|---|---|---|---|---|
| 91 | 0.9929 | 1.0134 | 1.0134 | 0.9929 | 1.0134 |
| 95 | 0.9783 | 1.0157 | 1.0157 | 0.9783 | 1.0157 |
| 99 | 1.0135 | 0.9615 | 0.9615 | 1.0135 | 0.9615 |
| 101 | 1.0796 | 0.9195 | 0.9195 | 1.0796 | 0.9195 |
| 111 | 2.592 | 0.7380 | 0.7380 | 2.592 | 0.7380 |
| 121 | 12.50 | 0.6509 | 0.6509 | 12.50 | 0.6509 |
| 131 | 86.80 | 0.6085 | 0.6085 | 86.80 | 0.6085 |
| 151 | 6,952 | 0.5690 | 0.5690 | 6,952 | 0.5690 |
| 199 | 7.25e8 | 0.5357 | 0.5357 | 7.25e8 | 0.5357 |

- **Sorted-spikes KDE had the defect.** I checked this first. Before the change it gave exactly the clusterless numbers, matching the float64 old-rule reference to 5.9e-5.
- **Past the edge (hard criterion):** the largest value over the last bin inside goes from 7.15e8 to 0.956 for both fits.
- **Against float64:** the package matches a float64 evaluation of the new rule to 2.85e-5 relative over all 100 bins, for both fits. Before, it matched the old rule to 5.88e-5.
- **No transition (hard criterion):** weights omitted and all weights 0.5 are bit-identical to before (`np.array_equal`) for both fits.
- **Inside the mask:**

  | Distance from the edge | Largest relative change |
  |---|---|
  | more than 3 `position_std` | 8.3e-3 (bin 89) |
  | more than 4 | 4.6e-4 |
  | more than 5 | 6.7e-6 |
  | more than 6 | 0 |

  The float64 rule gives the same numbers, so this is the estimator and not float32. **The 1e-5 target is met only beyond 5 `position_std`, not beyond 3.**
- **At the edge itself:** the change is 5.1% at bin 99 (1.0135 to 0.9615) and 3.8% at bin 95. The largest error from the true rate inside the mask was 2.2% (bin 95) before and is 3.9% (bin 99) after.
- **Speed-threshold mask** (30 Hz, about 40 cm/s mean with pauses, `speed > 4`, 158 transitions): the largest relative change in fitted intensity is 8.4e-4, for both fits.
- **Detector path** (repro `B1_after.log`): `ClusterlessDecoder.fit(is_training=position < 100)` gives 0.738 at 111 cm, 0.651 at 121 and 0.569 at 151 (before: 2.59, 12.5, 6,952). The expected-count term of a spike-free 2 ms bin is now -0.41 to -0.21 nats everywhere; before, it reached -2.9e8.

## Tests added, and how each was shown to fail

1. `test_spike_shares_sit_on_their_samples_at_weight_transitions[both]`: literal expected positions, weights and feature rows on a 6-sample track. On main's fit code it failed with "shapes (5,), (6,) mismatch".
2. `test_intensity_past_a_mask_edge_matches_float64_rule[both]`: video-rate edge (12 s, 30 Hz), compared with a float64 NumPy reference of the rule at rtol 1e-4, plus the 1.1x bound. Before the fix it failed: 58/100 bins mismatched, largest relative difference 1.35e9 (`tests_before.log`, `tests_main_src.log`).
3. `test_spikes_interpolate_without_weight_transitions[omitted|all equal][both]`: the stored entries equal `np.interp` exactly. This behaviour was already right, so I proved the test can fail: I temporarily set `is_transition = right != left` (rule applied everywhere) and all 4 cases failed (`tests_rule_everywhere.log`). I restored the file, and git showed no change under src.

## Validation run last

- **Targeted and protected tests:** 432 passed (`targeted_tests.log`). This covers `tests/likelihoods/test_clusterless_kde*.py`, `test_sorted_spikes_kde.py`, the new file, `test_clusterless_weights.py`, `tests/models/test_canonical_event_ownership.py`, `test_encoding_exposure_mask.py`, `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`. The golden and compatibility tests pass untouched.
- **Wider tests:** 617 passed (`wider_tests.log`). These are the other KDE likelihood tests, `tests/model_checking`, `test_multi_environment_encoding.py`, `test_encoding_update_local_observations.py` and `test_common_package.py`.
- **Code quality:** `ruff check src/ tests/`, `ruff format --check src/ tests/` and `mypy` are clean.
- **Numerical-validation invariants** (`invariants.log`):
  - Entry weights are non-negative.
  - The per-electrode sum of entry weights equals the sum of interpolated weights to 8e-12 (mask) and 4e-10 (soft), so mean rates are preserved.
  - Intensities are finite and non-negative.
  - Feature rows equal position rows.
  - `ClusterlessDecoder` and `SortedSpikesDecoder` fit with `is_training` and decode. Posteriors on interior bins are finite, with rows summing to 1 within 5.4e-7. The 27 all-NaN columns are the non-interior bins.
  - The repo has no `property`-marked tests (0 of 7,357 selected).

## Decode path does not recompute placement

- `place_encoding_spikes` is called only in the two fit functions (grep).
- At predict, `get_position_at_time` runs only on decode spikes and decode-bin centres: `clusterless_kde.py` Local path near line 2231, and `prepare_kde_local_inputs` in `kernel_density.py`. `sorted_spikes_kde.py` no longer imports `get_position_at_time` at all.
- Both predicts read the stored `encoding_positions` / `encoding_weights` / `encoding_spike_waveform_features` / `gpi_models` / `marginal_models`.
- The stored-artifact compatibility tests (old pickles, saved models) pass unchanged.
- `base.py` mark references and `_is_group_spike` still use the interpolated spike weight. That equals the per-spike sum of the shares, so they are consistent.

## Concerns

- **EM refits.** The brief's condition is that the rule applies wherever bracketing weights differ. Posterior weights differ at almost every pair of samples, so in an EM KDE refit nearly every spike moves to its samples and, with both samples weighted, becomes two entries. Measured: 15,994 spikes gave 31,855 entries on one simulated electrode with smoothly varying weights. Marked-kernel decode work on EM-refit KDE models grows with that count. I did not time it, and I did not measure how much EM-refit intensities or posteriors move. Merging the two entries of a spike whose bracketing samples are at the same position (or in the same bin, as diffusion does) would recover some of this; that is the maintainer's choice.
- **Inside-mask target missed.** The 1e-5 target for bins more than 3 `position_std` inside the edge is not met (8.3e-3); it holds beyond 5 `position_std`. This is inherent to the rule (float64 agrees).
- **Simulated evidence only.** A before-and-after on real recordings is the maintainer's to run.

## Unrelated things noticed

- `Environment` 0-200 cm in this setup: the occupancy density sums to 0.985 over interior bins (kernel mass outside the grid). Unchanged by this task.

## Single-entry rule

Task `kde-single-entry-placement`, same branch and worktree. Three commits on top of ce72ac37; HEAD 0c6950df. Status: DONE. All numbers are from simulated data.

Scratch: `.claude/docs/plans/module-review-fixes/scratch/kde-single-entry-placement/` ("scratch" below). It holds `tree_main/` and `tree_ce72/` (`git archive` of main 23369aa3 and ce72ac37, run with `PYTHONPATH=<tree>/src`), the scripts, their logs and npz files, `revision/` (a copy of the rule change), and the commit messages.

### What each commit changes

- **429ff90e** `fix: KDE fits place a transition spike once, at its samples' share-weighted mean`
  - `place_encoding_spikes` (`likelihoods/common/position.py`) now returns `(spike_positions, spike_weights)`, one row per spike. Where the bracketing weights differ:
    - the weight is `left_share + right_share`, with `left_share = (1 - f) * w_left` and `right_share = f * w_right`;
    - the position is exactly `position[left]` if `w_right == 0`, exactly `position[right]` if `w_left == 0`, and otherwise `p_l + right_share / total * (p_r - p_l)` in raw coordinates;
    - the position is then mapped by `environment.decoding_position`, as `get_position_at_time` does after interpolating.
  - The one-sided cases use the sample's position, not the formula, which keeps every 0/1 mask bit-identical to ce72ac37. Positions are cast to float64 first; `_linear_position` casts to float64 anyway.
  - `clusterless_kde.py`: `entry_spike` and `bounded_features[entry_spike]` are gone. The feature append is back where main had it. The two predict docstrings say one row per spike again, with main's text. The `weights` parameter docstring describes the rule.
  - `sorted_spikes_kde.py`: the `_,` is dropped and the docstring describes the rule.
  - Tests: see below.
- **0d6a80c3** `docs: ...`. This commit only edits docstrings.
  - `_group_spike_mask` (`models/base.py`), the reviewer's "`_is_group_spike`": the weight is the interpolated weight, which the KDE fits form as the sum of the shares; it also says where a transition spike is placed.
  - `interpolate_weights_at_spike_times` (`common/weights.py`) is **kept**. It still has production callers: `clusterless_gmm.py:888` and `base.py` (`_group_spike_mask` and the mark references at about line 3121). The "Shared by the clusterless and sorted-spikes encoding fits" sentence is replaced by a pointer to `place_encoding_spikes`.
  - The module docstring of `model_checking/_clusterless_models.py` now says where a KDE component's position kernel is centred.
- **0c6950df** `docs: CHANGELOG ...`. The branch's entry now:
  - describes the rule, and keeps the mask-edge and inside-mask numbers, which still hold because of bit-identity;
  - adds a "Soft weights" item: the shift formula, the floors, the smooth weights, and the ramp case where the rule is less accurate than main;
  - rewrites the EM sentence with the measured cost.

### Evidence

**Hard: 0/1 weights are bit-identical to ce72ac37.**
- `snapshot.py` dumps every numeric array of every stored encoding model: KDE `samples_`/`weights_`, `encoding_positions`/`weights`/features, intensities, `mean_rates`, occupancy and so on. The fits:
  - 1-D at 30 and 29.7 Hz;
  - 2-D (80 x 40 cm, `x < 40`);
  - an L-shaped track graph with 2-D position and `linear < 150`;
  - the speed mask;
  - `ClusterlessDecoder` / `SortedSpikesDecoder` `.fit(is_training=position < 100)`;
  - `NonLocalClusterlessDetector.fit(is_training)` followed by `predict` (acausal posterior).
- `compare_snapshots.py new ce72 binary`: **227 of 227 arrays bit-identical** (dtype, shape, `np.array_equal`). The whole snapshot, 467 arrays, is identical to ce72 (`compare_snapshots.log`).
- So the branch's mask-edge numbers stand. `B1_new.log` equals `B1_ce72.log` line for line: 0.738 at 111 cm and 0.569 at 151 cm. In `floors_new.log` the peak past the edge over the last bin inside is 0.9563 (30 Hz) and 0.9665 (29.7 Hz).

**Hard: no differing bracketing weights are bit-identical to main.** For weights omitted and all 0.5 (1-D at both rates, 2-D, track graph, both decoders without `is_training`), 240 of 240 arrays are bit-identical (`compare_snapshots.py new main uniform`). Before the change the same check gave ce72 vs main 240/240, and 40 of 227 binary arrays differed, so the snapshot does discriminate.

**EM encoding refit.** The comparison note's simulation (`em_refit.py`, `em_compare.log`, `predict_memory.log`): 8 tetrodes, 13,406 spikes, 25 replay windows, 2 iterations. Compiles are `grep -c Compiling` with `JAX_LOG_COMPILES=1` over the whole run.

| | main | ce72ac37 | new |
|---|---|---|---|
| Entries per spike, 500 / 29.4 Hz tracking | 1.000 / 1.000 | 1.937 / 1.990 | **1.000 / 1.000** |
| JIT compiles, 2 iterations, 500 / 29.4 Hz | 119 / 119 | 148 / 146 | **119 / 119** |
| JIT compiles, 5 iterations, 500 Hz | 119 | 164 | **119** |
| Fresh-process predict, min s, 2 interleaved repeats, 500 Hz | 0.488, 0.497 | 0.571, 0.629 | 0.502, 0.534 |
| Same, 29.4 Hz | 0.404, 0.426 | 0.525, 0.517 | 0.414, 0.418 |
| First-predict peak RSS increase, MiB, 500 Hz | 899.8, 899.4 | 1466.9, 1467.7 | 909.8, 904.2 |
| Same, 29.4 Hz | 882.1, 885.1 | 1317.5, 1331.4 | 886.3, 881.0 |
| Acausal posterior, max abs difference from main, 500 / 29.4 Hz | 0 | 7.0e-6 / 2.65e-3 | **6.35e-6 / 2.73e-3** |

- Load average during the timing runs was 5.5. New and main have identical array shapes, so the timing gap of up to 0.04 s is most likely noise, but I did not prove that.
- No bin's most probable state changes against main.
- Under every version the posteriors are finite and their rows sum to 1 within 7.2e-7.

**Floors** (`floors_invariants.py`, 80 s run). Peak past the edge over the last bin inside, for floors 1e-3, 1e-6 and 1e-12:

| Tracking | main | ce72ac37 | new |
|---|---|---|---|
| 30 Hz | 1.52, 3.12, 11.8 | 1.064 at every floor | 1.064 at every floor |
| 29.7 Hz | 1.53, 3.06, 11.2 | 1.028 at every floor | 1.028 at every floor |

- All are within the 1.1 bound. New against ce72 differs by at most 3.3e-3 (floor 1e-3, 109 cm), 2.5e-5 (1e-6) and 2.4e-6 (1e-12) (`floors_compare.log`).
- Smooth weights `0.5 + 0.4 sin`: new against main at most 1.8e-4.

**Ramp, where the rule is weaker** (`ramp.log`, through the package). Weights fall from 1 at 100 cm to 0 at 120 cm, 30 Hz tracking:

| | Largest error inside the ramp | At 151 cm |
|---|---|---|
| new | 7.1% (at 119 cm) | 0.565 |
| main | 5.7% | 86.8 |
| ce72ac37 | 2.2% | 1.00 |

This matches the comparison note's float64 numbers to every digit shown. The CHANGELOG states it.

**Numerical-validation invariants** (`floors_new.log`, every floor and soft case, both rates):
- Every stored weight is ≥ 0.
- Weights that sum to the interpolated weight: the largest per-spike difference between stored and interpolated weight is 3.0e-8 (float32 storage), and the per-electrode sum agrees to 3.4e-10.
- Stored positions match a float64 NumPy evaluation of the rule to 2.8e-14 cm.
- Intensities are finite and positive (minimum 107 Hz), and `log_occupancy` is finite.
- Clusterless and sorted intensities are identical.
- The EM-refit posteriors are as above.

### Tests, and how each was shown to fail

All tests are in `tests/likelihoods/test_kde_mask_edge_placement.py`; the file has 16 tests.

1. **`test_transition_spikes_sit_at_the_share_weighted_mean_of_their_samples[both]`**: the literal test, renamed, since the old name described two shares on two samples.
   - Only what the rule requires changed. The 1→0.5 spike is now one entry at `(0.75*2 + 0.125*4)/0.875` = 16/7 cm with weight 0.875, both computed in float64 in the test, and the features are `[0, 1, 2, 3, 4]`.
   - On ce72's source it failed with "shapes (6,), (5,) mismatch", ACTUAL `[1, 2, 4, 4, 7, 10]` (`tests_new_vs_ce72_src.log`).
2. **`test_placement_in_decoding_coordinates[2-D|track graph]`** (new): calls the helper directly on 7 samples, one spike in each of the 1→0.5, 0.5→0, 0→0, 0→1 and 1→1 intervals.
   - The reference is a float64 NumPy evaluation of the rule. On the track graph it is linearized by hand (x on the first arm, 100 + y on the second), so it is independent of the package's linearization. The test asserts the column count, 2 or 1.
   - On ce72 it fails on the return signature, which is a trivial reason. Two named wrong changes, each reverted afterwards:
     - **Dropping `environment.decoding_position`** on the mean position fails the track graph with "value array of shape (3,2) could not be broadcast to indexing result of shape (3,1)"; 2-D passes, since its mapping is the identity (`tests_wrong_no_decoding_position.log`).
     - **The time fraction in place of the share fraction** (main's interpolation) fails both: 2 of 10 elements in 2-D, and 2.14 cm off on the track (`tests_wrong_time_fraction.log`).
3. **`test_intensity_past_a_mask_edge_matches_float64_rule[floor][both]`**: the float64 reference now uses the rule (shared with test 2), and the test is parametrized over floors 0, 1e-3, 1e-6 and 1e-12 with the 1.1 bound.
   - Floor 1e-3 failed on ce72: 8/100 bins, largest relative difference 3.3e-3.
   - Floors 1e-3, 1e-6 and 1e-12 all fail under the time-fraction wrong change (17 to 22 of 100 bins).
   - Floor 0 is bit-identical to ce72 by design; it failed on main in the earlier task.
- After each wrong change I reverted. `cmp` against `revision/position.py` and the saved diff showed the source restored, and all 16 tests passed again.
- The repo has no `property`-marked tests.

### Validation run last (HEAD 0c6950df)

- **1,029 passed** (`final_tests.log`). Every file the brief names:
  - the clusterless and sorted KDE files;
  - `test_clusterless_weights.py`;
  - `test_canonical_event_ownership.py` and `test_encoding_exposure_mask.py`;
  - `tests/model_checking`;
  - **`test_golden_regression.py` and `test_stored_artifact_compatibility.py`, unchanged and passing**.
- Also run: the other KDE likelihood files, `test_multi_environment_encoding.py`, `test_encoding_update_local_observations.py`, `test_common_package.py` and `test_clusterless_diffusion.py`.
- `ruff check src/ tests/`, `ruff format --check src/ tests/` and `mypy` are clean (`quality.log`).

### Not done

- Nothing in the brief.
- `interpolate_weights_at_spike_times` is not deleted, because it still has production callers.

### Concerns

- **Ramp weights.** The barycentric rule is less accurate than main inside a steep soft ramp (7.1% against 5.7%), and less accurate than ce72 there (2.2%). This is the cost the comparison note named. No detector path builds such weights except EM posteriors near a mask.
- **Masked EM refits.** The comparison note's masked-EM decode scores (BARYCENTRIC between GENERAL and OLD) were not re-measured here.
- **Simulated evidence only.**

### Unrelated things noticed

- None new. The far tail near 0.57 past a hard edge, and issue 231, are out of scope as the brief says.
