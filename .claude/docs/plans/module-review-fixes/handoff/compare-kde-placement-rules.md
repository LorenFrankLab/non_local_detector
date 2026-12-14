# Handoff: compare-kde-placement-rules (diagnosis, no code change)

Status: **NEEDS_DECISION**. I edited no tracked file and made no commits. Both worktrees are clean: mrf-hpd is at ce72ac37, and mrf-detector's likelihood code still matches 23369aa3.

Every number below is from **simulated data**. The scripts, logs and npz files are in `.claude/docs/plans/module-review-fixes/scratch/compare-kde-placement-rules/` ("scratch" below).

## Recommendation

**Use BARYCENTRIC**: one entry per spike, at the weighted mean of the two bracketing sample positions with weights `(1-f)*w_L` and `f*w_R`, carrying the interpolated weight.

What decides it:
- **Every 0/1 mask is bit-identical to GENERAL.** This covers `is_training`, encoding groups, environment labels, speed thresholds and plain `detector.fit`, so every detector path without EM encoding refits gets the branch's fix unchanged. It holds in 1-D at 30 and 29.7 Hz, in 2-D, on a track graph, for the speed mask, and through `NonLocalClusterlessDetector.fit(is_training=...)`.
- **Floor weights** give the same bound as GENERAL, and the intensities differ by at most 0.33%.
- **EM encoding refits** (opt-in, `estimate_encoding_model=False` by default) cost what OLD costs. GENERAL doubles the entries, adds 17 to 30% predict time and 446 to 574 MiB, and recompiles on every refit. Posteriors move from OLD as much as under GENERAL.
- **What it gives up:** where both bracketing weights are positive and fall steeply, GENERAL is more accurate. See "Where BARYCENTRIC loses" below.

## 1. The exposure convention, and what it implies

**The convention is the hat basis (trapezoid).**
- `EncodingSupport.exposure` is the integral of each sample's linear-interpolation basis over the support (`encoding_time.py:213-230`).
- On irregular times `[0, .1, .25, .3, .6, .65, 1]` the package gives `[.05, .125, .1, .175, .175, .2, .175]`. That equals `(t[i+1]-t[i-1])/2` to 7e-18. A left rectangle would be off by 0.175.
- For uniform samples each sample carries `dt`, with half-cells at the two ends.
- Both fits put occupancy point masses `w_i * e_i` at the sample positions (`clusterless_kde.py:1626-1664`, `sorted_spikes_kde.py:403-430`). I checked this against `occupancy_model.samples_`.
- So within one interval (L, R), sample L receives `w_L*dt/2` and sample R receives `w_R*dt/2`. A centred rectangle gives the same per-interval totals; a left rectangle does not.

**The consistent spike placement.** A spike at fraction `f` should be split the way the time it falls in is split: `(1-f)*w_L` at `x_L` and `f*w_R` at `x_R`. That is `event_counts`, which is what `clusterless_diffusion` uses.
- **Is GENERAL's `(1-f)*w_left` consistent?** Yes, inside the transition interval.
- What GENERAL leaves alone is the equal-weight intervals, which stay interpolated. Interpolation matches the sample comb only in the bulk, not within a kernel width of the outermost weighted sample.

**Why the far tail goes to about 0.5** (`derive.log`).
- The outermost weighted sample is x_K = 96.667 cm. It holds `dt` of exposure, half from each of its two intervals.
- GENERAL puts at x_K only the transition interval's half. The inner interval's spikes are interpolated inward, and their weight in the tail falls like `sigma^2/(step*D)`.
- So the ratio tends to `1/2 + sigma^2/(step*D)`. That closed form gives 0.7376, 0.5687 and 0.5366 at 111, 151 and 199 cm; the package gives 0.7380, 0.5690 and 0.5357.
- If x_K also takes the inner interval's share, the closed form gives 1.0000 at 151 cm, and float64 EXPOSURE-MATCHED gives 1.0003.

**Why the error inside the mask is 3.9%.**
- It is not the inner interval. Splitting that interval alone only reduces the 3.85% to 3.40%.
- It is the trapezoid (Euler-Maclaurin) end correction. The occupancy comb equals the interpolated path plus `(dt/2) g(x_K)` (which is GENERAL's spike measure) plus `(dt*step/12) g'(x_K)` plus O(step^3), where `g(y) = K(c - y)`.
- That first-order term predicts GENERAL over the true rate at bins 91, 95, 97 and 99 as 1.0133, 1.0149, 0.9957 and 0.9629. The package gives 1.0134, 1.0157, 0.9957 and 0.9615.
- Against the occupancy's own rule, the error near the edge falls with the tracking step: 0.0387, 0.0051, 0.0012 and 0.0003 at 30, 60, 120 and 240 Hz. From 60 Hz on that is a factor of about 4 per halving of the step, i.e. step^2.
- At 29.7 Hz, where x_K varies from pass to pass, GENERAL's largest error inside is 1.9% (1.2% within one `position_std`).
- Only applying the occupancy's rule to every spike (`split_all`) removes this error: 0.02% within one `position_std`.

## 2. Rules measured

`rules2.py` replaces `place_encoding_spikes` in all 4 modules that bind it by name.
- `general_re`, a reimplementation of GENERAL, is bit-identical to the branch's GENERAL in every stored array, so the patching works.
- `old_patch` (mrf-hpd with no transitions) is bit-identical to mrf-detector's OLD.

The rules:
- **OLD**: mrf-detector, unchanged.
- **GENERAL**: mrf-hpd, unchanged.
- **BARYCENTRIC**: as above.
- **EXPOSURE-MATCHED** (`expo_split`): the local form of the derived rule. It applies the hat split in every interval that has an endpoint whose weight differs from a neighbour's, so each weighted sample next to a transition gets the shares of both its intervals. Making this one entry per spike (nearest sample) is worse inside the mask in float64: 4.9% at 30 Hz.
- **ZERO_ONLY**: splits only where exactly one bracketing weight is 0.
- **split_all**: the occupancy's rule everywhere, as a reference only. It changes every unweighted fit.

**BARYCENTRIC identity checks, by running them** (`edge_compare2.log`, `geom_compare.log`, `decode_check2.log`):
- At a hard 0/1 edge it equals GENERAL: intensities and every entry, at 30 and 29.7 Hz, in 2-D, on the track graph, for the speed mask, and through detector fit and predict.
- At equal weights, and with weights omitted, it equals OLD.

## 3. Measurements

### Hard 0/1 edge, 1-D

The review's run: 0-200 cm, 100 cm/s, 200 Hz regular spike train, `position_std = sqrt(12.5)`, 2 cm bins, weights `position < 100`. Values are fitted intensity over the true rate. Clusterless and sorted fits agree exactly. "Max error inside" leaves out 0-11 cm, where the run's start makes `split_all` 1.2% low at bin 1.

| Rule | 101 | 105 | 111 | 121 | 131 | 151 | 199 | Max error inside (bin) | Within 1 sd | Peak past / last bin inside | Entries |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **30 Hz** | | | | | | | | | | | |
| OLD | 1.08 | 1.37 | 2.59 | 12.5 | 86.8 | 6,952 | 7.2e8 | 2.17% (95) | 1.62% | 7.2e8 | 15,994 |
| GENERAL = BARY = ZERO_ONLY | 0.920 | 0.835 | 0.738 | 0.651 | 0.609 | 0.569 | 0.536 | 3.85% (99) | 3.85% | 0.956 | 15,994 |
| EXPOSURE-MATCHED | 0.973 | 0.985 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 3.10% (99) | 3.10% | 1.032 | 16,274 |
| split_all | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.05% | 0.02% | 1.000 | 23,728 |
| **29.7 Hz** | | | | | | | | | | | |
| OLD | 1.02 | 1.19 | 1.97 | 8.04 | 51.4 | 3,892 | 4.1e8 | 2.09% (97) | 2.09% | 4.2e8 | 15,994 |
| GENERAL = BARY = ZERO_ONLY | 0.958 | 0.877 | 0.770 | 0.666 | 0.617 | 0.572 | 0.537 | 1.89% (95) | 1.23% | 0.967 | 15,994 |
| EXPOSURE-MATCHED | 0.969 | 0.979 | 0.993 | 0.999 | 1.000 | 1.000 | 1.000 | 2.83% (99) | 2.83% | 1.03 | 16,270 |
| split_all | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.04% | 0.00% | 1.000 | 23,856 |

### Floor weights past the edge

Peak past the edge over the last bin inside, for floors 1e-3, 1e-6 and 1e-12:

| Rule | 30 Hz | 29.7 Hz |
|---|---|---|
| OLD | 1.52, 3.12, 11.8 | 1.53, 3.06, 11.2 |
| ZERO_ONLY | same as OLD | same as OLD |
| GENERAL | 1.064 for every floor | 1.028 for every floor |
| BARYCENTRIC | 1.064 for every floor | 1.028 for every floor |
| EXPOSURE-MATCHED | 1.056 | 1.049 |
| split_all | 1.000 | 1.000 |

- For GENERAL and BARYCENTRIC the peak sits at 195-197 cm, the natural track end, not at the edge.
- BARYCENTRIC and GENERAL intensities differ by at most 0.33% (floor 1e-3, at 109 cm), 2.5e-5 (1e-6) and 2.4e-6 (1e-12).
- Entries: GENERAL 16,254; BARYCENTRIC 15,994.

### EM encoding refit, no mask

The setup from the earlier comparison: 8 tetrodes, 13,406 spikes, 25 replay windows, 2 iterations.
- Predict figures are from a fresh process loading the pickled refitted detector, two interleaved repeats each.
- The machine's load average was 8 to 9. ZERO_ONLY's model is bit-identical to OLD's, so its spread shows the timing noise.

| | OLD | GENERAL | BARY | EXPOSURE-MATCHED | ZERO_ONLY |
|---|---|---|---|---|---|
| Entries per spike, 500 / 29.4 Hz tracking | 1.000 / 1.000 | 1.937 / 1.990 | 1.000 / 1.000 | 1.999 / 2.000 | 1.000 / 1.000 |
| Predict, min s, 500 Hz | 0.481, 0.501 | 0.627, 0.584 | 0.541, 0.505 | 0.599, 0.590 | 0.534, 0.498 |
| Predict, min s, 29.4 Hz | 0.415, 0.416 | 0.516, 0.517 | 0.439, 0.433 | 0.534, 0.504 | 0.434, 0.414 |
| First-predict peak RSS increase, MiB, 500 / 29.4 Hz | 898-899 / 870-877 | 1,472 / 1,318-1,320 | 894-899 / 876 | 1,460 / 1,317-1,319 | 887-890 / 861-878 |
| JIT compiles, 2 / 5 EM iterations | 119 / 119 | 148 / 164 | 119 / 119 | 145 / 152 | 119 / 119 |
| State probability, max abs difference from OLD, 500 / 29.4 Hz | 0 / 0 | 7.0e-6 / 2.65e-3 | 5.3e-6 / 2.73e-3 | 6.1e-6 / 2.61e-3 | 0 / 0 (bit-identical) |
| Summed intensity, max relative difference from OLD, 29.4 Hz | 0 | 3.6e-3 | 6.0e-3 | 3.5e-3 | 0 |

No rule changes the most probable state in any bin.

### Speed-threshold mask

30 Hz, speed > 4 cm/s, 158 transitions. Largest relative change from OLD:
- GENERAL, BARYCENTRIC and ZERO_ONLY: 8.44e-4, at 139 cm.
- EXPOSURE-MATCHED: 8.49e-4.
- split_all: 6.6e-3, at the track end.

### Hard edge in 2-D and on a track graph

Both behave as in 1-D (`geom_compare.log`). Clusterless and sorted fits agree to 2e-6.

**2-D open field**: 80 x 40 cm, 800 bins, a path bouncing off the walls at 100 cm/s, weights `x < 40`.
- Ratio 1 / 5 / 11 / 21 / 39 cm past the edge (median over rows):
  - OLD: 1.015 / 1.16 / 1.77 / 5.98 / 132.
  - GENERAL = BARYCENTRIC: 0.967 / 0.893 / 0.788 / 0.682 / 0.602.
  - EXPOSURE-MATCHED: 0.971 / 0.977 / 0.991 / 0.999 / 1.000.
- Peak past the edge over the last inside column: OLD 230, GENERAL and BARYCENTRIC 0.972, EXPOSURE-MATCHED 1.025.
- Largest error inside, more than 3 sd from the walls: OLD 1.8%, GENERAL and BARYCENTRIC 1.6%, EXPOSURE-MATCHED 2.4%.

**Track graph**: an L-shaped track, with 2-D (x, y) position linearized by the environment, weights `linear < 150`.
- It reproduces the 1-D numbers to every digit shown: GENERAL = BARYCENTRIC 0.738 at 11 cm past the edge.
- At 49 cm past the edge: OLD 4,401, GENERAL = BARYCENTRIC 0.572, EXPOSURE-MATCHED 1.000.

### Where BARYCENTRIC loses (beyond the brief's list; they bear on the choice)

**A spatial ramp** (float64): weights 1 below 100 cm, falling linearly to 0 at 120 cm. Largest error inside, then the ratio at 151 cm:
- GENERAL: 2.2%, 1.00.
- EXPOSURE-MATCHED: 1.9%, 1.00.
- BARYCENTRIC: **7.1%** (at 119 cm), 0.565.
- OLD: 5.7%, 86.8.

The weighted mean pulls spikes toward the heavier sample by about `f(1-f)(dw/w)*step`. That is large where the weight ratio is near 1:0 but neither weight is 0. No detector path builds such weights: the weights are the group mask times the EM posterior (`base.py:326`).

**EM refit with `is_training = position < 100`** (29.4 Hz tracking).
- Summed intensity at 174.5 cm over its value at 99.5 cm: GENERAL 0.85-1.11, BARYCENTRIC 0.41-0.63, EXPOSURE-MATCHED 0.85, OLD 11-17. The ranges span 4 runs: seeds 0, 1 and 2 at 2 iterations, and seed 0 at 5 iterations.
- State probabilities differ between BARYCENTRIC and GENERAL by at most 0.40-1.0, with 131-742 bins differing by more than 0.1.
- Scored against the simulation's truth, running in the trained region (truth: Local), the share of bins with P(Local) < 0.5 was:

  | Run | GENERAL | BARYCENTRIC | OLD |
  |---|---|---|---|
  | seed 0, 2 iterations | 0.33% | 1.39% | 1.68% |
  | seed 1 | 0.58% | 0.68% | 1.29% |
  | seed 2 | 0.97% | 1.17% | 1.17% |
  | seed 0, 5 iterations | 1.27% | 1.26% | 3.83% |
  | mean | 0.79% | 1.13% | 1.99% |

- In the plain masked fit (no EM), BARYCENTRIC equals GENERAL (0.12%). There EXPOSURE-MATCHED, with its higher tail (0.92), does worse at 0.31%. So the tail level is not a consistent predictor of decode quality.
- Sweeps through the untrained half decode equally badly under every rule: median MAP error 54-64 cm.

**Soft time-varying weights** (float64, error against the true rate):
- BARYCENTRIC matches OLD: 6.5e-4 in the middle of the track, 2.3% at the track ends.
- GENERAL is 0.86% at the ends.
- At 30 Hz, GENERAL's middle error is 4.9e-3, because exactly equal adjacent weights leave junctions between split and interpolated intervals.

## 4. Changing the branch to BARYCENTRIC

The line numbers are on ce72ac37.
- **`likelihoods/common/position.py:61-138`**:
  - Keep lines 105-116.
  - Replace the split (118-138) with one entry per transition spike. Its position is `decoding_position(position[L] + f'*(position[R] - position[L]))`, where `f' = f*w_R/((1-f)*w_L + f*w_R)`.
  - Use exactly `position[L]` when the right share is 0, and `position[R]` when the left share is 0. That keeps 0/1 masks bit-identical to the branch.
  - Weight: `(1-f)*w_L + f*w_R`, as my patch did. That is bit-identical to the branch at 0/1 masks. The already-interpolated weight would also do; it is bit-identical to OLD's weights, and the two differ only by float64 rounding.
  - Return `(positions, weights)` and drop `entry_spike`. Update the docstring.
- **`clusterless_kde.py:1693-1710`**: drop `entry_spike` and `bounded_features[entry_spike]`. Revert the docstrings at 1560-1568 and 1814-1822 to one row per spike.
- **`sorted_spikes_kde.py:448-456`**: drop the `_,`. Update the docstring at 358-361.
- **`CHANGELOG.md:20`**: describe the weighted mean. The before and after numbers stay, since the hard edge is bit-identical.

**Branch tests with BARYCENTRIC patched in** (a pytest plugin, so no tracked edit; `tests_branch_file_barycentric.log`, `tests_targeted_barycentric.log`):
- `test_kde_mask_edge_placement.py`: 6 of 8 pass unchanged.
- `test_spike_shares_sit_on_their_samples_at_weight_transitions` fails, for both fits, only at the 1 to 0.5 spike: one entry at 16/7 = 2.2857 cm instead of entries at 2 and 4. The new expectations are positions `[1, 16/7, 4, 7, 10]`, weights `[1, 0.875, 0.25, 0, 0.75]` and features `[0, 1, 2, 3, 4]`. Under GENERAL the rewritten test fails on shape (6 entries against 5), which shows it can fail.
- Reword the module docstring and the float64 helper. The helper's split is numerically equivalent at 0/1 masks.
- The full targeted set the fix task used: **430 of 432 pass**, including `test_golden_regression.py` and `test_stored_artifact_compatibility.py`. The 2 failures are that test.

## Concerns

- Simulated data only, and one EM simulation design. The BARYCENTRIC/GENERAL decode gap in masked EM refits is within the seed-to-seed spread except in one run.
- The level past a mask edge is an extrapolation, and no rule's value is "correct". Posteriors in masked fits depend on it locally: EXPOSURE-MATCHED and GENERAL differ by up to 0.68 in the plain fit.
- My EXPOSURE-MATCHED patch finds neighbours without regard to tracking segments, which is fine for these single-segment simulations. A real implementation would need segment awareness.
- If the maintainer weighs accuracy with soft weights above the EM-refit cost, GENERAL as committed is the alternative. I do not recommend EXPOSURE-MATCHED: it fixes the far tail but not the error inside the mask, and it costs what GENERAL costs in EM. I do not recommend ZERO_ONLY (floor weights still grow to 11.8) or split_all (it changes every unweighted fit and doubles every model's entries).

## Unrelated things noticed

- Natural track ends (no mask) already carry the same end error under every rule except split_all. Examples: 2.3% at 197 cm with soft weights, and the review's turn-round reference at 0.94 at 99 cm.
- In the review's run the spike train starts at t = 0.00123 s, but the first sample's exposure covers `[-dt/2, dt/2]`. Under the exact rule that leaves bin 1 1.2% low. This is a simulation detail.
- `clip((120 - x)/20, 0, 1)` at `x = 100*n/30` gives about 7e-16 instead of 0, which acts as a floor weight. That is one more reason against a rule that tests for exact zeros (ZERO_ONLY).

## Reproduce

Run one Python process at a time.
- **OLD:** `cd .claude/worktrees/mrf-detector`.
- **Everything else:** `cd .claude/worktrees/mrf-hpd`.

```
uv run --no-sync python <scratch>/B1.py                                    # B1_{old,general}.log
uv run --no-sync python <scratch>/derive.py; <scratch>/f64_survey.py; <scratch>/f64_soft_ramp.py
uv run --no-sync python <scratch>/edge_fits2.py <rule>; <scratch>/edge_compare2.py
uv run --no-sync python <scratch>/geom_fits.py <rule>;  <scratch>/geom_compare.py
uv run --no-sync python <scratch>/em_refit2.py <rule> {500,30} replay; <scratch>/em_compare2.py {500,30}_replay
uv run --no-sync python <scratch>/predict_memory2.py <rule> {500,30}_replay
JAX_LOG_COMPILES=1 EM_MAX_ITER={2,5} TAG_SUFFIX=_compiles ... em_refit2.py <rule> 500 replay   # compiles.log
MASK_EDGE=100 TAG_SUFFIX=_mask100 [SEED=n] [EM_MAX_ITER=5] [NO_EM=1 TAG_SUFFIX=_mask100_fit] ... em_refit2.py <rule> 30 replay
uv run --no-sync python <scratch>/decode_check2.py <tag> general old barycentric ...   # decode_check2*.log
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<scratch> uv run --no-sync python -m pytest -p bary_plugin -p no:cacheprovider <tests>
```
