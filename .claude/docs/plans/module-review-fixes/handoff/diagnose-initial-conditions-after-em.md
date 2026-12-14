# Diagnosis: what `estimate_parameters` does to the initial conditions

Status: NEEDS_DECISION. No source edits, no commits, no branch. The worktree `mrf-tests` (branch `test/reference-values`, HEAD f13bf8d7) is clean.

Scripts and logs are in `.claude/docs/plans/module-review-fixes/scratch/diagnose-initial-conditions-after-em/`:
- `b1_repro.py`: the review's B1 script with its path assertion pointed at the worktree. Its output (`b1_repro.log`) matches the review's recorded output digit for digit.
- `diagnose.py PART`: parts `m` (mechanism), `a` (IC-only EM, every option), `b` (default EM, every option), `c` (issue 232 data), `d` (other detector classes), `e` (fitted recording that starts inside a replay), `f` (issue data, windows that start inside replay events). Each part's output is in `part_<x>.log`. Every option is emulated by patching `_EMMixin._em_update_initial_conditions` and `_DetectorBase._predict` from the script.
- Each run took under 25 s and under 1.5 GB of memory. The command was `cd <worktree> && uv run --no-sync python <scratch>/diagnose.py <part>`, and the package path printed was inside the worktree.

Data: the "B1 data" is `make_simulated_data(n_neurons=12)`: 6 s at 1500 Hz (9000 bins), 35 position bins, `sorted_spikes_kde`. The decode window is 1500 bins and starts at bin 3038, where the animal is 60 cm from where it started. The "issue data" is `make_simulated_data(n_neurons=30)` strided to 500 Hz and cut to 0–40 s (20,001 bins, 86 position bins, so 259 state bins with a multi-bin Local state), with detector defaults. The issue used the whole 65 s recording. I cut it to stay under the 20,000-bin limit.

## 1. Reproduction (current code)

**B1 data, EM estimating only the initial conditions (`max_iter=3`).** Each line gives P(Local) at decode bin 0 after `fit` and after EM, then the number of bins with P(Local) < 0.5 after EM, then the first-bin Local evidence after EM divided by the evidence after `fit` on the fitted data.

| `local_position_std` | P(Local) bin 0, fit / EM | bins < 0.5 | evidence ratio |
|---|---|---|---|
| None (one-bin) | 0.996 / 0.9975 | 0 | 1.00 |
| 0.0 | 0.996 / 0 exactly | 17 | 35.00 (= n_bins) |
| 5.0 | 0.9959 / 7.5e-18 | 18 | 18.49 |

Nothing is all-zero: the state probabilities sum to 1.000000 in every bin.

**Default EM (`max_iter=20`, transitions estimated too).**
- Discrete initial conditions: `[1, 5.4e-13, 5.7e-28, 1.7e-28]` with σ=0 and `[1, 1.4e-11, 2.5e-26, 5.0e-27]` with σ=5. The one-bin control gives `[1, 3.0e-5, 5.3e-20, 1.7e-20]`.
- On the other window, P(Local) at bin 0 is 0 (σ=0) and 7.9e-15 (σ=5), and stays below 0.5 for 15 bins in both.

**Issue 232 data (default `estimate_parameters`, decode window 5.5–8.0 s, 1251 bins).**
- σ=0: P(Local) = 0 at bin 0, below 0.5 for 22 bins. Inside 0.25 s of the window edges, the largest difference from the full-recording decode is 0.061.
- σ=5: P(Local) = 0 at bin 0, below 0.5 for 40 bins, largest difference 0.235.
- One-bin control: 8.3e-7.
- Restoring the configured ICs brings the multi-bin cases down to 9.5e-7 and 4.9e-6, which confirms the issue's comparison.
- **The all-zero output does not reproduce on current code** (0 of 1251 bins sum to zero, none are NaN). See section 2, "the issue's all-zero".

**Fitted recording (the common path).**
- With EM estimating only the ICs, P(Local) differs from `fit` by at most 7.7e-3, in the first 58 bins only.
- With default EM, against the same transitions with the configured ICs, the largest difference is 1.6e-3 in about 20 bins. The posterior on the fitted recording is barely affected.
- The marginal log-likelihood is affected (section 3).

## 2. Mechanism

These are intermediate values per E-step from part m (IC-only EM, 6 iterations, `tolerance=0`).

**Where the factor comes from.**
- The multi-bin Local state's likelihood block includes the position kernel, scaled so that `exp(log_kernel)` sums to `n_interior_bins` in every bin (`models/base.py:961` for the delta kernel, `:984-988` for the Gaussian).
- Local's continuous transitions are Uniform blocks (`transition_operators._multi_bin_local_transition`), so the predicted Local density is uniform at every bin after the first. The `n_bins` scaling is what keeps the Local mass right at those bins. At bin 0 the same job falls to the configured IC of `p_local / n`.
- So the first-bin Local evidence per unit of Local prior is `Σ_b c(b) k0(b) lik0(b)`, where `c` is Local's within-state IC and `k0` is the first-bin kernel (it sums to n).
- With the configured `c = 1/n` this is `mean_k0(lik)`. With EM's `c`, the gain over the configured IC is `Σ c·k0`.
  - Delta kernel: EM's `c` is one-hot at the animal's bin and `k0 = n` there, so the gain is exactly n: 35.000 at every E-step.
  - σ=5: `c` sharpens every iteration (its maximum goes 0.570 → 0.721 → 0.816 → 0.880 → 0.924 → 0.952), and the gain rises 15.78 → 17.64 → 18.49 → 19.01 → 19.36 → 19.58, toward `max k0` = 19.96.
- The posterior that EM stores as `c` is ∝ `c_prev · k0 · lik · β`, so it compounds toward a delta.

**What it does to the objective.**
- The marginal log-likelihood jumps by log(gain) at the second E-step: σ=0 goes from -496.462 to -492.912 (+3.550, while log 35 = 3.555). Every later E-step gives the other states' first-bin probability another factor of about 1/n (σ=0: 7.7e-3, 1.7e-4, 3.8e-6, 8.4e-8, 1.9e-9, 4.2e-11).
- After convergence the reported MLL is too high by exactly log(gain):
  - B1 data: -473.383 against -476.938 for the discrete-only fix (Δ = 3.555 = log 35); σ=5 gives Δ = 2.975 = log 19.6.
  - Issue data: Δ = 4.454 = log 86 (σ=0) and 3.10 (σ=5).
- **On the fitted recording, then, the visible harm is an inflated marginal likelihood**, which breaks comparisons between σ values, between EM and `fit`, and between models. The other states' initial probabilities also collapse. The posterior hardly moves.

**First-bin posterior against the configured ICs.**
- Local: configured 1/35 = 0.0286 per bin. After EM: one-hot (σ=0); 4 bins above 1e-6 with maximum 0.816 after 3 iterations (σ=5); 6 bins with maximum 0.561 on the issue data.
- Non-local states: nearly uniform on the B1 data (about 34 effective bins of 35). On the issue data the Continuous state's IC is concentrated (20.6–51.7 effective bins of 86, maximum 0.08–0.16), while Fragmented stays uniform (85.9). Their discrete mass is 1e-8 to 1e-18, so in a NonLocal detector they rarely matter.

**Off the fitted recording.**
- The stored Local IC is peaked at the old animal bin, and the new window's kernel is peaked at the new one.
- Their overlap `Σ c·k0` is exactly 0 (σ=0) or 1.95e-26 (σ=5; `c` is exactly 0 in float32 at the new bin).
- So Local's first-bin mass is about 0, and the first bin goes to whatever non-local state has the least-collapsed IC. Local then takes 15–40 bins to recover through the 0.005-ish transition rows.

**The issue's all-zero result.** The issue was written against 2d730c3a (2026-05-15). At that commit `core._normalize` divided by `(c + 1e-15)`, so when the first bin's normalizer underflowed to 0 in float32 the filtered vector was 0, and `0 @ T = 0` carried the zeros through the window. Commit 807aa344 (2026-07-05, after 2d730c3a) added "fall back to prediction when the Bayes normalizer is zero". On current code, the same input gives P(Local) = 0 with the other states renormalised. I did not run 2d730c3a: it needs its own environment.

**One defect or two?** One mechanism (EM replaces every IC with the fitted recording's first-bin posterior) causes two harms:
- **D1, multi-bin Local only** (review B1). The estimated Local IC breaks the kernel's `n_bins` compensation. It shows on the fitted recording (MLL inflated by log of the gain, other states' discrete ICs collapsing by about 1/n per iteration) and off it (Local exactly 0 at bin 0). Issue 232's example, with 259 state bins, is this harm.
- **D2, every class and every spatial state** (issue 232's general framing): recording-specific ICs reused on another window.
  - Part d, B1 data, IC-only EM: `SortedSpikesDecoder` ends with an IC of 5.1 effective bins of 35 (maximum 0.31). On the other window its posterior differs from `fit` by Σ|Δ| = 1.78 at bin 0, more than 0.01 in 316 bins, and still 0.27 after bin 50. `ContFragSortedSpikesClassifier` differs by 0.88 at bin 0, in 155 bins.
  - A discrete-only update brings both to 0.000 and 0.058.
  - The discrete IC also collapses onto the first state with one-bin Local (issue data: `[1, 2.1e-6, 2.1e-8, 7.0e-9]`). On a window that starts inside a replay, non-local states are then held back about 5 bins more than with the configured ICs (part f, event 2: 5 bins with |Δ| > 0.1 against 0). That residual is present under every option below that still estimates the discrete IC.

## 3. Who is affected

- **Detector classes.** D1 hits any detector with an `is_local` observation model and `local_position_std` set: the two NonLocal detectors, or a custom Sorted/Clusterless detector. D2 hits every class with `estimate_parameters`: decoders, ContFrag, MultiEnvironment, NonLocal, sorted and clusterless. They share `_EMMixin._em_update_initial_conditions` and the dense and checkpointed E-steps. I ran only the sorted-spikes classes; for the clusterless ones this is from reading the shared code.
- **Default settings.** `local_position_std=None` is the NonLocal default, so D1 is opt-in. D2 applies with the defaults (`estimate_initial_conditions=True`).
- **The common path** (decode returned by `estimate_parameters`, or `predict` on the same recording). Posteriors change little (at most 7.7e-3 in P(Local), first bins only). With multi-bin Local the MLL is inflated by log(gain) (3.5–4.5 nats here). The other states' initial probabilities collapse to 1e-11 to 1e-28. That is invisible on the same recording, but it is what a later `predict` inherits. Spyglass's `estimate_decoding_params=1` branch decodes in the same `estimate_parameters` call (`spyglass/decoding/v1/clusterless.py:313-352`), so its stored results are this common path.
- **A different window** (pickled detector, `predict` on another interval): D1 makes Local 0 at the first bin and wrong for 15–40 bins. D2 biases decoders and ContFrag for hundreds of bins at 12 cells and 1500 Hz.
- **Stored artifacts.** No release tag contains the commit that added `local_position_std` (5b9e2581; `git tag --contains` is empty), so pickles from ≤v0.6.9 have a one-bin Local and are untouched by D1. A pickle or saved model from any release that ran EM carries D2's ICs. Saved models made from main after EM can carry D1's ICs.

## 4. Options (all measured by patching from the script)

Each option below covers: (a) what it changes on the common path, (b) whether EM's objective stays monotone, (c) what happens to stored artifacts, (d) how big the code change is, (e) the step-1 numbers. "Other window" means P(Local) at bin 0 and the number of bins below 0.5.

**O1. EM updates only the discrete IC; every continuous IC stays as configured.**
- (a) Removes the inflation: the MLL drops by log(gain), so -473.383 becomes -476.938, which equals what the one-bin model reaches on this data (-476.167, given its different likelihood). The other states' discrete ICs stop collapsing (σ=0 default EM: `[1, 2.8e-5, 3.0e-20, 1.6e-20]`, like the one-bin control). EM's own returned P(Local) changes by at most 4.6e-3 (IC-only EM) and 8.9e-6 (default EM). For decoders and ContFrag, the first bins on the fitted recording lose the fitted spatial IC. With one-bin Local the MLL difference from that loss is nil to 3 decimals (part a: -495.656 both ways; issue data: -5787.153 both ways).
- (b) A generalized-EM step (the exact maximizer of the IC term over π with c fixed), so monotone. The smallest objective steps seen were all positive: 3e-6 to 8e-3.
- (c) Artifacts already estimated keep their stored ICs and decode exactly as before, without error. They are repaired only by re-running EM.
- (d) About 5 lines in `_em_update_initial_conditions` (`initial_conditions_ = continuous_initial_conditions_ * discrete[state_ind]`, and the zero-probability guard goes). The `continuous_initial_conditions_` docstring (`base.py:381-389`) changes. `tests/test_initial_conditions.py::TestContinuousICUpdate::test_zero_probability_states_get_zero_not_nan` needs rewriting: a state with zero probability keeps its configured distribution rather than zeros. Golden tests use `fit` only. No stored field changes meaning.
- (e) Other window: σ=0 gives 0.9976 / 0; σ=5 gives 0.9976 / 0. Issue data: 1.0 / 0, max |Δ| vs the full decode 9.5e-7 / 4.2e-6. Evidence ratio 1.000.

**O1L. Hold only the multi-bin Local state's continuous IC at its configured uniform value** (my variant of "make the compensation hold"; uniform is the only within-Local IC the kernel is defined against).
- The numbers equal O1's to 4 decimals for NonLocal detectors (other window 0.9976 / 0 / 0.9975 / 0; MLL -476.938). It is monotone (generalized EM) and also about 8 lines.
- It leaves D2 for decoders and ContFrag, and for the NonLocal non-local states, untouched.

**O2. EM as now; `predict` uses the configured ICs unless decoding starts where the fitted recording started.**
- (a) Changes nothing on the common path. The MLL inflation and the discrete IC collapse stay.
- (b) EM is unchanged.
- (c) It needs a new fitted attribute recording where the fit started, plus a saved-model codec entry. Old artifacts lack it, and the constraints require that absence reproduce the old behaviour, so they keep the bug.
- (d) Medium: the attribute, the codec, and a check in every decode entry (dense, covariate, structured, checkpointed, Viterbi).
- "Starts where the fit started" can only be judged from time: two epochs that both start at t=0, or a fit whose first bins are `is_missing` (Spyglass marks times outside intervals missing), fool it.
- (e) Other window 0.996 / 0 and 0.9959 / 0 (equal to `fit`). Fitted recording: unchanged from current (ratio 35 / 18.49).

**O3. Keep estimating both, and make the compensation hold for the estimated IC.** At each decode, replace Local's IC by `p_local·c(b)/Σ c·k0` (`k0` is the first-bin kernel of that call).
- (a) On the fitted recording the corrected MLL equals O1's (-496.461 IC-only, -476.938 default), and the discrete IC does not collapse.
- (b) The update is no longer the IC term's maximizer, so there is no monotonicity guarantee. The smallest corrected step was -4.9e-6, at float32 noise level, so I could not tell either way.
- (c) It changes how stored ICs are read, so already-estimated artifacts decode differently.
- (d) Large and fragile: a data-dependent rescaling in every decode path. On another window the overlap is exactly 0 (σ=0) or 1e-26 to 1e-23 (σ=5), and in float32 `c` is already exactly 0 at the new bin, so a fallback to uniform is required. The Local IC still sharpens to a delta each iteration.
- (e) With the fallback, other window 0.9981 / 0.

**O4. Decode-time repair for stored artifacts: every `predict` rebuilds the multi-bin Local block of the IC as `p_local / n`.**
- It needs no new field and fixes already-estimated detectors off the fitted recording: other window 1.0 / 0, max |Δ| vs `fit` 0.004.
- It leaves the stored discrete collapse (`[1, 1e-13, 1e-28]`) and the inflated MLL in place, and it changes results of saved artifacts. It is only useful alongside O1 or O1L.
- No release can hold such an artifact.

**Other: `estimate_initial_conditions=False` by default.** Estimating the continuous IC bought nothing measurable in any run, and from one sequence the discrete IC also collapses onto the first state, which is D2's residual. That would be a change of default, not a fix, so I only note it.

## 5. Recommendation and what is open

**Recommendation: O1.**
- It removes D1 completely (MLL, discrete collapse, and zero Local on other windows) and the continuous half of D2 for every class.
- It is a generalized-EM step, so monotone, in about 5 lines, with no new or re-meant stored fields.
- Posteriors on the fitted recording move by at most 4.6e-3 in these runs.
- Choose O1L instead if decoders and ContFrag should keep a fitted spatial IC on the fitted recording; it then leaves decoders biased on other windows (Σ|Δ| 1.78 at bin 0 here).
- I would not do O2 (it leaves the same-recording harm and cannot repair old artifacts) or O3 (large, undefined off the fitted recording, no monotonicity guarantee).
- O4 is optional; the maintainer decides whether main-built artifacts estimated by EM need repair or can be refit.
- The CHANGELOG entry would be "Fixed (changes results)": after EM with `local_position_std` set, the marginal log-likelihood is lower by log(gain), log(n_bins) for σ=0 (3.555 nats for 35 bins, 4.454 for 86). The other states keep their initial probability (2.8e-5 rather than 5e-13 here). `predict` on another window no longer gives Local zero probability. Decoder and ContFrag `predict` on another window no longer start from the fitted recording's first-bin position.

**Not settled:**
1. Whether the discrete IC should also stop being estimated, or be regularised (a Dirichlet prior like the transitions'). From one sequence it goes to about 1 on the first state, which costs about 5 bins at window starts inside replays (part f), with or without the multi-bin Local state.
2. I could not run 2d730c3a itself to confirm the underflow path behind the issue's all-zero output; that is inferred from its `_normalize` code and from 807aa344.
3. Clusterless detectors were not run; that they are affected is inferred from the shared code.
4. All results are simulated, 1-D, at small size. With 2-D environments n_bins is in the hundreds to thousands, so D1's MLL inflation would be log(n), about 6–7 nats. That is untested here.

## Unrelated problems noticed

- `estimate_parameters` with transitions estimated: the raw marginal log-likelihood can fall between iterations (issue data: -1.49 and -1.54 nats in one step) while the penalised objective rises, as designed. Worth a line in the docs, since users read `marginal_log_likelihoods` as the EM trace.
- `docs/plans/2026-04-20-predict-time-local-state-initial-conditions.md` proposes removing the `n_bins` scaling together with a delta IC at bin 0. Its Future Extensions section notes that Local→Local is `Uniform()`, but I did not check whether its design keeps Local's mass right at the bins after the first once the scaling is gone (the Uniform transition gives each bin `p/n` there too). Check this before choosing that route.
