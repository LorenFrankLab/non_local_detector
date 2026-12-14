# Overview — Scope, dependencies, integration, risks

[← back to PLAN.md](PLAN.md)

## Where the findings came from

Seven independent auditors each compared one area of `src/non_local_detector` with float64 brute-force references on 2026-11-09 (main at `11d9b3de`). The table says which findings were re-run by the session that wrote this plan and which rest on the auditor's run alone. An executor starts each phase by running the phase's reproduction script and confirming the numbers before changing code. If a number does not reproduce, stop and report.

| Phase | Finding | Re-run when planning |
|---|---|---|
| 1 | Float32 Viterbi path drift on long recordings | Yes (200k bins) |
| 1 | One impossible row zeroes the earlier path | Yes |
| 2 | `get_bin_ind` edge tie in 1-D / track graph | Yes |
| 2 | `dilate=True` low-side padding | Yes |
| 3 | Junction over-coupling | Yes |
| 3 | Unequal bin widths | No |
| 4 | GMM intensity divergence | Yes (intensity table only) |
| 5 | Random-walk stationary mass at edges | Yes (1-D and 2-D) |
| 5 | Track-graph walk ignores bin width | No (derivation) |
| 6 | Knot spacing | Yes |
| 7, 8, 9 | All items | No |

## Current codebase integration points

- `src/non_local_detector/core.py:1099-1167` — `_viterbi_scan`: changed (phase 1). The filter and smoother are untouched; the audit found them correct to 6e-7 in float32.
- `src/non_local_detector/core.py:348-355` — `_DEGENERATE_CONSEQUENCE`: Viterbi wording changed (phase 1).
- `src/non_local_detector/environment.py:1676-1707` — `get_bin_ind`: changed (phase 2).
- `src/non_local_detector/environment.py:2271-2281` — padding cleanup after dilation: changed (phase 2).
- `src/non_local_detector/likelihoods/diffusion.py:77-124` — `build_laplacian`, and `:1075-1125` — `_linearized_graph`, `_neighbor_centers`: changed (phase 3).
- `src/non_local_detector/likelihoods/diffusion.py:666-684` — `resolved_occupancy`: the rule phase 4 reuses in spirit; untouched.
- `src/non_local_detector/likelihoods/clusterless_gmm.py:378-407` — `_ground_process_intensity` and its callers: changed (phase 4).
- `src/non_local_detector/continuous_state_transitions.py:151-170, 200-256, 617-625` and `src/non_local_detector/transition_operators.py:304` (`GaussianGridBlock`): changed (phase 5).
- `src/non_local_detector/likelihoods/sorted_spikes_glm.py:177-187` — `_spline_inner_knots`: changed (phase 6).
- `src/non_local_detector/model_checking/sorted_spikes.py`, `highest_posterior_density.py`: changed (phase 7). The clusterless model-checking core is untouched.
- `src/non_local_detector/model_format/_detector.py:345-430` — `_RebuildCheck`: untouched; see Rollout.

## Scope and dependency policy

### Goals

- Each listed defect is fixed with a test that fails before the change and passes after.
- Corrected behaviour is the only behaviour: no option that restores the old numbers.
- Every result-changing fix has a CHANGELOG entry under `## [Unreleased]` in the style already there ("**Fixed (changes results):** …", with the measured before/after and who is affected).

### Non-Goals

- No changes to the filter, smoother, EM statistics, KDE likelihoods, GLM/MRF/GMM fits or the transition estimation code. The audit checked these and found them correct; do not "tidy" them while nearby.
- No Viterbi change to how non-local states are represented. The joint-MAP path under-representing non-local states is expected behaviour.
- No change to KDE boundary handling. Numerator and denominator share one kernel, so the ratio is consistent at walls.
- No per-field migration code or format-version bump for saved models (see Rollout).
- No model-checking background term (issue #84) and no KDE-in-Hz change (issue #81).

## Metrics

Each phase file states its own thresholds and marks each as **hard** (must hold to merge) or **target** (report the number; a miss is discussed, not hidden).

## Golden regression data

Phases 2, 3 and 5 can move `tests/test_golden_regression.py`. Do not regenerate `tests/golden_data/`. If it fails, report per the project rule: what changed, by how much, why, and which invariants still hold, then ask. Phase 5 is expected to move it; that approval is still needed at the time, with numbers.

## Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Phase 5 changes every `RandomWalk` posterior near walls and junctions | Before/after comparison on simulated data and one real-data slice is a task in the phase; the user approved the direction but not specific numbers |
| Phase 5's scaling must also hold in the structured operator, or dense and structured decoding diverge | Hard dense-vs-structured parity threshold in the phase |
| Phase 3 changes the Laplacian eigendecomposition; float32 GPU fusion can differ from CPU | Compare CPU against the float64 reference; the x86/arm tile difference (issue #190) is known and out of scope |
| Phase 4's occupancy floor could zero bins the animal did visit briefly | Hard requirement that every bin with weighted occupancy above the floor keeps its fitted intensity to within float32 rounding |
| A fix in one phase hides a test another phase relies on | Phases touch disjoint files except CHANGELOG.md; rebase and re-run the phase's validation slice |

## Rollout Strategy

All fixes land on main behind no flag. The user's decision on saved models is: **warn on load, require a refit; no old-behaviour path.**

- **`.nld` models with rebuilt structures.** Environments and continuous transitions are rebuilt on load and compared with stored fingerprints (`_RebuildCheck.verify`, `model_format/_detector.py:404-430`). After phase 5 a model saved earlier with a `RandomWalk` block will fail that check at first decode with the existing "refit the model" error. That is the intended outcome; do not add a path that rebuilds the old matrix.
- **`.nld` models with stored encoding arrays.** Place fields, GLM coefficients and GMM parameters are stored, not refit, so an older file keeps decoding with the encoding it was fitted with. Phase 10 adds one warning at load saying so.
- **Two encodings are NOT fully stored** (found during implementation, 2026-11-09):
  - *Clusterless diffusion* stores fitted occupancy and intensity but rebuilds the heat-kernel basis from the environment at decode time. Pickles carry the basis in the environment cache; `.nld` files do not. User decision: new encodings record which operator they were fitted with, and an encoding without that marker raises a "refit" error at decode, from a pickle or a `.nld` file alike. Diffusion is in no release, so no Spyglass artifact on a released version holds one.
  - *The GLM tensor-spline basis (no track graph)* stores positions, bin edges and the knot spacing, and recomputes the knots on first use against a fingerprint. Changing the knot rule makes every such stored model fail to decode. User decision: the knot rule is not changed (see phase 6).
- **Pickled detectors (Spyglass artifacts).** See the next section; this is a hard requirement on every phase.

## Spyglass stored artifacts must keep decoding

The user's condition for the saved-model policy: **no existing Spyglass decode may start failing.** Spyglass stores what `save_model` writes, result `.nc` files and parameter rows.

**Correction (2026-11-10).** This section originally said Spyglass never uses `.nld` files. That is true only for models saved by releases up to v0.6.9, which wrote pickles. Since commit `6e169c25` (2026-11-04, unreleased) `save_model` writes the saved-model zip, and Spyglass's `make()` calls `save_model`. So a model saved through Spyglass from main after 2026-11-04 IS an `.nld` file and goes through the rebuild check: with a fine-bin `RandomWalk` it is refused at decode with the "refit" error after phase 5, and a clusterless diffusion model after phase 3. Models saved by any release are pickles and are unaffected. **User decision (2026-11-10): the hard stop stays.** Most Spyglass users are on v0.6.9, so only models saved from unreleased main since 2026-11-04 need a refit. Compat coverage: a raw-pickle structured fine-bin detector with a decode-reference test (the path releases used) and the main-built zip with a test pinning the refit refusal.

What a pickled detector holds, and what that implies:

- Its `state_space_` carries the continuous transitions built at fit: a dense matrix, or for a structured layout the operator objects themselves, including `GaussianGridBlock` instances with fields `factors`, `mask` and `row_normalization` (`tests/models/test_stored_artifact_compatibility.py:337-371` unpickles one). Decoding uses what is stored. So a class whose stored fields are renamed, removed or reinterpreted breaks old pickles even if no test of new behaviour notices.
- Its encoding models are stored dicts of arrays. A new key must have a default that reproduces the old behaviour when absent.
- Parameter rows are rebuilt with `Cls(**row)`, so no constructor argument of an environment, transition or detector may be removed or renamed by this plan. None of the phases needs to.

Hard requirements for every phase:

- `uv run pytest tests/models/test_stored_artifact_compatibility.py` passes without editing its expectations. In particular `test_detector_saved_by_recent_main_decodes_as_it_did` (line 714) asserts that a detector pickled by an earlier main decodes to its stored reference within `rtol=1e-6, atol=2e-6`. If a fix changes a decode-time code path enough to move that test, stop and report: do not loosen it or regenerate `tests/compat_data/`.
- A refit from a stored parameter row is allowed to give different (corrected) numbers. It is not allowed to raise.
- Where a phase changes a class that can sit inside a pickle (phase 5: `GaussianGridBlock`; phase 3: whatever diffusion objects the encoding model stores), it adds a test that restores an instance in the old layout and decodes with it, following the pattern of the test at line 337.

## Decisions recorded during implementation (2026-11-09)

- **Phase 2 is withdrawn.** `fix/spatial-boundary-bins` (local, 2026-11-08) already contains both fixes (`1e1ff73d`, `ee679c0b`). The duplicate branch was deleted.
- **Phase 5:** the 1e-10 bulk-row threshold was unattainable (the boundary correction decays like exp(−√π·x/sd); 1e-10 is reached near 12.5 sd) and the decay is accepted. `test_converted_model_decodes_as_the_pickle` compares at `rtol=1e-6, atol=2e-6` instead of bit-exact. Golden data is regenerated only after PR #121 merges.
- **Phase 7:** existing HPD calls keep their meaning (rank by mass); density ranking is an explicit opt-in that cannot be half-applied.
- **Other branches that overlap** (rebase order matters): `fix/spatial-input-validation` changes `RandomWalk` validation (phase 5); `fix/diffusion-near-floor-tiling` rewrites the kernel-column product in `clusterless_diffusion.py` (phase 3) and currently conflicts with main; `refactor/xarray-hygiene` restructures `figurl_1D.py` (phase 8); PR #121 changes the golden file.

## Open Questions

1. Which release first contains these fixes? Phase 10 needs the version string for its comparison. Best answer now: the pending 0.7.0; confirm with the user before phase 10.
2. Phase 9's EM refit fix needs a per-spike weight entry point in every likelihood's fit. If none exists without widening each algorithm's signature, phase 9 stops and reports rather than choosing a design.
3. Phase 1: whether a row that is finite only on unreachable bins also collapses the Viterbi path was derived but never run. The phase reproduces it first.

## Estimated Effort

Phases 1, 2, 6: under 50 source lines each plus tests. Phases 3, 4, 5, 7: 100–300 source lines each plus tests. Phase 8: several one-to-ten-line fixes. Phase 9: depends on open question 2. Phase 10: under 40 lines.
