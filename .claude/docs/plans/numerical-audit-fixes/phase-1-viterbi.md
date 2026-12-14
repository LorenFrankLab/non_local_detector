# Phase 1 — Viterbi keeps its precision on long recordings and contains an impossible row

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#viterbi-score-re-centring)

**Inputs to read first:**

- [src/non_local_detector/core.py:1099-1167](../../../../src/non_local_detector/core.py) — `_viterbi_scan`, the one scan body both public Viterbi entry points use.
- [src/non_local_detector/core.py:348-355](../../../../src/non_local_detector/core.py) — `_DEGENERATE_CONSEQUENCE`, the warning wording.
- [repro/core/viterbi_float32_drift.py](repro/core/viterbi_float32_drift.py) (argument: number of time bins), [repro/core/viterbi_float32_states.py](repro/core/viterbi_float32_states.py), [repro/core/viterbi_degenerate_row.py](repro/core/viterbi_degenerate_row.py).
- `tests/core/test_hmm_algorithms.py` — where Viterbi tests live.

**Designs referenced:** [Viterbi score re-centring](designs.md#viterbi-score-re-centring), [Viterbi impossible rows](designs.md#viterbi-impossible-rows).

## Goal

`most_likely_sequence` and `most_likely_sequence_covariate_dependent` return the same path in float32 as in float64 regardless of recording length, and a single all-impossible likelihood row no longer changes the path far from that row.

## Tasks

- Run the three reproduction scripts and confirm: at 200,000 bins, 12.8% of bins differ from the float64 path with a 101-nat deficit; with `ll[300] = -inf`, rows 0–299 are all bin 0.
- Re-centre the carried score each step in `_backward_step`, per the design. This is the project's `jax` skill territory: confirm no change in scan carry dtype (the comment at `core.py:1141-1142` explains why it is pinned) and no extra recompilation.
- Treat an all-`-inf` row as uninformative, per the design, and reword the Viterbi consequence in `_DEGENERATE_CONSEQUENCE`. The warning still fires.
- Reproduce the open case (a row finite only on unreachable bins). Handle it as the design describes, or report if it needs more.
- CHANGELOG entry under `## [Unreleased]`: "Fixed (changes results)" with the 200k-bin numbers, stating that only `most_likely_sequence` output is affected and that posteriors are not.

## Constraints

- Filter, smoother and marginal-likelihood code are not touched. Reason: verified correct by the audit; any edit there needs its own validation.
- No tolerance in an existing test is loosened.
- Default dtype stays float32. Reason: the fix is to stop accumulating, not to widen.

## Deliberately not in this phase

- Any change to how Viterbi treats non-local states, or adding a covariate argument to `most_likely_sequence`.
- Kahan or float64 accumulation. Re-centring already gives an exact match.

## Validation slice

| Test | Asserts |
| --- | --- |
| Float32 path equals float64 path, long sequence (`pytest.mark.slow`) | On the reproduction's model at 200,000 bins, zero differing bins. **Hard.** Fails before the change (12.8%). |
| Float32 path equals float64 path, short sequence | Same model at 2,000 bins, zero differing bins; guards against the fix changing ordinary results. **Hard.** |
| Covariate-dependent variant | Same assertion through `most_likely_sequence_covariate_dependent` at a length where the pre-fix code differs. **Hard.** |
| Path optimality by enumeration | Tiny problem (≤4 states, ≤6 steps): returned path's joint log-probability equals the maximum over all paths. Existing tests may already cover this; extend, do not duplicate. |
| Impossible row is local | 20 bins, 400 rows, `ll[300] = -inf`: the path at rows 0–290 and 310–399 equals the path decoded with `ll[300] = 0`. **Hard.** Fails before (rows 0–299 all bin 0). |
| Warning still raised | The all-impossible-row warning fires and its text describes the row as uninformative. |
| Existing Viterbi tests | `uv run pytest tests/core/test_hmm_algorithms.py tests/core/test_core_covariate_dependent.py` pass unchanged. |

## Fixtures

The reproduction scripts build their own model (60 bins, Gaussian random walk, 40 Poisson cells, fixed seed). Lift that construction into a fixture; keep the seed.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow tests are marked.
- Tests aren't trivial — they exercise the asserted behavior and fail on the pre-fix code.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- User-facing documentation listed as tasks is updated, not deferred.
