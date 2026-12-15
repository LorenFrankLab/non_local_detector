# Phase 1: the case runner

[← back to PLAN.md](PLAN.md) · contracts: [shared-contracts.md](shared-contracts.md)

## Goal

One command that measures one case at whatever `non_local_detector` is first
on the import path, and writes one row. Phase 3 calls it once per case and
repetition; phase 2 reads the rows it writes.

## Done when

- `uv run python benchmarks/record/run_case.py --case <name> --repetition 0
  --output <dir>` writes one run row and the saved arrays, for a plain
  process; `--instrumented` writes a row whose `steps` list is filled.
- `--list` prints every case with its `case_key`.
- The case list holds the 9 spine cases and the variations in the design,
  plus two small simulated cases (one sorted, one clusterless) that run on a
  laptop CPU and are marked so they never enter the record.
- `benchmarks/profile_em.py` imports the step profiler from `stages.py` and
  reports the same steps as before the move.
- One real spine case has been run by hand on a breeze A100, plain and
  instrumented, and its rows read sensibly.
- The question "can filter and smoother be timed separately without a
  package change" has a written answer.

## Fixed decisions

| Decision | Reason |
| --- | --- |
| One process is one case, one commit, one repetition. | First-call times and memory peaks must not be shared. |
| The headline numbers use only the public API (`fit`, `predict`, `estimate_parameters`). | The runner must keep working as internals change, and across the past commits phase 4 measures. |
| The first call is timed in a fresh process with no persistent compile cache. If `JAX_COMPILATION_CACHE_DIR` is set, refuse to run. | The user cares most about the first call; the package leaves the cache off. |
| Fit on the first four fifths of the recording's time bins, score on the last fifth. | One fixed split; the scores must come from data the fit never saw. |
| Speed and memory are measured on the whole decode window of the case; scores only on the held-out fifth. | The headline should reflect a whole-epoch decode. |
| Position error for a detector uses the posterior summed over `Non-Local Continuous` and `Non-Local Fragmented`, renormalized over position in each time bin; the error is the median distance between the most probable position and the animal over held-out bins with speed above 4 cm/s. | User decision. The Local state follows the animal by construction. |
| A decoder case uses its own posterior with the same rule. | Same measure, no state to drop. |
| Step times come from a separate `--instrumented` process and are timed on the first call, with compile time per step. | Waiting at step boundaries changes the total. |
| One step profiler in the repository. | No parallel copies. |
| A step that cannot be found on the measured commit is left out and named; filter and smoother fall back to one combined step. | Older commits and renamed internals must not fail the run. |
| A failing case still writes a row, with `exit_status: "error"`. | A crash must be visible in the record. |
| `case_key` is computed from the case's fields. | Nothing to remember when a case changes. |

## Context to read

- `benchmarks/profile_em.py` on `origin/main`: `StageProfiler` (~212),
  `instrumented` (~314, the list of wrapped internals and the fallbacks for
  older checkouts), `sync` (~162), `DevicePeak` (~178), `HostPeak` (~189),
  `load_recording` (~102).
- `benchmarks/compare_prediction_modes.py`: `provenance` (~263),
  `device_peak_bytes` (~289), and the simulated session used by other
  scripts.
- `benchmarks/README.md`, "Measurement conventions".
- On breeze, `/cumulus/edeno/pr_realdata/scripts/bench.py` (476 lines): how
  the j16 sorted `.npz` and the wilbur `.pkl` are loaded (`load_data`, ~165),
  how detectors are built (`do_fit`, ~347), the memory sampler
  (`sampled_peak`, ~137), the invariant checks and the saved arrays
  (~430–473). `RESULTS.md` beside it defines the row sampling for large
  posteriors (every ~18th row plus the first and last 2,048).
- `docs/result_layout.md` and `README.md` (~114): how to select states from a
  result without `unstack("state_bins")`.
- `src/non_local_detector/models/non_local_model.py` (~240): the state names.
- `src/non_local_detector/likelihoods/__init__.py` (~285–340): the registry.
- `tests/test_benchmark_scripts.py`: the `--help` smoke test globs
  `benchmarks/*.py` only.
- Host memory: RSS shows peaks but not what is retained; see
  `benchmarks/README.md` on memory.

## Suggested approach

- Start from `bench.py` for loading, fitting, timing and saving, and from
  `profile_em.py` for steps. Keep what measures; drop the per-PR options.
- Put scoring in pure functions that take arrays, so they can be tested
  without a fit.
- Keep the case list as plain Python data (frozen dataclasses), so Python
  3.10 needs no TOML reader.
- For RS58, pick among the caches under `/cumulus/edeno/lowocc/` (loader:
  `/cumulus/edeno/lowocc/rs58/rs58_cache.py`) and say which in the case.
- Extend the smoke test's glob to `benchmarks/record/`.

## Validation

Behaviour:

- **Hard:** position error on a hand-built posterior with known answer,
  including a bin where the non-local states carry almost no probability (the
  renormalized posterior must stay finite or the bin must be excluded and
  counted; choose one and state it).
- **Hard:** the held-out split never overlaps the fitting part, for a length
  that is not a multiple of five.
- **Hard:** `case_key` changes when any field of a case changes and does not
  change when the list is reordered.
- **Hard:** each invariant check catches a planted violation.
- **Hard:** a case made to raise still writes a row with
  `exit_status: "error"` and exits non-zero.
- **Hard:** both simulated cases run end to end on CPU, plain and
  instrumented; every field in the contract is present with the stated type.
  Keep them small enough for PR CI (the suite's goal is 10–20 minutes).
- **Hard:** `profile_em.py` on its simulated session reports the same step
  names before and after the profiler moves (capture before changing).

Evidence:

- One real spine case on a breeze A100 under the GPU rule, plain and
  instrumented. Report the rows, that steps sum to a little more than the
  plain first call, and the wall time of one process.
- Ruff, ruff format and strict mypy as CI runs them.

## Out of scope

- Comparing rows (phase 2), queueing and GPU selection (phase 3).
- Changing package code to split filter from smoother. If a change is needed,
  describe it and stop; it is a separate, numerically reviewed PR.
- Rewriting or removing the other 23 benchmark scripts.
