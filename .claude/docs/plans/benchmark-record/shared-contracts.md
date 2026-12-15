# Shared contracts

[← back to PLAN.md](PLAN.md)

What the phases agree on. These names are fixed so the phases can be built
separately. Change one only by editing this file and telling whoever is
building the other phases.

## Files in the repository

All under `benchmarks/record/` on `main`:

| File | Responsibility | Phase |
| --- | --- | --- |
| `cases.py` | The case list and `case_key` | 1 |
| `run_case.py` | One process: one case, one commit, one repetition → one row | 1 |
| `recordings.py` | Load a recording and cut it into the five cross-validation folds | 1 |
| `scores.py` | Held-out log-likelihood, position error (pooled over folds), invariants (pure functions on arrays) | 1 |
| `stages.py` | The step profiler, moved out of `benchmarks/profile_em.py` | 1 |
| `rules.py` | Comparability, floor, ranges-separate, flags (pure functions on rows) | 2 |
| `report.py` | Report and `LATEST.md` text from flags; `report.py RECORD [--commit SHA] [--report-file PATH]` rewrites `LATEST.md`, then prints or writes a point's report | 2 |
| `show.py` | The read command | 2 |
| `movement.py` | Largest output change between two saved outputs | 3 |
| `queue_runner.sh` | Run every case for one commit on breeze | 3 |
| `follow_up.py` | Find the merge that moved one case | 4 |

Tests go in `tests/benchmarks_record/`.

## The row

One JSON object per line. One process writes one row.

**Identity** (every row):

| Field | Type | Meaning |
| --- | --- | --- |
| `kind` | str | `"run"` or `"movement"` |
| `case` | str | Case name, for example `spine/clusterless_kde` |
| `case_key` | str | First 12 hex characters of a SHA-256 over the case's fields that have no default or differ from it, so a new field with a default leaves existing keys alone. Changing a default changes what a case runs without changing its key: it needs a `method_version` bump |
| `method_version` | int | Raised by hand only when what is measured changes |
| `commit` | str | Full SHA of the measured package |
| `commit_date` | str | Committer timestamp with time and offset, as `git log -1 --format=%cI` prints it. The runner refuses anything else |
| `ref_kind` | str | `"main"` or `"branch"` |
| `ref_name` | str | Branch name, or `"main"` |
| `host` | str | Machine name |
| `device_kind` | str | `"cpu"`, or the GPU's name as JAX reports it |
| `jax`, `numpy`, `python` | str | Versions |
| `x64` | bool | `jax.config.x64_enabled` |
| `xla_flags` | str | `XLA_FLAGS`, or `""` |
| `run_started` | str | ISO time, UTC |

**Run rows** add:

| Field | Type | Meaning |
| --- | --- | --- |
| `repetition` | int | 0, 1, 2 |
| `process_kind` | str | `"plain"` or `"instrumented"` |
| `exit_status` | str | `"ok"`, `"error"`, `"contaminated"` |
| `error` | str or null | Last line of the traceback. The runner writes an error row before measuring ("the process ended before the case finished (killed or crashed)") and overwrites it at the end, so a killed process still leaves a row |
| `runner_sha256`, `recording_sha256` | str | For audit |
| `package_path` | str | Where `non_local_detector` was imported from |
| `fit_first_s`, `predict_first_s` | float or null | First call in the process, compilation included: the fit of fold 0 and the decode of the case's window by that model. Both are null in EM cases: they do not call `fit` separately, and EM over the whole session has already compiled the decode |
| `predict_repeat_s` | float | The same predict call made again. In EM cases, the one decode after EM |
| `em_first_s` | float or null | `estimate_parameters(max_iter=3)` on a fresh detector (it fits internally), over the whole session with fold 0's training mask; EM cases only |
| `fit_host_peak_bytes`, `predict_host_peak_bytes` | int or null | Peak RSS during the phase (fold 0, before the other folds run); the fit one is null in EM cases, where the predict one is the peak of a decode EM already compiled |
| `em_host_peak_bytes`, `em_device_peak_bytes` | int or null | The same two peaks for the estimation phase; null outside EM cases |
| `fit_device_peak_bytes`, `predict_device_peak_bytes` | int or null | GPU peak bytes in use; null on CPU. JAX cannot reset the peak, so the predict figure is the largest of fit, EM and predict |
| `heldout_log_likelihood_per_s` | float | Sum over the folds of the held-out stretch's marginal log-likelihood ÷ the total held-out seconds decoded |
| `position_error_cm` | float or null | Median over the scored bins of all folds pooled. On an environment with a track graph the distance is along the track between bin centres (`Environment.get_manifold_distances`); otherwise Euclidean. See [phase 1](phase-1-case-runner.md). Null when the case's output has no position posterior (checkpointed compact); NaN when computed but undefined |
| `position_error_excluded_bins` | int or null | Held-out running bins left out because the summed non-local mass was zero or non-finite, summed over the folds; null exactly when `position_error_cm` is null by design |
| `nonlocal_probability_share` | float or null | Mean probability in the two non-local states over the scored bins of all folds pooled; null for decoders |
| `invariants` | object | `rows_sum_to_one_max_deviation`, `state_probabilities_in_range`, `nan_outside_off_track`, `inf_count` |
| `invariants_ok` | bool | All of the above pass |
| `saved_output` | str | Path of the saved arrays on `/cumulus` |
| `steps` | list or null | Instrumented rows only: `{name, seconds, compile_seconds, compile_count}` |
| `steps_combined` | list | Steps with no target on the measured commit, for example `["filter", "smoother"]`: they are not timed on their own, and their time is in the step that encloses them |

In an instrumented row the timing, memory and score fields are null: its
purpose is the `steps` list. It fits and decodes fold 0 only.

## Cross-validation

Scores are cross-validated over five contiguous fifths of the session's
decode grid: fold `k` holds out bins `[k·n/5, (k+1)·n/5)`.

- A fold's fit gets the whole recording's tracking samples and spikes, with
  `is_training` true only for running samples outside the held-out fifth
  widened by one tracking sample on each side (a spike between a training
  sample and a masked one would otherwise keep interpolated weight).
- Each fold's held-out fifth, clipped to the case's decode window, is decoded
  on its own by the model fitted without it, so each scored bin is scored
  once by a fit that did not see it. A fold with no held-out bin inside the
  window is neither fitted nor scored; fold 0 is always fitted and timed.
- A case's decode window is the whole recording, or its first `decode_rows`
  bins (the `cpu/` cases: the window lies inside the first fifth, so one fit).
- Timings, peaks, invariants and the saved arrays come from fold 0's fit and
  its decode of the whole window, measured before the other folds run.
- EM cases run `estimate_parameters` over the whole session for each fold with
  that fold's training mask. The encoding models have not seen the held-out
  fifth; the transition parameters have.

**Movement rows** (written on breeze, one per case and baseline) add:

| Field | Type | Meaning |
| --- | --- | --- |
| `against_commit` | str | The baseline's commit |
| `against_role` | str | `"previous"` or `"reference"` |
| `state_probability_max_abs` | float | Largest change in state probabilities |
| `posterior_max_abs` | float | Largest change over the sampled posterior rows |
| `floor_state_probability_max_abs`, `floor_posterior_max_abs` | float | The same two numbers between repetitions of one commit (the larger of the two commits' floors) |

As on 2026-12-13: the change is the baseline's first repetition against each
repetition of the new point, taking the largest; a commit's floor is its
first repetition against its other repetitions.

## What can be compared

Two rows are comparable when they agree on `case`, `case_key`,
`method_version`, `host`, `device_kind`, `jax` and `x64`. Anything else is
refused, naming the field that differs.

## The rules

From the design, restated for the code:

- A **point** is all rows for one commit. Only `ref_kind == "main"` points
  can be a baseline.
- **Timing** (`fit_first_s`, `predict_first_s`, `em_first_s`) and **memory**
  (the six peaks): flagged when the ranges over the `"ok"` plain repetitions
  do not overlap. A device-peak change under 128 MiB is not flagged, because
  the allocator reports whole blocks.
- **Scores** (`heldout_log_likelihood_per_s`, `position_error_cm`): flagged
  when the two ranges do not overlap. On CPU, repetitions agree exactly, so
  any change is flagged. A NaN or infinite score in an `"ok"` plain row is
  flagged `"worse"` whatever the baseline holds. A null score is flagged only
  when the baseline has a finite value for it; null on both sides is not a
  measurement for that case and says nothing.
- **Movement:** flagged when either number exceeds its floor.
- **Invariants:** flagged when any plain row has `invariants_ok == false`.
- `predict_repeat_s`, `nonlocal_probability_share` and `steps` never raise a
  flag. They are printed beside one.
- Every flag carries a direction: `"worse"`, `"better"` or `"changed"`.
  Improvements are reported too; that is how a fix is confirmed.
- Each point is compared with the previous `main` point and with the
  reference. The previous point is chosen per case: the latest earlier `main`
  point with an ok plain run of that case (`rules.previous_in_effect`), so a
  partial point or one where the case only failed does not hide a change.
  `LATEST.md` shows, per case, the latest `main` point with any row of it. A
  point's comparability group for a case is set by its latest-started row
  with non-null environment fields.
- An acknowledgement names the recorded point where the flag first appears.
  It moves the reference for that case and measurement to that commit, for
  later points. One acknowledgement covers both output-movement measurements.
  Acknowledgements that match no recorded point are listed in the report.
- Rows without a commit or a readable date are listed, not fatal. A changed
  `recording_sha256` between compared points is a note beside the numbers.
- `rules.reference_in_effect` returns the reference commit for a case and
  measurement at a target; movement rows with role `"reference"` are written
  against it, and rows with role `"previous"` against
  `rules.previous_in_effect`. A movement row whose baseline is no longer the
  one in effect is listed as stale, not compared.

## The record branch

Branch `benchmark-record`, never merged into `main`:

```
README.md
LATEST.md                       current numbers, open flags, acknowledged flags
reference.json                  {"commit": "<sha>"}
acknowledged.jsonl              {case, measurement, commit, reason, date}
rows/<date>_<sha7>.jsonl        one file per point (date = first 10 characters of commit_date)
reports/<run_date>_<sha7>.md    one file per run
```

## On `/cumulus`

```
/cumulus/edeno/nld-benchmark-record/
  README.md  STATUS.md
  record/           clone of the record branch (the runner commits here)
  tools/            checkout of main: the runner code in use
  venv/             the record's own environment
  trees/<sha>/      git archive of each measured commit
  raw/<sha>/<case>/ logs and saved arrays, per repetition
  status/  logs/  claims/
```

## Taking a GPU

The rule in `/cumulus/edeno/pr_realdata/scripts/runner.sh` (functions
`gpu_idle`, `claim`, `release`, and the contamination poll): a GPU is taken
when, over 60 s, utilization is 0% and other people's processes hold under
2 GiB, and no claim directory of ours exists for it. It is rechecked before
every case. A new foreign process during a case marks it contaminated.

The record uses one GPU. Before each case it reads
`/cumulus/edeno/lowocc/benchmark/eval/MAX_GPUS` and waits while
`/cumulus/edeno/lowocc/benchmark/eval/PAUSE` exists.
