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
| `recordings.py` | Load a recording and split it into fitting and held-out parts | 1 |
| `scores.py` | Held-out log-likelihood, position error, invariants (pure functions on arrays) | 1 |
| `stages.py` | The step profiler, moved out of `benchmarks/profile_em.py` | 1 |
| `rules.py` | Comparability, floor, ranges-separate, flags (pure functions on rows) | 2 |
| `report.py` | Report and `LATEST.md` text from flags | 2 |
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
| `case_key` | str | First 12 hex characters of a SHA-256 over the case's fields |
| `method_version` | int | Raised by hand only when what is measured changes |
| `commit` | str | Full SHA of the measured package |
| `commit_date` | str | ISO date of that commit |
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
| `error` | str or null | Last line of the traceback |
| `runner_sha256`, `recording_sha256` | str | For audit |
| `package_path` | str | Where `non_local_detector` was imported from |
| `fit_first_s`, `predict_first_s` | float | First call in the process, compilation included |
| `predict_repeat_s` | float | The same predict call made again |
| `em_first_s` | float or null | `estimate_parameters`, EM cases only |
| `fit_host_peak_bytes`, `predict_host_peak_bytes` | int | Peak RSS during the phase |
| `fit_device_peak_bytes`, `predict_device_peak_bytes` | int or null | GPU peak bytes in use; null on CPU |
| `heldout_log_likelihood_per_s` | float | Marginal log-likelihood of the held-out part ÷ its seconds |
| `position_error_cm` | float | See [phase 1](phase-1-case-runner.md) |
| `nonlocal_probability_share` | float or null | Mean probability in the two non-local states over the scored bins; null for decoders |
| `invariants` | object | `rows_sum_to_one_max_deviation`, `state_probabilities_in_range`, `nan_outside_off_track`, `inf_count` |
| `invariants_ok` | bool | All of the above pass |
| `saved_output` | str | Path of the saved arrays on `/cumulus` |
| `steps` | list or null | Instrumented rows only: `{name, seconds, compile_seconds, compile_count}` |
| `steps_combined` | list | Names recorded as one step, for example `["filter", "smoother"]` |

In an instrumented row the timing, memory and score fields are null: its
purpose is the `steps` list.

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
  (the four peaks): flagged when the ranges over the `"ok"` plain repetitions
  do not overlap. A device-peak change under 128 MiB is not flagged, because
  the allocator reports whole blocks.
- **Scores** (`heldout_log_likelihood_per_s`, `position_error_cm`): flagged
  when the two ranges do not overlap. On CPU, repetitions agree exactly, so
  any change is flagged.
- **Movement:** flagged when either number exceeds its floor.
- **Invariants:** flagged when any plain row has `invariants_ok == false`.
- `predict_repeat_s`, `nonlocal_probability_share` and `steps` never raise a
  flag. They are printed beside one.
- Every flag carries a direction: `"worse"`, `"better"` or `"changed"`.
  Improvements are reported too; that is how a fix is confirmed.
- Each point is compared with the previous `main` point and with the
  reference. An acknowledged flag moves the reference for that case and
  measurement to the acknowledged commit.

## The record branch

Branch `benchmark-record`, never merged into `main`:

```
README.md
LATEST.md                       current numbers, open flags, acknowledged flags
reference.json                  {"commit": "<sha>"}
acknowledged.jsonl              {case, measurement, commit, reason, date}
rows/<commit_date>_<sha7>.jsonl one file per point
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
