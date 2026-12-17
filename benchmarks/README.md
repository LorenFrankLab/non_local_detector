# Benchmarks

Reproducible performance and determinism measurements for `non_local_detector`.
Each script is standalone: run it with the project environment and pass `--help`
for its options.

```bash
uv run python benchmarks/<script>.py --help
```

`tests/test_benchmark_scripts.py` runs every script's
`--help` in the test suite. A script that stops importing against the current
package fails CI instead of silently going stale.

## Measurement conventions

New and updated scripts follow the
[JAX benchmarking guide](https://docs.jax.dev/en/latest/benchmarking.html):

- Time compilation plus the first call separately from steady-state execution.
- Warm up, call `jax.block_until_ready` at every timing boundary, and report
  min/median/max over at least five repetitions.
- Keep shapes and dtypes fixed within a measurement. Report how many executables
  a range of shapes creates when shapes vary in production.
- Check outputs against a reference while timing them.
- Record the device, JAX version, x64 setting and a hash of the measured source
  in the report, so results stay attributable after the code changes.
  `compare_prediction_modes.provenance(__file__)` returns the package-source and
  script hashes, x64 setting, `XLA_FLAGS` and device kind.
- Record actual output dtypes as well as x64 configuration. Native checkpointed
  posteriors remain float32 when x64 is enabled. `compare_prediction_modes.py
  --mode reference64` runs the numerical HMM in float64 after promoting fixed
  float32 likelihood values and fixed fitted model parameters; it measures inference
  precision, not end-to-end float64 fitting or likelihood accuracy. Set
  `JAX_ENABLE_X64=1` and pair with an x64-disabled compact run at the same chunk
  size. Reports distinguish likelihood computation from inference-input dtypes.
- For memory, record XLA's compiled buffer sizes (`memory_analysis()`) or device
  peaks. Use an xprof trace for transient workspace and kernel-level time.

## GPU runs

- Pick an idle device first. `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`
  shows memory and utilization, and `nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv`
  shows which processes are on each device.
- Then set the device and disable preallocation:
  `export CUDA_VISIBLE_DEVICES=<idle index> XLA_PYTHON_CLIENT_PREALLOCATE=false`.
- Run long jobs inside `tmux`.
- Scripts that accept `--require-backend gpu` refuse to fall back to CPU.

To compare against an earlier commit, run the script from a `git archive` of
that commit. Alternatively, put the old `src/` first on `PYTHONPATH` and run
the current script; scripts that inspect the package handle older function
names.

## The benchmark record

`benchmarks/record/` measures a fixed list of cases, so results can be
compared across commits: the package's models and likelihoods on three real
recordings, plus variations of the two KDE algorithms (CPU, 2-D, chunked,
compact, EM, decoder, and float64 detectors and decoders) and EM with the
probe mixture.
`record/run_case.py` measures one case once and writes one JSON row to
`<output>/<plain|instrumented>-r<repetition>.json`; a plain run also saves the
decode's state probabilities and sampled posterior rows next to it (`.npz`).

```bash
uv run python benchmarks/record/run_case.py --list
uv run python benchmarks/record/run_case.py \
    --case simulated/sorted_spikes_kde --repetition 0 --output results/sorted
uv run python benchmarks/record/run_case.py --instrumented \
    --case simulated/sorted_spikes_kde --repetition 0 --output results/sorted
```

- Scores are cross-validated over five folds: fold `k` holds out the `k`-th
  contiguous fifth of the decode grid, bins `[k·n/5, (k+1)·n/5)`, so every
  bin is held out by exactly one fold. A fold's fit gets the whole
  recording, with the tracking samples inside its held-out fifth, and the
  sample on each side of it, left out of `is_training` (running samples
  elsewhere train the encoding models). A spike takes the weight
  interpolated from its two bracketing samples, so no spike inside the
  held-out fifth has training weight.
- A plain run times fold 0: its first `fit` (an EM case instead times its
  first `estimate_parameters`, at its default options, which fits the
  detector itself) and the first `predict` of the case's decode window (the
  whole recording, or for the `cpu/` cases its first 100,000 bins), with
  compilation, then a repeated `predict`. It checks that decode's invariants
  and saves its arrays. Then every fold's model decodes the part of its
  held-out fifth inside the window on its own, so each scored bin is scored
  once, by a model whose encoding never saw it. A fold whose fifth has no
  bin in the window is neither fitted nor scored: the `cpu/` cases' window
  lies inside the first fifth, so they fit once. The scores pool those
  decodes:
  log-likelihood per second (summed over the held-out seconds), median
  position error while running over the pooled bins and the bins it had to
  leave out, and non-local probability share. On a track the position error
  is the distance along the track between the centres of the two positions'
  bins (`Environment.get_manifold_distances`), not the difference in linear
  position, which is no distance between arms; in 2-D it is Euclidean. A
  score the case cannot give is null (position error of a compact decode,
  non-local share of a decoder); a score computed but undefined is NaN.
- In EM cases each fold runs `estimate_parameters` on its training folds
  only. EM needs one uniform time grid, which the bins around a middle fold
  are not, so the held-out bins stay in the grid marked `is_missing`: their
  spikes inform neither the transitions nor the encoding models. EM has then
  already decoded the bins the timed decode covers, so that decode reuses EM's
  compiled programs: it is recorded as `predict_repeat_s`, `predict_first_s`
  is null, and `predict_host_peak_bytes` / `predict_device_peak_bytes` are
  the peaks of a decode EM already compiled. The decode steps of an
  instrumented EM row are likewise those of an already compiled decode.
- A plain run fits once per scored fold (five times when the window is the
  whole recording), so it takes several times as long as one fit and decode; the timings and peaks are fold 0's, measured before the other
  folds run, and each fold's model is released before the next is fitted.
- Rows are written by Python's `json` and may hold a bare `NaN`, which strict
  JSON readers such as `jq` reject; read them with Python's `json` or pandas.
- Host peaks are per phase. Device peaks are cumulative: JAX cannot reset
  `peak_bytes_in_use`, so `predict_device_peak_bytes` is the largest of the
  fit (or EM) and predict peaks.
- `--instrumented` times each internal step instead (`record/stages.py`, the
  same profiler `profile_em.py` uses) and leaves the headline numbers empty.
  `steps_combined` lists the steps with no target on the measured commit;
  their time is folded into the step that encloses them (for example `filter`
  and `smoother` into `filter_smoother`).
- Run every repetition in its own process. A persistent compile cache
  (`JAX_COMPILATION_CACHE_DIR`) is refused and BLAS threads default to 4.
  Device preallocation is turned off because the GPUs are shared and JAX's
  default would reserve most of a card.
- To measure another commit, put its `src/` first on `PYTHONPATH` and pass
  `--commit`, `--commit-date` (as `git log -1 --format=%cI` prints it),
  `--ref-kind` and `--ref-name`; git is asked about the imported package only
  for the ones not given, and a `git archive` tree has no git metadata.
- The real cases read their recordings from `/cumulus/edeno/` and run on a GPU
  except the `cpu/` ones. The `simulated/` cases run on CPU in seconds and are
  not part of the record.
- `--list` shows each case's `case_key`, a hash of the settings it sets away
  from their defaults (including the place bin size, where a case sets it
  rather than taking the recording's own): changing a case's settings gives it
  a new key, so rows measured under different settings are never compared.
  Adding a `Case` field with a default leaves every key alone; changing a
  default changes what cases run without changing their keys, so raise
  `METHOD_VERSION` in `record/run_case.py` with it. When the code changes what
  only some cases measure, raise those cases' `revision` instead: the others
  stay comparable with their recorded rows.

### Recording a point

A point is every case of the record measured for one commit: three plain
processes and one instrumented process per case. `record/queue_runner.sh` runs
one point on the measuring host (breeze). Start it in tmux and leave it:

```bash
tmux new -d -s nld_record_main 'bash /cumulus/edeno/nld-benchmark-record/tools/benchmarks/record/queue_runner.sh main'
REF_KIND=main REF_NAME=main bash .../queue_runner.sh <sha> main_<sha7>   # a past main commit
```

- The commit is resolved once, at the first start, and kept; main moving
  later does not change the point. Killed and started again with the same
  arguments, the runner resumes: a process is done when its row file exists,
  and a process that failed or timed out leaves an error row, so it is not
  run again under that name. A finished run name is refused; give each run
  its own name. A new name runs the failed processes of its cases again (all
  cases, or those in `CASES`) and keeps the ok rows.
- To record a commit again under a new environment, as a report asks when two
  points differ in JAX version, update the record's venv and start a run of
  that commit under a new name. Its cases are measured again into directories
  of their own, and the point then holds the rows of both environments: later
  points are compared with it in the new one, and it is compared with earlier
  points in the old one.
- Each commit is measured from its own `git archive` of `src/` under
  `trees/<sha>`, with the record's own venv and the case code from `tools/`.
  `finish_point.py` refuses a row that imported the package from anywhere else.
- GPUs are shared with other queues on the host: a GPU is taken only when it
  has been idle for 60 s, under the same locks, `MAX_GPUS` cap and `PAUSE`
  file as those queues. A process during which someone else's job appears
  on its GPU is set aside and run again in a later pass.
- At the end, `record/finish_point.py` writes `rows/<date>_<sha7>.jsonl`
  (the rows, plus the output movement against the previous point and the
  reference, from `record/movement.py`), the point's report and `LATEST.md`,
  and commits them in the record clone. The measuring host cannot push;
  `record/push_loop.sh`, in tmux on zephyr, pushes the record branch, and
  only that branch, whenever the clone is ahead.

To find which merge moved one case between two points, `record/follow_up.py
--case <name> --measurement <measurement> --between <earlier> <later>`
bisects the first-parent commits between them. At each midpoint it records
that case only, then compares the midpoint with the earlier point under the
same rules as the reports. Each midpoint is a full run of one case, so run it
in tmux on the measuring host (the command is in its docstring). A midpoint
that cannot be placed stops the search; started again, the search measures
that midpoint's failed processes again.

The timer is `record/start_if_main_moved.py` run weekly from a tmux loop
(the command is in its docstring). It starts a run of `main` only when `main`
has moved since the record's newest `main` point. It is off unless that loop
is running.

The directory layout and the current runs are described in
`/cumulus/edeno/nld-benchmark-record/README.md` and `STATUS.md`.

### Reading the benchmark record

The record of speed, memory, accuracy and per-step time lives on the `benchmark-record` branch, never merged into `main`. Fetch it and read it from any branch or worktree, without a checkout:

```bash
git fetch origin benchmark-record
uv run python benchmarks/record/show.py        # LATEST.md: open flags, acknowledged flags, current numbers
uv run python benchmarks/record/show.py --case spine/clusterless_kde --measurement fit_first_s   # history across points
```

If the branch has not been fetched the command prints the fetch command and exits non-zero. Use it before stating that a change made something faster, smaller or more accurate, when asked whether something regressed, and before opening a performance PR.

A flag means the ranges over the ok repetitions of two points do not overlap (timing, memory, scores; a device peak must also differ by 128 MiB, and the held-out log-likelihood by 0.1 nats/s), an output moved by more than its floor, or an invariant failed. When the two ranges print alike, the flag states how far apart they are. Saved outputs that were not compared with a baseline are listed under "Not compared", not passed over. A recording or runner code that differs between compared points is listed under "Notes". Each case is compared with the latest earlier `main` point that has an ok run of it (a follow-up run of one case makes a point that holds only that case; a point where the case only failed is skipped) and with the reference; `LATEST.md` shows each case's flags and numbers from the latest `main` point with a row of it, ok or failing, and names that point. A case removed from the case list stays in `LATEST.md` with its last numbers until its rows are removed from the record. Direction is `worse`, `better` or `changed`. Flags are information; nothing fails because one exists. Rows measured in a different environment (JAX, x64, host, device) are not compared: the report names the commit to record again under the new environment.

Acknowledging a flag (the change was intended): append one line to `acknowledged.jsonl` on the record branch,

```json
{"case": "spine/clusterless_kde", "measurement": "fit_first_s", "commit": "<sha of the recorded point where the flag first appears>", "reason": "why it is accepted", "date": "2026-12-15"}
```

That is the point whose report first lists the flag, not necessarily the commit that caused it (the record holds only the commits it measured); an acknowledgement naming a commit with no rows has no effect and is listed in the report and `LATEST.md`. For that case and measurement the reference then moves to that point; the change stops being reported at later points, and a further change is reported. The two output-movement numbers (`state_probability_max_abs`, `posterior_max_abs`) come from one comparison, so acknowledging either covers both.

After editing `acknowledged.jsonl` or adding rows, regenerate `LATEST.md` in a checkout of the record branch, and optionally write one point's report:

```bash
uv run python benchmarks/record/report.py <record checkout>
uv run python benchmarks/record/report.py <record checkout> --commit <sha> --report-file <record checkout>/reports/<date>_<sha7>.md
```

## Scripts

| Script | Measures | Typical use |
| --- | --- | --- |
| `compare_model_formats.py` | For a fitted detector pickle: file size and median save and load times as a pickle and in the `save_model` format, `read_model_summary` time, and with `--predict-inputs` (a pickled dict of `predict` arguments) the largest posterior difference between the two loaded detectors. | `python benchmarks/compare_model_formats.py detector.pkl --predict-inputs inputs.pkl` |
| `compare_prediction_modes.py` | One fit and prediction of a simulated 2-D recording: fit time, compile and warm prediction time, peak host RSS and device memory, saved state probabilities and actual output dtypes. Modes are `dense`, `chunked` (`n_chunks`), checkpointed `compact`, and benchmark-only `reference64` HMM inference with fixed float32 observations. `--algorithm` selects a likelihood and `--rate-spread` gives units different spike rates. Works on older checkouts via `PYTHONPATH` and refuses modes they lack. | One configuration per process: `--family --mode --duration --arena --bin-size` |
| `benchmark_em.py` | EM parameter estimation (`estimate_parameters`) on the same simulated session: first and warm wall time, iterations, marginal log-likelihoods, peak host RSS and device memory. EM uses the dense filter/smoother. | `--family --duration --bin-size --max-iter [--algorithm]` |
| `profile_em.py` | Splits EM (`estimate_parameters`) into nested stages: the internal fit (environment and all-pairs distances, transitions, encoding fit), each E-step's likelihood and filter/smoother (its filter and smoother passes; dense, or the checkpointed driver with `--transition-representation`), the encoding and discrete M-steps, and the conversion of results. The profiler lives in `record/stages.py`. Records inclusive and exclusive seconds, XLA compiles attributed to the triggering stage, and device/host peak increases, for a compiling run, an uninstrumented warm run and an instrumented warm run. Runs on a real recording `.npz` (linearized track or `--environment 2d`) or the simulated session; `--xprof-dir` traces one warm iteration with stage annotations, `--cprofile` lists host hot spots. | `--recording FILE --duration --bin-size --max-iter`, or `--simulated {sorted,clusterless}` |
| `profile_checkpointed_prediction.py` | Splits one warm checkpointed compact prediction into stages: local, non-local and no-spike likelihoods (forward pass and replay), forward/backward kernels, checkpoint I/O and the remainder. Uses the `compare_prediction_modes.py` workload. | Finding bottlenecks: `--family --duration --bin-size` |
| `profile_compilations.py` | XLA compilations during a first checkpointed compact prediction of the same workload, by function (count and seconds), then warm prediction time; saves state probabilities for comparison between source trees. `--algorithm` selects a likelihood. | Compile-time changes: `--family --algorithm --encoding-duration` |
| `benchmark_checkpoint_scan_steps.py` | Per-step cost of the jitted forward/backward chunk kernels with the restricted structured transition operator of the same detector workload, plus fusions and cuBLAS calls launched per step. `--xprof-dir` traces one warm chunk of each. | Transition-operator changes: `--chunk-size --bin-size` |
| `benchmark_spike_row_reduction.py` | Deterministic segmented-scan spike-row reduction versus scatter (and the serial loop in older checkouts). Reports compile and steady-state time, XLA temp bytes, agreement with scatter, and recompilation across spike counts. | GPU: `--require-backend gpu`; about 5 min on an A100 |
| `check_likelihood_determinism.py` | Bitwise repeatability of clusterless likelihoods: 4 algorithms × default/collision-heavy cases. Exits nonzero on drift and records digests for cross-run comparison. | After reduction or likelihood changes, on CPU and GPU (`JAX_ENABLE_X64=0/1`) |
| `benchmark_chunk_likelihood_runtime.py` | One 500-row likelihood chunk on 60 s and 1 h recordings, per backend. Optionally measures spike-ordering reuse (`--compare-ordering`). | `OUTPUT_DIR [--spikes-per-second N]` |
| `benchmark_chunk_likelihood_memory.py` | How a chunk's likelihood scales with chunk rows and selected spikes. | `--quick`, or `--sweep all` |
| `benchmark_checkpointed_inference.py` | Checkpointed filter/smoother runtime, RSS and checkpoint bytes on synthetic likelihoods. | `--rows --bins --chunk-size` |
| `benchmark_replay_cache.py` | Exact likelihood replay compared with a bounded disk-cache prototype. | `--platform {cpu,gpu}` |
| `benchmark_native_pipeline.py` | End-to-end detector prediction with explicit host/device budgets. | `--family --platform --arena ...`; hour-scale runs take hours |
| `benchmark_transition_operators.py` | Structured transition products against dense fallbacks. | `--extent --bin-size --dtype` |
| `benchmark_likelihood_kernels.py` | Likelihood kernels compared with a baseline source tree. | `--baseline-dir --output-dir` |
| `benchmark_kde_buckets.py` | Experimental weighted KDE sample buckets (does not change fitted models). | `--output [--x64]` |
| `benchmark_gaussian_numerics.py` | Gaussian score/EM runtime, compiled buffers and preserved outputs. | `OUTPUT_DIR --samples --components` |
| `benchmark_hmm_conditioning.py` | Compiled HMM kernels compared with a Git baseline or a saved core. | `--baseline-ref` |
| `benchmark_sorted_spikes_diffusion.py` | Sorted-spikes diffusion eigendecomposition, diffusion and fit cost across grid sizes. | `[--neurons N] [--bin-sizes ...]` |
| `benchmark_kde_distance.py` | First-call and warm log KDE kernel runtime, checked against NumPy Gaussian values. | `[--eval-points N --samples N --dimensions N]` |
| `benchmark_clusterless_diffusion.py` | First-call and warm clusterless diffusion/KDE prediction time on a large 2D grid. | `[--grid-side N --encoding-spikes N --decoding-spikes N]` |
| `qualify_long_encoding.py` | Long-encoding linear KDE compared with independent float64 references. | `--output-dir --platform` |

Measured results backing documented claims live in
`docs/performance_artifacts/`. Those records keep the script paths that were
current when they were produced.
