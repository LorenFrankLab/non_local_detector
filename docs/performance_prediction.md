# Checkpointed prediction

These opt-in APIs build on the 0.7 time/Hz contracts. Existing `fit()` and
`predict()` calls keep their dense behavior; a `predict()` call given a
`result_path` runs checkpointed without naming the mode. The modes apply to
prediction with fitted parameters. Viterbi keeps its dense algorithm; EM runs
on the same checkpointed driver when its default `"auto"` (or `"structured"`)
chooses it, or when it is given a `result_path` (see
[hardware_settings.md](hardware_settings.md#parameter-estimation-em)). For
suggested settings on 24 GB GPUs, A100s and CPUs, see
[hardware_settings.md](hardware_settings.md).

Fit a supported Cartesian model without constructing a combined dense
transition matrix:

```python
detector.fit(
    position_time=position_time,
    position=position,
    spike_times=encoding_spikes,
    encoding_time_range=[encoding_start, encoding_stop],
    transition_representation="structured",
)

probabilities = detector.predict(
    spike_times=decoding_spikes,
    position_time=position_time,
    position=position,
    time_edges=time_edges,
    inference_mode="checkpointed",
    output_mode="compact",
    return_outputs=["filter", "predictive"],
)
```

Clusterless calls also provide `spike_waveform_features` at fit and prediction.
All times are seconds. Decode edges retain the uniform-grid contract described
in [time_grid_migration.md](time_grid_migration.md).

## Choose the result you need

| Mode | Result | Storage |
| --- | --- | --- |
| Default dense prediction | Full smoothed posterior and state probabilities | In memory, proportional to recording length × hidden bins |
| Checkpointed compact | Smoothed state probabilities; optional filtered and predictive state probabilities | In memory, proportional to recording length × discrete states |
| Checkpointed spatial (what a `result_path` alone selects) | Full smoothed posterior and state probabilities; optional spatial outputs | Incremental directory store; spatial arrays are lazy |

Compact prediction still runs the complete spatial HMM. It reduces each requested
output while the spatial chunk is available. Spatial working memory depends on
`chunk_size`, not the entire recording length. Recording inputs, coordinates,
diagnostics and compact outputs still grow with recording length. Boundary
messages go to disk and are replayed during backward smoothing; likelihoods are
evaluated twice. Replay compares a checksum of each likelihood chunk and fails
if its values change between passes. Keep fitted parameters and callback inputs fixed
throughout prediction.

Chunking bounds forward/backward arrays and likelihood output rows. Likelihood
workspaces need a separate budget: by default, non-local `clusterless_kde`
prediction constructs an encoding-event × spatial-bin position kernel.
Reducing `chunk_size` does not remove it. Include encoding data, this kernel
and compiled executables in host/device preflight; large encoding populations
do not inherit the HMM memory guarantee.

For longer training sets, `clusterless_kde` can also tile encoding samples and
position queries during non-local prediction:

`clusterless_algorithm_params` replaces the detector's default parameter
dictionary. For `clusterless_kde` that dictionary is empty, so the fit's own
defaults apply: supplying only tile limits keeps the default bandwidths and
block size. If you had set bandwidths, keep them in the same dictionary.

```python
detector = NonLocalClusterlessDetector(
    clusterless_algorithm_params={
        "enc_tile_size": 1024,
        "pos_tile_size": 8192,
        "use_streaming": True,
    },
)
```

The fitted model carries these optional limits into prediction.
`use_streaming=True` computes the position kernel for one group of encoding
tiles at a time instead of the full encoding × position kernel of the electrode
with the most encoding spikes; it requires `enc_tile_size`, which caps the
encoding samples per group. Samples and weights remain unchanged; normalization and the
background floor apply after all encoding tiles contribute. Defaults build the
full position kernel. Local prediction bounds its kernel workspace without
these options. These limits bound kernel tiles; resident inputs, returned
arrays and differentiation storage still need budgets. Smaller tiles can
increase execution time. Use checkpointed row chunks alongside these limits
for long recordings. Other likelihood backends retain their own workspaces.

`return_outputs="filter"` adds filtered state probabilities in compact mode and
also adds the filtered spatial posterior in spatial mode. `"predictive"` adds
predictive state probabilities. `"predictive_posterior"`, `"log_likelihood"` and
`"all"` require spatial mode. The full log evidence remains available as
`results.attrs["marginal_log_likelihoods"]`.

Each name requests only its own output, alone or in a list or set: `"predictive"`
requests the state probabilities and `"predictive_posterior"` the spatial
posterior.
Checkpointed totals sum per-bin log-evidence increments in float64 on the host;
posterior calculations keep their original precision. This avoids the existing
hour-scale drift from repeatedly adding increments to a float32 total. The dense
chunked drivers (dense `predict` and EM) also sum per-row increments in float64;
only the jit-composable `filter` and `filter_covariate_dependent` functions return
a float32 running total.

Checkpointed prediction uses `chunk_size`. Leave the older `n_chunks=1` and
`cache_likelihood=False` controls at their defaults. By default each chunk holds
enough rows for its float32 likelihoods to take about 256 MiB, and at least 256
rows: 3,963 rows for a 2 cm grid of 16,930 state bins. Larger chunks spend less
time on per-chunk overhead, and working memory grows with chunk rows. For that
grid and a 30 s recording, the A100 device peak was 0.15 GB at 256 rows and
1.48 GB at the default. On CPU, where chunks live in host memory, peak RSS was
1.1 GB (sorted) and 1.0 GB (clusterless) at 256 rows against 3.3 GB for both at
the default, at about the same speed. Pass a smaller `chunk_size` to fit a
smaller budget.

The replay evaluates each chunk's likelihood again unless the forward pass kept
its rows. Unless the likelihood output is requested, the filtered and predicted
rows are kept, `2 * n_bins` float32 values per row, so a kept chunk is neither
evaluated nor filtered again; with the likelihood output, the likelihood is
kept, `n_bins` values per row, and the chunk is filtered again from it. Rows go on the device while JAX
reports memory free there beyond a reserve for the filter and smoother's
workspace (eight chunks of rows or a quarter of the device's limit, whichever
is larger; never on CPU), then in host memory within `replay_cache_bytes`, by
default up to 16 GiB or half the available host memory, whichever is smaller.
A positive `replay_cache_bytes` caps host memory only; `replay_cache_bytes=0`
keeps no rows, on the device either. Chunks beyond both budgets are
recomputed, so smaller budgets cost time, not correctness. The peak memory
figures above were measured without kept rows; with them, device and host
memory grow by up to those budgets: a 23.6 min 2-D decode at 2 cm on the A100
peaked at 9.5 GiB of device memory instead of 1.0 GiB, with host RSS 2.1 GB
instead of 10.6 GB. JAX's memory figures do not see memory other processes
hold on the same GPU, so on a shared card rows can be placed where there is no
room left; set `XLA_PYTHON_CLIENT_MEM_FRACTION` to the share of the card this
job may use, and rows that do not fit go to host memory within `replay_cache_bytes`
(the same decode with an 8 GB cap: 49.1 s, device peak 6.8 GiB).
`replay_cache_bytes=0` is the minimum-memory setting, and costs time: it keeps
no rows, so the likelihood is evaluated twice (73.6 s, device peak 1.3 GiB).
`checkpoint_dir` chooses
where temporary boundary files are written; files are removed after success or
failure. Supplying `result_path` also persists compact outputs when desired.

## Spatial outputs and selections

```python
results = detector.predict(
    spike_times=decoding_spikes,
    position_time=position_time,
    position=position,
    time_edges=time_edges,
    result_path="session-posterior",
    selected_intervals=[[10.0, 12.0], [90.0, 91.0]],
)
window = results.acausal_posterior.sel(time=slice(10.0, 10.5)).values
reopened = detector.load_results("session-posterior")
```

A `result_path` selects checkpointed prediction, and spatial output is the
default, so the call names neither. It works for every detector, with dense or
structured transitions. The options of dense prediction that contradict a
store (`inference_mode="dense"`, `n_chunks` above 1, `cache_likelihood=True`)
raise a `ValidationError` before anything is written.

Selections are ordered, non-overlapping start/stop intervals. They select bins
whose **complete edges** lie within an interval. Filtering and smoothing still
condition on the entire supplied recording, including observations outside the
requested intervals. Selections save output space; they do not reduce the amount
of inference. To select another interval later, repeat prediction with the same
recording and fitted model. Temporary checkpoints are not a resume format.

The directory contains a versioned manifest, coordinates, and bounded NumPy
chunk files. Completion publishes the directory atomically. An existing
destination is never overwritten. Failed writes clean up unpublished data;
readers reject incomplete or inconsistent manifests. State/bin coordinates,
excluded-bin NaNs, missing masks and the original final-bin closure are restored
when reopening, without needing the fitted model.

Reading maps and closes one chunk at a time. A single explicit spatial read is
limited to 512 MiB by default. Select fewer rows/bins before calling `.values`;
whole-recording NumPy conversion and ordinary xarray reductions can exceed this
limit. Set `max_read_bytes` in `predict()` or `load_results()` only for a feasible
explicit read. `save_results(..., "export.nc")` exports a compact or spatial
result to NetCDF. A spatial variable larger than the read limit is read and
written in blocks of rows within it, which needs netCDF4; without netCDF4 such
a result is refused, and the directory is the result to keep.
[hardware_settings.md](hardware_settings.md#writing-results-to-disk) covers
where to write a store and how to read it back within a memory budget.

## Transitions and unsupported configurations

`transition_representation="structured"` requires a proven operator. Supported
blocks include uniform, identity, scalar/rectangular state transitions and
untruncated separable Gaussian random walks on Cartesian Euclidean grids, with
interior holes and the same boundary scaling as the dense `RandomWalk`. Multi-bin Local states retain
their existing transition upgrades. Discrete covariate weights stay indexed by
global decode row. Structured setup also defers N-D graph all-pairs distances;
optional position kernels request exact distances in bounded batches.

Nonseparable covariance, graph/diffusion movement, directional movement,
empirical movement and custom transitions require a dense fallback unless a
specific proven operator applies; a custom transition provides one by
implementing `transition_operators.SupportsStructuredBlock`.
`transition_representation="auto"` permits that fallback under `max_dense_transition_bytes` (256 MiB by default). The budget
covers the sum of retained fallback blocks plus the temporary dense graph
distances that manifold `RandomWalk` fallbacks need. A fallback does not carry a
structured-memory guarantee. Gaussian blocks whose structured product would
underflow raise `UnsupportedTransitionError` with `"structured"` and use the
budgeted dense fallback with `"auto"`; neither changes their probabilities.

Opaque custom constructors (transitions that do not implement
`SupportsStructuredBlock`, whose `graph_distance_environment` would declare
the graph distances they read) require the dense representation, with eager all-pairs graph distances; auto mode
rejects them when graph distances are deferred because their distance-access
contract is unverified. A feasible explicit dense fit can still use them with checkpointed
prediction, but does not avoid dense setup or bound arbitrary custom workspace.

For structured models, `continuous_state_transitions_` is a read-only lazy dense
view. Feasible selections and explicit conversion are budgeted; oversized dense
access from plotting, dense prediction or Viterbi fails before allocation.
Pickling retains the compact operator. `estimate_parameters` chooses dense or
structured EM by default (`transition_representation="auto"`); structured EM
runs every E-step on the checkpointed driver, so its device workspace does not
grow with recording length (1.3 GiB for 23.6 min on a 2 cm 2-D grid), but the
rows it keeps for reuse, up to three sets of time bins × state bins per E-step
(the likelihood, filtered and predicted rows), go on the device while it has
room (18.3 GiB on that recording with the encoding model fixed when two sets
were kept, before the predicted rows were; `replay_cache_bytes=0` keeps
none). Its host memory still holds the returned posterior unless `result_path`
is given (dense EM given `chunk_size`, a `result_path` or `replay_cache_bytes`
runs on the checkpointed driver too, with its dense transition matrix), and the clusterless KDE likelihood's cost grows faster than the
recording during EM. Viterbi stays dense and is not suitable for full-hour
spatial workloads.
[hardware_settings.md](hardware_settings.md#parameter-estimation-em) lists
measured EM memory and run time.

## Missing data and sequences

Missing rows contribute a neutral observation likelihood and still propagate
the same transition once per bin. They do not reset the HMM or split the
recording. Selected output intervals also do not create independent sequences.
Use separate prediction calls with separate time grids when recordings should
have independent initial conditions. Global impossible-observation and NaN
diagnostics cover the entire recording even if only a few rows are returned.

## CPU and CUDA qualification

Both paths use JAX and the same statistical model. Transition products (dense,
covariate and structured), sorted count accumulation, linear marked-intensity
products and dense state-probability aggregation request the highest
multiplication precision so CUDA does not silently use TF32 for these
products. Native likelihood and posterior arrays remain float32; checkpointed
evidence totals use host float64. Actual float64 posterior qualification
belongs to the pure numerical core with x64 enabled.

Configure CUDA allocator reservation before starting Python when enforcing a
device budget. `benchmarks/benchmark_native_pipeline.py` defaults to
`XLA_PYTHON_CLIENT_PREALLOCATE=false` and reports active, reserved and pooled
allocation separately. The hour-scale A100 qualification runs used an allocator
fraction of 0.08 plus device-wide NVML measurements; that fraction is specific to an 80 GB
card. Application working memory, CUDA context and filesystem cache need
separate accounting.

Repeated CUDA predictions in separate processes are not bitwise identical by
default, because XLA autotuning chooses kernels in each process. For the
benchmark workload in the [validation record](https://github.com/LorenFrankLab/non_local_detector/blob/main/docs/performance_validation.md), state
probabilities from separate runs of unchanged code differed by up to 3.1e-4
(sorted KDE) and 6.3e-4 (clusterless GMM). Setting
`XLA_FLAGS=--xla_gpu_autotune_level=0` before starting Python made three A100
runs bitwise identical; warm prediction time stayed within about 5%, and first
calls took 20–32% less time. Within one
process, checkpoint replay is deterministic and checked.

Run `benchmarks/benchmark_native_pipeline.py` for native pipeline measurements and
the dedicated checkpoint, operator and likelihood scripts for component
measurements. Reports include synchronized runs, source/input hashes, dimensions,
precision, process peaks and disk usage. `--platform gpu` fails if CUDA is
unavailable. Shortened recordings and synthetic populations establish only the
configurations recorded in their reports; CPU measurements do not qualify CUDA
or smaller GPU hardware. Full-hour production claims require measured runs at
1 cm and 2 cm and declared host/device/disk budgets. See the
[validation record](https://github.com/LorenFrankLab/non_local_detector/blob/main/docs/performance_validation.md) for measured configurations,
source provenance and limits.
