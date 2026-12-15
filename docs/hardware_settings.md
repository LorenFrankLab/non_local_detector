# Settings for your hardware

This page suggests settings for three kinds of machine: an 80 GB A100, a GPU
with 24 GB of memory, and a CPU-only computer. It covers decoding with a fitted
model and parameter estimation (EM). How the decoding modes work is described in
[performance_prediction.md](performance_prediction.md).

Decoding numbers come from the benchmark workloads in
[performance_validation.md](https://github.com/LorenFrankLab/non_local_detector/blob/main/docs/performance_validation.md): a simulated 180 × 180 cm
arena, 2 ms bins, 10 s of encoding, 64 sorted units at 5 Hz or 8 clusterless
electrodes at 20 Hz with four waveform features, using the default likelihoods
(sorted and clusterless KDE), float32 and JAX 0.9.0; memory for the other
likelihood algorithms was not measured. EM, allocator-pool and graph-distance
numbers come from `docs/performance_artifacts/em/` (the same populations, 60 s
sessions, 3 EM iterations). The runs used an A100 80 GB and an Apple M1 Max
laptop (10 cores, 64 GB). No 24 GB card was used: decoding was checked on the
A100 with its allocator limited to 4 GB and 8 GB pools, and the 24 GB EM entries
compare an uncapped A100 peak with 24 GB. Speed on a 24 GB card is unmeasured.
Your populations, encoding length and grid change these numbers; time a short
segment of your own data before a long run.

## Summary

| | A100 80 GB | 24 GB GPU | CPU |
| --- | --- | --- | --- |
| Decoding mode | Structured fit, checkpointed prediction | Same | Same |
| `chunk_size` | Default | Default | Default; `256` cuts RAM about 3× at similar speed |
| Decoding memory, 1–2 cm | About 1.5 GB of device memory without kept rows; with them up to one more set of time bins × state bins (9.5 GiB for a 23.6 min 2-D decode at 2 cm) | Fits; measured within a 4 GB pool | 3.3–3.5 GB of RAM at 2 cm (4.0 GB with 256 units; about 1 GB with `chunk_size=256`) |
| Decoding one hour at 2 cm | 6 min (sorted), 11 min (clusterless), including compilation | Not measured | About 30 min (projected from 30 s runs) |
| EM | Structured EM: 23.6 min at 2 cm, 3 iterations with the encoding model fixed in 256.5 s (sorted) and 330.3 s (clusterless), peaking at 18.3 GiB of device memory with kept rows (1.3 GiB without); dense EM needed `n_chunks=8` and 56 GB there | Structured EM should fit (2.4–3.6 GB device peaks on the A100, 2–4 cm); dense EM: 60 s at 2 cm (15.5 GB on the A100) | Dense EM: 60 s at 4 cm took 8–9 min and 10 GB of RAM; structured EM on CPU not measured |
| Precision | float32 (default) | float32; float64 is slow on most 24 GB cards | float32 |

## GPU setup

Set these environment variables before starting Python:

- `CUDA_VISIBLE_DEVICES=<index>` picks the card. On a shared machine, choose an
  idle one first (`nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv`).
- `XLA_PYTHON_CLIENT_PREALLOCATE=false` stops JAX from reserving most of the
  card at startup, so other jobs can share it. Leave preallocation on if the
  card is yours alone.
- To hold a run to a memory budget, keep preallocation on and set
  `XLA_PYTHON_CLIENT_MEM_FRACTION` to the budget's share of the card. For
  example, `0.30` on an 80 GB card gives 24 GB, which is how you can check
  whether a run will fit on a 24 GB card.
- `XLA_FLAGS=--xla_gpu_autotune_level=0` made three A100 runs of the benchmark
  workload in separate processes bitwise identical. Warm prediction time stayed
  within about 5%, and first calls took 20–32% less time. Without it, state
  probabilities from separate runs of unchanged code differed by up to 3.1e-4
  (sorted KDE) and 6.3e-4 (clusterless GMM).

## Decoding

Fit with `transition_representation="structured"` and predict with
`inference_mode="checkpointed"` (see
[performance_prediction.md](performance_prediction.md)). The workspace on the
device then depends on `chunk_size` and the grid, not on recording length, but
the rows kept for the backward replay (one set of time bins × state bins,
float32) also go on the device while it has room, so device memory grows with
the recording up to that budget (see `replay_cache_bytes` below). Run time is
proportional to recording length.

**Memory.** With the default `chunk_size`, 120 s recordings at 1 cm and 2 cm
peaked at 1.36–1.38 GB of device memory, the same with 4 GB and 8 GB allocator
pools, so any of these GPUs has room to spare. One hour on the A100 peaked at
1.36–1.48 GB of device memory and 1.6–4.6 GB of host RAM. Device memory rose
only when the encoding data were large: with 30 minutes of encoding, peaks were
3.7 GB for either family, including fitting (clusterless peaked at 5.1 GB before
the compiled clusterless KDE likelihood). These peaks were measured before kept
rows went on the device. With them, a 23.6 min 2-D decode at 2 cm on the A100
peaked at 9.5 GiB of device memory instead of 1.0 GiB, and host RSS fell from
10.6 to 2.1 GB. To cap the device footprint, set `XLA_PYTHON_CLIENT_MEM_FRACTION`
(see below); `replay_cache_bytes=0` is the minimum-memory setting, and costs time.

On a CPU, chunks live in RAM: 30 s at 2 cm peaked at 3.3–3.5 GB with the default
`chunk_size` (64 sorted units or 8 electrodes, the upper end with rates spread
8×; 4.0 GB with 256 units). With
`chunk_size=256` the peak fell to 1.1 GB (sorted) and 1.0 GB (clusterless) at
about the same speed (15.1–16.1 s against 15.7–15.9 s).

**Speed.** On the A100, one hour at 2 cm took 364 s (sorted) and 681 s
(clusterless), including compilation; after compilation, each recording second
costs 0.096 s and 0.14 s. These hour runs predate the compiled clusterless KDE
likelihood, which made 30 s clusterless runs faster. Once compiled, a 30 s sorted
recording took 2.5 s at 4 cm, 2.95 s at 2 cm and 4.3 s at 1 cm, and a 30 s
clusterless recording took 3.2 s at 2 cm. On the M1 Max, 30 s at 2 cm took
15.7–16.4 s for either family, 0.52–0.55 s per recording second; an hour at
that rate is about half an hour, a projection rather than a measured run.

**Outputs.** Prefer `output_mode="compact"` (state probabilities) unless you
need the spatial posterior. One spatial posterior for an hour takes about
122 GB on disk at 2 cm and 477 GB at 1 cm; use `selected_intervals` to keep only
the times you need.

**Large populations.** The first prediction includes compilation, which grows
with the number of distinct electrode and unit sizes. With 128 clusterless
electrodes at equal rates, a 30 s first prediction took 29 s on the A100
(6.9 s once compiled); with rates spread 8× across electrodes it took 131 s
(5.6 s once compiled). JAX's persistent compilation cache
(`jax.config.update("jax_compilation_cache_dir", "<path>")`) reuses compiled
code across processes, but only when array shapes repeat exactly, for example
when decoding the same recording again.

**Long encoding with the clusterless KDE.** Its non-local position kernel grows
with the number of encoding spikes. If it doesn't fit, set `enc_tile_size` with
`use_streaming=True`, and `pos_tile_size` (see
[performance_prediction.md](performance_prediction.md)).

## Parameter estimation (EM)

`estimate_parameters` runs one of two EM algorithms, and by default
(`transition_representation="auto"`) chooses between them:

| Your data | What runs by default | What to pass |
| --- | --- | --- |
| Linearized track, or a coarse 2-D grid (4 cm in a 180 cm arena) | Dense EM (faster there) | Nothing |
| Finer 2-D grids, or sessions whose dense arrays would not fit | Structured EM (bounded device workspace) | `result_path=...` to keep host memory bounded too |
| Reproducing older results exactly | — | `transition_representation="dense"` |

`results.attrs["em_transition_representation"]` records which ran, with the
chunking it used.

**Dense EM** keeps several arrays of size (time bins × state bins) in memory,
so its memory grows with the session. In a 180 cm open field at 2 cm each
float32 array takes about 2 GB per minute of recording; at 4 cm, about 0.5 GB.
A linearized track has far fewer state bins (514 for the track below), about
0.06 GB per minute. When its arrays are unlikely to fit, it warns before it
starts. `n_chunks` splits its filter and smoother into row chunks.

**Structured EM** runs every E-step on the checkpointed driver: the recording
is filtered in chunks of `chunk_size` time bins, the boundary between chunks
is saved, and each chunk is replayed backward for smoothing. Its device
workspace depends on `chunk_size` and the grid, not on the recording length;
the rows it keeps (below) grow with the recording. On the 23.6 min recording
below, on a 2 cm 2-D grid, measured before kept rows went on the device:

| | Dense EM (`n_chunks=8`) | Structured EM | Structured EM with `result_path` |
| --- | ---: | ---: | ---: |
| Device memory | 56 GB | 2.4 GB | 2.4 GB |
| Host memory | 110 GB | 71 GB (the posterior, held in memory) | 14 GB |
| 3 iterations, after compilation | 501 s | 272 s | |

Each E-step keeps forward-pass rows so the backward replay does not recompute
them, and with `estimate_encoding_model=False` the first E-step also keeps the
likelihood rows, which every later E-step reuses instead of evaluating the
likelihood again: up to two sets of time bins × state bins (float32) per
E-step. Kept rows go on the device while JAX reports memory free there beyond
a reserve for the filter and smoother's workspace (eight chunks of rows or a
quarter of the device's limit, whichever is larger; never on CPU), then in
host memory within `replay_cache_bytes`: by default up to 16 GiB, or half the
available host memory if smaller (counting a container's memory limit). A
positive `replay_cache_bytes` caps host memory only; `replay_cache_bytes=0`
keeps no rows anywhere. Each chunk's likelihood rows are placed before its
filtered rows, so when the budgets run out the last chunks keep neither and
are evaluated twice in every E-step. Chunks beyond the budgets are recomputed,
so smaller budgets cost time, not correctness. On the recording above each set
of rows is 9.36 GB: with the encoding model fixed, the A100 peak was 18.3 GiB
instead of 1.3 GiB, and 3 iterations took 256.5 s instead of 289.0 s (sorted
KDE) and 330.3 s instead of 378.4 s (clusterless KDE). With host memory only,
the 16 GiB default holds both sets for 32 of its 35 chunks, so by the rule
(computed, not measured) the first E-step makes 38 likelihood evaluations (35
before) and each later one 6.

JAX's memory figures do not see memory that other processes hold on the
same GPU, so on a shared card (for example with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`) rows can be placed where there is no
room left. To avoid it, set `XLA_PYTHON_CLIENT_MEM_FRACTION` to the share of
the card this job may use. That caps its footprint, and rows that do not fit
go to host memory within `replay_cache_bytes` (a sorted KDE checkpointed predict
of 23.6 min at 2 cm: 8 GB cap, 6.2 GB of rows on the device, 3.2 GB on the
host, 49.1 s against 48.4 s uncapped; peak 6.8 GiB against 9.5 GiB; EM with a
cap was not measured, but the same placement rule applies). `replay_cache_bytes=0`
is the minimum-memory setting: it keeps no rows on the device or in host
memory, so every chunk's likelihood is evaluated twice (73.6 s, device peak
1.3 GiB on the same decode).

"auto" runs dense EM when the float32 interior transition is at most 16 MiB,
the full transition (every state bin, float64) fits
`max_dense_transition_bytes`, and dense EM's arrays fit in half the device
memory; also when `n_chunks` is given, or when a transition has no bounded
structured form. It runs structured EM otherwise, or when `chunk_size`,
`result_path` or `replay_cache_bytes` is given. On a 2-D grid of the recording
below, dense EM was faster up to 13.5 MB of interior transition (3 cm, 250 s
against 276 s) and slower at 21.9 MB (2.5 cm, 348 s against 255 s).

### A real recording on a linearized track

A 23.6 min run epoch at 500 Hz (709,319 time bins) on a 10-node track at 2 cm
(514 state bins), 3 EM iterations, one A100:

| Data | First call | Each later call | Device memory | Host RAM |
| --- | ---: | ---: | ---: | ---: |
| 305 sorted units | 404 s | 168 s | 22.5 GB | 15.8 GB |
| 22 tetrodes (clusterless) | 328 s | 131 s | 10.0 GB | 14.0 GB |

About 85% of each later call is E-steps: the filter and smoother take about
20 s and the likelihood 10–13 s per E-step at this length. One iteration takes
about 40 s (sorted) or 31 s (clusterless), so 20 iterations take about 13 or 10
minutes after the first call.

The first call compiles kernels for the session's sizes. Two settings reduce
that cost, both set before starting Python:

- `JAX_COMPILATION_CACHE_DIR=<directory>` keeps compiled kernels between
  processes. Measured on 120 s of the same recording, a second process's first
  EM call took 30.5 s instead of 150 s. Kernels are reused only for the same
  array sizes, so this helps most when fitting the same session repeatedly,
  for example in a parameter sweep.
- `XLA_FLAGS=--xla_gpu_autotune_level=0` skips timing candidate GPU kernels:
  the first call took 59 s instead of 149 s and its device peak was 2.6 GB
  instead of 5.0 GB, with the same time per later call on this workload. It
  also makes repeated GPU runs bitwise reproducible (see GPU setup).

Source: [real-track EM records](https://github.com/LorenFrankLab/non_local_detector/blob/main/docs/performance_artifacts/em/real-track/README.md).

### Simulated open field (before the EM speedups)

Measured with simulated 60 s sessions and 3 EM iterations, before the changes
recorded above:

| Machine | Grid | Run time after compilation | Device memory | Host RAM |
| --- | --- | ---: | ---: | ---: |
| A100 (shared with other jobs) | 4 cm | 147–168 s | 3.9 GB | 8.3–8.4 GB |
| A100 (shared with other jobs) | 2 cm | 604 s (sorted), 1,281–1,364 s (clusterless) | 15.5 GB | 24 GB |
| M1 Max CPU | 4 cm | 488–516 s | — | 9.8–10.2 GB |

Only one session length was measured per grid, so how fast memory grows is an
estimate: the smoother holds at least three of these arrays, so each extra
minute adds at least 6 GB at 2 cm and 1.6 GB at 4 cm. A 24 GB card should fit
60 s at 2 cm (15.5 GB on the A100) but probably not much more. For longer sessions, estimate parameters on
a segment that fits, or on a coarser grid, and check the peak with
`XLA_PYTHON_CLIENT_MEM_FRACTION` first. Host RAM also grows, because the
posteriors are copied to the host.

Every EM call refits the environment and computes graph distances between all
bins, which takes about 10 s at 4 cm and 170 s at 2 cm on the M1 Max. At 1 cm
the dense transition matrix alone is 17.6 GB, and each (time bins × state bins)
array adds 8 GB per minute, so EM doesn't fit on a 24 GB card; the graph
distances would also take roughly 50 minutes (extrapolated).

## Precision

Likelihoods, posteriors and state probabilities are float32 whether or not
JAX's 64-bit mode (`jax_enable_x64`) is on, and every number on this page used
float32 passes. Turning the mode on does not change that: only some likelihood
intermediates are computed in float64 before they are rounded to float32, so
results can change in the last float32 digit (about 1e-7 relative). The
discrete-transition M-step runs in float64 either way.

The filter and smoother choose their own working precision from the model's
transitions:

- **float32** when the transitions guarantee every state bin a share of every
  other state bin's probability within two time bins (at least about 1e-31,
  counting for each pair of discrete states the smallest transition
  probability between their bins): a model with a state entered and left
  through uniform transitions, such as the ContFrag, NoSpikeContFrag,
  NonLocal and MultiEnvironment classes with their default transitions.
- **float64** when they do not: a model whose only movement is a random walk
  (the decoders' default) or an identity transition, on a track too long for
  one step of that walk to cross.

The reason is range, not rounding. The passes hold probabilities scaled so
that each time bin's largest is near one, and float32 turns a probability
below about 1e-38 of that into zero. A zero bin gets probability back only
through the transitions. A uniform or fragmented state returns some to every
bin at once. A random walk returns it only from neighbouring bins, so a bin
far from the animal stays at zero, and when the spikes then favour that
position (a replay, or the animal reappearing elsewhere after a gap) the
float32 posterior cannot move there: it stays behind for tens to thousands of
time bins. Float64 keeps probabilities down to about 1e-308 and follows.

For a model that needs float64, the passes switch JAX's 64-bit mode on for
their own duration, in the calling thread. The likelihood is still computed
in float32, and the results are rounded to float32 as they are returned or
written to a result store. While the passes run, their (time bins × state
bins) arrays are float64, twice the size of the float32 ones this page's
memory figures assume, and an in-memory decode also holds the float32 copy of
each returned posterior while it converts it. The default `chunk_size` of
checkpointed prediction and structured EM halves to keep a chunk's size, and
EM's "auto" choice counts float64 arrays. Float64 arithmetic is also many
times slower than float32 on most GPUs other than data-center cards like the
A100.

The choice is made from the fitted transitions each time the passes run. If
EM drives every discrete transition out of and back into a random-walk state
to nearly zero (around 1e-14 or less each), that state is no longer refilled
through the others and the model's later passes run in float64 too. One
transition at zero does not do it while another route remains. The default
transition prior of the ContFrag, NoSpikeContFrag and MultiEnvironment
classes (`discrete_transition_concentration=1.1`) adds 0.1 to every expected
transition count, which keeps every transition above about 0.1 divided by
the number of time bins. The NonLocal detectors' default
(`discrete_transition_concentration=1.0`) adds nothing. Their No-Spike row
is frozen by default (`frozen_discrete_transition_rows="no_spike"`), which
keeps the way back out of that state open, so their passes change only once
the transition from the random-walk state into No-Spike has fallen to about
1e-27 and the routes through the other states have closed.

That happens when EM is run far past its default tolerance on data in which
a non-local state never occurs: each iteration then shrinks the transitions
into that state by orders of magnitude. When an M-step does move a float32
model's passes to float64, `estimate_parameters` warns with a
`NumericalWarning` naming the iteration, because the passes' arrays double
from the next E-step on while dense EM's memory warning and structured EM's
default `chunk_size` were sized for float32 when the fit began.

## Where the numbers come from

- Decoding and scaling: [performance_validation.md](https://github.com/LorenFrankLab/non_local_detector/blob/main/docs/performance_validation.md)
  and `docs/performance_artifacts/` (the `bottlenecks/` and `scaling/` records,
  including `scaling/cpu-chunk-size-runs.json` for CPU chunk sizes).
- EM, allocator pools and graph-distance timing: `docs/performance_artifacts/em/`.
