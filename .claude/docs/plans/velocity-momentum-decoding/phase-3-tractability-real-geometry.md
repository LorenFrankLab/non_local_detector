# Phase 3 — Tractability on A100 and simulated data on real track geometries

[← back to PLAN.md](PLAN.md) · [overview](overview.md#tractability) · [appendix](appendix.md)

## Goal

Measure what the momentum decoder costs and how it behaves on the two recorded
geometries, and use those measurements to settle the defaults that later
phases build on. The geometries are:

- **Jaq W-track** (`Jaq_03_16`);
- **j16 spatial-bandit maze** (`j1620210710_02_r1`), whose hallways are 6.5 cm
  wide.

In both, the animals' real behavioural paths drive simulated place cells, so
the geometry and the movement are real while the ground truth is known. Each
geometry is decoded two ways: **graph-aware 1-D momentum** on the linearized
track graph, and **2-D momentum** on a grid.

Phase 2 validated the decoder on synthetic tracks; this phase is the first
contact with real geometry and an A100. Its outputs feed forward: Phase 4 uses
the geometry exports and the representation decision; Phase 6 uses the
velocity grid, kernel parameters, wall and dead-end rules, branch weights and
the exports to build real-geometry replay sessions.

## Done when

- Both sessions' geometry is exported on breeze, the export script and the
  hashes it prints are committed, and the README records bin counts and arm
  angles.
- The README has the operator micro-benchmark (CPU and one A100), the
  smoke-test measurements with the extrapolation written before any full run,
  and the full-run measurements (or the reason a full run was not launched).
  Every run lists code hash and device. The overview tractability targets are
  reported as met or missed with the measured numbers.
- 1-D graph vs 2-D, wall rules, dead-end rules and branch weights have been
  compared on the real geometries; the chosen `boundary`, `dead_end` and
  `branch_weights` defaults are set in `Momentum`, tested to match the docs,
  and justified in `docs/velocity_transitions.md`. The representation each
  later phase uses for each geometry is written down.
- A default speed grid, heading count and kernel parameters are chosen, pass
  the kernel irreducibility check, and are documented with the reasoning.
- Each triggered optimization is either recorded as not triggered (with the
  measurement that shows it) or implemented with a baseline, an output-equality
  check and a measured timing delta.
- `docs/velocity_transitions.md` has a tractability section; CHANGELOG lists
  changed defaults and any optimizations.

## Fixed decisions and constraints

- **Decoder level only.** One velocity-augmented state with pooled place
  fields; no Local/Non-Local detector. This isolates the cost and behaviour of
  the momentum state before Phase 6 adds the detector around it.
- **Simulated spikes on real paths.** Real spikes start in Phase 4; here only
  the geometry and behavioural path are real, so that errors can be measured
  against known truth.
- **Data stays off the repo.** Exports go to
  `/cumulus/edeno/non_local_detector_artifacts/momentum/<session>/` on breeze.
  Commit scripts and the hashes they print, not data
  ([appendix](appendix.md#real-data)). Unit tests use synthetic fixtures only.
- **Fit Jaq's environment fresh.** Jaq's `_environment.pkl` needs the retired
  `replay_trajectory_classification` package to unpickle.
- **Heading metrics come from `acausal_mental_velocity` (physical velocity) in
  both representations, never from the graph's velocity marginal.** On a track
  graph the `velocity` coordinate is edge-relative signed speed, and its
  marginal cannot be turned into a heading
  ([shared-contracts §5](shared-contracts.md#5-result-variables)).
- **Fair 1-D vs 2-D replays.** Generate both representations' replay
  trajectories from the same graph path, so differences come from the decoder
  and not from the trajectories.
- **Every chosen velocity grid passes the kernel irreducibility check** with the
  kernel parameters actually used (invariant 8). A reducible kernel has
  absorbing rows and an arbitrary, directionally biased stationary behaviour.
  The provisional 33-bin polar grid with (0.98, 20 cm/s) already fails
  ([shared-contracts §1](shared-contracts.md#1-momentum-transition-type)).
- **2-D heading counts are multiples of 4**, so the grid is closed under
  negating either axis; reflection sends mass to the negated velocity bin
  (invariant 6) and needs that bin to exist
  ([D2](designs.md#d2-velocity-grids)).
- **Momentum defaults may change here.** The `boundary`, `dead_end` and
  `branch_weights` defaults in the
  [Momentum contract](shared-contracts.md#1-momentum-transition-type) are open
  until this phase decides them. Everything else in §1 and all
  [§7 invariants](shared-contracts.md#7-invariants) hold.
- **Long jobs run in this order**, because the extrapolation is what justifies
  spending shared GPU time:
  1. Smoke test a 5-minute window of each recording, for 1-D graph and for 2-D.
     Measure wall time, device peak and host peak.
  2. Write the extrapolation to the full recording into the README *before*
     launching it.
  3. Launch the full recording only if the extrapolation is under 2 h and
     60 GB device memory. Run it in tmux, record the session name, and pick
     and pin a free GPU as in the [appendix](appendix.md#gpu-hosts).
- **Optimizations are measurement-gated.** Implement one only when its trigger
  fires, capture the baseline before the change, and show outputs are equal
  afterwards. Existing models' behaviour and the likelihood-callback contract
  stay unchanged (invariant 4).
- **Stop condition.** If both representations fail on the bandit maze
  (position error > 2× `RandomWalk` near junctions), stop and report rather
  than tuning further: later phases assume at least one representation works
  there.

## Context to read

Line numbers are from commit 9344c321 and drift; locate by symbol name.

- [appendix: data locations and GPU hosts](appendix.md): real-data pickles on
  breeze and their column names, choosing a free GPU,
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` for memory measurements, and the
  cached session keys.
- [overview: Tractability](overview.md#tractability): the cost formulas and
  estimates this phase replaces with measurements, and the two scaling hazards
  behind the triggers. The tractability target is in
  [overview: Metrics](overview.md#metrics).
- `docs/performance_artifacts/em/real-track/README.md`: the report format to
  copy (code hash, window, device, first-call vs warm, device and host peak).
  It also records the j16 linearized bin counts (514 bins, 498 interior, at
  2 cm).
- `benchmarks/benchmark_transition_operators.py` and the Phase 1 momentum
  benchmark entry.
- `src/non_local_detector/checkpointed_inference.py:194-211`
  (`default_chunk_size`) and `:716-733` (the likelihood-callback contract).
- `src/non_local_detector/transition_operators.py:260-296` (`RestrictedBlock`:
  the full-grid scatter and gather around every block).
- Phase 2's `docs/velocity_transitions.md` and its recovery-suite helpers.
- Designs: [D4](designs.md#d4-drift-stencil-and-wall-rules) and
  [D4b](designs.md#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph)
  (verified reference implementations of the wall and dead-end rules being
  compared); [D5](designs.md#d5-momentumblock-operator) and
  [D8](designs.md#d8-simulators) (interface sketches: the interfaces and
  invariants matter, internals are flexible).

## Suggested approach

The pieces below are a starting point. The executor may restructure, rename
or choose a different method when it has a reason, as long as the fixed items
hold; record notable deviations in the PR description.

**Geometry export** (e.g. `docs/performance_artifacts/momentum/export_geometry.py`,
run on breeze). For each session write `geometry.npz` holding 2-D position,
time, head direction and speed; `track_segment_id` and linear position; the
edges, centres and interior mask of a 2-D
`Environment(place_bin_size=2.0, infer_track_interior=True)` fit on the 2-D
position (no track graph); and the bin counts of a linearized
`Environment(place_bin_size=2.0, track_graph=...)`. Pickle the track graph,
edge order and edge spacing beside it. Arm angles come from the track-graph
node positions.

**Velocity grids from physiology and geometry.** Starting points:

- *Speeds:* log-spaced from about 2.5 cm/s to about 1,500 cm/s plus zero,
  covering running (< 1 m/s), theta sweeps and compressed replay, e.g.
  {2.5, 5, 10, 20, 40, 80, 160, 320, 640, 1280}. Log spacing keeps relative
  resolution roughly constant across that range; sub-steps handle the high
  end. 1-D graphs use signed versions of the same speeds.
- *2-D headings:* choose a count whose angles include the measured arm angles.
  For the bandit maze's 120° symmetry, 12 headings (30°) is the expected
  answer; the W-track's axis-aligned arms work with 8.
- *Kernel:* uneven speed spacing usually needs `acceleration_std` on the order
  of the largest speed gap, or `redraw_probability > 0`, to stay irreducible.
  Record which route was taken and why. Phase 6 sets the detector defaults
  from this ([overview open question 1](overview.md#open-questions)).

**Operator micro-benchmark** (e.g. `benchmarks/benchmark_momentum_block.py`,
extending Phase 1). Sweep S across the range later phases might use, on the
two real geometries plus a 50×50 and a 100×100 box. A suggested sweep is
S ∈ {9, 25, 49, 121, 225} for 2-D and S ∈ {11, 21, 41} for 1-D graphs: 25 is
the overview tractability target, 121 is the 12-heading × 10-speed example
grid plus zero, 21 its signed 1-D counterpart, and 225 probes the end where
likelihood chunks shrink. For each case report first-call (compile) time, warm
forward + backward time per step (median of 200 calls),
`memory_analysis().temp_size_in_bytes`, and the fraction of step time spent in
`RestrictedBlock` scatter/gather from a profile. Run on CPU locally and on one
breeze A100 with `CUDA_VISIBLE_DEVICES` pinned.

**Decoder runs on real paths** (e.g. `docs/performance_artifacts/momentum/run_decoder.py`),
following the long-job order above. Simulate place cells from the real path:
150 cells, 15 Hz peak, 8 cm field std, realism options on. Use the
checkpointed inference with a `result_path`.

**1-D vs 2-D on real paths.** Compare 1-D-graph `Momentum`, 2-D `Momentum`
and `RandomWalk` (3 variances, in both representations). Report:

- position error (median and 90th percentile; for 2-D also projected onto the
  track);
- heading error during running (speed > 10 cm/s), from
  `acausal_mental_velocity`;
- decoded vs true speed (Spearman);
- the same metrics separately for rows within 2 bins of a wall (2-D) and
  within 10 cm of a junction or dead end (both).

The overview also asks this phase to measure position-error growth along long
trajectories for 2 cm vs 4 cm bins, because numerical diffusion accumulates as
`n·f(1-f)·bin²` ([overview: Risks](overview.md#risks-and-mitigations)); these
runs are a natural place to do it.

**Simulated replays in the real geometries.** Insert 200 events of 100 ms into
the immobility periods at 2, 5 and 10 m/s, as continuous-model trajectories
inside each geometry: `simulate_graph_momentum_trajectory` for 1-D and
`simulate_momentum_trajectory` for 2-D, both from the same graph path. Event
spikes use peak 60 Hz with participation and gain variability. Report heading
or direction recovery, speed recovery and branch accuracy after junctions, per
speed and representation.

**Wall-rule and representation decision.** Run 2-D with `boundary` ∈
{reflect, slide, stick} on the bandit maze and 1-D with `dead_end` ∈
{reflect, stop}. Report position error near walls or junctions; the fraction
of posterior mass sitting in wall-adjacent bins while the true path is not,
for more than 50 ms; and heading accuracy through the Y-junctions. Make the
best rules the defaults and say why. The expected representation choice is
1-D graph for both tracks with 2-D kept for open fields
([overview open question 3](overview.md#open-questions)); confirm or revise
it from the comparison. The 6.5 cm hallways are the reason 2-D reflection is
expected to bounce on the bandit maze.

**Behavioural branch weights.** Fit `behavioral_branch_weights` from each
session's `track_segment_id` sequence, compare uniform vs behavioural weights
by branch accuracy on the simulated replays, and record the default.

**Triggered optimizations.** Each is measurement-gated as described above.

- *Broadcast likelihood.* Trigger: at the chosen S on the real geometry,
  `default_chunk_size` gives fewer than 500 rows (the tiled likelihood grows
  with S). Fix: pass the output-layout likelihood to the driver plus a static
  gather index, and expand inside the per-chunk step instead of materializing
  `(rows, S·n)` on the host. This is a new driver argument; the callback
  contract for existing models stays as is.
- *Restricted fast path.* Trigger: scatter/gather is more than 30% of step
  time (narrow mazes have mostly exterior bins). Fix: give `MomentumBlock` a
  `restricted_to(rows, cols)` that returns a block working directly on the
  restricted indices, and make `BlockTransitionOperator.restricted` use it
  when present.

If a non-zero `position_std` turns out to improve fit or recovery on a
geometry with internal walls, record it: that is the trigger for the deferred
wall-respecting blur ([overview open question 8](overview.md#open-questions)).

**Documentation.** `docs/performance_artifacts/momentum/README.md` gets tables
for the micro-benchmark, smoke tests, full runs, 1-D vs 2-D, wall rules and
branch weights. `docs/velocity_transitions.md` gets a tractability section
(measured costs and a rule of thumb for choosing S, bin size and
representation) and the defaults decided here.

## Validation

| Behaviour to establish | Evidence |
| --- | --- |
| Micro-benchmark is reproducible | The benchmark script (run manually, not a test) produces the table; outputs are finite; repeat runs are bitwise equal (invariant 5) |
| Restricted fast path is exact (only if implemented) | e.g. `test_restricted_fast_path_matches` in `tests/transitions/test_momentum_block.py`: `restricted_to` equals the `RestrictedBlock` path for random masks and for graph environments |
| Broadcast likelihood is exact (only if implemented) | e.g. `test_broadcast_likelihood_matches_tiled` in `tests/test_checkpointed_projections.py`: broadcast expansion equals the tiled likelihood path bitwise on CPU |
| Each optimization preserves outputs | Before/after outputs equal within float32 rounding, with the timing delta reported |
| Defaults match the docs | e.g. `test_defaults_documented` in `tests/models/test_momentum_decoder.py`: `Momentum()` boundary, dead-end and branch-weight defaults equal the documented ones, and the docs page names the same rules |
| Documented grid is irreducible | e.g. `test_log_spaced_grid_passes_kernel_check` in `tests/transitions/test_velocity_grid.py`: the documented default speed grid and kernel parameters pass the irreducibility check, 1-D signed and 2-D polar with the documented heading count |
| Tractability target | *Target* from the overview: S = 25 on the j16 run predicts in ≤ 15 min warm and fits in ≤ 40 GB device memory on one A100. If missed, report the measurement; do not tune the run to hit it |
| Real-geometry runs are fully reported | README tables are complete, with code hash, device, smoke-test extrapolation and full-run measurements (manual, breeze) |

## Out of scope

- Real spikes: Phase 4 (running only).
- Direction-conditioned fields: Phases 4–5.
- The Local/Non-Local detector: Phase 6.
- Optimizations without a fired trigger and a baseline, because unmeasured
  speedups add code without evidence they help.

## Review

Before opening the PR, have an independent reviewer (e.g. `code-reviewer`)
check the diff for: the Done-when outcomes; no scope creep into Phases 4–6;
tests that exercise the asserted behaviour (`testing-anti-patterns`); no data
committed; every optimization with a recorded baseline, an output-equality
check and a measured delta; and user-facing docs updated in this PR rather
than deferred.
