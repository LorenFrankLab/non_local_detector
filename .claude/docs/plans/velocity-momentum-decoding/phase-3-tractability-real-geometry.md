# Phase 3 — Tractability on A100 and simulated data on real track geometries

[← back to PLAN.md](PLAN.md) · [overview](overview.md#tractability) · [appendix](appendix.md)

This phase measures what the momentum decoder costs and how it behaves on the
two recorded geometries:

- **Jaq W-track.**
- **j16 spatial-bandit maze.** Its hallways are 6.5 cm wide.

In both, the animals' real behavioural paths are combined with simulated
place cells. Each geometry is decoded two ways:

- **graph-aware 1-D momentum** on the linearized track graph;
- **2-D momentum** on a grid.

The phase:

1. compares the two representations;
2. picks the 2-D wall rule and the velocity grid;
3. fixes measured scaling problems, and only measured ones;
4. records costs on one A100.

It is still decoder-level: one velocity-augmented state, pooled fields, no
Local/Non-Local detector.

**Inputs to read first:**

- [appendix: data locations and GPU hosts](appendix.md): real-data pickles
  on breeze, how to pick a free GPU, and the cached session keys.
- `docs/performance_artifacts/em/real-track/README.md`: report format (code
  hash, window, device, first-call vs warm, device and host peak) to copy.
- `benchmarks/benchmark_transition_operators.py` and the Phase 1 momentum
  benchmark entry.
- `src/non_local_detector/checkpointed_inference.py:194-211`
  (`default_chunk_size`) and `:716-733` (the likelihood-callback contract).
- `src/non_local_detector/transition_operators.py:260-296` (`RestrictedBlock`:
  the full-grid scatter and gather around every block).
- Phase 2's `docs/velocity_transitions.md` and its recovery-suite helpers.

**Contracts referenced:** [Momentum](shared-contracts.md#1-momentum-transition-type)
(the `boundary`, `dead_end` and `branch_weights` defaults may change here),
[invariants 1-8](shared-contracts.md#7-invariants-do-not-weaken).

**Designs referenced:** [D4](designs.md#d4-drift-stencil-and-wall-rules),
[D4b](designs.md#d4b-graph-drift-stencil-1-d-momentum-on-a-track-graph),
[D5](designs.md#d5-momentumblock-operator), [D8](designs.md#d8-simulators).

## Tasks

- **Geometry export** (`docs/performance_artifacts/momentum/export_geometry.py`,
  run on breeze). For each of Jaq_03_16 and j1620210710_02_r1, write
  `geometry.npz` to
  `/cumulus/edeno/non_local_detector_artifacts/momentum/<session>/`. It holds:
  - 2-D position, time, head direction and speed;
  - `track_segment_id` and linear position;
  - the track graph, edge order and edge spacing (pickled beside the npz);
  - the edges, centres and interior mask of a 2-D
    `Environment(place_bin_size=2.0, infer_track_interior=True)` fit on the
    2-D position (no track graph);
  - the bin counts of a linearized `Environment(place_bin_size=2.0,
    track_graph=...)`.

  Record bin counts and arm angles (from track-graph node positions) in the
  README. **Do not commit the data.** Commit the script and the hashes it
  prints. Column names are in the [appendix](appendix.md#real-data); Jaq's
  saved environment pickle cannot be loaded, so fit fresh.
- **Velocity grids from physiology and geometry.**
  - **Speeds.** Log-spaced from about 2.5 cm/s to about 1,500 cm/s plus zero,
    covering running (< 1 m/s), theta sweeps and compressed replay. Example:
    {2.5, 5, 10, 20, 40, 80, 160, 320, 640, 1280}. Sub-steps handle the
    high end.
  - **2-D headings.** Pick `n_headings`, a multiple of 4 (reflection
    closure), whose angles include the measured arm angles. For the
    bandit maze's 120° symmetry, 12 headings (30°) are the expected answer;
    the W-track's axis-aligned arms work with 8.
  - **Kernel check.** Every chosen grid must pass the kernel irreducibility
    check with the kernel parameters used (invariant 8). Speed-dependent
    spacing usually needs `acceleration_std` on the order of the largest
    speed gap, or `redraw_probability > 0`; record which.
  - **1-D graphs.** Use signed versions of the same speeds.
- **Operator micro-benchmark** (`benchmarks/benchmark_momentum_block.py`,
  extending Phase 1).
  - Sweep S ∈ {9, 25, 49, 121, 225} for 2-D and S ∈ {11, 21, 41} for 1-D
    graphs, on the two real geometries plus a 50×50 and a 100×100 box.
  - For each case report:
    - first-call (compile) time;
    - warm forward + backward time per step (median of 200 calls);
    - `memory_analysis().temp_size_in_bytes`;
    - the fraction of step time spent in `RestrictedBlock` scatter/gather,
      from a profile.
  - Run on CPU locally and on one breeze A100 with `CUDA_VISIBLE_DEVICES`
    pinned.
- **Smoke test, then full run** (`docs/performance_artifacts/momentum/run_decoder.py`).
  1. **Smoke test.** A 5-minute window of each recording, for each of 1-D
     graph and 2-D. Place cells are simulated from the *real* path: 150 cells,
     15 Hz peak, 8 cm field std, realism options on. Run the checkpointed
     inference with a `result_path`. Measure wall time, device peak and host
     peak.
  2. **Extrapolate.** Write the extrapolation to the full run into the README
     *before* launching it.
  3. **Full run.** Run the full recording only if the extrapolation is under
     2 h and 60 GB device memory. Run it in tmux and record the session name.
- **Decoding on real paths.** Compare 1-D-graph `Momentum`, 2-D `Momentum`
  and `RandomWalk` (3 variances, in both representations). For each, report:
  - position error (median and 90th percentile; for 2-D also projected onto
    the track);
  - heading error during running (speed > 10 cm/s). It is computed from
    `acausal_mental_velocity` (physical) for both representations, never from
    the graph's edge-relative velocity marginal;
  - decoded speed vs true speed (Spearman);
  - the same metrics separately for rows within 2 bins of a wall (2-D) and
    within 10 cm of a junction or dead end (both).
- **Simulated replays in the real geometries.** Insert 200 events of 100 ms
  into the immobility periods, at speeds of 2, 5 and 10 m/s, as
  continuous-model trajectories inside each geometry. Use
  `simulate_graph_momentum_trajectory` for 1-D and
  `simulate_momentum_trajectory` for 2-D, and generate both from the same
  graph path so the comparison is fair. Event spikes use peak 60 Hz with
  participation and gain variability. Report for each speed and
  representation:
  - heading or direction recovery;
  - speed recovery;
  - branch accuracy after junctions.
- **Representation and wall-rule decision.**
  - Run 2-D with `boundary` ∈ {reflect, slide, stick} on the bandit maze, and
    1-D with `dead_end` ∈ {reflect, stop}. Report:
    - position error near walls or junctions;
    - the fraction of posterior mass sitting in wall-adjacent bins while the
      true path is not, for more than 50 ms;
    - heading accuracy through the Y-junctions.
  - Make the best rules the defaults and document why.
  - Write down which representation later phases use for each geometry.
    1-D graph is the expected choice for both tracks; 2-D remains for open
    fields.
  - If both representations fail on the bandit maze (position error
    > 2× `RandomWalk` near junctions), stop and report.
- **Behavioural branch weights.** Fit `behavioral_branch_weights` from each
  session's `track_segment_id` sequence. Compare uniform vs behavioural
  branch weights on the simulated replays (branch accuracy) and record the
  default.
- **Triggered optimizations.** Implement each only if its trigger fires, with
  a baseline captured *before* the change:
  - **Broadcast likelihood.** Trigger: at the chosen S on the real geometry,
    `default_chunk_size` gives fewer than 500 rows. Fix: pass the
    output-layout likelihood to the driver plus a static gather index, and
    expand inside the per-chunk step instead of materializing `(rows, S·n)`
    on the host. This is a driver argument; keep the callback contract for
    existing models.
  - **Restricted fast path.** Trigger: scatter/gather is more than 30% of
    step time. Fix: give `MomentumBlock` a `restricted_to(rows, cols)` that
    returns a block working directly on the restricted indices, and make
    `BlockTransitionOperator.restricted` use it when present.
  - For each optimization, compare outputs before and after (equal within
    float32 rounding) and report the timing delta.
- **Documentation.**
  - `docs/performance_artifacts/momentum/README.md` gets:
    - tables for the micro-benchmark, smoke tests, full runs, 1-D vs 2-D,
      wall rules and branch weights;
    - the code hash and device for every run.
  - Update `docs/velocity_transitions.md` with:
    - a tractability section (measured costs, and a rule of thumb for
      choosing S, bin size and representation);
    - the defaults decided here.
  - CHANGELOG: changed defaults, plus any optimizations.

## Deliberately not in this phase

- Real spikes. Real neural data starts in Phase 4 (running only); here only
  the *geometry* and *behavioural path* are real.
- Direction-conditioned fields: Phases 4–5.
- The Local/Non-Local detector: Phase 6.
- Optimizations without a fired trigger and a baseline.

## Validation slice

| Test | Asserts |
| --- | --- |
| `benchmarks/benchmark_momentum_block.py` (not a test; run manually) | Produces the micro-benchmark table; outputs are finite; repeat runs bitwise equal |
| `tests/transitions/test_momentum_block.py::test_restricted_fast_path_matches` (only if implemented) | `restricted_to` results equal the `RestrictedBlock` path for random masks and for graph environments |
| `tests/test_checkpointed_projections.py::test_broadcast_likelihood_matches_tiled` (only if implemented) | Broadcast expansion equals the tiled likelihood path bitwise on CPU |
| `tests/models/test_momentum_decoder.py::test_defaults_documented` | `Momentum()` boundary, dead-end and branch-weight defaults equal the documented ones, and the docs page names the same rules |
| `tests/transitions/test_velocity_grid.py::test_log_spaced_grid_passes_kernel_check` | The documented default speed grid and kernel parameters pass the irreducibility check (1-D signed and 2-D polar with the documented heading count) |
| Real-geometry runs (manual, breeze) | README tables are complete, with code hash, device, smoke-test extrapolation and full-run measurements |

## Fixtures

Real geometry and paths are exported to
`/cumulus/edeno/non_local_detector_artifacts/momentum/` on breeze and not
checked in. The unit tests above use synthetic fixtures only.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Every task in this phase is implemented as specified.
- The "Deliberately not in this phase" list is honored — no scope creep into adjacent phases.
- Validation slice tests pass; slow / integration tests are marked.
- Tests aren't trivial — they exercise the asserted behavior, not tautologies (no `assert True`; no assertions that only verify the mock the test just configured). Shared setup is in fixtures, not copy-pasted across tests. (`testing-anti-patterns` covers the failure modes in detail.)
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Old code paths flagged for removal in this phase are actually removed (no orphans left behind).
- User-facing documentation listed as tasks is updated, not deferred.
- Every optimization has a recorded baseline, an output-equality check, and a measured delta; no performance claim without measurement.
