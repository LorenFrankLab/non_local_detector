# Phase 3 — Tractability on A100 and simulated data on real track geometries

[← back to PLAN.md](PLAN.md) · [overview](overview.md#tractability) · [appendix](appendix.md)

This phase measures what the momentum decoder costs and how it behaves on real
geometries. It uses two recorded environments: the Jaq W-track and the j16
spatial-bandit maze, whose hallways are 6.5 cm wide. In both, the animals'
real paths are combined with simulated place cells. The phase does three
things:

1. Picks the default wall rule.
2. Fixes measured scaling problems, and only measured ones.
3. Records costs on one A100.

It is still decoder-level: one velocity-augmented state, no Local/Non-Local
detector.

**Inputs to read first:**

- [appendix: data locations and GPU hosts](appendix.md). This covers the
  real-data pickles on breeze, how to pick a free GPU, and the existing export
  pattern.
- `docs/performance_artifacts/em/real-track/README.md`: report format (code
  hash, window, device, first-call vs warm, device and host peak) to copy.
- `benchmarks/benchmark_transition_operators.py` and the Phase 1 momentum
  benchmark entry.
- `src/non_local_detector/checkpointed_inference.py:194-211`
  (`default_chunk_size`) and `:716-733` (the likelihood-callback contract).
- `src/non_local_detector/transition_operators.py:260-296` (`RestrictedBlock`,
  the full-grid scatter and gather around every block).
- Phase 2's `docs/velocity_transitions.md` and its recovery-suite helpers.

**Contracts referenced:** [Momentum](shared-contracts.md#1-momentum-transition-type)
(the `boundary` default may change here),
[invariants 1-5](shared-contracts.md#7-invariants-do-not-weaken).

**Designs referenced:** [D4 wall rules](designs.md#d4-drift-stencil-and-wall-rules),
[D5](designs.md#d5-momentumblock-operator).

## Tasks

- **Geometry export** (`docs/performance_artifacts/momentum/export_geometry.py`,
  run on breeze).
  - For each of Jaq_03_16 and j1620210710_02_r1:
    1. Load the 2-D position and head direction.
    2. Fit `Environment(place_bin_size=2.0)` with `infer_track_interior=True`
       on the 2-D position. Use no track graph, so the grid is used.
    3. Write `geometry.npz` to `/cumulus/edeno/non_local_detector_artifacts/momentum/<session>/`.
  - The npz holds edges, centres, interior mask, position, time, head
    direction and speed.
  - Record interior and full bin counts in the README.
  - **Do not commit the data.** Commit the script and the hashes it prints.
- **Operator micro-benchmark** (`benchmarks/benchmark_momentum_block.py`,
  extending Phase 1).
  - Sweep S ∈ {9, 25, 49, 121, 225} × grid ∈ {the two real geometries, a
    50×50 box, a 100×100 box}.
  - For each case report:
    - first-call (compile) time;
    - warm forward + backward time per step, as the median of 200 calls;
    - `memory_analysis().temp_size_in_bytes`;
    - the fraction of step time spent in `RestrictedBlock` scatter/gather,
      from a profile.
  - Run on CPU locally and on one breeze A100 with `CUDA_VISIBLE_DEVICES`
    pinned.
- **Smoke test, then full run** (`docs/performance_artifacts/momentum/run_decoder.py`).
  1. **Smoke test.** A 5-minute window of each recording with S = 25 and
     simulated place cells: 150 cells, 15 Hz peak, 8 cm field std,
     simulated from the *real* path. Run the checkpointed inference with a
     `result_path`. Measure wall time, device peak and host peak.
  2. **Extrapolate.** Write the extrapolation to the full run into the README
     *before* launching it.
  3. **Full run.** Run the full recording only if the extrapolation is under
     2 h and 60 GB device memory. Run it in tmux and record the session name
     in the README.
- **Decoding on real paths.** Compare `Momentum`, polar (8 headings × speeds
  {10, 30, 60, 100} cm/s + stationary), with `RandomWalk` (3 variances). For
  each, report:
  - position error (median and 90th percentile);
  - heading error during running (speed > 10 cm/s);
  - decoded speed vs true speed (Spearman);
  - all three, separately for rows within 2 bins of a wall.
- **Simulated replays in the real geometries.** Insert 200 events of 100 ms
  into the immobility periods, at speeds of 2, 5 and 10 m/s. Event spikes come
  from the same place cells with peak 60 Hz, along continuous-model
  trajectories (`simulate_momentum_trajectory`) inside each geometry. Decode
  with the momentum decoder only, and report heading and speed recovery per
  speed.
- **Wall-rule decision.** Run the two previous tasks with `boundary` ∈
  {reflect, slide, stick} on the bandit maze. Report for each rule:
  - position error near walls;
  - the fraction of posterior mass sitting in wall-adjacent bins while the
    true path is not, persisting for more than 50 ms;
  - heading accuracy through the Y-junctions.

  Make the best rule the `Momentum.boundary` default and document why. If no
  rule keeps position error within 2× `RandomWalk` near walls, stop and report:
  this is the trigger for graph-aware momentum
  ([overview Q3](overview.md#open-questions)).
- **Triggered optimizations.** Implement each only if its trigger fires, with
  a baseline captured *before* the change:
  - **Broadcast likelihood.** Trigger: at the chosen S on the real geometry,
    `default_chunk_size` gives fewer than 500 rows. Fix: pass the
    output-layout likelihood to the driver plus a static `expand_index`, and
    expand inside the per-chunk step instead of materializing
    `(rows, S·n)` on the host. This is a driver argument; keep the callback
    contract for existing models.
  - **Restricted fast path.** Trigger: scatter/gather is more than 30% of
    step time. Fix: give `MomentumBlock` a `restricted_to(rows, cols)` that
    returns a block working directly on the restricted indices, and make
    `BlockTransitionOperator.restricted` use it when present.
  - For each optimization, compare outputs before and after (equal within
    float32 rounding) and report the timing delta.
- **Documentation.**
  - `docs/performance_artifacts/momentum/README.md` gets:
    - tables for the micro-benchmark, smoke tests, full runs and wall-rule
      comparison;
    - the code hash and device for every run.
  - Update `docs/velocity_transitions.md` with:
    - a tractability section (measured costs and a rule of thumb for
      choosing S and bin size);
    - the wall-rule decision.
  - CHANGELOG: the default boundary, if it changed, plus any optimizations.

## Deliberately not in this phase

- Real spikes. Real neural data is Phase 6; here only the *geometry* and the
  *behavioural path* are real.
- The Local/Non-Local detector: Phase 4.
- Optimizations without a fired trigger and a baseline.
- Graph-aware momentum. If the wall-rule decision fails, stop and report; do
  not start it inside this phase.

## Validation slice

| Test | Asserts |
| --- | --- |
| `benchmarks/benchmark_momentum_block.py` (not a test; run manually) | Produces the micro-benchmark table; outputs are finite; repeat runs bitwise equal |
| `tests/transitions/test_momentum_block.py::test_restricted_fast_path_matches` (only if implemented) | `restricted_to` results equal the `RestrictedBlock` path for random masks |
| `tests/test_checkpointed_projections.py::test_broadcast_likelihood_matches_tiled` (only if implemented) | Broadcast expansion equals the tiled likelihood path bitwise on CPU |
| `tests/models/test_momentum_decoder.py::test_boundary_default_documented` | `Momentum().boundary` equals the documented default, and the docs page names the same rule |
| Real-geometry runs (manual, breeze) | README tables are complete, with code hash, device, smoke-test extrapolation and full-run measurements |

## Fixtures

Real geometry and paths are exported to
`/cumulus/edeno/non_local_detector_artifacts/momentum/` on breeze and not
checked in. The unit tests above use the Phase 1 and 2 synthetic fixtures
only.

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
