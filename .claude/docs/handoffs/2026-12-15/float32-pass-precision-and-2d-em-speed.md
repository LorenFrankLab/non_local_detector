# Handoff: float32 decoder pass precision, and 2-D EM speed PRs (#339, #341, #342, #344)

Session from 2026-12-13 to 12-14 (core.py speed and memory for long 2-D EM recordings, then the float32 decoder fix).

## Goal

- The user's focus since 2026-12-14 is speeding up 2-D EM on long recordings. The user rejected batched (segment-parallel) passes.
- Fix the float32 decoder inaccuracy. Random-walk-only decoders (`SortedSpikesDecoder` and `ClusterlessDecoder` defaults) lose replays because float32 linear-space passes zero bins below about 1e-38 of a row's peak, and a random walk refills a zero bin only from its neighbours.

## Current state

Everything is committed and pushed. No worktree has uncommitted files, and none of my jobs is running on breeze or zephyr (checked 2026-12-15: no `core_*` tmux sessions on either host). Nothing is merged.

| PR | Branch | Head (on GitHub) | Base | State |
| --- | --- | --- | --- | --- |
| #344 | `fix/decoder-pass-precision` | 34e08007 | main | draft; all CI green 2026-12-14 |
| #339 | `perf/filter-step-fewer-kernels` | ea590627 | `perf/blocked-smoother-predicted-rows` (#338) | open, green when last checked |
| #341 | `feat/result-store-reach` | d617eea9 | main | open, green when last checked |
| #342 | `feat/interior-state-bins` | 4d031e1a | main | draft, green when last checked |

#338 (`perf/blocked-smoother-predicted-rows`) started in this session. Another session has since pushed it to 1499f4c9, with its base moved to `perf/covariate-pair-statistics`. My local copy at 1b418ae4 is stale. The branches `perf/blocked-smoother-review-fixes`, `perf/stationary-counts-from-smoother` and `perf/probe-mixture-one-pass-device-sums` are not mine. #339 may need a rebase onto #338's new head before it merges.

## #344: what it does

- `models/_pass_precision.py` adds `pass_dtype(continuous, discrete, state_ind)`. The passes stay float32 when the smallest entries of the state-to-state blocks guarantee every bin a refill of at least `tiny/eps` (about 1e-31) within two steps. Otherwise they run in float64, inside JAX's scoped x64 mode. The likelihood is still float32, and results are cast back to float32.
- EM's memory estimate and structured EM's default `chunk_size` count the working dtype.
- EM raises a `NumericalWarning` when an M-step moves the passes to float64.
- There is no override option.
- Real-data evidence is in the PR body and the CHANGELOG, from four ten-minute clusterless 2-D problems on an A100:
  - Float32 is wrong on three of the four problems.
  - Float64 matches a log-space float64 reference to 7e-13.
  - Device memory for the passes doubles.
- A float32 log-space prototype exists: `/cumulus/edeno/core_probe_20261213/logspace_passes.py`, with logs `logspace*.log` there. Its error was 4e-6 to 9e-4, at float32 memory and +10–22% GPU time. It was recorded as the alternative considered, not built into the package.

## Next steps, in order

1. Wait for the user's review of #344 and mark it ready only when asked.
2. If #338 merges first, rebase #339 on main and rerun its CI.
3. Add the A100 interior-layout numbers to #342's description, if the user wants them. On the whole j16 2-D session with 3 EM iterations, the steady run went from 316.8–316.9 s to 280.6–281.5 s, and peak host RSS fell from 164.7 to 32.85 GiB. Peak GPU memory was 24.52 GiB for both. Only 2 processes per version were run.
4. Server cleanup once the user agrees:
   - `/cumulus/edeno/core_probe_20261213/rerun_case/` (dumped decoder inputs, about 17 GB or more) and `synth/`.
   - `/cumulus/edeno/pr339_ci` after #339 merges.

## Decisions waiting on Eric

- #344: whether to add a user option to force float32 or float64; whether log-space passes should ever ship, for example as a memory-saving decoder mode.
- #338 and #339: the go-ahead to merge.
- #341: whether `"auto"` with `result_path` should choose dense EM for small state spaces.
- #342:
  - how to release the interior layout, since Spyglass `populate` breaks until it indexes `initial_conditions_`;
  - whether to add an `environment=` argument;
  - whether `to_full_grid` fills with 0 or NaN.

## Gotchas

- A reference for the float64 passes must use the float64 transition the model holds. Float32 rounding zeroes the transition's far tails; it alone accounted for 21 nats and 159 rows at variance 1.
- The NonLocal detectors' frozen No-Spike row moves the EM precision switch from about 1e-15 to about 1e-27. A simulated EM run with `tolerance=1e-12` does switch at iteration 9. `tests/models/test_em_initial_conditions.py::test_non_local_states_stay_reachable_at_the_start_of_a_decode` ignores that warning by a filter mark.
- Shipped trees on the server need `_version.py` copied in, because it is git-ignored.
- Unexplained: the float64 filter is about 30% slower inside the model than on dumped inputs.
