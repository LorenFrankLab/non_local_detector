The `sorted_spikes_kde` Local state now evaluates every unit's spike-position density in one tiled pass per block of decode rows, then adds the units' Poisson terms in unit order. Before, its kernel held a separate evaluation for each padded spike count, plus a log-space evaluation for each when the block had occupancy-tail rows. Its graph, and so its compile time, grew with the spread of spike counts. It also recompiled for each padded number of tail rows and for the shorter last block. On real data, those compiles were the largest part of a first sorted decode.

This is the third part of the compile fix, after #270 (KDE density kernels) and #276 (clusterless decode). It reuses #270's tiled pass.

## Real data

j1620210710 epoch 02_r1, 182 sorted units, 709,321 bins, 1-D, `block_size=300`, A100. Main ccb6e343 and this branch ran in three alternating processes each; every process fit once, then decoded twice. Load average was 34–41 of 96 cores.

| | main | this PR |
|---|---|---|
| first decode | 63.6, 70.2, 64.4 s | 41.5, 41.1, 47.9 s |
| compiles in the first decode | 59 (31–38 s compiling) | 50 (11–12 s) |
| repeat decode | 24.8, 25.5, 25.2 s | 25.0, 24.6, 25.7 s |
| peak device memory | 5.34 GiB | 5.34 GiB |

- **Accuracy:** main and this branch were also run with `JAX_ENABLE_X64=1`, and their state probabilities are bit-identical. Against that float64 result, main's float32 state probabilities are off by up to 3.8e-4, with about 123,000 bins off by more than 1e-5 and 3 bins changing their most likely state. This branch's are off by at most 1.5e-5, with about 390 bins off by more than 1e-5 and none changing state. So the float32 difference between main and this branch, up to 3.7e-4, is main's rounding error.
- **The Local likelihood alone:** 3.70–3.80 s against 3.96–4.05 s on main.

The same recording decoded in 2-D, on a 2 cm grid with 1,648 interior bins, `n_chunks=4` and `block_size=300`, in three alternating processes per version. Load average was 20–73 of 96 cores.

| | main | this PR |
|---|---|---|
| first decode | 209.9, 194.2, 194.0 s | 144.5, 150.4, 147.1 s |
| compiles in the first decode | 81 (52–61 s compiling) | 66 (18–19 s) |
| repeat decode | 151.0, 129.3, 130.8 s | 118.8, 128.5, 119.8 s |
| peak device memory | 17.57 GiB | 17.57 GiB |

- **Accuracy:** between main and this branch, the state probabilities differ by at most 3.2e-5, and no bin changes its most likely state. Runs of the same version differ by up to 4.9e-6. Between versions, 4–8 bins change their most likely position, against 2–4 bins between runs of the same version.

## Design

- **Density pass:** each predict call builds the units' 256-sample tiles once, along with their sorted 1-D keys. Each block of rows evaluates all units' densities against those tiles in one tiled pass, with #270's log-space repair at the points the pass flags.
- **Poisson terms:** rates are formed from log densities, as the place fields are at fit. Each unit's spike counts are scored only against its own density and mean rate.
- **Repair skip:** a flagged point skips the log-space repair when an upper bound on its density shows its rate is below half of `RATE_EPS_HZ`, the floor every rate is clipped to. Its rate is that floor either way, so results are bit-identical with and without the skip. In 2-D with occupancy tails, the skip halves the Local predict time on CPU.
- **Device work:** 1-D bracketing keys are searched on the device, and the log densities stay on the device unless a point needs log-space repair. A first version did both on the host, which made the GPU repeat decode about 3 s slower than main.
- **Block sizes:** they come from what the 256 MiB kernel budget leaves after the tile buffers, counting every `(n_units, n_rows)` array the pass holds. They depend only on the fitted models, the unit count and x64, never on chunks decoded earlier. A full block is split into equal point blocks, so the pass pads none of its rows.
- **Removed:** `_kde_leaf_groups` and the probability-input form of `_local_kde_log_likelihood`.

The CHANGELOG entry gives the full padding and memory bounds:
- compute is at most 1.25 times the units' tiled samples times the rows, plus less than one tile per step;
- the measured footprint is 7.6–9.4% under the budget where the budget limits block size.

## Tests (simulated, CPU)

- New compile tests, which fail on main.
  - The lowered graph has the same size for 8 and 40 units of varied spike counts: 3,443 operations on this branch for both, against 12,812 on main for 40 units.
  - Compile counts stay bounded over 13 chunks that include tail rows and a ragged last chunk.
  - 180 units, 60,000 bins: the Local compile took 8.9 s on main and 0.21 s here in 1-D; 10.7 s and 0.18 s in 2-D, plus 1.5 s of repair compiles.
- **Unit isolation:** a full predict equals the sum of single-unit predicts, on a recording built so that mixing would show, at single-block and multi-block sizes.
- **Repair skip:** results with the skip exactly equal results without it. On a case built to have repairs, the skip removes some. The bound sits above the true density wherever it removes a repair, and NaN floors leave points flagged.
- **Tiles:** a test checks they are built once per predict call.
- **Workspace:** the compiled workspace, arguments and outputs fit the budget at `block_size` 300 and 10,000, in float32 and x64, 1-D and 2-D. The test fails if the sizing is 4x looser.
- **Against main:** under x64 the Local log likelihoods match within 1.5e-13 and the state probabilities are identical. In float32, the state probabilities move by at most 4.9e-5, and no most likely state changed. The NaN patterns are identical, and the golden regression passes with its data untouched.
- **CPU repeat decode** of the Local predict, 60,000 bins, `block_size=300`, alternating, median of 5:
  - 180 units, 1-D: 11.9 and 13.8 s on main, 5.6 and 7.4 s here;
  - 180 units, 2-D: 43.5 and 43.1 s on main, 17.6 and 17.5 s here;
  - 5 units with many spikes: 12.7 and 11.7 s on main, 5.3 and 5.0 s here.
- ruff check, ruff format check and strict mypy are clean.

## Known costs and follow-ups

- In 2-D, blocks that need log-space repair still copy their values to the host and back, about 3 ms per block.
- The 2-D comparison has no float64 reference, so it doesn't show which version's float32 rounding is closer. In 1-D, main's was the larger error.
- In 2-D, #270's log-space repair still compiles once per power-of-two size of its flagged set: 2 times in the 2-D CPU case above, 5 in the 13-chunk compile test.
- Each block still syncs once on whether any point was flagged, so its host work (about 10 ms) does not overlap the device pass.
- On CPU, 5,700-row blocks were 11–14% faster than the final 23,244-row blocks in 1-D. The cause looks like cache size, since GPU timing is the same at both sizes.
- This branch and #276 conflict only in CHANGELOG.md.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
