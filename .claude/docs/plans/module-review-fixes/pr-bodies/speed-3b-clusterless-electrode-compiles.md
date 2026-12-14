The default `clusterless_kde` decode now reduces every electrode in one compiled pass, non-local and Local alike. Before, each electrode called its own kernel, compiled for its padded spike count, padded encoding-sample count and feature count, so most electrodes compiled a kernel of their own, and each new chunk brought new spike counts. On real data, that compiling was most of the first decode's time.

This is the second part of the compile fix, after #270 (KDE density kernels).

## Real data

j1620210710 epoch 02_r1, 22 tetrodes, 709,321 bins, A100. Main ccb6e343 and this branch ran in three alternating processes each, every process fitting twice and decoding twice:

| | main | this PR |
|---|---|---|
| first decode | 104.7–110.4 s | 48.0–54.1 s |
| compiles in the first decode | 130 (76–83 s compiling) | 103 (21–27 s) |
| repeat decode | 24.3–26.3 s | 24.0–27.0 s |
| fit | 7.7–7.9 s | 7.8–8.2 s |
| peak device memory | 5.34 GiB | 5.34 GiB |

- State probabilities differ from main by at most 1.3e-5, against 1.2e-5 between two runs of main. No bin's most likely state changed in any pair.
- Before #270 and this PR, the first decode took about 150 s.
- On CPU (same epoch, an earlier version of this branch that differs only in how small chunks choose their block size), the repeat decode took 364.6 and 370.8 s, against 374.6 and 371.6 s on main.

## Design

- Each electrode's encoding samples are cut into 256-row tiles, reusing #270's tiling helpers.
- Marks are padded with zero features to the widest electrode. A feature mask keeps the distances and the mark normalizer exact.
- Each chunk's decoding spikes are cut into blocks of one shared size. The chunk picks that size from its own spikes alone, so its values don't depend on which chunks were decoded before it.
- The pass scans over electrodes. Each electrode's blocks are reduced only over its own tiles, with its own weights, bandwidths, mean rate and background. A spike reaches encoding data only through its block's electrode index.
- Groups of up to 8 blocks and 8 tiles share one GEMM, so electrodes with many spikes still get large GEMMs.
- The opt-in `enc_tile_size` / `use_streaming` reductions now share the scaled-GEMM, exact-repair and background steps with the new pass. Their non-local outputs are bitwise unchanged. They still compile once per electrode, as before.
- `likelihoods.common.local_kde_log_ratio` is removed; no code path used it after this change. `benchmarks/qualify_long_encoding.py` now runs its Local step through the new pass.
- A decoding mark whose feature count differs from its electrode's encoding marks now raises `ValidationError` before the kernel. Before, it raised a bare `ValueError` from inside the kernel.

The CHANGELOG entry has the full padding and memory bounds:
- encoding padding is fewer than 256 rows per electrode;
- reduced (spike, tile) pairs are at most 1.25 times the real work, or the real work plus fewer than 16 spikes per electrode;
- the non-local workspace is the budget plus the position factors of the electrode with the most encoding samples.

## Tests (simulated, CPU)

- New compile test, which fails on main. One predict compiles 1 marked kernel per mode for 8 and for 40 electrodes; main compiles 8 and 34. Over 12 chunks, 40 electrodes in 2-D compile 6 and 6, against main's 72 and 88.
- Electrode isolation is tested on a recording built so that mixing would show, at single-block and grouped-block sizes, on both row-sum paths. Three deliberate mixing mutations each failed it.
- A sparse chunk followed by a dense one: the dense chunk picks the same block size and gives bitwise-equal output as when decoded alone.
- New workspace tests: compiled workspace stays within the budget at 2-D, 1-D and 40,000-bin sizes. They fail when the budget is loosened 4x or tile groups go uncounted.
- Against main, log likelihoods moved by at most 1.1e-6 relative. Detector state probabilities, with and without the Local state and in 1-D and 2-D, moved by at most 5.1e-6. Golden regression passes with its data untouched.
- ruff check, ruff format check and strict mypy are clean.

## Known costs and follow-ups

- On CPU, on small simulated chunks (12 chunks of 500 rows, electrodes of 17 to 3,000 spikes), the non-local pass is 15–20% slower than main on repeat calls (0.22 s against 0.18–0.19 s). The Local pass is faster than main there (0.36 s against 0.44–0.45 s). Real data on CPU is at parity (above).
- The opt-in `enc_tile_size` / `use_streaming` paths still compile once per electrode.
- Already on main: refitting the occupancy model with a different sample count recompiles `_compiled_scaled_kde_log_density`.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
