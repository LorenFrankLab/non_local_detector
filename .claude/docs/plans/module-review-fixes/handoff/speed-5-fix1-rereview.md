# Re-review: speed 5, fix round 1 (GPU)

Range ff313ed6..26777a14 on `perf/fused-rank-one-state-products` (worktree
`.claude/worktrees/agent-a4bbe8f286f099fe8`). Commits: f617073a (perf: one zero-padded
reduction for the state sums; the small `rank_one` products as sums of terms), 26777a14
(CHANGELOG numbers). Files: `src/non_local_detector/transition_operators.py`, `CHANGELOG.md`.
No test, tolerance, golden or compat file is in the range (`git diff --stat`).

## Verdict: ADDRESSED

The finding was that on an A100 the plain smoother step (backward, no pairs) was slower than
main (30.2 → 34.6 µs) and compiled about 2.5 s longer. From the report's kernel table (breeze
GPU 9, idle, main / c4076473 / fix alternating, two runs each):

| kernel | main | fix (f617073a) | criterion |
|---|---|---|---|
| forward | 28.03, 28.04 µs | 25.04, 25.06 µs | faster ✅ |
| backward, no pairs | 30.22, 30.27 µs | 24.49, 24.49 µs | faster ✅ (was 35.45 at c4076473) |
| backward, pairs | 33.39, 33.37 µs | 25.45, 25.43 µs | faster ✅ |
| first call, forward | 4.84, 4.80 s | 3.75, 3.70 s | ≤ +0.5 s ✅ |
| first call, backward no pairs | 8.32, 8.16 s | 6.49, 6.57 s | ≤ +0.5 s ✅ |
| first call, backward pairs | 7.32, 6.90 s | 6.30, 6.84 s | ≤ +0.5 s ✅ |

The two runs per variant agree within 0.06 µs per step, and every gap to main is 3–8 µs, so
run-to-run noise does not change the conclusion. The cause is documented with trace and HLO
evidence (a 1,648-bin state sum fused into the 4×4 `dot_general`, 10.5 µs per step), and the
fix removes that kernel.

The rest of the brief still holds:

- **Rounding only.** CPU EM/predict differences from main are 3.6e-7 / 7.2e-7 / 5.4e-7 in
  state probabilities, no MAP changes (report). My probe: fused products against the unfused
  `BlockTransitionOperator` within 2.4e-7 (float32) / 1.8e-15 (float64) relative across
  seven size patterns, and against c4076473's fused forward within 1.1e-7 (float32).
- **NaN rule.** `_nan_result` still wraps `forward`, `backward` and the backward half of
  `backward_and_pairs` (unchanged lines). The `pair_products` NaN pattern is bit-for-bit the
  same as c4076473's for a NaN in each state, in `filtered` and in `ratio`, with and without
  masked vectors (probe).
- **Masked path.** Unchanged apart from going through `_small_product`; matches the unfused
  operator (probe cases with `hole_state`), and the unrestricted fixture tests pass.
- **One implementation.** `_small_product` replaces the three `jnp.matmul` calls on
  `rank_one`; the mask matmuls are untouched and nothing parallel is left.
- **Tests, tolerances, golden/compat data.** Untouched (diff stat). `-k "fused or rank_one"`
  on `tests/transitions/test_transition_operators.py`: 14 passed.

## Focus checks

**Zero-padded single reduction** (`_state_sums`, `transition_operators.py:1233`). Each state's
slice is padded with zeros to `max(self.state_sizes)` and the stacked (S, width) array is
summed over axis 1. Adding zeros leaves every row's sum unchanged except for summation order,
and rows never mix, so:

- size-1 states (padded with width − 1 zeros), all-equal sizes (padding of 0, a no-op) and
  states with no rank-one blocks (their sum is computed and multiplied by zero coefficients,
  as before) are all correct. Probe cases (5, 5, 5), (1, 1, 1), (1, 1, 7, 7),
  (1, 9, 4, 3) with and without a state that has no rank-one block, and (1, 2000) all match
  the unfused operator at rounding level.
- A zero-size state (possible after `restricted` with no kept bins in a state) pads an empty
  slice to `width` zeros and sums to 0, the same as the old `jnp.sum` of an empty slice.
- NaN: a NaN in state i's bins makes row i's sum NaN and no other row's; zero padding cannot
  create or remove a NaN (`0 + NaN = NaN`; `inf + 0 = inf`). Confirmed by the identical
  per-state NaN patterns above.

**`_small_product`** (`transition_operators.py:1276`). For a 1-D `left` of length F_s and
`right` of shape (F_s, F_d), `sum_k left[k] * right[k]` is `left @ right`; for a 2-D `left`
(F_s, F_d) and 1-D `right` (F_d,), `sum_k left[:, k] * right[k]` is `left @ right`. The
loop length is `right.shape[0]`, which equals the contracted dimension in both call shapes.
With masked factors, `_source_sums` / `_destination_sums` return length S + K and
`_weighted_rank_one` is (S + Ks, S + Kd), so the shapes agree and all masked factors are
included. F is at least S ≥ 1, so `functools.reduce` never sees an empty list. The
elementwise form is exact float32 multiply-add, so it cannot pick up TF32 the way a default
precision matmul could; dropping `Precision.HIGHEST` here is safe. NaN and `0 × inf`
propagate as in a matmul.

**Memory of the padded array.** It is (S, max state size), so the transient grows as
S × max(size) rather than n_bins. Measured on CPU with `memory_analysis().temp_size_in_bytes`
of the jitted `forward`, `backward` and `backward_and_pairs` (float32, all-uniform blocks):

| state sizes | c4076473 temp | f617073a temp | padded array |
|---|---|---|---|
| (1, 1, 1648, 1648) (real 2-D layout) | 10.0 KB | 26.5 KB | 26.4 KB |
| (1, 100000) | 103 KB | 803 KB | 800 KB (2× the vector) |
| (1, 1, 1, 1, 100000) | 103 KB | 2.0 MB | 2.0 MB (5× the vector) |

So the worst case is S times the vector (an S-fold blow-up when one state holds nearly all
bins), but it is a per-step transient inside the scan, not multiplied by rows: no fused
product is vmapped over rows (`grep vmap` in `core.py`, `models/_checkpointed.py`,
`transition_operators.py` finds only docstrings). At 2 MB for a 100,000-bin state it is
negligible beside the likelihood rows and the dense block. GPU temp was not measured; XLA
may fuse the pad into the reduction there. Minor (see 1).

**Tests still exercise the changed code.** Every fused product calls `_state_sums` and
`_small_product`. `rank_one_operator` has sizes (1, 1, 6, 6, 4) unrestricted and
(1, 1, 5, 6, 3) restricted, so padding to a width of 6 is applied to size-1, 3-, 4- and
5-bin states, equal-size states 2 and 3 pad by 0, and state 4 has no rank-one block. The
unrestricted parametrization has masked source and destination factors, so `_small_product`
runs with S + K terms. `test_fused_rank_one_blocks_match_the_dense_matrix` covers float32 and
float64, bound and per-step weights. An all-equal-sizes fused case is not in the tests; my
probe covers it.

**CHANGELOG vs report.** Every number matches: A100 25.0 / 28.0, 24.5 / 30.2, 25.4 / 33.4 µs;
first calls 3.7 / 4.8 s, 6.5 / 8.2–8.3 s, 6.3–6.8 / 6.9–7.3 s; CPU 0.744 → 0.681 s
(37.2 / 34.0 µs per row at 20,000 rows), covariate 0.734 / 0.624 s; differences 3.6e-7,
6.6e-5 (1.1e-9), 2.0e-9; 7.2e-7, 4.0e-5 (6.8e-10), 7.5e-9; predict 5.4e-7. The CPU numbers
are the new ones (the old 0.737 → 0.580 s is replaced), so the CPU trade-off against
c4076473 is reflected, though not stated as a trade-off (that is fine for a changelog; the
report explains it).

## Findings

### Critical

None.

### Important

None.

### Minor

1. **The padded state sums cost S × max(state size) per product and give back part of the
   CPU gain.** Measured above: 2× the vector for (1, 100000), 5× for (1, 1, 1, 1, 100000),
   materialized on CPU. Memory is negligible (a per-step transient), but the CPU E-step went
   from 0.580 s at c4076473 to 0.681 s (main 0.744 s), and the cost grows with how unequal the
   states are. The report weighed the grouped-reshape variant (0.585 s CPU, +0.75 s paired
   first call on GPU) and chose the GPU criteria; that is a defensible call, recorded here
   only so the trade-off is visible if a CPU-heavy or very skewed layout matters later.
2. **Kernel table has two runs per variant.** The repo's GPU-timing note asks for at least
   three alternating runs. The two runs agree within 0.06 µs and the margins over main are
   3–8 µs per step, so this does not affect the verdict; the closest first-call pair
   (paired backward, 6.84 vs 6.90 s) is within noise but far inside the +0.5 s allowance.
3. **`_small_product`'s docstring carries a machine-specific benchmark** ("A100, states of
   1,648 bins: 10.5 us of a 35 us smoother step"). Useful as the reason for the unusual form;
   it will age, and the CHANGELOG already records the numbers. Informational.

## What I ran

- `uv run --no-sync python scratchpad/rereview5/probe.py` (package path confirmed in the
  worktree; c4076473's module loaded from `git show` for comparison): products of the fused
  operator against the unfused operator for seven size patterns in float32 and float64;
  `pair_products` / `backward_and_pairs` NaN patterns per state against c4076473, with and
  without masked vectors; compiled CPU temp bytes for three skewed layouts, old and new.
- `uv run --no-sync pytest tests/transitions/test_transition_operators.py -k "fused or
  rank_one"` → 14 passed.
- No broad suites, no GPU runs (the report's GPU numbers are taken as reported).
