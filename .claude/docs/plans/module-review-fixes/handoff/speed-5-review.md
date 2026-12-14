# Review: speed 5, the fused operator's rank-one blocks as per-state products

Range f32d8c9e..c4076473 on `perf/fused-rank-one-state-products` (worktree
`.claude/worktrees/agent-a4bbe8f286f099fe8`). Commits: 0edeaa55 (tests), 4e340891 (change),
c4076473 (CHANGELOG). Files: `src/non_local_detector/transition_operators.py`,
`tests/transitions/test_transition_operators.py`, `CHANGELOG.md`.

## Spec verdict: ✅ compliant

| constraint | status | evidence |
|---|---|---|
| Covers every block `_rank_one_factors` accepts (zero-bearing masks, restricted, scalar identity, shared source masks with different normalizations, per-step weights, states with no rank-one blocks) | ✅ | `_rank_one_factors` accepts the same block types as before; `rank_one_operator()` fixture (test file l.1198) exercises each case; 8 dense-matrix cases (l.1270) at float32/float64 |
| Shortcut only where the mask is whole | ✅ (slightly broader) | `_MaskedFactors.add` (l.1106) uses the shortcut wherever the vector is constant on its state, not only where it is 1. For constant `c` the vector is exactly `c` times the state indicator and `c` is folded into the coefficient, so this is exact (it also covers the all-zero one-bin `IdentityBlock([0])`). Not a violation |
| Rounding only; `assert_products` tolerances unchanged; forward/backward NaN rule unchanged | ✅ | tolerances untouched in the diff; `_nan_result` still wraps `forward`, `backward` and the backward half of `backward_and_pairs`; golden/compat reported passing (265) |
| One implementation | ✅ | `sources`, `destinations`, `weight_index`, `_flat_weights` and the flat scatter are gone; `grep` over src/tests/docs finds no remnant |
| No new public parameter | ✅ | `fused(self, max_dense_bytes=DEFAULT_MAX_DENSE_BYTES)` unchanged; new class `_MaskedFactors` is private |

## Checks against the requested focus points

**Mask deduplication.** Host `np.array_equal` on float64 copies of the masks, and only
between vectors of the same state (`stored_state == state`, l.1111). Masks are bool (or the
legacy float weights of `UniformBlock`) cast to float and indexed by restriction, so exact
equality is the right relation: no arithmetic precedes the comparison. Equal-but-separately-built
masks compare equal; near-equal float weights would only be stored twice (a cost, not an error).
The normalization is no longer folded into the source vector (`_rank_one_factors` now returns it
separately), which is what makes the dedup possible across blocks with different
normalizations. Each `(source state, target state)` has one block, so each factor pair gets at
most one entry and `+=` versus `=` at l.~926 cannot matter.

I also checked a case the fixture does not have: two spatial states of equal size with
identical masked vectors (sizes (1, 4, 4), unrestricted). The code stores one masked vector per
state (`masked_source_states == (1, 2)`) and matches the dense matrix (float32 max error 5.7e-8).

**Whole-segment detection.** `vector.size and np.all(vector == vector[0])`. A zero-size vector
goes to the masked path with a zero-width row (harmless; a `RestrictedBlock` with no rows
returns `_EMPTY_BLOCK` before this). For the in-package construction site
(`models/_checkpointed.py:233`, `operator.restricted(interior)` then `fused`), I confirmed on the
test `default_layout` (with and without a spatial Local state) that the restricted operator has
no masked factors (`rank_one` (4, 4), `masked_* == ()`), while the unrestricted one has masked
factors in every spatial state. So production takes the no-gather, no-matmul path the report
describes.

**Pair statistics.** `_rank_one_pairs` forms `C ∘ outer(a(filtered), d(ratio))`, scatter-adds
masked rows onto `masked_source_states`, then masked columns onto `masked_destination_states`
(JAX `.at[].add` accumulates repeated indices), adds each block's dot, and multiplies by the
(S, S) weights. `_weighted_rank_one` extends rows first and then gathers columns from the
row-extended matrix, so the (masked, masked) corner is `W[ms_k, md_l]` as required. Correct.

NaN pattern: no caller depends on the old pattern. The operator-check probe
(`core._check_operator_adjoint`) uses finite random vectors; the smoother (`core.py` ~l.1251)
decides the scaled rerun from the smoothed rows only, and the pairs of a NaN input row come with
NaN smoothed rows anyway; the checkpointed EM has no finite check on the pair counts. See Minor 1
for an inaccuracy in how the new pattern is described.

**jit / pytree.** `rank_one`, `source_masks`, `destination_masks` are data leaves (traced);
`masked_source_states` and `masked_destination_states` are static aux data (hashable tuples).
All Python branching (`if self.masked_source_states`) is on static fields, so no tracer bools.
Two fused instances of the same structure with different weights hit one compiled function
(`jax.jit(lambda o, x: o.forward(x))._cache_size() == 1`). Structure changes (different masked
states) recompile, but they also change shapes, as `weight_index`'s length did before.

**CHANGELOG vs report.** Every number matches the report: 0.737 / 0.580 s (36.8 / 29.0 µs per
row), covariate 0.738 / 0.565 s, stationary 4.2e-7 / 6.1e-5 (1.1e-9) / 2.3e-9, covariate
6.6e-7 / 2.7e-5 (4.6e-10) / 8.9e-9, predict 7.2e-7, no MAP changes. The NaN sentence is not
accurate (Minor 1).

## Findings

### Critical

None.

### Important

None.

### Minor

1. **The NaN-pattern claim in the CHANGELOG and report is wrong for operators with masked
   vectors.** `CHANGELOG.md:15` says a NaN in `pair_products`' inputs "reaches only the state
   pairs whose bins it touches (and those of masked vectors over its state), as in
   `BlockTransitionOperator`". The masked products are full-length matmuls
   (`transition_operators.py:1247` `_source_sums`, and `_destination_sums`), and `0 × NaN = NaN`,
   so a NaN anywhere reaches every masked vector's state, wherever the NaN is. Measured on the
   unrestricted fixture: a NaN in `filtered` at state 0, 1, 3 or 4 also makes row 2 (the masked
   source's state) NaN, where `BlockTransitionOperator.pair_products` makes only the NaN's own row
   NaN; a NaN in `ratio` in any state makes columns 2 and 3 NaN. The report's "the branch matches
   the unfused operator for a NaN in `filtered`" (report l.135-140) holds only for the restricted
   fixture, which has no masked sources. No behaviour depends on it (see above); the fix is
   wording: "reaches the state pairs whose bins it touches, and the states of every masked
   vector".

2. **The fixture cannot catch a dedup that ignores the state.** `rank_one_operator`
   (`tests/transitions/test_transition_operators.py:1210`) has spatial states of sizes 6 and 5,
   so masked vectors from different states never have equal length and `np.array_equal` would
   reject a cross-state match even if `stored_state == state` (`transition_operators.py:1111`)
   were deleted. The real layout (Cont and NL with the same interior, unrestricted) is exactly the
   case where such a bug would merge two states' masks. The code is correct (checked by probe
   above), and production builds from a restricted operator, so this is a coverage gap only:
   give two spatial states the same size and masked vector.

3. **A zero discrete weight hides one of the "shared whole-segment source" blocks.**
   `RANK_ONE_WEIGHTS[3, 0] = 0.0` (test file l.1260) multiplies the 3→0 block
   (`UniformBlock(ones(5), ones(1), 0.5)`) to zero in both the dense reference and every product,
   in the bound and per-step cases alike. Only 3→1 (0.25) of that shared pair is checked, so a
   wrong coefficient at factor pair (3, 0) would pass. A nonzero weight there fixes it.

4. **The shortcut is "constant", not "1", and the docs say so inconsistently.** `add`
   (`transition_operators.py:1106`) takes the shortcut for any constant vector and folds the
   constant into `rank_one`, which is exact and covers the zero-mask scalar identity. The
   `fused` and class docstrings say "constant"; the brief said "1 on its whole segment". Only a
   one-bin state's zero mask exercises a constant other than 1; no multi-bin constant-`c` mask
   (legacy float-weight `UniformBlock`) is tested. Informational.

5. **`pair_products` now computes and drops a backward product outside jit.**
   `transition_operators.py:1410` returns `backward_and_pairs(ratio, filtered, w)[1]`. Under jit
   (all hot paths) the unused half is removed; eager callers (the one-off operator-check probe,
   tests) pay one extra backward product. Negligible; noted because the docstring's cost
   sentence describes the pair work only. Also the working dtype now follows `ratio` rather than
   `filtered`; every caller passes equal dtypes, so no effect.

## What I ran

- `uv run --no-sync python` probe (scratchpad `review5/probe.py`, `probe2.py`): equal-size
  two-state dedup against dense; `pair_products` NaN patterns per state for fused (unrestricted)
  and unfused operators; jit cache size across two instances; masked-factor counts for
  `default_layout` restricted and unrestricted. Package path confirmed in the worktree.
- No test suite run (the implementer's results are taken as reported).
