# Speed 5: the fused operator's rank-one blocks as per-state products — report

Branch `perf/fused-rank-one-state-products`, made from `origin/main` at f32d8c9e. Worktree
`/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a4bbe8f286f099fe8`.
Local commits only, nothing pushed.

| commit | content |
|---|---|
| 0edeaa55 | tests: generality cases against the dense matrix, plus a check that each distinct factor is stored once (fails on main) |
| 4e340891 | perf: the new rank-one form; the old `sources`/`destinations`/`weight_index` form is removed; docstrings |
| c4076473 | docs: CHANGELOG entry under `[Unreleased]` |

## Design

All of it is in `src/non_local_detector/transition_operators.py`. No other source file changed.

- **`_rank_one_factors`** now returns `(source_vector, normalization, destination_vector)` and
  no longer folds the normalization into the source. It accepts the same blocks as before:
  `UniformBlock` with a finite scalar normalization, `(1, 1)` `IdentityBlock`, and
  `RestrictedBlock`s of them (an empty restriction still returns `_EMPTY_BLOCK`).
- **`_MaskedFactors`** (new, private, host only) files each block's source or destination
  vector under its state:
  - When a vector is constant `c` on its state's bins (all-ones masks after restriction to the
    interior, and every one-bin state, mask 0 included), nothing is stored. It gets factor index
    `state`, and `c` goes into the coefficient.
  - Any other vector is stored once per state (`np.array_equal` dedup), at index
    `n_states + k`.
- **`BlockTransitionOperator.fused`** builds `rank_one`, an (S + Ks, S + Kd) float64 matrix.
  Each block adds `normalization × source constant × destination constant` at its
  (source factor, destination factor) entry. A factor belongs to exactly one state, so each
  entry maps to one state pair. The signature is unchanged.
- **`FusedBlockTransition`** has these fields:
  - `rank_one`, `source_masks` (n_bins, Ks), `destination_masks` (Kd, n_bins);
  - static `masked_source_states`, `masked_destination_states`;
  - and, as before, `blocks`, `block_positions`, `state_sizes`, `discrete_weights`.

  The products:
  - **forward:** `a = [per-state sums of p, p @ source_masks]`, then `a @ (rank_one ∘ W)`.
    The result is a per-state broadcast of the first S entries, plus `(rest) @ destination_masks`.
    Other blocks are added as before.
  - **backward:** the transpose.
  - **pairs:** `rank_one ∘ outer(a(filtered), d(ratio))`. Masked rows and columns are
    scatter-added onto their states, the other blocks' dots are added, and the result is
    multiplied by the (S, S) weights.
  - **`W`:** the (S, S) weights. When masked factors exist, rows and columns are gathered for
    them by their static states. With none (the real 4-state case), `W` is the weights as they
    are, with no gather, and there are no mask matmuls.
  - **`pair_products(filtered, ratio, w)`** is now `backward_and_pairs(ratio, filtered, w)[1]`;
    under jit the unused backward half is dead code.
  - **NaN rule:** `_nan_result` on the `forward` and `backward` outputs, unchanged.
  - **Per-step weights:** `_flat_weights` became `_weights` (S, S); blocks index `[source, target]`.
- **Removed:** `sources`, `destinations`, `weight_index`, `_flat_weights`, the flat-index scatter
  and the old per-block column/row construction. There is no second path.

## Generality cases and their tests

`tests/transitions/test_transition_operators.py` has a new fixture, `rank_one_operator()`. It has
five states of sizes (1, 1, 6, 5, 4):

| case from the brief | where |
|---|---|
| masks 0 on some bins | `hole_2` source and destination masks; `hole_3` destination |
| restricted blocks | `restricted=True`: state 2 kept to its interior (its hole masks become whole), state 3 kept whole (its hole stays masked), one bin of state 4 dropped |
| scalar identity blocks | `IdentityBlock([1])` (0→0) and `IdentityBlock([0])` (1→1) |
| several targets sharing a source mask with different normalizations | 2→1 and 2→3 share masked `hole_2` (0.3 and 0.14); 3→0 and 3→1 share whole `ones(5)` (0.5 and 0.25); destination `hole_2` shared by 0, 1 and 3 |
| per-step discrete weights | `per_step=True` passes the (5, 5) weights to every product |
| states with no rank-one blocks | state 4: dense blocks only, in and out |
| other blocks keep their own products | dense blocks and a spatial `IdentityBlock(hole_2)` |

The tests:

- `test_fused_rank_one_blocks_match_the_dense_matrix[restricted × per_step × float32/float64]`
  (8 cases) checks the following:
  - `forward` and `backward` against `to_dense() * W`, through the unchanged `assert_products`
    tolerances;
  - `pair_products` and the pair half of `backward_and_pairs` against `pair_reference`, at the
    existing pair tolerances (float32 rtol 1e-5 / atol 1e-7; float64 1e-12 / 1e-14);
  - the `backward_and_pairs` backward against `joint @ ratio`;
  - the NaN rule: a NaN at the first or last bin makes all of `forward`, `backward` and the
    `backward_and_pairs` backward NaN.

  These pass on main too. They guard behaviour, not a red test.
- `test_fused_rank_one_blocks_keep_one_factor_per_distinct_mask[restricted]` (2 cases) checks
  the stored factor shapes and states:
  - unrestricted: 1 masked source, in state 2, and 2 masked destinations, in states 2 and 3;
  - restricted: 0 masked sources and 1 masked destination, in state 3.

  It also checks that the 11 non-rank-one blocks keep their own products. It failed on main
  with `AttributeError: ... no attribute 'source_masks'` and passes on the branch.

The existing fused tests also pass unchanged:

- the default four-state layout, restricted and not;
- pair products (bound and per-step);
- HMM filter, smoother and gradients against the dense reference, including the NaN-likelihood
  case;
- Gaussian dense-budget tests;
- `backward_and_pairs` against separate products;
- the protocol tests.

## Differences

**Products.** Every product test passes within the existing tolerances. No tolerance was
changed, and `tests/golden_data/` and `tests/compat_data/` were not touched.

**EM and predict, float32 CPU, main vs branch, same process settings.** The simulation:

- 2-D, 40×40 cm arena at 2 cm bins, so states of (1, 1, 484, 484);
- 25 place cells and 20,000 rows at 50 Hz, `chunk_size=4000` (5 chunks), `max_iter=6`;
- non-local events (0.4 s every 4 s) and silent gaps, so the posterior mass is non-degenerate:
  mean state probabilities 0.90 / 0.017 / 0.086 / 4e-6, and Local, No-Spike and Cont-NL are each
  the most likely state in some bins.

| run | state probabilities max \|Δ\| | marginal LL max \|Δ\| (rel) | discrete transitions max \|Δ\| | bins whose most likely state changed |
|---|---|---|---|---|
| structured EM, stationary ("counts") | 4.2e-7 | 6.1e-5 (1.1e-9) | 2.3e-9 | 0 of 20,000 |
| structured EM, covariate `1 + speed` ("responses") | 6.6e-7 | 2.7e-5 (4.6e-10) | 8.9e-9 (all 20,000×4×4) | 0 of 20,000 |
| checkpointed structured predict | 7.2e-7 | 6.5e-6 (1.1e-10) | — | 0 of 20,000 |

Further checks:

- Main is deterministic run to run: two main runs were bitwise equal in state probabilities,
  marginal LL and transitions.
- The state-probability row sums deviate from 1 by at most 6.0e-7, the same as main's
  (6.0e-7 / 6.0e-7 / 4.8e-7).
- Every output is finite.

An earlier simulation without non-local events collapsed into Local (transitions out of Local
about 1e-12). Its differences were near zero (1e-15 state probabilities), so it was replaced; a
comparison on it would have tested nothing.

**Golden and compat.** `tests/test_golden_regression.py` and
`tests/models/test_stored_artifact_compatibility.py` pass unchanged (265 passed).

**NaN pattern of `pair_products`.** The brief's rule does not cover this. I changed nothing for
it on purpose; the pattern follows from the new form.

- On main, a NaN in `filtered` or `ratio` reached every rank-one pair, through the 0 × NaN
  terms of the full-length matmuls.
- On the branch, it reaches the pairs of the state it sits in, as in the unfused
  `BlockTransitionOperator`. It also reaches the pairs of every masked vector's state, wherever
  the NaN is, because the masked-vector products run over all bins.
- With no masked vectors (an operator restricted to the track interior, which is what the
  detectors build), the pattern matches the unfused operator exactly. See "Review fixes",
  item 1, for the measurements. (This paragraph replaces an earlier, inaccurate description.)
- Nothing downstream changes: a NaN input row already makes the smoothed rows and the backward
  output NaN.

## CPU times

Steady E-step = median of the driver calls after the first (compile) and before the last
(final E-step without statistics, recompiled). Each process runs 6 counts E-steps plus the final
one. Main is run from `git archive f32d8c9e src` via `PYTHONPATH`, in the same venv; each run
printed the package path to confirm which source it loaded. The runs alternated
main, branch, main, branch, …, and the machine load average was 3.9–4.9.

| | run 1 | run 2 | run 3 | median | per row |
|---|---|---|---|---|---|
| main | 0.737 s | 0.729 s | 0.737 s | **0.737 s** | 36.8 µs |
| branch | 0.572 s | 0.580 s | 0.594 s | **0.580 s** | 29.0 µs |

That is 21% less E-step time on CPU. Covariate EM, one process each: 0.738 s on main against
0.565 s on the branch. Checkpointed predict, one call including compile: 2.28 s against 2.15 s.
GPU timing is left to the orchestrator.

## Commands run and results

- `uv sync` succeeded. `non_local_detector.__file__` is in the worktree.
- New tests on main:
  `uv run --no-sync pytest tests/transitions/test_transition_operators.py -k fused_rank_one` →
  8 passed, 2 failed (the expected `AttributeError`).
- `uv run --no-sync pytest tests/transitions/test_transition_operators.py tests/core/test_transition_operator_protocol.py`
  → 220 passed. Run twice: after the change, and after the docstring edits.
- `uv run --no-sync pytest tests/test_golden_regression.py tests/models/test_stored_artifact_compatibility.py`
  → 265 passed.
- `uv run --no-sync pytest tests/models/test_checkpointed_em.py tests/core/test_checkpointed_inference.py`
  → 221 passed.
- `uv run --no-sync ruff check src/ tests/` → all checks passed.
  `uv run --no-sync ruff format --check src/ tests/` → 355 files already formatted.
- `uv run --no-sync mypy` → no issues in 93 source files. The first run flagged a reused
  variable name, which I fixed before committing.
- Scratch harness (not committed), in
  `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/scratchpad/`:
  - `structured_em_bench.py MODE OUT.npz --rows 20000 --chunk 4000 --iters 6` (MODE =
    counts / responses / predict);
  - `compare.py` (the differences above);
  - `timing.sh` (the alternating runs);
  - `nan_pairs.py` (the pair NaN patterns);
  - `dtype_probe.py` (confirmed that EM calls the fused operator in float32).

## Not verified

- GPU (A100) timings, and the real j1620210710 recording. The brief leaves both to the
  orchestrator.
- float64 (x64) end-to-end EM, main against branch. float64 is covered at the product level
  only, by the tests at the existing 1e-12 tolerances.
- CI's JAX 0.12 and x86 runners. This was run on local macOS arm64 with the locked JAX.
- The full test suite was not run, per the brief; only the targeted files above.
- Whether XLA on GPU fuses the per-state slice sums and broadcasts as well as the brief's sketch
  did. The branch's real 4-state operator should compile to the same ops as that sketch: no
  masked factors, `W` used as is, 4 slice sums, a 4×4 matmul and 4 broadcasts. But the
  orchestrator's GPU run is the check.

## Review fixes

Review: `.claude/docs/plans/module-review-fixes/handoff/speed-5-review.md`. Nothing under `src/`
changed. The source is byte-identical to c4076473 (`cmp` against a saved copy after the mutation
check below).

| item | change | commit |
|---|---|---|
| 1. NaN wording | `CHANGELOG.md` now says a NaN reaches the pairs of the state it sits in, and also those of every masked vector's state, wherever it is (the masked products run over all bins). With no masked vectors it matches `BlockTransitionOperator`. The report's NaN paragraph is rewritten to match. No docstring made the claim: the class docstring speaks only of `forward` and `backward`. | ff313ed6 (CHANGELOG); the report is untracked |
| 2. Fixture cannot catch a dedup that ignores the state | Spatial states 2 and 3 now have the same size (6). Both hold the masked vector `hole` as a source (2→1, 3→2) and as a destination (0→2, 3→2, 0→3); state 3 also has `hole_3` as a destination. The expected factors are: unrestricted, masked sources in states (2, 3) and masked destinations in (2, 3, 3); restricted, (3,) and (3, 3). | 47782d59 |
| 3. Zero weight hid the 3→0 block | `RANK_ONE_WEIGHTS[3]` is now `[0.1, 0.3, 0.2, 0.3, 0.1]`; the matrix has no zero weights left. Both blocks sharing state 3's whole-segment source (3→0 at 0.5 and 3→1 at 0.25) count. | 47782d59 |
| 4. Multi-bin constant mask other than 1 (optional) | State 2's constant source is `np.full(6, 0.5)`, shared by 2→0 (normalization 1.0) and 2→3 (0.7/6). | 47782d59 |

So the fixture table under "Generality cases and their tests" describes 0edeaa55. The current
fixture (47782d59) covers the same cases plus items 2 to 4.

**Mutation check for item 2.** I deleted `stored_state == state and` at
`transition_operators.py:1111` and ran
`uv run --no-sync pytest tests/transitions/test_transition_operators.py -k fused_rank_one`:
5 failed and 5 passed. The failures were the 4 unrestricted dense-matrix cases (float32 and
float64, bound and per-step) and `keep_one_factor_per_distinct_mask[False]`. The restricted
cases pass, as expected: only state 3 keeps masked vectors there. Then
`git checkout -- src/non_local_detector/transition_operators.py`, and `cmp` with the saved copy
of c4076473's file was identical.

**NaN measurements for item 1** (scratchpad `nan_pairs2.py`, `nan_pairs3.py`):

- The new fixture, unrestricted (masked sources in states 2 and 3): a NaN in `filtered` in state
  0 makes the fused pair rows 0, 2 and 3 NaN, where the unfused operator makes only row 0 NaN.
  States 1 and 4 behave likewise. A NaN in state 2 or 3 gives rows 2 and 3. `ratio` gives the
  same pattern in columns.
- The fused pattern is always a superset of the unfused one: no entry that the unfused operator
  makes NaN stays finite.
- Restricted: only state 3 is added.
- `default_layout` restricted to the interior (no masked vectors, with and without a spatial
  Local state): the pattern equals the unfused operator's for a NaN in each state, in
  `filtered` and in `ratio`.

**Checks after the fixes:**

- `uv run --no-sync pytest tests/transitions/test_transition_operators.py tests/core/test_transition_operator_protocol.py`
  → 220 passed in 28.6 s.
- `uv run --no-sync ruff check src/ tests/` → all checks passed.
- `uv run --no-sync ruff format --check src/ tests/` → 355 files already formatted.
- `uv run --no-sync mypy` → no issues in 93 source files.

## Fix round 1 (GPU)

### Cause

At c4076473, XLA on GPU fused one state's 1,648-bin sum *into* the 4×4 product with
`rank_one` that consumed it, so each of the product's 16 entries summed those bins again.

Trace evidence, from `jax.profiler.trace` of `ci._backward_chunk` on the first 2,000 rows of
the captured chunk, on breeze GPU 6, analysed with `analyze_xprof_trace.py`:

- Kernel time per step:
  - plain smoother (no pairs): main 33.25 µs (8.13 kernels per step), c4076473 35.20 µs
    (8.25 kernels per step);
  - paired smoother: main 36.65 µs, c4076473 29.40 µs.
- c4076473's hottest plain kernel was `input_reduce_fusion_21`: 21.0 ms over 2,000 calls, so
  10.5 µs per step. In the compiled HLO, `%fused_reduce.21` (op_name `.../dot_general`) holds
  `reduce_sum(slice [2:1650])`, the state-2 bin sum, nested inside the `f32[4,4]` multiply and
  reduce of the small product.
- Main has no such kernel. Its slowest is the 1,648² dense-block matvec, about 5.2 µs.
- The paired path was not affected: the destination sums have a second consumer there (the
  pair outer product), so they are materialized.

### Attempts (GPU, same captured chunk, µs per step: forward / backward without pairs / backward with pairs)

| variant | per-step times | first calls (s) | verdict |
|---|---|---|---|
| `optimization_barrier` on the state sums | 35.8 / 36.6 / 39.4 | 5.7 / 7.0 / 6.8 | slower everywhere |
| per-bin coefficient matrix (`values @ (A @ C)`) | 25.9 / 32.9 / 37.5 | 3.3 / 6.1 / 7.7 | XLA materializes the (3298, 4) matrix, then a slow column reduction |
| elementwise small products, per-state slice sums ("fix3") | 26.3 / 25.5 / 26.9 | 3.8 / 8.1–8.5 / 9.3–10.4 | paired first call +2.7–3.6 s (more LLVM IR; ptxas) |
| **elementwise small products + one zero-padded reduction for all state sums ("fix4", committed)** | **25.0 / 24.5 / 25.4** | **3.7 / 6.5–6.6 / 6.3–6.8** | all criteria met |
| grouped reshape sums (consecutive equal-size states) + elementwise | 24.7 / 24.2 / 25.6 | 3.6 / 7.6–7.9 / 7.5–7.9 | paired first call +0.75 s; CPU better (0.585 s E-step) |
| fix4 sums with `jnp.matmul` products | 25.0 / 25.4 / 26.2 | 5.3 / 6.3 / 6.0 | forward first call +0.5–0.7 s; slightly slower |

Compile-time evidence for fix3, from per-pass dump timestamps of the paired kernel with
autotuning off:

| | fix3 | main |
|---|---|---|
| LLVM IR emission | 2.21 s | 1.16 s |
| PTX | 1.60 s | 1.03 s |
| LLVM opt | 1.05 s | 0.61 s |
| priority fusion | 1.40 s | 0.81 s |
| IR size | 1.32 MB | 0.75 MB |

fix4's IR is 0.74 MB in 188 functions; the grouped-reshape variant's is 0.98 MB in 309.

### Change (f617073a)

- `_state_sums` stacks every state's bins, zero-padded to the largest state, and sums the
  rows: one reduction, one GPU kernel.
- `_small_product` writes `left @ right` for the (n_factors, n_factors) `rank_one` products as a
  sum of scaled rows or columns. That is elementwise, so XLA does not fuse the sums into a
  reduction.
- Nothing else changed: the fields, the NaN rule, the masked-vector path and the pair path are
  as before. Before measuring, I checked with `md5sum` that the benchmarked source matched the
  committed file (the only later edit was the docstring).

### Kernel table (A100, breeze GPU 9, idle; alternating processes, µs per step)

| kernel | main | c4076473 | fix (f617073a) |
|---|---|---|---|
| forward | 28.03, 28.04 | 26.16, 26.16 | **25.04, 25.06** |
| backward, no pairs | 30.22, 30.27 | 35.45, 35.41 | **24.49, 24.49** |
| backward, pairs | 33.39, 33.37 | 28.70, 28.68 | **25.45, 25.43** |
| first call, forward | 4.84, 4.80 s | 5.40, 5.44 s | **3.75, 3.70 s** |
| first call, backward no pairs | 8.32, 8.16 s | 10.46, 10.18 s | **6.49, 6.57 s** |
| first call, backward pairs | 7.32, 6.90 s | 8.69, 9.22 s | **6.30, 6.84 s** |

These are main, c4076473, fix, main, c4076473, fix, alternating; log
`/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/6a76c2d8-28d0-4342-915f-21c79a7064b8/tasks/bbqe67n88.output`.
An earlier pair of runs on GPU 6 gave consistent numbers for main and c4076473. A run started
there while other jobs landed on that GPU and was discarded.

Against main, every kernel is faster, and every first call is the same or faster. The paired
backward keeps its gain and improves on c4076473 (25.4 against 28.7 µs).

### CPU

Three alternating processes each, median of the steady E-steps:

| | main | this fix |
|---|---|---|
| stationary EM E-step | 0.744 s | 0.681 s |
| covariate EM (one run each) | 0.734 s | 0.624 s |

That is 8.5% faster than main on CPU, against 21% at c4076473: the zero-padded reduction costs
about 0.1 s per E-step on CPU. The grouped-reshape variant keeps the CPU gain (0.585 s) but
misses the paired first-call criterion on GPU by about 0.25 s. I chose the GPU criteria.

CPU differences from main, float32, the same simulation as before:

| run | state probabilities | marginal LL | fitted transitions | bins whose most likely state changed |
|---|---|---|---|---|
| stationary EM | 3.6e-7 | 6.6e-5 (1.1e-9 rel.) | 2.0e-9 | 0 |
| covariate EM | 7.2e-7 | 4.0e-5 (6.8e-10 rel.) | 7.5e-9 | 0 |
| checkpointed predict | 5.4e-7 | — | — | 0 |

All outputs are finite. The CHANGELOG is updated with these numbers (26777a14).

### Tests after the fix

- `uv run --no-sync pytest` on the transition operator, protocol, checkpointed EM, checkpointed
  inference, golden and stored-artifact tests → 706 passed in 69.7 s. No test or tolerance
  changed, and golden and compat data are untouched.
- `uv run --no-sync ruff check src/ tests/` → all checks passed.
- `uv run --no-sync ruff format --check src/ tests/` → 355 files already formatted.
- `uv run --no-sync mypy` → no issues in 93 source files.

### Scripts (breeze `/cumulus/edeno/nld-review-2026-11-20`)

- `s5_trace.py`: HLO dump, times, and 2,000-row xprof traces. Full-chunk traces crash the
  profiler.
- `s5_compile.py`: lowering and compile times per kernel.
- `run_s5fix.sh` and `run_s5fix2.sh`: the alternating benchmarks.
- The sources benchmarked are `/tmp/nld-s5-fix{1,2,3,4,6,7}`.
