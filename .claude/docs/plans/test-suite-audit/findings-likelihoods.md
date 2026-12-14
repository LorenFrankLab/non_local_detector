# Test-suite audit: tests/likelihoods/

(Saved by the orchestrator from the auditor's returned text; the auditor could not write files. Full tables are in the session transcript; this is the condensed record.)

Area total (measured): 1226.0 s, 2182 tests, 74 modules; none marked slow. 156 tests >2 s = 699 s (57%). Per-test cost is mostly XLA compile: root conftest clears JAX caches at every module boundary; likelihoods/conftest clears again around reduction_path / patch_and_retrace / count_compilations tests.

## Cost
- C1 electrode_compiles.py:24 recording() rebuilt by 8 tests — cache it (~7 s est).
- C1b electrode_compiles.py:106-134 row-chunk reuse tests (62.1 s) — 4 chunks of 20 s instead of 12 of 60 s (~30 s est; re-measure the <=8 bound).
- C1c kde_density_compiles.py:86/:120 duplicate electrode_compiles decodes — fold pairs (~17 s est).
- C2 clusterless_kde_padding.py:397 test_batched_electrodes_never_mix — drop reduction_path param (19.2 s measured).
- C3 kde_padding.py:266, gmm_padding.py:249 — keep rows=(0,2000) only (12 s measured).
- C4 clusterless_mark_background.py:216/:242 — cache _fit per algorithm; drop tiled overrides from Jacobian test (~10 s).
- C5 sorted_kde_local_compiles.py:163 — 450 s recording → ~90 s with smaller COUNT_BLOCK_BYTES (~8 s est).
- C6 glm_binned_fit.py:155 — plus maze n_laps 6 → 1-2 (~11 s est; keep the 1e-3 check).
- C7 deterministic_spike_reduction.py:361/410 — backend-level instead of 4 detector fits (~4 s).
- C8 clusterless_kde.py:236 — untiled only (5.5 s measured).
- C9 clusterless_mark_glm.py:747 — n_runs 1, max_iter 2 (~4 s).
- C10 row_slice_edge_cases.py:1319 — pass JAX cache dir to subprocess (~10 s; moot if T3).
- C11 algorithm_contract.py:87 — cache fitted decoder per algorithm (~3 s).

## Redundancy
- R1 clusterless_kde_position_tiling.py:47/:63/:107 — delete; covered by kde_streaming_tiles.py:118 and optimization.py:102 (13.9 s).
- R2 clusterless_kde_optimization.py:102-117 — non-default 4d tilings + multiple seeds (10.9 s).
- R3 kde_padding.py:469 grouped-blocks test — duplicate of never_mix[block-groups-*] (6.3 s).
- R4 TILINGS cross-product across ~8 KDE files — policy: full sweep only where tiles are the property (~25 s).
- R5 row_slice_edge_cases.py:684 vs integration/test_chunk_boundary_edge_cases.py (85.5 s) — integration file could shrink to driver-owned cases.
- R6 likelihood_cross_model.py:129/142/152/173 — superseded by ground-truth tests (0.3 s).
- R7 recording builder copied in 3 compile files; line vs conftest.line_backends — share.

## Tier (slow / perf)
- T1 test_ground_truth_likelihoods.py — 59.0 s (2-D half 36.7 s). Statistical recovery vs truth.
- T2 compile-count & workspace guards — 154.5 s (~100 after C1-C1c): electrode_compiles except :137; kde_density_compiles :68/:86/:120; sorted_kde_local_compiles :115/:128/:239/:393; clusterless_kde_batched_workspace.py; gmm_padding:274; diffusion_padding:62; deterministic_spike_reduction:446. Global JAX state — isolating them unblocks xdist.
- T3 row_slice_edge_cases.py:1319 sharded subprocess — 27.2 s.
- T4 row_slice_edge_cases.py:1170/:1228 tracemalloc — 5.5 s.
- T5 glm_binned_fit.py:56/:211 — 12.5 s.

## Quality
- Q1 row_slice_edge_cases.py:1352 + NLD_SHARDED_CHECK_INJECT hook — meta-test of the test script; delete (5.4 s).
- Q2 algorithm_contract.py:663 import-boundary subprocess; common_package.py layering test — pin layering (maintainer's call).
- Q3 premise-checking tests in compile files → asserts in builder.
- Q4 diffusion_device_cache.py:96/:106 pin private cache keys.
- Q5 algorithm_contract.py:651 doc-sync name pin (maintainer's call).
- Q6 markers: unit/integration unused by CI and misapplied; property unregistered (CLAUDE.md).
- Q7 likelihoods/conftest.py imported as a module by ~30 files → move helpers to _helpers.py.
- Q8 ALGORITHMS defined in both tests/models/_helpers.py and likelihoods/conftest.py.

## Organization
- O1 row_slice_edge_cases.py (1523 lines) — split perf parts out.
- O2 detector-level tests living in likelihoods/ (~30 s) → tests/models/.
- O3 ~20 overlapping KDE-kernel modules; each module boundary re-lowers kernels.

## Summary
No coverage lost ~172 s; moved to slow tier 259 s (~205 s after C1-C1c). Area PR cost 1226 → ~850 s (−31%).
