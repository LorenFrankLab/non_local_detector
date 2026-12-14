# Test-suite audit: everything outside likelihoods/ and models/, plus CI

(Saved by the orchestrator from the auditor's returned text; condensed. Full tables in the session transcript.)

Area: 838.7 s, 3,154 tests. 9 files = 572 s (68%). Fixtures already mostly module/session scoped; simulation negligible (0.03–0.07 s measured); the cost is fits + per-module first compile (conftest clears JAX caches per module). Slow-marked here: 26 tests, 105 s — including the golden tests (15.7 s).

## Cost (no coverage lost unless noted)
- C1 transitions/test_transition_operators.py:904-1005 HMM parity (48 params, 61.6 s): jit closure built inside the test retraces every case; dense references unjitted. Hoist + jit → ~30 s.
- C2 integration/test_chunk_boundary_edge_cases.py:264/:482/:567/:603 (47.7 s): mixed 6 vs 7 chunks → recompiles; use 7, compute unchunked reference once in fixture → ~20 s.
- C3 core/test_evidence_accumulation.py N_TIME 200k → ~20k (~5 s).
- C4 core/test_checkpointed_inference.py:1241 million-row [1] case (~4.5 s).
- C5 same :1257 400k → 100k rows (~3 s).
- C6 integration/test_local_spatial_uncertainty.py:166 decode 2k bins not 20k (~4 s).
- C7 integration/test_simulation_models.py:106/:133 decode ~10k-bin window (~6 s).
- C8 test_transition_operators.py:1272 NaN loop eager → jit (~6 s).
- C9 model_format/test_round_trip.py 10 classes × 4 algorithms → pairwise ~16 cases (~12 s; coverage trimmed).
- C10 core/test_transition_operator_protocol.py:433 drop dtype axis (~4 s; trimmed).

## Redundancy
- R1 round_trip Decoder cases vs models/test_rate_units_and_persistence.py:90 and likelihoods/test_algorithm_contract.py:277.
- R2 tests/test_oracle_correctness.py:170 vs likelihoods/test_ground_truth_likelihoods.py:393 (3.8 s).
- R3 tests/test_posterior_properties.py (4.7 s) — covered by valid-posterior checks + enumeration reference.
- R4 operator helpers duplicated between core/test_transition_operator_protocol.py and transitions/test_transition_operators.py.
- R5 core/test_driver_input_validation.py:137 identical to :236[float32].
- R6 float64 evidence accumulation tested 4× at 200k–1.8M rows.
- R7 integration/test_simulation_models.py vs golden/oracle (for models auditor).

## Tier (golden must lose `slow` first — Q7)
- T1 discrete_transitions_estimation.py:1205-1215 REML+cyclic (22.7 s, slow already).
- T2 covariate_transition_smoothing.py:875 interval coverage (22.4 s, slow).
- T3 marked_point_process_gof.py:313-370 15 slow cases (~18 s).
- T4 hmm_algorithms.py:1278 Viterbi 200k (6.9 s, slow).
- T5 discrete_transitions_estimation.py:1593/:2169/MAP (12.0 s, slow).
- T6 test_benchmark_scripts.py (2.4 s, slow).
- Optional T7–T10 (47.6 s): REML smoothness selection, HMM recovery, GOF power, float32 Viterbi at clusterless scale.

## Quality
- Q1 core/test_state_marginal_precision.py:22-55 TF32 test cannot fail on CPU (docstring says so); jaxpr tests :121/:141 cover CPU → skipif cpu (7.8 s).
- Q2 test_posterior_properties.py:138 acausal-entropy ≤ causal: not a theorem, passes if smoother returns filter → delete.
- Q3 test_public_api.py:81/:114 name pins guarding Spyglass contract — maintainer's call.
- Q4 test_exceptions.py:23/:49 issubclass pins.
- Q5 driver_input_validation smoke tests without assertions.
- Q6 unit/integration markers inconsistent and unused by CI.
- Q7 golden tests marked slow — regression gate must run on PRs. (Verified: test_golden_regression.py:292, :333 and the decoder test.)

## Organization
- O1 30 top-level test files → move analysis/simulate/initial-conditions files into subdirectories.
- O2 shared transition-operator fixture module.
- O3 near-identical fixtures in test_oracle_correctness / test_posterior_properties.
- O4 `property` marker: documented in CONTRIBUTING.md:37, CLAUDE.md:26, numerical-validation SKILL.md; unregistered, unused, Hypothesis not a dependency → the skill's property step runs nothing. (Verified.)
- O5 auto-`unit` hook in conftest.py:75-82.

## CI review
- Per-job pytest time for the same suite varies 20.7–54 min across runners in one run.
- Queueing dominates end-to-end: ubuntu waited 0–63 min; macOS 125–141 min. One PR push ≈ 7 runner-hours; the concurrent-job cap likely binds.
- JAX cache does hit on PRs (185–300 MB restored, W49 keys saved by first main run). No restore-keys fallback; key written once a week.
- build waits on all tests; test-package after it (~2–3 min serial tail).
- -v: log noise (15 MB), negligible time. Coverage (3.12, C tracer, branch) overhead not isolable; est 10–30%.
- Shards (greedy whole-file balance on file_durations.csv; min per shard, not-slow+golden): 3→16.3, 4→12.3, 5→9.8, 6→8.2. Directory split unbalanced (~21 min).
- xdist: compile-count tests depend on process history; --dist loadfile + per-module cache clear would make them safe; 3.10 cancellations unexplained (hypothesis: runner OOM, 5.5 GB serial peak). Prefer cross-job sharding first.

### Proposed layout
- PR: quality; 3.13 locked × 4 shards (-m "not slow", golden included); lowest-deps 3.10 × 4 shards; build→test-package needing quality only. ≈14–15 min wall; ~1.9 runner-hours vs ~7.
- push main: same + slow tier, coverage on 3.13 shards, per-shard JAX cache save. ≈15–16 min.
- weekly/dispatch: full matrix incl. slow and macOS (continue-on-error); refresh .test_durations.
- Opt-in: `full-ci` label or paths filter adds the slow tier to a PR.
- addopts: drop -v; --durations=25 --durations-min=2.
- Cache: restore-keys fallback; shard index in key; measure entry hit rate.

## Summary
No coverage lost ~90 s; trimmed ~16 s; slow tier ~85 s (+47.6 optional). Top: CI layout; un-slow golden + tier off PRs; C1; C2; Q1 + O4.
