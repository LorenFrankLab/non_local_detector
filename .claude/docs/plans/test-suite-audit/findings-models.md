# Test-suite audit: tests/models/

(Saved by the orchestrator from the auditor's returned text; condensed. Full tables in the session transcript.)

Area: 1,149.6 s, 2,519 tests (22 newer oracle tests unmeasured). 277 tests >1 s = 993 s (86%). First test per module (fixtures + first compiles) = 233 s.

## X1 compile-bound (measured on the Mac)
EM fits: first 0.5–1.0 s, repeat 0.03–0.14 s in-process. Cold pytest on 5 checkpointed-EM tests 19.4 s on Mac vs 60.6 s in CI. Cutting iterations barely helps; cutting distinct compiled programs does.
Orchestrator check: the measured CI run (d6dbf6db, 3.13) DID restore the W49 JAX cache (256 MB). Entry hit rate unmeasured; programs changed by the day's merges compile cold until the next weekly save.

## Cost
- C1 test_checkpointed_em.py: nine chunk sizes → two (50 and 37) (~20 s).
- C2 :760 structured row placement 16 → 4 cases (~9 s).
- C3 test_checkpointed_prediction.py:130 row placement 8 → 2 (~9 s).
- C4 test_em_initial_conditions.py:99 max_iter 20 → 2 (~5 s).
- C5 test_em_monotonicity.py:38 sim fixture → module scope (~1.5 s).
- C6 test_non_local_penalty.py:138 shared fitted detector (~4 s).
- C7 test_decode_outside_tracking.py cache fitted detector per kind (~3 s).
- C8 test_no_spike_mark_reference.py:431 reuse fit; two row-slice shapes (~4 s).
- C9 test_parameters_changed_after_fit.py CHANGES×DECODES on fresh route only (~3 s).
- C10 checkpointed_em dense reference reuse (~2 s).

## Redundancy
- R1 test_checkpointed_em.py:549 replay-cache test (11.3 s) — covered by row-placement test + matches_dense_em.
- R2 test_checkpointed_prediction.py:494 replay cache (1.7 s).
- R3 checkpointed_em_other_models[frozen_rows] (9.7 s) — covered by test_frozen_transition_rows.py.
- R4 test_em_predict_consistency.py:237/:259 duplicate test_em_initial_conditions.py:99/:224.
- R5 deepcopy routes duplicating pickle routes.
- R6 base_initialization clone tests duplicate constructor_contract.py:196.
- R7 em_transition_recovery [dense] vs [structured]: keep structured if one stays on PRs.

## Tier
- T1 test_covariate_transition_recovery.py (97.5 s, already slow).
- T2 test_em_transition_recovery.py (47.4 s, already slow).
- T3 test_prediction_precision_benchmark.py (15.2 s) — benchmark-tool correctness; move beside test_benchmark_scripts.py.
- T4 opt checkpointed_em_other_models[track_graph] (17.1 s).
- T5 opt em_monotonicity well-behaved EM; initial-conditions reachability (12 s).

## Quality
- Q1 slow misuse: test_em_monotonicity.py classes mark 22 tests slow, 18 run <2 s (37 s) — core EM contracts would drop off a not-slow PR tier. Un-slow first.
- Q2 unit marker on detector-fitting modules; unit/integration follow no rule.
- Q3 TestEstimationKeepsNoInputData docstring claims "fast" (7.4 s).
- Q4 test_em_engine_refuses_an_encoding_update_without_its_data + guard _em.py:1139-1150 — impossible case (only caller always passes the data).
- Q5 test_detector_signatures.py:27 signature pin → behaviour test.
- Q6 default-bandwidth signature pin, var-keyword guard, stacklevel grep test — maintainer's call.
- Q7 private _resolve_*_algorithm_params tests; trivial distinct-dicts test.
- Q8 test_model_variants custom IC override — trivial.
- Q9 test_chunk_likelihood_preparation.py:152/:309 count np.all calls (23.8 s) — implementation pin; trim.
- Q10 duplicated sim builders / track graphs → session fixtures.
- Q11 redundant em_stops_at_max_iter decorator.

## Organization
O1 _missing_bins tests across 3 modules; O2 _sample_labels tests misplaced; O3 benchmark test location; O4 IC EM tests split; O5 property marker; O6 row placement tested at driver and detector level.

## Summary
No coverage lost ~85 s; slow tier 160 s measured (+29 optional); un-slowing fast EM classes returns 37 s.
