# speed-4 fix round 2 re-review (c030c83f..41b4d389)

1. M6 ADDRESSED. src/non_local_detector/models/_em.py:1072-1074 `.clear()` then `= None` in the `finally`. tests/models/test_checkpointed_em.py `test_failed_final_e_step_releases_the_kept_likelihood_rows` raises in the final pass (transition_statistics is None), asserts 6 rows held at failure and `store == {}` afterward. Passes (0.6 s).
2. hardware_settings.md:28 ADDRESSED. Row now says "About 1.5 GB ... without kept rows; with them up to one more set of time bins x state bins (9.5 GiB for a 23.6 min 2-D decode at 2 cm)".
3. Default-device test ADDRESSED. tests/core/test_checkpointed_inference.py `test_device_budget_reads_the_device_new_arrays_go_to` runs a subprocess with XLA_FLAGS device_count=2, JAX_PLATFORMS=cpu, asserts local_devices()[0] != cpu[1] and `_default_device()` == cpu[1] under jax.default_device. Passes (1.4 s).
4. CHANGELOG ADDRESSED. CHANGELOG.md:16 "(computed, not measured)"; same wording at hardware_settings.md:158-160. CHANGELOG.md:17 "default 0, ignored when `replay_cache_bytes` is 0". 2-D EM before figure is 1.3 GiB at CHANGELOG.md:14, hardware_settings.md:30 and :157, performance_prediction.md:213; the only remaining 2.4 GB is hardware_settings.md:138 (captioned older table, allowed).

New Critical/Important: none. Diff touches no numerics (only a dict `.clear()` in a finally, tests, docs).
