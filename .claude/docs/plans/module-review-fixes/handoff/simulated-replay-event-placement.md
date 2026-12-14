# Handoff: simulated-replay-event-placement

Branch `fix/simulated-replay-event-placement` (from `main` at 23369aa3), worktree `.claude/worktrees/mrf-viz`. One commit:

- `05cc4edf` Place the sorted simulation's five events in the five pauses for every seed. This changes `src/non_local_detector/simulate/sorted_spikes_simulation.py`, `tests/test_simulator_contract.py` and `CHANGELOG.md`.

## What changed

`make_simulated_data` now keeps the noise-free trajectory (`noise_free_distance`) and adds the noise to it as a separate step. The order of draws and the expression are the same as before, so `linear_distance` is bit-identical. Pause detection still takes runs of `np.isclose(linear_distance, track_height, atol=1e-5)` on the noisy position, so pause edges and event times for unaffected seeds do not change. The fix is that it keeps only the runs holding at least one sample of the noise-free pause (`noise_free_distance == track_height`). It checks this with a cumulative count, so the step is vectorized.

There is exactly one such run per pause. Inside a true pause, the noise would need to be about 17 sd to leave the band, so every pause lies inside a single run. Stray runs are separated from that run by a False sample, so they hold no pause sample. The `event_times` docstring now gives shape `(5, 2)` and says which event sits in which pause.

I rejected the brief's first suggestion, exact detection on the noise-free trajectory. It moves pause edges by about 15 samples and changes the event times for seeds 0, 1 and 42. The noisy band is what put seed 0's events at 6.5007, 19.5000 and so on, which would break the hard bit-identity requirement. Returning pause indices from `simulate_linear_distance_with_pauses` would change that function's return value, so I did not do that either.

## Evidence

The scratch folder is `.claude/docs/plans/module-review-fixes/scratch/simulated-replay-event-placement/`.

- Repro script (`repro_B2.py`, a copy of the review's script; it already printed `__file__` without asserting the main checkout, and it showed the worktree path):
  - Before (`repro_before.txt`): `event_times rows over seeds 0..199: {5: 171, 6: 29}`. The bad seeds were [7, 9, 18, 35, 41, 44, 48, 50, 53, 56, 73, 78, 82, 99, 100, ...]. Seed 7 had inbound at 19.5013, overlapping fragmented at 19.5000. Seed 9 had no-spike at 35.5203, at position 134.08. Result: FAIL.
  - After (`repro_after.txt`): `{5: 200}`, 0 of 200, PASS. Seed 7 events now start at 6.5, 19.5013, 32.5, 45.5007 and 58.5007. Seed 9 events start at 6.5003, 19.5003, 32.501, 45.5003 and 58.5003.
  - I also ran an inline check of the new test's placement logic over seeds 100..199. No seed failed.
- Bit-identity (`snapshot.py`, `before.npz`):
  - I saved 543 arrays before any change: all 8 outputs, each spike train as its own array. They cover seeds 0, 1 and 42 at the defaults and at the 7 argument combinations used in `tests/`: `n_neurons` = 3, 4, 5, 15 and 30; `track_height=100.0, sampling_frequency=500, n_neurons=5`; and `track_height=180, sampling_frequency=500, n_neurons=30`.
  - After the fix, `compared 543 arrays; 0 differ`. The comparison is by `tobytes()` plus dtype and shape.
- New test `test_sorted_simulation_puts_one_event_in_each_pause`, parametrized over seeds 0..99 and marked `unit` (module-level mark), takes about 5 s.
  - It defines a pause independently, from the returned position: within 1 cm of the track end. I checked that the noise-free trajectory has no sample within 24 noise sd of 1 cm. My first threshold, 1e-3, failed 40 seeds because of the same noise-band problem: the margin there is only 0.74 sd.
  - It asserts five rows, start ≤ end, no overlap, every sample of each event inside a pause, and each event in a different one of the five pauses.
  - Before the fix it failed 14 seeds (`test_before.txt`): 7 9 18 35 41 44 48 50 53 56 73 78 82 99, all with `assert (6, 2) == (5, 2)`. After the fix all 100 pass.
- Code Quality: `ruff check src/ tests/` passes, `ruff format --check src/ tests/` passes, and `mypy` reports no issues in 93 source files.

## Tests run (all pass; logs `tests_part1..5.log` in scratch)

These are the files that call `make_simulated_data`, directly or through a fixture:

- Direct calls:
  - `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`, untouched.
  - `tests/test_simulator_contract.py`, `tests/test_clusterless_simulation_consistency.py`, `tests/test_initial_conditions.py`, `tests/test_warning_categories.py` and `tests/visualization/test_plot_non_local_model.py`. Together with the two files above: 442 passed.
  - `tests/models/test_covariate_transition_pickling.py`, `test_em_monotonicity.py`, `test_frozen_transition_rows.py`, `test_non_local_penalty_effect.py`, `test_progress_labels_and_transition_plot.py`, `test_stored_log_likelihood_invalidation.py` and `test_warning_attribution.py`: 108 passed.
  - `tests/integration/test_chunk_boundary_edge_cases.py`, `test_local_spatial_uncertainty.py`, `test_simulation_models.py` and `tests/likelihoods/test_sorted_spikes_diffusion.py`: 77 passed.
- Through the `sorted_sim` fixture (`tests/models/conftest.py`): `test_algorithm_selection`, `test_default_initial_conditions`, `test_em_diagnostics`, `test_detector_time_edges`, `test_encoding_model_sharing`, `test_encoding_update_damping`, `test_extension_errors`, `test_failed_calls_preserve_model`, `test_optional_position`, `test_parameters_changed_after_fit`, `test_return_outputs` and `test_state_space_arrays`: 481 passed.
- Through the `sorted_recording` fixture (`tests/model_format/conftest.py`): the whole `tests/model_format/` directory, 567 passed.

## Not done / concerns

- Every part of the brief is done.
- The new test reads seeds up to 99, which is more than the required 0..49. It costs about 5 s.
- The test's "24 sd" margin claim holds for the default arguments, which are the only ones the test uses.

## Unrelated problems noticed

- `pause_width` is taken from the first pause only. That is existing behaviour, kept for bit-identity.
- A simulation that inserts no pause would still fail with an IndexError at `np.diff(pause_times)[0]`. This is the brief's out-of-scope finding about pause simulators that insert no pause at some sampling frequencies.
