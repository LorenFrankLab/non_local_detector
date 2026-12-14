# Batch B report: missing tests (uniform-Local IC, EM-era artifact, simulator seeds)

Status: DONE
Branch: `test/ic-boundary-artifact-simulator` (from origin/main 8f709198; worktree
`.claude/worktrees/agent-a0bcbcb67ceb1a2ab`). Not pushed.

Report location: the harness refused writing to the shared checkout's `handoff/`, so this file is
at the same relative path inside the worktree (uncommitted).

## Commits

| hash | change |
|---|---|
| 1db8ac01 | test: pin the uniform-Local initial-condition tolerance and zero-weight skip |
| 7ae5a17b | test: a stored detector keeps the initial conditions an earlier EM estimated |
| cd8e83b9 | test: run the sorted-simulation pause test on seven chosen seeds, not 100 |

Tests only: 3 files, +126 / -7 lines. No `src/` change, so there is no CHANGELOG entry and no numerical comparison.

## 1. Uniform-Local initial-conditions check

The check is `initial_conditions._check_uniform_local_initial_conditions`. It refuses when `max|v - mean| / mean > PROBABILITY_SUM_TOLERANCE` (1e-4). It is called from `models/_state_space.initial_conditions` only when `is_multi_bin_local and discrete_initial_conditions[state] > 0`, so it skips Local states of zero weight. The only existing test used a ramp far outside the tolerance.

Added to `TestMultiBinLocalRequiresUniformEntry` in `tests/models/test_local_position_std.py`:
- `_TiltedInitialConditions(departure)`: uniform over the interior, with the first interior bin raised and the last lowered by `departure` of the uniform value. The sum stays 1, and the largest relative departure is exactly `departure`.
- `test_initial_conditions_of_multibin_local_are_uniform_within_tolerance[just-inside|just-outside]`: departures of 0.99 and 1.01 times `PROBABILITY_SUM_TOLERANCE`, imported from `_validation`. The first is accepted and the second raises.
- `test_non_uniform_initial_conditions_of_multibin_local_of_zero_weight_accepted`: the ramp on a Local state with `discrete_initial_conditions=[0, 1/3, 1/3, 1/3]` fits, and that state's `initial_conditions_` are 0.

Mutations, each applied and then reverted:

| mutation | result |
|---|---|
| check uses `1.05 * tolerance` | just-outside FAILS |
| check uses `tolerance / 1.05` | just-inside FAILS |
| `if is_multi_bin_local:` (zero-weight skip removed) | zero-weight test FAILS |

## 2. Old artifact with EM-estimated `discrete_initial_conditions_`

One suitable artifact exists, so no compat file was created: `tests/compat_data/main-11d9b3de/contfrag_clusterless_2d_structured_{pickle,model}.pkl`. It was fitted with `estimate_parameters` at max_iter=2 before #282. Its `discrete_initial_conditions_` is [0.87116, 0.12884], against the constructor's [0.5, 0.5].

I checked every other artifact. The NonLocal fits from main-66047901, main-d5f85823, main-84259d49 and format_v1 also have the attribute, but EM left it at [1, 0, 0, 0], the same as the constructor. They cannot show the difference. The v0.5/v0.6 artifacts and the tmaze artifacts have no such attribute.

Added `test_detector_whose_em_estimated_its_initial_conditions_keeps_them` to `tests/models/test_stored_artifact_compatibility.py`. For the plain pickle and the `save_model` zip file it checks:
- `discrete_initial_conditions_` differs from the constructor argument;
- `initial_conditions_` equals `continuous_initial_conditions_ * discrete_initial_conditions_[state_ind_]` (rtol 1e-12);
- both files hold identical `initial_conditions_`.

It then checks that the pickle's decode matches 11d9b3de's `predict_reference.pkl`, at the walk test's existing tolerance (rtol 1e-6, atol 1e-5). The zip file cannot decode: the walk has changed since, and the existing test pins that refusal.

The existing walk test decodes the same pickle, so the load and decode moved into a module fixture, `structured_pickle_and_decode`, that both tests share. The extra test therefore costs about 0.01 s plus one zip load. The walk test's assertions are unchanged.

Sensitivity: decoding with `initial_conditions_` rebuilt from the constructor's discrete probabilities moves the posterior by up to 4.25e-3, far above atol 1e-5. EM had also replaced the Local state's continuous initial conditions with a first-bin posterior: maximum 0.081, against a uniform 1/42.

Mutations:

| mutation | result |
|---|---|
| `__setstate__` resets `discrete_initial_conditions_` and `initial_conditions_` to the constructor's | FAILS |
| `__setstate__` resets only `initial_conditions_` | FAILS (new test and walk test; posterior off by 4.25e-3) |
| `discrete_initial_conditions` dropped from `model_format._detector._STORED` (zip file loses it) | FAILS |

## 3. 100-seed simulator test

The trajectory in `make_simulated_data` does not depend on the seed. Only the N(0, 1e-4) position noise does. I scanned seeds 0 to 199:
- 171 seeds split off no run.
- 29 seeds split off exactly one, always a single sample, 14 or 15 samples from a pause: 17 before a pause and 12 after one.
- Every (side, pause) combination occurs.

The test now uses seeds [0, 73, 53, 18, 9, 82, 162]. Seed 0 splits off nothing. 73/53 split a run before/after the first pause, 18/9 before/after the middle pause, and 82/162 before/after the last. The docstring explains the choice.

Mutation: `pause_times = time[run_bounds]`, which drops the `holds_pause` filter and restores the pre-fix behaviour. All 6 split seeds FAIL and seed 0 passes.

Runtime: 100 cases in 5.41 s before (6.4 s pytest wall, 8.8 s with startup). After: 7 cases in 0.37 s (2.1 s with startup).

Subprocess device test (`tests/core/test_checkpointed_inference.py::test_device_budget_reads_the_device_new_arrays_go_to`): 1.46 to 1.63 s over 3 runs, well under 10 s. I did not mark it `slow`.

## Tests run

- `tests/models/test_local_position_std.py` + `tests/test_simulator_contract.py`: 90 passed
- `tests/models/test_stored_artifact_compatibility.py`: 262 passed
- `ruff check src/ tests/`, `ruff format --check src/ tests/`, `mypy`: clean
- I did not run golden regression because `src/` is unchanged.

## Concerns / unrelated notes

- The new artifact test depends on main-11d9b3de's ContFrag fit, the only artifact whose EM-estimated discrete initial conditions differ from the constructor's. If that artifact is ever retired, this test loses its subject.
- The `__setstate__` and `_STORED` mutations show that the test catches a load path that resets the stored initial conditions. Nothing in `src/` currently does that.
