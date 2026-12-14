# Handoff: sorted-kde-default-block-size (likelihoods-common.E1)

Worktree `.claude/worktrees/mrf-kde-perf`, branch `perf/sorted-kde-default-block-size`, base `23369aa3`.
Scratch (scripts, logs, npz): `.claude/docs/plans/module-review-fixes/scratch/sorted-kde-default-block-size/`.

## Commit

`3918884f` Fit sorted-spikes KDE with block size 10,000 unless block_size is given

- `likelihoods/sorted_spikes_kde.py`: `fit_sorted_spikes_kde_encoding_model(block_size=10_000)` (was 100). The docstring now says this matches the detectors' default, that the value is stored in the fitted KDE models and used by the Local predict, and that a block is reduced to fit the 256 MiB kernel budget (`_KDE_BLOCK_KERNEL_BYTES`).
- `likelihoods/__init__.py`: removed `default_params={"block_size": 10_000}` from the `sorted_spikes_kde` record and corrected the comment above the registry. `_resolve_fit_params` is unchanged, so a user dict still replaces the defaults.
- `tests/models/test_algorithm_default_params.py`:
  - New test `test_sorted_kde_block_size_survives_other_params`, with three cases: None gives 10,000, `{"position_std": 6.0}` gives 10,000, and `{"position_std": 6.0, "block_size": 500}` gives 500. It checks the occupancy and every marginal `KDEModel` of a real detector fit.
  - `EXPECTED_DEFAULTS["sorted_spikes_kde"]` changed from `{"block_size": 10_000}` to `{}`. This is the pin on the registry entry being removed, and the commit body explains it.
  - In `test_resolved_params_are_a_fresh_copy`, the table check now reads `default_params == {}`, because the `["block_size"]` key it read is gone.
  - `test_user_params_replace_the_defaults` is untouched.
- `CHANGELOG.md`: a "**Fixed (performance):**" entry under `### One-off fixes` in [Unreleased].

## Evidence

The finding reproduced before the change (`E1_repro.py`, a copy of the review script with its path assertion pointed at this worktree):
```
params=None                                 -> occupancy block_size 10000, marginal block sizes {10000}
params={'position_std': 3.5355339059327378} -> occupancy block_size 100,   marginal block sizes {100}
AssertionError: block_size depends on the params dict
```

**Stored block size and step counts** (`E1_counts.py`, which computes the counts from the block size each detector actually stored; `counts_before.log` and `counts_after.log`):

| params | before | after |
| --- | --- | --- |
| stored block_size, None | 10000 | 10000 |
| stored block_size, `{'position_std': 3.54}` | 100 | 10000 |
| fit marginal steps per batch (10k bins, 4,096 spikes), dict | 1,667 | 16 (= None) |
| fit occupancy steps (1e6 samples), dict | 150 | 150 (byte budget binds either way) |
| Local KDE blocks per neuron (300 neurons, 13,952 rows), dict | 140 (lax.map) | 2 (unrolled, = None) |

After the change the script's final assertion passes.

**Wall time and memory.** Both are indicative only: CPU, macOS arm64, and another agent may have been running. Each value is the minimum of 5 runs after 1 warm-up, in its own process under `/usr/bin/time -l`.

`bench_likelihood.py` calls the fit and predict functions directly, on the code `block_size` reaches. The data are 32 neurons (std 15 cm, 50 Hz fields), 17,760 spikes (326-1,305 per neuron), 1,001 interior bins and 20,000 decode bins.

| block_size | fit | Local predict | non-local predict | max RSS | RSS, fit only |
| --- | --- | --- | --- | --- | --- |
| 100 | 0.0593 s | 0.2744 s | 0.0090 s | 0.98 GB | 0.71 GB |
| 10,000 | 0.0488 s | 0.2580 s | 0.0086 s | 2.52 GB | 0.97 GB |
| after fix, no block_size passed | 0.0509 s | 0.2658 s | 0.0091 s | 2.54 GB | n/a |

`bench_block_size.py` runs the full `NonLocalSortedSpikesDetector` on the default sorted simulation (2,021 spikes, 1,001 bins, 20,000 decode bins):

| block_size | fit | predict | max RSS |
| --- | --- | --- | --- |
| 100 | 0.126 s | 5.16 s | 2.73 GB |
| 10,000 | 0.146 s | 5.61 s | 2.99 GB |

At that size the HMM dominates predict and there are about 63 spikes per neuron, so the differences are noise. The 10,000 run was also wrapped through `uv` rather than through python directly.

**Log likelihood, block size 100 against 10,000, same inputs** (`compare_ll.py`; `compare_lik_before.log` and `compare_detector_before.log`):
- Local, (20000, 1): identical.
- Non-local, (20000, 1001): max abs diff 3.8e-6, max rel 2.3e-7 (3 ulp).
- Place fields: 2.7e-5 abs, 1.0e-6 rel (16 ulp at a tiny value).
- Detector log_likelihood, (20000, 2004): 3.8e-6 abs, 2.5e-7 rel.

All of these are below the brief's 1e-5 relative stop. The fixed default output is bit-identical to an explicit 10,000.

**Stored artifacts** (`stored_block_size_check.py`, `stored_block_size_check.log`):
- A detector fitted with `block_size=100` keeps `{100}` when fitted, when pickled, and through `save_model`/`load_model` (`model_format/_builtins.py` serializes `KDEModel.block_size`).
- A dict without `block_size` keeps `{10000}` the same way.
- `Cls(**get_params())` on a row that names `block_size: 100` resolves to the same dict, so the fit receives 100.
- No pickled or saved field changed. A detector's predict reads `block_size` from its stored `KDEModel`, never from the fit default.

## Tests

- Failure before the fix: `test_sorted_kde_block_size_survives_other_params[params1-10000]` gave `assert {100} == {10000}`. The other two cases passed.
- After the fix: `tests/test_golden_regression.py`, `tests/models/test_stored_artifact_compatibility.py` and all of `tests/likelihoods` passed, 2,332 tests in 444 s (`tests_commit1.log`). That run includes the sorted KDE and algorithm-contract/registry files. `tests/models/test_algorithm_default_params.py`, `test_base_initialization.py`, `test_algorithm_contract.py` and `test_sorted_spikes_kde.py` also passed (195 tests). No protected file or tolerance changed.
- No test in the suite is marked `property` (`-m property` deselects all 7,352).
- `ruff check src/` and `ruff format --check src/` pass, as does ruff on the touched test file.

## Not done / concerns

- **Peak memory rises for users who pass a params dict.** At the small size the process peak went from 0.98 GB to 2.5 GB, almost all of it in the Local predict. `_local_kde_log_likelihood` runs `lax.map(batch_size=16)` over neurons, and each neuron's block can reach the 256 MiB kernel budget, so the transient can approach 16 x 256 MiB = 4 GiB with many spikes per neuron. Detectors with `params=None` already behaved this way, so this extends the existing default to dict users rather than adding new behaviour. A user on a small GPU who relied on the accidental 100 could now run out of memory and has to set `block_size` explicitly. The CHANGELOG entry gives the memory number.
- The speed gain at the sizes the machine allows is small: fit about 18% faster, Local predict about 6%. The review's 1,667-to-16 step counts apply at realistic size, which was not timed here, and no GPU was timed.
- **Follow-up, not done:** every registry record's `default_params` is now empty. The field, its `MappingProxyType` wrapper, `__getstate__`/`__setstate__`, `test_registered_defaults_are_read_only`, part of `test_records_pickle_and_copy`, and the "registered ``default_params``" wording in about 12 detector docstrings (`models/base.py`, `decoder.py`, `non_local_model.py`, `cont_frag_model.py`, `nospike_cont_frag_model.py`, `multienvironment_model.py`) could all go, as the review's line 273 notes. I left them because production code still reads the field (`_resolve_fit_params`), the brief removes only this entry, and removing the mechanism means editing two [Unreleased] CHANGELOG items (lines 368, 375) and many docstrings that other tasks may also touch. That needs the maintainer's call.

## Unrelated problems noticed

- `docs/tutorials/06_choosing_and_checking_models.py:361` passes `{"position_std": 20.0}`. It was affected by this bug; it now fits at 10,000 and needs no change.
