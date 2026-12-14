# Phase 8 — Simulators generate what they document; small analysis and figurl fixes

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

None of this phase's findings was re-run when the plan was written. Reproduce each before changing code. The items are independent; commit them separately. If the diff grows beyond a comfortable review, split simulators from analysis-and-figurl into two PRs.

**Inputs to read first:**

- [src/non_local_detector/simulate/_common.py:102-104](../../../../src/non_local_detector/simulate/_common.py) and [sorted_spikes_simulation.py:106-107](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py) — the field is divided by its maximum over the *visited* positions.
- [src/non_local_detector/simulate/simulate.py:150-166](../../../../src/non_local_detector/simulate/simulate.py) — `> 0` collapses counts; a later neuron's marks overwrite an earlier neuron's spike in the same sample.
- [src/non_local_detector/simulate/sorted_spikes_simulation.py:654](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py) — `np.nonzero` gives one spike time per sample whatever the count.
- [src/non_local_detector/simulate/clusterless_simulation.py:287](../../../../src/non_local_detector/simulate/clusterless_simulation.py) — edges from `np.arange(0, T, 1/fs)` against spike times at `arange(n)/fs`.
- [src/non_local_detector/analysis/posterior.py:293-298](../../../../src/non_local_detector/analysis/posterior.py) — `sample_posterior`.
- [src/non_local_detector/analysis/distance1D.py:621](../../../../src/non_local_detector/analysis/distance1D.py) and [distance2D.py:494](../../../../src/non_local_detector/analysis/distance2D.py) — smoothing with zero padding (`gaussian_smooth` in `environment.py` documents the constant boundary).
- [src/non_local_detector/visualization/figurl_1D.py:72-86](../../../../src/non_local_detector/visualization/figurl_1D.py) — `get_sampling_freq`.
- [repro/checking/check_simulators.py](repro/checking/check_simulators.py), [check_hpd_analysis.py](repro/checking/check_hpd_analysis.py), [check_figurl_sampling_freq.py](repro/checking/check_figurl_sampling_freq.py).
- The project memory note on simulated spike alignment: decode bins built with `time_edges_from_centers` are sample-centred, so simulated spikes must sit inside bins, not on edges.

## Goal

Each simulator's output follows the distribution its docstring states, and three small numerical slips in analysis and visualization are corrected.

## Tasks

- **Place-field peak.** `max_rate` is the rate at the field centre, as documented, independent of the trajectory. Use the analytic peak of the field shape. Reproduce first: trajectory 0–100 cm, field at 120 cm gives 15 Hz at x = 100 where the documented Gaussian gives about 1.7e-6 Hz. A NaN position must not turn the whole rate array NaN.
- **Clusterless simulator spike counts.** `simulate_multiunit_with_place_fields` represents one mark row per time sample, so it cannot hold two spikes in a sample. Either document it as a Bernoulli-per-sample simulator and make the per-sample probability and the tie-break between neurons unbiased, or change the representation. The first is the smaller change. Reproduce first: 362,472 spikes against a Poisson mean of 400,000, and 52.4% of kept spikes from the later neuron.
- **Sorted simulator spike times.** A count of two or more yields that many spike times within the sample, not one.
- **`make_simulated_run_data` edges.** Build edges so every spike lies strictly inside its bin and no edge sits within an ulp of a spike time. This function's edges are used by `tests/integration/test_local_spatial_uncertainty.py`; check that test's expectations after the change.
- **`sample_posterior`.** NaN bins (off-track) are treated as zero mass; a row with no mass returns NaN samples for that row only. The 2-D limitation the audit noted is documented, not redesigned.
- **Speed and velocity edges.** `get_map_speed` and `get_velocity` must not read low at the ends of a call. Normalise the smoothing by the kernel mass actually inside the array (equivalently, smooth a ones array and divide). A constant 100 cm/s over 50 samples at 500 Hz currently returns 65.96 at each end; it must return 100.
- **`get_sampling_freq`.** Compute the rate from the median time difference in seconds with no millisecond flooring.
- CHANGELOG entries, one per behaviour change. Simulator changes alter seeded outputs: say so.

## Constraints

- Default simulations whose trajectories cross every field centre keep the same rate function. Their random draws may change only where a task above changes the sampling scheme; list which seeded fixtures move.
- Any test that compares against simulator output with a pinned number is updated with the reason in the commit message, not loosened.
- `gaussian_smooth` itself keeps its documented zero-padding. Reason: other callers rely on it; the fix belongs in the two speed functions.
- sortingview is an optional dependency and is not installed in the dev environment; `get_sampling_freq` is a nested function. Make it testable without sortingview (for example by moving it to module level), without changing the public API.

## Deliberately not in this phase

- New simulator features.
- A 2-D redesign of `sample_posterior`.
- Event detection utilities.

## Validation slice

| Test | Asserts |
| --- | --- |
| Peak independent of trajectory | Field at 70 cm evaluated at x = 60: same rate for trajectories 0–100 and 0–60. **Hard.** Fails before (0.27 vs 15 Hz). |
| Field beyond the track | Field at 120 cm, trajectory 0–100: rate at x = 100 equals the documented Gaussian value. **Hard.** |
| NaN position | One NaN position leaves all other rates finite. **Hard.** |
| Clusterless spike count | Two co-located 100 Hz neurons at 1 kHz: total spikes within 3 standard errors of the documented expectation, and each neuron contributes 50% within 3 standard errors. **Hard.** |
| Sorted spike count | Total spike times equal the sum of the count array. **Hard.** |
| Spikes inside bins | Every simulated spike time in `make_simulated_run_data` satisfies `edges[i] < t < edges[i+1]` for its bin, and bin assignment equals the generating sample index. **Hard.** Fails before (13% one bin early). |
| `sample_posterior` with NaN bins | `[[0.2, nan, 0.8]]`: finite samples, none in the NaN bin, proportions near 0.2 and 0.8. **Hard.** |
| Constant speed | 100 cm/s constant input returns 100 at every sample to 1e-9. **Hard.** |
| Sampling rate | 250, 300, 400, 500, 600, 1000, 1500, 2000 and 3000 Hz time vectors each return their rate to 1e-6 relative. **Hard.** Fails before at 300, 400, 600, 1500, 2000, 3000. |
| Simulator and analysis suites | `uv run pytest tests/test_simulator_contract.py tests/test_clusterless_simulation_consistency.py tests/test_analysis_posterior.py tests/test_analysis_distance.py tests/test_analysis_distance_1d.py tests/integration/test_local_spatial_uncertainty.py` pass. |

## Fixtures

Synthetic trajectories and seeded generators only.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Each item has its own commit and its own failing-then-passing test.
- The "Deliberately not in this phase" list is honored.
- Seeded fixtures that moved are listed in the PR.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- CHANGELOG entries are present.
